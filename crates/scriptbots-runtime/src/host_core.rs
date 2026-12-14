//! Deterministic sole-owner simulation host.

use super::{
    AdmissionSequence, ApplicationFailure, ApplicationState, AppliedCommand, BrainProjection,
    BrainProjectionRequest, BrainProjectionSource, CommandAuthorityLookup, CommandAuthorityMode,
    CommandAuthorityReader, CommandClaimPolicy, CommandEnvelope, CommandId,
    CommandLifecycleEvidence, CommandLifecycleTransition, CommandStatus, ConfigRevision,
    ControlRevision, DriveReceipt, EventCatchUp, EventCatchUpGuarantee, EventCatchUpLocator,
    EventCatchUpUnavailableReason, EventCommitment, EventHub, EventJournalReader, EventPage,
    EventPageSource, EventRetentionSnapshot, EventSequence, EventSequenceRange, FoodLayerSnapshot,
    HostAccessError, HostBlocker, HostCommand, HostDriveInterest, HostEvent, HostEventKind,
    HostFault, HostHealth, HostLifecycle, HostPort, HostRevisions, HostSessionId,
    HydrologyLayerSnapshot, HydrologyTileSnapshot, JournalAdmission, JournalBatch, JournalBatchId,
    JournalFailure, JournalPort, JournalReceipt, JournalReceiptState, JournalState,
    JournaledScientificEvent, LayerRevision, ManualHostDriver, ManualInstant, PlaybackSnapshot,
    ProtocolEventSequence, RejectionReason, RenderSnapshot, ScheduledConfigPatch,
    ScheduledPatchEvidence, ScheduledPatchOutcome, ScheduledPatchStatus, ScientificBoundary,
    ScientificBoundaryFault, ScientificEvent, ScientificRevision, ShutdownCommitRequirement,
    SnapshotBuildStats, SnapshotHub, SnapshotLayerRevisions, SnapshotLayers, SnapshotRevision,
    StatusCombinationError, TerrainLayerSnapshot, TerrainTileSnapshot,
};
use arc_swap::ArcSwap;
use scriptbots_core::{
    ACTIVATION_CAPTURE_BUDGET, AgentDebugInfo, AgentDebugQuery, AgentUid,
    AppliedInterventionRecord, BrainInspectionClientId, BrainInspectionError,
    BrainInspectionRequest, BrainInspectionRevision, CharacterizationError, CompletedStepFault,
    ConfigAuditEntry, ControlCommand, ControlDisposition, DynamicAgentSnapshot,
    DynamicAgentVisuals, DynamicWorldSnapshot, MigratingAgent, NullPersistence,
    PersistenceAdmissionSession, PersistenceBatch, PersistenceCommitAuthority,
    PersistenceSessionError, ScientificStateError, ScriptBotsConfig, SelectionState, Tick,
    TickSummary, WorldDigestV1, WorldState, WorldStepTrace, WorldStepTracer, apply_control_command,
    rng_domains::IslandId,
    visual::{LocatedWorldVisualEvent, WorldVisualEvent},
};
use serde::{Deserialize, Deserializer, Serialize};
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    mem::size_of,
    rc::Rc,
    sync::Arc,
};
use thiserror::Error;

const SPEED_SCALE: u128 = 1_000_000;
const DEFAULT_TICK_PERIOD_NANOS: u64 = 16_666_667;
const DEFAULT_COMMAND_CAPACITY: usize = 32;
const DEFAULT_ARCHIVED_COMMAND_CAPACITY: usize = 4_096;
const DEFAULT_MAX_AUTOMATIC_STEPS: usize = 8;
const DEFAULT_SNAPSHOT_INTERVAL_TICKS: u64 = 1;
const DEFAULT_PROTOCOL_EVENT_CAPACITY: usize = 256;
const DEFAULT_SCIENTIFIC_EVENT_CAPACITY: usize = 64;
const DEFAULT_VOLATILE_EVENT_HISTORY_CAPACITY: usize = 512;
const RECEIPT_POLL_LIMIT: usize = 4_096;
const LIFECYCLE_COMMAND_NAMESPACE: u64 = u64::MAX;

/// Maximum retained scientific command entries plus their owned payload allocations.
///
/// The history also obeys `HostCoreOptions::archived_command_capacity`. Container spare
/// slots are separate from this payload accounting and remain bounded by that entry limit.
pub const MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES: usize = 1024 * 1024;

/// Full owner checkpoint schema; distinct from the science-only core schema.
pub const HOST_CHECKPOINT_V1_SCHEMA: &str = "scriptbots.host-checkpoint.v1";
/// Canonical envelope revision for [`HostCheckpointV1`].
///
/// Revision 6 requires the immutable publication's exact automatic-pause reason and
/// validates it against the retained owner latch. Revision 5 artifacts are refused;
/// the scientific world-checkpoint format and remote binary frames are unchanged.
pub const HOST_CHECKPOINT_V1_CODEC_VERSION: u16 = 6;
/// Actual envelope, payload and corruption-checksum codecs.
pub const HOST_CHECKPOINT_V1_CODEC: &str = "postcard-envelope+json+blake3-v1";
/// Fixed resource ceiling for a complete encoded host artifact.
pub const MAX_HOST_CHECKPOINT_BYTES: usize = 256 * 1024 * 1024;
const MAX_HOST_CHECKPOINT_ENTRIES: usize = 65_536;
const VOLATILE_HOST_CHECKPOINT_MAGIC: &[u8] = b"SBVHCHK1";
/// Encoded-byte ceiling for a paired owner and volatile-journal checkpoint.
pub const MAX_VOLATILE_HOST_CHECKPOINT_BYTES: usize = MAX_HOST_CHECKPOINT_BYTES;

/// Actual owner sequence cut, compared with a continued journal adapter's observed prefix.
///
/// These data do not attest a file's durability by themselves. Capture records the existing
/// adapter's commitment requirement; storage must independently observe that exact prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostJournalCutV1 {
    /// Original host session, retained during continuation.
    pub session_id: HostSessionId,
    /// Last owner-allocated journal sequence, including command-only work at the same tick.
    pub last_journal_sequence: u64,
    /// Last canonical scientific-event sequence.
    pub last_scientific_event_sequence: u64,
    /// Existing journal commitment threshold; restore cannot weaken it.
    pub commitment_requirement: ShutdownCommitRequirement,
}

/// One retained journal batch consumed by paused owner recovery, in original order.
///
/// Scheduled records precede the command that requested science even though that
/// command was admitted before their application. The replay driver preserves that
/// ordering by letting the owner's existing schedule barrier execute the statements.
#[derive(Debug, Clone, PartialEq)]
pub enum HostCheckpointTailRecordV1 {
    /// Original command identity, admission boundary and terminal application.
    Command(CommandLifecycleEvidence),
    /// Original scheduled statement and observed application at its due boundary.
    ScheduledPatch(ScheduledPatchEvidence),
}

/// Science checkpoint and the owner observations captured at that same boundary.
/// This does not attest storage durability or contain a replay input history.
#[derive(Debug, Clone)]
pub struct WorldCheckpointCut {
    /// Independently restorable core science state.
    pub checkpoint: scriptbots_core::WorldCheckpointV1,
    /// Owner whose monotonic scientific revision accompanies the checkpoint.
    pub session_id: HostSessionId,
    /// Actual owner revision, including science-changing commands between ticks.
    pub scientific_revision: ScientificRevision,
    /// Actual configuration revision; config edits use a distinct revision domain.
    pub config_revision: ConfigRevision,
    /// Actual owner cadence; the independent science checkpoint normalizes this to zero.
    pub persistence_interval: u32,
    /// Total declared schedule inputs, including completed entries; an empty queue is zero.
    pub scheduled_input_count: u64,
}

/// Atomic read-only scientific anchor; capturing it never requests a persistence flush.
#[derive(Debug, Clone)]
pub struct WorldDigestCut {
    /// Full scientific digest, including its actual completed tick.
    pub digest: WorldDigestV1,
    /// Owner session bound to this digest.
    pub session_id: HostSessionId,
    /// Scientific revision at the digest boundary.
    pub scientific_revision: ScientificRevision,
    /// Configuration revision at the digest boundary.
    pub config_revision: ConfigRevision,
    /// Total declared schedule inputs, including completed entries; an empty queue is zero.
    pub scheduled_input_count: u64,
    /// Bounded successful scientific-command observations from this live owner.
    /// This is volatile application evidence, not journal durability or a complete history.
    pub scientific_commands: Vec<AppliedScientificCommand>,
}

/// One successfully applied spawn, crossover, mutation-rate or intervention command.
///
/// Only the owner constructs these observations, after the common core applier succeeds.
/// Retention shares `HostCoreOptions::archived_command_capacity` and obeys
/// [`MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES`]. Oversized commands still apply but leave an
/// observable revision gap in this history; consumers must prove interval completeness.
/// Full owner checkpoints preserve these retained observations, including any gaps;
/// they cannot recover discarded input evidence. Intervention application queues its
/// actual effect for the next science tick, preserving the ordinary core command semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedScientificCommand {
    command_id: CommandId,
    admission_sequence: AdmissionSequence,
    boundary: AppliedCommand,
    command: ControlCommand,
}

impl AppliedScientificCommand {
    /// Actual tick and revisions after the command applied.
    #[must_use]
    pub const fn boundary(&self) -> AppliedCommand {
        self.boundary
    }

    /// Exact bounded command passed to the scientific core.
    #[must_use]
    pub const fn command(&self) -> &ControlCommand {
        &self.command
    }

    fn retained_bytes(&self) -> usize {
        scientific_command_retained_bytes(&self.command)
            .expect("only supported scientific commands enter this history")
    }
}

fn scientific_command_retained_bytes(command: &ControlCommand) -> Option<usize> {
    scientific_command_owned_bytes(command, true)
}

fn scientific_command_owned_bytes(
    command: &ControlCommand,
    include_spare_capacity: bool,
) -> Option<usize> {
    let allocation = |length: usize, capacity: usize| {
        if include_spare_capacity {
            capacity
        } else {
            length
        }
    };
    let heap = match command {
        ControlCommand::AdjustAgentMutationRates { .. }
        | ControlCommand::SpawnAgent { .. }
        | ControlCommand::SpawnCrossover { .. } => 0,
        ControlCommand::Intervention(command) => {
            use scriptbots_core::{CellId, CellSelector, Intervention, InterventionCommand};
            let selector = match &command.intervention {
                Intervention::SpawnFromArchive { selector, .. } => match selector {
                    CellSelector::AxisRange(axes) => allocation(axes.len(), axes.capacity())
                        .saturating_mul(size_of::<(usize, f32, f32)>()),
                    CellSelector::Explicit(cells) => allocation(cells.len(), cells.capacity())
                        .saturating_mul(size_of::<CellId>()),
                    CellSelector::All | CellSelector::TopKByQuality(_) => 0,
                },
                Intervention::Drought { .. }
                | Intervention::Embargo { .. }
                | Intervention::Bloom { .. }
                | Intervention::Meteor { .. }
                | Intervention::PaintTerrain { .. }
                | Intervention::InjectCohort { .. }
                | Intervention::SetClosedWorld { .. } => 0,
            };
            size_of::<InterventionCommand>()
                .saturating_add(allocation(command.actor.len(), command.actor.capacity()))
                .saturating_add(selector)
        }
        _ => return None,
    };
    Some(size_of::<AppliedScientificCommand>().saturating_add(heap))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScientificCommandCheckpointV1 {
    command_id: CommandId,
    admission_sequence: AdmissionSequence,
    boundary: AppliedCommand,
    command: ControlCommand,
}

fn scientific_checkpoint_history_bytes(
    history: &[ScientificCommandCheckpointV1],
    capacity: usize,
    include_spare_capacity: bool,
) -> Result<usize, HostCheckpointError> {
    if history.len() > capacity || history.len() > MAX_HOST_CHECKPOINT_ENTRIES {
        return Err(checkpoint_error(
            "scientific_commands.capacity",
            "retained scientific command history exceeds entry bound",
        ));
    }
    history.iter().try_fold(0_usize, |total, entry| {
        let bytes = scientific_command_owned_bytes(&entry.command, include_spare_capacity)
            .ok_or_else(|| {
                checkpoint_error(
                    "scientific_commands.command",
                    "unsupported retained scientific command",
                )
            })?;
        total
            .checked_add(bytes)
            .filter(|total| *total <= MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES)
            .ok_or_else(|| {
                checkpoint_error(
                    "scientific_commands.bytes",
                    "retained scientific command payloads exceed byte bound",
                )
            })
    })
}

/// Capture, wire or continued-owner reconstruction refusal.
#[derive(Debug, Error)]
pub enum HostCheckpointError {
    /// Existing owner work must settle before capture can observe a complete cut.
    #[error("host checkpoint is awaiting {reason:?}")]
    Busy {
        /// Actual unresolved owner boundary, retained rather than discarded.
        reason: HostCheckpointBusy,
    },
    /// A bounded wire, version, identity, state or quiescence contract was violated.
    #[error("host checkpoint refusal at `{path}`: {detail}")]
    Contract {
        /// Exact boundary that refused the operation.
        path: &'static str,
        /// Observed failure, including the original codec or adapter cause.
        detail: String,
    },
    /// The existing science checkpoint contract refused capture or restoration.
    #[error(transparent)]
    World(#[from] scriptbots_core::WorldCheckpointError),
    /// A runtime boundary refused the operation.
    #[error(transparent)]
    Host(#[from] HostAccessError),
    /// A world/session binding or owner constructor refused reconstruction.
    #[error(transparent)]
    Build(#[from] HostCoreBuildError),
}

/// Existing resumable owner work that temporarily prevents a full capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostCheckpointBusy {
    /// An exact scientific persistence batch has not been acknowledged.
    ScienceAdmission,
    /// Admitted commands or a retained command-authority lookup are unresolved.
    Commands,
    /// Ordered command lifecycle audit work has not settled.
    Audit,
    /// A journal handoff, commitment or retained batch is unresolved.
    Journal,
    /// A scientific-event retention boundary is pressured.
    Events,
    /// A scheduled owner action has not crossed its journal boundary.
    Schedule,
}

impl HostCheckpointError {
    /// Whether existing owner driving or the existing final science flush can settle this cut.
    #[must_use]
    pub const fn is_retryable_quiescence(&self) -> bool {
        matches!(
            self,
            Self::Busy { .. }
                | Self::World(
                    scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                        | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
                )
        )
    }
}

fn checkpoint_error(path: &'static str, detail: impl Into<String>) -> HostCheckpointError {
    HostCheckpointError::Contract {
        path,
        detail: detail.into(),
    }
}

/// Validated versioned owner artifact with a separate, independently decoded science payload.
///
/// Neither executable adapters nor database ownership are serialized. Use a caller-prepared
/// registry, persistence session, journal continuation and schedule resolver for restoration.
#[derive(Debug, Clone)]
pub struct HostCheckpointV1 {
    state: HostCheckpointStateV1,
    world: scriptbots_core::WorldCheckpointV1,
}

/// A full owner cut paired with the actual settled volatile adapter's retained history.
///
/// Encoding does not itself persist anything. The caller must atomically persist the complete
/// artifact before claiming crash recovery. Journal receipts remain `CommittedVolatile`;
/// a restored adapter does not advertise file-backed event or command authority.
#[derive(Debug, Clone)]
pub struct VolatileHostCheckpointV1 {
    host: HostCheckpointV1,
    journal: VolatileJournalCheckpointV1,
}

impl VolatileHostCheckpointV1 {
    /// Independently validated owner and science portion of this joint cut.
    #[must_use]
    pub const fn host_checkpoint(&self) -> &HostCheckpointV1 {
        &self.host
    }

    fn validate(&self) -> Result<(), HostCheckpointError> {
        self.host.validate()?;
        self.journal.validate()?;
        if self.host.journal_cut() != self.journal.cut {
            return Err(checkpoint_error(
                "volatile_pair.cut",
                "owner and actual adapter cuts differ",
            ));
        }
        let retained: HashMap<_, _> = self
            .journal
            .scientific_entries
            .iter()
            .map(|entry| (entry.sequence, entry))
            .collect();
        for entry in &self.host.state.events.entries {
            if let Some(archived) = retained.get(&entry.event.sequence)
                && (archived.batch_id != entry.event.batch_id
                    || archived.applied.tick != entry.event.tick
                    || archived.applied.revisions != entry.event.revisions
                    || archived.boundary.as_ref() != entry.event.boundary.as_ref())
            {
                return Err(checkpoint_error(
                    "volatile_pair.history",
                    "owner and adapter disagree on retained scientific evidence",
                ));
            }
        }
        Ok(())
    }

    /// Encode both components with fixed-width lengths and a checksum over their full framing.
    pub fn encode(&self) -> Result<Vec<u8>, HostCheckpointError> {
        self.validate()?;
        let host = self.host.encode()?;
        let journal = serde_json::to_vec(&self.journal)
            .map_err(|error| checkpoint_error("volatile_pair.encode", error.to_string()))?;
        let header_bytes = VOLATILE_HOST_CHECKPOINT_MAGIC.len() + size_of::<[u64; 2]>();
        let length = header_bytes
            .checked_add(host.len())
            .and_then(|length| length.checked_add(journal.len()))
            .and_then(|length| length.checked_add(blake3::OUT_LEN))
            .filter(|length| *length <= MAX_VOLATILE_HOST_CHECKPOINT_BYTES)
            .ok_or_else(|| {
                checkpoint_error("volatile_pair.size", "joint artifact exceeds bound")
            })?;
        let mut encoded = Vec::with_capacity(length);
        encoded.extend_from_slice(VOLATILE_HOST_CHECKPOINT_MAGIC);
        for component in [&host, &journal] {
            let bytes = u64::try_from(component.len())
                .map_err(|error| checkpoint_error("volatile_pair.size", error.to_string()))?;
            encoded.extend_from_slice(&bytes.to_le_bytes());
        }
        encoded.extend_from_slice(&host);
        encoded.extend_from_slice(&journal);
        let digest = *blake3::hash(&encoded).as_bytes();
        encoded.extend_from_slice(&digest);
        Ok(encoded)
    }

    /// Decode bounded slices before allocating either component; reject stale or corrupt framing.
    pub fn decode(encoded: &[u8]) -> Result<Self, HostCheckpointError> {
        let header_bytes = VOLATILE_HOST_CHECKPOINT_MAGIC.len() + size_of::<[u64; 2]>();
        if encoded.len() > MAX_VOLATILE_HOST_CHECKPOINT_BYTES
            || encoded.len() < header_bytes + blake3::OUT_LEN
            || !encoded.starts_with(VOLATILE_HOST_CHECKPOINT_MAGIC)
        {
            return Err(checkpoint_error(
                "volatile_pair.wire",
                "invalid joint artifact framing",
            ));
        }
        let payload_end = encoded.len() - blake3::OUT_LEN;
        if blake3::hash(&encoded[..payload_end]).as_bytes() != &encoded[payload_end..] {
            return Err(checkpoint_error(
                "volatile_pair.hash",
                "joint artifact checksum differs",
            ));
        }
        let mut lengths = [0_usize; 2];
        for (length, bytes) in lengths.iter_mut().zip(
            encoded[VOLATILE_HOST_CHECKPOINT_MAGIC.len()..header_bytes]
                .as_chunks::<{ size_of::<u64>() }>()
                .0,
        ) {
            *length = usize::try_from(u64::from_le_bytes(*bytes))
                .map_err(|error| checkpoint_error("volatile_pair.size", error.to_string()))?;
        }
        let host_end = header_bytes
            .checked_add(lengths[0])
            .filter(|end| *end <= payload_end)
            .ok_or_else(|| checkpoint_error("volatile_pair.size", "host length exceeds wire"))?;
        if host_end.checked_add(lengths[1]) != Some(payload_end) {
            return Err(checkpoint_error(
                "volatile_pair.size",
                "journal length differs from wire",
            ));
        }
        let host = HostCheckpointV1::decode(&encoded[header_bytes..host_end])?;
        let journal = serde_json::from_slice(&encoded[host_end..payload_end])
            .map_err(|error| checkpoint_error("volatile_pair.decode", error.to_string()))?;
        let checkpoint = Self { host, journal };
        checkpoint.validate()?;
        if checkpoint.encode()? != encoded {
            return Err(checkpoint_error(
                "volatile_pair.canonical",
                "noncanonical joint artifact",
            ));
        }
        Ok(checkpoint)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostCheckpointStateV1 {
    world_bytes: Vec<u8>,
    continuity: scriptbots_core::WorldHostCheckpointV1,
    cut: HostJournalCutV1,
    persistence_last_admitted_tick: Option<Tick>,
    options: HostCoreOptions,
    revisions: HostRevisions,
    playback: PlaybackSnapshot,
    health: HostHealth,
    cadence_credit: u128,
    clock_initialized: bool,
    next_snapshot: SnapshotRevision,
    last_published_scientific: ScientificRevision,
    snapshot: RenderSnapshot,
    next_lifecycle_command_sequence: u64,
    next_admission: AdmissionSequence,
    next_protocol_event: ProtocolEventSequence,
    next_audit_order: u64,
    commands: Vec<CommandAuthority>,
    archived: Vec<ArchivedIdempotency>,
    scientific_commands: Vec<ScientificCommandCheckpointV1>,
    last_applied: Option<(AdmissionSequence, CommandId)>,
    visible_boundary: AppliedCommand,
    latest_completed_summary: Option<TickSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_pause: Option<AutoPauseRule>,
    step_traces: Vec<WorldStepTrace>,
    protocol_events: Vec<HostEvent>,
    events: super::EventHubCheckpointV1,
    schedule: Option<Vec<ScheduledConfigPatch>>,
    // The owner cursor survives eviction from its bounded publication history.
    completed_schedule_sequence: Option<u64>,
    scheduled_patches: Vec<ScheduledPatchStatus>,
    last_arrival: Option<MigrationArrival>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostCheckpointWireV1 {
    schema: String,
    codec_version: u16,
    codec: String,
    #[serde(deserialize_with = "deserialize_host_checkpoint_payload")]
    payload: Vec<u8>,
    payload_blake3: [u8; blake3::OUT_LEN],
}

fn deserialize_host_checkpoint_payload<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    struct PayloadVisitor;
    impl<'de> serde::de::Visitor<'de> for PayloadVisitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a bounded host checkpoint payload")
        }

        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let hint = sequence.size_hint().unwrap_or(0);
            if hint > MAX_HOST_CHECKPOINT_BYTES {
                return Err(serde::de::Error::custom(
                    "host checkpoint payload exceeds bound",
                ));
            }
            let mut bytes = Vec::with_capacity(hint.min(1024 * 1024));
            while let Some(byte) = sequence.next_element()? {
                if bytes.len() == MAX_HOST_CHECKPOINT_BYTES {
                    return Err(serde::de::Error::custom(
                        "host checkpoint payload exceeds bound",
                    ));
                }
                bytes.push(byte);
            }
            Ok(bytes)
        }
    }
    deserializer.deserialize_seq(PayloadVisitor)
}

impl HostCheckpointV1 {
    /// Completed scientific tick of the independently validated core payload.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.world.tick()
    }

    /// Original session identity; a continuation does not mint a new session.
    #[must_use]
    pub const fn session_id(&self) -> HostSessionId {
        self.state.cut.session_id
    }

    /// Existing science-only payload for scientific replay consumers.
    #[must_use]
    pub const fn world_checkpoint(&self) -> &scriptbots_core::WorldCheckpointV1 {
        &self.world
    }

    /// Exact owner cut, including same-tick control and audit journal work.
    #[must_use]
    pub const fn journal_cut(&self) -> HostJournalCutV1 {
        self.state.cut
    }

    /// Last scientific batch actually acknowledged by the owner's persistence session.
    #[must_use]
    pub const fn persistence_last_admitted_tick(&self) -> Option<Tick> {
        self.state.persistence_last_admitted_tick
    }

    /// Whether the owner had an installed schedule, including an exhausted queue.
    #[must_use]
    pub const fn has_schedule(&self) -> bool {
        self.state.schedule.is_some()
    }

    /// Exact pending suffix of the installed schedule, in execution order.
    ///
    /// `None` means no schedule was installed; `Some(&[])` preserves the identity of
    /// an installed empty or exhausted schedule. The statements remain owned by this cut.
    #[must_use]
    pub fn remaining_schedule(&self) -> Option<&[ScheduledConfigPatch]> {
        self.state.schedule.as_deref()
    }

    /// Last completed schedule sequence, independently of retained outcome history.
    ///
    /// `None` means no schedule was installed. An installed schedule starts at `Some(0)`;
    /// eviction from [`Self::scheduled_patch_history`] never moves this cursor backward.
    #[must_use]
    pub const fn completed_schedule_sequence(&self) -> Option<u64> {
        self.state.completed_schedule_sequence
    }

    /// Bounded chronological suffix of completed schedule outcomes and journal observations.
    ///
    /// This is not necessarily the complete applied prefix. Consumers that require every
    /// completed input must compare its length with [`Self::completed_schedule_sequence`].
    /// Each retained receipt satisfies this cut's own journal commitment requirement;
    /// a volatile receipt does not establish file-backed durability.
    #[must_use]
    pub fn scheduled_patch_history(&self) -> &[ScheduledPatchStatus] {
        &self.state.scheduled_patches
    }

    /// Configured retention bound for completed schedule outcomes at this owner cut.
    #[must_use]
    pub const fn scheduled_patch_history_capacity(&self) -> usize {
        self.state.options.archived_command_capacity
    }

    /// Raw recording and control configuration retained by the full host boundary.
    #[must_use]
    pub const fn config(&self) -> &ScriptBotsConfig {
        self.state.continuity.config()
    }

    /// Actual configuration revision retained at the owner cut.
    #[must_use]
    pub const fn config_revision(&self) -> ConfigRevision {
        self.state.revisions.config
    }

    /// Actual scientific revision retained at the same atomic owner cut.
    #[must_use]
    pub const fn scientific_revision(&self) -> ScientificRevision {
        self.state.revisions.scientific
    }

    /// Whether the science component can be retained without losing companion state.
    ///
    /// Checking the component alone cannot detect history retained after its feature
    /// was disabled. Catalogs use this paired check before choosing the raw format.
    pub fn validate_standalone_projection(
        &self,
    ) -> Result<(), scriptbots_core::WorldCheckpointError> {
        self.state
            .continuity
            .validate_standalone_projection(&self.world)
    }

    /// Actual playback state retained at the owner cut.
    #[must_use]
    pub const fn playback(&self) -> PlaybackSnapshot {
        self.state.playback
    }

    /// A nonzero frontend namespace unused by the retained command authority.
    ///
    /// Rejections and archived receipts reserve identities just like applied commands.
    /// The last applied command is also retained independently of the bounded authority
    /// maps, and the host's lifecycle namespace is never available to a frontend.
    /// This observes the captured owner only: it does not reserve the namespace for
    /// concurrent clients or inspect additional history in an external durable journal.
    #[must_use]
    pub fn available_client_namespace(&self) -> Option<u64> {
        let occupied = self
            .state
            .commands
            .iter()
            .map(|entry| entry.status.command_id())
            .chain(
                self.state
                    .archived
                    .iter()
                    .map(|entry| entry.status.command_id()),
            )
            .chain(self.state.last_applied.map(|(_, id)| id))
            .map(CommandId::client_namespace)
            .collect::<HashSet<_>>();
        (1..LIFECYCLE_COMMAND_NAMESPACE).find(|namespace| !occupied.contains(namespace))
    }

    /// Bind an exclusive caller's next command identity to the retained owner authority.
    pub(crate) fn matches_exclusive_command_cursor(&self, namespace: u64, next: u64) -> bool {
        if next == 0 || self.state.next_admission.get() != next {
            return false;
        }
        let previous = next - 1;
        self.state.last_applied.map(|(_, id)| id)
            == (previous != 0).then(|| CommandId::from_client_sequence(namespace, previous))
            && self
                .state
                .commands
                .iter()
                .map(|entry| entry.status.command_id())
                .chain(
                    self.state
                        .archived
                        .iter()
                        .map(|entry| entry.status.command_id()),
                )
                .all(|id| id.client_namespace() == namespace)
    }

    /// Bounded chronological traces collected by the actual owner science steps.
    ///
    /// A consumer must validate each trace and refuse error captures before treating it as
    /// stage-equivalence evidence. Empty history is the default, uninstrumented owner policy.
    #[must_use]
    pub fn step_traces(&self) -> &[WorldStepTrace] {
        &self.state.step_traces
    }

    /// Reconstruct the world with caller-prepared executable brain adapters and no bound sink.
    pub fn restore_world(
        &self,
        registry: scriptbots_core::BrainRegistry,
    ) -> Result<WorldState, HostCheckpointError> {
        self.validate()?;
        Ok(WorldState::restore_host_checkpoint_v1(
            &self.world,
            &self.state.continuity,
            registry,
        )?)
    }

    /// Restore complete science for detached inspection with persistence disabled.
    ///
    /// This projection cannot continue the captured owner or its storage session.
    pub fn restore_science_projection(
        &self,
        registry: scriptbots_core::BrainRegistry,
    ) -> Result<WorldState, HostCheckpointError> {
        self.validate()?;
        Ok(WorldState::restore_host_science_projection_v1(
            &self.world,
            &self.state.continuity,
            registry,
        )?)
    }

    /// Encode the canonical versioned envelope with a payload corruption checksum.
    pub fn encode(&self) -> Result<Vec<u8>, HostCheckpointError> {
        self.validate()?;
        let payload = serde_json::to_vec(&self.state)
            .map_err(|error| checkpoint_error("payload.encode", error.to_string()))?;
        if payload.len() > MAX_HOST_CHECKPOINT_BYTES {
            return Err(checkpoint_error(
                "payload.size",
                "host payload exceeds fixed bound",
            ));
        }
        let wire = HostCheckpointWireV1 {
            schema: HOST_CHECKPOINT_V1_SCHEMA.to_owned(),
            codec_version: HOST_CHECKPOINT_V1_CODEC_VERSION,
            codec: HOST_CHECKPOINT_V1_CODEC.to_owned(),
            payload_blake3: *blake3::hash(&payload).as_bytes(),
            payload,
        };
        let bytes = postcard::to_allocvec(&wire)
            .map_err(|error| checkpoint_error("wire.encode", error.to_string()))?;
        if bytes.len() > MAX_HOST_CHECKPOINT_BYTES {
            return Err(checkpoint_error(
                "wire.size",
                "host wire exceeds fixed bound",
            ));
        }
        Ok(bytes)
    }

    /// Decode, checksum, canonicalize and validate both the owner and science layers.
    pub fn decode(bytes: &[u8]) -> Result<Self, HostCheckpointError> {
        if bytes.len() > MAX_HOST_CHECKPOINT_BYTES {
            return Err(checkpoint_error(
                "wire.size",
                "host wire exceeds fixed bound",
            ));
        }
        let (wire, remainder): (HostCheckpointWireV1, _) = postcard::take_from_bytes(bytes)
            .map_err(|error| checkpoint_error("wire.decode", error.to_string()))?;
        if !remainder.is_empty() {
            return Err(checkpoint_error(
                "wire.trailing",
                "unconsumed envelope bytes",
            ));
        }
        if wire.schema != HOST_CHECKPOINT_V1_SCHEMA
            || wire.codec_version != HOST_CHECKPOINT_V1_CODEC_VERSION
            || wire.codec != HOST_CHECKPOINT_V1_CODEC
        {
            return Err(checkpoint_error(
                "wire.version",
                "foreign schema or codec revision",
            ));
        }
        if *blake3::hash(&wire.payload).as_bytes() != wire.payload_blake3 {
            return Err(checkpoint_error("payload.hash", "payload BLAKE3 mismatch"));
        }
        let mut state: HostCheckpointStateV1 = serde_json::from_slice(&wire.payload)
            .map_err(|error| checkpoint_error("payload.decode", error.to_string()))?;
        // Refuse oversized content before copying it. JSON's growing String/Vec decoder
        // can retain more spare capacity than the exact clones kept by the live owner.
        // Normalize those allocations before checking the actual retained-byte ceiling.
        scientific_checkpoint_history_bytes(
            &state.scientific_commands,
            state.options.archived_command_capacity,
            false,
        )?;
        state.scientific_commands = state
            .scientific_commands
            .into_iter()
            .map(|entry| ScientificCommandCheckpointV1 {
                command: entry.command.clone(),
                ..entry
            })
            .collect();
        let world = scriptbots_core::WorldCheckpointV1::decode(&state.world_bytes)?;
        let checkpoint = Self { state, world };
        checkpoint.validate()?;
        if checkpoint.encode()? != bytes {
            return Err(checkpoint_error(
                "wire.canonical",
                "noncanonical owner envelope or payload",
            ));
        }
        Ok(checkpoint)
    }

    fn validate(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        validate_options(state.options)?;
        if state
            .options
            .stop_at_tick
            .is_some_and(|limit| self.tick() > limit)
        {
            return Err(checkpoint_error(
                "options.stop_at_tick",
                "checkpoint science is beyond its terminal world tick",
            ));
        }
        for capacity in [
            state.options.command_capacity,
            state.options.archived_command_capacity,
            state.options.protocol_event_capacity,
            state.options.scientific_event_capacity,
            state.options.genesis_origin_capacity,
            state.options.volatile_event_history_capacity,
        ] {
            if capacity > MAX_HOST_CHECKPOINT_ENTRIES {
                return Err(checkpoint_error(
                    "options.capacity",
                    "owner capacity exceeds checkpoint bound",
                ));
            }
        }
        state.continuity.validate(&self.world)?;
        let sealed_current_tick = state.continuity.persistence_boundary_status()
            == (scriptbots_core::PersistenceBoundaryStatus::Sealed { tick: self.tick() });
        if sealed_current_tick != (state.persistence_last_admitted_tick == Some(self.tick())) {
            return Err(checkpoint_error(
                "persistence.boundary",
                "sealed boundary and owner admission cursor disagree",
            ));
        }
        self.validate_owner_counters()?;
        self.validate_auto_pause_reason()?;
        self.validate_command_history()?;
        self.validate_scientific_command_history()?;
        self.validate_schedule()?;
        self.validate_step_traces()?;
        state.events.validate(
            state.cut,
            self.tick(),
            state.options.scientific_event_capacity,
            state.options.genesis_origin_capacity,
        )?;
        Ok(())
    }

    fn validate_step_traces(&self) -> Result<(), HostCheckpointError> {
        let traces = &self.state.step_traces;
        if traces.len() > self.state.options.trace_history_capacity
            || traces.iter().any(|trace| trace.tick > self.tick())
            || traces
                .windows(2)
                .any(|pair| pair[0].tick.0.checked_add(1) != Some(pair[1].tick.0))
            || traces.last().is_some_and(|trace| trace.tick != self.tick())
        {
            return Err(checkpoint_error(
                "traces.history",
                "incoherent retained trace prefix",
            ));
        }
        for trace in traces {
            trace
                .validate_contract()
                .map_err(|error| checkpoint_error("traces.contract", error.to_string()))?;
        }
        Ok(())
    }

    fn validate_owner_counters(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        // A bound, untouched journal has a real empty prefix. It cannot prove
        // completed commands, scheduled work or scientific events from this owner.
        if state.cut.last_journal_sequence == 0
            && (state.revisions.control.get() != 0
                || state.revisions.scientific.get() != self.tick().0
                || state.next_admission.get() != 1
                || state.next_protocol_event.get() != 1
                || state.next_audit_order != 1
                || state.next_lifecycle_command_sequence != state.cut.session_id.get()
                || !state.commands.is_empty()
                || !state.archived.is_empty()
                || !state.scientific_commands.is_empty()
                || state.last_applied.is_some()
                || !state.protocol_events.is_empty()
                || !state.step_traces.is_empty()
                || state
                    .completed_schedule_sequence
                    .is_some_and(|sequence| sequence != 0)
                || !state.scheduled_patches.is_empty()
                || state.last_arrival.is_some())
        {
            return Err(checkpoint_error(
                "journal.empty_prefix",
                "empty journal prefix cannot carry completed owner work",
            ));
        }
        if state.cut.last_journal_sequence == u64::MAX
            || state.cut.last_scientific_event_sequence > state.cut.last_journal_sequence
            || state.next_admission.get() == 0
            || state.next_protocol_event.get() == 0
            || state.next_audit_order == 0
            || state.next_lifecycle_command_sequence < state.cut.session_id.get()
            || state.revisions.scientific.get() < self.tick().0
            || state.revisions.config.get() != state.continuity.config_revision()
            || state
                .persistence_last_admitted_tick
                .is_some_and(|tick| tick > self.tick())
            || (!state.clock_initialized && state.cadence_credit != 0)
            || !state.playback.speed_multiplier.is_finite()
            || state.playback.speed_multiplier < 0.0
            || state.snapshot.session_id != self.session_id()
            || state.snapshot.revision.checked_next() != Some(state.next_snapshot)
            || state.snapshot.revisions.scientific != state.last_published_scientific
            || state.snapshot.revisions.scientific > state.revisions.scientific
            || state.snapshot.world.tick > self.tick().0
            || state.snapshot.revisions.control != state.revisions.control
            || state.snapshot.revisions.config != state.revisions.config
            || state.snapshot.playback != state.playback
            || state.auto_pause.is_some_and(|rule| {
                !state.playback.paused
                    || !state
                        .latest_completed_summary
                        .as_ref()
                        .is_some_and(|summary| rule.matches(summary))
            })
            || state.snapshot.config.as_ref() != state.continuity.config()
            || !matches!(
                state.health,
                HostHealth::Healthy | HostHealth::Blocked(HostBlocker::PlaybackPaused)
            )
            || state.snapshot.lifecycle != HostLifecycle::Running
            || !matches!(
                state.snapshot.health,
                HostHealth::Healthy | HostHealth::Blocked(HostBlocker::PlaybackPaused)
            )
            || state.snapshot.command_queue_depth != 0
            || state.snapshot.last_applied_command != state.last_applied.map(|(_, id)| id)
            || state.protocol_events.len() > state.options.protocol_event_capacity
            || state.protocol_events.iter().any(|event| {
                event.session_id != self.session_id()
                    || event.sequence.get() == 0
                    || event.sequence >= state.next_protocol_event
                    || event.tick > self.tick()
            })
            || state
                .protocol_events
                .windows(2)
                .any(|pair| pair[0].sequence.checked_next() != Some(pair[1].sequence))
            || state
                .last_arrival
                .is_some_and(|arrival| arrival.tick > self.tick())
            || state.visible_boundary.tick != self.tick()
            || state.visible_boundary.revisions != state.revisions
            || state
                .latest_completed_summary
                .as_ref()
                .is_some_and(|summary| summary.tick != self.tick())
            || state.cadence_credit >= u128::from(state.options.tick_period_nanos) * SPEED_SCALE
        {
            return Err(checkpoint_error(
                "owner.counters",
                "incoherent owner revision, publication or sequence",
            ));
        }
        Ok(())
    }

    fn validate_auto_pause_reason(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        let expected = if state.snapshot.completed_summary == state.latest_completed_summary {
            published_auto_pause_reason(
                state.auto_pause,
                state.snapshot.playback,
                state.snapshot.world.tick,
                state.snapshot.completed_summary.as_ref(),
            )
        } else {
            None
        };
        if state.snapshot.auto_pause_reason != expected {
            return Err(checkpoint_error(
                "owner.auto_pause_reason",
                "publication reason differs from its retained stopped boundary",
            ));
        }
        Ok(())
    }

    fn validate_command_history(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        if state.commands.len() > state.options.command_capacity.saturating_mul(2)
            || state.archived.len() > state.options.archived_command_capacity
        {
            return Err(checkpoint_error(
                "commands.capacity",
                "retained command history exceeds bound",
            ));
        }
        let mut ids = HashSet::new();
        for authority in &state.commands {
            let envelope = authority.envelope.as_ref().ok_or_else(|| {
                checkpoint_error("commands.envelope", "live authority lost its envelope")
            })?;
            if envelope.command_id != authority.status.command_id()
                || command_envelope_digest(envelope)? != authority.envelope_digest
                || authority.pending_audit_order.is_some()
                || (matches!(envelope.command, HostCommand::Shutdown)
                    && matches!(authority.status.application(), ApplicationState::Applied(_)))
            {
                return Err(checkpoint_error(
                    "commands.identity",
                    "wrong identity or unfinished audit",
                ));
            }
            authority
                .lifecycle_evidence()?
                .validate()
                .map_err(|error| checkpoint_error("commands.lifecycle", error.to_string()))?;
            for boundary in [authority.initial_boundary, authority.application_boundary] {
                if boundary.tick > self.tick()
                    || boundary.revisions.control > state.revisions.control
                    || boundary.revisions.config > state.revisions.config
                    || boundary.revisions.scientific > state.revisions.scientific
                {
                    return Err(checkpoint_error(
                        "commands.boundary",
                        "command boundary exceeds owner cut",
                    ));
                }
            }
            self.validate_terminal_status(&authority.status)?;
            if !ids.insert(authority.status.command_id()) {
                return Err(checkpoint_error(
                    "commands.duplicate",
                    "duplicate command authority",
                ));
            }
        }
        for archived in &state.archived {
            self.validate_terminal_status(&archived.status)?;
            if !ids.insert(archived.status.command_id()) {
                return Err(checkpoint_error(
                    "commands.duplicate",
                    "duplicate archived identity",
                ));
            }
        }
        if state
            .last_applied
            .is_some_and(|(sequence, _)| sequence.get() == 0 || sequence >= state.next_admission)
        {
            return Err(checkpoint_error(
                "commands.last_applied",
                "last admission exceeds captured cut",
            ));
        }
        Ok(())
    }

    fn validate_scientific_command_history(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        scientific_checkpoint_history_bytes(
            &state.scientific_commands,
            state.options.archived_command_capacity,
            true,
        )?;
        let statuses: HashMap<_, _> = state
            .commands
            .iter()
            .map(|authority| &authority.status)
            .chain(state.archived.iter().map(|archived| &archived.status))
            .filter_map(|status| {
                status
                    .admission_sequence()
                    .map(|sequence| (sequence, status))
            })
            .collect();
        let envelopes: HashMap<_, _> = state
            .commands
            .iter()
            .filter_map(|authority| {
                authority
                    .status
                    .admission_sequence()
                    .zip(authority.envelope.as_ref())
            })
            .collect();
        let owner_command_ordinal = state.revisions.scientific.get() - self.tick().0;
        let mut previous: Option<(&ScientificCommandCheckpointV1, u64)> = None;
        for entry in &state.scientific_commands {
            entry.command.validate().map_err(|error| {
                checkpoint_error("scientific_commands.command", error.to_string())
            })?;
            let boundary = entry.boundary;
            let command_ordinal = boundary
                .revisions
                .scientific
                .get()
                .checked_sub(boundary.tick.0)
                .filter(|ordinal| *ordinal != 0)
                .ok_or_else(|| {
                    checkpoint_error(
                        "scientific_commands.boundary",
                        "scientific input has no command revision beyond its completed tick",
                    )
                })?;
            if entry.admission_sequence.get() == 0
                || entry.admission_sequence >= state.next_admission
                || boundary.tick > self.tick()
                || boundary.revisions.control > state.revisions.control
                || boundary.revisions.config > state.revisions.config
                || boundary.revisions.scientific > state.revisions.scientific
                || command_ordinal > boundary.revisions.control.get()
                || command_ordinal > owner_command_ordinal
            {
                return Err(checkpoint_error(
                    "scientific_commands.boundary",
                    "scientific input boundary exceeds the captured owner cut",
                ));
            }
            if previous.is_some_and(|(earlier, ordinal)| {
                entry.admission_sequence <= earlier.admission_sequence
                    || boundary.tick < earlier.boundary.tick
                    || boundary.revisions.config < earlier.boundary.revisions.config
                    || boundary.revisions.control <= earlier.boundary.revisions.control
                    || command_ordinal <= ordinal
            }) {
                return Err(checkpoint_error(
                    "scientific_commands.order",
                    "scientific inputs do not identify distinct chronological applications",
                ));
            }
            // Volatile idempotency is bounded: an evicted ID may be admitted again.
            // Admission sequences distinguish those applications, including a flush that
            // reuses the current control boundary without advancing a revision.
            if let Some(status) = statuses.get(&entry.admission_sequence)
                && (status.command_id() != entry.command_id
                    || status.application() != &ApplicationState::Applied(boundary))
            {
                return Err(checkpoint_error(
                    "scientific_commands.identity",
                    "scientific input disagrees with retained application authority",
                ));
            }
            if let Some(envelope) = envelopes.get(&entry.admission_sequence) {
                let command = HostCommand::try_from(entry.command.clone()).map_err(|error| {
                    checkpoint_error("scientific_commands.command", error.to_string())
                })?;
                if envelope.command != command {
                    return Err(checkpoint_error(
                        "scientific_commands.identity",
                        "scientific input payload disagrees with its retained envelope",
                    ));
                }
            }
            previous = Some((entry, command_ordinal));
        }
        Ok(())
    }

    fn validate_terminal_status(&self, status: &CommandStatus) -> Result<(), HostCheckpointError> {
        status
            .validate()
            .map_err(|error| checkpoint_error("commands.status", error.to_string()))?;
        let qualifies = match self.state.cut.commitment_requirement {
            ShutdownCommitRequirement::CommittedVolatile => matches!(
                status.journal(),
                JournalState::CommittedVolatile | JournalState::Durable
            ),
            ShutdownCommitRequirement::Durable => matches!(status.journal(), JournalState::Durable),
        };
        if matches!(status.application(), ApplicationState::Admitted)
            || !qualifies
            || status.admission_sequence().is_some_and(|sequence| {
                sequence.get() == 0 || sequence >= self.state.next_admission
            })
        {
            return Err(checkpoint_error(
                "commands.pending",
                "unsettled command or invalid admission cut",
            ));
        }
        if let ApplicationState::Applied(boundary) = status.application()
            && (boundary.tick > self.tick()
                || boundary.revisions.control > self.state.revisions.control
                || boundary.revisions.config > self.state.revisions.config
                || boundary.revisions.scientific > self.state.revisions.scientific)
        {
            return Err(checkpoint_error(
                "commands.boundary",
                "application lies after captured owner cut",
            ));
        }
        Ok(())
    }

    fn validate_schedule(&self) -> Result<(), HostCheckpointError> {
        let state = &self.state;
        let completed = match (&state.schedule, state.completed_schedule_sequence) {
            (Some(_), Some(completed)) => completed,
            (None, None) => 0,
            _ => {
                return Err(checkpoint_error(
                    "schedule.cursor",
                    "completed cursor does not match installed schedule",
                ));
            }
        };
        let retained = u64::try_from(state.scheduled_patches.len())
            .map_err(|error| checkpoint_error("schedule.capacity", error.to_string()))?;
        let capacity = u64::try_from(state.options.archived_command_capacity.max(1))
            .map_err(|error| checkpoint_error("schedule.capacity", error.to_string()))?;
        if completed > state.cut.last_journal_sequence || retained != completed.min(capacity) {
            return Err(checkpoint_error(
                "schedule.cursor",
                "retained outcome count does not match completed cursor and capacity",
            ));
        }
        let mut sequence = completed - retained;
        let mut due = Tick::zero();
        if state.scheduled_patches.len() > MAX_HOST_CHECKPOINT_ENTRIES
            || state
                .schedule
                .as_ref()
                .is_some_and(|remaining| remaining.len() > MAX_HOST_CHECKPOINT_ENTRIES)
        {
            return Err(checkpoint_error(
                "schedule.capacity",
                "schedule exceeds fixed bound",
            ));
        }
        for status in &state.scheduled_patches {
            status
                .evidence
                .validate()
                .map_err(|error| checkpoint_error("schedule.evidence", error))?;
            let patch = &status.evidence.scheduled;
            if sequence.checked_add(1) != Some(patch.sequence)
                || patch.due_tick < due
                || patch.due_tick > self.tick()
                || status.batch_id.session_id() != self.session_id()
                || status.batch_id.sequence() == 0
                || status.batch_id.sequence() > state.cut.last_journal_sequence
                || !matches!(
                    status.evidence.outcome,
                    ScheduledPatchOutcome::Applied { .. }
                )
                || !journal_state_qualifies(&status.journal, state.cut.commitment_requirement)
            {
                return Err(checkpoint_error(
                    "schedule.outcome",
                    "noncontiguous or unsettled retained schedule suffix",
                ));
            }
            sequence = patch.sequence;
            due = patch.due_tick;
        }
        if let Some(remaining) = &state.schedule {
            for patch in remaining {
                patch
                    .decode_patch()
                    .map_err(|error| checkpoint_error("schedule.patch", error))?;
                if sequence.checked_add(1) != Some(patch.sequence)
                    || patch.due_tick < due
                    || patch.due_tick < self.tick()
                {
                    return Err(checkpoint_error(
                        "schedule.remaining",
                        "invalid retained schedule suffix",
                    ));
                }
                sequence = patch.sequence;
                due = patch.due_tick;
            }
        } else if !state.scheduled_patches.is_empty() {
            return Err(checkpoint_error(
                "schedule.missing",
                "schedule outcomes lost their owner queue",
            ));
        }
        Ok(())
    }
}

const fn journal_state_qualifies(
    state: &JournalState,
    requirement: ShutdownCommitRequirement,
) -> bool {
    match requirement {
        ShutdownCommitRequirement::CommittedVolatile => {
            matches!(
                state,
                JournalState::CommittedVolatile | JournalState::Durable
            )
        }
        ShutdownCommitRequirement::Durable => matches!(state, JournalState::Durable),
    }
}

/// Construction options for a synchronous [`HostCore`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostCoreOptions {
    /// Playback state visible before the first manual-drive boundary.
    pub initial_playback: PlaybackSnapshot,
    /// Maximum number of admitted envelopes waiting for ordered application.
    pub command_capacity: usize,
    /// Maximum terminal command identities retained as the in-memory retry accelerator.
    ///
    /// File-backed journals remain the canonical authority after oldest-first eviction.
    pub archived_command_capacity: usize,
    /// Nominal duration of one automatic scientific step.
    pub tick_period_nanos: u64,
    /// Maximum automatic catch-up work performed by one drive call.
    pub max_automatic_steps_per_drive: usize,
    /// Completed automatic science revisions between render publications.
    ///
    /// Control, lifecycle, health, configuration, and explicit-step changes still publish
    /// immediately. This deterministic stride changes presentation work only.
    pub snapshot_interval_ticks: u64,
    /// Ephemeral command/lifecycle/health notifications retained for diagnostics.
    pub protocol_event_capacity: usize,
    /// Canonical scientific records retained by the detached latest hot ring.
    pub scientific_event_capacity: usize,
    /// Maximum canonical tick-zero origins retained by the detached genesis observer.
    pub genesis_origin_capacity: usize,
    /// Exact committed batches retained by the default live-memory catch-up journal.
    pub volatile_event_history_capacity: usize,
    /// Whether each publication carries per-agent visual detail.
    ///
    /// Off by default. `RenderSnapshot::agent_visuals` is the only payload a
    /// frontend that draws agent *bodies* can use, and it is the payload that
    /// makes the `bd-pcfj` ownership transfer possible at all: once `HostCore`
    /// owns the world, nothing outside this thread can reach `world.runtime()`.
    ///
    /// It is charged per agent per publication, so a headless, server, or
    /// analysis run must not pay it. Only a host with a drawing frontend
    /// attached should set this.
    pub capture_agent_visuals: bool,
    /// Maximum actual completed-step traces retained for optional continuation diagnostics.
    ///
    /// Zero selects the unchanged ordinary step path. A nonzero capacity uses the existing
    /// core tracer at the owner's science step and retains its exact success/error captures.
    pub trace_history_capacity: usize,
    /// Inclusive terminal world tick for a finite run, including any bootstrap ticks.
    ///
    /// The owner refuses later science and requests its ordinary ordered shutdown at this
    /// boundary. Automatic catch-up, queued Steps and resumed checkpoints share the limit.
    /// This bounds scientific transitions, not wall time, population or stored bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_at_tick: Option<Tick>,
}

impl Default for HostCoreOptions {
    fn default() -> Self {
        Self {
            initial_playback: PlaybackSnapshot::default(),
            command_capacity: DEFAULT_COMMAND_CAPACITY,
            archived_command_capacity: DEFAULT_ARCHIVED_COMMAND_CAPACITY,
            tick_period_nanos: DEFAULT_TICK_PERIOD_NANOS,
            max_automatic_steps_per_drive: DEFAULT_MAX_AUTOMATIC_STEPS,
            snapshot_interval_ticks: DEFAULT_SNAPSHOT_INTERVAL_TICKS,
            protocol_event_capacity: DEFAULT_PROTOCOL_EVENT_CAPACITY,
            scientific_event_capacity: DEFAULT_SCIENTIFIC_EVENT_CAPACITY,
            genesis_origin_capacity: 16_384,
            volatile_event_history_capacity: DEFAULT_VOLATILE_EVENT_HISTORY_CAPACITY,
            capture_agent_visuals: false,
            trace_history_capacity: 0,
            stop_at_tick: None,
        }
    }
}

/// Failure to construct a sole-owner host without changing the supplied world.
#[derive(Debug, Error)]
pub enum HostCoreBuildError {
    /// One of the deterministic scheduling bounds was zero or invalid.
    #[error("invalid HostCore option: {message}")]
    InvalidOptions {
        /// Actionable option diagnostic.
        message: String,
    },
    /// The persistence session could not be acquired or does not belong to the supplied world.
    #[error(transparent)]
    Persistence(#[from] PersistenceSessionError),
    /// The initial world could not produce a trustworthy dynamic projection.
    #[error(transparent)]
    ScientificState(#[from] ScientificStateError),
}

/// Same-thread volatile journal used by [`HostCore::new`].
///
/// Admission is immediate and nonblocking. A volatile receipt is queued for the
/// next drive boundary so application and journal state still advance on their
/// independent protocol axes.
#[derive(Debug)]
pub struct VolatileJournal {
    session_id: Option<HostSessionId>,
    highest_accepted: Option<JournalBatchId>,
    continuation_eligible: bool,
    archive: VolatileJournalArchive,
    event_view: Arc<ArcSwap<VolatileEventArchiveView>>,
    receipts: VecDeque<JournalReceipt>,
}

#[derive(Debug)]
struct VolatileJournalEntry {
    batch: Arc<JournalBatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VolatileScientificEntry {
    batch_id: JournalBatchId,
    sequence: EventSequence,
    applied: AppliedCommand,
    #[serde(with = "super::serde_arc")]
    boundary: Arc<ScientificBoundary>,
    committed: bool,
}

#[derive(Debug)]
struct VolatileJournalArchive {
    capacity: usize,
    entries: VecDeque<VolatileJournalEntry>,
    scientific_entries: VecDeque<VolatileScientificEntry>,
}

#[derive(Debug, Default)]
struct VolatileEventArchiveView {
    entries: Vec<VolatileScientificEntry>,
    available_range: Option<EventSequenceRange>,
}

/// Opaque snapshot of an actual settled volatile journal, not an asserted sequence cursor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolatileJournalCheckpointV1 {
    schema_version: u16,
    cut: HostJournalCutV1,
    capacity: usize,
    scientific_entries: Vec<VolatileScientificEntry>,
}

impl VolatileJournalCheckpointV1 {
    fn validate(&self) -> Result<(), HostCheckpointError> {
        let expected_len = usize::try_from(self.cut.last_scientific_event_sequence)
            .unwrap_or(usize::MAX)
            .min(self.capacity);
        if self.schema_version != 1
            || self.cut.commitment_requirement != ShutdownCommitRequirement::CommittedVolatile
            || self.cut.last_journal_sequence == u64::MAX
            || self.cut.last_scientific_event_sequence > self.cut.last_journal_sequence
            || self.capacity > MAX_HOST_CHECKPOINT_ENTRIES
            || self.scientific_entries.len() != expected_len
            || self.capacity == 0
        {
            return Err(checkpoint_error(
                "volatile_journal.cut",
                "invalid version, cut or retention",
            ));
        }
        let mut previous = None;
        for entry in &self.scientific_entries {
            let event = ScientificEvent {
                session_id: self.cut.session_id,
                sequence: entry.sequence,
                batch_id: entry.batch_id,
                tick: entry.applied.tick,
                revisions: entry.applied.revisions,
                boundary: Arc::clone(&entry.boundary),
            };
            if !entry.committed
                || entry.batch_id.session_id() != self.cut.session_id
                || entry.batch_id.sequence() == 0
                || entry.batch_id.sequence() > self.cut.last_journal_sequence
                || entry.sequence.get() == 0
                || !super::scientific_boundary_matches_event(&event)
                || previous.is_some_and(|(sequence, batch): (u64, u64)| {
                    sequence.checked_add(1) != Some(entry.sequence.get())
                        || batch >= entry.batch_id.sequence()
                })
            {
                return Err(checkpoint_error(
                    "volatile_journal.history",
                    "unsettled or incoherent evidence",
                ));
            }
            previous = Some((entry.sequence.get(), entry.batch_id.sequence()));
        }
        if self
            .scientific_entries
            .last()
            .map_or(self.cut.last_scientific_event_sequence != 0, |entry| {
                entry.sequence.get() != self.cut.last_scientific_event_sequence
            })
        {
            return Err(checkpoint_error(
                "volatile_journal.history",
                "retained tip is absent",
            ));
        }
        Ok(())
    }

    fn restore(&self) -> Result<VolatileJournal, HostCheckpointError> {
        self.validate()?;
        let mut journal = VolatileJournal::for_session(self.cut.session_id, self.capacity);
        // An empty cut binds the actual session but has accepted no batch. Do not
        // manufacture a sequence-zero receipt or advance the first real batch.
        journal.highest_accepted = (self.cut.last_journal_sequence != 0)
            .then(|| JournalBatchId::new(self.cut.session_id, self.cut.last_journal_sequence));
        journal.archive.scientific_entries = self.scientific_entries.iter().cloned().collect();
        journal.event_view.store(Arc::new(volatile_event_view(
            &journal.archive,
            self.cut.session_id,
        )));
        Ok(journal)
    }
}

impl Default for VolatileJournal {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_VOLATILE_EVENT_HISTORY_CAPACITY)
    }
}

impl VolatileJournal {
    /// Construct a bounded volatile adapter for an injected owner journal.
    /// Capacity limits retained batches and scientific catch-up history; a zero
    /// capacity refuses admission. Committed history can expire at this bound.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            session_id: None,
            highest_accepted: None,
            continuation_eligible: true,
            archive: VolatileJournalArchive {
                capacity,
                entries: VecDeque::with_capacity(capacity),
                scientific_entries: VecDeque::with_capacity(capacity),
            },
            event_view: Arc::new(ArcSwap::from_pointee(VolatileEventArchiveView::default())),
            receipts: VecDeque::new(),
        }
    }

    /// Construct an empty volatile journal bound to one real owner session.
    ///
    /// Unlike an unbound adapter, this can capture its empty prefix before the
    /// first command or science tick. No batch has been admitted or committed;
    /// another session cannot subsequently claim this journal.
    #[must_use]
    pub fn for_session(session_id: HostSessionId, capacity: usize) -> Self {
        let mut journal = Self::with_capacity(capacity);
        journal.session_id = Some(session_id);
        journal
    }

    /// Exact admitted batches whose volatile commitment receipt is still pending.
    ///
    /// Committed scientific history is retained separately as a lightweight immutable
    /// boundary record so catch-up readers do not pin complete persistence payloads.
    #[must_use]
    pub fn batches(&self) -> Vec<Arc<JournalBatch>> {
        self.archive
            .entries
            .iter()
            .map(|entry| Arc::clone(&entry.batch))
            .collect()
    }
}

#[derive(Debug)]
struct VolatileEventReader {
    session_id: HostSessionId,
    view: Arc<ArcSwap<VolatileEventArchiveView>>,
}

fn volatile_available_range(
    archive: &VolatileJournalArchive,
    session_id: HostSessionId,
) -> Option<EventSequenceRange> {
    let mut sequences = archive.scientific_entries.iter().filter_map(|entry| {
        (entry.committed && entry.batch_id.session_id() == session_id).then_some(entry.sequence)
    });
    let first = sequences.next()?;
    let last = sequences.next_back().unwrap_or(first);
    Some(EventSequenceRange { first, last })
}

fn volatile_event_view(
    archive: &VolatileJournalArchive,
    session_id: HostSessionId,
) -> VolatileEventArchiveView {
    VolatileEventArchiveView {
        entries: archive
            .scientific_entries
            .iter()
            .filter(|entry| entry.committed && entry.batch_id.session_id() == session_id)
            .cloned()
            .collect(),
        available_range: volatile_available_range(archive, session_id),
    }
}

impl EventJournalReader for VolatileEventReader {
    fn session_id(&self) -> HostSessionId {
        self.session_id
    }

    fn guarantee(&self) -> EventCatchUpGuarantee {
        EventCatchUpGuarantee::LiveMemory
    }

    fn available_range(&self) -> Option<EventSequenceRange> {
        self.view.load().available_range
    }

    fn retention_snapshot(&self) -> Option<EventRetentionSnapshot> {
        let view = self.view.load_full();
        let range = view.available_range?;
        EventRetentionSnapshot::try_new(
            self.session_id,
            EventCatchUpGuarantee::LiveMemory,
            range,
            view,
        )
        .ok()
    }

    fn contains_event_identity(&self, sequence: EventSequence, batch_id: JournalBatchId) -> bool {
        self.view.load().entries.iter().any(|entry| {
            entry.sequence == sequence
                && entry.batch_id == batch_id
                && entry.batch_id.session_id() == self.session_id
        })
    }

    fn read(
        &self,
        locator: EventCatchUpLocator,
        limit: usize,
    ) -> Result<EventCatchUp, HostAccessError> {
        if locator.session_id() != self.session_id {
            return Ok(EventCatchUp::Unavailable {
                range: locator.range(),
                reason: EventCatchUpUnavailableReason::SessionMismatch,
            });
        }
        let view = self.view.load();
        let Some(available) = view.available_range else {
            return Ok(EventCatchUp::Unavailable {
                range: locator.range(),
                reason: EventCatchUpUnavailableReason::RangeExpired,
            });
        };
        if !available.contains_range(locator.range()) {
            let reason = if available.contains(locator.range().last) {
                EventCatchUpUnavailableReason::PartialRange
            } else {
                EventCatchUpUnavailableReason::RangeExpired
            };
            return Ok(EventCatchUp::Unavailable {
                range: locator.range(),
                reason,
            });
        }
        let events = view
            .entries
            .iter()
            .filter(|entry| locator.range().contains(entry.sequence))
            .map(|entry| JournaledScientificEvent {
                event: Arc::new(ScientificEvent {
                    session_id: self.session_id,
                    sequence: entry.sequence,
                    batch_id: entry.batch_id,
                    tick: entry.applied.tick,
                    revisions: entry.applied.revisions,
                    boundary: Arc::clone(&entry.boundary),
                }),
                commitment: EventCommitment::CommittedVolatile,
            })
            .take(limit)
            .collect();
        Ok(EventCatchUp::Contiguous(EventPage {
            session_id: self.session_id,
            source: EventPageSource::LiveMemory,
            events,
            latest: available.last,
        }))
    }
}

impl JournalPort for VolatileJournal {
    fn capture_volatile_checkpoint_v1(
        &self,
        session_id: HostSessionId,
    ) -> Result<VolatileJournalCheckpointV1, HostCheckpointError> {
        let cut = self
            .continuation_cut()
            .filter(|cut| cut.session_id == session_id)
            .ok_or(HostCheckpointError::Busy {
                reason: HostCheckpointBusy::Journal,
            })?;
        let checkpoint = VolatileJournalCheckpointV1 {
            schema_version: 1,
            cut,
            capacity: self.archive.capacity,
            scientific_entries: self.archive.scientific_entries.iter().cloned().collect(),
        };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    fn continuation_cut(&self) -> Option<HostJournalCutV1> {
        let session_id = self.session_id?;
        if !self.continuation_eligible
            || !self.receipts.is_empty()
            || !self.archive.entries.is_empty()
            || self
                .archive
                .scientific_entries
                .iter()
                .any(|entry| !entry.committed)
        {
            return None;
        }
        Some(HostJournalCutV1 {
            session_id,
            last_journal_sequence: self.highest_accepted.map_or(0, JournalBatchId::sequence),
            last_scientific_event_sequence: self
                .archive
                .scientific_entries
                .back()
                .map_or(0, |entry| entry.sequence.get()),
            commitment_requirement: ShutdownCommitRequirement::CommittedVolatile,
        })
    }

    fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
        let batch_id = batch.id();
        if self
            .session_id
            .is_some_and(|session_id| session_id != batch_id.session_id())
        {
            return JournalAdmission::Closed { batch_id };
        }
        if self.highest_accepted.is_some_and(|highest| {
            highest.session_id() == batch_id.session_id()
                && highest.sequence() >= batch_id.sequence()
        }) {
            return JournalAdmission::Accepted { batch_id };
        }
        let scientific_entry = match batch.scientific_event_sequence() {
            None => None,
            Some(sequence) => {
                let Some(boundary) = batch.scientific() else {
                    return JournalAdmission::Closed { batch_id };
                };
                Some(VolatileScientificEntry {
                    batch_id,
                    sequence,
                    applied: batch.applied(),
                    boundary: Arc::clone(boundary),
                    committed: false,
                })
            }
        };
        let archive = &mut self.archive;
        let scientific = scientific_entry.is_some();
        let general_has_room = archive.entries.len() < archive.capacity;
        let scientific_has_room = !scientific
            || archive.scientific_entries.len() < archive.capacity
            || archive
                .scientific_entries
                .front()
                .is_some_and(|entry| entry.committed);
        if !general_has_room || !scientific_has_room {
            return JournalAdmission::Full {
                batch_id,
                capacity: archive.capacity,
            };
        }
        if scientific && archive.scientific_entries.len() >= archive.capacity {
            archive.scientific_entries.pop_front();
        }
        archive.entries.push_back(VolatileJournalEntry {
            batch: Arc::clone(batch),
        });
        if let Some(scientific_entry) = scientific_entry {
            archive.scientific_entries.push_back(scientific_entry);
        }
        if scientific {
            let event_view = volatile_event_view(archive, batch_id.session_id());
            self.event_view.store(Arc::new(event_view));
        }
        let expected = self
            .highest_accepted
            .map_or(Some(1), |highest| highest.sequence().checked_add(1));
        self.continuation_eligible &=
            expected == Some(batch_id.sequence()) && !batch.is_applied_shutdown();
        self.session_id = Some(batch_id.session_id());
        self.highest_accepted = Some(batch_id);
        self.receipts.push_back(JournalReceipt::new(
            batch_id,
            JournalReceiptState::CommittedVolatile,
        ));
        JournalAdmission::Accepted { batch_id }
    }

    fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
        let count = limit.min(self.receipts.len());
        let receipts: Vec<_> = self.receipts.drain(..count).collect();
        let archive = &mut self.archive;
        let mut scientific_changed = false;
        for receipt in &receipts {
            if let Some(index) = archive
                .entries
                .iter()
                .position(|entry| entry.batch.id() == receipt.batch_id())
            {
                archive.entries.remove(index);
            }
            if let Some(entry) = archive
                .scientific_entries
                .iter_mut()
                .find(|entry| entry.batch_id == receipt.batch_id())
            {
                entry.committed = true;
                scientific_changed = true;
            }
        }
        if scientific_changed && let Some(highest) = self.highest_accepted {
            self.event_view
                .store(Arc::new(volatile_event_view(archive, highest.session_id())));
        }
        receipts
    }

    fn event_reader(&self, session_id: HostSessionId) -> Option<Arc<dyn EventJournalReader>> {
        Some(Arc::new(VolatileEventReader {
            session_id,
            view: Arc::clone(&self.event_view),
        }))
    }

    fn shutdown_commit_requirement(&self) -> ShutdownCommitRequirement {
        ShutdownCommitRequirement::CommittedVolatile
    }
}

#[derive(Debug, Clone)]
struct AdmittedEnvelope {
    admission: AdmissionSequence,
    envelope: CommandEnvelope,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandAuthority {
    envelope: Option<CommandEnvelope>,
    envelope_digest: [u8; blake3::OUT_LEN],
    status: CommandStatus,
    initial_boundary: AppliedCommand,
    application_boundary: AppliedCommand,
    pending_audit_order: Option<u64>,
}

impl CommandAuthority {
    fn lifecycle_evidence(&self) -> Result<CommandLifecycleEvidence, HostAccessError> {
        let envelope = self.envelope.clone().ok_or_else(|| {
            protocol_violation("command lifecycle envelope was already compacted")
        })?;
        CommandLifecycleEvidence::from_terminal(
            envelope,
            self.status.admission_sequence(),
            self.initial_boundary,
            self.application_boundary,
            self.status.application().clone(),
        )
        .map_err(|error| protocol_violation(format!("invalid command lifecycle evidence: {error}")))
    }
}

fn command_envelope_digest(
    envelope: &CommandEnvelope,
) -> Result<[u8; blake3::OUT_LEN], HostAccessError> {
    let bytes = postcard::to_allocvec(envelope).map_err(|error| {
        protocol_violation(format!("could not encode command identity: {error}"))
    })?;
    Ok(*blake3::hash(&bytes).as_bytes())
}

struct CommandEnvelopeDigest([u8; blake3::OUT_LEN]);

impl fmt::Display for CommandEnvelopeDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", blake3::Hash::from_bytes(self.0).to_hex())
    }
}

const fn lifecycle_status(lifecycle: HostLifecycle) -> &'static str {
    match lifecycle {
        HostLifecycle::Running => "running",
        HostLifecycle::Stopping => "stopping",
        HostLifecycle::Stopped => "stopped",
    }
}

const fn application_status(application: Option<&ApplicationState>) -> &'static str {
    match application {
        Some(ApplicationState::Admitted) => "admitted",
        Some(ApplicationState::Applied(_)) => "applied",
        Some(ApplicationState::Rejected(_)) => "rejected",
        Some(ApplicationState::Failed(_)) => "failed",
        None => "not_available",
    }
}

const fn durable_lookup_failure(failure: &crate::CommandAuthorityLookupFailure) -> &'static str {
    match failure {
        crate::CommandAuthorityLookupFailure::Pending => "pending",
        crate::CommandAuthorityLookupFailure::Capacity { .. } => "capacity",
        crate::CommandAuthorityLookupFailure::Oversized { .. } => "oversized",
        crate::CommandAuthorityLookupFailure::Busy => "busy",
        crate::CommandAuthorityLookupFailure::Cancelled => "cancelled",
        crate::CommandAuthorityLookupFailure::Unavailable { .. } => "unavailable",
        crate::CommandAuthorityLookupFailure::Timeout { .. } => "timeout",
        crate::CommandAuthorityLookupFailure::Ambiguous { .. } => "ambiguous",
        crate::CommandAuthorityLookupFailure::Corrupt { .. } => "corrupt",
    }
}

const fn authority_error_disposition(error: &HostAccessError) -> &'static str {
    match error {
        HostAccessError::CommandIdCollision { .. } => "collision",
        HostAccessError::CommandAuthorityLookup {
            failure:
                crate::CommandAuthorityLookupFailure::Pending
                | crate::CommandAuthorityLookupFailure::Capacity { .. }
                | crate::CommandAuthorityLookupFailure::Busy,
            ..
        } => "retry_pending",
        _ => "fail_closed",
    }
}

const fn authority_error_lookup(error: &HostAccessError) -> &'static str {
    match error {
        HostAccessError::CommandIdCollision { .. } => "collision",
        HostAccessError::CommandAuthorityLookup { failure, .. } => durable_lookup_failure(failure),
        HostAccessError::CommandEvidenceClosed { .. } => "evidence_closed",
        _ => "protocol_error",
    }
}

fn trace_command_authority_decision(
    command_id: CommandId,
    envelope_digest: [u8; blake3::OUT_LEN],
    cache_result: &'static str,
    durable_lookup: &'static str,
    lifecycle: HostLifecycle,
    application: Option<&ApplicationState>,
    disposition: &'static str,
) {
    tracing::debug!(
        target: "scriptbots_runtime::command_authority",
        %command_id,
        envelope_digest = %CommandEnvelopeDigest(envelope_digest),
        cache_result,
        durable_lookup,
        lifecycle = lifecycle_status(lifecycle),
        application_status = application_status(application),
        disposition,
        "durable CommandId authority decision"
    );
}

fn trace_fresh_authority_result(
    command_id: CommandId,
    envelope_digest: [u8; blake3::OUT_LEN],
    durable_lookup: &'static str,
    lifecycle: HostLifecycle,
    result: &Result<CommandStatus, HostAccessError>,
) {
    match result {
        Ok(status) => trace_command_authority_decision(
            command_id,
            envelope_digest,
            "miss",
            durable_lookup,
            lifecycle,
            Some(status.application()),
            if matches!(status.application(), ApplicationState::Rejected(_)) {
                "fresh_rejection"
            } else {
                "fresh"
            },
        ),
        Err(_) => trace_command_authority_decision(
            command_id,
            envelope_digest,
            "miss",
            durable_lookup,
            lifecycle,
            None,
            "fail_closed",
        ),
    }
}

enum DurableSubmissionResolution {
    Fresh { durable_lookup: &'static str },
    Replay(CommandStatus),
}

struct SharedHostState {
    session_id: HostSessionId,
    command_capacity: usize,
    next_admission: AdmissionSequence,
    next_event: ProtocolEventSequence,
    protocol_event_capacity: usize,
    admission_lifecycle: HostLifecycle,
    audit_gate_closed: bool,
    shutdown_command_id: Option<CommandId>,
    queue: VecDeque<AdmittedEnvelope>,
    commands: HashMap<CommandId, CommandAuthority>,
    /// Bounded post-archival idempotency index: digest + terminal status for commands
    /// whose lifecycle is durably archived. This, not the unbounded live map, is the
    /// long-window dedup authority (bd-2z0.5.2.1); the durable journal outranks it.
    archived_idempotency: HashMap<CommandId, ArchivedIdempotency>,
    /// Admission-ordered ids of archived commands, for oldest-first eviction.
    archived_order: VecDeque<CommandId>,
    /// Retention bound for the archived index; a field so tests can shrink it without
    /// touching production defaults.
    archived_retention: usize,
    /// Optional nonblocking bridge to run-scoped durable command authority.
    command_authority_reader: Option<Arc<dyn CommandAuthorityReader>>,
    /// A durable adapter without the reader must fail closed on every cache miss.
    command_authority_required: bool,
    /// Commitment required before full command evidence may leave the live authority map.
    command_archive_requirement: ShutdownCommitRequirement,
    /// One ordered cache-miss submission awaiting worker-side durable authority.
    pending_command_authority: Option<PendingCommandAuthority>,
    /// Bounded terminal lookup outcomes awaiting their submitting callers' exact retries.
    resolved_command_authority_failures: HashMap<CommandId, ResolvedCommandAuthorityFailure>,
    resolved_command_authority_failure_order: VecDeque<CommandId>,
    next_audit_order: u64,
    pending_audit_count: usize,
    pending_audits: VecDeque<(u64, CommandId)>,
    last_applied: Option<(AdmissionSequence, CommandId)>,
    events: VecDeque<HostEvent>,
    visible_boundary: AppliedCommand,
}

/// Retained proof that one terminal command already ran, kept after its full
/// `CommandAuthority` is released at durable archival.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArchivedIdempotency {
    envelope_digest: [u8; blake3::OUT_LEN],
    status: CommandStatus,
}

#[derive(Debug, Clone)]
struct PendingCommandAuthority {
    envelope: CommandEnvelope,
    envelope_digest: [u8; blake3::OUT_LEN],
    reserve_lifecycle_slot: bool,
    policy: CommandClaimPolicy,
}

#[derive(Debug, Clone)]
struct ResolvedCommandAuthorityFailure {
    command_id: CommandId,
    envelope_digest: [u8; blake3::OUT_LEN],
    error: HostAccessError,
}

impl SharedHostState {
    fn retain_authority_failure(
        &mut self,
        pending: &PendingCommandAuthority,
        error: HostAccessError,
    ) {
        let command_id = pending.envelope.command_id;
        if !self
            .resolved_command_authority_failures
            .contains_key(&command_id)
        {
            self.resolved_command_authority_failure_order
                .push_back(command_id);
        }
        self.resolved_command_authority_failures.insert(
            command_id,
            ResolvedCommandAuthorityFailure {
                command_id,
                envelope_digest: pending.envelope_digest,
                error,
            },
        );
        while self.resolved_command_authority_failure_order.len() > self.command_capacity {
            if let Some(oldest) = self.resolved_command_authority_failure_order.pop_front() {
                self.resolved_command_authority_failures.remove(&oldest);
            }
        }
    }

    fn take_authority_failure(
        &mut self,
        command_id: CommandId,
        envelope_digest: [u8; blake3::OUT_LEN],
    ) -> Option<HostAccessError> {
        let matches = self
            .resolved_command_authority_failures
            .get(&command_id)
            .is_some_and(|resolved| {
                resolved.command_id == command_id && resolved.envelope_digest == envelope_digest
            });
        if !matches {
            return None;
        }
        self.resolved_command_authority_failure_order
            .retain(|retained| *retained != command_id);
        self.resolved_command_authority_failures
            .remove(&command_id)
            .map(|resolved| resolved.error)
    }

    fn cancel_pending_non_shutdown_authority(&mut self) {
        let should_cancel = self
            .pending_command_authority
            .as_ref()
            .is_some_and(|pending| !matches!(pending.envelope.command, HostCommand::Shutdown));
        if !should_cancel {
            return;
        }
        let pending = self
            .pending_command_authority
            .take()
            .expect("pending authority checked above");
        self.retain_authority_failure(
            &pending,
            HostAccessError::CommandAuthorityLookup {
                command_id: pending.envelope.command_id,
                failure: crate::CommandAuthorityLookupFailure::Cancelled,
            },
        );
    }

    fn validate_journaled_authority(
        command_id: CommandId,
        authority: &crate::JournaledCommandAuthority,
    ) -> Result<(), HostAccessError> {
        if authority.status().command_id() != command_id {
            return Err(HostAccessError::CommandAuthorityLookup {
                command_id,
                failure: crate::CommandAuthorityLookupFailure::Corrupt {
                    message: format!(
                        "authority returned command id {} for requested id {command_id}",
                        authority.status().command_id()
                    ),
                },
            });
        }
        Ok(())
    }

    fn retain_archived_authority(
        &mut self,
        command_id: CommandId,
        envelope_digest: [u8; blake3::OUT_LEN],
        status: CommandStatus,
    ) {
        if !self.archived_idempotency.contains_key(&command_id) {
            self.archived_order.push_back(command_id);
        }
        self.archived_idempotency.insert(
            command_id,
            ArchivedIdempotency {
                envelope_digest,
                status,
            },
        );
        while self.archived_order.len() > self.archived_retention {
            if let Some(oldest) = self.archived_order.pop_front() {
                self.archived_idempotency.remove(&oldest);
            }
        }
    }

    fn resolve_durable_submission(
        &mut self,
        envelope: &CommandEnvelope,
        envelope_digest: [u8; blake3::OUT_LEN],
        reserve_lifecycle_slot: bool,
    ) -> Result<DurableSubmissionResolution, HostAccessError> {
        let command_id = envelope.command_id;
        let Some(reader) = self.command_authority_reader.as_ref().map(Arc::clone) else {
            if self.command_authority_required {
                return Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure: crate::CommandAuthorityLookupFailure::Unavailable {
                        message: "durable journal exposes no command-authority reader".to_owned(),
                    },
                });
            }
            return Ok(DurableSubmissionResolution::Fresh {
                durable_lookup: "not_configured",
            });
        };
        let policy =
            if !self.audit_gate_closed && self.admission_lifecycle == HostLifecycle::Running {
                CommandClaimPolicy::ReserveIfAbsent
            } else {
                CommandClaimPolicy::CompareOnly
            };
        match reader.resolve_for_submit(envelope, envelope_digest, policy) {
            CommandAuthorityLookup::Found(authority) => {
                Self::validate_journaled_authority(command_id, &authority)?;
                let status = authority.status().clone();
                let prior_digest = authority.envelope_digest();
                self.retain_archived_authority(command_id, prior_digest, status.clone());
                if prior_digest == envelope_digest {
                    Ok(DurableSubmissionResolution::Replay(status))
                } else {
                    Err(HostAccessError::CommandIdCollision { command_id })
                }
            }
            CommandAuthorityLookup::Claimed => Ok(DurableSubmissionResolution::Fresh {
                durable_lookup: "claimed",
            }),
            CommandAuthorityLookup::Absent if policy == CommandClaimPolicy::CompareOnly => {
                Ok(DurableSubmissionResolution::Fresh {
                    durable_lookup: "absent_compare_only",
                })
            }
            CommandAuthorityLookup::Absent => Err(protocol_violation(format!(
                "durable command authority proved {command_id} absent without reserving it"
            ))),
            CommandAuthorityLookup::Collision => {
                Err(HostAccessError::CommandIdCollision { command_id })
            }
            CommandAuthorityLookup::Failed(crate::CommandAuthorityLookupFailure::Pending) => {
                self.pending_command_authority
                    .get_or_insert_with(|| PendingCommandAuthority {
                        envelope: envelope.clone(),
                        envelope_digest,
                        reserve_lifecycle_slot,
                        policy,
                    });
                Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure: crate::CommandAuthorityLookupFailure::Pending,
                })
            }
            CommandAuthorityLookup::Failed(failure) => {
                Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure,
                })
            }
        }
    }

    fn poll_pending_command_authority(&mut self) -> bool {
        let Some(pending) = self.pending_command_authority.clone() else {
            return false;
        };
        let command_id = pending.envelope.command_id;
        let Some(reader) = self.command_authority_reader.as_ref().map(Arc::clone) else {
            self.pending_command_authority = None;
            self.retain_authority_failure(
                &pending,
                HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure: crate::CommandAuthorityLookupFailure::Unavailable {
                        message: "pending durable lookup lost its authority reader".to_owned(),
                    },
                },
            );
            return false;
        };
        match reader.resolve_for_submit(&pending.envelope, pending.envelope_digest, pending.policy)
        {
            CommandAuthorityLookup::Found(authority) => {
                if let Err(error) = Self::validate_journaled_authority(command_id, &authority) {
                    self.pending_command_authority = None;
                    self.retain_authority_failure(&pending, error);
                    return false;
                }
                let status = authority.status().clone();
                let prior_digest = authority.envelope_digest();
                self.pending_command_authority = None;
                self.retain_archived_authority(command_id, prior_digest, status);
                if prior_digest != pending.envelope_digest {
                    self.retain_authority_failure(
                        &pending,
                        HostAccessError::CommandIdCollision { command_id },
                    );
                }
                false
            }
            CommandAuthorityLookup::Claimed => {
                self.pending_command_authority = None;
                let result = self.submit_fresh(
                    pending.envelope.clone(),
                    pending.envelope_digest,
                    pending.reserve_lifecycle_slot,
                    "claimed",
                );
                if let Err(error) = result {
                    self.retain_authority_failure(&pending, error);
                }
                false
            }
            CommandAuthorityLookup::Absent if pending.policy == CommandClaimPolicy::CompareOnly => {
                self.pending_command_authority = None;
                self.retain_authority_failure(
                    &pending,
                    HostAccessError::CommandEvidenceClosed {
                        lifecycle: self.admission_lifecycle,
                    },
                );
                false
            }
            CommandAuthorityLookup::Absent => {
                self.pending_command_authority = None;
                self.retain_authority_failure(
                    &pending,
                    protocol_violation(format!(
                        "durable command authority proved {command_id} absent without reserving it"
                    )),
                );
                false
            }
            CommandAuthorityLookup::Collision => {
                self.pending_command_authority = None;
                self.retain_authority_failure(
                    &pending,
                    HostAccessError::CommandIdCollision { command_id },
                );
                false
            }
            CommandAuthorityLookup::Failed(
                crate::CommandAuthorityLookupFailure::Pending
                | crate::CommandAuthorityLookupFailure::Busy
                | crate::CommandAuthorityLookupFailure::Capacity { .. },
            ) => true,
            CommandAuthorityLookup::Failed(failure) => {
                self.pending_command_authority = None;
                self.retain_authority_failure(
                    &pending,
                    HostAccessError::CommandAuthorityLookup {
                        command_id,
                        failure,
                    },
                );
                false
            }
        }
    }

    fn command_status(
        &mut self,
        command_id: CommandId,
    ) -> Result<Option<CommandStatus>, HostAccessError> {
        if let Some(status) = self
            .commands
            .get(&command_id)
            .map(|authority| authority.status.clone())
            .or_else(|| {
                self.archived_idempotency
                    .get(&command_id)
                    .map(|archived| archived.status.clone())
            })
        {
            return Ok(Some(status));
        }
        let Some(reader) = self.command_authority_reader.as_ref().map(Arc::clone) else {
            if self.command_authority_required {
                return Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure: crate::CommandAuthorityLookupFailure::Unavailable {
                        message: "durable journal exposes no command-authority reader".to_owned(),
                    },
                });
            }
            return Ok(None);
        };
        match reader.resolve_status(command_id) {
            CommandAuthorityLookup::Found(authority) => {
                Self::validate_journaled_authority(command_id, &authority)?;
                let status = authority.status().clone();
                self.retain_archived_authority(
                    command_id,
                    authority.envelope_digest(),
                    status.clone(),
                );
                Ok(Some(status))
            }
            CommandAuthorityLookup::Absent => Ok(None),
            CommandAuthorityLookup::Claimed => Err(protocol_violation(format!(
                "status-only durable lookup claimed command id {command_id}"
            ))),
            CommandAuthorityLookup::Collision => Err(protocol_violation(format!(
                "status-only durable lookup reported a digest collision for {command_id}"
            ))),
            CommandAuthorityLookup::Failed(failure) => {
                Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure,
                })
            }
        }
    }

    fn emit(&mut self, kind: HostEventKind) -> Result<(), HostAccessError> {
        let sequence = self.next_event;
        self.next_event = sequence
            .checked_next()
            .ok_or_else(|| protocol_violation("event sequence exhausted"))?;
        if self.events.len() == self.protocol_event_capacity {
            self.events.pop_front();
        }
        self.events.push_back(HostEvent {
            session_id: self.session_id,
            sequence,
            tick: self.visible_boundary.tick,
            kind,
        });
        Ok(())
    }

    fn insert_status(
        &mut self,
        envelope: CommandEnvelope,
        envelope_digest: [u8; blake3::OUT_LEN],
        status: CommandStatus,
        pending_audit_order: Option<u64>,
    ) -> Result<(), HostAccessError> {
        let command_id = status.command_id();
        let boundary = match status.application() {
            ApplicationState::Applied(applied) => *applied,
            ApplicationState::Admitted
            | ApplicationState::Rejected(_)
            | ApplicationState::Failed(_) => self.visible_boundary,
        };
        let previous = self.commands.insert(
            command_id,
            CommandAuthority {
                envelope: Some(envelope),
                envelope_digest,
                status: status.clone(),
                initial_boundary: boundary,
                application_boundary: boundary,
                pending_audit_order,
            },
        );
        if previous.is_some() {
            return Err(protocol_violation("command authority was inserted twice"));
        }
        self.emit(HostEventKind::CommandStatusChanged(status))
    }

    fn store_status(&mut self, status: CommandStatus) -> Result<(), HostAccessError> {
        if matches!(status.application(), ApplicationState::Applied(_))
            && let Some(admission) = status.admission_sequence()
            && self
                .last_applied
                .is_none_or(|(current, _)| admission > current)
        {
            self.last_applied = Some((admission, status.command_id()));
        }
        let visible_boundary = self.visible_boundary;
        let authority = self
            .commands
            .get_mut(&status.command_id())
            .ok_or_else(|| protocol_violation("command status has no envelope authority"))?;
        if authority.status.application() != status.application() {
            authority.application_boundary = match status.application() {
                ApplicationState::Applied(applied) => *applied,
                ApplicationState::Admitted
                | ApplicationState::Rejected(_)
                | ApplicationState::Failed(_) => visible_boundary,
            };
        }
        authority.status = status.clone();
        self.emit(HostEventKind::CommandStatusChanged(status))
    }

    /// Move one terminal, journal-committed command out of the live authority map into
    /// the bounded archived-idempotency index, evicting the oldest archived records
    /// beyond the retention bound (bd-2z0.5.2.1).
    ///
    /// Eviction guards: the command must be terminal (Applied/Rejected/Failed), must
    /// not be the pending shutdown command, and must not hold an outstanding audit
    /// order. Those stay live; every other durably archived record eventually moves.
    fn archive_terminal_command(&mut self, command_id: CommandId) {
        let Some(authority) = self.commands.get(&command_id) else {
            return;
        };
        let terminal = matches!(
            authority.status.application(),
            ApplicationState::Applied(_)
                | ApplicationState::Rejected(_)
                | ApplicationState::Failed(_)
        );
        if !terminal
            || self.shutdown_command_id == Some(command_id)
            || authority.pending_audit_order.is_some()
        {
            return;
        }
        let envelope_digest = authority.envelope_digest;
        let status = authority.status.clone();
        self.commands.remove(&command_id);
        self.retain_archived_authority(command_id, envelope_digest, status);
    }

    fn reserve_pre_admission_audit(&mut self) -> Result<u64, HostAccessError> {
        if self.pending_audit_count >= self.command_capacity {
            return Err(HostAccessError::CommandEvidenceBackpressure {
                capacity: self.command_capacity,
            });
        }
        let order = self.next_audit_order;
        self.next_audit_order = order
            .checked_add(1)
            .ok_or_else(|| protocol_violation("command audit order exhausted"))?;
        self.pending_audit_count += 1;
        Ok(order)
    }

    fn insert_pre_admission_rejection(
        &mut self,
        envelope: CommandEnvelope,
        envelope_digest: [u8; blake3::OUT_LEN],
        reason: RejectionReason,
    ) -> Result<CommandStatus, HostAccessError> {
        let audit_order = self.reserve_pre_admission_audit()?;
        let status = CommandStatus::try_new(
            envelope.command_id,
            None,
            ApplicationState::Rejected(reason),
            JournalState::Pending,
        )
        .map_err(status_violation)?;
        let command_id = envelope.command_id;
        // Make the evidence reachable before the fallible protocol-event
        // notification. A saturated notification lane must not orphan a
        // terminal status whose audit slot has already been reserved.
        self.pending_audits.push_back((audit_order, command_id));
        self.insert_status(envelope, envelope_digest, status.clone(), Some(audit_order))?;
        Ok(status)
    }

    fn next_pending_audit(
        &self,
    ) -> Result<Option<(CommandId, u64, CommandLifecycleEvidence)>, HostAccessError> {
        let Some((order, command_id)) = self.pending_audits.front().copied() else {
            return Ok(None);
        };
        let authority = self
            .commands
            .get(&command_id)
            .ok_or_else(|| protocol_violation("pending command audit authority is missing"))?;
        if authority.pending_audit_order != Some(order) {
            return Err(protocol_violation("pending command audit lost its order"));
        }
        Ok(Some((command_id, order, authority.lifecycle_evidence()?)))
    }

    fn claim_pending_audit(
        &mut self,
        command_id: CommandId,
        expected_order: u64,
    ) -> Result<(), HostAccessError> {
        let pending_order = self
            .commands
            .get(&command_id)
            .ok_or_else(|| protocol_violation("pending command audit authority is missing"))?
            .pending_audit_order;
        if pending_order != Some(expected_order) {
            return Err(protocol_violation("pending command audit order changed"));
        }
        if self.pending_audits.pop_front() != Some((expected_order, command_id)) {
            return Err(protocol_violation("pending command audit queue changed"));
        }
        self.commands
            .get_mut(&command_id)
            .ok_or_else(|| protocol_violation("pending command audit authority disappeared"))?
            .pending_audit_order = None;
        Ok(())
    }

    fn release_pre_admission_audit(&mut self) -> Result<(), HostAccessError> {
        self.pending_audit_count = self
            .pending_audit_count
            .checked_sub(1)
            .ok_or_else(|| protocol_violation("pre-admission audit slot released twice"))?;
        Ok(())
    }

    fn compact_command_envelope(&mut self, command_id: CommandId) -> Result<(), HostAccessError> {
        self.commands
            .get_mut(&command_id)
            .ok_or_else(|| protocol_violation("command authority disappeared before compaction"))?
            .envelope = None;
        Ok(())
    }

    fn lifecycle_evidence(
        &self,
        command_id: CommandId,
    ) -> Result<CommandLifecycleEvidence, HostAccessError> {
        self.commands
            .get(&command_id)
            .ok_or_else(|| protocol_violation("command lifecycle authority is missing"))?
            .lifecycle_evidence()
    }

    fn submit(
        &mut self,
        envelope: CommandEnvelope,
        reserve_lifecycle_slot: bool,
    ) -> Result<CommandStatus, HostAccessError> {
        let envelope_digest = command_envelope_digest(&envelope)?;
        macro_rules! trace_decision {
            ($cache:literal, $lookup:expr, $application:expr, $disposition:expr) => {
                trace_command_authority_decision(
                    envelope.command_id,
                    envelope_digest,
                    $cache,
                    $lookup,
                    self.admission_lifecycle,
                    $application,
                    $disposition,
                )
            };
        }
        if let Some(error) = self.take_authority_failure(envelope.command_id, envelope_digest) {
            trace_decision!(
                "miss",
                authority_error_lookup(&error),
                None,
                authority_error_disposition(&error)
            );
            return Err(error);
        }
        if let Some(pending) = &self.pending_command_authority {
            // The outstanding lookup orders cache misses, not retries or collisions
            // that retained authority can already settle without touching storage.
            if let Some(result) = self.cached_submission(envelope.command_id, envelope_digest) {
                return result;
            }
            if pending.envelope.command_id == envelope.command_id
                && pending.envelope_digest != envelope_digest
            {
                trace_decision!("miss", "pending", None, "collision");
                return Err(HostAccessError::CommandIdCollision {
                    command_id: envelope.command_id,
                });
            }
            if pending.envelope.command_id != envelope.command_id {
                trace_decision!("miss", "busy", None, "retry_pending");
                return Err(HostAccessError::CommandAuthorityLookup {
                    command_id: envelope.command_id,
                    failure: crate::CommandAuthorityLookupFailure::Busy,
                });
            }
            if self.poll_pending_command_authority() {
                trace_decision!("miss", "pending", None, "retry_pending");
                return Err(HostAccessError::CommandAuthorityLookup {
                    command_id: envelope.command_id,
                    failure: crate::CommandAuthorityLookupFailure::Pending,
                });
            }
            if let Some(error) = self.take_authority_failure(envelope.command_id, envelope_digest) {
                trace_decision!(
                    "miss",
                    authority_error_lookup(&error),
                    None,
                    authority_error_disposition(&error)
                );
                return Err(error);
            }
        }
        if let Some(result) = self.cached_submission(envelope.command_id, envelope_digest) {
            return result;
        }
        let resolution = match self.resolve_durable_submission(
            &envelope,
            envelope_digest,
            reserve_lifecycle_slot,
        ) {
            Ok(resolution) => resolution,
            Err(error) => {
                trace_decision!(
                    "miss",
                    authority_error_lookup(&error),
                    None,
                    authority_error_disposition(&error)
                );
                return Err(error);
            }
        };
        match resolution {
            DurableSubmissionResolution::Replay(status) => {
                trace_decision!("miss", "found", Some(status.application()), "exact_replay");
                Ok(status)
            }
            DurableSubmissionResolution::Fresh { durable_lookup } => self.submit_fresh(
                envelope,
                envelope_digest,
                reserve_lifecycle_slot,
                durable_lookup,
            ),
        }
    }

    fn cached_submission(
        &self,
        command_id: CommandId,
        envelope_digest: [u8; blake3::OUT_LEN],
    ) -> Option<Result<CommandStatus, HostAccessError>> {
        let (cache, prior_digest, status) = if let Some(authority) = self.commands.get(&command_id)
        {
            ("live", authority.envelope_digest, &authority.status)
        } else {
            let archived = self.archived_idempotency.get(&command_id)?;
            // Durable archive retries replay terminal status only for the exact payload.
            ("archive", archived.envelope_digest, &archived.status)
        };
        let exact = prior_digest == envelope_digest;
        trace_command_authority_decision(
            command_id,
            envelope_digest,
            cache,
            "not_consulted",
            self.admission_lifecycle,
            Some(status.application()),
            if exact { "exact_replay" } else { "collision" },
        );
        Some(if exact {
            Ok(status.clone())
        } else {
            Err(HostAccessError::CommandIdCollision { command_id })
        })
    }

    fn submit_fresh(
        &mut self,
        envelope: CommandEnvelope,
        envelope_digest: [u8; blake3::OUT_LEN],
        reserve_lifecycle_slot: bool,
        durable_lookup: &'static str,
    ) -> Result<CommandStatus, HostAccessError> {
        let command_id = envelope.command_id;
        let result = self.submit_fresh_untraced(envelope, envelope_digest, reserve_lifecycle_slot);
        trace_fresh_authority_result(
            command_id,
            envelope_digest,
            durable_lookup,
            self.admission_lifecycle,
            &result,
        );
        result
    }

    fn submit_fresh_untraced(
        &mut self,
        envelope: CommandEnvelope,
        envelope_digest: [u8; blake3::OUT_LEN],
        reserve_lifecycle_slot: bool,
    ) -> Result<CommandStatus, HostAccessError> {
        if self.audit_gate_closed || self.admission_lifecycle == HostLifecycle::Stopped {
            return Err(HostAccessError::CommandEvidenceClosed {
                lifecycle: self.admission_lifecycle,
            });
        }

        if let Err(error) = envelope.command.validate() {
            return self.insert_pre_admission_rejection(
                envelope,
                envelope_digest,
                RejectionReason::Validation {
                    message: error.to_string(),
                },
            );
        }
        if self.admission_lifecycle != HostLifecycle::Running {
            return self.insert_pre_admission_rejection(
                envelope,
                envelope_digest,
                RejectionReason::HostStopping,
            );
        }

        let closes_gate = matches!(&envelope.command, HostCommand::Shutdown);
        if self.queue.len() >= self.command_capacity && !(reserve_lifecycle_slot && closes_gate) {
            return self.insert_pre_admission_rejection(
                envelope,
                envelope_digest,
                RejectionReason::Overloaded {
                    capacity: self.command_capacity,
                },
            );
        }

        let admission = self.next_admission;
        self.next_admission = admission
            .checked_next()
            .ok_or_else(|| protocol_violation("admission sequence exhausted"))?;
        let status = CommandStatus::try_new(
            envelope.command_id,
            Some(admission),
            ApplicationState::Admitted,
            JournalState::Pending,
        )
        .map_err(status_violation)?;
        if closes_gate {
            self.admission_lifecycle = HostLifecycle::Stopping;
            self.shutdown_command_id = Some(envelope.command_id);
        }
        self.queue.push_back(AdmittedEnvelope {
            admission,
            envelope: envelope.clone(),
        });
        self.insert_status(envelope, envelope_digest, status.clone(), None)?;
        Ok(status)
    }
}

/// Cloneable same-thread command and observation handle for [`HostCore`].
///
/// The handle shares only bounded ingress and immutable/query DTO state. It
/// never owns, borrows, locks, or exposes the mutable [`WorldState`].
#[derive(Clone)]
pub struct LocalHostPort {
    shared: Rc<RefCell<SharedHostState>>,
    snapshots: SnapshotHub,
    events: EventHub,
}

impl LocalHostPort {
    /// Number of admitted envelopes not yet processed by the owner.
    #[must_use]
    pub fn queue_depth(&self) -> usize {
        self.shared.borrow().queue.len()
    }
}

impl HostPort for LocalHostPort {
    fn session_id(&self) -> HostSessionId {
        self.shared.borrow().session_id
    }

    fn submit(&mut self, envelope: CommandEnvelope) -> Result<CommandStatus, HostAccessError> {
        self.shared.borrow_mut().submit(envelope, false)
    }

    fn command_status(
        &mut self,
        command_id: CommandId,
    ) -> Result<Option<CommandStatus>, HostAccessError> {
        self.shared.borrow_mut().command_status(command_id)
    }

    fn snapshot_after(
        &mut self,
        after: Option<SnapshotRevision>,
    ) -> Result<Option<Arc<RenderSnapshot>>, HostAccessError> {
        Ok(self.snapshots.snapshot_after(after))
    }

    fn events_after(
        &mut self,
        cursor: ProtocolEventSequence,
        limit: usize,
    ) -> Result<Vec<HostEvent>, HostAccessError> {
        Ok(self
            .shared
            .borrow()
            .events
            .iter()
            .filter(|event| event.sequence > cursor)
            .take(limit)
            .cloned()
            .collect())
    }

    fn poll_events(
        &mut self,
        cursor: super::EventCursor,
        limit: usize,
    ) -> Result<super::EventPoll, HostAccessError> {
        self.events.poll(cursor, limit)
    }

    fn catch_up_events(
        &mut self,
        locator: EventCatchUpLocator,
        limit: usize,
    ) -> Result<EventCatchUp, HostAccessError> {
        self.events.catch_up(locator, limit)
    }
}

#[derive(Debug, Clone, Copy)]
struct InflightJournal {
    command_id: Option<CommandId>,
    scientific_event: Option<EventSequence>,
    shutdown_requirement: Option<ShutdownCommitRequirement>,
    committed_volatile: bool,
}

struct PendingJournalPersistence {
    batch_id: JournalBatchId,
    batch: Arc<PersistenceBatch>,
    authority: PersistenceCommitAuthority,
    requirement: ShutdownCommitRequirement,
}

#[derive(Debug, Clone, Copy)]
struct JournalStallObservation {
    batch_id: JournalBatchId,
    since: ManualInstant,
}

#[derive(Clone)]
struct SnapshotLayerCache {
    revisions: SnapshotLayerRevisions,
    terrain: Arc<TerrainLayerSnapshot>,
    food: Arc<FoodLayerSnapshot>,
    hydrology: Option<Arc<HydrologyLayerSnapshot>>,
}

#[derive(Debug, Clone, Copy, Default)]
struct LayerRefreshStats {
    bulk_allocations: usize,
    newly_allocated_capacity_bytes: usize,
}

impl LayerRefreshStats {
    const fn add_vector<T>(&mut self, capacity: usize) {
        if capacity != 0 {
            self.bulk_allocations = self.bulk_allocations.saturating_add(1);
            self.newly_allocated_capacity_bytes = self
                .newly_allocated_capacity_bytes
                .saturating_add(capacity.saturating_mul(size_of::<T>()));
        }
    }
}

impl SnapshotLayerCache {
    fn new(world: &WorldState) -> (Self, LayerRefreshStats) {
        let terrain = Arc::new(capture_terrain_layer(world));
        let food = Arc::new(capture_food_layer(world));
        let hydrology = world.hydrology().map(capture_hydrology_layer).map(Arc::new);
        let cache = Self {
            revisions: SnapshotLayerRevisions {
                terrain: LayerRevision::new(1),
                food: LayerRevision::new(1),
                hydrology: LayerRevision::new(u64::from(hydrology.is_some())),
            },
            terrain,
            food,
            hydrology,
        };
        let mut stats = LayerRefreshStats::default();
        cache.add_allocation_stats(&mut stats);
        (cache, stats)
    }

    fn refresh(&mut self, world: &WorldState) -> Result<LayerRefreshStats, HostAccessError> {
        let mut stats = LayerRefreshStats::default();
        if !terrain_layer_matches(&self.terrain, world) {
            let terrain = Arc::new(capture_terrain_layer(world));
            stats.add_vector::<TerrainTileSnapshot>(terrain.tiles.capacity());
            self.terrain = terrain;
            self.revisions.terrain = next_layer_revision(self.revisions.terrain, "terrain")?;
        }
        if !food_layer_matches(&self.food, world) {
            let food = Arc::new(capture_food_layer(world));
            stats.add_vector::<f32>(food.cells.capacity());
            self.food = food;
            self.revisions.food = next_layer_revision(self.revisions.food, "food")?;
        }
        match (&self.hydrology, world.hydrology()) {
            (None, None) => {}
            (Some(current), Some(world_hydrology))
                if hydrology_layer_matches(current, world_hydrology) => {}
            (_, next) => {
                self.hydrology = next.map(capture_hydrology_layer).map(Arc::new);
                if let Some(hydrology) = &self.hydrology {
                    add_hydrology_allocation_stats(hydrology, &mut stats);
                }
                self.revisions.hydrology =
                    next_layer_revision(self.revisions.hydrology, "hydrology")?;
            }
        }
        Ok(stats)
    }

    fn snapshot(&self) -> SnapshotLayers {
        SnapshotLayers {
            revisions: self.revisions,
            terrain: Arc::clone(&self.terrain),
            food: Arc::clone(&self.food),
            hydrology: self.hydrology.as_ref().map(Arc::clone),
        }
    }

    fn total_capacity_bytes(&self) -> usize {
        let terrain = self
            .terrain
            .tiles
            .capacity()
            .saturating_mul(size_of::<TerrainTileSnapshot>());
        let food = self.food.cells.capacity().saturating_mul(size_of::<f32>());
        let hydrology = self
            .hydrology
            .as_deref()
            .map_or(0, hydrology_capacity_bytes);
        terrain.saturating_add(food).saturating_add(hydrology)
    }

    fn add_allocation_stats(&self, stats: &mut LayerRefreshStats) {
        stats.add_vector::<TerrainTileSnapshot>(self.terrain.tiles.capacity());
        stats.add_vector::<f32>(self.food.cells.capacity());
        if let Some(hydrology) = &self.hydrology {
            add_hydrology_allocation_stats(hydrology, stats);
        }
    }
}

fn next_layer_revision(
    revision: LayerRevision,
    layer: &'static str,
) -> Result<LayerRevision, HostAccessError> {
    revision
        .checked_next()
        .ok_or_else(|| protocol_violation(format!("{layer} layer revision exhausted")))
}

fn capture_terrain_layer(world: &WorldState) -> TerrainLayerSnapshot {
    let terrain = world.terrain();
    let mut tiles = Vec::with_capacity(terrain.tiles().len());
    tiles.extend(terrain.tiles().iter().map(|tile| TerrainTileSnapshot {
        kind: tile.kind,
        elevation: tile.elevation,
        moisture: tile.moisture,
        accent: tile.accent,
        fertility_bias: tile.fertility_bias,
        temperature_bias: tile.temperature_bias,
        palette_index: tile.palette_index,
    }));
    TerrainLayerSnapshot {
        width: terrain.width(),
        height: terrain.height(),
        cell_size: terrain.cell_size(),
        tiles,
    }
}

fn capture_food_layer(world: &WorldState) -> FoodLayerSnapshot {
    let food = world.food();
    FoodLayerSnapshot {
        width: food.width(),
        height: food.height(),
        cells: food.cells().to_vec(),
    }
}

fn capture_hydrology_layer(hydrology: &scriptbots_core::HydrologyState) -> HydrologyLayerSnapshot {
    let tiles = hydrology.tiles();
    let field = hydrology.field();
    HydrologyLayerSnapshot {
        width: hydrology.width(),
        height: hydrology.height(),
        tiles: tiles
            .tiles()
            .iter()
            .map(|tile| HydrologyTileSnapshot {
                permeability: tile.permeability,
                runoff_bias: tile.runoff_bias,
                basin_rank: tile.basin_rank,
                channel_priority: tile.channel_priority,
                swim_cost: tile.swim_cost,
            })
            .collect(),
        flow_directions: field.flow_directions().to_vec(),
        accumulation: field.accumulation().to_vec(),
        spill_elevation: field.spill_elevation().to_vec(),
        basin_ids: field.basin_ids().to_vec(),
        water_depth: hydrology.water_depth().to_vec(),
    }
}

fn terrain_layer_matches(snapshot: &TerrainLayerSnapshot, world: &WorldState) -> bool {
    let terrain = world.terrain();
    snapshot.width == terrain.width()
        && snapshot.height == terrain.height()
        && snapshot.cell_size == terrain.cell_size()
        && snapshot.tiles.len() == terrain.tiles().len()
        && snapshot
            .tiles
            .iter()
            .zip(terrain.tiles())
            .all(|(snapshot, tile)| {
                snapshot.kind == tile.kind
                    && same_f32(snapshot.elevation, tile.elevation)
                    && same_f32(snapshot.moisture, tile.moisture)
                    && same_f32(snapshot.accent, tile.accent)
                    && same_f32(snapshot.fertility_bias, tile.fertility_bias)
                    && same_f32(snapshot.temperature_bias, tile.temperature_bias)
                    && snapshot.palette_index == tile.palette_index
            })
}

fn food_layer_matches(snapshot: &FoodLayerSnapshot, world: &WorldState) -> bool {
    let food = world.food();
    snapshot.width == food.width()
        && snapshot.height == food.height()
        && same_f32_slice(&snapshot.cells, food.cells())
}

fn hydrology_layer_matches(
    snapshot: &HydrologyLayerSnapshot,
    hydrology: &scriptbots_core::HydrologyState,
) -> bool {
    let tiles = hydrology.tiles();
    let field = hydrology.field();
    snapshot.width == hydrology.width()
        && snapshot.height == hydrology.height()
        && snapshot.tiles.len() == tiles.tiles().len()
        && snapshot
            .tiles
            .iter()
            .zip(tiles.tiles())
            .all(|(snapshot, tile)| {
                same_f32(snapshot.permeability, tile.permeability)
                    && same_f32(snapshot.runoff_bias, tile.runoff_bias)
                    && same_f32(snapshot.basin_rank, tile.basin_rank)
                    && same_f32(snapshot.channel_priority, tile.channel_priority)
                    && same_f32(snapshot.swim_cost, tile.swim_cost)
            })
        && snapshot.flow_directions == field.flow_directions()
        && same_f32_slice(&snapshot.accumulation, field.accumulation())
        && same_f32_slice(&snapshot.spill_elevation, field.spill_elevation())
        && snapshot.basin_ids == field.basin_ids()
        && same_f32_slice(&snapshot.water_depth, hydrology.water_depth())
}

const fn same_f32(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits()
}

fn same_f32_slice(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| same_f32(*left, *right))
}

const fn hydrology_capacity_bytes(snapshot: &HydrologyLayerSnapshot) -> usize {
    snapshot
        .tiles
        .capacity()
        .saturating_mul(size_of::<HydrologyTileSnapshot>())
        .saturating_add(
            snapshot
                .flow_directions
                .capacity()
                .saturating_mul(size_of::<scriptbots_core::HydrologyFlowDirection>()),
        )
        .saturating_add(
            snapshot
                .accumulation
                .capacity()
                .saturating_mul(size_of::<f32>()),
        )
        .saturating_add(
            snapshot
                .spill_elevation
                .capacity()
                .saturating_mul(size_of::<f32>()),
        )
        .saturating_add(
            snapshot
                .basin_ids
                .capacity()
                .saturating_mul(size_of::<u32>()),
        )
        .saturating_add(
            snapshot
                .water_depth
                .capacity()
                .saturating_mul(size_of::<f32>()),
        )
}

const fn add_hydrology_allocation_stats(
    snapshot: &HydrologyLayerSnapshot,
    stats: &mut LayerRefreshStats,
) {
    stats.add_vector::<HydrologyTileSnapshot>(snapshot.tiles.capacity());
    stats
        .add_vector::<scriptbots_core::HydrologyFlowDirection>(snapshot.flow_directions.capacity());
    stats.add_vector::<f32>(snapshot.accumulation.capacity());
    stats.add_vector::<f32>(snapshot.spill_elevation.capacity());
    stats.add_vector::<u32>(snapshot.basin_ids.capacity());
    stats.add_vector::<f32>(snapshot.water_depth.capacity());
}

/// Project per-agent visual detail in the exact order of `world.agents()`.
///
/// Returns an empty vector when capture is disabled. That empty case is the
/// whole point of the option: a headless, server, or analysis host must not be
/// charged for a payload only a drawing frontend can consume (`bd-pcfj`).
///
/// The result is parallel to [`DynamicWorldSnapshot::from_world`]'s `agents`
/// because both walk `arena.iter_handles()` in the same order.
///
/// # Errors
///
/// Returns [`ScientificStateError::MissingAgentRuntime`] when a live arena row
/// has no runtime projection. This mirrors `DynamicWorldSnapshot::from_world`
/// deliberately: a world that cannot produce a trustworthy projection is
/// refused rather than silently published with default-drawn agents, which
/// would render as a plausible picture of a world that does not exist.
fn capture_agent_visuals(
    world: &WorldState,
    enabled: bool,
) -> Result<Vec<DynamicAgentVisuals>, ScientificStateError> {
    if !enabled {
        return Ok(Vec::new());
    }
    let arena = world.agents();
    let mut visuals = Vec::with_capacity(arena.len());
    for (dense_index, id) in arena.iter_handles().enumerate() {
        let runtime =
            world
                .agent_runtime(id)
                .ok_or_else(|| ScientificStateError::MissingAgentRuntime {
                    path: format!("render_snapshot.agent_visuals[{dense_index}].runtime"),
                })?;
        visuals.push(DynamicAgentVisuals::capture(runtime));
    }
    Ok(visuals)
}

/// Project command-applied selection in the exact order of `world.agents()`.
///
/// Ungated, unlike [`capture_agent_visuals`]: selection is a control-plane fact
/// that REST and MCP report even on a host with no renderer, so it cannot ride
/// the drawing option. One byte per agent.
///
/// # Errors
///
/// Returns [`ScientificStateError::MissingAgentRuntime`] when a live arena row
/// has no runtime projection, for the same reason the visual capture does: a
/// world that cannot answer for every agent is refused rather than published
/// with a silent default that would read as "deselected".
/// Newest sequence in the world's applied-intervention ring, or 0 when empty.
///
/// This is the revision signal the snapshot gates on. `seq` is documented as
/// monotonic within the run and starting at 1, so 0 is unambiguously "nothing
/// applied yet" rather than a real record. Gating on the newest seq rather than
/// on the ring's length is what keeps it correct once the bounded ring starts
/// evicting from the front: length can stay constant across an eviction that
/// replaced the contents.
fn latest_intervention_seq(world: &WorldState) -> u64 {
    world
        .applied_interventions()
        .back()
        .map_or(0, |record| record.seq)
}

fn capture_agent_selection(
    world: &WorldState,
) -> Result<Vec<SelectionState>, ScientificStateError> {
    let arena = world.agents();
    let mut selection = Vec::with_capacity(arena.len());
    for (dense_index, id) in arena.iter_handles().enumerate() {
        let runtime =
            world
                .agent_runtime(id)
                .ok_or_else(|| ScientificStateError::MissingAgentRuntime {
                    path: format!("render_snapshot.agent_selection[{dense_index}].runtime"),
                })?;
        selection.push(runtime.selection);
    }
    Ok(selection)
}

/// Allocated capacity of the per-agent payloads published beside `world.agents`.
///
/// Grouped rather than passed as loose `usize` pairs: they are the same kind of
/// quantity, they are always supplied together, and two adjacent bare `usize`
/// arguments are exactly the shape that gets transposed without the compiler
/// noticing.
#[derive(Debug, Clone, Copy, Default)]
struct AgentPayloadCapacities {
    /// Capacity of the gated visual payload.
    visuals: usize,
    /// Capacity of the ungated selection payload.
    selection: usize,
}

fn snapshot_build_stats(
    world: &DynamicWorldSnapshot,
    agents: AgentPayloadCapacities,
    summary_history: &[TickSummary],
    summary_history_capacity: usize,
    summary_history_allocated: bool,
    layers: &SnapshotLayerCache,
    refresh: LayerRefreshStats,
) -> SnapshotBuildStats {
    let dynamic_agent_bytes = world
        .agents
        .capacity()
        .saturating_mul(size_of::<DynamicAgentSnapshot>())
        // Charged here rather than left out: the visual payload scales with
        // agent cardinality exactly like `agents` does, and an accounting that
        // silently omitted it would report a snapshot as costing half what it
        // does the moment a drawing frontend attaches.
        .saturating_add(
            agents
                .visuals
                .saturating_mul(size_of::<DynamicAgentVisuals>()),
        )
        .saturating_add(agents.selection.saturating_mul(size_of::<SelectionState>()));
    let layer_bytes = layers.total_capacity_bytes();
    let summary_history_bytes = summary_history_capacity.saturating_mul(size_of::<TickSummary>());
    SnapshotBuildStats {
        dynamic_agent_count: world.agents.len(),
        summary_history_count: summary_history.len(),
        bulk_allocations: refresh
            .bulk_allocations
            .saturating_add(usize::from(world.agents.capacity() != 0))
            .saturating_add(usize::from(agents.visuals != 0))
            .saturating_add(usize::from(agents.selection != 0))
            .saturating_add(usize::from(
                summary_history_allocated && !summary_history.is_empty(),
            )),
        newly_allocated_capacity_bytes: refresh
            .newly_allocated_capacity_bytes
            .saturating_add(dynamic_agent_bytes)
            .saturating_add(if summary_history_allocated {
                summary_history_bytes
            } else {
                0
            }),
        reused_layer_capacity_bytes: layer_bytes
            .saturating_sub(refresh.newly_allocated_capacity_bytes),
        total_payload_capacity_bytes: dynamic_agent_bytes
            .saturating_add(summary_history_bytes)
            .saturating_add(layer_bytes),
    }
}

fn account_narrative_payload(
    build: &mut SnapshotBuildStats,
    events: &Vec<scriptbots_core::narrative::EventRecord>,
    newly_allocated: bool,
) {
    let mut bytes = events
        .capacity()
        .saturating_mul(size_of::<scriptbots_core::narrative::EventRecord>());
    let mut allocations = usize::from(events.capacity() != 0);
    for event in events {
        bytes = bytes
            .saturating_add(event.metric.capacity())
            .saturating_add(event.human_text.capacity());
        allocations = allocations
            .saturating_add(usize::from(event.metric.capacity() != 0))
            .saturating_add(usize::from(event.human_text.capacity() != 0));
    }
    build.total_payload_capacity_bytes = build.total_payload_capacity_bytes.saturating_add(bytes);
    if newly_allocated {
        build.newly_allocated_capacity_bytes =
            build.newly_allocated_capacity_bytes.saturating_add(bytes);
        build.bulk_allocations = build.bulk_allocations.saturating_add(allocations);
    }
}

fn account_scheduled_payload(
    build: &mut SnapshotBuildStats,
    history: &Vec<ScheduledPatchStatus>,
    newly_allocated: bool,
) {
    let mut bytes = history
        .capacity()
        .saturating_mul(size_of::<ScheduledPatchStatus>());
    let mut allocations = usize::from(history.capacity() != 0);
    for status in history {
        bytes = bytes.saturating_add(status.evidence.retained_heap_bytes());
        allocations = allocations
            .saturating_add(usize::from(status.evidence.scheduled.patch.capacity() != 0));
        match &status.evidence.outcome {
            ScheduledPatchOutcome::Applied { changed_paths } => {
                allocations =
                    allocations.saturating_add(usize::from(changed_paths.capacity() != 0));
                for path in changed_paths {
                    allocations = allocations.saturating_add(usize::from(path.capacity() != 0));
                }
            }
            ScheduledPatchOutcome::Failed(failure) => {
                allocations = allocations
                    .saturating_add(usize::from(failure.code.capacity() != 0))
                    .saturating_add(usize::from(failure.message.capacity() != 0));
            }
        }
        if let JournalState::Failed(failure) = &status.journal {
            bytes = bytes
                .saturating_add(failure.code.capacity())
                .saturating_add(failure.message.capacity());
            allocations = allocations
                .saturating_add(usize::from(failure.code.capacity() != 0))
                .saturating_add(usize::from(failure.message.capacity() != 0));
        }
    }
    build.total_payload_capacity_bytes = build.total_payload_capacity_bytes.saturating_add(bytes);
    if newly_allocated {
        build.newly_allocated_capacity_bytes =
            build.newly_allocated_capacity_bytes.saturating_add(bytes);
        build.bulk_allocations = build.bulk_allocations.saturating_add(allocations);
    }
}

/// Pure synchronous authority for command order and scientific time.
///
/// `HostCore` owns its world and persistence-admission session by value. It
/// spawns no threads and contains no platform runtime, renderer, server,
/// database connection, or mutable-world lock.
pub struct HostCore {
    session_id: HostSessionId,
    world: WorldState,
    persistence: PersistenceAdmissionSession,
    journal: Box<dyn JournalPort>,
    shared: Rc<RefCell<SharedHostState>>,
    snapshots: SnapshotHub,
    events: EventHub,
    summary_history: Arc<Vec<TickSummary>>,
    snapshot_layers: SnapshotLayerCache,
    options: HostCoreOptions,
    playback: PlaybackSnapshot,
    lifecycle: HostLifecycle,
    health: HostHealth,
    revisions: HostRevisions,
    last_now: Option<ManualInstant>,
    cadence_credit: u128,
    next_snapshot: SnapshotRevision,
    last_published_scientific: ScientificRevision,
    /// Config and audit published with the last snapshot. Config also observes the
    /// tick-applied closed flag; ordinary ticks reuse both immutable payloads.
    config: Arc<ScriptBotsConfig>,
    config_audit: Arc<Vec<ConfigAuditEntry>>,
    last_published_config: ConfigRevision,
    applied_interventions: Arc<Vec<AppliedInterventionRecord>>,
    last_published_intervention_seq: u64,
    latest_completed_summary: Option<TickSummary>,
    auto_pause: Option<AutoPauseRule>,
    step_traces: VecDeque<WorldStepTrace>,
    creature_cues: Option<CreatureCueHistory>,
    scientific_commands: VecDeque<AppliedScientificCommand>,
    scientific_command_bytes: usize,
    next_journal_sequence: u64,
    next_lifecycle_command_sequence: u64,
    active_command: Option<AdmittedEnvelope>,
    active_command_started: bool,
    active_journal_batch: Option<Arc<JournalBatch>>,
    indeterminate_journal_batch: Option<Arc<JournalBatch>>,
    retained_journal: Option<Arc<JournalBatch>>,
    retained_blocker: Option<HostBlocker>,
    event_pressure: Option<HostBlocker>,
    inflight_journal: HashMap<JournalBatchId, InflightJournal>,
    pending_journal_persistence: Option<PendingJournalPersistence>,
    // Native liveness observations are not scientific state or checkpoint evidence.
    // Their clock continues while a full-owner capture holds the science cadence.
    journal_stall: Option<JournalStallObservation>,
    journal_stall_last_now: Option<ManualInstant>,
    journal_stall_terminal: bool,
    shutdown_receipt: Option<(JournalBatchId, ShutdownCommitRequirement)>,
    failed_journal_batches: HashSet<JournalBatchId>,
    latched_fault: Option<HostFault>,
    schedule: Option<ScheduledConfigQueue>,
    scheduled_patches: Arc<Vec<ScheduledPatchStatus>>,
    scheduled_barrier: Option<JournalBatchId>,
    scheduled_failure_shutdown: bool,
    /// An organism this host has removed from its world and not yet handed to a
    /// mover (bd-emcv). While it sits here it belongs to NO world, so the host
    /// refuses a second emigration until it is collected.
    outbound_migrant: Option<MigratingAgent>,
    /// An organism handed to this host and awaiting its `Immigrate` command.
    staged_immigrant: Option<MigratingAgent>,
    /// Provenance and local identity of the most recent completed arrival.
    last_arrival: Option<MigrationArrival>,
}

// A browser can publish several scientific steps at once. Keep transient
// combat/meal cues until those frames can be seen. Keep deaths in their own
// queue so even a sustained fight or a feeding crowd cannot hide the kill.
#[derive(Default)]
struct CreatureCueHistory {
    deaths: VecDeque<LocatedWorldVisualEvent>,
    important: VecDeque<LocatedWorldVisualEvent>,
    grazing: VecDeque<LocatedWorldVisualEvent>,
}

impl CreatureCueHistory {
    fn observe(&mut self, world: &WorldState) {
        let oldest = world.tick().0.saturating_sub(26);
        self.deaths.retain(|event| event.tick.0 >= oldest);
        self.important.retain(|event| event.tick.0 >= oldest);
        self.grazing.retain(|event| event.tick.0 >= oldest);
        for event in world.visual_events() {
            let (queue, limit) = match event.event {
                WorldVisualEvent::Eat { .. } => (&mut self.grazing, 128),
                WorldVisualEvent::CombatHit { .. } | WorldVisualEvent::CarcassFeed { .. } => {
                    (&mut self.important, 96)
                }
                WorldVisualEvent::Death {
                    cause:
                        scriptbots_core::DeathCause::CombatCarnivore
                        | scriptbots_core::DeathCause::CombatHerbivore,
                } => (&mut self.deaths, 24),
                _ => continue,
            };
            if queue.len() == limit {
                queue.pop_front();
            }
            queue.push_back(*event);
        }
    }
}

/// Caller-prepared executable resolver for a retained scheduled configuration suffix.
pub type PreparedConfigPatchResolver =
    fn(&ScriptBotsConfig, &serde_json::Value) -> Result<ScriptBotsConfig, String>;

struct ScheduledConfigQueue {
    remaining: VecDeque<ScheduledConfigPatch>,
    // Advance only after the patch reaches the adapter's required commitment.
    completed_sequence: u64,
    resolve: PreparedConfigPatchResolver,
}

/// Sorted structural paths changed between serialized configuration objects.
///
/// Existing objects are compared recursively. Replacing a value, including changing
/// `null` into an object, reports the containing path rather than invented child edits.
#[must_use]
pub fn config_changed_paths(before: &serde_json::Value, after: &serde_json::Value) -> Vec<String> {
    let mut changed = Vec::new();
    changed_config_paths(before, after, "", &mut changed);
    changed
}

fn changed_config_paths(
    before: &serde_json::Value,
    after: &serde_json::Value,
    path: &str,
    changed: &mut Vec<String>,
) {
    if before == after {
        return;
    }
    if let (serde_json::Value::Object(before), serde_json::Value::Object(after)) = (before, after) {
        let keys: std::collections::BTreeSet<_> = before.keys().chain(after.keys()).collect();
        for key in keys {
            let child = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            match (before.get(key), after.get(key)) {
                (Some(before), Some(after)) => changed_config_paths(before, after, &child, changed),
                _ => changed.push(child),
            }
        }
    } else {
        changed.push(path.to_owned());
    }
}

/// Both identities of one completed arrival (bd-emcv).
///
/// The mover needs the destination-local UID to record where the organism went,
/// and that UID does not exist until the world's allocator mints it during
/// application — so it cannot be in the `Immigrate` command and has to be read
/// back from the host afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MigrationArrival {
    /// Island the organism departed from.
    pub origin_island: IslandId,
    /// The organism's UID on the world it departed.
    pub origin_uid: AgentUid,
    /// The UID this world's allocator minted for it.
    pub local_uid: AgentUid,
    /// Completed scientific tick the arrival was applied at.
    pub tick: Tick,
}

impl HostCore {
    /// Construct a host with a nonblocking in-memory volatile journal.
    pub fn new(
        session_id: HostSessionId,
        world: WorldState,
        options: HostCoreOptions,
    ) -> Result<Self, HostCoreBuildError> {
        if options.volatile_event_history_capacity == 0
            || options.volatile_event_history_capacity <= options.scientific_event_capacity
        {
            return Err(HostCoreBuildError::InvalidOptions {
                message: "volatile_event_history_capacity must exceed scientific_event_capacity"
                    .to_owned(),
            });
        }
        Self::with_journal(
            session_id,
            world,
            options,
            Box::new(VolatileJournal::for_session(
                session_id,
                options.volatile_event_history_capacity,
            )),
        )
    }

    /// Construct a host with an injected runtime-neutral journal adapter.
    pub fn with_journal(
        session_id: HostSessionId,
        world: WorldState,
        options: HostCoreOptions,
        journal: Box<dyn JournalPort>,
    ) -> Result<Self, HostCoreBuildError> {
        validate_options(options)?;
        let events = Self::build_event_hub(session_id, options, journal.as_ref())?;
        let persistence = world.bind_persistence(Box::new(NullPersistence))?;
        Self::from_bound_parts(session_id, world, persistence, options, journal, events)
    }

    /// Construct a host from a caller-bound persistence session and injected journal.
    ///
    /// This is the ownership-transfer counterpart to [`Self::with_journal`]:
    /// it consumes the world's existing one-shot persistence session instead
    /// of attempting a conflicting second bind. The session's opaque
    /// world-identity check is validated here and again before every
    /// scientific transition, so a wrong-world pair never constructs.
    pub fn with_journal_and_persistence(
        session_id: HostSessionId,
        world: WorldState,
        options: HostCoreOptions,
        journal: Box<dyn JournalPort>,
        persistence: PersistenceAdmissionSession,
    ) -> Result<Self, HostCoreBuildError> {
        validate_options(options)?;
        persistence.validate_binding(&world)?;
        let events = Self::build_event_hub(session_id, options, journal.as_ref())?;
        Self::from_bound_parts(session_id, world, persistence, options, journal, events)
    }

    fn build_event_hub(
        session_id: HostSessionId,
        options: HostCoreOptions,
        journal: &dyn JournalPort,
    ) -> Result<EventHub, HostCoreBuildError> {
        EventHub::new(
            session_id,
            options.scientific_event_capacity,
            journal.event_reader(session_id),
        )
        .map_err(|error| HostCoreBuildError::InvalidOptions {
            message: error.to_string(),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn from_bound_parts(
        session_id: HostSessionId,
        world: WorldState,
        persistence: PersistenceAdmissionSession,
        options: HostCoreOptions,
        journal: Box<dyn JournalPort>,
        events: EventHub,
    ) -> Result<Self, HostCoreBuildError> {
        if options
            .stop_at_tick
            .is_some_and(|limit| world.tick() > limit)
        {
            return Err(HostCoreBuildError::InvalidOptions {
                message: "stop_at_tick precedes the supplied world's current tick".to_owned(),
            });
        }
        if let Some(error @ ScientificStateError::SenseProvider { .. }) = world.scientific_fault() {
            return Err(error.clone().into());
        }
        events.refresh_genesis_origins(&world, options.genesis_origin_capacity);
        let revisions = HostRevisions {
            control: ControlRevision::new(0),
            scientific: ScientificRevision::new(world.tick().0),
            config: ConfigRevision::new(world.config_revision()),
        };
        let playback = options.initial_playback;
        let lifecycle = HostLifecycle::Running;
        let health = HostHealth::Healthy;
        let (snapshot_layers, layer_refresh) = SnapshotLayerCache::new(&world);
        let dynamic_world = DynamicWorldSnapshot::from_world(&world)?;
        let agent_visuals = Arc::new(capture_agent_visuals(
            &world,
            options.capture_agent_visuals,
        )?);
        let agent_selection = Arc::new(capture_agent_selection(&world)?);
        let summary_history = Arc::new(world.history().cloned().collect::<Vec<_>>());
        let mut build = snapshot_build_stats(
            &dynamic_world,
            AgentPayloadCapacities {
                visuals: agent_visuals.capacity(),
                selection: agent_selection.capacity(),
            },
            &summary_history,
            summary_history.capacity(),
            true,
            &snapshot_layers,
            layer_refresh,
        );
        let latest_completed_summary = world
            .history()
            .next_back()
            .filter(|summary| summary.tick == world.tick())
            .cloned();
        let config = Arc::new(world.config().clone());
        let config_audit = Arc::new(world.config_audit().to_vec());
        let applied_interventions = Arc::new(
            world
                .applied_interventions()
                .iter()
                .cloned()
                .collect::<Vec<_>>(),
        );
        let last_published_intervention_seq = latest_intervention_seq(&world);
        let narrative_events =
            Arc::new(world.narrative_events().iter().cloned().collect::<Vec<_>>());
        account_narrative_payload(&mut build, &narrative_events, true);
        let scheduled_patches = Arc::new(Vec::new());
        let initial_snapshot = Arc::new(RenderSnapshot {
            narrative_events,
            narrative_dropped_events: world.narrative_dropped_events(),
            visual_events: Arc::new(world.visual_events().to_vec()),
            visual_seed: world.agent_substream_protocol_v1().root_seed(),
            visual_dropped_events: world.visual_dropped_events_this_tick(),
            hybrid_count: world
                .agents()
                .iter_handles()
                .filter(|id| {
                    world
                        .agent_runtime(*id)
                        .is_some_and(|runtime| runtime.hybrid)
                })
                .count(),
            session_id,
            revision: SnapshotRevision::new(1),
            revisions,
            playback,
            auto_pause_reason: None,
            lifecycle,
            health: health.clone(),
            command_queue_depth: 0,
            last_applied_command: None,
            completed_summary: latest_completed_summary.clone(),
            summary_history: Arc::clone(&summary_history),
            layers: snapshot_layers.snapshot(),
            build,
            world: dynamic_world,
            agent_visuals,
            agent_selection,
            applied_interventions: Arc::clone(&applied_interventions),
            config: Arc::clone(&config),
            config_audit: Arc::clone(&config_audit),
            scheduled_patches: Arc::clone(&scheduled_patches),
        });
        let snapshots = SnapshotHub::new(initial_snapshot);
        let command_archive_requirement = journal.shutdown_commit_requirement();
        let command_authority_reader = journal.command_authority_reader(session_id);
        let command_authority_required =
            journal.command_authority_mode() == CommandAuthorityMode::DurableRequired;
        let shared = Rc::new(RefCell::new(SharedHostState {
            session_id,
            command_capacity: options.command_capacity,
            next_admission: AdmissionSequence::new(1),
            next_event: ProtocolEventSequence::new(1),
            protocol_event_capacity: options.protocol_event_capacity,
            admission_lifecycle: HostLifecycle::Running,
            audit_gate_closed: false,
            shutdown_command_id: None,
            queue: VecDeque::with_capacity(options.command_capacity),
            commands: HashMap::new(),
            archived_idempotency: HashMap::new(),
            archived_order: VecDeque::new(),
            archived_retention: options.archived_command_capacity,
            command_authority_reader,
            command_authority_required,
            command_archive_requirement,
            pending_command_authority: None,
            resolved_command_authority_failures: HashMap::new(),
            resolved_command_authority_failure_order: VecDeque::new(),
            next_audit_order: 1,
            pending_audit_count: 0,
            pending_audits: VecDeque::with_capacity(options.command_capacity),
            last_applied: None,
            events: VecDeque::with_capacity(options.protocol_event_capacity),
            visible_boundary: AppliedCommand {
                tick: world.tick(),
                revisions,
            },
        }));
        Ok(Self {
            session_id,
            world,
            persistence,
            journal,
            shared,
            snapshots,
            events,
            summary_history: Arc::clone(&summary_history),
            snapshot_layers,
            options,
            playback,
            lifecycle,
            health,
            revisions,
            last_now: None,
            cadence_credit: 0,
            next_snapshot: SnapshotRevision::new(2),
            last_published_scientific: revisions.scientific,
            config: Arc::clone(&config),
            config_audit: Arc::clone(&config_audit),
            last_published_config: revisions.config,
            applied_interventions,
            last_published_intervention_seq,
            latest_completed_summary,
            auto_pause: None,
            step_traces: VecDeque::new(),
            creature_cues: None,
            scientific_commands: VecDeque::new(),
            scientific_command_bytes: 0,
            next_journal_sequence: 1,
            next_lifecycle_command_sequence: session_id.get(),
            active_command: None,
            active_command_started: false,
            active_journal_batch: None,
            indeterminate_journal_batch: None,
            retained_journal: None,
            retained_blocker: None,
            event_pressure: None,
            inflight_journal: HashMap::new(),
            pending_journal_persistence: None,
            journal_stall: None,
            journal_stall_last_now: None,
            journal_stall_terminal: false,
            shutdown_receipt: None,
            failed_journal_batches: HashSet::new(),
            latched_fault: None,
            schedule: None,
            scheduled_patches,
            scheduled_barrier: None,
            scheduled_failure_shutdown: false,
            outbound_migrant: None,
            staged_immigrant: None,
            last_arrival: None,
        })
    }

    /// Create another same-thread handle to the bounded host port.
    #[must_use]
    pub fn local_port(&self) -> LocalHostPort {
        LocalHostPort {
            shared: Rc::clone(&self.shared),
            snapshots: self.snapshots.clone(),
            events: self.events.clone(),
        }
    }

    /// Take ownership of a finite launch schedule before the first drive.
    /// The launch input is independent of the bounded published outcome history
    /// (`archived_command_capacity`); it is not a streaming admission queue.
    /// Snapshot byte accounting covers published outcomes, not this remaining
    /// launch input or all other owner allocations. External command admission
    /// order is unchanged: an action gates a science boundary without entering its FIFO.
    pub fn install_schedule(
        &mut self,
        patches: Vec<ScheduledConfigPatch>,
        resolve: PreparedConfigPatchResolver,
    ) -> Result<(), HostAccessError> {
        if self.last_now.is_some() || self.schedule.is_some() {
            return Err(protocol_violation(
                "scenario schedule must be installed once before driving",
            ));
        }
        let mut previous_tick = self.world.tick();
        for (index, patch) in patches.iter().enumerate() {
            let sequence = u64::try_from(index)
                .ok()
                .and_then(|index| index.checked_add(1));
            let object = patch.decode_patch().map_err(|error| {
                protocol_violation(format!("invalid scheduled patch JSON: {error}"))
            })?;
            if Some(patch.sequence) != sequence
                || !object.is_object()
                || patch.due_tick < previous_tick
            {
                return Err(protocol_violation(
                    "scenario schedule requires contiguous sequences from one, ordered non-past ticks, and object patches",
                ));
            }
            previous_tick = patch.due_tick;
        }
        self.schedule = Some(ScheduledConfigQueue {
            remaining: patches.into(),
            completed_sequence: 0,
            resolve,
        });
        Ok(())
    }

    fn scheduled_commitment_reached(&self, state: &JournalState) -> bool {
        matches!(state, JournalState::Durable)
            || (matches!(state, JournalState::CommittedVolatile)
                && self.journal.shutdown_commit_requirement()
                    == ShutdownCommitRequirement::CommittedVolatile)
    }

    fn update_scheduled_journal(&mut self, batch_id: JournalBatchId, journal: JournalState) {
        if self
            .scheduled_patches
            .iter()
            .any(|status| status.batch_id == batch_id && status.journal != journal)
            && let Some(status) = Arc::make_mut(&mut self.scheduled_patches)
                .iter_mut()
                .find(|status| status.batch_id == batch_id)
        {
            status.journal = journal;
        }
    }

    /// Poll an already-applied action before considering another science step.
    /// The external Step is still in its original queue position throughout this barrier.
    fn service_due_config_patch(&mut self, may_start: bool) -> Result<bool, HostAccessError> {
        if let Some(batch_id) = self.scheduled_barrier {
            let status = self
                .scheduled_patches
                .iter()
                .find(|status| status.batch_id == batch_id)
                .ok_or_else(|| protocol_violation("scheduled action lost its journal status"))?;
            if !self.scheduled_commitment_reached(&status.journal) {
                return Ok(false);
            }
            let schedule = self
                .schedule
                .as_mut()
                .ok_or_else(|| protocol_violation("scheduled action lost its queue"))?;
            let completed = schedule
                .remaining
                .pop_front()
                .ok_or_else(|| protocol_violation("scheduled action lost its queued patch"))?;
            schedule.completed_sequence = completed.sequence;
            self.scheduled_barrier = None;
        }
        if !may_start {
            return Ok(true);
        }
        let Some(schedule) = self.schedule.as_ref() else {
            return Ok(true);
        };
        let Some(scheduled) = schedule.remaining.front().cloned() else {
            return Ok(true);
        };
        if scheduled.due_tick > self.world.tick() {
            return Ok(true);
        }
        if self.latched_fault.is_some() {
            // The failure record has crossed its commitment barrier. Let the
            // existing command fault path terminalize Steps and admit ordered
            // shutdown; it cannot execute science while this fault is latched.
            return Ok(true);
        }
        if scheduled.due_tick < self.world.tick() {
            self.latch_protocol_fault(
                "scheduled_tick_missed",
                format!(
                    "scheduled patch {} was due at {:?}, current tick {:?}",
                    scheduled.sequence,
                    scheduled.due_tick,
                    self.world.tick()
                ),
            )?;
            return Ok(false);
        }
        let resolve = schedule.resolve;
        self.ensure_journal_sequence_available()?;
        let evidence = self.apply_scheduled_patch(scheduled, resolve)?;
        self.journal_scheduled_patch(&evidence)?;
        Ok(false)
    }

    fn apply_scheduled_patch(
        &mut self,
        scheduled: ScheduledConfigPatch,
        resolve: PreparedConfigPatchResolver,
    ) -> Result<ScheduledPatchEvidence, HostAccessError> {
        let next_control = self.revisions.control.checked_next().ok_or_else(|| {
            protocol_violation("control revision exhausted before scheduled patch")
        })?;
        let before = serde_json::to_value(self.world.config())
            .map_err(|error| protocol_violation(error.to_string()))?;
        let resolved = scheduled
            .decode_patch()
            .and_then(|patch| resolve(self.world.config(), &patch));
        // Serialize the candidate before mutation so serialization failure cannot
        // leave an applied configuration without an owner action record.
        // WorldState::apply_config_update stores this exact candidate in
        // self.config; its food-cell clamping does not normalize config fields.
        let candidate = resolved.and_then(|config| {
            serde_json::to_value(&config)
                .map(|value| (config, value))
                .map_err(|error| error.to_string())
        });
        let outcome = match candidate {
            Ok((config, after)) => match self.world.apply_config_update(config) {
                Ok(()) => {
                    self.revisions.control = next_control;
                    self.revisions.config = ConfigRevision::new(self.world.config_revision());
                    let changed_paths = config_changed_paths(&before, &after);
                    ScheduledPatchOutcome::Applied { changed_paths }
                }
                Err(error) => ScheduledPatchOutcome::Failed(ApplicationFailure {
                    code: "scheduled_config_application".to_owned(),
                    message: error.to_string(),
                }),
            },
            Err(message) => ScheduledPatchOutcome::Failed(ApplicationFailure {
                code: "scheduled_config_resolution".to_owned(),
                message,
            }),
        };
        Ok(ScheduledPatchEvidence {
            scheduled,
            boundary: self.applied_boundary(),
            outcome,
        })
    }

    fn journal_scheduled_patch(
        &mut self,
        evidence: &ScheduledPatchEvidence,
    ) -> Result<(), HostAccessError> {
        let batch_id = JournalBatchId::new(self.session_id, self.next_journal_sequence);
        self.next_journal_sequence = self
            .next_journal_sequence
            .checked_add(1)
            .ok_or_else(|| protocol_violation("journal sequence exhausted"))?;
        let batch = Arc::new(
            JournalBatch::new(batch_id, None, None, evidence.boundary, None, None)
                .with_scheduled_patch(evidence.clone()),
        );
        tracing::info!(
            sequence = evidence.scheduled.sequence,
            tick = evidence.boundary.tick.0,
            control_revision = evidence.boundary.revisions.control.get(),
            config_revision = evidence.boundary.revisions.config.get(),
            journal_batch = ?batch_id,
            outcome = ?evidence.outcome,
            "Owner scenario patch application observed; journal commitment pending"
        );
        let history = Arc::make_mut(&mut self.scheduled_patches);
        history.push(ScheduledPatchStatus {
            batch_id,
            evidence: evidence.clone(),
            journal: JournalState::Pending,
        });
        let capacity = self.options.archived_command_capacity.max(1);
        if history.len() > capacity {
            history.drain(..history.len() - capacity);
        }
        self.scheduled_barrier = Some(batch_id);
        if let ScheduledPatchOutcome::Failed(failure) = &evidence.outcome {
            self.latched_fault = Some(HostFault::Scientific {
                tick: self.world.tick(),
                code: failure.code.clone(),
                message: failure.message.clone(),
            });
            self.scheduled_failure_shutdown = true;
        }
        self.active_journal_batch = Some(Arc::clone(&batch));
        let admission = self.try_admit_journal(&batch)?;
        self.finish_journal_admission(&batch, admission, false)?;
        self.active_journal_batch = None;
        self.synchronize_health()?;
        self.request_scheduled_failure_shutdown()?;
        Ok(())
    }

    fn request_scheduled_failure_shutdown(&mut self) -> Result<(), HostAccessError> {
        if self.journal_stall_terminal
            || !self.scheduled_failure_shutdown
            || self.shutdown_command_id().is_some()
        {
            return Ok(());
        }
        match self.request_shutdown() {
            Ok(_)
            | Err(HostAccessError::CommandAuthorityLookup {
                failure:
                    crate::CommandAuthorityLookupFailure::Pending
                    | crate::CommandAuthorityLookupFailure::Busy
                    | crate::CommandAuthorityLookupFailure::Capacity { .. },
                ..
            }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn tick_limit_reached(&self) -> bool {
        self.options
            .stop_at_tick
            .is_some_and(|limit| self.world.tick() >= limit)
    }

    fn request_tick_limit_shutdown(&mut self) -> Result<(), HostAccessError> {
        if !self.tick_limit_reached()
            || self.latched_fault.is_some()
            || self.shutdown_command_id().is_some()
        {
            return Ok(());
        }
        // Stop cadence immediately, even while the reserved lifecycle command waits for
        // journal authority or earlier admissions. No receipt is claimed by this request.
        self.playback.paused = true;
        self.cadence_credit = 0;
        match self.request_shutdown() {
            Ok(_)
            | Err(HostAccessError::CommandAuthorityLookup {
                failure:
                    crate::CommandAuthorityLookupFailure::Pending
                    | crate::CommandAuthorityLookupFailure::Busy
                    | crate::CommandAuthorityLookupFailure::Capacity { .. },
                ..
            }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Clone the thread-safe latest-value snapshot read handle.
    ///
    /// The returned hub owns no command sender and cannot keep native ingress alive.
    #[must_use]
    pub fn snapshot_hub(&self) -> SnapshotHub {
        self.snapshots.clone()
    }

    /// Clone the detached bounded scientific-event reader.
    ///
    /// The returned handle owns no command ingress and cannot keep a native controller alive.
    #[must_use]
    pub fn event_hub(&self) -> EventHub {
        self.events.clone()
    }

    /// Admit or reuse the host-owned ordered shutdown command.
    ///
    /// Native cancellation uses one reserved lifecycle slot after every
    /// command already admitted through [`HostPort`]. The method closes normal
    /// ingress immediately, never bypasses that existing total order, and
    /// returns the same command status on every later call. Candidate identities
    /// retained by either live or archived idempotency authority are skipped,
    /// while the current sequence remains admissible before a successor is required.
    pub fn request_shutdown(&mut self) -> Result<CommandStatus, HostAccessError> {
        if self.journal_stall_terminal {
            return self
                .shutdown_command_status()
                .ok_or(HostAccessError::CommandEvidenceClosed {
                    lifecycle: self.lifecycle,
                });
        }
        self.shared
            .borrow_mut()
            .cancel_pending_non_shutdown_authority();
        if let Some(command_id) = self.shared.borrow().shutdown_command_id {
            return self
                .shared
                .borrow()
                .commands
                .get(&command_id)
                .map(|authority| authority.status.clone())
                .ok_or_else(|| protocol_violation("shutdown command status is missing"));
        }

        loop {
            let sequence = self.next_lifecycle_command_sequence;
            let candidate = CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, sequence);
            let result = self
                .shared
                .borrow_mut()
                .submit(CommandEnvelope::new(candidate, HostCommand::Shutdown), true);
            match result {
                Ok(status) if self.shared.borrow().shutdown_command_id == Some(candidate) => {
                    return Ok(status);
                }
                Ok(_) | Err(HostAccessError::CommandIdCollision { .. }) => {
                    self.next_lifecycle_command_sequence =
                        sequence.checked_add(1).ok_or_else(|| {
                            protocol_violation("lifecycle command sequence exhausted")
                        })?;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Admit a host-owned [`HostCommand::FlushPersistence`] (bd-2mpi).
    ///
    /// Used by the owner when a checkpoint is requested from a host that will not reach
    /// another persistence boundary by itself. The identity comes from the same reserved
    /// lifecycle namespace as shutdown. Exhaustion is checked before submission so an
    /// exhausted flush cannot consume the final shutdown identity or queue unreported work.
    pub fn request_persistence_flush(&mut self) -> Result<CommandStatus, HostAccessError> {
        if self.journal_stall_terminal {
            return Err(HostAccessError::CommandEvidenceClosed {
                lifecycle: self.lifecycle,
            });
        }
        loop {
            let sequence = self.next_lifecycle_command_sequence;
            let advanced = sequence
                .checked_add(1)
                .ok_or_else(|| protocol_violation("lifecycle command sequence exhausted"))?;
            let candidate = CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, sequence);
            let result = self.shared.borrow_mut().submit(
                CommandEnvelope::new(candidate, HostCommand::FlushPersistence),
                false,
            );
            match result {
                Ok(status) => {
                    self.next_lifecycle_command_sequence = advanced;
                    return Ok(status);
                }
                Err(HostAccessError::CommandIdCollision { .. }) => {
                    self.next_lifecycle_command_sequence = advanced;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Stable identity of the admitted ordered shutdown, when one exists.
    #[must_use]
    pub fn shutdown_command_id(&self) -> Option<CommandId> {
        self.shared.borrow().shutdown_command_id
    }

    /// Current two-axis status of the admitted ordered shutdown, when present.
    #[must_use]
    pub fn shutdown_command_status(&self) -> Option<CommandStatus> {
        let shared = self.shared.borrow();
        shared
            .shutdown_command_id
            .and_then(|command_id| shared.commands.get(&command_id))
            .map(|authority| authority.status.clone())
    }

    /// Command currently waiting for durable cache-miss authority, when any.
    ///
    /// Platform owners use this identity only to retain and correlate the exact
    /// ingress envelope until the worker-side lookup reaches a typed outcome.
    #[must_use]
    pub fn pending_command_authority_id(&self) -> Option<CommandId> {
        self.shared
            .borrow()
            .pending_command_authority
            .as_ref()
            .map(|pending| pending.envelope.command_id)
    }

    /// Stable receipt threshold for observers of this owner's journal.
    pub(crate) fn journal_commit_requirement(&self) -> ShutdownCommitRequirement {
        self.journal.shutdown_commit_requirement()
    }

    /// The automatic-pause observation at the latest published stopped boundary.
    #[must_use]
    pub fn auto_pause_reason(&self) -> Option<String> {
        self.auto_pause?;
        let publication = self.snapshots.latest();
        let summary = publication.completed_summary.as_ref()?;
        if !self.playback.paused
            || !publication.playback.paused
            || publication.world.tick != summary.tick.0
            || self.latest_completed_summary.as_ref() != Some(summary)
        {
            return None;
        }
        publication.auto_pause_reason.clone()
    }

    /// Next admission sequence, exposed as a monotonic accounting cursor.
    #[must_use]
    pub(crate) fn admission_cursor(&self) -> AdmissionSequence {
        self.shared.borrow().next_admission
    }

    /// Latest immutable host publication.
    #[must_use]
    pub fn latest_snapshot(&self) -> Arc<RenderSnapshot> {
        self.snapshots.latest()
    }

    /// Enable bounded event history for a client drawing the live creature field.
    /// Headless owners and fast-forward playback can leave it disabled.
    pub fn set_creature_cues_enabled(&mut self, enabled: bool) {
        if enabled && self.creature_cues.is_none() {
            let mut history = CreatureCueHistory::default();
            if !self.has_incomplete_scientific_step() {
                history.observe(&self.world);
            }
            self.creature_cues = Some(history);
        } else if !enabled {
            self.creature_cues = None;
        }
    }

    /// Retained visual events for the active field. A missing iterator means
    /// capture is disabled. Sampling the history does not consume it.
    #[must_use]
    pub fn creature_cues(&self) -> Option<impl Iterator<Item = &LocatedWorldVisualEvent>> {
        self.creature_cues.as_ref().map(|history| {
            history
                .deaths
                .iter()
                .chain(&history.important)
                .chain(&history.grazing)
        })
    }

    fn ensure_complete_inspection_boundary(&self) -> Result<(), HostAccessError> {
        if let Some(error @ ScientificStateError::SenseProvider { .. }) =
            self.world.scientific_fault()
        {
            return Err(error.clone().into());
        }
        Ok(())
    }

    /// Pull bounded selected-brain detail for one client without mutating host or science state.
    /// An incomplete sensing transition cannot supply a completed-tick projection.
    pub fn inspect_brains(
        &self,
        request: &BrainProjectionRequest,
    ) -> Result<BrainProjection, BrainInspectionError> {
        if request.targets.len() > ACTIVATION_CAPTURE_BUDGET {
            return Err(BrainInspectionError::TargetLimitExceeded {
                requested: request.targets.len(),
                limit: ACTIVATION_CAPTURE_BUDGET,
            });
        }
        let latest = self.latest_snapshot();
        let inspection = self.world.inspect_brains(&BrainInspectionRequest {
            client_id: BrainInspectionClientId::new(request.client_id.get()),
            revision: BrainInspectionRevision::new(request.revision.get()),
            targets: request.targets.clone(),
            limits: request.limits,
        })?;
        Ok(BrainProjection {
            source: BrainProjectionSource {
                session_id: self.session_id,
                published_snapshot: latest.revision,
                published_host: latest.revisions,
                inspected_host: self.revisions,
                inspected_tick: self.world.tick(),
            },
            request: request.clone(),
            inspection,
        })
    }

    /// Observe one brain on demand at one immutable owner boundary.
    ///
    /// This does not install a capture probe or inspect other creatures. The owner epoch
    /// is retained even for an absent subject, so remote clients can reject stale worlds.
    pub fn inspect_brain_activity(
        &self,
        uid: AgentUid,
    ) -> Result<crate::inspector::BrainActivityInspection, HostAccessError> {
        self.ensure_complete_inspection_boundary()?;
        let request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(0),
            crate::ProjectionRequestRevision::new(0),
            uid,
        );
        let projection =
            self.inspect_brains(&request)
                .map_err(|error| HostAccessError::ProtocolViolation {
                    message: format!("brain activity inspection failed: {error}"),
                })?;
        crate::inspector::BrainActivityInspection::from_projection(
            self.world.epoch(),
            uid,
            projection,
        )
    }

    /// Read complete canonical genome rows and a separately paged primary-parent diff.
    ///
    /// Both source decoders must declare work within the interactive budget. This explicit
    /// read neither advances science nor installs a capture probe, and absent subjects retain
    /// the exact owner epoch so clients can reject pages from retired worlds.
    pub fn inspect_genome_page(
        &self,
        uid: AgentUid,
        locus_offset: usize,
        delta_offset: usize,
    ) -> Result<crate::inspector::GenomeInspection, HostAccessError> {
        self.ensure_complete_inspection_boundary()?;
        let latest = self.latest_snapshot();
        crate::inspector::GenomeInspection::from_world(
            &self.world,
            BrainProjectionSource {
                session_id: self.session_id,
                published_snapshot: latest.revision,
                published_host: latest.revisions,
                inspected_host: self.revisions,
                inspected_tick: self.world.tick(),
            },
            uid,
            locus_offset,
            delta_offset,
        )
    }

    /// Current queryable health.
    #[must_use]
    pub const fn health(&self) -> &HostHealth {
        &self.health
    }

    /// Read-only diagnostic access to the underlying world state.
    /// A terminal sensing failure can leave an incomplete transition in this live state.
    #[must_use]
    pub const fn world(&self) -> &WorldState {
        &self.world
    }

    /// Include a full digest in the next replay event without advancing science.
    pub const fn request_replay_world_digest(&mut self) {
        self.world.request_replay_world_digest();
    }

    /// Read-only access to the persistence session.
    #[must_use]
    pub const fn persistence(&self) -> &PersistenceAdmissionSession {
        &self.persistence
    }

    /// Current completed scientific tick.
    #[must_use]
    pub const fn world_tick(&self) -> Tick {
        self.world.tick()
    }

    /// Canonical full scientific digest without exposing the mutable world.
    pub fn scientific_digest_v1(&self) -> Result<WorldDigestV1, CharacterizationError> {
        self.world.world_digest_v1()
    }

    /// Read a full digest and its owner provenance without driving or flushing the owner.
    pub fn scientific_digest_cut(&self) -> Result<WorldDigestCut, CharacterizationError> {
        Ok(WorldDigestCut {
            digest: self.world.world_digest_v1()?,
            session_id: self.session_id,
            scientific_revision: self.revisions.scientific,
            config_revision: self.revisions.config,
            scheduled_input_count: self.scheduled_input_count(),
            scientific_commands: self.scientific_commands.iter().cloned().collect(),
        })
    }

    /// Capture a full typed `WorldCheckpointV1` from the owned world at a quiescent boundary.
    pub fn capture_checkpoint_v1(
        &self,
    ) -> Result<scriptbots_core::WorldCheckpointV1, HostAccessError> {
        self.world.capture_checkpoint_quiescent().map_err(|error| {
            HostAccessError::ProtocolViolation {
                message: error.to_string(),
            }
        })
    }

    /// Capture science and its owner provenance without allowing an intervening drive.
    pub fn capture_checkpoint_cut(
        &self,
    ) -> Result<WorldCheckpointCut, scriptbots_core::WorldCheckpointError> {
        Ok(WorldCheckpointCut {
            checkpoint: self.world.capture_checkpoint_quiescent()?,
            session_id: self.session_id,
            scientific_revision: self.revisions.scientific,
            config_revision: self.revisions.config,
            persistence_interval: self.world.config().persistence_interval,
            scheduled_input_count: self.scheduled_input_count(),
        })
    }

    fn scheduled_input_count(&self) -> u64 {
        self.schedule.as_ref().map_or(0, |queue| {
            queue
                .remaining
                .back()
                .map_or(queue.completed_sequence, |patch| patch.sequence)
        })
    }

    /// Capture the complete supported owner/session boundary without draining deferred work.
    ///
    /// Callers must finish the actual science, journal and audit acknowledgements first.
    /// Completed shutdown, faults, pending command authority, migration ownership and every
    /// indeterminate handoff are refused. The resulting data never attests storage durability.
    pub fn capture_host_checkpoint_v1(&self) -> Result<HostCheckpointV1, HostCheckpointError> {
        self.ensure_host_checkpoint_quiescent()?;
        let (world, continuity) = self.world.capture_host_checkpoint_parts_v1()?;
        let events = self.events.capture_checkpoint()?;
        let shared = self.shared.borrow();
        let mut commands: Vec<_> = shared.commands.values().cloned().collect();
        commands.sort_unstable_by_key(|authority| authority.status.command_id());
        let archived = shared
            .archived_order
            .iter()
            .map(|id| {
                shared.archived_idempotency.get(id).cloned().ok_or_else(|| {
                    checkpoint_error(
                        "commands.archive",
                        "archive order lost its canonical identity",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if archived.len() != shared.archived_idempotency.len() {
            return Err(checkpoint_error(
                "commands.archive",
                "archive contains an unordered identity",
            ));
        }
        let state = HostCheckpointStateV1 {
            world_bytes: world.encode()?,
            continuity,
            cut: HostJournalCutV1 {
                session_id: self.session_id,
                last_journal_sequence: self.next_journal_sequence.checked_sub(1).ok_or_else(
                    || checkpoint_error("journal.sequence", "owner journal cursor is zero"),
                )?,
                last_scientific_event_sequence: events
                    .next_sequence
                    .get()
                    .checked_sub(1)
                    .ok_or_else(|| {
                        checkpoint_error("events.sequence", "owner event cursor is zero")
                    })?,
                commitment_requirement: self.journal.shutdown_commit_requirement(),
            },
            persistence_last_admitted_tick: self.persistence.last_admitted_tick(),
            options: self.options,
            revisions: self.revisions,
            playback: self.playback,
            health: self.health.clone(),
            cadence_credit: self.cadence_credit,
            clock_initialized: self.last_now.is_some(),
            next_snapshot: self.next_snapshot,
            last_published_scientific: self.last_published_scientific,
            snapshot: self.snapshots.latest().as_ref().clone(),
            next_lifecycle_command_sequence: self.next_lifecycle_command_sequence,
            next_admission: shared.next_admission,
            next_protocol_event: shared.next_event,
            next_audit_order: shared.next_audit_order,
            commands,
            archived,
            scientific_commands: self
                .scientific_commands
                .iter()
                .map(|entry| ScientificCommandCheckpointV1 {
                    command_id: entry.command_id,
                    admission_sequence: entry.admission_sequence,
                    boundary: entry.boundary,
                    command: entry.command.clone(),
                })
                .collect(),
            last_applied: shared.last_applied,
            visible_boundary: shared.visible_boundary,
            latest_completed_summary: self.latest_completed_summary.clone(),
            auto_pause: self.auto_pause,
            step_traces: self.step_traces.iter().cloned().collect(),
            protocol_events: shared.events.iter().cloned().collect(),
            events,
            schedule: self
                .schedule
                .as_ref()
                .map(|schedule| schedule.remaining.iter().cloned().collect()),
            completed_schedule_sequence: self
                .schedule
                .as_ref()
                .map(|schedule| schedule.completed_sequence),
            scheduled_patches: self.scheduled_patches.as_ref().clone(),
            last_arrival: self.last_arrival,
        };
        let checkpoint = HostCheckpointV1 { state, world };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    /// Capture the complete owner together with its actual settled volatile adapter.
    pub fn capture_volatile_host_checkpoint_v1(
        &self,
    ) -> Result<VolatileHostCheckpointV1, HostCheckpointError> {
        let host = self.capture_host_checkpoint_v1()?;
        let journal = self
            .journal
            .capture_volatile_checkpoint_v1(self.session_id)?;
        let checkpoint = VolatileHostCheckpointV1 { host, journal };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    /// Restore a paired volatile cut with the caller's independently prepared world and sink.
    /// No file-backed journal requirement or persistence adapter is weakened by this path.
    pub fn restore_volatile_host_checkpoint_v1(
        checkpoint: &VolatileHostCheckpointV1,
        world: WorldState,
        persistence: PersistenceAdmissionSession,
        resolver: Option<PreparedConfigPatchResolver>,
        now: ManualInstant,
    ) -> Result<Self, HostCheckpointError> {
        checkpoint.validate()?;
        Self::restore_host_checkpoint_v1(
            &checkpoint.host,
            world,
            persistence,
            Box::new(checkpoint.journal.restore()?),
            resolver,
            now,
        )
    }

    fn ensure_host_checkpoint_quiescent(&self) -> Result<(), HostCheckpointError> {
        let shared = self.shared.borrow();
        if self.lifecycle != HostLifecycle::Running
            || shared.admission_lifecycle != HostLifecycle::Running
            || shared.shutdown_command_id.is_some()
            || self.shutdown_receipt.is_some()
            || self.latched_fault.is_some()
            || self.health.fault().is_some()
            || self.outbound_migrant.is_some()
            || self.staged_immigrant.is_some()
            || !self.failed_journal_batches.is_empty()
            || self.indeterminate_journal_batch.is_some()
            || !shared.resolved_command_authority_failures.is_empty()
            || !shared.resolved_command_authority_failure_order.is_empty()
        {
            return Err(checkpoint_error(
                "owner.quiescence",
                "fault, migration, unobserved authority outcome or shutdown prevents continuation",
            ));
        }
        let pending = [
            (
                HostCheckpointBusy::ScienceAdmission,
                self.persistence.has_pending_batch() || self.persistence.fault().is_some(),
            ),
            (
                HostCheckpointBusy::Commands,
                !shared.queue.is_empty()
                    || self.active_command.is_some()
                    || self.active_command_started
                    || shared.pending_command_authority.is_some(),
            ),
            (
                HostCheckpointBusy::Audit,
                shared.audit_gate_closed
                    || shared.pending_audit_count != 0
                    || !shared.pending_audits.is_empty(),
            ),
            (
                HostCheckpointBusy::Journal,
                self.active_journal_batch.is_some()
                    || self.retained_journal.is_some()
                    || self.retained_blocker.is_some()
                    || !self.inflight_journal.is_empty(),
            ),
            (HostCheckpointBusy::Events, self.event_pressure.is_some()),
            (
                HostCheckpointBusy::Schedule,
                self.scheduled_barrier.is_some() || self.scheduled_failure_shutdown,
            ),
        ];
        if let Some((reason, _)) = pending.into_iter().find(|(_, pending)| *pending) {
            return Err(HostCheckpointError::Busy { reason });
        }
        Ok(())
    }

    /// Reconstitute the original session against an actual continued journal and paired sink.
    ///
    /// `world` must come from [`HostCheckpointV1::restore_world`] and the caller's trusted
    /// registry. `journal` must expose the exact adapter-observed continuation cut. The caller
    /// supplies executable schedule resolution separately. `now` rebases the monotonic clock;
    /// offline wall time contributes no science credit, while captured fractional credit remains.
    pub fn restore_host_checkpoint_v1(
        checkpoint: &HostCheckpointV1,
        world: WorldState,
        mut persistence: PersistenceAdmissionSession,
        journal: Box<dyn JournalPort>,
        resolver: Option<PreparedConfigPatchResolver>,
        now: ManualInstant,
    ) -> Result<Self, HostCheckpointError> {
        checkpoint.validate()?;
        let state = &checkpoint.state;
        if journal.continuation_cut() != Some(state.cut)
            || journal.shutdown_commit_requirement() != state.cut.commitment_requirement
        {
            return Err(checkpoint_error(
                "journal.continuation",
                "fresh, wrong-session or advanced journal prefix",
            ));
        }
        persistence
            .validate_binding(&world)
            .map_err(HostCoreBuildError::from)?;
        if persistence.has_pending_batch() || persistence.last_admitted_tick().is_some() {
            return Err(checkpoint_error(
                "persistence.continuation",
                "sink session is not freshly bound",
            ));
        }
        let (actual_science, actual_continuity) = world.capture_host_checkpoint_parts_v1()?;
        if actual_science.encode()? != state.world_bytes
            || serde_json::to_vec(&actual_continuity)
                .map_err(|error| checkpoint_error("world.continuity.encode", error.to_string()))?
                != serde_json::to_vec(&state.continuity).map_err(|error| {
                    checkpoint_error("checkpoint.continuity.encode", error.to_string())
                })?
        {
            return Err(checkpoint_error(
                "world.continuation",
                "world or raw host continuity differs from artifact",
            ));
        }
        let schedule = match (&state.schedule, resolver) {
            (Some(remaining), Some(resolve)) => Some(ScheduledConfigQueue {
                remaining: remaining.iter().cloned().collect(),
                completed_sequence: state.completed_schedule_sequence.ok_or_else(|| {
                    checkpoint_error(
                        "schedule.cursor",
                        "installed schedule lost completed cursor",
                    )
                })?,
                resolve,
            }),
            (None, None) => None,
            _ => {
                return Err(checkpoint_error(
                    "schedule.resolver",
                    "prepared resolver does not match captured schedule",
                ));
            }
        };
        persistence
            .restore_admission_cursor(&world, state.persistence_last_admitted_tick)
            .map_err(HostCoreBuildError::from)?;
        let mut host = Self::with_journal_and_persistence(
            checkpoint.session_id(),
            world,
            state.options,
            journal,
            persistence,
        )?;
        host.events.restore_checkpoint(&state.events)?;
        host.restore_checkpoint_observers(state)?;
        host.schedule = schedule;
        host.scheduled_patches =
            if state.snapshot.scheduled_patches.as_ref() == &state.scheduled_patches {
                Arc::clone(&state.snapshot.scheduled_patches)
            } else {
                Arc::new(state.scheduled_patches.clone())
            };
        host.playback = state.playback;
        host.health = state.health.clone();
        host.revisions = state.revisions;
        host.cadence_credit = state.cadence_credit;
        host.last_now = state.clock_initialized.then_some(now);
        host.next_journal_sequence = state
            .cut
            .last_journal_sequence
            .checked_add(1)
            .ok_or_else(|| checkpoint_error("journal.sequence", "journal cursor exhausted"))?;
        host.next_lifecycle_command_sequence = state.next_lifecycle_command_sequence;
        host.last_arrival = state.last_arrival;
        Ok(host)
    }

    /// Rebuild a paused owner through an independently verified durable journal suffix.
    ///
    /// The caller must supply every suffix batch in journal order. Successful scheduled
    /// actions must be followed by their triggering command, whose admission retains the
    /// boundary before those actions. Protocol validation and optimistic revision rejections
    /// replay through the same admission and audit paths. Automatic science, concurrent
    /// admissions, pressure-dependent rejections, failed applications, migration handoffs
    /// and shutdown are outside this recovery format.
    /// The supplied journal must compare each generated batch with the retained source,
    /// including its scientific and persistence payloads, before issuing a durable receipt.
    /// Its paired persistence sink must acknowledge those receipts without writing again.
    /// The caller must also verify complete consumption and recheck the durable source/head
    /// under the writer lease before publishing or continuing the returned checkpoint.
    ///
    /// Recovery reconstructs scientific state and command authority. Historical renderer
    /// polling, publication timing and transient pressure are not recorded in this suffix.
    /// No elapsed wall time or automatic simulation credit is introduced during recovery.
    #[allow(clippy::too_many_lines)]
    pub fn recover_paused_checkpoint_tail_v1(
        checkpoint: &HostCheckpointV1,
        world: WorldState,
        persistence: PersistenceAdmissionSession,
        journal: Box<dyn JournalPort>,
        records: &[HostCheckpointTailRecordV1],
        expected_cut: HostJournalCutV1,
        resolver: Option<PreparedConfigPatchResolver>,
    ) -> Result<HostCheckpointV1, HostCheckpointError> {
        checkpoint.validate()?;
        let source_cut = checkpoint.journal_cut();
        let count = u64::try_from(records.len())
            .map_err(|_| checkpoint_error("recovery.limit", "record count overflow"))?;
        if records.len() > MAX_HOST_CHECKPOINT_ENTRIES
            || source_cut.session_id != expected_cut.session_id
            || source_cut.commitment_requirement != ShutdownCommitRequirement::Durable
            || expected_cut.commitment_requirement != ShutdownCommitRequirement::Durable
            || source_cut.last_journal_sequence.checked_add(count)
                != Some(expected_cut.last_journal_sequence)
            || expected_cut.last_scientific_event_sequence
                < source_cut.last_scientific_event_sequence
        {
            return Err(checkpoint_error(
                "recovery.cut",
                "suffix must be a bounded, complete durable journal prefix in the same session",
            ));
        }
        if !checkpoint.playback().paused {
            return Err(checkpoint_error(
                "recovery.playback",
                "the saved owner must be paused before manual suffix recovery",
            ));
        }
        if journal.command_authority_mode() != CommandAuthorityMode::ProcessLocal {
            return Err(checkpoint_error(
                "recovery.authority",
                "offline replay must apply commands against restored local authority",
            ));
        }
        if !journal
            .persistence_commit_authority()
            .is_some_and(|authority| persistence.accepts_commit_authority(&authority))
        {
            return Err(checkpoint_error(
                "recovery.persistence",
                "recovery journal and persistence sink must share commit authority",
            ));
        }

        // Reject unsupported traces before admitting any work. In particular, an
        // admission observed before the previous application is concurrent ingress,
        // whose ordering cannot be reconstructed by this serial replay driver.
        let mut next_admission = checkpoint.state.next_admission;
        let mut boundary = checkpoint.state.visible_boundary;
        let mut scheduled_boundary = boundary;
        let remaining_schedule = checkpoint.remaining_schedule().unwrap_or_default();
        let mut next_scheduled = 0;
        let mut pending_schedule = false;
        let mut identities = HashSet::with_capacity(records.len());
        for record in records {
            let evidence = match record {
                HostCheckpointTailRecordV1::Command(evidence) => evidence,
                HostCheckpointTailRecordV1::ScheduledPatch(evidence) => {
                    evidence.validate().map_err(|error| {
                        checkpoint_error("recovery.schedule", error)
                    })?;
                    let next_control = scheduled_boundary
                        .revisions
                        .control
                        .checked_next()
                        .ok_or_else(|| {
                            checkpoint_error("recovery.schedule", "control revision exhausted")
                        })?;
                    let expected_boundary = AppliedCommand {
                        tick: boundary.tick,
                        revisions: HostRevisions {
                            control: next_control,
                            scientific: scheduled_boundary.revisions.scientific,
                            config: ConfigRevision::new(
                                scheduled_boundary.revisions.config.get().saturating_add(1),
                            ),
                        },
                    };
                    if remaining_schedule.get(next_scheduled) != Some(&evidence.scheduled)
                        || evidence.scheduled.due_tick != boundary.tick
                        || evidence.boundary != expected_boundary
                        || !matches!(evidence.outcome, ScheduledPatchOutcome::Applied { .. })
                    {
                        return Err(checkpoint_error(
                            "recovery.schedule",
                            "scheduled suffix must apply the exact saved due statements in order",
                        ));
                    }
                    scheduled_boundary = evidence.boundary;
                    next_scheduled += 1;
                    pending_schedule = true;
                    continue;
                }
            };
            evidence
                .validate()
                .map_err(|error| checkpoint_error("recovery.lifecycle", error.to_string()))?;
            let envelope = evidence.envelope();
            let terminal = evidence.terminal().ok_or_else(|| {
                checkpoint_error("recovery.lifecycle", "missing terminal application")
            })?;
            let consumes_admission = evidence.admission_sequence().is_some();
            let supported_terminal = match terminal.application() {
                ApplicationState::Applied(_) => {
                    evidence.admission_sequence() == Some(next_admission)
                }
                ApplicationState::Rejected(RejectionReason::Validation { .. }) => {
                    !consumes_admission
                        && !pending_schedule
                        && terminal.boundary() == boundary
                }
                ApplicationState::Rejected(
                    RejectionReason::ControlRevisionConflict { .. }
                    | RejectionReason::ScientificRevisionConflict { .. }
                    | RejectionReason::ConfigRevisionConflict { .. },
                ) => {
                    evidence.admission_sequence() == Some(next_admission)
                        && terminal.boundary() == scheduled_boundary
                }
                _ => false,
            };
            if !supported_terminal
                || evidence
                    .transitions()
                    .first()
                    .map(CommandLifecycleTransition::boundary)
                    != Some(boundary)
                || !identities.insert(envelope.command_id)
            {
                return Err(checkpoint_error(
                    "recovery.lifecycle",
                    "suffix requires distinct serial applied or deterministically rejected commands",
                ));
            }
            let supported = match &envelope.command {
                HostCommand::Resume
                | HostCommand::Shutdown
                | HostCommand::Emigrate { .. }
                | HostCommand::Immigrate { .. } => false,
                HostCommand::UpdateSimulation(update) => update.paused != Some(false),
                _ => true,
            };
            if !supported
                || (envelope.command_id.client_namespace() == LIFECYCLE_COMMAND_NAMESPACE
                    && *envelope
                        != CommandEnvelope::new(
                            envelope.command_id,
                            HostCommand::FlushPersistence,
                        ))
            {
                return Err(checkpoint_error(
                    "recovery.command",
                    "suffix contains an unsupported running, migration or lifecycle command",
                ));
            }
            if (pending_schedule && (!consumes_admission || !envelope.command.requests_step()))
                || (consumes_admission
                    && envelope.command.requests_step()
                    && remaining_schedule
                        .get(next_scheduled)
                        .is_some_and(|patch| patch.due_tick <= boundary.tick))
            {
                return Err(checkpoint_error(
                    "recovery.schedule",
                    "suffix science requires every preceding due action and its original command",
                ));
            }
            if consumes_admission {
                next_admission = next_admission.checked_next().ok_or_else(|| {
                    checkpoint_error("recovery.admission", "admission sequence exhausted")
                })?;
            }
            boundary = terminal.boundary();
            scheduled_boundary = boundary;
            pending_schedule = false;
        }
        if pending_schedule {
            return Err(checkpoint_error(
                "recovery.schedule",
                "scheduled suffix ends before its original triggering command completed",
            ));
        }

        let now = ManualInstant::from_nanos(0);
        let mut owner = Self::restore_host_checkpoint_v1(
            checkpoint,
            world,
            persistence,
            journal,
            resolver,
            now,
        )?;
        let mut group_start = 0;
        for (command_index, record) in records.iter().enumerate() {
            let HostCheckpointTailRecordV1::Command(evidence) = record else {
                continue;
            };
            let scheduled_records = &records[group_start..command_index];
            let envelope = evidence.envelope();
            let mut port = owner.local_port();
            let submitted = if envelope.command_id.client_namespace() == LIFECYCLE_COMMAND_NAMESPACE {
                owner.request_persistence_flush()?
            } else {
                port.submit(envelope.clone())?
            };
            if submitted.command_id() != envelope.command_id
                || submitted.admission_sequence() != evidence.admission_sequence()
                || evidence
                    .transitions()
                    .first()
                    .map(CommandLifecycleTransition::application)
                    != Some(submitted.application())
            {
                return Err(checkpoint_error(
                    "recovery.admission",
                    "restored authority differs from the original admission or rejection",
                ));
            }
            let terminal = evidence.terminal().ok_or_else(|| {
                checkpoint_error("recovery.lifecycle", "missing terminal application")
            })?;
            let mut settled = false;
            let mut observed_schedules = 0;
            // Each saved action crosses the same durability barrier before its original
            // command can run. Bound stalled adapters per retained record without time.
            let poll_budget = 64 * (scheduled_records.len() + 1);
            for _ in 0..poll_budget {
                let receipt = owner.drive_with_automatic_step_limit(now, 0)?;
                if receipt.automatic_steps_due != 0
                    || !owner.playback.paused
                    || owner.health.fault().is_some()
                    || owner.lifecycle != HostLifecycle::Running
                {
                    return Err(checkpoint_error(
                        "recovery.drive",
                        "manual suffix left the paused, nonfaulted owner boundary",
                    ));
                }
                while let Some(HostCheckpointTailRecordV1::ScheduledPatch(expected)) =
                    scheduled_records.get(observed_schedules)
                {
                    let sequence = source_cut.last_journal_sequence
                        + u64::try_from(group_start + observed_schedules + 1)
                            .map_err(|_| checkpoint_error("recovery.limit", "record count overflow"))?;
                    let batch_id = JournalBatchId::new(source_cut.session_id, sequence);
                    let Some(actual) = owner
                        .scheduled_patches
                        .iter()
                        .find(|status| status.batch_id == batch_id)
                    else {
                        break;
                    };
                    if &actual.evidence != expected {
                        return Err(checkpoint_error(
                            "recovery.schedule",
                            "replayed scheduled action differs from its original evidence",
                        ));
                    }
                    observed_schedules += 1;
                }
                let status = port.command_status(envelope.command_id)?.ok_or_else(|| {
                    checkpoint_error("recovery.application", "replayed command lost its authority")
                })?;
                if matches!(status.application(), ApplicationState::Admitted) {
                    continue;
                }
                if status.application() != terminal.application()
                    || owner.applied_boundary() != terminal.boundary()
                {
                    return Err(checkpoint_error(
                        "recovery.application",
                        "replayed command differs from its recorded terminal boundary",
                    ));
                }
                if status.journal() == &JournalState::Durable
                    && owner.ensure_host_checkpoint_quiescent().is_ok()
                {
                    if observed_schedules != scheduled_records.len() {
                        return Err(checkpoint_error(
                            "recovery.schedule",
                            "replayed command did not reproduce all preceding scheduled records",
                        ));
                    }
                    settled = true;
                    break;
                }
            }
            if !settled {
                return Err(checkpoint_error(
                    "recovery.journal",
                    "replay verifier did not durably settle the original command batch",
                ));
            }
            group_start = command_index + 1;
        }
        if owner.journal.continuation_cut() != Some(expected_cut) {
            return Err(checkpoint_error(
                "recovery.cut",
                "verified journal did not reach the complete expected suffix boundary",
            ));
        }
        let recovered = owner.capture_host_checkpoint_v1()?;
        if recovered.journal_cut() != expected_cut {
            return Err(checkpoint_error(
                "recovery.cut",
                "reconstructed owner and verified journal disagree at the recovered boundary",
            ));
        }
        Ok(recovered)
    }

    fn restore_checkpoint_observers(
        &mut self,
        state: &HostCheckpointStateV1,
    ) -> Result<(), HostCheckpointError> {
        let scientific_commands: VecDeque<_> = state
            .scientific_commands
            .iter()
            .map(|entry| AppliedScientificCommand {
                command_id: entry.command_id,
                admission_sequence: entry.admission_sequence,
                boundary: entry.boundary,
                command: entry.command.clone(),
            })
            .collect();
        let scientific_command_bytes =
            scientific_commands
                .iter()
                .try_fold(0_usize, |total, entry| {
                    scientific_command_retained_bytes(&entry.command)
                        .and_then(|bytes| total.checked_add(bytes))
                        .filter(|total| *total <= MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES)
                        .ok_or_else(|| {
                            checkpoint_error(
                                "scientific_commands.bytes",
                                "restored scientific command allocations exceed byte bound",
                            )
                        })
                })?;
        {
            let mut shared = self.shared.borrow_mut();
            shared.next_admission = state.next_admission;
            shared.next_event = state.next_protocol_event;
            shared.next_audit_order = state.next_audit_order;
            shared.last_applied = state.last_applied;
            shared.visible_boundary = state.visible_boundary;
            shared.events = state.protocol_events.iter().cloned().collect();
            shared.commands = state
                .commands
                .iter()
                .cloned()
                .map(|authority| (authority.status.command_id(), authority))
                .collect();
            shared.archived_idempotency = state
                .archived
                .iter()
                .cloned()
                .map(|authority| (authority.status.command_id(), authority))
                .collect();
            shared.archived_order = state
                .archived
                .iter()
                .map(|authority| authority.status.command_id())
                .collect();
        }
        let snapshot = &state.snapshot;
        // JSON's growing Vec decoder can retain spare capacity that live layer capture
        // never allocated. Copy the decoded payloads into the same exact-sized vectors
        // as capture before they become the reused layer cache; future build statistics
        // must measure those real allocations, not the decoder's growth history.
        let layers = SnapshotLayerCache {
            revisions: snapshot.layers.revisions,
            terrain: Arc::new(snapshot.layers.terrain.as_ref().clone()),
            food: Arc::new(snapshot.layers.food.as_ref().clone()),
            hydrology: snapshot
                .layers
                .hydrology
                .as_ref()
                .map(|layer| Arc::new(layer.as_ref().clone())),
        };
        let mut restored_snapshot = snapshot.clone();
        restored_snapshot.layers = layers.snapshot();
        self.snapshots = SnapshotHub::new(Arc::new(restored_snapshot));
        self.next_snapshot = state.next_snapshot;
        self.last_published_scientific = state.last_published_scientific;
        self.summary_history = Arc::clone(&snapshot.summary_history);
        self.config = Arc::clone(&snapshot.config);
        self.config_audit = Arc::clone(&snapshot.config_audit);
        self.last_published_config = snapshot.revisions.config;
        self.applied_interventions = Arc::clone(&snapshot.applied_interventions);
        self.last_published_intervention_seq = snapshot
            .applied_interventions
            .last()
            .map_or(0, |record| record.seq);
        self.latest_completed_summary
            .clone_from(&state.latest_completed_summary);
        self.auto_pause = state.auto_pause;
        self.step_traces = state.step_traces.iter().cloned().collect();
        self.scientific_commands = scientific_commands;
        self.scientific_command_bytes = scientific_command_bytes;
        self.snapshot_layers = layers;
        Ok(())
    }

    /// Capture focused inspector data without sharing the world or its evaluator.
    pub fn inspect_agent(
        &self,
        uid: AgentUid,
        max_contributors: usize,
    ) -> Result<Option<crate::channel::AgentInspectorData>, HostAccessError> {
        self.inspect_agent_with_attribution(uid, Some(max_contributors), 0, true)
    }

    /// Read bounded selected-creature detail without recomputing sensor attribution.
    /// This is an observation of the current owner boundary and never advances time.
    pub fn inspect_agent_basic(
        &self,
        uid: AgentUid,
    ) -> Result<Option<crate::channel::AgentInspectorData>, HostAccessError> {
        self.inspect_agent_with_attribution(uid, None, 0, false)
    }

    /// Read filtered debug rows from a completed scientific boundary.
    /// An incomplete sensing transition cannot supply any rows, even for an empty query.
    pub fn debug_agents(
        &self,
        query: AgentDebugQuery,
    ) -> Result<Vec<AgentDebugInfo>, HostAccessError> {
        self.ensure_complete_inspection_boundary()?;
        Ok(self.world.agent_debug_view(query))
    }

    fn validate_inspector_request(
        max_contributors: Option<usize>,
        genome_offset: usize,
    ) -> Result<(), HostAccessError> {
        if max_contributors.is_some_and(|limit| limit > crate::channel::MAX_INSPECTOR_CONTRIBUTORS)
        {
            return Err(HostAccessError::ProtocolViolation {
                message: "sensor explanation contributor limit exceeded".to_owned(),
            });
        }
        let page_size = crate::channel::INSPECTOR_GENOME_PAGE_SIZE;
        if !genome_offset.is_multiple_of(page_size)
            || genome_offset.checked_add(page_size).is_none()
        {
            return Err(HostAccessError::ProtocolViolation {
                message: "invalid genome page offset".to_owned(),
            });
        }
        Ok(())
    }

    pub(crate) fn inspect_agent_with_attribution(
        &self,
        uid: AgentUid,
        max_contributors: Option<usize>,
        genome_offset: usize,
        include_genome: bool,
    ) -> Result<Option<crate::channel::AgentInspectorData>, HostAccessError> {
        Self::validate_inspector_request(max_contributors, genome_offset)?;
        self.ensure_complete_inspection_boundary()?;
        let page_size = crate::channel::INSPECTOR_GENOME_PAGE_SIZE;
        let Some(id) = self
            .world
            .agents()
            .iter_handles()
            .find(|id| self.world.agent_uid(*id) == Some(uid))
        else {
            return Ok(None);
        };
        let Some(runtime) = self.world.agent_runtime(id) else {
            return Ok(None);
        };
        let index =
            self.world
                .agents()
                .index_of(id)
                .ok_or_else(|| HostAccessError::ProtocolViolation {
                    message: "inspected agent missing its dense index".to_owned(),
                })?;
        let body = self.world.agents().columns().snapshot(index);
        let latest = self.latest_snapshot();
        let genome_browser =
            if include_genome && let Some(envelope) = self.world.agent_brain_genome(id) {
                let parents: Vec<_> = envelope
                    .provenance()
                    .parents
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                let parent = parents.first().and_then(|parent_uid| {
                    self.world.agents().iter_handles().find_map(|handle| {
                        (self.world.agent_uid(handle) == Some(*parent_uid))
                            .then(|| self.world.agent_brain_genome(handle))
                            .flatten()
                    })
                });
                self.world
                    .brain_registry()
                    .family_by_id(envelope.family_id())
                    .map(|codec| {
                        scriptbots_core::genome_browser::GenomeBrowserViewModel::build(
                            codec,
                            uid,
                            self.world.agents().columns().generations()[index].0,
                            self.world.tick(),
                            envelope,
                            parent,
                            parents,
                            None,
                            None,
                            genome_offset,
                            page_size,
                        )
                    })
                    .transpose()
                    .map_err(|error| HostAccessError::ProtocolViolation {
                        message: format!("genome inspection failed: {error}"),
                    })?
            } else {
                None
            };
        Ok(Some(crate::channel::AgentInspectorData {
            source: BrainProjectionSource {
                session_id: self.session_id,
                published_snapshot: latest.revision,
                published_host: latest.revisions,
                inspected_host: self.revisions,
                inspected_tick: self.world.tick(),
            },
            publication: latest,
            epoch: self.world.epoch(),
            uid,
            health: body.health,
            age: body.age,
            generation: body.generation.0,
            life: crate::channel::AgentLifeData::from(runtime),
            physiology: crate::channel::AgentPhysiologyData::from(runtime),
            sensors: runtime.sensors,
            outputs: runtime.outputs,
            brain_bound: runtime.brain.is_bound(),
            brain_descriptor: runtime.brain.describe().into_owned(),
            mutation_rates: runtime.mutation_rates,
            trait_modifiers: runtime.trait_modifiers,
            eye_direction: runtime.eye_direction,
            eye_fov: runtime.eye_fov,
            genome_browser,
            sensor_attribution: max_contributors
                .and_then(|limit| self.world.explain_sensors(id, limit)),
        }))
    }

    /// Collect the organism a completed [`HostCommand::Emigrate`] removed from
    /// this world (bd-emcv).
    ///
    /// THIS IS THE OUT-OF-BAND HALF OF THE MIGRATION SEAM. The command carries
    /// only the UID, because `HostCommand` is `Clone + Serialize` and a live
    /// `Box<dyn BrainRunner>` is neither; the organism therefore travels through
    /// this slot instead of through the envelope. The journal still records the
    /// move, because the command that names it is what gets journaled.
    ///
    /// Returns `None` when nothing is waiting. **The caller that takes the value
    /// owns the only copy of a living organism** — dropping it deletes an agent
    /// from the run with no death record, which is why the host refuses a second
    /// emigration while this slot is occupied rather than overwriting it.
    pub const fn take_outbound_migrant(&mut self) -> Option<MigratingAgent> {
        self.outbound_migrant.take()
    }

    /// Whether an emigrated organism is waiting to be collected.
    #[must_use]
    pub const fn has_outbound_migrant(&self) -> bool {
        self.outbound_migrant.is_some()
    }

    /// Hand an organism to this host so a later [`HostCommand::Immigrate`] can
    /// admit it (bd-emcv).
    ///
    /// Staging is not admission: nothing enters the world and no journal record
    /// is written until the command applies. That ordering is what keeps the
    /// arrival on the command pipeline, where every other world mutation lives.
    ///
    /// # Errors
    ///
    /// Returns the organism straight back if a different one is already staged.
    /// Silently replacing it would destroy a living agent, so the refusal hands
    /// ownership to the caller rather than making the host the place an organism
    /// can vanish.
    pub fn stage_immigrant(&mut self, migrant: MigratingAgent) -> Result<(), Box<MigratingAgent>> {
        if self.staged_immigrant.is_some() {
            return Err(Box::new(migrant));
        }
        self.staged_immigrant = Some(migrant);
        Ok(())
    }

    /// Whether an organism is staged and awaiting its `Immigrate` command.
    #[must_use]
    pub const fn has_staged_immigrant(&self) -> bool {
        self.staged_immigrant.is_some()
    }

    /// Take back a staged organism that will not be admitted after all.
    ///
    /// Exists so a mover that fails a barrier between staging and commanding can
    /// return the organism to its source instead of leaking it.
    pub const fn unstage_immigrant(&mut self) -> Option<MigratingAgent> {
        self.staged_immigrant.take()
    }

    /// Both identities of the most recent completed arrival, if any.
    ///
    /// The destination-local UID is minted during application, so it cannot be
    /// in the command and has to be read back here.
    #[must_use]
    pub const fn last_arrival(&self) -> Option<MigrationArrival> {
        self.last_arrival
    }

    /// Read the owned world through a closure, without handing out a borrow.
    ///
    /// Every mutating entry point on this type takes `&mut self`, so a reader cannot
    /// interleave with a running step. A terminal sensing failure can leave an incomplete
    /// transition for diagnosis; inspect the world's scientific fault before treating this
    /// live state as a completed boundary. Published snapshots retain the last completed
    /// projection in that case. Returning `&WorldState` directly would let a caller hold
    /// that borrow across a barrier in a future refactor; a closure cannot escape.
    ///
    /// Exists because science readouts (per-island species, lineage, gene flow) need the
    /// biology, and `scientific_digest_v1` only proves two worlds are identical -- it
    /// cannot say what evolved in either one.
    pub fn with_world<R>(&self, read: impl FnOnce(&WorldState) -> R) -> R {
        read(&self.world)
    }

    /// Nominal automatic cadence configured for this host.
    #[must_use]
    pub const fn tick_period_nanos(&self) -> u64 {
        self.options.tick_period_nanos
    }

    /// Maximum automatic science work one drive boundary may perform.
    #[must_use]
    pub const fn max_automatic_steps_per_drive(&self) -> usize {
        self.options.max_automatic_steps_per_drive
    }

    /// Current scheduling interest for a platform-owned driver.
    #[must_use]
    pub fn drive_interest(&self) -> HostDriveInterest {
        // A later authority lookup or an earlier scientific-fault drain cannot
        // hide terminal journal/protocol failure. Preserve its evidence and stop.
        if self.journal_stall_terminal
            || matches!(
                &self.latched_fault,
                Some(HostFault::Journal { .. } | HostFault::Protocol { .. })
            )
        {
            return HostDriveInterest::Faulted;
        }
        if self.shared.borrow().pending_command_authority.is_some() {
            return HostDriveInterest::Draining;
        }
        if self.lifecycle == HostLifecycle::Stopped {
            return if self.scheduled_failure_shutdown {
                HostDriveInterest::Faulted
            } else {
                HostDriveInterest::Terminated
            };
        }
        // A failed scheduled action still owes its own journal commitment,
        // terminal receipts for earlier admitted Steps, and ordered shutdown.
        // Keep the native owner alive for those obligations, while a secondary
        // journal/finalization failure retains the ordinary terminal fault path.
        if self.scheduled_failure_shutdown
            && matches!(&self.latched_fault, Some(HostFault::Scientific { code, .. })
                if code == "scheduled_config_application" || code == "scheduled_config_resolution")
            && self.failed_journal_batches.is_empty()
        {
            return if self.retained_journal.is_some() && !self.journal_full_retry_needed() {
                HostDriveInterest::WakeOnly
            } else {
                HostDriveInterest::Draining
            };
        }
        if matches!(&self.latched_fault, Some(HostFault::Scientific { .. }))
            && (!self.inflight_journal.is_empty() || self.journal_full_retry_needed())
            && self.failed_journal_batches.is_empty()
        {
            // A scientific fault does not cancel journal work already admitted by this owner.
            // This includes the fault's event/command audit when persistence is disabled, an
            // independent sink has already sealed the core batch, and earlier inflight work.
            // Drain every obligation to this journal's terminal commitment without more
            // science. A retained Full batch still needs admission on the driver's maintenance
            // cadence; a journal/protocol failure restores the ordinary terminal fault exit.
            return HostDriveInterest::Draining;
        }
        if self.health.fault().is_some() {
            return HostDriveInterest::Faulted;
        }
        if self.retained_journal.is_some() {
            return HostDriveInterest::WakeOnly;
        }
        if self.scheduled_barrier.is_some() {
            return HostDriveInterest::Draining;
        }
        if self.event_pressure.is_some() {
            return HostDriveInterest::Draining;
        }
        if self.pending_journal_persistence.is_some() {
            // Keep polling the owner without a busy loop on a science command that cannot
            // pass its persistence barrier. Playback-only commands still run on these drives.
            return HostDriveInterest::Draining;
        }
        if self.active_command_is_retryable() {
            return HostDriveInterest::ReadyNow;
        }
        let shared = self.shared.borrow();
        if shared.pending_audit_count != 0 || !shared.queue.is_empty() {
            return HostDriveInterest::ReadyNow;
        }
        drop(shared);
        // Receipt polling removes entries only at this journal's terminal
        // commitment. A file batch remains inflight after CommittedVolatile;
        // parking a paused host then would leave its Durable receipt unread.
        let journal_drain_required = !self.inflight_journal.is_empty();
        if self.lifecycle == HostLifecycle::Stopping
            || self.tick_limit_reached()
            || (journal_drain_required
                && (self.playback.paused || speed_units(self.playback.speed_multiplier) == 0))
        {
            return HostDriveInterest::Draining;
        }
        if self.playback.paused || speed_units(self.playback.speed_multiplier) == 0 {
            HostDriveInterest::WakeOnly
        } else {
            HostDriveInterest::Deadline
        }
    }

    /// Exact immutable batch retained after non-admission.
    #[must_use]
    pub fn pending_journal_batch(&self) -> Option<Arc<JournalBatch>> {
        self.retained_journal.as_ref().map(Arc::clone)
    }

    /// Observe native journal liveness without advancing the scientific clock.
    ///
    /// Only the oldest obligation's required terminal receipt releases its deadline.
    /// Admission, weaker/duplicate receipts, publications and later batches do not.
    /// An already executing synchronous adapter call cannot be interrupted here.
    #[cfg_attr(
        not(all(feature = "native-asupersync", not(target_arch = "wasm32"))),
        allow(
            dead_code,
            reason = "the native channel adapter owns elapsed journal policy"
        )
    )]
    pub(crate) fn observe_journal_stall(
        &mut self,
        now: ManualInstant,
        timeout_nanos: u64,
    ) -> Result<(), HostAccessError> {
        if self.journal_stall_last_now.is_some_and(|last| now < last) {
            return Err(protocol_violation("journal watchdog time moved backwards"));
        }
        self.journal_stall_last_now = Some(now);
        if self.journal_stall_terminal
            || matches!(
                &self.latched_fault,
                Some(HostFault::Journal { .. } | HostFault::Protocol { .. })
            )
            || self.lifecycle == HostLifecycle::Stopped
        {
            return Ok(());
        }
        // An already delivered qualifying receipt settles through its normal path
        // before absence of proof can become a timeout.
        let changed = self.poll_journal_receipts()?;
        let oldest = self
            .inflight_journal
            .keys()
            .copied()
            .chain(self.retained_journal.as_ref().map(|batch| batch.id()))
            .min_by_key(|batch_id| batch_id.sequence());
        let mut faulted = false;
        if !matches!(
            &self.latched_fault,
            Some(HostFault::Journal { .. } | HostFault::Protocol { .. })
        ) {
            match (self.journal_stall, oldest) {
                (Some(observed), Some(batch_id)) if observed.batch_id == batch_id => {
                    let waited = now.as_nanos().saturating_sub(observed.since.as_nanos());
                    if waited >= timeout_nanos {
                        self.latch_journal_stall(batch_id, waited, timeout_nanos)?;
                        faulted = true;
                    }
                }
                (_, Some(batch_id)) => {
                    self.journal_stall = Some(JournalStallObservation {
                        batch_id,
                        since: now,
                    });
                }
                (_, None) => self.journal_stall = None,
            }
        }
        if changed || faulted {
            self.publish_snapshot()?;
        }
        Ok(())
    }

    fn latch_journal_stall(
        &mut self,
        batch_id: JournalBatchId,
        waited_nanos: u64,
        timeout_nanos: u64,
    ) -> Result<(), HostAccessError> {
        let requirement = self.journal.shutdown_commit_requirement();
        tracing::error!(
            ?batch_id,
            ?requirement,
            waited_nanos,
            timeout_nanos,
            prior_fault = ?self.latched_fault,
            "lossless journal commitment stalled; terminating without resolving retained obligations"
        );
        // A deadline observes missing proof, not rollback or an external write failure.
        // Keep the first diagnosis, exact allocations and every receipt status intact.
        self.journal_stall_terminal = true;
        if self.latched_fault.is_none() {
            self.latched_fault = Some(HostFault::Journal {
                batch_id,
                failure: JournalFailure {
                    code: "journal_stalled".to_owned(),
                    message: format!(
                        "oldest lossless journal batch {batch_id:?} has not reached {requirement:?} after {waited_nanos} ns (limit {timeout_nanos} ns); commitment remains unconfirmed and retained work is unchanged while this owner exists"
                    ),
                },
            });
        }
        if self.lifecycle == HostLifecycle::Running {
            self.lifecycle = HostLifecycle::Stopping;
            let mut shared = self.shared.borrow_mut();
            shared.admission_lifecycle = HostLifecycle::Stopping;
            shared.emit(HostEventKind::LifecycleChanged(HostLifecycle::Stopping))?;
        }
        self.synchronize_health().map(|_| ())
    }

    /// Remaining native budget for the oldest observed lossless obligation.
    #[cfg_attr(
        not(all(feature = "native-asupersync", not(target_arch = "wasm32"))),
        allow(
            dead_code,
            reason = "the native channel adapter owns elapsed journal policy"
        )
    )]
    pub(crate) fn journal_stall_remaining_nanos(
        &self,
        now: ManualInstant,
        timeout_nanos: u64,
    ) -> Option<u64> {
        self.journal_stall.map(|observed| {
            timeout_nanos.saturating_sub(now.as_nanos().saturating_sub(observed.since.as_nanos()))
        })
    }

    /// Full work remains retryable even when the published health carries a scientific fault.
    #[must_use]
    pub fn journal_full_retry_needed(&self) -> bool {
        !self.journal_stall_terminal
            && self.failed_journal_batches.is_empty()
            && matches!(
                &self.latched_fault,
                None | Some(HostFault::Scientific { .. })
            )
            && matches!(
                self.retained_blocker,
                Some(HostBlocker::JournalFull { batch_id, .. })
                    if self.retained_journal.as_ref().is_some_and(|batch| batch.id() == batch_id)
            )
    }

    /// Exact command whose owner boundary did not return normally.
    ///
    /// This is diagnostic evidence only. A returned envelope has already
    /// entered the host's admission order and must never be resubmitted.
    #[must_use]
    pub fn panicked_command(&self) -> Option<&CommandEnvelope> {
        self.active_command
            .as_ref()
            .map(|admitted| &admitted.envelope)
    }

    /// Exact journal batch whose adapter handoff panicked after application.
    ///
    /// The adapter may or may not have accepted this batch before unwinding,
    /// so this evidence is deliberately separate from retryable
    /// [`Self::pending_journal_batch`] state.
    #[must_use]
    pub fn indeterminate_journal_batch(&self) -> Option<Arc<JournalBatch>> {
        self.indeterminate_journal_batch.as_ref().map(Arc::clone)
    }

    /// Seal admissions and publish exact fault evidence after a driver unwind.
    #[cfg_attr(
        not(all(feature = "native-asupersync", not(target_arch = "wasm32"))),
        allow(
            dead_code,
            reason = "the default/browser host retains panic evidence for its native adapter"
        )
    )]
    pub(crate) fn record_panicked_boundary(
        &mut self,
        message: &str,
    ) -> Result<(), HostAccessError> {
        self.record_fatal_boundary("native_lifecycle_panic", message)
    }

    /// Seal admissions and publish a terminal fault after the owner's drive loop failed.
    ///
    /// Without this the owner thread ended and the snapshot hub kept serving the last
    /// published snapshot: every client saw a healthy, running world that would never move
    /// again (a 2,000-agent run whose first persistence batch was refused as too large showed
    /// `running` over REST and RUNNING in the TUI indefinitely). An earlier latched fault is
    /// kept, since it is the diagnosis and this failure its consequence.
    pub(crate) fn record_fatal_boundary(
        &mut self,
        code: &str,
        message: &str,
    ) -> Result<(), HostAccessError> {
        self.events.cancel_publish_reservation();
        if self.indeterminate_journal_batch.is_none()
            && let Some(batch) = self.active_journal_batch.take()
        {
            if self
                .retained_journal
                .as_ref()
                .is_some_and(|retained| retained.id() == batch.id())
            {
                self.retained_journal = None;
                self.retained_blocker = None;
            }
            self.indeterminate_journal_batch = Some(batch);
        }
        if self.lifecycle == HostLifecycle::Running {
            self.lifecycle = HostLifecycle::Stopping;
            let mut shared = self.shared.borrow_mut();
            shared.admission_lifecycle = HostLifecycle::Stopping;
            shared.emit(HostEventKind::LifecycleChanged(HostLifecycle::Stopping))?;
        }
        if self.latched_fault.is_none() {
            self.latched_fault = Some(HostFault::Protocol {
                code: code.to_owned(),
                message: message.to_owned(),
            });
        }
        // Publish whether or not health changed here: the owner can latch a fault internally
        // without publishing, and this is the last chance for clients to see it.
        self.synchronize_health()?;
        self.publish_snapshot()
    }

    /// Explicitly retry the exact retained journal allocation once.
    ///
    /// A successful retry admits the retained work. A matching persistence owner keeps its
    /// core boundary pending until a qualifying receipt; an independent sink is acknowledged
    /// synchronously. The command's `JournalState` advances only through receipts polled by
    /// [`ManualHostDriver::drive`]. Terminal pre-dispatch failures cannot be retried.
    pub fn retry_retained_journal(&mut self) -> Result<Option<JournalAdmission>, HostAccessError> {
        let Some(batch) = self.retained_journal.as_ref().map(Arc::clone) else {
            return Ok(None);
        };
        if self.failed_journal_batches.contains(&batch.id())
            && !matches!(
                self.retained_blocker,
                Some(HostBlocker::JournalClosed { batch_id }) if batch_id == batch.id()
            )
        {
            return Err(protocol_violation(format!(
                "terminally failed journal batch {:?} cannot be retried",
                batch.id()
            )));
        }
        self.active_journal_batch = Some(Arc::clone(&batch));
        let admission = self.try_admit_journal(&batch)?;
        let result = self.finish_journal_admission(&batch, admission, true);
        if result.is_ok() {
            self.active_journal_batch = None;
        }
        result?;
        let changed = self.synchronize_health()?;
        if changed {
            self.publish_snapshot()?;
        }
        Ok(Some(admission))
    }

    fn retain_identity_violation(
        &mut self,
        batch: &Arc<JournalBatch>,
        admission: JournalAdmission,
    ) -> Result<bool, HostAccessError> {
        if admission.batch_id() == batch.id() {
            return Ok(false);
        }
        self.retained_journal = Some(Arc::clone(batch));
        self.retained_blocker = None;
        if let Some(command_id) = batch.command_id() {
            self.shared
                .borrow_mut()
                .compact_command_envelope(command_id)?;
        }
        let failure = JournalFailure {
            code: "journal_identity_mismatch".to_owned(),
            message: "journal response echoed a different batch identity".to_owned(),
        };
        self.update_scheduled_journal(batch.id(), JournalState::Failed(failure.clone()));
        if batch.requires_runtime_journal()
            && let Some(command_id) = batch.command_id()
        {
            self.update_command_journal(command_id, JournalState::Failed(failure.clone()))?;
        }
        if let Some(event_sequence) = batch.scientific_event_sequence() {
            self.events.update_commitment(
                batch.id(),
                event_sequence,
                EventCommitment::Failed(failure),
            )?;
        }
        self.failed_journal_batches.insert(batch.id());
        self.latched_fault = Some(HostFault::Protocol {
            code: "journal_identity_mismatch".to_owned(),
            message: format!(
                "journal response for {:?} echoed {:?}",
                batch.id(),
                admission.batch_id()
            ),
        });
        self.synchronize_health()?;
        Ok(true)
    }

    fn seal_core_persistence(&mut self) -> Result<(), HostAccessError> {
        self.persistence
            .admit_pending(&mut self.world)
            .map(|_| ())
            .map_err(|error| {
                protocol_violation(format!("could not seal core persistence: {error}"))
            })
    }

    fn retain_journal_persistence(
        &mut self,
        batch: &Arc<JournalBatch>,
    ) -> Result<(), HostAccessError> {
        let authority = self
            .journal
            .persistence_commit_authority()
            .filter(|authority| self.persistence.accepts_commit_authority(authority));
        let Some(authority) = authority else {
            // Custom sinks, NullPersistence, and a different storage owner retain their
            // original obligation. A journal may never silently replace an unrelated sink.
            return self.seal_core_persistence();
        };
        if let Some(persistence) = batch.persistence() {
            if self.pending_journal_persistence.is_some() {
                return Err(protocol_violation(
                    "another journal batch already owns the pending persistence boundary",
                ));
            }
            self.pending_journal_persistence = Some(PendingJournalPersistence {
                batch_id: batch.id(),
                batch: Arc::clone(persistence),
                authority,
                requirement: self.journal.shutdown_commit_requirement(),
            });
        } else if self.persistence.has_pending_batch() && self.pending_journal_persistence.is_none()
        {
            return Err(protocol_violation(
                "accepted journal omitted the pending persistence batch",
            ));
        }
        Ok(())
    }

    fn try_admit_journal(
        &mut self,
        batch: &Arc<JournalBatch>,
    ) -> Result<JournalAdmission, HostAccessError> {
        if let Some(persistence) = batch.persistence()
            && let Some(authority) = self.journal.persistence_commit_authority()
            && self.persistence.accepts_commit_authority(&authority)
            && let Err(error) =
                self.persistence
                    .reserve_pending_for_journal(&self.world, persistence, &authority)
        {
            // This is a proven pre-dispatch refusal, not an indeterminate handoff. Keep both
            // exact allocations diagnosable, publish terminal failure, and never call try_admit.
            let message = format!("could not reserve journal persistence: {error}");
            let failure = JournalFailure {
                code: "persistence_reservation_failed".to_owned(),
                message: message.clone(),
            };
            self.retained_journal = Some(Arc::clone(batch));
            self.retained_blocker = None;
            self.active_journal_batch = None;
            self.update_scheduled_journal(batch.id(), JournalState::Failed(failure.clone()));
            if batch.requires_runtime_journal()
                && let Some(command_id) = batch.command_id()
            {
                self.update_command_journal(command_id, JournalState::Failed(failure.clone()))?;
            }
            if let Some(event_sequence) = batch.scientific_event_sequence() {
                self.events.update_commitment(
                    batch.id(),
                    event_sequence,
                    EventCommitment::Failed(failure),
                )?;
            }
            self.failed_journal_batches.insert(batch.id());
            self.latch_protocol_fault("persistence_reservation_failed", message.clone())?;
            return Err(protocol_violation(message));
        }
        Ok(self.journal.try_admit(batch))
    }

    fn settle_journal_persistence(
        &mut self,
        receipt: &JournalReceipt,
    ) -> Result<bool, HostAccessError> {
        let Some(pending) = self.pending_journal_persistence.as_ref() else {
            return Ok(false);
        };
        if pending.batch_id != receipt.batch_id() {
            return Ok(false);
        }
        let committed = matches!(receipt.state(), JournalReceiptState::Durable)
            || (pending.requirement == ShutdownCommitRequirement::CommittedVolatile
                && matches!(receipt.state(), JournalReceiptState::CommittedVolatile));
        if !committed {
            return Ok(false);
        }
        self.persistence
            .acknowledge_committed(&mut self.world, &pending.batch, &pending.authority)
            .map_err(|error| {
                protocol_violation(format!("could not settle journal persistence: {error}"))
            })?;
        self.pending_journal_persistence = None;
        Ok(true)
    }

    fn fail_closed_batch(&mut self, batch: &Arc<JournalBatch>) -> Result<(), HostAccessError> {
        self.retained_journal = Some(Arc::clone(batch));
        if let Some(command_id) = batch.command_id() {
            self.shared
                .borrow_mut()
                .compact_command_envelope(command_id)?;
        }
        self.retained_blocker = Some(HostBlocker::JournalClosed {
            batch_id: batch.id(),
        });
        let failure = JournalFailure {
            code: "journal_closed".to_owned(),
            message: "journal admission gate is permanently closed".to_owned(),
        };
        self.update_scheduled_journal(batch.id(), JournalState::Failed(failure.clone()));
        if batch.requires_runtime_journal()
            && let Some(command_id) = batch.command_id()
        {
            self.update_command_journal(command_id, JournalState::Failed(failure.clone()))?;
        }
        if let Some(event_sequence) = batch.scientific_event_sequence() {
            self.events.update_commitment(
                batch.id(),
                event_sequence,
                EventCommitment::Failed(failure.clone()),
            )?;
        }
        self.failed_journal_batches.insert(batch.id());
        self.latched_fault = Some(HostFault::Journal {
            batch_id: batch.id(),
            failure,
        });
        self.synchronize_health().map(|_| ())
    }

    fn poll_journal_receipts(&mut self) -> Result<bool, HostAccessError> {
        let mut changed = false;
        for receipt in self.journal.poll_receipts(RECEIPT_POLL_LIMIT) {
            let batch_id = receipt.batch_id();
            let Some(inflight) = self.inflight_journal.get(&batch_id).copied() else {
                self.latch_protocol_fault(
                    "unknown_journal_receipt",
                    format!("journal acknowledged unknown batch {batch_id:?}"),
                )?;
                changed = true;
                continue;
            };

            // Resolve the exact core obligation before exposing commitment or dropping its
            // inflight identity. A weaker receipt, another batch, or failure cannot seal it.
            changed |= self.settle_journal_persistence(&receipt)?;

            let journal_state = match receipt.state() {
                JournalReceiptState::CommittedVolatile => JournalState::CommittedVolatile,
                JournalReceiptState::Durable => JournalState::Durable,
                JournalReceiptState::Failed(failure) => JournalState::Failed(failure.clone()),
            };
            self.update_scheduled_journal(batch_id, journal_state.clone());
            if let Some(command_id) = inflight.command_id {
                changed |= self.update_command_journal(command_id, journal_state.clone())?;
            }
            if let Some(event_sequence) = inflight.scientific_event {
                let commitment = match receipt.state() {
                    JournalReceiptState::CommittedVolatile => EventCommitment::CommittedVolatile,
                    JournalReceiptState::Durable => EventCommitment::Durable,
                    JournalReceiptState::Failed(failure) => {
                        EventCommitment::Failed(failure.clone())
                    }
                };
                self.events
                    .update_commitment(batch_id, event_sequence, commitment)?;
                changed = true;
            }

            match receipt.state() {
                JournalReceiptState::CommittedVolatile => {
                    let terminal = self.journal.shutdown_commit_requirement()
                        == ShutdownCommitRequirement::CommittedVolatile;
                    if terminal {
                        self.inflight_journal.remove(&batch_id);
                    } else if let Some(entry) = self.inflight_journal.get_mut(&batch_id) {
                        entry.committed_volatile = true;
                    }
                    if let Some(requirement @ ShutdownCommitRequirement::CommittedVolatile) =
                        inflight.shutdown_requirement
                    {
                        self.shutdown_receipt = Some((batch_id, requirement));
                    }
                }
                JournalReceiptState::Durable => {
                    self.inflight_journal.remove(&batch_id);
                    if let Some(requirement) = inflight.shutdown_requirement {
                        self.shutdown_receipt = Some((batch_id, requirement));
                    }
                }
                JournalReceiptState::Failed(failure) => {
                    self.inflight_journal.remove(&batch_id);
                    self.failed_journal_batches.insert(batch_id);
                    if !self.journal_stall_terminal {
                        self.latched_fault = Some(HostFault::Journal {
                            batch_id,
                            failure: failure.clone(),
                        });
                    }
                    changed = true;
                }
            }
            changed |= self.try_finish_shutdown()?;
        }
        changed |= self.synchronize_health()?;
        Ok(changed)
    }

    fn update_command_journal(
        &self,
        command_id: CommandId,
        journal: JournalState,
    ) -> Result<bool, HostAccessError> {
        let current = self
            .shared
            .borrow()
            .commands
            .get(&command_id)
            .map(|authority| authority.status.clone());
        let Some(current) = current else {
            // The record already moved to the archived idempotency index at durable
            // archival; a duplicate or later receipt upgrades it without resurrecting
            // the live authority (bd-2z0.5.2.1).
            let mut shared = self.shared.borrow_mut();
            let Some(archived) = shared.archived_idempotency.get_mut(&command_id) else {
                return Err(protocol_violation(
                    "journal receipt command status is missing",
                ));
            };
            if archived.status.journal() == &journal
                || matches!(
                    archived.status.journal(),
                    JournalState::Durable | JournalState::Failed(_)
                )
            {
                return Ok(false);
            }
            let upgraded = CommandStatus::try_new(
                command_id,
                archived.status.admission_sequence(),
                archived.status.application().clone(),
                journal,
            )
            .map_err(status_violation)?;
            archived.status = upgraded;
            return Ok(true);
        };
        if current.journal() == &journal
            || matches!(
                current.journal(),
                JournalState::Durable | JournalState::Failed(_)
            )
        {
            return Ok(false);
        }
        let status = CommandStatus::try_new(
            command_id,
            current.admission_sequence(),
            current.application().clone(),
            journal.clone(),
        )
        .map_err(status_violation)?;
        self.shared.borrow_mut().store_status(status)?;
        let archive_ready = match journal {
            JournalState::Durable => true,
            JournalState::CommittedVolatile => {
                self.shared.borrow().command_archive_requirement
                    == ShutdownCommitRequirement::CommittedVolatile
            }
            JournalState::NotRequired | JournalState::Pending | JournalState::Failed(_) => false,
        };
        if archive_ready {
            self.shared
                .borrow_mut()
                .archive_terminal_command(command_id);
        }
        Ok(true)
    }

    fn finish_shutdown(&mut self) -> Result<bool, HostAccessError> {
        if self.lifecycle == HostLifecycle::Stopped {
            return Ok(false);
        }
        self.lifecycle = HostLifecycle::Stopped;
        let mut shared = self.shared.borrow_mut();
        shared.admission_lifecycle = HostLifecycle::Stopped;
        shared.emit(HostEventKind::LifecycleChanged(HostLifecycle::Stopped))?;
        Ok(true)
    }

    fn try_finish_shutdown(&mut self) -> Result<bool, HostAccessError> {
        let Some((shutdown_id, requirement)) = self.shutdown_receipt else {
            return Ok(false);
        };
        let earlier_work_failed = self.failed_journal_batches.iter().any(|batch_id| {
            batch_id.session_id() == shutdown_id.session_id()
                && batch_id.sequence() <= shutdown_id.sequence()
        });
        if earlier_work_failed {
            return Ok(false);
        }
        let earlier_work_pending = self.inflight_journal.iter().any(|(batch_id, inflight)| {
            batch_id.session_id() == shutdown_id.session_id()
                && batch_id.sequence() <= shutdown_id.sequence()
                && match requirement {
                    ShutdownCommitRequirement::CommittedVolatile => !inflight.committed_volatile,
                    ShutdownCommitRequirement::Durable => true,
                }
        });
        if earlier_work_pending {
            Ok(false)
        } else {
            self.finish_shutdown()
        }
    }

    fn latch_protocol_fault(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<(), HostAccessError> {
        if !self.journal_stall_terminal {
            self.latched_fault = Some(HostFault::Protocol {
                code: code.into(),
                message: message.into(),
            });
        }
        self.synchronize_health().map(|_| ())
    }

    fn synchronize_health(&mut self) -> Result<bool, HostAccessError> {
        // A terminal fault stops playback at the owner boundary, so every
        // frontend observes the same stopped state. Temporary backpressure must
        // preserve playback intent and resume after its retained batch clears.
        let playback_changed = self.latched_fault.is_some() && !self.playback.paused;
        if self.latched_fault.is_some() {
            self.auto_pause = None;
            self.playback.paused = true;
            self.cadence_credit = 0;
        }
        let next = if let Some(fault) = &self.latched_fault {
            HostHealth::Faulted(fault.clone())
        } else if let Some(blocker) = self.retained_blocker {
            HostHealth::Blocked(blocker)
        } else if let Some(pending) = &self.pending_journal_persistence {
            HostHealth::Blocked(HostBlocker::PersistencePending {
                batch_id: pending.batch_id,
                tick: pending.batch.summary.tick,
            })
        } else if let Some(blocker) = self.event_pressure {
            HostHealth::Blocked(blocker)
        } else {
            match self.lifecycle {
                HostLifecycle::Running => HostHealth::Healthy,
                HostLifecycle::Stopping => HostHealth::Blocked(HostBlocker::LifecycleStopping),
                HostLifecycle::Stopped => HostHealth::Blocked(HostBlocker::LifecycleStopped),
            }
        };
        if next == self.health {
            return Ok(playback_changed);
        }
        self.health = next.clone();
        self.shared
            .borrow_mut()
            .emit(HostEventKind::HealthChanged(next))?;
        Ok(true)
    }

    const fn current_blocker(&self) -> Option<HostBlocker> {
        if let Some(blocker) = self.retained_blocker {
            return Some(blocker);
        }
        if let Some(blocker) = self.event_pressure {
            return Some(blocker);
        }
        if let Some(blocker) = self.health.blocker() {
            return Some(blocker);
        }
        if self.health.fault().is_some() {
            return Some(HostBlocker::ScientificFault);
        }
        match self.lifecycle {
            HostLifecycle::Stopping => Some(HostBlocker::LifecycleStopping),
            HostLifecycle::Stopped => Some(HostBlocker::LifecycleStopped),
            HostLifecycle::Running if self.playback.paused => Some(HostBlocker::PlaybackPaused),
            HostLifecycle::Running => None,
        }
    }

    fn prepare_scientific_event_slot(&mut self) -> Result<bool, HostAccessError> {
        let pressure = self.events.prepare_publish()?;
        let ready = pressure.is_none();
        if !ready {
            self.cadence_credit = 0;
        }
        self.event_pressure = pressure.map(|pressure| HostBlocker::EventJournalHighWater {
            capacity: self.events.capacity(),
            pending: self.events.pending_count(),
            oldest_pending: self.events.oldest_pending_batch(),
            pinned_batch: pressure.batch_id,
            pinned_sequence: pressure.sequence,
            reason: pressure.reason,
        });
        self.synchronize_health()?;
        Ok(ready)
    }

    fn snapshot_narrative(
        &self,
        build: &mut SnapshotBuildStats,
    ) -> Arc<Vec<scriptbots_core::narrative::EventRecord>> {
        let previous = self.snapshots.latest();
        let unchanged = previous.narrative_dropped_events == self.world.narrative_dropped_events()
            && previous.narrative_events.len() == self.world.narrative_events().len()
            && previous
                .narrative_events
                .iter()
                .eq(self.world.narrative_events().iter());
        let events = if unchanged {
            Arc::clone(&previous.narrative_events)
        } else {
            Arc::new(self.world.narrative_events().iter().cloned().collect())
        };
        account_narrative_payload(build, &events, !unchanged);
        events
    }

    fn hybrid_count(&self) -> usize {
        self.world
            .agents()
            .iter_handles()
            .filter(|id| {
                self.world
                    .agent_runtime(*id)
                    .is_some_and(|runtime| runtime.hybrid)
            })
            .count()
    }

    fn refresh_open_genesis_origins(&self) {
        if self.world.tick() == Tick::zero() {
            self.events
                .refresh_genesis_origins(&self.world, self.options.genesis_origin_capacity);
        }
    }

    fn snapshot_applied_interventions(&self, sequence: u64) -> Arc<Vec<AppliedInterventionRecord>> {
        if sequence == self.last_published_intervention_seq {
            Arc::clone(&self.applied_interventions)
        } else {
            Arc::new(self.world.applied_interventions().iter().cloned().collect())
        }
    }

    const fn has_incomplete_scientific_step(&self) -> bool {
        matches!(
            self.world.scientific_fault(),
            Some(ScientificStateError::SenseProvider { .. })
        )
    }

    fn publish_incomplete_step_fault(&mut self) -> Result<(), HostAccessError> {
        // Sensing can fail after interventions, aging and food have changed the live world.
        // Keep every scientific payload and its own revisions from the last publication,
        // which can predate the latest completed tick when snapshot cadence is sparse.
        // Only owner health and control metadata describe this later failed attempt.
        let mut snapshot = self.snapshots.latest().as_ref().clone();
        let following_revision = self
            .next_snapshot
            .checked_next()
            .ok_or_else(|| protocol_violation("snapshot revision exhausted"))?;
        snapshot.revision = self.next_snapshot;
        snapshot.revisions.control = self.revisions.control;
        snapshot.playback = self.playback;
        snapshot.auto_pause_reason = None;
        snapshot.lifecycle = self.lifecycle;
        snapshot.health = self.health.clone();
        (snapshot.command_queue_depth, snapshot.last_applied_command) =
            self.snapshot_command_queue_state();
        snapshot.build = snapshot_build_stats(
            &snapshot.world,
            AgentPayloadCapacities {
                visuals: snapshot.agent_visuals.capacity(),
                selection: snapshot.agent_selection.capacity(),
            },
            &snapshot.summary_history,
            snapshot.summary_history.capacity(),
            false,
            &self.snapshot_layers,
            LayerRefreshStats::default(),
        );
        // Cloning the publication copies only the dynamic vector; all other bulk
        // payloads above are shared Arcs. Charge the allocation actually performed.
        snapshot.build.bulk_allocations = usize::from(snapshot.world.agents.capacity() != 0);
        snapshot.build.newly_allocated_capacity_bytes = snapshot
            .world
            .agents
            .capacity()
            .saturating_mul(size_of::<DynamicAgentSnapshot>());
        account_narrative_payload(&mut snapshot.build, &snapshot.narrative_events, false);
        snapshot.scheduled_patches = self.snapshot_scheduled(&mut snapshot.build);
        self.snapshots.publish(Arc::new(snapshot))?;
        self.next_snapshot = following_revision;
        self.shared.borrow_mut().visible_boundary = self.applied_boundary();
        Ok(())
    }

    fn publish_snapshot(&mut self) -> Result<(), HostAccessError> {
        if self.has_incomplete_scientific_step() {
            return self.publish_incomplete_step_fault();
        }
        self.refresh_open_genesis_origins();
        let revision = self.next_snapshot;
        let following_revision = revision
            .checked_next()
            .ok_or_else(|| protocol_violation("snapshot revision exhausted"))?;
        let mut layers = self.snapshot_layers.clone();
        let refresh = layers.refresh(&self.world)?;
        let dynamic_world = DynamicWorldSnapshot::from_world(&self.world)?;
        let agent_visuals = Arc::new(capture_agent_visuals(
            &self.world,
            self.options.capture_agent_visuals,
        )?);
        let agent_selection = Arc::new(capture_agent_selection(&self.world)?);
        let summary_history_allocated = self.revisions.scientific != self.last_published_scientific;
        let summary_history = if summary_history_allocated {
            Arc::new(self.world.history().cloned().collect::<Vec<_>>())
        } else {
            Arc::clone(&self.summary_history)
        };
        let mut build = snapshot_build_stats(
            &dynamic_world,
            AgentPayloadCapacities {
                visuals: agent_visuals.capacity(),
                selection: agent_selection.capacity(),
            },
            &summary_history,
            summary_history.capacity(),
            summary_history_allocated,
            &layers,
            refresh,
        );
        let (config, config_audit) = self.snapshot_config();
        // Same revision-gating shape as config, keyed on the ring's monotonic
        // seq: interventions are rare, so this is a pointer clone on almost
        // every publication rather than a copy of the ring.
        let intervention_seq = latest_intervention_seq(&self.world);
        let applied_interventions = self.snapshot_applied_interventions(intervention_seq);
        let (command_queue_depth, last_applied_command) = self.snapshot_command_queue_state();
        let narrative_events = self.snapshot_narrative(&mut build);
        let scheduled_patches = self.snapshot_scheduled(&mut build);
        let snapshot = Arc::new(RenderSnapshot {
            narrative_events,
            narrative_dropped_events: self.world.narrative_dropped_events(),
            visual_events: Arc::new(self.world.visual_events().to_vec()),
            visual_seed: self.world.agent_substream_protocol_v1().root_seed(),
            visual_dropped_events: self.world.visual_dropped_events_this_tick(),
            hybrid_count: self.hybrid_count(),
            session_id: self.session_id,
            revision,
            revisions: self.revisions,
            playback: self.playback,
            auto_pause_reason: published_auto_pause_reason(
                self.auto_pause,
                self.playback,
                dynamic_world.tick,
                self.latest_completed_summary.as_ref(),
            ),
            lifecycle: self.lifecycle,
            health: self.health.clone(),
            command_queue_depth,
            last_applied_command,
            completed_summary: self.latest_completed_summary.clone(),
            summary_history: Arc::clone(&summary_history),
            layers: layers.snapshot(),
            build,
            world: dynamic_world,
            agent_visuals,
            agent_selection,
            applied_interventions: Arc::clone(&applied_interventions),
            config: Arc::clone(&config),
            config_audit: Arc::clone(&config_audit),
            scheduled_patches,
        });
        self.config = config;
        self.config_audit = config_audit;
        self.last_published_config = self.revisions.config;
        self.applied_interventions = applied_interventions;
        self.last_published_intervention_seq = intervention_seq;
        self.snapshots.publish(snapshot)?;
        self.snapshot_layers = layers;
        self.summary_history = summary_history;
        self.next_snapshot = following_revision;
        self.last_published_scientific = self.revisions.scientific;
        self.shared.borrow_mut().visible_boundary = self.applied_boundary();
        Ok(())
    }

    fn snapshot_config(&self) -> (Arc<ScriptBotsConfig>, Arc<Vec<ConfigAuditEntry>>) {
        // SetClosedWorld is the sole tick-stage config mutation outside the config
        // revision domain. Observe its actual effect without inventing a config edit
        // or audit entry; queued interventions leave both cached payloads untouched.
        let config_revision_changed = self.revisions.config != self.last_published_config;
        let config = if config_revision_changed || self.config.closed != self.world.is_closed() {
            Arc::new(self.world.config().clone())
        } else {
            Arc::clone(&self.config)
        };
        let config_audit = if config_revision_changed {
            Arc::new(self.world.config_audit().to_vec())
        } else {
            Arc::clone(&self.config_audit)
        };
        (config, config_audit)
    }

    fn snapshot_command_queue_state(&self) -> (usize, Option<CommandId>) {
        let shared = self.shared.borrow();
        (
            shared.queue.len(),
            shared.last_applied.map(|(_, command_id)| command_id),
        )
    }

    fn snapshot_scheduled(&self, build: &mut SnapshotBuildStats) -> Arc<Vec<ScheduledPatchStatus>> {
        account_scheduled_payload(
            build,
            &self.scheduled_patches,
            !Arc::ptr_eq(
                &self.snapshots.latest().scheduled_patches,
                &self.scheduled_patches,
            ),
        );
        Arc::clone(&self.scheduled_patches)
    }

    fn pop_command(&self) -> Option<AdmittedEnvelope> {
        if let Some(active) = &self.active_command {
            return self.active_command_is_retryable().then(|| active.clone());
        }
        self.shared.borrow_mut().queue.pop_front()
    }

    fn active_command_is_retryable(&self) -> bool {
        !self.active_command_started && self.active_command_has_admitted_authority()
    }

    fn active_command_has_admitted_authority(&self) -> bool {
        let Some(active) = self.active_command.as_ref() else {
            return false;
        };
        self.shared
            .borrow()
            .commands
            .get(&active.envelope.command_id)
            .is_some_and(|authority| {
                authority.status.admission_sequence() == Some(active.admission)
                    && matches!(authority.status.application(), ApplicationState::Admitted)
            })
    }

    fn active_command_is_unresolved(&self) -> bool {
        self.active_command.is_some() && !self.active_command_is_retryable()
    }

    fn fault_unresolved_active_command(&mut self, error: &HostAccessError) {
        let Some(active) = &self.active_command else {
            return;
        };
        let message = format!(
            "command {:?} at admission {:?} returned after application began or its authority became terminal or unavailable: {error}",
            active.envelope.command_id, active.admission
        );
        // Preserve an earlier scientific or journal cause. Health synchronization
        // updates the queryable state before its fallible protocol-event emission,
        // so the original boundary error remains primary even when that emission
        // fails for the same exhausted sequence.
        let _health_evidence = if self.latched_fault.is_none() {
            self.latch_protocol_fault("command_boundary_indeterminate", message)
        } else {
            self.synchronize_health().map(|_| ())
        };
    }

    fn drain_pending_command_audits(&mut self) -> Result<bool, HostAccessError> {
        loop {
            let Some((command_id, order, lifecycle)) = self.shared.borrow().next_pending_audit()?
            else {
                return Ok(false);
            };
            self.ensure_journal_sequence_available()?;
            self.shared
                .borrow_mut()
                .claim_pending_audit(command_id, order)?;
            if self.offer_command_lifecycle(lifecycle)? {
                return Ok(true);
            }
        }
    }

    fn next_command_requires_scientific_event(&self) -> bool {
        if let Some(active) = &self.active_command {
            return self.active_command_is_retryable() && active.envelope.command.requests_step();
        }
        self.shared
            .borrow()
            .queue
            .front()
            .is_some_and(|admitted| admitted.envelope.command.requests_step())
    }

    fn next_command_requires_persistence_boundary(&self) -> bool {
        let requires_boundary = |command: &HostCommand| {
            !matches!(
                command,
                HostCommand::Pause
                    | HostCommand::Resume
                    | HostCommand::SetSpeed(_)
                    | HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                        step_once: false,
                        ..
                    })
            )
        };
        if let Some(active) = &self.active_command {
            return self.active_command_is_retryable()
                && requires_boundary(&active.envelope.command);
        }
        self.shared
            .borrow()
            .queue
            .front()
            .is_some_and(|admitted| requires_boundary(&admitted.envelope.command))
    }

    fn ensure_journal_sequence_available(&self) -> Result<(), HostAccessError> {
        self.next_journal_sequence
            .checked_add(1)
            .map(|_| ())
            .ok_or_else(|| protocol_violation("journal batch sequence exhausted"))
    }

    fn complete_status(&self, status: CommandStatus) -> Result<(), HostAccessError> {
        let mut shared = self.shared.borrow_mut();
        shared.visible_boundary = self.applied_boundary();
        shared.store_status(status)
    }

    #[allow(clippy::too_many_lines)]
    fn apply_command(
        &mut self,
        admitted: AdmittedEnvelope,
    ) -> Result<ApplyResult, HostAccessError> {
        let AdmittedEnvelope {
            admission,
            envelope,
        } = admitted;
        self.ensure_journal_sequence_available()?;
        // Journal-sequence availability is the sole retryable application
        // preflight. Once crossed, any later error may follow command-visible
        // mutation and must retain this boundary as indeterminate.
        self.active_command_started = true;
        if let Some(result) = self.reject_revision_conflict(admission, &envelope)? {
            return Ok(result);
        }

        if let Some(result) = self.reject_fault_blocked_science(admission, &envelope)? {
            return Ok(result);
        }

        if let Some(result) = self.reject_tick_limit_science(admission, &envelope)? {
            return Ok(result);
        }

        let next_control = self
            .revisions
            .control
            .checked_next()
            .ok_or_else(|| protocol_violation("control revision exhausted"))?;
        let retry_envelope = envelope.clone();
        match envelope.command {
            HostCommand::Pause => {
                self.playback.paused = true;
                self.complete_playback_command(admission, &retry_envelope, next_control)
            }
            HostCommand::Resume => {
                self.playback.paused = false;
                if speed_units(self.playback.speed_multiplier) == 0 {
                    self.playback.speed_multiplier = 1.0;
                }
                self.complete_playback_command(admission, &retry_envelope, next_control)
            }
            HostCommand::SetSpeed(speed) => {
                self.playback.speed_multiplier = speed;
                self.complete_playback_command(admission, &retry_envelope, next_control)
            }
            HostCommand::UpdateSimulation(update) => {
                self.apply_simulation_command(admission, &retry_envelope, &update, next_control)
            }
            HostCommand::UpdateConfig(config) => {
                self.apply_config_command(admission, &retry_envelope, config, next_control)
            }
            HostCommand::UpdateSelection(update) => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::UpdateSelection(update),
                next_control,
                false,
            ),
            HostCommand::AdjustAgentMutationRates {
                agent_uid,
                delta_primary,
                delta_secondary,
            } => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::AdjustAgentMutationRates {
                    agent_uid,
                    delta_primary,
                    delta_secondary,
                },
                next_control,
                true,
            ),
            HostCommand::SpawnAgent { herbivore_tendency } => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::SpawnAgent { herbivore_tendency },
                next_control,
                true,
            ),
            HostCommand::SpawnCrossover { parent_a, parent_b } => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::SpawnCrossover { parent_a, parent_b },
                next_control,
                true,
            ),
            HostCommand::ApplyMap {
                artifact,
                existing_agent_policy,
            } => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::ApplyMap {
                    artifact,
                    existing_agent_policy,
                },
                next_control,
                true,
            ),
            HostCommand::Intervention(cmd) => self.apply_world_control_command(
                admission,
                &retry_envelope,
                ControlCommand::Intervention(cmd),
                next_control,
                true,
            ),
            HostCommand::Emigrate { agent_uid } => {
                self.apply_emigrate_command(admission, &retry_envelope, agent_uid, next_control)
            }
            HostCommand::Immigrate {
                origin_island,
                origin_uid,
            } => self.apply_immigrate_command(
                admission,
                &retry_envelope,
                origin_island,
                origin_uid,
                next_control,
            ),
            HostCommand::Step => self.apply_step_command(admission, &retry_envelope, next_control),
            HostCommand::FlushPersistence => {
                self.apply_flush_persistence_command(admission, &retry_envelope)
            }
            HostCommand::Shutdown => {
                self.apply_shutdown_command(admission, &retry_envelope, next_control)
            }
        }
    }

    fn apply_simulation_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        update: &scriptbots_core::SimulationCommand,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        if update.paused == Some(false)
            && !update.step_once
            && update.speed_multiplier.is_none()
            && speed_units(self.playback.speed_multiplier) == 0
        {
            self.playback.speed_multiplier = 1.0;
        }
        if let Some(paused) = update.paused {
            self.playback.paused = paused;
        }
        if let Some(speed) = update.speed_multiplier {
            self.playback.speed_multiplier = speed.clamp(0.0, 32.0);
        }
        if update.step_once {
            self.apply_step_command(admission, envelope, next_control)
        } else {
            self.complete_playback_command(admission, envelope, next_control)
        }
    }

    fn reject_revision_conflict(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
    ) -> Result<Option<ApplyResult>, HostAccessError> {
        let reason = if let Some(expected) = envelope.expected_control_revision
            && expected != self.revisions.control
        {
            RejectionReason::ControlRevisionConflict {
                expected,
                actual: self.revisions.control,
            }
        } else if let Some(expected) = envelope.expected_scientific_revision
            && expected != self.revisions.scientific
        {
            RejectionReason::ScientificRevisionConflict {
                expected,
                actual: self.revisions.scientific,
            }
        } else if let Some(expected) = envelope.expected_config_revision
            && expected != self.revisions.config
        {
            RejectionReason::ConfigRevisionConflict {
                expected,
                actual: self.revisions.config,
            }
        } else {
            return Ok(None);
        };
        if matches!(&envelope.command, HostCommand::Shutdown) {
            let mut shared = self.shared.borrow_mut();
            shared.admission_lifecycle = HostLifecycle::Running;
            shared.shutdown_command_id = None;
        }
        let status = CommandStatus::try_new(
            envelope.command_id,
            Some(admission),
            ApplicationState::Rejected(reason),
            JournalState::Pending,
        )
        .map_err(status_violation)?;
        self.complete_status(status)?;
        let blocked = self.offer_terminal_command_audit(envelope.command_id)?;
        Ok(Some(ApplyResult::completed(blocked)))
    }

    fn reject_fault_blocked_science(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
    ) -> Result<Option<ApplyResult>, HostAccessError> {
        let selection_on_incomplete_step = self.has_incomplete_scientific_step()
            && matches!(&envelope.command, HostCommand::UpdateSelection(_));
        let blocked_by_fault = selection_on_incomplete_step
            || matches!(
                &envelope.command,
                HostCommand::Step
                    | HostCommand::Resume
                    | HostCommand::UpdateSimulation(
                        scriptbots_core::SimulationCommand {
                            paused: Some(false),
                            ..
                        } | scriptbots_core::SimulationCommand {
                            step_once: true,
                            ..
                        }
                    )
                    | HostCommand::UpdateConfig(_)
                    | HostCommand::AdjustAgentMutationRates { .. }
                    | HostCommand::SpawnAgent { .. }
                    | HostCommand::SpawnCrossover { .. }
                    | HostCommand::Emigrate { .. }
                    | HostCommand::Immigrate { .. }
                    | HostCommand::ApplyMap { .. }
                    | HostCommand::Intervention(_)
            );
        if self.latched_fault.is_none() || !blocked_by_fault {
            return Ok(None);
        }
        let blocked = self.complete_failed(
            envelope.command_id,
            admission,
            "science_blocked",
            "host science is stopped by a latched fault".to_owned(),
        )?;
        Ok(Some(ApplyResult::completed(blocked)))
    }

    fn reject_tick_limit_science(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
    ) -> Result<Option<ApplyResult>, HostAccessError> {
        if !self.tick_limit_reached()
            || !matches!(
                &envelope.command,
                HostCommand::Step
                    | HostCommand::Resume
                    | HostCommand::UpdateSimulation(
                        scriptbots_core::SimulationCommand {
                            paused: Some(false),
                            ..
                        } | scriptbots_core::SimulationCommand {
                            step_once: true,
                            ..
                        }
                    )
                    | HostCommand::UpdateConfig(_)
                    | HostCommand::AdjustAgentMutationRates { .. }
                    | HostCommand::SpawnAgent { .. }
                    | HostCommand::SpawnCrossover { .. }
                    | HostCommand::Emigrate { .. }
                    | HostCommand::Immigrate { .. }
                    | HostCommand::ApplyMap { .. }
                    | HostCommand::Intervention(_)
            )
        {
            return Ok(None);
        }
        let blocked = self.complete_failed(
            envelope.command_id,
            admission,
            "tick_limit_reached",
            format!(
                "the finite run reached its terminal world tick {}; no later science is allowed",
                self.world.tick().0
            ),
        )?;
        Ok(Some(ApplyResult::completed(blocked)))
    }

    fn complete_playback_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        if !self.playback.paused {
            self.auto_pause = None;
        }
        self.revisions.control = next_control;
        self.complete_applied(envelope.command_id, admission)?;
        let blocked = self.offer_terminal_command_audit(envelope.command_id)?;
        Ok(ApplyResult::completed(blocked))
    }

    fn apply_config_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        config: Box<ScriptBotsConfig>,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        if let Err(error) = self.world.apply_config_update(*config) {
            let blocked = self.complete_failed(
                envelope.command_id,
                admission,
                "config_application",
                error.to_string(),
            )?;
            return Ok(ApplyResult::completed(blocked));
        }
        self.revisions.control = next_control;
        self.revisions.config = ConfigRevision::new(self.world.config_revision());
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, None, None)?;
        Ok(ApplyResult::completed(blocked))
    }

    fn apply_world_control_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        command: ControlCommand,
        next_control: ControlRevision,
        advances_scientific: bool,
    ) -> Result<ApplyResult, HostAccessError> {
        let next_scientific = advances_scientific
            .then(|| {
                self.revisions
                    .scientific
                    .checked_next()
                    .ok_or_else(|| protocol_violation("scientific revision exhausted"))
            })
            .transpose()?;
        // Bound dynamic intervention allocations before cloning, then account the actual
        // clone as well. An omitted input still advances science, so replay cannot mistake
        // the remaining observations for a complete input interval.
        let retained_scientific_command = scientific_command_retained_bytes(&command)
            .filter(|bytes| *bytes <= MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES)
            .map(|_| command.clone())
            .filter(|command| {
                scientific_command_retained_bytes(command)
                    .is_some_and(|bytes| bytes <= MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES)
            });
        let is_apply_map = matches!(command, ControlCommand::ApplyMap { .. });
        match apply_control_command(&mut self.world, command) {
            Ok(ControlDisposition::WorldApplied) => {
                if is_apply_map {
                    self.snapshot_layers.refresh(&self.world)?;
                }
            }
            Ok(ControlDisposition::Playback(_)) => {
                return Err(protocol_violation(
                    "world HostCommand mapped to a playback-only core command",
                ));
            }
            Err(error) => {
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "world_control_application",
                    error.to_string(),
                )?;
                return Ok(ApplyResult::completed(blocked));
            }
        }
        self.revisions.control = next_control;
        if let Some(next_scientific) = next_scientific {
            self.revisions.scientific = next_scientific;
        }
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        if let Some(command) = retained_scientific_command {
            let retained = AppliedScientificCommand {
                command_id: envelope.command_id,
                admission_sequence: admission,
                boundary: applied,
                command,
            };
            let bytes = retained.retained_bytes();
            while self.scientific_commands.len() >= self.options.archived_command_capacity
                || self.scientific_command_bytes > MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES - bytes
            {
                let evicted = self
                    .scientific_commands
                    .pop_front()
                    .expect("a count or byte limit requires a retained entry");
                self.scientific_command_bytes -= evicted.retained_bytes();
            }
            self.scientific_command_bytes += bytes;
            self.scientific_commands.push_back(retained);
        }
        let blocked = self.offer_journal(envelope, applied, None, None)?;
        Ok(ApplyResult::completed(blocked))
    }

    /// Remove one agent from the world and park it for the mover (bd-emcv).
    ///
    /// Journals exactly like [`HostCommand::SpawnAgent`] does: an
    /// [`AppliedCommand`] boundary with an advanced scientific revision and no
    /// [`ScientificBoundary`]. That is not a shortcut — a `ScientificBoundary` is
    /// tick-shaped (events, summary, births, deaths, combat, resource tick) and a
    /// migration is not a tick, so most of those fields would have to be
    /// fabricated. The record that matters is the ENVELOPE, which names the
    /// departing UID, and the journal digests and retains it.
    ///
    /// A departure is deliberately NOT a death: no `DeathRecord` is written,
    /// because the organism is alive and about to be somewhere else.
    fn apply_emigrate_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        agent_uid: AgentUid,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        // Refuse rather than overwrite. The occupant of this slot is a living
        // organism that exists in no world; replacing it would delete an agent
        // from the run and every population count would still balance.
        if self.outbound_migrant.is_some() {
            let blocked = self.complete_failed(
                envelope.command_id,
                admission,
                "migration_outbound_occupied",
                "a previously emigrated agent has not been collected".to_owned(),
            )?;
            return Ok(ApplyResult::completed(blocked));
        }
        let next_scientific = self
            .revisions
            .scientific
            .checked_next()
            .ok_or_else(|| protocol_violation("scientific revision exhausted"))?;
        let migrant = match self.world.emigrate(agent_uid) {
            Ok(migrant) => migrant,
            Err(error) => {
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "migration_emigrate",
                    error.to_string(),
                )?;
                return Ok(ApplyResult::completed(blocked));
            }
        };
        self.outbound_migrant = Some(migrant);
        self.revisions.control = next_control;
        self.revisions.scientific = next_scientific;
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, None, None)?;
        Ok(ApplyResult::completed(blocked))
    }

    /// Admit the staged organism under a freshly minted local identity
    /// (bd-emcv).
    ///
    /// The command names `(origin_island, origin_uid)` and the staged organism
    /// carries its own origin UID; this checks that they agree before admitting
    /// anything. Without that check a mis-sequenced pair would journal a record
    /// describing one organism while a different one actually arrived, and the
    /// journal is the ONLY witness that a move happened at all — a wrong record
    /// there is worse than no record, because it reads as evidence.
    ///
    /// A refused arrival is re-staged, not dropped: [`WorldState::immigrate`]
    /// hands the organism back precisely so this path cannot lose it.
    fn apply_immigrate_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        origin_island: IslandId,
        origin_uid: AgentUid,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        let Some(migrant) = self.staged_immigrant.take() else {
            let blocked = self.complete_failed(
                envelope.command_id,
                admission,
                "migration_nothing_staged",
                "no organism is staged for this immigrate command".to_owned(),
            )?;
            return Ok(ApplyResult::completed(blocked));
        };
        if migrant.origin_uid() != origin_uid {
            let staged = migrant.origin_uid().get();
            self.staged_immigrant = Some(migrant);
            let blocked = self.complete_failed(
                envelope.command_id,
                admission,
                "migration_staged_mismatch",
                format!(
                    "immigrate command names origin uid {} but the staged organism is {staged}",
                    origin_uid.get()
                ),
            )?;
            return Ok(ApplyResult::completed(blocked));
        }
        let Some(next_scientific) = self.revisions.scientific.checked_next() else {
            self.staged_immigrant = Some(migrant);
            return Err(protocol_violation("scientific revision exhausted"));
        };
        let local_uid = match self.world.immigrate(migrant) {
            Ok(local_uid) => local_uid,
            Err(rejected) => {
                let (migrant, error) = rejected.into_parts();
                self.staged_immigrant = Some(migrant);
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "migration_immigrate",
                    error.to_string(),
                )?;
                return Ok(ApplyResult::completed(blocked));
            }
        };
        self.revisions.control = next_control;
        self.revisions.scientific = next_scientific;
        self.last_arrival = Some(MigrationArrival {
            origin_island,
            origin_uid,
            local_uid,
            tick: self.world.tick(),
        });
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, None, None)?;
        Ok(ApplyResult::completed(blocked))
    }

    fn apply_step_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        let next_scientific = self
            .revisions
            .scientific
            .checked_next()
            .ok_or_else(|| protocol_violation("scientific revision exhausted"))?;
        // A cadence batch seals this tick before shutdown can add a replay anchor.
        // The request is consumed only when the completed persistence batch is ready.
        self.refresh_open_genesis_origins();
        self.world.request_replay_world_digest();
        let completion = match self.step_world_outcome() {
            Ok(completion) => completion,
            Err(error) => {
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "world_step",
                    error.to_string(),
                )?;
                self.latched_fault = Some(HostFault::Scientific {
                    tick: self.world.tick(),
                    code: "world_step".to_owned(),
                    message: error.to_string(),
                });
                self.synchronize_health()?;
                return Ok(ApplyResult::completed(blocked));
            }
        };
        self.playback.paused = true;
        self.auto_pause = None;
        self.events.seal_genesis_origins();
        self.cadence_credit = 0;
        let scriptbots_core::StepCompletion {
            outcome,
            fault: completed_fault,
        } = completion;
        let scriptbots_core::StepOutcome {
            events,
            summary,
            births,
            deaths,
            combat,
            config_revision,
            resource_tick,
            persistence,
        } = outcome;
        self.revisions.control = next_control;
        self.revisions.scientific = next_scientific;
        self.revisions.config = ConfigRevision::new(config_revision);
        self.latest_completed_summary = Some(summary.clone());
        let tick = summary.tick;
        let completed_fault = completed_fault.as_ref().map(completed_fault_record);
        let mut scientific = ScientificBoundary::new(
            events,
            summary,
            births,
            deaths,
            combat,
            config_revision,
            resource_tick,
        );
        if let Some(fault) = completed_fault.clone() {
            scientific = scientific.with_fault(fault);
        }
        let scientific = Arc::new(scientific);
        let persistence = if completed_fault.is_some() {
            // No later science tick can reach the next persistence cadence after this fault.
            // Include the exact partial tail in the fault's own journal batch instead of
            // leaving lifecycle, narrative, and replay records stranded in the stopped world.
            self.persistence
                .stage_final_batch(&mut self.world)
                .map_err(|error| {
                    protocol_violation(format!(
                        "could not stage completed fault persistence: {error}"
                    ))
                })?
        } else {
            persistence.into_batch()
        };
        let applied = AppliedCommand {
            tick,
            revisions: self.revisions,
        };
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, Some(scientific), persistence)?;
        if let Some(fault) = completed_fault {
            self.latch_completed_step_fault(tick, &fault)?;
        }
        Ok(ApplyResult::completed(blocked).with_science())
    }

    fn apply_shutdown_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
        next_control: ControlRevision,
    ) -> Result<ApplyResult, HostAccessError> {
        {
            let mut shared = self.shared.borrow_mut();
            if shared.pending_audit_count != 0 {
                return Err(protocol_violation(
                    "shutdown application began before pre-admission audits drained",
                ));
            }
            shared.audit_gate_closed = true;
        }
        // Anchor an unsealed partial tail. A sealed cadence tick already carries the
        // digest requested by its step; it cannot be projected a second time.
        self.world.request_replay_world_digest();
        let persistence = match self.persistence.stage_final_batch(&mut self.world) {
            Ok(persistence) => persistence,
            Err(error) => {
                self.lifecycle = HostLifecycle::Stopping;
                self.shared
                    .borrow_mut()
                    .emit(HostEventKind::LifecycleChanged(HostLifecycle::Stopping))?;
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "shutdown_finalization",
                    error.to_string(),
                )?;
                // A refused tail can be a consequence of the original incomplete step.
                // Keep that first diagnosis while recording shutdown's own failed receipt.
                if self.latched_fault.is_none() {
                    self.latched_fault = Some(HostFault::Scientific {
                        tick: self.world.tick(),
                        code: "shutdown_finalization".to_owned(),
                        message: error.to_string(),
                    });
                }
                self.synchronize_health()?;
                return Ok(ApplyResult::completed(blocked));
            }
        };
        self.lifecycle = HostLifecycle::Stopping;
        self.shared
            .borrow_mut()
            .emit(HostEventKind::LifecycleChanged(HostLifecycle::Stopping))?;
        self.revisions.control = next_control;
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, None, persistence)?;
        self.synchronize_health()?;
        Ok(ApplyResult::completed(blocked))
    }

    /// Stage and journal the partial persistence tail without advancing a tick (bd-2mpi).
    ///
    /// The batch is the same projection shutdown stages, and it travels through the same
    /// journal admission, so the world reaches a sealed boundary only once its persistence
    /// obligation is acknowledged. Unlike shutdown, the host keeps running and control state is
    /// unchanged, so no control revision is consumed.
    fn apply_flush_persistence_command(
        &mut self,
        admission: AdmissionSequence,
        envelope: &CommandEnvelope,
    ) -> Result<ApplyResult, HostAccessError> {
        // The flushed boundary is the state a checkpoint captures, and a paused run may be
        // shut down at this very tick, leaving shutdown nothing to project. Anchor the
        // canonical digest here so replay verification still has a final state to compare.
        let sealed = self.world.persistence_boundary_status()
            == (scriptbots_core::PersistenceBoundaryStatus::Sealed {
                tick: self.world.tick(),
            });
        if self.world.config().persistence_interval != 0 && !sealed {
            self.world.request_replay_world_digest();
        }
        let persistence = match self.persistence.stage_final_batch(&mut self.world) {
            Ok(persistence) => persistence,
            Err(error) => {
                let blocked = self.complete_failed(
                    envelope.command_id,
                    admission,
                    "persistence_flush",
                    error.to_string(),
                )?;
                // An earlier fault is the diagnosis; a flush failing because of it is not.
                if self.latched_fault.is_none() {
                    self.latched_fault = Some(HostFault::Scientific {
                        tick: self.world.tick(),
                        code: "persistence_flush".to_owned(),
                        message: error.to_string(),
                    });
                }
                self.synchronize_health()?;
                return Ok(ApplyResult::completed(blocked));
            }
        };
        let applied = self.applied_boundary();
        self.complete_applied_with(envelope.command_id, admission, applied)?;
        let blocked = self.offer_journal(envelope, applied, None, persistence)?;
        Ok(ApplyResult::completed(blocked))
    }

    const fn applied_boundary(&self) -> AppliedCommand {
        AppliedCommand {
            tick: self.world.tick(),
            revisions: self.revisions,
        }
    }

    fn complete_applied(
        &self,
        command_id: CommandId,
        admission: AdmissionSequence,
    ) -> Result<(), HostAccessError> {
        self.complete_applied_with(command_id, admission, self.applied_boundary())
    }

    fn complete_applied_with(
        &self,
        command_id: CommandId,
        admission: AdmissionSequence,
        applied: AppliedCommand,
    ) -> Result<(), HostAccessError> {
        let status = CommandStatus::try_new(
            command_id,
            Some(admission),
            ApplicationState::Applied(applied),
            JournalState::Pending,
        )
        .map_err(status_violation)?;
        self.complete_status(status)
    }

    fn complete_failed(
        &mut self,
        command_id: CommandId,
        admission: AdmissionSequence,
        code: &str,
        message: String,
    ) -> Result<bool, HostAccessError> {
        let status = CommandStatus::try_new(
            command_id,
            Some(admission),
            ApplicationState::Failed(ApplicationFailure {
                code: code.to_owned(),
                message,
            }),
            JournalState::Pending,
        )
        .map_err(status_violation)?;
        self.complete_status(status)?;
        self.offer_terminal_command_audit(command_id)
    }

    fn offer_journal(
        &mut self,
        envelope: &CommandEnvelope,
        applied: AppliedCommand,
        scientific: Option<Arc<ScientificBoundary>>,
        persistence: Option<Arc<scriptbots_core::PersistenceBatch>>,
    ) -> Result<bool, HostAccessError> {
        let batch_id = JournalBatchId::new(self.session_id, self.next_journal_sequence);
        self.next_journal_sequence = self
            .next_journal_sequence
            .checked_add(1)
            .ok_or_else(|| protocol_violation("journal batch sequence exhausted"))?;
        let lifecycle = self
            .shared
            .borrow()
            .lifecycle_evidence(envelope.command_id)?;
        if command_envelope_digest(lifecycle.envelope())? != command_envelope_digest(envelope)? {
            return Err(protocol_violation(
                "journal command differs from its retained lifecycle envelope",
            ));
        }
        let scientific_event_sequence = scientific
            .as_ref()
            .map(|boundary| {
                self.events
                    .publish_pending(batch_id, applied, Arc::clone(boundary))
            })
            .transpose()?;
        let batch = Arc::new(JournalBatch::new(
            batch_id,
            scientific_event_sequence,
            Some(lifecycle),
            applied,
            scientific,
            persistence,
        ));
        self.active_journal_batch = Some(Arc::clone(&batch));
        let admission = self.try_admit_journal(&batch)?;
        let result = self.finish_journal_admission(&batch, admission, false);
        if result.is_ok() {
            self.active_journal_batch = None;
        }
        result
    }

    fn offer_terminal_command_audit(
        &mut self,
        command_id: CommandId,
    ) -> Result<bool, HostAccessError> {
        let lifecycle = self.shared.borrow().lifecycle_evidence(command_id)?;
        self.offer_command_lifecycle(lifecycle)
    }

    fn offer_command_lifecycle(
        &mut self,
        lifecycle: CommandLifecycleEvidence,
    ) -> Result<bool, HostAccessError> {
        let applied = lifecycle
            .terminal()
            .map(CommandLifecycleTransition::boundary)
            .ok_or_else(|| protocol_violation("terminal command lifecycle is empty"))?;
        let batch_id = JournalBatchId::new(self.session_id, self.next_journal_sequence);
        self.next_journal_sequence = self
            .next_journal_sequence
            .checked_add(1)
            .ok_or_else(|| protocol_violation("journal batch sequence exhausted"))?;
        let batch = Arc::new(JournalBatch::new(
            batch_id,
            None,
            Some(lifecycle),
            applied,
            None,
            None,
        ));
        self.active_journal_batch = Some(Arc::clone(&batch));
        let admission = self.try_admit_journal(&batch)?;
        let result = self.finish_journal_admission(&batch, admission, false);
        if result.is_ok() {
            self.active_journal_batch = None;
        }
        result
    }

    fn offer_automatic_journal(
        &mut self,
        applied: AppliedCommand,
        scientific: Arc<ScientificBoundary>,
        persistence: Option<Arc<scriptbots_core::PersistenceBatch>>,
    ) -> Result<bool, HostAccessError> {
        let batch_id = JournalBatchId::new(self.session_id, self.next_journal_sequence);
        self.next_journal_sequence = self
            .next_journal_sequence
            .checked_add(1)
            .ok_or_else(|| protocol_violation("journal batch sequence exhausted"))?;
        let scientific_event_sequence =
            self.events
                .publish_pending(batch_id, applied, Arc::clone(&scientific))?;
        let batch = Arc::new(JournalBatch::new(
            batch_id,
            Some(scientific_event_sequence),
            None,
            applied,
            Some(scientific),
            persistence,
        ));
        self.active_journal_batch = Some(Arc::clone(&batch));
        let admission = self.try_admit_journal(&batch)?;
        let result = self.finish_journal_admission(&batch, admission, false);
        if result.is_ok() {
            self.active_journal_batch = None;
        }
        result
    }

    fn finish_journal_admission(
        &mut self,
        batch: &Arc<JournalBatch>,
        admission: JournalAdmission,
        was_retained: bool,
    ) -> Result<bool, HostAccessError> {
        if self.retain_identity_violation(batch, admission)? {
            return Ok(true);
        }
        match admission {
            JournalAdmission::Accepted { .. } => {
                if let Some(command_id) = batch.command_id() {
                    self.shared
                        .borrow_mut()
                        .compact_command_envelope(command_id)?;
                }
                if batch.uses_ingress_audit_slot() {
                    self.shared.borrow_mut().release_pre_admission_audit()?;
                }
                self.retain_journal_persistence(batch)?;
                let shutdown_requirement = if batch.is_applied_shutdown() {
                    Some(self.journal.shutdown_commit_requirement())
                } else {
                    None
                };
                self.inflight_journal.insert(
                    batch.id(),
                    InflightJournal {
                        command_id: batch.command_id(),
                        scientific_event: batch.scientific_event_sequence(),
                        shutdown_requirement,
                        committed_volatile: false,
                    },
                );
                if was_retained {
                    self.retained_journal = None;
                    self.retained_blocker = None;
                }
                Ok(self.pending_journal_persistence.is_some())
            }
            JournalAdmission::Full { capacity, .. } => {
                self.retained_journal = Some(Arc::clone(batch));
                if let Some(command_id) = batch.command_id() {
                    self.shared
                        .borrow_mut()
                        .compact_command_envelope(command_id)?;
                }
                self.retained_blocker = Some(HostBlocker::JournalFull {
                    batch_id: batch.id(),
                    capacity,
                });
                self.synchronize_health()?;
                Ok(true)
            }
            JournalAdmission::Closed { .. } => {
                self.fail_closed_batch(batch)?;
                Ok(true)
            }
        }
    }

    fn latch_completed_step_fault(
        &mut self,
        tick: Tick,
        fault: &ScientificBoundaryFault,
    ) -> Result<(), HostAccessError> {
        // Admission can already have failed with a closed or identity-mismatched journal.
        // Preserve that terminal diagnosis; the scientific boundary still carries its own
        // fault record, but it must not hide the fact that its evidence was not admitted.
        if self.latched_fault.is_none() {
            self.latched_fault = Some(HostFault::Scientific {
                tick,
                code: fault.code().to_owned(),
                message: fault.message().to_owned(),
            });
        }
        self.synchronize_health().map(|_| ())
    }

    fn automatic_step(&mut self) -> Result<ApplyResult, HostAccessError> {
        self.ensure_journal_sequence_available()?;
        let previous_config = self.revisions.config;
        let previous_summary = self
            .latest_completed_summary
            .as_ref()
            .filter(|prior| {
                self.events.hot.load().entries.back().is_some_and(|entry| {
                    entry.event.tick == prior.tick
                        && entry.event.revisions.config == previous_config
                })
            })
            .cloned();
        let next_scientific = self
            .revisions
            .scientific
            .checked_next()
            .ok_or_else(|| protocol_violation("scientific revision exhausted"))?;
        self.refresh_open_genesis_origins();
        self.world.request_replay_world_digest();
        let completion = match self.step_world_outcome() {
            Ok(completion) => completion,
            Err(error) => {
                self.latched_fault = Some(HostFault::Scientific {
                    tick: self.world.tick(),
                    code: "world_step".to_owned(),
                    message: error.to_string(),
                });
                self.synchronize_health()?;
                return Ok(ApplyResult::blocked());
            }
        };
        self.events.seal_genesis_origins();
        let scriptbots_core::StepCompletion {
            outcome,
            fault: completed_fault,
        } = completion;
        let scriptbots_core::StepOutcome {
            events,
            summary,
            births,
            deaths,
            combat,
            config_revision,
            resource_tick,
            persistence,
        } = outcome;
        self.revisions.scientific = next_scientific;
        self.revisions.config = ConfigRevision::new(config_revision);
        // Run acknowledges each active rule independently. A different rule may
        // still stop playback, and a cleared condition rearms when it recurs.
        let prior = if previous_config == self.revisions.config {
            previous_summary.as_ref()
        } else {
            None
        };
        if let Some(rule) = AutoPauseRule::triggered(&self.world.config().control, &summary, prior)
        {
            self.auto_pause = Some(rule);
            self.playback.paused = true;
            self.cadence_credit = 0;
        }
        self.latest_completed_summary = Some(summary.clone());
        let tick = summary.tick;
        self.shared.borrow_mut().visible_boundary = AppliedCommand {
            tick,
            revisions: self.revisions,
        };
        let completed_fault = completed_fault.as_ref().map(completed_fault_record);
        let mut scientific = ScientificBoundary::new(
            events,
            summary,
            births,
            deaths,
            combat,
            config_revision,
            resource_tick,
        );
        if let Some(fault) = completed_fault.clone() {
            scientific = scientific.with_fault(fault);
        }
        let scientific = Arc::new(scientific);
        let persistence = if completed_fault.is_some() {
            self.persistence
                .stage_final_batch(&mut self.world)
                .map_err(|error| {
                    protocol_violation(format!(
                        "could not stage completed fault persistence: {error}"
                    ))
                })?
        } else {
            persistence.into_batch()
        };
        let applied = AppliedCommand {
            tick,
            revisions: self.revisions,
        };
        let blocked = self.offer_automatic_journal(applied, scientific, persistence)?;
        if let Some(fault) = completed_fault {
            self.latch_completed_step_fault(tick, &fault)?;
        }
        Ok(ApplyResult::science(
            blocked || self.latched_fault.is_some(),
        ))
    }

    fn step_world_outcome(
        &mut self,
    ) -> Result<scriptbots_core::StepCompletion, scriptbots_core::WorldStepError> {
        let completion = if self.options.trace_history_capacity == 0 {
            self.persistence.step_outcome(&mut self.world)
        } else {
            let mut tracer = WorldStepTracer::default();
            let completion = self
                .persistence
                .step_traced_outcome(&mut self.world, &mut tracer);
            if completion.is_ok()
                && let Some(trace) = tracer.latest()
            {
                if self.step_traces.len() == self.options.trace_history_capacity {
                    self.step_traces.pop_front();
                }
                self.step_traces.push_back(trace.clone());
            }
            completion
        };
        if completion.is_ok()
            && let Some(history) = &mut self.creature_cues
        {
            history.observe(&self.world);
        }
        completion
    }

    fn automatic_budget(
        &mut self,
        elapsed_nanos: u64,
        speed_multiplier: f32,
        step_limit: usize,
    ) -> AutomaticBudget {
        let speed_units = speed_units(speed_multiplier);
        let threshold = u128::from(self.options.tick_period_nanos) * SPEED_SCALE;
        let step_limit = step_limit.min(self.options.max_automatic_steps_per_drive);
        let step_limit = self.options.stop_at_tick.map_or(step_limit, |limit| {
            step_limit.min(
                usize::try_from(limit.0.saturating_sub(self.world.tick().0)).unwrap_or(usize::MAX),
            )
        });
        let total_credit = self
            .cadence_credit
            .saturating_add(u128::from(elapsed_nanos).saturating_mul(u128::from(speed_units)));
        let due = total_credit / threshold;
        let admitted = due.min(u128::try_from(step_limit).unwrap_or(u128::MAX));
        let steps = usize::try_from(admitted).unwrap_or(step_limit);
        let skipped = due.saturating_sub(admitted);
        self.cadence_credit =
            (total_credit % threshold).saturating_add(admitted.saturating_mul(threshold));
        AutomaticBudget {
            steps,
            due: u64::try_from(due).unwrap_or(u64::MAX),
            skipped: u64::try_from(skipped).unwrap_or(u64::MAX),
        }
    }

    fn consume_automatic_credit(&mut self) {
        let threshold = u128::from(self.options.tick_period_nanos) * SPEED_SCALE;
        self.cadence_credit = self.cadence_credit.saturating_sub(threshold);
    }

    /// Drive one monotonic boundary with a per-call limit on automatic science.
    ///
    /// The configured catch-up bound still applies. Whole opportunities beyond
    /// the effective limit are reported as skipped, and fractional credit follows
    /// the ordinary playback rules. A zero limit services commands and journal
    /// receipts while suppressing automatic science.
    ///
    /// # Errors
    /// Returns a host access error if time moves backwards or the owner cannot
    /// process the boundary.
    #[allow(
        clippy::too_many_lines,
        reason = "the sole-owner boundary keeps its ordered command, science, health, and publication phases visible together"
    )]
    pub fn drive_with_automatic_step_limit(
        &mut self,
        now: ManualInstant,
        step_limit: usize,
    ) -> Result<DriveReceipt, HostAccessError> {
        if self.last_now.is_some_and(|last| now < last) {
            return Err(protocol_violation("manual time moved backwards"));
        }
        let elapsed_nanos = self
            .last_now
            .map_or(0, |last| now.as_nanos().saturating_sub(last.as_nanos()));
        let first_boundary = self.last_now.is_none();
        let was_running = self.lifecycle == HostLifecycle::Running && !self.playback.paused;
        let prior_speed = self.playback.speed_multiplier;
        self.last_now = Some(now);

        self.events.cancel_publish_reservation();
        let events_before = self.events.published_total();
        let event_was_pressured = self.event_pressure.is_some();
        self.poll_journal_receipts()?;
        let authority_blocked = self.shared.borrow_mut().poll_pending_command_authority();
        if !authority_blocked {
            self.request_scheduled_failure_shutdown()?;
            self.request_tick_limit_shutdown()?;
        }
        if self.event_pressure.is_some() {
            self.prepare_scientific_event_slot()?;
        }
        let mut commands_completed = 0;
        let mut scientific_steps = 0;
        let mut automatic_steps_due = 0;
        let mut automatic_steps_skipped = 0;
        let mut explicit_step_applied = false;

        let audit_blocked = if authority_blocked || self.active_command_is_unresolved() {
            true
        } else if self.retained_journal.is_none() {
            self.drain_pending_command_audits()?
        } else {
            true
        };
        if !audit_blocked {
            loop {
                if self.pending_journal_persistence.is_some()
                    && self.next_command_requires_persistence_boundary()
                {
                    break;
                }
                let requests_science =
                    self.next_command_requires_scientific_event() && !self.tick_limit_reached();
                if (self.scheduled_barrier.is_some() || requests_science)
                    && !self.service_due_config_patch(requests_science)?
                {
                    break;
                }
                if requests_science && !self.prepare_scientific_event_slot()? {
                    break;
                }
                let Some(admitted) = self.pop_command() else {
                    break;
                };
                if self.active_command.is_none() {
                    self.active_command_started = false;
                }
                self.active_command = Some(admitted.clone());
                let result = self.apply_command(admitted);
                let reservation_unused = result
                    .as_ref()
                    .map_or(true, |result| !result.science_completed);
                if reservation_unused {
                    self.events.cancel_publish_reservation();
                }
                if let Err(error) = &result
                    && self.active_command_is_unresolved()
                {
                    self.fault_unresolved_active_command(error);
                }
                if result.is_ok() {
                    self.active_command = None;
                    self.active_command_started = false;
                }
                let result = result?;
                commands_completed += usize::from(result.command_completed);
                scientific_steps += usize::from(result.science_completed);
                explicit_step_applied |= result.science_completed;
                if result.blocked {
                    break;
                }
            }
        }

        if !first_boundary
            && !explicit_step_applied
            && was_running
            && self.lifecycle == HostLifecycle::Running
            && !self.playback.paused
            && self.retained_journal.is_none()
            && self.pending_journal_persistence.is_none()
            && self.scheduled_barrier.is_none()
            && self.latched_fault.is_none()
            && !self.tick_limit_reached()
            && self.event_pressure.is_none()
            && !event_was_pressured
            && !authority_blocked
        {
            let budget = self.automatic_budget(elapsed_nanos, prior_speed, step_limit);
            automatic_steps_due = budget.due;
            automatic_steps_skipped = budget.skipped;
            for _ in 0..budget.steps {
                if self.tick_limit_reached() {
                    break;
                }
                if !self.service_due_config_patch(true)? {
                    break;
                }
                if !self.prepare_scientific_event_slot()? {
                    break;
                }
                let result = self.automatic_step();
                let reservation_unused = result
                    .as_ref()
                    .map_or(true, |result| !result.science_completed);
                if reservation_unused {
                    self.events.cancel_publish_reservation();
                }
                let result = result?;
                if result.science_completed {
                    self.consume_automatic_credit();
                    scientific_steps += 1;
                }
                if result.blocked || self.playback.paused {
                    break;
                }
            }
        } else if self.playback.paused || explicit_step_applied {
            self.cadence_credit = 0;
        }

        self.request_tick_limit_shutdown()?;
        self.synchronize_health()?;
        let latest = self.snapshots.latest();
        let (command_queue_depth, last_applied_command) = {
            let shared = self.shared.borrow();
            (
                shared.queue.len(),
                shared.last_applied.map(|(_, command_id)| command_id),
            )
        };
        let presentation_changed = latest.revisions.control != self.revisions.control
            || !Arc::ptr_eq(&latest.scheduled_patches, &self.scheduled_patches)
            || (!self.has_incomplete_scientific_step()
                && (latest.revisions.config != self.revisions.config
                    || latest.config.closed != self.world.is_closed()))
            || latest.playback != self.playback
            || latest.lifecycle != self.lifecycle
            || latest.health != self.health
            || latest.command_queue_depth != command_queue_depth
            || latest.last_applied_command != last_applied_command;
        let scientific_since_publication = self
            .revisions
            .scientific
            .get()
            .saturating_sub(self.last_published_scientific.get());
        let science_cadence_due = scientific_steps != 0
            && scientific_since_publication >= self.options.snapshot_interval_ticks;
        let should_publish = presentation_changed || science_cadence_due;
        let snapshots_published = usize::from(should_publish);
        if should_publish {
            self.publish_snapshot()?;
        }
        let events_published =
            usize::try_from(self.events.published_total().saturating_sub(events_before))
                .unwrap_or(usize::MAX);
        self.events.cancel_publish_reservation();
        Ok(DriveReceipt {
            now,
            commands_completed,
            scientific_steps,
            automatic_steps_due,
            automatic_steps_skipped,
            scientific_revision: self.revisions.scientific,
            snapshots_published,
            events_published,
            blocker: self.current_blocker(),
        })
    }
}

impl ManualHostDriver for HostCore {
    fn session_id(&self) -> HostSessionId {
        self.session_id
    }

    fn drive(&mut self, now: ManualInstant) -> Result<DriveReceipt, HostAccessError> {
        self.drive_with_automatic_step_limit(now, self.options.max_automatic_steps_per_drive)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct AutomaticBudget {
    steps: usize,
    due: u64,
    skipped: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct ApplyResult {
    command_completed: bool,
    science_completed: bool,
    blocked: bool,
}

impl ApplyResult {
    const fn completed(blocked: bool) -> Self {
        Self {
            command_completed: true,
            science_completed: false,
            blocked,
        }
    }

    const fn with_science(mut self) -> Self {
        self.science_completed = true;
        self
    }

    const fn science(blocked: bool) -> Self {
        Self {
            command_completed: false,
            science_completed: true,
            blocked,
        }
    }

    const fn blocked() -> Self {
        Self {
            command_completed: false,
            science_completed: false,
            blocked: true,
        }
    }
}

fn validate_options(options: HostCoreOptions) -> Result<(), HostCoreBuildError> {
    if options.trace_history_capacity > MAX_HOST_CHECKPOINT_ENTRIES {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "trace_history_capacity exceeds the fixed host checkpoint bound".to_owned(),
        });
    }
    if options.command_capacity == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "command_capacity must be nonzero".to_owned(),
        });
    }
    if options.archived_command_capacity == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "archived_command_capacity must be nonzero".to_owned(),
        });
    }
    if options.tick_period_nanos == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "tick_period_nanos must be nonzero".to_owned(),
        });
    }
    if options.max_automatic_steps_per_drive == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "max_automatic_steps_per_drive must be nonzero".to_owned(),
        });
    }
    if options.snapshot_interval_ticks == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "snapshot_interval_ticks must be nonzero".to_owned(),
        });
    }
    if options.scientific_event_capacity == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "scientific_event_capacity must be nonzero".to_owned(),
        });
    }
    if options.genesis_origin_capacity == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "genesis_origin_capacity must be nonzero".to_owned(),
        });
    }
    if options.protocol_event_capacity == 0 {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "protocol_event_capacity must be nonzero".to_owned(),
        });
    }
    if !options.initial_playback.speed_multiplier.is_finite()
        || options.initial_playback.speed_multiplier < 0.0
    {
        return Err(HostCoreBuildError::InvalidOptions {
            message: "initial speed multiplier must be finite and non-negative".to_owned(),
        });
    }
    Ok(())
}

fn published_auto_pause_reason(
    rule: Option<AutoPauseRule>,
    playback: PlaybackSnapshot,
    tick: u64,
    summary: Option<&TickSummary>,
) -> Option<String> {
    let rule = rule?;
    let summary = summary?;
    if !playback.paused || summary.tick.0 != tick || !rule.matches(summary) {
        return None;
    }
    Some(match rule {
        AutoPauseRule::SpikeHit => format!("Tick {tick}: {} spike hits", summary.spike_hits),
        AutoPauseRule::MaxAge(limit) => {
            format!(
                "Tick {tick}: maximum age {} reached {limit}",
                summary.max_age
            )
        }
        AutoPauseRule::LowPopulation(limit) => {
            format!(
                "Tick {tick}: population {} at or below {limit}",
                summary.agent_count
            )
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum AutoPauseRule {
    SpikeHit,
    MaxAge(u32),
    LowPopulation(u32),
}

impl AutoPauseRule {
    fn triggered(
        policy: &scriptbots_core::ControlSettings,
        summary: &TickSummary,
        previous_summary: Option<&TickSummary>,
    ) -> Option<Self> {
        [
            policy.auto_pause_on_spike_hit.then_some(Self::SpikeHit),
            policy.auto_pause_age_above.map(Self::MaxAge),
            policy.auto_pause_population_below.map(Self::LowPopulation),
        ]
        .into_iter()
        .flatten()
        .find(|rule| {
            rule.matches(summary) && previous_summary.is_none_or(|prior| !rule.matches(prior))
        })
    }

    fn matches(self, summary: &TickSummary) -> bool {
        match self {
            Self::SpikeHit => summary.spike_hits > 0,
            Self::MaxAge(limit) => summary.max_age >= limit,
            Self::LowPopulation(limit) => summary.agent_count <= limit as usize,
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn speed_units(speed: f32) -> u64 {
    let scaled = f64::from(speed) * 1_000_000.0;
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else {
        scaled.round() as u64
    }
}

fn status_violation(error: StatusCombinationError) -> HostAccessError {
    protocol_violation(error.to_string())
}

fn completed_fault_record(fault: &CompletedStepFault) -> ScientificBoundaryFault {
    let code = match fault {
        CompletedStepFault::BrainSpawn(_) => "brain_spawn",
        CompletedStepFault::ScientificState(_) => "scientific_state",
    };
    ScientificBoundaryFault::new(code, fault.to_string())
}

fn protocol_violation(message: impl Into<String>) -> HostAccessError {
    HostAccessError::ProtocolViolation {
        message: message.into(),
    }
}

#[cfg(test)]
pub(crate) mod fault_retry_fixture {
    use super::*;
    use scriptbots_core::{BrainSpawnError, ScriptBotsConfig};
    use std::sync::Mutex;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Outcome {
        Durable,
        Failed,
        Closed,
    }

    #[derive(Default)]
    pub struct State {
        attempts: Vec<(u64, Arc<JournalBatch>)>,
        receipts: VecDeque<JournalReceipt>,
        polls: usize,
        sink_calls: Arc<Mutex<usize>>,
    }

    struct Sink {
        authority: PersistenceCommitAuthority,
        calls: Arc<Mutex<usize>>,
    }

    impl scriptbots_core::WorldPersistence for Sink {
        fn on_tick(
            &mut self,
            _: &PersistenceBatch,
        ) -> Result<(), scriptbots_core::PersistenceAdmissionError> {
            *self.calls.lock().unwrap() += 1;
            Ok(())
        }

        fn commit_authority(&self) -> Option<PersistenceCommitAuthority> {
            Some(self.authority.clone())
        }
    }

    struct Journal {
        state: Rc<RefCell<State>>,
        authority: PersistenceCommitAuthority,
        now: Box<dyn Fn() -> u64>,
        full_remaining: usize,
        outcome: Outcome,
    }

    impl JournalPort for Journal {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            let mut state = self.state.borrow_mut();
            state.attempts.push(((self.now)(), Arc::clone(batch)));
            let fault = batch
                .scientific()
                .is_some_and(|science| science.fault().is_some());
            if fault && self.full_remaining > 0 {
                self.full_remaining -= 1;
                return JournalAdmission::Full {
                    batch_id: batch.id(),
                    capacity: 1,
                };
            }
            if fault && self.outcome == Outcome::Closed {
                return JournalAdmission::Closed {
                    batch_id: batch.id(),
                };
            }
            if fault {
                // A weaker receipt must not let a durable owner exit before its real result.
                state.receipts.push_back(JournalReceipt::new(
                    batch.id(),
                    JournalReceiptState::CommittedVolatile,
                ));
            }
            let terminal = if fault && self.outcome == Outcome::Failed {
                JournalReceiptState::Failed(JournalFailure {
                    code: "fault_retry_storage_failure".to_owned(),
                    message: "the completed fault could not commit".to_owned(),
                })
            } else {
                JournalReceiptState::Durable
            };
            state
                .receipts
                .push_back(JournalReceipt::new(batch.id(), terminal));
            JournalAdmission::Accepted {
                batch_id: batch.id(),
            }
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            let mut state = self.state.borrow_mut();
            state.polls += 1;
            assert!(
                state.polls < 256,
                "driver failed to finish the bounded journal script"
            );
            // Separate weak and terminal acknowledgements across actual owner boundaries.
            let count = limit.min(1).min(state.receipts.len());
            state.receipts.drain(..count).collect()
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::ProcessLocal
        }

        fn persistence_commit_authority(&self) -> Option<PersistenceCommitAuthority> {
            Some(self.authority.clone())
        }
    }

    pub fn host(
        interval: u32,
        outcome: Outcome,
        now: Box<dyn Fn() -> u64>,
    ) -> (HostCore, Rc<RefCell<State>>) {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: interval,
            population_minimum: 1,
            population_spawn_interval: 0,
            closed: false,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .brain_registry_mut()
            .unwrap()
            .register("test.driver-fault", |_rng| {
                Err(BrainSpawnError::new(
                    "test.driver-fault",
                    std::io::Error::other("deliberate completed population failure"),
                ))
            });
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let state = Rc::new(RefCell::new(State::default()));
        let persistence = world
            .bind_persistence(Box::new(Sink {
                authority: authority.clone(),
                calls: Arc::clone(&state.borrow().sink_calls),
            }))
            .unwrap();
        let core = HostCore::with_journal_and_persistence(
            HostSessionId::new(0x517e),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                ..HostCoreOptions::default()
            },
            Box::new(Journal {
                state: Rc::clone(&state),
                authority,
                now,
                full_remaining: 2,
                outcome,
            }),
            persistence,
        )
        .unwrap();
        (core, state)
    }

    pub fn assert_finished(
        core: &HostCore,
        state: &State,
        interval: u32,
        outcome: Outcome,
        maintenance: u64,
    ) {
        let attempts = state
            .attempts
            .iter()
            .filter(|(_, batch)| batch.scientific().is_some())
            .collect::<Vec<_>>();
        assert_eq!(
            attempts.len(),
            3,
            "Full must retry through the actual driver"
        );
        for pair in attempts.windows(2) {
            assert!(Arc::ptr_eq(&pair[0].1, &pair[1].1));
            assert!(
                pair[1].0 - pair[0].0 >= maintenance,
                "retry ran before maintenance"
            );
        }
        let batch = &attempts[0].1;
        assert!(batch.scientific().unwrap().fault().is_some());
        assert_eq!(batch.persistence().is_some(), interval != 0);
        assert_eq!(
            core.world_tick(),
            Tick(1),
            "fault must prevent later science"
        );
        assert_eq!(*state.sink_calls.lock().unwrap(), 0);
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        assert_eq!(
            core.persistence.last_admitted_tick(),
            (interval != 0 && outcome == Outcome::Durable).then_some(Tick(1))
        );
        if outcome == Outcome::Durable {
            assert!(matches!(
                core.health(),
                HostHealth::Faulted(HostFault::Scientific { code, .. }) if code == "brain_spawn"
            ));
            assert!(!core.persistence.has_pending_batch());
            let mut port = core.local_port();
            for id in 1..=3 {
                let status = port.command_status(CommandId::new(id)).unwrap().unwrap();
                assert_eq!(status.journal(), &JournalState::Durable);
                if id == 2 {
                    assert!(matches!(
                        status.application(),
                        ApplicationState::Failed(failure) if failure.code == "science_blocked"
                    ));
                } else {
                    assert!(matches!(
                        status.application(),
                        ApplicationState::Applied(applied) if applied.tick == Tick(1)
                    ));
                }
            }
        } else {
            let expected = if outcome == Outcome::Closed {
                "journal_closed"
            } else {
                "fault_retry_storage_failure"
            };
            assert!(matches!(
                core.health(),
                HostHealth::Faulted(HostFault::Journal { failure, .. }) if failure.code == expected
            ));
            assert_eq!(core.persistence.has_pending_batch(), interval != 0);
            if interval != 0 {
                assert!(std::ptr::eq(
                    core.persistence.pending_batch().unwrap(),
                    batch.persistence().unwrap().as_ref()
                ));
            }
            if outcome == Outcome::Closed {
                assert!(Arc::ptr_eq(batch, &core.pending_journal_batch().unwrap()));
                assert!(!core.journal_full_retry_needed());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BrainProjectionRequest, CommandAuthorityLookupFailure, JournaledCommandAuthority,
        ProjectionBroker, ProjectionCamera, ProjectionClientId, ProjectionDetail, ProjectionLimits,
        ProjectionRanking, ProjectionRequest, ProjectionRequestRevision, ProjectionSelection,
        ProjectionViewport, project_snapshot,
    };
    use scriptbots_core::{
        ActivationLayer, AgentData, AgentUid, BrainActivations, BrainInspection,
        BrainInspectionLimits, BrainInspectionSnapshot, BrainRunner, BrainSpawnError, Generation,
        HydrologyField, HydrologyFlowDirection, HydrologyTile, HydrologyTileLayer, INPUT_SIZE,
        MapArtifact, MapArtifactMetadata, MapGeneratorKind, OUTPUT_SIZE, Position, ScalarField,
        ScriptBotsConfig, SelectionMode, SelectionState, SelectionUpdate, TerrainLayer, Velocity,
        bound_brain_inspection,
    };
    use std::{hint::black_box, sync::Mutex, time::Instant};

    #[test]
    fn inspector_rejects_invalid_bounds_before_looking_up_an_agent() {
        let owner = continuation_owner(71);
        let missing = AgentUid(u64::MAX);
        let page = crate::channel::INSPECTOR_GENOME_PAGE_SIZE;
        let max = crate::channel::MAX_INSPECTOR_CONTRIBUTORS;
        assert!(
            owner
                .inspect_agent_with_attribution(missing, None, 0, false)
                .unwrap()
                .is_none()
        );
        assert!(
            owner
                .inspect_agent_with_attribution(missing, Some(max), page, true)
                .unwrap()
                .is_none()
        );
        let error = |contributors, offset| match owner.inspect_agent_with_attribution(
            missing,
            contributors,
            offset,
            true,
        ) {
            Err(HostAccessError::ProtocolViolation { message }) => message,
            _ => panic!("invalid inspector request must be refused"),
        };
        assert_eq!(
            error(Some(max + 1), 1),
            "sensor explanation contributor limit exceeded"
        );
        assert_eq!(error(None, 1), "invalid genome page offset");
        let overflowing_page = usize::MAX - usize::MAX % page;
        assert_eq!(error(None, overflowing_page), "invalid genome page offset");
    }

    fn world(persistence_interval: u32) -> WorldState {
        WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval,
            ..ScriptBotsConfig::default()
        })
        .expect("deterministic test world")
    }

    fn continuation_world() -> WorldState {
        continuation_world_with_interval(1)
    }

    fn continuation_world_with_interval(persistence_interval: u32) -> WorldState {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            rng_seed: Some(0x5eed_cafe),
            persistence_interval,
            closed: true,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            narrative_interval: 1,
            history_capacity: 16,
            ..ScriptBotsConfig::default()
        })
        .expect("nonempty continuation world");
        for _ in 0..3 {
            world
                .try_spawn_agent(AgentData::default())
                .expect("real founder");
        }
        world.set_resource_ledger_enabled(true);
        world
    }

    fn continuation_owner(session: u64) -> HostCore {
        let mut options = options(true);
        options.trace_history_capacity = 2;
        let mut owner = HostCore::new(HostSessionId::new(session), continuation_world(), options)
            .expect("real continuation owner");
        owner
            .install_schedule(
                vec![
                    scheduled(1, 1, serde_json::json!({"food_max": 0.61})),
                    scheduled(2, 3, serde_json::json!({"food_max": 0.72})),
                ],
                resolve_test_schedule,
            )
            .expect("real prepared schedule");
        owner
    }

    fn settle_continuation_command(owner: &mut HostCore, envelope: CommandEnvelope, now: u64) {
        let command_id = envelope.command_id;
        // Each declared scheduled action may need its own journal boundary before the
        // command. Keep the original four polls per item, but observe settlement itself.
        let scheduled = owner
            .schedule
            .as_ref()
            .map_or(0, |queue| queue.remaining.len());
        let poll_budget = 4 * (scheduled + 1);
        let mut port = owner.local_port();
        port.submit(envelope).expect("actual admitted command");
        for _ in 0..poll_budget {
            owner
                .drive(ManualInstant::from_nanos(now))
                .expect("actual manual owner drive");
            let status = port
                .command_status(command_id)
                .expect("actual command status read")
                .expect("admitted command retains its identity");
            if !matches!(status.application(), ApplicationState::Admitted)
                && matches!(
                    status.journal(),
                    JournalState::CommittedVolatile | JournalState::Durable
                )
                && owner.inflight_journal.is_empty()
                && owner.retained_journal.is_none()
                && owner.scheduled_barrier.is_none()
                && owner.active_command.is_none()
                && owner.shared.borrow().pending_audit_count == 0
                && owner.shared.borrow().queue.is_empty()
            {
                return;
            }
        }
        panic!(
            "actual command {command_id:?} did not settle its application/journal boundary within {poll_budget} polls"
        );
    }

    fn assert_continued_owner_outputs(restored: &HostCore, oracle: &HostCore) {
        assert_eq!(
            restored.scientific_digest_v1().unwrap(),
            oracle.scientific_digest_v1().unwrap()
        );
        assert_eq!(restored.world.config_audit(), oracle.world.config_audit());
        assert_eq!(
            restored.scheduled_patches.as_ref(),
            oracle.scheduled_patches.as_ref()
        );
        assert_eq!(
            restored.events.published_total(),
            oracle.events.published_total()
        );
        assert_eq!(
            restored.shared.borrow().next_admission,
            oracle.shared.borrow().next_admission
        );
        assert_eq!(
            restored.shared.borrow().next_event,
            oracle.shared.borrow().next_event
        );
        assert_eq!(restored.next_journal_sequence, oracle.next_journal_sequence);
    }

    fn assert_idle_checkpoint_unchanged(owner: &mut HostCore, now: u64) {
        let before = owner
            .capture_host_checkpoint_v1()
            .unwrap()
            .encode()
            .unwrap();
        let snapshot = owner.latest_snapshot();
        let receipt = owner.drive(ManualInstant::from_nanos(now)).unwrap();
        assert_eq!(receipt.scientific_steps, 0);
        assert_eq!(receipt.snapshots_published, 0);
        assert!(Arc::ptr_eq(&snapshot, &owner.latest_snapshot()));
        assert_eq!(
            owner
                .capture_host_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap(),
            before
        );
    }

    fn assert_retained_step_traces(checkpoint: &HostCheckpointV1, completed_steps: u64) {
        let capacity = checkpoint.state.options.trace_history_capacity;
        assert_eq!(
            checkpoint.step_traces().len(),
            usize::try_from(completed_steps).unwrap().min(capacity)
        );
        assert!(checkpoint.step_traces().iter().all(|trace| {
            trace.validate_contract().is_ok()
                && trace.stages.iter().all(|stage| {
                    matches!(
                        stage.capture,
                        scriptbots_core::WorldStepTraceCapture::Complete { .. }
                    )
                })
        }));
    }

    fn assert_continued_command_retry(restored: &HostCore, completed_steps: u64) {
        let previous = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
        let cut = restored.next_journal_sequence;
        let mut port = restored.local_port();
        let replay = port.submit(previous).expect("exact old command retry");
        assert!(matches!(replay.application(), ApplicationState::Applied(_)));
        assert_eq!(restored.next_journal_sequence, cut);
        assert_eq!(restored.world_tick(), Tick(completed_steps));
        assert!(matches!(
            port.submit(CommandEnvelope::new(CommandId::new(1), HostCommand::Resume)),
            Err(HostAccessError::CommandIdCollision { .. })
        ));
    }

    struct RecoveryJournalState {
        cut: HostJournalCutV1,
        batches: Vec<Arc<JournalBatch>>,
        expected: Option<VecDeque<Arc<JournalBatch>>>,
        receipts: VecDeque<(JournalReceipt, HostJournalCutV1)>,
        failed: bool,
    }

    struct RecoveryJournal {
        state: Rc<RefCell<RecoveryJournalState>>,
        authority: PersistenceCommitAuthority,
    }

    fn recovery_batches_match(actual: &JournalBatch, expected: &JournalBatch) -> bool {
        let persistence_matches = match (actual.persistence(), expected.persistence()) {
            (None, None) => true,
            (Some(actual), Some(expected)) => {
                let payload = |batch: &PersistenceBatch| {
                    serde_json::to_vec(&(
                        &batch.summary,
                        batch.epoch,
                        batch.closed,
                        &batch.agents,
                        &batch.births,
                        &batch.deaths,
                        &batch.replay_events,
                        &batch.narrative_events,
                        &batch.genomes,
                    ))
                    .unwrap()
                };
                actual.metrics == expected.metrics
                    && actual.events == expected.events
                    && payload(actual) == payload(expected)
            }
            _ => false,
        };
        actual.id() == expected.id()
            && actual.scientific_event_sequence() == expected.scientific_event_sequence()
            && actual.command_lifecycle() == expected.command_lifecycle()
            && actual.scheduled_patch() == expected.scheduled_patch()
            && actual.applied() == expected.applied()
            && actual.scientific() == expected.scientific()
            && persistence_matches
    }

    impl JournalPort for RecoveryJournal {
        fn continuation_cut(&self) -> Option<HostJournalCutV1> {
            let state = self.state.borrow();
            (!state.failed && state.receipts.is_empty()).then_some(state.cut)
        }

        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            let mut state = self.state.borrow_mut();
            state.batches.push(Arc::clone(batch));
            let matches = state.expected.as_mut().is_none_or(|expected| {
                expected
                    .pop_front()
                    .is_some_and(|original| recovery_batches_match(batch, &original))
            });
            let mut cut = state.cut;
            let receipt = if matches {
                cut.last_journal_sequence = batch.id().sequence();
                if let Some(sequence) = batch.scientific_event_sequence() {
                    cut.last_scientific_event_sequence = sequence.get();
                }
                JournalReceiptState::Durable
            } else {
                state.failed = true;
                JournalReceiptState::Failed(JournalFailure {
                    code: "recovery_payload_mismatch".to_owned(),
                    message: "replayed batch differs from retained owner output".to_owned(),
                })
            };
            state
                .receipts
                .push_back((JournalReceipt::new(batch.id(), receipt), cut));
            JournalAdmission::Accepted {
                batch_id: batch.id(),
            }
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            let mut state = self.state.borrow_mut();
            let mut receipts = Vec::new();
            for _ in 0..limit {
                let Some((receipt, cut)) = state.receipts.pop_front() else {
                    break;
                };
                if receipt.state() == &JournalReceiptState::Durable {
                    state.cut = cut;
                }
                receipts.push(receipt);
            }
            receipts
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::ProcessLocal
        }

        fn persistence_commit_authority(&self) -> Option<PersistenceCommitAuthority> {
            Some(self.authority.clone())
        }
    }

    fn recovery_adapters(
        world: &WorldState,
        cut: HostJournalCutV1,
        expected: Option<Vec<Arc<JournalBatch>>>,
    ) -> (
        PersistenceAdmissionSession,
        Box<dyn JournalPort>,
        Rc<RefCell<RecoveryJournalState>>,
        Arc<Mutex<usize>>,
    ) {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let calls = Arc::new(Mutex::new(0));
        let persistence = world
            .bind_persistence(Box::new(ReceiptPersistenceSink {
                authority: Some(authority.clone()),
                calls: Arc::clone(&calls),
            }))
            .unwrap();
        let state = Rc::new(RefCell::new(RecoveryJournalState {
            cut,
            batches: Vec::new(),
            expected: expected.map(VecDeque::from),
            receipts: VecDeque::new(),
            failed: false,
        }));
        let journal = Box::new(RecoveryJournal {
            state: Rc::clone(&state),
            authority,
        });
        (persistence, journal, state, calls)
    }

    fn recovery_source(
        schedule: Vec<ScheduledConfigPatch>,
        persistence_interval: u32,
    ) -> (HostCore, HostCheckpointV1, Rc<RefCell<RecoveryJournalState>>) {
        let world = continuation_world_with_interval(persistence_interval);
        let cut = HostJournalCutV1 {
            session_id: HostSessionId::new(0xc0a5),
            last_journal_sequence: 0,
            last_scientific_event_sequence: 0,
            commitment_requirement: ShutdownCommitRequirement::Durable,
        };
        let (persistence, journal, state, _) = recovery_adapters(&world, cut, None);
        let mut owner = HostCore::with_journal_and_persistence(
            cut.session_id,
            world,
            options(true),
            journal,
            persistence,
        )
        .unwrap();
        owner.install_schedule(schedule, resolve_test_schedule).unwrap();
        let flush = owner.request_persistence_flush().unwrap();
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(flush.command_id(), HostCommand::FlushPersistence),
            0,
        );
        let source = owner.capture_host_checkpoint_v1().unwrap();
        assert_eq!(state.borrow().cut, source.journal_cut());
        (owner, source, state)
    }

    fn recovery_records(batches: &[Arc<JournalBatch>]) -> Vec<HostCheckpointTailRecordV1> {
        batches
            .iter()
            .map(|batch| match (batch.command_lifecycle(), batch.scheduled_patch()) {
                (Some(command), None) => HostCheckpointTailRecordV1::Command(command.clone()),
                (None, Some(scheduled)) => {
                    HostCheckpointTailRecordV1::ScheduledPatch(scheduled.clone())
                }
                _ => panic!("fixture must retain one command or scheduled action per batch"),
            })
            .collect()
    }

    #[test]
    fn paused_host_tail_recovery_replays_real_commands_and_exact_persistence_once() {
        for (persistence_interval, schedule) in [
            (1, Vec::new()),
            (1, vec![scheduled(1, 2, serde_json::json!({"food_max": 0.9}))]),
            (5, Vec::new()),
            (5, vec![scheduled(1, 2, serde_json::json!({"food_max": 0.9}))]),
            (
                1,
                vec![
                    scheduled(1, 0, serde_json::json!({"food_max": 0.7})),
                    scheduled(2, 0, serde_json::json!({"food_max": 0.8})),
                    scheduled(3, 1, serde_json::json!({"food_max": 0.85})),
                    scheduled(4, 2, serde_json::json!({"food_max": 0.9})),
                ],
            ),
            (
                5,
                vec![
                    scheduled(1, 0, serde_json::json!({"food_max": 0.7})),
                    scheduled(2, 0, serde_json::json!({"food_max": 0.8})),
                    scheduled(3, 1, serde_json::json!({"food_max": 0.85})),
                    scheduled(4, 2, serde_json::json!({"food_max": 0.9})),
                ],
            ),
        ] {
            let (mut original, source, recorded) = recovery_source(schedule, persistence_interval);
            let mut config = original.world.config().clone();
            config.food_max = 0.63;
            let commands = [
                HostCommand::Step,
                HostCommand::UpdateConfig(Box::new(config)),
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.4,
                },
                HostCommand::SetSpeed(2.0),
                HostCommand::Step,
                HostCommand::Pause,
            ];
            for (index, command) in commands.into_iter().enumerate() {
                settle_continuation_command(
                    &mut original,
                    CommandEnvelope::new(CommandId::new(100 + index as u128), command),
                    100 + index as u64,
                );
            }
            if persistence_interval > 1 {
                assert!(matches!(
                    original.capture_host_checkpoint_v1(),
                    Err(HostCheckpointError::World(
                        scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                            | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
                    ))
                ));
                assert_eq!(original.persistence.last_admitted_tick(), Some(Tick::zero()));
                assert!(
                    recorded.borrow().batches[1..]
                        .iter()
                        .all(|batch| batch.persistence().is_none()),
                    "science before the cadence must retain its exact unflushed rows"
                );
            }
            let flush = original.request_persistence_flush().unwrap();
            settle_continuation_command(
                &mut original,
                CommandEnvelope::new(flush.command_id(), HostCommand::FlushPersistence),
                200,
            );
            let expected = original.capture_host_checkpoint_v1().unwrap();
            let suffix = recorded.borrow().batches[1..].to_vec();
            let records = recovery_records(&suffix);
            assert!(suffix.iter().any(|batch| batch.persistence().is_some()));
            if persistence_interval > 1 {
                let tail = suffix
                    .last()
                    .unwrap()
                    .persistence()
                    .expect("the internal flush owns the real partial cadence tail");
                assert_eq!(tail.summary.tick, Tick(2));
                assert!(!tail.replay_events.is_empty());
                assert!(tail.births.iter().any(|birth| {
                    birth.origin == scriptbots_core::BirthOrigin::Injected
                }));
                assert_eq!(expected.persistence_last_admitted_tick(), Some(Tick(2)));
            }
            let world = source
                .restore_world(scriptbots_core::BrainRegistry::new())
                .unwrap();
            let (persistence, journal, verifier, calls) =
                recovery_adapters(&world, source.journal_cut(), Some(suffix));
            let recovered = HostCore::recover_paused_checkpoint_tail_v1(
                &source,
                world,
                persistence,
                journal,
                &records,
                expected.journal_cut(),
                Some(resolve_test_schedule),
            )
            .unwrap();
            assert!(verifier.borrow().expected.as_ref().unwrap().is_empty());
            assert!(!verifier.borrow().failed);
            assert_eq!(
                *calls.lock().unwrap(),
                0,
                "recovery must not write persistence again"
            );
            assert_eq!(
                recovered.world_checkpoint().encode().unwrap(),
                expected.world_checkpoint().encode().unwrap()
            );
            assert_eq!(recovered.journal_cut(), expected.journal_cut());
            assert_eq!(recovered.state.revisions, expected.state.revisions);
            assert_eq!(recovered.state.playback, expected.state.playback);
            assert_eq!(recovered.state.next_admission, expected.state.next_admission);
            assert_eq!(
                recovered.state.next_lifecycle_command_sequence,
                expected.state.next_lifecycle_command_sequence
            );
            assert_eq!(
                recovered.state.persistence_last_admitted_tick,
                expected.state.persistence_last_admitted_tick
            );
            assert_eq!(recovered.remaining_schedule(), expected.remaining_schedule());
            assert_eq!(
                recovered.completed_schedule_sequence(),
                expected.completed_schedule_sequence()
            );
            assert_eq!(recovered.scheduled_patch_history(), expected.scheduled_patch_history());

            let world = recovered
                .restore_world(scriptbots_core::BrainRegistry::new())
                .unwrap();
            let (persistence, journal, continued, continued_calls) =
                recovery_adapters(&world, recovered.journal_cut(), None);
            let mut restored = HostCore::restore_host_checkpoint_v1(
                &recovered,
                world,
                persistence,
                journal,
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(900),
            )
            .unwrap();
            let previous = records
                .iter()
                .find_map(|record| match record {
                    HostCheckpointTailRecordV1::Command(command) => Some(command.envelope().clone()),
                    HostCheckpointTailRecordV1::ScheduledPatch(_) => None,
                })
                .unwrap();
            let retry = restored.local_port().submit(previous).unwrap();
            assert_eq!(retry.journal(), &JournalState::Durable);
            assert!(matches!(retry.application(), ApplicationState::Applied(_)));
            assert!(
                continued.borrow().batches.is_empty(),
                "retry must not create another batch"
            );
            let next = CommandEnvelope::new(CommandId::new(200), HostCommand::Step);
            settle_continuation_command(&mut original, next.clone(), 900);
            settle_continuation_command(&mut restored, next, 900);
            assert_eq!(
                restored.scientific_digest_v1().unwrap(),
                original.scientific_digest_v1().unwrap()
            );
            assert!(recovery_batches_match(
                continued.borrow().batches.last().unwrap(),
                recorded.borrow().batches.last().unwrap()
            ));

            // A second real flush after resumption must allocate the original next
            // lifecycle identity and, for interval five, drain a new partial tail once.
            let original_flush = original.request_persistence_flush().unwrap();
            let restored_flush = restored.request_persistence_flush().unwrap();
            assert_eq!(original_flush.command_id(), restored_flush.command_id());
            let flush = CommandEnvelope::new(
                original_flush.command_id(),
                HostCommand::FlushPersistence,
            );
            settle_continuation_command(&mut original, flush.clone(), 900);
            settle_continuation_command(&mut restored, flush, 900);
            assert!(recovery_batches_match(
                continued.borrow().batches.last().unwrap(),
                recorded.borrow().batches.last().unwrap()
            ));
            if persistence_interval > 1 {
                assert_eq!(
                    continued
                        .borrow()
                        .batches
                        .last()
                        .unwrap()
                        .persistence()
                        .expect("continued internal flush must persist the new partial tail")
                        .summary
                        .tick,
                    Tick(3)
                );
            }
            let resumed = restored.capture_host_checkpoint_v1().unwrap();
            let uninterrupted = original.capture_host_checkpoint_v1().unwrap();
            assert_eq!(resumed.journal_cut(), uninterrupted.journal_cut());
            assert_eq!(
                resumed.state.next_lifecycle_command_sequence,
                uninterrupted.state.next_lifecycle_command_sequence
            );
            assert_eq!(
                resumed.world_checkpoint().encode().unwrap(),
                uninterrupted.world_checkpoint().encode().unwrap()
            );
            assert_eq!(*continued_calls.lock().unwrap(), 0);
        }
    }

    #[test]
    fn paused_host_tail_recovery_refuses_incomplete_nonserial_and_running_suffixes() {
        let (mut original, source, recorded) = recovery_source(Vec::new(), 1);
        for id in [100, 101] {
            settle_continuation_command(
                &mut original,
                CommandEnvelope::new(CommandId::new(id), HostCommand::Step),
                1,
            );
        }
        let expected = original.capture_host_checkpoint_v1().unwrap();
        let suffix = recorded.borrow().batches[1..].to_vec();
        let lifecycles = suffix.iter().map(|batch| batch.command_lifecycle().unwrap().clone()).collect::<Vec<_>>();
        let attempt = |commands: &[CommandLifecycleEvidence], retained: Vec<Arc<JournalBatch>>| {
            let world = source.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
            let (persistence, journal, verifier, calls) = recovery_adapters(&world, source.journal_cut(), Some(retained));
            let records = commands.iter().cloned().map(HostCheckpointTailRecordV1::Command).collect::<Vec<_>>();
            let result = HostCore::recover_paused_checkpoint_tail_v1(
                &source, world, persistence, journal, &records, expected.journal_cut(), Some(resolve_test_schedule),
            );
            assert!(result.is_err());
            assert_eq!(*calls.lock().unwrap(), 0);
            verifier
        };
        assert!(attempt(&lifecycles[..1], suffix.clone()).borrow().batches.is_empty());
        let mut concurrent = lifecycles.clone();
        let last = concurrent[1].terminal().unwrap().clone();
        concurrent[1] = CommandLifecycleEvidence::try_new(
            concurrent[1].envelope().clone(), concurrent[1].admission_sequence(),
            vec![CommandLifecycleTransition::new(0, source.state.visible_boundary, ApplicationState::Admitted), last],
        ).unwrap();
        assert!(attempt(&concurrent, suffix.clone()).borrow().batches.is_empty());
        for unsupported in [
            HostCommand::Resume,
            HostCommand::Shutdown,
            HostCommand::Emigrate { agent_uid: AgentUid(1) },
            HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                paused: Some(false), ..scriptbots_core::SimulationCommand::default()
            }),
        ] {
            let mut changed = lifecycles.clone();
            changed[0] = CommandLifecycleEvidence::try_new(
                CommandEnvelope::new(changed[0].envelope().command_id, unsupported),
                changed[0].admission_sequence(), changed[0].transitions().to_vec(),
            ).unwrap();
            assert!(attempt(&changed, suffix.clone()).borrow().batches.is_empty());
        }
        // A valid lifecycle and identical scientific boundary cannot authorize altered
        // persistence rows. Change only the retained batch's metric payload.
        let mut altered = suffix.clone();
        let mut batch = suffix[0].as_ref().clone();
        let mut persistence = batch.persistence().unwrap().as_ref().clone();
        persistence.metrics.push(scriptbots_core::MetricSample::new(
            "test.corrupt_recovery_payload",
            123.0,
        ));
        batch.persistence = Some(Arc::new(persistence));
        altered[0] = Arc::new(batch);
        let rejected = attempt(&lifecycles, altered);
        assert!(rejected.borrow().failed);
        assert_eq!(rejected.borrow().batches.len(), 1);
    }

    #[test]
    fn paused_host_tail_recovery_refuses_changed_or_orphaned_scheduled_actions() {
        let (mut original, source, recorded) = recovery_source(
            vec![
                scheduled(1, 0, serde_json::json!({"food_max": 0.7})),
                scheduled(2, 0, serde_json::json!({"food_max": 0.8})),
                scheduled(3, 2, serde_json::json!({"food_max": 0.9})),
            ],
            1,
        );
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(100), HostCommand::Step),
            1,
        );
        let expected = original.capture_host_checkpoint_v1().unwrap();
        let suffix = recorded.borrow().batches[1..].to_vec();
        let records = recovery_records(&suffix);
        assert_eq!(records.len(), 3);
        let attempt = |records: &[HostCheckpointTailRecordV1], cut: HostJournalCutV1| {
            let world = source.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
            let (persistence, journal, verifier, calls) =
                recovery_adapters(&world, source.journal_cut(), Some(suffix.clone()));
            let result = HostCore::recover_paused_checkpoint_tail_v1(
                &source, world, persistence, journal, records, cut, Some(resolve_test_schedule),
            );
            assert!(result.is_err());
            assert_eq!(*calls.lock().unwrap(), 0);
            verifier
        };

        let mut reordered = records.clone();
        reordered.swap(0, 1);
        assert!(attempt(&reordered, expected.journal_cut()).borrow().batches.is_empty());

        let mut changed = records.clone();
        let HostCheckpointTailRecordV1::ScheduledPatch(patch) = &mut changed[0] else {
            unreachable!();
        };
        patch.scheduled = scheduled(1, 0, serde_json::json!({"food_max": 0.71}));
        assert!(attempt(&changed, expected.journal_cut()).borrow().batches.is_empty());

        let mut changed_boundary = records.clone();
        let HostCheckpointTailRecordV1::ScheduledPatch(patch) = &mut changed_boundary[0] else {
            unreachable!();
        };
        patch.boundary.revisions.scientific = ScientificRevision::new(1);
        assert!(attempt(&changed_boundary, expected.journal_cut()).borrow().batches.is_empty());

        // The owner's Step was already admitted while the schedule crossed its barriers.
        // Moving admission after the patches must not silently reconstruct another history.
        let mut late_admission = records.clone();
        let HostCheckpointTailRecordV1::ScheduledPatch(last_patch) = &records[1] else {
            unreachable!();
        };
        let HostCheckpointTailRecordV1::Command(command) = &mut late_admission[2] else {
            unreachable!();
        };
        *command = CommandLifecycleEvidence::try_new(
            command.envelope().clone(),
            command.admission_sequence(),
            vec![
                CommandLifecycleTransition::new(0, last_patch.boundary, ApplicationState::Admitted),
                command.terminal().unwrap().clone(),
            ],
        ).unwrap();
        assert!(attempt(&late_admission, expected.journal_cut()).borrow().batches.is_empty());

        let mut orphan_cut = source.journal_cut();
        orphan_cut.last_journal_sequence += 2;
        assert!(attempt(&records[..2], orphan_cut).borrow().batches.is_empty());

        let mut changed_outcome = records.clone();
        let HostCheckpointTailRecordV1::ScheduledPatch(patch) = &mut changed_outcome[0] else {
            unreachable!();
        };
        patch.outcome = ScheduledPatchOutcome::Applied {
            changed_paths: vec!["food_growth_rate".to_owned()],
        };
        assert!(!attempt(&changed_outcome, expected.journal_cut()).borrow().batches.is_empty());
    }

    #[test]
    fn paused_host_tail_recovery_bounds_polling_per_scheduled_record() {
        let (mut original, source, recorded) = recovery_source(
            (1..=70)
                .map(|sequence| scheduled(sequence, 0, serde_json::json!({"food_max": 0.7})))
                .collect(),
            1,
        );
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(100), HostCommand::Step),
            1,
        );
        let expected = original.capture_host_checkpoint_v1().unwrap();
        let suffix = recorded.borrow().batches[1..].to_vec();
        let records = recovery_records(&suffix);
        let world = source.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
        let (persistence, journal, verifier, calls) =
            recovery_adapters(&world, source.journal_cut(), Some(suffix));
        let recovered = HostCore::recover_paused_checkpoint_tail_v1(
            &source, world, persistence, journal, &records, expected.journal_cut(),
            Some(resolve_test_schedule),
        ).unwrap();
        assert_eq!(recovered.completed_schedule_sequence(), Some(70));
        assert_eq!(recovered.world_checkpoint().encode().unwrap(), expected.world_checkpoint().encode().unwrap());
        assert!(verifier.borrow().expected.as_ref().unwrap().is_empty());
        assert_eq!(*calls.lock().unwrap(), 0);
    }

    #[test]
    fn paused_host_tail_recovery_replays_rejections_and_preserves_admission_authority() {
        for persistence_interval in [1, 5] {
            let (mut original, source, recorded) = recovery_source(
                vec![
                    scheduled(1, 0, serde_json::json!({"food_max": 0.7})),
                    scheduled(2, 1, serde_json::json!({"food_max": 0.8})),
                ],
                persistence_interval,
            );
            let invalid_step = CommandEnvelope::new(
                CommandId::new(100),
                HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                    paused: Some(true),
                    speed_multiplier: Some(-1.0),
                    step_once: true,
                }),
            );
            settle_continuation_command(&mut original, invalid_step.clone(), 1);
            let validation = original.local_port().command_status(invalid_step.command_id)
                .unwrap().unwrap();
            assert!(matches!(validation.application(), ApplicationState::Rejected(
                RejectionReason::Validation { .. }
            )));
            assert_eq!(validation.admission_sequence(), None);
            assert_eq!(validation.journal(), &JournalState::Durable);
            assert_eq!(original.shared.borrow().next_admission, source.state.next_admission);
            assert_eq!(original.shared.borrow().next_audit_order, source.state.next_audit_order + 1);
            assert_eq!(original.schedule.as_ref().unwrap().completed_sequence, 0);
            assert_eq!(original.world_tick(), source.tick());

            let initial = source.state.visible_boundary.revisions;
            let rejected = [
                CommandEnvelope::new(CommandId::new(101), HostCommand::SetSpeed(2.0))
                    .expecting_control_revision(initial.control.checked_next().unwrap()),
                CommandEnvelope::new(CommandId::new(102), HostCommand::SetSpeed(2.0))
                    .expecting_scientific_revision(initial.scientific.checked_next().unwrap()),
                CommandEnvelope::new(CommandId::new(103), HostCommand::SetSpeed(2.0))
                    .expecting_config_revision(initial.config.checked_next().unwrap()),
                // Admission matches, then the due patch changes control before Step.
                CommandEnvelope::new(CommandId::new(104), HostCommand::Step)
                    .expecting_control_revision(initial.control),
            ];
            let mut next_admission = source.state.next_admission;
            for envelope in &rejected {
                settle_continuation_command(&mut original, envelope.clone(), 2);
                let status = original.local_port().command_status(envelope.command_id)
                    .unwrap().unwrap();
                assert_eq!(status.admission_sequence(), Some(next_admission));
                assert!(matches!(status.application(), ApplicationState::Rejected(_)));
                assert_eq!(status.journal(), &JournalState::Durable);
                next_admission = next_admission.checked_next().unwrap();
                assert_eq!(original.shared.borrow().next_admission, next_admission);
                assert_eq!(original.shared.borrow().last_applied, source.state.last_applied);
            }
            assert_eq!(original.world_tick(), source.tick());
            assert_eq!(original.schedule.as_ref().unwrap().completed_sequence, 1);
            assert_eq!(original.shared.borrow().next_audit_order, source.state.next_audit_order + 1);

            settle_continuation_command(
                &mut original,
                CommandEnvelope::new(CommandId::new(105), HostCommand::Step),
                3,
            );
            let flush = original.request_persistence_flush().unwrap();
            settle_continuation_command(
                &mut original,
                CommandEnvelope::new(flush.command_id(), HostCommand::FlushPersistence),
                3,
            );
            let expected = original.capture_host_checkpoint_v1().unwrap();
            let suffix = recorded.borrow().batches[1..].to_vec();
            let records = recovery_records(&suffix);
            assert_eq!(suffix.iter().filter(|batch| batch.scheduled_patch().is_some()).count(), 1);
            let world = source.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
            let (persistence, journal, verifier, calls) =
                recovery_adapters(&world, source.journal_cut(), Some(suffix));
            let recovered = HostCore::recover_paused_checkpoint_tail_v1(
                &source, world, persistence, journal, &records, expected.journal_cut(),
                Some(resolve_test_schedule),
            ).unwrap();
            assert!(verifier.borrow().expected.as_ref().unwrap().is_empty());
            assert!(!verifier.borrow().failed);
            assert_eq!(*calls.lock().unwrap(), 0);
            assert_eq!(recovered.world_checkpoint().encode().unwrap(), expected.world_checkpoint().encode().unwrap());
            assert_eq!(recovered.journal_cut(), expected.journal_cut());
            assert_eq!(recovered.state.next_admission, expected.state.next_admission);
            assert_eq!(recovered.state.next_audit_order, expected.state.next_audit_order);
            assert_eq!(recovered.state.last_applied, expected.state.last_applied);
            assert_eq!(recovered.state.revisions, expected.state.revisions);
            assert_eq!(recovered.state.next_lifecycle_command_sequence, expected.state.next_lifecycle_command_sequence);
            assert_eq!(recovered.scheduled_patch_history(), expected.scheduled_patch_history());
            assert_eq!(recovered.remaining_schedule(), expected.remaining_schedule());

            let world = recovered.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
            let (persistence, journal, continued, continued_calls) =
                recovery_adapters(&world, recovered.journal_cut(), None);
            let mut restored = HostCore::restore_host_checkpoint_v1(
                &recovered, world, persistence, journal, Some(resolve_test_schedule),
                ManualInstant::from_nanos(4),
            ).unwrap();
            for envelope in std::iter::once(&invalid_step).chain(rejected.iter()) {
                let expected_status = original.local_port().command_status(envelope.command_id)
                    .unwrap().unwrap();
                assert_eq!(restored.local_port().submit(envelope.clone()).unwrap(), expected_status);
            }
            assert!(continued.borrow().batches.is_empty());
            assert_eq!(restored.shared.borrow().next_admission, recovered.state.next_admission);
            assert_eq!(restored.shared.borrow().next_audit_order, recovered.state.next_audit_order);
            assert!(matches!(
                restored.local_port().submit(CommandEnvelope::new(invalid_step.command_id, HostCommand::Pause)),
                Err(HostAccessError::CommandIdCollision { .. })
            ));

            let next = CommandEnvelope::new(CommandId::new(106), HostCommand::Step);
            settle_continuation_command(&mut original, next.clone(), 4);
            settle_continuation_command(&mut restored, next, 4);
            assert_eq!(restored.scientific_digest_v1().unwrap(), original.scientific_digest_v1().unwrap());
            let original_flush = original.request_persistence_flush().unwrap();
            let restored_flush = restored.request_persistence_flush().unwrap();
            assert_eq!(original_flush.command_id(), restored_flush.command_id());
            let flush = CommandEnvelope::new(original_flush.command_id(), HostCommand::FlushPersistence);
            settle_continuation_command(&mut original, flush.clone(), 4);
            settle_continuation_command(&mut restored, flush, 4);
            assert!(recovery_batches_match(
                continued.borrow().batches.last().unwrap(),
                recorded.borrow().batches.last().unwrap()
            ));
            assert_eq!(restored.capture_host_checkpoint_v1().unwrap().state.next_admission,
                original.capture_host_checkpoint_v1().unwrap().state.next_admission);
            assert_eq!(*continued_calls.lock().unwrap(), 0);
        }
    }

    #[test]
    fn paused_host_tail_recovery_refuses_changed_and_pressure_dependent_rejections() {
        let (mut original, source, recorded) = recovery_source(Vec::new(), 1);
        let invalid = CommandEnvelope::new(CommandId::new(100), HostCommand::SetSpeed(-1.0));
        let guarded = CommandEnvelope::new(CommandId::new(101), HostCommand::SetSpeed(2.0))
            .expecting_control_revision(source.state.revisions.control.checked_next().unwrap());
        settle_continuation_command(&mut original, invalid, 1);
        settle_continuation_command(&mut original, guarded, 1);
        let expected = original.capture_host_checkpoint_v1().unwrap();
        let suffix = recorded.borrow().batches[1..].to_vec();
        let records = recovery_records(&suffix);
        let attempt = |records: &[HostCheckpointTailRecordV1]| {
            let world = source.restore_world(scriptbots_core::BrainRegistry::new()).unwrap();
            let (persistence, journal, verifier, calls) =
                recovery_adapters(&world, source.journal_cut(), Some(suffix.clone()));
            assert!(HostCore::recover_paused_checkpoint_tail_v1(
                &source, world, persistence, journal, records, expected.journal_cut(),
                Some(resolve_test_schedule),
            ).is_err());
            assert_eq!(*calls.lock().unwrap(), 0);
            verifier
        };
        for reason in [
            RejectionReason::Validation { message: "changed retained validation".to_owned() },
            RejectionReason::Overloaded { capacity: source.state.options.command_capacity },
            RejectionReason::HostStopping,
        ] {
            let mut changed = records.clone();
            let HostCheckpointTailRecordV1::Command(command) = &mut changed[0] else {
                unreachable!();
            };
            *command = CommandLifecycleEvidence::try_new(
                command.envelope().clone(), None,
                vec![CommandLifecycleTransition::new(
                    0, source.state.visible_boundary, ApplicationState::Rejected(reason),
                )],
            ).unwrap();
            assert!(attempt(&changed).borrow().batches.is_empty());
        }

        let mut changed = records.clone();
        let HostCheckpointTailRecordV1::Command(command) = &mut changed[1] else {
            unreachable!();
        };
        let boundary = command.terminal().unwrap().boundary();
        *command = CommandLifecycleEvidence::try_new(
            command.envelope().clone(), command.admission_sequence(),
            vec![
                command.transitions()[0].clone(),
                CommandLifecycleTransition::new(1, boundary, ApplicationState::Rejected(
                    RejectionReason::ControlRevisionConflict {
                        expected: command.envelope().expected_control_revision.unwrap(),
                        actual: boundary.revisions.control.checked_next().unwrap(),
                    },
                )),
            ],
        ).unwrap();
        assert!(!attempt(&changed).borrow().batches.is_empty());

        let mut failed = records.clone();
        let HostCheckpointTailRecordV1::Command(command) = &mut failed[1] else {
            unreachable!();
        };
        *command = CommandLifecycleEvidence::try_new(
            command.envelope().clone(), command.admission_sequence(),
            vec![
                command.transitions()[0].clone(),
                CommandLifecycleTransition::new(1, boundary, ApplicationState::Failed(
                    ApplicationFailure {
                        code: "unsupported_failure".to_owned(),
                        message: "failed application does not prove an unchanged owner".to_owned(),
                    },
                )),
            ],
        ).unwrap();
        assert!(attempt(&failed).borrow().batches.is_empty());
    }

    #[test]
    fn volatile_host_checkpoint_restores_actual_history_and_next_science_tick() {
        for completed in [0_u64, 2, 5] {
            let mut config = options(true);
            config.scientific_event_capacity = 1;
            config.volatile_event_history_capacity = 3;
            config.trace_history_capacity = 2;
            let make_owner = || {
                HostCore::new(HostSessionId::new(0xc021), continuation_world(), config)
                    .expect("real volatile owner")
            };
            let mut original = make_owner();
            let mut oracle = make_owner();
            let flush = CommandEnvelope::new(CommandId::new(90), HostCommand::FlushPersistence);
            settle_continuation_command(&mut original, flush.clone(), 0);
            settle_continuation_command(&mut oracle, flush, 0);
            for sequence in 1..=completed {
                let envelope =
                    CommandEnvelope::new(CommandId::new(u128::from(sequence)), HostCommand::Step);
                settle_continuation_command(&mut original, envelope.clone(), sequence * 10);
                settle_continuation_command(&mut oracle, envelope, sequence * 10);
            }
            // Flushing an already sealed boundary must not create a deferred
            // replay anchor which only another science tick could resolve.
            let repeated = CommandEnvelope::new(CommandId::new(91), HostCommand::FlushPersistence);
            settle_continuation_command(&mut original, repeated.clone(), completed * 10 + 1);
            settle_continuation_command(&mut oracle, repeated, completed * 10 + 1);
            let paired = original.capture_volatile_host_checkpoint_v1().unwrap();
            assert_eq!(paired.host_checkpoint().tick(), Tick(completed));
            assert!(!paired.host_checkpoint().has_schedule());
            assert_eq!(paired.host_checkpoint().remaining_schedule(), None);
            assert_eq!(paired.host_checkpoint().completed_schedule_sequence(), None);
            assert_eq!(paired.host_checkpoint().scheduled_patch_history(), []);
            assert_eq!(
                paired.journal.scientific_entries.len(),
                usize::try_from(completed.min(3)).unwrap()
            );
            let encoded = paired.encode().unwrap();
            let decoded = VolatileHostCheckpointV1::decode(&encoded).unwrap();
            assert_eq!(decoded.encode().unwrap(), encoded);
            drop(original);
            let world = decoded
                .host_checkpoint()
                .restore_world(scriptbots_core::BrainRegistry::new())
                .unwrap();
            let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
            let mut restored = HostCore::restore_volatile_host_checkpoint_v1(
                &decoded,
                world,
                persistence,
                None,
                ManualInstant::from_nanos(100),
            )
            .unwrap();
            assert_continued_owner_outputs(&restored, &oracle);
            assert_idle_checkpoint_unchanged(&mut restored, 100);
            if completed > 0 {
                assert_continued_command_retry(&restored, completed);
            }
            let restored_history = restored
                .journal
                .capture_volatile_checkpoint_v1(restored.session_id)
                .unwrap();
            let oracle_history = oracle
                .journal
                .capture_volatile_checkpoint_v1(oracle.session_id)
                .unwrap();
            assert_eq!(
                serde_json::to_vec(&restored_history).unwrap(),
                serde_json::to_vec(&oracle_history).unwrap()
            );
            let envelope =
                CommandEnvelope::new(CommandId::new(u128::from(completed + 1)), HostCommand::Step);
            settle_continuation_command(&mut restored, envelope.clone(), 200);
            settle_continuation_command(&mut oracle, envelope, 200);
            assert_eq!(restored.world_tick(), Tick(completed + 1));
            assert_continued_owner_outputs(&restored, &oracle);
        }
    }

    #[test]
    fn volatile_host_checkpoint_preserves_a_fresh_owner_without_inventing_work() {
        for initialized_clock in [false, true] {
            let make_owner = || {
                HostCore::new(
                    HostSessionId::new(0xc023),
                    continuation_world(),
                    options(true),
                )
                .unwrap()
            };
            let mut original = make_owner();
            let mut oracle = make_owner();
            if initialized_clock {
                original.drive(ManualInstant::from_nanos(0)).unwrap();
                oracle.drive(ManualInstant::from_nanos(0)).unwrap();
            }
            let before = original.scientific_digest_v1().unwrap();
            let checkpoint = original.capture_volatile_host_checkpoint_v1().unwrap();
            assert_eq!(checkpoint.host_checkpoint().tick(), Tick::zero());
            assert_eq!(
                checkpoint
                    .host_checkpoint()
                    .journal_cut()
                    .last_journal_sequence,
                0
            );
            assert_eq!(
                checkpoint
                    .host_checkpoint()
                    .journal_cut()
                    .last_scientific_event_sequence,
                0
            );
            assert!(checkpoint.host.state.commands.is_empty());
            assert!(checkpoint.journal.scientific_entries.is_empty());
            assert_eq!(original.scientific_digest_v1().unwrap(), before);
            assert_eq!(original.next_journal_sequence, 1);
            let encoded = checkpoint.encode().unwrap();
            assert_eq!(
                original
                    .capture_volatile_host_checkpoint_v1()
                    .unwrap()
                    .encode()
                    .unwrap(),
                encoded
            );
            let decoded = VolatileHostCheckpointV1::decode(&encoded).unwrap();
            assert_eq!(decoded.encode().unwrap(), encoded);
            assert!(
                decoded
                    .journal
                    .restore()
                    .unwrap()
                    .highest_accepted
                    .is_none()
            );
            let world = decoded
                .host_checkpoint()
                .restore_world(scriptbots_core::BrainRegistry::new())
                .unwrap();
            let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
            let mut restored = HostCore::restore_volatile_host_checkpoint_v1(
                &decoded,
                world,
                persistence,
                None,
                ManualInstant::from_nanos(100),
            )
            .unwrap();
            assert_continued_owner_outputs(&restored, &oracle);
            if initialized_clock {
                assert_idle_checkpoint_unchanged(&mut restored, 100);
            }
            let envelope = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
            settle_continuation_command(&mut restored, envelope.clone(), 200);
            settle_continuation_command(&mut oracle, envelope, 200);
            assert_eq!(restored.world_tick(), Tick(1));
            assert_continued_owner_outputs(&restored, &oracle);
            assert_eq!(
                restored
                    .capture_volatile_host_checkpoint_v1()
                    .unwrap()
                    .journal
                    .cut,
                oracle
                    .capture_volatile_host_checkpoint_v1()
                    .unwrap()
                    .journal
                    .cut,
            );
        }
    }

    #[test]
    fn volatile_host_checkpoint_empty_prefix_keeps_session_and_history_guards() {
        let session_id = HostSessionId::new(0xc024);
        let other_session = HostSessionId::new(0xc025);
        let mut journal = VolatileJournal::for_session(session_id, 2);
        let empty = journal.capture_volatile_checkpoint_v1(session_id).unwrap();
        assert_eq!(empty.cut.last_journal_sequence, 0);
        assert!(
            journal
                .capture_volatile_checkpoint_v1(other_session)
                .is_err()
        );
        let batch = |session_id| {
            Arc::new(JournalBatch::new(
                JournalBatchId::new(session_id, 1),
                None,
                None,
                AppliedCommand {
                    tick: Tick::zero(),
                    revisions: HostRevisions::default(),
                },
                None,
                None,
            ))
        };
        assert!(matches!(
            journal.try_admit(&batch(other_session)),
            JournalAdmission::Closed { .. }
        ));
        assert_eq!(journal.continuation_cut(), Some(empty.cut));
        assert!(journal.try_admit(&batch(session_id)).is_accepted());
        assert!(journal.capture_volatile_checkpoint_v1(session_id).is_err());
        assert_eq!(journal.poll_receipts(1).len(), 1);
        assert_eq!(
            journal
                .capture_volatile_checkpoint_v1(session_id)
                .unwrap()
                .cut
                .last_journal_sequence,
            1
        );

        let mut corrupt_empty = empty;
        corrupt_empty.cut.last_scientific_event_sequence = 1;
        assert!(corrupt_empty.validate().is_err());
        assert!(
            VolatileJournal::for_session(session_id, 0)
                .capture_volatile_checkpoint_v1(session_id)
                .is_err()
        );

        let mut owner = HostCore::new(session_id, continuation_world(), options(true)).unwrap();
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            0,
        );
        let mut erased = owner.capture_volatile_host_checkpoint_v1().unwrap();
        erased.host.state.cut.last_journal_sequence = 0;
        erased.host.state.cut.last_scientific_event_sequence = 0;
        erased.journal.cut = erased.host.state.cut;
        erased.journal.scientific_entries.clear();
        assert!(matches!(
            erased.encode(),
            Err(HostCheckpointError::Contract {
                path: "journal.empty_prefix",
                ..
            })
        ));
    }

    #[test]
    fn volatile_host_checkpoint_refuses_corrupt_frames_and_invented_cuts() {
        assert!(matches!(
            VolatileJournal::default().capture_volatile_checkpoint_v1(HostSessionId::new(1)),
            Err(HostCheckpointError::Busy {
                reason: HostCheckpointBusy::Journal
            })
        ));
        let mut original = HostCore::new(
            HostSessionId::new(0xc022),
            continuation_world(),
            options(true),
        )
        .unwrap();
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            10,
        );
        let checkpoint = original.capture_volatile_host_checkpoint_v1().unwrap();
        let bytes = checkpoint.encode().unwrap();
        for length in [0, VOLATILE_HOST_CHECKPOINT_MAGIC.len(), bytes.len() - 1] {
            assert!(VolatileHostCheckpointV1::decode(&bytes[..length]).is_err());
        }
        let mut corrupt = bytes.clone();
        corrupt[VOLATILE_HOST_CHECKPOINT_MAGIC.len()] ^= 1;
        assert!(matches!(
            VolatileHostCheckpointV1::decode(&corrupt),
            Err(HostCheckpointError::Contract {
                path: "volatile_pair.hash",
                ..
            })
        ));
        // A valid checksum must not turn a malicious length into an allocation request.
        let begin = VOLATILE_HOST_CHECKPOINT_MAGIC.len();
        corrupt[begin..begin + size_of::<u64>()].copy_from_slice(&u64::MAX.to_le_bytes());
        let end = corrupt.len() - blake3::OUT_LEN;
        let digest = *blake3::hash(&corrupt[..end]).as_bytes();
        corrupt[end..].copy_from_slice(&digest);
        assert!(matches!(
            VolatileHostCheckpointV1::decode(&corrupt),
            Err(HostCheckpointError::Contract {
                path: "volatile_pair.size",
                ..
            })
        ));
        let mut changed = checkpoint.clone();
        changed.journal.cut.last_journal_sequence += 1;
        assert!(matches!(
            changed.encode(),
            Err(HostCheckpointError::Contract {
                path: "volatile_pair.cut",
                ..
            })
        ));
        let mut unsettled = checkpoint.clone();
        unsettled.journal.scientific_entries[0].committed = false;
        assert!(matches!(
            unsettled.encode(),
            Err(HostCheckpointError::Contract {
                path: "volatile_journal.history",
                ..
            })
        ));
        assert_eq!(checkpoint.encode().unwrap(), bytes);
        assert!(VolatileHostCheckpointV1::decode(&bytes).is_ok());
    }

    #[test]
    fn checkpoint_cut_observes_scientific_and_config_revision_domains() {
        let mut core = HostCore::new(HostSessionId::new(0xc071), world(0), options(true)).unwrap();
        let initial = core.capture_checkpoint_cut().unwrap();
        assert_eq!(initial.scheduled_input_count, 0);
        assert_eq!(initial.session_id, core.session_id);
        assert_eq!(
            initial.checkpoint.source_digest(),
            &core.scientific_digest_v1().unwrap()
        );
        let mut config = core.world().config().clone();
        config.food_max *= 2.0;
        assert!(config.validate().is_ok());
        settle_continuation_command(
            &mut core,
            CommandEnvelope::new(
                CommandId::new(1),
                HostCommand::UpdateConfig(Box::new(config)),
            ),
            1,
        );
        applied(&status(&mut core.local_port(), 1));
        let configured = core.capture_checkpoint_cut().unwrap();
        assert_eq!(configured.checkpoint.tick(), initial.checkpoint.tick());
        assert_eq!(configured.scientific_revision, initial.scientific_revision);
        assert!(configured.config_revision.get() > initial.config_revision.get());
        settle_continuation_command(
            &mut core,
            CommandEnvelope::new(
                CommandId::new(2),
                HostCommand::SpawnAgent {
                    herbivore_tendency: 1.0,
                },
            ),
            2,
        );
        applied(&status(&mut core.local_port(), 2));
        settle_continuation_command(
            &mut core,
            CommandEnvelope::new(CommandId::new(3), HostCommand::Step),
            3,
        );
        applied(&status(&mut core.local_port(), 3));
        let stepped = core.capture_checkpoint_cut().unwrap();
        assert_eq!(stepped.checkpoint.tick().0, initial.checkpoint.tick().0 + 1);
        assert_eq!(
            stepped.scientific_revision.get(),
            initial.scientific_revision.get() + 2
        );
        assert_eq!(stepped.config_revision, configured.config_revision);
        assert_eq!(
            stepped.checkpoint.source_digest(),
            &core.scientific_digest_v1().unwrap()
        );
        assert_eq!(stepped.checkpoint.agent_count(), core.world().agent_count());
        eprintln!(
            "atomic checkpoint cut: tick={} science={} config={} declared_schedule_inputs={}",
            stepped.checkpoint.tick().0,
            stepped.scientific_revision.get(),
            stepped.config_revision.get(),
            stepped.scheduled_input_count
        );
        let digest = core.scientific_digest_cut().unwrap();
        assert_eq!(digest.digest, *stepped.checkpoint.source_digest());
        assert_eq!(digest.session_id, stepped.session_id);
        assert_eq!(digest.scientific_revision, stepped.scientific_revision);
        assert_eq!(digest.config_revision, stepped.config_revision);
        assert_eq!(digest.scheduled_input_count, stepped.scheduled_input_count);
    }

    #[test]
    fn checkpoint_cuts_count_declared_pending_and_completed_schedule_inputs() {
        let mut scheduled_owner =
            HostCore::new(HostSessionId::new(0xc074), world(0), options(true)).unwrap();
        scheduled_owner
            .install_schedule(
                vec![scheduled(1, 0, serde_json::json!({"food_max": 0.61}))],
                resolve_test_schedule,
            )
            .unwrap();
        assert_eq!(
            scheduled_owner
                .capture_checkpoint_cut()
                .unwrap()
                .scheduled_input_count,
            1,
            "declared inputs must be counted before they run"
        );
        let pending = scheduled_owner.capture_host_checkpoint_v1().unwrap();
        assert_eq!(pending.completed_schedule_sequence(), Some(0));
        assert_eq!(
            pending.remaining_schedule().unwrap(),
            [scheduled(1, 0, serde_json::json!({"food_max": 0.61}))]
        );
        assert_eq!(pending.scheduled_patch_history(), []);
        settle_continuation_command(
            &mut scheduled_owner,
            CommandEnvelope::new(CommandId::new(5), HostCommand::Step),
            4,
        );
        applied(&status(&mut scheduled_owner.local_port(), 5));
        assert!(
            scheduled_owner
                .schedule
                .as_ref()
                .unwrap()
                .remaining
                .is_empty()
        );
        assert_eq!(
            scheduled_owner
                .scientific_digest_cut()
                .unwrap()
                .scheduled_input_count,
            1,
            "completed inputs do not become an empty schedule"
        );
        let completed = scheduled_owner.capture_host_checkpoint_v1().unwrap();
        assert_eq!(completed.completed_schedule_sequence(), Some(1));
        assert_eq!(completed.remaining_schedule().unwrap(), []);
        assert_eq!(completed.scheduled_patch_history().len(), 1);
        assert_eq!(
            completed.scheduled_patch_history()[0].evidence.scheduled,
            pending.remaining_schedule().unwrap()[0]
        );
        let mut empty = HostCore::new(HostSessionId::new(0xc073), world(0), options(true)).unwrap();
        empty
            .install_schedule(Vec::new(), resolve_test_schedule)
            .unwrap();
        assert!(
            empty.schedule.is_some(),
            "the real application installs an empty queue"
        );
        assert_eq!(
            empty.scientific_digest_cut().unwrap().scheduled_input_count,
            0
        );
        assert_eq!(
            empty
                .capture_checkpoint_cut()
                .unwrap()
                .scheduled_input_count,
            0
        );
        let empty_cut = empty.capture_host_checkpoint_v1().unwrap();
        assert!(empty_cut.has_schedule());
        assert_eq!(empty_cut.remaining_schedule().unwrap(), []);
        assert_eq!(empty_cut.completed_schedule_sequence(), Some(0));
        assert_eq!(empty_cut.scheduled_patch_history(), []);
    }

    #[test]
    fn checkpoint_cut_retains_raw_persistence_cadence_outside_normalized_science() {
        for interval in [0, 3] {
            let owner =
                HostCore::new(HostSessionId::new(0xc075), world(interval), options(true)).unwrap();
            let captured = owner.capture_checkpoint_cut().unwrap();
            assert_eq!(captured.persistence_interval, interval);
            assert_eq!(captured.checkpoint.config().persistence_interval, 0);
            assert_eq!(
                captured.checkpoint.source_digest(),
                &owner.scientific_digest_v1().unwrap()
            );
        }
    }

    #[test]
    fn scientific_digest_cut_bounds_agent_history_and_preserves_older_cuts() {
        let mut configured = options(true);
        configured.archived_command_capacity = 2;
        let mut owner = HostCore::new(HostSessionId::new(0xa6e7), world(0), configured).unwrap();
        assert_eq!(
            owner.scientific_digest_cut().unwrap().scientific_commands,
            [] as [AppliedScientificCommand; 0]
        );
        for (id, tendency) in [(1_u128, 0.25), (2, 0.5), (3, 0.75)] {
            settle_continuation_command(
                &mut owner,
                CommandEnvelope::new(
                    CommandId::new(id),
                    HostCommand::SpawnAgent {
                        herbivore_tendency: tendency,
                    },
                ),
                u64::try_from(id).unwrap(),
            );
        }
        let captured = owner.scientific_digest_cut().unwrap();
        assert_eq!(
            captured.scientific_commands.len(),
            configured.archived_command_capacity
        );
        assert_eq!(
            captured.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            2
        );
        assert_eq!(
            captured.scientific_commands[1]
                .boundary()
                .revisions
                .scientific,
            captured.scientific_revision
        );
        assert!(matches!(
            captured.scientific_commands[0].command(),
            ControlCommand::SpawnAgent { herbivore_tendency }
                if herbivore_tendency.to_bits() == 0.5_f32.to_bits()
        ));
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(
                CommandId::new(4),
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.5,
                },
            ),
            4,
        );
        let cut = owner.scientific_digest_cut().unwrap();
        assert_eq!(
            cut.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            3
        );
        assert_eq!(owner.world().agents().len(), 4);
        assert_eq!(
            captured.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            2,
            "an older cut is immutable after retention evicts its input"
        );
    }

    #[test]
    fn scientific_digest_cut_excludes_failed_agent_commands_and_records_applied_noops() {
        let mut owner = HostCore::new(HostSessionId::new(0xa6e8), world(0), options(true)).unwrap();
        let mut port = owner.local_port();
        let rejected = port
            .submit(CommandEnvelope::new(
                CommandId::new(4),
                HostCommand::SpawnAgent {
                    herbivore_tendency: f32::NAN,
                },
            ))
            .unwrap();
        assert!(matches!(
            rejected.application(),
            ApplicationState::Rejected(RejectionReason::Validation { .. })
        ));
        assert_eq!(rejected.admission_sequence(), None);
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(
                CommandId::new(5),
                HostCommand::SpawnCrossover {
                    parent_a: AgentUid(900),
                    parent_b: AgentUid(901),
                },
            ),
            5,
        );
        assert!(matches!(
            port.command_status(CommandId::new(5))
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Failed(_)
        ));
        assert_eq!(
            owner.scientific_digest_cut().unwrap().scientific_commands,
            [] as [AppliedScientificCommand; 0]
        );
        let before_noop = owner.scientific_digest_v1().unwrap();
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(
                CommandId::new(6),
                HostCommand::AdjustAgentMutationRates {
                    agent_uid: AgentUid(900),
                    delta_primary: 0.1,
                    delta_secondary: 0.1,
                },
            ),
            6,
        );
        assert_eq!(owner.scientific_digest_v1().unwrap(), before_noop);
        let publication = owner.latest_snapshot();
        let journal = owner.next_journal_sequence;
        let cut = owner.scientific_digest_cut().unwrap();
        assert_eq!(cut.scientific_commands.len(), 1);
        assert_eq!(
            cut.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            1
        );
        assert!(matches!(
            cut.scientific_commands[0].command(),
            ControlCommand::AdjustAgentMutationRates {
                agent_uid: AgentUid(900),
                ..
            }
        ));
        assert_eq!(owner.next_journal_sequence, journal);
        assert!(Arc::ptr_eq(&publication, &owner.latest_snapshot()));
        assert_eq!(cut.digest, before_noop);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one actual owner journey checks byte eviction, pending input settlement and oversized omission"
    )]
    fn scientific_history_caps_intervention_allocations_without_rejecting_commands() {
        use scriptbots_core::{Intervention, InterventionCommand, InterventionSurface, Region};
        let mut configured = options(true);
        configured.archived_command_capacity = 16;
        let mut owner = HostCore::new(HostSessionId::new(0xa6e9), world(0), configured).unwrap();
        let intervention = |actor| {
            HostCommand::Intervention(Box::new(InterventionCommand::new(
                Intervention::Embargo {
                    region: Region::All,
                    ticks: 2,
                },
                InterventionSurface::Script,
                actor,
            )))
        };
        let mut older_cut = None;
        for sequence in 1_u64..=2 {
            let command_id = CommandId::new(u128::from(sequence * 2));
            settle_continuation_command(
                &mut owner,
                CommandEnvelope::new(
                    command_id,
                    intervention("x".repeat(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES / 2)),
                ),
                sequence * 2,
            );
            assert!(matches!(
                owner.scientific_digest_cut(),
                Err(CharacterizationError::NonQuiescent {
                    simulation_commands: 1,
                    ..
                })
            ));
            settle_continuation_command(
                &mut owner,
                CommandEnvelope::new(
                    CommandId::new(u128::from(sequence * 2 + 1)),
                    HostCommand::Step,
                ),
                sequence * 2 + 1,
            );
            let cut = owner.scientific_digest_cut().unwrap();
            assert_eq!(
                cut.scientific_commands.len(),
                1,
                "byte bound precedes count bound"
            );
            assert!(owner.scientific_command_bytes <= MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES);
            assert_eq!(
                owner.scientific_command_bytes,
                owner
                    .scientific_commands
                    .iter()
                    .map(AppliedScientificCommand::retained_bytes)
                    .sum::<usize>()
            );
            assert_eq!(
                cut.scientific_commands[0]
                    .boundary()
                    .revisions
                    .scientific
                    .get(),
                sequence * 2 - 1
            );
            if sequence == 1 {
                older_cut = Some(cut);
            }
        }
        assert_eq!(
            older_cut.unwrap().scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            1,
            "later eviction does not mutate an earlier captured cut"
        );
        let oversized_id = CommandId::new(9);
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(
                oversized_id,
                intervention("x".repeat(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES + 1)),
            ),
            9,
        );
        assert!(matches!(
            owner
                .local_port()
                .command_status(oversized_id)
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Applied(_)
        ));
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(CommandId::new(10), HostCommand::Step),
            10,
        );
        let cut = owner.scientific_digest_cut().unwrap();
        assert_eq!(cut.scientific_revision.get(), 6);
        assert_eq!(cut.scientific_commands.len(), 1);
        assert_eq!(
            cut.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            3
        );
        assert!(
            owner
                .latest_snapshot()
                .applied_interventions
                .iter()
                .any(|record| record.kind == "embargo" && !record.expired)
        );
    }

    #[test]
    fn scientific_history_accounts_reserved_actor_and_archive_selector_capacity() {
        use scriptbots_core::{
            CellId, CellSelector, Intervention, InterventionCommand, InterventionSurface,
            Placement, Region,
        };
        for selector in [
            CellSelector::AxisRange(Vec::with_capacity(
                MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES / size_of::<(usize, f32, f32)>() + 1,
            )),
            CellSelector::Explicit(Vec::<CellId>::with_capacity(
                MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES / size_of::<CellId>() + 1,
            )),
        ] {
            let command = ControlCommand::Intervention(Box::new(InterventionCommand::new(
                Intervention::SpawnFromArchive {
                    selector,
                    placement: Placement::Seeded {
                        region: Region::All,
                        seed: 1,
                    },
                    headroom: None,
                    herbivore_tendency: None,
                },
                InterventionSurface::Script,
                "archive-capacity",
            )));
            assert!(
                scientific_command_retained_bytes(&command).unwrap()
                    > MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES,
                "reserved selector allocation must be bounded before cloning"
            );
        }
        let mut actor = String::with_capacity(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES + 1);
        actor.push('x');
        let command = ControlCommand::Intervention(Box::new(InterventionCommand::new(
            Intervention::SetClosedWorld { closed: true },
            InterventionSurface::Script,
            actor,
        )));
        assert!(
            scientific_command_retained_bytes(&command).unwrap()
                > MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES
        );
    }

    fn restore_scientific_history_owner(owner: HostCore) -> HostCore {
        let captured = owner.capture_host_checkpoint_v1().unwrap();
        let bytes = captured.encode().unwrap();
        let decoded = HostCheckpointV1::decode(&bytes).unwrap();
        assert_eq!(decoded.encode().unwrap(), bytes);
        assert_eq!(
            decoded.state.scientific_commands,
            captured.state.scientific_commands
        );
        let world = decoded
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        HostCore::restore_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            owner.journal,
            None,
            ManualInstant::from_nanos(1_000),
        )
        .unwrap()
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner journey compares retained inputs and eviction with uninterrupted science"
    )]
    fn full_host_checkpoint_retains_scientific_inputs_and_continues_bounded_eviction() {
        use scriptbots_core::{Intervention, InterventionCommand, InterventionSurface, Region};
        let mut configured = options(true);
        configured.archived_command_capacity = 4;
        let make_owner = || {
            let mut world = WorldState::new(ScriptBotsConfig {
                persistence_interval: 0,
                ..continuation_world().config().clone()
            })
            .unwrap();
            for _ in 0..3 {
                world.try_spawn_agent(AgentData::default()).unwrap();
            }
            world.set_resource_ledger_enabled(true);
            HostCore::new(HostSessionId::new(0xa6ea), world, configured).unwrap()
        };
        let mut original = make_owner();
        let mut oracle = make_owner();
        // Crossover parents need committed origins from an earlier tick. Recording stays
        // disabled from construction so later control births do not target a sealed tick.
        for owner in [&mut original, &mut oracle] {
            settle_continuation_command(
                owner,
                CommandEnvelope::new(CommandId::new(90), HostCommand::Step),
                0,
            );
        }
        let first_parent = original.latest_snapshot().world.agents[0].uid;
        let second_parent = original.latest_snapshot().world.agents[1].uid;
        let commands = [
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.25,
            },
            HostCommand::SpawnCrossover {
                parent_a: first_parent,
                parent_b: second_parent,
            },
            HostCommand::AdjustAgentMutationRates {
                agent_uid: first_parent,
                delta_primary: 0.125,
                delta_secondary: 0.25,
            },
            HostCommand::Intervention(Box::new(InterventionCommand::new(
                Intervention::Embargo {
                    region: Region::All,
                    ticks: 3,
                },
                InterventionSurface::Script,
                "x".repeat(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES / 2 + 7),
            ))),
            HostCommand::Step,
        ];
        for (index, command) in commands.into_iter().enumerate() {
            let sequence = u64::try_from(index + 1).unwrap();
            let envelope = CommandEnvelope::new(CommandId::new(u128::from(sequence)), command);
            settle_continuation_command(&mut original, envelope.clone(), sequence);
            settle_continuation_command(&mut oracle, envelope, sequence);
        }
        let before = original.scientific_digest_cut().unwrap();
        assert_eq!(before.scientific_commands.len(), 4);
        let mut restored = restore_scientific_history_owner(original);
        let after = restored.scientific_digest_cut().unwrap();
        assert_eq!(
            after.digest, before.digest,
            "restore does not reapply any scientific input"
        );
        assert_eq!(after.scientific_commands, before.scientific_commands);
        assert_eq!(
            restored.scientific_command_bytes,
            oracle.scientific_command_bytes
        );
        for (sequence, command) in [
            (
                6_u64,
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.75,
                },
            ),
            (7, HostCommand::Step),
        ] {
            let envelope = CommandEnvelope::new(CommandId::new(u128::from(sequence)), command);
            settle_continuation_command(&mut restored, envelope.clone(), 1_000 + sequence);
            settle_continuation_command(&mut oracle, envelope, sequence);
        }
        assert_continued_owner_outputs(&restored, &oracle);
        let continued = restored.scientific_digest_cut().unwrap();
        assert_eq!(continued.scientific_commands.len(), 4);
        assert_eq!(
            continued.scientific_commands[0].command_id,
            CommandId::new(2)
        );
        assert_eq!(
            continued.scientific_commands,
            oracle.scientific_digest_cut().unwrap().scientific_commands
        );
        assert_eq!(
            restored.scientific_command_bytes,
            restored
                .scientific_commands
                .iter()
                .map(AppliedScientificCommand::retained_bytes)
                .sum::<usize>()
        );
        assert_eq!(
            restored
                .capture_host_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap(),
            oracle
                .capture_host_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap()
        );
    }

    #[test]
    fn full_host_checkpoint_retains_scientific_occurrences_across_flush_and_id_reuse() {
        let mut configured = options(true);
        configured.archived_command_capacity = 2;
        let mut original =
            HostCore::new(HostSessionId::new(0xa6eb), continuation_world(), configured).unwrap();
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(
                CommandId::new(1),
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.5,
                },
            ),
            1,
        );
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(2), HostCommand::FlushPersistence),
            2,
        );
        assert_eq!(
            original.scientific_commands[0].boundary(),
            original.applied_boundary()
        );
        let mut restored = restore_scientific_history_owner(original);
        for sequence in 3_u64..=5 {
            settle_continuation_command(
                &mut restored,
                CommandEnvelope::new(CommandId::new(u128::from(sequence)), HostCommand::Pause),
                1_000 + sequence,
            );
        }
        assert!(
            !restored
                .shared
                .borrow()
                .archived_idempotency
                .contains_key(&CommandId::new(1))
        );
        settle_continuation_command(
            &mut restored,
            CommandEnvelope::new(
                CommandId::new(1),
                HostCommand::AdjustAgentMutationRates {
                    agent_uid: AgentUid(u64::MAX),
                    delta_primary: 0.1,
                    delta_secondary: 0.2,
                },
            ),
            1_006,
        );
        let before = restored.scientific_digest_cut().unwrap();
        assert_eq!(before.scientific_commands.len(), 2);
        assert!(
            before
                .scientific_commands
                .iter()
                .all(|entry| entry.command_id == CommandId::new(1))
        );
        assert!(
            before.scientific_commands[0].admission_sequence
                < before.scientific_commands[1].admission_sequence
        );
        let continued = restore_scientific_history_owner(restored);
        assert_eq!(
            continued
                .scientific_digest_cut()
                .unwrap()
                .scientific_commands,
            before.scientific_commands
        );
    }

    #[test]
    fn full_host_checkpoint_preserves_omitted_scientific_input_gaps() {
        use scriptbots_core::{Intervention, InterventionCommand, InterventionSurface};
        let mut owner = HostCore::new(
            HostSessionId::new(0xa6ec),
            continuation_world(),
            options(true),
        )
        .unwrap();
        let commands = [
            HostCommand::AdjustAgentMutationRates {
                agent_uid: AgentUid(u64::MAX),
                delta_primary: 0.1,
                delta_secondary: 0.2,
            },
            HostCommand::Intervention(Box::new(InterventionCommand::new(
                Intervention::SetClosedWorld { closed: true },
                InterventionSurface::Script,
                "x".repeat(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES + 1),
            ))),
            HostCommand::Step,
        ];
        for (index, command) in commands.into_iter().enumerate() {
            let sequence = u64::try_from(index + 1).unwrap();
            settle_continuation_command(
                &mut owner,
                CommandEnvelope::new(CommandId::new(u128::from(sequence)), command),
                sequence,
            );
        }
        let before = owner.scientific_digest_cut().unwrap();
        assert_eq!(before.scientific_revision.get() - before.digest.tick.0, 2);
        assert_eq!(before.scientific_commands.len(), 1);
        let restored = restore_scientific_history_owner(owner);
        let after = restored.scientific_digest_cut().unwrap();
        assert_eq!(after.scientific_commands, before.scientific_commands);
        assert_eq!(after.scientific_revision, before.scientific_revision);
        assert_eq!(after.digest, before.digest);
        assert_eq!(
            after.scientific_commands[0]
                .boundary()
                .revisions
                .scientific
                .get(),
            1
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one valid owner fixture isolates each rehashed scientific-history contract violation"
    )]
    fn full_host_checkpoint_refuses_rehashed_scientific_history_corruption() {
        use scriptbots_core::{Intervention, InterventionCommand, InterventionSurface};
        let mut configured = options(true);
        configured.archived_command_capacity = 8;
        let mut owner =
            HostCore::new(HostSessionId::new(0xa6ed), continuation_world(), configured).unwrap();
        for sequence in 1_u64..=6 {
            let command = if sequence % 2 == 0 {
                HostCommand::Step
            } else {
                HostCommand::AdjustAgentMutationRates {
                    agent_uid: AgentUid(u64::MAX),
                    delta_primary: 0.1,
                    delta_secondary: 0.2,
                }
            };
            settle_continuation_command(
                &mut owner,
                CommandEnvelope::new(CommandId::new(u128::from(sequence)), command),
                sequence,
            );
        }
        let checkpoint = owner.capture_host_checkpoint_v1().unwrap();
        let encoded = checkpoint.encode().unwrap();
        for mutation in 0..13 {
            let mut changed = checkpoint.clone();
            let history = &mut changed.state.scientific_commands;
            let expected = match mutation {
                0 => {
                    history.resize(configured.archived_command_capacity + 1, history[0].clone());
                    "scientific_commands.capacity"
                }
                1 => {
                    history[0].command =
                        ControlCommand::Intervention(Box::new(InterventionCommand::new(
                            Intervention::SetClosedWorld { closed: true },
                            InterventionSurface::Script,
                            "x".repeat(MAX_SCIENTIFIC_COMMAND_HISTORY_BYTES + 1),
                        )));
                    "scientific_commands.bytes"
                }
                2 => {
                    history[0].command = ControlCommand::Pause;
                    "scientific_commands.command"
                }
                3 => {
                    history[0].command = ControlCommand::SpawnCrossover {
                        parent_a: AgentUid(1),
                        parent_b: AgentUid(1),
                    };
                    "scientific_commands.command"
                }
                4 => {
                    history[0].boundary.tick = Tick(4);
                    "scientific_commands.boundary"
                }
                5 => {
                    history[0].boundary.revisions.scientific = ScientificRevision::new(0);
                    "scientific_commands.boundary"
                }
                6 => {
                    history[2].boundary.tick = Tick(1);
                    "scientific_commands.boundary"
                }
                7 => {
                    history[0].admission_sequence = AdmissionSequence::new(0);
                    "scientific_commands.boundary"
                }
                8 => {
                    history[0].admission_sequence = changed.state.next_admission;
                    "scientific_commands.boundary"
                }
                9 => {
                    history.swap(0, 1);
                    "scientific_commands.order"
                }
                10 => {
                    history[2].boundary.tick = Tick(3);
                    "scientific_commands.order"
                }
                11 => {
                    history[0].command_id = CommandId::new(999);
                    "scientific_commands.identity"
                }
                _ => {
                    history[0].boundary.revisions.control = ControlRevision::new(2);
                    "scientific_commands.identity"
                }
            };
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(&encoded).unwrap();
            wire.payload = serde_json::to_vec(&changed.state).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(
                matches!(HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()), Err(HostCheckpointError::Contract { path, .. }) if path == expected),
                "mutation {mutation} must fail its semantic contract after rehashing"
            );
        }
        let mut nonfinite = checkpoint;
        nonfinite.state.scientific_commands[0].command = ControlCommand::SpawnAgent {
            herbivore_tendency: f32::NAN,
        };
        assert!(matches!(
            nonfinite.encode(),
            Err(HostCheckpointError::Contract {
                path: "scientific_commands.command",
                ..
            })
        ));
        for missing in [true, false] {
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(&encoded).unwrap();
            let mut payload: serde_json::Value = serde_json::from_slice(&wire.payload).unwrap();
            if missing {
                assert!(
                    payload
                        .as_object_mut()
                        .unwrap()
                        .remove("scientific_commands")
                        .is_some()
                );
            } else {
                payload["scientific_commands"][0]["unrecognized"] = serde_json::json!(true);
            }
            wire.payload = serde_json::to_vec(&payload).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(matches!(
                HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()),
                Err(HostCheckpointError::Contract {
                    path: "payload.decode",
                    ..
                })
            ));
        }
    }

    #[test]
    fn scientific_digest_cut_does_not_flush_deferred_persistence_output() {
        let mut deferred =
            HostCore::new(HostSessionId::new(0xc072), world(3), options(true)).unwrap();
        settle_continuation_command(
            &mut deferred,
            CommandEnvelope::new(CommandId::new(4), HostCommand::Step),
            1,
        );
        assert!(matches!(
            deferred.world().capture_checkpoint_quiescent(),
            Err(scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. })
        ));
        let snapshot = deferred.latest_snapshot();
        let journal_sequence = deferred.next_journal_sequence;
        let digest = deferred.scientific_digest_cut().unwrap();
        assert_eq!(digest.digest, deferred.scientific_digest_v1().unwrap());
        assert!(Arc::ptr_eq(&snapshot, &deferred.latest_snapshot()));
        assert_eq!(journal_sequence, deferred.next_journal_sequence);
        assert!(
            matches!(
                deferred.world().capture_checkpoint_quiescent(),
                Err(scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. })
            ),
            "a digest anchor must leave the real deferred persistence tail unflushed"
        );
    }

    fn assert_pending_schedule_cut(
        checkpoint: &HostCheckpointV1,
        declared: &[ScheduledConfigPatch],
        completed_steps: u64,
    ) {
        assert_eq!(checkpoint.tick(), Tick(completed_steps));
        assert_eq!(checkpoint.world_checkpoint().agent_count(), 4);
        assert_eq!(
            checkpoint.state.revisions.scientific.get(),
            completed_steps + 1
        );
        assert!(checkpoint.has_schedule());
        assert_retained_step_traces(checkpoint, completed_steps);
        let completed_patches = usize::from(completed_steps > 1);
        assert_eq!(
            checkpoint.completed_schedule_sequence(),
            Some(u64::from(completed_steps > 1))
        );
        assert_eq!(
            checkpoint.remaining_schedule().unwrap(),
            &declared[completed_patches..],
            "a patch due at the captured tick stays pending until the next science step"
        );
        assert_eq!(
            checkpoint.scheduled_patch_history().len(),
            completed_patches
        );
        for (status, expected) in checkpoint
            .scheduled_patch_history()
            .iter()
            .zip(&declared[..completed_patches])
        {
            assert_eq!(&status.evidence.scheduled, expected);
            assert_eq!(status.journal, JournalState::CommittedVolatile);
        }
    }

    #[test]
    fn full_host_checkpoint_continues_nonempty_owner_schedule_counters_and_exact_retries() {
        let declared = [
            scheduled(1, 1, serde_json::json!({"food_max": 0.61})),
            scheduled(2, 3, serde_json::json!({"food_max": 0.72})),
        ];
        for completed_steps in [1_u64, 3] {
            let mut original = continuation_owner(0xc013);
            let mut oracle = continuation_owner(0xc013);
            let spawn = CommandEnvelope::new(
                CommandId::new(90),
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.5,
                },
            );
            settle_continuation_command(&mut original, spawn.clone(), 1);
            settle_continuation_command(&mut oracle, spawn, 1);
            for sequence in 1..=completed_steps {
                let envelope =
                    CommandEnvelope::new(CommandId::new(u128::from(sequence)), HostCommand::Step);
                settle_continuation_command(&mut original, envelope.clone(), sequence * 10);
                settle_continuation_command(&mut oracle, envelope, sequence * 10);
            }
            let checkpoint = original
                .capture_host_checkpoint_v1()
                .expect("actual settled host cut");
            assert_pending_schedule_cut(&checkpoint, &declared, completed_steps);
            let wire = checkpoint.encode().expect("bounded owner encoding");
            let decoded = HostCheckpointV1::decode(&wire).expect("full owner decoding");
            assert_eq!(decoded.encode().expect("canonical re-encoding"), wire);
            assert_eq!(
                decoded.remaining_schedule(),
                checkpoint.remaining_schedule()
            );
            assert_eq!(
                decoded.scheduled_patch_history(),
                checkpoint.scheduled_patch_history()
            );
            let restored_world = decoded
                .restore_world(scriptbots_core::BrainRegistry::new())
                .expect("caller-prepared empty registry matches actual unbound founders");
            let persistence = restored_world
                .bind_persistence(Box::new(NullPersistence))
                .expect("fresh real sink session");
            let journal = original.journal;
            assert_eq!(journal.continuation_cut(), Some(decoded.journal_cut()));
            let mut restored = HostCore::restore_host_checkpoint_v1(
                &decoded,
                restored_world,
                persistence,
                journal,
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(1_000),
            )
            .expect("actual retained journal continuation");
            assert_eq!(
                restored.latest_snapshot().as_ref(),
                oracle.latest_snapshot().as_ref()
            );
            assert_eq!(
                restored.events.genesis_origins(),
                oracle.events.genesis_origins()
            );
            assert_eq!(restored.revisions, oracle.revisions);
            assert_eq!(
                restored.persistence.last_admitted_tick(),
                Some(Tick(completed_steps))
            );
            assert_idle_checkpoint_unchanged(&mut restored, 1_000);
            assert_continued_command_retry(&restored, completed_steps);
            let next = CommandEnvelope::new(CommandId::new(99), HostCommand::Step);
            settle_continuation_command(&mut restored, next.clone(), 1_010);
            settle_continuation_command(&mut oracle, next, completed_steps * 10 + 10);
            assert_continued_owner_outputs(&restored, &oracle);
            let after = restored
                .capture_host_checkpoint_v1()
                .expect("settled continued owner cut");
            let uninterrupted = oracle
                .capture_host_checkpoint_v1()
                .expect("actual oracle cut");
            assert_eq!(after.step_traces(), uninterrupted.step_traces());
            assert_eq!(
                after.scheduled_patch_history().len(),
                if completed_steps == 1 { 1 } else { 2 }
            );
            assert_eq!(
                restored.latest_snapshot().scheduled_patches.as_slice(),
                after.scheduled_patch_history()
            );
            assert!(
                after.journal_cut().last_journal_sequence
                    > decoded.journal_cut().last_journal_sequence
            );
        }
    }

    fn assert_host_schedule_corruption_refused(bytes: &[u8]) {
        for mutation in 0..8 {
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(bytes).unwrap();
            let mut payload: serde_json::Value = serde_json::from_slice(&wire.payload).unwrap();
            match mutation {
                0 => payload["completed_schedule_sequence"] = serde_json::Value::Null,
                1 => payload["completed_schedule_sequence"] = serde_json::json!(2),
                2 => payload["completed_schedule_sequence"] = serde_json::json!(4),
                3 => payload["completed_schedule_sequence"] = serde_json::json!(u64::MAX),
                4 => {
                    let sequence =
                        &mut payload["scheduled_patches"][0]["evidence"]["scheduled"]["sequence"];
                    *sequence = serde_json::json!(sequence.as_u64().unwrap() + 1);
                }
                5 => {
                    payload["scheduled_patches"].as_array_mut().unwrap().pop();
                }
                6 => payload["schedule"][0]["sequence"] = serde_json::json!(5),
                _ => payload["schedule"] = serde_json::Value::Null,
            }
            wire.payload = serde_json::to_vec(&payload).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(matches!(
                HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()),
                Err(HostCheckpointError::Contract { path, .. })
                    if path.starts_with("schedule.")
            ));
        }
    }

    #[test]
    fn full_host_checkpoint_continues_evicted_schedule_history_and_rejects_rehashed_gaps() {
        let mut invalid_options = options(true);
        invalid_options.archived_command_capacity = 0;
        let invalid_owner = HostCore::new(
            HostSessionId::new(0xc01c),
            continuation_world(),
            invalid_options,
        );
        assert!(matches!(
            invalid_owner,
            Err(HostCoreBuildError::InvalidOptions { message })
                if message == "archived_command_capacity must be nonzero"
        ));
        for capacity in [1, 2, 3, 4] {
            let make_owner = || {
                let mut host_options = options(true);
                host_options.archived_command_capacity = capacity;
                let mut owner = HostCore::new(
                    HostSessionId::new(0xc01c),
                    continuation_world(),
                    host_options,
                )
                .unwrap();
                owner
                    .install_schedule(
                        vec![
                            scheduled(1, 0, serde_json::json!({"food_max": 0.61})),
                            scheduled(2, 0, serde_json::json!({"food_max": 0.72})),
                            scheduled(3, 0, serde_json::json!({"food_max": 0.83})),
                            scheduled(4, 2, serde_json::json!({"food_max": 0.94})),
                        ],
                        resolve_test_schedule,
                    )
                    .unwrap();
                owner
            };
            let mut original = make_owner();
            let mut oracle = make_owner();
            let step = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
            settle_continuation_command(&mut original, step.clone(), 10);
            settle_continuation_command(&mut oracle, step, 10);
            let checkpoint = original.capture_host_checkpoint_v1().unwrap();
            assert_eq!(checkpoint.tick(), Tick(1));
            assert_eq!(checkpoint.world_checkpoint().agent_count(), 3);
            assert_eq!(checkpoint.completed_schedule_sequence(), Some(3));
            assert_eq!(checkpoint.scheduled_patch_history_capacity(), capacity);
            assert_eq!(checkpoint.scheduled_patch_history().len(), 3.min(capacity));
            assert_eq!(
                checkpoint.scheduled_patch_history()[0]
                    .evidence
                    .scheduled
                    .sequence,
                4 - u64::try_from(3.min(capacity)).unwrap()
            );
            assert_eq!(checkpoint.remaining_schedule().unwrap()[0].sequence, 4);
            let bytes = checkpoint.encode().unwrap();
            let decoded = HostCheckpointV1::decode(&bytes).unwrap();
            assert_eq!(decoded.encode().unwrap(), bytes);
            assert_host_schedule_corruption_refused(&bytes);
            let restored_world = decoded
                .restore_world(scriptbots_core::BrainRegistry::new())
                .unwrap();
            let persistence = restored_world
                .bind_persistence(Box::new(NullPersistence))
                .unwrap();
            let mut restored = HostCore::restore_host_checkpoint_v1(
                &decoded,
                restored_world,
                persistence,
                original.journal,
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(1_000),
            )
            .unwrap();
            assert_eq!(
                restored.latest_snapshot().as_ref(),
                oracle.latest_snapshot().as_ref()
            );
            assert_eq!(
                restored.snapshot_layers.total_capacity_bytes(),
                oracle.snapshot_layers.total_capacity_bytes(),
                "restored live layer allocations must match capture, not JSON growth capacity"
            );
            for sequence in 2_u64..=3 {
                let step =
                    CommandEnvelope::new(CommandId::new(u128::from(sequence)), HostCommand::Step);
                settle_continuation_command(&mut restored, step.clone(), 1_000 + sequence * 10);
                settle_continuation_command(&mut oracle, step, sequence * 10);
            }
            assert_continued_owner_outputs(&restored, &oracle);
            assert_eq!(restored.world().config().food_max, 0.94);
            let after = restored.capture_host_checkpoint_v1().unwrap();
            let uninterrupted = oracle.capture_host_checkpoint_v1().unwrap();
            assert_eq!(after.completed_schedule_sequence(), Some(4));
            assert_eq!(after.remaining_schedule().unwrap(), []);
            assert_eq!(after.scheduled_patch_history_capacity(), capacity);
            assert_eq!(after.step_traces(), uninterrupted.step_traces());
            assert_eq!(after.encode().unwrap(), uninterrupted.encode().unwrap());
        }
    }

    #[test]
    fn full_host_checkpoint_preserves_disabled_recording_gap() {
        let make_owner = || {
            let mut config = continuation_world().config().clone();
            config.persistence_interval = 0;
            let mut world = WorldState::new(config).expect("disabled-recording world");
            for _ in 0..3 {
                world.try_spawn_agent(AgentData::default()).unwrap();
            }
            HostCore::new(HostSessionId::new(0xc018), world, options(true)).unwrap()
        };
        let mut original = make_owner();
        let mut oracle = make_owner();
        let step = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
        settle_continuation_command(&mut original, step.clone(), 10);
        settle_continuation_command(&mut oracle, step, 10);
        let checkpoint = original.capture_host_checkpoint_v1().unwrap();
        assert_eq!(checkpoint.tick(), Tick(1));
        assert_eq!(checkpoint.world_checkpoint().agent_count(), 3);
        assert_eq!(
            checkpoint
                .state
                .continuity
                .persistence_discarded_records_at(),
            Some(Tick(1))
        );
        assert_eq!(checkpoint.persistence_last_admitted_tick(), None);
        let wire = checkpoint.encode().unwrap();
        let decoded = HostCheckpointV1::decode(&wire).unwrap();
        assert_eq!(decoded.encode().unwrap(), wire);
        let world = decoded
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let mut restored = HostCore::restore_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            original.journal,
            None,
            ManualInstant::from_nanos(1_000),
        )
        .unwrap();
        let revisions = oracle.revisions;
        let audit = oracle.world.config_audit().to_vec();
        let config = oracle.world.config().clone();
        let mut enabled = config.clone();
        enabled.persistence_interval = 1;
        enabled.food_max *= 1.1;
        enabled
            .validate()
            .expect("valid config must reach the discarded-history application guard");
        let enable = CommandEnvelope::new(
            CommandId::new(2),
            HostCommand::UpdateConfig(Box::new(enabled)),
        );
        settle_continuation_command(&mut oracle, enable.clone(), 20);
        settle_continuation_command(&mut restored, enable, 1_010);
        let expected = ApplicationState::Failed(ApplicationFailure {
            code: "config_application".to_owned(),
            message: ScientificStateError::PersistenceHistoryGap {
                path: "config.persistence_interval".to_owned(),
                discarded_at_tick: 1,
            }
            .to_string(),
        });
        for owner in [&mut oracle, &mut restored] {
            let status = owner
                .local_port()
                .command_status(CommandId::new(2))
                .unwrap();
            let status = status.expect("actual enable command retains its identity");
            assert_eq!(status.application(), &expected);
            assert_eq!(status.journal(), &JournalState::CommittedVolatile);
            assert_eq!(owner.revisions, revisions);
            assert_eq!(owner.world.config(), &config);
            assert_eq!(owner.world.config_audit(), audit.as_slice());
            assert_eq!(owner.persistence.last_admitted_tick(), None);
            assert!(!owner.persistence.has_pending_batch());
            assert!(
                owner
                    .persistence
                    .stage_final_batch(&mut owner.world)
                    .unwrap()
                    .is_none()
            );
            let after = owner.capture_host_checkpoint_v1().unwrap();
            assert_eq!(
                after.state.continuity.persistence_discarded_records_at(),
                Some(Tick(1))
            );
        }
        assert_continued_owner_outputs(&restored, &oracle);
    }

    #[test]
    fn full_host_checkpoint_preserves_never_discarded_recording_boundary() {
        let mut original = continuation_owner(0xc019);
        let mut oracle = continuation_owner(0xc019);
        let step = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
        settle_continuation_command(&mut original, step.clone(), 10);
        settle_continuation_command(&mut oracle, step, 10);
        let mut disabled = original.world.config().clone();
        disabled.persistence_interval = 0;
        let disable = CommandEnvelope::new(
            CommandId::new(2),
            HostCommand::UpdateConfig(Box::new(disabled)),
        );
        settle_continuation_command(&mut original, disable.clone(), 20);
        settle_continuation_command(&mut oracle, disable, 20);
        for owner in [&original, &oracle] {
            let status = owner
                .local_port()
                .command_status(CommandId::new(2))
                .unwrap();
            assert!(matches!(
                status.unwrap().application(),
                ApplicationState::Applied(_)
            ));
            assert_eq!(owner.world_tick(), Tick(1));
            assert_eq!(owner.world.config().persistence_interval, 0);
        }
        let checkpoint = original.capture_host_checkpoint_v1().unwrap();
        assert_eq!(
            checkpoint
                .state
                .continuity
                .persistence_discarded_records_at(),
            None
        );
        assert_eq!(checkpoint.config().persistence_interval, 0);
        assert_eq!(checkpoint.persistence_last_admitted_tick(), Some(Tick(1)));
        assert_eq!(
            checkpoint.state.continuity.persistence_boundary_status(),
            scriptbots_core::PersistenceBoundaryStatus::Sealed { tick: Tick(1) }
        );
        let wire = checkpoint.encode().unwrap();
        let decoded = HostCheckpointV1::decode(&wire).unwrap();
        assert_eq!(decoded.encode().unwrap(), wire);
        let world = decoded
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let mut restored = HostCore::restore_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            original.journal,
            Some(resolve_test_schedule),
            ManualInstant::from_nanos(1_000),
        )
        .unwrap();
        let revision = oracle.revisions.config;
        let audit_len = oracle.world.config_audit().len();
        let mut enabled = oracle.world.config().clone();
        enabled.persistence_interval = 1;
        enabled.food_max = 0.75;
        let enable = CommandEnvelope::new(
            CommandId::new(3),
            HostCommand::UpdateConfig(Box::new(enabled)),
        );
        settle_continuation_command(&mut oracle, enable.clone(), 30);
        settle_continuation_command(&mut restored, enable, 1_010);
        for owner in [&oracle, &restored] {
            let status = owner
                .local_port()
                .command_status(CommandId::new(3))
                .unwrap();
            assert!(matches!(
                status.unwrap().application(),
                ApplicationState::Applied(_)
            ));
            assert_eq!(owner.revisions.config, revision.checked_next().unwrap());
            assert_eq!(owner.world.config_audit().len(), audit_len + 1);
            assert_eq!(owner.persistence.last_admitted_tick(), Some(Tick(1)));
            assert_eq!(owner.world_tick(), Tick(1));
            assert_eq!(owner.world.config().persistence_interval, 1);
            let after = owner.capture_host_checkpoint_v1().unwrap();
            assert_eq!(
                after.state.continuity.persistence_discarded_records_at(),
                None
            );
        }
        assert_continued_owner_outputs(&restored, &oracle);
    }

    #[test]
    fn full_host_checkpoint_refuses_rehashed_persistence_boundary_and_gap() {
        let mut owner = continuation_owner(0xc01a);
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            10,
        );
        let checkpoint = owner.capture_host_checkpoint_v1().unwrap();
        let bytes = checkpoint.encode().unwrap();
        assert_eq!(
            HostCheckpointV1::decode(&bytes).unwrap().encode().unwrap(),
            bytes
        );
        assert_eq!(
            checkpoint.persistence_last_admitted_tick(),
            Some(checkpoint.tick())
        );
        assert_eq!(
            checkpoint.state.continuity.persistence_boundary_status(),
            scriptbots_core::PersistenceBoundaryStatus::Sealed {
                tick: checkpoint.tick()
            }
        );
        for change_boundary in [true, false] {
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(&bytes).unwrap();
            let mut payload: serde_json::Value = serde_json::from_slice(&wire.payload).unwrap();
            if change_boundary {
                payload["continuity"]["persistence_boundary"] =
                    serde_json::to_value(scriptbots_core::PersistenceBoundaryStatus::Open {
                        tick: checkpoint.tick(),
                    })
                    .unwrap();
            } else {
                payload["persistence_last_admitted_tick"] = serde_json::Value::Null;
            }
            wire.payload = serde_json::to_vec(&payload).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(matches!(
                HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()),
                Err(HostCheckpointError::Contract {
                    path: "persistence.boundary",
                    ..
                })
            ));
        }
        let mut config = continuation_world().config().clone();
        config.persistence_interval = 0;
        let world = WorldState::new(config).unwrap();
        let mut disabled = HostCore::new(HostSessionId::new(0xc01b), world, options(true)).unwrap();
        let pristine = disabled.capture_host_checkpoint_v1().unwrap();
        assert_eq!(
            pristine.state.continuity.persistence_discarded_records_at(),
            None
        );
        assert_eq!(
            HostCheckpointV1::decode(&pristine.encode().unwrap())
                .unwrap()
                .tick(),
            Tick::zero()
        );
        settle_continuation_command(
            &mut disabled,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            10,
        );
        let discarded = disabled.capture_host_checkpoint_v1().unwrap();
        let encoded = discarded.encode().unwrap();
        assert_eq!(
            HostCheckpointV1::decode(&encoded)
                .unwrap()
                .encode()
                .unwrap(),
            encoded
        );
        for marker in [None, Some(Tick::zero()), Some(Tick(2))] {
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(&encoded).unwrap();
            let mut payload: serde_json::Value = serde_json::from_slice(&wire.payload).unwrap();
            payload["continuity"]["persistence_discarded_records_at"] =
                serde_json::to_value(marker).unwrap();
            wire.payload = serde_json::to_vec(&payload).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(matches!(
                HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()),
                Err(HostCheckpointError::World(
                    scriptbots_core::WorldCheckpointError::Contract { path, .. }
                )) if path == "host.persistence_discarded_records_at"
            ));
        }
    }

    #[test]
    fn full_host_checkpoint_refuses_fresh_and_same_tick_advanced_journals() {
        let mut original = continuation_owner(0xc014);
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            10,
        );
        let checkpoint = original.capture_host_checkpoint_v1().expect("settled cut");
        let world = checkpoint
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        assert!(matches!(
            HostCore::restore_host_checkpoint_v1(
                &checkpoint,
                world,
                persistence,
                Box::new(VolatileJournal::default()),
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(100),
            ),
            Err(HostCheckpointError::Contract {
                path: "journal.continuation",
                ..
            })
        ));
        let mut other = continuation_owner(0xc016);
        settle_continuation_command(
            &mut other,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            10,
        );
        assert!(other.journal.continuation_cut().is_some());
        let world = checkpoint
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        assert!(matches!(
            HostCore::restore_host_checkpoint_v1(
                &checkpoint,
                world,
                persistence,
                other.journal,
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(100),
            ),
            Err(HostCheckpointError::Contract {
                path: "journal.continuation",
                ..
            })
        ));
        settle_continuation_command(
            &mut original,
            CommandEnvelope::new(CommandId::new(2), HostCommand::SetSpeed(2.0)),
            20,
        );
        assert_eq!(original.world_tick(), checkpoint.tick());
        assert_ne!(
            original.journal.continuation_cut(),
            Some(checkpoint.journal_cut())
        );
        let world = checkpoint
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        assert!(matches!(
            HostCore::restore_host_checkpoint_v1(
                &checkpoint,
                world,
                persistence,
                original.journal,
                Some(resolve_test_schedule),
                ManualInstant::from_nanos(100),
            ),
            Err(HostCheckpointError::Contract {
                path: "journal.continuation",
                ..
            })
        ));
    }

    #[test]
    fn full_host_checkpoint_rebases_clock_and_preserves_fractional_automatic_credit() {
        let options = options(false);
        let period = options.tick_period_nanos;
        let fraction = period / 2;
        let mut original = HostCore::new(HostSessionId::new(0xc017), continuation_world(), options)
            .expect("actual automatic owner");
        let mut oracle = HostCore::new(HostSessionId::new(0xc017), continuation_world(), options)
            .expect("independent actual automatic owner");
        let capture_at = period * 2 + fraction;
        for owner in [&mut original, &mut oracle] {
            owner.drive(ManualInstant::from_nanos(0)).unwrap();
            owner.drive(ManualInstant::from_nanos(capture_at)).unwrap();
            owner.drive(ManualInstant::from_nanos(capture_at)).unwrap();
        }
        let checkpoint = original
            .capture_host_checkpoint_v1()
            .expect("actual automatic cut");
        assert_eq!(checkpoint.tick(), Tick(2));
        assert_eq!(
            checkpoint.state.cadence_credit,
            u128::from(fraction) * SPEED_SCALE
        );
        let world = checkpoint
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let rebased = 1_000;
        let mut restored = HostCore::restore_host_checkpoint_v1(
            &checkpoint,
            world,
            persistence,
            original.journal,
            None,
            ManualInstant::from_nanos(rebased),
        )
        .expect("actual automatic continuation");
        for offset in [fraction - 1, fraction] {
            let resumed = restored
                .drive(ManualInstant::from_nanos(rebased + offset))
                .unwrap();
            let uninterrupted = oracle
                .drive(ManualInstant::from_nanos(capture_at + offset))
                .unwrap();
            assert_eq!(resumed.scientific_steps, uninterrupted.scientific_steps);
            assert_eq!(
                resumed.automatic_steps_due,
                uninterrupted.automatic_steps_due
            );
            assert_eq!(resumed.scientific_steps, usize::from(offset == fraction));
            assert_eq!(
                restored.scientific_digest_v1().unwrap(),
                oracle.scientific_digest_v1().unwrap()
            );
        }
        restored
            .drive(ManualInstant::from_nanos(rebased + fraction))
            .unwrap();
        oracle
            .drive(ManualInstant::from_nanos(capture_at + fraction))
            .unwrap();
        assert_eq!(
            restored.capture_host_checkpoint_v1().unwrap().journal_cut(),
            oracle.capture_host_checkpoint_v1().unwrap().journal_cut()
        );
    }

    #[test]
    fn full_host_checkpoint_refuses_pending_commands_receipts_shutdown_and_corrupt_wires() {
        let mut owner = continuation_owner(0xc015);
        let envelope = CommandEnvelope::new(CommandId::new(1), HostCommand::Step);
        owner.local_port().submit(envelope).unwrap();
        assert!(matches!(
            owner.capture_host_checkpoint_v1(),
            Err(HostCheckpointError::Busy {
                reason: HostCheckpointBusy::Commands,
            })
        ));
        owner.drive(ManualInstant::from_nanos(10)).unwrap();
        assert!(matches!(
            owner.capture_host_checkpoint_v1(),
            Err(HostCheckpointError::Busy {
                reason: HostCheckpointBusy::Journal,
            })
        ));
        owner.drive(ManualInstant::from_nanos(11)).unwrap();
        let checkpoint = owner
            .capture_host_checkpoint_v1()
            .expect("genuine settled positive");
        let bytes = checkpoint.encode().unwrap();
        for length in [0, bytes.len() / 2, bytes.len() - 1] {
            assert!(HostCheckpointV1::decode(&bytes[..length]).is_err());
        }
        let wire: HostCheckpointWireV1 = postcard::from_bytes(&bytes).unwrap();
        for (schema, version) in [
            ("foreign.owner", HOST_CHECKPOINT_V1_CODEC_VERSION),
            (
                HOST_CHECKPOINT_V1_SCHEMA,
                HOST_CHECKPOINT_V1_CODEC_VERSION + 1,
            ),
            (
                HOST_CHECKPOINT_V1_SCHEMA,
                HOST_CHECKPOINT_V1_CODEC_VERSION.checked_sub(1).unwrap(),
            ),
        ] {
            let changed = HostCheckpointWireV1 {
                schema: schema.to_owned(),
                codec_version: version,
                codec: wire.codec.clone(),
                payload: wire.payload.clone(),
                payload_blake3: wire.payload_blake3,
            };
            assert!(HostCheckpointV1::decode(&postcard::to_allocvec(&changed).unwrap()).is_err());
        }
        let mut corrupt: HostCheckpointWireV1 = postcard::from_bytes(&bytes).unwrap();
        corrupt.payload[0] ^= 1;
        assert!(matches!(
            HostCheckpointV1::decode(&postcard::to_allocvec(&corrupt).unwrap()),
            Err(HostCheckpointError::Contract {
                path: "payload.hash",
                ..
            })
        ));
        let mut wrong_counter = checkpoint.clone();
        wrong_counter.state.next_admission = AdmissionSequence::new(1);
        assert!(wrong_counter.encode().is_err());
        let mut wrong_trace = checkpoint;
        wrong_trace.state.step_traces[0].stages.swap(0, 1);
        assert!(matches!(
            wrong_trace.encode(),
            Err(HostCheckpointError::Contract {
                path: "traces.contract",
                ..
            })
        ));
        settle_continuation_command(
            &mut owner,
            CommandEnvelope::new(CommandId::new(2), HostCommand::Shutdown),
            20,
        );
        assert_eq!(owner.lifecycle, HostLifecycle::Stopped);
        assert!(matches!(
            owner.capture_host_checkpoint_v1(),
            Err(HostCheckpointError::Contract {
                path: "owner.quiescence",
                ..
            })
        ));
        assert!(owner.journal.continuation_cut().is_none());
    }

    fn snapshot_map_artifacts(world: &WorldState) -> (MapArtifact, MapArtifact, MapArtifact) {
        let base_terrain = world.terrain().clone();
        let width = base_terrain.width();
        let height = base_terrain.height();
        let cell_size = base_terrain.cell_size();
        let cell_count = base_terrain.tiles().len();
        let mut changed_tiles = base_terrain.tiles().to_vec();
        let first = changed_tiles
            .first_mut()
            .expect("snapshot map has at least one terrain tile");
        first.accent = if first.accent.to_bits() == 0.25_f32.to_bits() {
            0.75
        } else {
            0.25
        };
        let changed_terrain = TerrainLayer::from_tiles(width, height, cell_size, changed_tiles)
            .expect("changed snapshot terrain");

        let artifact = |terrain: TerrainLayer, changed: bool| {
            let mut hydrology_tiles = vec![
                HydrologyTile {
                    permeability: 0.4,
                    runoff_bias: 0.2,
                    basin_rank: 0.5,
                    channel_priority: 0.3,
                    swim_cost: 0.6,
                };
                cell_count
            ];
            let mut water_depth = vec![0.0; cell_count];
            if changed {
                hydrology_tiles[0].permeability = 0.8;
                water_depth[0] = 0.125;
            }
            MapArtifact::new(
                terrain,
                None,
                None,
                Some(
                    HydrologyTileLayer::new(width, height, hydrology_tiles)
                        .expect("snapshot hydrology tiles"),
                ),
                Some(
                    HydrologyField::new(
                        width,
                        height,
                        vec![HydrologyFlowDirection::None; cell_count],
                        vec![1.0; cell_count],
                        vec![0.5; cell_count],
                        vec![0; cell_count],
                        water_depth,
                    )
                    .expect("snapshot hydrology field"),
                ),
                MapArtifactMetadata {
                    generator: MapGeneratorKind::RuleBased,
                    tileset_id: if changed {
                        "snapshot-layer-b"
                    } else {
                        "snapshot-layer-a"
                    }
                    .to_owned(),
                    tileset_hash: u64::from(changed),
                    seed: 0x5a4f_4d41 + u64::from(changed),
                    width,
                    height,
                    attempt_count: 1,
                    succeeded_on: 1,
                    generated_at_epoch_ms: 0,
                },
            )
            .expect("snapshot map artifact")
        };

        let without_hydrology = MapArtifact::new(
            changed_terrain.clone(),
            None,
            None,
            None,
            None,
            MapArtifactMetadata {
                generator: MapGeneratorKind::RuleBased,
                tileset_id: "snapshot-layer-no-hydrology".to_owned(),
                tileset_hash: 2,
                seed: 0x5a4f_4d43,
                width,
                height,
                attempt_count: 1,
                succeeded_on: 1,
                generated_at_epoch_ms: 0,
            },
        )
        .expect("snapshot map without hydrology");

        (
            artifact(base_terrain, false),
            artifact(changed_terrain, true),
            without_hydrology,
        )
    }

    fn options(paused: bool) -> HostCoreOptions {
        HostCoreOptions {
            initial_playback: PlaybackSnapshot {
                paused,
                speed_multiplier: 1.0,
            },
            command_capacity: 32,
            archived_command_capacity: DEFAULT_ARCHIVED_COMMAND_CAPACITY,
            tick_period_nanos: 10,
            max_automatic_steps_per_drive: 4,
            snapshot_interval_ticks: 1,
            protocol_event_capacity: 256,
            scientific_event_capacity: 64,
            genesis_origin_capacity: 16_384,
            volatile_event_history_capacity: 512,
            capture_agent_visuals: false,
            trace_history_capacity: 0,
            stop_at_tick: None,
        }
    }

    #[test]
    fn genesis_origins_retain_real_seed_and_tick_zero_spawn_without_changing_tick_deltas() {
        let mut world = world(0);
        let founder = world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .expect("actual seeded founder");
        let founder_uid = world.agent_uid(founder).expect("actual founder UID");
        let mut core = HostCore::new(HostSessionId::new(0x4745_4e45), world, options(true))
            .expect("real genesis owner");
        let hub = core.event_hub();
        let held_initial = hub.genesis_origins();
        let mut port = core.local_port();
        submit(
            &mut port,
            1,
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.75,
            },
        );
        core.drive(ManualInstant::from_nanos(0))
            .expect("real tick-zero command boundary");
        let actual_origins = core
            .world
            .genesis_origin_records()
            .expect("actual canonical pending origins")
            .to_vec();
        assert_eq!(actual_origins.len(), 2);
        assert_eq!(actual_origins[0].agent_uid, founder_uid);
        assert_eq!(
            actual_origins[0].origin,
            scriptbots_core::BirthOrigin::Seeded
        );
        assert_eq!(
            actual_origins[1].origin,
            scriptbots_core::BirthOrigin::Injected
        );
        assert_ne!(actual_origins[0].agent_uid, actual_origins[1].agent_uid);
        assert!(matches!(
            held_initial.as_ref(),
            crate::GenesisOrigins::Open { origins }
                if origins.len() == 1 && origins[0].agent_uid == founder_uid
        ));
        assert!(matches!(
            hub.genesis_origins().as_ref(),
            crate::GenesisOrigins::Open { origins }
                if origins.as_ref() == &actual_origins
        ));
        assert_eq!(core.world_tick(), Tick::zero());
        assert_eq!(hub.published_total(), 0);
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(1))
            .expect("first actual step");
        let digest = core.scientific_digest_v1().expect("owner science digest");
        assert!(matches!(
            hub.genesis_origins().as_ref(),
            crate::GenesisOrigins::Sealed { origins }
                if origins.as_ref() == &actual_origins
        ));
        assert_eq!(hub.published_total(), 1);
        let crate::EventPoll::Contiguous(page) = hub
            .poll(crate::EventCursor::beginning(core.session_id), 1)
            .expect("actual first scientific event")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires retained canonical tick one.
            panic!("first scientific event must remain contiguous");
        };
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].event.tick, Tick(1));
        assert_eq!(page.events[0].event.boundary.births(), []);
        assert_eq!(page.events[0].event.boundary.summary().births, 0);
        assert_eq!(
            core.scientific_digest_v1().expect("owner science digest"),
            digest
        );
    }

    fn checkpoint_lifecycle_events(
        core: &HostCore,
    ) -> (VolatileHostCheckpointV1, crate::EventPage) {
        let mut client = crate::HostClient::new(core.local_port());
        let mut cursor = client.event_cursor();
        let crate::EventPoll::Contiguous(page) = client.read_events(&mut cursor, 64).unwrap()
        else {
            panic!("actual lifecycle events must remain readable");
        };
        assert_eq!(cursor.last_seen(), page.latest);
        let digest = core.scientific_digest_v1().unwrap();
        let checkpoint = core.capture_volatile_host_checkpoint_v1().unwrap();
        let decoded = VolatileHostCheckpointV1::decode(&checkpoint.encode().unwrap()).unwrap();
        let world = decoded
            .host_checkpoint()
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let restored = HostCore::restore_volatile_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            None,
            ManualInstant::from_nanos(100),
        )
        .unwrap();
        assert_eq!(core.scientific_digest_v1().unwrap(), digest);
        assert_eq!(restored.scientific_digest_v1().unwrap(), digest);
        let mut restored_client = crate::HostClient::new(restored.local_port());
        let mut restored_cursor = restored_client.event_cursor();
        assert_eq!(
            restored_client
                .read_events(&mut restored_cursor, 64)
                .unwrap(),
            crate::EventPoll::Contiguous(page.clone())
        );
        assert_eq!(restored_cursor, cursor);
        (decoded, page)
    }

    fn assert_lifecycle_timestamp_refusals(
        checkpoint: &VolatileHostCheckpointV1,
        page: &crate::EventPage,
        births: bool,
    ) {
        for defect in ["stale", "future", "natural", "genesis"] {
            let mut changed = page.clone();
            let entry = changed
                .events
                .iter_mut()
                .find(|entry| {
                    let boundary = entry.event.boundary.as_ref();
                    if births {
                        !boundary.births.is_empty()
                    } else {
                        !boundary.deaths.is_empty()
                    }
                })
                .unwrap();
            let event = Arc::make_mut(&mut entry.event);
            let tick = event.tick;
            let boundary = Arc::make_mut(&mut event.boundary);
            if births {
                let record = &mut boundary.births[0];
                match defect {
                    "stale" => record.tick = Tick(tick.0 - 2),
                    "future" => record.tick = tick.next(),
                    "natural" => record.origin = scriptbots_core::BirthOrigin::Born,
                    "genesis" => record.origin = scriptbots_core::BirthOrigin::Seeded,
                    _ => unreachable!(),
                }
            } else {
                let record = &mut boundary.deaths[0];
                match defect {
                    "stale" => record.tick = Tick(tick.0 - 2),
                    "future" => record.tick = tick.next(),
                    "natural" => record.cause = scriptbots_core::DeathCause::Starvation,
                    "genesis" => record.tick = Tick::zero(),
                    _ => unreachable!(),
                }
            }
            let cursor = crate::EventCursor::beginning(page.session_id);
            assert!(
                crate::validate_event_page(cursor, &changed, 64).is_err(),
                "{defect}"
            );
            let host = checkpoint.host_checkpoint();
            let mut events = host.state.events.clone();
            events.entries.clone_from(&changed.events);
            assert!(
                events
                    .validate(
                        host.journal_cut(),
                        host.tick(),
                        host.state.options.scientific_event_capacity,
                        host.state.options.genesis_origin_capacity,
                    )
                    .is_err(),
                "{defect}"
            );
        }
    }

    #[test]
    fn between_step_arrivals_survive_host_checkpoint_and_event_reads() {
        let mut config = continuation_world().config().clone();
        config.persistence_interval = 0;
        let mut core = HostCore::new(
            HostSessionId::new(0x4152_5249),
            WorldState::new(config).unwrap(),
            options(true),
        )
        .unwrap();
        for (id, command) in [
            (1, HostCommand::Step),
            (
                2,
                HostCommand::SpawnAgent {
                    herbivore_tendency: 0.5,
                },
            ),
            (3, HostCommand::Step),
        ] {
            settle_continuation_command(&mut core, envelope(id, command), 0);
        }
        let (checkpoint, page) = checkpoint_lifecycle_events(&core);
        assert_eq!(core.world_tick(), Tick(2));
        assert_eq!(page.events.len(), 2);
        let boundary = page.events[1].event.boundary.as_ref();
        assert_eq!(boundary.births.len(), 1);
        assert_eq!(
            boundary.births[0].origin,
            scriptbots_core::BirthOrigin::Injected
        );
        assert_eq!(boundary.births[0].tick, Tick(1));
        assert_eq!(boundary.summary.births, 0);
        assert_lifecycle_timestamp_refusals(&checkpoint, &page, true);
    }

    #[test]
    fn map_culling_events_survive_host_checkpoint_and_event_reads() {
        let (mut core, artifact) = map_culling_owner(3);
        for (id, command) in [
            (1, HostCommand::Step),
            (
                2,
                HostCommand::ApplyMap {
                    artifact: Box::new(artifact),
                    existing_agent_policy: scriptbots_core::ExistingAgentPolicy::CullIncompatible,
                },
            ),
            (3, HostCommand::Step),
            (4, HostCommand::Step),
        ] {
            settle_continuation_command(&mut core, envelope(id, command), 0);
        }
        let (checkpoint, page) = checkpoint_lifecycle_events(&core);
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(page.events.len(), 3);
        let boundary = page.events[1].event.boundary.as_ref();
        assert_eq!(boundary.deaths.len(), 3);
        assert!(boundary.deaths.iter().all(|record| {
            record.tick == Tick(1) && record.cause == scriptbots_core::DeathCause::MapIncompatible
        }));
        assert_eq!(boundary.summary.deaths, 0);
        assert_eq!(
            page.events[2].event.boundary.deaths,
            [] as [scriptbots_core::DeathRecord; 0]
        );
        assert_lifecycle_timestamp_refusals(&checkpoint, &page, false);
    }

    fn host(paused: bool) -> (HostCore, LocalHostPort) {
        let core = HostCore::new(HostSessionId::new(7), world(0), options(paused))
            .expect("host construction");
        let port = core.local_port();
        (core, port)
    }

    fn envelope(id: u128, command: HostCommand) -> CommandEnvelope {
        CommandEnvelope::new(CommandId::new(id), command)
    }

    fn submit(port: &mut LocalHostPort, id: u128, command: HostCommand) -> CommandStatus {
        port.submit(envelope(id, command))
            .expect("local submission")
    }

    fn status(port: &mut LocalHostPort, id: u128) -> CommandStatus {
        port.command_status(CommandId::new(id))
            .expect("status lookup")
            .expect("status retained")
    }

    fn applied(status: &CommandStatus) -> AppliedCommand {
        match status.application() {
            ApplicationState::Applied(applied) => *applied,
            // ubs:ignore[rust.ownership.panic-macro] — test helper requires real application.
            application => panic!("expected applied status, got {application:?}"),
        }
    }

    struct FailingSenseProvider {
        malformed: bool,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl scriptbots_core::sense_fixed::SenseProvider for FailingSenseProvider {
        fn compute_accumulators(
            &mut self,
            _world: &WorldState,
            _handles: &[scriptbots_core::AgentId],
        ) -> Result<
            Vec<scriptbots_core::sense_fixed::SenseAccum>,
            scriptbots_core::sense_fixed::SenseProviderError,
        > {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.malformed {
                Ok(Vec::new())
            } else {
                Err(scriptbots_core::sense_fixed::SenseProviderError::Execution(
                    "injected sensing failure".to_owned(),
                ))
            }
        }
    }

    fn sensing_failure_world() -> WorldState {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            rng_seed: Some(0x5e45_ef01),
            persistence_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            aging_energy_penalty_rate: 0.0,
            closed: false,
            ..ScriptBotsConfig::default()
        })
        .expect("bounded sensing fixture");
        world
            .try_spawn_agent(AgentData::default())
            .expect("real founder");
        world
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner journey verifies incomplete sensing, retained publication and ordered failed-shutdown evidence"
    )]
    fn sensing_fault_preserves_completed_publication_and_original_shutdown_diagnosis() {
        for explicit_step in [false, true] {
            for malformed in [false, true] {
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let mut configured = options(explicit_step);
                configured.capture_agent_visuals = true;
                configured.trace_history_capacity = 2;
                configured.snapshot_interval_ticks = 4;
                let mut core = HostCore::new(
                    HostSessionId::new(0x5e45),
                    sensing_failure_world(),
                    configured,
                )
                .expect("actual owner");
                let mut port = core.local_port();
                core.drive(ManualInstant::from_nanos(0)).unwrap();
                if explicit_step {
                    submit(&mut port, 1, HostCommand::Step);
                }
                assert_eq!(
                    core.drive(ManualInstant::from_nanos(10))
                        .unwrap()
                        .scientific_steps,
                    1
                );
                core.drive(ManualInstant::from_nanos(10)).unwrap();
                let previous = core.latest_snapshot();
                let completed_tick = core.world_tick();
                let completed_revision = core.revisions.scientific;
                let events_before = core.events.published_total();
                let traces_before = core.step_traces.clone();
                assert_eq!(traces_before.len(), 1);
                if !explicit_step {
                    assert!(
                        previous.world.tick < completed_tick.0,
                        "exercise a publication older than the last complete tick"
                    );
                }
                core.world
                    .enqueue_intervention(scriptbots_core::Intervention::SetClosedWorld {
                        closed: true,
                    })
                    .unwrap();
                core.world
                    .set_sense_provider(Box::new(FailingSenseProvider {
                        malformed,
                        calls: Arc::clone(&calls),
                    }));
                if explicit_step {
                    submit(&mut port, 2, HostCommand::Step);
                }
                let failed = core.drive(ManualInstant::from_nanos(20)).unwrap();
                assert_eq!(failed.scientific_steps, 0);
                assert_eq!(failed.events_published, 0);
                assert_eq!(core.world_tick(), completed_tick);
                assert_eq!(core.revisions.scientific, completed_revision);
                assert_eq!(core.events.published_total(), events_before);
                assert_eq!(core.step_traces, traces_before);
                assert!(
                    core.world.is_closed(),
                    "the attempted transition really mutated state"
                );
                assert!(!previous.config.closed);
                assert!(core.world.has_sense_provider());
                if explicit_step {
                    assert!(matches!(
                        status(&mut port, 2).application(),
                        ApplicationState::Failed(failure) if failure.code == "world_step"
                    ));
                }
                let fault = core.health().clone();
                assert!(matches!(
                    &fault,
                    HostHealth::Faulted(HostFault::Scientific { code, .. })
                        if code == "world_step"
                ));
                let snapshot = core.latest_snapshot();
                assert!(snapshot.revision > previous.revision);
                assert_eq!(snapshot.world, previous.world);
                assert_eq!(snapshot.revisions.scientific, previous.revisions.scientific);
                assert_eq!(snapshot.revisions.config, previous.revisions.config);
                assert_eq!(snapshot.completed_summary, previous.completed_summary);
                assert_eq!(snapshot.health, fault);
                assert!(snapshot.playback.paused);
                assert!(Arc::ptr_eq(&snapshot.config, &previous.config));
                assert!(Arc::ptr_eq(&snapshot.layers.food, &previous.layers.food));
                assert!(Arc::ptr_eq(
                    &snapshot.layers.terrain,
                    &previous.layers.terrain
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.agent_visuals,
                    &previous.agent_visuals
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.agent_selection,
                    &previous.agent_selection
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.summary_history,
                    &previous.summary_history
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.applied_interventions,
                    &previous.applied_interventions
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.narrative_events,
                    &previous.narrative_events
                ));
                assert!(Arc::ptr_eq(
                    &snapshot.visual_events,
                    &previous.visual_events
                ));
                assert_eq!(
                    snapshot.build.newly_allocated_capacity_bytes,
                    snapshot.world.agents.capacity() * size_of::<DynamicAgentSnapshot>()
                );
                assert_eq!(snapshot.build.bulk_allocations, 1);
                assert!(core.capture_checkpoint_v1().is_err());
                assert!(core.capture_host_checkpoint_v1().is_err());
                assert!(core.scientific_digest_v1().is_err());
                assert_eq!(
                    core.drive(ManualInstant::from_nanos(21))
                        .unwrap()
                        .snapshots_published,
                    0,
                    "partial closure changes must not force repeated fault publications"
                );
                submit(
                    &mut port,
                    3,
                    HostCommand::UpdateSelection(SelectionUpdate {
                        mode: SelectionMode::Replace,
                        agent_ids: vec![previous.world.agents[0].id],
                        state: SelectionState::Selected,
                    }),
                );
                core.drive(ManualInstant::from_nanos(22)).unwrap();
                assert!(matches!(
                    status(&mut port, 3).application(),
                    ApplicationState::Failed(failure) if failure.code == "science_blocked"
                ));
                let shutdown = core.request_shutdown().unwrap();
                core.drive(ManualInstant::from_nanos(23)).unwrap();
                assert!(matches!(
                    port.command_status(shutdown.command_id())
                        .unwrap()
                        .unwrap()
                        .application(),
                    ApplicationState::Failed(failure) if failure.code == "shutdown_finalization"
                ));
                assert_eq!(core.health(), &fault);
                assert_eq!(core.latest_snapshot().health, fault);
                assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
                assert_eq!(core.latest_snapshot().world, previous.world);
                core.drive(ManualInstant::from_nanos(24)).unwrap();
                assert!(matches!(
                    port.command_status(shutdown.command_id())
                        .unwrap()
                        .unwrap()
                        .journal(),
                    JournalState::CommittedVolatile
                ));
                assert!(core.inflight_journal.is_empty());
                assert!(!core.persistence.has_pending_batch());
                assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
                assert_eq!(core.events.published_total(), events_before);
                assert_eq!(core.step_traces, traces_before);
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            }
        }
    }

    #[test]
    fn sensing_fault_refuses_live_inspections_at_the_previous_completed_tick() {
        for malformed in [false, true] {
            let mut core = HostCore::new(
                HostSessionId::new(0x5e47),
                sensing_failure_world(),
                options(true),
            )
            .expect("actual inspector owner");
            let mut port = core.local_port();
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            submit(&mut port, 1, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(10)).unwrap();
            core.drive(ManualInstant::from_nanos(10)).unwrap();
            let completed = core.latest_snapshot();
            let uid = completed.world.agents[0].uid;
            let request = BrainProjectionRequest::focused(
                ProjectionClientId::new(1),
                ProjectionRequestRevision::new(1),
                uid,
            );
            assert!(core.inspect_agent_basic(uid).unwrap().is_some());
            assert!(core.inspect_agent(uid, 1).unwrap().is_some());
            assert!(core.inspect_brains(&request).is_ok());
            assert!(core.inspect_brain_activity(uid).is_ok());
            assert!(core.inspect_genome_page(uid, 0, 0).is_ok());
            assert_eq!(
                core.debug_agents(AgentDebugQuery::default()).unwrap().len(),
                1
            );

            core.world
                .enqueue_intervention(scriptbots_core::Intervention::SetClosedWorld {
                    closed: true,
                })
                .unwrap();
            core.world
                .set_sense_provider(Box::new(FailingSenseProvider {
                    malformed,
                    calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                }));
            submit(&mut port, 2, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(20)).unwrap();
            let fault = core.world.scientific_fault().cloned().unwrap();
            assert_eq!(core.world_tick().0, completed.world.tick);
            assert_eq!(core.revisions.scientific, completed.revisions.scientific);
            assert!(core.with_world(WorldState::is_closed));
            assert!(!completed.config.closed);

            assert!(matches!(
                core.inspect_agent_basic(uid),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
            assert!(matches!(
                core.inspect_agent(uid, 1),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
            assert!(matches!(
                core.inspect_agent_with_attribution(uid, Some(1), 0, false),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
            assert!(matches!(
                core.inspect_brains(&request),
                Err(BrainInspectionError::IncompleteScientificStep { detail })
                    if detail == fault.to_string()
            ));
            assert!(matches!(
                core.inspect_brain_activity(uid),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
            assert!(matches!(
                core.inspect_genome_page(uid, 0, 0),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
            for query in [
                AgentDebugQuery::default(),
                AgentDebugQuery {
                    ids: Some(Vec::new()),
                    ..AgentDebugQuery::default()
                },
                AgentDebugQuery {
                    limit: Some(0),
                    ..AgentDebugQuery::default()
                },
                AgentDebugQuery {
                    ids: Some(vec![u64::MAX]),
                    ..AgentDebugQuery::default()
                },
            ] {
                assert!(matches!(
                    core.debug_agents(query),
                    Err(HostAccessError::ScientificState(error)) if error == fault
                ));
            }
        }
    }

    #[test]
    fn host_construction_refuses_an_incomplete_sensing_transition() {
        let mut world = sensing_failure_world();
        world.set_sense_provider(Box::new(FailingSenseProvider {
            malformed: false,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }));
        assert!(world.step().is_err());
        assert!(matches!(
            HostCore::new(HostSessionId::new(0x5e46), world, options(true)),
            Err(HostCoreBuildError::ScientificState(
                ScientificStateError::SenseProvider { .. }
            ))
        ));
    }

    #[test]
    fn construction_and_first_drive_never_hide_a_warmup_tick() {
        for paused in [false, true] {
            let (mut core, _port) = host(paused);
            let initial = core.latest_snapshot();
            assert_eq!(initial.world.tick, 0);
            assert_eq!(initial.revisions.scientific, ScientificRevision::new(0));
            assert_eq!(initial.playback.paused, paused);

            let receipt = core
                .drive(ManualInstant::from_nanos(1_000))
                .expect("first manual boundary");
            assert_eq!(receipt.scientific_steps, 0);
            assert_eq!(core.world_tick(), Tick(0));
        }
    }

    #[test]
    fn snapshot_hub_keeps_independent_latest_only_cursors_without_a_backlog() {
        let (mut core, mut port) = host(true);
        let hub = core.snapshot_hub();
        let mut fast_a = hub.subscribe();
        let mut fast_b = hub.subscribe();
        let mut stalled = hub.subscribe();

        let initial_a = hub
            .poll_latest(&mut fast_a)
            .expect("first fast poll")
            .expect("initial publication");
        let initial_b = hub
            .poll_latest(&mut fast_b)
            .expect("second fast poll")
            .expect("same initial publication");
        let stalled_initial = hub
            .poll_latest(&mut stalled)
            .expect("stalled initial poll")
            .expect("stalled cursor starts current");
        let dropped_initial = {
            let mut dropped = hub.subscribe();
            hub.poll_latest(&mut dropped)
                .expect("dropped initial poll")
                .expect("dropped cursor starts current")
        };
        assert!(Arc::ptr_eq(&initial_a, &initial_b));
        assert!(Arc::ptr_eq(&initial_a, &stalled_initial));
        let initial_weak = Arc::downgrade(&initial_a);
        drop(initial_a);
        drop(initial_b);
        drop(stalled_initial);
        drop(dropped_initial);

        let mut newest = SnapshotRevision::new(1);
        for sequence in 1_u128..=3 {
            submit(&mut port, sequence, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(
                u64::try_from(sequence).expect("small test sequence"),
            ))
            .expect("explicit step publication");
            let snapshot_a = hub
                .poll_latest(&mut fast_a)
                .expect("fast A poll")
                .expect("fast A sees every publication");
            let snapshot_b = hub
                .poll_latest(&mut fast_b)
                .expect("fast B poll")
                .expect("fast B sees every publication");
            assert!(Arc::ptr_eq(&snapshot_a, &snapshot_b));
            newest = snapshot_a.revision;
        }

        assert!(
            initial_weak.upgrade().is_none(),
            "a scalar stalled cursor must not retain an obsolete snapshot Arc"
        );
        let stalled_latest = hub
            .poll_latest(&mut stalled)
            .expect("stalled latest poll")
            .expect("stalled cursor jumps to newest");
        assert_eq!(stalled_latest.revision, newest);
        assert_eq!(stalled.skipped_revisions(), 2);
        assert!(
            hub.poll_latest(&mut stalled)
                .expect("idempotent stalled repoll")
                .is_none()
        );

        let mut reconnecting = hub.resume_after(SnapshotRevision::new(2));
        let reconnected = hub
            .poll_latest(&mut reconnecting)
            .expect("reconnected poll")
            .expect("reconnected cursor receives newest");
        assert_eq!(reconnected.revision, newest);
        assert_eq!(reconnecting.skipped_revisions(), 1);
    }

    #[test]
    fn snapshots_publish_exact_completed_summary_without_persistence_cadence() {
        let mut core = HostCore::new(HostSessionId::new(71), world(3), options(true))
            .expect("host with sparse persistence cadence");
        let mut port = core.local_port();
        assert!(core.latest_snapshot().completed_summary.is_none());

        for tick in 1_u128..=2 {
            submit(&mut port, tick, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(
                u64::try_from(tick).expect("small tick"),
            ))
            .expect("completed explicit step");
            let snapshot = core.latest_snapshot();
            let summary = snapshot
                .completed_summary
                .as_ref()
                .expect("completed summary is retained independently of persistence");
            let expected = core
                .world
                .history()
                .next_back()
                .expect("current summary remains in history");
            assert_eq!(summary, expected);
            assert_eq!(summary.tick, Tick(u64::try_from(tick).expect("small tick")));
            assert_eq!(snapshot.world.tick, summary.tick.0);
            assert_eq!(snapshot.world.summary.agent_count, summary.agent_count);
            assert_eq!(snapshot.world.summary.births, summary.births);
            assert_eq!(snapshot.world.summary.deaths, summary.deaths);
        }
    }

    /// Visual capture is off by default, parallel when on, and charged when on.
    ///
    /// The three facts are asserted together because they are one contract. A
    /// host that published visuals unconditionally would charge every headless
    /// and server run for a payload only a drawing frontend can use; a host that
    /// published them out of step with `world.agents` would hand a renderer one
    /// agent's eyes drawn on another's body; and accounting that omitted the
    /// bytes would report a snapshot as costing what it did before the frontend
    /// attached (`bd-pcfj`).
    #[test]
    fn agent_visuals_are_off_by_default_and_parallel_and_charged_when_enabled() {
        // A populated world on purpose: the default fixture world starts empty,
        // and an empty world would satisfy every assertion below while proving
        // nothing about a payload that is charged per agent.
        let mut headless = HostCore::new(
            HostSessionId::new(77),
            snapshot_measurement_world(8),
            options(true),
        )
        .expect("host without visual capture");
        let quiet = headless.latest_snapshot();
        assert!(
            !quiet.world.agents.is_empty(),
            "the fixture world must have agents, or the gate proves nothing"
        );
        assert!(
            quiet.agent_visuals.is_empty(),
            "visual capture must be off unless a drawing frontend asked for it"
        );
        assert!(
            !quiet.agent_visuals_complete(),
            "a populated world with no visuals must report itself incomplete"
        );
        assert!(quiet.agent_visuals(0).is_none());

        let drawing_options = HostCoreOptions {
            capture_agent_visuals: true,
            ..options(true)
        };
        let mut drawing = HostCore::new(
            HostSessionId::new(78),
            snapshot_measurement_world(8),
            drawing_options,
        )
        .expect("host with visual capture");
        let drawn = drawing.latest_snapshot();
        assert_eq!(
            drawn.agent_visuals.len(),
            drawn.world.agents.len(),
            "visuals must be exactly parallel to the agents they describe"
        );
        assert!(drawn.agent_visuals_complete());
        assert!(drawn.agent_visuals(0).is_some());
        assert!(
            drawn.agent_visuals(drawn.world.agents.len()).is_none(),
            "the accessor must be total rather than panicking past the end"
        );
        assert!(
            drawn.build.total_payload_capacity_bytes > quiet.build.total_payload_capacity_bytes,
            "the visual payload must appear in the byte accounting, not be published for free"
        );

        // The parallel invariant has to survive population change, which is
        // where a stale or separately-cached vector would drift.
        let mut port = drawing.local_port();
        submit(&mut port, 1, HostCommand::Step);
        drawing
            .drive(ManualInstant::from_nanos(1))
            .expect("completed explicit step");
        let stepped = drawing.latest_snapshot();
        assert_eq!(
            stepped.agent_visuals.len(),
            stepped.world.agents.len(),
            "visuals must stay parallel across a tick that births or kills agents"
        );

        // A headless host must not start paying after a tick either.
        let mut quiet_port = headless.local_port();
        submit(&mut quiet_port, 1, HostCommand::Step);
        headless
            .drive(ManualInstant::from_nanos(1))
            .expect("completed explicit step");
        assert!(
            headless.latest_snapshot().agent_visuals.is_empty(),
            "the gate must hold on every publication, not only the first"
        );

        // Selection is NOT gated, and this is the point of the pairing: a
        // headless host still answers "which agents are selected" for REST and
        // MCP. Asserting it on the host whose visuals are off is what would
        // catch someone folding selection into the drawing option.
        let quiet_now = headless.latest_snapshot();
        assert_eq!(
            quiet_now.agent_selection.len(),
            quiet_now.world.agents.len(),
            "selection must be published even with no renderer attached"
        );
        assert_eq!(quiet_now.agent_selection(0), SelectionState::None);
        assert_eq!(
            quiet_now.agent_selection(quiet_now.world.agents.len()),
            SelectionState::None,
            "an out-of-range read is unselected, not a panic"
        );
    }

    /// A selection command reaches the snapshot, and only the named agent.
    ///
    /// This is the round trip the cutover depends on: after `HostCore` owns the
    /// world, a frontend submits `UpdateSelection` and can only learn the result
    /// by reading it back from a published snapshot. A host that applied the
    /// command but never republished selection would leave every client showing
    /// a stale highlight with no way to notice.
    #[test]
    fn an_applied_selection_command_is_visible_in_the_next_snapshot() {
        let mut core = HostCore::new(
            HostSessionId::new(79),
            snapshot_measurement_world(4),
            options(true),
        )
        .expect("host for selection round trip");
        let target = core
            .world
            .agents()
            .iter_handles()
            .next()
            .expect("fixture world has agents")
            .raw();
        assert!(
            core.latest_snapshot()
                .agent_selection
                .iter()
                .all(|state| *state == SelectionState::None),
            "nothing is selected before the command"
        );

        let mut port = core.local_port();
        submit(
            &mut port,
            1,
            HostCommand::UpdateSelection(SelectionUpdate {
                mode: SelectionMode::Replace,
                agent_ids: vec![target],
                state: SelectionState::Selected,
            }),
        );
        core.drive(ManualInstant::from_nanos(1))
            .expect("selection command applied");

        let snapshot = core.latest_snapshot();
        let selected = snapshot
            .agent_selection
            .iter()
            .filter(|state| **state == SelectionState::Selected)
            .count();
        assert_eq!(selected, 1, "exactly the named agent must be selected");
        let index = snapshot
            .world
            .agents
            .iter()
            .position(|agent| agent.id == target)
            .expect("target agent is still in the projection");
        assert_eq!(
            snapshot.agent_selection(index),
            SelectionState::Selected,
            "selection must be parallel to agents, not merely the right count"
        );
    }

    /// The intervention ring reaches the snapshot, and costs nothing when idle.
    ///
    /// The TUI watermarks the snapshot's intervention records on `seq`.
    /// Both halves matter: a ring that never
    /// reached the snapshot would silently stop reporting interventions, and one
    /// republished every tick would copy a growing vector forever for events
    /// that happen a handful of times per run.
    #[test]
    fn the_applied_intervention_ring_is_published_and_pointer_stable_while_idle() {
        let mut core = HostCore::new(HostSessionId::new(80), world(0), options(true))
            .expect("host for intervention publication");
        let first = core.latest_snapshot();
        assert!(
            first.applied_interventions.is_empty(),
            "a fresh world has applied no interventions"
        );

        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(1))
            .expect("completed explicit step");
        let second = core.latest_snapshot();
        assert!(
            Arc::ptr_eq(&first.applied_interventions, &second.applied_interventions),
            "a tick that applied no intervention must reuse the Arc, not rebuild it"
        );

        // Queue a real intervention, then prove the next publication carries its
        // application record. A config update alone does not populate this ring.
        // Reaching past
        // the port here is deliberate: this asserts the SNAPSHOT contract, and
        // routing through a command would test the command path instead.
        let closed = !core.world.is_closed();
        core.world
            .enqueue_intervention(scriptbots_core::Intervention::SetClosedWorld { closed })
            .expect("closed-world intervention queues");
        assert!(core.world.applied_interventions().is_empty());

        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(2))
            .expect("completed second explicit step");
        let third = core.latest_snapshot();
        assert_eq!(
            third.applied_interventions.len(),
            core.world.applied_interventions().len(),
            "the published ring must match the world's ring exactly"
        );
        assert_eq!(third.applied_interventions.len(), 1);
        assert_eq!(core.world.is_closed(), closed);
        assert!(
            !Arc::ptr_eq(&second.applied_interventions, &third.applied_interventions),
            "a new intervention must produce a new payload, not a stale pointer"
        );
        let record = &third.applied_interventions[0];
        assert_eq!(record.tick, Tick(2));
        assert_eq!(record.kind, "set_closed_world");
        assert!(!record.expired);
        assert_eq!(
            record.seq,
            latest_intervention_seq(&core.world),
            "the published ring must be current, not one intervention behind"
        );

        submit(&mut port, 3, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(3))
            .expect("completed step after intervention");
        let fourth = core.latest_snapshot();
        assert!(
            Arc::ptr_eq(&third.applied_interventions, &fourth.applied_interventions),
            "an unchanged non-empty ring must also reuse its payload"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner journey checks queued and applied closure, sparse cadence, cache reuse and publication purity"
    )]
    fn queued_closure_publishes_its_actual_tick_without_config_revision_or_audit_changes() {
        let world = WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            rng_seed: Some(0x00c1_05ed),
            persistence_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            closed: false,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let mut configured = options(false);
        configured.snapshot_interval_ticks = 3;
        let mut core = HostCore::new(HostSessionId::new(81), world, configured).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let initial = core.latest_snapshot();
        let initial_config_revision = core.world.config_revision();

        for (sequence, closed) in [(1_u64, true), (2, false)] {
            let start = (sequence - 1) * 40;
            let before = core.latest_snapshot();
            assert_ne!(before.config.closed, closed);
            settle_continuation_command(
                &mut core,
                CommandEnvelope::new(
                    CommandId::new(u128::from(sequence)),
                    HostCommand::Intervention(Box::new(scriptbots_core::InterventionCommand::new(
                        scriptbots_core::Intervention::SetClosedWorld { closed },
                        scriptbots_core::InterventionSurface::Script,
                        "closure-publication",
                    ))),
                ),
                start + 1,
            );
            let queued = core.latest_snapshot();
            assert_eq!(queued.world.tick, before.world.tick);
            assert_eq!(queued.config.closed, before.config.closed);
            assert_eq!(core.world.is_closed(), before.config.closed);
            assert!(Arc::ptr_eq(&queued.config, &before.config));
            assert!(Arc::ptr_eq(&queued.config_audit, &before.config_audit));

            let receipt = core.drive(ManualInstant::from_nanos(start + 10)).unwrap();
            assert_eq!(receipt.scientific_steps, 1);
            assert_eq!(
                receipt.snapshots_published, 1,
                "an actual closure effect must publish before the three-tick science cadence"
            );
            let applied = core.latest_snapshot();
            assert_eq!(applied.world.tick, before.world.tick + 1);
            assert_eq!(applied.config.closed, closed);
            assert_eq!(applied.world.world.closed, closed);
            assert_eq!(core.world.is_closed(), closed);
            assert_eq!(applied.revisions.control, queued.revisions.control);
            assert_eq!(applied.revisions.config, queued.revisions.config);
            assert_eq!(
                applied.revisions.scientific,
                queued.revisions.scientific.checked_next().unwrap()
            );
            assert!(!Arc::ptr_eq(&applied.config, &queued.config));
            assert!(Arc::ptr_eq(&applied.config_audit, &queued.config_audit));
            assert_eq!(core.world.config_revision(), initial_config_revision);
            assert_eq!(core.world.config_audit(), initial.config_audit.as_slice());
            assert_eq!(
                before.config.closed, !closed,
                "older publications stay immutable"
            );

            let digest = core.scientific_digest_v1().unwrap();
            let revisions = core.revisions;
            let journal = core.next_journal_sequence;
            core.publish_snapshot().unwrap();
            assert_eq!(core.scientific_digest_v1().unwrap(), digest);
            assert_eq!(core.revisions, revisions);
            assert_eq!(core.next_journal_sequence, journal);
            assert_eq!(core.world.config_revision(), initial_config_revision);
            assert_eq!(core.world.config_audit(), initial.config_audit.as_slice());
            assert!(Arc::ptr_eq(&core.latest_snapshot().config, &applied.config));

            // Settle the actual volatile tick receipt without advancing time. The full
            // owner artifact requires its published config to equal the captured world.
            core.drive(ManualInstant::from_nanos(start + 10)).unwrap();
            let checkpoint = core.capture_host_checkpoint_v1().unwrap();
            assert_eq!(checkpoint.config().closed, closed);
            assert_eq!(checkpoint.config_revision(), initial.revisions.config);
            for offset in [20_u64, 30, 40] {
                let receipt = core
                    .drive(ManualInstant::from_nanos(start + offset))
                    .unwrap();
                assert_eq!(receipt.scientific_steps, 1);
                assert_eq!(receipt.snapshots_published, usize::from(offset == 40));
                let ordinary = core.latest_snapshot();
                assert!(Arc::ptr_eq(&ordinary.config, &applied.config));
                assert!(Arc::ptr_eq(&ordinary.config_audit, &applied.config_audit));
                assert_eq!(ordinary.config.closed, closed);
            }
        }
    }

    #[test]
    fn narrative_publications_follow_real_events_and_reuse_unchanged_nonempty_rings() {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            closed: true,
            population_spawn_interval: 0,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            spike_damage: 0.0,
            spike_energy_cost: 0.0,
            reproduction_energy_threshold: f32::MAX,
            persistence_interval: 0,
            rng_seed: Some(0x16_020_901),
            ..ScriptBotsConfig::default()
        })
        .expect("narrative publication world");
        for _ in 0..12 {
            world
                .try_spawn_agent(AgentData {
                    health: 2.0,
                    ..AgentData::default()
                })
                .expect("seed narrative population");
        }
        let mut core =
            HostCore::new(HostSessionId::new(81), world, options(true)).expect("narrative owner");
        let mut port = core.local_port();
        let mut previous = core.latest_snapshot();
        assert!(previous.narrative_events.is_empty());
        let mut observed_event_publication = false;
        let mut observed_nonempty_reuse = false;
        for tick in 1_u64..=240 {
            if tick == 97 {
                core.world
                    .enqueue_intervention(scriptbots_core::Intervention::Meteor {
                        region: scriptbots_core::Region::All,
                        lethality: 10.0,
                        scorch: 0.0,
                    })
                    .expect("queue actual extinction intervention");
            }
            submit(&mut port, u128::from(tick), HostCommand::Step);
            core.drive(ManualInstant::from_nanos(tick))
                .expect("narrative owner step");
            let current = core.latest_snapshot();
            assert_eq!(current.world.tick, tick);
            let expected: Vec<_> = core.world.narrative_events().iter().cloned().collect();
            assert_eq!(*current.narrative_events, expected);
            assert_eq!(
                current.narrative_dropped_events,
                core.world.narrative_dropped_events()
            );
            if previous.narrative_events != current.narrative_events {
                assert!(!Arc::ptr_eq(
                    &previous.narrative_events,
                    &current.narrative_events
                ));
                observed_event_publication = true;
            } else if !current.narrative_events.is_empty() {
                assert!(Arc::ptr_eq(
                    &previous.narrative_events,
                    &current.narrative_events
                ));
                observed_nonempty_reuse = true;
            }
            previous = current;
        }
        assert!(observed_event_publication, "the world must emit an event");
        assert!(
            observed_nonempty_reuse,
            "the trace must exercise reuse after at least one event"
        );
    }

    #[test]
    fn construction_preserves_an_existing_current_tick_summary_exactly() {
        let mut prestepped = world(0);
        prestepped.step().expect("pre-host scientific tick");
        let expected = prestepped
            .history()
            .next_back()
            .expect("pre-host summary")
            .clone();

        let core = HostCore::new(HostSessionId::new(76), prestepped, options(true))
            .expect("host from prestepped world");
        let initial = core.latest_snapshot();
        assert_eq!(initial.world.tick, expected.tick.0);
        assert_eq!(initial.completed_summary.as_ref(), Some(&expected));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one acceptance scenario makes every terrain, food, and hydrology Arc/revision transition explicit"
    )]
    fn layer_arcs_and_revisions_change_together_on_exact_content_bits() {
        let mut config = ScriptBotsConfig {
            rng_seed: Some(0x051a_71c5),
            initial_food: 0.5,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        };
        let world = WorldState::new(config.clone()).expect("layer test world");
        let (base_map, changed_map, map_without_hydrology) = snapshot_map_artifacts(&world);
        let mut core =
            HostCore::new(HostSessionId::new(72), world, options(true)).expect("layer test host");
        let mut port = core.local_port();
        let initial = core.latest_snapshot();
        assert!(initial.layers.hydrology.is_none());
        assert_eq!(initial.layers.revisions.hydrology, LayerRevision::new(0));

        submit(&mut port, 1, HostCommand::Pause);
        core.drive(ManualInstant::from_nanos(1))
            .expect("control-only publication");
        let control_only = core.latest_snapshot();
        assert!(Arc::ptr_eq(
            &initial.layers.terrain,
            &control_only.layers.terrain
        ));
        assert!(Arc::ptr_eq(&initial.layers.food, &control_only.layers.food));
        assert_eq!(initial.layers.revisions, control_only.layers.revisions);
        assert_eq!(control_only.build.bulk_allocations, 0);

        core.world
            .apply_map_artifact(&base_map)
            .expect("install initial hydrology");
        core.publish_snapshot().expect("hydrology-add publication");
        let hydrology_added = core.latest_snapshot();
        assert!(Arc::ptr_eq(
            &control_only.layers.terrain,
            &hydrology_added.layers.terrain
        ));
        assert!(Arc::ptr_eq(
            &control_only.layers.food,
            &hydrology_added.layers.food
        ));
        assert_eq!(
            hydrology_added.layers.revisions.terrain,
            control_only.layers.revisions.terrain
        );
        assert_eq!(
            hydrology_added.layers.revisions.food,
            control_only.layers.revisions.food
        );
        assert_eq!(
            hydrology_added.layers.revisions.hydrology,
            control_only
                .layers
                .revisions
                .hydrology
                .checked_next()
                .expect("hydrology-add revision headroom")
        );
        let initial_hydrology = hydrology_added
            .layers
            .hydrology
            .as_ref()
            .expect("hydrology payload added");

        config.food_max = 0.25;
        config.initial_food = 0.25;
        config.food_respawn_amount = 0.25;
        submit(&mut port, 2, HostCommand::UpdateConfig(Box::new(config)));
        core.drive(ManualInstant::from_nanos(2))
            .expect("food-changing configuration publication");
        let food_changed = core.latest_snapshot();
        assert!(Arc::ptr_eq(
            &hydrology_added.layers.terrain,
            &food_changed.layers.terrain
        ));
        assert_eq!(
            hydrology_added.layers.revisions.terrain,
            food_changed.layers.revisions.terrain
        );
        assert!(!Arc::ptr_eq(
            &hydrology_added.layers.food,
            &food_changed.layers.food
        ));
        assert!(Arc::ptr_eq(
            initial_hydrology,
            food_changed
                .layers
                .hydrology
                .as_ref()
                .expect("food-only change retains hydrology")
        ));
        assert_eq!(
            food_changed.layers.revisions.food,
            hydrology_added
                .layers
                .revisions
                .food
                .checked_next()
                .expect("food revision headroom")
        );
        assert_eq!(food_changed.build.bulk_allocations, 1);
        assert!(food_changed.build.newly_allocated_capacity_bytes > 0);
        assert!(food_changed.build.reused_layer_capacity_bytes > 0);
        assert!(!same_f32_slice(&[0.0], &[-0.0]));

        core.world
            .apply_map_artifact(&changed_map)
            .expect("change terrain and hydrology");
        core.publish_snapshot()
            .expect("terrain and hydrology publication");
        let terrain_and_hydrology_changed = core.latest_snapshot();
        assert!(!Arc::ptr_eq(
            &food_changed.layers.terrain,
            &terrain_and_hydrology_changed.layers.terrain
        ));
        assert!(Arc::ptr_eq(
            &food_changed.layers.food,
            &terrain_and_hydrology_changed.layers.food
        ));
        assert!(!Arc::ptr_eq(
            food_changed
                .layers
                .hydrology
                .as_ref()
                .expect("old hydrology"),
            terrain_and_hydrology_changed
                .layers
                .hydrology
                .as_ref()
                .expect("changed hydrology")
        ));
        let changed_hydrology = terrain_and_hydrology_changed
            .layers
            .hydrology
            .as_ref()
            .expect("changed hydrology payload");
        assert_eq!(
            changed_hydrology.tiles[0].permeability.to_bits(),
            0.8_f32.to_bits()
        );
        assert_eq!(
            changed_hydrology.water_depth[0].to_bits(),
            0.125_f32.to_bits()
        );
        assert_eq!(
            terrain_and_hydrology_changed.layers.revisions.terrain,
            food_changed
                .layers
                .revisions
                .terrain
                .checked_next()
                .expect("terrain revision headroom")
        );
        assert_eq!(
            terrain_and_hydrology_changed.layers.revisions.hydrology,
            food_changed
                .layers
                .revisions
                .hydrology
                .checked_next()
                .expect("hydrology revision headroom")
        );

        core.world
            .apply_map_artifact(&map_without_hydrology)
            .expect("remove hydrology");
        core.publish_snapshot()
            .expect("hydrology-removal publication");
        let hydrology_removed = core.latest_snapshot();
        assert!(Arc::ptr_eq(
            &terrain_and_hydrology_changed.layers.terrain,
            &hydrology_removed.layers.terrain
        ));
        assert!(Arc::ptr_eq(
            &terrain_and_hydrology_changed.layers.food,
            &hydrology_removed.layers.food
        ));
        assert!(hydrology_removed.layers.hydrology.is_none());
        assert_eq!(
            hydrology_removed.layers.revisions.hydrology,
            terrain_and_hydrology_changed
                .layers
                .revisions
                .hydrology
                .checked_next()
                .expect("hydrology-removal revision headroom")
        );

        let encoded =
            serde_json::to_vec(hydrology_removed.as_ref()).expect("snapshot serialization");
        let decoded: RenderSnapshot =
            serde_json::from_slice(&encoded).expect("snapshot deserialization");
        assert_eq!(decoded, *hydrology_removed);
    }

    #[test]
    fn snapshot_stride_and_subscriber_load_cannot_change_science() {
        let config = ScriptBotsConfig {
            rng_seed: Some(0x5a4f_5707),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        };
        let mut every_options = options(false);
        every_options.snapshot_interval_ticks = 1;
        let mut sparse_options = every_options;
        sparse_options.snapshot_interval_ticks = 3;
        let mut every = HostCore::new(
            HostSessionId::new(73),
            WorldState::new(config.clone()).expect("every world"),
            every_options,
        )
        .expect("every host");
        let mut sparse = HostCore::new(
            HostSessionId::new(74),
            WorldState::new(config).expect("sparse world"),
            sparse_options,
        )
        .expect("sparse host");
        let busy_hub = every.snapshot_hub();
        let mut readers = (0..128).map(|_| busy_hub.subscribe()).collect::<Vec<_>>();
        for reader in &mut readers {
            assert!(
                busy_hub
                    .poll_latest(reader)
                    .expect("initial busy-reader poll")
                    .is_some()
            );
        }

        every
            .drive(ManualInstant::from_nanos(0))
            .expect("every epoch");
        sparse
            .drive(ManualInstant::from_nanos(0))
            .expect("sparse epoch");
        let mut every_publications = 0usize;
        let mut sparse_publications = 0usize;
        for tick in 1_u64..=6 {
            every_publications += every
                .drive(ManualInstant::from_nanos(tick * 10))
                .expect("every cadence drive")
                .snapshots_published;
            for reader in &mut readers {
                let _ = busy_hub
                    .poll_latest(reader)
                    .expect("busy-reader latest poll");
            }
            sparse_publications += sparse
                .drive(ManualInstant::from_nanos(tick * 10))
                .expect("sparse cadence drive")
                .snapshots_published;
            assert_eq!(every.world_tick(), sparse.world_tick());
            assert_eq!(
                every.scientific_digest_v1().expect("every digest"),
                sparse.scientific_digest_v1().expect("sparse digest")
            );
        }
        assert_eq!(every.world_tick(), Tick(6));
        assert_eq!(every_publications, 6);
        assert_eq!(sparse_publications, 2);
    }

    fn projection_matrix_request(client: u16) -> ProjectionRequest {
        let uid = u64::from(client) + 1;
        let next_uid = u64::from((client + 1) % 128) + 1;
        ProjectionRequest {
            client_id: ProjectionClientId::new(u64::from(client) + 1),
            viewport: ProjectionViewport {
                width: 80,
                height: 45,
            },
            camera: ProjectionCamera {
                center: [
                    f32::from(client % 32) * 25.0,
                    f32::from(client / 32) * 200.0,
                ],
                zoom: f32::from(client % 4).mul_add(0.5, 1.0),
            },
            selection: ProjectionSelection {
                focused: Some(AgentUid(uid)),
                selected: vec![AgentUid(next_uid), AgentUid(uid)],
                ..Default::default()
            },
            detail: match client % 3 {
                0 => ProjectionDetail::Minimal,
                1 => ProjectionDetail::Vitals,
                _ => ProjectionDetail::Kinematics,
            },
            chart_window: u32::from(client % 64) + 1,
            chart_points: client % 16 + 1,
            top_k: client % 32 + 1,
            ranking: match client % 4 {
                0 => ProjectionRanking::Energy,
                1 => ProjectionRanking::Health,
                2 => ProjectionRanking::Age,
                _ => ProjectionRanking::Generation,
            },
        }
    }

    #[test]
    fn projection_client_matrix_is_bounded_isolated_and_science_invariant() {
        for agent_count in [1_000, 10_000] {
            let core = HostCore::new(
                HostSessionId::new(76),
                snapshot_measurement_world(agent_count),
                options(true),
            )
            .expect("projection matrix host");
            let source = core.latest_snapshot();
            let source_before = source.as_ref().clone();
            let digest_before = core
                .scientific_digest_v1()
                .expect("projection matrix digest");
            for clients in [0, 1, 32, 128] {
                assert_projection_clients(&source, clients, agent_count);
            }
            assert_eq!(core.latest_snapshot().as_ref(), &source_before);
            assert_eq!(
                core.scientific_digest_v1()
                    .expect("post-projection matrix digest"),
                digest_before
            );
        }
    }

    fn assert_projection_clients(source: &RenderSnapshot, clients: u16, agent_count: usize) {
        let mut broker = ProjectionBroker::with_byte_capacity(16, 8 * 1024 * 1024)
            .expect("bounded projection matrix broker");
        let limits = ProjectionLimits::default();
        let mut first = None;
        for client in 0..clients {
            let request = projection_matrix_request(client);
            let projection = broker
                .project(source, &request, limits)
                .expect("matrix projection");
            let cache_hit = broker
                .project(source, &request, limits)
                .expect("matrix cache hit");
            assert!(Arc::ptr_eq(&projection, &cache_hit));
            assert_eq!(projection.source.snapshot, source.revision);
            assert_eq!(projection.source.host, source.revisions);
            assert_eq!(projection.request.client_id, request.client_id);
            assert_eq!(projection.build.agents_examined, agent_count);
            assert_eq!(projection.cells.len(), 80 * 45);
            assert_eq!(projection.top_agents.len(), usize::from(request.top_k));
            assert_eq!(
                projection.focused_agent.as_ref().map(|agent| agent.uid),
                request.selection.focused
            );
            if client == 0 {
                first = Some((Arc::downgrade(&projection), projection.as_ref().clone()));
            }
        }
        assert_eq!(broker.hits(), u64::from(clients));
        assert_eq!(broker.misses(), u64::from(clients));
        assert_eq!(broker.evictions() + broker.len() as u64, u64::from(clients));
        assert!(broker.len() <= 16.min(usize::from(clients)));
        assert!(broker.retained_output_capacity_bytes() <= broker.byte_capacity());
        if let Some((first_owner, first_projection)) = first {
            assert_eq!(first_owner.upgrade().is_some(), clients == 1);
            let rebuilt = broker
                .project(source, &projection_matrix_request(0), limits)
                .expect("deterministic first-client rebuild");
            assert_eq!(rebuilt.as_ref(), &first_projection);
        }
        let mut refused = projection_matrix_request(0);
        refused.top_k = limits.max_top_k + 1;
        let retained_before = (broker.len(), broker.retained_output_capacity_bytes());
        assert!(matches!(
            broker.project(source, &refused, limits),
            Err(crate::ProjectionError::TopKTooLarge { .. })
        ));
        refused.top_k = 1;
        refused.viewport.width = limits.max_canvas_cells;
        assert!(matches!(
            broker.project(source, &refused, limits),
            Err(crate::ProjectionError::CanvasTooLarge { .. })
        ));
        assert_eq!(
            (broker.len(), broker.retained_output_capacity_bytes()),
            retained_before
        );
    }

    // ---------------------------------------------------------------------
    // bd-emcv: the journaled migration seam
    // ---------------------------------------------------------------------

    const MIGRATION_BRAIN_KIND: &str = "runtime.migration";
    const MIGRATION_BRAIN_DIGEST: u64 = 0x4d49_4752_4154_4501;

    #[derive(Debug, Clone)]
    struct MigrationBrain;

    impl BrainRunner for MigrationBrain {
        fn kind(&self) -> &'static str {
            MIGRATION_BRAIN_KIND
        }

        fn tick(&mut self, _inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
            [0.0; OUTPUT_SIZE]
        }

        fn state_digest(&self) -> Option<u64> {
            Some(MIGRATION_BRAIN_DIGEST)
        }

        fn clone_runner(&self) -> Result<Option<Box<dyn BrainRunner>>, BrainSpawnError> {
            Ok(Some(Box::new(self.clone())))
        }
    }

    /// A migration-seam host with `agents` bound agents, optionally without the
    /// brain family registered — which is how the destination is made to refuse.
    fn migration_host(
        session: u64,
        agents: usize,
        register_family: bool,
    ) -> (HostCore, LocalHostPort) {
        let mut world = world(0);
        if register_family {
            let family = world
                .brain_registry_mut()
                .expect("registry mutable before the first tick")
                .register_with_state_digest(MIGRATION_BRAIN_KIND, MIGRATION_BRAIN_DIGEST, |_rng| {
                    Ok(Box::new(MigrationBrain))
                });
            for _ in 0..agents {
                let id = world
                    .try_spawn_agent(AgentData::default())
                    .expect("seed migration agent");
                assert!(
                    world.bind_agent_brain(id, family).expect("bind"),
                    "the migration family must bind"
                );
            }
        } else {
            for _ in 0..agents {
                world
                    .try_spawn_agent(AgentData::default())
                    .expect("seed migration agent");
            }
        }
        world.step().expect("finalize seeded agent origins");
        let core = HostCore::new(HostSessionId::new(session), world, options(true))
            .expect("migration host construction");
        let port = core.local_port();
        (core, port)
    }

    /// The typed failure code of a completed command, or a readable description
    /// of whatever state it is actually in.
    ///
    /// Returning a string rather than matching-and-panicking keeps the assertion
    /// in the test (where the expected value is visible) and keeps a bare
    /// `panic!` out of the file.
    fn failure_code(status: &CommandStatus) -> String {
        match status.application() {
            ApplicationState::Failed(failure) => failure.code.clone(),
            other => format!("<expected a typed failure, got {other:?}>"),
        }
    }

    fn first_uid(core: &HostCore) -> AgentUid {
        let id = core
            .world
            .agents()
            .iter_handles()
            .next()
            .expect("migration host has a live agent");
        core.world
            .agent_uid(id)
            .expect("live agent has an identity")
    }

    fn assert_migration_journal_committed(core: &mut HostCore, port: &mut LocalHostPort) {
        core.drive(ManualInstant::from_nanos(2))
            .expect("migration journal receipts");
        assert_eq!(
            status(port, 1).journal(),
            &JournalState::CommittedVolatile,
            "the migration must be committed to the journal, not merely applied"
        );
    }

    /// One organism crosses two hosts through the command pipeline, and BOTH
    /// halves are journaled (bd-emcv).
    ///
    /// THE CONSTRAINT THIS DESIGN EXISTS FOR: `HostCommand` is `Clone`,
    /// `PartialEq`, `Serialize` and `Deserialize` — the host clones envelopes to
    /// retry and the journal digests them — while a migrating organism owns a
    /// live `Box<dyn BrainRunner>`, which is none of those. So the organism
    /// cannot be in the command. It travels through the host's outbound/staged
    /// slots instead, and the command that NAMES it is what reaches the journal.
    ///
    /// The alternative was a `with_world_mut` seam, which would have produced a
    /// working migration that no journal ever saw. Population counts would still
    /// balance and the archipelago conservation guard would stay green while the
    /// run silently stopped being replayable.
    ///
    /// What crosses (phenotype, brain, re-derived RNG counters) is proven by
    /// `scriptbots-core`'s migration tests. This proves the SEAM: lifecycle,
    /// revisions, journal commitment, and that the pair population is conserved.
    #[test]
    fn bd_emcv_a_journaled_command_pair_moves_one_organism_between_hosts() {
        let (mut source, mut source_port) = migration_host(0x5011, 2, true);
        let (mut destination, mut destination_port) = migration_host(0x5012, 1, true);

        let departing = first_uid(&source);
        let source_before = source.world.agent_count();
        let destination_before = destination.world.agent_count();
        let source_tick = source.world_tick();
        let source_revisions = source.latest_snapshot().revisions;

        // --- DEPARTURE -----------------------------------------------------
        submit(
            &mut source_port,
            1,
            HostCommand::Emigrate {
                agent_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(1))
            .expect("emigrate boundary");

        let applied_departure = applied(&status(&mut source_port, 1));
        assert_eq!(
            applied_departure.tick, source_tick,
            "a migration is not a tick and must not advance one"
        );
        assert_eq!(
            applied_departure.revisions.scientific,
            ScientificRevision::new(source_revisions.scientific.get() + 1),
            "removing an agent is a scientific mutation and must advance that revision"
        );
        assert_eq!(source.world.agent_count(), source_before - 1);
        assert!(
            source.has_outbound_migrant(),
            "the organism must be parked for the mover, not dropped"
        );

        assert_migration_journal_committed(&mut source, &mut source_port);

        // --- HAND-OFF ------------------------------------------------------
        let migrant = source
            .take_outbound_migrant()
            .expect("the departed organism is collectable");
        assert_eq!(migrant.origin_uid(), departing);
        assert!(!source.has_outbound_migrant(), "the slot must now be empty");
        assert_eq!(
            source.world.agent_count() + destination.world.agent_count(),
            source_before + destination_before - 1,
            "in transit the organism belongs to no world; that gap is why the mover \
             owns the obligation to deliver it"
        );

        destination
            .stage_immigrant(migrant)
            .expect("nothing is staged yet");
        assert!(destination.has_staged_immigrant());
        assert_eq!(
            destination.world.agent_count(),
            destination_before,
            "staging is not admission: nothing enters the world until the command applies"
        );

        // --- ARRIVAL -------------------------------------------------------
        let destination_tick = destination.world_tick();
        let destination_revisions = destination.latest_snapshot().revisions;
        submit(
            &mut destination_port,
            1,
            HostCommand::Immigrate {
                origin_island: IslandId(3),
                origin_uid: departing,
            },
        );
        destination
            .drive(ManualInstant::from_nanos(1))
            .expect("immigrate boundary");

        let applied_arrival = applied(&status(&mut destination_port, 1));
        assert_eq!(applied_arrival.tick, destination_tick);
        assert_eq!(
            applied_arrival.revisions.scientific,
            ScientificRevision::new(destination_revisions.scientific.get() + 1)
        );
        assert_eq!(destination.world.agent_count(), destination_before + 1);
        assert!(!destination.has_staged_immigrant());

        let arrival = destination.last_arrival().expect("arrival recorded");
        assert_eq!(arrival.origin_island, IslandId(3));
        assert_eq!(arrival.origin_uid, departing);
        assert_eq!(arrival.tick, destination_tick);
        assert_ne!(
            arrival.local_uid, departing,
            "the arrival takes a FRESH uid from this world's allocator; reusing the \
             source uid would name a different organism that already lives here"
        );

        assert_migration_journal_committed(&mut destination, &mut destination_port);

        assert_eq!(
            source.world.agent_count() + destination.world.agent_count(),
            source_before + destination_before,
            "the pair population must be restored by the arrival"
        );
    }

    /// A second departure is refused while an organism is still uncollected.
    ///
    /// The slot holds a living agent that exists in NO world. Overwriting it
    /// would delete that agent from the run, and every population count on both
    /// worlds would still balance against its own history — the silent loss this
    /// whole seam is shaped to prevent.
    #[test]
    fn bd_emcv_a_second_departure_is_refused_while_one_is_uncollected() {
        let (mut core, mut port) = migration_host(0x5013, 3, true);
        let first = first_uid(&core);
        let before = core.world.agent_count();

        submit(&mut port, 1, HostCommand::Emigrate { agent_uid: first });
        core.drive(ManualInstant::from_nanos(1))
            .expect("first emigrate");
        applied(&status(&mut port, 1));

        let second = first_uid(&core);
        assert_ne!(second, first, "a different agent is now first");
        submit(&mut port, 2, HostCommand::Emigrate { agent_uid: second });
        core.drive(ManualInstant::from_nanos(2))
            .expect("second emigrate boundary");

        assert_eq!(
            failure_code(&status(&mut port, 2)),
            "migration_outbound_occupied"
        );
        assert_eq!(
            core.world.agent_count(),
            before - 1,
            "exactly one organism may be in flight, so exactly one has left"
        );
        assert_eq!(
            core.take_outbound_migrant()
                .expect("the first organism is still collectable")
                .origin_uid(),
            first,
            "the refusal must protect the ORIGINAL occupant, not swap it"
        );
    }

    /// An `Immigrate` with nothing staged fails and admits nothing.
    #[test]
    fn bd_emcv_immigrate_without_a_staged_organism_admits_nothing() {
        let (mut core, mut port) = migration_host(0x5014, 1, true);
        let before = core.world.agent_count();

        submit(
            &mut port,
            1,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: AgentUid(1),
            },
        );
        core.drive(ManualInstant::from_nanos(1))
            .expect("immigrate boundary");

        assert_eq!(
            failure_code(&status(&mut port, 1)),
            "migration_nothing_staged"
        );
        assert_eq!(core.world.agent_count(), before);
        assert_eq!(
            core.last_arrival(),
            None,
            "nothing arrived, so nothing to record"
        );
    }

    /// A command naming a different organism than the staged one is refused, and
    /// the organism is put back.
    ///
    /// Without this check a mis-sequenced pair would journal a record describing
    /// one organism while a different one actually arrived. The journal is the
    /// ONLY witness that a move happened, so a wrong record there is worse than
    /// no record — it reads as evidence.
    #[test]
    fn bd_emcv_a_command_naming_the_wrong_organism_is_refused_and_the_staged_one_survives() {
        let (mut source, mut source_port) = migration_host(0x5015, 2, true);
        let (mut destination, mut destination_port) = migration_host(0x5016, 1, true);

        let departing = first_uid(&source);
        submit(
            &mut source_port,
            1,
            HostCommand::Emigrate {
                agent_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(1))
            .expect("emigrate");
        let migrant = source.take_outbound_migrant().expect("collected");
        destination.stage_immigrant(migrant).expect("staged");
        let before = destination.world.agent_count();

        submit(
            &mut destination_port,
            1,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: AgentUid(departing.get() + 1000),
            },
        );
        destination
            .drive(ManualInstant::from_nanos(1))
            .expect("mismatched immigrate boundary");

        assert_eq!(
            failure_code(&status(&mut destination_port, 1)),
            "migration_staged_mismatch"
        );
        assert_eq!(destination.world.agent_count(), before);
        assert!(
            destination.has_staged_immigrant(),
            "a refused command must put the organism back, not consume it"
        );

        // And the correct command still works, so the refusal cost nothing.
        submit(
            &mut destination_port,
            2,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: departing,
            },
        );
        destination
            .drive(ManualInstant::from_nanos(2))
            .expect("corrected immigrate boundary");
        applied(&status(&mut destination_port, 2));
        assert_eq!(destination.world.agent_count(), before + 1);
    }

    /// A destination that cannot host the organism's brain family refuses the
    /// arrival AND HANDS THE ORGANISM BACK.
    ///
    /// This is the conservation-critical failure path. `WorldState::immigrate`
    /// returns a `RejectedImmigrant` carrying the organism precisely so this
    /// branch can re-stage it; an `immigrate` that consumed the migrant to
    /// produce an error would make its own failure path a silent population loss.
    #[test]
    fn bd_emcv_a_refused_arrival_is_re_staged_rather_than_destroyed() {
        let (mut source, mut source_port) = migration_host(0x5017, 2, true);
        // No brain family registered here, so the bound migrant cannot be hosted.
        let (mut destination, mut destination_port) = migration_host(0x5018, 1, false);

        let departing = first_uid(&source);
        submit(
            &mut source_port,
            1,
            HostCommand::Emigrate {
                agent_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(1))
            .expect("emigrate");
        let migrant = source.take_outbound_migrant().expect("collected");
        assert_eq!(migrant.brain_kind(), Some(MIGRATION_BRAIN_KIND));
        destination.stage_immigrant(migrant).expect("staged");
        let destination_before = destination.world.agent_count();
        let source_after_departure = source.world.agent_count();

        submit(
            &mut destination_port,
            1,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: departing,
            },
        );
        destination
            .drive(ManualInstant::from_nanos(1))
            .expect("refused immigrate boundary");

        assert_eq!(
            failure_code(&status(&mut destination_port, 1)),
            "migration_immigrate"
        );
        assert_eq!(destination.world.agent_count(), destination_before);

        // THE ORGANISM IS STILL ALIVE and can go home, which is the whole point.
        let returned = destination
            .unstage_immigrant()
            .expect("a refused arrival must remain recoverable");
        assert_eq!(returned.origin_uid(), departing);
        source
            .stage_immigrant(returned)
            .expect("the source can take it back");
        submit(
            &mut source_port,
            2,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(2))
            .expect("return immigrate boundary");
        applied(&status(&mut source_port, 2));
        assert_eq!(
            source.world.agent_count(),
            source_after_departure + 1,
            "the organism that no world would take must not simply disappear"
        );
    }

    #[test]
    fn exhausted_arrival_revision_preserves_the_exact_staged_organism() {
        let (mut source, mut source_port) = migration_host(0x5019, 2, true);
        let (mut destination, mut destination_port) = migration_host(0x501a, 1, true);
        let departing = first_uid(&source);
        submit(
            &mut source_port,
            1,
            HostCommand::Emigrate {
                agent_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(1))
            .expect("departure");
        let migrant = source
            .take_outbound_migrant()
            .expect("actual bound organism");
        let before_position = migrant.normalized_position();
        let before_age = migrant.age();
        destination.stage_immigrant(migrant).expect("staged");
        let before_digest = destination.scientific_digest_v1().expect("before refusal");
        destination.revisions.scientific = ScientificRevision::new(u64::MAX);
        submit(
            &mut destination_port,
            1,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: departing,
            },
        );
        let error = destination
            .drive(ManualInstant::from_nanos(1))
            .expect_err("exhausted revision refuses arrival");
        assert!(error.to_string().contains("scientific revision exhausted"));
        assert_eq!(destination.last_arrival(), None);
        assert_eq!(
            destination.scientific_digest_v1().expect("after refusal"),
            before_digest
        );
        let retained = destination
            .unstage_immigrant()
            .expect("refusal retains ownership");
        assert_eq!(retained.origin_uid(), departing);
        assert_eq!(retained.normalized_position(), before_position);
        assert_eq!(retained.age(), before_age);
        assert_eq!(retained.brain_kind(), Some(MIGRATION_BRAIN_KIND));

        // A different healthy owner can still apply the very same bound organism.
        let source_count = source.world.agent_count();
        source.stage_immigrant(retained).expect("return staging");
        submit(
            &mut source_port,
            2,
            HostCommand::Immigrate {
                origin_island: IslandId(0),
                origin_uid: departing,
            },
        );
        source
            .drive(ManualInstant::from_nanos(2))
            .expect("return arrival");
        applied(&status(&mut source_port, 2));
        assert_eq!(source.world.agent_count(), source_count + 1);
    }

    const PROJECTION_BRAIN_DIGEST: u64 = 0x5255_4e54_494d_4501;

    #[derive(Debug)]
    struct ProjectionBrain;

    impl BrainRunner for ProjectionBrain {
        fn kind(&self) -> &'static str {
            "runtime.projection"
        }

        fn tick(&mut self, _inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
            [0.0; OUTPUT_SIZE]
        }

        fn inspect(
            &self,
            request: BrainInspection,
        ) -> Result<Option<BrainInspectionSnapshot>, BrainInspectionError> {
            let BrainInspection::Activations(limits) = request;
            bound_brain_inspection(
                self.kind(),
                BrainActivations {
                    layers: vec![ActivationLayer {
                        name: "runtime".to_owned(),
                        width: 2,
                        height: 1,
                        values: vec![0.25, 0.75],
                    }],
                    connections: Vec::new(),
                    output_slots: Vec::new(),
                    truncated: false,
                },
                2,
                limits,
            )
            .map(Some)
        }

        fn state_digest(&self) -> Option<u64> {
            Some(PROJECTION_BRAIN_DIGEST)
        }
    }

    fn projection_brain_host() -> HostCore {
        let mut world = snapshot_measurement_world(2);
        let family = world
            .brain_registry_mut()
            .expect("runtime projection registry mutation")
            .register_with_state_digest("runtime.projection", PROJECTION_BRAIN_DIGEST, |_rng| {
                Ok(Box::new(ProjectionBrain))
            });
        let agent_ids: Vec<_> = world.agents().iter_handles().collect();
        for agent_id in agent_ids {
            world
                .bind_agent_brain(agent_id, family)
                .expect("bind runtime projection brain");
        }
        HostCore::new(HostSessionId::new(0x0042_5241_494e), world, options(true))
            .expect("brain projection host")
    }

    #[test]
    fn browser_brain_activity_keeps_real_layers_source_and_unavailable_outcomes() {
        let core = projection_brain_host();
        let publication = core.latest_snapshot();
        let uid = publication.world.agents[0].uid;
        let digest = core.scientific_digest_v1().unwrap();
        let detail = core.inspect_brain_activity(uid).unwrap();
        assert_eq!(detail.uid, uid.to_string());
        assert_eq!(detail.source.epoch, publication.world.epoch.to_string());
        assert_eq!(detail.source.tick, publication.world.tick.to_string());
        let crate::inspector::BrainActivityOutcome::Ready {
            activations,
            build,
            outputs,
            ..
        } = &detail.outcome
        else {
            panic!("real owner brain must be observable");
        };
        assert_eq!(activations.layers[0].values, [0.25, 0.75]);
        assert_eq!(build.retained_values, 2);
        assert_eq!(outputs.len(), OUTPUT_SIZE);
        assert!(outputs.iter().all(|output| matches!(
            output.method,
            scriptbots_core::attribution::AttributionMethod::Unavailable(
                scriptbots_core::attribution::AttributionUnavailable::NoConnections
            )
        )));
        let encoded = serde_json::to_value(&detail).unwrap();
        assert_eq!(encoded["status"], "ready");
        assert_eq!(encoded["activitySource"], "evaluator_state");

        let clipped = core
            .inspect_brains(&BrainProjectionRequest {
                client_id: ProjectionClientId::new(1),
                revision: ProjectionRequestRevision::new(1),
                targets: vec![uid],
                limits: BrainInspectionLimits::tightened(1, 64, 1, 0, 256, 2),
            })
            .unwrap();
        let clipped = crate::inspector::BrainActivityInspection::from_projection(
            publication.world.epoch,
            uid,
            clipped,
        )
        .unwrap();
        let crate::inspector::BrainActivityOutcome::Ready {
            activations, build, ..
        } = clipped.outcome
        else {
            panic!("clipped activity remains explicit");
        };
        assert!(activations.truncated && build.truncated);
        assert_eq!(
            build.retained_values, 0,
            "a layer exceeding its budget is not partially invented"
        );
        let absent = core.inspect_brain_activity(AgentUid(u64::MAX)).unwrap();
        assert_eq!(absent.uid, u64::MAX.to_string());
        assert_eq!(absent.source, detail.source);
        assert!(matches!(
            absent.outcome,
            crate::inspector::BrainActivityOutcome::Unavailable {
                reason: scriptbots_core::BrainInspectionUnavailable::MissingAgent,
            }
        ));
        assert_eq!(core.scientific_digest_v1().unwrap(), digest);
        assert_eq!(core.latest_snapshot().revision, publication.revision);
    }

    #[test]
    fn selected_brain_projection_is_client_isolated_revisioned_and_science_neutral() {
        let core = projection_brain_host();
        let source = core.latest_snapshot();
        let first_uid = source.world.agents[0].uid;
        let second_uid = source.world.agents[1].uid;
        let digest_before = core
            .scientific_digest_v1()
            .expect("pre-inspection scientific digest");

        let first = core
            .inspect_brains(&BrainProjectionRequest::focused(
                ProjectionClientId::new(1),
                ProjectionRequestRevision::new(7),
                first_uid,
            ))
            .expect("first client brain projection");
        let second = core
            .inspect_brains(&BrainProjectionRequest::focused(
                ProjectionClientId::new(2),
                ProjectionRequestRevision::new(11),
                second_uid,
            ))
            .expect("second client brain projection");

        assert!(first.source.matches_snapshot(&source));
        assert!(second.source.matches_snapshot(&source));
        assert_eq!(first.request.client_id, ProjectionClientId::new(1));
        assert_eq!(first.request.revision, ProjectionRequestRevision::new(7));
        assert_eq!(first.inspection.client_id.get(), 1);
        assert_eq!(first.inspection.request_revision.get(), 7);
        assert_eq!(second.request.client_id, ProjectionClientId::new(2));
        assert_eq!(second.request.revision, ProjectionRequestRevision::new(11));
        assert_eq!(second.inspection.client_id.get(), 2);
        assert_eq!(second.inspection.request_revision.get(), 11);
        assert_ne!(first.request.targets, second.request.targets);
        let first_ready = first
            .inspection
            .ready_for(first_uid)
            .expect("first runtime projection payload");
        assert_eq!(first_ready.inspection.build.source_values, 2);
        assert_eq!(first_ready.inspection.build.retained_values, 2);
        assert!(!first_ready.inspection.build.truncated);

        let clipped = core
            .inspect_brains(&BrainProjectionRequest {
                client_id: ProjectionClientId::new(3),
                revision: ProjectionRequestRevision::new(12),
                targets: vec![first_uid],
                limits: BrainInspectionLimits::tightened(1, 1, 1, 0, 128, 2),
            })
            .expect("clipped runtime projection");
        let clipped_ready = clipped
            .inspection
            .ready_for(first_uid)
            .expect("clipped ready payload");
        assert!(clipped_ready.inspection.build.truncated);
        assert!(clipped_ready.inspection.activations.truncated);
        assert!(clipped_ready.inspection.build.retained_payload_bytes <= 128);
        assert_eq!(
            core.scientific_digest_v1()
                .expect("post-inspection scientific digest"),
            digest_before
        );

        let oversized = BrainProjectionRequest {
            client_id: ProjectionClientId::new(3),
            revision: ProjectionRequestRevision::new(1),
            targets: vec![first_uid; ACTIVATION_CAPTURE_BUDGET + 1],
            limits: scriptbots_core::BrainInspectionLimits::hard(),
        };
        assert!(matches!(
            core.inspect_brains(&oversized),
            Err(BrainInspectionError::TargetLimitExceeded { .. })
        ));
        let oversized_json = serde_json::to_vec(&oversized).expect("encode oversized projection");
        assert!(serde_json::from_slice::<BrainProjectionRequest>(&oversized_json).is_err());
    }

    #[test]
    fn brain_projection_source_rejects_an_unpublished_owner_advance() {
        let mut sparse_options = options(false);
        sparse_options.snapshot_interval_ticks = 3;
        let mut core = HostCore::new(
            HostSessionId::new(0x4252_4149_4e02),
            snapshot_measurement_world(1),
            sparse_options,
        )
        .expect("sparse brain projection host");
        core.drive(ManualInstant::from_nanos(0))
            .expect("establish sparse-host clock origin");
        core.drive(ManualInstant::from_nanos(10))
            .expect("advance without snapshot publication");
        let published = core.latest_snapshot();
        let projection = core
            .inspect_brains(&BrainProjectionRequest {
                client_id: ProjectionClientId::new(9),
                revision: ProjectionRequestRevision::new(1),
                targets: Vec::new(),
                limits: BrainInspectionLimits::hard(),
            })
            .expect("empty sparse-source inspection");
        assert_ne!(projection.source.inspected_host, published.revisions);
        assert!(!projection.source.matches_snapshot(&published));
    }

    fn snapshot_measurement_config() -> ScriptBotsConfig {
        ScriptBotsConfig {
            world_width: 800,
            world_height: 800,
            food_cell_size: 20,
            rng_seed: Some(0x5eed_ba5e),
            closed: true,
            population_minimum: 0,
            population_spawn_interval: 0,
            population_crossover_chance: 0.0,
            reproduction_attempt_interval: 1,
            reproduction_attempt_chance: 0.0,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            metabolism_ramp_floor: 0.0,
            metabolism_ramp_rate: 0.0,
            metabolism_boost_penalty: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            aging_health_decay_max: 0.0,
            aging_energy_penalty_rate: 0.0,
            spike_damage: 0.0,
            spike_energy_cost: 0.0,
            food_max: 2.0,
            food_growth_rate: 0.02,
            food_decay_rate: 0.0,
            food_diffusion_rate: 0.1,
            food_waste_rate: 0.0,
            history_capacity: 1,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "bounded synthetic world coordinates intentionally narrow into the f32 simulation domain"
    )]
    fn populate_snapshot_measurement_agents(world: &mut WorldState, agent_count: usize) {
        for ordinal in 0..agent_count {
            let x = (ordinal % 800) as f32;
            let y = ((ordinal * 37) % 800) as f32;
            world
                .try_spawn_agent(AgentData::new(
                    Position::new(x, y),
                    Velocity::default(),
                    0.0,
                    1.0,
                    [0.5, 0.5, 0.5],
                    0.0,
                    false,
                    0,
                    Generation(0),
                ))
                .unwrap_or_else(|error| {
                    // ubs:ignore[rust.ownership.panic-macro] — measurement fixture requires spawning.
                    panic!("snapshot agent {ordinal} failed: {error}")
                });
        }
    }

    fn snapshot_measurement_world(agent_count: usize) -> WorldState {
        let mut world =
            WorldState::new(snapshot_measurement_config()).expect("snapshot measurement world");
        populate_snapshot_measurement_agents(&mut world, agent_count);
        world
    }

    fn projection_measurement_world(agent_count: usize) -> WorldState {
        const HISTORY_SAMPLES: usize = 64;
        let mut config = snapshot_measurement_config();
        config.history_capacity = HISTORY_SAMPLES;
        let mut world = WorldState::new(config).expect("projection measurement world");
        populate_snapshot_measurement_agents(&mut world, agent_count);
        for _ in 0..HISTORY_SAMPLES {
            world.step().expect("projection measurement history step");
        }
        assert_eq!(world.history().count(), HISTORY_SAMPLES);
        world
    }

    fn measured_snapshot_publication(core: &mut HostCore) -> (u64, SnapshotBuildStats) {
        let started = Instant::now();
        core.publish_snapshot()
            .expect("measured full snapshot publication");
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let snapshot = core.latest_snapshot();
        black_box(&snapshot);
        (elapsed, snapshot.build)
    }

    fn nearest_rank(samples: &[u64], percentile: usize) -> u64 {
        let mut ordered = samples.to_vec();
        ordered.sort_unstable();
        let rank = ordered
            .len()
            .saturating_mul(percentile)
            .div_ceil(100)
            .saturating_sub(1)
            .min(ordered.len().saturating_sub(1));
        ordered[rank]
    }

    const SCALING_WARMUPS: usize = 10;
    const SCALING_SAMPLES: usize = 100;

    mod scaling_allocations {
        #![allow(
            unsafe_code,
            reason = "test-only observation delegates to the system allocator"
        )]

        use serde::Serialize;
        use std::{
            alloc::{GlobalAlloc, Layout, System},
            cell::Cell,
        };

        #[derive(Clone, Copy, Default, Serialize)]
        pub(super) struct HeapObservation {
            requests: usize,
            requested_bytes: usize,
            released_bytes: usize,
            peak_live_growth_bytes: usize,
        }

        thread_local! {
            static WINDOW: Cell<Option<HeapObservation>> = const { Cell::new(None) };
        }

        fn record(released: usize, requested: usize) {
            let _ = WINDOW.try_with(|window| {
                if let Some(mut counts) = window.get() {
                    counts.requests += usize::from(requested != 0);
                    counts.requested_bytes += requested;
                    counts.released_bytes += released;
                    counts.peak_live_growth_bytes = counts
                        .peak_live_growth_bytes
                        .max(counts.requested_bytes.saturating_sub(counts.released_bytes));
                    window.set(Some(counts));
                }
            });
        }

        struct ObservedSystem;

        // SAFETY: Each method forwards the unchanged contract to System and records
        // byte counts without dereferencing pointers or allocating.
        unsafe impl GlobalAlloc for ObservedSystem {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                // SAFETY: The caller provides a valid allocation layout.
                let ptr = unsafe { System.alloc(layout) };
                if !ptr.is_null() {
                    record(0, layout.size());
                }
                ptr
            }

            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                // SAFETY: The caller provides a valid allocation layout.
                let ptr = unsafe { System.alloc_zeroed(layout) };
                if !ptr.is_null() {
                    record(0, layout.size());
                }
                ptr
            }

            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
                // SAFETY: The caller supplies a matching System allocation and nonzero size.
                let resized = unsafe { System.realloc(ptr, layout, size) };
                if !resized.is_null() {
                    record(layout.size(), size);
                }
                resized
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                // SAFETY: The caller supplies a matching System allocation and layout.
                unsafe { System.dealloc(ptr, layout) };
                record(layout.size(), 0);
            }
        }

        #[global_allocator]
        static ALLOCATOR: ObservedSystem = ObservedSystem;

        pub(super) fn observe<T>(workload: impl FnOnce() -> T) -> (T, HeapObservation) {
            WINDOW.with(|window| {
                assert!(window.replace(Some(HeapObservation::default())).is_none());
                let result = workload();
                (result, window.take().expect("measurement window started"))
            })
        }
    }

    fn scaling_samples(mut workload: impl FnMut(), p95_budget_ns: u64) -> serde_json::Value {
        let mut raw_ns = Vec::with_capacity(SCALING_SAMPLES);
        for sample in 0..SCALING_WARMUPS + SCALING_SAMPLES {
            let start = Instant::now();
            workload();
            let elapsed = u64::try_from(start.elapsed().as_nanos()).expect("bounded sample");
            if sample >= SCALING_WARMUPS {
                raw_ns.push(elapsed);
            }
        }
        let p95_ns = nearest_rank(&raw_ns, 95);
        assert!(
            p95_ns < p95_budget_ns,
            "{p95_ns}ns exceeds {p95_budget_ns}ns"
        );
        serde_json::json!({
            "p50_ns": nearest_rank(&raw_ns, 50),
            "p95_ns": p95_ns,
            "p99_ns": nearest_rank(&raw_ns, 99),
            "p95_budget_ns": p95_budget_ns,
            "raw_ns": raw_ns,
        })
    }

    fn fill_projection_cache(source: &RenderSnapshot, clients: u16, broker: &mut ProjectionBroker) {
        for client in 0..clients {
            let projection = broker
                .project(
                    source,
                    &projection_matrix_request(client),
                    ProjectionLimits::default(),
                )
                .expect("projection fanout client");
            black_box(projection);
        }
    }

    fn projection_scaling_cell(source: &RenderSnapshot, clients: u16) -> serde_json::Value {
        const CACHE_ENTRIES: usize = 128;
        const CACHE_BYTES: usize = 256 * 1024 * 1024;
        let new_cache = || {
            ProjectionBroker::with_byte_capacity(CACHE_ENTRIES, CACHE_BYTES)
                .expect("projection measurement cache")
        };
        let cold = scaling_samples(
            || fill_projection_cache(source, clients, &mut new_cache()),
            250_000_000,
        );
        let (mut cache, cold_allocations) = scaling_allocations::observe(|| {
            let mut cache = new_cache();
            fill_projection_cache(source, clients, &mut cache);
            cache
        });
        let warm = scaling_samples(
            || fill_projection_cache(source, clients, &mut cache),
            20_000_000,
        );
        let (_, warm_allocations) =
            scaling_allocations::observe(|| fill_projection_cache(source, clients, &mut cache));
        assert_eq!(cache.len(), usize::from(clients));
        assert_eq!(cache.misses(), u64::from(clients));
        assert_eq!(
            cache.hits(),
            u64::from(clients) * (SCALING_WARMUPS + SCALING_SAMPLES + 1) as u64
        );

        let mut pressure = ProjectionBroker::with_byte_capacity(16, 8 * 1024 * 1024)
            .expect("bounded pressure cache");
        let mut output_bytes = Vec::with_capacity(usize::from(clients));
        for client in 0..clients {
            let request = projection_matrix_request(client);
            let projection = pressure
                .project(source, &request, ProjectionLimits::default())
                .expect("projection under cache pressure");
            assert_eq!(projection.cells.len(), 80 * 45);
            assert_eq!(projection.top_agents.len(), usize::from(request.top_k));
            output_bytes.push(projection.build.output_capacity_bytes);
        }
        assert_eq!(
            output_bytes.iter().sum::<usize>(),
            cache.retained_output_capacity_bytes()
        );
        assert_eq!(pressure.uncached_oversize(), 0);

        serde_json::json!({
            "cold": cold,
            "warm": warm,
            "cold_allocations": cold_allocations,
            "warm_allocations": warm_allocations,
            "retained": cache.len(),
            "retained_bytes": cache.retained_output_capacity_bytes(),
            "capacity_bytes": CACHE_BYTES,
            "hits": cache.hits(),
            "misses": cache.misses(),
            "output_bytes": output_bytes,
            "pressure_retained": pressure.len(),
            "pressure_retained_bytes": pressure.retained_output_capacity_bytes(),
            "pressure_entry_capacity": 16,
            "pressure_byte_capacity": pressure.byte_capacity(),
            "pressure_evicted": pressure.evictions(),
        })
    }

    fn scientific_event_scaling_cell(core: &HostCore, clients: u16) -> serde_json::Value {
        let hub = core.event_hub();
        let slow = hub.subscribe();
        let crate::EventPoll::Gap(gap) = hub.poll(slow, 1).expect("wrapped live ring") else {
            unreachable!("the oldest scientific event is archived");
        };
        let crate::EventCatchUpState::Available(locator) = gap.catch_up else {
            unreachable!("the missing prefix fits the live archive");
        };
        let hot_cursor = hub.resume_after(EventSequence::new(gap.latest.get() - 1));
        let mut hot_workload = || {
            for _ in 0..clients {
                let crate::EventPoll::Contiguous(page) =
                    black_box(hub.poll(hot_cursor, 1).expect("hot event poll"))
                else {
                    unreachable!("the latest event is retained");
                };
                assert_eq!(page.events.len(), 1);
                assert_eq!(page.events[0].event.sequence, gap.latest);
            }
        };
        let mut catch_up_workload = || {
            for _ in 0..clients {
                assert_eq!(
                    black_box(hub.poll(slow, 1).expect("lagged event poll")),
                    crate::EventPoll::Gap(gap)
                );
                let EventCatchUp::Contiguous(page) =
                    black_box(hub.catch_up(locator, 1).expect("read live archive"))
                else {
                    unreachable!("catch-up remains available");
                };
                assert_eq!(page.events.len(), 1);
                assert_eq!(page.events[0].event.sequence, gap.missing.first);
            }
        };
        let hot = scaling_samples(&mut hot_workload, 5_000_000);
        let catch_up = scaling_samples(&mut catch_up_workload, 5_000_000);
        let (_, hot_allocations) = scaling_allocations::observe(hot_workload);
        let (_, catch_up_allocations) = scaling_allocations::observe(catch_up_workload);
        assert_eq!(hub.len(), hub.capacity());
        assert_eq!(hub.pending_count(), 0);
        serde_json::json!({
            "hot": hot,
            "catch_up": catch_up,
            "hot_allocations": hot_allocations,
            "catch_up_allocations": catch_up_allocations,
            "hot_records": hub.len(),
            "hot_capacity": hub.capacity(),
            "published": hub.published_total(),
            "hot_first": gap.hot_available.first.get(),
            "hot_last": gap.hot_available.last.get(),
            "missing_first": gap.missing.first.get(),
            "missing_last": gap.missing.last.get(),
            "polls_per_sample": clients,
            "gaps_per_sample": clients,
            "recovered_per_sample": clients,
        })
    }

    #[test]
    #[ignore = "DSR-only source-bound projection and event measurements"]
    fn measure_projection_and_event_scaling_matrix() {
        let run = std::env::var("SCRIPTBOTS_SCALING_RUN").expect("pinned DSR measurement run");
        for agents in [1_000, 10_000] {
            let mut options = options(true);
            options.scientific_event_capacity = 4;
            options.volatile_event_history_capacity = 16;
            let mut core = HostCore::new(
                HostSessionId::new(77),
                snapshot_measurement_world(agents),
                options,
            )
            .expect("matrix measurement host");
            let mut port = core.local_port();
            for id in 1..=8_u64 {
                submit(&mut port, u128::from(id), HostCommand::Step);
                core.drive(ManualInstant::from_nanos(id))
                    .expect("fill the measured scientific event history");
            }
            core.drive(ManualInstant::from_nanos(9))
                .expect("settle the last event receipt");
            let source = core.latest_snapshot();
            assert_eq!(source.world.agents.len(), agents);
            let digest = core.scientific_digest_v1().expect("matrix source digest");
            for clients in [0, 1, 32, 128] {
                let projection = projection_scaling_cell(&source, clients);
                let events = scientific_event_scaling_cell(&core, clients);
                assert_eq!(
                    core.scientific_digest_v1().expect("matrix end digest"),
                    digest
                );
                let evidence = serde_json::json!({
                    "schema": "scriptbots.projection-event.matrix.v1",
                    "run": run,
                    "agents": agents,
                    "clients": clients,
                    "warmups": SCALING_WARMUPS,
                    "samples": SCALING_SAMPLES,
                    "world_digest": digest.overall,
                    "snapshot_revision": source.revision,
                    "projection": projection,
                    "events": events,
                });
                eprintln!("{evidence}");
            }
        }
    }

    fn projection_measurement_request(snapshot: &RenderSnapshot) -> ProjectionRequest {
        let focused = snapshot
            .world
            .agents
            .first()
            .map(|agent| agent.uid)
            .expect("projection measurement source has agents");
        let selected = snapshot
            .world
            .agents
            .get(1)
            .map_or_else(|| vec![focused], |agent| vec![focused, agent.uid]);
        ProjectionRequest {
            client_id: ProjectionClientId::new(0x004d_4541_5355_5245),
            viewport: ProjectionViewport {
                width: 160,
                height: 90,
            },
            camera: ProjectionCamera {
                center: [400.0, 400.0],
                zoom: 1.25,
            },
            selection: ProjectionSelection {
                focused: Some(focused),
                selected,
                ..Default::default()
            },
            detail: ProjectionDetail::Kinematics,
            chart_window: 64,
            chart_points: 32,
            top_k: 32,
            ranking: ProjectionRanking::Energy,
        }
    }

    fn moving_projection_request(base: &ProjectionRequest, ordinal: usize) -> ProjectionRequest {
        let ordinal = u16::try_from(ordinal).expect("bounded projection sample ordinal");
        let mut request = base.clone();
        request.camera.center = [
            (f32::from(ordinal) * 17.0).rem_euclid(800.0),
            (f32::from(ordinal) * 31.0).rem_euclid(800.0),
        ];
        request
    }

    #[test]
    #[ignore = "DSR-only reference-hardware snapshot measurement"]
    #[allow(
        clippy::too_many_lines,
        reason = "one DSR evidence record keeps warmups, raw samples, digests, capacity accounting, and both reference scales coherent"
    )]
    fn measure_snapshot_builds_at_1k_and_10k_agents() {
        const WARMUPS: usize = 20;
        const SAMPLES: usize = 200;
        for agent_count in [1_000, 10_000] {
            let mut world = snapshot_measurement_world(agent_count);
            let (base_map, changed_map, _) = snapshot_map_artifacts(&world);
            world
                .apply_map_artifact(&base_map)
                .expect("install measured base map");
            let scenario_config = world.config().clone();
            let session_id = HostSessionId::new(
                u64::try_from(agent_count).expect("measured agent count fits session id"),
            );
            let mut core =
                HostCore::new(session_id, world, options(true)).expect("snapshot measurement host");
            let initial_stats = core.latest_snapshot().build;
            assert_eq!(initial_stats.dynamic_agent_count, agent_count);
            let initial_digest = core
                .scientific_digest_v1()
                .expect("initial measurement digest");

            for _ in 0..WARMUPS {
                black_box(measured_snapshot_publication(&mut core));
            }

            let mut steady_samples = Vec::with_capacity(SAMPLES);
            let mut steady_stats = SnapshotBuildStats::default();
            for _ in 0..SAMPLES {
                let (elapsed, stats) = measured_snapshot_publication(&mut core);
                steady_stats = stats;
                steady_samples.push(elapsed);
            }
            assert_eq!(steady_stats.dynamic_agent_count, agent_count);
            assert_eq!(steady_stats.bulk_allocations, 1);
            assert_eq!(
                core.scientific_digest_v1()
                    .expect("post-steady measurement digest"),
                initial_digest,
                "steady snapshot publication must not alter science"
            );

            for sample in 0..WARMUPS {
                let map = if sample.is_multiple_of(2) {
                    &changed_map
                } else {
                    &base_map
                };
                core.world
                    .apply_map_artifact(map)
                    .expect("changed-layer warmup map");
                black_box(measured_snapshot_publication(&mut core));
            }
            let mut changed_layer_samples = Vec::with_capacity(SAMPLES);
            let mut changed_layer_stats = SnapshotBuildStats::default();
            for sample in 0..SAMPLES {
                let map = if sample.is_multiple_of(2) {
                    &changed_map
                } else {
                    &base_map
                };
                core.world
                    .apply_map_artifact(map)
                    .expect("changed-layer measurement map");
                let (elapsed, stats) = measured_snapshot_publication(&mut core);
                changed_layer_stats = stats;
                changed_layer_samples.push(elapsed);
            }
            assert_eq!(changed_layer_stats.dynamic_agent_count, agent_count);
            assert!(changed_layer_stats.bulk_allocations > steady_stats.bulk_allocations);

            core.world
                .apply_map_artifact(&changed_map)
                .expect("publication-invariance probe map");
            let digest_before_probe = core
                .scientific_digest_v1()
                .expect("pre-publication probe digest");
            black_box(measured_snapshot_publication(&mut core));
            let digest_after_probe = core
                .scientific_digest_v1()
                .expect("post-publication probe digest");
            assert_eq!(digest_before_probe, digest_after_probe);

            let steady_p50_ns = nearest_rank(&steady_samples, 50);
            let steady_p95_ns = nearest_rank(&steady_samples, 95);
            let changed_layer_p50_ns = nearest_rank(&changed_layer_samples, 50);
            let changed_layer_p95_ns = nearest_rank(&changed_layer_samples, 95);
            let budget_p95_ns = if agent_count == 1_000 {
                4_000_000
            } else {
                16_000_000
            };
            let evidence = serde_json::json!({
                "schema": "scriptbots.render_snapshot.measurement.v1",
                "scenario_contract": "standard-800x800-food20-seed-0x5eedba5e",
                "agent_count": agent_count,
                "warmups_per_case": WARMUPS,
                "samples_per_case": SAMPLES,
                "config": scenario_config,
                "initial_scientific_digest": initial_digest.overall,
                "changed_layer_scientific_digest": digest_after_probe.overall,
                "budget_p95_ns": budget_p95_ns,
                "steady": {
                    "raw_ns": steady_samples,
                    "p50_ns": steady_p50_ns,
                    "p95_ns": steady_p95_ns,
                    "bulk_vector_capacity_stats": steady_stats,
                },
                "changed_layer": {
                    "raw_ns": changed_layer_samples,
                    "p50_ns": changed_layer_p50_ns,
                    "p95_ns": changed_layer_p95_ns,
                    "bulk_vector_capacity_stats": changed_layer_stats,
                },
                "initial_bulk_vector_capacity_stats": initial_stats,
            });
            eprintln!(
                "{}",
                serde_json::to_string(&evidence).expect("serialize snapshot measurement evidence")
            );
            assert!(
                steady_p95_ns < budget_p95_ns,
                "steady snapshot p95 {steady_p95_ns}ns exceeded {budget_p95_ns}ns"
            );
            assert!(
                changed_layer_p95_ns < budget_p95_ns,
                "changed-layer snapshot p95 {changed_layer_p95_ns}ns exceeded {budget_p95_ns}ns"
            );
        }
    }

    #[test]
    #[ignore = "DSR-only reference-hardware per-client projection measurement"]
    #[allow(
        clippy::too_many_lines,
        reason = "one emitted DSR evidence record keeps raw cold, cached, moving-camera, and 128-client fanout samples with their exact structural accounting"
    )]
    fn measure_projections_at_1k_and_10k_agents() {
        const WARMUPS: usize = 20;
        const SAMPLES: usize = 200;
        const FANOUT_CLIENTS: u16 = 128;
        const SINGLE_CACHE_BYTES: usize = 64 * 1024 * 1024;
        const FANOUT_CACHE_BYTES: usize = 512 * 1024 * 1024;
        let limits = ProjectionLimits::default();

        for agent_count in [1_000, 10_000] {
            let core = HostCore::new(
                HostSessionId::new(
                    u64::try_from(agent_count).expect("projection agent count fits session id"),
                ),
                projection_measurement_world(agent_count),
                options(true),
            )
            .expect("projection measurement host");
            let source = core.latest_snapshot();
            assert_eq!(source.world.agents.len(), agent_count);
            assert_eq!(source.summary_history.len(), 64);
            let digest_before = core
                .scientific_digest_v1()
                .expect("pre-projection measurement digest");
            let request = projection_measurement_request(&source);

            for _ in 0..WARMUPS {
                black_box(
                    project_snapshot(&source, &request, limits).expect("cold projection warmup"),
                );
            }
            let mut cold_samples = Vec::with_capacity(SAMPLES);
            let mut cold_stats = crate::ProjectionBuildStats::default();
            for _ in 0..SAMPLES {
                let started = Instant::now();
                let projection =
                    project_snapshot(&source, &request, limits).expect("measured cold projection");
                cold_samples.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
                cold_stats = projection.build;
                black_box(projection);
            }

            let mut warm_broker = ProjectionBroker::with_byte_capacity(4, SINGLE_CACHE_BYTES)
                .expect("warm projection broker");
            for _ in 0..WARMUPS {
                black_box(
                    warm_broker
                        .project(&source, &request, limits)
                        .expect("warm cached projection warmup"),
                );
            }
            let mut warm_samples = Vec::with_capacity(SAMPLES);
            let mut warm_stats = crate::ProjectionBuildStats::default();
            for _ in 0..SAMPLES {
                let started = Instant::now();
                let projection = warm_broker
                    .project(&source, &request, limits)
                    .expect("measured warm cached projection");
                warm_samples.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
                warm_stats = projection.build;
                black_box(projection);
            }
            assert_eq!(warm_broker.misses(), 1);
            assert_eq!(
                warm_broker.hits(),
                u64::try_from(WARMUPS + SAMPLES - 1).expect("bounded warm hit count")
            );

            let mut moving_broker = ProjectionBroker::with_byte_capacity(16, SINGLE_CACHE_BYTES)
                .expect("moving projection broker");
            for sample in 0..WARMUPS {
                let moving = moving_projection_request(&request, sample);
                black_box(
                    moving_broker
                        .project(&source, &moving, limits)
                        .expect("moving-camera projection warmup"),
                );
            }
            let mut moving_samples = Vec::with_capacity(SAMPLES);
            let mut moving_stats = crate::ProjectionBuildStats::default();
            for sample in 0..SAMPLES {
                let moving = moving_projection_request(&request, WARMUPS + sample);
                let started = Instant::now();
                let projection = moving_broker
                    .project(&source, &moving, limits)
                    .expect("measured moving-camera projection");
                moving_samples
                    .push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
                moving_stats = projection.build;
                black_box(projection);
            }
            assert_eq!(
                moving_broker.misses(),
                u64::try_from(WARMUPS + SAMPLES).expect("bounded moving miss count")
            );

            let mut fanout_broker = ProjectionBroker::with_byte_capacity(
                usize::from(FANOUT_CLIENTS),
                FANOUT_CACHE_BYTES,
            )
            .expect("128-client projection broker");
            let fanout_started = Instant::now();
            let mut fanout_agents_examined = 0usize;
            let mut fanout_visible_agents = 0usize;
            let mut fanout_canvas_cells = 0usize;
            let mut fanout_top_k_peak = 0usize;
            let mut fanout_chart_points = 0usize;
            let mut fanout_output_capacity_bytes = 0usize;
            for client in 0..FANOUT_CLIENTS {
                let projection = fanout_broker
                    .project(&source, &projection_matrix_request(client), limits)
                    .unwrap_or_else(|error| {
                        // ubs:ignore[rust.ownership.panic-macro] — fanout test requires every projection.
                        panic!("cold fanout projection {client} failed: {error}")
                    });
                fanout_agents_examined =
                    fanout_agents_examined.saturating_add(projection.build.agents_examined);
                fanout_visible_agents =
                    fanout_visible_agents.saturating_add(projection.build.visible_agents);
                fanout_canvas_cells =
                    fanout_canvas_cells.saturating_add(projection.build.canvas_cells);
                fanout_top_k_peak = fanout_top_k_peak.saturating_add(projection.build.top_k_peak);
                fanout_chart_points =
                    fanout_chart_points.saturating_add(projection.build.chart_points_emitted);
                fanout_output_capacity_bytes = fanout_output_capacity_bytes
                    .saturating_add(projection.build.output_capacity_bytes);
                black_box(projection);
            }
            let fanout_cold_ns =
                u64::try_from(fanout_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            assert_eq!(fanout_broker.len(), usize::from(FANOUT_CLIENTS));
            assert_eq!(fanout_broker.misses(), u64::from(FANOUT_CLIENTS));
            assert_eq!(
                fanout_broker.retained_output_capacity_bytes(),
                fanout_output_capacity_bytes
            );
            assert!(fanout_broker.retained_output_capacity_bytes() <= FANOUT_CACHE_BYTES);

            for _ in 0..WARMUPS {
                for client in 0..FANOUT_CLIENTS {
                    black_box(
                        fanout_broker
                            .project(&source, &projection_matrix_request(client), limits)
                            .expect("warm fanout projection"),
                    );
                }
            }
            let mut fanout_warm_samples = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                let started = Instant::now();
                for client in 0..FANOUT_CLIENTS {
                    black_box(
                        fanout_broker
                            .project(&source, &projection_matrix_request(client), limits)
                            .expect("measured warm fanout projection"),
                    );
                }
                fanout_warm_samples
                    .push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }

            assert!(cold_stats.chart_samples_examined > 0);
            assert!(cold_stats.chart_points_emitted > 0);
            assert_eq!(cold_stats.top_k_peak, usize::from(request.top_k));
            assert_eq!(cold_stats.canvas_cells, 160 * 90);
            assert_eq!(warm_stats, cold_stats);
            assert_eq!(moving_stats.agents_examined, agent_count);
            assert_eq!(moving_stats.top_k_peak, usize::from(request.top_k));
            assert_eq!(moving_stats.canvas_cells, cold_stats.canvas_cells);
            assert!(cold_stats.output_capacity_bytes > 0);

            let cold_p50_ns = nearest_rank(&cold_samples, 50);
            let cold_p95_ns = nearest_rank(&cold_samples, 95);
            let warm_p50_ns = nearest_rank(&warm_samples, 50);
            let warm_p95_ns = nearest_rank(&warm_samples, 95);
            let moving_p50_ns = nearest_rank(&moving_samples, 50);
            let moving_p95_ns = nearest_rank(&moving_samples, 95);
            let fanout_warm_p50_ns = nearest_rank(&fanout_warm_samples, 50);
            let fanout_warm_p95_ns = nearest_rank(&fanout_warm_samples, 95);
            let (
                cold_budget_p95_ns,
                warm_budget_p95_ns,
                moving_budget_p95_ns,
                fanout_cold_budget_ns,
                fanout_warm_budget_p95_ns,
            ) = if agent_count == 1_000 {
                (16_000_000, 500_000, 20_000_000, 250_000_000, 20_000_000)
            } else {
                (
                    80_000_000,
                    1_000_000,
                    100_000_000,
                    3_000_000_000,
                    25_000_000,
                )
            };
            let digest_after = core
                .scientific_digest_v1()
                .expect("post-projection measurement digest");
            assert_eq!(digest_after, digest_before);

            let evidence = serde_json::json!({
                "schema": "scriptbots.client_projection.measurement.v1",
                "scenario_contract": "standard-800x800-food20-seed-0x5eedba5e-history64",
                "agent_count": agent_count,
                "warmups_per_case": WARMUPS,
                "samples_per_case": SAMPLES,
                "fanout_clients": FANOUT_CLIENTS,
                "source": {
                    "snapshot_revision": source.revision,
                    "host_revisions": source.revisions,
                    "history_samples": source.summary_history.len(),
                    "scientific_digest": digest_before.overall,
                },
                "request": request,
                "limits": limits,
                "budgets_ns": {
                    "cold_p95": cold_budget_p95_ns,
                    "warm_p95": warm_budget_p95_ns,
                    "moving_camera_p95": moving_budget_p95_ns,
                    "fanout_cold": fanout_cold_budget_ns,
                    "fanout_warm_p95": fanout_warm_budget_p95_ns,
                },
                "cold": {
                    "raw_ns": cold_samples,
                    "p50_ns": cold_p50_ns,
                    "p95_ns": cold_p95_ns,
                    "build": cold_stats,
                },
                "warm_cache": {
                    "raw_ns": warm_samples,
                    "p50_ns": warm_p50_ns,
                    "p95_ns": warm_p95_ns,
                    "build": warm_stats,
                    "hits": warm_broker.hits(),
                    "misses": warm_broker.misses(),
                    "retained_output_capacity_bytes": warm_broker.retained_output_capacity_bytes(),
                    "cache_byte_capacity": warm_broker.byte_capacity(),
                },
                "moving_camera": {
                    "raw_ns": moving_samples,
                    "p50_ns": moving_p50_ns,
                    "p95_ns": moving_p95_ns,
                    "build": moving_stats,
                    "hits": moving_broker.hits(),
                    "misses": moving_broker.misses(),
                    "evictions": moving_broker.evictions(),
                    "retained_output_capacity_bytes": moving_broker.retained_output_capacity_bytes(),
                    "cache_byte_capacity": moving_broker.byte_capacity(),
                },
                "fanout_128": {
                    "cold_ns": fanout_cold_ns,
                    "warm_raw_ns": fanout_warm_samples,
                    "warm_p50_ns": fanout_warm_p50_ns,
                    "warm_p95_ns": fanout_warm_p95_ns,
                    "agents_examined": fanout_agents_examined,
                    "visible_agents": fanout_visible_agents,
                    "canvas_cells": fanout_canvas_cells,
                    "top_k_peak_total": fanout_top_k_peak,
                    "chart_points": fanout_chart_points,
                    "output_capacity_bytes": fanout_output_capacity_bytes,
                    "retained_output_capacity_bytes": fanout_broker.retained_output_capacity_bytes(),
                    "cache_byte_capacity": fanout_broker.byte_capacity(),
                    "hits": fanout_broker.hits(),
                    "misses": fanout_broker.misses(),
                    "evictions": fanout_broker.evictions(),
                },
            });
            eprintln!(
                "{}",
                serde_json::to_string(&evidence)
                    .expect("serialize client projection measurement evidence")
            );

            assert!(
                cold_p95_ns < cold_budget_p95_ns,
                "cold projection p95 {cold_p95_ns}ns exceeded {cold_budget_p95_ns}ns"
            );
            assert!(
                warm_p95_ns < warm_budget_p95_ns,
                "warm projection p95 {warm_p95_ns}ns exceeded {warm_budget_p95_ns}ns"
            );
            assert!(
                moving_p95_ns < moving_budget_p95_ns,
                "moving projection p95 {moving_p95_ns}ns exceeded {moving_budget_p95_ns}ns"
            );
            assert!(
                fanout_cold_ns < fanout_cold_budget_ns,
                "cold 128-client fanout {fanout_cold_ns}ns exceeded {fanout_cold_budget_ns}ns"
            );
            assert!(
                fanout_warm_p95_ns < fanout_warm_budget_p95_ns,
                "warm 128-client fanout p95 {fanout_warm_p95_ns}ns exceeded {fanout_warm_budget_p95_ns}ns"
            );
        }
    }

    #[test]
    fn volatile_journal_releases_the_exact_accepted_allocation_after_receipt_polling() {
        let mut journal = VolatileJournal::default();
        let batch = Arc::new(JournalBatch::new(
            JournalBatchId::new(HostSessionId::new(1), 1),
            None,
            None,
            AppliedCommand {
                tick: Tick(0),
                revisions: HostRevisions::default(),
            },
            None,
            None,
        ));
        let released = Arc::downgrade(&batch);

        assert!(journal.try_admit(&batch).is_accepted());
        let pending = journal.batches();
        assert_eq!(pending.len(), 1);
        assert!(Arc::ptr_eq(&pending[0], &batch));
        drop(pending);
        assert_eq!(Arc::strong_count(&batch), 2);
        assert_eq!(journal.poll_receipts(1).len(), 1);
        assert!(journal.batches().is_empty());
        assert_eq!(Arc::strong_count(&batch), 1);
        drop(batch);
        assert!(released.upgrade().is_none());
    }

    #[test]
    fn non_scientific_churn_cannot_evict_lightweight_scientific_catch_up() {
        let mut event_options = options(true);
        event_options.scientific_event_capacity = 1;
        event_options.volatile_event_history_capacity = 3;
        let mut core = HostCore::new(HostSessionId::new(78), world(0), event_options)
            .expect("churn-isolation host");
        let mut port = core.local_port();
        let mut client = crate::HostClient::new(port.clone());
        let mut slow = client.event_cursor();

        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("first scientific boundary");
        core.drive(ManualInstant::from_nanos(1))
            .expect("first volatile commitment");
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(2))
            .expect("second scientific boundary");
        core.drive(ManualInstant::from_nanos(3))
            .expect("second volatile commitment");

        let gap = match client
            .read_events(&mut slow, usize::MAX)
            .expect("slow event read")
        {
            crate::EventPoll::Gap(gap) => gap,
            other @ crate::EventPoll::Contiguous(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires observed hot-ring expiry.
                panic!("wrapped hot ring must report a gap, got {other:?}")
            }
        };
        let locator = match gap.catch_up {
            crate::EventCatchUpState::Available(locator) => locator,
            other @ crate::EventCatchUpState::Unavailable(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires retained live catch-up.
                panic!("lightweight live catch-up must be available, got {other:?}")
            }
        };
        assert_eq!(locator.range().first, EventSequence::new(1));
        assert_eq!(locator.range().last, EventSequence::new(1));

        for ordinal in 0_u16..32 {
            let mut config = core.world.config().clone();
            config.food_growth_rate = (f32::from(ordinal) + 1.0) / 1_000.0;
            let command_id = u128::from(ordinal) + 100;
            submit(
                &mut port,
                command_id,
                HostCommand::UpdateConfig(Box::new(config)),
            );
            let boundary = u64::from(ordinal) * 2 + 10;
            core.drive(ManualInstant::from_nanos(boundary))
                .expect("non-scientific config journal boundary");
            core.drive(ManualInstant::from_nanos(boundary + 1))
                .expect("non-scientific config receipt boundary");
        }

        let caught_up = client
            .catch_up_events(&mut slow, locator, 1)
            .expect("catch up after config churn");
        let EventCatchUp::Contiguous(page) = caught_up else {
            // ubs:ignore[rust.ownership.panic-macro] — test rejects loss after actual config churn.
            panic!("committed scientific record must survive config churn");
        };
        assert_eq!(page.source, EventPageSource::LiveMemory);
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].event.sequence, EventSequence::new(1));
        assert_eq!(
            page.events[0].commitment,
            EventCommitment::CommittedVolatile
        );
        assert_eq!(slow.last_seen(), EventSequence::new(1));
    }

    #[test]
    fn archived_idempotency_stays_bounded_and_answers_exact_retries_after_durable_archival() {
        let mut core = HostCore::new(HostSessionId::new(91), world(0), options(true))
            .expect("bounded-idempotency host");
        let mut port = core.local_port();
        // Shrink the retention bound so the eviction proof runs in tens of commands
        // rather than thousands.
        core.shared.borrow_mut().archived_retention = 8;

        // Drive 40 unique commands to terminal + durable archival: far more than the
        // live map may retain once lifecycle evidence is durably archived.
        for ordinal in 1_u128..=40 {
            submit(&mut port, ordinal, HostCommand::Step);
            let boundary = u64::try_from(ordinal * 2).expect("test boundary within u64");
            core.drive(ManualInstant::from_nanos(boundary))
                .expect("scientific boundary");
            core.drive(ManualInstant::from_nanos(boundary + 1))
                .expect("volatile commitment");
        }

        {
            let shared = core.shared.borrow();
            assert_eq!(
                shared.commands.len(),
                0,
                "durably-archived terminal commands must not stay in the live map"
            );
            assert_eq!(
                shared.archived_idempotency.len(),
                8,
                "the archived index must be bounded at the retention limit"
            );
            assert_eq!(shared.archived_order.len(), 8);
            // Oldest-first eviction: ids 33..=40 survive, ids 1..=32 are gone.
            for evicted in 1_u128..=32 {
                assert!(
                    !shared
                        .archived_idempotency
                        .contains_key(&CommandId::new(evicted)),
                    "id {evicted} should have been evicted beyond the bound"
                );
            }
        }

        // An exact retry of an archived command replays its archived terminal status.
        let replayed = submit(&mut port, 40, HostCommand::Step);
        assert!(
            matches!(replayed.application(), ApplicationState::Applied(_)),
            "exact archived retry must replay the applied terminal status, got {:?}",
            replayed.application()
        );
        assert!(matches!(
            replayed.journal(),
            JournalState::CommittedVolatile
        ));

        // A changed payload on an archived id collides instead of silently re-executing.
        let mut config = core.world.config().clone();
        config.food_growth_rate = 0.5;
        let collision = port.submit(envelope(40, HostCommand::UpdateConfig(Box::new(config))));
        assert!(
            matches!(collision, Err(HostAccessError::CommandIdCollision { command_id }) if command_id == CommandId::new(40)),
            "changed payload on an archived id must collide, got {collision:?}"
        );

        // An evicted-beyond-the-bound id reads as a fresh command again: bounded
        // idempotency is explicit, and the durable journal outranks it.
        let fresh = submit(&mut port, 1, HostCommand::Step);
        assert!(
            matches!(fresh.application(), ApplicationState::Admitted),
            "an id evicted beyond the retention bound is admitted as fresh"
        );
    }

    #[test]
    fn archived_idempotency_bound_is_invariant_under_long_unique_control_churn() {
        for retention in [1_usize, 2, 7, 32] {
            let mut host_options = options(true);
            host_options.archived_command_capacity = retention;
            let mut core = HostCore::new(
                HostSessionId::new(
                    0x9a00 + u64::try_from(retention).expect("retention fits the session id"),
                ),
                world(0),
                host_options,
            )
            .expect("long-churn bounded-idempotency host");
            let mut port = core.local_port();
            let unique_commands = retention
                .checked_mul(128)
                .and_then(|count| count.checked_add(257))
                .expect("bounded test command count");

            for ordinal in 1..=unique_commands {
                let command_id =
                    u128::try_from(ordinal).expect("bounded command ordinal fits u128");
                submit(&mut port, command_id, HostCommand::Pause);
                let boundary = u64::try_from(ordinal)
                    .expect("bounded command ordinal fits the manual clock")
                    .checked_mul(2)
                    .expect("manual clock boundary does not overflow");
                core.drive(ManualInstant::from_nanos(boundary))
                    .expect("control command application boundary");
                core.drive(ManualInstant::from_nanos(boundary + 1))
                    .expect("control command archival boundary");

                let shared = core.shared.borrow();
                let expected_retained = ordinal.min(retention);
                assert!(
                    shared.commands.is_empty(),
                    "terminal command {ordinal} escaped archival at retention {retention}"
                );
                assert_eq!(
                    shared.archived_idempotency.len(),
                    expected_retained,
                    "archived authority exceeded retention {retention} after {ordinal} unique ids"
                );
                assert_eq!(shared.archived_order.len(), expected_retained);
            }

            let shared = core.shared.borrow();
            assert!(
                !shared.archived_idempotency.contains_key(&CommandId::new(1)),
                "oldest id survived churn far beyond retention {retention}"
            );
            assert!(
                shared.archived_idempotency.contains_key(&CommandId::new(
                    u128::try_from(unique_commands).expect("bounded command count fits u128")
                )),
                "newest id was not retained at retention {retention}"
            );
        }
    }

    struct ScriptedCommandAuthority {
        outcomes: Mutex<HashMap<CommandId, VecDeque<CommandAuthorityLookup>>>,
    }

    impl CommandAuthorityReader for ScriptedCommandAuthority {
        fn resolve_for_submit(
            &self,
            envelope: &CommandEnvelope,
            _envelope_digest: [u8; blake3::OUT_LEN],
            _policy: CommandClaimPolicy,
        ) -> CommandAuthorityLookup {
            self.resolve_status(envelope.command_id)
        }

        fn resolve_status(&self, command_id: CommandId) -> CommandAuthorityLookup {
            self.outcomes
                .lock()
                .expect("scripted command authority lock")
                .get_mut(&command_id)
                .and_then(VecDeque::pop_front)
                .unwrap_or(CommandAuthorityLookup::Absent)
        }
    }

    struct AuthorityBackedVolatileJournal {
        inner: VolatileJournal,
        authority: Arc<dyn CommandAuthorityReader>,
    }

    impl JournalPort for AuthorityBackedVolatileJournal {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            self.inner.try_admit(batch)
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            self.inner.poll_receipts(limit)
        }

        fn event_reader(&self, session_id: HostSessionId) -> Option<Arc<dyn EventJournalReader>> {
            self.inner.event_reader(session_id)
        }

        fn command_authority_reader(
            &self,
            _session_id: HostSessionId,
        ) -> Option<Arc<dyn CommandAuthorityReader>> {
            Some(Arc::clone(&self.authority))
        }

        fn shutdown_commit_requirement(&self) -> ShutdownCommitRequirement {
            self.inner.shutdown_commit_requirement()
        }
    }

    struct DurableJournalWithoutAuthority {
        inner: VolatileJournal,
    }

    impl JournalPort for DurableJournalWithoutAuthority {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            self.inner.try_admit(batch)
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            self.inner.poll_receipts(limit)
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::DurableRequired
        }
    }

    #[test]
    fn durable_cache_miss_never_admits_until_authority_resolves() {
        let command_id = CommandId::from_client_sequence(0x51, 7);
        let envelope = CommandEnvelope::new(command_id, HostCommand::Step);
        let digest = command_envelope_digest(&envelope).expect("canonical envelope digest");
        let boundary = AppliedCommand {
            tick: Tick(23),
            revisions: HostRevisions {
                control: ControlRevision::new(4),
                scientific: ScientificRevision::new(23),
                config: ConfigRevision::new(2),
            },
        };
        let authority = JournaledCommandAuthority::try_new(
            command_id,
            digest,
            Some(AdmissionSequence::new(9)),
            ApplicationState::Applied(boundary),
            JournalState::Durable,
        )
        .expect("valid durable authority");
        let scripted = Arc::new(ScriptedCommandAuthority {
            outcomes: Mutex::new(HashMap::from([(
                command_id,
                VecDeque::from([
                    CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Pending),
                    CommandAuthorityLookup::Found(authority.clone()),
                ]),
            )])),
        });
        let core = HostCore::with_journal(
            HostSessionId::new(0x5151),
            world(0),
            options(true),
            Box::new(AuthorityBackedVolatileJournal {
                inner: VolatileJournal::with_capacity(64),
                authority: scripted,
            }),
        )
        .expect("authority-backed host");
        let mut port = core.local_port();
        let before_digest = core
            .world
            .world_digest_v1()
            .expect("pre-lookup deterministic world digest");

        let pending = port.submit(envelope.clone());
        assert!(matches!(
            pending,
            Err(HostAccessError::CommandAuthorityLookup {
                command_id: pending_id,
                failure: CommandAuthorityLookupFailure::Pending,
            }) if pending_id == command_id
        ));
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(
            core.world
                .world_digest_v1()
                .expect("post-pending deterministic world digest"),
            before_digest
        );

        assert_eq!(
            port.submit(envelope).expect("resolved exact durable retry"),
            authority.status().clone()
        );
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(
            port.command_status(command_id)
                .expect("durable status lookup"),
            Some(authority.status().clone())
        );
        assert!(matches!(
            port.submit(CommandEnvelope::new(command_id, HostCommand::Pause)),
            Err(HostAccessError::CommandIdCollision {
                command_id: collision_id,
            }) if collision_id == command_id
        ));
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(
            core.world
                .world_digest_v1()
                .expect("post-collision deterministic world digest"),
            before_digest
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table proves every terminal durable-authority failure preserves the same complete host boundary"
    )]
    fn terminal_authority_failure_is_correlated_without_failing_the_owner_drive() {
        let failures = [
            CommandAuthorityLookupFailure::Timeout {
                waited: std::time::Duration::from_millis(17),
            },
            CommandAuthorityLookupFailure::Unavailable {
                message: "storage command-authority reply lane disconnected".to_owned(),
            },
            CommandAuthorityLookupFailure::Ambiguous { matches: 2 },
            CommandAuthorityLookupFailure::Corrupt {
                message: "duplicate terminal command authority".to_owned(),
            },
        ];

        for (offset, failure) in failures.into_iter().enumerate() {
            let offset = u64::try_from(offset).expect("authority failure offset fits u64");
            let command_id = CommandId::from_client_sequence(0x52, 8 + offset);
            let envelope = CommandEnvelope::new(command_id, HostCommand::Step);
            let scripted = Arc::new(ScriptedCommandAuthority {
                outcomes: Mutex::new(HashMap::from([(
                    command_id,
                    VecDeque::from([
                        CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Pending),
                        CommandAuthorityLookup::Failed(failure.clone()),
                        CommandAuthorityLookup::Claimed,
                    ]),
                )])),
            });
            let mut core = HostCore::with_journal(
                HostSessionId::new(0x5252 + offset),
                world(0),
                options(true),
                Box::new(AuthorityBackedVolatileJournal {
                    inner: VolatileJournal::with_capacity(64),
                    authority: scripted.clone(),
                }),
            )
            .expect("authority-backed host");
            let mut port = core.local_port();
            let before_admission = core.admission_cursor();
            let before_tick = core.world_tick();
            let before_digest = core
                .world
                .world_digest_v1()
                .expect("pre-lookup deterministic world digest");
            let before_snapshot = core.latest_snapshot();
            let before_revisions = before_snapshot.revisions;
            let before_lifecycle = before_snapshot.lifecycle;

            assert!(matches!(
                port.submit(envelope.clone()),
                Err(HostAccessError::CommandAuthorityLookup {
                    command_id: pending_id,
                    failure: CommandAuthorityLookupFailure::Pending,
                }) if pending_id == command_id
            ));
            core.drive(ManualInstant::from_nanos(0))
                .expect("terminal lookup outcome must not fail the sole owner drive");
            core.drive(ManualInstant::from_nanos(0))
                .expect("a resolved failure must not be polled again without caller retry");

            let remaining = scripted
                .outcomes
                .lock()
                .expect("scripted outcomes lock")
                .get(&command_id)
                .map_or(0, VecDeque::len);
            assert_eq!(remaining, 1, "the later claim must remain unconsumed");
            assert_eq!(port.queue_depth(), 0);
            assert_eq!(core.pending_command_authority_id(), None);
            assert_eq!(core.admission_cursor(), before_admission);
            assert_eq!(core.world_tick(), before_tick);
            assert_eq!(core.latest_snapshot().revisions, before_revisions);
            assert_eq!(core.latest_snapshot().lifecycle, before_lifecycle);
            assert_eq!(
                core.world
                    .world_digest_v1()
                    .expect("post-failure deterministic world digest"),
                before_digest
            );
            assert_eq!(
                port.submit(envelope),
                Err(HostAccessError::CommandAuthorityLookup {
                    command_id,
                    failure: failure.clone(),
                })
            );
            assert_eq!(port.queue_depth(), 0);
            assert_eq!(core.admission_cursor(), before_admission);
            assert_eq!(core.world_tick(), before_tick);
            assert_eq!(core.latest_snapshot().revisions, before_revisions);
            assert_eq!(core.latest_snapshot().lifecycle, before_lifecycle);
            assert_eq!(
                core.world
                    .world_digest_v1()
                    .expect("exact failure retry leaves deterministic world unchanged"),
                before_digest
            );
        }
    }

    #[test]
    fn durable_required_journal_without_authority_reader_fails_closed() {
        let session_id = HostSessionId::new(0x525f);
        let command_id = CommandId::from_client_sequence(0x52, 0xff);
        let core = HostCore::with_journal(
            session_id,
            world(0),
            options(true),
            Box::new(DurableJournalWithoutAuthority {
                inner: VolatileJournal::with_capacity(64),
            }),
        )
        .expect("durable-required host without an authority reader");
        let mut port = core.local_port();
        let before_admission = core.admission_cursor();
        let before_tick = core.world_tick();
        let before_digest = core
            .world
            .world_digest_v1()
            .expect("pre-submission deterministic world digest");
        let before_snapshot = core.latest_snapshot();
        let before_revisions = before_snapshot.revisions;
        let before_lifecycle = before_snapshot.lifecycle;

        assert_eq!(
            port.submit(CommandEnvelope::new(command_id, HostCommand::Step)),
            Err(HostAccessError::CommandAuthorityLookup {
                command_id,
                failure: CommandAuthorityLookupFailure::Unavailable {
                    message: "durable journal exposes no command-authority reader".to_owned(),
                },
            })
        );
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(core.pending_command_authority_id(), None);
        assert_eq!(core.admission_cursor(), before_admission);
        assert_eq!(core.world_tick(), before_tick);
        assert_eq!(core.latest_snapshot().revisions, before_revisions);
        assert_eq!(core.latest_snapshot().lifecycle, before_lifecycle);
        assert_eq!(
            core.world
                .world_digest_v1()
                .expect("missing authority leaves deterministic world unchanged"),
            before_digest
        );
    }

    #[test]
    fn shutdown_cancels_pending_non_shutdown_authority_without_applying_it() {
        let command_id = CommandId::from_client_sequence(0x53, 9);
        let session_id = HostSessionId::new(0x5353);
        let shutdown_id =
            CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, session_id.get());
        let envelope = CommandEnvelope::new(command_id, HostCommand::Step);
        let scripted = Arc::new(ScriptedCommandAuthority {
            outcomes: Mutex::new(HashMap::from([
                (
                    command_id,
                    VecDeque::from([CommandAuthorityLookup::Failed(
                        CommandAuthorityLookupFailure::Pending,
                    )]),
                ),
                (
                    shutdown_id,
                    VecDeque::from([CommandAuthorityLookup::Claimed]),
                ),
            ])),
        });
        let mut core = HostCore::with_journal(
            session_id,
            world(0),
            options(true),
            Box::new(AuthorityBackedVolatileJournal {
                inner: VolatileJournal::with_capacity(64),
                authority: scripted,
            }),
        )
        .expect("authority-backed host");
        let mut port = core.local_port();
        let before_digest = core
            .world
            .world_digest_v1()
            .expect("pre-cancellation deterministic world digest");

        assert!(matches!(
            port.submit(envelope.clone()),
            Err(HostAccessError::CommandAuthorityLookup {
                command_id: pending_id,
                failure: CommandAuthorityLookupFailure::Pending,
            }) if pending_id == command_id
        ));
        let shutdown = core
            .request_shutdown()
            .expect("host-owned shutdown must replace the cancelled lookup");
        assert_eq!(shutdown.command_id(), shutdown_id);
        assert_eq!(core.pending_command_authority_id(), None);
        assert!(matches!(
            port.submit(envelope),
            Err(HostAccessError::CommandAuthorityLookup {
                command_id: cancelled_id,
                failure: CommandAuthorityLookupFailure::Cancelled,
            }) if cancelled_id == command_id
        ));

        core.drive(ManualInstant::from_nanos(0))
            .expect("ordered shutdown boundary");
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(
            core.world
                .world_digest_v1()
                .expect("post-cancellation deterministic world digest"),
            before_digest
        );
    }

    #[test]
    fn shutdown_command_is_never_evicted_from_the_live_map() {
        let mut core = HostCore::new(HostSessionId::new(92), world(0), options(true))
            .expect("shutdown-retention host");
        let mut port = core.local_port();
        core.shared.borrow_mut().archived_retention = 1;

        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(2))
            .expect("scientific boundary");
        core.drive(ManualInstant::from_nanos(3))
            .expect("volatile commitment");
        submit(&mut port, 2, HostCommand::Shutdown);
        core.drive(ManualInstant::from_nanos(4))
            .expect("shutdown boundary");
        core.drive(ManualInstant::from_nanos(5))
            .expect("shutdown commitment");

        let shared = core.shared.borrow();
        assert!(
            shared.commands.contains_key(&CommandId::new(2)),
            "the pending shutdown command must never be evicted"
        );
    }

    #[test]
    fn composite_playback_applies_once_and_rejects_invalid_speed_before_mutation() {
        let (mut core, mut port) = host(true);
        let command = HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
            paused: Some(false),
            speed_multiplier: Some(2.0),
            step_once: true,
        });
        let initial = core.latest_snapshot();
        let receipt = submit(&mut port, 701, command.clone());
        let driven = core
            .drive(ManualInstant::from_nanos(0))
            .expect("combined playback boundary");
        assert_eq!(driven.scientific_steps, 1);
        let applied = core.latest_snapshot();
        assert_eq!(applied.world.tick, initial.world.tick + 1);
        assert_eq!(
            applied.revisions.control.get(),
            initial.revisions.control.get() + 1
        );
        assert!(
            applied.playback.paused,
            "explicit step ends paused even when resume was requested"
        );
        assert_eq!(
            applied.playback.speed_multiplier.to_bits(),
            2.0_f32.to_bits()
        );
        submit(&mut port, 701, command);
        core.drive(ManualInstant::from_nanos(10))
            .expect("same identity retry");
        assert_eq!(core.world_tick(), Tick(applied.world.tick));
        assert!(matches!(
            port.command_status(receipt.command_id())
                .expect("status lookup")
                .expect("retained status")
                .application(),
            ApplicationState::Applied(_)
        ));

        let invalid = submit(
            &mut port,
            702,
            HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                paused: Some(false),
                speed_multiplier: Some(f32::NAN),
                step_once: true,
            }),
        );
        assert!(matches!(
            invalid.application(),
            ApplicationState::Rejected(_)
        ));
        core.drive(ManualInstant::from_nanos(20))
            .expect("rejection audit");
        assert_eq!(core.world_tick(), Tick(applied.world.tick));
        assert_eq!(core.latest_snapshot().playback, applied.playback);
    }

    #[test]
    fn owner_auto_pause_observes_each_tick_even_during_catch_up() {
        for should_pause in [false, true] {
            let mut config = world(0).config().clone();
            config.control.auto_pause_population_below = should_pause.then_some(0);
            let world = WorldState::new(config).expect("auto-pause world");
            let mut core = HostCore::new(HostSessionId::new(93), world, options(false))
                .expect("auto-pause host");
            core.drive(ManualInstant::from_nanos(0)).expect("epoch");
            let result = core
                .drive(ManualInstant::from_nanos(100))
                .expect("catch up");
            assert_eq!(result.scientific_steps, if should_pause { 1 } else { 4 });
            assert_eq!(core.latest_snapshot().playback.paused, should_pause);
            assert_eq!(
                core.latest_snapshot().auto_pause_reason.as_deref(),
                should_pause.then_some("Tick 1: population 0 at or below 0")
            );
            if should_pause {
                assert_eq!(
                    core.drive(ManualInstant::from_nanos(200))
                        .expect("paused observation")
                        .scientific_steps,
                    0
                );
            }
        }
    }

    #[test]
    fn auto_pause_reason_waits_for_a_matching_stopped_publication() {
        let mut config = world(0).config().clone();
        config.control.auto_pause_population_below = Some(0);
        let world = WorldState::new(config).unwrap();
        let mut core = HostCore::new(HostSessionId::new(0xa071), world, options(false)).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let publication = core.latest_snapshot();
        assert!(!publication.playback.paused);
        assert_eq!(publication.world.tick, 0);
        assert!(publication.auto_pause_reason.is_none());

        let next_snapshot = core.next_snapshot;
        core.next_snapshot = SnapshotRevision::new(u64::MAX);
        assert!(matches!(
            core.drive(ManualInstant::from_nanos(100)),
            Err(HostAccessError::ProtocolViolation { message })
                if message == "snapshot revision exhausted"
        ));
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(core.auto_pause, Some(AutoPauseRule::LowPopulation(0)));
        assert!(Arc::ptr_eq(&publication, &core.latest_snapshot()));
        assert!(core.latest_snapshot().auto_pause_reason.is_none());
        assert!(
            core.auto_pause_reason().is_none(),
            "an unpublished stop must not be attached to the old running frame"
        );

        core.next_snapshot = next_snapshot;
        assert_eq!(
            core.drive(ManualInstant::from_nanos(100))
                .unwrap()
                .scientific_steps,
            0
        );
        assert_eq!(core.latest_snapshot().world.tick, 1);
        assert!(core.latest_snapshot().playback.paused);
        assert_eq!(
            core.auto_pause_reason().as_deref(),
            Some("Tick 1: population 0 at or below 0")
        );
        assert_eq!(
            core.latest_snapshot().auto_pause_reason,
            core.auto_pause_reason()
        );
        assert!(
            publication.auto_pause_reason.is_none(),
            "the retained running publication cannot acquire a later trigger"
        );
    }

    #[test]
    fn explicit_step_clears_published_auto_pause_without_disabling_rules() {
        let mut config = world(0).config().clone();
        config.control.auto_pause_population_below = Some(0);
        let mut core = HostCore::new(
            HostSessionId::new(0xa072),
            WorldState::new(config).unwrap(),
            options(false),
        )
        .unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.drive(ManualInstant::from_nanos(100)).unwrap();
        let trigger = core.latest_snapshot();
        assert_eq!(
            trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: population 0 at or below 0")
        );

        settle_continuation_command(&mut core, envelope(1, HostCommand::Step), 100);
        let stepped = core.latest_snapshot();
        assert_eq!(stepped.world.tick, 2);
        assert!(stepped.playback.paused);
        assert!(stepped.auto_pause_reason.is_none());
        assert!(core.auto_pause_reason().is_none());
        assert_eq!(stepped.config.control.auto_pause_population_below, Some(0));
        assert_eq!(
            trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: population 0 at or below 0"),
            "a retained publication keeps its original diagnosis"
        );
        settle_continuation_command(&mut core, envelope(2, HostCommand::Pause), 100);
        assert_eq!(core.latest_snapshot().world.tick, 2);
        assert!(core.latest_snapshot().auto_pause_reason.is_none());
    }

    #[test]
    fn real_spike_hit_publishes_its_completed_trigger_and_run_overrides_it() {
        struct SpikeBrain;

        impl BrainRunner for SpikeBrain {
            fn kind(&self) -> &'static str {
                "runtime.pause-rule-spike"
            }

            fn tick(&mut self, _inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
                let mut outputs = [0.0; OUTPUT_SIZE];
                outputs[scriptbots_core::OutputChannel::SpikeTarget.index()] = 1.0;
                outputs
            }

            fn state_digest(&self) -> Option<u64> {
                Some(0xa076)
            }
        }

        let mut config = sensing_failure_world().config().clone();
        config.control.auto_pause_on_spike_hit = true;
        config.spike_radius = 20.0;
        config.spike_damage = 0.1;
        config.spike_energy_cost = 0.0;
        config.spike_min_length = 0.1;
        config.spike_alignment_cosine = 0.1;
        config.spike_speed_damage_bonus = 0.0;
        config.spike_length_damage_bonus = 0.0;
        let mut world = WorldState::new(config).unwrap();
        let attacker = world
            .try_spawn_agent_with(
                AgentData {
                    position: Position::new(10.0, 10.0),
                    spike_length: 1.0,
                    ..AgentData::default()
                },
                |runtime| {
                    runtime.herbivore_tendency = 0.0;
                    runtime.energy = 1.0;
                },
            )
            .unwrap();
        let victim = world
            .try_spawn_agent_with(
                AgentData {
                    position: Position::new(15.0, 10.0),
                    ..AgentData::default()
                },
                |runtime| {
                    runtime.herbivore_tendency = 1.0;
                    runtime.energy = 1.0;
                },
            )
            .unwrap();
        let registry = world.brain_registry_mut().unwrap();
        let attacker_family =
            registry.register_with_state_digest("runtime.pause-rule-spike", 0xa076, |_rng| {
                Ok(Box::new(SpikeBrain))
            });
        let victim_family = registry.register_with_state_digest(
            "runtime.projection",
            PROJECTION_BRAIN_DIGEST,
            |_rng| Ok(Box::new(ProjectionBrain)),
        );
        assert!(world.bind_agent_brain(attacker, attacker_family).unwrap());
        assert!(world.bind_agent_brain(victim, victim_family).unwrap());
        let mut core = HostCore::new(HostSessionId::new(0xa076), world, options(false)).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(
            core.drive(ManualInstant::from_nanos(100))
                .unwrap()
                .scientific_steps,
            1
        );
        let trigger = core.latest_snapshot();
        assert_eq!(trigger.world.tick, 1);
        assert_eq!(trigger.completed_summary.as_ref().unwrap().spike_hits, 1);
        assert_eq!(
            trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: 1 spike hits")
        );
        settle_continuation_command(&mut core, envelope(1, HostCommand::Resume), 100);
        assert!(core.latest_snapshot().auto_pause_reason.is_none());
        assert!(
            core.drive(ManualInstant::from_nanos(200))
                .unwrap()
                .scientific_steps
                > 1
        );
        assert_eq!(
            core.latest_snapshot()
                .completed_summary
                .as_ref()
                .unwrap()
                .spike_hits,
            1
        );
        assert!(core.latest_snapshot().auto_pause_reason.is_none());
    }

    #[test]
    fn incomplete_step_fault_cannot_keep_an_old_auto_pause_diagnosis() {
        let mut world = sensing_failure_world();
        let mut config = world.config().clone();
        config.control.auto_pause_population_below = Some(1);
        world.apply_config_update(config).unwrap();
        let mut core = HostCore::new(HostSessionId::new(0xa073), world, options(false)).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.drive(ManualInstant::from_nanos(100)).unwrap();
        let trigger = core.latest_snapshot();
        assert_eq!(
            trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: population 1 at or below 1")
        );
        core.world
            .set_sense_provider(Box::new(FailingSenseProvider {
                malformed: false,
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }));
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(100)).unwrap();
        let faulted = core.latest_snapshot();
        assert!(matches!(faulted.health, HostHealth::Faulted(_)));
        assert_eq!(faulted.world, trigger.world);
        assert!(faulted.playback.paused);
        assert!(faulted.auto_pause_reason.is_none());
        assert!(core.auto_pause_reason().is_none());
        assert!(trigger.auto_pause_reason.is_some());
    }

    #[test]
    fn host_checkpoint_preserves_published_auto_pause_and_run_override() {
        let mut config = world(0).config().clone();
        config.control.auto_pause_population_below = Some(0);
        let mut original = HostCore::new(
            HostSessionId::new(0xa074),
            WorldState::new(config).unwrap(),
            options(false),
        )
        .unwrap();
        original.drive(ManualInstant::from_nanos(0)).unwrap();
        original.drive(ManualInstant::from_nanos(100)).unwrap();
        settle_continuation_command(
            &mut original,
            envelope(1, HostCommand::FlushPersistence),
            100,
        );
        let triggered = original.latest_snapshot();
        let paired = original.capture_volatile_host_checkpoint_v1().unwrap();
        let encoded = paired.encode().unwrap();
        let decoded = VolatileHostCheckpointV1::decode(&encoded).unwrap();
        assert_eq!(decoded.encode().unwrap(), encoded);
        assert_eq!(
            decoded.host.state.snapshot.auto_pause_reason.as_deref(),
            Some("Tick 1: population 0 at or below 0")
        );
        let world = decoded
            .host_checkpoint()
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let mut restored = HostCore::restore_volatile_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            None,
            ManualInstant::from_nanos(1_000),
        )
        .unwrap();
        assert_eq!(restored.latest_snapshot().as_ref(), triggered.as_ref());
        assert_eq!(restored.auto_pause_reason(), triggered.auto_pause_reason);
        settle_continuation_command(&mut restored, envelope(2, HostCommand::Resume), 1_000);
        assert!(restored.latest_snapshot().auto_pause_reason.is_none());
        assert!(!restored.latest_snapshot().playback.paused);
        assert!(
            restored
                .drive(ManualInstant::from_nanos(1_100))
                .unwrap()
                .scientific_steps
                > 1
        );
        assert!(restored.latest_snapshot().auto_pause_reason.is_none());
        assert_eq!(
            restored.latest_snapshot().config.control,
            triggered.config.control
        );
        assert_eq!(
            triggered.auto_pause_reason.as_deref(),
            Some("Tick 1: population 0 at or below 0")
        );
    }

    #[test]
    fn host_checkpoint_refuses_missing_or_forged_auto_pause_publications() {
        let mut config = world(0).config().clone();
        config.control.auto_pause_population_below = Some(0);
        let mut core = HostCore::new(
            HostSessionId::new(0xa075),
            WorldState::new(config).unwrap(),
            options(false),
        )
        .unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.drive(ManualInstant::from_nanos(100)).unwrap();
        settle_continuation_command(&mut core, envelope(1, HostCommand::FlushPersistence), 100);
        let checkpoint = core.capture_host_checkpoint_v1().unwrap();
        let encoded = checkpoint.encode().unwrap();
        for (reason, expected_path) in [
            (None, "payload.decode"),
            (Some(serde_json::Value::Null), "owner.auto_pause_reason"),
            (
                Some(serde_json::json!("Tick 2: population 0 at or below 0")),
                "owner.auto_pause_reason",
            ),
            (Some(serde_json::json!("")), "payload.decode"),
            (
                Some(serde_json::json!(
                    "x".repeat(crate::MAX_AUTO_PAUSE_REASON_BYTES + 1)
                )),
                "payload.decode",
            ),
        ] {
            let mut wire: HostCheckpointWireV1 = postcard::from_bytes(&encoded).unwrap();
            let mut payload: serde_json::Value = serde_json::from_slice(&wire.payload).unwrap();
            let snapshot = payload["snapshot"].as_object_mut().unwrap();
            if let Some(reason) = reason {
                snapshot.insert("auto_pause_reason".to_owned(), reason);
            } else {
                snapshot.remove("auto_pause_reason");
            }
            wire.payload = serde_json::to_vec(&payload).unwrap();
            wire.payload_blake3 = *blake3::hash(&wire.payload).as_bytes();
            assert!(
                matches!(
                    HostCheckpointV1::decode(&postcard::to_allocvec(&wire).unwrap()),
                    Err(HostCheckpointError::Contract { path, .. }) if path == expected_path
                ),
                "recomputed checksums cannot authorize an absent or invented trigger"
            );
        }
        let mut without_latch = checkpoint;
        without_latch.state.auto_pause = None;
        assert!(matches!(
            without_latch.encode(),
            Err(HostCheckpointError::Contract {
                path: "owner.auto_pause_reason",
                ..
            })
        ));
    }

    #[test]
    fn pause_reason_uses_completed_counts_and_inclusive_limits() {
        let (mut core, _) = host(false);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.drive(ManualInstant::from_nanos(100)).unwrap();
        let mut summary = core.latest_completed_summary.unwrap();
        summary.max_age = 9;
        summary.agent_count = 3;
        summary.spike_hits = 0;
        let policy = scriptbots_core::ControlSettings {
            auto_pause_on_spike_hit: true,
            auto_pause_age_above: Some(10),
            auto_pause_population_below: Some(2),
        };
        assert_eq!(AutoPauseRule::triggered(&policy, &summary, None), None);
        summary.agent_count = 2;
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, None),
            Some(AutoPauseRule::LowPopulation(2))
        );
        summary.max_age = 10;
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, None),
            Some(AutoPauseRule::MaxAge(10))
        );
        summary.spike_hits = 1;
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, None),
            Some(AutoPauseRule::SpikeHit)
        );

        let mut previous = summary.clone();
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, Some(&previous)),
            None
        );
        previous.agent_count = 3;
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, Some(&previous)),
            Some(AutoPauseRule::LowPopulation(2))
        );
        previous.spike_hits = 0;
        assert_eq!(
            AutoPauseRule::triggered(&policy, &summary, Some(&previous)),
            Some(AutoPauseRule::SpikeHit)
        );
    }

    #[test]
    fn new_pause_rule_interrupts_an_acknowledged_population_condition() {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            closed: true,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            aging_tick_interval: 1,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            control: scriptbots_core::ControlSettings {
                auto_pause_on_spike_hit: true,
                auto_pause_age_above: Some(3),
                auto_pause_population_below: Some(1),
            },
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world.try_spawn_agent(AgentData::default()).unwrap();
        let mut core = HostCore::new(HostSessionId::new(0xa070), world, options(false)).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(
            core.drive(ManualInstant::from_nanos(100))
                .unwrap()
                .scientific_steps,
            1
        );
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(core.auto_pause, Some(AutoPauseRule::LowPopulation(1)));
        let population_trigger = core.latest_snapshot();
        assert_eq!(
            population_trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: population 1 at or below 1")
        );

        settle_continuation_command(&mut core, envelope(1, HostCommand::Resume), 100);
        assert!(core.auto_pause_reason().is_none());
        assert!(core.latest_snapshot().auto_pause_reason.is_none());
        assert_eq!(
            core.drive(ManualInstant::from_nanos(200))
                .unwrap()
                .scientific_steps,
            2,
            "catch-up must stop when the independent age rule first matches"
        );
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(core.auto_pause, Some(AutoPauseRule::MaxAge(3)));
        assert_eq!(
            core.auto_pause_reason().as_deref(),
            Some("Tick 3: maximum age 3 reached 3")
        );
        assert_eq!(
            core.latest_snapshot().auto_pause_reason,
            core.auto_pause_reason()
        );
        assert_eq!(
            population_trigger.auto_pause_reason.as_deref(),
            Some("Tick 1: population 1 at or below 1")
        );
        assert!(core.latest_snapshot().playback.paused);

        settle_continuation_command(&mut core, envelope(2, HostCommand::Resume), 200);
        assert_eq!(
            core.drive(ManualInstant::from_nanos(300))
                .unwrap()
                .scientific_steps,
            4
        );
        assert_eq!(core.world_tick(), Tick(7));
        assert!(core.auto_pause_reason().is_none());
        assert!(!core.latest_snapshot().playback.paused);
    }

    #[test]
    fn run_advances_past_the_same_trigger_without_changing_configuration() {
        for resume in [
            HostCommand::Resume,
            HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                paused: Some(false),
                speed_multiplier: Some(1.25),
                step_once: false,
            }),
        ] {
            let mut config = world(0).config().clone();
            config.control.auto_pause_population_below = Some(0);
            config.control.auto_pause_age_above = Some(0);
            config.control.auto_pause_on_spike_hit = true;
            let world = WorldState::new(config).expect("auto-pause world");
            let mut core = HostCore::new(HostSessionId::new(94), world, options(false))
                .expect("auto-pause host");
            let mut port = core.local_port();
            core.drive(ManualInstant::from_nanos(0)).expect("epoch");
            assert_eq!(
                core.drive(ManualInstant::from_nanos(100))
                    .unwrap()
                    .scientific_steps,
                1
            );
            assert!(core.latest_snapshot().playback.paused);
            submit(&mut port, 1, HostCommand::SetSpeed(0.0));
            submit(&mut port, 2, resume);
            core.drive(ManualInstant::from_nanos(200)).expect("Run");
            assert!(matches!(
                status(&mut port, 2).application(),
                ApplicationState::Applied(_)
            ));
            let published = core.latest_snapshot();
            assert!(!published.playback.paused);
            assert!(published.playback.speed_multiplier >= 1.0);
            assert_eq!(published.revisions.config, ConfigRevision::new(0));
            assert!(published.config.control.auto_pause_on_spike_hit);
            assert_eq!(published.config.control.auto_pause_age_above, Some(0));
            assert_eq!(
                published.config.control.auto_pause_population_below,
                Some(0)
            );
            assert!(
                core.drive(ManualInstant::from_nanos(300))
                    .unwrap()
                    .scientific_steps
                    > 1
            );
            assert!(!core.latest_snapshot().playback.paused);
        }
    }

    #[test]
    fn startup_resume_leaves_auto_pause_armed_until_it_triggers() {
        let mut config = world(0).config().clone();
        config.control.auto_pause_population_below = Some(0);
        let world = WorldState::new(config).expect("auto-pause world");
        let mut core =
            HostCore::new(HostSessionId::new(95), world, options(true)).expect("auto-pause host");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Resume);
        core.drive(ManualInstant::from_nanos(0)).expect("start");
        assert!(!core.latest_snapshot().playback.paused);
        assert_eq!(
            core.latest_snapshot()
                .config
                .control
                .auto_pause_population_below,
            Some(0)
        );
        core.drive(ManualInstant::from_nanos(100))
            .expect("first automatic pause");
        assert_eq!(core.world_tick(), Tick(1));
        assert!(core.latest_snapshot().playback.paused);
    }

    #[test]
    fn run_reports_a_latched_fault_without_changing_the_paused_world() {
        let (mut core, mut port) = host(true);
        core.latched_fault = Some(HostFault::Scientific {
            tick: Tick(0),
            code: "test_stop".to_owned(),
            message: "incomplete scientific step".to_owned(),
        });
        submit(&mut port, 1, HostCommand::Resume);
        core.drive(ManualInstant::from_nanos(0))
            .expect("faulted Run");
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Failed(failure) if failure.code == "science_blocked"
        ));
        assert!(core.latest_snapshot().playback.paused);
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(
            core.latest_snapshot().revisions.config,
            ConfigRevision::new(0)
        );
    }

    #[test]
    fn finite_run_clamps_catch_up_and_uses_ordered_shutdown() {
        let mut core = HostCore::new(
            HostSessionId::new(7),
            world(0),
            HostCoreOptions {
                stop_at_tick: Some(Tick(3)),
                ..options(false)
            },
        )
        .expect("finite owner");
        let mut port = core.local_port();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let receipt = core.drive(ManualInstant::from_nanos(1_000)).unwrap();
        assert_eq!(receipt.scientific_steps, 3);
        assert_eq!(receipt.automatic_steps_due, 100);
        assert_eq!(receipt.automatic_steps_skipped, 97);
        assert_eq!(core.world_tick(), Tick(3));
        assert!(core.latest_snapshot().playback.paused);
        assert!(core.shutdown_command_id().is_some());
        assert!(core.health().fault().is_none());
        assert!(matches!(
            submit(&mut port, 91, HostCommand::Step).application(),
            ApplicationState::Rejected(RejectionReason::HostStopping)
        ));

        let (mut oracle, _) = host(false);
        oracle.drive(ManualInstant::from_nanos(0)).unwrap();
        oracle.drive(ManualInstant::from_nanos(30)).unwrap();
        assert_eq!(
            core.scientific_digest_v1().unwrap(),
            oracle.scientific_digest_v1().unwrap(),
            "the horizon must not change the science at the last legal tick"
        );
        for now in 1_001..=1_004 {
            core.drive(ManualInstant::from_nanos(now)).unwrap();
        }
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(core.drive_interest(), HostDriveInterest::Terminated);
        assert_eq!(
            core.shutdown_command_status().unwrap().journal(),
            &JournalState::CommittedVolatile
        );
    }

    #[test]
    fn finite_run_refuses_queued_steps_resumes_and_world_changes_at_the_boundary() {
        let mut core = HostCore::new(
            HostSessionId::new(7),
            world(0),
            HostCoreOptions {
                stop_at_tick: Some(Tick(2)),
                ..options(true)
            },
        )
        .unwrap();
        let original_growth = core.world.config().food_growth_rate;
        let mut config = core.world.config().clone();
        config.food_growth_rate = original_growth + 0.1;
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(
            &mut port,
            2,
            HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                step_once: true,
                ..Default::default()
            }),
        );
        submit(&mut port, 3, HostCommand::Resume);
        submit(
            &mut port,
            4,
            HostCommand::UpdateSimulation(scriptbots_core::SimulationCommand {
                step_once: true,
                paused: Some(false),
                speed_multiplier: Some(7.0),
            }),
        );
        submit(
            &mut port,
            5,
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.5,
            },
        );
        submit(&mut port, 6, HostCommand::UpdateConfig(Box::new(config)));
        let receipt = core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(receipt.scientific_steps, 2);
        assert_eq!(core.world_tick(), Tick(2));
        assert_eq!(applied(&status(&mut port, 1)).tick, Tick(1));
        assert_eq!(applied(&status(&mut port, 2)).tick, Tick(2));
        for id in 3..=6 {
            assert!(matches!(
                status(&mut port, id).application(),
                ApplicationState::Failed(failure) if failure.code == "tick_limit_reached"
            ));
        }
        assert_eq!(core.world.config().food_growth_rate, original_growth);
        assert_eq!(core.playback.speed_multiplier, 1.0);
        assert!(core.playback.paused);
        assert!(core.health().fault().is_none());
        for now in 1..=4 {
            core.drive(ManualInstant::from_nanos(now)).unwrap();
        }
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(core.world_tick(), Tick(2));
    }

    #[test]
    fn finite_run_zero_horizon_shuts_down_without_starting_science() {
        let mut core = HostCore::new(
            HostSessionId::new(7),
            world(0),
            HostCoreOptions {
                stop_at_tick: Some(Tick(0)),
                ..options(false)
            },
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        for now in 0..=3 {
            let receipt = core.drive(ManualInstant::from_nanos(now)).unwrap();
            assert_eq!(receipt.scientific_steps, 0);
        }
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Failed(failure) if failure.code == "tick_limit_reached"
        ));
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
    }

    #[test]
    fn finite_run_waits_for_durable_final_tail_without_advancing_again() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(19),
            world(60),
            HostCoreOptions {
                stop_at_tick: Some(Tick(2)),
                ..options(true)
            },
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.drive(ManualInstant::from_nanos(1)).unwrap();
        let attempts = journal_state.borrow().attempts.clone();
        let tail = attempts
            .iter()
            .find(|batch| {
                batch
                    .command()
                    .is_some_and(|command| matches!(&command.command, HostCommand::Shutdown))
            })
            .expect("ordinary shutdown journal batch");
        assert_eq!(tail.persistence().unwrap().summary.tick, Tick(2));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        assert_eq!(core.world_tick(), Tick(2));
        for batch in &attempts {
            journal_state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(
                    batch.id(),
                    JournalReceiptState::CommittedVolatile,
                ));
        }
        core.drive(ManualInstant::from_nanos(2)).unwrap();
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        assert_eq!(core.world_tick(), Tick(2));
        for batch in &attempts {
            journal_state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(
                    batch.id(),
                    JournalReceiptState::Durable,
                ));
        }
        core.drive(ManualInstant::from_nanos(3)).unwrap();
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(core.world_tick(), Tick(2));
        assert_eq!(
            core.shutdown_command_status().unwrap().journal(),
            &JournalState::Durable
        );
        assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(2)));
    }

    #[test]
    fn finite_run_checkpoint_preserves_remaining_horizon() {
        let mut original = HostCore::new(
            HostSessionId::new(0xf101),
            continuation_world(),
            HostCoreOptions {
                stop_at_tick: Some(Tick(3)),
                ..options(true)
            },
        )
        .unwrap();
        settle_continuation_command(&mut original, envelope(1, HostCommand::Step), 0);
        let paired = original.capture_volatile_host_checkpoint_v1().unwrap();
        let encoded = paired.encode().unwrap();
        let decoded = VolatileHostCheckpointV1::decode(&encoded).unwrap();
        assert_eq!(decoded.host.state.options.stop_at_tick, Some(Tick(3)));
        assert_eq!(decoded.encode().unwrap(), encoded);
        let mut invalid = decoded.host.clone();
        invalid.state.options.stop_at_tick = Some(Tick(0));
        assert!(
            invalid.encode().is_err(),
            "past-horizon owner cuts must refuse"
        );

        let world = decoded
            .host_checkpoint()
            .restore_world(scriptbots_core::BrainRegistry::new())
            .unwrap();
        let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
        let mut restored = HostCore::restore_volatile_host_checkpoint_v1(
            &decoded,
            world,
            persistence,
            None,
            ManualInstant::from_nanos(100),
        )
        .unwrap();
        let mut port = restored.local_port();
        for id in 2..=5 {
            submit(&mut port, id, HostCommand::Step);
        }
        for now in 100..=110 {
            restored.drive(ManualInstant::from_nanos(now)).unwrap();
        }
        assert_eq!(restored.world_tick(), Tick(3));
        assert_eq!(restored.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        for id in 4..=5 {
            assert!(matches!(
                status(&mut port, id).application(),
                ApplicationState::Failed(failure) if failure.code == "tick_limit_reached"
            ));
        }
        let unbounded = serde_json::to_value(options(true)).unwrap();
        assert!(unbounded.get("stop_at_tick").is_none());
        assert_eq!(
            serde_json::from_value::<HostCoreOptions>(unbounded)
                .unwrap()
                .stop_at_tick,
            None,
            "existing unbounded checkpoint options retain their canonical representation"
        );
    }

    #[test]
    fn playback_commands_and_bounded_cadence_use_injected_time_only() {
        let (mut core, mut port) = host(false);
        core.drive(ManualInstant::from_nanos(0))
            .expect("establish epoch");
        let receipt = core
            .drive(ManualInstant::from_nanos(100))
            .expect("bounded catch-up");
        assert_eq!(receipt.scientific_steps, 4);
        assert_eq!(core.world_tick(), Tick(4));

        submit(&mut port, 1, HostCommand::Pause);
        let pause = core
            .drive(ManualInstant::from_nanos(200))
            .expect("pause boundary");
        assert_eq!(pause.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(4));

        submit(&mut port, 2, HostCommand::Resume);
        submit(&mut port, 3, HostCommand::SetSpeed(2.5));
        let resume = core
            .drive(ManualInstant::from_nanos(300))
            .expect("resume boundary");
        assert_eq!(resume.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(4));
        assert_eq!(
            core.latest_snapshot().playback.speed_multiplier.to_bits(),
            2.5_f32.to_bits()
        );

        let accelerated = core
            .drive(ManualInstant::from_nanos(310))
            .expect("accelerated boundary");
        assert_eq!(accelerated.scientific_steps, 2);
        assert_eq!(core.world_tick(), Tick(6));
    }

    #[test]
    fn explicit_step_order_is_exact_and_suppresses_due_cadence() {
        let (mut core, mut port) = host(false);
        core.drive(ManualInstant::from_nanos(0))
            .expect("establish epoch");
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Resume);
        let step_then_resume = core
            .drive(ManualInstant::from_nanos(1_000))
            .expect("step then resume");
        assert_eq!(step_then_resume.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));
        assert!(!core.latest_snapshot().playback.paused);

        submit(&mut port, 3, HostCommand::Resume);
        submit(&mut port, 4, HostCommand::Step);
        let resume_then_step = core
            .drive(ManualInstant::from_nanos(2_000))
            .expect("resume then step");
        assert_eq!(resume_then_step.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(2));
        assert!(core.latest_snapshot().playback.paused);

        submit(&mut port, 5, HostCommand::Step);
        submit(&mut port, 6, HostCommand::Step);
        let two_steps = core
            .drive(ManualInstant::from_nanos(3_000))
            .expect("two explicit steps");
        assert_eq!(two_steps.scientific_steps, 2);
        assert_eq!(core.world_tick(), Tick(4));
        assert_eq!(applied(&status(&mut port, 5)).tick, Tick(3));
        assert_eq!(applied(&status(&mut port, 6)).tick, Tick(4));
    }

    #[test]
    fn rejected_step_does_not_suppress_the_due_automatic_boundary() {
        let (mut core, mut port) = host(false);
        core.drive(ManualInstant::from_nanos(0))
            .expect("establish epoch");
        port.submit(
            envelope(1, HostCommand::Step).expecting_control_revision(ControlRevision::new(99)),
        )
        .expect("guarded step admission");

        let receipt = core
            .drive(ManualInstant::from_nanos(10))
            .expect("conflict plus cadence");
        assert_eq!(receipt.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(
            core.latest_snapshot().revisions.control,
            ControlRevision::new(0)
        );
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Rejected(RejectionReason::ControlRevisionConflict { .. })
        ));
    }

    #[test]
    fn speed_change_does_not_erase_elapsed_time_at_the_prior_rate() {
        let (mut core, mut port) = host(false);
        core.drive(ManualInstant::from_nanos(0))
            .expect("establish epoch");
        submit(&mut port, 1, HostCommand::SetSpeed(2.0));

        let receipt = core
            .drive(ManualInstant::from_nanos(10))
            .expect("speed boundary");
        assert_eq!(receipt.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));
    }

    #[test]
    fn mixed_command_classes_apply_at_their_true_ordered_tick() {
        let updated = ScriptBotsConfig {
            food_growth_rate: 0.025,
            ..ScriptBotsConfig::default()
        };

        let (mut before, mut before_port) = host(true);
        submit(
            &mut before_port,
            1,
            HostCommand::UpdateConfig(Box::new(updated.clone())),
        );
        submit(&mut before_port, 2, HostCommand::Step);
        before
            .drive(ManualInstant::from_nanos(0))
            .expect("config then step");
        assert_eq!(applied(&status(&mut before_port, 1)).tick, Tick(0));
        assert_eq!(applied(&status(&mut before_port, 2)).tick, Tick(1));

        let (mut after, mut after_port) = host(true);
        submit(&mut after_port, 1, HostCommand::Step);
        submit(
            &mut after_port,
            2,
            HostCommand::UpdateConfig(Box::new(updated)),
        );
        after
            .drive(ManualInstant::from_nanos(0))
            .expect("step then config");
        assert_eq!(applied(&status(&mut after_port, 1)).tick, Tick(1));
        assert_eq!(applied(&status(&mut after_port, 2)).tick, Tick(1));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one ordered scenario proves all four typed world-command revision domains"
    )]
    fn typed_world_commands_use_canonical_application_and_revision_domains() {
        let mut seeded_world = world(0);
        seeded_world
            .try_spawn_agent(AgentData::default())
            .expect("seed first typed-command parent");
        seeded_world
            .try_spawn_agent(AgentData::default())
            .expect("seed second typed-command parent");
        seeded_world
            .step()
            .expect("finalize seeded parent origins before crossover");
        let mut core = HostCore::new(HostSessionId::new(7), seeded_world, options(true))
            .expect("typed-command host construction");
        let mut port = core.local_port();
        let initial_tick = core.world_tick();
        let initial_revisions = core.latest_snapshot().revisions;
        let handles = core
            .world
            .agents()
            .iter_handles()
            .take(2)
            .collect::<Vec<_>>();
        let [target, second_parent] = handles.as_slice() else {
            // ubs:ignore[rust.ownership.panic-macro] — test fixture requires distinct real parents.
            panic!("deterministic host needs two live agents");
        };
        let target = *target;
        let second_parent = *second_parent;
        let target_uid = core.world.agent_uid(target).expect("target uid");
        let second_parent_uid = core
            .world
            .agent_uid(second_parent)
            .expect("second parent uid");
        let digest_before = core
            .scientific_digest_v1()
            .expect("digest before world commands");
        let agent_count_before = core.world.agent_count();

        submit(
            &mut port,
            1,
            HostCommand::UpdateSelection(SelectionUpdate {
                mode: SelectionMode::Replace,
                agent_ids: vec![target.raw()],
                state: SelectionState::Selected,
            }),
        );
        core.drive(ManualInstant::from_nanos(0))
            .expect("selection boundary");
        let selected = applied(&status(&mut port, 1));
        assert_eq!(selected.tick, initial_tick);
        assert_eq!(
            selected.revisions.control,
            ControlRevision::new(initial_revisions.control.get() + 1)
        );
        assert_eq!(selected.revisions.scientific, initial_revisions.scientific);
        assert_eq!(
            core.world
                .agent_runtime(target)
                .expect("selected runtime")
                .selection,
            SelectionState::Selected
        );
        assert_eq!(
            core.scientific_digest_v1()
                .expect("selection-neutral digest"),
            digest_before
        );

        submit(
            &mut port,
            2,
            HostCommand::AdjustAgentMutationRates {
                agent_uid: target_uid,
                delta_primary: 0.125,
                delta_secondary: 0.25,
            },
        );
        submit(
            &mut port,
            3,
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.75,
            },
        );
        submit(
            &mut port,
            4,
            HostCommand::SpawnCrossover {
                parent_a: target_uid,
                parent_b: second_parent_uid,
            },
        );
        let receipt = core
            .drive(ManualInstant::from_nanos(1))
            .expect("typed world-command boundary");
        assert_eq!(receipt.commands_completed, 3);
        assert_eq!(receipt.scientific_steps, 0);
        assert_eq!(core.world_tick(), initial_tick);
        assert_eq!(core.world.agent_count(), agent_count_before + 2);
        for (command_id, control, scientific) in [(2, 2, 1), (3, 3, 2), (4, 4, 3)] {
            let applied = applied(&status(&mut port, command_id));
            assert_eq!(applied.tick, initial_tick);
            assert_eq!(
                applied.revisions.control,
                ControlRevision::new(initial_revisions.control.get() + control)
            );
            assert_eq!(
                applied.revisions.scientific,
                ScientificRevision::new(initial_revisions.scientific.get() + scientific)
            );
            assert_eq!(
                status(&mut port, command_id).journal(),
                &JournalState::Pending
            );
        }
        assert_ne!(
            core.scientific_digest_v1()
                .expect("digest after scientific commands"),
            digest_before
        );

        core.drive(ManualInstant::from_nanos(2))
            .expect("volatile journal receipts");
        for command_id in 1..=4 {
            assert_eq!(
                status(&mut port, command_id).journal(),
                &JournalState::CommittedVolatile
            );
        }
    }

    #[test]
    fn typed_world_mutations_and_step_apply_at_true_fifo_boundaries() {
        let (mut core, mut port) = host(true);

        submit(
            &mut port,
            1,
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.25,
            },
        );
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("spawn then step");
        assert_eq!(applied(&status(&mut port, 1)).tick, Tick(0));
        assert_eq!(
            applied(&status(&mut port, 1)).revisions.scientific,
            ScientificRevision::new(1)
        );
        assert_eq!(applied(&status(&mut port, 2)).tick, Tick(1));
        assert_eq!(
            applied(&status(&mut port, 2)).revisions.scientific,
            ScientificRevision::new(2)
        );

        submit(&mut port, 3, HostCommand::Step);
        submit(
            &mut port,
            4,
            HostCommand::SpawnAgent {
                herbivore_tendency: 0.75,
            },
        );
        core.drive(ManualInstant::from_nanos(1))
            .expect("step then spawn");
        assert_eq!(applied(&status(&mut port, 3)).tick, Tick(2));
        assert_eq!(
            applied(&status(&mut port, 3)).revisions.scientific,
            ScientificRevision::new(3)
        );
        assert_eq!(applied(&status(&mut port, 4)).tick, Tick(2));
        assert_eq!(
            applied(&status(&mut port, 4)).revisions.scientific,
            ScientificRevision::new(4)
        );
    }

    #[test]
    fn deduplication_and_control_cas_never_reapply_or_advance_on_conflict() {
        let (mut core, mut port) = host(true);
        let original = submit(&mut port, 1, HostCommand::Pause);
        let duplicate = submit(&mut port, 1, HostCommand::Pause);
        assert_eq!(duplicate, original);
        assert_eq!(port.queue_depth(), 1);
        assert_eq!(
            port.submit(envelope(1, HostCommand::Step)),
            Err(HostAccessError::CommandIdCollision {
                command_id: CommandId::new(1),
            })
        );
        assert_eq!(port.queue_depth(), 1);

        let winner =
            envelope(2, HostCommand::Resume).expecting_control_revision(ControlRevision::new(1));
        let conflict =
            envelope(3, HostCommand::Step).expecting_control_revision(ControlRevision::new(1));
        port.submit(winner).expect("winner admission");
        port.submit(conflict).expect("conflict admission");
        core.drive(ManualInstant::from_nanos(0))
            .expect("ordered CAS boundary");

        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(
            core.latest_snapshot().revisions.control,
            ControlRevision::new(2)
        );
        assert!(matches!(
            status(&mut port, 3).application(),
            ApplicationState::Rejected(RejectionReason::ControlRevisionConflict {
                expected,
                actual,
            }) if *expected == ControlRevision::new(1) && *actual == ControlRevision::new(2)
        ));
    }

    #[test]
    fn bounded_admission_has_explicit_results_for_1_32_33_and_1000() {
        for requested in [1_usize, 32, 33, 1_000] {
            let (mut core, mut port) = host(true);
            let mut admitted = 0;
            let mut overloaded = 0;
            let mut evidence_backpressured = 0;
            for offset in 0..requested {
                let id = u128::try_from(offset + 1).expect("test id");
                match port.submit(envelope(id, HostCommand::Step)) {
                    Ok(result) => match result.application() {
                        ApplicationState::Admitted => admitted += 1,
                        ApplicationState::Rejected(RejectionReason::Overloaded {
                            capacity: 32,
                        }) => {
                            overloaded += 1;
                            assert_eq!(result.admission_sequence(), None);
                        }
                        // ubs:ignore[rust.ownership.panic-macro] — test rejects untyped burst outcomes.
                        other => panic!("unexpected burst result: {other:?}"),
                    },
                    Err(HostAccessError::CommandEvidenceBackpressure { capacity: 32 }) => {
                        evidence_backpressured += 1;
                    }
                    // ubs:ignore[rust.ownership.panic-macro] — test rejects untyped ingress failures.
                    Err(other) => panic!("unexpected burst error: {other:?}"),
                }
            }
            let expected_admitted = requested.min(32);
            let expected_overloaded = requested.saturating_sub(32).min(32);
            assert_eq!(admitted, expected_admitted);
            assert_eq!(overloaded, expected_overloaded);
            assert_eq!(
                evidence_backpressured,
                requested - expected_admitted - expected_overloaded
            );
            assert_eq!(port.queue_depth(), requested.min(32));
            let receipt = core
                .drive(ManualInstant::from_nanos(0))
                .expect("burst drive");
            assert_eq!(receipt.commands_completed, requested.min(32));
            assert_eq!(receipt.scientific_steps, requested.min(32));
            assert_eq!(
                core.world_tick().0,
                u64::try_from(requested.min(32)).expect("bounded burst count fits u64")
            );
        }
    }

    #[derive(Default)]
    struct FakeJournalState {
        full: bool,
        closed: bool,
        suppress_receipts: bool,
        attempts: Vec<Arc<JournalBatch>>,
        receipts: VecDeque<JournalReceipt>,
    }

    fn resolve_test_schedule(
        config: &ScriptBotsConfig,
        patch: &serde_json::Value,
    ) -> Result<ScriptBotsConfig, String> {
        // This fixture exercises owner scheduling, not the application's merge resolver.
        let mut value = serde_json::to_value(config).map_err(|error| error.to_string())?;
        for (key, field) in patch.as_object().ok_or("object required")? {
            value
                .as_object_mut()
                .ok_or("config object required")?
                .insert(key.clone(), field.clone());
        }
        serde_json::from_value(value).map_err(|error| error.to_string())
    }

    fn scheduled(sequence: u64, tick: u64, patch: serde_json::Value) -> ScheduledConfigPatch {
        ScheduledConfigPatch::new(sequence, Tick(tick), patch).unwrap()
    }

    #[test]
    fn scheduled_patches_gate_bursts_and_record_actual_changes() {
        let mut core = HostCore::new(HostSessionId::new(901), world(0), options(true)).unwrap();
        core.install_schedule(
            vec![
                scheduled(1, 0, serde_json::json!({"food_max": 0.61})),
                scheduled(2, 1, serde_json::json!({"food_max": 0.72})),
            ],
            resolve_test_schedule,
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Step);
        let first = core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(first.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(port.queue_depth(), 2);
        assert!(matches!(
            core.latest_snapshot().scheduled_patches[0].journal,
            JournalState::Pending
        ));
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        let second = core.drive(ManualInstant::from_nanos(1)).unwrap();
        assert_eq!(second.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(port.queue_depth(), 1);
        assert_eq!(
            core.latest_snapshot().scheduled_patches[1]
                .evidence
                .boundary
                .tick,
            Tick(1)
        );
        assert_eq!(
            core.drive(ManualInstant::from_nanos(2))
                .unwrap()
                .scientific_steps,
            1
        );
        assert_eq!(core.world_tick(), Tick(2));
        for (index, tick) in [0, 1].into_iter().enumerate() {
            let publication = core.latest_snapshot();
            let record = &publication.scheduled_patches[index];
            assert_eq!(record.evidence.boundary.tick, Tick(tick));
            assert_eq!(record.journal, JournalState::CommittedVolatile);
            assert!(
                matches!(&record.evidence.outcome, ScheduledPatchOutcome::Applied { changed_paths } if changed_paths == &["food_max"])
            );
        }
        assert_eq!(applied(&status(&mut port, 1)).tick, Tick(1));
        assert_eq!(applied(&status(&mut port, 2)).tick, Tick(2));
    }

    #[test]
    fn scheduled_patch_resolves_current_config_and_preserves_unrelated_fields() {
        let mut core = HostCore::new(HostSessionId::new(902), world(0), options(true)).unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": 0.61}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut updated = core.with_world(|world| world.config().clone());
        updated.closed = true;
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::UpdateConfig(Box::new(updated)));
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert!(core.with_world(|world| world.config().closed));
        assert_eq!(core.world_tick(), Tick(0));
        core.drive(ManualInstant::from_nanos(1)).unwrap();
        assert_eq!(core.world_tick(), Tick(1));
        assert!(core.with_world(|world| world.config().closed));
        assert!(
            matches!(&core.latest_snapshot().scheduled_patches[0].evidence.outcome, ScheduledPatchOutcome::Applied { changed_paths } if changed_paths == &["food_max"])
        );
    }

    #[test]
    fn scheduled_patches_have_identical_science_in_manual_burst_and_auto_catchup() {
        let patches = vec![
            scheduled(1, 0, serde_json::json!({"food_max": 0.61})),
            scheduled(2, 1, serde_json::json!({"food_max": 0.72})),
        ];
        let mut manual = HostCore::new(HostSessionId::new(905), world(0), options(true)).unwrap();
        let mut automatic =
            HostCore::new(HostSessionId::new(906), world(0), options(false)).unwrap();
        manual
            .install_schedule(patches.clone(), resolve_test_schedule)
            .unwrap();
        automatic
            .install_schedule(patches, resolve_test_schedule)
            .unwrap();
        let mut port = manual.local_port();
        for id in 1..=5 {
            submit(&mut port, id, HostCommand::Step);
        }
        manual.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(
            manual
                .drive(ManualInstant::from_nanos(1))
                .unwrap()
                .scientific_steps,
            1
        );
        automatic.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(
            automatic
                .drive(ManualInstant::from_nanos(100))
                .unwrap()
                .scientific_steps,
            0
        );
        assert_eq!(
            automatic
                .drive(ManualInstant::from_nanos(100))
                .unwrap()
                .scientific_steps,
            1,
            "the tick-one patch must interrupt a multi-tick catch-up budget"
        );
        assert_eq!(
            automatic.scientific_digest_v1().unwrap(),
            manual.scientific_digest_v1().unwrap()
        );
        assert_eq!(
            manual
                .drive(ManualInstant::from_nanos(2))
                .unwrap()
                .scientific_steps,
            4
        );
        assert_eq!(
            automatic
                .drive(ManualInstant::from_nanos(110))
                .unwrap()
                .scientific_steps,
            4
        );
        assert_eq!(manual.world_tick(), Tick(5));
        assert_eq!(
            automatic.scientific_digest_v1().unwrap(),
            manual.scientific_digest_v1().unwrap()
        );
    }

    #[test]
    fn schedule_installation_refuses_invalid_identity_order_shape_and_late_install() {
        for patches in [
            vec![ScheduledConfigPatch {
                sequence: 0,
                due_tick: Tick(0),
                patch: "{}".to_owned(),
            }],
            vec![scheduled(2, 0, serde_json::json!({}))],
            vec![
                scheduled(1, 1, serde_json::json!({})),
                scheduled(2, 0, serde_json::json!({})),
            ],
            vec![ScheduledConfigPatch {
                sequence: 1,
                due_tick: Tick(0),
                patch: "[]".to_owned(),
            }],
        ] {
            let mut core = HostCore::new(HostSessionId::new(907), world(0), options(true)).unwrap();
            assert!(
                core.install_schedule(patches, resolve_test_schedule)
                    .is_err()
            );
            core.install_schedule(Vec::new(), resolve_test_schedule)
                .unwrap();
            assert!(
                core.install_schedule(Vec::new(), resolve_test_schedule)
                    .is_err()
            );
        }
        let mut core = HostCore::new(HostSessionId::new(908), world(0), options(true)).unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert!(
            core.install_schedule(Vec::new(), resolve_test_schedule)
                .is_err()
        );
    }

    #[test]
    fn scheduled_patch_failure_commits_before_failing_step_and_permits_ordered_shutdown() {
        let mut core = HostCore::new(HostSessionId::new(903), world(0), options(true)).unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": "invalid"}))],
            resolve_test_schedule,
        )
        .unwrap();
        let before = core.scientific_digest_v1().unwrap();
        let mut port = core.local_port();
        let step = submit(&mut port, 1, HostCommand::Step);
        assert_eq!(
            core.drive(ManualInstant::from_nanos(0))
                .unwrap()
                .scientific_steps,
            0
        );
        assert_eq!(
            port.queue_depth(),
            2,
            "failed Step precedes the owner's shutdown"
        );
        assert!(matches!(
            port.command_status(step.command_id())
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Admitted
        ));
        let shutdown = core.request_shutdown().unwrap();
        for now in 1..=8 {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
            assert_eq!(core.scientific_digest_v1().unwrap(), before);
            assert!(matches!(
                core.latest_snapshot().scheduled_patches[0].evidence.outcome,
                ScheduledPatchOutcome::Failed(_)
            ));
            assert!(core.health().fault().is_some());
        }
        assert_eq!(core.latest_snapshot().scheduled_patches.len(), 1);
        assert!(matches!(
            core.latest_snapshot().scheduled_patches[0].journal,
            JournalState::CommittedVolatile
        ));
        assert!(matches!(
            port.command_status(step.command_id())
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Failed(_)
        ));
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
    }

    #[test]
    fn scheduled_history_accounting_includes_spare_capacity_and_reuses_unchanged_payload() {
        let mut core = HostCore::new(HostSessionId::new(909), world(0), options(true)).unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": 0.61}))],
            resolve_test_schedule,
        )
        .unwrap();
        submit(&mut core.local_port(), 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let mut history = core.latest_snapshot().scheduled_patches.as_ref().clone();
        history.reserve(7);
        let mut failure_code = String::with_capacity(83);
        failure_code.push_str("failed");
        let mut message = String::with_capacity(193);
        message.push_str("journal refused");
        let failure_bytes = failure_code.capacity() + message.capacity();
        history[0].journal = JournalState::Failed(JournalFailure {
            code: failure_code,
            message,
        });
        let expected = history.capacity() * size_of::<ScheduledPatchStatus>()
            + history[0].evidence.retained_heap_bytes()
            + failure_bytes;
        let mut fresh = SnapshotBuildStats::default();
        account_scheduled_payload(&mut fresh, &history, true);
        assert_eq!(fresh.total_payload_capacity_bytes, expected);
        assert_eq!(fresh.newly_allocated_capacity_bytes, expected);
        assert!(fresh.bulk_allocations > 3);
        let mut reused = SnapshotBuildStats::default();
        account_scheduled_payload(&mut reused, &history, false);
        assert_eq!(reused.total_payload_capacity_bytes, expected);
        assert_eq!(reused.newly_allocated_capacity_bytes, 0);
        assert_eq!(reused.bulk_allocations, 0);
    }

    #[test]
    fn finite_launch_schedule_outlives_bounded_published_history() {
        let mut host_options = options(true);
        host_options.archived_command_capacity = 2;
        let mut core = HostCore::new(HostSessionId::new(912), world(0), host_options).unwrap();
        core.install_schedule(
            vec![
                scheduled(1, 0, serde_json::json!({"food_max": 0.61})),
                scheduled(2, 0, serde_json::json!({"food_max": 0.82})),
                scheduled(3, 0, serde_json::json!({"food_max": 0.93})),
            ],
            resolve_test_schedule,
        )
        .unwrap();
        submit(&mut core.local_port(), 1, HostCommand::Step);
        for now in 0..2 {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
        }
        let earlier = core.latest_snapshot();
        assert_eq!(earlier.scheduled_patches[0].evidence.scheduled.sequence, 1);
        assert_eq!(
            core.drive(ManualInstant::from_nanos(2))
                .unwrap()
                .scientific_steps,
            0
        );
        assert_eq!(
            core.drive(ManualInstant::from_nanos(3))
                .unwrap()
                .scientific_steps,
            1
        );
        let latest = core.latest_snapshot();
        assert_eq!(latest.scheduled_patches.len(), 2);
        assert_eq!(latest.scheduled_patches[0].evidence.scheduled.sequence, 2);
        assert_eq!(latest.scheduled_patches[1].evidence.scheduled.sequence, 3);
        assert!(
            latest
                .scheduled_patches
                .iter()
                .all(|status| status.journal == JournalState::CommittedVolatile)
        );
        assert_eq!(core.world().config().food_max, 0.93);
        assert_eq!(earlier.scheduled_patches[0].evidence.scheduled.sequence, 1);
        assert_eq!(earlier.scheduled_patches.len(), 2);
    }

    #[test]
    fn channel_owner_drains_failed_schedule_before_returning_faulted() {
        use crate::channel::{ChannelHostDriver, ChannelHostOptions, ChannelRunOutcome};
        let mut core = HostCore::new(HostSessionId::new(910), world(0), options(true)).unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": "invalid"}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut local = core.local_port();
        let step = submit(&mut local, 1, HostCommand::Step);
        let (mut driver, _live_controller) = ChannelHostDriver::new(
            crate::FixedDeadlineHost::new(core),
            ChannelHostOptions::default(),
        )
        .unwrap();
        let mut nanos = 0;
        let receipt = driver
            .run(|| {
                nanos += 1;
                assert!(
                    nanos < 10_000,
                    "failed schedule must finish its owner shutdown"
                );
                ManualInstant::from_nanos(nanos)
            })
            .unwrap();
        assert_eq!(receipt.outcome, ChannelRunOutcome::Faulted);
        let core = driver.host().core();
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert!(matches!(
            core.latest_snapshot().scheduled_patches[0].journal,
            JournalState::CommittedVolatile
        ));
        let status = local.command_status(step.command_id()).unwrap().unwrap();
        assert!(matches!(status.application(), ApplicationState::Failed(_)));
        assert_eq!(status.journal(), &JournalState::CommittedVolatile);
        assert!(core.pending_journal_batch().is_none());
        assert!(core.inflight_journal.is_empty());
    }

    #[test]
    fn failed_schedule_journal_survives_transient_shutdown_authority() {
        // Scripted authority timing is a protocol unit fixture, not durable-storage proof.
        let shutdown_id = CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, 911);
        let authority = Arc::new(ScriptedCommandAuthority {
            outcomes: Mutex::new(HashMap::from([
                (
                    CommandId::new(1),
                    VecDeque::from([CommandAuthorityLookup::Claimed]),
                ),
                (
                    shutdown_id,
                    VecDeque::from([
                        CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Busy),
                        CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Capacity {
                            capacity: 1,
                        }),
                        CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Pending),
                        CommandAuthorityLookup::Failed(CommandAuthorityLookupFailure::Pending),
                        CommandAuthorityLookup::Claimed,
                    ]),
                ),
            ])),
        });
        let mut core = HostCore::with_journal(
            HostSessionId::new(911),
            world(0),
            options(true),
            Box::new(AuthorityBackedVolatileJournal {
                inner: VolatileJournal::with_capacity(64),
                authority,
            }),
        )
        .unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": "invalid"}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let batch_id = core.latest_snapshot().scheduled_patches[0].batch_id;
        assert_eq!(core.pending_command_authority_id(), None);
        assert!(core.inflight_journal.contains_key(&batch_id));
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        core.drive(ManualInstant::from_nanos(1)).unwrap();
        assert_eq!(core.pending_command_authority_id(), None);
        assert_eq!(core.shutdown_command_id(), None);
        assert_eq!(
            core.latest_snapshot().scheduled_patches[0].journal,
            JournalState::CommittedVolatile
        );
        for now in 2..=3 {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
            assert_eq!(core.pending_command_authority_id(), Some(shutdown_id));
            assert_eq!(
                core.latest_snapshot().scheduled_patches[0].batch_id,
                batch_id
            );
            assert_eq!(
                core.latest_snapshot().scheduled_patches[0].journal,
                JournalState::CommittedVolatile
            );
        }
        for now in 4..=8 {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
        }
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(core.latest_snapshot().scheduled_patches.len(), 1);
        assert_eq!(
            core.latest_snapshot().scheduled_patches[0].batch_id,
            batch_id
        );
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Failed(_)
        ));
        assert!(matches!(
            port.command_status(shutdown_id)
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
    }

    #[test]
    fn scheduled_patch_full_and_delayed_journal_require_exact_retry_and_commitment() {
        // Protocol fault-injection unit test; this adapter is not real storage evidence.
        let state = Rc::new(RefCell::new(FakeJournalState {
            full: true,
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(904),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&state),
            }),
        )
        .unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": 0.61}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let retained = core.pending_journal_batch().unwrap();
        assert_eq!(core.schedule.as_ref().unwrap().completed_sequence, 0);
        let digest = core.scientific_digest_v1().unwrap();
        let config_revision = core.with_world(WorldState::config_revision);
        let shutdown = core.request_shutdown().unwrap();
        for now in [1, 2] {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
            assert_eq!(state.borrow().attempts.len(), 1);
            assert!(Arc::ptr_eq(
                &retained,
                &core.pending_journal_batch().unwrap()
            ));
        }
        state.borrow_mut().full = false;
        assert!(matches!(
            core.retry_retained_journal().unwrap(),
            Some(JournalAdmission::Accepted { .. })
        ));
        assert!(Arc::ptr_eq(&retained, &state.borrow().attempts[1]));
        core.drive(ManualInstant::from_nanos(3)).unwrap();
        assert_eq!(core.world_tick(), Tick(0));
        assert_eq!(core.scientific_digest_v1().unwrap(), digest);
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Admitted
        ));
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            retained.id(),
            JournalReceiptState::CommittedVolatile,
        ));
        core.drive(ManualInstant::from_nanos(4)).unwrap();
        assert_eq!(
            core.world_tick(),
            Tick(0),
            "durable adapter's volatile receipt cannot release science"
        );
        assert_eq!(core.schedule.as_ref().unwrap().completed_sequence, 0);
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            retained.id(),
            JournalReceiptState::Durable,
        ));
        assert_eq!(
            core.drive(ManualInstant::from_nanos(5))
                .unwrap()
                .scientific_steps,
            1
        );
        assert_eq!(core.schedule.as_ref().unwrap().completed_sequence, 1);
        assert_eq!(core.latest_snapshot().scheduled_patches.len(), 1);
        assert_eq!(
            core.with_world(WorldState::config_revision),
            config_revision,
            "retry must not apply the same configuration again, even if its digest is unchanged"
        );
        assert_eq!(applied(&status(&mut port, 1)).tick, Tick(1));
    }

    #[test]
    fn scheduled_patch_closed_journal_keeps_applied_configuration_distinct_from_commitment() {
        // Closed protocol adapter: no real database or native failure claim.
        let state = Rc::new(RefCell::new(FakeJournalState {
            closed: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(909),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&state),
            }),
        )
        .unwrap();
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": 0.61}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let record = core.latest_snapshot().scheduled_patches[0].clone();
        assert!(matches!(
            record.evidence.outcome,
            ScheduledPatchOutcome::Applied { .. }
        ));
        assert!(
            matches!(&record.journal, JournalState::Failed(failure) if failure.code == "journal_closed")
        );
        let retained = core.pending_journal_batch().unwrap();
        let digest = core.scientific_digest_v1().unwrap();
        for now in [1, 100] {
            assert_eq!(
                core.drive(ManualInstant::from_nanos(now))
                    .unwrap()
                    .scientific_steps,
                0
            );
            assert_eq!(core.scientific_digest_v1().unwrap(), digest);
            assert_eq!(core.latest_snapshot().scheduled_patches[0], record);
            assert!(Arc::ptr_eq(
                &retained,
                &core.pending_journal_batch().unwrap()
            ));
            assert_eq!(port.queue_depth(), 1);
            assert_eq!(state.borrow().attempts.len(), 1);
        }
    }

    #[test]
    fn scheduled_patch_unchanged_assignments_do_not_invent_changed_paths() {
        let mut core = HostCore::new(HostSessionId::new(910), world(0), options(true)).unwrap();
        let current = core.with_world(|world| world.config().food_max);
        core.install_schedule(
            vec![scheduled(1, 0, serde_json::json!({"food_max": current}))],
            resolve_test_schedule,
        )
        .unwrap();
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert!(
            matches!(&core.latest_snapshot().scheduled_patches[0].evidence.outcome, ScheduledPatchOutcome::Applied { changed_paths } if changed_paths.is_empty())
        );
    }

    struct FakeJournal {
        state: Rc<RefCell<FakeJournalState>>,
    }

    impl JournalPort for FakeJournal {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            let mut state = self.state.borrow_mut();
            state.attempts.push(Arc::clone(batch));
            if state.closed {
                JournalAdmission::Closed {
                    batch_id: batch.id(),
                }
            } else if state.full {
                JournalAdmission::Full {
                    batch_id: batch.id(),
                    capacity: 1,
                }
            } else {
                if !state.suppress_receipts {
                    state.receipts.push_back(JournalReceipt::new(
                        batch.id(),
                        JournalReceiptState::Durable,
                    ));
                }
                JournalAdmission::Accepted {
                    batch_id: batch.id(),
                }
            }
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            let mut state = self.state.borrow_mut();
            let count = limit.min(state.receipts.len());
            state.receipts.drain(..count).collect()
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::ProcessLocal
        }
    }

    struct ReceiptPersistenceSink {
        authority: Option<PersistenceCommitAuthority>,
        calls: Arc<Mutex<usize>>,
    }

    impl scriptbots_core::WorldPersistence for ReceiptPersistenceSink {
        fn on_tick(
            &mut self,
            _: &PersistenceBatch,
        ) -> Result<(), scriptbots_core::PersistenceAdmissionError> {
            *self.calls.lock().unwrap() += 1;
            Ok(())
        }

        fn commit_authority(&self) -> Option<PersistenceCommitAuthority> {
            self.authority.clone()
        }
    }

    struct ReceiptPersistenceJournal {
        journal: FakeJournal,
        authority: Option<PersistenceCommitAuthority>,
        requirement: ShutdownCommitRequirement,
    }

    impl JournalPort for ReceiptPersistenceJournal {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            self.journal.try_admit(batch)
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            self.journal.poll_receipts(limit)
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::ProcessLocal
        }

        fn persistence_commit_authority(&self) -> Option<PersistenceCommitAuthority> {
            self.authority.clone()
        }

        fn shutdown_commit_requirement(&self) -> ShutdownCommitRequirement {
            self.requirement
        }
    }

    struct ReceiptPersistenceFixture {
        core: HostCore,
        port: LocalHostPort,
        state: Rc<RefCell<FakeJournalState>>,
        sink_calls: Arc<Mutex<usize>>,
    }

    fn receipt_persistence_fixture(
        journal_authority: Option<PersistenceCommitAuthority>,
        sink_authority: Option<PersistenceCommitAuthority>,
        requirement: ShutdownCommitRequirement,
        paused: bool,
    ) -> ReceiptPersistenceFixture {
        let world = world(1);
        let sink_calls = Arc::new(Mutex::new(0));
        let persistence = world
            .bind_persistence(Box::new(ReceiptPersistenceSink {
                authority: sink_authority,
                calls: Arc::clone(&sink_calls),
            }))
            .unwrap();
        let state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let core = HostCore::with_journal_and_persistence(
            HostSessionId::new(0x5107),
            world,
            options(paused),
            Box::new(ReceiptPersistenceJournal {
                journal: FakeJournal {
                    state: Rc::clone(&state),
                },
                authority: journal_authority,
                requirement,
            }),
            persistence,
        )
        .unwrap();
        let port = core.local_port();
        ReceiptPersistenceFixture {
            core,
            port,
            state,
            sink_calls,
        }
    }

    #[test]
    fn journal_watchdog_full_retry_preserves_payload_and_original_deadline() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            sink_calls,
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            true,
        );
        state.borrow_mut().full = true;
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let batch = core.pending_journal_batch().unwrap();
        let persistence = Arc::clone(batch.persistence().unwrap());
        core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
            .unwrap();
        for now in [25, 50] {
            assert!(matches!(
                core.retry_retained_journal().unwrap(),
                Some(JournalAdmission::Full { .. })
            ));
            core.observe_journal_stall(ManualInstant::from_nanos(now), 100)
                .unwrap();
            assert!(Arc::ptr_eq(&batch, &core.pending_journal_batch().unwrap()));
            assert!(core.health().fault().is_none());
        }
        state.borrow_mut().full = false;
        core.retry_retained_journal().unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(99), 100)
            .unwrap();
        assert!(core.pending_journal_batch().is_none());
        assert!(Arc::ptr_eq(
            &persistence,
            &core.pending_journal_persistence.as_ref().unwrap().batch
        ));
        core.observe_journal_stall(ManualInstant::from_nanos(100), 100)
            .unwrap();
        assert!(matches!(
            core.health().fault(),
            Some(HostFault::Journal { batch_id, failure })
                if *batch_id == batch.id() && failure.code == "journal_stalled"
        ));
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert_eq!(*sink_calls.lock().unwrap(), 0);
        assert!(std::ptr::eq(
            core.persistence.pending_batch().unwrap(),
            persistence.as_ref()
        ));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        assert!(core.latest_snapshot().playback.paused);
        assert_eq!(core.latest_snapshot().health, *core.health());
    }

    #[test]
    fn journal_watchdog_later_and_weaker_receipts_do_not_reset_oldest_commitment() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            ..
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            true,
        );
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let science = state.borrow().attempts[0].id();
        core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
            .unwrap();
        submit(&mut port, 2, HostCommand::Pause);
        core.drive(ManualInstant::from_nanos(20)).unwrap();
        let control = state.borrow().attempts[1].id();
        state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(control, JournalReceiptState::Durable));
        core.observe_journal_stall(ManualInstant::from_nanos(40), 100)
            .unwrap();
        assert_eq!(status(&mut port, 2).journal(), &JournalState::Durable);
        for now in [60, 99] {
            state.borrow_mut().receipts.push_back(JournalReceipt::new(
                science,
                JournalReceiptState::CommittedVolatile,
            ));
            core.observe_journal_stall(ManualInstant::from_nanos(now), 100)
                .unwrap();
            assert!(core.health().fault().is_none());
            assert_eq!(core.persistence.last_admitted_tick(), None);
            assert_eq!(
                core.journal_stall_remaining_nanos(ManualInstant::from_nanos(now), 100),
                Some(100 - now)
            );
        }
        let digest = core.scientific_digest_v1().unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(100), 100)
            .unwrap();
        let fault = core.health().fault().cloned().unwrap();
        assert_eq!(
            status(&mut port, 1).journal(),
            &JournalState::CommittedVolatile
        );
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);

        // A real later terminal receipt may settle its original obligation, but
        // cannot erase the deadline or restart science on this terminal owner.
        state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(science, JournalReceiptState::Durable));
        assert_eq!(
            core.drive(ManualInstant::from_nanos(200))
                .unwrap()
                .scientific_steps,
            0
        );
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
        assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
        assert_eq!(core.health().fault(), Some(&fault));
        assert_eq!(core.scientific_digest_v1().unwrap(), digest);
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        let refused = port.submit(envelope(3, HostCommand::Step));
        assert!(
            refused.is_err()
                || refused.is_ok_and(|status| matches!(
                    status.application(),
                    ApplicationState::Rejected(_)
                ))
        );
    }

    #[test]
    fn journal_watchdog_qualifying_receipt_at_deadline_releases_exact_obligation() {
        for requirement in [
            ShutdownCommitRequirement::CommittedVolatile,
            ShutdownCommitRequirement::Durable,
        ] {
            let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
            let ReceiptPersistenceFixture {
                mut core,
                mut port,
                state,
                ..
            } = receipt_persistence_fixture(
                Some(authority.clone()),
                Some(authority),
                requirement,
                true,
            );
            submit(&mut port, 1, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            let first = state.borrow().attempts[0].id();
            core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
                .unwrap();
            let committed = match requirement {
                ShutdownCommitRequirement::CommittedVolatile => {
                    JournalReceiptState::CommittedVolatile
                }
                ShutdownCommitRequirement::Durable => JournalReceiptState::Durable,
            };
            state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(first, committed));
            core.observe_journal_stall(ManualInstant::from_nanos(100), 100)
                .unwrap();
            assert!(core.health().fault().is_none());
            assert!(core.journal_stall.is_none());
            assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
            submit(&mut port, 2, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(101)).unwrap();
            let second = state.borrow().attempts[1].id();
            core.observe_journal_stall(ManualInstant::from_nanos(101), 100)
                .unwrap();
            core.observe_journal_stall(ManualInstant::from_nanos(200), 100)
                .unwrap();
            assert!(core.health().fault().is_none());
            core.observe_journal_stall(ManualInstant::from_nanos(201), 100)
                .unwrap();
            assert!(matches!(
                core.health().fault(),
                Some(HostFault::Journal { batch_id, failure })
                    if *batch_id == second && failure.code == "journal_stalled"
            ));
        }
    }

    #[test]
    fn journal_watchdog_scientific_fault_drain_ends_without_replacing_first_diagnosis() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            ..
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            true,
        );
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let payload = Arc::clone(&core.pending_journal_persistence.as_ref().unwrap().batch);
        let scientific = HostFault::Scientific {
            tick: Tick(1),
            code: "injected_scientific_fault".to_owned(),
            message: "the earlier scientific diagnosis must survive journal timeout".to_owned(),
        };
        core.latched_fault = Some(scientific.clone());
        core.synchronize_health().unwrap();
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
            .unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(100), 100)
            .unwrap();
        assert_eq!(core.health().fault(), Some(&scientific));
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        assert_eq!(core.latest_snapshot().health.fault(), Some(&scientific));
        assert!(Arc::ptr_eq(
            &payload,
            &core.pending_journal_persistence.as_ref().unwrap().batch
        ));
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
        assert!(!core.journal_full_retry_needed());

        core.scheduled_failure_shutdown = true;
        core.request_scheduled_failure_shutdown().unwrap();
        assert!(core.shutdown_command_id().is_none());

        // Explicit diagnostic polling can learn a real later failure. Preserve
        // that receipt while keeping the terminal owner's original diagnosis.
        let batch_id = core.pending_journal_persistence.as_ref().unwrap().batch_id;
        let failure = JournalFailure {
            code: "late_storage_failure".to_owned(),
            message: "a real terminal receipt arrived after the host deadline".to_owned(),
        };
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            batch_id,
            JournalReceiptState::Failed(failure.clone()),
        ));
        core.drive(ManualInstant::from_nanos(200)).unwrap();
        assert_eq!(
            status(&mut port, 1).journal(),
            &JournalState::Failed(failure.clone())
        );
        assert_eq!(core.health().fault(), Some(&scientific));
        assert!(Arc::ptr_eq(
            &payload,
            &core.pending_journal_persistence.as_ref().unwrap().batch
        ));
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            batch_id,
            JournalReceiptState::Failed(failure),
        ));
        core.drive(ManualInstant::from_nanos(201)).unwrap();
        assert_eq!(core.health().fault(), Some(&scientific));
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
    }

    #[test]
    fn journal_watchdog_timeout_outranks_unresolved_later_command_authority() {
        let ReceiptPersistenceFixture {
            mut core, mut port, ..
        } = receipt_persistence_fixture(None, None, ShutdownCommitRequirement::Durable, true);
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
            .unwrap();
        let waiting = envelope(2, HostCommand::Step);
        core.shared.borrow_mut().command_authority_reader =
            Some(Arc::new(ScriptedCommandAuthority {
                outcomes: Mutex::new(HashMap::from([(
                    waiting.command_id,
                    VecDeque::from([crate::CommandAuthorityLookup::Failed(
                        crate::CommandAuthorityLookupFailure::Pending,
                    )]),
                )])),
            }));
        assert!(matches!(
            port.submit(waiting.clone()),
            Err(HostAccessError::CommandAuthorityLookup {
                failure: crate::CommandAuthorityLookupFailure::Pending,
                ..
            })
        ));
        let cursor = core.admission_cursor();
        core.observe_journal_stall(ManualInstant::from_nanos(100), 100)
            .unwrap();
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        let lifecycle_sequence = core.next_lifecycle_command_sequence;
        assert!(matches!(
            core.request_shutdown(),
            Err(HostAccessError::CommandEvidenceClosed {
                lifecycle: HostLifecycle::Stopping
            })
        ));
        assert!(matches!(
            core.request_persistence_flush(),
            Err(HostAccessError::CommandEvidenceClosed {
                lifecycle: HostLifecycle::Stopping
            })
        ));
        assert_eq!(core.next_lifecycle_command_sequence, lifecycle_sequence);
        assert_eq!(core.admission_cursor(), cursor);
        assert_eq!(
            core.shared
                .borrow()
                .pending_command_authority
                .as_ref()
                .unwrap()
                .envelope,
            waiting
        );
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
    }

    #[test]
    fn journal_watchdog_idle_owner_has_no_deadline_and_rejects_regressing_observations() {
        let mut core = HostCore::new(HostSessionId::new(919), world(0), options(true)).unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(0), 100)
            .unwrap();
        core.observe_journal_stall(ManualInstant::from_nanos(1_000), 100)
            .unwrap();
        assert!(core.health().fault().is_none());
        assert_eq!(core.drive_interest(), HostDriveInterest::WakeOnly);
        assert_eq!(
            core.journal_stall_remaining_nanos(ManualInstant::from_nanos(1_000), 100),
            None
        );
        let snapshot = core.latest_snapshot();
        assert!(
            core.observe_journal_stall(ManualInstant::from_nanos(999), 100)
                .is_err()
        );
        assert!(Arc::ptr_eq(&snapshot, &core.latest_snapshot()));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one ordered journey proves responsive control, exact receipt binding, and unchanged commitment strength"
    )]
    fn journal_persistence_waits_for_matching_commitment_without_blocking_owner() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            sink_calls,
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            false,
        );
        submit(&mut port, 1, HostCommand::Step);
        let first = core.drive(ManualInstant::from_nanos(0)).unwrap();
        let batch = Arc::clone(&state.borrow().attempts[0]);
        let pending = HostBlocker::PersistencePending {
            batch_id: batch.id(),
            tick: Tick(1),
        };
        assert_eq!(first.scientific_steps, 1);
        assert_eq!(first.blocker, Some(pending));
        assert_eq!(*sink_calls.lock().unwrap(), 0);
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert!(core.persistence.has_pending_batch());
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        assert!(core.capture_host_checkpoint_v1().is_err());
        let history = core.with_world(|world| world.history().cloned().collect::<Vec<_>>());
        let waiting = core.drive(ManualInstant::from_nanos(1_000)).unwrap();
        assert_eq!(waiting.scientific_steps, 0);
        assert_eq!(waiting.blocker, Some(pending));
        assert_eq!(
            core.with_world(|world| world.history().cloned().collect::<Vec<_>>()),
            history
        );

        // A playback command can still apply at this owner boundary while scientific work
        // remains pending. Its own receipt cannot settle the earlier science batch.
        submit(&mut port, 2, HostCommand::Pause);
        let control = core.drive(ManualInstant::from_nanos(1_001)).unwrap();
        assert_eq!(control.commands_completed, 1);
        assert!(core.latest_snapshot().playback.paused);
        let pause_id = state.borrow().attempts[1].id();
        state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(pause_id, JournalReceiptState::Durable));
        core.drive(ManualInstant::from_nanos(1_002)).unwrap();
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);

        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            batch.id(),
            JournalReceiptState::CommittedVolatile,
        ));
        let weaker = core.drive(ManualInstant::from_nanos(1_003)).unwrap();
        assert_eq!(weaker.blocker, Some(pending));
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        submit(&mut port, 3, HostCommand::Step);
        assert_eq!(
            core.drive(ManualInstant::from_nanos(1_004))
                .unwrap()
                .commands_completed,
            0
        );
        assert_eq!(
            status(&mut port, 3).application(),
            &ApplicationState::Admitted
        );
        assert_eq!(core.world_tick(), Tick(1));

        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            batch.id(),
            JournalReceiptState::Durable,
        ));
        let resumed = core.drive(ManualInstant::from_nanos(1_005)).unwrap();
        assert_eq!(resumed.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(2));
        assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
        assert!(core.persistence.has_pending_batch());
        assert_eq!(*sink_calls.lock().unwrap(), 0);
    }

    #[test]
    fn journal_persistence_full_retry_and_failure_retain_the_exact_core_batch() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            sink_calls,
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            true,
        );
        state.borrow_mut().full = true;
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let batch = core.pending_journal_batch().unwrap();
        let persistence = Arc::clone(batch.persistence().unwrap());
        assert!(core.pending_journal_persistence.is_none());
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert_eq!(*sink_calls.lock().unwrap(), 0);
        state.borrow_mut().full = false;
        assert_eq!(
            core.retry_retained_journal().unwrap(),
            Some(JournalAdmission::Accepted {
                batch_id: batch.id()
            })
        );
        assert!(core.pending_journal_batch().is_none());
        assert!(Arc::ptr_eq(
            &persistence,
            &core.pending_journal_persistence.as_ref().unwrap().batch
        ));
        assert_eq!(core.persistence.last_admitted_tick(), None);
        let failure = JournalFailure {
            code: "injected_storage_failure".to_owned(),
            message: "the connection owner could not commit the batch".to_owned(),
        };
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            batch.id(),
            JournalReceiptState::Failed(failure.clone()),
        ));
        core.drive(ManualInstant::from_nanos(1)).unwrap();
        assert_eq!(
            core.health(),
            &HostHealth::Faulted(HostFault::Journal {
                batch_id: batch.id(),
                failure,
            })
        );
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert!(std::ptr::eq(
            core.persistence.pending_batch().unwrap(),
            persistence.as_ref()
        ));
        assert!(core.capture_host_checkpoint_v1().is_err());
        core.drive(ManualInstant::from_nanos(10)).unwrap();
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(*sink_calls.lock().unwrap(), 0);
    }

    #[test]
    fn journal_persistence_receipts_preserve_ordered_shutdown_for_file_and_memory() {
        for requirement in [
            ShutdownCommitRequirement::CommittedVolatile,
            ShutdownCommitRequirement::Durable,
        ] {
            let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
            let ReceiptPersistenceFixture {
                mut core,
                mut port,
                state,
                sink_calls,
            } = receipt_persistence_fixture(
                Some(authority.clone()),
                Some(authority),
                requirement,
                true,
            );
            submit(&mut port, 1, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            let science_id = state.borrow().attempts[0].id();
            submit(&mut port, 2, HostCommand::Shutdown);
            let waiting = core.drive(ManualInstant::from_nanos(1)).unwrap();
            assert_eq!(waiting.commands_completed, 0);
            assert_eq!(
                status(&mut port, 2).application(),
                &ApplicationState::Admitted
            );
            assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Running);
            let commitment = match requirement {
                ShutdownCommitRequirement::CommittedVolatile => {
                    JournalReceiptState::CommittedVolatile
                }
                ShutdownCommitRequirement::Durable => JournalReceiptState::Durable,
            };
            state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(science_id, commitment.clone()));
            core.drive(ManualInstant::from_nanos(2)).unwrap();
            assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
            assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
            assert!(!core.persistence.has_pending_batch());
            let shutdown = Arc::clone(&state.borrow().attempts[1]);
            assert!(shutdown.persistence().is_none());
            state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(shutdown.id(), commitment));
            core.drive(ManualInstant::from_nanos(3)).unwrap();
            assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
            assert_eq!(core.world_tick(), Tick(1));
            assert_eq!(*sink_calls.lock().unwrap(), 0);
        }
    }

    #[test]
    fn journal_persistence_partial_flush_tail_waits_before_shutdown_can_finalize() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let ReceiptPersistenceFixture {
            mut core,
            mut port,
            state,
            sink_calls,
        } = receipt_persistence_fixture(
            Some(authority.clone()),
            Some(authority),
            ShutdownCommitRequirement::Durable,
            true,
        );
        let config = ScriptBotsConfig {
            persistence_interval: 60,
            ..core.world.config().clone()
        };
        submit(&mut port, 1, HostCommand::UpdateConfig(Box::new(config)));
        submit(&mut port, 2, HostCommand::Step);
        submit(&mut port, 3, HostCommand::FlushPersistence);
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(state.borrow().attempts.len(), 3);
        let flush = Arc::clone(&state.borrow().attempts[2]);
        assert_eq!(flush.persistence().unwrap().summary.tick, Tick(1));
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert!(matches!(
            core.health(),
            HostHealth::Blocked(HostBlocker::PersistencePending { batch_id, .. })
                if *batch_id == flush.id()
        ));
        submit(&mut port, 4, HostCommand::Shutdown);
        let earlier = state.borrow().attempts[..2]
            .iter()
            .map(|batch| JournalReceipt::new(batch.id(), JournalReceiptState::Durable))
            .collect::<Vec<_>>();
        state.borrow_mut().receipts.extend(earlier);
        core.drive(ManualInstant::from_nanos(1)).unwrap();
        assert_eq!(
            status(&mut port, 4).application(),
            &ApplicationState::Admitted
        );
        assert_eq!(core.persistence.last_admitted_tick(), None);
        assert!(core.capture_host_checkpoint_v1().is_err());

        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            flush.id(),
            JournalReceiptState::Durable,
        ));
        core.drive(ManualInstant::from_nanos(2)).unwrap();
        assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        let shutdown = Arc::clone(&state.borrow().attempts[3]);
        assert!(shutdown.persistence().is_none());
        state.borrow_mut().receipts.push_back(JournalReceipt::new(
            shutdown.id(),
            JournalReceiptState::Durable,
        ));
        core.drive(ManualInstant::from_nanos(3)).unwrap();
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(*sink_calls.lock().unwrap(), 0);
    }

    #[test]
    fn journal_persistence_closed_or_foreign_receipt_cannot_seal_core_science() {
        for closed in [false, true] {
            let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
            let ReceiptPersistenceFixture {
                mut core,
                mut port,
                state,
                sink_calls,
            } = receipt_persistence_fixture(
                Some(authority.clone()),
                Some(authority),
                ShutdownCommitRequirement::Durable,
                true,
            );
            state.borrow_mut().closed = closed;
            submit(&mut port, 1, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            let batch = Arc::clone(&state.borrow().attempts[0]);
            if closed {
                assert!(core.pending_journal_persistence.is_none());
                assert!(Arc::ptr_eq(&batch, &core.pending_journal_batch().unwrap()));
                assert_eq!(
                    core.retry_retained_journal().unwrap(),
                    Some(JournalAdmission::Closed {
                        batch_id: batch.id()
                    })
                );
            } else {
                state.borrow_mut().receipts.push_back(JournalReceipt::new(
                    JournalBatchId::new(HostSessionId::new(0x5108), batch.id().sequence()),
                    JournalReceiptState::Durable,
                ));
                core.drive(ManualInstant::from_nanos(1)).unwrap();
                assert!(matches!(
                    core.health(),
                    HostHealth::Faulted(HostFault::Protocol { code, .. })
                        if code == "unknown_journal_receipt"
                ));
            }
            assert_eq!(core.persistence.last_admitted_tick(), None);
            assert!(std::ptr::eq(
                core.persistence.pending_batch().unwrap(),
                batch.persistence().unwrap().as_ref()
            ));
            assert!(core.capture_host_checkpoint_v1().is_err());
            assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
            core.drive(ManualInstant::from_nanos(2)).unwrap();
            assert_eq!(core.world_tick(), Tick(1));
            assert_eq!(*sink_calls.lock().unwrap(), 0);
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "a completed brain-fault matrix covers retained admission, withheld and weak receipts, commitment, and storage failure"
    )]
    fn journal_persistence_drains_a_completed_brain_fault_before_the_driver_exits() {
        for initially_full in [false, true] {
            for commit_succeeds in [false, true] {
                let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
                let ReceiptPersistenceFixture {
                    mut core,
                    mut port,
                    state,
                    sink_calls,
                } = receipt_persistence_fixture(
                    Some(authority.clone()),
                    Some(authority),
                    ShutdownCommitRequirement::Durable,
                    true,
                );
                let config = ScriptBotsConfig {
                    population_minimum: 1,
                    population_spawn_interval: 0,
                    closed: false,
                    ..core.world.config().clone()
                };
                core.world.apply_config_update(config).unwrap();
                core.world
                    .brain_registry_mut()
                    .unwrap()
                    .register("test.receipt-fault", |_rng| {
                        Err(BrainSpawnError::new(
                            "test.receipt-fault",
                            std::io::Error::other("deliberate completed population failure"),
                        ))
                    });
                state.borrow_mut().full = initially_full;
                submit(&mut port, 1, HostCommand::Step);
                let completed = core.drive(ManualInstant::from_nanos(0)).unwrap();
                assert_eq!(completed.scientific_steps, 1);
                assert_eq!(core.world_tick(), Tick(1));
                assert!(matches!(
                    core.health(),
                    HostHealth::Faulted(HostFault::Scientific { code, .. })
                        if code == "brain_spawn"
                ));
                let batch = Arc::clone(&state.borrow().attempts[0]);
                assert!(batch.scientific().unwrap().fault().is_some());
                assert!(batch.persistence().is_some());
                if initially_full {
                    // The owner must stay live while its driver retries this exact allocation.
                    // The production-driver regressions exercise that retry without manual rescue.
                    assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                    state.borrow_mut().full = false;
                    assert_eq!(
                        core.retry_retained_journal().unwrap(),
                        Some(JournalAdmission::Accepted {
                            batch_id: batch.id()
                        })
                    );
                }
                assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                assert_eq!(core.persistence.last_admitted_tick(), None);
                assert_eq!(*sink_calls.lock().unwrap(), 0);
                let waiting = core.drive(ManualInstant::from_nanos(1)).unwrap();
                assert_eq!(waiting.scientific_steps, 0);
                assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                state.borrow_mut().receipts.push_back(JournalReceipt::new(
                    batch.id(),
                    JournalReceiptState::CommittedVolatile,
                ));
                core.drive(ManualInstant::from_nanos(2)).unwrap();
                assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                assert_eq!(core.persistence.last_admitted_tick(), None);
                let terminal = if commit_succeeds {
                    JournalReceiptState::Durable
                } else {
                    JournalReceiptState::Failed(JournalFailure {
                        code: "injected_fault_tick_storage_failure".to_owned(),
                        message: "the faulting tick did not reach commitment".to_owned(),
                    })
                };
                state
                    .borrow_mut()
                    .receipts
                    .push_back(JournalReceipt::new(batch.id(), terminal));
                core.drive(ManualInstant::from_nanos(3)).unwrap();
                assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
                assert_eq!(core.world_tick(), Tick(1));
                assert_eq!(
                    core.persistence.last_admitted_tick(),
                    commit_succeeds.then_some(Tick(1))
                );
                assert_eq!(core.persistence.has_pending_batch(), !commit_succeeds);
                assert!(core.world.brain_fault().is_some());
                assert!(core.capture_host_checkpoint_v1().is_err());
                assert_eq!(*sink_calls.lock().unwrap(), 0);
            }
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the real completed-fault matrix covers both drive paths, persistence cadences, sink ownership and commitment strengths"
    )]
    fn completed_fault_retains_partial_science_and_drains_every_admitted_journal() {
        for persistence_interval in [0, 1, 7] {
            for automatic in [false, true] {
                for paired_sink in [false, true] {
                    for requirement in [
                        ShutdownCommitRequirement::CommittedVolatile,
                        ShutdownCommitRequirement::Durable,
                    ] {
                        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
                        let ReceiptPersistenceFixture {
                            mut core,
                            mut port,
                            state,
                            sink_calls,
                        } = receipt_persistence_fixture(
                            paired_sink.then_some(authority.clone()),
                            paired_sink.then_some(authority),
                            requirement,
                            !automatic,
                        );
                        let config = ScriptBotsConfig {
                            persistence_interval,
                            population_minimum: 2,
                            population_spawn_interval: 0,
                            closed: false,
                            ..core.world.config().clone()
                        };
                        core.world.apply_config_update(config).unwrap();
                        let founder = core.world.try_spawn_agent(AgentData::default()).unwrap();
                        let founder_uid = core.world.agent_uid(founder).unwrap();
                        core.world.brain_registry_mut().unwrap().register(
                            "test.fault-tail",
                            |_rng| {
                                Err(BrainSpawnError::new(
                                    "test.fault-tail",
                                    std::io::Error::other("deliberate population factory failure"),
                                ))
                            },
                        );
                        let at = if automatic {
                            core.drive(ManualInstant::from_nanos(0)).unwrap();
                            10
                        } else {
                            submit(&mut port, 1, HostCommand::Step);
                            0
                        };
                        let completed = core.drive(ManualInstant::from_nanos(at)).unwrap();
                        assert_eq!(completed.scientific_steps, 1);
                        assert_eq!(core.world_tick(), Tick(1));
                        assert!(matches!(
                            core.health(),
                            HostHealth::Faulted(HostFault::Scientific { tick: Tick(1), code, .. })
                                if code == "brain_spawn"
                        ));
                        let batch = Arc::clone(&state.borrow().attempts[0]);
                        assert!(batch.scientific().unwrap().fault().is_some());
                        assert_eq!(batch.persistence().is_some(), persistence_interval != 0);
                        if let Some(persistence) = batch.persistence() {
                            assert_eq!(persistence.summary.tick, Tick(1));
                            assert!(
                                persistence
                                    .births
                                    .iter()
                                    .any(|birth| birth.agent_uid == founder_uid)
                            );
                            assert_ne!(
                                persistence.replay_events,
                                [] as [scriptbots_core::ReplayEvent; 0]
                            );
                        }
                        assert_eq!(
                            core.persistence.has_pending_batch(),
                            paired_sink && persistence_interval != 0
                        );
                        // A disabled cadence or independent sink leaves no pending core
                        // admission. Neither permits the owner to abandon its admitted audit.
                        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                        assert_eq!(
                            core.drive(ManualInstant::from_nanos(at + 1))
                                .unwrap()
                                .scientific_steps,
                            0
                        );
                        assert_eq!(state.borrow().attempts.len(), 1);
                        state.borrow_mut().receipts.push_back(JournalReceipt::new(
                            batch.id(),
                            JournalReceiptState::CommittedVolatile,
                        ));
                        core.drive(ManualInstant::from_nanos(at + 2)).unwrap();
                        if requirement == ShutdownCommitRequirement::Durable {
                            assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
                            state.borrow_mut().receipts.push_back(JournalReceipt::new(
                                batch.id(),
                                JournalReceiptState::Durable,
                            ));
                            core.drive(ManualInstant::from_nanos(at + 3)).unwrap();
                        }
                        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
                        assert_eq!(core.world_tick(), Tick(1));
                        assert!(!core.persistence.has_pending_batch());
                        assert_eq!(
                            core.persistence.last_admitted_tick(),
                            (persistence_interval != 0).then_some(Tick(1))
                        );
                        assert_eq!(
                            *sink_calls.lock().unwrap(),
                            usize::from(!paired_sink && persistence_interval != 0)
                        );
                        if !automatic {
                            assert_eq!(
                                status(&mut port, 1).journal(),
                                &if requirement == ShutdownCommitRequirement::Durable {
                                    JournalState::Durable
                                } else {
                                    JournalState::CommittedVolatile
                                }
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn completed_fault_does_not_hide_closed_journal_non_admission() {
        for automatic in [false, true] {
            let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
            let ReceiptPersistenceFixture {
                mut core,
                mut port,
                state,
                sink_calls,
            } = receipt_persistence_fixture(
                Some(authority.clone()),
                Some(authority),
                ShutdownCommitRequirement::Durable,
                !automatic,
            );
            let config = ScriptBotsConfig {
                population_minimum: 1,
                population_spawn_interval: 0,
                closed: false,
                ..core.world.config().clone()
            };
            core.world.apply_config_update(config).unwrap();
            core.world
                .brain_registry_mut()
                .unwrap()
                .register("test.closed-fault", |_rng| {
                    Err(BrainSpawnError::new(
                        "test.closed-fault",
                        std::io::Error::other("deliberate completed population failure"),
                    ))
                });
            state.borrow_mut().closed = true;
            let at = if automatic {
                core.drive(ManualInstant::from_nanos(0)).unwrap();
                10
            } else {
                submit(&mut port, 1, HostCommand::Step);
                0
            };
            assert_eq!(
                core.drive(ManualInstant::from_nanos(at))
                    .unwrap()
                    .scientific_steps,
                1
            );
            let retained = core.pending_journal_batch().unwrap();
            assert!(retained.scientific().unwrap().fault().is_some());
            assert!(core.world.brain_fault().is_some());
            assert!(matches!(
                core.health(),
                HostHealth::Faulted(HostFault::Journal { batch_id, failure })
                    if *batch_id == retained.id() && failure.code == "journal_closed"
            ));
            assert_eq!(core.latest_snapshot().health, *core.health());
            assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);
            assert_eq!(core.persistence.last_admitted_tick(), None);
            assert_eq!(*sink_calls.lock().unwrap(), 0);
            assert_eq!(
                core.drive(ManualInstant::from_nanos(at + 1))
                    .unwrap()
                    .scientific_steps,
                0
            );
            assert!(Arc::ptr_eq(
                &retained,
                &core.pending_journal_batch().unwrap()
            ));
        }
    }

    #[test]
    fn journal_persistence_cannot_replace_an_unrelated_or_unidentified_sink() {
        let authority = PersistenceCommitAuthority::from_owner(Arc::new(()));
        let foreign = PersistenceCommitAuthority::from_owner(Arc::new(()));
        for (journal_authority, sink_authority) in [
            (Some(authority.clone()), Some(foreign)),
            (Some(authority.clone()), None),
            (None, Some(authority)),
        ] {
            let ReceiptPersistenceFixture {
                mut core,
                mut port,
                sink_calls,
                ..
            } = receipt_persistence_fixture(
                journal_authority,
                sink_authority,
                ShutdownCommitRequirement::Durable,
                true,
            );
            submit(&mut port, 1, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            assert_eq!(*sink_calls.lock().unwrap(), 1);
            assert_eq!(core.persistence.last_admitted_tick(), Some(Tick(1)));
            assert!(!core.persistence.has_pending_batch());
            assert!(core.pending_journal_persistence.is_none());
            assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
        }
    }

    #[test]
    fn control_successes_emit_ordered_application_lifecycles_and_advance_on_receipt() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(90),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("control lifecycle host");
        let mut port = core.local_port();
        let commands = [
            (CommandId::from_client_sequence(11, 1), HostCommand::Pause),
            (CommandId::from_client_sequence(11, 2), HostCommand::Resume),
            (
                CommandId::from_client_sequence(11, 3),
                HostCommand::SetSpeed(2.0),
            ),
        ];
        for (command_id, command) in &commands {
            port.submit(CommandEnvelope::new(*command_id, command.clone()))
                .expect("control admission");
        }

        let receipt = core
            .drive(ManualInstant::from_nanos(0))
            .expect("control lifecycle boundary");
        assert_eq!(receipt.commands_completed, commands.len());
        let journal = journal_state.borrow();
        assert_eq!(journal.attempts.len(), commands.len());
        for (index, ((command_id, _), batch)) in commands.iter().zip(&journal.attempts).enumerate()
        {
            let lifecycle = batch
                .command_lifecycle()
                .expect("control command lifecycle");
            assert_eq!(
                lifecycle.schema_version(),
                crate::COMMAND_LIFECYCLE_SCHEMA_VERSION
            );
            assert_eq!(lifecycle.source_client_namespace(), 11);
            assert_eq!(lifecycle.envelope().command_id, *command_id);
            assert_eq!(lifecycle.transitions().len(), 2);
            assert_eq!(lifecycle.transitions()[0].ordinal(), 0);
            assert_eq!(
                lifecycle.transitions()[0].boundary().revisions.control,
                ControlRevision::new(0)
            );
            let terminal = lifecycle.terminal().expect("terminal control transition");
            assert!(matches!(
                terminal.application(),
                ApplicationState::Applied(_)
            ));
            assert_eq!(
                terminal.boundary().revisions.control,
                ControlRevision::new(u64::try_from(index + 1).expect("control revision"))
            );
            assert!(batch.requires_runtime_journal());
            assert_eq!(
                status(&mut port, command_id.get()).journal(),
                &JournalState::Pending
            );
        }
        drop(journal);
        core.drive(ManualInstant::from_nanos(1))
            .expect("control lifecycle receipts");
        for (command_id, _) in &commands {
            assert_eq!(
                status(&mut port, command_id.get()).journal(),
                &JournalState::Durable
            );
        }
    }

    #[test]
    fn validation_rejection_is_a_command_only_audit_with_no_admission() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(91),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("validation lifecycle host");
        let mut port = core.local_port();
        let rejected = submit(&mut port, 1, HostCommand::SetSpeed(-1.0));
        let duplicate = submit(&mut port, 1, HostCommand::SetSpeed(-1.0));
        assert_eq!(duplicate, rejected);
        assert_eq!(rejected.journal(), &JournalState::Pending);
        assert!(matches!(
            rejected.application(),
            ApplicationState::Rejected(RejectionReason::Validation { .. })
        ));

        core.drive(ManualInstant::from_nanos(0))
            .expect("validation audit boundary");
        let journal = journal_state.borrow();
        assert_eq!(journal.attempts.len(), 1);
        let lifecycle = journal.attempts[0]
            .command_lifecycle()
            .expect("validation lifecycle");
        assert_eq!(lifecycle.admission_sequence(), None);
        assert_eq!(lifecycle.transitions().len(), 1);
        assert!(matches!(
            lifecycle.transitions()[0].application(),
            ApplicationState::Rejected(RejectionReason::Validation { .. })
        ));
        assert_eq!(lifecycle.transitions()[0].boundary().tick, Tick(0));
        assert!(journal.attempts[0].scientific().is_none());
        assert!(journal.attempts[0].persistence().is_none());
        drop(journal);
        core.drive(ManualInstant::from_nanos(1))
            .expect("validation audit receipt");
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
    }

    #[test]
    fn config_identity_preserves_nan_bits_and_compacts_audited_envelopes() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(97),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("config identity host");
        let mut port = core.local_port();
        let mut envelopes = Vec::new();
        for sequence in 1_u128..=8 {
            let config = ScriptBotsConfig {
                initial_food: f32::from_bits(0x7fc0_0001),
                neuroflow: scriptbots_core::NeuroflowSettings {
                    hidden_layers: vec![64; 64],
                    ..scriptbots_core::NeuroflowSettings::default()
                },
                ..ScriptBotsConfig::default()
            };
            let envelope = CommandEnvelope::new(
                CommandId::new(sequence),
                HostCommand::UpdateConfig(Box::new(config)),
            );
            let rejected = port
                .submit(envelope.clone())
                .expect("non-finite config has inspectable rejection");
            assert!(matches!(
                rejected.application(),
                ApplicationState::Rejected(RejectionReason::Validation { .. })
            ));
            assert_eq!(rejected.journal(), &JournalState::Pending);
            assert_eq!(
                port.submit(envelope.clone())
                    .expect("same-bit NaN retry is idempotent"),
                rejected
            );
            envelopes.push(envelope);
        }

        core.drive(ManualInstant::from_nanos(0))
            .expect("config rejection audits");
        assert_eq!(journal_state.borrow().attempts.len(), envelopes.len());
        for envelope in &envelopes {
            let command_id = envelope.command_id;
            let authority_status = {
                let shared = core.shared.borrow();
                let authority = shared
                    .commands
                    .get(&command_id)
                    .expect("config command authority");
                assert!(
                    authority.envelope.is_none(),
                    "accepted lifecycle handoff must compact the full config envelope"
                );
                authority.status.clone()
            };
            assert_eq!(
                port.submit(envelope.clone())
                    .expect("exact retry uses compact identity"),
                authority_status
            );

            let mut changed = envelope.clone();
            let HostCommand::UpdateConfig(config) = &mut changed.command else {
                // ubs:ignore[rust.ownership.panic-macro] — collision test requires its actual config.
                panic!("test envelope is an update-config command");
            };
            config.initial_food = f32::from_bits(0x7fc0_0002);
            assert_eq!(
                port.submit(changed),
                Err(HostAccessError::CommandIdCollision { command_id })
            );
        }

        core.drive(ManualInstant::from_nanos(1))
            .expect("config rejection audit receipts");
        for envelope in &envelopes {
            assert_eq!(
                port.submit(envelope.clone())
                    .expect("exact retry remains idempotent after receipt")
                    .journal(),
                &JournalState::Durable
            );
        }
    }

    #[test]
    fn overload_audit_drains_before_the_earlier_admitted_science_command() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut test_options = options(true);
        test_options.command_capacity = 1;
        let mut core = HostCore::with_journal(
            HostSessionId::new(92),
            world(0),
            test_options,
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("overload audit host");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        let overloaded = submit(&mut port, 2, HostCommand::Pause);
        assert!(matches!(
            overloaded.application(),
            ApplicationState::Rejected(RejectionReason::Overloaded { capacity: 1 })
        ));

        core.drive(ManualInstant::from_nanos(0))
            .expect("ordered overload audit");
        let journal = journal_state.borrow();
        assert_eq!(journal.attempts.len(), 2);
        assert_eq!(journal.attempts[0].command_id(), Some(CommandId::new(2)));
        assert!(matches!(
            journal.attempts[0]
                .command_lifecycle()
                .and_then(CommandLifecycleEvidence::terminal)
                .map(CommandLifecycleTransition::application),
            Some(ApplicationState::Rejected(RejectionReason::Overloaded {
                capacity: 1
            }))
        ));
        assert_eq!(journal.attempts[1].command_id(), Some(CommandId::new(1)));
        assert!(journal.attempts[1].scientific().is_some());
        assert!(matches!(
            journal.attempts[1]
                .command_lifecycle()
                .and_then(CommandLifecycleEvidence::terminal)
                .map(CommandLifecycleTransition::application),
            Some(ApplicationState::Applied(_))
        ));
    }

    #[test]
    fn successful_step_and_config_batches_carry_applied_lifecycle_evidence() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(96),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("successful lifecycle host");
        let mut port = core.local_port();
        let mut config = core.world.config().clone();
        config.food_growth_rate = 0.02;
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::UpdateConfig(Box::new(config)));

        let receipt = core
            .drive(ManualInstant::from_nanos(0))
            .expect("step and config lifecycle boundary");
        assert_eq!(receipt.commands_completed, 2);
        let journal = journal_state.borrow();
        assert_eq!(journal.attempts.len(), 2);
        for batch in &journal.attempts {
            let lifecycle = batch
                .command_lifecycle()
                .expect("successful command lifecycle");
            assert_eq!(lifecycle.transitions().len(), 2);
            assert!(matches!(
                lifecycle
                    .terminal()
                    .map(CommandLifecycleTransition::application),
                Some(ApplicationState::Applied(_))
            ));
            assert!(batch.requires_runtime_journal());
        }
        assert!(matches!(
            &journal.attempts[0]
                .command_lifecycle()
                .expect("step lifecycle")
                .envelope()
                .command,
            HostCommand::Step
        ));
        assert!(journal.attempts[0].scientific().is_some());
        assert!(matches!(
            &journal.attempts[1]
                .command_lifecycle()
                .expect("config lifecycle")
                .envelope()
                .command,
            HostCommand::UpdateConfig(_)
        ));
        assert!(journal.attempts[1].scientific().is_none());
    }

    #[test]
    fn admitted_revision_conflicts_and_failures_keep_their_application_boundaries() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(93),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("terminal lifecycle host");
        let mut port = core.local_port();
        port.submit(
            envelope(1, HostCommand::Pause)
                .expecting_scientific_revision(ScientificRevision::new(7)),
        )
        .expect("conflicting admission");
        core.latched_fault = Some(HostFault::Scientific {
            tick: Tick(0),
            code: "injected".to_owned(),
            message: "test fault".to_owned(),
        });
        submit(&mut port, 2, HostCommand::Step);

        core.drive(ManualInstant::from_nanos(0))
            .expect("conflict and failure audits");
        let journal = journal_state.borrow();
        assert_eq!(journal.attempts.len(), 2);
        let conflict = journal.attempts[0]
            .command_lifecycle()
            .expect("conflict lifecycle");
        assert!(matches!(
            conflict.terminal().map(CommandLifecycleTransition::application),
            Some(ApplicationState::Rejected(
                RejectionReason::ScientificRevisionConflict {
                    expected,
                    actual,
                }
            )) if *expected == ScientificRevision::new(7)
                && *actual == ScientificRevision::new(0)
        ));
        let failed = journal.attempts[1]
            .command_lifecycle()
            .expect("failure lifecycle");
        assert!(matches!(
            failed.terminal().map(CommandLifecycleTransition::application),
            Some(ApplicationState::Failed(ApplicationFailure { code, .. }))
                if code == "science_blocked"
        ));
        assert_eq!(
            conflict.transitions()[0].boundary(),
            conflict.transitions()[1].boundary()
        );
        assert_eq!(
            failed.transitions()[0].boundary(),
            failed.transitions()[1].boundary()
        );
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
        assert_eq!(status(&mut port, 2).journal(), &JournalState::Pending);
        drop(journal);
        core.drive(ManualInstant::from_nanos(1))
            .expect("conflict and failure audit receipts");
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
        assert_eq!(status(&mut port, 2).journal(), &JournalState::Durable);
    }

    #[test]
    fn full_control_audit_retries_the_exact_arc() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            full: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(94),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("full control audit host");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Pause);
        core.drive(ManualInstant::from_nanos(0))
            .expect("full control audit boundary");
        let retained = core
            .pending_journal_batch()
            .expect("retained control audit");
        assert!(Arc::ptr_eq(&retained, &journal_state.borrow().attempts[0]));
        assert!(
            core.shared
                .borrow()
                .commands
                .get(&CommandId::new(1))
                .expect("control authority")
                .envelope
                .is_none(),
            "the retained exact batch supersedes the authority envelope"
        );
        assert_eq!(
            port.submit(envelope(1, HostCommand::Pause))
                .expect("exact retry uses compact identity")
                .journal(),
            &JournalState::Pending
        );
        assert_eq!(
            port.submit(envelope(1, HostCommand::Resume)),
            Err(HostAccessError::CommandIdCollision {
                command_id: CommandId::new(1)
            })
        );

        journal_state.borrow_mut().full = false;
        let retried = core
            .retry_retained_journal()
            .expect("control audit retry")
            .expect("retained admission result");
        assert!(retried.is_accepted());
        assert!(Arc::ptr_eq(
            &journal_state.borrow().attempts[0],
            &journal_state.borrow().attempts[1]
        ));
        assert!(core.pending_journal_batch().is_none());
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);
        core.drive(ManualInstant::from_nanos(1))
            .expect("control audit receipt");
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
    }

    #[test]
    fn pending_host_stopping_audit_blocks_shutdown_then_stopped_ingress_fails_typed() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            full: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(95),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("shutdown audit host");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Shutdown);
        let stopping = submit(&mut port, 2, HostCommand::Pause);
        assert!(matches!(
            stopping.application(),
            ApplicationState::Rejected(RejectionReason::HostStopping)
        ));

        let blocked = core
            .drive(ManualInstant::from_nanos(0))
            .expect("blocked shutdown audit ordering");
        assert!(matches!(
            blocked.blocker,
            Some(HostBlocker::JournalFull { .. })
        ));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Running);
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Admitted
        ));
        {
            let journal = journal_state.borrow();
            assert_eq!(journal.attempts.len(), 1);
            assert_eq!(journal.attempts[0].command_id(), Some(CommandId::new(2)));
            assert!(matches!(
                journal.attempts[0]
                    .command_lifecycle()
                    .and_then(CommandLifecycleEvidence::terminal)
                    .map(CommandLifecycleTransition::application),
                Some(ApplicationState::Rejected(RejectionReason::HostStopping))
            ));
        }
        journal_state.borrow_mut().full = false;
        core.retry_retained_journal()
            .expect("stopping audit retry")
            .expect("retained stopping audit");
        core.drive(ManualInstant::from_nanos(1))
            .expect("shutdown applies after audit admission");
        {
            let journal = journal_state.borrow();
            assert_eq!(journal.attempts.len(), 3);
            assert!(Arc::ptr_eq(&journal.attempts[0], &journal.attempts[1]));
            assert_eq!(journal.attempts[2].command_id(), Some(CommandId::new(1)));
            assert!(journal.attempts[2].is_applied_shutdown());
            assert!(matches!(
                journal.attempts[2]
                    .command_lifecycle()
                    .and_then(CommandLifecycleEvidence::terminal)
                    .map(CommandLifecycleTransition::application),
                Some(ApplicationState::Applied(_))
            ));
        }
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        core.drive(ManualInstant::from_nanos(2))
            .expect("durable shutdown audit receipts");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(
            port.submit(envelope(3, HostCommand::Pause)),
            Err(HostAccessError::CommandEvidenceClosed {
                lifecycle: HostLifecycle::Stopped,
            })
        );
    }

    #[test]
    fn scientific_event_ring_wraps_with_exact_live_memory_catch_up() {
        let mut event_options = options(true);
        event_options.scientific_event_capacity = 2;
        event_options.volatile_event_history_capacity = 8;
        let mut core = HostCore::new(HostSessionId::new(70), world(0), event_options)
            .expect("event catch-up host");
        let mut port = core.local_port();
        let mut client = crate::HostClient::new(port.clone());
        let mut slow = client.event_cursor();

        for id in 1..=3 {
            submit(&mut port, id, HostCommand::Step);
            core.drive(ManualInstant::from_nanos(
                u64::try_from(id).expect("small event sequence"),
            ))
            .expect("scientific event drive");
        }

        let hub = core.event_hub();
        for last_seen in 1..=3 {
            for limit in [0, 1, usize::MAX] {
                let cursor = hub.resume_after(EventSequence::new(last_seen));
                let crate::EventPoll::Contiguous(page) =
                    hub.poll(cursor, limit).expect("bounded hot page")
                else {
                    unreachable!("every cursor at or beyond the hot prefix has a hot page");
                };
                assert_eq!(page.latest, EventSequence::new(3));
                assert!(
                    page.events
                        .iter()
                        .map(|entry| entry.event.sequence.get())
                        .eq(((last_seen + 1)..=3).take(limit))
                );
            }
        }

        let gap = match client
            .read_events(&mut slow, usize::MAX)
            .expect("slow event poll")
        {
            crate::EventPoll::Gap(gap) => gap,
            other @ crate::EventPoll::Contiguous(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires observed missing prefix.
                panic!("slow cursor must receive a gap, got {other:?}")
            }
        };
        assert_eq!(gap.expected, EventSequence::new(1));
        assert_eq!(gap.missing.first, EventSequence::new(1));
        assert_eq!(gap.missing.last, EventSequence::new(1));
        assert_eq!(gap.hot_available.first, EventSequence::new(2));
        assert_eq!(gap.hot_available.last, EventSequence::new(3));
        assert_eq!(slow.last_seen(), EventSequence::new(0));
        let locator = match gap.catch_up {
            crate::EventCatchUpState::Available(locator) => locator,
            other @ crate::EventCatchUpState::Unavailable(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires a real memory locator.
                panic!("live memory locator expected, got {other:?}")
            }
        };
        assert_eq!(locator.guarantee(), EventCatchUpGuarantee::LiveMemory);
        let caught_up = client
            .catch_up_events(&mut slow, locator, 1)
            .expect("live memory catch-up");
        let crate::EventCatchUp::Contiguous(page) = caught_up else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires actual retained catch-up.
            panic!("live memory catch-up must be contiguous");
        };
        assert_eq!(page.source, EventPageSource::LiveMemory);
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].event.sequence, EventSequence::new(1));
        assert_eq!(
            page.events[0].commitment,
            EventCommitment::CommittedVolatile
        );
        assert_eq!(slow.last_seen(), EventSequence::new(1));

        let crate::EventPoll::Contiguous(hot) = client
            .read_events(&mut slow, usize::MAX)
            .expect("hot suffix")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires catch-up to rejoin live events.
            panic!("caught-up cursor must rejoin hot ring");
        };
        assert_eq!(
            hot.events
                .iter()
                .map(|entry| entry.event.sequence)
                .collect::<Vec<_>>(),
            [EventSequence::new(2), EventSequence::new(3)]
        );
        assert_eq!(slow.last_seen(), EventSequence::new(3));
        let crate::EventPoll::Contiguous(duplicate) = client
            .read_events(&mut slow, usize::MAX)
            .expect("duplicate tip poll")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test rejects a gap at the observed tip.
            panic!("tip poll must remain contiguous");
        };
        assert_eq!(duplicate.events, Vec::<JournaledScientificEvent>::new());
        assert_eq!(slow.last_seen(), EventSequence::new(3));

        let mut wrong_session = crate::EventCursor::beginning(HostSessionId::new(71));
        let before = wrong_session;
        assert!(client.read_events(&mut wrong_session, 1).is_err());
        assert_eq!(wrong_session, before);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one public-boundary test contrasts recoverable and explicitly accepted event gaps through the same frontend API"
    )]
    fn null_frontend_exercises_live_catch_up_and_explicit_unavailable_gap_acceptance() {
        let mut live_options = options(true);
        live_options.scientific_event_capacity = 1;
        live_options.volatile_event_history_capacity = 4;
        let mut live_core = HostCore::new(HostSessionId::new(81), world(0), live_options)
            .expect("null-frontend live-memory host");
        let mut live_frontend = crate::NullFrontend::new(live_core.local_port(), 11);

        live_frontend.step().expect("first live frontend step");
        live_frontend
            .drive_at(&mut live_core, ManualInstant::from_nanos(0))
            .expect("first live frontend drive");
        live_frontend
            .drive_at(&mut live_core, ManualInstant::from_nanos(1))
            .expect("first live frontend commitment");
        live_frontend.step().expect("second live frontend step");
        live_frontend
            .drive_at(&mut live_core, ManualInstant::from_nanos(2))
            .expect("second live frontend drive");
        live_frontend
            .drive_at(&mut live_core, ManualInstant::from_nanos(3))
            .expect("second live frontend commitment");

        let live_gap = match live_frontend
            .read_events(usize::MAX)
            .expect("public live frontend event read")
        {
            crate::EventPoll::Gap(gap) => gap,
            other @ crate::EventPoll::Contiguous(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — public frontend test requires ring expiry.
                panic!("wrapped live frontend must observe a gap, got {other:?}")
            }
        };
        let live_locator = match live_gap.catch_up {
            crate::EventCatchUpState::Available(locator) => locator,
            other @ crate::EventCatchUpState::Unavailable(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — public frontend test requires its locator.
                panic!("live frontend must receive a catch-up locator, got {other:?}")
            }
        };
        let EventCatchUp::Contiguous(caught_up) = live_frontend
            .catch_up_events(live_locator, 1)
            .expect("public live frontend catch-up")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires actual frontend catch-up.
            panic!("live frontend catch-up must be contiguous");
        };
        assert_eq!(caught_up.source, EventPageSource::LiveMemory);
        assert_eq!(caught_up.events.len(), 1);
        assert_eq!(caught_up.events[0].event.sequence, EventSequence::new(1));
        let crate::EventPoll::Contiguous(live_hot) = live_frontend
            .read_events(1)
            .expect("public live frontend hot suffix")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires resumed live frontend events.
            panic!("live frontend must rejoin the hot ring");
        };
        assert_eq!(live_hot.events.len(), 1);
        assert_eq!(live_hot.events[0].event.sequence, EventSequence::new(2));

        let state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut unavailable_options = options(true);
        unavailable_options.scientific_event_capacity = 1;
        unavailable_options.volatile_event_history_capacity = 4;
        let mut unavailable_core = HostCore::with_journal(
            HostSessionId::new(82),
            world(0),
            unavailable_options,
            Box::new(FakeJournal { state }),
        )
        .expect("null-frontend no-reader host");
        let mut unavailable_frontend = crate::NullFrontend::new(unavailable_core.local_port(), 12);
        unavailable_frontend
            .step()
            .expect("first unavailable frontend step");
        unavailable_frontend
            .drive_at(&mut unavailable_core, ManualInstant::from_nanos(0))
            .expect("first unavailable frontend drive");
        unavailable_frontend
            .drive_at(&mut unavailable_core, ManualInstant::from_nanos(1))
            .expect("first unavailable frontend commitment");
        unavailable_frontend
            .step()
            .expect("second unavailable frontend step");
        unavailable_frontend
            .drive_at(&mut unavailable_core, ManualInstant::from_nanos(2))
            .expect("second unavailable frontend drive");
        unavailable_frontend
            .drive_at(&mut unavailable_core, ManualInstant::from_nanos(3))
            .expect("second unavailable frontend commitment");

        let unavailable_gap = match unavailable_frontend
            .read_events(1)
            .expect("public unavailable frontend event read")
        {
            crate::EventPoll::Gap(gap) => gap,
            other @ crate::EventPoll::Contiguous(_) => {
                // ubs:ignore[rust.ownership.panic-macro] — no-reader test requires explicit gap.
                panic!("no-reader frontend must observe a gap, got {other:?}")
            }
        };
        assert_eq!(
            unavailable_gap.catch_up,
            crate::EventCatchUpState::Unavailable(EventCatchUpUnavailableReason::NoReader)
        );
        unavailable_frontend
            .accept_event_gap(unavailable_gap)
            .expect("explicitly accept unavailable prefix");
        let crate::EventPoll::Contiguous(unavailable_hot) = unavailable_frontend
            .read_events(1)
            .expect("public hot read after accepting gap")
        else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires explicit gap acceptance.
            panic!("accepted no-reader gap must resume at the hot ring");
        };
        assert_eq!(unavailable_hot.events.len(), 1);
        assert_eq!(
            unavailable_hot.events[0].event.sequence,
            EventSequence::new(2)
        );
    }

    #[test]
    fn pending_event_high_water_stops_before_loss_and_resumes_exact_step() {
        let state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut event_options = options(true);
        event_options.scientific_event_capacity = 2;
        event_options.volatile_event_history_capacity = 8;
        let mut core = HostCore::with_journal(
            HostSessionId::new(72),
            world(0),
            event_options,
            Box::new(FakeJournal {
                state: Rc::clone(&state),
            }),
        )
        .expect("high-water host");
        let mut port = core.local_port();
        for id in 1..=3 {
            let status = submit(&mut port, id, HostCommand::Step);
            assert!(matches!(status.application(), ApplicationState::Admitted));
        }

        let first = core
            .drive(ManualInstant::from_nanos(0))
            .expect("high-water drive");
        assert_eq!(first.commands_completed, 2);
        assert_eq!(first.scientific_steps, 2);
        assert_eq!(core.world_tick(), Tick(2));
        assert_eq!(port.queue_depth(), 1);
        assert_eq!(core.event_hub().len(), 2);
        assert_eq!(core.event_hub().pending_count(), 2);
        assert!(matches!(
            first.blocker,
            Some(HostBlocker::EventJournalHighWater {
                capacity: 2,
                pending: 2,
                oldest_pending: Some(_),
                ..
            })
        ));
        let blocked_digest = core
            .scientific_digest_v1()
            .expect("blocked scientific digest");
        let blocked_revision = core.latest_snapshot().revisions.scientific;
        let second = core
            .drive(ManualInstant::from_nanos(1_000))
            .expect("repeated high-water drive");
        assert_eq!(second.scientific_steps, 0);
        assert_eq!(port.queue_depth(), 1);
        assert_eq!(
            core.scientific_digest_v1()
                .expect("repeated blocked digest"),
            blocked_digest
        );
        assert_eq!(
            core.latest_snapshot().revisions.scientific,
            blocked_revision
        );

        let batch_ids = state
            .borrow()
            .attempts
            .iter()
            .map(|batch| batch.id())
            .collect::<Vec<_>>();
        assert_eq!(batch_ids.len(), 2);
        state.borrow_mut().receipts.extend(
            batch_ids
                .iter()
                .copied()
                .map(|batch_id| JournalReceipt::new(batch_id, JournalReceiptState::Durable)),
        );
        let resumed = core
            .drive(ManualInstant::from_nanos(1_001))
            .expect("event-pressure recovery");
        assert_eq!(resumed.commands_completed, 1);
        assert_eq!(resumed.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(state.borrow().attempts.len(), 3);
        assert_eq!(
            status(&mut port, 3).application(),
            &ApplicationState::Applied(AppliedCommand {
                tick: Tick(3),
                revisions: core.latest_snapshot().revisions,
            })
        );
    }

    #[test]
    fn running_automatic_high_water_discards_blocked_time_and_resumes_one_step() {
        let state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut event_options = options(false);
        event_options.scientific_event_capacity = 2;
        event_options.volatile_event_history_capacity = 8;
        let mut core = HostCore::with_journal(
            HostSessionId::new(79),
            world(0),
            event_options,
            Box::new(FakeJournal {
                state: Rc::clone(&state),
            }),
        )
        .expect("automatic high-water host");

        core.drive(ManualInstant::from_nanos(0))
            .expect("automatic epoch");
        assert_eq!(
            core.drive(ManualInstant::from_nanos(10))
                .expect("first automatic boundary")
                .scientific_steps,
            1
        );
        assert_eq!(
            core.drive(ManualInstant::from_nanos(20))
                .expect("second automatic boundary")
                .scientific_steps,
            1
        );
        assert_eq!(core.world_tick(), Tick(2));

        let pressure = core
            .drive(ManualInstant::from_nanos(1_000))
            .expect("automatic high-water boundary");
        assert_eq!(pressure.scientific_steps, 0);
        assert_eq!(pressure.automatic_steps_due, 98);
        assert_eq!(pressure.automatic_steps_skipped, 94);
        assert!(matches!(
            pressure.blocker,
            Some(HostBlocker::EventJournalHighWater {
                capacity: 2,
                pending: 2,
                reason: crate::EventHighWaterReason::Pending,
                ..
            })
        ));
        assert_eq!(core.world_tick(), Tick(2));

        let still_blocked = core
            .drive(ManualInstant::from_nanos(2_000))
            .expect("blocked time does not accumulate");
        assert_eq!(still_blocked.scientific_steps, 0);
        assert_eq!(still_blocked.automatic_steps_due, 0);
        assert_eq!(still_blocked.automatic_steps_skipped, 0);

        let batch_ids = state
            .borrow()
            .attempts
            .iter()
            .map(|batch| batch.id())
            .collect::<Vec<_>>();
        assert_eq!(batch_ids.len(), 2);
        state.borrow_mut().receipts.extend(
            batch_ids
                .iter()
                .copied()
                .map(|batch_id| JournalReceipt::new(batch_id, JournalReceiptState::Durable)),
        );
        let recovery = core
            .drive(ManualInstant::from_nanos(3_000))
            .expect("clear automatic event pressure");
        assert_eq!(recovery.scientific_steps, 0);
        assert_eq!(recovery.automatic_steps_due, 0);
        assert_eq!(core.world_tick(), Tick(2));

        let resumed = core
            .drive(ManualInstant::from_nanos(3_010))
            .expect("resume automatic cadence");
        assert_eq!(resumed.automatic_steps_due, 1);
        assert_eq!(resumed.automatic_steps_skipped, 0);
        assert_eq!(resumed.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(state.borrow().attempts.len(), 3);
    }

    #[test]
    fn maintenance_drive_cancels_an_unused_full_ring_reservation() {
        let state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut event_options = options(true);
        event_options.scientific_event_capacity = 2;
        event_options.volatile_event_history_capacity = 8;
        let mut core = HostCore::with_journal(
            HostSessionId::new(80),
            world(0),
            event_options,
            Box::new(FakeJournal {
                state: Rc::clone(&state),
            }),
        )
        .expect("reservation-cancellation host");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("fill event ring");
        core.drive(ManualInstant::from_nanos(1))
            .expect("make full ring durable");
        assert_eq!(core.events.len(), 2);
        assert_eq!(core.events.pending_count(), 0);

        let retained_batch = Arc::clone(
            state
                .borrow()
                .attempts
                .first()
                .expect("first scientific journal batch"),
        );
        let boundary = Arc::clone(
            retained_batch
                .scientific()
                .expect("first batch scientific boundary"),
        );
        assert!(
            core.events
                .prepare_publish()
                .expect("reserve durable full-ring front")
                .is_none()
        );
        let published_before = core.events.published_total();
        core.drive(ManualInstant::from_nanos(2))
            .expect("maintenance-only drive cancels reservation");

        assert!(matches!(
            core.events.publish_pending(
                JournalBatchId::new(core.session_id, 99),
                retained_batch.applied(),
                boundary,
            ),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(core.events.published_total(), published_before);
        assert_eq!(core.events.len(), 2);

        submit(&mut port, 3, HostCommand::Step);
        let legitimate = core
            .drive(ManualInstant::from_nanos(3))
            .expect("host obtains a fresh reservation");
        assert_eq!(legitimate.scientific_steps, 1);
        assert_eq!(core.events.published_total(), published_before + 1);
        assert_eq!(core.events.len(), 2);
    }

    #[test]
    fn delayed_old_journal_receipt_cannot_rewind_last_applied_command() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(75),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with delayed receipts");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Pause);
        core.drive(ManualInstant::from_nanos(0))
            .expect("step then newer control application");
        assert_eq!(
            core.latest_snapshot().last_applied_command,
            Some(CommandId::new(2))
        );

        let old_batch = journal_state.borrow().attempts[0].id();
        journal_state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(old_batch, JournalReceiptState::Durable));
        core.drive(ManualInstant::from_nanos(1))
            .expect("delayed old receipt");
        core.publish_snapshot().expect("diagnostic republish");
        assert_eq!(
            core.latest_snapshot().last_applied_command,
            Some(CommandId::new(2))
        );
    }

    #[test]
    fn scientific_boundary_survives_when_core_persistence_is_disabled() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(8),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with recording journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("recorded step");

        let journal = journal_state.borrow();
        let batch = journal.attempts.first().expect("one journal attempt");
        assert!(batch.persistence().is_none());
        let boundary = batch.scientific().expect("lossless scientific outcome");
        assert_eq!(boundary.summary().tick, Tick(1));
        assert_eq!(boundary.events().tick, Tick(1));
        assert_eq!(boundary.births().len(), boundary.summary().births);
        assert_eq!(boundary.deaths().len(), boundary.summary().deaths);
    }

    #[test]
    fn terminal_journal_fault_pauses_playback_but_backpressure_preserves_running_intent() {
        for closed in [false, true] {
            let state = Rc::new(RefCell::new(FakeJournalState {
                full: !closed,
                closed,
                ..FakeJournalState::default()
            }));
            let mut core = HostCore::with_journal(
                HostSessionId::new(82),
                world(0),
                options(false),
                Box::new(FakeJournal {
                    state: Rc::clone(&state),
                }),
            )
            .expect("journal protocol fixture");
            core.drive(ManualInstant::from_nanos(0)).expect("epoch");
            assert!(!core.latest_snapshot().playback.paused);
            let first = core.drive(ManualInstant::from_nanos(10)).expect("tick");
            assert_eq!(first.scientific_steps, 1);
            assert_eq!(core.world_tick(), Tick(1));
            let snapshot = core.latest_snapshot();
            assert_eq!(snapshot.health.fault().is_some(), closed);
            assert_eq!(snapshot.playback.paused, closed);
            let fault = snapshot.health.fault().cloned();
            let later = core
                .drive(ManualInstant::from_nanos(100))
                .expect("later wake");
            assert_eq!(later.scientific_steps, 0);
            assert_eq!(core.world_tick(), Tick(1));
            assert_eq!(state.borrow().attempts.len(), 1);
            assert_eq!(core.latest_snapshot().health.fault().cloned(), fault);

            if !closed {
                state.borrow_mut().full = false;
                assert!(matches!(
                    core.retry_retained_journal().expect("retry exact batch"),
                    Some(JournalAdmission::Accepted { .. })
                ));
                core.drive(ManualInstant::from_nanos(100))
                    .expect("receive retry acknowledgement");
                let resumed = core.drive(ManualInstant::from_nanos(110)).expect("resume");
                assert_eq!(resumed.scientific_steps, 1);
                assert_eq!(core.world_tick(), Tick(2));
                assert!(!core.latest_snapshot().playback.paused);
            }
        }
    }

    #[test]
    fn full_journal_retains_the_exact_arc_and_stops_later_science_until_retry() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            full: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(9),
            world(1),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with fake journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Resume);

        let blocked = core
            .drive(ManualInstant::from_nanos(0))
            .expect("completed step with backpressure");
        assert_eq!(blocked.scientific_steps, 1);
        assert!(matches!(
            blocked.blocker,
            Some(HostBlocker::JournalFull { .. })
        ));
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(port.queue_depth(), 1);
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Pending);

        let retained = core.pending_journal_batch().expect("exact retained batch");
        assert_eq!(
            retained
                .scientific()
                .expect("lossless scientific boundary")
                .summary()
                .tick,
            Tick(1)
        );
        assert!(retained.persistence().is_some());
        assert!(Arc::ptr_eq(&retained, &journal_state.borrow().attempts[0]));

        let blocked_now = DEFAULT_TICK_PERIOD_NANOS.saturating_mul(4);
        let still_blocked = core
            .drive(ManualInstant::from_nanos(blocked_now))
            .expect("elapsed time cannot bypass retained journal work");
        assert_eq!(still_blocked.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(1));
        assert_eq!(port.queue_depth(), 1);
        assert!(Arc::ptr_eq(
            &retained,
            &core
                .pending_journal_batch()
                .expect("same batch remains retained")
        ));

        journal_state.borrow_mut().full = false;
        let retried = core
            .retry_retained_journal()
            .expect("retry call")
            .expect("retained work existed");
        assert!(retried.is_accepted());
        assert!(Arc::ptr_eq(
            &journal_state.borrow().attempts[0],
            &journal_state.borrow().attempts[1]
        ));

        let resumed = core
            .drive(ManualInstant::from_nanos(blocked_now.saturating_add(1)))
            .expect("receipt and queued resume");
        assert_eq!(resumed.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(1));
        assert!(!core.latest_snapshot().playback.paused);
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
    }

    #[test]
    fn closed_journal_is_terminal_on_the_journal_axis_and_queryable_in_health() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            closed: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(10),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: journal_state,
            }),
        )
        .expect("host with closed journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);

        let receipt = core
            .drive(ManualInstant::from_nanos(0))
            .expect("step completed before closed journal result");
        assert_eq!(receipt.scientific_steps, 1);
        assert!(matches!(
            receipt.blocker,
            Some(HostBlocker::JournalClosed { .. })
        ));
        assert!(matches!(
            status(&mut port, 1).journal(),
            JournalState::Failed(_)
        ));
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Journal { .. })
        ));
        assert!(core.pending_journal_batch().is_some());
    }

    #[test]
    fn shutdown_closes_admission_in_order_and_stops_after_its_receipt() {
        let (mut core, mut port) = host(true);
        let shutdown = submit(&mut port, 1, HostCommand::Shutdown);
        assert!(matches!(shutdown.application(), ApplicationState::Admitted));
        let rejected = submit(&mut port, 2, HostCommand::Pause);
        assert!(matches!(
            rejected.application(),
            ApplicationState::Rejected(RejectionReason::HostStopping)
        ));

        core.drive(ManualInstant::from_nanos(0))
            .expect("shutdown application");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        core.drive(ManualInstant::from_nanos(1))
            .expect("volatile shutdown receipt");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(
            status(&mut port, 1).journal(),
            &JournalState::CommittedVolatile
        );
    }

    #[test]
    fn paused_durable_adapter_keeps_polling_after_a_volatile_step_receipt() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(0x1201),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("paused host with controlled two-stage receipts");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("explicit step application");
        let batch_id = journal_state.borrow().attempts[0].id();
        for (nanos, receipt, interest) in [
            (
                1,
                JournalReceiptState::CommittedVolatile,
                HostDriveInterest::Draining,
            ),
            (2, JournalReceiptState::Durable, HostDriveInterest::WakeOnly),
        ] {
            journal_state
                .borrow_mut()
                .receipts
                .push_back(JournalReceipt::new(batch_id, receipt));
            core.drive(ManualInstant::from_nanos(nanos))
                .expect("receipt maintenance");
            assert_eq!(core.drive_interest(), interest);
            assert_eq!(
                core.world_tick(),
                Tick(1),
                "maintenance must not step science"
            );
            assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Running);
        }
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
    }

    #[test]
    fn durable_adapter_shutdown_waits_past_a_volatile_receipt() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let mut core = HostCore::with_journal(
            HostSessionId::new(12),
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with progressive durable journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Shutdown);
        core.drive(ManualInstant::from_nanos(0))
            .expect("shutdown application");

        let shutdown_id = journal_state.borrow().attempts[0].id();
        journal_state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(
                shutdown_id,
                JournalReceiptState::CommittedVolatile,
            ));
        core.drive(ManualInstant::from_nanos(1))
            .expect("progressive volatile receipt");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        assert_eq!(
            status(&mut port, 1).journal(),
            &JournalState::CommittedVolatile
        );

        journal_state
            .borrow_mut()
            .receipts
            .push_back(JournalReceipt::new(
                shutdown_id,
                JournalReceiptState::Durable,
            ));
        core.drive(ManualInstant::from_nanos(2))
            .expect("durable shutdown receipt");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
        assert_eq!(status(&mut port, 1).journal(), &JournalState::Durable);
    }

    #[test]
    fn earlier_journal_failure_blocks_shutdown_even_if_health_fault_is_overwritten() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState {
            suppress_receipts: true,
            ..FakeJournalState::default()
        }));
        let session_id = HostSessionId::new(13);
        let mut core = HostCore::with_journal(
            session_id,
            world(0),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with manually acknowledged journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Shutdown);
        core.drive(ManualInstant::from_nanos(0))
            .expect("ordered step and shutdown application");

        let earlier_id = journal_state.borrow().attempts[0].id();
        let shutdown_id = journal_state.borrow().attempts[1].id();
        journal_state.borrow_mut().receipts.extend([
            JournalReceipt::new(
                earlier_id,
                JournalReceiptState::Failed(JournalFailure {
                    code: "write_failed".to_owned(),
                    message: "injected terminal failure".to_owned(),
                }),
            ),
            JournalReceipt::new(
                JournalBatchId::new(session_id, 999),
                JournalReceiptState::Durable,
            ),
            JournalReceipt::new(shutdown_id, JournalReceiptState::Durable),
        ]);
        core.drive(ManualInstant::from_nanos(1))
            .expect("failure, malformed receipt, and shutdown durability");

        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        assert!(matches!(
            status(&mut port, 1).journal(),
            JournalState::Failed(_)
        ));
        assert_eq!(status(&mut port, 2).journal(), &JournalState::Durable);
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Protocol { .. })
        ));
    }

    #[test]
    fn stale_shutdown_cas_reopens_ingress_without_advancing_control() {
        let (mut core, mut port) = host(true);
        port.submit(
            envelope(1, HostCommand::Shutdown).expecting_control_revision(ControlRevision::new(7)),
        )
        .expect("guarded shutdown admission");
        core.drive(ManualInstant::from_nanos(0))
            .expect("shutdown conflict");

        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Rejected(RejectionReason::ControlRevisionConflict { .. })
        ));
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Running);
        assert_eq!(
            core.latest_snapshot().revisions.control,
            ControlRevision::new(0)
        );
        assert!(matches!(
            submit(&mut port, 2, HostCommand::Pause).application(),
            ApplicationState::Admitted
        ));
    }

    #[test]
    fn shutdown_journals_the_exact_partial_persistence_tail() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(11),
            world(3),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with cadence journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("two deferred persistence steps");
        journal_state.borrow_mut().full = true;
        submit(&mut port, 3, HostCommand::Shutdown);

        let receipt = core
            .drive(ManualInstant::from_nanos(1))
            .expect("shutdown tail backpressure");
        assert!(matches!(
            receipt.blocker,
            Some(HostBlocker::JournalFull { .. })
        ));
        let retained = core
            .pending_journal_batch()
            .expect("shutdown tail retained");
        assert!(
            retained
                .command()
                .is_some_and(|command| matches!(&command.command, HostCommand::Shutdown))
        );
        assert_eq!(
            retained
                .persistence()
                .expect("partial cadence persistence payload")
                .summary
                .tick,
            Tick(2)
        );
        assert!(Arc::ptr_eq(
            &retained,
            journal_state
                .borrow()
                .attempts
                .last()
                .expect("shutdown admission attempt")
        ));
    }

    /// bd-2mpi: a paused host between persistence ticks can be made quiescent on demand,
    /// without stopping it and without perturbing the science that follows.
    #[test]
    fn persistence_flush_seals_a_paused_mid_cadence_world_without_perturbing_science() {
        let journal_state = Rc::new(RefCell::new(FakeJournalState::default()));
        let mut core = HostCore::with_journal(
            HostSessionId::new(12),
            world(3),
            options(true),
            Box::new(FakeJournal {
                state: Rc::clone(&journal_state),
            }),
        )
        .expect("host with cadence journal");
        let mut port = core.local_port();
        submit(&mut port, 1, HostCommand::Step);
        submit(&mut port, 2, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(0))
            .expect("two deferred persistence steps");
        assert!(
            core.world.capture_checkpoint_quiescent().is_err(),
            "tick 2 of a 3-tick cadence must hold deferred output, or this test proves nothing"
        );

        submit(&mut port, 3, HostCommand::FlushPersistence);
        let receipt = core
            .drive(ManualInstant::from_nanos(1))
            .expect("flush boundary");
        assert!(matches!(receipt.blocker, Some(HostBlocker::PlaybackPaused)));
        let flush = journal_state
            .borrow()
            .attempts
            .last()
            .cloned()
            .expect("flush journal attempt");
        assert!(
            flush
                .command()
                .is_some_and(|command| matches!(&command.command, HostCommand::FlushPersistence))
        );
        assert!(flush.scientific().is_none());
        assert_eq!(
            flush
                .persistence()
                .expect("partial cadence persistence payload")
                .summary
                .tick,
            Tick(2)
        );
        assert_eq!(applied(&status(&mut port, 3)).tick, Tick(2));
        assert_eq!(core.lifecycle, HostLifecycle::Running);
        core.world
            .capture_checkpoint_quiescent()
            .expect("a flushed world is quiescent");

        // Flushing a sealed boundary again journals the lifecycle only.
        submit(&mut port, 4, HostCommand::FlushPersistence);
        core.drive(ManualInstant::from_nanos(2))
            .expect("idempotent flush boundary");
        let repeat = journal_state
            .borrow()
            .attempts
            .last()
            .cloned()
            .expect("repeat flush journal attempt");
        assert!(repeat.persistence().is_none());

        // The science after a flush is the science without one.
        submit(&mut port, 5, HostCommand::Step);
        core.drive(ManualInstant::from_nanos(3))
            .expect("step after flush");
        let mut twin = HostCore::with_journal(
            HostSessionId::new(13),
            world(3),
            options(true),
            Box::new(FakeJournal {
                state: Rc::new(RefCell::new(FakeJournalState::default())),
            }),
        )
        .expect("unflushed twin");
        let mut twin_port = twin.local_port();
        for id in 1..=3 {
            submit(&mut twin_port, id, HostCommand::Step);
        }
        twin.drive(ManualInstant::from_nanos(0))
            .expect("three unflushed steps");
        assert_eq!(core.world_tick(), Tick(3));
        assert_eq!(twin.world_tick(), Tick(3));
        assert_eq!(
            core.scientific_digest_v1().expect("flushed digest"),
            twin.scientific_digest_v1().expect("unflushed digest")
        );
    }

    #[test]
    fn backwards_time_is_rejected_before_any_state_change() {
        let (mut core, _port) = host(true);
        core.drive(ManualInstant::from_nanos(5))
            .expect("initial boundary");
        let before = core.latest_snapshot();
        assert!(matches!(
            core.drive(ManualInstant::from_nanos(4)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(core.latest_snapshot(), before);
    }

    #[test]
    fn exhausted_journal_sequence_fails_before_config_or_science_mutation() {
        let (mut config_core, mut config_port) = host(true);
        let config_before = config_core.world.config().clone();
        let snapshot_before = config_core.latest_snapshot();
        let digest_before = config_core
            .scientific_digest_v1()
            .expect("pre-exhaustion config digest");
        let mut changed_config = config_before.clone();
        changed_config.food_growth_rate = 0.03125;
        config_core.next_journal_sequence = u64::MAX;
        submit(
            &mut config_port,
            1,
            HostCommand::UpdateConfig(Box::new(changed_config)),
        );
        assert!(matches!(
            config_core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(config_core.world.config(), &config_before);
        assert_eq!(config_core.world_tick(), Tick(0));
        assert_eq!(config_core.latest_snapshot(), snapshot_before);
        assert_eq!(
            config_core
                .scientific_digest_v1()
                .expect("post-exhaustion config digest"),
            digest_before
        );
        assert_eq!(config_core.events.published_total(), 0);

        let (mut step_core, mut step_port) = host(true);
        let step_snapshot_before = step_core.latest_snapshot();
        let step_digest_before = step_core
            .scientific_digest_v1()
            .expect("pre-exhaustion step digest");
        step_core.next_journal_sequence = u64::MAX;
        submit(&mut step_port, 1, HostCommand::Step);
        assert!(matches!(
            step_core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(step_core.world_tick(), Tick(0));
        assert_eq!(step_core.latest_snapshot(), step_snapshot_before);
        assert_eq!(
            step_core
                .scientific_digest_v1()
                .expect("post-exhaustion step digest"),
            step_digest_before
        );
        assert_eq!(step_core.events.published_total(), 0);
    }

    #[test]
    fn journal_sequence_failure_retries_config_before_later_shutdown() {
        let (mut core, mut port) = host(true);
        let mut changed_config = core.world.config().clone();
        changed_config.food_growth_rate = 0.03125;
        let expected_config = changed_config.clone();
        core.next_journal_sequence = u64::MAX;
        submit(
            &mut port,
            1,
            HostCommand::UpdateConfig(Box::new(changed_config)),
        );

        assert!(matches!(
            core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Admitted
        ));
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(CommandId::new(1))
        );
        let stranded_interest = core.drive_interest();

        core.next_journal_sequence = 1;
        let shutdown = core.request_shutdown().expect("later shutdown admission");
        assert_eq!(
            shutdown.admission_sequence(),
            Some(AdmissionSequence::new(2))
        );
        let retried = core
            .drive(ManualInstant::from_nanos(1))
            .expect("retained config then shutdown");

        assert_eq!(stranded_interest, HostDriveInterest::ReadyNow);
        assert_eq!(retried.commands_completed, 2);
        assert_eq!(core.world.config(), &expected_config);
        assert_eq!(
            applied(&status(&mut port, 1)).revisions.control,
            ControlRevision::new(1)
        );
        let shutdown_status = port
            .command_status(shutdown.command_id())
            .expect("shutdown status query")
            .expect("shutdown status retained");
        assert_eq!(
            applied(&shutdown_status).revisions.control,
            ControlRevision::new(2)
        );
        assert!(core.panicked_command().is_none());
    }

    #[test]
    fn journal_sequence_failure_retries_step_once_before_later_shutdown() {
        let (mut core, mut port) = host(true);
        core.next_journal_sequence = u64::MAX;
        submit(&mut port, 1, HostCommand::Step);

        assert!(matches!(
            core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Admitted
        ));
        assert_eq!(port.queue_depth(), 0);
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(CommandId::new(1))
        );
        let stranded_interest = core.drive_interest();

        core.next_journal_sequence = 1;
        let shutdown = core.request_shutdown().expect("later shutdown admission");
        assert_eq!(
            shutdown.admission_sequence(),
            Some(AdmissionSequence::new(2))
        );
        let retried = core
            .drive(ManualInstant::from_nanos(1))
            .expect("retained step then shutdown");

        assert_eq!(stranded_interest, HostDriveInterest::ReadyNow);
        assert_eq!(retried.commands_completed, 2);
        assert_eq!(retried.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));
        let step_applied = applied(&status(&mut port, 1));
        assert_eq!(step_applied.tick, Tick(1));
        assert_eq!(step_applied.revisions.control, ControlRevision::new(1));
        assert_eq!(
            step_applied.revisions.scientific,
            ScientificRevision::new(1)
        );
        let shutdown_status = port
            .command_status(shutdown.command_id())
            .expect("shutdown status query")
            .expect("shutdown status retained");
        let shutdown_applied = applied(&shutdown_status);
        assert_eq!(shutdown_applied.tick, Tick(1));
        assert_eq!(shutdown_applied.revisions.control, ControlRevision::new(2));
        assert_eq!(
            shutdown_applied.revisions.scientific,
            ScientificRevision::new(1)
        );
        assert!(core.panicked_command().is_none());

        let drained = core
            .drive(ManualInstant::from_nanos(2))
            .expect("drain shutdown commitment");
        assert_eq!(drained.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(1));
    }

    #[test]
    fn terminal_active_error_faults_closed_without_overtaking() {
        let (mut core, mut port) = host(true);
        submit(&mut port, 1, HostCommand::Pause);
        let next_event = core.shared.borrow().next_event;
        core.shared.borrow_mut().next_event = ProtocolEventSequence::new(u64::MAX);

        assert!(matches!(
            core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        let pause_status = status(&mut port, 1);
        let pause_applied = applied(&pause_status);
        assert_eq!(pause_applied.revisions.control, ControlRevision::new(1));
        assert_eq!(pause_status.journal(), &JournalState::Pending);
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(CommandId::new(1))
        );

        core.shared.borrow_mut().next_event = next_event;
        let shutdown = core.request_shutdown().expect("later shutdown admission");
        assert_eq!(
            shutdown.admission_sequence(),
            Some(AdmissionSequence::new(2))
        );
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Protocol { code, .. })
                if code == "command_boundary_indeterminate"
        ));
        assert_eq!(core.drive_interest(), HostDriveInterest::Faulted);

        let stalled = core
            .drive(ManualInstant::from_nanos(1))
            .expect("faulted host must remain inspectable");
        assert_eq!(stalled.commands_completed, 0);
        assert_eq!(stalled.scientific_steps, 0);
        assert_eq!(port.queue_depth(), 1);
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .expect("shutdown status query")
                .expect("shutdown status retained")
                .application(),
            ApplicationState::Admitted
        ));
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(CommandId::new(1))
        );
        assert_eq!(
            core.latest_snapshot().revisions.control,
            ControlRevision::new(1)
        );
        assert_eq!(core.world_tick(), Tick(0));
    }

    #[test]
    fn terminal_active_error_preserves_an_earlier_scientific_fault() {
        let (mut core, mut port) = host(true);
        core.latched_fault = Some(HostFault::Scientific {
            tick: Tick(0),
            code: "original_science".to_owned(),
            message: "earlier scientific failure".to_owned(),
        });
        core.synchronize_health()
            .expect("publish original scientific fault");
        submit(&mut port, 1, HostCommand::Pause);
        let next_event = core.shared.borrow().next_event;
        core.shared.borrow_mut().next_event = ProtocolEventSequence::new(u64::MAX);

        assert!(matches!(
            core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Scientific { code, .. })
                if code == "original_science"
        ));
        assert!(matches!(
            status(&mut port, 1).application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(CommandId::new(1))
        );

        core.shared.borrow_mut().next_event = next_event;
        let shutdown = core.request_shutdown().expect("later shutdown admission");
        let stalled = core
            .drive(ManualInstant::from_nanos(1))
            .expect("faulted host must remain inspectable");

        assert_eq!(stalled.commands_completed, 0);
        assert_eq!(port.queue_depth(), 1);
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .expect("shutdown status query")
                .expect("shutdown status retained")
                .application(),
            ApplicationState::Admitted
        ));
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Scientific { code, .. })
                if code == "original_science"
        ));
    }

    #[test]
    fn shutdown_lifecycle_event_failure_does_not_retry_partial_shutdown() {
        let (mut core, mut port) = host(true);
        let shutdown = core.request_shutdown().expect("shutdown admission");
        let next_event = core.shared.borrow().next_event;
        core.shared.borrow_mut().next_event = ProtocolEventSequence::new(u64::MAX);

        assert!(matches!(
            core.drive(ManualInstant::from_nanos(0)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(core.lifecycle, HostLifecycle::Stopping);
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .expect("shutdown status query")
                .expect("shutdown status retained")
                .application(),
            ApplicationState::Admitted
        ));
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(shutdown.command_id())
        );
        assert!(matches!(
            core.health(),
            HostHealth::Faulted(HostFault::Protocol { code, .. })
                if code == "command_boundary_indeterminate"
        ));

        core.shared.borrow_mut().next_event = next_event;
        let stalled = core
            .drive(ManualInstant::from_nanos(1))
            .expect("faulted partial shutdown must remain inspectable");

        assert_eq!(stalled.commands_completed, 0);
        assert_eq!(stalled.scientific_steps, 0);
        assert_eq!(core.revisions.control, ControlRevision::new(0));
        assert!(matches!(
            port.command_status(shutdown.command_id())
                .expect("shutdown status query")
                .expect("shutdown status retained")
                .application(),
            ApplicationState::Admitted
        ));
        assert_eq!(
            core.panicked_command().map(|command| command.command_id),
            Some(shutdown.command_id())
        );
    }

    #[test]
    fn lifecycle_shutdown_uses_one_reserved_ordered_slot_and_is_idempotent() {
        let mut constrained = options(true);
        constrained.command_capacity = 1;
        let mut core =
            HostCore::new(HostSessionId::new(21), world(0), constrained).expect("constrained host");
        let mut port = core.local_port();
        let first = submit(&mut port, 1, HostCommand::Pause);
        assert_eq!(first.admission_sequence(), Some(AdmissionSequence::new(1)));

        let shutdown = core.request_shutdown().expect("reserved shutdown slot");
        assert_eq!(
            shutdown.admission_sequence(),
            Some(AdmissionSequence::new(2))
        );
        let repeated = core.request_shutdown().expect("idempotent shutdown");
        assert_eq!(repeated, shutdown);
        assert_eq!(core.shutdown_command_id(), Some(shutdown.command_id()));
        assert!(matches!(
            submit(&mut port, 2, HostCommand::Resume).application(),
            ApplicationState::Rejected(RejectionReason::HostStopping)
        ));

        let applied = core
            .drive(ManualInstant::from_nanos(0))
            .expect("ordered pause then shutdown");
        assert_eq!(applied.commands_completed, 2);
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopping);
        core.drive(ManualInstant::from_nanos(0))
            .expect("volatile shutdown barrier");
        assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
    }

    #[test]
    fn lifecycle_shutdown_skips_an_archived_client_command_id() {
        let session_id = HostSessionId::new(24);
        let archived_id =
            CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, session_id.get());
        let mut core =
            HostCore::new(session_id, world(0), options(true)).expect("collision test host");
        let mut port = core.local_port();
        port.submit(CommandEnvelope::new(archived_id, HostCommand::Step))
            .expect("colliding client command admission");
        core.drive(ManualInstant::from_nanos(0))
            .expect("colliding client command application");
        core.drive(ManualInstant::from_nanos(1))
            .expect("colliding client command archival");
        {
            let shared = core.shared.borrow();
            assert!(
                !shared.commands.contains_key(&archived_id),
                "the collision must leave the live command map"
            );
            assert!(
                shared.archived_idempotency.contains_key(&archived_id),
                "the collision must be retained by the archived idempotency authority"
            );
        }

        let shutdown = core
            .request_shutdown()
            .expect("shutdown allocator must skip the archived identity");
        assert_eq!(
            shutdown.command_id(),
            CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, session_id.get() + 1)
        );
    }

    #[test]
    fn lifecycle_shutdown_admits_a_free_maximum_sequence() {
        let session_id = HostSessionId::new(u64::MAX);
        let mut core =
            HostCore::new(session_id, world(0), options(true)).expect("maximum-session host");

        let shutdown = core
            .request_shutdown()
            .expect("the free maximum lifecycle identity remains admissible");
        assert_eq!(
            shutdown.command_id(),
            CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, u64::MAX)
        );
        assert_eq!(
            core.request_shutdown()
                .expect("maximum lifecycle shutdown remains idempotent"),
            shutdown
        );
    }

    #[test]
    fn lifecycle_flush_preserves_final_shutdown_identity_before_and_after_restore() {
        for sequence in [u64::MAX - 1, u64::MAX] {
            for restore in [false, true] {
                let session_id = HostSessionId::new(sequence);
                let mut core = HostCore::new(session_id, world(0), options(true))
                    .expect("real owner near lifecycle exhaustion");
                assert_eq!(
                    core.journal.continuation_cut(),
                    Some(HostJournalCutV1 {
                        session_id,
                        last_journal_sequence: 0,
                        last_scientific_event_sequence: 0,
                        commitment_requirement: ShutdownCommitRequirement::CommittedVolatile,
                    })
                );
                settle_continuation_command(
                    &mut core,
                    CommandEnvelope::new(CommandId::new(1), HostCommand::Pause),
                    1,
                );
                let mut port = core.local_port();
                if sequence < u64::MAX {
                    let flush = core
                        .request_persistence_flush()
                        .expect("penultimate lifecycle identity admits a flush");
                    assert_eq!(
                        flush.command_id(),
                        CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, sequence)
                    );
                    assert!(matches!(flush.application(), ApplicationState::Admitted));
                    assert_eq!(port.queue_depth(), 1);
                    core.drive(ManualInstant::from_nanos(100)).unwrap();
                    core.drive(ManualInstant::from_nanos(101)).unwrap();
                    let settled = port.command_status(flush.command_id()).unwrap().unwrap();
                    assert!(matches!(
                        settled.application(),
                        ApplicationState::Applied(_)
                    ));
                    assert_eq!(settled.journal(), &JournalState::CommittedVolatile);
                }
                if restore {
                    let checkpoint = core.capture_host_checkpoint_v1().unwrap();
                    assert_eq!(checkpoint.state.next_lifecycle_command_sequence, u64::MAX);
                    let wire = checkpoint.encode().unwrap();
                    let decoded = HostCheckpointV1::decode(&wire).unwrap();
                    assert_eq!(decoded.encode().unwrap(), wire);
                    let world = decoded
                        .restore_world(scriptbots_core::BrainRegistry::new())
                        .unwrap();
                    let persistence = world.bind_persistence(Box::new(NullPersistence)).unwrap();
                    assert_eq!(core.journal.continuation_cut(), Some(decoded.journal_cut()));
                    core = HostCore::restore_host_checkpoint_v1(
                        &decoded,
                        world,
                        persistence,
                        core.journal,
                        None,
                        ManualInstant::from_nanos(101),
                    )
                    .expect("actual retained journal and restored advanced lifecycle cursor");
                    port = core.local_port();
                }
                assert_eq!(core.next_lifecycle_command_sequence, u64::MAX);
                let final_id =
                    CommandId::from_client_sequence(LIFECYCLE_COMMAND_NAMESPACE, u64::MAX);
                assert!(port.command_status(final_id).unwrap().is_none());
                let snapshot = core.latest_snapshot();
                let before = core.capture_host_checkpoint_v1().unwrap().encode().unwrap();
                assert_eq!(
                    core.request_persistence_flush(),
                    Err(protocol_violation("lifecycle command sequence exhausted"))
                );
                assert_eq!(port.queue_depth(), 0);
                assert!(port.command_status(final_id).unwrap().is_none());
                assert_eq!(core.shared.borrow().pending_audit_count, 0);
                assert!(Arc::ptr_eq(&snapshot, &core.latest_snapshot()));
                assert_eq!(
                    core.capture_host_checkpoint_v1().unwrap().encode().unwrap(),
                    before
                );

                let shutdown = core
                    .request_shutdown()
                    .expect("the failed flush preserves the final shutdown identity");
                assert_eq!(shutdown.command_id(), final_id);
                assert!(matches!(shutdown.application(), ApplicationState::Admitted));
                assert_eq!(core.request_shutdown().unwrap(), shutdown);
                core.drive(ManualInstant::from_nanos(102)).unwrap();
                core.drive(ManualInstant::from_nanos(103)).unwrap();
                assert_eq!(core.latest_snapshot().lifecycle, HostLifecycle::Stopped);
                let settled = port.command_status(final_id).unwrap().unwrap();
                assert!(matches!(
                    settled.application(),
                    ApplicationState::Applied(_)
                ));
                assert_eq!(settled.journal(), &JournalState::CommittedVolatile);
                assert_eq!(core.world_tick(), Tick::zero());
            }
        }
    }

    #[test]
    fn bounded_catch_up_reports_skips_and_preserves_fractional_credit() {
        let (mut core, _port) = host(false);
        core.drive(ManualInstant::from_nanos(0))
            .expect("initial boundary");

        let late = core
            .drive(ManualInstant::from_nanos(105))
            .expect("bounded late boundary");
        assert_eq!(late.automatic_steps_due, 10);
        assert_eq!(late.automatic_steps_skipped, 6);
        assert_eq!(late.scientific_steps, 4);
        assert_eq!(core.world_tick(), Tick(4));

        let fractional = core
            .drive(ManualInstant::from_nanos(110))
            .expect("fractional credit boundary");
        assert_eq!(fractional.automatic_steps_due, 1);
        assert_eq!(fractional.automatic_steps_skipped, 0);
        assert_eq!(fractional.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(5));
    }

    #[test]
    fn interactive_drive_limits_only_automatic_steps_and_keeps_fractional_credit() {
        let (mut core, mut port) = host(false);
        core.drive(ManualInstant::from_nanos(0)).unwrap();

        let late = core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(105), 1)
            .unwrap();
        assert_eq!(late.automatic_steps_due, 10);
        assert_eq!(late.automatic_steps_skipped, 9);
        assert_eq!(late.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(1));

        let zero = core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(112), 0)
            .unwrap();
        assert_eq!(zero.automatic_steps_due, 1);
        assert_eq!(zero.automatic_steps_skipped, 1);
        assert_eq!(zero.scientific_steps, 0);
        assert_eq!(core.world_tick(), Tick(1));

        let fractional = core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(120), 1)
            .unwrap();
        assert_eq!(fractional.automatic_steps_due, 1);
        assert_eq!(fractional.automatic_steps_skipped, 0);
        assert_eq!(fractional.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(2));

        let maximum = core.max_automatic_steps_per_drive();
        let clamped = core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(195), usize::MAX)
            .unwrap();
        assert_eq!(clamped.scientific_steps, maximum);
        let generic = core.drive(ManualInstant::from_nanos(250)).unwrap();
        assert_eq!(generic.scientific_steps, maximum);
        let before_step = core.world_tick();

        submit(&mut port, 1, HostCommand::Step);
        let explicit = core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(320), 0)
            .unwrap();
        assert_eq!(explicit.commands_completed, 1);
        assert_eq!(explicit.automatic_steps_due, 0);
        assert_eq!(explicit.scientific_steps, 1);
        assert_eq!(core.world_tick(), Tick(before_step.0 + 1));
        assert_eq!(applied(&status(&mut port, 1)).tick, core.world_tick());
    }

    #[test]
    fn drive_interest_disarms_paused_science_and_exposes_immediate_work() {
        let (mut core, mut port) = host(true);
        assert_eq!(core.drive_interest(), HostDriveInterest::WakeOnly);
        submit(&mut port, 1, HostCommand::Step);
        assert_eq!(core.drive_interest(), HostDriveInterest::ReadyNow);
        core.drive(ManualInstant::from_nanos(0))
            .expect("explicit step");
        assert_eq!(core.drive_interest(), HostDriveInterest::Draining);
        core.drive(ManualInstant::from_nanos(0))
            .expect("volatile step receipt");
        assert_eq!(core.drive_interest(), HostDriveInterest::WakeOnly);
        assert!(core.scientific_digest_v1().is_ok());
    }

    fn map_culling_owner(interval: u32) -> (HostCore, MapArtifact) {
        let mut config = continuation_world().config().clone();
        config.persistence_interval = interval;
        let mut world = WorldState::new(config).expect("initial recording cadence");
        for _ in 0..3 {
            world
                .try_spawn_agent(AgentData::default())
                .expect("real founder");
        }
        world.set_resource_ledger_enabled(true);
        let (_, map, _) = snapshot_map_artifacts(&world);
        let mut tiles = map.terrain().tiles().to_vec();
        for tile in &mut tiles {
            tile.kind = scriptbots_core::TerrainKind::DeepWater;
        }
        let artifact = MapArtifact::new(
            TerrainLayer::from_tiles(
                map.terrain().width(),
                map.terrain().height(),
                map.terrain().cell_size(),
                tiles,
            )
            .expect("all-water terrain"),
            None,
            None,
            None,
            None,
            map.metadata().clone(),
        )
        .expect("culling artifact");
        let core = HostCore::new(HostSessionId::new(91), world, options(true)).expect("owner");
        (core, artifact)
    }

    #[test]
    fn host_command_map_culling_records_exact_lifecycle_and_retry_identity() {
        let (mut core, artifact) = map_culling_owner(3);
        settle_continuation_command(
            &mut core,
            CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
            0,
        );
        let before = core.latest_snapshot();
        assert_eq!(before.world.agents.len(), 3);
        let command = CommandEnvelope::new(
            CommandId::new(2),
            HostCommand::ApplyMap {
                artifact: Box::new(artifact.clone()),
                existing_agent_policy: scriptbots_core::ExistingAgentPolicy::CullIncompatible,
            },
        );
        settle_continuation_command(&mut core, command.clone(), 0);
        let mut port = core.local_port();
        let applied = port.command_status(CommandId::new(2)).unwrap().unwrap();
        assert!(matches!(
            applied.application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(port.submit(command).expect("identical retry"), applied);
        assert!(matches!(
            port.submit(CommandEnvelope::new(
                CommandId::new(2),
                HostCommand::ApplyMap {
                    artifact: Box::new(artifact),
                    existing_agent_policy: scriptbots_core::ExistingAgentPolicy::Retain,
                },
            )),
            Err(HostAccessError::CommandIdCollision { .. })
        ));
        let after = core.latest_snapshot();
        assert_eq!(after.world.tick, before.world.tick);
        assert_eq!(after.world.agents.len(), 0);
        assert_eq!(
            after.revisions.scientific.get(),
            before.revisions.scientific.get() + 1
        );
        assert_eq!(core.world().runtime().len(), 0);
        let batch = core
            .persistence
            .stage_final_batch(&mut core.world)
            .expect("actual final cadence tail")
            .expect("retired lifecycle");
        assert_eq!(batch.births.len(), before.world.agents.len());
        assert_eq!(batch.deaths.len(), before.world.agents.len());
        let mut ancestry = scriptbots_core::ancestry::AncestryGraph::new();
        for birth in &batch.births {
            ancestry.apply_birth(birth).expect("actual origin");
        }
        for death in &batch.deaths {
            assert_eq!(death.cause, scriptbots_core::DeathCause::MapIncompatible);
            assert_eq!(death.tick, Tick(before.world.tick));
            ancestry.apply_death(death).expect("actual later death");
            assert_eq!(
                ancestry.node(death.agent_uid).unwrap().death_tick,
                Some(death.tick)
            );
        }
    }

    #[test]
    fn host_command_map_culling_refuses_invalid_recording_cuts_atomically() {
        for (interval, advance, cause) in [
            (3, false, "recorded tick after persistence binding"),
            (0, true, "uninterrupted lifecycle persistence"),
            (1, true, "already sealed at `map.cull`"),
        ] {
            let (mut core, artifact) = map_culling_owner(interval);
            if advance {
                settle_continuation_command(
                    &mut core,
                    CommandEnvelope::new(CommandId::new(1), HostCommand::Step),
                    0,
                );
            }
            let before = core.latest_snapshot();
            let digest = core.world().world_digest_v1().unwrap();
            settle_continuation_command(
                &mut core,
                CommandEnvelope::new(
                    CommandId::new(2),
                    HostCommand::ApplyMap {
                        artifact: Box::new(artifact),
                        existing_agent_policy:
                            scriptbots_core::ExistingAgentPolicy::CullIncompatible,
                    },
                ),
                0,
            );
            let receipt = core
                .local_port()
                .command_status(CommandId::new(2))
                .unwrap()
                .unwrap();
            assert!(
                matches!(receipt.application(), ApplicationState::Failed(failure)
                    if failure.code == "world_control_application" && failure.message.contains(cause)),
                "wrong boundary refusal: {receipt:?}"
            );
            let after = core.latest_snapshot();
            assert_eq!(core.world().world_digest_v1().unwrap(), digest);
            assert_eq!(after.world.agents, before.world.agents);
            assert_eq!(after.layers.terrain, before.layers.terrain);
            assert_eq!(after.world.tick, before.world.tick);
            assert_eq!(after.revisions, before.revisions);
            assert_eq!(after.last_applied_command, before.last_applied_command);
        }
    }

    #[test]
    fn host_command_apply_map_updates_science_layers_and_temperature() {
        let (mut core, mut port) = host(true);
        let initial_snapshot = core.latest_snapshot();
        assert_eq!(initial_snapshot.revisions.control, ControlRevision::new(0));
        assert_eq!(
            initial_snapshot.revisions.scientific,
            ScientificRevision::new(0)
        );
        assert!(core.world().temperature().is_none());

        let (_base_map, original_map, _) = snapshot_map_artifacts(core.world());
        let width = original_map.terrain().width();
        let height = original_map.terrain().height();
        let temp_field = ScalarField::new(width, height, vec![0.75; (width * height) as usize])
            .expect("valid temperature field");
        let changed_map = MapArtifact::new(
            original_map.terrain().clone(),
            original_map.fertility().cloned(),
            Some(temp_field),
            original_map.hydrology_tiles().cloned(),
            original_map.hydrology_field().cloned(),
            original_map.metadata().clone(),
        )
        .expect("valid artifact with temperature");

        let initial_terrain_rev = initial_snapshot.layers.revisions.terrain;

        let status = submit(
            &mut port,
            1,
            HostCommand::ApplyMap {
                artifact: Box::new(changed_map),
                existing_agent_policy: scriptbots_core::ExistingAgentPolicy::Retain,
            },
        );
        assert_eq!(status.application(), &ApplicationState::Admitted);

        core.drive(ManualInstant::from_nanos(0))
            .expect("apply map drive");

        let updated_status = port
            .command_status(CommandId::new(1))
            .expect("status query")
            .expect("status exists");
        assert!(matches!(
            updated_status.application(),
            ApplicationState::Applied(_)
        ));

        let latest = core.latest_snapshot();
        assert_eq!(latest.revisions.control, ControlRevision::new(1));
        assert_eq!(latest.revisions.scientific, ScientificRevision::new(1));
        assert!(latest.layers.revisions.terrain > initial_terrain_rev);

        assert!(core.world().temperature().is_some());
        let sampled = core
            .world()
            .sample_temperature_at(Position { x: 5.0, y: 5.0 });
        assert!((sampled - 0.75).abs() < 1e-5);
    }

    #[test]
    fn host_core_source_has_no_shared_mutable_world_escape_hatch() {
        let source = include_str!("host_core.rs");
        let shared_world_lock = ["Arc<", "Mutex<", "WorldState>>"].concat();
        let thread_spawn = ["thread::", "spawn"].concat();
        assert!(!source.contains(&shared_world_lock));
        assert!(!source.contains(&thread_spawn));
    }
}
