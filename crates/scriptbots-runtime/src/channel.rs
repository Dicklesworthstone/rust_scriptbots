//! Cross-thread channel-backed host port and sole-owner driver.
//!
//! [`HostCore`](crate::HostCore) is intentionally same-thread: its admission
//! state lives in `Rc<RefCell<SharedHostState>>`, so the authoritative
//! [`HostPort`](crate::HostPort) (`LocalHostPort`) cannot leave the owner
//! thread. Servers and other transports still need the full client contract —
//! synchronous admission, command-status lookup, snapshot subscriptions, and
//! scientific-event cursors — from their own threads.
//!
//! [`ChannelHostPort`] closes that gap without relaxing the ownership model:
//!
//! - The client port is `Send + Sync + Clone` and implements
//!   [`HostPort`](crate::HostPort). `submit` performs a bounded round-trip:
//!   the envelope enters a bounded ingress channel, the owner thread runs the
//!   exact same `SharedHostState::submit` admission path as
//!   [`LocalHostPort`](crate::LocalHostPort), and the authoritative
//!   [`CommandStatus`] (including stored pre-admission rejections) is returned
//!   to the caller. An admission that never reaches the owner is an error,
//!   never a fabricated status.
//! - Command statuses and ordered protocol events are mirrored into bounded,
//!   lock-guarded boards by the owner after every admission and drive
//!   boundary. A status-board miss makes one bounded owner round-trip so an
//!   evicted id can still consult durable command authority; event reads stay
//!   mirror-only.
//! - Snapshot and scientific-event reads delegate to the thread-safe
//!   [`SnapshotHub`] and [`EventHub`] handles already published by the host.
//! - [`ChannelHostDriver`] owns the [`FixedDeadlineHost`] on the owner thread:
//!   it processes at most the configured ingress budget before each drive,
//!   drives at fixed cadence deadlines with bounded catch-up, parks without a
//!   periodic timer while the world is quiescent, retries retained journal
//!   backpressure at bounded maintenance deadlines, converts a full client
//!   disconnect into one ordered shutdown, and returns an explicit receipt
//!   when the host lifecycle terminates.

use crate::{
    BrainProjection, BrainProjectionRequest, BrainProjectionSource, CommandEnvelope, CommandId,
    CommandStatus, EventCatchUp, EventCatchUpLocator, EventCursor, EventHub, EventPoll,
    FixedDeadlineHost, HostAccessError, HostCheckpointError, HostCheckpointV1, HostDriveInterest,
    HostEvent, HostPort, HostSessionId, LocalHostPort, ManualInstant, NativeDriveTrigger,
    NativeScheduleError, ProtocolEventSequence, RenderSnapshot, SnapshotHub, SnapshotRevision,
    WorldCheckpointCut, WorldDigestCut,
};
use scriptbots_core::{
    AgentDebugInfo, AgentDebugQuery, AgentUid, CharacterizationDigestV0, CombatEventFlags,
    INPUT_SIZE, IndicatorState, MutationRates, NUM_EYES, OUTPUT_SIZE, SelectionState,
    SensorAttribution, TraitModifiers, WorldDigestV1,
};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, RwLock, TryLockError};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Default bound for the pre-admission ingress channel.
pub const DEFAULT_CHANNEL_INGRESS_CAPACITY: usize = 64;
/// Default maximum ingress messages processed before one host drive boundary.
pub const DEFAULT_CHANNEL_INGRESS_DRAIN_BUDGET: usize = 64;
/// Default bound for mirrored command statuses and protocol events.
pub const DEFAULT_CHANNEL_BOARD_CAPACITY: usize = 4_096;
/// Default worst-case wait for ingress space or an admission reply.
pub const DEFAULT_CHANNEL_SUBMIT_DEADLINE: Duration = Duration::from_millis(10_000);
/// Default polling cadence while journal or shutdown work drains.
pub const DEFAULT_CHANNEL_MAINTENANCE_PERIOD: Duration = Duration::from_millis(20);
/// Maximum retained contributors in an on-demand focused-agent explanation.
pub const MAX_INSPECTOR_CONTRIBUTORS: usize = 64;
/// Maximum genome nodes returned in one owner inspection.
pub const INSPECTOR_GENOME_PAGE_SIZE: usize = 20;

/// Bounds and deadlines for one channel host driver and its ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelHostOptions {
    /// Bounded pre-admission ingress channel capacity and the maximum pending
    /// requests in each of the science and full-owner checkpoint capture lanes.
    pub ingress_capacity: usize,
    /// Maximum ingress messages processed before one host drive boundary.
    pub ingress_drain_budget: usize,
    /// Maximum mirrored command statuses retained for cross-thread lookup.
    pub status_board_capacity: usize,
    /// Maximum mirrored ordered protocol events retained for cross-thread catch-up.
    pub protocol_event_capacity: usize,
    /// Worst-case wait for ingress space or an authoritative admission reply.
    pub submit_deadline: Duration,
    /// Polling cadence while journal or shutdown work drains.
    pub maintenance_period: Duration,
    /// Maximum time without required commitment of the oldest lossless journal batch.
    ///
    /// `None` disables this native policy. New work starts its deadline at the next
    /// owner observation; maintenance bounds that initial observation delay. Driver
    /// time continues during checkpoint capture. The deadline cannot interrupt a
    /// synchronous call already running on the owner thread, or diagnose
    /// event-history gaps after journal commitment.
    pub journal_stall_timeout: Option<Duration>,
}

impl Default for ChannelHostOptions {
    fn default() -> Self {
        Self {
            ingress_capacity: DEFAULT_CHANNEL_INGRESS_CAPACITY,
            ingress_drain_budget: DEFAULT_CHANNEL_INGRESS_DRAIN_BUDGET,
            status_board_capacity: DEFAULT_CHANNEL_BOARD_CAPACITY,
            protocol_event_capacity: DEFAULT_CHANNEL_BOARD_CAPACITY,
            submit_deadline: DEFAULT_CHANNEL_SUBMIT_DEADLINE,
            maintenance_period: DEFAULT_CHANNEL_MAINTENANCE_PERIOD,
            journal_stall_timeout: None,
        }
    }
}

impl ChannelHostOptions {
    fn validate(self) -> Result<Self, ChannelHostOptionsError> {
        if self.ingress_capacity == 0 {
            return Err(ChannelHostOptionsError::EmptyIngress);
        }
        if self.ingress_drain_budget == 0 {
            return Err(ChannelHostOptionsError::EmptyIngressDrainBudget);
        }
        if self.status_board_capacity == 0 {
            return Err(ChannelHostOptionsError::EmptyStatusBoard);
        }
        if self.protocol_event_capacity == 0 {
            return Err(ChannelHostOptionsError::EmptyProtocolEventBoard);
        }
        if self.submit_deadline.is_zero() {
            return Err(ChannelHostOptionsError::MissingSubmitDeadline);
        }
        if self.maintenance_period.is_zero() {
            return Err(ChannelHostOptionsError::MissingMaintenancePeriod);
        }
        if let Some(timeout) = self.journal_stall_timeout
            && (timeout.is_zero() || timeout.as_nanos() > u128::from(u64::MAX))
        {
            return Err(ChannelHostOptionsError::InvalidJournalStallTimeout);
        }
        Ok(self)
    }
}

/// Invalid bound supplied to [`ChannelHostDriver::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ChannelHostOptionsError {
    /// Bounded ingress must retain at least one envelope.
    #[error("channel ingress_capacity must be nonzero")]
    EmptyIngress,
    /// Each boundary must process at least one ingress message.
    #[error("channel ingress_drain_budget must be nonzero")]
    EmptyIngressDrainBudget,
    /// The mirrored status board must retain at least one status.
    #[error("channel status_board_capacity must be nonzero")]
    EmptyStatusBoard,
    /// The mirrored protocol-event board must retain at least one event.
    #[error("channel protocol_event_capacity must be nonzero")]
    EmptyProtocolEventBoard,
    /// Admission round-trips must have a positive deadline.
    #[error("channel submit_deadline must be nonzero")]
    MissingSubmitDeadline,
    /// Drain polling must have a positive period.
    #[error("channel maintenance_period must be nonzero")]
    MissingMaintenancePeriod,
    /// The optional journal deadline must fit the monotonic nanosecond clock.
    #[error("channel journal_stall_timeout must be nonzero and fit u64 nanoseconds")]
    InvalidJournalStallTimeout,
}

/// One pre-admission message offered to the owner thread.
enum IngressMessage {
    GenomeInspection {
        uid: AgentUid,
        locus_offset: usize,
        delta_offset: usize,
        expires_at: Instant,
        reply: Sender<Result<crate::inspector::GenomeInspection, HostAccessError>>,
    },
    BrainActivity {
        uid: AgentUid,
        expires_at: Instant,
        reply: Sender<Result<crate::inspector::BrainActivityInspection, HostAccessError>>,
    },
    BrainProjection {
        request: BrainProjectionRequest,
        expires_at: Instant,
        reply: Sender<Result<BrainProjection, HostAccessError>>,
    },
    AgentInspection {
        uid: AgentUid,
        max_contributors: Option<usize>,
        genome_offset: usize,
        include_genome: bool,
        expires_at: Instant,
        reply: Sender<Result<(u64, Option<AgentInspectorData>), HostAccessError>>,
    },
    DebugAgents {
        query: AgentDebugQuery,
        expires_at: Instant,
        reply: Sender<Result<Vec<AgentDebugInfo>, HostAccessError>>,
    },
    RequestReplayDigest {
        expires_at: Instant,
        reply: Sender<Result<(), HostAccessError>>,
    },
    ScientificDigest {
        expires_at: Instant,
        reply: Sender<Result<WorldDigestCut, HostAccessError>>,
    },
    WorldDigests {
        expires_at: Instant,
        reply: Sender<Result<(CharacterizationDigestV0, WorldDigestV1), HostAccessError>>,
    },
    CaptureCheckpoint {
        request: ScienceCaptureRequest,
    },
    CaptureHostCheckpoint {
        request: HostCaptureRequest,
    },
    /// A command envelope plus the one-shot admission reply lane.
    Command {
        /// Exact client envelope forwarded untouched to host admission.
        envelope: CommandEnvelope,
        /// Single-use reply lane carrying the authoritative admission status.
        reply: Sender<Result<CommandStatus, HostAccessError>>,
    },
    /// A cache-miss status query that must consult the owner-side durable authority.
    CommandStatus {
        /// Stable command identity requested by the client.
        command_id: CommandId,
        /// Single-use reply carrying authoritative found/absent/fail-closed knowledge.
        reply: Sender<Result<Option<CommandStatus>, HostAccessError>>,
    },
    /// Test-only no-op that occupies ingress without admitting a command.
    #[cfg(test)]
    Wake,
}

/// Bounded life-history values captured at the same owner boundary as the
/// focused agent's sensor and actuator arrays.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AgentLifeData {
    /// Current progress toward reproduction.
    pub reproduction_counter: f32,
    /// The two inherited clock divisors used by the sensor equations.
    pub clock_scales: [f32; 2],
    /// Whether the individual has two parents.
    pub hybrid: bool,
    /// Up to two stable parent identities.
    pub lineage: [Option<AgentUid>; 2],
    /// Lifetime accumulated food intake.
    pub food_balance_total: f32,
    /// Total number of retained gene-change entries on the owner.
    pub mutation_log_total: usize,
    /// Most recent entries, in chronological order, bounded for the UI.
    pub mutation_log: Vec<String>,
}

impl From<&scriptbots_core::AgentRuntime> for AgentLifeData {
    fn from(runtime: &scriptbots_core::AgentRuntime) -> Self {
        const MAX_ENTRIES: usize = 32;
        const MAX_ENTRY_CHARS: usize = 160;
        let start = runtime.mutation_log.len().saturating_sub(MAX_ENTRIES);
        let mutation_log = runtime.mutation_log[start..]
            .iter()
            .map(|entry| {
                let mut chars = entry.chars();
                let mut bounded: String = chars.by_ref().take(MAX_ENTRY_CHARS).collect();
                if chars.next().is_some() {
                    bounded.push('…');
                }
                bounded
            })
            .collect();
        Self {
            reproduction_counter: runtime.reproduction_counter,
            clock_scales: runtime.clocks,
            hybrid: runtime.hybrid,
            lineage: runtime.lineage,
            food_balance_total: runtime.food_balance_total,
            mutation_log_total: runtime.mutation_log.len(),
            mutation_log,
        }
    }
}

/// Live physiology and event markers captured at the same owner boundary as the
/// selected creature's sensors and outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgentPhysiologyData {
    /// Current energy reserve.
    pub energy: f32,
    /// Net food intake for the current tick.
    pub food_delta: f32,
    /// Diet tendency, from carnivore (0) to herbivore (1).
    pub herbivore_tendency: f32,
    /// Preferred normalized temperature.
    pub temperature_preference: f32,
    /// Current emitted sound level.
    pub sound_output: f32,
    /// Emitted-sound scale.
    pub sound_multiplier: f32,
    /// Current intent to share food.
    pub give_intent: f32,
    /// Whether the creature received spike damage this tick.
    pub spiked: bool,
    /// Per-tick combat markers.
    pub combat: CombatEventFlags,
    /// Current indicator pulse and color.
    pub indicator: IndicatorState,
    /// Selection state at the inspected owner boundary.
    pub selection: SelectionState,
}

impl From<&scriptbots_core::AgentRuntime> for AgentPhysiologyData {
    fn from(runtime: &scriptbots_core::AgentRuntime) -> Self {
        Self {
            energy: runtime.energy,
            food_delta: runtime.food_delta,
            herbivore_tendency: runtime.herbivore_tendency,
            temperature_preference: runtime.temperature_preference,
            sound_output: runtime.sound_output,
            sound_multiplier: runtime.sound_multiplier,
            give_intent: runtime.give_intent,
            spiked: runtime.spiked,
            combat: runtime.combat,
            indicator: runtime.indicator,
            selection: runtime.selection,
        }
    }
}

/// On-demand focused-agent detail captured entirely on the scientific owner thread.
/// Arrays have the core sensor/actuator widths; no evaluator or world handle crosses threads.
#[derive(Debug, Clone)]
pub struct AgentInspectorData {
    /// Source revisions for rejecting a detail paired with an older rendered frame.
    pub source: BrainProjectionSource,
    /// Immutable publication observed by the owner when it captured this detail.
    /// Retaining it lets a client validate the response even if the hub advances.
    pub publication: Arc<RenderSnapshot>,
    /// Evolution epoch captured at the inspected owner boundary.
    pub epoch: u64,
    /// Stable subject identity, independent of slot reuse.
    pub uid: AgentUid,
    /// Health at the same owner boundary as the physiology and signals.
    pub health: f32,
    /// Completed scientific ticks lived by the subject.
    pub age: u32,
    /// Heritable lineage generation.
    pub generation: u32,
    /// Life-history values read at the same scientific boundary.
    pub life: AgentLifeData,
    /// Physiology and event markers read at the same scientific boundary.
    pub physiology: AgentPhysiologyData,
    /// Most recently recorded sensor inputs, in the core's declared input order.
    pub sensors: [f32; INPUT_SIZE],
    /// Most recently recorded brain outputs, in actuator order.
    pub outputs: [f32; OUTPUT_SIZE],
    /// Whether the subject currently has a registered brain binding.
    pub brain_bound: bool,
    /// Descriptor of the bound family, or the unbound subject's descriptor.
    pub brain_descriptor: String,
    /// Per-subject mutation parameters captured at this boundary.
    pub mutation_rates: MutationRates,
    /// Per-subject phenotype modifiers captured at this boundary.
    pub trait_modifiers: TraitModifiers,
    /// Relative viewing direction of each eye.
    pub eye_direction: [f32; NUM_EYES],
    /// Field of view of each eye.
    pub eye_fov: [f32; NUM_EYES],
    /// Genome detail when the bound family supports the browser projection.
    pub genome_browser: Option<scriptbots_core::genome_browser::GenomeBrowserViewModel>,
    /// Explanation captured at the same source boundary as the inspector arrays,
    /// when requested.
    pub sensor_attribution: Option<SensorAttribution>,
}

/// Bounded mirror of host command statuses for cross-thread lookup.
///
/// Insertion order is retained so eviction can prefer terminal statuses:
/// a finished command (application resolved and journal axis settled) is
/// evicted before any still-admitted command, and only when every retained
/// status is unfinished does the oldest unfinished status yield.
#[derive(Debug)]
struct StatusBoard {
    order: VecDeque<CommandId>,
    statuses: HashMap<CommandId, CommandStatus>,
    unsettled: BTreeSet<CommandId>,
    commitment: crate::ShutdownCommitRequirement,
}

impl StatusBoard {
    fn new(commitment: crate::ShutdownCommitRequirement) -> Self {
        Self {
            order: VecDeque::new(),
            statuses: HashMap::new(),
            unsettled: BTreeSet::new(),
            commitment,
        }
    }

    fn insert(&mut self, status: CommandStatus, capacity: usize) {
        let command_id = status.command_id();
        if status_is_finished(&status, self.commitment) {
            self.unsettled.remove(&command_id);
        } else {
            self.unsettled.insert(command_id);
        }
        if self.statuses.insert(command_id, status).is_none() {
            self.order.push_back(command_id);
        }
        while self.statuses.len() > capacity {
            let evict = self
                .order
                .iter()
                .position(|id| !self.unsettled.contains(id))
                .unwrap_or(0);
            let Some(removed) = self.order.remove(evict) else {
                break;
            };
            self.statuses.remove(&removed);
            self.unsettled.remove(&removed);
        }
    }

    fn get(&self, command_id: CommandId) -> Option<CommandStatus> {
        self.statuses.get(&command_id).cloned()
    }
}

/// Whether both axes of a command status reached a terminal state.
const fn status_is_finished(
    status: &CommandStatus,
    commitment: crate::ShutdownCommitRequirement,
) -> bool {
    let journal_finished = match status.journal() {
        crate::JournalState::Pending => false,
        crate::JournalState::CommittedVolatile => {
            matches!(
                commitment,
                crate::ShutdownCommitRequirement::CommittedVolatile
            )
        }
        crate::JournalState::NotRequired
        | crate::JournalState::Durable
        | crate::JournalState::Failed(_) => true,
    };
    journal_finished && !matches!(status.application(), crate::ApplicationState::Admitted)
}

/// Bounded mirror of the ordered protocol-event ring.
#[derive(Debug, Default)]
struct ProtocolEventBoard {
    events: VecDeque<HostEvent>,
}

impl ProtocolEventBoard {
    fn push(&mut self, event: HostEvent, capacity: usize) {
        self.events.push_back(event);
        while self.events.len() > capacity {
            self.events.pop_front();
        }
    }

    fn after(&self, cursor: ProtocolEventSequence, limit: usize) -> Vec<HostEvent> {
        self.events
            .iter()
            .filter(|event| event.sequence > cursor)
            .take(limit)
            .cloned()
            .collect()
    }
}

/// Cloneable, thread-safe client port for a sole-owner host driven elsewhere.
///
/// Successful submission means the owner thread admitted (or truthfully
/// rejected) the exact envelope through the same ordered path as
/// [`LocalHostPort`]; it is not merely a channel enqueue. Status, snapshot,
/// and event reads use bounded mirrors, except that a status-board miss makes
/// one bounded owner round-trip to durable command authority.
pub struct ChannelHostPort {
    sender: SyncSender<IngressMessage>,
    ingress_open: Arc<Mutex<bool>>,
    statuses: Arc<RwLock<StatusBoard>>,
    protocol_events: Arc<RwLock<ProtocolEventBoard>>,
    snapshots: SnapshotHub,
    events: EventHub,
    session_id: HostSessionId,
    submit_deadline: Duration,
    caller_deadline: Option<Instant>,
}

impl Clone for ChannelHostPort {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            ingress_open: Arc::clone(&self.ingress_open),
            statuses: Arc::clone(&self.statuses),
            protocol_events: Arc::clone(&self.protocol_events),
            snapshots: self.snapshots.clone(),
            events: self.events.clone(),
            session_id: self.session_id,
            submit_deadline: self.submit_deadline,
            caller_deadline: self.caller_deadline,
        }
    }
}

impl ChannelHostPort {
    /// Whether both receipt axes have settled under this owner's journal contract.
    ///
    /// This uses the same immutable commitment threshold as the channel's status
    /// retention. A volatile receipt remains unsettled when this owner requires
    /// durability. The supplied status must belong to this owner; no lookup or
    /// command submission is performed.
    pub fn command_status_is_settled(
        &self,
        status: &CommandStatus,
    ) -> Result<bool, HostAccessError> {
        let board = self
            .statuses
            .read()
            .map_err(|_| Self::protocol_violation("channel status board poisoned"))?;
        Ok(status_is_finished(status, board.commitment))
    }

    /// Observe only the locally published status, without owner ingress or waiting.
    ///
    /// `None` means no observation was available: the bounded mirror may not contain
    /// this identity, or its writer may be publishing. It does not mean the command
    /// was rejected, forgotten by durable authority, or finished applying. UI paint
    /// paths can retry on a later frame; authoritative callers use `command_status`.
    pub fn try_published_command_status(
        &self,
        command_id: CommandId,
    ) -> Result<Option<CommandStatus>, HostAccessError> {
        match self.statuses.try_read() {
            Ok(board) => Ok(board.get(command_id)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Poisoned(_)) => {
                Err(Self::protocol_violation("channel status board poisoned"))
            }
        }
    }

    /// Submit within both this port's per-call limit and a caller's total budget.
    /// An expired budget refuses before enqueueing; this never changes the port's
    /// configured limit or assigns a new command identity.
    pub fn submit_before(
        &self,
        envelope: CommandEnvelope,
        deadline: Instant,
    ) -> Result<CommandStatus, HostAccessError> {
        self.bounded_before(deadline)?.submit(envelope)
    }

    /// Read command authority without exceeding the caller's remaining budget.
    pub fn command_status_before(
        &self,
        command_id: CommandId,
        deadline: Instant,
    ) -> Result<Option<CommandStatus>, HostAccessError> {
        self.bounded_before(deadline)?.command_status(command_id)
    }

    fn bounded_before(&self, deadline: Instant) -> Result<Self, HostAccessError> {
        self.bounded_before_with_error(
            deadline,
            Self::protocol_violation("channel caller budget elapsed before ingress"),
        )
    }

    fn bounded_before_with_error(
        &self,
        deadline: Instant,
        expired: HostAccessError,
    ) -> Result<Self, HostAccessError> {
        let deadline = self
            .caller_deadline
            .map_or(deadline, |bound| bound.min(deadline));
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(expired);
        }
        let mut bounded = self.clone();
        bounded.submit_deadline = bounded.submit_deadline.min(remaining);
        bounded.caller_deadline = Some(deadline);
        Ok(bounded)
    }

    fn remaining_budget(&self, started: Instant) -> Duration {
        let remaining = self.submit_deadline.saturating_sub(started.elapsed());
        self.caller_deadline.map_or(remaining, |deadline| {
            remaining.min(deadline.saturating_duration_since(Instant::now()))
        })
    }

    /// Bound queued inspection work by both the port and caller budgets.
    fn inspection_deadline(&self) -> Result<Instant, HostAccessError> {
        let now = Instant::now();
        let per_call = now.checked_add(self.submit_deadline).ok_or_else(|| {
            Self::protocol_violation("inspection deadline exceeds monotonic clock range")
        })?;
        let deadline = self
            .caller_deadline
            .map_or(per_call, |outer| outer.min(per_call));
        if deadline <= now {
            return Err(HostAccessError::OwnerReadTimeout);
        }
        Ok(deadline)
    }

    /// Clone the lock-free publication reader without retaining command ingress.
    #[must_use]
    pub fn snapshot_hub(&self) -> SnapshotHub {
        self.snapshots.clone()
    }

    /// Clone the detached canonical event and genesis reader without command ingress.
    #[must_use]
    pub fn event_hub(&self) -> EventHub {
        self.events.clone()
    }

    fn read_owner<R>(
        &self,
        message: impl FnOnce(Sender<Result<R, HostAccessError>>) -> IngressMessage,
    ) -> Result<R, HostAccessError> {
        let started = Instant::now();
        let (reply, receiver) = std::sync::mpsc::channel();
        self.enqueue_with_error(message(reply), started, HostAccessError::OwnerReadTimeout)?;
        receiver
            .recv_timeout(self.remaining_budget(started))
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => HostAccessError::OwnerReadTimeout,
                RecvTimeoutError::Disconnected => HostAccessError::Disconnected,
            })?
    }

    /// Keep one original budget across admission, waiting and queued owner work.
    /// Expiry cannot interrupt an observation that the owner has already started.
    fn read_owner_with_expiry<R>(
        &self,
        message: impl FnOnce(Instant, Sender<Result<R, HostAccessError>>) -> IngressMessage,
    ) -> Result<R, HostAccessError> {
        let expires_at = self.inspection_deadline()?;
        let bounded =
            self.bounded_before_with_error(expires_at, HostAccessError::OwnerReadTimeout)?;
        bounded.read_owner(|reply| message(expires_at, reply))
    }

    /// Inspect selected brains with exact inspected and published source identities.
    pub fn project_brain(
        &self,
        request: &BrainProjectionRequest,
    ) -> Result<BrainProjection, HostAccessError> {
        if request.targets.len() > scriptbots_core::ACTIVATION_CAPTURE_BUDGET {
            return Err(Self::protocol_violation(
                "brain target limit exceeded before enqueue",
            ));
        }
        let expires_at = self.inspection_deadline()?;
        self.read_owner(|reply| IngressMessage::BrainProjection {
            request: request.clone(),
            expires_at,
            reply,
        })
    }

    /// Read one browser brain observation with an epoch-stamped missing/unavailable result.
    pub fn inspect_brain_activity_before(
        &self,
        uid: AgentUid,
        deadline: Instant,
    ) -> Result<crate::inspector::BrainActivityInspection, HostAccessError> {
        let bounded =
            self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?;
        let expires_at = bounded.inspection_deadline()?;
        bounded.read_owner(|reply| IngressMessage::BrainActivity {
            uid,
            expires_at,
            reply,
        })
    }

    /// Read one genome page without installing a probe or sharing a live evaluator.
    pub fn inspect_genome_page_before(
        &self,
        uid: AgentUid,
        locus_offset: usize,
        delta_offset: usize,
        deadline: Instant,
    ) -> Result<crate::inspector::GenomeInspection, HostAccessError> {
        crate::inspector::validate_genome_page_offsets(locus_offset, delta_offset)?;
        let bounded =
            self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?;
        let expires_at = bounded.inspection_deadline()?;
        bounded.read_owner(|reply| IngressMessage::GenomeInspection {
            uid,
            locus_offset,
            delta_offset,
            expires_at,
            reply,
        })
    }

    /// Inspect brains within the caller's remaining UI budget.
    pub fn project_brain_before(
        &self,
        request: &BrainProjectionRequest,
        deadline: Instant,
    ) -> Result<BrainProjection, HostAccessError> {
        self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?
            .project_brain(request)
    }

    /// Enqueue one bounded brain request and retain its owner acknowledgement.
    ///
    /// The caller must retain this receiver until it resolves before enqueuing
    /// another request for the same consumer. Expiry prevents stale owner work;
    /// it does not remove a message from the bounded ingress queue.
    pub fn begin_brain_projection_before(
        &self,
        request: &BrainProjectionRequest,
        deadline: Instant,
    ) -> Result<std::sync::mpsc::Receiver<Result<BrainProjection, HostAccessError>>, HostAccessError>
    {
        if request.targets.len() > scriptbots_core::ACTIVATION_CAPTURE_BUDGET {
            return Err(Self::protocol_violation(
                "brain target limit exceeded before enqueue",
            ));
        }
        let bounded =
            self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?;
        let expires_at = bounded.inspection_deadline()?;
        let started = Instant::now();
        let (reply, receiver) = std::sync::mpsc::channel();
        bounded.enqueue_with_error(
            IngressMessage::BrainProjection {
                request: request.clone(),
                expires_at,
                reply,
            },
            started,
            HostAccessError::OwnerReadTimeout,
        )?;
        Ok(receiver)
    }

    /// Read one living agent's inspector detail; a deceased UID returns `None`.
    pub fn inspect_agent(
        &self,
        uid: AgentUid,
        max_contributors: usize,
    ) -> Result<Option<AgentInspectorData>, HostAccessError> {
        if max_contributors > MAX_INSPECTOR_CONTRIBUTORS {
            return Err(Self::protocol_violation(
                "sensor explanation contributor limit exceeded before enqueue",
            ));
        }
        self.inspect_agent_with_attribution(uid, Some(max_contributors), 0, true)
            .map(|(_, detail)| detail)
    }

    fn inspect_agent_with_attribution(
        &self,
        uid: AgentUid,
        max_contributors: Option<usize>,
        genome_offset: usize,
        include_genome: bool,
    ) -> Result<(u64, Option<AgentInspectorData>), HostAccessError> {
        if !genome_offset.is_multiple_of(INSPECTOR_GENOME_PAGE_SIZE)
            || genome_offset
                .checked_add(INSPECTOR_GENOME_PAGE_SIZE)
                .is_none()
        {
            return Err(Self::protocol_violation("invalid genome page offset"));
        }
        let expires_at = self.inspection_deadline()?;
        self.read_owner(|reply| IngressMessage::AgentInspection {
            uid,
            max_contributors,
            genome_offset,
            include_genome,
            expires_at,
            reply,
        })
    }

    /// Read agent detail within the caller's remaining UI budget.
    pub fn inspect_agent_before(
        &self,
        uid: AgentUid,
        max_contributors: usize,
        deadline: Instant,
    ) -> Result<Option<AgentInspectorData>, HostAccessError> {
        self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?
            .inspect_agent(uid, max_contributors)
    }

    /// Read the selected-agent HUD fields without computing a sensor explanation.
    pub fn inspect_agent_for_hud_before(
        &self,
        uid: AgentUid,
        deadline: Instant,
    ) -> Result<Option<AgentInspectorData>, HostAccessError> {
        self.inspect_agent_for_hud_page_before(uid, 0, deadline)
    }

    /// Read a bounded genome slice without computing sensor explanations.
    pub fn inspect_agent_for_hud_page_before(
        &self,
        uid: AgentUid,
        genome_offset: usize,
        deadline: Instant,
    ) -> Result<Option<AgentInspectorData>, HostAccessError> {
        self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?
            .inspect_agent_with_attribution(uid, None, genome_offset, true)
            .map(|(_, detail)| detail)
    }

    /// Read fixed-size physiology and signals without genome decoding or sensor attribution.
    pub fn inspect_agent_basic_before(
        &self,
        uid: AgentUid,
        deadline: Instant,
    ) -> Result<Option<AgentInspectorData>, HostAccessError> {
        self.inspect_agent_basic_with_epoch_before(uid, deadline)
            .map(|(_, detail)| detail)
    }

    /// Read the owner epoch together with fixed-size detail, including when the UID is absent.
    /// Both values come from one synchronous owner boundary, so callers can reject a stale
    /// epoch without mistaking that source change for the creature's disappearance.
    pub fn inspect_agent_basic_with_epoch_before(
        &self,
        uid: AgentUid,
        deadline: Instant,
    ) -> Result<(u64, Option<AgentInspectorData>), HostAccessError> {
        self.bounded_before_with_error(deadline, HostAccessError::OwnerReadTimeout)?
            .inspect_agent_with_attribution(uid, None, 0, false)
    }

    /// Query the owner's debug rows, preserving the query's filters and limit.
    pub fn debug_agents(
        &self,
        query: AgentDebugQuery,
    ) -> Result<Vec<AgentDebugInfo>, HostAccessError> {
        if query
            .ids
            .as_ref()
            .is_some_and(|ids| ids.len() > DEFAULT_CHANNEL_BOARD_CAPACITY)
            || query
                .brain_kind
                .as_ref()
                .is_some_and(|kind| kind.len() > 1_024)
        {
            return Err(Self::protocol_violation(
                "debug query input limit exceeded before enqueue",
            ));
        }
        self.read_owner_with_expiry(|expires_at, reply| IngressMessage::DebugAgents {
            query,
            expires_at,
            reply,
        })
    }

    /// Ask the next completed replay tick to include its full scientific digest.
    pub fn request_replay_world_digest(&self) -> Result<(), HostAccessError> {
        self.read_owner_with_expiry(|expires_at, reply| IngressMessage::RequestReplayDigest {
            expires_at,
            reply,
        })
    }

    /// Compute the full scientific digest at an owner boundary.
    pub fn scientific_digest_v1(&self) -> Result<WorldDigestV1, HostAccessError> {
        self.scientific_digest_cut().map(|cut| cut.digest)
    }

    /// Read the full scientific digest and owner revision domains atomically, without flushing.
    pub fn scientific_digest_cut(&self) -> Result<WorldDigestCut, HostAccessError> {
        self.read_owner_with_expiry(|expires_at, reply| IngressMessage::ScientificDigest {
            expires_at,
            reply,
        })
    }

    /// Compute physical-layout and logical-science digests at the same owner boundary.
    ///
    /// Characterization V0 retains slot identities that scientific V1 deliberately
    /// replaces with stable agent identities. Repaint diagnostics need both to
    /// detect an unintended allocator change as well as a scientific state change.
    pub fn world_digests(
        &self,
    ) -> Result<(CharacterizationDigestV0, WorldDigestV1), HostAccessError> {
        self.read_owner_with_expiry(|expires_at, reply| IngressMessage::WorldDigests {
            expires_at,
            reply,
        })
    }

    /// Capture a full typed `WorldCheckpointV1` from the world owner thread.
    pub fn capture_checkpoint_v1(
        &self,
    ) -> Result<scriptbots_core::WorldCheckpointV1, HostAccessError> {
        self.capture_checkpoint_cut().map(|cut| cut.checkpoint)
    }

    /// Capture the checkpoint and its scientific owner revision in one owner read.
    /// Parked requests retain the caller's original budget and capture every field
    /// only when the eventual boundary is quiescent.
    pub fn capture_checkpoint_cut(&self) -> Result<WorldCheckpointCut, HostAccessError> {
        let deadline = self.inspection_deadline()?;
        self.read_owner(|reply| IngressMessage::CaptureCheckpoint {
            request: ScienceCaptureRequest { reply, deadline },
        })
    }

    /// Capture a settled owner/session checkpoint without retiring the owner.
    pub fn capture_host_checkpoint_v1(&self) -> Result<HostCheckpointV1, HostCheckpointError> {
        self.read_host_checkpoint(false)
    }

    /// Capture within the caller's remaining total budget.
    pub fn capture_host_checkpoint_v1_before(
        &self,
        deadline: Instant,
    ) -> Result<HostCheckpointV1, HostCheckpointError> {
        self.bounded_before(deadline)?.capture_host_checkpoint_v1()
    }

    /// Fence later ingress and retire this driver at the captured, settled owner boundary.
    ///
    /// This does not submit Shutdown or attest storage durability. A successful reply means
    /// the driver will perform no later admissions or science. The caller must also join its
    /// owner thread before transferring storage ownership. A reply timeout cannot confirm
    /// whether handoff completed; it must not be reported as a completed handoff.
    pub fn handoff_host_checkpoint_v1(&self) -> Result<HostCheckpointV1, HostCheckpointError> {
        self.read_host_checkpoint(true)
    }

    /// Request deliberate handoff within the caller's remaining total budget.
    pub fn handoff_host_checkpoint_v1_before(
        &self,
        deadline: Instant,
    ) -> Result<HostCheckpointV1, HostCheckpointError> {
        self.bounded_before(deadline)?.handoff_host_checkpoint_v1()
    }

    fn read_host_checkpoint(&self, handoff: bool) -> Result<HostCheckpointV1, HostCheckpointError> {
        let started = Instant::now();
        let deadline = started
            .checked_add(self.remaining_budget(started))
            .ok_or_else(|| Self::protocol_violation("host checkpoint deadline overflow"))?;
        let (reply, receiver) = std::sync::mpsc::channel();
        let delivery_fence = Arc::new(Mutex::new(()));
        self.enqueue(
            IngressMessage::CaptureHostCheckpoint {
                request: HostCaptureRequest {
                    reply,
                    deadline,
                    handoff,
                    delivery_fence: Arc::clone(&delivery_fence),
                },
            },
            started,
        )?;
        let outcome = receiver.recv_timeout(self.remaining_budget(started));
        Self::finalize_host_checkpoint_reply(receiver, outcome, handoff, &delivery_fence)
    }

    fn finalize_host_checkpoint_reply(
        receiver: Receiver<HostCaptureResult>,
        outcome: Result<HostCaptureResult, RecvTimeoutError>,
        handoff: bool,
        delivery_fence: &Mutex<()>,
    ) -> HostCaptureResult {
        let error = match outcome {
            Ok(result) => return result,
            Err(error) => error,
        };
        if handoff {
            // A timeout can race a successful send before this receiver is dropped.
            // Either consume that already-delivered cut or close the receiver before
            // the owner can commit retirement. No new wait or capture starts here.
            // This unit mutex protects only that ordering, so poison contains no
            // partially mutated payload and must not bypass receiver cleanup.
            let delivery = delivery_fence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let delivered = receiver.try_recv();
            drop(receiver);
            drop(delivery);
            if let Ok(result) = delivered {
                return result;
            }
        }
        let error = match error {
            RecvTimeoutError::Timeout => Self::protocol_violation(if handoff {
                "host checkpoint reply timed out; owner handoff is unconfirmed"
            } else {
                "host checkpoint reply timed out"
            }),
            RecvTimeoutError::Disconnected => HostAccessError::Disconnected,
        };
        Err(error.into())
    }

    fn protocol_violation(message: impl Into<String>) -> HostAccessError {
        HostAccessError::ProtocolViolation {
            message: message.into(),
        }
    }

    const fn command_authority_timeout(command_id: CommandId, waited: Duration) -> HostAccessError {
        HostAccessError::CommandAuthorityLookup {
            command_id,
            failure: crate::CommandAuthorityLookupFailure::Timeout { waited },
        }
    }

    fn enqueue(&self, message: IngressMessage, started: Instant) -> Result<(), HostAccessError> {
        self.enqueue_with_error(
            message,
            started,
            Self::protocol_violation(format!(
                "channel host did not drain ingress within {:?}",
                self.submit_deadline
            )),
        )
    }

    fn enqueue_with_error(
        &self,
        message: IngressMessage,
        started: Instant,
        timeout: HostAccessError,
    ) -> Result<(), HostAccessError> {
        // `SyncSender::send_timeout` is unstable; park briefly between retries inside the
        // caller's original deadline instead of blocking without bound or resetting the budget.
        const RETRY_PARK: Duration = Duration::from_millis(2);
        let mut pending = message;
        loop {
            let remaining = self.remaining_budget(started);
            if remaining.is_zero() {
                return Err(timeout);
            }
            let ingress_open = match self.ingress_open.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::WouldBlock) => {
                    std::thread::park_timeout(RETRY_PARK.min(remaining));
                    continue;
                }
                Err(TryLockError::Poisoned(_)) => {
                    return Err(Self::protocol_violation(
                        "channel ingress handoff fence poisoned",
                    ));
                }
            };
            if !*ingress_open {
                return Err(Self::protocol_violation(
                    "channel owner handoff has fenced later ingress",
                ));
            }
            let result = self.sender.try_send(pending);
            drop(ingress_open);
            match result {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    pending = returned;
                    std::thread::park_timeout(RETRY_PARK.min(remaining));
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(HostAccessError::Disconnected);
                }
            }
        }
    }
}

impl HostPort for ChannelHostPort {
    fn session_id(&self) -> HostSessionId {
        self.session_id
    }

    fn submit(&mut self, envelope: CommandEnvelope) -> Result<CommandStatus, HostAccessError> {
        const RETRY_PARK: Duration = Duration::from_millis(2);
        let command_id = envelope.command_id;
        let started = Instant::now();
        let mut retrying_authority = false;
        loop {
            let (reply, reply_rx) = std::sync::mpsc::channel();
            if let Err(error) = self.enqueue(
                IngressMessage::Command {
                    envelope: envelope.clone(),
                    reply,
                },
                started,
            ) {
                if retrying_authority && matches!(&error, HostAccessError::ProtocolViolation { .. })
                {
                    return Err(Self::command_authority_timeout(
                        command_id,
                        self.submit_deadline,
                    ));
                }
                return Err(error);
            }
            let remaining = self.remaining_budget(started);
            let result = reply_rx
                .recv_timeout(remaining)
                .map_err(|error| match error {
                    RecvTimeoutError::Timeout if retrying_authority => {
                        Self::command_authority_timeout(command_id, self.submit_deadline)
                    }
                    RecvTimeoutError::Timeout => Self::protocol_violation(format!(
                        "channel host admission reply exceeded {:?}",
                        self.submit_deadline
                    )),
                    RecvTimeoutError::Disconnected => HostAccessError::Disconnected,
                })?;
            match result {
                Err(HostAccessError::CommandAuthorityLookup {
                    failure:
                        crate::CommandAuthorityLookupFailure::Pending
                        | crate::CommandAuthorityLookupFailure::Busy
                        | crate::CommandAuthorityLookupFailure::Capacity { .. },
                    ..
                }) => {
                    retrying_authority = true;
                    let remaining = self.remaining_budget(started);
                    if remaining.is_zero() {
                        return Err(Self::command_authority_timeout(
                            command_id,
                            self.submit_deadline,
                        ));
                    }
                    std::thread::park_timeout(RETRY_PARK.min(remaining));
                }
                result => return result,
            }
        }
    }

    fn command_status(
        &mut self,
        command_id: CommandId,
    ) -> Result<Option<CommandStatus>, HostAccessError> {
        const RETRY_PARK: Duration = Duration::from_millis(2);
        {
            let board = self
                .statuses
                .read()
                .map_err(|_| Self::protocol_violation("channel status board poisoned"))?;
            if let Some(status) = board.get(command_id) {
                return Ok(Some(status));
            }
        }
        let started = Instant::now();
        loop {
            let (reply, reply_rx) = std::sync::mpsc::channel();
            if let Err(error) =
                self.enqueue(IngressMessage::CommandStatus { command_id, reply }, started)
            {
                if matches!(&error, HostAccessError::ProtocolViolation { .. }) {
                    return Err(Self::command_authority_timeout(
                        command_id,
                        self.submit_deadline,
                    ));
                }
                return Err(error);
            }
            let remaining = self.remaining_budget(started);
            let result = reply_rx
                .recv_timeout(remaining)
                .map_err(|error| match error {
                    RecvTimeoutError::Timeout => {
                        Self::command_authority_timeout(command_id, self.submit_deadline)
                    }
                    RecvTimeoutError::Disconnected => HostAccessError::Disconnected,
                })?;
            match result {
                Err(HostAccessError::CommandAuthorityLookup {
                    failure:
                        crate::CommandAuthorityLookupFailure::Pending
                        | crate::CommandAuthorityLookupFailure::Busy
                        | crate::CommandAuthorityLookupFailure::Capacity { .. },
                    ..
                }) => {
                    let remaining = self.remaining_budget(started);
                    if remaining.is_zero() {
                        return Err(Self::command_authority_timeout(
                            command_id,
                            self.submit_deadline,
                        ));
                    }
                    std::thread::park_timeout(RETRY_PARK.min(remaining));
                }
                result => return result,
            }
        }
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
        let board = self
            .protocol_events
            .read()
            .map_err(|_| Self::protocol_violation("channel protocol-event board poisoned"))?;
        Ok(board.after(cursor, limit))
    }

    fn poll_events(
        &mut self,
        cursor: EventCursor,
        limit: usize,
    ) -> Result<EventPoll, HostAccessError> {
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

/// Why one driver iteration woke the owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelStepReport {
    /// Command envelopes admitted during this iteration.
    pub admitted: usize,
    /// Whether the host advanced one drive boundary.
    pub drove: bool,
    /// Driver scheduling interest after the boundary. Deliberate handoff terminates this
    /// driver while the captured host lifecycle remains Running.
    pub interest: HostDriveInterest,
}

/// Terminal classification of one channel driver run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelRunOutcome {
    /// An explicit ordered shutdown completed (host lifecycle stopped).
    Stopped,
    /// Losing every client producer triggered the fail-safe ordered shutdown.
    ControllerDisconnected,
    /// The host latched a fault. Scheduled application failures drain ordered
    /// shutdown first; the owner's lifecycle and journal receipts show whether
    /// finalization completed.
    Faulted,
    /// A deliberate checkpoint handoff retired the driver without ordered Shutdown.
    HandedOff,
}

/// Exact accounting returned when the driver exits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelRunReceipt {
    /// Why the run ended.
    pub outcome: ChannelRunOutcome,
    /// Command envelopes admitted by the owner.
    pub commands_admitted: u64,
    /// Host drive boundaries completed.
    pub drives: u64,
}

/// Failure advancing one driver boundary.
#[derive(Debug, Error)]
pub enum ChannelDriveError {
    /// Host admission or shutdown failed.
    #[error(transparent)]
    Access(#[from] HostAccessError),
    /// The fixed-deadline schedule failed.
    #[error(transparent)]
    Schedule(#[from] NativeScheduleError),
}

/// Sole-owner driver for a [`FixedDeadlineHost`] serving [`ChannelHostPort`]s.
///
/// The driver is deliberately not `Send`: it owns the same-thread host and
/// must be constructed and run on the thread that owns the world. Clients
/// receive [`ChannelHostPort`] handles from [`Self::new`].
pub struct ChannelHostDriver {
    host: FixedDeadlineHost,
    port: LocalHostPort,
    receiver: Receiver<IngressMessage>,
    ingress_open: Arc<Mutex<bool>>,
    pending_ingress: Option<IngressMessage>,
    statuses: Arc<RwLock<StatusBoard>>,
    protocol_events: Arc<RwLock<ProtocolEventBoard>>,
    mirror_poll_ids: Vec<CommandId>,
    last_protocol_event: ProtocolEventSequence,
    ingress_drain_budget: usize,
    status_board_capacity: usize,
    protocol_event_capacity: usize,
    maintenance_period: Duration,
    journal_stall_timeout_nanos: Option<u64>,
    journal_retry_at: Option<ManualInstant>,
    controller_disconnected: bool,
    monitor_requested_shutdown: bool,
    shutdown_requested: bool,
    /// Bounded, expiring science captures waiting for deferred persistence output
    /// to settle; each successful reply names the eventual quiescent boundary.
    parked_captures: Vec<ScienceCaptureRequest>,
    /// Persistence flush requested on behalf of parked captures (bd-2mpi).
    capture_flush: CaptureFlush,
    /// Full owner captures retain their original caller budgets and a fixed capacity.
    parked_host_captures: Vec<HostCaptureRequest>,
    capture_request_capacity: usize,
    handoff: HandoffState,
}

type CaptureReply = Sender<Result<WorldCheckpointCut, HostAccessError>>;

struct ScienceCaptureRequest {
    reply: CaptureReply,
    deadline: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HandoffState {
    Open,
    Capturing,
    Retired,
}

type HostCaptureResult = Result<HostCheckpointV1, HostCheckpointError>;

struct HostCaptureRequest {
    reply: Sender<HostCaptureResult>,
    deadline: Instant,
    handoff: bool,
    /// Orders retirement delivery against the caller's final receiver cleanup.
    delivery_fence: Arc<Mutex<()>>,
}

/// Progress of the persistence flush a paused host needs before it can be captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureFlush {
    /// No flush requested for the current parked captures.
    Idle,
    /// Submission is waiting on the durable command-authority lookup; retried each pass.
    Submitting,
    /// The flush was admitted. If the world is still not quiescent once the host stops
    /// advancing, the flush could not seal it and the refusal is reported.
    Admitted,
}

impl ChannelHostDriver {
    /// Pair one owner-side driver with its first cross-thread client port.
    ///
    /// # Errors
    ///
    /// Returns [`ChannelHostOptionsError`] when any bound is zero.
    pub fn new(
        host: FixedDeadlineHost,
        options: ChannelHostOptions,
    ) -> Result<(Self, ChannelHostPort), ChannelHostOptionsError> {
        let options = options.validate()?;
        let (sender, receiver) = std::sync::mpsc::sync_channel(options.ingress_capacity);
        let ingress_open = Arc::new(Mutex::new(true));
        let statuses = Arc::new(RwLock::new(StatusBoard::new(
            host.core().journal_commit_requirement(),
        )));
        let protocol_events = Arc::new(RwLock::new(ProtocolEventBoard::default()));
        let local = host.local_port();
        let port = ChannelHostPort {
            sender,
            ingress_open: Arc::clone(&ingress_open),
            statuses: Arc::clone(&statuses),
            protocol_events: Arc::clone(&protocol_events),
            snapshots: host.snapshot_hub(),
            events: host.event_hub(),
            session_id: local.session_id(),
            submit_deadline: options.submit_deadline,
            caller_deadline: None,
        };
        let last_protocol_event = ProtocolEventSequence::new(0);
        let driver = Self {
            host,
            port: local,
            receiver,
            ingress_open,
            pending_ingress: None,
            statuses,
            protocol_events,
            mirror_poll_ids: Vec::new(),
            last_protocol_event,
            ingress_drain_budget: options.ingress_drain_budget,
            status_board_capacity: options.status_board_capacity,
            protocol_event_capacity: options.protocol_event_capacity,
            maintenance_period: options.maintenance_period,
            journal_stall_timeout_nanos: options
                .journal_stall_timeout
                .map(|timeout| u64::try_from(timeout.as_nanos()).expect("validated journal timeout")),
            journal_retry_at: None,
            controller_disconnected: false,
            monitor_requested_shutdown: false,
            shutdown_requested: false,
            parked_captures: Vec::with_capacity(options.ingress_capacity),
            capture_flush: CaptureFlush::Idle,
            parked_host_captures: Vec::with_capacity(options.ingress_capacity),
            capture_request_capacity: options.ingress_capacity,
            handoff: HandoffState::Open,
        };
        Ok((driver, port))
    }

    /// Answer a checkpoint request now, or park it until the next quiescent boundary.
    ///
    /// With a persistence interval above one, deaths, births and replay events queue
    /// between persistence batches, and the core refuses a capture that would drop
    /// them. While the host is still advancing that refusal means "not yet": the world
    /// is quiescent again right after the next batch drains, so the request is parked.
    /// A paused host will not reach another boundary by itself, so the driver asks it to
    /// flush the partial persistence tail ([`HostCommand::FlushPersistence`]) and parks
    /// the request until that flush is journaled (bd-2mpi). Only when the flush cannot be
    /// admitted, or did not leave the world quiescent (a stopped or faulted host), is the
    /// refusal returned. Every other refusal is returned unchanged. Expired readers
    /// cannot request a new flush or retain a slot after their caller stopped waiting.
    fn capture_or_park(&mut self, request: ScienceCaptureRequest) {
        if Instant::now() >= request.deadline {
            let _ = request.reply.send(Err(HostAccessError::OwnerReadTimeout));
            return;
        }
        let captured = self.host.core().capture_checkpoint_cut();
        if Instant::now() >= request.deadline {
            let _ = request.reply.send(Err(HostAccessError::OwnerReadTimeout));
            return;
        }
        let error = match captured {
            Ok(cut) => {
                let _ = request.reply.send(Ok(cut));
                return;
            }
            Err(error) => error,
        };
        let not_yet = matches!(
            error,
            scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
        );
        if not_yet && self.parked_captures.len() >= self.capture_request_capacity {
            let error = ChannelHostPort::protocol_violation(
                "bounded science checkpoint request capacity exhausted",
            );
            let _ = request.reply.send(Err(error));
            return;
        }
        // A journal batch retained under backpressure reads as `WakeOnly` to the host, but
        // this driver retries it on its maintenance cadence, so the boundary will still come.
        let advancing = self.journal_retry_needed()
            || matches!(
                self.host.drive_interest(),
                HostDriveInterest::ReadyNow
                    | HostDriveInterest::Deadline
                    | HostDriveInterest::Draining
            );
        if not_yet && advancing {
            self.parked_captures.push(request);
            return;
        }
        let flush_refusal = if not_yet && self.capture_flush != CaptureFlush::Admitted {
            // Retrying reuses the same lifecycle identity until it is admitted.
            match self.host.request_persistence_flush() {
                Ok(_) => {
                    self.capture_flush = CaptureFlush::Admitted;
                    self.parked_captures.push(request);
                    return;
                }
                Err(HostAccessError::CommandAuthorityLookup {
                    failure:
                        crate::CommandAuthorityLookupFailure::Pending
                        | crate::CommandAuthorityLookupFailure::Busy
                        | crate::CommandAuthorityLookupFailure::Capacity { .. },
                    ..
                }) => {
                    self.capture_flush = CaptureFlush::Submitting;
                    self.parked_captures.push(request);
                    return;
                }
                Err(flush_error) => Some(flush_error),
            }
        } else {
            None
        };
        let message = match (not_yet, flush_refusal) {
            (true, Some(flush_error)) => format!(
                "{error}; the host is not advancing and refused a persistence flush \
                 ({flush_error}) -- resume the run (or checkpoint at a persistence tick) and retry"
            ),
            (true, None) => format!(
                "{error}; a persistence flush did not leave the world quiescent and the host is \
                 not advancing -- resume the run (or checkpoint at a persistence tick) and retry"
            ),
            (false, _) => error.to_string(),
        };
        let _ = request
            .reply
            .send(Err(ChannelHostPort::protocol_violation(message)));
    }

    fn expire_parked_captures(&mut self) {
        let now = Instant::now();
        self.parked_captures.retain(|request| {
            if request.deadline > now {
                true
            } else {
                let _ = request.reply.send(Err(HostAccessError::OwnerReadTimeout));
                false
            }
        });
    }

    /// Answer parked checkpoint requests once the world is quiescent.
    fn service_parked_captures(&mut self) {
        if self.parked_captures.is_empty() {
            return;
        }
        let parked = std::mem::take(&mut self.parked_captures);
        for request in parked {
            self.capture_or_park(request);
        }
        if self.parked_captures.is_empty() && self.parked_host_captures.is_empty() {
            self.capture_flush = CaptureFlush::Idle;
        }
    }

    fn set_ingress_open(&self, open: bool) -> Result<(), HostAccessError> {
        let mut ingress_open = self.ingress_open.lock().map_err(|_| {
            ChannelHostPort::protocol_violation("channel ingress handoff fence poisoned")
        })?;
        *ingress_open = open;
        drop(ingress_open);
        Ok(())
    }

    fn finish_host_capture(
        &mut self,
        request: &HostCaptureRequest,
        result: Result<HostCheckpointV1, HostCheckpointError>,
    ) {
        if request.handoff {
            // The caller takes this same short fence before abandoning a timed-out
            // receiver. Capture and encoding have already completed outside it.
            let _delivery = request
                .delivery_fence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let retiring = result.is_ok();
            // Fence the owner before a successful reply can become visible to the caller.
            self.handoff = if retiring {
                HandoffState::Retired
            } else {
                HandoffState::Open
            };
            if !retiring {
                let _ = self.set_ingress_open(true);
            }
            if request.reply.send(result).is_err() && retiring {
                // The caller abandoned its reply before capture completed. No acknowledgement
                // escaped, so the original owner remains available rather than being stranded.
                self.handoff = HandoffState::Open;
                let _ = self.set_ingress_open(true);
            }
        } else {
            let _ = request.reply.send(result);
        }
    }

    fn host_capture_or_park(&mut self, request: HostCaptureRequest) {
        if Instant::now() >= request.deadline {
            let error = ChannelHostPort::protocol_violation(
                "host checkpoint caller budget elapsed before capture",
            );
            self.finish_host_capture(&request, Err(error.into()));
            return;
        }
        if self.handoff == HandoffState::Retired {
            let _ = request
                .reply
                .send(Err(HostAccessError::Disconnected.into()));
            return;
        }
        let error = match self.host.core().capture_host_checkpoint_v1() {
            Ok(checkpoint) => {
                // Exercise the actual bounded codec before retiring the owner; callers must
                // receive a serializable artifact, not merely an in-memory state projection.
                let result = checkpoint.encode().map(|_| checkpoint);
                if Instant::now() >= request.deadline {
                    let error = ChannelHostPort::protocol_violation(
                        "host checkpoint caller budget elapsed during capture",
                    );
                    self.finish_host_capture(&request, Err(error.into()));
                } else {
                    self.finish_host_capture(&request, result);
                }
                return;
            }
            Err(error) => error,
        };
        if !error.is_retryable_quiescence() {
            self.finish_host_capture(&request, Err(error));
            return;
        }
        let world_tail = matches!(
            &error,
            HostCheckpointError::World(
                scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                    | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
            )
        );
        // Full-owner captures hold automatic time at the current boundary while the
        // journal settles. Even a running host cannot reach its next periodic flush
        // in this state. Seal its tail through the same ordered command as a paused host.
        if world_tail && self.capture_flush != CaptureFlush::Admitted {
            match self.host.request_persistence_flush() {
                Ok(_) => self.capture_flush = CaptureFlush::Admitted,
                Err(HostAccessError::CommandAuthorityLookup {
                    failure:
                        crate::CommandAuthorityLookupFailure::Pending
                        | crate::CommandAuthorityLookupFailure::Busy
                        | crate::CommandAuthorityLookupFailure::Capacity { .. },
                    ..
                }) => self.capture_flush = CaptureFlush::Submitting,
                Err(error) => {
                    self.finish_host_capture(&request, Err(error.into()));
                    return;
                }
            }
        } else if world_tail {
            self.finish_host_capture(&request, Err(error));
            return;
        }
        self.parked_host_captures.push(request);
    }

    fn accept_host_capture(&mut self, request: HostCaptureRequest) {
        if self.parked_host_captures.len() >= self.capture_request_capacity {
            let error = ChannelHostPort::protocol_violation(
                "bounded host checkpoint request capacity exhausted",
            );
            let _ = request.reply.send(Err(error.into()));
            return;
        }
        if request.handoff {
            if let Err(error) = self.set_ingress_open(false) {
                let _ = request.reply.send(Err(error.into()));
                return;
            }
            self.handoff = HandoffState::Capturing;
        }
        self.host_capture_or_park(request);
    }

    fn service_parked_host_captures(&mut self) {
        let parked = std::mem::take(&mut self.parked_host_captures);
        for request in parked {
            self.host_capture_or_park(request);
        }
        if self.parked_captures.is_empty() && self.parked_host_captures.is_empty() {
            self.capture_flush = CaptureFlush::Idle;
        }
    }

    fn refuse_handoff_ingress(message: IngressMessage) {
        let error =
            || ChannelHostPort::protocol_violation("owner handoff refused later queued ingress");
        match message {
            IngressMessage::GenomeInspection { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::BrainActivity { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::BrainProjection { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::AgentInspection { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::DebugAgents { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::RequestReplayDigest { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::ScientificDigest { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::WorldDigests { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::CaptureCheckpoint { request } => {
                let _ = request.reply.send(Err(error()));
            }
            IngressMessage::CaptureHostCheckpoint { request } => {
                let _ = request.reply.send(Err(error().into()));
            }
            IngressMessage::Command { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            IngressMessage::CommandStatus { reply, .. } => {
                let _ = reply.send(Err(error()));
            }
            #[cfg(test)]
            IngressMessage::Wake => {}
        }
    }

    fn mirror_one(&mut self, command_id: CommandId) {
        let Ok(Some(status)) = self.port.command_status(command_id) else {
            return;
        };
        if let Ok(mut board) = self.statuses.write() {
            board.insert(status, self.status_board_capacity);
        }
    }

    fn mirror_retained_statuses(&mut self) {
        self.mirror_poll_ids.clear();
        let Ok(board) = self.statuses.read() else {
            return;
        };
        // Looking up an evicted owner status can consult durable storage and repopulate
        // the owner's retry cache. Only track IDs whose next transition is still due.
        self.mirror_poll_ids.extend(board.unsettled.iter().copied());
        drop(board);

        for index in 0..self.mirror_poll_ids.len() {
            let command_id = self.mirror_poll_ids[index];
            self.mirror_one(command_id);
        }
    }

    fn mirror_protocol_events(&mut self) {
        let Ok(events) = self.port.events_after(self.last_protocol_event, usize::MAX) else {
            return;
        };
        if let Some(last) = events.last() {
            self.last_protocol_event = last.sequence;
        }
        if let Ok(mut board) = self.protocol_events.write() {
            for event in events {
                board.push(event, self.protocol_event_capacity);
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match over every IngressMessage variant behind the single handoff gate"
    )]
    fn process_ingress(&mut self, message: IngressMessage) {
        if self.handoff != HandoffState::Open {
            Self::refuse_handoff_ingress(message);
            return;
        }
        match message {
            IngressMessage::GenomeInspection {
                uid,
                locus_offset,
                delta_offset,
                expires_at,
                reply,
            } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let _ = reply.send(self.host.core().inspect_genome_page(
                    uid,
                    locus_offset,
                    delta_offset,
                ));
            }
            IngressMessage::BrainActivity {
                uid,
                expires_at,
                reply,
            } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let _ = reply.send(self.host.core().inspect_brain_activity(uid));
            }
            IngressMessage::BrainProjection {
                request,
                expires_at,
                reply,
            } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let result = self
                    .host
                    .core()
                    .inspect_brains(&request)
                    .map_err(|error| ChannelHostPort::protocol_violation(error.to_string()));
                let _ = reply.send(result);
            }
            IngressMessage::AgentInspection {
                uid,
                max_contributors,
                genome_offset,
                include_genome,
                expires_at,
                reply,
            } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let core = self.host.core();
                let epoch = core.world().epoch();
                let result = core
                    .inspect_agent_with_attribution(
                        uid,
                        max_contributors,
                        genome_offset,
                        include_genome,
                    )
                    .map(|detail| (epoch, detail));
                let _ = reply.send(result);
            }
            IngressMessage::DebugAgents {
                query,
                expires_at,
                reply,
            } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let _ = reply.send(self.host.core().debug_agents(query));
            }
            IngressMessage::RequestReplayDigest { expires_at, reply } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                self.host.request_replay_world_digest();
                let _ = reply.send(Ok(()));
            }
            IngressMessage::ScientificDigest { expires_at, reply } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                let result = self
                    .host
                    .core()
                    .scientific_digest_cut()
                    .map_err(|error| ChannelHostPort::protocol_violation(error.to_string()));
                let _ = reply.send(result);
            }
            IngressMessage::WorldDigests { expires_at, reply } => {
                if Instant::now() >= expires_at {
                    let _ = reply.send(Err(HostAccessError::OwnerReadTimeout));
                    return;
                }
                self.process_world_digests(&reply);
            }
            IngressMessage::CaptureCheckpoint { request } => self.capture_or_park(request),
            IngressMessage::CaptureHostCheckpoint { request } => {
                self.accept_host_capture(request);
            }
            IngressMessage::Command { envelope, reply } => {
                self.process_command(envelope, &reply);
            }
            IngressMessage::CommandStatus { command_id, reply } => {
                let result = self.port.command_status(command_id);
                if let Ok(Some(status)) = &result
                    && let Ok(mut board) = self.statuses.write()
                {
                    board.insert(status.clone(), self.status_board_capacity);
                }
                let _ = reply.send(result);
            }
            #[cfg(test)]
            IngressMessage::Wake => {}
        }
    }

    fn process_world_digests(
        &self,
        reply: &Sender<Result<(CharacterizationDigestV0, WorldDigestV1), HostAccessError>>,
    ) {
        let world = self.host.core().world();
        let result = world
            .characterization_digest_v0()
            .and_then(|physical| {
                world
                    .world_digest_v1()
                    .map(|scientific| (physical, scientific))
            })
            .map_err(|error| ChannelHostPort::protocol_violation(error.to_string()));
        let _ = reply.send(result);
    }

    fn process_command(
        &mut self,
        envelope: CommandEnvelope,
        reply: &Sender<Result<CommandStatus, HostAccessError>>,
    ) {
        let result = self.host.submit(envelope);
        if let Ok(status) = &result
            && let Ok(mut board) = self.statuses.write()
        {
            board.insert(status.clone(), self.status_board_capacity);
        }
        // A client that timed out is unreachable; the admission remains authoritative.
        let _ = reply.send(result);
    }

    fn drain_ingress(&mut self) {
        let mut processed = 0;
        if let Some(message) = self.pending_ingress.take() {
            processed += 1;
            self.process_ingress(message);
        }
        while processed < self.ingress_drain_budget {
            match self.receiver.try_recv() {
                Ok(message) => {
                    processed += 1;
                    self.process_ingress(message);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.controller_disconnected = true;
                    break;
                }
            }
        }
    }

    fn refuse_retired_requests(&mut self) {
        if let Some(message) = self.pending_ingress.take() {
            Self::refuse_handoff_ingress(message);
        }
        // The shared fence prevents every public producer from refilling this bounded queue.
        for _ in 0..self.capture_request_capacity {
            let Ok(message) = self.receiver.try_recv() else {
                break;
            };
            Self::refuse_handoff_ingress(message);
        }
        for request in std::mem::take(&mut self.parked_captures) {
            let _ = request.reply.send(Err(HostAccessError::Disconnected));
        }
        for request in std::mem::take(&mut self.parked_host_captures) {
            let _ = request
                .reply
                .send(Err(HostAccessError::Disconnected.into()));
        }
    }

    fn retain_waited_ingress(&mut self, message: IngressMessage) -> Result<(), HostAccessError> {
        if self.pending_ingress.is_some() {
            return Err(ChannelHostPort::protocol_violation(
                "driver tried to retain two waited ingress messages",
            ));
        }
        self.pending_ingress = Some(message);
        Ok(())
    }

    fn timed_ingress_wait(
        &self,
        interest: HostDriveInterest,
        now: &mut impl FnMut() -> ManualInstant,
    ) -> Result<Duration, HostAccessError> {
        let wait = match interest {
            HostDriveInterest::Draining => {
                Ok(self
                    .journal_retry_at
                    .map_or(self.maintenance_period, |deadline| {
                        Duration::from_nanos(deadline.as_nanos().saturating_sub(now().as_nanos()))
                    }))
            }
            HostDriveInterest::ReadyNow | HostDriveInterest::Deadline => Ok(self
                .host
                .next_deadline()
                .map_or(self.maintenance_period, |deadline| {
                    let current = now();
                    if deadline > current {
                        Duration::from_nanos(deadline.as_nanos() - current.as_nanos())
                    } else {
                        Duration::ZERO
                    }
                })
                .min(self.maintenance_period.max(Duration::from_millis(1)))),
            HostDriveInterest::WakeOnly
            | HostDriveInterest::Terminated
            | HostDriveInterest::Faulted => Err(ChannelHostPort::protocol_violation(format!(
                "driver requested a timed wait for non-timed interest {interest:?}"
            ))),
        }?;
        let remaining = self
            .journal_stall_timeout_nanos
            .and_then(|timeout| self.host.journal_stall_remaining_nanos(now(), timeout));
        Ok(remaining.map_or(wait, |remaining| wait.min(Duration::from_nanos(remaining))))
    }

    fn wait_for_ingress_for(&mut self, wait: Duration) -> Result<(), HostAccessError> {
        if self.controller_disconnected {
            // A disconnected receiver returns immediately even for a positive
            // timeout. No producers remain, so park through maintenance instead
            // of spinning while the ordered shutdown waits for journal capacity.
            std::thread::park_timeout(wait);
            return Ok(());
        }
        match self.receiver.recv_timeout(wait) {
            Ok(message) => self.retain_waited_ingress(message)?,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                self.controller_disconnected = true;
            }
        }
        Ok(())
    }

    fn journal_retry_needed(&self) -> bool {
        self.host.core().journal_full_retry_needed()
    }

    fn update_journal_retry_deadline(&mut self, now: ManualInstant) -> Result<(), HostAccessError> {
        if !self.journal_retry_needed() {
            self.journal_retry_at = None;
        } else if self.journal_retry_at.is_none() {
            let deadline = u64::try_from(self.maintenance_period.as_nanos())
                .ok()
                .and_then(|period| now.as_nanos().checked_add(period))
                .ok_or_else(|| {
                    ChannelHostPort::protocol_violation(
                        "channel journal retry deadline exceeds the monotonic clock range",
                    )
                })?;
            self.journal_retry_at = Some(ManualInstant::from_nanos(deadline));
        }
        Ok(())
    }

    fn drive_due_boundary(&mut self, now: ManualInstant) -> Result<bool, ChannelDriveError> {
        if let Some(deadline) = self.journal_retry_at {
            if now < deadline {
                return Ok(false);
            }
            // Receipt polling releases the adapter's outstanding capacity before the
            // exact retained allocation is offered again. Ingress cannot accelerate
            // this maintenance cadence, even when a science deadline is overdue.
            let observed = if self.parked_host_captures.is_empty() {
                now
            } else {
                self.host.last_observed().unwrap_or(now)
            };
            self.host
                .drive_at(observed, NativeDriveTrigger::Maintenance)?;
            if self.journal_retry_needed() {
                self.host.retry_retained_journal()?;
            }
            self.journal_retry_at = None;
            return Ok(true);
        }

        if !self.parked_host_captures.is_empty()
            && matches!(
                self.host.drive_interest(),
                HostDriveInterest::ReadyNow
                    | HostDriveInterest::Deadline
                    | HostDriveInterest::Draining
            )
        {
            // Settle work already belonging to this boundary before adding new automatic
            // science credit. A full-speed host would otherwise create another journal batch
            // on every receipt poll and never expose its actual settled checkpoint cut.
            let observed = self.host.last_observed().unwrap_or(now);
            self.host
                .drive_at(observed, NativeDriveTrigger::Maintenance)?;
            return Ok(true);
        }

        let trigger = match self.host.drive_interest() {
            HostDriveInterest::ReadyNow => NativeDriveTrigger::Command,
            HostDriveInterest::Deadline => {
                if self
                    .host
                    .next_deadline()
                    .is_some_and(|deadline| now < deadline)
                {
                    return Ok(false);
                }
                NativeDriveTrigger::Deadline
            }
            HostDriveInterest::Draining => NativeDriveTrigger::Maintenance,
            HostDriveInterest::WakeOnly
            | HostDriveInterest::Terminated
            | HostDriveInterest::Faulted => return Ok(false),
        };
        self.host.drive_at(now, trigger)?;
        Ok(true)
    }

    /// Process at most the configured ingress budget, drive the host when due,
    /// and mirror all boards once.
    ///
    /// # Errors
    ///
    /// Returns [`ChannelDriveError`] when admission or the schedule fails.
    pub fn step(&mut self, now: ManualInstant) -> Result<ChannelStepReport, ChannelDriveError> {
        if self.handoff == HandoffState::Retired {
            self.refuse_retired_requests();
            return Ok(ChannelStepReport {
                admitted: 0,
                drove: false,
                interest: HostDriveInterest::Terminated,
            });
        }
        // Reject a regressing observation before ingress or a maintenance deadline can
        // change owner state or skip the native driver's clock validation.
        if let Some(previous) = self.host.last_observed()
            && now < previous
        {
            return Err(NativeScheduleError::ClockMovedBackwards {
                previous: previous.as_nanos(),
                observed: now.as_nanos(),
            }
            .into());
        }
        let admission_before = self.host.core().admission_cursor();
        if let Some(timeout) = self.journal_stall_timeout_nanos {
            self.host.observe_journal_stall(now, timeout)?;
        }
        // Release elapsed readers before new ingress competes for the same bounded lane.
        self.expire_parked_captures();
        self.drain_ingress();
        self.update_journal_retry_deadline(now)?;
        let drove = self.handoff != HandoffState::Retired && self.drive_due_boundary(now)?;
        // Newly created work is first observed on the next step. This supplied
        // time predates the drive: charging a new batch for that work could
        // expire it immediately after a slow science or synchronous adapter call.
        // Pending journal work already keeps the native maintenance cadence live.
        // A batch acknowledgement can seal the boundary outside a science drive, so
        // parked captures are retried on every step, not only after a tick.
        if self.handoff != HandoffState::Retired {
            self.service_parked_captures();
            self.service_parked_host_captures();
        }
        if self.handoff == HandoffState::Retired {
            self.refuse_retired_requests();
        }
        let needs_shutdown = self.controller_disconnected || self.monitor_requested_shutdown;
        if needs_shutdown
            && !self.shutdown_requested
            && self.handoff != HandoffState::Retired
            && !matches!(self.host.drive_interest(), HostDriveInterest::Faulted | HostDriveInterest::Terminated)
        {
            match self.host.request_shutdown() {
                Ok(_) => self.shutdown_requested = true,
                Err(HostAccessError::CommandAuthorityLookup {
                    failure:
                        crate::CommandAuthorityLookupFailure::Pending
                        | crate::CommandAuthorityLookupFailure::Busy
                        | crate::CommandAuthorityLookupFailure::Capacity { .. },
                    ..
                }) => {}
                Err(error) => return Err(error.into()),
            }
        }
        self.mirror_retained_statuses();
        self.mirror_protocol_events();
        self.update_journal_retry_deadline(now)?;
        let mut interest = if self.handoff == HandoffState::Retired {
            HostDriveInterest::Terminated
        } else if self.journal_retry_at.is_some()
            || (!self.parked_host_captures.is_empty()
                && matches!(
                    self.host.drive_interest(),
                    HostDriveInterest::ReadyNow | HostDriveInterest::Deadline
                ))
        {
            // Full captures deliberately hold the science clock. Its next deadline may
            // already be in the past; wait for ingress or the next maintenance poll.
            HostDriveInterest::Draining
        } else {
            self.host.drive_interest()
        };
        let retrying_submission = (needs_shutdown && !self.shutdown_requested)
            || self.capture_flush == CaptureFlush::Submitting
            || !self.parked_captures.is_empty()
            || !self.parked_host_captures.is_empty();
        let journal_watchdog_pending = self.journal_stall_timeout_nanos.is_some_and(|timeout| {
            self.host
                .journal_stall_remaining_nanos(now, timeout)
                .is_some()
        });
        if (retrying_submission || journal_watchdog_pending)
            && interest == HostDriveInterest::WakeOnly
        {
            interest = HostDriveInterest::Draining;
        }
        let admission_after = self.host.core().admission_cursor();
        let admitted = admission_after
            .get()
            .checked_sub(admission_before.get())
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| {
                ChannelHostPort::protocol_violation(
                    "channel host admission cursor regressed or exceeded platform usize",
                )
            })?;
        Ok(ChannelStepReport {
            admitted,
            drove,
            interest,
        })
    }

    /// Drive until the host lifecycle terminates or deliberate handoff retires this driver,
    /// and return exact accounting.
    ///
    /// Quiescent hosts park without a periodic timer. Retained
    /// [`crate::HostBlocker::JournalFull`] work is retried at the configured maintenance
    /// cadence, even though the runtime-neutral host requests an external wake.
    /// A full client disconnect converts into
    /// one ordered shutdown rather than abandoning the world. An error leaves
    /// this driver and its exact host state owned by the caller for an explicit
    /// [`Self::step`] recovery or a later run retry; retained client ports stay
    /// available for status inspection.
    ///
    /// # Errors
    ///
    /// Returns [`ChannelDriveError`] when a boundary cannot advance.
    pub fn run(
        &mut self,
        now: impl FnMut() -> ManualInstant,
    ) -> Result<ChannelRunReceipt, ChannelDriveError> {
        self.run_loop(now, None, |_| false)
    }

    /// Poll an external recording limit while running or paused. A true result
    /// requests the owner's ordinary journaled shutdown and latches the request
    /// across temporary command-authority backpressure. Clients may stay attached.
    ///
    /// # Errors
    ///
    /// Rejects a zero polling interval or an owner drive failure.
    pub fn run_with_shutdown_monitor(
        &mut self,
        now: impl FnMut() -> ManualInstant,
        interval: Duration,
        monitor: impl FnMut(u64) -> bool,
    ) -> Result<ChannelRunReceipt, ChannelDriveError> {
        if interval.is_zero() {
            return Err(ChannelHostPort::protocol_violation("zero shutdown monitor interval").into());
        }
        self.run_loop(now, Some(interval), monitor)
    }

    fn run_loop(
        &mut self,
        mut now: impl FnMut() -> ManualInstant,
        interval: Option<Duration>,
        mut monitor: impl FnMut(u64) -> bool,
    ) -> Result<ChannelRunReceipt, ChannelDriveError> {
        let mut checked_at = None::<Instant>;
        let mut drives = 0_u64;
        let mut commands_admitted = 0_u64;
        loop {
            if let Some(period) = interval
                && !self.monitor_requested_shutdown
                && checked_at.is_none_or(|previous| previous.elapsed() >= period)
            {
                checked_at = Some(Instant::now());
                self.monitor_requested_shutdown = monitor(self.host.core().world().tick().0);
            }
            let report = self.step(now())?;
            let monitor_wait = interval.zip(checked_at)
                .filter(|_| !self.monitor_requested_shutdown)
                .map(|(period, previous)| period.saturating_sub(previous.elapsed()));
            commands_admitted = commands_admitted.saturating_add(report.admitted as u64);
            drives = drives.saturating_add(u64::from(report.drove));
            match report.interest {
                HostDriveInterest::Terminated => {
                    return Ok(ChannelRunReceipt {
                        outcome: if self.handoff == HandoffState::Retired {
                            ChannelRunOutcome::HandedOff
                        } else if self.controller_disconnected {
                            ChannelRunOutcome::ControllerDisconnected
                        } else {
                            ChannelRunOutcome::Stopped
                        },
                        commands_admitted,
                        drives,
                    });
                }
                HostDriveInterest::Faulted => {
                    return Ok(ChannelRunReceipt {
                        outcome: ChannelRunOutcome::Faulted,
                        commands_admitted,
                        drives,
                    });
                }
                HostDriveInterest::WakeOnly => {
                    if let Some(remaining) = monitor_wait {
                        self.wait_for_ingress_for(remaining)?;
                    } else {
                        // An unmonitored quiescent owner parks until ingress arrives.
                        match self.receiver.recv() {
                            Ok(message) => self.retain_waited_ingress(message)?,
                            Err(_) => self.controller_disconnected = true,
                        }
                    }
                }
                HostDriveInterest::Draining
                | HostDriveInterest::ReadyNow
                | HostDriveInterest::Deadline => {
                    let wait = self.timed_ingress_wait(report.interest, &mut now)?;
                    self.wait_for_ingress_for(monitor_wait.map_or(wait, |remaining| remaining.min(wait)))?;
                }
            }
        }
    }

    /// Immutable access to the driver-owned host.
    #[must_use]
    pub const fn host(&self) -> &FixedDeadlineHost {
        &self.host
    }

    /// Mutable access to the driver-owned host.
    pub const fn host_mut(&mut self) -> &mut FixedDeadlineHost {
        &mut self.host
    }

    /// Retry the exact retained journal allocation once.
    pub fn retry_retained_journal(
        &mut self,
    ) -> Result<Option<crate::JournalAdmission>, HostAccessError> {
        self.host.retry_retained_journal()
    }

    /// Consume the driver and return the retained owner-pinned host.
    #[must_use]
    pub fn into_host(self) -> FixedDeadlineHost {
        self.host
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ApplicationState, CommandAuthorityLookup, CommandAuthorityMode, CommandAuthorityReader,
        CommandClaimPolicy, HostBlocker, HostCommand, HostCore, HostCoreOptions, HostLifecycle,
        JournalAdmission, JournalBatch, JournalPort, JournalReceipt, PlaybackSnapshot,
        RejectionReason, ShutdownCommitRequirement, VolatileJournal,
    };
    use scriptbots_core::ScriptBotsConfig;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::Mutex;

    fn test_host(paused: bool) -> FixedDeadlineHost {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("deterministic test world");
        let options = HostCoreOptions {
            initial_playback: PlaybackSnapshot {
                paused,
                ..PlaybackSnapshot::default()
            },
            tick_period_nanos: 1_000_000_000,
            snapshot_interval_ticks: 1,
            ..HostCoreOptions::default()
        };
        let core = HostCore::new(HostSessionId::new(7), world, options).expect("host core builds");
        FixedDeadlineHost::new(core)
    }

    fn fast_options() -> ChannelHostOptions {
        ChannelHostOptions {
            submit_deadline: Duration::from_millis(500),
            maintenance_period: Duration::from_millis(2),
            ..ChannelHostOptions::default()
        }
    }

    fn paused_query_driver_with_agent() -> (ChannelHostDriver, ChannelHostPort) {
        let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            rng_seed: Some(0x614),
            persistence_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .unwrap();
        let core = HostCore::new(
            HostSessionId::new(0x614),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                ..HostCoreOptions::default()
            },
        )
        .unwrap();
        let (mut driver, port) =
            ChannelHostDriver::new(FixedDeadlineHost::new(core), fast_options()).unwrap();
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        (driver, port)
    }

    #[test]
    fn monitored_paused_owner_stops_with_its_frontend_still_attached() {
        let (mut driver, port) = paused_query_driver_with_agent();
        let mut samples = 0;
        let receipt = driver.run_with_shutdown_monitor(
            || ManualInstant::from_nanos(0),
            Duration::from_millis(2),
            |tick| {
                assert_eq!(tick, 0);
                samples += 1;
                samples == 2
            },
        ).expect("monitor wakes the paused owner and drains shutdown");
        assert_eq!(samples, 2);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
        assert_eq!(port.snapshot_hub().latest().lifecycle, HostLifecycle::Stopped);
        assert!(driver.host().core().shutdown_command_status().is_some());
    }

    #[test]
    fn completed_fault_full_batches_finish_through_the_channel_run_loop() {
        use crate::host_core::fault_retry_fixture::{self, Outcome};

        const MAINTENANCE: u64 = 1_000;
        for interval in [0, 1, 7] {
            for outcome in [Outcome::Durable, Outcome::Failed, Outcome::Closed] {
                let clock = Rc::new(Cell::new(0_u64));
                let observed = Rc::clone(&clock);
                let (core, state) =
                    fault_retry_fixture::host(interval, outcome, Box::new(move || observed.get()));
                let (mut driver, port) = ChannelHostDriver::new(
                    FixedDeadlineHost::new(core),
                    ChannelHostOptions {
                        maintenance_period: Duration::from_nanos(MAINTENANCE),
                        ..fast_options()
                    },
                )
                .unwrap();
                let admissions = [
                    queue_command(&port, 1, HostCommand::Step),
                    queue_command(&port, 2, HostCommand::Step),
                    queue_command(&port, 3, HostCommand::Pause),
                ];
                let result = driver
                    .run(|| {
                        let now = clock.get() + MAINTENANCE;
                        clock.set(now);
                        ManualInstant::from_nanos(now)
                    })
                    .unwrap();
                assert_eq!(result.outcome, ChannelRunOutcome::Faulted);
                for admission in admissions {
                    assert!(admission.try_recv().unwrap().is_ok());
                }
                fault_retry_fixture::assert_finished(
                    driver.host().core(),
                    &state.borrow(),
                    interval,
                    outcome,
                    MAINTENANCE,
                );
            }
        }
    }

    #[test]
    fn expired_inspection_is_a_timeout_not_a_protocol_violation() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("inspection transport");
        let (reply, result) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::AgentInspection {
            uid: AgentUid(1),
            max_contributors: None,
            genome_offset: 0,
            include_genome: true,
            expires_at: Instant::now(),
            reply,
        });
        assert!(matches!(
            result.recv().unwrap(),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            port.inspect_agent(AgentUid(1), MAX_INSPECTOR_CONTRIBUTORS + 1),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            port.inspect_agent_for_hud_before(AgentUid(1), Instant::now()),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        for invalid in [1, usize::MAX] {
            assert!(matches!(
                port.inspect_agent_for_hud_page_before(
                    AgentUid(1),
                    invalid,
                    Instant::now() + Duration::from_secs(1)
                ),
                Err(HostAccessError::ProtocolViolation { .. })
            ));
        }
        let (_stalled_driver, stalled_port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                ingress_capacity: 1,
                submit_deadline: Duration::from_millis(25),
                ..fast_options()
            },
        )
        .expect("stalled inspection transport");
        assert!(stalled_port.sender.try_send(IngressMessage::Wake).is_ok());
        assert!(matches!(
            stalled_port
                .inspect_agent_for_hud_before(AgentUid(1), Instant::now() + Duration::from_secs(1)),
            Err(HostAccessError::OwnerReadTimeout)
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn owner_inspections_preserve_source_fields_and_scientific_digest() {
        let (ready, receive) = std::sync::mpsc::sync_channel(1);
        let owner = std::thread::spawn(move || {
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(0x5eed_cafe),
                persistence_interval: 0,
                ..ScriptBotsConfig::default()
            })
            .expect("inspection world");
            let id = world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .expect("living inspector subject");
            world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .expect("neighbor for sensor explanation");
            world
                .try_update_agent_runtime(id, |runtime| {
                    runtime.energy = 0.73;
                    runtime.food_delta = -0.12;
                    runtime.herbivore_tendency = 0.83;
                    runtime.temperature_preference = 0.61;
                    runtime.sound_output = 0.37;
                    runtime.sound_multiplier = 1.42;
                    runtime.give_intent = 0.27;
                    runtime.spiked = true;
                    runtime.combat.spike_attacker = true;
                    runtime.combat.was_spiked_by_herbivore = true;
                    runtime.indicator.intensity = 0.64;
                    runtime.indicator.color = [0.2, 0.4, 0.6];
                })
                .expect("set inspector values");
            let uid = world.agent_uid(id).expect("subject UID");
            let expected = serde_json::to_value(world.agent_debug_view(AgentDebugQuery::default()))
                .expect("expected owner rows");
            let expected_digests = (
                world
                    .characterization_digest_v0()
                    .expect("physical digest before transfer"),
                world
                    .world_digest_v1()
                    .expect("scientific digest before transfer"),
            );
            let core = HostCore::new(
                HostSessionId::new(19),
                world,
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
            )
            .expect("inspection owner");
            let (mut driver, port) =
                ChannelHostDriver::new(FixedDeadlineHost::new(core), ChannelHostOptions::default())
                    .expect("inspection transport");
            ready
                .send((port, uid, expected, expected_digests))
                .expect("publish transport");
            driver
                .run(|| ManualInstant::from_nanos(0))
                .expect("inspection owner exit")
        });
        let (mut port, uid, expected, expected_digests) = receive.recv().expect("owner ready");
        let snapshot = port.snapshot_hub().latest();
        let before = port.scientific_digest_v1().expect("digest before reads");
        let detail = port
            .inspect_agent_before(uid, 0, Instant::now() + Duration::from_secs(1))
            .expect("owner detail")
            .expect("living subject");
        assert_eq!(detail.uid, uid);
        assert!(detail.source.matches_snapshot(&snapshot));
        assert!(detail.sensor_attribution.is_some());
        let hud = port
            .inspect_agent_for_hud_before(uid, Instant::now() + Duration::from_secs(1))
            .expect("HUD detail")
            .expect("living HUD subject");
        assert!(hud.sensor_attribution.is_none());
        assert_eq!(hud.uid, detail.uid);
        assert_eq!(hud.source, detail.source);
        assert_eq!(hud.life, detail.life);
        assert_eq!(hud.physiology, detail.physiology);
        assert_eq!(hud.sensors, detail.sensors);
        assert_eq!(hud.outputs, detail.outputs);
        assert_eq!(hud.brain_bound, detail.brain_bound);
        assert_eq!(hud.brain_descriptor, detail.brain_descriptor);
        assert_eq!(hud.eye_direction, detail.eye_direction);
        assert_eq!(hud.eye_fov, detail.eye_fov);
        let basic = port
            .inspect_agent_basic_before(uid, Instant::now() + Duration::from_secs(1))
            .expect("bounded browser detail")
            .expect("living browser subject");
        assert!(basic.genome_browser.is_none());
        assert!(basic.sensor_attribution.is_none());
        assert_eq!(basic.source, detail.source);
        assert_eq!(basic.epoch, snapshot.world.epoch);
        assert_eq!(basic.physiology, detail.physiology);
        assert_eq!(basic.sensors, detail.sensors);
        assert_eq!(basic.outputs, detail.outputs);
        assert_eq!(basic.health, snapshot.world.agents[0].health);
        assert_eq!(basic.age, snapshot.world.agents[0].age);
        assert_eq!(basic.generation, snapshot.world.agents[0].generation.0);
        let (missing_epoch, missing) = port
            .inspect_agent_basic_with_epoch_before(
                AgentUid(u64::MAX),
                Instant::now() + Duration::from_secs(1),
            )
            .expect("missing subject retains its owner source");
        assert_eq!(missing_epoch, snapshot.world.epoch);
        assert!(missing.is_none());
        let physiology = detail.physiology;
        assert_eq!(physiology.energy, 0.73);
        assert_eq!(physiology.food_delta, -0.12);
        assert_eq!(physiology.herbivore_tendency, 0.83);
        assert_eq!(physiology.temperature_preference, 0.61);
        assert_eq!(physiology.sound_output, 0.37);
        assert_eq!(physiology.sound_multiplier, 1.42);
        assert_eq!(physiology.give_intent, 0.27);
        assert!(physiology.spiked);
        assert!(physiology.combat.spike_attacker);
        assert!(physiology.combat.was_spiked_by_herbivore);
        assert!(!physiology.combat.spike_victim);
        assert_eq!(physiology.indicator.intensity, 0.64);
        assert_eq!(physiology.indicator.color, [0.2, 0.4, 0.6]);
        assert_eq!(
            serde_json::to_value(
                port.debug_agents(AgentDebugQuery::default())
                    .expect("owner rows")
            )
            .expect("rows JSON"),
            expected
        );
        assert!(
            port.inspect_agent(AgentUid(u64::MAX), 0)
                .expect("missing UID query")
                .is_none()
        );
        assert!(
            port.debug_agents(AgentDebugQuery {
                limit: Some(0),
                ..AgentDebugQuery::default()
            })
            .expect("empty limit")
            .is_empty()
        );
        let projection = inspect_unbound_brain(&port, uid);
        assert!(projection.source.matches_snapshot(&snapshot));
        assert_eq!(
            port.scientific_digest_v1().expect("digest after reads"),
            before
        );
        assert_eq!(port.snapshot_hub().latest().revision, snapshot.revision);
        assert_eq!(
            port.world_digests().expect("atomic owner digests"),
            expected_digests
        );
        let checkpoint = port.capture_checkpoint_v1().expect("checkpoint from owner");
        assert_eq!(checkpoint.tick().0, 0);
        let encoded = checkpoint.encode().expect("encode checkpoint");
        let decoded =
            scriptbots_core::WorldCheckpointV1::decode(&encoded).expect("decode checkpoint");
        assert_eq!(decoded.tick().0, 0);
        assert_eq!(decoded.source_digest(), checkpoint.source_digest());
        let step_id = CommandId::new(1);
        port.submit(CommandEnvelope::new(step_id, HostCommand::Step))
            .expect("step admission");
        let step = wait_resolved(&mut port, step_id);
        assert!(matches!(step.application(), ApplicationState::Applied(_)));
        let advanced = port.world_digests().expect("digests after science");
        assert_ne!(advanced.0, expected_digests.0);
        assert_ne!(advanced.1, expected_digests.1);
        assert_eq!(advanced.0.tick, advanced.1.tick);
        drop(port);
        assert_eq!(
            owner.join().expect("owner joined").outcome,
            ChannelRunOutcome::ControllerDisconnected
        );
    }

    fn inspect_unbound_brain(port: &ChannelHostPort, uid: AgentUid) -> BrainProjection {
        port.project_brain(&BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(1),
            crate::ProjectionRequestRevision::new(1),
            uid,
        ))
        .expect("unbound brain remains an explicit inspection result")
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "real channel ingress refuses every debug query shape after partial sensing"
    )]
    fn debug_queries_refuse_partial_science_after_sensing_failure() {
        struct FailingSenseProvider;
        impl scriptbots_core::sense_fixed::SenseProvider for FailingSenseProvider {
            fn compute_accumulators(
                &mut self,
                _world: &scriptbots_core::WorldState,
                _handles: &[scriptbots_core::AgentId],
            ) -> Result<
                Vec<scriptbots_core::sense_fixed::SenseAccum>,
                scriptbots_core::sense_fixed::SenseProviderError,
            > {
                Err(scriptbots_core::sense_fixed::SenseProviderError::Execution(
                    "debug query sensing failure".to_owned(),
                ))
            }
        }

        let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            rng_seed: Some(0x5e47),
            persistence_interval: 0,
            aging_tick_interval: 1,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .unwrap();
        world.set_sense_provider(Box::new(FailingSenseProvider));
        let core = HostCore::new(
            HostSessionId::new(0x5e47),
            world,
            HostCoreOptions {
                tick_period_nanos: 1,
                initial_playback: PlaybackSnapshot {
                    paused: false,
                    ..PlaybackSnapshot::default()
                },
                ..HostCoreOptions::default()
            },
        )
        .unwrap();
        let (mut driver, port) =
            ChannelHostDriver::new(FixedDeadlineHost::new(core), fast_options()).unwrap();
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        let completed = port.snapshot_hub().latest();
        driver.step(ManualInstant::from_nanos(1)).unwrap();
        let core = driver.host().core();
        let fault = core.world().scientific_fault().cloned().unwrap();
        assert_eq!(core.latest_snapshot().world, completed.world);
        assert_eq!(
            core.world().agent_debug_view(AgentDebugQuery::default())[0].age,
            completed.world.agents[0].age + 1,
            "live debug rows really contain an incomplete aging stage"
        );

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
            let (reply, result) = std::sync::mpsc::channel();
            assert!(
                port.sender
                    .try_send(IngressMessage::DebugAgents {
                        query,
                        expires_at: Instant::now() + Duration::from_secs(1),
                        reply,
                    })
                    .is_ok()
            );
            driver.step(ManualInstant::from_nanos(2)).unwrap();
            assert!(matches!(
                result.try_recv().unwrap(),
                Err(HostAccessError::ScientificState(error)) if error == fault
            ));
        }
        assert_eq!(
            driver.host().core().latest_snapshot().world,
            completed.world
        );
    }

    #[test]
    fn oversized_owner_queries_are_rejected_before_ingress_and_disconnect_is_typed() {
        let (driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("query host");
        assert!(
            port.inspect_agent(AgentUid(1), MAX_INSPECTOR_CONTRIBUTORS + 1)
                .is_err()
        );
        let mut request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(1),
            crate::ProjectionRequestRevision::new(1),
            AgentUid(1),
        );
        request
            .targets
            .resize(scriptbots_core::ACTIVATION_CAPTURE_BUDGET + 1, AgentUid(1));
        assert!(port.project_brain(&request).is_err());
        assert!(
            port.debug_agents(AgentDebugQuery {
                ids: Some(vec![1; DEFAULT_CHANNEL_BOARD_CAPACITY + 1]),
                ..AgentDebugQuery::default()
            })
            .is_err()
        );
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        drop(driver);
        assert!(matches!(
            port.scientific_digest_v1(),
            Err(HostAccessError::Disconnected)
        ));
    }

    fn bounded_journal_driver() -> (ChannelHostDriver, ChannelHostPort) {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("deterministic bounded-journal world");
        let core = HostCore::with_journal(
            HostSessionId::new(83),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                tick_period_nanos: 10,
                ..HostCoreOptions::default()
            },
            Box::new(VolatileJournal::with_capacity(1)),
        )
        .expect("real capacity-one volatile journal");
        ChannelHostDriver::new(
            FixedDeadlineHost::new(core),
            ChannelHostOptions {
                maintenance_period: Duration::from_nanos(100),
                ..fast_options()
            },
        )
        .expect("bounded-journal channel driver")
    }

    fn queue_command(port: &ChannelHostPort, id: u128, command: HostCommand) -> AdmissionReceipt {
        let (reply, receipt) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::Command {
                    envelope: CommandEnvelope::new(CommandId::new(id), command),
                    reply,
                })
                .is_ok(),
            "test command must enter the actual bounded ingress"
        );
        receipt
    }

    fn fill_bounded_journal(
        driver: &mut ChannelHostDriver,
        port: &ChannelHostPort,
    ) -> Arc<JournalBatch> {
        let pause = queue_command(port, 1, HostCommand::Pause);
        let step = queue_command(port, 2, HostCommand::Step);
        let report = driver
            .step(ManualInstant::from_nanos(0))
            .expect("initial drive");
        assert_eq!(report.admitted, 2);
        assert!(report.drove);
        assert_eq!(report.interest, HostDriveInterest::Draining);
        for receipt in [pause, step] {
            let admitted = receipt.try_recv().expect("owner reply").expect("admission");
            assert!(matches!(admitted.application(), ApplicationState::Admitted));
        }
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert!(matches!(
            driver.host().core().health().blocker(),
            Some(HostBlocker::JournalFull { capacity: 1, .. })
        ));
        driver
            .host()
            .core()
            .pending_journal_batch()
            .expect("exact retained step batch")
    }

    fn queue_host_capture(
        port: &ChannelHostPort,
        handoff: bool,
        deadline: Instant,
    ) -> Receiver<Result<HostCheckpointV1, HostCheckpointError>> {
        let (reply, receipt) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::CaptureHostCheckpoint {
                    request: HostCaptureRequest {
                        reply,
                        deadline,
                        handoff,
                        delivery_fence: Arc::new(Mutex::new(())),
                    },
                })
                .is_ok(),
            "checkpoint intent must enter the actual bounded ingress"
        );
        receipt
    }

    fn queue_science_capture(
        port: &ChannelHostPort,
        deadline: Instant,
    ) -> Receiver<Result<WorldCheckpointCut, HostAccessError>> {
        let (reply, receipt) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::CaptureCheckpoint {
                    request: ScienceCaptureRequest { reply, deadline },
                })
                .is_ok(),
            "science capture must enter the actual bounded ingress"
        );
        receipt
    }

    fn partial_cadence_capture_driver() -> (ChannelHostDriver, ChannelHostPort) {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 3,
            ..ScriptBotsConfig::default()
        })
        .expect("partial-cadence world");
        let core = HostCore::with_journal(
            HostSessionId::new(94),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                tick_period_nanos: 10,
                snapshot_interval_ticks: 1,
                ..HostCoreOptions::default()
            },
            Box::new(VolatileJournal::with_capacity(1)),
        )
        .expect("actual capacity-one journal");
        let mut host = FixedDeadlineHost::new(core);
        for (id, command) in [(98, HostCommand::Pause), (99, HostCommand::Step)] {
            host.submit(CommandEnvelope::new(CommandId::new(id), command))
                .expect("prepare journal pressure");
        }
        let (mut driver, port) = ChannelHostDriver::new(
            host,
            ChannelHostOptions {
                ingress_capacity: 1,
                maintenance_period: Duration::from_nanos(100),
                ..fast_options()
            },
        )
        .expect("capacity-one science capture lane");
        driver
            .step(ManualInstant::from_nanos(0))
            .expect("real partial persistence and journal pressure");
        assert!(matches!(
            driver.host().core().health().blocker(),
            Some(HostBlocker::JournalFull { .. })
        ));
        assert!(matches!(
            driver.host().core().capture_checkpoint_cut(),
            Err(
                scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                    | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
            )
        ));
        (driver, port)
    }

    #[test]
    fn expired_science_capture_refuses_even_when_the_world_is_quiescent() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("quiescent owner");
        let before = driver
            .host()
            .core()
            .capture_checkpoint_cut()
            .expect("the actual world is already capturable");
        let expired = queue_science_capture(&port, Instant::now());
        driver
            .step(ManualInstant::from_nanos(0))
            .expect("consume expired ingress");
        assert!(matches!(
            expired.try_recv().expect("expired read disposition"),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(driver.parked_captures.is_empty());
        let after = driver.host().core().capture_checkpoint_cut().unwrap();
        assert_eq!(
            after.checkpoint.source_digest(),
            before.checkpoint.source_digest()
        );
        assert_eq!(after.scientific_revision, before.scientific_revision);
        assert_eq!(after.config_revision, before.config_revision);
    }

    #[test]
    fn science_capture_overflow_preserves_the_original_eventual_cut() {
        let (mut driver, port) = partial_cadence_capture_driver();
        let before = driver
            .host()
            .core()
            .scientific_digest_v1()
            .expect("science before waiting readers");
        let snapshot = driver.host().core().latest_snapshot();
        let pending = queue_science_capture(&port, Instant::now() + Duration::from_secs(30));
        driver
            .step(ManualInstant::from_nanos(1))
            .expect("park the first science capture");
        assert_eq!(driver.parked_captures.len(), 1);
        for now in 2..10 {
            let overflow = queue_science_capture(&port, Instant::now() + Duration::from_secs(30));
            driver
                .step(ManualInstant::from_nanos(now))
                .expect("bounded refusal while the actual journal remains full");
            assert!(matches!(
                overflow.try_recv().expect("explicit capacity refusal"),
                Err(HostAccessError::ProtocolViolation { message })
                    if message == "bounded science checkpoint request capacity exhausted"
            ));
            assert_eq!(driver.parked_captures.len(), 1);
            assert!(matches!(
                pending.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));
        }
        for now in 100..104 {
            driver
                .step(ManualInstant::from_nanos(now))
                .expect("settle the real journal and partial persistence tail");
        }
        let cut = pending
            .try_recv()
            .expect("original reply survived the overflow")
            .expect("eventual science boundary");
        assert_eq!(cut.checkpoint.tick(), scriptbots_core::Tick(1));
        assert_eq!(cut.checkpoint.source_digest(), &before);
        assert_eq!(cut.session_id, port.session_id());
        assert_eq!(cut.scientific_revision, snapshot.revisions.scientific);
        assert_eq!(cut.config_revision, snapshot.revisions.config);
        assert_eq!(cut.persistence_interval, 3);
        assert!(driver.parked_captures.is_empty());
        assert_eq!(driver.host().core().scientific_digest_v1().unwrap(), before);
    }

    #[test]
    fn expired_parked_science_capture_releases_capacity_before_new_ingress() {
        let (mut driver, port) = partial_cadence_capture_driver();
        let expired = queue_science_capture(&port, Instant::now() + Duration::from_secs(30));
        driver
            .step(ManualInstant::from_nanos(1))
            .expect("park the first reader");
        assert_eq!(driver.parked_captures.len(), 1);
        // Advance only the retained wall-clock budget, without sleeping or driving science.
        driver.parked_captures[0].deadline = Instant::now();
        let admission = driver.host().core().admission_cursor();
        let replacement = queue_science_capture(&port, Instant::now() + Duration::from_secs(30));
        driver
            .step(ManualInstant::from_nanos(2))
            .expect("expire the old reader before admitting the replacement");
        assert!(matches!(
            expired
                .try_recv()
                .expect("expired reader receives its disposition"),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            replacement.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        assert_eq!(driver.parked_captures.len(), 1);
        assert_eq!(driver.host().core().admission_cursor(), admission);
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        for now in 100..104 {
            driver
                .step(ManualInstant::from_nanos(now))
                .expect("settle the remaining live capture");
        }
        let cut = replacement
            .try_recv()
            .expect("replacement reply retained")
            .expect("replacement observes the settled cut");
        assert_eq!(cut.checkpoint.tick(), scriptbots_core::Tick(1));
        assert!(driver.parked_captures.is_empty());
    }

    #[test]
    fn timed_out_public_science_reads_cannot_later_request_a_persistence_flush() {
        let (mut driver, port) = partial_cadence_capture_driver();
        for now in [100, 101] {
            driver
                .step(ManualInstant::from_nanos(now))
                .expect("settle only the preceding journal work");
        }
        assert_eq!(driver.host().drive_interest(), HostDriveInterest::WakeOnly);
        assert!(matches!(
            driver.host().core().capture_checkpoint_cut(),
            Err(scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. })
        ));
        let before_admission = driver.host().core().admission_cursor();
        let before = driver.host().core().scientific_digest_v1().unwrap();
        let mut waiting = port;
        waiting.submit_deadline = Duration::from_millis(10);
        for (now, with_provenance) in [(102, false), (103, true)] {
            let result = if with_provenance {
                waiting.capture_checkpoint_cut().map(|_| ())
            } else {
                waiting.capture_checkpoint_v1().map(|_| ())
            };
            assert!(matches!(result, Err(HostAccessError::OwnerReadTimeout)));
            driver
                .step(ManualInstant::from_nanos(now))
                .expect("discard the expired actual ingress request");
            assert!(driver.parked_captures.is_empty());
            assert_eq!(driver.capture_flush, CaptureFlush::Idle);
            assert_eq!(driver.host().core().admission_cursor(), before_admission);
            assert_eq!(driver.host().drive_interest(), HostDriveInterest::WakeOnly);
            assert_eq!(driver.host().core().scientific_digest_v1().unwrap(), before);
        }
        waiting.caller_deadline = Some(Instant::now());
        assert!(matches!(
            waiting.capture_checkpoint_cut(),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "One continuous capture and continuation verifies the same journal boundary."
    )]
    fn full_host_capture_settles_running_journal_before_new_automatic_science() {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("running capture world");
        let core = HostCore::new(
            HostSessionId::new(91),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                tick_period_nanos: 1,
                snapshot_interval_ticks: 1,
                ..HostCoreOptions::default()
            },
        )
        .expect("full-speed owner with actual volatile journal");
        let (mut driver, port) =
            ChannelHostDriver::new(FixedDeadlineHost::new(core), fast_options())
                .expect("running capture channel");
        let resume = queue_command(&port, 91, HostCommand::Resume);
        let capture = queue_host_capture(&port, false, Instant::now() + Duration::from_secs(5));
        let first = driver
            .step(ManualInstant::from_nanos(10))
            .expect("admit and apply the preceding resume");
        assert_eq!(first.admitted, 1);
        resume
            .try_recv()
            .expect("resume reply")
            .expect("resume admitted");
        assert_eq!(driver.host().drive_interest(), HostDriveInterest::Deadline);
        assert_eq!(first.interest, HostDriveInterest::Draining);
        assert_eq!(
            driver
                .timed_ingress_wait(first.interest, &mut || ManualInstant::from_nanos(1_000_000))
                .expect("wait while automatic time is held"),
            driver.maintenance_period
        );
        assert!(!driver.host().core().latest_snapshot().playback.paused);
        assert!(matches!(
            driver.host().core().capture_host_checkpoint_v1(),
            Err(HostCheckpointError::Busy {
                reason: crate::HostCheckpointBusy::Journal,
            })
        ));
        assert!(matches!(
            capture.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        let pending_tick = driver.host().core().world_tick();
        let pending_admission = driver.host().core().admission_cursor();
        let pending_snapshot = driver.host().core().latest_snapshot();
        let pending_retry = driver.journal_retry_at;
        assert!(matches!(
            driver.step(ManualInstant::from_nanos(9)),
            Err(ChannelDriveError::Schedule(
                NativeScheduleError::ClockMovedBackwards { .. }
            ))
        ));
        assert_eq!(driver.host().core().world_tick(), pending_tick);
        assert_eq!(driver.host().core().admission_cursor(), pending_admission);
        assert!(Arc::ptr_eq(
            &pending_snapshot,
            &driver.host().core().latest_snapshot()
        ));
        assert!(matches!(
            driver.host().core().capture_host_checkpoint_v1(),
            Err(HostCheckpointError::Busy {
                reason: crate::HostCheckpointBusy::Journal,
            })
        ));
        assert_eq!(driver.journal_retry_at, pending_retry);
        assert_eq!(
            driver.host().last_observed(),
            Some(ManualInstant::from_nanos(10))
        );
        assert!(matches!(
            capture.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        let settled = driver
            .step(ManualInstant::from_nanos(1_000_000))
            .expect("poll the real receipt without new automatic credit");
        assert!(settled.drove);
        let checkpoint = capture
            .try_recv()
            .expect("settled checkpoint reply")
            .expect("actual full-host capture");
        assert_eq!(checkpoint.tick(), pending_tick);
        assert_eq!(driver.host().core().world_tick(), pending_tick);
        assert_eq!(checkpoint.session_id(), HostSessionId::new(91));
        let decoded = HostCheckpointV1::decode(&checkpoint.encode().expect("full encoding"))
            .expect("independent host decoding");
        assert!(!decoded.playback().paused);
        assert_eq!(decoded.journal_cut(), checkpoint.journal_cut());
        assert_eq!(decoded.world_checkpoint().tick(), pending_tick);
        assert_ne!(driver.handoff, HandoffState::Retired);
        let before = driver.host().core().admission_cursor();
        driver
            .step(ManualInstant::from_nanos(1_000_001))
            .expect("ordinary running cadence resumes");
        assert!(driver.host().core().world_tick() > pending_tick);
        assert_eq!(driver.host().core().admission_cursor(), before);
    }

    #[test]
    fn full_host_capture_flushes_actual_paused_partial_persistence_without_shutdown() {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 3,
            ..ScriptBotsConfig::default()
        })
        .expect("partial-cadence world");
        let core = HostCore::new(
            HostSessionId::new(92),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                snapshot_interval_ticks: 1,
                ..HostCoreOptions::default()
            },
        )
        .expect("paused cadence owner");
        let (mut driver, port) =
            ChannelHostDriver::new(FixedDeadlineHost::new(core), fast_options())
                .expect("paused capture channel");
        let step = queue_command(&port, 92, HostCommand::Step);
        driver
            .step(ManualInstant::from_nanos(0))
            .expect("one partial cadence tick");
        step.try_recv().expect("step reply").expect("step admitted");
        driver
            .step(ManualInstant::from_nanos(1))
            .expect("actual step journal receipt");
        assert!(matches!(
            driver.host().core().capture_host_checkpoint_v1(),
            Err(HostCheckpointError::World(
                scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                    | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
            ))
        ));
        let before_digest = driver
            .host()
            .core()
            .scientific_digest_v1()
            .expect("science before flush");
        let before_admission = driver.host().core().admission_cursor();
        let capture = queue_host_capture(&port, false, Instant::now() + Duration::from_secs(5));
        let flush = driver
            .step(ManualInstant::from_nanos(2))
            .expect("capture requests actual FlushPersistence");
        assert_eq!(flush.admitted, 1);
        assert!(matches!(
            capture.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        driver
            .step(ManualInstant::from_nanos(3))
            .expect("actual flush journal commitment");
        let checkpoint = capture
            .try_recv()
            .expect("full flushed capture reply")
            .expect("settled paused host checkpoint");
        assert_eq!(checkpoint.tick(), scriptbots_core::Tick(1));
        assert_eq!(
            checkpoint.persistence_last_admitted_tick(),
            Some(checkpoint.tick())
        );
        assert_eq!(
            driver.host().core().admission_cursor().get(),
            before_admission.get() + 1
        );
        assert_eq!(
            driver
                .host()
                .core()
                .scientific_digest_v1()
                .expect("science after flush"),
            before_digest
        );
        assert_eq!(
            driver.host().core().latest_snapshot().lifecycle,
            HostLifecycle::Running
        );
        assert!(driver.host().core().shutdown_command_status().is_none());
        assert_ne!(driver.handoff, HandoffState::Retired);
    }

    #[test]
    fn running_host_capture_and_handoff_share_one_flush_at_a_partial_persistence_tick() {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 3,
            ..ScriptBotsConfig::default()
        })
        .expect("partial-cadence world");
        let core = HostCore::new(
            HostSessionId::new(92),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                tick_period_nanos: 1,
                ..HostCoreOptions::default()
            },
        )
        .expect("owner");
        let (mut driver, port) =
            ChannelHostDriver::new(FixedDeadlineHost::new(core), fast_options()).expect("channel");
        let step = queue_command(&port, 1, HostCommand::Step);
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        step.try_recv().unwrap().unwrap();
        driver.step(ManualInstant::from_nanos(1)).unwrap();
        assert!(matches!(
            driver.host().core().capture_host_checkpoint_v1(),
            Err(HostCheckpointError::World(
                scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                    | scriptbots_core::WorldCheckpointError::PersistenceBoundary { .. }
            ))
        ));
        let digest = driver.host().core().scientific_digest_v1().unwrap();
        let before = driver.host().core().admission_cursor();
        let resume = queue_command(&port, 2, HostCommand::Resume);
        let deadline = Instant::now() + Duration::from_secs(5);
        let read = queue_host_capture(&port, false, deadline);
        let handoff = queue_host_capture(&port, true, deadline);
        for now in [2, 100, 200, 300, 400] {
            driver.step(ManualInstant::from_nanos(now)).unwrap();
        }
        resume.try_recv().unwrap().unwrap();
        let captured = read.try_recv().expect("reader received the cut").unwrap();
        let retired = handoff
            .try_recv()
            .expect("owner handoff completed")
            .unwrap();
        assert_eq!(captured.encode().unwrap(), retired.encode().unwrap());
        assert_eq!(retired.tick(), scriptbots_core::Tick(1));
        assert_eq!(
            retired.persistence_last_admitted_tick(),
            Some(retired.tick())
        );
        assert_eq!(retired.world_checkpoint().source_digest(), &digest);
        assert!(!retired.playback().paused);
        // Resume and the single shared flush are the only new admissions.
        assert_eq!(
            driver.host().core().admission_cursor().get(),
            before.get() + 2
        );
        assert_eq!(driver.handoff, HandoffState::Retired);
        assert!(driver.host().core().shutdown_command_status().is_none());
    }

    #[test]
    fn deliberate_handoff_refuses_later_queued_commands_without_new_sequences() {
        let (mut driver, mut port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("handoff channel");
        let step = queue_command(&port, 93, HostCommand::Step);
        let capture = queue_host_capture(&port, true, Instant::now() + Duration::from_secs(5));
        let later = queue_command(&port, 94, HostCommand::Step);
        let first = driver
            .step(ManualInstant::from_nanos(0))
            .expect("handoff settles earlier work only");
        assert_eq!(first.admitted, 1);
        step.try_recv()
            .expect("earlier reply")
            .expect("earlier admission");
        assert!(matches!(
            later.try_recv().expect("later queue refusal"),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert_eq!(driver.handoff, HandoffState::Capturing);
        assert!(matches!(
            port.submit(CommandEnvelope::new(CommandId::new(95), HostCommand::Step)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        let final_step = driver
            .step(ManualInstant::from_nanos(1))
            .expect("earlier journal completes before handoff");
        assert_eq!(final_step.interest, HostDriveInterest::Terminated);
        let checkpoint = capture
            .try_recv()
            .expect("handoff reply")
            .expect("settled handoff checkpoint");
        assert_eq!(checkpoint.tick(), scriptbots_core::Tick(1));
        let cursor = driver.host().core().admission_cursor();
        let bytes = checkpoint.encode().expect("handoff encoding");
        let retired = driver
            .step(ManualInstant::from_nanos(10_000_000_000))
            .expect("retired driver cannot advance");
        assert!(!retired.drove);
        assert_eq!(retired.admitted, 0);
        assert_eq!(driver.host().core().admission_cursor(), cursor);
        assert_eq!(
            driver
                .host()
                .core()
                .capture_host_checkpoint_v1()
                .expect("unchanged retired owner")
                .encode()
                .expect("retired encoding"),
            bytes
        );
        assert!(driver.host().core().shutdown_command_status().is_none());
        assert_eq!(
            driver.host().core().latest_snapshot().lifecycle,
            HostLifecycle::Running
        );
        let receipt = driver
            .run(|| ManualInstant::from_nanos(u64::MAX))
            .expect("retired run");
        assert_eq!(receipt.outcome, ChannelRunOutcome::HandedOff);
        assert_eq!(receipt.commands_admitted, 0);
        assert_eq!(receipt.drives, 0);
    }

    #[test]
    fn cross_thread_handoff_reply_and_owner_join_preserve_the_exact_captured_cut() {
        let (ready, receive) = std::sync::mpsc::channel();
        let owner = std::thread::spawn(move || {
            let (mut driver, port) =
                ChannelHostDriver::new(test_host(true), fast_options()).expect("owner driver");
            ready.send(port).expect("port handoff");
            let receipt = driver
                .run(|| ManualInstant::from_nanos(0))
                .expect("owner retirement");
            assert!(driver.host().core().shutdown_command_status().is_none());
            let checkpoint = driver
                .host()
                .core()
                .capture_host_checkpoint_v1()
                .expect("retired owner remains exactly capturable");
            (receipt, checkpoint.encode().expect("retired artifact"))
        });
        let mut port = receive.recv().expect("owner ready");
        port.submit(CommandEnvelope::new(CommandId::new(96), HostCommand::Step))
            .expect("earlier actual step admission");
        let checkpoint = port
            .handoff_host_checkpoint_v1_before(Instant::now() + Duration::from_secs(5))
            .expect("actual cross-thread checkpoint acknowledgement");
        let (receipt, retired_bytes) = owner.join().expect("owner really retired");
        assert_eq!(receipt.outcome, ChannelRunOutcome::HandedOff);
        assert_eq!(receipt.commands_admitted, 1);
        assert_eq!(checkpoint.tick(), scriptbots_core::Tick(1));
        assert_eq!(
            checkpoint.encode().expect("returned artifact"),
            retired_bytes
        );
        assert!(matches!(
            port.submit(CommandEnvelope::new(CommandId::new(97), HostCommand::Step)),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
    }

    #[test]
    fn bounded_host_capture_requests_refuse_overflow_without_evicting_pending_cut() {
        let (original_driver, original_port) = bounded_journal_driver();
        let mut host = original_driver.into_host();
        drop(original_port);
        for (id, command) in [(98, HostCommand::Pause), (99, HostCommand::Step)] {
            host.submit(CommandEnvelope::new(CommandId::new(id), command))
                .expect("prepare actual bounded-journal commands");
        }
        let (mut driver, port) = ChannelHostDriver::new(
            host,
            ChannelHostOptions {
                ingress_capacity: 1,
                maintenance_period: Duration::from_nanos(100),
                ..fast_options()
            },
        )
        .expect("capacity-one checkpoint channel");
        driver
            .step(ManualInstant::from_nanos(0))
            .expect("real journal backpressure");
        assert!(matches!(
            driver.host().core().health().blocker(),
            Some(HostBlocker::JournalFull { .. })
        ));
        let pending = queue_host_capture(&port, false, Instant::now() + Duration::from_secs(5));
        driver
            .step(ManualInstant::from_nanos(1))
            .expect("retain first capture");
        assert_eq!(driver.parked_host_captures.len(), 1);
        let overflow = queue_host_capture(&port, true, Instant::now() + Duration::from_secs(5));
        driver
            .step(ManualInstant::from_nanos(2))
            .expect("refuse overflow");
        assert!(matches!(
            overflow.try_recv().expect("explicit capacity refusal"),
            Err(HostCheckpointError::Host(
                HostAccessError::ProtocolViolation { .. }
            ))
        ));
        assert_eq!(driver.parked_host_captures.len(), 1);
        assert_ne!(driver.handoff, HandoffState::Capturing);
        assert!(*port.ingress_open.lock().expect("ingress remains open"));
        assert!(matches!(
            pending.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        driver
            .step(ManualInstant::from_nanos(100))
            .expect("real retained batch retry");
        driver
            .step(ManualInstant::from_nanos(101))
            .expect("real commitment receipt");
        let checkpoint = pending
            .try_recv()
            .expect("original reply retained")
            .expect("original cut eventually settles");
        assert_eq!(checkpoint.tick(), scriptbots_core::Tick(1));
        assert!(driver.parked_host_captures.is_empty());
    }

    #[test]
    fn handoff_reply_sent_after_wait_timeout_is_recovered_before_abandonment() {
        for poison_fence in [false, true] {
            let (mut driver, mut port) =
                ChannelHostDriver::new(test_host(true), fast_options()).expect("handoff owner");
            let before = driver
                .host()
                .core()
                .capture_host_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap();
            let delivery_fence = Arc::new(Mutex::new(()));
            if poison_fence {
                let fence = Arc::clone(&delivery_fence);
                assert!(
                    std::thread::spawn(move || {
                        let _delivery = fence.lock().unwrap();
                        panic!("poison the payload-free delivery fence");
                    })
                    .join()
                    .is_err()
                );
            }
            let (reply, receiver) = std::sync::mpsc::channel();
            // Exercise the exact race window: waiting has timed out, but its
            // receiver still exists while the real owner completes the capture.
            let observed_timeout = receiver.recv_timeout(Duration::ZERO);
            assert!(matches!(observed_timeout, Err(RecvTimeoutError::Timeout)));
            driver.process_ingress(IngressMessage::CaptureHostCheckpoint {
                request: HostCaptureRequest {
                    reply,
                    deadline: Instant::now() + Duration::from_secs(5),
                    handoff: true,
                    delivery_fence: Arc::clone(&delivery_fence),
                },
            });
            assert_eq!(driver.handoff, HandoffState::Retired);
            assert!(!*port.ingress_open.lock().unwrap());
            let checkpoint = ChannelHostPort::finalize_host_checkpoint_reply(
                receiver,
                observed_timeout,
                true,
                &delivery_fence,
            )
            .expect("consume the delivered cut instead of losing it behind the earlier timeout");
            assert_eq!(checkpoint.encode().unwrap(), before);
            let retired = driver.run(|| ManualInstant::from_nanos(0)).unwrap();
            assert_eq!(retired.outcome, ChannelRunOutcome::HandedOff);
            assert_eq!(retired.drives, 0);
            assert_eq!(retired.commands_admitted, 0);
            assert!(matches!(
                port.submit(CommandEnvelope::new(CommandId::new(198), HostCommand::Step)),
                Err(HostAccessError::ProtocolViolation { .. })
            ));
            assert!(driver.host().core().shutdown_command_status().is_none());
        }
    }

    #[test]
    fn handoff_reply_timeout_closes_receiver_before_owner_can_retire() {
        for poison_fence in [false, true] {
            let (mut driver, port) =
                ChannelHostDriver::new(test_host(true), fast_options()).expect("handoff owner");
            let before = driver.host().core().admission_cursor();
            let delivery_fence = Arc::new(Mutex::new(()));
            if poison_fence {
                let fence = Arc::clone(&delivery_fence);
                assert!(
                    std::thread::spawn(move || {
                        let _delivery = fence.lock().unwrap();
                        panic!("poison the payload-free delivery fence");
                    })
                    .join()
                    .is_err()
                );
            }
            let (reply, receiver) = std::sync::mpsc::channel();
            let observed_timeout = receiver.recv_timeout(Duration::ZERO);
            assert!(matches!(observed_timeout, Err(RecvTimeoutError::Timeout)));
            assert!(matches!(
                ChannelHostPort::finalize_host_checkpoint_reply(
                    receiver,
                    observed_timeout,
                    true,
                    &delivery_fence,
                ),
                Err(HostCheckpointError::Host(HostAccessError::ProtocolViolation { message }))
                    if message == "host checkpoint reply timed out; owner handoff is unconfirmed"
            ));
            // The caller won the race and returned without an artifact. Even a
            // valid capture must leave this owner available for later commands.
            driver.process_ingress(IngressMessage::CaptureHostCheckpoint {
                request: HostCaptureRequest {
                    reply,
                    deadline: Instant::now() + Duration::from_secs(5),
                    handoff: true,
                    delivery_fence: Arc::clone(&delivery_fence),
                },
            });
            assert_eq!(driver.handoff, HandoffState::Open);
            assert!(*port.ingress_open.lock().unwrap());
            assert_eq!(driver.host().core().admission_cursor(), before);
            assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(0));
            let step = queue_command(&port, 199, HostCommand::Step);
            let advanced = driver.step(ManualInstant::from_nanos(0)).unwrap();
            assert_eq!(advanced.admitted, 1);
            assert!(step.try_recv().unwrap().is_ok());
            assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
            assert!(driver.host().core().shutdown_command_status().is_none());
        }
    }

    #[test]
    fn timed_out_handoff_cannot_retire_owner_after_the_caller_abandons_its_reply() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("stalled owner");
        {
            let fence = port.ingress_open.lock().expect("hold ingress fence");
            assert!(matches!(
                port.capture_host_checkpoint_v1_before(Instant::now() + Duration::from_millis(20)),
                Err(HostCheckpointError::Host(
                    HostAccessError::ProtocolViolation { .. }
                ))
            ));
            assert!(matches!(
                driver.receiver.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));
            drop(fence);
        }
        let started = Instant::now();
        assert!(matches!(
            port.handoff_host_checkpoint_v1_before(started + Duration::from_millis(20)),
            Err(HostCheckpointError::Host(
                HostAccessError::ProtocolViolation { .. }
            ))
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
        driver
            .step(ManualInstant::from_nanos(0))
            .expect("observe expired intent");
        assert_eq!(driver.handoff, HandoffState::Open);
        assert!(
            *port
                .ingress_open
                .lock()
                .expect("expired handoff reopens ingress")
        );
        assert_eq!(driver.host().core().admission_cursor().get(), 1);
        assert!(driver.host().core().shutdown_command_status().is_none());
        let step = queue_command(&port, 100, HostCommand::Step);
        let report = driver
            .step(ManualInstant::from_nanos(1))
            .expect("original owner continues");
        assert_eq!(report.admitted, 1);
        step.try_recv()
            .expect("continued admission reply")
            .expect("continued admission");
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert!(matches!(
            port.capture_host_checkpoint_v1_before(Instant::now()),
            Err(HostCheckpointError::Host(
                HostAccessError::ProtocolViolation { .. }
            ))
        ));
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn retained_journal_full_retries_after_receipt_drain_and_resumes_exactly_once() {
        let (mut driver, mut port) = bounded_journal_driver();
        let retained = fill_bounded_journal(&mut driver, &port);
        assert_eq!(retained.command_id(), Some(CommandId::new(2)));
        assert_eq!(
            driver.journal_retry_at,
            Some(ManualInstant::from_nanos(100))
        );

        let before = driver
            .step(ManualInstant::from_nanos(99))
            .expect("before retry");
        assert!(!before.drove);
        assert!(Arc::ptr_eq(
            &retained,
            &driver
                .host()
                .core()
                .pending_journal_batch()
                .expect("still retained")
        ));
        let retry = driver
            .step(ManualInstant::from_nanos(100))
            .expect("due retry");
        assert!(retry.drove);
        assert!(driver.host().core().pending_journal_batch().is_none());
        assert_eq!(driver.journal_retry_at, None);
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert_eq!(
            port.command_status(CommandId::new(2))
                .expect("lookup")
                .expect("step")
                .journal(),
            &crate::JournalState::Pending,
            "retry admission must not invent a commitment receipt"
        );
        let committed = driver
            .step(ManualInstant::from_nanos(101))
            .expect("poll retry receipt");
        assert_eq!(committed.interest, HostDriveInterest::WakeOnly);
        assert_eq!(
            port.command_status(CommandId::new(2))
                .expect("lookup")
                .expect("step")
                .journal(),
            &crate::JournalState::CommittedVolatile
        );

        let step = queue_command(&port, 3, HostCommand::Step);
        driver
            .step(ManualInstant::from_nanos(102))
            .expect("next explicit step");
        step.try_recv()
            .expect("step reply")
            .expect("step admission");
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(2));
        let paused = driver
            .step(ManualInstant::from_nanos(103))
            .expect("step commitment");
        assert_eq!(paused.interest, HostDriveInterest::WakeOnly);
        assert!(
            !driver
                .step(ManualInstant::from_nanos(200))
                .expect("paused drive")
                .drove
        );
        assert_eq!(
            driver.host().last_observed(),
            Some(ManualInstant::from_nanos(103))
        );
        assert_eq!(driver.journal_retry_at, None);

        let shutdown = queue_command(&port, 4, HostCommand::Shutdown);
        driver
            .step(ManualInstant::from_nanos(201))
            .expect("ordered shutdown");
        shutdown
            .try_recv()
            .expect("shutdown reply")
            .expect("shutdown admission");
        let stopped = driver
            .step(ManualInstant::from_nanos(202))
            .expect("shutdown commitment");
        assert_eq!(stopped.interest, HostDriveInterest::Terminated);
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(2));
        for id in 1..=4 {
            let status = port
                .command_status(CommandId::new(id))
                .expect("status lookup")
                .expect("status");
            assert!(matches!(status.application(), ApplicationState::Applied(_)));
            assert_eq!(status.journal(), &crate::JournalState::CommittedVolatile);
        }
    }

    #[test]
    fn journal_retry_deadline_resists_command_flood_and_overdue_science_deadlines() {
        let (mut driver, mut port) = bounded_journal_driver();
        let retained = fill_bounded_journal(&mut driver, &port);
        for now in 1..=20 {
            let receipt = queue_command(&port, u128::from(now) + 10, HostCommand::Pause);
            let report = driver
                .step(ManualInstant::from_nanos(now))
                .expect("flood ingress");
            assert_eq!(report.admitted, 1);
            assert!(!report.drove);
            assert_eq!(report.interest, HostDriveInterest::Draining);
            let admitted = receipt
                .try_recv()
                .expect("flood reply")
                .expect("flood admission");
            assert!(matches!(admitted.application(), ApplicationState::Admitted));
            assert!(Arc::ptr_eq(
                &retained,
                &driver
                    .host()
                    .core()
                    .pending_journal_batch()
                    .expect("retained during flood")
            ));
        }
        assert_eq!(
            driver.host().last_observed(),
            Some(ManualInstant::from_nanos(0))
        );
        assert_eq!(
            driver.host().next_deadline(),
            Some(ManualInstant::from_nanos(10))
        );
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert_eq!(
            port.command_status(CommandId::new(1))
                .expect("lookup")
                .expect("pause")
                .journal(),
            &crate::JournalState::Pending,
            "early ingress must not poll receipts or retry the journal"
        );
        assert_eq!(
            driver
                .timed_ingress_wait(HostDriveInterest::Draining, &mut || {
                    ManualInstant::from_nanos(20)
                })
                .expect("retry wait"),
            Duration::from_nanos(80),
            "overdue science must not turn retained-journal waits into a zero-time spin"
        );
        let retry = driver
            .step(ManualInstant::from_nanos(100))
            .expect("scheduled retry");
        assert!(retry.drove);
        assert!(driver.host().core().pending_journal_batch().is_none());
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
    }

    #[test]
    fn retained_journal_disconnect_completes_ordered_shutdown() {
        let (mut driver, port) = bounded_journal_driver();
        let retained = fill_bounded_journal(&mut driver, &port);
        drop(port);
        let mut observations = 0_u64;
        let receipt = driver
            .run(|| {
                observations += 1;
                assert!(
                    observations <= 100,
                    "disconnected host must resolve retained journal work before shutdown"
                );
                ManualInstant::from_nanos(observations * 100)
            })
            .expect("bounded retained-journal shutdown");
        assert_eq!(receipt.outcome, ChannelRunOutcome::ControllerDisconnected);
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert!(driver.host().core().pending_journal_batch().is_none());
        assert_eq!(driver.journal_retry_at, None);
        assert_eq!(
            driver.host().core().latest_snapshot().lifecycle,
            HostLifecycle::Stopped
        );
        let mut local = driver.host().local_port();
        let status = local
            .command_status(retained.command_id().expect("retained command identity"))
            .expect("retained command lookup")
            .expect("retained command status");
        assert!(matches!(status.application(), ApplicationState::Applied(_)));
        assert_eq!(status.journal(), &crate::JournalState::CommittedVolatile);
    }

    struct ScriptedChannelAuthority {
        outcomes: Mutex<HashMap<CommandId, VecDeque<CommandAuthorityLookup>>>,
    }

    impl CommandAuthorityReader for ScriptedChannelAuthority {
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
                .expect("scripted channel authority lock")
                .get_mut(&command_id)
                .and_then(VecDeque::pop_front)
                .unwrap_or(CommandAuthorityLookup::Absent)
        }
    }

    struct ChannelAuthorityJournal {
        inner: VolatileJournal,
        authority: Arc<dyn CommandAuthorityReader>,
    }

    impl JournalPort for ChannelAuthorityJournal {
        fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
            self.inner.try_admit(batch)
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
            self.inner.poll_receipts(limit)
        }

        fn command_authority_reader(
            &self,
            _session_id: HostSessionId,
        ) -> Option<Arc<dyn CommandAuthorityReader>> {
            Some(Arc::clone(&self.authority))
        }

        fn command_authority_mode(&self) -> CommandAuthorityMode {
            CommandAuthorityMode::DurableRequired
        }

        fn shutdown_commit_requirement(&self) -> ShutdownCommitRequirement {
            self.inner.shutdown_commit_requirement()
        }
    }

    fn authority_test_host(
        authority: Arc<dyn CommandAuthorityReader>,
        archived_command_capacity: usize,
    ) -> FixedDeadlineHost {
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("deterministic authority world");
        let options = HostCoreOptions {
            archived_command_capacity,
            initial_playback: PlaybackSnapshot {
                paused: true,
                ..PlaybackSnapshot::default()
            },
            tick_period_nanos: 1_000_000_000,
            snapshot_interval_ticks: 1,
            ..HostCoreOptions::default()
        };
        let core = HostCore::with_journal(
            HostSessionId::new(0x7171),
            world,
            options,
            Box::new(ChannelAuthorityJournal {
                inner: VolatileJournal::with_capacity(64),
                authority,
            }),
        )
        .expect("channel authority host");
        FixedDeadlineHost::new(core)
    }

    /// Spawn the `!Send` driver on its owner thread and hand the port back.
    /// This is the exact production deployment shape: the host is constructed
    /// and driven on its own thread; only the cross-thread port travels.
    fn spawn_driver(
        paused: bool,
    ) -> (
        std::thread::JoinHandle<Result<ChannelRunReceipt, ChannelDriveError>>,
        ChannelHostPort,
    ) {
        let (port_tx, port_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let (mut driver, port) =
                ChannelHostDriver::new(test_host(paused), fast_options()).expect("driver");
            port_tx.send(port).expect("port handoff");
            let start = std::time::Instant::now();
            driver.run(move || {
                ManualInstant::from_nanos(
                    1_000_000
                        + u64::try_from(start.elapsed().as_nanos())
                            .expect("test elapsed nanoseconds fit u64"),
                )
            })
        });
        let port = port_rx.recv().expect("port handoff");
        (worker, port)
    }

    /// Wait until a command reaches a terminal application state.
    fn wait_resolved(port: &mut ChannelHostPort, command_id: CommandId) -> CommandStatus {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = port.command_status(command_id).expect("status lookup")
                && !matches!(status.application(), ApplicationState::Admitted)
            {
                return status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "command never resolved"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn shutdown_and_join(
        worker: std::thread::JoinHandle<Result<ChannelRunReceipt, ChannelDriveError>>,
        port: &mut ChannelHostPort,
    ) -> ChannelRunReceipt {
        port.submit(CommandEnvelope::new(
            CommandId::new(999_999),
            HostCommand::Shutdown,
        ))
        .expect("shutdown admission");
        worker.join().expect("driver thread").expect("clean run")
    }

    #[test]
    fn pause_step_shutdown_round_trip_across_threads() {
        let (worker, mut port) = spawn_driver(false);

        let pause = port
            .submit(CommandEnvelope::new(CommandId::new(11), HostCommand::Pause))
            .expect("pause admission");
        assert!(matches!(pause.application(), ApplicationState::Admitted));
        let applied = wait_resolved(&mut port, CommandId::new(11));
        assert!(matches!(
            applied.application(),
            ApplicationState::Applied(_)
        ));

        let step = port
            .submit(CommandEnvelope::new(CommandId::new(12), HostCommand::Step))
            .expect("step admission");
        assert!(matches!(step.application(), ApplicationState::Admitted));
        let stepped = wait_resolved(&mut port, CommandId::new(12));
        assert!(matches!(
            stepped.application(),
            ApplicationState::Applied(_)
        ));

        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
        assert!(receipt.commands_admitted >= 3);

        // The mirrored board survives the driver's exit.
        let status = port
            .command_status(CommandId::new(999_999))
            .expect("post-exit status")
            .expect("shutdown status retained");
        assert!(matches!(status.application(), ApplicationState::Applied(_)));
    }

    #[test]
    fn quiescent_driver_wait_preserves_the_command_that_wakes_it() {
        let (worker, mut port) = spawn_driver(true);

        // A paused host reports WakeOnly, so the owner is blocked in recv()
        // until this exact command arrives. The wait path must retain the
        // message for the next ordered ingress drain instead of consuming it
        // merely as a wake notification.
        std::thread::sleep(Duration::from_millis(20));
        let step = port
            .submit(CommandEnvelope::new(CommandId::new(13), HostCommand::Step))
            .expect("wake command reaches authoritative admission");
        assert!(matches!(step.application(), ApplicationState::Admitted));
        let stepped = wait_resolved(&mut port, CommandId::new(13));
        assert!(matches!(
            stepped.application(),
            ApplicationState::Applied(_)
        ));

        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
        assert!(receipt.commands_admitted >= 2);
    }

    type AdmissionReceipt = Receiver<Result<CommandStatus, HostAccessError>>;

    fn timed_wait_driver(draining: bool) -> (ChannelHostDriver, ChannelHostPort) {
        ChannelHostDriver::new(
            test_host(draining),
            ChannelHostOptions {
                ingress_capacity: 1,
                ingress_drain_budget: 1,
                ..fast_options()
            },
        )
        .expect("driver")
    }

    fn queue_timed_wait_setup(
        port: &ChannelHostPort,
        draining: bool,
        setup_id: CommandId,
    ) -> Option<AdmissionReceipt> {
        if draining {
            let (reply, receipt) = std::sync::mpsc::channel();
            assert!(
                port.sender
                    .try_send(IngressMessage::Command {
                        envelope: CommandEnvelope::new(setup_id, HostCommand::Step),
                        reply,
                    })
                    .is_ok()
            );
            Some(receipt)
        } else {
            assert!(port.sender.try_send(IngressMessage::Wake).is_ok());
            None
        }
    }

    fn hold_final_mirror_until_waking_queued(
        port: &ChannelHostPort,
    ) -> (std::thread::JoinHandle<()>, Sender<()>) {
        // Hold the final mirror write while the first step drains the setup
        // message. This opens exactly one queue slot after the drain budget is
        // spent, so the waking command can be queued but cannot be consumed
        // until run() executes the interest-specific recv_timeout branch.
        let protocol_events = Arc::clone(&port.protocol_events);
        let (mirror_locked_tx, mirror_locked_rx) = std::sync::mpsc::channel();
        let (waking_queued_tx, waking_queued_rx) = std::sync::mpsc::channel();
        let mirror_lock = std::thread::spawn(move || {
            let guard = protocol_events.read().expect("protocol-event board lock");
            mirror_locked_tx
                .send(())
                .expect("mirror-lock acquisition signal");
            waking_queued_rx
                .recv()
                .expect("waking-command queue signal");
            drop(guard);
        });
        mirror_locked_rx
            .recv()
            .expect("protocol-event board lock acquired");
        (mirror_lock, waking_queued_tx)
    }

    fn spawn_timed_wait_client(
        port: &ChannelHostPort,
        waking_queued_tx: Sender<()>,
        waking_id: CommandId,
        shutdown_id: CommandId,
    ) -> std::thread::JoinHandle<(CommandStatus, CommandStatus)> {
        let sender = port.sender.clone();
        std::thread::spawn(move || {
            let (waking_reply, waking_receipt) = std::sync::mpsc::channel();
            assert!(
                sender
                    .send(IngressMessage::Command {
                        envelope: CommandEnvelope::new(waking_id, HostCommand::SetSpeed(2.0),),
                        reply: waking_reply,
                    })
                    .is_ok()
            );
            waking_queued_tx
                .send(())
                .expect("waking-command queue signal");

            let (shutdown_reply, shutdown_receipt) = std::sync::mpsc::channel();
            assert!(
                sender
                    .send(IngressMessage::Command {
                        envelope: CommandEnvelope::new(shutdown_id, HostCommand::Shutdown),
                        reply: shutdown_reply,
                    })
                    .is_ok()
            );

            let waking = waking_receipt
                .recv_timeout(Duration::from_secs(2))
                .expect("waking command reply")
                .expect("waking command admission");
            let shutdown = shutdown_receipt
                .recv_timeout(Duration::from_secs(2))
                .expect("shutdown command reply")
                .expect("shutdown command admission");
            (waking, shutdown)
        })
    }

    fn assert_admission(status: &CommandStatus, command_id: CommandId, sequence: u64) {
        assert_eq!(status.command_id(), command_id);
        assert_eq!(
            status.admission_sequence(),
            Some(crate::AdmissionSequence::new(sequence))
        );
    }

    fn assert_final_applied_status(
        port: &mut ChannelHostPort,
        command_id: CommandId,
        sequence: u64,
    ) {
        let status = port
            .command_status(command_id)
            .expect("final status lookup")
            .expect("final status retained");
        assert_admission(&status, command_id, sequence);
        assert!(matches!(status.application(), ApplicationState::Applied(_)));
    }

    fn assert_run_timed_wait_preserves_waking_command(interest: HostDriveInterest) {
        assert!(matches!(
            interest,
            HostDriveInterest::Draining | HostDriveInterest::Deadline
        ));
        let draining = interest == HostDriveInterest::Draining;
        let (mut driver, mut port) = timed_wait_driver(draining);
        let setup_id = CommandId::new(if draining { 14 } else { 16 });
        let waking_id = CommandId::new(if draining { 15 } else { 17 });
        let shutdown_id = CommandId::new(if draining { 18 } else { 19 });
        let setup_receipt = queue_timed_wait_setup(&port, draining, setup_id);
        let (mirror_lock, waking_queued_tx) = hold_final_mirror_until_waking_queued(&port);
        let client = spawn_timed_wait_client(&port, waking_queued_tx, waking_id, shutdown_id);

        let start = std::time::Instant::now();
        let receipt = driver
            .run(move || {
                let elapsed_nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                ManualInstant::from_nanos(1_000_000_u64.saturating_add(elapsed_nanos))
            })
            .expect("driver reaches ordered shutdown");
        mirror_lock.join().expect("mirror-lock holder");
        let (waking, shutdown) = client.join().expect("timed-wait client");

        let first_waking_sequence = if draining { 2 } else { 1 };
        assert_admission(&waking, waking_id, first_waking_sequence);
        assert_admission(&shutdown, shutdown_id, first_waking_sequence + 1);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
        assert_eq!(
            receipt.commands_admitted,
            if draining { 3 } else { 2 },
            "the retained waking command must be counted exactly once"
        );

        let mut expected = vec![
            (waking_id, first_waking_sequence),
            (shutdown_id, first_waking_sequence + 1),
        ];
        if let Some(setup_receipt) = setup_receipt {
            let setup = setup_receipt
                .recv_timeout(Duration::from_secs(2))
                .expect("setup command reply")
                .expect("setup command admission");
            assert_admission(&setup, setup_id, 1);
            expected.insert(0, (setup_id, 1));
        }
        for (command_id, sequence) in expected {
            assert_final_applied_status(&mut port, command_id, sequence);
        }
    }

    #[test]
    fn draining_timed_wait_preserves_the_command_that_wakes_it() {
        assert_run_timed_wait_preserves_waking_command(HostDriveInterest::Draining);
    }

    #[test]
    fn deadline_timed_wait_preserves_the_command_that_wakes_it() {
        assert_run_timed_wait_preserves_waking_command(HostDriveInterest::Deadline);
    }

    #[test]
    fn dedup_preserves_one_admission() {
        let (worker, mut port) = spawn_driver(false);
        let envelope = CommandEnvelope::new(CommandId::new(21), HostCommand::Pause);
        let first = port.submit(envelope.clone()).expect("first submit");
        let second = port.submit(envelope).expect("retry submit");
        assert_eq!(first.command_id(), second.command_id());
        assert_eq!(first.admission_sequence(), second.admission_sequence());
        let _ = wait_resolved(&mut port, CommandId::new(21));
        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
    }

    #[test]
    fn cas_conflict_retains_admission_sequence() {
        let (worker, mut port) = spawn_driver(false);
        let snapshot = port
            .snapshot_after(None)
            .expect("snapshot")
            .expect("initial snapshot");
        let wrong = snapshot.revisions.control.checked_next().expect("next");
        let envelope = CommandEnvelope::new(
            CommandId::new(31),
            HostCommand::UpdateConfig(Box::default()),
        )
        .expecting_control_revision(wrong);
        port.submit(envelope).expect("submit");
        let resolved = wait_resolved(&mut port, CommandId::new(31));
        match resolved.application() {
            ApplicationState::Rejected(RejectionReason::ControlRevisionConflict { .. }) => {}
            // ubs:ignore[rust.ownership.panic-macro] — test requires the revision conflict.
            other => panic!("expected control-revision conflict, got {other:?}"),
        }
        assert!(resolved.admission_sequence().is_some());
        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
    }

    #[test]
    fn validation_rejection_is_pre_admission() {
        let (worker, mut port) = spawn_driver(false);
        let status = port
            .submit(CommandEnvelope::new(
                CommandId::new(41),
                HostCommand::SetSpeed(-1.0),
            ))
            .expect("submit");
        match status.application() {
            ApplicationState::Rejected(RejectionReason::Validation { .. }) => {}
            // ubs:ignore[rust.ownership.panic-macro] — test requires the validation failure.
            other => panic!("expected validation rejection, got {other:?}"),
        }
        assert!(status.admission_sequence().is_none());
        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
    }

    #[test]
    fn update_config_applies_and_advances_revisions() {
        let (worker, mut port) = spawn_driver(false);
        let before = port
            .snapshot_after(None)
            .expect("snapshot")
            .expect("initial snapshot");
        port.submit(CommandEnvelope::new(
            CommandId::new(51),
            HostCommand::UpdateConfig(Box::new(ScriptBotsConfig {
                rng_seed: Some(0x5eed_cafe),
                ..ScriptBotsConfig::default()
            })),
        ))
        .expect("submit");
        let applied = wait_resolved(&mut port, CommandId::new(51));
        assert!(matches!(
            applied.application(),
            ApplicationState::Applied(_)
        ));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let after = loop {
            if let Some(snapshot) = port
                .snapshot_after(Some(before.revision))
                .expect("snapshot")
            {
                break snapshot;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no snapshot published after config application"
            );
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(after.revisions.config > before.revisions.config);
        assert!(matches!(after.lifecycle, HostLifecycle::Running));
        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
    }

    #[test]
    fn step_command_applies_through_control_lane() {
        let (worker, mut port) = spawn_driver(false);
        let status = port
            .submit(CommandEnvelope::new(CommandId::new(81), HostCommand::Step))
            .expect("submit");
        assert!(matches!(status.application(), ApplicationState::Admitted));
        let resolved = wait_resolved(&mut port, CommandId::new(81));
        assert!(matches!(
            resolved.application(),
            ApplicationState::Applied(_)
        ));
        let receipt = shutdown_and_join(worker, &mut port);
        assert_eq!(receipt.outcome, ChannelRunOutcome::Stopped);
    }

    #[derive(Default)]
    struct DeferredJournalState {
        suppress_receipts: bool,
        attempts: Vec<crate::JournalBatchId>,
        receipts: VecDeque<crate::JournalReceipt>,
    }

    struct DeferredJournal {
        state: Rc<RefCell<DeferredJournalState>>,
        dropped: Rc<Cell<bool>>,
    }

    impl Drop for DeferredJournal {
        fn drop(&mut self) {
            self.dropped.set(true);
        }
    }

    impl crate::JournalPort for DeferredJournal {
        fn try_admit(
            &mut self,
            batch: &std::sync::Arc<crate::JournalBatch>,
        ) -> crate::JournalAdmission {
            let mut state = self.state.borrow_mut();
            let batch_id = batch.id();
            state.attempts.push(batch_id);
            if !state.suppress_receipts {
                state.receipts.push_back(crate::JournalReceipt::new(
                    batch_id,
                    crate::JournalReceiptState::Durable,
                ));
            }
            crate::JournalAdmission::Accepted { batch_id }
        }

        fn poll_receipts(&mut self, limit: usize) -> Vec<crate::JournalReceipt> {
            let mut state = self.state.borrow_mut();
            let count = limit.min(state.receipts.len());
            state.receipts.drain(..count).collect()
        }

        fn command_authority_mode(&self) -> crate::CommandAuthorityMode {
            crate::CommandAuthorityMode::ProcessLocal
        }
    }


    struct JournalWatchdogFixture {
        driver: ChannelHostDriver,
        port: ChannelHostPort,
        journal: Rc<RefCell<DeferredJournalState>>,
        dropped: Rc<Cell<bool>>,
    }

    fn journal_watchdog_fixture(timeout: Option<Duration>) -> JournalWatchdogFixture {
        let journal = Rc::new(RefCell::new(DeferredJournalState {
            suppress_receipts: true,
            ..DeferredJournalState::default()
        }));
        let dropped = Rc::new(Cell::new(false));
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            rng_seed: Some(0x57a11),
            persistence_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let core = HostCore::with_journal(
            HostSessionId::new(0x57a11),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                tick_period_nanos: 1_000,
                ..HostCoreOptions::default()
            },
            Box::new(DeferredJournal {
                state: Rc::clone(&journal),
                dropped: Rc::clone(&dropped),
            }),
        )
        .unwrap();
        let (driver, port) = ChannelHostDriver::new(
            FixedDeadlineHost::new(core),
            ChannelHostOptions {
                maintenance_period: Duration::from_nanos(1_000),
                journal_stall_timeout: timeout,
                ..fast_options()
            },
        )
        .unwrap();
        JournalWatchdogFixture { driver, port, journal, dropped }
    }

    #[test]
    fn journal_watchdog_timeout_options_are_positive_and_clock_representable() {
        for timeout in [Duration::ZERO, Duration::from_secs(u64::MAX)] {
            assert!(matches!(
                ChannelHostOptions {
                    journal_stall_timeout: Some(timeout),
                    ..fast_options()
                }.validate(),
                Err(ChannelHostOptionsError::InvalidJournalStallTimeout)
            ));
        }
        assert!(ChannelHostOptions {
            journal_stall_timeout: Some(Duration::from_nanos(u64::MAX)),
            ..fast_options()
        }.validate().is_ok());
        assert_eq!(ChannelHostOptions::default().journal_stall_timeout, None);
    }

    #[test]
    fn journal_watchdog_uses_driver_time_while_checkpoint_capture_holds_science_clock() {
        let JournalWatchdogFixture {
            mut driver, port, journal, dropped,
        } = journal_watchdog_fixture(Some(Duration::from_nanos(100)));
        let submitted = queue_command(&port, 1, HostCommand::Step);
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        assert!(submitted.try_recv().unwrap().is_ok());
        let batch = journal.borrow().attempts[0];
        let held_capture = queue_host_capture(&port, false, Instant::now() + Duration::from_secs(5));
        driver.step(ManualInstant::from_nanos(10)).unwrap();
        assert_eq!(driver.parked_host_captures.len(), 1);
        assert_eq!(driver.host().last_observed(), Some(ManualInstant::from_nanos(0)));
        let wait = driver.timed_ingress_wait(
            HostDriveInterest::Draining,
            &mut || ManualInstant::from_nanos(10),
        ).unwrap();
        assert_eq!(wait, Duration::from_nanos(100));
        let report = driver.step(ManualInstant::from_nanos(110)).unwrap();
        assert_eq!(report.interest, HostDriveInterest::Faulted);
        assert!(!report.drove);
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert!(matches!(
            port.snapshot_hub().latest().health.fault(),
            Some(crate::HostFault::Journal { batch_id, failure })
                if *batch_id == batch && failure.code == "journal_stalled"
        ));
        let mut local = driver.host().local_port();
        assert_eq!(
            local.command_status(CommandId::new(1)).unwrap().unwrap().journal(),
            &crate::JournalState::Pending
        );
        assert!(held_capture.try_recv().unwrap().is_err());
        assert!(!dropped.get());
        assert_eq!(journal.borrow().attempts.len(), 1);
        assert_eq!(
            driver.run(|| ManualInstant::from_nanos(110)).unwrap().outcome,
            ChannelRunOutcome::Faulted
        );
    }

    #[test]
    fn journal_watchdog_first_observation_does_not_charge_prior_drive_time() {
        let JournalWatchdogFixture {
            mut driver, port, ..
        } = journal_watchdog_fixture(Some(Duration::from_nanos(100)));
        let submitted = queue_command(&port, 1, HostCommand::Step);
        let created = driver.step(ManualInstant::from_nanos(0)).unwrap();
        assert!(submitted.try_recv().unwrap().is_ok());
        assert_eq!(created.interest, HostDriveInterest::Draining);

        // The next sample may be far beyond the preceding drive's input time.
        // That drive could have spent all of the interval creating this batch.
        let observed = driver.step(ManualInstant::from_nanos(5_000)).unwrap();
        assert_eq!(observed.interest, HostDriveInterest::Draining);
        assert!(driver.host().core().health().fault().is_none());
        assert_eq!(
            driver.host().journal_stall_remaining_nanos(
                ManualInstant::from_nanos(5_000), 100
            ),
            Some(100)
        );
        assert_eq!(
            driver.step(ManualInstant::from_nanos(5_099)).unwrap().interest,
            HostDriveInterest::Draining
        );
        assert_eq!(
            driver.step(ManualInstant::from_nanos(5_100)).unwrap().interest,
            HostDriveInterest::Faulted
        );
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
    }

    #[test]
    fn journal_watchdog_disconnected_timeout_does_not_admit_shutdown() {
        let JournalWatchdogFixture {
            mut driver, port, journal, ..
        } = journal_watchdog_fixture(Some(Duration::from_nanos(100)));
        let submitted = queue_command(&port, 1, HostCommand::Step);
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        assert!(submitted.try_recv().unwrap().is_ok());
        driver.step(ManualInstant::from_nanos(1)).unwrap();
        let admission = driver.host().core().admission_cursor();
        let batch = journal.borrow().attempts[0];
        drop(port);

        let report = driver.step(ManualInstant::from_nanos(101)).unwrap();
        assert_eq!(report.interest, HostDriveInterest::Faulted);
        assert!(driver.controller_disconnected);
        assert!(!driver.shutdown_requested);
        assert_eq!(driver.host().core().admission_cursor(), admission);
        assert_eq!(journal.borrow().attempts, vec![batch]);
        assert!(matches!(
            driver.host().core().health().fault(),
            Some(crate::HostFault::Journal { batch_id, failure })
                if *batch_id == batch && failure.code == "journal_stalled"
        ));
        let mut local = driver.host().local_port();
        assert_eq!(
            local.command_status(CommandId::new(1)).unwrap().unwrap().journal(),
            &crate::JournalState::Pending
        );
    }

    #[test]
    fn journal_watchdog_none_keeps_existing_pending_owner_policy() {
        let JournalWatchdogFixture {
            mut driver, port, journal, dropped,
        } = journal_watchdog_fixture(None);
        let submitted = queue_command(&port, 1, HostCommand::Step);
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        assert!(submitted.try_recv().unwrap().is_ok());
        let report = driver.step(ManualInstant::from_nanos(10_000)).unwrap();
        assert_eq!(report.interest, HostDriveInterest::Draining);
        assert!(driver.host().core().health().fault().is_none());
        assert_eq!(driver.host().core().world_tick(), scriptbots_core::Tick(1));
        assert_eq!(journal.borrow().attempts.len(), 1);
        assert!(!dropped.get());
    }

    fn assert_step_applied_with_pending_journal(port: &mut ChannelHostPort, command_id: CommandId) {
        let pending = port
            .command_status(command_id)
            .expect("status lookup")
            .expect("step status retained");
        assert!(matches!(
            pending.application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(pending.journal(), &crate::JournalState::Pending);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "The same driver and journal must survive the error and complete the pending work."
    )]
    fn run_error_preserves_driver_and_pending_journal_work() {
        let journal_state = Rc::new(RefCell::new(DeferredJournalState {
            suppress_receipts: true,
            ..DeferredJournalState::default()
        }));
        let journal_dropped = Rc::new(Cell::new(false));
        let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0x5eed_cafe),
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("deterministic test world");
        let core = HostCore::with_journal(
            HostSessionId::new(10),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                tick_period_nanos: 10,
                snapshot_interval_ticks: 1,
                ..HostCoreOptions::default()
            },
            Box::new(DeferredJournal {
                state: Rc::clone(&journal_state),
                dropped: Rc::clone(&journal_dropped),
            }),
        )
        .expect("host with deferred journal");
        let (mut driver, mut port) = ChannelHostDriver::new(
            FixedDeadlineHost::new(core),
            ChannelHostOptions {
                submit_deadline: Duration::from_secs(5),
                ..fast_options()
            },
        )
        .expect("driver");

        let client = std::thread::spawn(move || {
            let admitted = port
                .submit(CommandEnvelope::new(CommandId::new(82), HostCommand::Step))
                .expect("step admission");
            (port, admitted)
        });
        let mut observations = [10_u64, 9, 8].into_iter();
        let error = driver
            .run(|| {
                ManualInstant::from_nanos(
                    observations
                        .next()
                        .expect("backwards-clock run must fail promptly"),
                )
            })
            .expect_err("backwards clock must fail the run");
        assert!(matches!(
            error,
            ChannelDriveError::Schedule(NativeScheduleError::ClockMovedBackwards { .. })
        ));

        let (mut port, admitted) = client.join().expect("client thread");
        assert_eq!(admitted.journal(), &crate::JournalState::Pending);
        assert!(!port.command_status_is_settled(&admitted).unwrap());
        assert_step_applied_with_pending_journal(&mut port, CommandId::new(82));
        assert!(
            !journal_dropped.get(),
            "run error dropped the sole-owner host and its pending journal work"
        );
        assert_eq!(driver.host.drive_interest(), HostDriveInterest::Draining);

        let batch_id = journal_state.borrow().attempts[0];
        journal_state
            .borrow_mut()
            .receipts
            .push_back(crate::JournalReceipt::new(
                batch_id,
                crate::JournalReceiptState::CommittedVolatile,
            ));
        driver.step(ManualInstant::from_nanos(11)).unwrap();
        let intermediate = port.command_status(CommandId::new(82)).unwrap().unwrap();
        assert_eq!(
            intermediate.journal(),
            &crate::JournalState::CommittedVolatile
        );
        assert!(
            !port.command_status_is_settled(&intermediate).unwrap(),
            "volatile acknowledgement does not meet this owner's durable contract"
        );

        {
            let mut state = journal_state.borrow_mut();
            state.receipts.push_back(crate::JournalReceipt::new(
                batch_id,
                crate::JournalReceiptState::Durable,
            ));
            state.suppress_receipts = false;
        }
        driver
            .step(ManualInstant::from_nanos(11))
            .expect("retained driver settles the pending journal receipt");
        let durable = port
            .command_status(CommandId::new(82))
            .expect("status lookup")
            .expect("step status retained");
        assert_eq!(durable.journal(), &crate::JournalState::Durable);
        assert!(port.command_status_is_settled(&durable).unwrap());

        drop(port);
        driver
            .step(ManualInstant::from_nanos(12))
            .expect("disconnect requests ordered shutdown");
        driver
            .step(ManualInstant::from_nanos(13))
            .expect("ordered shutdown applies");
        let stopped = driver
            .step(ManualInstant::from_nanos(14))
            .expect("ordered shutdown journal settles");
        assert_eq!(stopped.interest, HostDriveInterest::Terminated);
        assert!(
            !journal_dropped.get(),
            "retained driver must still own its settled journal"
        );
    }

    #[test]
    fn controller_disconnect_requests_ordered_shutdown() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(false), fast_options()).expect("driver");
        drop(port);
        let start = std::time::Instant::now();
        let receipt = driver
            .run(move || {
                ManualInstant::from_nanos(
                    1_000_000
                        + u64::try_from(start.elapsed().as_nanos())
                            .expect("test elapsed nanoseconds fit u64"),
                )
            })
            .expect("run");
        assert_eq!(receipt.outcome, ChannelRunOutcome::ControllerDisconnected);
        assert_eq!(receipt.commands_admitted, 1);
    }

    #[test]
    fn ingress_flood_times_out_truthfully_when_owner_stalled() {
        let (_driver, mut port) = ChannelHostDriver::new(
            test_host(false),
            ChannelHostOptions {
                ingress_capacity: 1,
                submit_deadline: Duration::from_millis(25),
                ..fast_options()
            },
        )
        .expect("driver");
        // Owner never runs: a wake occupies the only ingress slot.
        let _ = port.sender.try_send(IngressMessage::Wake);
        let error = port
            .submit(CommandEnvelope::new(CommandId::new(61), HostCommand::Pause))
            .expect_err("stalled owner must fail truthfully");
        assert!(matches!(error, HostAccessError::ProtocolViolation { .. }));
    }

    #[test]
    fn submit_reply_timeout_after_pending_authority_is_typed_and_keeps_command_id() {
        let command_id = CommandId::new(611);
        let submit_deadline = Duration::from_millis(500);
        let (driver, mut port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                submit_deadline,
                ..fast_options()
            },
        )
        .expect("driver");
        let caller = std::thread::spawn(move || {
            port.submit(CommandEnvelope::new(command_id, HostCommand::Pause))
        });

        let first = driver
            .receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("initial authority submission");
        match first {
            IngressMessage::Command { envelope, reply } => {
                assert_eq!(envelope.command_id, command_id);
                reply
                    .send(Err(HostAccessError::CommandAuthorityLookup {
                        command_id,
                        failure: crate::CommandAuthorityLookupFailure::Pending,
                    }))
                    .expect("pending authority reply");
            }
            IngressMessage::CommandStatus { .. }
            | IngressMessage::Wake
            | IngressMessage::GenomeInspection { .. }
            | IngressMessage::BrainActivity { .. }
            | IngressMessage::BrainProjection { .. }
            | IngressMessage::AgentInspection { .. }
            | IngressMessage::DebugAgents { .. }
            | IngressMessage::RequestReplayDigest { .. }
            | IngressMessage::WorldDigests { .. }
            | IngressMessage::CaptureCheckpoint { .. }
            | IngressMessage::CaptureHostCheckpoint { .. }
            | IngressMessage::ScientificDigest { .. } => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires the submission message.
                panic!("expected command submission")
            }
        }

        let stalled_retry = driver
            .receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("exact authority retry");
        assert!(matches!(
            &stalled_retry,
            IngressMessage::Command { envelope, .. } if envelope.command_id == command_id
        ));
        let error = caller
            .join()
            .expect("submission caller")
            .expect_err("stalled authority reply must time out");
        assert_eq!(
            error,
            HostAccessError::CommandAuthorityLookup {
                command_id,
                failure: crate::CommandAuthorityLookupFailure::Timeout {
                    waited: submit_deadline,
                },
            }
        );
        drop(stalled_retry);
    }

    #[test]
    fn published_status_observes_real_owner_without_ingress_or_lock_waits() {
        let (mut driver, port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                status_board_capacity: 1,
                ..fast_options()
            },
        )
        .expect("mirror-only host");
        let id = CommandId::new(601);
        let before = driver.host().core().scientific_digest_v1().unwrap();
        assert_eq!(port.try_published_command_status(id).unwrap(), None);
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));

        let receipt = queue_command(&port, id.get(), HostCommand::Pause);
        let ingress = driver.receiver.try_recv().expect("actual command ingress");
        driver.process_ingress(ingress);
        let admitted = receipt.try_recv().unwrap().unwrap();
        assert_eq!(
            port.try_published_command_status(id).unwrap(),
            Some(admitted)
        );
        assert!(matches!(
            port.try_published_command_status(id)
                .unwrap()
                .unwrap()
                .application(),
            ApplicationState::Admitted
        ));
        for _ in 0..4 {
            driver.step(ManualInstant::from_nanos(0)).unwrap();
        }
        let settled = port.try_published_command_status(id).unwrap().unwrap();
        assert!(matches!(
            settled.application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(settled.journal(), &crate::JournalState::CommittedVolatile);
        assert_eq!(driver.host().core().scientific_digest_v1().unwrap(), before);

        // Holding the writer on this same thread would deadlock a blocking read.
        let writer = port.statuses.write().unwrap();
        assert_eq!(port.try_published_command_status(id).unwrap(), None);
        drop(writer);
        assert_eq!(
            port.try_published_command_status(id).unwrap(),
            Some(settled)
        );

        let rejected = queue_command(&port, 602, HostCommand::SetSpeed(f32::NAN));
        let ingress = driver.receiver.try_recv().unwrap();
        driver.process_ingress(ingress);
        let rejected = rejected.try_recv().unwrap().unwrap();
        assert!(matches!(
            rejected.application(),
            ApplicationState::Rejected(_)
        ));
        assert_eq!(
            port.try_published_command_status(CommandId::new(602))
                .unwrap(),
            Some(rejected)
        );
        assert_eq!(port.try_published_command_status(id).unwrap(), None);
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));

        let statuses = Arc::clone(&port.statuses);
        assert!(
            std::thread::spawn(move || {
                let _writer = statuses.write().unwrap();
                panic!("deliberately poison only the test's status mirror");
            })
            .join()
            .is_err()
        );
        assert!(matches!(
            port.try_published_command_status(id),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
    }

    #[test]
    fn caller_budget_caps_port_deadline_and_expiry_never_enqueues() {
        let (driver, port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                submit_deadline: Duration::from_secs(60),
                ..fast_options()
            },
        )
        .expect("driver");
        let original = port.submit_deadline;
        let short = Duration::from_secs(30);
        let capped = port
            .bounded_before(Instant::now() + short)
            .expect("unexpired caller budget");
        assert!(capped.submit_deadline <= short);
        assert_eq!(port.submit_deadline, original);
        let long = port
            .bounded_before(Instant::now() + original + Duration::from_secs(1))
            .expect("long caller budget");
        assert_eq!(long.submit_deadline, original);

        let expired = Instant::now();
        let command_id = CommandId::new(613);
        assert!(matches!(
            port.submit_before(CommandEnvelope::new(command_id, HostCommand::Step), expired),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            port.command_status_before(command_id, expired),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        assert!(matches!(
            port.inspect_agent_before(AgentUid(1), 0, expired),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            port.inspect_agent_for_hud_before(AgentUid(1), expired),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            port.inspect_brain_activity_before(AgentUid(1), expired),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            port.inspect_genome_page_before(AgentUid(1), 0, 0, expired),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            port.inspect_genome_page_before(
                AgentUid(1),
                1,
                0,
                Instant::now() + Duration::from_secs(1)
            ),
            Err(HostAccessError::ProtocolViolation { .. })
        ));
        let request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(613),
            crate::ProjectionRequestRevision::new(1),
            AgentUid(1),
        );
        assert!(matches!(
            port.project_brain_before(&request, expired),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn stalled_owner_inspections_respect_caller_budget() {
        let (driver, port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                submit_deadline: Duration::from_secs(60),
                ..fast_options()
            },
        )
        .expect("driver");
        let started = Instant::now();
        let deadline = started + Duration::from_millis(20);
        assert!(matches!(
            port.inspect_agent_before(AgentUid(1), 0, deadline),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(matches!(
            driver
                .receiver
                .try_recv()
                .expect("actual inspector ingress"),
            IngressMessage::AgentInspection { expires_at, .. }
                if expires_at <= deadline && expires_at <= Instant::now()
        ));
        let deadline = Instant::now() + Duration::from_millis(20);
        assert!(matches!(
            port.inspect_agent_basic_before(AgentUid(1), deadline),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            driver.receiver.try_recv().expect("basic inspector ingress"),
            IngressMessage::AgentInspection { include_genome: false, max_contributors: None, expires_at, .. }
                if expires_at <= deadline && expires_at <= Instant::now()
        ));
        let request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(614),
            crate::ProjectionRequestRevision::new(1),
            AgentUid(1),
        );
        let started = Instant::now();
        let deadline = started + Duration::from_millis(20);
        assert!(matches!(
            port.project_brain_before(&request, deadline),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(matches!(
            driver.receiver.try_recv().expect("actual brain ingress"),
            IngressMessage::BrainProjection { expires_at, .. }
                if expires_at <= deadline && expires_at <= Instant::now()
        ));
    }

    #[test]
    fn expired_queued_brain_projection_is_discarded_before_owner_work() {
        let (mut driver, _) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("driver");
        let request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(615),
            crate::ProjectionRequestRevision::new(1),
            AgentUid(u64::MAX),
        );
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::BrainProjection {
            request: request.clone(),
            expires_at: Instant::now(),
            reply,
        });
        assert!(matches!(
            receive.recv().expect("expired brain reply"),
            Err(HostAccessError::OwnerReadTimeout)
        ));

        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::BrainProjection {
            request,
            expires_at: Instant::now() + Duration::from_secs(1),
            reply,
        });
        assert!(receive.recv().expect("live brain reply").is_ok());
    }

    #[test]
    fn remaining_owner_reads_keep_original_deadlines_and_skip_abandoned_ingress() {
        let (mut driver, port) = paused_query_driver_with_agent();
        let before = driver
            .host()
            .core()
            .capture_host_checkpoint_v1()
            .unwrap()
            .encode()
            .unwrap();
        for query in 0..5 {
            let started = Instant::now();
            let deadline = started + Duration::from_millis(20);
            let bounded = port.bounded_before(deadline).unwrap();
            let result = match query {
                0 => bounded.debug_agents(AgentDebugQuery::default()).map(|_| ()),
                1 => bounded.request_replay_world_digest(),
                2 => bounded.scientific_digest_v1().map(|_| ()),
                3 => bounded.scientific_digest_cut().map(|_| ()),
                4 => bounded.world_digests().map(|_| ()),
                _ => unreachable!(),
            };
            assert!(matches!(result, Err(HostAccessError::OwnerReadTimeout)));
            assert!(started.elapsed() < Duration::from_secs(1));
            let queued = driver
                .receiver
                .try_recv()
                .expect("actual public API ingress");
            let expires_at = match &queued {
                IngressMessage::DebugAgents { expires_at, .. } if query == 0 => *expires_at,
                IngressMessage::RequestReplayDigest { expires_at, .. } if query == 1 => *expires_at,
                IngressMessage::ScientificDigest { expires_at, .. } if query == 2 || query == 3 => {
                    *expires_at
                }
                IngressMessage::WorldDigests { expires_at, .. } if query == 4 => *expires_at,
                _ => panic!("wrong owner read entered ingress"),
            };
            assert!(expires_at <= deadline && expires_at <= Instant::now());
            driver.process_ingress(queued);
            assert_eq!(
                driver
                    .host()
                    .core()
                    .capture_host_checkpoint_v1()
                    .unwrap()
                    .encode()
                    .unwrap(),
                before,
                "an abandoned read must preserve the complete paused owner cut"
            );
            assert!(matches!(
                driver.receiver.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));
        }
    }

    #[test]
    fn queued_owner_observations_discard_expiry_and_preserve_live_results() {
        let (mut driver, port) = paused_query_driver_with_agent();
        let expected = driver.host().core().scientific_digest_cut().unwrap();
        let expected_physical = driver
            .host()
            .core()
            .world()
            .characterization_digest_v0()
            .unwrap();
        let expected_agent = driver
            .host()
            .core()
            .debug_agents(AgentDebugQuery::default())
            .unwrap()[0]
            .agent_uid;
        for expired in [true, false] {
            let expires_at = if expired {
                Instant::now()
            } else {
                Instant::now() + Duration::from_secs(30)
            };
            let (reply, debug) = std::sync::mpsc::channel();
            assert!(
                port.sender
                    .try_send(IngressMessage::DebugAgents {
                        query: AgentDebugQuery {
                            limit: Some(1),
                            ..AgentDebugQuery::default()
                        },
                        expires_at,
                        reply,
                    })
                    .is_ok()
            );
            let (reply, scientific) = std::sync::mpsc::channel();
            assert!(
                port.sender
                    .try_send(IngressMessage::ScientificDigest { expires_at, reply })
                    .is_ok()
            );
            let (reply, physical) = std::sync::mpsc::channel();
            assert!(
                port.sender
                    .try_send(IngressMessage::WorldDigests { expires_at, reply })
                    .is_ok()
            );
            driver.step(ManualInstant::from_nanos(0)).unwrap();
            let debug = debug.try_recv().unwrap();
            let scientific = scientific.try_recv().unwrap();
            let physical = physical.try_recv().unwrap();
            if expired {
                assert!(matches!(debug, Err(HostAccessError::OwnerReadTimeout)));
                assert!(matches!(scientific, Err(HostAccessError::OwnerReadTimeout)));
                assert!(matches!(physical, Err(HostAccessError::OwnerReadTimeout)));
            } else {
                let debug = debug.unwrap();
                assert_eq!(debug.len(), 1);
                assert_eq!(debug[0].agent_uid, expected_agent);
                let scientific = scientific.unwrap();
                assert_eq!(scientific.digest, expected.digest);
                assert_eq!(scientific.session_id, expected.session_id);
                assert_eq!(scientific.scientific_revision, expected.scientific_revision);
                assert_eq!(scientific.config_revision, expected.config_revision);
                let physical = physical.unwrap();
                assert_eq!(physical.0, expected_physical);
                assert_eq!(physical.1, expected.digest);
            }
        }
    }

    #[test]
    fn expired_replay_digest_request_preserves_full_checkpoint_availability() {
        let (mut driver, port) = paused_query_driver_with_agent();
        let before = driver.host().core().capture_host_checkpoint_v1().unwrap();
        let bytes = before.encode().unwrap();
        let (reply, expired) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::RequestReplayDigest {
                    expires_at: Instant::now(),
                    reply,
                })
                .is_ok()
        );
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        assert!(matches!(
            expired.try_recv().unwrap(),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert_eq!(
            driver
                .host()
                .core()
                .capture_host_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap(),
            bytes
        );

        let (reply, live) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::RequestReplayDigest {
                    expires_at: Instant::now() + Duration::from_secs(30),
                    reply,
                })
                .is_ok()
        );
        driver.step(ManualInstant::from_nanos(0)).unwrap();
        live.try_recv().unwrap().unwrap();
        assert!(matches!(
            driver.host().core().capture_host_checkpoint_v1(),
            Err(HostCheckpointError::World(
                scriptbots_core::WorldCheckpointError::DeferredHostOutput {
                    field: "host.persistence_tail"
                }
            ))
        ));
        assert_eq!(
            &driver.host().core().scientific_digest_v1().unwrap(),
            before.world_checkpoint().source_digest(),
            "live instrumentation changes deferred work without advancing science"
        );
        let admitted = queue_command(&port, 617, HostCommand::Step);
        for _ in 0..4 {
            driver.step(ManualInstant::from_nanos(1)).unwrap();
        }
        admitted.try_recv().unwrap().unwrap();
        let after = driver.host().core().capture_host_checkpoint_v1().unwrap();
        assert_eq!(after.tick(), scriptbots_core::Tick(1));
        assert_ne!(
            after.world_checkpoint().source_digest(),
            before.world_checkpoint().source_digest()
        );
    }

    #[test]
    fn browser_brain_activity_expiry_and_absent_epoch_come_from_owner_ingress() {
        let (mut driver, _) = ChannelHostDriver::new(test_host(true), fast_options()).unwrap();
        let source = driver.host.core().latest_snapshot();
        let digest = driver.host.core().scientific_digest_v1().unwrap();
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::BrainActivity {
            uid: AgentUid(u64::MAX),
            expires_at: Instant::now(),
            reply,
        });
        assert!(matches!(
            receive.recv().unwrap(),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::BrainActivity {
            uid: AgentUid(u64::MAX),
            expires_at: Instant::now() + Duration::from_secs(1),
            reply,
        });
        let detail = receive.recv().unwrap().unwrap();
        assert_eq!(detail.source.epoch, source.world.epoch.to_string());
        assert_eq!(
            detail.source.session_id,
            source.session_id.get().to_string()
        );
        assert!(matches!(
            detail.outcome,
            crate::inspector::BrainActivityOutcome::Unavailable {
                reason: scriptbots_core::BrainInspectionUnavailable::MissingAgent,
            }
        ));
        assert_eq!(driver.host.core().scientific_digest_v1().unwrap(), digest);
    }

    #[test]
    fn browser_genome_expiry_and_absent_epoch_come_from_owner_ingress() {
        let (mut driver, _) = ChannelHostDriver::new(test_host(true), fast_options()).unwrap();
        let source = driver.host.core().latest_snapshot();
        let digest = driver.host.core().scientific_digest_v1().unwrap();
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::GenomeInspection {
            uid: AgentUid(u64::MAX),
            locus_offset: 0,
            delta_offset: 0,
            expires_at: Instant::now(),
            reply,
        });
        assert!(matches!(
            receive.recv().unwrap(),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::GenomeInspection {
            uid: AgentUid(u64::MAX),
            locus_offset: 0,
            delta_offset: 0,
            expires_at: Instant::now() + Duration::from_secs(1),
            reply,
        });
        let detail = receive.recv().unwrap().unwrap();
        assert_eq!(detail.uid, u64::MAX.to_string());
        assert_eq!(detail.source.epoch, source.world.epoch.to_string());
        assert_eq!(
            detail.source.session_id,
            source.session_id.get().to_string()
        );
        assert!(matches!(
            detail.outcome,
            crate::inspector::GenomeInspectionOutcome::Unavailable {
                reason: crate::inspector::GenomeInspectionUnavailable::MissingAgent
            }
        ));
        assert_eq!(driver.host.core().scientific_digest_v1().unwrap(), digest);
        assert_eq!(
            driver.host.core().latest_snapshot().revision,
            source.revision
        );
    }

    #[test]
    fn retained_brain_acknowledgement_survives_caller_deadline() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("driver");
        let request = BrainProjectionRequest::focused(
            crate::ProjectionClientId::new(616),
            crate::ProjectionRequestRevision::new(1),
            AgentUid(u64::MAX),
        );
        let deadline = Instant::now() + Duration::from_millis(20);
        let receiver = port
            .begin_brain_projection_before(&request, deadline)
            .expect("request enqueued");
        while Instant::now() < deadline {
            std::thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
        }
        assert!(matches!(
            receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        let queued = driver.receiver.try_recv().expect("one request queued");
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        driver.process_ingress(queued);
        assert!(matches!(
            receiver.recv().expect("owner acknowledgement"),
            Err(HostAccessError::OwnerReadTimeout)
        ));
    }

    #[test]
    fn expired_queued_inspections_are_discarded_before_owner_work() {
        let (mut driver, _) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("driver");
        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::AgentInspection {
            uid: AgentUid(u64::MAX),
            max_contributors: Some(0),
            genome_offset: 0,
            include_genome: true,
            expires_at: Instant::now(),
            reply,
        });
        assert!(matches!(
            receive.recv().expect("expired reply"),
            Err(HostAccessError::OwnerReadTimeout)
        ));

        let (reply, receive) = std::sync::mpsc::channel();
        driver.process_ingress(IngressMessage::AgentInspection {
            uid: AgentUid(u64::MAX),
            max_contributors: Some(0),
            genome_offset: 0,
            include_genome: true,
            expires_at: Instant::now() + Duration::from_secs(1),
            reply,
        });
        assert!(matches!(receive.recv().expect("live reply"), Ok((0, None))));
    }

    #[test]
    fn bounded_clone_cannot_renew_an_elapsed_caller_deadline() {
        let (driver, port) =
            ChannelHostDriver::new(test_host(true), fast_options()).expect("driver");
        let deadline = Instant::now() + Duration::from_millis(20);
        let bounded = port
            .bounded_before(deadline)
            .expect("initial caller budget");
        while Instant::now() < deadline {
            std::thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
        }
        assert!(matches!(
            bounded.inspect_agent(AgentUid(1), 0),
            Err(HostAccessError::OwnerReadTimeout)
        ));
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        assert!(port.caller_deadline.is_none());
    }

    #[test]
    fn status_reply_timeout_after_busy_authority_is_typed_and_keeps_command_id() {
        let command_id = CommandId::new(612);
        let submit_deadline = Duration::from_millis(500);
        let (driver, mut port) = ChannelHostDriver::new(
            test_host(true),
            ChannelHostOptions {
                submit_deadline,
                ..fast_options()
            },
        )
        .expect("driver");
        let caller = std::thread::spawn(move || port.command_status(command_id));

        let first = driver
            .receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("initial authority lookup");
        match first {
            IngressMessage::CommandStatus {
                command_id: requested_id,
                reply,
            } => {
                assert_eq!(requested_id, command_id);
                reply
                    .send(Err(HostAccessError::CommandAuthorityLookup {
                        command_id,
                        failure: crate::CommandAuthorityLookupFailure::Busy,
                    }))
                    .expect("busy authority reply");
            }
            IngressMessage::Command { .. }
            | IngressMessage::Wake
            | IngressMessage::GenomeInspection { .. }
            | IngressMessage::BrainActivity { .. }
            | IngressMessage::BrainProjection { .. }
            | IngressMessage::AgentInspection { .. }
            | IngressMessage::DebugAgents { .. }
            | IngressMessage::RequestReplayDigest { .. }
            | IngressMessage::WorldDigests { .. }
            | IngressMessage::CaptureCheckpoint { .. }
            | IngressMessage::CaptureHostCheckpoint { .. }
            | IngressMessage::ScientificDigest { .. } => {
                // ubs:ignore[rust.ownership.panic-macro] — test requires the status lookup.
                panic!("expected command-status lookup")
            }
        }

        let stalled_retry = driver
            .receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("exact status retry");
        assert!(matches!(
            &stalled_retry,
            IngressMessage::CommandStatus {
                command_id: requested_id,
                ..
            } if *requested_id == command_id
        ));
        let error = caller
            .join()
            .expect("status caller")
            .expect_err("stalled authority lookup must time out");
        assert_eq!(
            error,
            HostAccessError::CommandAuthorityLookup {
                command_id,
                failure: crate::CommandAuthorityLookupFailure::Timeout {
                    waited: submit_deadline,
                },
            }
        );
        drop(stalled_retry);
    }

    #[test]
    fn enqueue_cannot_restart_an_expired_outer_submission_deadline() {
        let (driver, port) =
            ChannelHostDriver::new(test_host(false), fast_options()).expect("driver");
        let expired = Instant::now()
            .checked_sub(port.submit_deadline)
            .expect("test deadline subtraction");

        let error = port
            .enqueue(IngressMessage::Wake, expired)
            .expect_err("expired submission must not enter ingress");
        assert!(matches!(error, HostAccessError::ProtocolViolation { .. }));
        assert!(matches!(
            driver.receiver.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn admission_accounting_includes_claim_resolved_by_drive_but_not_exact_retry() {
        let command_id = CommandId::new(62);
        let envelope = CommandEnvelope::new(command_id, HostCommand::Pause);
        let authority = Arc::new(ScriptedChannelAuthority {
            outcomes: Mutex::new(HashMap::from([(
                command_id,
                VecDeque::from([
                    CommandAuthorityLookup::Failed(crate::CommandAuthorityLookupFailure::Pending),
                    CommandAuthorityLookup::Claimed,
                ]),
            )])),
        });
        let (mut driver, port) = ChannelHostDriver::new(
            authority_test_host(
                authority,
                HostCoreOptions::default().archived_command_capacity,
            ),
            fast_options(),
        )
        .expect("channel authority driver");

        let (first_reply, first_receipt) = std::sync::mpsc::channel();
        port.sender
            .try_send(IngressMessage::Command {
                envelope: envelope.clone(),
                reply: first_reply,
            })
            .expect("first authority ingress");
        let first = driver
            .step(ManualInstant::from_nanos(0))
            .expect("claim resolves during owner drive");
        assert_eq!(first.admitted, 1);
        assert!(matches!(
            first_receipt.recv().expect("first authority reply"),
            Err(HostAccessError::CommandAuthorityLookup {
                command_id: pending_id,
                failure: crate::CommandAuthorityLookupFailure::Pending,
            }) if pending_id == command_id
        ));

        let (retry_reply, retry_receipt) = std::sync::mpsc::channel();
        port.sender
            .try_send(IngressMessage::Command {
                envelope,
                reply: retry_reply,
            })
            .expect("exact retry ingress");
        let retry = driver
            .step(ManualInstant::from_nanos(1))
            .expect("exact retry boundary");
        assert_eq!(retry.admitted, 0);
        let status = retry_receipt
            .recv()
            .expect("exact retry reply")
            .expect("exact retry status");
        assert_eq!(status.command_id(), command_id);
        assert!(matches!(status.application(), ApplicationState::Applied(_)));
    }

    #[test]
    fn zero_ingress_drain_budget_is_rejected() {
        let result = ChannelHostDriver::new(
            test_host(false),
            ChannelHostOptions {
                ingress_drain_budget: 0,
                ..ChannelHostOptions::default()
            },
        );
        assert!(matches!(
            result,
            Err(ChannelHostOptionsError::EmptyIngressDrainBudget)
        ));
    }

    #[test]
    fn retained_wake_consumes_budget_before_newer_ingress() {
        let (mut driver, port) = ChannelHostDriver::new(
            test_host(false),
            ChannelHostOptions {
                ingress_capacity: 1,
                ingress_drain_budget: 1,
                ..ChannelHostOptions::default()
            },
        )
        .expect("driver");
        driver
            .retain_waited_ingress(IngressMessage::Wake)
            .expect("one retained wake");

        let (reply, receipt) = std::sync::mpsc::channel();
        assert!(
            port.sender
                .try_send(IngressMessage::Command {
                    envelope: CommandEnvelope::new(
                        CommandId::new(9_999),
                        HostCommand::SetSpeed(-1.0),
                    ),
                    reply,
                })
                .is_ok()
        );

        let first = driver
            .step(ManualInstant::from_nanos(1))
            .expect("retained-wake boundary");
        assert_eq!(first.admitted, 0);
        assert!(first.drove);
        assert!(matches!(
            receipt.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));

        let next_due = driver.host.next_deadline().expect("next running deadline");
        let second = driver.step(next_due).expect("queued-command boundary");
        assert_eq!(second.admitted, 0);
        let status = receipt
            .recv_timeout(Duration::from_secs(1))
            .expect("queued command reply")
            .expect("authoritative validation rejection");
        assert_eq!(status.command_id(), CommandId::new(9_999));
    }

    #[test]
    fn producer_refill_cannot_starve_a_due_drive_boundary() {
        let (mut driver, port) =
            ChannelHostDriver::new(test_host(false), ChannelHostOptions::default())
                .expect("driver");
        let primed = driver
            .step(ManualInstant::from_nanos(1))
            .expect("prime fixed cadence");
        assert!(primed.drove);
        let due = driver.host.next_deadline().expect("armed fixed deadline");
        let deadlines_before = driver.host.total_scheduled_deadlines();

        for offset in 0..DEFAULT_CHANNEL_INGRESS_CAPACITY {
            let (reply, _receipt) = std::sync::mpsc::channel();
            let command_id =
                CommandId::new(10_000 + u128::try_from(offset).expect("test offset fits u128"));
            assert!(
                port.sender
                    .try_send(IngressMessage::Command {
                        envelope: CommandEnvelope::new(command_id, HostCommand::SetSpeed(-1.0),),
                        reply,
                    })
                    .is_ok(),
                "the initial ingress fill must fit exactly"
            );
        }

        // Hold the first mirrored-status write until a producer has refilled
        // the slot freed by the first receive. This makes the sustained refill
        // deterministic without an infinite producer or timing assumptions.
        let statuses = Arc::clone(&port.statuses);
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (refilled_tx, refilled_rx) = std::sync::mpsc::channel();
        let status_lock = std::thread::spawn(move || {
            let guard = statuses.read().expect("status board lock");
            locked_tx.send(()).expect("lock acquisition signal");
            refilled_rx.recv().expect("producer refill signal");
            drop(guard);
        });
        locked_rx.recv().expect("status board lock acquired");

        let sender = port.sender.clone();
        let (last_reply, last_receipt) = std::sync::mpsc::channel();
        let refill = std::thread::spawn(move || {
            assert!(
                sender
                    .send(IngressMessage::Command {
                        envelope: CommandEnvelope::new(
                            CommandId::new(20_000),
                            HostCommand::SetSpeed(-1.0),
                        ),
                        reply: last_reply,
                    })
                    .is_ok(),
                "owner must remain connected"
            );
            refilled_tx.send(()).expect("producer refill signal");
        });

        let first = driver.step(due).expect("first bounded boundary");
        refill.join().expect("refill producer");
        status_lock.join().expect("status lock holder");

        assert_eq!(
            first.admitted, 0,
            "validation rejections must not be counted as admissions"
        );
        assert!(first.drove, "the due host deadline must still advance");
        assert_eq!(
            driver.host.total_scheduled_deadlines(),
            deadlines_before + 1,
            "the refilled ingress queue must not hide the elapsed cadence deadline"
        );
        assert!(
            driver.host.next_deadline().is_some_and(|next| next > due),
            "the fixed deadline must advance beyond the flooded boundary"
        );
        assert!(
            matches!(
                last_receipt.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ),
            "the refilled command must preserve FIFO for the next boundary"
        );

        let next_due = driver.host.next_deadline().expect("next running deadline");
        let second = driver.step(next_due).expect("second bounded boundary");
        assert_eq!(second.admitted, 0);
        let status = last_receipt
            .recv_timeout(Duration::from_secs(1))
            .expect("refilled command reply")
            .expect("authoritative validation rejection");
        assert_eq!(status.command_id(), CommandId::new(20_000));
        // Keep the controller connected through both flooded drive boundaries.
        drop(port);
    }

    #[test]
    fn settled_channel_receipts_do_not_reload_evicted_command_authority() {
        let first_id = CommandId::new(71);
        let authority = Arc::new(ScriptedChannelAuthority {
            outcomes: Mutex::new(HashMap::from([
                (
                    first_id,
                    VecDeque::from([
                        CommandAuthorityLookup::Claimed,
                        CommandAuthorityLookup::Failed(crate::CommandAuthorityLookupFailure::Busy),
                    ]),
                ),
                (
                    CommandId::new(72),
                    VecDeque::from([CommandAuthorityLookup::Claimed]),
                ),
            ])),
        });
        let (mut driver, mut port) =
            ChannelHostDriver::new(authority_test_host(authority, 1), fast_options()).unwrap();
        for (id, now) in [(71, 0), (72, 2)] {
            let receipt = queue_command(&port, id, HostCommand::Pause);
            driver.step(ManualInstant::from_nanos(now)).unwrap();
            receipt.try_recv().unwrap().unwrap();
            driver.step(ManualInstant::from_nanos(now + 1)).unwrap();
        }
        driver.step(ManualInstant::from_nanos(4)).unwrap();
        let mirrored = port.command_status(first_id).unwrap().unwrap();
        assert_eq!(mirrored.journal(), &crate::JournalState::CommittedVolatile);
        // The second ID evicted the first from the real host archive. Its first
        // external lookup must still be available to an explicit owner read.
        assert!(matches!(
            driver.port.command_status(first_id),
            Err(HostAccessError::CommandAuthorityLookup {
                failure: crate::CommandAuthorityLookupFailure::Busy,
                ..
            })
        ));
    }

    #[test]
    fn status_board_evicts_finished_first() {
        let mut board = StatusBoard::new(ShutdownCommitRequirement::CommittedVolatile);
        let finished = CommandStatus::rejected(
            CommandId::new(71),
            RejectionReason::Validation {
                message: "x".to_owned(),
            },
        )
        .expect("valid rejection");
        board.insert(finished, 2);
        let admitted = CommandStatus::try_new(
            CommandId::new(72),
            Some(crate::AdmissionSequence::new(1)),
            ApplicationState::Admitted,
            crate::JournalState::NotRequired,
        )
        .expect("valid admitted");
        board.insert(admitted, 2);
        let admitted_two = CommandStatus::try_new(
            CommandId::new(73),
            Some(crate::AdmissionSequence::new(2)),
            ApplicationState::Admitted,
            crate::JournalState::NotRequired,
        )
        .expect("valid admitted");
        board.insert(admitted_two, 2);
        assert!(board.get(CommandId::new(71)).is_none());
        assert!(board.get(CommandId::new(72)).is_some());
        assert!(board.get(CommandId::new(73)).is_some());
    }

    #[test]
    fn archived_retry_cannot_strand_a_retained_admitted_status() {
        fn process(driver: &mut ChannelHostDriver, envelope: CommandEnvelope) -> CommandStatus {
            let (reply, receipt) = std::sync::mpsc::channel();
            driver.process_ingress(IngressMessage::Command { envelope, reply });
            receipt
                .recv()
                .expect("authoritative admission reply")
                .expect("host remains available")
        }

        let (mut driver, mut port) = ChannelHostDriver::new(
            test_host(false),
            ChannelHostOptions {
                status_board_capacity: 1,
                ..fast_options()
            },
        )
        .expect("driver");

        let archived_id = CommandId::new(74);
        let archived_envelope = CommandEnvelope::new(archived_id, HostCommand::Pause);
        let admitted = process(&mut driver, archived_envelope.clone());
        assert!(matches!(admitted.application(), ApplicationState::Admitted));

        driver
            .step(ManualInstant::from_nanos(1))
            .expect("pause applies");
        driver
            .step(ManualInstant::from_nanos(2))
            .expect("volatile journal receipt settles");
        let archived = port
            .command_status(archived_id)
            .expect("mirrored lookup")
            .expect("settled pause retained");
        assert!(matches!(
            archived.application(),
            ApplicationState::Applied(_)
        ));
        assert!(status_is_finished(
            &archived,
            ShutdownCommitRequirement::CommittedVolatile
        ));

        // Fresh A displaces terminal B from both retention structures. An
        // archived retry of B then made the old FIFO drop A while the board
        // protected admitted A by immediately evicting terminal B again.
        let retained_id = CommandId::new(75);
        let retained = process(
            &mut driver,
            CommandEnvelope::new(retained_id, HostCommand::SetSpeed(2.0)),
        );
        assert!(matches!(retained.application(), ApplicationState::Admitted));

        let retry = process(&mut driver, archived_envelope);
        assert_eq!(retry, archived);
        assert!(
            port.statuses
                .read()
                .expect("status board lock")
                .get(archived_id)
                .is_none(),
            "the terminal retry must evict itself before the retained admission"
        );
        assert!(matches!(
            port.command_status(retained_id)
                .expect("mirrored lookup")
                .expect("admitted status retained")
                .application(),
            ApplicationState::Admitted
        ));

        let report = driver
            .step(ManualInstant::from_nanos(3))
            .expect("retained command applies");
        assert!(report.drove);
        let authoritative = driver
            .port
            .command_status(retained_id)
            .expect("authoritative lookup")
            .expect("authoritative status retained");
        assert!(matches!(
            authoritative.application(),
            ApplicationState::Applied(_)
        ));
        let mirrored = port
            .command_status(retained_id)
            .expect("mirrored lookup")
            .expect("board-retained status must remain available");
        assert_eq!(
            mirrored, authoritative,
            "the board must mirror the exact authoritative terminal status"
        );
    }

    #[test]
    fn host_accepts_caller_bound_persistence_session() {
        /// Minimal same-thread journal double for constructor tests.
        #[derive(Debug, Default)]
        struct NullTestJournal;

        impl crate::JournalPort for NullTestJournal {
            fn try_admit(
                &mut self,
                _batch: &std::sync::Arc<crate::JournalBatch>,
            ) -> crate::JournalAdmission {
                crate::JournalAdmission::Full {
                    batch_id: crate::JournalBatchId::default(),
                    capacity: 0,
                }
            }

            fn poll_receipts(&mut self, _limit: usize) -> Vec<crate::JournalReceipt> {
                Vec::new()
            }
        }

        fn persistence_disabled_world() -> scriptbots_core::WorldState {
            scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(0x5eed_cafe),
                persistence_interval: 0,
                ..ScriptBotsConfig::default()
            })
            .expect("deterministic test world")
        }

        let world = persistence_disabled_world();
        let persistence = world
            .bind_persistence(Box::new(scriptbots_core::NullPersistence))
            .expect("one-shot binding");
        let core = HostCore::with_journal_and_persistence(
            HostSessionId::new(9),
            world,
            HostCoreOptions::default(),
            Box::new(NullTestJournal),
            persistence,
        )
        .expect("caller-bound session must construct");
        assert_eq!(core.world_tick(), scriptbots_core::Tick(0));

        let session_world = persistence_disabled_world();
        let wrong_session = session_world
            .bind_persistence(Box::new(scriptbots_core::NullPersistence))
            .expect("wrong-world fixture binding");
        let wrong_world = persistence_disabled_world();
        let wrong_pair = HostCore::with_journal_and_persistence(
            HostSessionId::new(10),
            wrong_world,
            HostCoreOptions::default(),
            Box::new(NullTestJournal),
            wrong_session,
        );
        assert!(matches!(
            wrong_pair,
            Err(crate::HostCoreBuildError::Persistence(
                scriptbots_core::PersistenceSessionError::WrongWorld
            ))
        ));

        let conflicting_world = persistence_disabled_world();
        let _existing_session = conflicting_world
            .bind_persistence(Box::new(scriptbots_core::NullPersistence))
            .expect("first binding");
        let conflicting = HostCore::with_journal(
            HostSessionId::new(11),
            conflicting_world,
            HostCoreOptions::default(),
            Box::new(NullTestJournal),
        );
        assert!(matches!(
            conflicting,
            Err(crate::HostCoreBuildError::Persistence(
                scriptbots_core::PersistenceSessionError::AlreadyBound
            ))
        ));
    }
}
