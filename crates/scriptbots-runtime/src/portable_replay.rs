//! Bounded, detached reconstruction of a recorded native interval.
//!
//! Native and browser callers use the same checkpoint, ordered-input and endpoint
//! verification. A caller supplies its supported brain registry; this module never
//! opens a database, contacts an owner, or grants authority to a recorded command.

use base64::Engine as _;
use scriptbots_core::{
    BrainRegistry, ConfigAuditEntry, ControlCommand, ScriptBotsConfig, Tick, WorldCheckpointV1,
    WorldDigestV1, WorldHostCheckpointV1, WorldState,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::{
    AppliedCommand, AppliedScientificCommand, ConfigRevision, HostCheckpointV1, HostSessionId,
    ScientificRevision,
};

/// Existing native portable-replay envelope identifier.
pub const PORTABLE_REPLAY_SCHEMA: &str = "scriptbots.portable-replay.v1";
/// Maximum encoded package admitted by either consumer.
pub const MAX_PORTABLE_REPLAY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum completed scientific transitions verified for one package.
pub const MAX_EVENT_REVIEW_TICKS: u64 = 1_024;
const MAX_CHECKPOINT_DESCRIPTOR_BYTES: usize = 16 * 1024;
const MAX_CHECKPOINT_PREVIEW_BYTES: usize = 16 * 1024 * 1024;
const MAX_CHECKPOINT_PREVIEW_GRID_CELLS: u64 = 262_144;
const MAX_CHECKPOINT_PREVIEW_HISTORY: usize = 10_000;
const MAX_INPUT_SECTION_BYTES: usize = 4 * 1024 * 1024;
/// Maximum configuration operations in one portable interval.
pub const MAX_CONFIG_ENTRIES: usize = 64;
/// Maximum scientific operations in one portable interval.
pub const MAX_SCIENTIFIC_INPUTS: usize = 4096;

/// A refusal preserves the native service's error classification.
#[derive(Debug, thiserror::Error)]
pub enum PortableReplayError {
    /// The package, source identity or recorded inputs are not admissible.
    #[error("{0}")]
    BadRequest(String),
    /// Recorded science or configuration disagrees with its claimed boundary.
    #[error("{0}")]
    InvalidPatch(String),
    /// A bounded package, state or input exceeds its admission policy.
    #[error("{0}")]
    PayloadTooLarge(String),
    /// A codec or scientific-state operation could not complete.
    #[error("{0}")]
    Serialization(String),
    /// A recorded patch names a configuration path that does not exist.
    #[error("unknown configuration path: {0}")]
    UnknownPath(String),
}

impl PortableReplayError {
    fn serialization(error: impl std::fmt::Display) -> Self {
        Self::Serialization(error.to_string())
    }
}

fn invalid(message: impl std::fmt::Display) -> PortableReplayError {
    PortableReplayError::BadRequest(format!("invalid portable replay: {message}"))
}

fn checkpoint_restore_error(error: scriptbots_core::WorldCheckpointError) -> PortableReplayError {
    match error {
        scriptbots_core::WorldCheckpointError::RegistryMismatch { .. } => {
            PortableReplayError::BadRequest(format!(
                "checkpoint registry does not match the compiled application adapters: {error}"
            ))
        }
        _ => PortableReplayError::serialization(error),
    }
}

/// Wire-compatible metadata for the independently checksummed saved checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointDescriptor {
    /// Original acknowledged checkpoint identity.
    pub checkpoint_id: String,
    /// Completed tick of the saved cut.
    pub tick: u64,
    /// Number of live stable agents in the saved cut.
    pub agent_count: usize,
    /// Saved scientific digest, distinct from either byte checksum.
    pub world_digest_v1: String,
    /// Exact decoded checkpoint byte count.
    pub byte_size: u64,
    /// BLAKE3 checksum of the exact checkpoint bytes.
    pub checksum_blake3: String,
    /// SHA-256 checksum of the exact checkpoint bytes.
    pub checksum_sha256: String,
    /// Science-only or complete-owner checkpoint schema.
    pub schema: String,
    /// Original capture timestamp; not a replay-time claim.
    pub created_at_utc: String,
    /// Optional original description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// An ordered scientific operation with no authority over its original owner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplayScientificInput {
    /// Original application boundary and revisions.
    pub boundary: AppliedCommand,
    /// Operation applied at that boundary.
    pub command: ControlCommand,
}

impl From<&AppliedScientificCommand> for ReplayScientificInput {
    fn from(value: &AppliedScientificCommand) -> Self {
        Self {
            boundary: value.boundary(),
            command: value.command().clone(),
        }
    }
}

impl ReplayScientificInput {
    /// Original completed-tick application boundary.
    #[must_use]
    pub fn boundary(&self) -> AppliedCommand {
        self.boundary
    }

    /// Recorded operation, not a request to a live owner.
    #[must_use]
    pub fn command(&self) -> &ControlCommand {
        &self.command
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    schema: &'a str,
    checksum_blake3: String,
    #[serde(borrow)]
    payload: &'a RawValue,
}

/// Existing native wire payload, shared by native producers and both consumers.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableReplayPackage {
    /// Original owner's session, encoded as a lossless decimal string.
    #[serde(with = "decimal_session")]
    pub source_session_id: HostSessionId,
    /// Original acknowledged cut descriptor.
    #[serde(deserialize_with = "read_descriptor")]
    pub checkpoint: CheckpointDescriptor,
    /// Standard padded base64 of the exact saved checkpoint.
    pub checkpoint_base64: String,
    /// Scientific revision at the saved cut.
    pub source_scientific_revision: ScientificRevision,
    /// Configuration revision at the saved cut.
    pub source_config_revision: ConfigRevision,
    /// Persistence cadence used solely to interpret recorded patches.
    pub source_persistence_interval: u32,
    /// Complete scientific digest at the captured endpoint.
    #[serde(deserialize_with = "read_descriptor")]
    pub endpoint: WorldDigestV1,
    /// Scientific revision at that endpoint.
    pub endpoint_scientific_revision: ScientificRevision,
    /// Configuration revision at that endpoint.
    pub endpoint_config_revision: ConfigRevision,
    /// Complete, ordered configuration changes in the captured interval.
    #[serde(deserialize_with = "read_input_list::<_, _, MAX_CONFIG_ENTRIES>")]
    pub config_audit: Vec<ConfigAuditEntry>,
    /// Complete scientific operations, interleaved by observed config revision.
    #[serde(deserialize_with = "read_input_list::<_, _, MAX_SCIENTIFIC_INPUTS>")]
    pub scientific_commands: Vec<ReplayScientificInput>,
}

mod decimal_session {
    use super::HostSessionId;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(session: &HostSessionId, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&session.get())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<HostSessionId, D::Error> {
        let wire = <&str>::deserialize(deserializer)?;
        wire.parse::<u64>()
            .ok()
            .filter(|value| value.to_string() == wire)
            .map(HostSessionId::new)
            .ok_or_else(|| {
                serde::de::Error::custom("source session must be a canonical decimal u64 string")
            })
    }
}

fn read_descriptor<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    de: D,
) -> Result<T, D::Error> {
    use serde::de::Error as _;
    let raw = <&RawValue>::deserialize(de)?;
    if raw.get().len() > MAX_CHECKPOINT_DESCRIPTOR_BYTES {
        return Err(D::Error::custom(
            "portable replay descriptor exceeds its byte limit",
        ));
    }
    serde_json::from_str(raw.get()).map_err(D::Error::custom)
}

fn read_input_list<'de, D, T, const N: usize>(de: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    use serde::de::{Error as _, SeqAccess, Visitor};
    struct BoundedList<T, const N: usize>(std::marker::PhantomData<T>);
    impl<'a, T: Deserialize<'a>, const N: usize> Visitor<'a> for BoundedList<T, N> {
        type Value = Vec<T>;
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(fmt, "at most {N} replay inputs")
        }
        fn visit_seq<A: SeqAccess<'a>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut out = Vec::new();
            while out.len() < N {
                match seq.next_element()? {
                    Some(entry) => out.push(entry),
                    None => return Ok(out),
                }
            }
            if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(A::Error::custom("portable replay input count exceeds limit"));
            }
            Ok(out)
        }
    }
    let raw = <&RawValue>::deserialize(de)?;
    if raw.get().len() > MAX_INPUT_SECTION_BYTES {
        return Err(D::Error::custom(
            "portable replay input section exceeds byte limit",
        ));
    }
    serde::Deserializer::deserialize_seq(
        &mut serde_json::Deserializer::from_str(raw.get()),
        BoundedList::<T, N>(std::marker::PhantomData),
    )
    .map_err(D::Error::custom)
}

#[derive(Default)]
struct BoundedPayload(Vec<u8>);

impl std::io::Write for BoundedPayload {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > (MAX_PORTABLE_REPLAY_BYTES - 256).saturating_sub(self.0.len()) {
            return Err(std::io::Error::other("portable replay payload too large"));
        }
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl PortableReplayPackage {
    /// Encode the original envelope without changing its schema or checksum rules.
    /// Producers must independently decode and seek the result before publication.
    pub fn encode(&self) -> Result<Vec<u8>, PortableReplayError> {
        let mut payload = BoundedPayload::default();
        serde_json::to_writer(&mut payload, self).map_err(|error| {
            if error.is_io() {
                PortableReplayError::PayloadTooLarge("portable replay exceeds its byte limit".into())
            } else {
                PortableReplayError::serialization(error)
            }
        })?;
        let payload: &RawValue =
            serde_json::from_slice(&payload.0).map_err(PortableReplayError::serialization)?;
        serde_json::to_vec(&Envelope {
            schema: PORTABLE_REPLAY_SCHEMA,
            checksum_blake3: blake3::hash(payload.get().as_bytes()).to_hex().to_string(),
            payload,
        })
        .map_err(PortableReplayError::serialization)
    }
}

enum SavedCheckpoint {
    Science(Box<WorldCheckpointV1>),
    Host(Box<HostCheckpointV1>),
}

impl SavedCheckpoint {
    fn science(&self) -> &WorldCheckpointV1 {
        match self {
            Self::Science(checkpoint) => checkpoint,
            Self::Host(checkpoint) => checkpoint.world_checkpoint(),
        }
    }

    fn restore<R>(&self, registry: &R) -> Result<WorldState, PortableReplayError>
    where
        R: Fn(&WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError>,
    {
        let science = self.science();
        let registry = registry(science)?;
        let world = match self {
            Self::Science(checkpoint) => WorldState::restore_checkpoint_v1(checkpoint, registry)
                .map_err(checkpoint_restore_error)?,
            Self::Host(checkpoint) => checkpoint
                .restore_science_projection(registry)
                .map_err(PortableReplayError::serialization)?,
        };
        if &world
            .world_digest_v1()
            .map_err(PortableReplayError::serialization)?
            != science.source_digest()
        {
            return Err(PortableReplayError::InvalidPatch(
                "reconstructed checkpoint scientific digest differs from its saved cut".into(),
            ));
        }
        Ok(world)
    }
}

/// A bounded decoded package that has no reference to a live owner.
pub struct PortableReplay {
    package: PortableReplayPackage,
    checkpoint: SavedCheckpoint,
}

impl PortableReplay {
    /// Validate exact package/checkpoint bytes and complete input identity before replay.
    #[allow(
        clippy::too_many_lines,
        reason = "one bounded decoder checks the existing nested package and checkpoint contracts"
    )]
    pub fn decode(bytes: &[u8]) -> Result<Self, PortableReplayError> {
        if bytes.is_empty() || bytes.len() > MAX_PORTABLE_REPLAY_BYTES {
            return Err(PortableReplayError::PayloadTooLarge(
                "portable replay file exceeds its byte limit or is empty".into(),
            ));
        }
        let envelope: Envelope<'_> = serde_json::from_slice(bytes).map_err(invalid)?;
        if envelope.schema != PORTABLE_REPLAY_SCHEMA
            || envelope.checksum_blake3
                != blake3::hash(envelope.payload.get().as_bytes())
                    .to_hex()
                    .as_str()
        {
            return Err(invalid("schema or payload checksum differs"));
        }
        let package: PortableReplayPackage =
            serde_json::from_str(envelope.payload.get()).map_err(invalid)?;
        let meta = &package.checkpoint;
        let len = usize::try_from(meta.byte_size).map_err(invalid)?;
        if !valid_checkpoint_id(&meta.checkpoint_id)
            || !meta.checkpoint_id.ends_with(&format!("-t{}", meta.tick))
            || meta
                .description
                .as_ref()
                .is_some_and(|text| text.len() > 4096)
            || len == 0
            || len > MAX_CHECKPOINT_PREVIEW_BYTES
            || package.checkpoint_base64.len() != len.div_ceil(3) * 4
            || meta.agent_count > crate::remote::REMOTE_MAX_AGENTS
        {
            return Err(invalid(
                "checkpoint identity, size or population outside its bounds",
            ));
        }
        let saved_bytes = base64::engine::general_purpose::STANDARD
            .decode(&package.checkpoint_base64)
            .map_err(invalid)?;
        if saved_bytes.len() != len
            || blake3::hash(&saved_bytes).to_hex().as_str() != meta.checksum_blake3
            || compute_sha256(&saved_bytes) != meta.checksum_sha256
        {
            return Err(invalid("checkpoint bytes differ from their descriptor"));
        }
        let checkpoint = match meta.schema.as_str() {
            scriptbots_core::WORLD_CHECKPOINT_V1_SCHEMA => SavedCheckpoint::Science(Box::new(
                WorldCheckpointV1::decode(&saved_bytes).map_err(PortableReplayError::serialization)?,
            )),
            crate::HOST_CHECKPOINT_V1_SCHEMA => SavedCheckpoint::Host(Box::new(
                HostCheckpointV1::decode(&saved_bytes).map_err(PortableReplayError::serialization)?,
            )),
            _ => {
                return Err(PortableReplayError::InvalidPatch(
                    "unsupported checkpoint catalog schema".into(),
                ));
            }
        };
        let science = checkpoint.science();
        if meta.tick != science.tick().0
            || meta.agent_count != science.agent_count()
            || meta.world_digest_v1 != science.source_digest().overall
        {
            return Err(PortableReplayError::InvalidPatch(
                "checkpoint catalog and verified artifact disagree".into(),
            ));
        }
        if let SavedCheckpoint::Host(host) = &checkpoint
            && (host.session_id() != package.source_session_id
                || host.scientific_revision() != package.source_scientific_revision
                || host.config_revision() != package.source_config_revision
                || host.config().persistence_interval != package.source_persistence_interval)
        {
            return Err(invalid(
                "source owner boundaries differ from the complete checkpoint",
            ));
        }
        validate_replay_inputs(
            meta.tick,
            &meta.schema,
            (package.source_scientific_revision, package.source_config_revision),
            package.endpoint.tick,
            (
                package.endpoint_scientific_revision,
                package.endpoint_config_revision,
            ),
            &package.config_audit,
            &package.scientific_commands,
        )?;
        ReplayLimits::REMOTE.validate_config(science.config(), science.agent_count())?;
        Ok(Self {
            package,
            checkpoint,
        })
    }

    /// Verified saved-cut descriptor; the later endpoint still requires a seek.
    #[must_use]
    pub const fn metadata(&self) -> &CheckpointDescriptor {
        &self.package.checkpoint
    }

    /// Scientific checkpoint for selecting the caller's supported registry.
    #[must_use]
    pub fn checkpoint(&self) -> &WorldCheckpointV1 {
        self.checkpoint.science()
    }

    /// Recorded owner identity; it does not confer live control authority.
    #[must_use]
    pub const fn source_session_id(&self) -> HostSessionId {
        self.package.source_session_id
    }

    /// Recorded endpoint, verified independently by every seek.
    #[must_use]
    pub const fn endpoint(&self) -> &WorldDigestV1 {
        &self.package.endpoint
    }

    /// Original source scientific revision.
    #[must_use]
    pub const fn source_scientific_revision(&self) -> ScientificRevision {
        self.package.source_scientific_revision
    }

    /// Original source configuration revision.
    #[must_use]
    pub const fn source_config_revision(&self) -> ConfigRevision {
        self.package.source_config_revision
    }

    /// Reconstruct and verify the entire endpoint before returning the requested cut.
    pub fn seek<R>(&self, target_tick: u64, registry: R) -> Result<WorldState, PortableReplayError>
    where
        R: Fn(&WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError>,
    {
        self.seek_with_policy(target_tick, registry, |_, _| Ok(()))
    }

    /// Seek with additional target-specific admission checks on every proposed config
    /// and completed population. The common native limits always remain in force.
    pub fn seek_with_policy<R, V>(
        &self,
        target_tick: u64,
        registry: R,
        validate_config: V,
    ) -> Result<WorldState, PortableReplayError>
    where
        R: Fn(&WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError>,
        V: Fn(&ScriptBotsConfig, usize) -> Result<(), PortableReplayError>,
    {
        if target_tick < self.metadata().tick || target_tick > self.endpoint().tick.0 {
            return Err(invalid("target tick is outside the captured interval"));
        }
        let science = self.checkpoint.science();
        validate_config(science.config(), science.agent_count())?;
        let target = reconstruct_interval(
            self.checkpoint.restore(&registry)?,
            science,
            &self.package.endpoint,
            &self.package.config_audit,
            &self.package.scientific_commands,
            target_tick,
            self.package.source_persistence_interval,
            self.package.source_config_revision,
            Some(ReplayLimits::REMOTE),
            &registry,
            &validate_config,
        )?;
        // The saved cut precedes later inputs at the same tick. The full endpoint
        // was still verified above, including those same-tick inputs.
        if target_tick == self.metadata().tick {
            drop(target);
            return self.checkpoint.restore(&registry);
        }
        Ok(target)
    }
}

fn valid_checkpoint_id(id: &str) -> bool {
    let Some((nonce, tick)) = id.strip_prefix("ckpt-").and_then(|id| id.split_once("-t")) else {
        return false;
    };
    nonce.len() == 32
        && nonce
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        && tick.parse::<u64>().is_ok_and(|value| value.to_string() == tick)
}

/// Common admission checks for a remote or portable reconstruction.
/// These do not bound transient tick allocations or tick execution time.
#[derive(Clone, Copy)]
pub struct ReplayLimits {
    /// Maximum population at an admitted/completed boundary.
    pub max_agents: usize,
}

/// Pending cohorts tracked before their due scientific transition.
#[derive(Default)]
pub struct ReplayPendingInputs {
    /// Explicit cohort arrivals at the next transition.
    pub arrivals: usize,
    /// Archive selectors are reevaluated after intervening configuration edits.
    pub archive_spawns: Vec<(scriptbots_core::CellSelector, Option<u32>)>,
    /// Last pending closed-world transition, if any.
    pub closed: Option<bool>,
}

impl ReplayLimits {
    /// Unchanged admission policy of native remote canvas reconstruction.
    pub const REMOTE: Self = Self {
        max_agents: crate::remote::REMOTE_MAX_AGENTS,
    };

    /// Refuse an over-limit completed or prospective population.
    pub fn validate_population(self, population: usize) -> Result<(), PortableReplayError> {
        if population > self.max_agents {
            return Err(PortableReplayError::PayloadTooLarge(
                "checkpoint replay exceeds its agent admission bound".into(),
            ));
        }
        Ok(())
    }

    /// Validate world size, retained histories and possible automatic arrivals.
    pub fn validate_config(
        self,
        config: &ScriptBotsConfig,
        population: usize,
    ) -> Result<(), PortableReplayError> {
        validate_checkpoint_preview_config(config, population)?;
        self.validate_population(population)?;
        if !config.closed {
            self.validate_population(config.population_minimum)?;
            if config.population_spawn_interval != 0 {
                self.validate_population(config.population_spawn_count as usize)?;
            }
        }
        Ok(())
    }

    /// Validate the currently reconstructed world.
    pub fn validate_world(self, world: &WorldState) -> Result<(), PortableReplayError> {
        self.validate_config(world.config(), world.agent_count())
    }

    fn validate_arrivals(
        self,
        world: &WorldState,
        pending: usize,
        additional: usize,
    ) -> Result<(), PortableReplayError> {
        let population = world
            .agent_count()
            .checked_add(pending)
            .and_then(|population| population.checked_add(additional))
            .ok_or_else(|| {
                PortableReplayError::PayloadTooLarge(
                    "checkpoint replay population admission overflowed".into(),
                )
            })?;
        self.validate_population(population)
    }

    /// Admit explicit arrivals before an operation can enqueue or allocate them.
    pub fn admit_command(
        self,
        world: &WorldState,
        command: &ControlCommand,
        pending: &mut ReplayPendingInputs,
    ) -> Result<(), PortableReplayError> {
        let mut pending_arrivals = self.pending_arrivals(world, pending)?;
        let arrivals = match command {
            ControlCommand::SpawnAgent { .. } | ControlCommand::SpawnCrossover { .. } => 1,
            ControlCommand::Intervention(command) => {
                match &command.intervention {
                    scriptbots_core::Intervention::InjectCohort { count, .. } => {
                        let count = usize::from(*count);
                        self.validate_arrivals(world, pending_arrivals, count)?;
                        pending.arrivals += count;
                        pending_arrivals += count;
                    }
                    scriptbots_core::Intervention::SpawnFromArchive {
                        selector, headroom, ..
                    } => {
                        let count = Self::archive_spawn_count(world, selector, *headroom)?;
                        self.validate_arrivals(world, pending_arrivals, count)?;
                        pending.archive_spawns.push((selector.clone(), *headroom));
                        pending_arrivals += count;
                    }
                    scriptbots_core::Intervention::SetClosedWorld { closed } => {
                        pending.closed = Some(*closed);
                    }
                    _ => {}
                }
                0
            }
            _ => 0,
        };
        self.validate_arrivals(world, pending_arrivals, arrivals)
    }

    /// Count the exact native archive-selection semantics without materializing cells.
    pub fn archive_spawn_count(
        world: &WorldState,
        selector: &scriptbots_core::CellSelector,
        headroom: Option<u32>,
    ) -> Result<usize, PortableReplayError> {
        let archive = world.archive().ok_or_else(|| {
            PortableReplayError::BadRequest(
                "checkpoint replay requires a retained behavioral archive at resurrection".into(),
            )
        })?;
        let headroom = usize::try_from(headroom.unwrap_or(scriptbots_core::MAX_COHORT_INJECTION))
            .map_err(|error| PortableReplayError::PayloadTooLarge(error.to_string()))?;
        let stop_after = headroom.saturating_add(1);
        let count = match selector {
            scriptbots_core::CellSelector::All => archive.cells.len(),
            scriptbots_core::CellSelector::TopKByQuality(k) => {
                archive.cells.len().min(usize::from(*k))
            }
            scriptbots_core::CellSelector::AxisRange(ranges) => archive
                .cells
                .values()
                .filter(|entry| {
                    ranges.iter().all(|&(axis, lo, hi)| {
                        entry
                            .descriptor
                            .0
                            .get(axis)
                            .is_some_and(|&value| !(value < lo || value > hi))
                    })
                })
                .take(stop_after)
                .count(),
            scriptbots_core::CellSelector::Explicit(ids) => ids
                .iter()
                .filter(|id| archive.cells.contains_key(*id))
                .take(stop_after)
                .count(),
        };
        if count > headroom {
            return Err(PortableReplayError::PayloadTooLarge(
                "checkpoint replay exceeds archive resurrection headroom".into(),
            ));
        }
        Ok(count)
    }

    /// Reevaluate retained selectors against the archive visible at this boundary.
    pub fn pending_arrivals(
        self,
        world: &WorldState,
        pending: &ReplayPendingInputs,
    ) -> Result<usize, PortableReplayError> {
        let mut arrivals = pending.arrivals;
        if world.archive().is_some() {
            for (selector, headroom) in &pending.archive_spawns {
                arrivals = arrivals
                    .checked_add(Self::archive_spawn_count(world, selector, *headroom)?)
                    .ok_or_else(|| {
                        PortableReplayError::PayloadTooLarge(
                            "checkpoint replay population admission overflowed".into(),
                        )
                    })?;
            }
        }
        self.validate_arrivals(world, arrivals, 0)?;
        Ok(arrivals)
    }

    /// Check queued and automatic arrivals before the next science step.
    pub fn validate_step(
        self,
        world: &WorldState,
        pending: &ReplayPendingInputs,
    ) -> Result<(), PortableReplayError> {
        self.validate_world(world)?;
        if world.archive().is_none()
            && let Some((selector, headroom)) = pending.archive_spawns.first()
        {
            Self::archive_spawn_count(world, selector, *headroom)?;
        }
        self.validate_population(self.prospective_population(world, pending)?)
    }
}

/// Validate the unchanged native saved-canvas resource policy.
pub fn validate_checkpoint_preview_config(
    config: &ScriptBotsConfig,
    agent_count: usize,
) -> Result<(), PortableReplayError> {
    let (width, height) = config
        .food_dimensions()
        .map_err(|error| PortableReplayError::InvalidPatch(error.to_string()))?;
    if agent_count > crate::remote::REMOTE_MAX_AGENTS
        || u64::from(width) * u64::from(height) > MAX_CHECKPOINT_PREVIEW_GRID_CELLS
        || config.history_capacity > MAX_CHECKPOINT_PREVIEW_HISTORY
        || config.narrative_capacity > MAX_CHECKPOINT_PREVIEW_HISTORY
    {
        return Err(PortableReplayError::PayloadTooLarge(
            "checkpoint preview exceeds its agent, grid or history admission bound".into(),
        ));
    }
    Ok(())
}

/// Check complete recorded config/scientific input continuity without executing it.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "all input revisions and same-tick partitions must be validated against one source cut"
)]
pub fn validate_replay_inputs(
    source_tick: u64,
    checkpoint_schema: &str,
    (source_scientific_revision, source_config_revision): (ScientificRevision, ConfigRevision),
    endpoint_tick: Tick,
    (endpoint_scientific_revision, endpoint_config_revision): (ScientificRevision, ConfigRevision),
    config_audit: &[ConfigAuditEntry],
    commands: &[ReplayScientificInput],
) -> Result<(), PortableReplayError> {
    let missing = || PortableReplayError::BadRequest(
        "event review needs complete recorded scientific inputs for intervening scientific revisions and their observed configuration revisions".into(),
    );
    let config_count = u64::try_from(config_audit.len()).map_err(|_| missing())?;
    if source_config_revision.checked_next().is_none()
        || endpoint_config_revision.checked_next().is_none()
        || endpoint_config_revision
            .get()
            .checked_sub(source_config_revision.get())
            != Some(config_count)
        || config_audit
            .first()
            .is_some_and(|entry| entry.tick < source_tick)
        || config_audit
            .last()
            .is_some_and(|entry| entry.tick > endpoint_tick.0)
        || config_audit
            .windows(2)
            .any(|entries| entries[0].tick > entries[1].tick)
    {
        return Err(missing());
    }
    let span = endpoint_tick
        .0
        .checked_sub(source_tick)
        .filter(|span| *span <= MAX_EVENT_REVIEW_TICKS)
        .ok_or_else(missing)?;
    let source_revision = source_scientific_revision.get();
    let current_revision = endpoint_scientific_revision.get();
    let mut previous_tick = source_tick;
    let mut previous_config_revision = source_config_revision;
    // Ticks and scientific commands each advance science once. Configuration
    // revisions partition the input stream even when several edits share a tick.
    for (index, entry) in commands.iter().enumerate() {
        if let ControlCommand::Intervention(command) = entry.command()
            && matches!(
                command.intervention,
                scriptbots_core::Intervention::SpawnFromArchive { .. }
            )
            && checkpoint_schema != crate::HOST_CHECKPOINT_V1_SCHEMA
        {
            return Err(PortableReplayError::BadRequest(
                "event review requires a complete source checkpoint with its retained behavioral archive for archive resurrection".into(),
            ));
        }
        let boundary = entry.boundary();
        let elapsed = boundary.tick.0.checked_sub(source_tick);
        let ordinal = u64::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1));
        let expected = elapsed
            .and_then(|ticks| source_revision.checked_add(ticks))
            .and_then(|revision| ordinal.and_then(|ordinal| revision.checked_add(ordinal)));
        let config_index = boundary
            .revisions
            .config
            .get()
            .checked_sub(source_config_revision.get())
            .and_then(|index| usize::try_from(index).ok())
            .filter(|index| *index <= config_audit.len())
            .ok_or_else(missing)?;
        if expected != Some(boundary.revisions.scientific.get())
            || boundary.tick.0 < previous_tick
            || boundary.tick > endpoint_tick
            || boundary.revisions.config < previous_config_revision
            || config_audit[..config_index]
                .last()
                .is_some_and(|entry| entry.tick > boundary.tick.0)
            || config_audit
                .get(config_index)
                .is_some_and(|entry| entry.tick < boundary.tick.0)
            || !matches!(
                entry.command(),
                ControlCommand::AdjustAgentMutationRates { .. }
                    | ControlCommand::SpawnAgent { .. }
                    | ControlCommand::SpawnCrossover { .. }
                    | ControlCommand::Intervention(_)
            )
        {
            return Err(missing());
        }
        previous_tick = boundary.tick.0;
        previous_config_revision = boundary.revisions.config;
    }
    let expected_current = source_revision.checked_add(span).and_then(|revision| {
        u64::try_from(commands.len())
            .ok()
            .and_then(|count| revision.checked_add(count))
    });
    if expected_current != Some(current_revision) {
        return Err(missing());
    }
    Ok(())
}

fn validate_world<V>(
    world: &WorldState,
    limits: Option<ReplayLimits>,
    extra: &V,
) -> Result<(), PortableReplayError>
where
    V: Fn(&ScriptBotsConfig, usize) -> Result<(), PortableReplayError>,
{
    if let Some(limits) = limits {
        limits.validate_world(world)?;
    }
    extra(world.config(), world.agent_count())
}

fn restored_world<R>(
    checkpoint: &WorldCheckpointV1,
    continuity: Option<&WorldHostCheckpointV1>,
    registry: &R,
) -> Result<WorldState, PortableReplayError>
where
    R: Fn(&WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError>,
{
    let registry = registry(checkpoint)?;
    let world = match continuity {
        Some(continuity) => WorldState::restore_host_checkpoint_v1(checkpoint, continuity, registry),
        None => WorldState::restore_checkpoint_v1(checkpoint, registry),
    }
    .map_err(checkpoint_restore_error)?;
    if &world
        .world_digest_v1()
        .map_err(PortableReplayError::serialization)?
        != checkpoint.source_digest()
    {
        return Err(PortableReplayError::InvalidPatch(
            "reconstructed checkpoint scientific digest differs from its saved cut".into(),
        ));
    }
    Ok(world)
}

/// The shared scientific interval executor used by native live review and portable
/// consumers. Returns only after the *entire* recorded endpoint has matched.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "full-interval verification and target reconstruction share one ordered science executor"
)]
pub fn reconstruct_interval<R, V>(
    mut world: WorldState,
    checkpoint: &WorldCheckpointV1,
    current: &WorldDigestV1,
    config_audit: &[ConfigAuditEntry],
    scientific_commands: &[ReplayScientificInput],
    target_tick: u64,
    source_persistence_interval: u32,
    source_config_revision: ConfigRevision,
    limits: Option<ReplayLimits>,
    registry: &R,
    validate_config: &V,
) -> Result<WorldState, PortableReplayError>
where
    R: Fn(&WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError>,
    V: Fn(&ScriptBotsConfig, usize) -> Result<(), PortableReplayError>,
{
    if world.tick() != checkpoint.tick()
        || current
            .tick
            .0
            .checked_sub(checkpoint.tick().0)
            .is_none_or(|span| span > MAX_EVENT_REVIEW_TICKS)
        || target_tick < checkpoint.tick().0
        || target_tick > current.tick.0
    {
        return Err(invalid(
            "target or endpoint is outside the bounded source interval",
        ));
    }
    if let Some(limits) = limits {
        limits.validate_config(checkpoint.config(), checkpoint.agent_count())?;
    }
    validate_config(checkpoint.config(), checkpoint.agent_count())?;
    validate_world(&world, limits, validate_config)?;
    let restored_config_revision = world.config_revision();
    let mut edits = config_audit.iter().peekable();
    let mut commands = scientific_commands.iter().peekable();
    let mut target = None;
    loop {
        if world.tick().0 == target_tick {
            // Capture before this boundary can enqueue interventions. The typed
            // companion retains derived food profiles and other auxiliary state.
            let (precursor, continuity) = world
                .capture_host_checkpoint_parts_v1()
                .map_err(PortableReplayError::serialization)?;
            target = Some((
                precursor,
                continuity,
                event_review_config_revision(
                    &world,
                    restored_config_revision,
                    source_config_revision,
                )?,
                edits.clone(),
                commands.clone(),
            ));
        }
        let pending = apply_boundary_inputs(
            &mut world,
            &mut edits,
            &mut commands,
            source_persistence_interval,
            source_config_revision,
            restored_config_revision,
            limits,
            validate_config,
        )?;
        if world.tick() == current.tick {
            break;
        }
        if let Some(limits) = limits {
            limits.validate_step(&world, &pending)?;
            validate_config(
                world.config(),
                limits.prospective_population(&world, &pending)?,
            )?;
        }
        world.step().map_err(PortableReplayError::serialization)?;
        validate_world(&world, limits, validate_config)?;
    }
    if edits.peek().is_some() {
        return Err(PortableReplayError::InvalidPatch(
            "event replay left recorded configuration edits unapplied".into(),
        ));
    }
    if commands.peek().is_some() {
        return Err(PortableReplayError::InvalidPatch(
            "event replay left recorded scientific commands unapplied".into(),
        ));
    }
    if world
        .world_digest_v1()
        .map_err(PortableReplayError::serialization)?
        != *current
    {
        return Err(PortableReplayError::InvalidPatch(
            "event replay differs from the captured current scientific digest; canvas unchanged".into(),
        ));
    }
    let (target, continuity, target_revision, mut target_edits, mut target_commands) =
        target.ok_or_else(|| {
            PortableReplayError::InvalidPatch(
                "event replay did not capture the requested target tick".into(),
            )
        })?;
    let mut target_world = restored_world(&target, Some(&continuity), registry)?;
    validate_world(&target_world, limits, validate_config)?;
    let restored_target_revision = target_world.config_revision();
    // An intermediate target may legitimately retain a queued intervention. It is
    // a historical projection, not necessarily a quiescent digest/checkpoint cut.
    apply_boundary_inputs(
        &mut target_world,
        &mut target_edits,
        &mut target_commands,
        source_persistence_interval,
        target_revision,
        restored_target_revision,
        limits,
        validate_config,
    )?;
    validate_world(&target_world, limits, validate_config)?;
    Ok(target_world)
}

fn event_review_config_revision(
    world: &WorldState,
    restored_config_revision: u64,
    source_config_revision: ConfigRevision,
) -> Result<ConfigRevision, PortableReplayError> {
    world
        .config_revision()
        .checked_sub(restored_config_revision)
        .and_then(|delta| source_config_revision.get().checked_add(delta))
        .map(ConfigRevision::new)
        .ok_or_else(|| {
            PortableReplayError::InvalidPatch(
                "recorded scientific command configuration differs".into(),
            )
        })
}

#[allow(clippy::too_many_arguments)]
fn apply_boundary_inputs<V>(
    world: &mut WorldState,
    edits: &mut std::iter::Peekable<std::slice::Iter<'_, ConfigAuditEntry>>,
    commands: &mut std::iter::Peekable<std::slice::Iter<'_, ReplayScientificInput>>,
    source_persistence_interval: u32,
    source_config_revision: ConfigRevision,
    restored_config_revision: u64,
    limits: Option<ReplayLimits>,
    validate_config: &V,
) -> Result<ReplayPendingInputs, PortableReplayError>
where
    V: Fn(&ScriptBotsConfig, usize) -> Result<(), PortableReplayError>,
{
    let mut pending = ReplayPendingInputs::default();
    loop {
        if let Some(entry) = commands
            .peek()
            .filter(|entry| entry.boundary().tick == world.tick())
        {
            let mismatch = || {
                PortableReplayError::InvalidPatch(
                    "recorded scientific command configuration differs".into(),
                )
            };
            let replayed_config_revision = event_review_config_revision(
                world,
                restored_config_revision,
                source_config_revision,
            )?;
            let command_config_revision = entry.boundary().revisions.config;
            if replayed_config_revision > command_config_revision {
                return Err(mismatch());
            }
            if replayed_config_revision == command_config_revision {
                let entry = commands.next().expect("peeked scientific command");
                if let Some(limits) = limits {
                    limits.admit_command(world, entry.command(), &mut pending)?;
                    let arrivals = limits.pending_arrivals(world, &pending)?;
                    let immediate = usize::from(matches!(
                        entry.command(),
                        ControlCommand::SpawnAgent { .. } | ControlCommand::SpawnCrossover { .. }
                    ));
                    let population = world
                        .agent_count()
                        .checked_add(arrivals)
                        .and_then(|population| population.checked_add(immediate))
                        .ok_or_else(|| {
                            PortableReplayError::PayloadTooLarge(
                                "checkpoint replay population admission overflowed".into(),
                            )
                        })?;
                    validate_config(world.config(), population)?;
                }
                scriptbots_core::apply_control_command(world, entry.command().clone())
                    .map_err(|error| PortableReplayError::InvalidPatch(error.to_string()))?;
                validate_world(world, limits, validate_config)?;
                continue;
            }
            if !edits.peek().is_some_and(|entry| entry.tick == world.tick().0) {
                return Err(mismatch());
            }
        }
        if !edits.peek().is_some_and(|entry| entry.tick == world.tick().0) {
            return Ok(pending);
        }
        let expected = world.config_revision().checked_add(1).ok_or_else(|| {
            PortableReplayError::InvalidPatch("replayed configuration revision saturated".into())
        })?;
        apply_recorded_config(
            world,
            edits.next().expect("peeked audit entry"),
            source_persistence_interval,
            limits,
            validate_config,
        )?;
        validate_world(world, limits, validate_config)?;
        if let Some(limits) = limits {
            limits.pending_arrivals(world, &pending)?;
        }
        if world.config_revision() != expected {
            return Err(PortableReplayError::InvalidPatch(
                "recorded config edit did not advance its revision".into(),
            ));
        }
    }
}

impl ReplayLimits {
    /// Prospective population from queued cohorts plus native automatic arrivals.
    /// Biological births are checked at the completed boundary by the existing policy.
    pub fn prospective_population(
        self,
        world: &WorldState,
        pending: &ReplayPendingInputs,
    ) -> Result<usize, PortableReplayError> {
        let overflow = || {
            PortableReplayError::PayloadTooLarge(
                "checkpoint replay population admission overflowed".into(),
            )
        };
        let population = world
            .agent_count()
            .checked_add(self.pending_arrivals(world, pending)?)
            .ok_or_else(overflow)?;
        let config = world.config();
        if pending.closed.unwrap_or(config.closed) {
            return Ok(population);
        }
        let scheduled = config.population_spawn_interval != 0
            && world.tick().0.checked_add(1).is_some_and(|tick| {
                tick.is_multiple_of(u64::from(config.population_spawn_interval))
            });
        population
            .max(config.population_minimum)
            .checked_add(if scheduled {
                config.population_spawn_count as usize
            } else {
                0
            })
            .ok_or_else(overflow)
    }
}

/// Apply one original config operation without enabling persistence or changing
/// the native special handling of sparse closed-world transitions.
pub fn apply_recorded_config<V>(
    world: &mut WorldState,
    entry: &ConfigAuditEntry,
    source_persistence_interval: u32,
    limits: Option<ReplayLimits>,
    validate_config: &V,
) -> Result<(), PortableReplayError>
where
    V: Fn(&ScriptBotsConfig, usize) -> Result<(), PortableReplayError>,
{
    if let Some(patch) = entry.patch.as_object()
        && patch.len() == 1
        && let Some(closed) = patch.get("closed").and_then(Value::as_bool)
    {
        let mut proposed = world.config().clone();
        proposed.closed = closed;
        if let Some(limits) = limits {
            limits.validate_config(&proposed, world.agent_count())?;
        }
        validate_config(&proposed, world.agent_count())?;
        world
            .set_closed(closed)
            .map_err(|error| PortableReplayError::InvalidPatch(error.to_string()))?;
        return Ok(());
    }
    let mut config = world.config().clone();
    // Restore only for patch validation. Replayed worlds never open the live database.
    config.persistence_interval = source_persistence_interval;
    let mut value = serde_json::to_value(config).map_err(PortableReplayError::serialization)?;
    merge_config_patch(&mut value, &entry.patch)?;
    let mut config: ScriptBotsConfig =
        serde_json::from_value(value).map_err(PortableReplayError::serialization)?;
    if config.persistence_interval != source_persistence_interval {
        return Err(PortableReplayError::BadRequest(
            "event review does not replay persistence interval changes".into(),
        ));
    }
    config
        .validate()
        .map_err(|error| PortableReplayError::InvalidPatch(error.to_string()))?;
    if let Some(limits) = limits {
        limits.validate_config(&config, world.agent_count())?;
    }
    validate_config(&config, world.agent_count())?;
    config.persistence_interval = 0;
    world
        .apply_config_update(config)
        .map_err(|error| PortableReplayError::InvalidPatch(error.to_string()))
}

/// The native control patch merge, including its exact coercions and unknown-path
/// refusal. Shared with replay so replay cannot reinterpret a recorded edit.
pub fn merge_config_patch(target: &mut Value, patch: &Value) -> Result<(), PortableReplayError> {
    merge_value(target, patch, &mut Vec::new())
}

#[allow(
    clippy::too_many_lines,
    reason = "the native patch codec keeps type-specific coercion and refusal rules together"
)]
fn merge_value<'a>(
    target: &mut Value,
    patch: &'a Value,
    path: &mut Vec<&'a str>,
) -> Result<(), PortableReplayError> {
    let mismatch = |path: &[&str]| {
        PortableReplayError::InvalidPatch(format!("type mismatch at {}", path.join(".")))
    };
    match target {
        Value::Object(target_map) => {
            let Value::Object(patch_map) = patch else {
                return Err(mismatch(path));
            };
            for (key, patch_value) in patch_map {
                path.push(key);
                let Some(target_value) = target_map.get_mut(key) else {
                    return Err(PortableReplayError::UnknownPath(path.join(".")));
                };
                merge_value(target_value, patch_value, path)?;
                path.pop();
            }
            Ok(())
        }
        Value::Array(_) => {
            if !matches!(patch, Value::Array(_)) {
                return Err(mismatch(path));
            }
            *target = patch.clone();
            Ok(())
        }
        Value::Number(_) => match patch {
            Value::Number(number) => {
                *target = Value::Number(number.clone());
                Ok(())
            }
            Value::String(text) => {
                let text = text.trim();
                if target.as_i64().is_some() {
                    let value: i64 = text
                        .parse()
                        .map_err(|_| PortableReplayError::InvalidPatch(path.join(".")))?;
                    *target = Value::from(value);
                } else if target.as_u64().is_some() {
                    let value: u64 = text
                        .parse()
                        .map_err(|_| PortableReplayError::InvalidPatch(path.join(".")))?;
                    *target = Value::from(value);
                } else {
                    let value: f64 = text
                        .parse()
                        .map_err(|_| PortableReplayError::InvalidPatch(path.join(".")))?;
                    let number = serde_json::Number::from_f64(value).ok_or_else(|| {
                        PortableReplayError::InvalidPatch(format!(
                            "non-finite float at {}",
                            path.join(".")
                        ))
                    })?;
                    *target = Value::Number(number);
                }
                Ok(())
            }
            Value::Null => {
                *target = Value::Null;
                Ok(())
            }
            _ => Err(mismatch(path)),
        },
        Value::String(_) => match patch {
            Value::String(_) | Value::Null => {
                *target = patch.clone();
                Ok(())
            }
            _ => Err(mismatch(path)),
        },
        Value::Bool(_) => match patch {
            Value::Bool(_) | Value::Null => {
                *target = patch.clone();
                Ok(())
            }
            Value::String(text) => {
                let parsed = match text.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" | "t" | "y" => true,
                    "false" | "0" | "no" | "off" | "f" | "n" => false,
                    _ => {
                        return Err(PortableReplayError::InvalidPatch(format!(
                            "cannot coerce '{patch:?}' to bool for {}",
                            path.join(".")
                        )));
                    }
                };
                *target = Value::from(parsed);
                Ok(())
            }
            _ => Err(mismatch(path)),
        },
        Value::Null => {
            *target = patch.clone();
            Ok(())
        }
    }
}

/// Standard FIPS 180-4 SHA-256 digest, shared with native artifact descriptors.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
#[must_use]
pub fn compute_sha256(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let k: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, item) in w.iter_mut().take(16).enumerate() {
            *item = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut h_val = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h_val
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h_val = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(h_val);
    }
    format!(
        "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HostCore, HostCoreOptions, HostRevisions};
    use scriptbots_core::{
        Intervention, InterventionCommand, InterventionSurface, Region, TerrainKind,
    };

    #[allow(
        clippy::unnecessary_wraps,
        reason = "the fixture implements the same fallible adapter factory contract as consumers"
    )]
    fn registry(_: &WorldCheckpointV1) -> Result<BrainRegistry, PortableReplayError> {
        Ok(BrainRegistry::new())
    }

    fn world() -> WorldState {
        WorldState::new(ScriptBotsConfig {
            world_width: 80,
            world_height: 80,
            food_cell_size: 40,
            rng_seed: Some(713),
            closed: true,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            history_capacity: 16,
            narrative_capacity: 16,
            ..ScriptBotsConfig::default()
        })
        .unwrap()
    }

    /// Real transitions and audited edits exercise the same native core that the
    /// importer reconstructs. The second target deliberately has a pending paint.
    fn recorded_interval() -> (PortableReplayPackage, WorldDigestV1) {
        let mut world = world();
        world.step().unwrap();
        world.step().unwrap();
        let checkpoint = world.capture_checkpoint_quiescent().unwrap();
        let saved = checkpoint.source_digest().clone();
        let bytes = checkpoint.encode().unwrap();
        let source_config_revision = ConfigRevision::new(world.config_revision());
        let mut scientific_commands = Vec::new();
        for (rate, terrain, bias, revision) in [
            (0.125, TerrainKind::Grass, 0.25, 3),
            (0.5, TerrainKind::Sand, -0.25, 5),
        ] {
            let mut config = world.config().clone();
            config.food_growth_rate = rate;
            world.apply_config_update(config).unwrap();
            let command = ControlCommand::Intervention(Box::new(InterventionCommand::new(
                Intervention::PaintTerrain {
                    region: Region::All,
                    terrain,
                    fertility_bias: Some(bias),
                },
                InterventionSurface::Script,
                "portable-replay-core-test",
            )));
            scriptbots_core::apply_control_command(&mut world, command.clone()).unwrap();
            scientific_commands.push(ReplayScientificInput {
                boundary: AppliedCommand {
                    tick: world.tick(),
                    revisions: HostRevisions {
                        scientific: ScientificRevision::new(revision),
                        config: ConfigRevision::new(world.config_revision()),
                        ..HostRevisions::default()
                    },
                },
                command,
            });
            world.step().unwrap();
        }
        let endpoint = world.world_digest_v1().unwrap();
        assert_ne!(endpoint.config, saved.config);
        let package = PortableReplayPackage {
            source_session_id: HostSessionId::new(u64::MAX),
            checkpoint: CheckpointDescriptor {
                checkpoint_id: "ckpt-00000000000000000000000000000000-t2".into(),
                tick: 2,
                agent_count: checkpoint.agent_count(),
                world_digest_v1: saved.overall.clone(),
                byte_size: u64::try_from(bytes.len()).unwrap(),
                checksum_blake3: blake3::hash(&bytes).to_hex().to_string(),
                checksum_sha256: compute_sha256(&bytes),
                schema: scriptbots_core::WORLD_CHECKPOINT_V1_SCHEMA.into(),
                created_at_utc: "2026-01-01T00:00:00Z".into(),
                description: Some("real ordered config and terrain changes".into()),
            },
            checkpoint_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            source_scientific_revision: ScientificRevision::new(2),
            source_config_revision,
            source_persistence_interval: 0,
            endpoint,
            endpoint_scientific_revision: ScientificRevision::new(6),
            endpoint_config_revision: ConfigRevision::new(world.config_revision()),
            config_audit: world.config_audit().to_vec(),
            scientific_commands,
        };
        (package, saved)
    }

    #[test]
    fn portable_interval_reconstructs_saved_pending_and_endpoint_cuts() {
        let (package, saved) = recorded_interval();
        let replay = PortableReplay::decode(&package.encode().unwrap()).unwrap();
        assert_eq!(replay.source_session_id(), HostSessionId::new(u64::MAX));
        assert_eq!(
            replay.seek(2, registry).unwrap().world_digest_v1().unwrap(),
            saved,
        );
        assert_eq!(
            replay.seek(4, registry).unwrap().world_digest_v1().unwrap(),
            package.endpoint,
        );

        let mut pending = replay.seek(3, registry).unwrap();
        assert!(
            pending.world_digest_v1().is_err(),
            "queued paint is not a quiescent digest cut"
        );
        pending.step().unwrap();
        assert_eq!(pending.world_digest_v1().unwrap(), package.endpoint);

        // Projection must bind the returned world exactly once. A consumed source
        // persistence binding would make this real native/browser operation fail.
        let projection = HostCore::new(
            replay.source_session_id(),
            replay.seek(3, registry).unwrap(),
            HostCoreOptions::default(),
        )
        .unwrap();
        assert_eq!(projection.latest_snapshot().world.tick, 3);
        assert!(replay.seek(1, registry).is_err());
        assert!(replay.seek(5, registry).is_err());
    }

    #[test]
    fn saved_cut_is_refused_if_any_endpoint_digest_lane_differs() {
        let (mut package, _) = recorded_interval();
        // Keep overall unchanged: comparing only that shortcut must fail this test.
        package.endpoint.agents = "00".repeat(32);
        let replay = PortableReplay::decode(&package.encode().unwrap()).unwrap();
        assert!(matches!(
            replay.seek(2, registry),
            Err(PortableReplayError::InvalidPatch(message))
                if message.contains("captured current scientific digest")
        ));
    }

    #[test]
    fn replay_refuses_missing_reordered_and_misidentified_inputs() {
        let (mut package, _) = recorded_interval();
        let input = package.scientific_commands.remove(0);
        assert!(PortableReplay::decode(&package.encode().unwrap()).is_err());
        package.scientific_commands.insert(0, input);
        package.scientific_commands.swap(0, 1);
        assert!(PortableReplay::decode(&package.encode().unwrap()).is_err());
        package.scientific_commands.swap(0, 1);
        package.scientific_commands[0]
            .boundary
            .revisions
            .scientific = ScientificRevision::new(4);
        assert!(PortableReplay::decode(&package.encode().unwrap()).is_err());
    }

    #[test]
    fn replay_validates_independent_byte_checksums_and_retained_input_bounds() {
        let (mut package, _) = recorded_interval();
        let checksum = package.checkpoint.checksum_sha256.clone();
        package.checkpoint.checksum_sha256 = "00".repeat(32);
        assert!(PortableReplay::decode(&package.encode().unwrap()).is_err());
        package.checkpoint.checksum_sha256 = checksum;
        package.checkpoint.checkpoint_id = "ckpt-00000000000000000000000000000000-t02".into();
        assert!(PortableReplay::decode(&package.encode().unwrap()).is_err());
        package.checkpoint.checkpoint_id = "ckpt-00000000000000000000000000000000-t2".into();
        package
            .config_audit
            .resize(MAX_CONFIG_ENTRIES + 1, package.config_audit[0].clone());
        assert!(matches!(
            PortableReplay::decode(&package.encode().unwrap()),
            Err(PortableReplayError::BadRequest(message)) if message.contains("input count exceeds limit")
        ));
        assert!(matches!(
            PortableReplay::decode(&[]),
            Err(PortableReplayError::PayloadTooLarge(_))
        ));
    }

    #[test]
    fn replay_enforces_caller_config_policy_at_later_recorded_edits() {
        let (package, _) = recorded_interval();
        let replay = PortableReplay::decode(&package.encode().unwrap()).unwrap();
        assert!(matches!(
            replay.seek_with_policy(2, registry, |config, _| {
                if config.food_growth_rate > 0.25 {
                    return Err(PortableReplayError::PayloadTooLarge(
                        "browser config ceiling".into(),
                    ));
                }
                Ok(())
            }),
            Err(PortableReplayError::PayloadTooLarge(message)) if message == "browser config ceiling"
        ));
        assert!(matches!(
            replay.seek(2, |_| Err(PortableReplayError::BadRequest(
                "unsupported registry".into()
            ))),
            Err(PortableReplayError::BadRequest(message)) if message == "unsupported registry"
        ));
    }

    #[test]
    fn pending_arrival_and_automatic_growth_admission_precede_the_transition() {
        let mut world = world();
        let limits = ReplayLimits { max_agents: 2 };
        let pending = ReplayPendingInputs {
            arrivals: 3,
            ..ReplayPendingInputs::default()
        };
        let before = world.world_digest_v1().unwrap();
        assert!(matches!(
            limits.validate_step(&world, &pending),
            Err(PortableReplayError::PayloadTooLarge(_))
        ));
        assert_eq!(world.world_digest_v1().unwrap(), before);

        let mut config = world.config().clone();
        config.closed = false;
        config.population_minimum = 2;
        config.population_spawn_interval = 1;
        config.population_spawn_count = 1;
        world.apply_config_update(config).unwrap();
        assert!(matches!(
            limits.validate_step(&world, &ReplayPendingInputs::default()),
            Err(PortableReplayError::PayloadTooLarge(_))
        ));
        assert_eq!(world.tick(), Tick(0));
        assert_eq!(world.agent_count(), 0);
    }

    #[test]
    fn native_sha256_vectors_and_config_patch_coercions_stay_compatible() {
        assert_eq!(
            compute_sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            compute_sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            compute_sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let mut config = serde_json::json!({"nested": {"count": 3, "closed": true, "rate": 0.5}});
        merge_config_patch(
            &mut config,
            &serde_json::json!({"nested": {"count": " 4 ", "closed": "off", "rate": "0.25"}}),
        )
        .unwrap();
        assert_eq!(
            config,
            serde_json::json!({"nested": {"count": 4, "closed": false, "rate": 0.25}})
        );
        assert!(matches!(
            merge_config_patch(&mut config, &serde_json::json!({"nested": {"missing": 1}})),
            Err(PortableReplayError::UnknownPath(path)) if path == "nested.missing"
        ));
        assert!(
            merge_config_patch(&mut config, &serde_json::json!({"nested": {"rate": "NaN"}}))
                .is_err()
        );
    }
}
