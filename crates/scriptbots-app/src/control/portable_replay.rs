//! An independently executable, bounded interval from one acknowledged native checkpoint.
//! The envelope checksum covers the exact JSON bytes of its payload, including all input
//! boundaries. Scientific verification restores the saved bytes and compares the complete
//! endpoint digest before returning any target state.

use super::*;
use base64::Engine as _;
use scriptbots_runtime::{AppliedCommand, AppliedScientificCommand, ConfigRevision, HostSessionId};
use serde_json::value::RawValue;

pub const PORTABLE_REPLAY_SCHEMA: &str = "scriptbots.portable-replay.v1";
pub const MAX_PORTABLE_REPLAY_BYTES: usize = 32 * 1024 * 1024;
const MAX_INPUT_SECTION_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONFIG_ENTRIES: usize = 64;
const MAX_SCIENTIFIC_INPUTS: usize = 4096;

/// A detached scientific command records ordering evidence and the actual operation.
/// It carries no authority to submit a command to the original owner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct ReplayScientificInput {
    boundary: AppliedCommand,
    command: ControlCommand,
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
    pub(super) fn boundary(&self) -> AppliedCommand {
        self.boundary
    }

    pub(super) fn command(&self) -> &ControlCommand {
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

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayPackage {
    #[serde(with = "decimal_session")]
    source_session_id: HostSessionId,
    #[serde(deserialize_with = "read_descriptor")]
    checkpoint: CheckpointMetadataDto,
    checkpoint_base64: String,
    source_scientific_revision: ScientificRevision,
    source_config_revision: ConfigRevision,
    source_persistence_interval: u32,
    #[serde(deserialize_with = "read_descriptor")]
    endpoint: scriptbots_core::WorldDigestV1,
    endpoint_scientific_revision: ScientificRevision,
    endpoint_config_revision: ConfigRevision,
    #[serde(deserialize_with = "read_input_list::<_, _, MAX_CONFIG_ENTRIES>")]
    config_audit: Vec<ConfigAuditEntry>,
    #[serde(deserialize_with = "read_input_list::<_, _, MAX_SCIENTIFIC_INPUTS>")]
    scientific_commands: Vec<ReplayScientificInput>,
}

// Browser clients can compare the source to the negotiated owner without narrowing a u64.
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
            .ok_or_else(|| serde::de::Error::custom("source session must be a canonical decimal u64 string"))
    }
}

// Check small descriptors before expanding nested diagnostic vectors or owned strings.
fn read_descriptor<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    de: D,
) -> Result<T, D::Error> {
    use serde::de::Error as _;
    let raw = <&RawValue>::deserialize(de)?;
    if raw.get().len() > MAX_CHECKPOINT_CATALOG_RECORD_BYTES {
        return Err(D::Error::custom("portable replay descriptor exceeds its byte limit"));
    }
    serde_json::from_str(raw.get()).map_err(D::Error::custom)
}

// Bound the encoded section and the number of typed entries before a forged array of
// small JSON objects can expand into a much larger vector of Rust command values.
fn read_input_list<'de, D, T, const N: usize>(de: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    use serde::de::{Error as _, SeqAccess, Visitor};
    let raw = <&RawValue>::deserialize(de)?;
    if raw.get().len() > MAX_INPUT_SECTION_BYTES {
        return Err(D::Error::custom("portable replay input section exceeds byte limit"));
    }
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
    serde::Deserializer::deserialize_seq(
        &mut serde_json::Deserializer::from_str(raw.get()),
        BoundedList::<T,N>(std::marker::PhantomData),
    ).map_err(D::Error::custom)
}

// Leave a bounded margin for the fixed envelope framing and checksum. The writer
// stops while serializing, before any oversized in-memory artifact can be assembled.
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

/// A historical projection produced locally after verifying the package's complete endpoint.
#[derive(Debug)]
pub struct PortableReplayReview {
    pub checkpoint: CheckpointMetadataDto,
    pub session_id: HostSessionId,
    pub snapshot: Arc<RenderSnapshot>,
    pub verified_through_tick: u64,
    pub captured_current_digest: String,
}

fn invalid(message: impl std::fmt::Display) -> ControlError {
    ControlError::BadRequest(format!("invalid portable replay: {message}"))
}

impl ReplayPackage {
    fn checkpoint(&self) -> Result<CatalogCheckpoint, ControlError> {
        let meta = &self.checkpoint;
        let len = usize::try_from(meta.byte_size).map_err(invalid)?;
        if !valid_checkpoint_catalog_id(&meta.checkpoint_id)
            || !meta.checkpoint_id.ends_with(&format!("-t{}",meta.tick))
            || meta.description.as_ref().is_some_and(|text| text.len() > 4096)
            || len == 0 || len > MAX_CHECKPOINT_PREVIEW_BYTES
            || self.checkpoint_base64.len() != len.div_ceil(3) * 4
            || meta.agent_count > scriptbots_runtime::remote::REMOTE_MAX_AGENTS
        {
            return Err(invalid("checkpoint identity, size or population outside its bounds"));
        }
        let bytes = base64::engine::general_purpose::STANDARD.decode(&self.checkpoint_base64)
            .map_err(invalid)?;
        if bytes.len() != len || compute_blake3(&bytes) != meta.checksum_blake3
            || compute_sha256(&bytes) != meta.checksum_sha256
        {
            return Err(invalid("checkpoint bytes differ from their descriptor"));
        }
        ControlHandle::decode_canvas_checkpoint(meta, &checkpoint_artifact_metadata(meta), &bytes)
    }

    fn reconstruct(&self, checkpoint: &CatalogCheckpoint, tick: u64) -> Result<WorldState, ControlError> {
        if tick < self.checkpoint.tick || tick > self.endpoint.tick.0 {
            return Err(invalid("target tick is outside the captured interval"));
        }
        if let CatalogCheckpoint::Host(host) = checkpoint
            && (host.session_id() != self.source_session_id
                || host.scientific_revision() != self.source_scientific_revision
                || host.config_revision() != self.source_config_revision
                || host.config().persistence_interval != self.source_persistence_interval)
        {
            return Err(invalid("source owner boundaries differ from the complete checkpoint"));
        }
        ControlHandle::validate_replay_inputs(
            &self.checkpoint, (self.source_scientific_revision,self.source_config_revision),
            self.endpoint.tick, (self.endpoint_scientific_revision,self.endpoint_config_revision),
            &self.config_audit, &self.scientific_commands,
        )?;
        let limits = CanvasReplayLimits::REMOTE;
        limits.validate_config(checkpoint.science().config(), checkpoint.science().agent_count())?;
        let target = ControlHandle::replay_event_canvas_world_restored(
            ControlHandle::restore_catalog_world(checkpoint)?, checkpoint.science(), &self.endpoint,
            &self.config_audit, &self.scientific_commands, tick, self.source_persistence_interval,
            self.source_config_revision, Some(limits),
        )?;
        // A request for the saved cut shows that exact checkpoint, even if later commands
        // arrived at the same tick. The replay above still verifies all subsequent inputs.
        if tick == self.checkpoint.tick {
            drop(target);
            return ControlHandle::restore_catalog_world(checkpoint);
        }
        Ok(target)
    }
}

/// Open a package and seek without a live host, journal, database or checkpoint directory.
/// The package checksum detects file changes; the reconstructed endpoint is independently checked.
pub fn seek_portable_replay(bytes: &[u8], target_tick: u64) -> Result<PortableReplayReview, ControlError> {
    PortableReplayReview::from_package(bytes, Some(target_tick))
}

impl PortableReplayReview {
    /// Verify the entire captured interval and project the requested tick, or the saved cut.
    pub(crate) fn from_package(bytes: &[u8], target_tick: Option<u64>) -> Result<Self, ControlError> {
        if bytes.is_empty() || bytes.len() > MAX_PORTABLE_REPLAY_BYTES {
            return Err(ControlError::PayloadTooLarge("portable replay file exceeds its byte limit or is empty".into()));
        }
        let envelope: Envelope<'_> = serde_json::from_slice(bytes).map_err(invalid)?;
        if envelope.schema != PORTABLE_REPLAY_SCHEMA
            || envelope.checksum_blake3 != compute_blake3(envelope.payload.get().as_bytes())
        {
            return Err(invalid("schema or payload checksum differs"));
        }
        let package: ReplayPackage = serde_json::from_str(envelope.payload.get()).map_err(invalid)?;
        let checkpoint = package.checkpoint()?;
        let target = package.reconstruct(&checkpoint, target_tick.unwrap_or(package.checkpoint.tick))?;
        Ok(PortableReplayReview {
            snapshot: ControlHandle::project_canvas_for_session(package.source_session_id, target)?,
            checkpoint: package.checkpoint,
            session_id: package.source_session_id,
            verified_through_tick: package.endpoint.tick.0,
            captured_current_digest: package.endpoint.overall,
        })
    }
}

impl ControlHandle {
    /// Capture the acknowledged source, its complete applied input interval and an atomic
    /// endpoint. Refuse export until an independent simulation reproduces that endpoint.
    pub fn export_portable_replay(
        &self, session_id: HostSessionId, checkpoint_id: &str,
    ) -> Result<Vec<u8>, ControlError> {
        if self.session_id() != session_id {
            return Err(ControlError::Conflict("portable replay owner session changed".into()));
        }
        let (metadata, _, directory, bytes) = self.read_bounded_canvas_checkpoint(checkpoint_id)?;
        let retained = self.acknowledged_replay_checkpoint(session_id, &metadata)?;
        if retained.directory != directory {
            return Err(ControlError::Conflict("portable replay checkpoint directory changed".into()));
        }
        let cut = self.host.scientific_digest_cut()?;
        let (config_audit, scientific_commands) = self.capture_replay_inputs(&retained, &cut, cut.digest.tick.0)?;
        if config_audit.len() > MAX_CONFIG_ENTRIES || scientific_commands.len() > MAX_SCIENTIFIC_INPUTS {
            return Err(ControlError::PayloadTooLarge("portable replay exceeds its retained input limit".into()));
        }
        let package = ReplayPackage {
            source_session_id: session_id,
            checkpoint: metadata,
            checkpoint_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            source_scientific_revision: retained.source_scientific_revision,
            source_config_revision: retained.source_config_revision,
            source_persistence_interval: retained.source_persistence_interval,
            endpoint: cut.digest,
            endpoint_scientific_revision: cut.scientific_revision,
            endpoint_config_revision: cut.config_revision,
            config_audit, scientific_commands,
        };
        let verified_through_tick = package.endpoint.tick.0;
        let mut payload = BoundedPayload::default();
        serde_json::to_writer(&mut payload, &package).map_err(|error| {
            if error.is_io() {
                ControlError::PayloadTooLarge("portable replay exceeds its byte limit".into())
            } else {
                ControlError::serialization(error)
            }
        })?;
        drop(package);
        let payload: &RawValue = serde_json::from_slice(&payload.0).map_err(ControlError::serialization)?;
        let bytes = serde_json::to_vec(&Envelope {
            schema: PORTABLE_REPLAY_SCHEMA,
            checksum_blake3: compute_blake3(payload.get().as_bytes()),
            payload,
        }).map_err(ControlError::serialization)?;
        // Open exactly the wire bytes a recipient will receive. This also exercises the
        // importer's input and allocation limits and any JSON numeric round-trip effects.
        seek_portable_replay(&bytes, verified_through_tick)?;
        Ok(bytes)
    }
}
