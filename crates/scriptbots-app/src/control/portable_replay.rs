//! Native producer and service adapter for the shared portable replay kernel.
//! Reconstruction itself lives in scriptbots-runtime and is identical in WASM.

use super::*;
use base64::Engine as _;
use scriptbots_runtime::HostSessionId;
use scriptbots_runtime::portable_replay::{
    self as shared, CheckpointDescriptor, PortableReplay, PortableReplayPackage,
};

pub(super) use shared::ReplayScientificInput;
pub use shared::{MAX_PORTABLE_REPLAY_BYTES, PORTABLE_REPLAY_SCHEMA};

impl From<shared::PortableReplayError> for ControlError {
    fn from(error: shared::PortableReplayError) -> Self {
        match error {
            shared::PortableReplayError::BadRequest(message) => Self::BadRequest(message),
            shared::PortableReplayError::InvalidPatch(message) => Self::InvalidPatch(message),
            shared::PortableReplayError::PayloadTooLarge(message) => Self::PayloadTooLarge(message),
            shared::PortableReplayError::Serialization(message) => Self::Serialization(message),
            shared::PortableReplayError::UnknownPath(path) => Self::UnknownPath(path),
        }
    }
}

impl From<&CheckpointMetadataDto> for CheckpointDescriptor {
    fn from(value: &CheckpointMetadataDto) -> Self {
        Self {
            checkpoint_id: value.checkpoint_id.clone(),
            tick: value.tick,
            agent_count: value.agent_count,
            world_digest_v1: value.world_digest_v1.clone(),
            byte_size: value.byte_size,
            checksum_blake3: value.checksum_blake3.clone(),
            checksum_sha256: value.checksum_sha256.clone(),
            schema: value.schema.clone(),
            created_at_utc: value.created_at_utc.clone(),
            description: value.description.clone(),
        }
    }
}

impl From<CheckpointDescriptor> for CheckpointMetadataDto {
    fn from(value: CheckpointDescriptor) -> Self {
        Self {
            checkpoint_id: value.checkpoint_id,
            tick: value.tick,
            agent_count: value.agent_count,
            world_digest_v1: value.world_digest_v1,
            byte_size: value.byte_size,
            checksum_blake3: value.checksum_blake3,
            checksum_sha256: value.checksum_sha256,
            schema: value.schema,
            created_at_utc: value.created_at_utc,
            description: value.description,
        }
    }
}

pub(super) fn replay_registry(
    checkpoint: &scriptbots_core::WorldCheckpointV1,
) -> Result<scriptbots_core::BrainRegistry, shared::PortableReplayError> {
    crate::brains::create_brain_registry_for_checkpoint(checkpoint).map_err(|error| {
        shared::PortableReplayError::BadRequest(format!(
            "checkpoint registry does not match the compiled application adapters: {error}"
        ))
    })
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

/// Open and seek without a live host, journal, database or checkpoint directory.
pub fn seek_portable_replay(
    bytes: &[u8],
    target_tick: u64,
) -> Result<PortableReplayReview, ControlError> {
    PortableReplayReview::from_package(bytes, Some(target_tick))
}

impl PortableReplayReview {
    /// Verify the complete interval and project the requested tick, or the saved cut.
    pub(crate) fn from_package(
        bytes: &[u8],
        target_tick: Option<u64>,
    ) -> Result<Self, ControlError> {
        let replay = PortableReplay::decode(bytes)?;
        let target = replay.seek(target_tick.unwrap_or(replay.metadata().tick), replay_registry)?;
        Ok(Self {
            snapshot: ControlHandle::project_canvas_for_session(replay.source_session_id(), target)?,
            checkpoint: replay.metadata().clone().into(),
            session_id: replay.source_session_id(),
            verified_through_tick: replay.endpoint().tick.0,
            captured_current_digest: replay.endpoint().overall.clone(),
        })
    }
}

impl ControlHandle {
    /// Capture an acknowledged checkpoint, complete applied inputs and an atomic endpoint.
    /// Refuse publication until the shared consumer reconstructs the exact wire bytes.
    pub fn export_portable_replay(
        &self,
        session_id: HostSessionId,
        checkpoint_id: &str,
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
        let (config_audit, scientific_commands) =
            self.capture_replay_inputs(&retained, &cut, cut.digest.tick.0)?;
        if config_audit.len() > shared::MAX_CONFIG_ENTRIES
            || scientific_commands.len() > shared::MAX_SCIENTIFIC_INPUTS
        {
            return Err(ControlError::PayloadTooLarge(
                "portable replay exceeds its retained input limit".into(),
            ));
        }
        let package = PortableReplayPackage {
            source_session_id: session_id,
            checkpoint: (&metadata).into(),
            checkpoint_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            source_scientific_revision: retained.source_scientific_revision,
            source_config_revision: retained.source_config_revision,
            source_persistence_interval: retained.source_persistence_interval,
            endpoint: cut.digest,
            endpoint_scientific_revision: cut.scientific_revision,
            endpoint_config_revision: cut.config_revision,
            config_audit,
            scientific_commands,
        };
        let verified_through_tick = package.endpoint.tick.0;
        let bytes = package.encode()?;
        drop(package);
        seek_portable_replay(&bytes, verified_through_tick)?;
        Ok(bytes)
    }
}
