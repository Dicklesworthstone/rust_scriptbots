#![cfg_attr(
    not(any(target_arch = "wasm32", test)),
    allow(
        missing_docs,
        reason = "the cfg-disabled native library is empty, including its crate docs; wasm and test artifacts enforce documentation"
    )
)]
#![cfg(any(target_arch = "wasm32", test))]
//! Browser simulation controls, snapshots, and shareable world configuration.

mod launch;

pub use launch::LaunchInfo;
#[cfg(all(target_arch = "wasm32", feature = "wasm-threads"))]
pub use wasm_bindgen_rayon::init_thread_pool;

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use js_sys::Uint8Array;
use postcard::{from_bytes, to_allocvec};
use rand::Rng;
use scriptbots_brain::{
    MlpBrain,
    assembly::{AssemblyBrain, AssemblyFamilyAdapter},
    dwraon::{DwraonBrain, DwraonFamilyAdapter},
    mlp::MlpBrainFamily,
};
#[cfg(all(
    test,
    any(not(target_arch = "wasm32"), feature = "native-parity-fixture")
))]
use scriptbots_core::CoreBuildIdentityV0;
use scriptbots_core::gallery::{
    base_config_for_scenario, canonical_build_link, reconstruct_config_from_permalink,
};
use scriptbots_core::permalink::{BuildMatch, Permalink, config_digest_with_diff};
use scriptbots_core::rng_domains::RngDomain;
use scriptbots_core::visual::{
    AgentVisualInput, CreatureSenses, DAYLIGHT_NIGHT_FLOOR, WorldVisualEvent, agent_visual_params,
    daylight_factor, senior_appearance,
};
use scriptbots_core::{
    AgentData, AgentId, BrainBinding, BrainRunner, DynamicWorldSnapshot as SimulationSnapshot,
    Generation, INPUT_SIZE, NUM_EYES, OUTPUT_SIZE, Position, ScriptBotsConfig, SmallRngStream,
    Velocity, WorldState, to_canonical_value,
};
#[cfg(test)]
use scriptbots_core::{
    AgentUid, DynamicAgentSnapshot as AgentSnapshot, DynamicSnapshotSummary as SnapshotSummary,
    DynamicSnapshotWorld as SnapshotWorld,
};
use serde::ser::SerializeStruct as _;
use serde::{Deserialize, Serialize};
use serde_wasm_bindgen::{from_value, to_value};
use wasm_bindgen::prelude::*;

use scriptbots_runtime::portable_replay::{
    CheckpointDescriptor, MAX_EVENT_REVIEW_TICKS, PortableReplay, PortableReplayError,
};
use scriptbots_runtime::remote::{
    BrowserInterventionHistory, BrowserInterventionReceipt, BrowserInterventionRequest,
    RemoteEnvironmentCache, RemoteEnvironmentCell, RemoteEnvironmentSnapshot, RemoteEventPage,
    RemoteEventRecord, RemoteFrame, RemoteFrameIdentity, RemoteFramePayload,
    browser_intervention_command_id, decode_remote_frame, validate_browser_intervention_session,
};
use scriptbots_runtime::remote_subscription::{
    REMOTE_SUBSCRIPTION_PROTOCOL_VERSION, RemoteChannel, RemoteResumeRequest, RemoteSubscription,
    RemoteSubscriptionRequest,
};
use scriptbots_runtime::{
    ApplicationState, CommandStatus, DriveReceipt, HostCommand, HostCore, HostCoreOptions,
    HostDriveInterest, HostFault, HostHealth, HostLifecycle, HostSessionId, LocalHostPort,
    ManualHostDriver, ManualInstant, NullFrontend, PlaybackSnapshot, RenderSnapshot,
};

/// Browser files obey the canonical paired-owner codec's byte bound.
pub const MAX_BROWSER_CHECKPOINT_BYTES: usize =
    scriptbots_runtime::MAX_VOLATILE_HOST_CHECKPOINT_BYTES;

/// Scientific interchange uses the core codec's independent byte bound.
pub const MAX_BROWSER_WORLD_CHECKPOINT_BYTES: usize = scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES;

/// Native replay packages share the canonical bounded transport with offline browser review.
pub const MAX_BROWSER_PORTABLE_REPLAY_BYTES: usize =
    scriptbots_runtime::portable_replay::MAX_PORTABLE_REPLAY_BYTES;

// Snapshot ticks remain Numbers in the existing drawing protocol. Source/session identities
// and interval endpoints are decimal strings, but a drawn tick must also fit that protocol.
const MAX_EXACT_BROWSER_TICK: u64 = (1_u64 << f64::MANTISSA_DIGITS) - 1;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn info(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    fn warn(s: &str);
    #[wasm_bindgen(js_namespace = console)]
    fn error(s: &str);
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn info(s: &str) {
    println!("[INFO] {s}");
}
#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn warn(s: &str) {
    eprintln!("[WARN] {s}");
}
#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn error(s: &str) {
    eprintln!("[ERROR] {s}");
}

static PANIC_HOOK_INSTALLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn ensure_panic_hook_installed() {
    if !PANIC_HOOK_INSTALLED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        std::panic::set_hook(Box::new(|info| {
            let msg = format!("PANIC: {info}");
            error(&msg);
            tracing::error!(target: "scriptbots::web", payload = %info, "WASM panic hook fired");
        }));
    }
}

/// A row in the parent diff comparison view.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DiffRow {
    /// Dot-separated configuration knob path.
    pub knob: String,
    /// Value configured in the original browser launch or gallery base scenario.
    pub parent_value: f64,
    /// Value configured in this permalink world.
    pub this_value: f64,
}

#[wasm_bindgen]
/// A browser-owned simulation and its fixed-deadline host.
pub struct SimHandle {
    inner: Rc<RefCell<Simulation>>,
}

/// An immutable native recording, reconstructed independently of every live browser owner.
///
/// Import and seeking are synchronous bounded scientific jobs. Browser clients run them in
/// a dedicated worker and cancel by terminating that worker, never by touching a live owner.
#[wasm_bindgen]
pub struct PortableReplayHandle {
    replay: PortableReplay,
}

struct BrowserPortableReplayCut {
    publication: Arc<RenderSnapshot>,
    environment: Arc<RemoteEnvironmentSnapshot>,
    world_digest: Option<String>,
    world_digest_status: PortableReplayTargetDigestStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum PortableReplayTargetDigestStatus {
    Computed,
    PendingInputs,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserPortableReplayMetadata<'a> {
    source_session_id: String,
    checkpoint: &'a CheckpointDescriptor,
    captured_through_tick: String,
    captured_current_digest: &'a str,
    max_verification_ticks: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserPortableReplayReview<'a> {
    schema: &'static str,
    source_session_id: String,
    checkpoint: &'a CheckpointDescriptor,
    verified_through_tick: String,
    captured_current_digest: &'a str,
    max_verification_ticks: String,
    target_tick: String,
    world_digest: &'a Option<String>,
    world_digest_status: PortableReplayTargetDigestStatus,
    frame: BrowserFrame<'a>,
}

impl PortableReplayHandle {
    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_BROWSER_PORTABLE_REPLAY_BYTES,
            "portable replay must contain 1..={MAX_BROWSER_PORTABLE_REPLAY_BYTES} bytes"
        );
        let replay = PortableReplay::decode(bytes).context("invalid native replay package")?;
        ensure!(
            replay.metadata().tick <= MAX_EXACT_BROWSER_TICK,
            "the saved tick exceeds the browser's exact snapshot range"
        );
        // Reject unsupported registries/configurations before a browser worker starts science.
        // Import validates the recording; only a successful seek claims endpoint verification.
        Simulation::checkpoint_registry(replay.checkpoint())?;
        Ok(Self { replay })
    }

    fn source_metadata(&self) -> BrowserPortableReplayMetadata<'_> {
        BrowserPortableReplayMetadata {
            source_session_id: self.replay.source_session_id().get().to_string(),
            checkpoint: self.replay.metadata(),
            captured_through_tick: self.replay.endpoint().tick.0.to_string(),
            captured_current_digest: &self.replay.endpoint().overall,
            max_verification_ticks: MAX_EVENT_REVIEW_TICKS.to_string(),
        }
    }

    fn seek_cut(&self, target_tick: &str) -> Result<BrowserPortableReplayCut> {
        if target_tick.is_empty() {
            return Self::reconstruct(&self.replay, self.replay.metadata().tick);
        }
        ensure!(
            target_tick.len() <= 20,
            "target tick must be a canonical decimal u64"
        );
        let tick = target_tick
            .parse::<u64>()
            .context("target tick must be a canonical decimal u64")?;
        ensure!(
            tick.to_string() == target_tick,
            "target tick must be a canonical decimal u64"
        );
        ensure!(
            tick <= MAX_EXACT_BROWSER_TICK,
            "target tick exceeds the browser's exact snapshot range"
        );
        Self::reconstruct(&self.replay, tick)
    }

    fn reconstruct(replay: &PortableReplay, tick: u64) -> Result<BrowserPortableReplayCut> {
        let world = replay.seek_with_policy(
            tick,
            |checkpoint| {
                Simulation::checkpoint_registry(checkpoint)
                    .map(|(registry, _)| registry)
                    .map_err(|error| PortableReplayError::BadRequest(error.to_string()))
            },
            |config, population| {
                launch::validate_config(config, population).map_err(PortableReplayError::BadRequest)
            },
        )?;
        let (world_digest, world_digest_status) = match world.world_digest_v1() {
            Ok(digest) => (
                Some(digest.overall),
                PortableReplayTargetDigestStatus::Computed,
            ),
            // Exact historical targets can contain admitted ecological inputs that take
            // effect on the next tick. Preserve them instead of inventing a settled digest.
            Err(scriptbots_core::CharacterizationError::NonQuiescent {
                pending_deaths: 0,
                pending_spawns: 0,
                simulation_commands,
            }) if simulation_commands > 0 => (None, PortableReplayTargetDigestStatus::PendingInputs),
            Err(error) => return Err(error.into()),
        };
        let core = HostCore::new(
            replay.source_session_id(),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                capture_agent_visuals: true,
                ..Default::default()
            },
        )
        .context("could not project the reconstructed native cut")?;
        // This is a new, read-only presentation. Never drive it, retain its port, or make
        // its projection revisions usable as command authority for the recorded owner.
        let publication = core.latest_snapshot();
        let environment = RemoteEnvironmentCache::default().snapshot(&publication)?;
        Ok(BrowserPortableReplayCut {
            publication,
            environment,
            world_digest,
            world_digest_status,
        })
    }

    fn review<'a>(&'a self, cut: &'a BrowserPortableReplayCut) -> BrowserPortableReplayReview<'a> {
        let mut frame = BrowserFrame::new(&cut.publication);
        frame.environment = Some(BrowserEnvironment::from(cut.environment.as_ref()));
        BrowserPortableReplayReview {
            schema: "scriptbots.portable-replay-review.v1",
            source_session_id: self.replay.source_session_id().get().to_string(),
            checkpoint: self.replay.metadata(),
            verified_through_tick: self.replay.endpoint().tick.0.to_string(),
            captured_current_digest: &self.replay.endpoint().overall,
            max_verification_ticks: MAX_EVENT_REVIEW_TICKS.to_string(),
            target_tick: cut.publication.world.tick.to_string(),
            world_digest: &cut.world_digest,
            world_digest_status: cut.world_digest_status,
            frame,
        }
    }
}

#[wasm_bindgen]
impl PortableReplayHandle {
    /// Read checksum-validated source metadata without claiming scientific verification.
    #[wasm_bindgen(js_name = metadata)]
    pub fn metadata_js(&self) -> Result<JsValue, JsValue> {
        self.source_metadata()
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Reconstruct one exact historical tick without changing any live simulation.
    /// The empty string selects the saved cut; other targets must be canonical decimal u64s.
    /// The complete captured endpoint is checked before any frame, including that cut, returns.
    #[wasm_bindgen(js_name = seek)]
    pub fn seek_js(&self, target_tick: &str) -> Result<JsValue, JsValue> {
        let cut = self.seek_cut(target_tick).map_err(js_error)?;
        self.review(&cut)
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }
}

struct Simulation {
    core: HostCore,
    controls: NullFrontend<LocalHostPort>,
    spec: SimSpec,
    now_nanos: u64,
    environment_cache: RemoteEnvironmentCache,
    environment_js: Option<(Arc<RemoteEnvironmentSnapshot>, JsValue)>,
}

#[derive(Debug)]
struct BrowserHostFailure(scriptbots_runtime::HostFault);

impl std::fmt::Display for BrowserHostFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "browser owner faulted: {:?}", self.0)
    }
}

impl std::error::Error for BrowserHostFailure {}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum SnapshotFormat {
    #[default]
    Json,
    Binary,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum SeedStrategy {
    #[default]
    Wander,
    None,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum BrainPreset {
    Mlp,
    Dwraon,
    Assembly,
}

impl BrainPreset {
    const ALL: [Self; 3] = [Self::Mlp, Self::Dwraon, Self::Assembly];

    const fn name(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::Dwraon => "dwraon",
            Self::Assembly => "assembly",
        }
    }

    const fn kind(self) -> &'static str {
        match self {
            Self::Mlp => MlpBrain::KIND.as_str(),
            Self::Dwraon => DwraonBrain::KIND.as_str(),
            Self::Assembly => AssemblyBrain::KIND.as_str(),
        }
    }

    fn from_kind(kind: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.kind() == kind)
    }

    fn adapter(self, bands: u8) -> Result<Box<dyn scriptbots_core::BrainFamilyAdapter>> {
        Ok(match self {
            Self::Mlp => Box::new(MlpBrainFamily::with_signal_bands(bands)?),
            Self::Dwraon => Box::new(DwraonFamilyAdapter::default()),
            Self::Assembly => Box::new(AssemblyFamilyAdapter::new()?),
        })
    }

    fn register(self, registry: &mut scriptbots_core::BrainRegistry) -> Result<u64> {
        let adapter = self.adapter(registry.io_layout().bands)?;
        registry
            .register_family(self.kind(), adapter)
            .with_context(|| format!("failed to register versioned {} brain family", self.name()))
    }
}

#[derive(Clone)]
struct SimSpec {
    base_config: ScriptBotsConfig,
    initial_population: usize,
    seed: Option<u64>,
    snapshot_format: SnapshotFormat,
    seed_strategy: SeedStrategy,
    default_brain: Option<BrainPreset>,
    mixed_brains: bool,
    // An imported multi-family owner has no recorded founder distribution.
    // Keep its registry roster for continuation; only an explicit new-world
    // preset can replace it with a fresh founder recipe.
    continuation_brains: Vec<BrainPreset>,
    // A scientific cut creates a new owner; it is not an old owner continuation.
    scientific_checkpoint_import: bool,
    permalink: Option<Permalink>,
    launch: Option<launch::BrowserLaunch>,
    preserve_population_config: bool,
}

/// Browser-only envelope; the positional world snapshot wire format is unchanged.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserFrame<'a> {
    schema: &'static str,
    identity: BrowserFrameIdentity,
    playback: BrowserRemotePlayback,
    pause_rules: &'a scriptbots_core::ControlSettings,
    auto_pause_reason: Option<String>,
    #[serde(serialize_with = "serialize_browser_snapshot")]
    snapshot: &'a SimulationSnapshot,
    body_radius: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    spike_tip_limits: Option<Vec<Option<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    creature_cues: Option<BrowserCreatureCues>,
    environment: Option<BrowserEnvironment<'a>>,
}

#[derive(Serialize)]
struct BrowserCreatureCues {
    signals: CreatureBytes,
    paint: CreatureBytes,
    daylight: f32,
    ambient: f32,
    events: Vec<BrowserCreatureCue>,
}

// Eye densities, scent, beard progress, eye bearings as turns, then hearing.
// The browser receives a packed byte row rather than per-creature objects.
const CREATURE_SIGNAL_BYTES: usize = 2 * NUM_EYES + 3;
struct CreatureBytes(Vec<u8>);

impl Serialize for CreatureBytes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

#[derive(Serialize)]
struct BrowserCreatureCue {
    kind: &'static str,
    tick: String,
    ordinal: u32,
    uid: String,
    position: [f32; 2],
    direction: [f32; 2],
    amount: f32,
}

impl BrowserCreatureCues {
    fn capture(core: &HostCore, publication: &RenderSnapshot) -> Option<Self> {
        let history = core.creature_cues()?;
        let world = core.world();
        if world.tick().0 != publication.world.tick || world.scientific_fault().is_some() {
            return None;
        }
        let agents = &publication.world.agents;
        if world.agents().len() != agents.len() {
            return None;
        }
        let mut signals = Vec::with_capacity(agents.len().saturating_mul(CREATURE_SIGNAL_BYTES));
        let mut paint = Vec::with_capacity(agents.len().saturating_mul(6));
        let config = &publication.config;
        for (handle, agent) in world.agents().iter_handles().zip(agents) {
            if world.agent_uid(handle) != Some(agent.uid) {
                return None;
            }
            let runtime = world.agent_runtime(handle);
            let senses = runtime.map_or_else(CreatureSenses::default, |runtime| {
                CreatureSenses::capture(&runtime.sensors)
            });
            signals.extend(senses.eye_density.map(creature_signal_byte));
            signals.push(creature_signal_byte(senses.smell));
            signals.push(creature_signal_byte(senior_appearance(
                agent.age,
                &publication.config,
            )));
            signals.extend(runtime.map_or([0; NUM_EYES], |row| {
                row.eye_direction.map(|bearing| {
                    let turns = bearing / std::f32::consts::TAU;
                    creature_signal_byte(turns - turns.floor())
                })
            }));
            signals.push(creature_signal_byte(senses.hearing));
            // The same diet, age and health mapping used by the desktop.
            // Only transfer the two colors this renderer consumes.
            let appearance = agent_visual_params(&AgentVisualInput {
                genome_color: agent.color,
                health: agent.health,
                age_ticks: u64::from(agent.age),
                reference_age_ticks: u64::from(config.aging_health_decay_start.max(1)),
                herbivore_tendency: agent.herbivore_tendency,
                ..Default::default()
            });
            paint.extend(appearance.body_color.map(creature_signal_byte));
            paint.extend(appearance.stripe_color.map(creature_signal_byte));
        }
        let render = &config.render;
        let daylight = if render.day_night_active() {
            let (period, start) = render.resolved_day_night();
            ((daylight_factor(publication.world.tick, period, start) - DAYLIGHT_NIGHT_FLOOR)
                / (1.0 - DAYLIGHT_NIGHT_FLOOR))
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let night_ambient = render
            .day_night
            .as_ref()
            .and_then(|settings| settings.night_ambient)
            .filter(|value| value.is_finite())
            .unwrap_or(0.55)
            .clamp(0.0, 1.0);
        let events = history
            .filter(|event| event.tick.0 <= publication.world.tick)
            .filter_map(|event| {
                let (kind, uid, amount) = match event.event {
                    WorldVisualEvent::CombatHit { damage } => ("hit", event.target, damage),
                    WorldVisualEvent::Death {
                        cause:
                            scriptbots_core::DeathCause::CombatCarnivore
                            | scriptbots_core::DeathCause::CombatHerbivore,
                    } => ("kill", event.source, 1.0),
                    WorldVisualEvent::CarcassFeed { amount } => ("carcass", event.source, amount),
                    WorldVisualEvent::Eat { amount } => ("graze", event.source, amount),
                    _ => return None,
                };
                (amount.is_finite() && amount > 0.0).then_some(())?;
                Some(BrowserCreatureCue {
                    kind,
                    tick: event.tick.0.to_string(),
                    ordinal: event.ordinal,
                    uid: uid?.to_string(),
                    position: [event.position.x, event.position.y],
                    direction: event.direction,
                    amount,
                })
            })
            .collect();
        Some(Self {
            signals: CreatureBytes(signals),
            paint: CreatureBytes(paint),
            daylight,
            ambient: (1.0 - night_ambient).mul_add(daylight, night_ambient),
            events,
        })
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounded display-only quantization to an unsigned byte"
)]
fn creature_signal_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Browser views retain exact creature/brain identities without changing the core codecs.
fn serialize_browser_snapshot<S>(
    snapshot: &SimulationSnapshot,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    struct Agents<'a>(&'a [scriptbots_core::DynamicAgentSnapshot]);
    struct Agent<'a>(&'a scriptbots_core::DynamicAgentSnapshot);
    impl Serialize for Agents<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(self.0.iter().map(Agent))
        }
    }
    impl Serialize for Agent<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let value = self.0;
            let mut agent = serializer.serialize_struct("BrowserAgent", 14)?;
            agent.serialize_field("id", &value.id.to_string())?;
            agent.serialize_field("uid", &value.uid.to_string())?;
            agent.serialize_field("position", &value.position)?;
            agent.serialize_field("velocity", &value.velocity)?;
            agent.serialize_field("heading", &value.heading)?;
            agent.serialize_field("health", &value.health)?;
            agent.serialize_field("energy", &value.energy)?;
            agent.serialize_field("color", &value.color)?;
            agent.serialize_field("spikeLength", &value.spike_length)?;
            agent.serialize_field("boost", &value.boost)?;
            agent.serialize_field("age", &value.age)?;
            agent.serialize_field("generation", &value.generation)?;
            agent.serialize_field("herbivoreTendency", &value.herbivore_tendency)?;
            agent.serialize_field("brainKey", &value.brain_key.map(|key| key.to_string()))?;
            agent.end()
        }
    }
    let mut state = serializer.serialize_struct("BrowserSnapshot", 5)?;
    state.serialize_field("tick", &snapshot.tick)?;
    state.serialize_field("epoch", &snapshot.epoch.to_string())?;
    state.serialize_field("world", &snapshot.world)?;
    state.serialize_field("summary", &snapshot.summary)?;
    state.serialize_field("agents", &Agents(&snapshot.agents))?;
    state.end()
}

/// The same bounded overview in local and remote frames. Revisions stay exact in JavaScript.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserEnvironment<'a> {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    cell_size: u32,
    terrain_revision: String,
    food_revision: String,
    hydrology_revision: String,
    food_max: f32,
    hydrology_enabled: bool,
    cells: &'a [RemoteEnvironmentCell],
}

impl<'a> From<&'a RemoteEnvironmentSnapshot> for BrowserEnvironment<'a> {
    fn from(value: &'a RemoteEnvironmentSnapshot) -> Self {
        Self {
            width: value.width,
            height: value.height,
            source_width: value.source_width,
            source_height: value.source_height,
            cell_size: value.cell_size,
            terrain_revision: value.terrain_revision.to_string(),
            food_revision: value.food_revision.to_string(),
            hydrology_revision: value.hydrology_revision.to_string(),
            food_max: value.food_max,
            hydrology_enabled: value.hydrology_enabled,
            cells: &value.cells,
        }
    }
}

/// Decimal strings preserve every host identity bit across the JavaScript boundary.
#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserFrameIdentity {
    session_id: String,
    publication_revision: String,
    scientific_revision: String,
    control_revision: String,
    config_revision: String,
    tick: String,
}

/// Read-only owner state is separate from paint and from command application receipts.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserOwnerStatus<'a> {
    schema: &'static str,
    identity: BrowserFrameIdentity,
    paused: bool,
    pause_rules: &'a scriptbots_core::ControlSettings,
    auto_pause_reason: Option<String>,
    lifecycle: HostLifecycle,
    drive_interest: HostDriveInterest,
    health: &'static str,
    blocker: Option<String>,
    fault: Option<BrowserOwnerFault<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum BrowserOwnerFault<'a> {
    Scientific {
        tick: String,
        code: &'a str,
        message: &'a str,
    },
    Journal {
        session_id: String,
        batch_sequence: String,
        code: &'a str,
        message: &'a str,
    },
    Protocol {
        code: &'a str,
        message: &'a str,
    },
}

impl<'a> BrowserOwnerStatus<'a> {
    fn new(
        publication: &'a RenderSnapshot,
        drive_interest: HostDriveInterest,
        auto_pause_reason: Option<String>,
    ) -> Self {
        let health = match &publication.health {
            HostHealth::Healthy => "healthy",
            HostHealth::Blocked(_) => "blocked",
            HostHealth::Faulted(_) => "faulted",
        };
        let fault = publication.health.fault().map(|fault| match fault {
            HostFault::Scientific {
                tick,
                code,
                message,
            } => BrowserOwnerFault::Scientific {
                tick: tick.0.to_string(),
                code,
                message,
            },
            HostFault::Journal { batch_id, failure } => BrowserOwnerFault::Journal {
                session_id: batch_id.session_id().get().to_string(),
                batch_sequence: batch_id.sequence().to_string(),
                code: &failure.code,
                message: &failure.message,
            },
            HostFault::Protocol { code, message } => BrowserOwnerFault::Protocol { code, message },
        });
        Self {
            schema: "scriptbots.browser-owner-status.v1",
            identity: RemoteFrameIdentity::from(publication).into(),
            lifecycle: publication.lifecycle,
            paused: publication.playback.paused,
            pause_rules: &publication.config.control,
            auto_pause_reason,
            drive_interest,
            health,
            blocker: publication
                .health
                .blocker()
                .map(|blocker| format!("{blocker:?}")),
            fault,
        }
    }
}

impl<'a> BrowserFrame<'a> {
    fn new(publication: &'a RenderSnapshot) -> Self {
        Self {
            schema: "scriptbots.browser-frame.v1",
            identity: RemoteFrameIdentity::from(publication).into(),
            playback: BrowserRemotePlayback {
                paused: publication.playback.paused,
                speed_multiplier: publication.playback.speed_multiplier,
            },
            pause_rules: &publication.config.control,
            auto_pause_reason: None,
            snapshot: &publication.world,
            body_radius: publication.config.bot_radius.max(1.0),
            spike_tip_limits: scriptbots_core::solid_spike_tip_limits(
                &publication.config,
                publication.world.agents.iter().map(|agent| {
                    (
                        scriptbots_core::Position::new(agent.position[0], agent.position[1]),
                        agent.spike_length,
                    )
                }),
            ),
            creature_cues: None,
            environment: None,
        }
    }
}

impl From<RemoteFrameIdentity> for BrowserFrameIdentity {
    fn from(identity: RemoteFrameIdentity) -> Self {
        Self {
            session_id: identity.session_id.to_string(),
            publication_revision: identity.publication_revision.to_string(),
            scientific_revision: identity.scientific_revision.to_string(),
            control_revision: identity.control_revision.to_string(),
            config_revision: identity.config_revision.to_string(),
            tick: identity.tick.to_string(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserRemoteFrame<'a> {
    schema: &'static str,
    kind: &'static str,
    identity: BrowserFrameIdentity,
    playback: BrowserRemotePlayback,
    coalesced_publications: String,
    environment: Option<BrowserEnvironment<'a>>,
    payload: BrowserRemotePayload<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserRemotePlayback {
    paused: bool,
    speed_multiplier: f32,
}

// This is only the JavaScript object projection, not the positional wire codec.
#[derive(Serialize)]
#[serde(untagged)]
enum BrowserRemotePayload<'a> {
    Telemetry(&'a scriptbots_core::TickSummaryDto),
    Canvas(#[serde(serialize_with = "serialize_browser_snapshot")] &'a SimulationSnapshot),
    Events(BrowserRemoteEventPage<'a>),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserRemoteEventPage<'a> {
    after_event: String,
    earliest_retained: String,
    latest_event: String,
    gap: Option<BrowserRemoteEventGap>,
    events: Vec<BrowserRemoteSequencedEvent<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserRemoteEventGap {
    first_missing: String,
    last_missing: String,
}

#[derive(Serialize)]
struct BrowserRemoteSequencedEvent<'a> {
    sequence: String,
    record: BrowserRemoteEventRecord<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrowserRemoteEventRecord<'a> {
    schema_version: u32,
    tick: String,
    kind: scriptbots_core::narrative::EventKind,
    severity: f32,
    magnitude: f64,
    window: [String; 2],
    metric: &'a str,
    before: f64,
    after: f64,
    score: f64,
    subject: Option<&'a str>,
    human_text: &'a str,
}

/// Reuse the remote event contract over one immutable local publication. A fresh
/// reader returns an empty page too, so a client can record which publication it
/// inspected without installing a subscription or changing the owner.
fn browser_narrative_page(
    snapshot: &RenderSnapshot,
    after_event: &str,
    expected_session_id: &str,
) -> Result<RemoteFrame> {
    // Bound the strings before copying them into the shared request type. The
    // subscription validator then enforces canonical decimal form and range.
    ensure!(
        after_event.len() <= 20,
        "event cursor exceeds the u64 decimal bound"
    );
    ensure!(
        expected_session_id.len() <= 39,
        "session identity exceeds the u128 decimal bound"
    );
    let request = RemoteSubscriptionRequest {
        protocol_version: REMOTE_SUBSCRIPTION_PROTOCOL_VERSION,
        request_id: None,
        command: "subscribe".to_owned(),
        channels: vec![RemoteChannel::Events],
        max_fps: 4,
        resume: Some(RemoteResumeRequest {
            session_id: expected_session_id.to_owned(),
            after_revision: None,
            after_event: Some(after_event.to_owned()),
        }),
    };
    RemoteSubscription::new(&request, snapshot)?
        .next_frame(RemoteChannel::Events, snapshot)?
        .context("initial narrative read did not produce an event page")
}

impl<'a> From<&'a RemoteEventRecord> for BrowserRemoteEventRecord<'a> {
    fn from(record: &'a RemoteEventRecord) -> Self {
        Self {
            schema_version: record.schema_version,
            tick: record.tick.to_string(),
            kind: record.kind,
            severity: record.severity,
            magnitude: record.magnitude,
            window: [record.window.0.to_string(), record.window.1.to_string()],
            metric: &record.metric,
            before: record.before,
            after: record.after,
            score: record.score,
            subject: record.subject.as_deref(),
            human_text: &record.human_text,
        }
    }
}

impl<'a> From<&'a RemoteEventPage> for BrowserRemoteEventPage<'a> {
    fn from(page: &'a RemoteEventPage) -> Self {
        Self {
            after_event: page.after_event.to_string(),
            earliest_retained: page.earliest_retained.to_string(),
            latest_event: page.latest_event.to_string(),
            gap: page.gap.map(|gap| BrowserRemoteEventGap {
                first_missing: gap.first_missing.to_string(),
                last_missing: gap.last_missing.to_string(),
            }),
            events: page
                .events
                .iter()
                .map(|event| BrowserRemoteSequencedEvent {
                    sequence: event.sequence.to_string(),
                    record: (&event.record).into(),
                })
                .collect(),
        }
    }
}

impl<'a> From<&'a RemoteFrame> for BrowserRemoteFrame<'a> {
    fn from(frame: &'a RemoteFrame) -> Self {
        let (kind, payload) = match &frame.payload {
            RemoteFramePayload::Telemetry(summary) => {
                ("telemetry", BrowserRemotePayload::Telemetry(summary))
            }
            RemoteFramePayload::Canvas(snapshot) => {
                ("canvas", BrowserRemotePayload::Canvas(snapshot))
            }
            RemoteFramePayload::Events(page) => {
                ("events", BrowserRemotePayload::Events(page.into()))
            }
        };
        Self {
            schema: "scriptbots.remote-frame.v2",
            kind,
            identity: frame.identity.into(),
            playback: BrowserRemotePlayback {
                paused: frame.playback.paused,
                speed_multiplier: frame.playback.speed_multiplier,
            },
            coalesced_publications: frame.coalesced_publications.to_string(),
            environment: frame.environment.as_deref().map(BrowserEnvironment::from),
            payload,
        }
    }
}

#[cfg(test)]
mod remote_frame_tests {
    use super::*;
    use scriptbots_runtime::remote::{RemoteEventPage, RemoteSequencedEvent, encode_remote_frame};

    #[test]
    fn remote_frame_canvas_keeps_the_existing_renderer_contract_and_exact_identities() {
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(17),
            world_width: 80,
            world_height: 80,
            food_cell_size: 40,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world.try_spawn_agent(AgentData::default()).unwrap();
        let host =
            HostCore::new(HostSessionId::new(17), world, HostCoreOptions::default()).unwrap();
        let publication = host.latest_snapshot();
        let mut frame = RemoteFrame {
            identity: RemoteFrameIdentity::from(publication.as_ref()),
            playback: publication.playback,
            coalesced_publications: 0,
            environment: Some(Arc::new(
                RemoteEnvironmentSnapshot::capture(&publication).unwrap(),
            )),
            payload: RemoteFramePayload::Canvas(publication.world.clone()),
        };
        let bytes = encode_remote_frame(&frame).unwrap();
        let decoded = decode_remote_frame(&bytes).unwrap();
        let browser = serde_json::to_value(BrowserRemoteFrame::from(&decoded)).unwrap();
        let local = serde_json::to_value(BrowserFrame::new(&publication)).unwrap();
        assert_eq!(browser["payload"], local["snapshot"]);
        assert_eq!(browser["identity"], local["identity"]);
        assert_eq!(browser["kind"], "canvas");
        assert_eq!(browser["schema"], "scriptbots.remote-frame.v2");
        assert_eq!(
            browser["environment"],
            serde_json::to_value(BrowserEnvironment::from(
                frame.environment.as_deref().unwrap()
            ))
            .unwrap()
        );
        assert_eq!(browser["playback"]["paused"], publication.playback.paused);
        assert_eq!(
            browser["playback"]["speedMultiplier"],
            publication.playback.speed_multiplier
        );

        // JS numeric identities cannot represent these values. Their decimal
        // strings must survive the actual wire and the same JS projection.
        frame.identity.session_id = u128::MAX;
        frame.identity.publication_revision = u64::MAX;
        frame.identity.scientific_revision = u64::MAX - 1;
        frame.coalesced_publications = u64::MAX - 2;
        if let RemoteFramePayload::Canvas(snapshot) = &mut frame.payload {
            snapshot.epoch = u64::MAX;
            snapshot.agents[0].uid = AgentUid(u64::MAX);
            snapshot.agents[0].id = u64::MAX - 1;
            snapshot.agents[0].brain_key = Some(u64::MAX - 2);
        }
        Arc::make_mut(frame.environment.as_mut().unwrap()).terrain_revision = u64::MAX;
        let decoded = decode_remote_frame(&encode_remote_frame(&frame).unwrap()).unwrap();
        let browser = serde_json::to_value(BrowserRemoteFrame::from(&decoded)).unwrap();
        assert_eq!(browser["identity"]["sessionId"], u128::MAX.to_string());
        assert_eq!(
            browser["identity"]["publicationRevision"],
            u64::MAX.to_string()
        );
        assert_eq!(
            browser["identity"]["scientificRevision"],
            (u64::MAX - 1).to_string()
        );
        assert_eq!(browser["coalescedPublications"], (u64::MAX - 2).to_string());
        assert_eq!(browser["payload"]["epoch"], u64::MAX.to_string());
        assert_eq!(browser["payload"]["agents"][0]["uid"], u64::MAX.to_string());
        assert_eq!(
            browser["payload"]["agents"][0]["id"],
            (u64::MAX - 1).to_string()
        );
        assert_eq!(
            browser["payload"]["agents"][0]["brainKey"],
            (u64::MAX - 2).to_string()
        );
        assert_eq!(
            browser["environment"]["terrainRevision"],
            u64::MAX.to_string()
        );
    }

    #[test]
    fn remote_frame_events_preserve_large_cursors_and_canonical_prose() {
        let record = RemoteEventRecord {
            schema_version: 1,
            tick: 0,
            kind: scriptbots_core::narrative::EventKind::PopulationBoom,
            severity: 0.5,
            magnitude: 1.0,
            window: (0, 0),
            metric: "population".to_owned(),
            before: 1.0,
            after: 2.0,
            score: 3.0,
            subject: Some(format!("agent:{}", u64::MAX)),
            human_text: "canonical prose".to_owned(),
        };
        let frame = RemoteFrame {
            identity: RemoteFrameIdentity {
                session_id: u128::MAX,
                publication_revision: 1,
                scientific_revision: 0,
                control_revision: 0,
                config_revision: 0,
                tick: 0,
            },
            playback: PlaybackSnapshot {
                paused: true,
                speed_multiplier: 2.0,
            },
            coalesced_publications: 0,
            environment: None,
            payload: RemoteFramePayload::Events(RemoteEventPage {
                after_event: u64::MAX - 1,
                earliest_retained: u64::MAX,
                latest_event: u64::MAX,
                gap: None,
                events: vec![RemoteSequencedEvent {
                    sequence: u64::MAX,
                    record,
                }],
            }),
        };
        let decoded = decode_remote_frame(&encode_remote_frame(&frame).unwrap()).unwrap();
        let browser = serde_json::to_value(BrowserRemoteFrame::from(&decoded)).unwrap();
        assert_eq!(browser["payload"]["afterEvent"], (u64::MAX - 1).to_string());
        assert_eq!(browser["payload"]["latestEvent"], u64::MAX.to_string());
        assert_eq!(
            browser["payload"]["events"][0]["sequence"],
            u64::MAX.to_string()
        );
        assert_eq!(browser["payload"]["events"][0]["record"]["tick"], "0");
        assert_eq!(
            browser["payload"]["events"][0]["record"]["subject"],
            format!("agent:{}", u64::MAX)
        );
        assert_eq!(
            browser["payload"]["events"][0]["record"]["humanText"],
            "canonical prose"
        );
    }
}

impl SimSpec {
    const fn new(
        base_config: ScriptBotsConfig,
        initial_population: usize,
        seed: Option<u64>,
        snapshot_format: SnapshotFormat,
        seed_strategy: SeedStrategy,
        default_brain: Option<BrainPreset>,
    ) -> Self {
        Self {
            base_config,
            initial_population,
            seed,
            snapshot_format,
            seed_strategy,
            default_brain,
            mixed_brains: false,
            continuation_brains: Vec::new(),
            scientific_checkpoint_import: false,
            permalink: None,
            launch: None,
            preserve_population_config: false,
        }
    }

    const fn from_permalink(permalink: Permalink, config: ScriptBotsConfig) -> Self {
        let seed = permalink.seed;
        Self {
            base_config: config,
            initial_population: 0,
            seed: Some(seed),
            snapshot_format: SnapshotFormat::Json,
            seed_strategy: SeedStrategy::None,
            default_brain: None,
            mixed_brains: false,
            continuation_brains: Vec::new(),
            scientific_checkpoint_import: false,
            permalink: Some(permalink),
            launch: None,
            preserve_population_config: true,
        }
    }

    fn with_seed(&self, seed: Option<u64>) -> Self {
        let mut next = self.clone();
        next.seed = seed;
        next.permalink = None;
        next.launch = None;
        next
    }

    fn brain_families(&self) -> &[BrainPreset] {
        if self.mixed_brains {
            &BrainPreset::ALL
        } else if let Some(preset) = &self.default_brain {
            std::slice::from_ref(preset)
        } else {
            &self.continuation_brains
        }
    }

    fn effective_seed(&self) -> Option<u64> {
        self.seed.or(self.base_config.rng_seed)
    }

    fn config(&self) -> ScriptBotsConfig {
        let mut config = self.base_config.clone();
        config.rng_seed = self.effective_seed();
        if !self.preserve_population_config {
            config.population_minimum = 0;
            config.population_spawn_interval = 0;
        }
        config
    }
}

std::thread_local! {
    // Presentation/command identity is deliberately independent of the scientific
    // RNG. A random namespace plus checked monotonic allocation prevents same-seed
    // resets or concurrent handles on this browser thread from reusing authority.
    static BROWSER_SESSION_SEQUENCE: Cell<Option<u64>> =
        Cell::new(Some(rand::rng().random::<u64>()));
}

fn fresh_browser_session() -> Result<HostSessionId> {
    BROWSER_SESSION_SEQUENCE.with(|sequence| {
        let value = sequence
            .get()
            .context("browser session identities are exhausted")?;
        sequence.set(value.checked_add(1));
        Ok(HostSessionId::new(value))
    })
}

impl Simulation {
    fn world_checkpoint(&mut self) -> Result<Vec<u8>> {
        Self::validate_scientific_interchange_world(self.core.world())?;
        // Settle deferred receipts at the already observed clock boundary. This
        // never accrues elapsed time or consumes a scientific transition.
        self.core.drive(ManualInstant::from_nanos(self.now_nanos))?;
        self.core
            .capture_checkpoint_v1()
            .context("browser science is not checkpointable at this boundary")?
            .encode()
            .map_err(anyhow::Error::from)
    }

    fn checkpoint(&mut self) -> Result<Vec<u8>> {
        // Complete the previous boundary's deferred volatile-journal receipt.
        // Reusing the exact clock boundary adds no elapsed science time.
        self.core.drive(ManualInstant::from_nanos(self.now_nanos))?;
        let bytes = self
            .core
            .capture_volatile_host_checkpoint_v1()
            .context("browser owner is not checkpointable at this boundary")?
            .encode()?;
        ensure!(
            bytes.len() <= MAX_BROWSER_CHECKPOINT_BYTES,
            "browser checkpoint exceeds {MAX_BROWSER_CHECKPOINT_BYTES} bytes"
        );
        Ok(bytes)
    }

    fn from_checkpoint(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_BROWSER_CHECKPOINT_BYTES,
            "browser checkpoint exceeds {MAX_BROWSER_CHECKPOINT_BYTES} bytes"
        );
        let checkpoint = scriptbots_runtime::VolatileHostCheckpointV1::decode(bytes)?;
        let science = checkpoint.host_checkpoint().world_checkpoint();
        let (registry, presets) = Self::checkpoint_registry(science)?;
        // The existing owner codec validates complete evaluator/registry identity;
        // browser import must never substitute newly randomized brains.
        let world = checkpoint.host_checkpoint().restore_world(registry)?;
        let spec = Self::continuation_spec(&world, presets);
        let persistence = world.bind_persistence(Box::new(scriptbots_core::NullPersistence))?;
        let core = HostCore::restore_volatile_host_checkpoint_v1(
            &checkpoint,
            world,
            persistence,
            None,
            ManualInstant::from_nanos(0),
        )?;
        // Retained rejected and archived commands still own their identities,
        // even when the last applied command came from another client or the
        // host's reserved lifecycle namespace. The complete volatile owner has
        // no additional durable command history outside this captured authority.
        let namespace = checkpoint
            .host_checkpoint()
            .available_client_namespace()
            .context("browser checkpoint command namespace is exhausted")?;
        let controls = NullFrontend::new(core.local_port(), namespace);
        Ok(Self {
            core,
            controls,
            spec,
            now_nanos: 0,
            environment_cache: RemoteEnvironmentCache::default(),
            environment_js: None,
        })
    }

    fn from_world_checkpoint(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_BROWSER_WORLD_CHECKPOINT_BYTES,
            "scientific checkpoint exceeds {MAX_BROWSER_WORLD_CHECKPOINT_BYTES} bytes"
        );
        let checkpoint = scriptbots_core::WorldCheckpointV1::decode(bytes)
            .context("invalid scientific world checkpoint")?;
        Self::validate_scientific_interchange_config(checkpoint.config())?;
        let (registry, presets) = Self::checkpoint_registry(&checkpoint)?;
        // Restoration verifies the complete registry/evaluator identities and
        // scientific digest. No executable adapter is taken from the file.
        let world = WorldState::restore_checkpoint_v1(&checkpoint, registry)
            .context("scientific checkpoint cannot be restored by this browser build")?;
        Self::validate_scientific_interchange_world(&world)?;
        ensure!(
            &world.world_digest_v1()? == checkpoint.source_digest(),
            "restored science differs from the scientific checkpoint digest"
        );
        let mut spec = Self::continuation_spec(&world, presets);
        spec.scientific_checkpoint_import = true;
        let mut core = HostCore::new(
            fresh_browser_session()?,
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..Default::default()
            },
        )
        .context("failed to establish a new browser owner for the scientific cut")?;
        core.drive(ManualInstant::from_nanos(0))?;
        let controls = NullFrontend::new(core.local_port(), 1);
        Ok(Self {
            core,
            controls,
            spec,
            now_nanos: 0,
            environment_cache: RemoteEnvironmentCache::default(),
            environment_js: None,
        })
    }

    fn validate_scientific_interchange_config(config: &ScriptBotsConfig) -> Result<()> {
        // Match the native saved-checkpoint study's supported science. A raw
        // cut does not carry the auxiliary history in the full owner codec.
        ensure!(
            config.selection_mode == scriptbots_core::EvolutionSelectionMode::Fitness,
            "scientific checkpoint interchange requires Fitness selection; raw cuts omit novelty and curiosity selection history"
        );
        ensure!(
            !config.communication_scramble,
            "scientific checkpoint interchange requires communication_scramble=false; raw cuts omit the scrambling RNG state"
        );
        Ok(())
    }

    fn validate_scientific_interchange_world(world: &WorldState) -> Result<()> {
        Self::validate_scientific_interchange_config(world.config())?;
        ensure!(
            world.map_metadata().is_none(),
            "scientific checkpoint interchange refuses imported maps; raw cuts omit map temperature and food profiles"
        );
        Ok(())
    }

    fn checkpoint_registry(
        science: &scriptbots_core::WorldCheckpointV1,
    ) -> Result<(scriptbots_core::BrainRegistry, Vec<BrainPreset>)> {
        launch::validate_config(science.config(), science.agent_count())
            .map_err(anyhow::Error::msg)
            .context("checkpoint exceeds browser world limits")?;
        let required = science.required_brain_registry();
        ensure!(
            required.entries.len() <= BrainPreset::ALL.len()
                && required.next_key == u64::try_from(required.entries.len())?,
            "checkpoint requires a brain registry layout unavailable in this browser"
        );
        let mut registry =
            scriptbots_core::BrainRegistry::with_signal_bands(science.io_layout().bands)?;
        let mut presets = Vec::with_capacity(required.entries.len());
        for entry in &required.entries {
            let preset = BrainPreset::from_kind(&entry.kind)
                .context("checkpoint requires a brain registry unavailable in this browser")?;
            let key = preset.register(&mut registry)?;
            ensure!(
                key == entry.key,
                "checkpoint requires a brain registry layout unavailable in this browser"
            );
            presets.push(preset);
        }
        Ok((registry, presets))
    }

    fn continuation_spec(world: &WorldState, presets: Vec<BrainPreset>) -> SimSpec {
        let default_brain = match presets.as_slice() {
            [preset] => Some(*preset),
            _ => None,
        };
        let mut spec = SimSpec::new(
            world.config().clone(),
            world.agent_count(),
            world.config().rng_seed,
            SnapshotFormat::Json,
            SeedStrategy::None,
            default_brain,
        );
        // This is an observed world configuration, not fresh-demo options.
        spec.preserve_population_config = true;
        if presets.len() > 1 {
            spec.continuation_brains = presets;
        }
        spec
    }

    fn new(spec: SimSpec) -> Result<Self> {
        Self::new_with_bands(spec, 1)
    }

    fn new_with_bands(mut spec: SimSpec, bands: u8) -> Result<Self> {
        ensure!(
            bands == 1 || (!spec.mixed_brains && spec.seed_strategy == SeedStrategy::None),
            "multiband worlds require versioned founders"
        );
        ensure!(
            spec.continuation_brains.is_empty(),
            "this mixed-family continuation has no recorded founder recipe; choose a new-world brain preset before resetting"
        );
        ensure!(
            !spec.mixed_brains
                || (spec.default_brain.is_none() && spec.seed_strategy == SeedStrategy::None),
            "mixed founders cannot be combined with a default brain family or Wander strategy"
        );
        spec.scientific_checkpoint_import = false;
        let mut config = spec.config();
        // Resolve entropy before constructing the world so both its scientific
        // configuration and launch recipe record the same actual root seed.
        // Keep the caller's original options in base_config for reset(None).
        config.rng_seed = Some(config.rng_seed.unwrap_or_else(rand::random));
        launch::validate_config(&config, spec.initial_population).map_err(anyhow::Error::msg)?;
        if spec.default_brain.is_some() {
            spec.seed_strategy = SeedStrategy::None;
        }
        let mut world = WorldState::with_signal_bands(config, bands)
            .context("failed to initialize ScriptBots world state")?;
        if spec.mixed_brains {
            seed_mixed_agents(&mut world, spec.initial_population)?;
        } else {
            let mut brain_key = None;
            seed_agents(
                &mut world,
                spec.initial_population,
                spec.seed_strategy,
                spec.default_brain,
                &mut brain_key,
            )?;
        }
        // The current fresh-world permalink codec has no layout field. A scalar
        // link for a multiband reset would silently create a different experiment.
        if bands == 1 {
            spec.launch = Some(
                launch::BrowserLaunch::from_fresh(&spec, world.config().clone())
                    .map_err(anyhow::Error::msg)?,
            );
        } else {
            spec.launch = None;
            spec.permalink = None;
        }
        let session_id = fresh_browser_session()?;
        let options = HostCoreOptions {
            initial_playback: PlaybackSnapshot {
                paused: false,
                speed_multiplier: 1.0,
            },
            ..Default::default()
        };
        let mut core = HostCore::new(session_id, world, options)
            .map_err(|e| anyhow::anyhow!("failed to build HostCore for web: {e}"))?;
        core.drive(ManualInstant::from_nanos(0))
            .context("failed to establish the initial ScriptBots web time boundary")?;
        let controls = NullFrontend::new(core.local_port(), 1);
        Ok(Self {
            core,
            controls,
            spec,
            now_nanos: 0,
            environment_cache: RemoteEnvironmentCache::default(),
            environment_js: None,
        })
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<()> {
        let next = Self::new_with_bands(
            self.spec.with_seed(seed),
            self.core.world().io_layout().bands,
        )
        .context("failed to rebuild ScriptBots world state during reset")?;
        *self = next;
        Ok(())
    }

    fn tick(&mut self, steps: u32) -> Result<SimulationSnapshot> {
        let resume = !self.core.latest_snapshot().playback.paused;
        for step_index in 0..steps {
            self.require_healthy_owner()?;
            let before = self.core.world_tick();
            let applied = self.apply_command(HostCommand::Step);
            // A completed tick may carry a scientific fault even though its Step
            // receipt is Applied. Preserve that exact outcome before any later
            // step or Resume can replace it with a secondary command refusal.
            self.require_healthy_owner().and(applied).with_context(|| {
                format!(
                    "HostCore failed during WASM step {} of {steps}",
                    step_index + 1
                )
            })?;
            ensure!(
                self.core.world_tick().0.checked_sub(before.0) == Some(1),
                "HostCore did not complete exactly one scientific step during requested WASM step {} of {steps}",
                step_index + 1
            );
        }
        if steps != 0 && resume {
            self.apply_command(HostCommand::Resume)
                .context("failed to restore browser playback after manual stepping")?;
        }
        Ok(self.core.latest_snapshot().world.clone())
    }

    fn require_healthy_owner(&self) -> Result<()> {
        if let Some(fault) = self.core.health().fault() {
            return Err(BrowserHostFailure(fault.clone()).into());
        }
        Ok(())
    }

    fn snapshot(&self) -> SimulationSnapshot {
        self.core.latest_snapshot().world.clone()
    }

    fn drive(&mut self, elapsed_ms: f64) -> Result<DriveReceipt> {
        self.drive_with_automatic_step_limit(elapsed_ms, self.core.max_automatic_steps_per_drive())
    }

    fn drive_with_automatic_step_limit(
        &mut self,
        elapsed_ms: f64,
        step_limit: usize,
    ) -> Result<DriveReceipt> {
        let retry_retained = self.core.journal_full_retry_needed();
        if self.core.health().fault().is_some() {
            if self.core.drive_interest() != HostDriveInterest::Draining {
                // A terminal retry must preserve the first diagnosis and clock, even
                // if its caller supplies a later or otherwise invalid timestamp.
                self.require_healthy_owner()?;
            }
        } else {
            let duration = std::time::Duration::try_from_secs_f64(elapsed_ms / 1000.0)
                .context("browser elapsed milliseconds must be finite and nonnegative")?;
            let now_nanos = u64::try_from(duration.as_nanos())
                .context("browser elapsed milliseconds exceed the host clock range")?;
            let max_safe_nanos = (1_u64 << f64::MANTISSA_DIGITS) - 1;
            ensure!(
                now_nanos <= max_safe_nanos,
                "browser elapsed time exceeds JavaScript's exact nanosecond range ({max_safe_nanos}ns)"
            );
            ensure!(
                now_nanos >= self.now_nanos,
                "browser elapsed time moved backwards: {now_nanos}ns before {}ns",
                self.now_nanos
            );
            // Keep the observed monotonic boundary even if this drive completes a
            // faulting tick. Later fault maintenance reuses it without accruing time.
            self.now_nanos = now_nanos;
        }
        let receipt = self
            .core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(self.now_nanos), step_limit)
            .context("HostCore failed at the browser time boundary")?;
        // Polling above releases the live-memory journal's outstanding capacity.
        // A restored owner may have a smaller archive than one catch-up batch.
        // Reoffer its exact retained allocation once, never Closed or failed work.
        if retry_retained && self.core.journal_full_retry_needed() {
            self.core
                .retry_retained_journal()
                .context("browser journal could not retry its retained allocation")?;
        }
        if self.core.drive_interest() != HostDriveInterest::Draining {
            self.require_healthy_owner()?;
        }
        Ok(receipt)
    }

    fn set_pause_rules(&mut self, rules: scriptbots_core::ControlSettings) -> Result<()> {
        let mut config = self.core.world().config().clone();
        config.control = rules;
        self.apply_command(HostCommand::UpdateConfig(Box::new(config)))?;
        Ok(())
    }

    fn set_speed(&mut self, multiplier: f32) -> Result<CommandStatus> {
        ensure!(
            multiplier.is_finite() && (0.0..=32.0).contains(&multiplier),
            "browser speed multiplier must be finite and within 0..=32"
        );
        self.apply_command(HostCommand::UpdateSimulation(
            scriptbots_core::SimulationCommand {
                paused: Some(multiplier == 0.0),
                speed_multiplier: Some(multiplier),
                step_once: false,
            },
        ))
    }

    fn intervene(
        &mut self,
        request: &BrowserInterventionRequest,
    ) -> Result<BrowserInterventionReceipt> {
        let envelope = request.envelope()?;
        let snapshot = self.core.latest_snapshot();
        validate_browser_intervention_session(&snapshot, &request.session_id)?;
        if self.controls.command_status(envelope.command_id)?.is_none() {
            request.validate_new_source(&snapshot)?;
        }
        // The original guard remains part of the envelope on every retry. The owner
        // returns its existing receipt first, or refuses a conflicting body.
        let admitted = self.controls.submit_envelope(envelope)?;
        let drive_error = self
            .core
            .drive(ManualInstant::from_nanos(self.now_nanos))
            .err();
        let status = self
            .controls
            .command_status(admitted.command_id())?
            .context("admitted browser intervention has no retained receipt")?;
        let mut receipt =
            BrowserInterventionReceipt::from_status(&status, &self.core.latest_snapshot());
        // A drive can observe a failure after command admission/application. Preserve
        // the actual receipt rather than erasing that outcome behind a thrown error.
        receipt.owner_error =
            drive_error.map(|error| error.to_string().chars().take(1024).collect());
        Ok(receipt)
    }

    fn intervention_status(
        &mut self,
        command_id: &str,
        session_id: &str,
    ) -> Result<Option<BrowserInterventionReceipt>> {
        let command_id = browser_intervention_command_id(command_id)?;
        validate_browser_intervention_session(&self.core.latest_snapshot(), session_id)?;
        Ok(self.controls.command_status(command_id)?.map(|status| {
            BrowserInterventionReceipt::from_status(&status, &self.core.latest_snapshot())
        }))
    }

    fn apply_command(&mut self, command: HostCommand) -> Result<CommandStatus> {
        let before = self.core.latest_snapshot().revisions.control;
        let expected = before
            .checked_next()
            .context("browser control revision is exhausted")?;
        let admitted = self
            .controls
            .submit(command, Some(before))
            .context("browser host command was not admitted")?;
        // A command boundary can clear journal backpressure at this timestamp.
        // Keep any resulting automatic catch-up out of the command turn.
        self.core
            .drive_with_automatic_step_limit(ManualInstant::from_nanos(self.now_nanos), 0)
            .context("HostCore failed while applying the browser host command")?;
        let status = self
            .controls
            .command_status(admitted.command_id())
            .context("browser host command status is unavailable")?
            .context("admitted browser host command has no status")?;
        self.require_fresh_control(&status, expected)?;
        Ok(status)
    }

    fn require_fresh_control(
        &self,
        status: &CommandStatus,
        expected: scriptbots_runtime::ControlRevision,
    ) -> Result<()> {
        let ApplicationState::Applied(applied) = status.application() else {
            anyhow::bail!("browser host command did not apply: {status:?}");
        };
        // An unrelated command can advance the snapshot while this id returns
        // a retained receipt. Both must identify the requested boundary.
        ensure!(
            applied.revisions.control == expected
                && self.core.latest_snapshot().revisions.control == expected,
            "browser command {} did not apply a fresh control revision (expected {expected:?})",
            status.command_id()
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
struct InitOptions {
    seed: Option<u64>,
    population: usize,
    world_width: Option<u32>,
    world_height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    config: Option<ScriptBotsConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot_format: Option<SnapshotFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seed_strategy: Option<SeedStrategy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_brain: Option<BrainPreset>,
    #[serde(default)]
    mixed_brains: bool,
    /// Opt in to the supplied scenario's scheduled population replenishment.
    preserve_population_config: bool,
}

impl Default for InitOptions {
    fn default() -> Self {
        Self {
            seed: None,
            population: 64,
            world_width: None,
            world_height: None,
            config: None,
            snapshot_format: None,
            seed_strategy: None,
            default_brain: None,
            mixed_brains: false,
            preserve_population_config: false,
        }
    }
}

impl InitOptions {
    fn into_spec(self) -> SimSpec {
        let mut config = self.config.unwrap_or_default();
        if let Some(width) = self.world_width {
            config.world_width = width;
        }
        if let Some(height) = self.world_height {
            config.world_height = height;
        }
        if !self.preserve_population_config {
            config.population_minimum = 0;
            config.population_spawn_interval = 0;
        }

        // Omitting both choices starts an evolvable, checkpointable world.
        // Explicit legacy `wander` and unbound `none` strategies retain their
        // existing meaning for callers and the named native/WASM parity cases.
        let default_brain = self.default_brain.or_else(|| {
            (!self.mixed_brains && self.seed_strategy.is_none()).then_some(BrainPreset::Mlp)
        });

        let mut spec = SimSpec::new(
            config,
            self.population,
            self.seed,
            self.snapshot_format.unwrap_or_default(),
            self.seed_strategy.unwrap_or(SeedStrategy::None),
            default_brain,
        );
        spec.mixed_brains = self.mixed_brains;
        spec.preserve_population_config = self.preserve_population_config;
        spec
    }
}

#[wasm_bindgen]
impl SimHandle {
    /// Read the core scientific digest without driving or flushing the owner.
    #[wasm_bindgen(js_name = scientificDigest)]
    pub fn scientific_digest_js(&self) -> Result<JsValue, JsValue> {
        let digest = self
            .inner
            .borrow()
            .core
            .scientific_digest_v1()
            .map_err(js_error)?;
        to_value(&digest).map_err(js_error)
    }

    /// Export a canonical scientific cut for native checkpoint tools.
    ///
    /// This excludes the owner session, commands, history, schedule and journal.
    /// Fitness selection, unscrambled communication and no imported map are
    /// required because the raw core format omits their auxiliary state.
    #[wasm_bindgen(js_name = worldCheckpoint)]
    pub fn world_checkpoint_js(&self) -> Result<Vec<u8>, JsValue> {
        self.inner.borrow_mut().world_checkpoint().map_err(js_error)
    }

    /// Export a complete volatile owner continuation, without claiming disk durability.
    /// Legacy wander evaluators are explicitly refused by the core codec.
    #[wasm_bindgen(js_name = checkpoint)]
    pub fn checkpoint_js(&self) -> Result<Vec<u8>, JsValue> {
        self.inner.borrow_mut().checkpoint().map_err(js_error)
    }

    /// New-world brain preset, including `mixed` for the three-family founder recipe.
    /// Imported mixed continuations also report `mixed`; launchInfo distinguishes them.
    #[must_use]
    #[wasm_bindgen(js_name = brainPreset)]
    pub fn brain_preset_js(&self) -> String {
        let simulation = self.inner.borrow();
        if simulation.spec.mixed_brains || !simulation.spec.continuation_brains.is_empty() {
            "mixed"
        } else if let Some(preset) = simulation.spec.default_brain {
            preset.name()
        } else if simulation.spec.seed_strategy == SeedStrategy::Wander {
            "wander"
        } else {
            "none"
        }
        .to_owned()
    }

    /// Versioned brain families retained by this owner, in registry key order.
    /// Empty or extinct families remain present; unbound and Wander owners have none.
    #[wasm_bindgen(js_name = brainFamilies)]
    pub fn brain_families_js(&self) -> Result<JsValue, JsValue> {
        let simulation = self.inner.borrow();
        simulation
            .spec
            .brain_families()
            .iter()
            .map(|preset| preset.name())
            .collect::<Vec<_>>()
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Read at most 64 canonical narrative records after an exact session-bound
    /// cursor. The returned frame reports retained-history gaps and the observed
    /// publication; this read never advances science or acknowledges a command.
    #[wasm_bindgen(js_name = narrativePage)]
    pub fn narrative_page_js(
        &self,
        after_event: &str,
        expected_session_id: &str,
    ) -> Result<JsValue, JsValue> {
        let snapshot = self.inner.borrow().core.latest_snapshot();
        let frame = browser_narrative_page(&snapshot, after_event, expected_session_id)
            .map_err(js_error)?;
        BrowserRemoteFrame::from(&frame)
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Advance exactly the requested number of scientific steps and encode the snapshot.
    #[wasm_bindgen(js_name = tick)]
    pub fn tick_js(&self, steps: u32) -> Result<JsValue, JsValue> {
        let mut simulation = self.inner.borrow_mut();
        let snapshot = simulation.tick(steps).map_err(js_error)?;
        encode_snapshot(&snapshot, simulation.spec.snapshot_format)
    }

    /// Drive the existing fixed-deadline host independently of presentation.
    /// Time is monotonic milliseconds elapsed since this simulation's reset.
    /// The receipt exposes actual work and the host's bounded catch-up losses.
    #[wasm_bindgen(js_name = drive)]
    pub fn drive_js(&self, elapsed_ms: f64) -> Result<JsValue, JsValue> {
        let receipt = self
            .inner
            .borrow_mut()
            .drive(elapsed_ms)
            .map_err(js_error)?;
        to_value(&receipt).map_err(js_error)
    }

    /// Drive the same monotonic clock with a per-call automatic step limit.
    /// The receipt reports discarded wall-clock opportunities. A zero limit
    /// allows a control to observe elapsed time without advancing automatic science.
    #[wasm_bindgen(js_name = driveBounded)]
    pub fn drive_bounded_js(&self, elapsed_ms: f64, step_limit: usize) -> Result<JsValue, JsValue> {
        let receipt = self
            .inner
            .borrow_mut()
            .drive_with_automatic_step_limit(elapsed_ms, step_limit)
            .map_err(js_error)?;
        to_value(&receipt).map_err(js_error)
    }

    /// Nominal elapsed milliseconds per automatic step at normal playback speed.
    #[must_use]
    #[wasm_bindgen(js_name = automaticTickPeriodMs)]
    pub fn automatic_tick_period_ms_js(&self) -> f64 {
        std::time::Duration::from_nanos(self.inner.borrow().core.tick_period_nanos()).as_secs_f64()
            * 1_000.0
    }

    /// Configured ceiling for automatic catch-up at one drive boundary.
    #[must_use]
    #[wasm_bindgen(js_name = maxAutomaticStepsPerDrive)]
    pub fn max_automatic_steps_per_drive_js(&self) -> usize {
        self.inner.borrow().core.max_automatic_steps_per_drive()
    }

    /// Read canonical owner health and lifecycle without driving time or polling receipts.
    /// Fault ticks, journal identities and publication revisions remain exact decimal strings.
    #[wasm_bindgen(js_name = ownerStatus)]
    pub fn owner_status_js(&self) -> Result<JsValue, JsValue> {
        let simulation = self.inner.borrow();
        let publication = simulation.core.latest_snapshot();
        BrowserOwnerStatus::new(
            &publication,
            simulation.core.drive_interest(),
            simulation.core.auto_pause_reason(),
        )
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
    }

    /// Replace the live owner's three automatic pause settings at its current boundary.
    /// All three fields are required; null explicitly disables an age/population rule.
    #[wasm_bindgen(js_name = setPauseRules)]
    pub fn set_pause_rules_js(&self, rules: JsValue) -> Result<(), JsValue> {
        const FIELDS: [&str; 3] = [
            "auto_pause_on_spike_hit",
            "auto_pause_age_above",
            "auto_pause_population_below",
        ];
        let keys = js_sys::Reflect::own_keys(&rules)?;
        if usize::try_from(keys.length()).map_err(js_error)? != FIELDS.len()
            || keys.iter().any(|key| {
                !key.as_string()
                    .is_some_and(|name| FIELDS.contains(&name.as_str()))
            })
        {
            return Err(js_error(
                "pause rules require exactly the three control fields",
            ));
        }
        // JS undefined must not silently disable a previously enabled rule.
        for field in FIELDS {
            if js_sys::Reflect::get(&rules, &JsValue::from_str(field))?.is_undefined() {
                return Err(js_error(format!(
                    "pause rule {field} requires an explicit value or null"
                )));
            }
        }
        let rules = from_value(rules).map_err(js_error)?;
        self.inner
            .borrow_mut()
            .set_pause_rules(rules)
            .map_err(js_error)
    }

    /// Atomically apply speed and pause state through the canonical host command.
    /// The returned status preserves separate application and journal outcomes.
    #[wasm_bindgen(js_name = setSpeed)]
    pub fn set_speed_js(&self, multiplier: f32) -> Result<JsValue, JsValue> {
        let status = self
            .inner
            .borrow_mut()
            .set_speed(multiplier)
            .map_err(js_error)?;
        to_value(&status).map_err(js_error)
    }

    /// Stage a bounded intervention through the canonical owner at an observed paused boundary.
    /// Retain and retry the identical request after an uncertain result; application only queues
    /// the ecological effect for a later Step or Resume.
    #[wasm_bindgen(js_name = intervene)]
    pub fn intervene_js(&self, request: JsValue) -> Result<JsValue, JsValue> {
        let request: BrowserInterventionRequest = from_value(request).map_err(js_error)?;
        self.inner
            .borrow_mut()
            .intervene(&request)
            .map_err(js_error)?
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Read the actual retained application/journal receipt; null means unknown, never unapplied.
    #[wasm_bindgen(js_name = interventionStatus)]
    pub fn intervention_status_js(
        &self,
        command_id: &str,
        session_id: &str,
    ) -> Result<JsValue, JsValue> {
        self.inner
            .borrow_mut()
            .intervention_status(command_id, session_id)
            .map_err(js_error)?
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Read a bounded page of global observed ecological effects and expiries.
    /// The ring has no per-command linkage; it cannot prove one request caused an observed row.
    #[wasm_bindgen(js_name = interventionHistory)]
    pub fn intervention_history_js(
        &self,
        session_id: &str,
        epoch: &str,
        after_seq: &str,
        limit: u32,
    ) -> Result<JsValue, JsValue> {
        BrowserInterventionHistory::capture(
            &self.inner.borrow().core.latest_snapshot(),
            session_id,
            epoch,
            after_seq,
            usize::try_from(limit).map_err(js_error)?,
        )
        .map_err(js_error)?
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
    }

    /// Encode the latest snapshot without advancing scientific time.
    #[wasm_bindgen(js_name = snapshot)]
    pub fn snapshot_js(&self) -> Result<JsValue, JsValue> {
        let simulation = self.inner.borrow();
        let snapshot = simulation.snapshot();
        encode_snapshot(&snapshot, simulation.spec.snapshot_format)
    }

    /// Retain transient creature effects while a browser field is attached.
    #[wasm_bindgen(js_name = setCreatureCuesEnabled)]
    pub fn set_creature_cues_enabled_js(&self, enabled: bool) {
        self.inner
            .borrow_mut()
            .core
            .set_creature_cues_enabled(enabled);
    }

    /// Read one immutable host publication as a JSON frame with exact identities.
    /// This does not advance science and is independent of the snapshot codec option.
    #[wasm_bindgen(js_name = frame)]
    pub fn frame_js(&self) -> Result<JsValue, JsValue> {
        let mut simulation = self.inner.borrow_mut();
        let publication = simulation.core.latest_snapshot();
        let environment = simulation
            .environment_cache
            .snapshot(&publication)
            .map_err(js_error)?;
        let environment_js = if let Some((cached, value)) = &simulation.environment_js
            && Arc::ptr_eq(cached, &environment)
        {
            value.clone()
        } else {
            let value =
                to_value(&BrowserEnvironment::from(environment.as_ref())).map_err(js_error)?;
            // Shared JS layers are immutable; a caller cannot poison later frames by
            // editing the reusable overview. The dynamic snapshot remains a fresh value.
            let cells = js_sys::Reflect::get(&value, &JsValue::from_str("cells"))?;
            for cell in js_sys::Array::from(&cells).iter() {
                js_sys::Object::freeze(&js_sys::Object::from(cell));
            }
            js_sys::Object::freeze(&js_sys::Object::from(cells));
            js_sys::Object::freeze(&js_sys::Object::from(value.clone()));
            simulation.environment_js = Some((environment, value.clone()));
            value
        };
        let mut frame = BrowserFrame::new(&publication);
        frame.auto_pause_reason = simulation.core.auto_pause_reason();
        frame.creature_cues = BrowserCreatureCues::capture(&simulation.core, &publication);
        let frame = to_value(&frame).map_err(js_error)?;
        js_sys::Reflect::set(&frame, &JsValue::from_str("environment"), &environment_js)?;
        Ok(frame)
    }

    /// Read the same live publication without projecting or refreshing environment cells.
    /// A client that already has its terrain can use this for each animation update.
    #[wasm_bindgen(js_name = canvasFrame)]
    pub fn canvas_frame_js(&self) -> Result<JsValue, JsValue> {
        let simulation = self.inner.borrow();
        let publication = simulation.core.latest_snapshot();
        let mut frame = BrowserFrame::new(&publication);
        frame.auto_pause_reason = simulation.core.auto_pause_reason();
        frame.creature_cues = BrowserCreatureCues::capture(&simulation.core, &publication);
        to_value(&frame).map_err(js_error)
    }

    /// Identify the unedited terrain behind a compatible desktop mesh.
    #[wasm_bindgen(js_name = terrainSceneKey)]
    #[must_use]
    pub fn terrain_scene_key(&self) -> Option<String> {
        let publication = self.inner.borrow().core.latest_snapshot();
        if publication.layers.hydrology.is_some() {
            return None;
        }
        let tiles = &publication.layers.terrain;
        let config = &publication.config;
        Some(scriptbots_core::visual::terrain_scene_key(
            publication.visual_seed,
            [config.world_width, config.world_height],
            [tiles.width, tiles.height, tiles.cell_size],
            tiles.tiles.iter().map(|tile| {
                (
                    tile.kind,
                    [
                        tile.elevation,
                        tile.moisture,
                        tile.accent,
                        tile.fertility_bias,
                        tile.temperature_bias,
                    ],
                )
            }),
        ))
    }

    /// Read the same bounded census and completed-tick analysis as the native Observatory.
    /// The browser worker requests this independently of presentation frames.
    #[wasm_bindgen(js_name = observatory)]
    pub fn observatory_js(&self, window: u32) -> Result<JsValue, JsValue> {
        let simulation = self.inner.borrow();
        let publication = simulation.core.latest_snapshot();
        let events = simulation.core.event_hub();
        scriptbots_runtime::observatory::Observatory::read_with_events(
            &publication,
            window as usize,
            &events,
        )
        .serialize(
            &serde_wasm_bindgen::Serializer::json_compatible()
                .serialize_large_number_types_as_bigints(true),
        )
        .map_err(js_error)
    }

    /// Inspect one stable creature UID without advancing science or changing selection state.
    /// The result includes its actual owner/session/epoch/revisions; a missing UID yields null.
    #[wasm_bindgen(js_name = inspectAgent)]
    pub fn inspect_agent_js(&self, uid: &str) -> Result<JsValue, JsValue> {
        let uid = scriptbots_runtime::inspector::parse_agent_uid(uid)
            .ok_or_else(|| js_error("creature UID must be a canonical u64 decimal string"))?;
        let detail = self
            .inner
            .borrow()
            .core
            .inspect_agent_basic(uid)
            .map_err(js_error)?;
        detail
            .map(scriptbots_runtime::inspector::AgentInspection::from)
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Read bounded brain layers, actual weights and shared output explanations on demand.
    /// Missing, unbound and unsupported brains remain typed outcomes with exact provenance.
    #[wasm_bindgen(js_name = inspectBrain)]
    pub fn inspect_brain_js(&self, uid: &str) -> Result<JsValue, JsValue> {
        let uid = scriptbots_runtime::inspector::parse_agent_uid(uid)
            .ok_or_else(|| js_error("creature UID must be a canonical u64 decimal string"))?;
        self.inner
            .borrow()
            .core
            .inspect_brain_activity(uid)
            .map_err(js_error)?
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Page complete canonical genome values and exact differences from the primary parent.
    /// Scientific time, evaluator state and persistent selection are untouched.
    #[wasm_bindgen(js_name = inspectGenome)]
    pub fn inspect_genome_js(
        &self,
        uid: &str,
        locus_offset: f64,
        delta_offset: f64,
    ) -> Result<JsValue, JsValue> {
        let uid = scriptbots_runtime::inspector::parse_agent_uid(uid)
            .ok_or_else(|| js_error("creature UID must be a canonical u64 decimal string"))?;
        let invalid_offset =
            || js_error("genome page offsets must be bounded nonnegative integers");
        let locus_offset = bounded_genome_page_offset(locus_offset).ok_or_else(invalid_offset)?;
        let delta_offset = bounded_genome_page_offset(delta_offset).ok_or_else(invalid_offset)?;
        scriptbots_runtime::inspector::validate_genome_page_offsets(locus_offset, delta_offset)
            .map_err(js_error)?;
        self.inner
            .borrow()
            .core
            .inspect_genome_page(uid, locus_offset, delta_offset)
            .map_err(js_error)?
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Rebuild the simulation with an optional nonnegative numeric seed.
    #[wasm_bindgen(js_name = reset)]
    pub fn reset_js(&self, seed: Option<f64>) -> Result<(), JsValue> {
        let seed = normalize_seed(seed).map_err(js_error)?;
        let mut simulation = self.inner.borrow_mut();
        simulation.reset(seed).map_err(js_error)
    }

    /// Start an MLP, DWRAON, Assembly, mixed-family, or explicit demo founder recipe.
    #[wasm_bindgen(js_name = registerBrain)]
    pub fn register_brain_js(&self, kind: &str) -> Result<(), JsValue> {
        let mut simulation = self.inner.borrow_mut();
        let mut spec = simulation.spec.clone();
        match kind {
            "mlp" | "dwraon" | "assembly" => {
                spec.default_brain = Some(match kind {
                    "dwraon" => BrainPreset::Dwraon,
                    "assembly" => BrainPreset::Assembly,
                    _ => BrainPreset::Mlp,
                });
                spec.seed_strategy = SeedStrategy::None;
            }
            "mixed" | "none" => {
                spec.default_brain = None;
                spec.seed_strategy = SeedStrategy::None;
            }
            "wander" => {
                spec.default_brain = None;
                spec.seed_strategy = SeedStrategy::Wander;
            }
            other => return Err(js_error(format!("unknown brain preset: {other}"))),
        }
        spec.mixed_brains = kind == "mixed";
        spec.permalink = None;
        spec.launch = None;
        spec.continuation_brains.clear();
        // Construct before replacing the owner so adapter/configuration failures
        // cannot change the active world's reset recipe or evaluator family.
        *simulation = Simulation::new(spec).map_err(js_error)?;
        Ok(())
    }

    /// Encode the retained initial recipe, never the current tick or interventions.
    #[wasm_bindgen(js_name = permalinkOf)]
    pub fn permalink_of(&self) -> Result<String, JsValue> {
        self.permalink_string().map_err(js_error)
    }

    /// Explain the retained recipe or why an imported continuation cannot share one.
    #[wasm_bindgen(js_name = launchInfo)]
    pub fn launch_info_js(&self) -> Result<JsValue, JsValue> {
        self.launch_info()
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_error)
    }

    /// Return a child permalink with validated configuration knob assignments.
    #[wasm_bindgen]
    pub fn fork(&self, knob_patch: JsValue) -> Result<String, JsValue> {
        let patch_entries = parse_knob_patch(knob_patch)?;
        self.fork_patch(&patch_entries).map_err(js_error)
    }
}

impl SimHandle {
    /// Return a bounded initial-conditions link without JavaScript conversion.
    pub fn permalink_string(&self) -> Result<String, String> {
        let simulation = self.inner.borrow();
        if let Some(link) = &simulation.spec.permalink {
            return Ok(link.to_url_string());
        }
        simulation
            .spec
            .launch
            .as_ref()
            .ok_or_else(|| CONTINUATION_LAUNCH_REASON.to_owned())?
            .encode()
    }

    /// Describe exactly which initial conditions this handle can restart.
    #[must_use]
    pub fn launch_info(&self) -> LaunchInfo {
        let simulation = self.inner.borrow();
        if simulation.spec.scientific_checkpoint_import {
            return LaunchInfo {
                kind: "scientific_checkpoint".to_owned(),
                semantics: "scientific_cut_new_owner".to_owned(),
                shareable: false,
                seed: Some(
                    simulation
                        .core
                        .world()
                        .agent_substream_protocol_v1()
                        .root_seed()
                        .to_string(),
                ),
                initial_population: None,
                brain_preset: None,
                recipe_version: None,
                reason: Some("A verified scientific cut in a new browser owner. Original commands, journal, history and scheduled inputs are not imported; new receipts are volatile. The source build's future equivalence is not certified. Save a continuation for this owner, or reset explicitly to create new founders.".to_owned()),
            };
        }
        if let Some(link) = &simulation.spec.permalink {
            return gallery_launch_info(link);
        }
        simulation
            .spec
            .launch
            .as_ref()
            .map_or_else(continuation_launch_info, launch::BrowserLaunch::info)
    }

    /// Advance the simulation and return the strongly-typed snapshot directly.
    pub fn tick_snapshot(&self, steps: u32) -> Result<SimulationSnapshot> {
        let mut simulation = self.inner.borrow_mut();
        simulation.tick(steps)
    }

    /// Make a link restarting initial conditions with validated knob assignments.
    /// Current agents, elapsed ticks and live interventions are not part of this recipe.
    pub fn fork_patch(&self, patch: &[(String, f64)]) -> Result<String, String> {
        let sim = self.inner.borrow();
        let Some(parent_link) = sim.spec.permalink.clone() else {
            return sim
                .spec
                .launch
                .as_ref()
                .ok_or_else(|| CONTINUATION_LAUNCH_REASON.to_owned())?
                .fork(patch)?
                .encode();
        };

        let effective = reconstruct_config_from_permalink(&parent_link)?;
        launch::validate_patch(
            &serde_json::to_value(effective).map_err(|error| error.to_string())?,
            patch,
        )?;
        let mut merged: BTreeMap<String, f64> = parent_link.knob_diff.into_iter().collect();

        for (path, value) in patch {
            merged.insert(path.clone(), *value);
        }

        let child_diff: Vec<(String, f64)> = merged.into_iter().collect();
        let base_config = base_config_for_scenario(&parent_link.scenario_id);
        let scenario_json = to_canonical_value(&base_config).map_err(|e| e.to_string())?;
        let config_digest = config_digest_with_diff(&scenario_json, &child_diff);

        let child_link = Permalink {
            scenario_id: parent_link.scenario_id,
            seed: parent_link.seed,
            knob_diff: child_diff,
            config_digest,
            build: canonical_build_link(),
        };
        child_link.validate_knobs().map_err(|e| e.to_string())?;
        validate_gallery_config(&reconstruct_config_from_permalink(&child_link)?)?;

        Ok(child_link.to_url_string())
    }
}

/// Initialize a browser simulation from options, or defaults for null/undefined.
#[wasm_bindgen]
pub fn init_sim(config: JsValue) -> Result<SimHandle, JsValue> {
    ensure_panic_hook_installed();
    let options = if config.is_null() || config.is_undefined() {
        InitOptions::default()
    } else {
        from_value::<InitOptions>(config).map_err(js_error)?
    };

    if options.population > 50_000 {
        return Err(js_error(
            "population must be 50,000 agents or fewer for browser builds",
        ));
    }

    let spec = options.into_spec();
    let simulation = Simulation::new(spec).map_err(js_error)?;
    Ok(SimHandle {
        inner: Rc::new(RefCell::new(simulation)),
    })
}

/// Founder recipe v2 registers all three families, then repeats their fixed order.
/// Registration consumes no population randomness; each founder uses the same
/// position/genome construction as the unchanged single-family recipe.
fn seed_mixed_agents(world: &mut WorldState, count: usize) -> Result<()> {
    let mut keys = [None; BrainPreset::ALL.len()];
    for (index, preset) in BrainPreset::ALL.into_iter().enumerate() {
        seed_agents(world, 0, SeedStrategy::None, Some(preset), &mut keys[index])?;
    }
    for index in 0..count {
        let family = index % BrainPreset::ALL.len();
        seed_agents(
            world,
            1,
            SeedStrategy::None,
            Some(BrainPreset::ALL[family]),
            &mut keys[family],
        )?;
    }
    Ok(())
}

fn seed_agents(
    world: &mut WorldState,
    count: usize,
    strategy: SeedStrategy,
    default_brain: Option<BrainPreset>,
    brain_key_cache: &mut Option<u64>,
) -> Result<()> {
    // Retain the chosen family even in an empty or subsequently extinct world;
    // restoring that checkpoint must preserve the family for a later reset.
    let brain_key = if let Some(preset) = default_brain {
        Some(if let Some(key) = brain_key_cache {
            *key
        } else {
            let adapter = preset.adapter(world.io_layout().bands)?;
            let key = world.register_brain_family(preset.kind(), adapter)?;
            *brain_key_cache = Some(key);
            key
        })
    } else {
        None
    };
    if count == 0 {
        return Ok(());
    }

    // Agent positions and the population RNG use the core's f32 coordinate domain.
    #[allow(clippy::cast_precision_loss)]
    let world_width = world.config().world_width as f32;
    #[allow(clippy::cast_precision_loss)]
    let world_height = world.config().world_height as f32;

    for _ in 0..count {
        let (agent, wander_seed) = {
            let rng = world.rng(RngDomain::Population)?;
            let x = rng.random_range(0.0..world_width);
            let y = rng.random_range(0.0..world_height);
            let heading = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
            let color = [
                rng.random_range(0.0..1.0),
                rng.random_range(0.0..1.0),
                rng.random_range(0.0..1.0),
            ];
            let seed = rng.random::<u64>();
            (
                AgentData::new(
                    Position::new(x, y),
                    Velocity::default(),
                    heading,
                    1.0,
                    color,
                    0.0,
                    false,
                    0,
                    Generation::default(),
                ),
                seed,
            )
        };

        let id = world
            .try_spawn_agent(agent)
            .context("generated web agent must be finite")?;
        if let Some(key) = brain_key {
            ensure!(
                world.bind_agent_brain(id, key).with_context(|| format!(
                    "failed to construct versioned brain for agent {id:?}"
                ))?,
                "registered brain family disappeared before binding agent {id:?}"
            );
        } else if matches!(strategy, SeedStrategy::Wander) {
            bind_wander_brain(world, id, wander_seed)?;
        }
    }

    Ok(())
}

/// Convert a bounded, integral browser offset without saturating float casts.
fn bounded_genome_page_offset(offset: f64) -> Option<usize> {
    let maximum =
        f64::from(u32::try_from(scriptbots_runtime::inspector::MAX_GENOME_SOURCE_LOCI).ok()?);
    if !offset.is_finite() || offset.fract() != 0.0 || !(0.0..=maximum).contains(&offset) {
        return None;
    }
    // Rust's unsigned parser does not accept "-0", but both signs of zero are
    // valid input. Every other admitted value has an exact decimal integer form.
    if offset == 0.0 {
        return Some(0);
    }
    offset.to_string().parse().ok()
}

fn normalize_seed(seed: Option<f64>) -> Result<Option<u64>> {
    let Some(value) = seed else {
        return Ok(None);
    };
    ensure!(value.is_finite(), "seed must be a finite number");
    ensure!(value >= 0.0, "seed must be non-negative");
    let truncated = value.floor();
    // u64::MAX rounds upward to 2^64 in f64. That endpoint is exclusive.
    #[allow(clippy::cast_precision_loss)]
    let exclusive_upper = u64::MAX as f64;
    ensure!(
        truncated < exclusive_upper,
        "seed must be representable as u64"
    );
    // The guards above establish a finite, nonnegative, integral value below 2^64.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(Some(truncated as u64))
}

fn js_error(err: impl std::fmt::Display) -> JsValue {
    #[cfg(target_arch = "wasm32")]
    {
        JsError::new(&format!("{err:#}")).into()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = err;
        JsValue::NULL
    }
}

fn encode_snapshot(
    snapshot: &SimulationSnapshot,
    format: SnapshotFormat,
) -> Result<JsValue, JsValue> {
    match format {
        SnapshotFormat::Json => to_value(snapshot).map_err(js_error),
        SnapshotFormat::Binary => {
            let bytes = to_allocvec(snapshot).map_err(|err| js_error(err.to_string()))?;
            Ok(Uint8Array::from(bytes.as_slice()).into())
        }
    }
}

/// Return the package name and version of this browser module.
#[must_use]
#[wasm_bindgen]
pub fn version() -> String {
    format!("scriptbots-web {}", env!("CARGO_PKG_VERSION"))
}

/// Maximum browser continuation file size, checked before reading a selected file.
#[must_use]
#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen rejects const exports; the bound itself is a canonical constant"
)]
pub fn checkpoint_byte_limit() -> usize {
    MAX_BROWSER_CHECKPOINT_BYTES
}

/// Maximum scientific interchange file size, checked before reading a selected file.
#[must_use]
#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen rejects const exports; the bound itself is a canonical constant"
)]
pub fn world_checkpoint_byte_limit() -> usize {
    MAX_BROWSER_WORLD_CHECKPOINT_BYTES
}

/// Maximum portable native recording size, for checking a file before reading its bytes.
#[must_use]
#[wasm_bindgen]
#[expect(
    clippy::missing_const_for_fn,
    reason = "wasm_bindgen rejects const exports; the bound itself is a canonical constant"
)]
pub fn portable_replay_byte_limit() -> usize {
    MAX_BROWSER_PORTABLE_REPLAY_BYTES
}

/// Decode a bounded native replay package without replacing or driving any live owner.
/// Scientific verification occurs on [`PortableReplayHandle::seek_js`], including when
/// requesting the saved cut. Run import and seek in a disposable worker for cancellation.
#[wasm_bindgen]
pub fn import_portable_replay(bytes: &[u8]) -> Result<PortableReplayHandle, JsValue> {
    ensure_panic_hook_installed();
    PortableReplayHandle::from_bytes(bytes).map_err(js_error)
}

/// Import a native scientific checkpoint as a separate, paused browser owner.
///
/// This is distinct from [`restore_checkpoint`]: the previous owner identity,
/// journal, commands, schedule and retained history are not in a science cut.
/// Only supported, bounded science with matching compiled adapters is admitted.
/// Refusal leaves all existing handles untouched.
#[wasm_bindgen]
pub fn import_world_checkpoint(bytes: &[u8]) -> Result<SimHandle, JsValue> {
    ensure_panic_hook_installed();
    let simulation = Simulation::from_world_checkpoint(bytes).map_err(js_error)?;
    Ok(SimHandle {
        inner: Rc::new(RefCell::new(simulation)),
    })
}

/// Validate a full owner continuation and construct a new browser handle.
/// Failure leaves every existing handle untouched; offline wall time is discarded.
#[wasm_bindgen]
pub fn restore_checkpoint(bytes: &[u8]) -> Result<SimHandle, JsValue> {
    let simulation = Simulation::from_checkpoint(bytes).map_err(js_error)?;
    Ok(SimHandle {
        inner: Rc::new(RefCell::new(simulation)),
    })
}

/// Encode the default browser initialization options.
#[wasm_bindgen]
pub fn default_init_options() -> Result<JsValue, JsValue> {
    to_value(&InitOptions {
        default_brain: Some(BrainPreset::Mlp),
        seed_strategy: Some(SeedStrategy::None),
        ..InitOptions::default()
    })
    .map_err(js_error)
}

/// Encode the complete default scientific configuration as a plain JavaScript object.
/// A frontend can layer named scenario values onto it before calling `init_sim`.
#[wasm_bindgen]
pub fn default_config() -> Result<JsValue, JsValue> {
    ScriptBotsConfig::default()
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
}

/// Decode a postcard world snapshot and expose its JavaScript representation.
#[wasm_bindgen]
pub fn decode_snapshot_binary(bytes: &[u8]) -> Result<JsValue, JsValue> {
    let snapshot: SimulationSnapshot =
        from_bytes(bytes).map_err(|err| js_error(format!("postcard decode failed: {err}")))?;
    to_value(&snapshot).map_err(js_error)
}

/// Decode a negotiated server frame using the shared bounded Postcard protocol.
///
/// Identity and event-cursor integers are decimal strings at the JS boundary.
/// Canvas payloads retain the existing camelCase dynamic-world snapshot shape.
/// This function never creates, drives, or mutates a local simulation.
#[wasm_bindgen]
pub fn decode_remote_frame_binary(bytes: &[u8]) -> Result<JsValue, JsValue> {
    let frame = decode_remote_frame(bytes).map_err(js_error)?;
    to_value(&BrowserRemoteFrame::from(&frame)).map_err(js_error)
}

/// Initialize from a complete browser launch (`sbb1.`) or core gallery reference (`sbw1.`).
///
/// Guarantees:
/// - Evaluates using the exact shared config composition path as native runs.
/// - Never panics: returns a typed JS error on hostile or corrupted links.
/// - The module instance survives errors without poisoning.
/// - Bounded work: bounds-checks geometry and population before allocating world state.
/// - Logs one-line diagnostic info on success and structured warning on rejection.
#[wasm_bindgen]
pub fn init_from_permalink(link: &str) -> Result<SimHandle, JsValue> {
    ensure_panic_hook_installed();
    if link.starts_with(launch::PREFIX) {
        let recipe = launch::BrowserLaunch::decode(link).map_err(js_error)?;
        let state = recipe
            .build
            .comparison(&launch::BrowserBuildInputs::current());
        info(&format!(
            "loaded browser initial-conditions recipe: recorded_build={state}"
        ));
        if state != "recorded_match" {
            warn(
                "browser launch build inputs differ or are unavailable; replay equivalence is not established",
            );
        }
        let simulation = Simulation::new(recipe.into_spec()).map_err(js_error)?;
        return Ok(SimHandle {
            inner: Rc::new(RefCell::new(simulation)),
        });
    }
    let hex_prefix = hex_first_16(link.as_bytes());
    let permalink = match Permalink::from_url_string(link) {
        Ok(p) => p,
        Err(err) => {
            let msg = format!("rejected permalink: error='{err}', payload_hex='{hex_prefix}'");
            warn(&msg);
            tracing::warn!(target: "scriptbots::web", error = %err, payload_hex = %hex_prefix, "rejected permalink");
            return Err(js_error(err));
        }
    };

    let config = match reconstruct_config_from_permalink(&permalink) {
        Ok(c) => c,
        Err(err) => {
            let msg =
                format!("rejected permalink config: error='{err}', payload_hex='{hex_prefix}'");
            warn(&msg);
            tracing::warn!(target: "scriptbots::web", error = %err, payload_hex = %hex_prefix, "rejected permalink config");
            return Err(js_error(err));
        }
    };

    if let Err(err) = validate_gallery_config(&config) {
        warn(&format!("rejected permalink: {err}"));
        return Err(js_error(err));
    }

    let running_build = canonical_build_link();
    let match_state = permalink.build_match(&running_build);
    let match_state_str = match match_state {
        BuildMatch::Exact => "exact",
        BuildMatch::Compatible => "compatible",
        BuildMatch::Mismatch => "mismatch",
    };

    let load_info = format!(
        "loaded permalink: link_len={}, scenario_id='{}', seed={}, config_digest={:#018x}, link_build={:?}, running_build={:?}, match_state='{}', knob_diff_count={}",
        link.len(),
        permalink.scenario_id,
        permalink.seed,
        permalink.config_digest,
        permalink.build,
        running_build,
        match_state_str,
        permalink.knob_diff.len()
    );
    info(&load_info);
    tracing::info!(
        target: "scriptbots::web",
        link_len = link.len(),
        scenario_id = %permalink.scenario_id,
        seed = permalink.seed,
        config_digest = format!("{:#018x}", permalink.config_digest),
        ?permalink.build,
        ?running_build,
        match_state = match_state_str,
        knob_diff_count = permalink.knob_diff.len(),
        "loaded permalink"
    );

    if match_state == BuildMatch::Mismatch {
        let mismatch_msg = format!(
            "build mismatch: link_build={:?}, running_build={:?}",
            permalink.build, running_build
        );
        warn(&mismatch_msg);
        tracing::warn!(
            target: "scriptbots::web",
            link_build = ?permalink.build,
            running_build = ?running_build,
            "build mismatch between permalink and running build"
        );
    }

    let spec = SimSpec::from_permalink(permalink, config);
    let simulation = Simulation::new(spec).map_err(js_error)?;
    Ok(SimHandle {
        inner: Rc::new(RefCell::new(simulation)),
    })
}

/// Standalone binding to obtain the permalink of a simulation handle.
#[wasm_bindgen]
pub fn permalink_of(handle: &SimHandle) -> Result<String, JsValue> {
    handle.permalink_of()
}

/// Standalone binding to restart initial conditions with an inline knob patch.
#[wasm_bindgen]
pub fn fork(handle: &SimHandle, knob_patch: JsValue) -> Result<String, JsValue> {
    handle.fork(knob_patch)
}

/// Strongly-typed rows against the original browser recipe or gallery base scenario.
pub fn permalink_diff_rows(link: &str) -> Result<Vec<DiffRow>, String> {
    if link.starts_with(launch::PREFIX) {
        return launch::BrowserLaunch::decode(link).map(|launch| launch.changes);
    }
    let permalink = Permalink::from_url_string(link).map_err(|e| e.to_string())?;
    let base_config = base_config_for_scenario(&permalink.scenario_id);
    let base_json = serde_json::to_value(&base_config).map_err(|e| e.to_string())?;

    let mut rows = Vec::with_capacity(permalink.knob_diff.len());
    for (knob, this_value) in permalink.knob_diff {
        let parent_value = extract_json_number(&base_json, &knob).unwrap_or(0.0);
        rows.push(DiffRow {
            knob,
            parent_value,
            this_value,
        });
    }

    Ok(rows)
}

/// Return an array of [`DiffRow`] objects `[{ knob, parent_value, this_value }]`
/// comparing this link against its original browser recipe or gallery base scenario.
#[wasm_bindgen]
pub fn permalink_diff(link: &str) -> Result<JsValue, JsValue> {
    let rows = permalink_diff_rows(link).map_err(js_error)?;
    to_value(&rows).map_err(js_error)
}

const CONTINUATION_LAUNCH_REASON: &str = "The imported owner checkpoint does not record its original browser founders. Save the owner checkpoint to continue this world, or reset explicitly to create a new initial recipe.";

fn continuation_launch_info() -> LaunchInfo {
    LaunchInfo {
        kind: "checkpoint_continuation".to_owned(),
        semantics: "saved_owner_continuation".to_owned(),
        shareable: false,
        seed: None,
        initial_population: None,
        brain_preset: None,
        recipe_version: None,
        reason: Some(CONTINUATION_LAUNCH_REASON.to_owned()),
    }
}

fn gallery_launch_info(link: &Permalink) -> LaunchInfo {
    LaunchInfo {
        kind: "gallery_reference".to_owned(),
        semantics: "gallery_configuration_restart".to_owned(),
        shareable: true,
        seed: Some(link.seed.to_string()),
        initial_population: None,
        brain_preset: None,
        recipe_version: None,
        reason: Some("This core gallery reference uses the gallery's population policy; it does not encode browser founders or their brain family.".to_owned()),
    }
}

fn validate_gallery_config(config: &ScriptBotsConfig) -> Result<(), String> {
    launch::validate_config(config, 0)?;
    if config.world_width > 4096 || config.world_height > 4096 {
        return Err(
            "world dimensions must not exceed 4096 for legacy browser gallery references"
                .to_owned(),
        );
    }
    Ok(())
}

/// Inspect a link's replay scope without creating or mutating a world.
pub fn permalink_info_details(link: &str) -> Result<LaunchInfo, String> {
    if link.starts_with(launch::PREFIX) {
        return launch::BrowserLaunch::decode(link).map(|launch| launch.info());
    }
    let permalink = Permalink::from_url_string(link).map_err(|error| error.to_string())?;
    let config = reconstruct_config_from_permalink(&permalink)?;
    validate_gallery_config(&config)?;
    Ok(gallery_launch_info(&permalink))
}

/// Return initial-condition metadata with exact decimal seeds and explicit scope.
#[wasm_bindgen]
pub fn permalink_info(link: &str) -> Result<JsValue, JsValue> {
    permalink_info_details(link)
        .map_err(js_error)?
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(js_error)
}

/// Information about the running build identity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildIdentityResult {
    /// Fingerprint of the toolchain file, or `unavailable`.
    pub toolchain_digest: String,
    /// Fingerprint of the dependency lockfile, or `unavailable`.
    pub lockfile_digest: String,
    /// Fingerprint of the recorded source inventory, or `unavailable`.
    pub core_digest: String,
    /// Scope of the recorded inputs, distinct from a binary attestation.
    pub identity_scope: String,
    /// Qualifications on what a matching input record establishes.
    pub evidence: String,
}

/// Return the local running build identity as a JS object.
#[wasm_bindgen]
pub fn build_identity() -> Result<JsValue, JsValue> {
    let build = launch::BrowserBuildInputs::current();
    let res = BuildIdentityResult {
        toolchain_digest: display_fingerprint(build.toolchain_fingerprint),
        lockfile_digest: display_fingerprint(build.lockfile_fingerprint),
        core_digest: display_fingerprint(build.source_fingerprint),
        identity_scope: "recorded_browser_build_inputs".to_owned(),
        evidence: BROWSER_BUILD_EVIDENCE.to_owned(),
    };
    to_value(&res).map_err(js_error)
}

/// Structured build match assessment result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildMatchResult {
    /// Browser `recorded_match`/`mismatch`/`unavailable`, or legacy gallery assessment.
    pub status: String,
    /// Whether this compares captured browser inputs or legacy gallery identifiers.
    pub identity_scope: String,
    /// Qualifications on what the recorded comparison establishes.
    pub evidence: String,
    /// Source fingerprint or legacy core identifier encoded in the link.
    pub link_core_digest: String,
    /// Source fingerprint or legacy core identifier of this module.
    pub local_core_digest: String,
    /// Toolchain-file fingerprint or legacy identifier encoded in the link.
    pub link_toolchain_digest: String,
    /// Toolchain-file fingerprint or legacy identifier of this module.
    pub local_toolchain_digest: String,
    /// Lockfile fingerprint or legacy identifier encoded in the link.
    pub link_lockfile_digest: String,
    /// Lockfile fingerprint or legacy identifier of this module.
    pub local_lockfile_digest: String,
}

/// Evaluate the build match between a permalink and the local WASM build identity without JS conversions.
pub fn check_build_match_identity(link: &str) -> Result<BuildMatchResult, String> {
    if link.starts_with(launch::PREFIX) {
        let recorded = launch::BrowserLaunch::decode(link)?.build;
        let local = launch::BrowserBuildInputs::current();
        return Ok(BuildMatchResult {
            status: recorded.comparison(&local).to_owned(),
            identity_scope: "recorded_browser_build_inputs".to_owned(),
            evidence: BROWSER_BUILD_EVIDENCE.to_owned(),
            link_core_digest: display_fingerprint(recorded.source_fingerprint),
            local_core_digest: display_fingerprint(local.source_fingerprint),
            link_toolchain_digest: display_fingerprint(recorded.toolchain_fingerprint),
            local_toolchain_digest: display_fingerprint(local.toolchain_fingerprint),
            link_lockfile_digest: display_fingerprint(recorded.lockfile_fingerprint),
            local_lockfile_digest: display_fingerprint(local.lockfile_fingerprint),
        });
    }
    let permalink = Permalink::from_url_string(link).map_err(|e| e.to_string())?;
    let local = canonical_build_link();
    let match_state = permalink.build_match(&local);
    let state_str = match match_state {
        BuildMatch::Exact => "exact",
        BuildMatch::Compatible => "compatible",
        BuildMatch::Mismatch => "mismatch",
    };

    Ok(BuildMatchResult {
        status: state_str.to_string(),
        identity_scope: "legacy_gallery_reference".to_owned(),
        evidence: "Legacy gallery identifiers are fixed reference values, not measured compiler, source or lockfile identity.".to_owned(),
        link_core_digest: format!("{:#018x}", permalink.build.core_digest),
        local_core_digest: format!("{:#018x}", local.core_digest),
        link_toolchain_digest: format!("{:#018x}", permalink.build.toolchain_digest),
        local_toolchain_digest: format!("{:#018x}", local.toolchain_digest),
        link_lockfile_digest: format!("{:#018x}", permalink.build.lockfile_digest),
        local_lockfile_digest: format!("{:#018x}", local.lockfile_digest),
    })
}

const BROWSER_BUILD_EVIDENCE: &str = "Compares the recorded source inventory, compiler, target, flags, profile, core lane and toolchain/lockfile FNV-1a fingerprints. These are noncryptographic input fingerprints, not authorization or proof of bit-exact cross-build replay.";

fn display_fingerprint(value: Option<String>) -> String {
    value.unwrap_or_else(|| "unavailable".to_owned())
}

/// Evaluate the build match between a permalink and the local WASM build identity.
#[wasm_bindgen]
pub fn check_build_match(link: &str) -> Result<JsValue, JsValue> {
    let res = check_build_match_identity(link).map_err(js_error)?;
    to_value(&res).map_err(js_error)
}

fn hex_first_16(bytes: &[u8]) -> String {
    let take_len = bytes.len().min(16);
    let mut s = String::with_capacity(take_len * 2);
    for &b in &bytes[..take_len] {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn extract_json_number(value: &serde_json::Value, path: &str) -> Option<f64> {
    let parts: Vec<&str> = path.split('.').collect();
    let mut current = value;
    for part in parts {
        current = current.get(part)?;
    }
    // Knob comparison rows deliberately expose f64, including integer config fields.
    #[allow(clippy::cast_precision_loss)]
    let number = current
        .as_f64()
        .or_else(|| current.as_i64().map(|i| i as f64))
        .or_else(|| current.as_u64().map(|u| u as f64));
    number
}

#[derive(Deserialize)]
struct PatchItem {
    knob: String,
    value: f64,
}

fn parse_knob_patch(patch_val: JsValue) -> Result<Vec<(String, f64)>, JsValue> {
    if patch_val.is_null() || patch_val.is_undefined() {
        return Ok(Vec::new());
    }
    if let Some(s) = patch_val.as_string() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if let Ok(map) = serde_json::from_str::<BTreeMap<String, f64>>(trimmed) {
            return Ok(map.into_iter().collect());
        }
        if let Ok(list) = serde_json::from_str::<Vec<PatchItem>>(trimmed) {
            return Ok(list
                .into_iter()
                .map(|item| (item.knob, item.value))
                .collect());
        }
        if let Ok(pairs) = serde_json::from_str::<Vec<(String, f64)>>(trimmed) {
            return Ok(pairs);
        }
    }
    if let Ok(map) = serde_wasm_bindgen::from_value::<BTreeMap<String, f64>>(patch_val.clone()) {
        return Ok(map.into_iter().collect());
    }
    if let Ok(list) = serde_wasm_bindgen::from_value::<Vec<PatchItem>>(patch_val.clone()) {
        return Ok(list
            .into_iter()
            .map(|item| (item.knob, item.value))
            .collect());
    }
    if let Ok(pairs) = serde_wasm_bindgen::from_value::<Vec<(String, f64)>>(patch_val) {
        return Ok(pairs);
    }
    Err(js_error(
        "knob_patch must be a JSON string, object { [knob]: value }, or array of { knob, value }",
    ))
}

fn bind_wander_brain(world: &mut WorldState, agent: AgentId, seed: u64) -> Result<()> {
    if world.try_update_agent_runtime(agent, |runtime| {
        runtime.brain = BrainBinding::with_runner(Box::new(WanderBrain::new(seed)));
    })? {
        Ok(())
    } else {
        Err(anyhow::anyhow!(
            "agent runtime missing while binding wander brain"
        ))
    }
}

struct WanderBrain {
    rng: SmallRngStream,
}

impl WanderBrain {
    fn new(seed: u64) -> Self {
        Self {
            rng: SmallRngStream::seed_from_u64(seed),
        }
    }
}

impl BrainRunner for WanderBrain {
    fn kind(&self) -> &'static str {
        "wasm.wander"
    }

    #[allow(
        clippy::suboptimal_flops,
        reason = "the wander brain's separately rounded f32 operations are part of seeded native/WASM snapshot parity; FMA changes those bits"
    )]
    fn tick(&mut self, inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
        let mut outputs = [0.0; OUTPUT_SIZE];
        let left_eye = sensor(inputs, 0);
        let right_eye = sensor(inputs, 1);
        let drift = self.rng.random_range(-0.35..0.35);
        let forward = self.rng.random_range(0.45..0.9);
        let turn = (right_eye - left_eye) * 0.5 + drift;

        outputs[0] = clamp01(forward + turn);
        outputs[1] = clamp01(forward - turn);
        outputs[2] = clamp01(0.6 * sensor(inputs, 2) + 0.4 * self.rng.random::<f32>());
        outputs[3] = clamp01(0.6 * sensor(inputs, 3) + 0.4 * self.rng.random::<f32>());
        outputs[4] = clamp01(0.6 * sensor(inputs, 4) + 0.4 * self.rng.random::<f32>());
        outputs[5] = clamp01(sensor(inputs, 5) * 0.4 + self.rng.random_range(0.0..0.15));
        outputs[6] = if self.rng.random::<f32>() > 0.98 {
            1.0
        } else {
            0.0
        };
        outputs[7] = clamp01(sensor(inputs, 6) * 0.3);
        outputs[8] = clamp01(sensor(inputs, 7) * 0.3);
        outputs
    }
}

fn sensor(inputs: &[f32; INPUT_SIZE], idx: usize) -> f32 {
    inputs.get(idx).copied().unwrap_or_default()
}

const fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    use scriptbots_core::DYNAMIC_WORLD_SNAPSHOT_SCHEMA;
    use scriptbots_core::permalink::BuildLink;
    use scriptbots_core::{BirthOrigin, ScriptBotsConfig};
    use scriptbots_runtime::portable_replay::{
        PortableReplayPackage, ReplayScientificInput, compute_sha256,
    };
    use std::sync::{Arc, Mutex};
    use wasm_bindgen_test::*;

    wasm_bindgen_test_configure!(run_in_browser);

    fn checkpoint_world(brain: Option<BrainPreset>, strategy: SeedStrategy) -> Simulation {
        Simulation::new(SimSpec::new(
            ScriptBotsConfig {
                world_width: 160,
                world_height: 160,
                food_cell_size: 40,
                persistence_interval: 0,
                reproduction_energy_threshold: f32::MAX,
                ..Default::default()
            },
            3,
            Some(17),
            SnapshotFormat::Json,
            strategy,
            brain,
        ))
        .unwrap()
    }

    struct BrowserReplayFixture {
        owner: Simulation,
        package: PortableReplayPackage,
        snapshots: BTreeMap<u64, serde_json::Value>,
        digests: BTreeMap<u64, String>,
    }

    fn native_replay_owner(world: WorldState, spec: SimSpec) -> Simulation {
        let mut core = HostCore::new(
            HostSessionId::new(u64::MAX - 17),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                capture_agent_visuals: true,
                ..Default::default()
            },
        )
        .unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let controls = NullFrontend::new(core.local_port(), 1);
        Simulation {
            core,
            controls,
            spec,
            now_nanos: 0,
            environment_cache: RemoteEnvironmentCache::default(),
            environment_js: None,
        }
    }

    fn native_replay_package(
        owner: &Simulation,
        saved: &scriptbots_runtime::HostCheckpointV1,
    ) -> PortableReplayPackage {
        let bytes = saved.encode().unwrap();
        let source = saved.world_checkpoint();
        let endpoint = owner.core.scientific_digest_cut().unwrap();
        let audit = owner.core.world().config_audit();
        let config_count =
            usize::try_from(endpoint.config_revision.get() - saved.config_revision().get())
                .unwrap();
        PortableReplayPackage {
            source_session_id: saved.session_id(),
            checkpoint: CheckpointDescriptor {
                checkpoint_id: format!(
                    "ckpt-00000000000000000000000000000000-t{}",
                    saved.tick().0
                ),
                tick: saved.tick().0,
                agent_count: source.agent_count(),
                world_digest_v1: source.source_digest().overall.clone(),
                byte_size: u64::try_from(bytes.len()).unwrap(),
                checksum_blake3: blake3::hash(&bytes).to_hex().to_string(),
                checksum_sha256: compute_sha256(&bytes),
                schema: scriptbots_runtime::HOST_CHECKPOINT_V1_SCHEMA.to_owned(),
                created_at_utc: "2026-12-10T12:00:00Z".to_owned(),
                description: Some("Native owner with recorded configuration and ecology".to_owned()),
            },
            checkpoint_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            source_scientific_revision: saved.scientific_revision(),
            source_config_revision: saved.config_revision(),
            source_persistence_interval: saved.config().persistence_interval,
            endpoint: endpoint.digest,
            endpoint_scientific_revision: endpoint.scientific_revision,
            endpoint_config_revision: endpoint.config_revision,
            config_audit: audit[audit.len() - config_count..].to_vec(),
            scientific_commands: endpoint
                .scientific_commands
                .iter()
                .filter(|entry| entry.boundary().revisions.scientific > saved.scientific_revision())
                .map(ReplayScientificInput::from)
                .collect(),
        }
    }

    fn record_replay_cut(fixture: &mut BrowserReplayFixture) {
        let publication = fixture.owner.core.latest_snapshot();
        fixture.snapshots.insert(
            publication.world.tick,
            serde_json::to_value(BrowserFrame::new(&publication)).unwrap()["snapshot"].clone(),
        );
        match fixture.owner.core.scientific_digest_v1() {
            Ok(digest) => {
                fixture.digests.insert(publication.world.tick, digest.overall);
            }
            Err(scriptbots_core::CharacterizationError::NonQuiescent {
                pending_deaths: 0,
                pending_spawns: 0,
                simulation_commands,
            }) if simulation_commands > 0 => {}
            Err(error) => panic!("fixture has no reviewable scientific cut: {error}"),
        }
    }

    fn browser_replay_fixture(brain: Option<BrainPreset>) -> BrowserReplayFixture {
        let spec = checkpoint_world(brain, SeedStrategy::None).spec;
        let mut world = WorldState::new(spec.config()).unwrap();
        seed_agents(&mut world, 3, SeedStrategy::None, brain, &mut None).unwrap();
        let mut owner = native_replay_owner(world, spec);
        owner.tick(2).unwrap();
        owner.checkpoint().unwrap();
        let saved = owner.core.capture_host_checkpoint_v1().unwrap();
        let mut fixture = BrowserReplayFixture {
            package: native_replay_package(&owner, &saved),
            owner,
            snapshots: BTreeMap::new(),
            digests: BTreeMap::new(),
        };
        record_replay_cut(&mut fixture);

        // This edit arrives after the saved cut at the same tick. Seeking the
        // source must preserve that original cut, while later ticks include it.
        let mut config = fixture.owner.core.world().config().clone();
        config.food_growth_rate = 0.075;
        fixture
            .owner
            .apply_command(HostCommand::UpdateConfig(Box::new(config)))
            .unwrap();
        fixture.owner.tick(1).unwrap();
        record_replay_cut(&mut fixture);
        fixture.owner.tick(1).unwrap();

        let request = web_intervention_request(&fixture.owner);
        fixture.owner.intervene(&request).unwrap();
        let mut second = web_intervention_request(&fixture.owner);
        second.request_id = "portable-replay-bloom".to_owned();
        second.intervention = scriptbots_core::Intervention::Bloom {
            region: scriptbots_core::Region::All,
            amount: 0.1,
        };
        fixture.owner.intervene(&second).unwrap();
        assert!(matches!(
            fixture.owner.core.scientific_digest_v1(),
            Err(scriptbots_core::CharacterizationError::NonQuiescent {
                pending_deaths: 0,
                pending_spawns: 0,
                simulation_commands: 2,
            })
        ));
        record_replay_cut(&mut fixture);
        for _ in 0..2 {
            fixture.owner.tick(1).unwrap();
            record_replay_cut(&mut fixture);
        }
        fixture.package = native_replay_package(&fixture.owner, &saved);
        assert_eq!(fixture.package.config_audit.len(), 1);
        assert_eq!(fixture.package.scientific_commands.len(), 2);
        fixture
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn portable_native_replay_seeks_real_inputs_and_preserves_live_owner() {
        for brain in [
            None,
            Some(BrainPreset::Mlp),
            Some(BrainPreset::Dwraon),
            Some(BrainPreset::Assembly),
        ] {
            let mut fixture = browser_replay_fixture(brain);
            let bytes = fixture.package.encode().unwrap();
            let live_checkpoint = fixture.owner.checkpoint().unwrap();
            let live_clock = fixture.owner.now_nanos;
            let replay = PortableReplayHandle::from_bytes(&bytes).unwrap();
            let metadata = serde_json::to_value(replay.source_metadata()).unwrap();
            let session = (u64::MAX - 17).to_string();
            assert_eq!(metadata["sourceSessionId"], session);
            assert_eq!(metadata["checkpoint"]["tick"], 2);
            assert_eq!(metadata["capturedThroughTick"], "6");
            assert!(metadata.get("verifiedThroughTick").is_none());

            for target in ["6", "3", "4", "", "5", "2"] {
                let tick = if target.is_empty() {
                    2
                } else {
                    target.parse().unwrap()
                };
                let cut = replay.seek_cut(target).unwrap();
                let review = serde_json::to_value(replay.review(&cut)).unwrap();
                assert_eq!(review["schema"], "scriptbots.portable-replay-review.v1");
                assert_eq!(review["sourceSessionId"], session);
                assert_eq!(review["frame"]["identity"]["sessionId"], session);
                assert_eq!(review["targetTick"], tick.to_string());
                assert_eq!(review["verifiedThroughTick"], "6");
                assert_eq!(
                    review["capturedCurrentDigest"],
                    fixture.package.endpoint.overall
                );
                assert_eq!(review["frame"]["snapshot"], fixture.snapshots[&tick]);
                assert_eq!(review["frame"]["playback"]["paused"], true);
                assert_eq!(
                    review["frame"]["environment"]["cells"]
                        .as_array()
                        .unwrap()
                        .len(),
                    16
                );
                assert!(cut.publication.last_applied_command.is_none());
                if tick == 4 {
                    assert!(review["worldDigest"].is_null());
                    assert_eq!(review["worldDigestStatus"], "pending_inputs");
                } else {
                    assert_eq!(review["worldDigest"], fixture.digests[&tick]);
                    assert_eq!(review["worldDigestStatus"], "computed");
                }
            }
            assert_eq!(fixture.owner.now_nanos, live_clock);
            assert_eq!(fixture.owner.checkpoint().unwrap(), live_checkpoint);
            assert_eq!(
                fixture.owner.core.scientific_digest_v1().unwrap(),
                fixture.package.endpoint
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn portable_native_replay_refuses_missing_reordered_and_false_endpoint_evidence() {
        let mut fixture = browser_replay_fixture(Some(BrainPreset::Mlp));
        let live_checkpoint = fixture.owner.checkpoint().unwrap();
        let first = fixture.package.scientific_commands.remove(0);
        assert!(PortableReplayHandle::from_bytes(&fixture.package.encode().unwrap()).is_err());
        fixture.package.scientific_commands.insert(0, first);
        fixture.package.scientific_commands.swap(0, 1);
        assert!(PortableReplayHandle::from_bytes(&fixture.package.encode().unwrap()).is_err());
        fixture.package.scientific_commands.swap(0, 1);
        let edit = fixture.package.config_audit.remove(0);
        assert!(PortableReplayHandle::from_bytes(&fixture.package.encode().unwrap()).is_err());
        fixture.package.config_audit.push(edit);

        // Recompute the transport checksum around a false endpoint. Import may
        // describe that claim, but even the original source cut must not return.
        assert_ne!(fixture.package.endpoint.overall, "0000000000000000");
        fixture.package.endpoint.overall = "0000000000000000".to_owned();
        let replay = PortableReplayHandle::from_bytes(&fixture.package.encode().unwrap()).unwrap();
        assert_eq!(replay.source_metadata().captured_through_tick, "6");
        for target in ["", "2", "3", "4", "6"] {
            let error = replay.seek_cut(target).err().unwrap();
            assert!(format!("{error:#}").contains("captured current scientific digest"));
        }
        assert_eq!(fixture.owner.checkpoint().unwrap(), live_checkpoint);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn portable_native_replay_rejects_invalid_targets_and_corrupt_files() {
        let mut fixture = browser_replay_fixture(None);
        let bytes = fixture.package.encode().unwrap();
        let replay = PortableReplayHandle::from_bytes(&bytes).unwrap();
        let live_checkpoint = fixture.owner.checkpoint().unwrap();
        for target in [
            "0",
            "1",
            "7",
            "01",
            "+3",
            " 3",
            "3 ",
            "3.0",
            "3e0",
            "-1",
            "18446744073709551616",
        ] {
            assert!(replay.seek_cut(target).is_err(), "{target}");
        }
        let error = replay.seek_cut("9007199254740992").err().unwrap();
        assert!(error.to_string().contains("browser's exact snapshot range"));
        assert!(replay.seek_cut("").is_ok());
        assert!(PortableReplayHandle::from_bytes(&[]).is_err());
        assert!(PortableReplayHandle::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut corrupt = bytes.clone();
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 1;
        assert!(PortableReplayHandle::from_bytes(&corrupt).is_err());
        let error =
            PortableReplayHandle::from_bytes(&vec![0; MAX_BROWSER_PORTABLE_REPLAY_BYTES + 1])
                .err()
                .unwrap();
        assert!(error.to_string().contains("bytes"));
        assert_eq!(fixture.owner.checkpoint().unwrap(), live_checkpoint);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn portable_native_replay_enforces_browser_registry_and_future_config_limits() {
        let spec = checkpoint_world(None, SeedStrategy::None).spec;
        let mut world = WorldState::new(spec.config()).unwrap();
        world
            .brain_registry_mut()
            .unwrap()
            .register_family(
                "not-compiled-for-browser",
                Box::new(DwraonFamilyAdapter::default()),
            )
            .unwrap();
        let owner = native_replay_owner(world, spec);
        let saved = owner.core.capture_host_checkpoint_v1().unwrap();
        let package = native_replay_package(&owner, &saved);
        let error = PortableReplayHandle::from_bytes(&package.encode().unwrap())
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("brain registry unavailable"));

        let spec = checkpoint_world(None, SeedStrategy::None).spec;
        let world = WorldState::new(spec.config()).unwrap();
        let mut owner = native_replay_owner(world, spec);
        let saved = owner.core.capture_host_checkpoint_v1().unwrap();
        let mut config = owner.core.world().config().clone();
        config.population_spawn_count = u32::from(u16::MAX);
        owner
            .apply_command(HostCommand::UpdateConfig(Box::new(config)))
            .unwrap();
        let package = native_replay_package(&owner, &saved);
        let live_digest = owner.core.scientific_digest_v1().unwrap();
        // Native policy permits this bounded count; the browser's tighter policy
        // must inspect the future edit even when returning the saved source cut.
        let bytes = package.encode().unwrap();
        PortableReplay::decode(&bytes)
            .unwrap()
            .seek(0, |checkpoint| {
                Simulation::checkpoint_registry(checkpoint)
                    .map(|(registry, _)| registry)
                    .map_err(|error| PortableReplayError::BadRequest(error.to_string()))
            })
            .unwrap();
        let replay = PortableReplayHandle::from_bytes(&bytes).unwrap();
        assert!(replay.seek_cut("").is_err());
        assert_eq!(owner.core.scientific_digest_v1().unwrap(), live_digest);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn portable_native_replay_js_api_preserves_exact_strings_and_pending_inputs() {
        let fixture = browser_replay_fixture(Some(BrainPreset::Dwraon));
        let replay = import_portable_replay(&fixture.package.encode().unwrap()).unwrap();
        let metadata: serde_json::Value = from_value(replay.metadata_js().unwrap()).unwrap();
        assert_eq!(metadata["sourceSessionId"], (u64::MAX - 17).to_string());
        assert_eq!(metadata["capturedThroughTick"], "6");
        assert!(metadata.get("verifiedThroughTick").is_none());
        let review: serde_json::Value = from_value(replay.seek_js("4").unwrap()).unwrap();
        assert_eq!(review["sourceSessionId"], metadata["sourceSessionId"]);
        assert_eq!(review["targetTick"], "4");
        assert_eq!(review["verifiedThroughTick"], "6");
        assert!(review["worldDigest"].is_null());
        assert_eq!(review["worldDigestStatus"], "pending_inputs");
        assert_eq!(review["frame"]["snapshot"], fixture.snapshots[&4]);
        assert!(replay.seek_js("4.0").is_err());
    }

    /// A native build must evolve this world's whole science digest bit for bit as the browser does
    /// (bd-wasm-dwraon-mutation-zfki, bd-hbf6). By tick 200 this mixed-brain world holds 685
    /// creatures after 230 MLP, 212 DWRAON and 204 Assembly births, so hundreds of mutated genomes,
    /// trait mutations and birth placements pass through the portable `libm` math. The expected
    /// lanes were recorded in Node from this crate's own `wasm32-unknown-unknown` package
    /// (`wasm-pack build --target web`), built from the same options JSON the browser's `init_sim`
    /// receives; one `tick(200)`, 200 single ticks and 200 ticks with a snapshot read after each all
    /// gave them. A deliberate science change moves them: record new values from the wasm32 build,
    /// never from a native run, or this test stops checking anything.
    ///
    /// Every lane and the overall digest are compared. Creature 406's spike length is where the
    /// signed-zero `max` tie showed (bd-hbf6): before the portable `max`/`min`, it was -0 in the
    /// browser and +0 on Apple Silicon from tick 175.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn mixed_brain_births_match_the_browser_build_bit_for_bit() {
        let mut config = serde_json::to_value(ScriptBotsConfig::default()).unwrap();
        for (key, value) in [
            ("world_width", serde_json::json!(1000)),
            ("world_height", serde_json::json!(1000)),
            ("food_cell_size", serde_json::json!(50)),
            ("persistence_interval", serde_json::json!(0)),
            ("reproduction_cooldown", serde_json::json!(20)),
            ("reproduction_attempt_chance", serde_json::json!(0.5)),
            ("temperature_gradient_exponent", serde_json::json!(1.5)),
            ("locomotion_model", serde_json::json!("solid")),
        ] {
            config[key] = value;
        }
        let options: InitOptions = serde_json::from_value(serde_json::json!({
            "seed": 7,
            "population": 48,
            "config": config,
            "mixed_brains": true,
            "preserve_population_config": true,
        }))
        .unwrap();
        let mut simulation = Simulation::new(options.into_spec()).unwrap();
        // Tick zero first: a match here means both targets built the same world, so a later
        // mismatch is divergence while it runs rather than a different configuration or founders.
        let founded = simulation.core.scientific_digest_v1().unwrap();
        assert_eq!(
            founded.overall, "887cefaf9118bebe",
            "this build founded a different world than the browser build; lanes: {founded:#?}"
        );
        simulation.tick(200).unwrap();
        let digest = simulation.core.scientific_digest_v1().unwrap();
        assert_eq!(digest.tick.0, 200);
        let lanes = [
            ("overall", digest.overall.as_str(), "7019dd04e81f4d5d"),
            ("agents", digest.agents.as_str(), "1b44e2bfb3733c12"),
            ("brains", digest.brains.as_str(), "56ec39402dfd716f"),
            ("food", digest.food.as_str(), "8e0b9238eabc00d2"),
            ("terrain", digest.terrain.as_str(), "1697953e73ab089b"),
            ("rng", digest.rng.overall.as_str(), "2f47ca73b5083457"),
            ("counters", digest.counters.as_str(), "c4774950472c0da3"),
            (
                "brain_registry",
                digest.brain_registry.as_str(),
                "7d3bb0c7b33e0864",
            ),
            ("config", digest.config.as_str(), "f3ed6d477123cd1a"),
            ("effects", digest.effects.as_str(), "9c1f7094202ae5c9"),
            (
                "derived_transition",
                digest.derived_transition.as_str(),
                "a63d800f019c4151",
            ),
            ("origins", digest.origins.as_str(), "233af83e1f16c8da"),
        ];
        for (lane, native, browser) in lanes {
            assert_eq!(
                native, browser,
                "the {lane} lane differs from the browser build's; lanes: {digest:#?}"
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_default_creates_versioned_mlp_genomes_and_can_continue() {
        let options: InitOptions = serde_json::from_value(serde_json::json!({
            "seed": 17,
            "population": 3,
            "config": checkpoint_world(None, SeedStrategy::None).spec.base_config,
        }))
        .unwrap();
        let spec = options.into_spec();
        assert_eq!(spec.default_brain, Some(BrainPreset::Mlp));
        assert_eq!(spec.seed_strategy, SeedStrategy::None);
        assert_eq!(
            InitOptions::default().into_spec().default_brain,
            spec.default_brain
        );
        let mut original = Simulation::new(spec).unwrap();
        assert_eq!(original.core.world().agent_count(), 3);
        for id in original.core.world().agents().iter_handles() {
            assert_eq!(
                original
                    .core
                    .world()
                    .agent_runtime(id)
                    .unwrap()
                    .brain
                    .kind(),
                Some(MlpBrain::KIND.as_str())
            );
            assert!(original.core.world().agent_brain_genome(id).is_some());
            assert!(
                original
                    .core
                    .world()
                    .agent_brain_evaluator_state(id)
                    .unwrap()
                    .is_some()
            );
        }
        original.tick(2).unwrap();
        let mut restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        original.tick(1).unwrap();
        restored.tick(1).unwrap();
        assert_eq!(
            original.core.scientific_digest_v1().unwrap(),
            restored.core.scientific_digest_v1().unwrap()
        );

        for (choice, expected) in [
            ("wander", SeedStrategy::Wander),
            ("none", SeedStrategy::None),
        ] {
            let explicit: InitOptions =
                serde_json::from_value(serde_json::json!({"seed_strategy": choice})).unwrap();
            let spec = explicit.into_spec();
            assert_eq!(spec.seed_strategy, expected);
            assert_eq!(spec.default_brain, None);
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_evolutionary_families_bind_offspring_and_restore_their_genomes() {
        for preset in [BrainPreset::Mlp, BrainPreset::Dwraon, BrainPreset::Assembly] {
            let mut spec = checkpoint_world(Some(preset), SeedStrategy::None).spec;
            // A zero threshold disables natural reproduction. Give every diet
            // one full cooldown per tick so this exercises actual births.
            spec.base_config.reproduction_energy_threshold = 0.1;
            spec.base_config.reproduction_energy_cost = 0.0;
            spec.base_config.reproduction_cooldown = 1;
            spec.base_config.reproduction_rate_herbivore = 1.0;
            spec.base_config.reproduction_rate_carnivore = 1.0;
            spec.base_config.reproduction_attempt_interval = 1;
            spec.base_config.reproduction_attempt_chance = 1.0;
            spec.base_config.reproduction_partner_chance = 0.0;
            spec.base_config.metabolism_drain = 0.0;
            spec.base_config.movement_drain = 0.0;
            spec.base_config.spike_damage = 0.0;
            spec.base_config.spike_energy_cost = 0.0;
            let mut simulation = Simulation::new(spec).unwrap();
            let founders = simulation
                .snapshot()
                .agents
                .iter()
                .map(|agent| agent.uid)
                .collect::<Vec<_>>();
            simulation.tick(1).unwrap();
            let world = simulation.core.world();
            let children = world
                .agents()
                .iter_handles()
                .filter(|id| !founders.contains(&world.agent_uid(*id).unwrap()))
                .collect::<Vec<_>>();
            assert!(
                !children.is_empty(),
                "{} must produce real offspring",
                preset.name()
            );
            for id in children {
                let runtime = world.agent_runtime(id).unwrap();
                assert_eq!(runtime.brain.kind(), Some(preset.kind()));
                let genome = world
                    .agent_brain_genome(id)
                    .expect("offspring must inherit a versioned genome");
                assert!(founders.contains(&genome.provenance().parents[0].unwrap()));
                assert!(world.agent_brain_evaluator_state(id).unwrap().is_some());
            }
            let mut restored =
                Simulation::from_checkpoint(&simulation.checkpoint().unwrap()).unwrap();
            simulation.tick(1).unwrap();
            restored.tick(1).unwrap();
            assert_eq!(
                simulation.core.scientific_digest_v1().unwrap(),
                restored.core.scientific_digest_v1().unwrap()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_refuses_cross_family_registry_substitution() {
        for preset in [BrainPreset::Mlp, BrainPreset::Dwraon, BrainPreset::Assembly] {
            let mut original = checkpoint_world(Some(preset), SeedStrategy::None);
            let bytes = original.checkpoint().unwrap();
            let checkpoint = scriptbots_runtime::VolatileHostCheckpointV1::decode(&bytes).unwrap();
            let wrong_preset = if preset == BrainPreset::Mlp {
                BrainPreset::Dwraon
            } else {
                BrainPreset::Mlp
            };
            let mut wrong_registry = scriptbots_core::BrainRegistry::new();
            wrong_preset.register(&mut wrong_registry).unwrap();
            assert!(
                checkpoint
                    .host_checkpoint()
                    .restore_world(wrong_registry)
                    .is_err()
            );
            let restored = Simulation::from_checkpoint(&bytes).unwrap();
            assert_eq!(restored.spec.default_brain, Some(preset));
            assert_eq!(
                original.core.scientific_digest_v1().unwrap(),
                restored.core.scientific_digest_v1().unwrap()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn multiband_science_owner_and_reset_keep_the_same_layout() {
        let spec = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None).spec;
        let mut original = Simulation::new_with_bands(spec, 3).unwrap();
        original.tick(3).unwrap();
        let bytes = original.world_checkpoint().unwrap();
        let mut imported = Simulation::from_world_checkpoint(&bytes).unwrap();
        assert_eq!(imported.world_checkpoint().unwrap(), bytes);
        let mut resumed = Simulation::from_checkpoint(&imported.checkpoint().unwrap()).unwrap();
        original.tick(4).unwrap();
        resumed.tick(4).unwrap();
        assert_eq!(
            original.core.scientific_digest_v1().unwrap(),
            resumed.core.scientific_digest_v1().unwrap()
        );
        resumed.reset(Some(42)).unwrap();
        assert_eq!(resumed.core.world().io_layout().bands, 3);
        assert!(resumed.spec.launch.is_none());
        resumed.tick(1).unwrap();
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_roundtrips_core_codec_and_future_transitions() {
        for preset in [
            None,
            Some(BrainPreset::Mlp),
            Some(BrainPreset::Dwraon),
            Some(BrainPreset::Assembly),
        ] {
            let mut original = checkpoint_world(preset, SeedStrategy::None);
            original.tick(5).unwrap();
            let source_session = original.core.latest_snapshot().session_id;
            let source_command = original
                .core
                .latest_snapshot()
                .last_applied_command
                .unwrap();
            let source_digest = original.core.scientific_digest_v1().unwrap();
            let source_revisions = original.core.latest_snapshot().revisions;
            let bytes = original.world_checkpoint().unwrap();
            assert_eq!(original.core.scientific_digest_v1().unwrap(), source_digest);
            assert_eq!(original.core.latest_snapshot().revisions, source_revisions);
            let cut = scriptbots_core::WorldCheckpointV1::decode(&bytes).unwrap();
            assert_eq!(cut.encode().unwrap(), bytes);
            assert_eq!(cut.source_digest(), &source_digest);

            // The independent core consumer uses the same raw codec as native
            // checkpoint tools; it never passes through the browser owner codec.
            let (registry, _) = Simulation::checkpoint_registry(&cut).unwrap();
            let mut native = WorldState::restore_checkpoint_v1(&cut, registry).unwrap();
            let imported = import_world_checkpoint(&bytes).unwrap();
            assert_eq!(imported.launch_info().kind, "scientific_checkpoint");
            assert_eq!(imported.launch_info().semantics, "scientific_cut_new_owner");
            assert_eq!(imported.launch_info().seed.as_deref(), Some("17"));
            assert_eq!(imported.launch_info().initial_population, None);
            assert!(!imported.launch_info().shareable);
            assert!(imported.permalink_string().is_err());
            assert!(imported.fork_patch(&[]).is_err());
            let mut imported = imported.inner.borrow_mut();
            let snapshot = imported.core.latest_snapshot();
            assert_ne!(snapshot.session_id, source_session);
            assert!(snapshot.playback.paused);
            assert_eq!(snapshot.last_applied_command, None);
            assert_eq!(snapshot.revisions.control.get(), 0);
            assert!(snapshot.summary_history.is_empty());
            assert!(
                imported
                    .controls
                    .command_status(source_command)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(imported.core.scientific_digest_v1().unwrap(), source_digest);
            imported.drive(10_000.0).unwrap();
            assert_eq!(imported.core.world_tick().0, 5, "import starts paused");
            assert_eq!(imported.world_checkpoint().unwrap(), bytes);

            let full = imported.checkpoint().unwrap();
            let full = scriptbots_runtime::VolatileHostCheckpointV1::decode(&full).unwrap();
            assert_eq!(
                full.host_checkpoint().journal_cut().last_journal_sequence,
                0
            );
            assert_eq!(
                full.host_checkpoint()
                    .journal_cut()
                    .last_scientific_event_sequence,
                0
            );
            for _ in 0..4 {
                original.tick(1).unwrap();
                imported.tick(1).unwrap();
                native.step().unwrap();
                let expected = native.world_digest_v1().unwrap();
                assert_eq!(original.core.scientific_digest_v1().unwrap(), expected);
                assert_eq!(imported.core.scientific_digest_v1().unwrap(), expected);
            }
            let continued = Simulation::from_checkpoint(&imported.checkpoint().unwrap()).unwrap();
            assert_eq!(
                continued.core.scientific_digest_v1().unwrap(),
                imported.core.scientific_digest_v1().unwrap()
            );
            assert_eq!(
                continued.core.latest_snapshot().session_id,
                snapshot.session_id
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn fresh_scientific_imports_can_immediately_save_full_owner_continuations() {
        let mut sources: Vec<_> = BrainPreset::ALL
            .into_iter()
            .map(|preset| checkpoint_world(Some(preset), SeedStrategy::None))
            .collect();
        sources.push(checkpoint_world(None, SeedStrategy::None));
        sources.push(mixed_checkpoint_world(&BrainPreset::ALL, 2, false));
        for mut original in sources {
            let before = original.core.scientific_digest_v1().unwrap();
            let science = original.world_checkpoint().unwrap();
            let mut imported = Simulation::from_world_checkpoint(&science).unwrap();
            let full = imported.checkpoint().unwrap();
            let mut continued = Simulation::from_checkpoint(&full).unwrap();
            assert_eq!(imported.core.world_tick().0, 0);
            assert_eq!(continued.core.world_tick().0, 0);
            assert!(imported.core.latest_snapshot().playback.paused);
            assert_eq!(original.core.scientific_digest_v1().unwrap(), before);
            assert_eq!(imported.core.scientific_digest_v1().unwrap(), before);
            assert_eq!(continued.core.scientific_digest_v1().unwrap(), before);
            assert_eq!(continued.checkpoint().unwrap(), full);
            for steps in [1, 3] {
                original.tick(steps).unwrap();
                imported.tick(steps).unwrap();
                continued.tick(steps).unwrap();
                let expected = original.core.scientific_digest_v1().unwrap();
                assert_eq!(imported.core.scientific_digest_v1().unwrap(), expected);
                assert_eq!(continued.core.scientific_digest_v1().unwrap(), expected);
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_preserves_mixed_and_extinct_registry_state() {
        let presets = [BrainPreset::Assembly, BrainPreset::Mlp, BrainPreset::Dwraon];
        for (founders, dying) in [(0, false), (2, false), (2, true)] {
            let mut original = mixed_checkpoint_world(&presets, founders, dying);
            original.tick(1).unwrap();
            let bytes = original.world_checkpoint().unwrap();
            let mut imported = Simulation::from_world_checkpoint(&bytes).unwrap();
            assert_eq!(imported.spec.continuation_brains, presets);
            assert_eq!(imported.spec.default_brain, None);
            assert_same_mixed_science(&original, &imported);
            assert_eq!(imported.world_checkpoint().unwrap(), bytes);
            if dying || founders == 0 {
                assert_eq!(imported.core.world().agent_count(), 0);
            }
            let before = imported.core.scientific_digest_v1().unwrap();
            assert!(imported.reset(Some(41)).is_err());
            assert_eq!(imported.core.scientific_digest_v1().unwrap(), before);
            for _ in 0..3 {
                original.tick(1).unwrap();
                imported.tick(1).unwrap();
                assert_same_mixed_science(&original, &imported);
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_public_api_returns_an_advanced_core_cut() {
        let config = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None)
            .spec
            .config();
        let mut native = WorldState::new(config).unwrap();
        seed_agents(
            &mut native,
            3,
            SeedStrategy::None,
            Some(BrainPreset::Mlp),
            &mut None,
        )
        .unwrap();
        for _ in 0..7 {
            native.step().unwrap();
        }
        let bytes = native.checkpoint_v1().unwrap().encode().unwrap();
        let browser = import_world_checkpoint(&bytes).unwrap();
        for steps in [0, 1, 3] {
            for _ in 0..steps {
                native.step().unwrap();
            }
            let snapshot = browser.tick_snapshot(steps).unwrap();
            assert_eq!(snapshot.tick, native.tick().0);
            let returned = browser.world_checkpoint_js().unwrap();
            let cut = scriptbots_core::WorldCheckpointV1::decode(&returned).unwrap();
            assert_eq!(cut.source_digest(), &native.world_digest_v1().unwrap());
            let mut registry = scriptbots_core::BrainRegistry::new();
            BrainPreset::Mlp.register(&mut registry).unwrap();
            let mut exported = WorldState::restore_checkpoint_v1(&cut, registry).unwrap();
            native.step().unwrap();
            exported.step().unwrap();
            browser.tick_snapshot(1).unwrap();
            assert_eq!(
                native.world_digest_v1().unwrap(),
                exported.world_digest_v1().unwrap()
            );
            let browser_cut =
                scriptbots_core::WorldCheckpointV1::decode(&browser.world_checkpoint_js().unwrap())
                    .unwrap();
            assert_eq!(
                browser_cut.source_digest(),
                &native.world_digest_v1().unwrap()
            );
        }
        browser.register_brain_js("dwraon").unwrap();
        assert_eq!(browser.launch_info().kind, "browser_launch");
        assert!(browser.launch_info().shareable);
        assert_eq!(browser.tick_snapshot(0).unwrap().tick, 0);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_reports_the_rng_root_after_config_seed_edits() {
        for configured_seed in [None, Some(991)] {
            let config = checkpoint_world(None, SeedStrategy::None).spec.config();
            let mut source = WorldState::new(config).unwrap();
            seed_agents(
                &mut source,
                3,
                SeedStrategy::None,
                Some(BrainPreset::Mlp),
                &mut None,
            )
            .unwrap();
            source.step().unwrap();
            let mut edited = source.config().clone();
            edited.rng_seed = configured_seed;
            source.apply_config_update(edited).unwrap();
            assert_eq!(source.agent_substream_protocol_v1().root_seed(), 17);
            let bytes = source.checkpoint_v1().unwrap().encode().unwrap();
            let browser = import_world_checkpoint(&bytes).unwrap();
            assert_eq!(browser.launch_info().seed.as_deref(), Some("17"));
            assert_eq!(
                browser.inner.borrow().core.world().config().rng_seed,
                configured_seed
            );
            assert_eq!(browser.world_checkpoint_js().unwrap(), bytes);
            source.step().unwrap();
            browser.tick_snapshot(1).unwrap();
            let returned =
                scriptbots_core::WorldCheckpointV1::decode(&browser.world_checkpoint_js().unwrap())
                    .unwrap();
            assert_eq!(returned.source_digest(), &source.world_digest_v1().unwrap());
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_refuses_omitted_auxiliary_state() {
        use scriptbots_core::{EvolutionSelectionMode, WorldCheckpointError};

        for (selection_mode, communication_scramble, reason) in [
            (EvolutionSelectionMode::Novelty, false, "selection history"),
            (
                EvolutionSelectionMode::Curiosity { w: 0.5 },
                false,
                "selection history",
            ),
            (EvolutionSelectionMode::Fitness, true, "scrambling RNG"),
        ] {
            let mut spec = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None).spec;
            spec.base_config.selection_mode = selection_mode;
            spec.base_config.communication_scramble = communication_scramble;
            let mut source = Simulation::new(spec).unwrap();
            let before = source.core.scientific_digest_v1().unwrap();
            let expected_feature = if communication_scramble {
                "communication scrambling RNG"
            } else {
                "selection history"
            };
            assert!(matches!(
                source.core.world().checkpoint_v1(),
                Err(WorldCheckpointError::RequiresHostContinuity { feature })
                    if feature == expected_feature
            ));
            let (cut, _) = source
                .core
                .world()
                .capture_host_checkpoint_parts_v1()
                .unwrap();
            assert!(matches!(
                cut.validate_standalone_restore(),
                Err(WorldCheckpointError::RequiresHostContinuity { feature })
                    if feature == expected_feature
            ));
            let bytes = cut.encode().unwrap();
            let error = Simulation::from_world_checkpoint(&bytes).err().unwrap();
            assert!(format!("{error:#}").contains(reason));
            let error = source.world_checkpoint().unwrap_err();
            assert!(format!("{error:#}").contains(reason));
            assert_eq!(source.core.scientific_digest_v1().unwrap(), before);

            // Only raw scientific interchange has this refusal. The complete
            // owner checkpoint retains the auxiliary state and remains usable.
            let full = source.checkpoint().unwrap();
            let continued = Simulation::from_checkpoint(&full).unwrap();
            assert_eq!(continued.core.scientific_digest_v1().unwrap(), before);
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_refuses_maps_requiring_host_continuity() {
        use scriptbots_core::WorldCheckpointError;

        let spec = checkpoint_world(None, SeedStrategy::None).spec;
        let mut world = WorldState::new(spec.config()).unwrap();
        let width = world.terrain().width();
        let height = world.terrain().height();
        let cells = world.terrain().tiles().len();
        let artifact = scriptbots_core::MapArtifact::new(
            world.terrain().clone(),
            None,
            Some(scriptbots_core::ScalarField::new(width, height, vec![0.9; cells]).unwrap()),
            None,
            None,
            scriptbots_core::MapArtifactMetadata {
                generator: scriptbots_core::MapGeneratorKind::RuleBased,
                tileset_id: "browser-scientific-import".to_owned(),
                tileset_hash: 1,
                seed: 17,
                width,
                height,
                attempt_count: 1,
                succeeded_on: 1,
                generated_at_epoch_ms: 0,
            },
        )
        .unwrap();
        world.apply_map_artifact(&artifact).unwrap();
        let mut source = owner_for_checkpoint_test(world, spec);
        assert!(matches!(
            source.core.world().checkpoint_v1(),
            Err(WorldCheckpointError::RequiresHostContinuity {
                feature: "imported map state"
            })
        ));
        let (cut, _) = source
            .core
            .world()
            .capture_host_checkpoint_parts_v1()
            .unwrap();
        let bytes = cut.encode().unwrap();
        assert!(matches!(
            WorldState::restore_checkpoint_v1(&cut, scriptbots_core::BrainRegistry::new()),
            Err(WorldCheckpointError::RequiresHostContinuity {
                feature: "imported map state"
            })
        ));
        let error = Simulation::from_world_checkpoint(&bytes).err().unwrap();
        assert!(matches!(
            error.downcast_ref::<WorldCheckpointError>(),
            Some(WorldCheckpointError::RequiresHostContinuity {
                feature: "imported map state"
            })
        ));
        assert!(
            source
                .world_checkpoint()
                .unwrap_err()
                .to_string()
                .contains("imported maps")
        );
        assert_eq!(
            source.core.scientific_digest_v1().unwrap(),
            *cut.source_digest()
        );
        let full = source.checkpoint().unwrap();
        let continued = Simulation::from_checkpoint(&full).unwrap();
        assert_eq!(
            continued.core.scientific_digest_v1().unwrap(),
            *cut.source_digest()
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_scientific_checkpoint_refusals_preserve_the_existing_owner() {
        let mut active = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
        active.tick(3).unwrap();
        let before = active.core.scientific_digest_v1().unwrap();
        let source_session = active.core.latest_snapshot().session_id;
        let bytes = active.world_checkpoint().unwrap();
        for index in [0, bytes.len() / 2, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[index] ^= 1;
            assert!(Simulation::from_world_checkpoint(&damaged).is_err());
        }
        assert!(Simulation::from_world_checkpoint(&[]).is_err());
        assert!(Simulation::from_world_checkpoint(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Simulation::from_world_checkpoint(&trailing).is_err());
        assert!(Simulation::from_world_checkpoint(&active.checkpoint().unwrap()).is_err());
        assert!(Simulation::from_checkpoint(&bytes).is_err());
        let oversized = vec![0; MAX_BROWSER_WORLD_CHECKPOINT_BYTES + 1];
        let error = Simulation::from_world_checkpoint(&oversized).err().unwrap();
        assert!(error.to_string().contains("exceeds"));
        assert_eq!(active.core.scientific_digest_v1().unwrap(), before);
        assert_eq!(active.core.latest_snapshot().session_id, source_session);
        assert_eq!(active.world_checkpoint().unwrap(), bytes);
        active.tick(1).unwrap();
        assert_eq!(active.core.world_tick().0, 4);

        // A native core cut can be valid while exceeding browser admission.
        let mut config = checkpoint_world(None, SeedStrategy::None).spec.config();
        config.population_spawn_count = u32::from(u16::MAX);
        let world = WorldState::new(config).unwrap();
        let native_bytes = world.checkpoint_v1().unwrap().encode().unwrap();
        let error = Simulation::from_world_checkpoint(&native_bytes)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("browser world limits"));
        assert_eq!(active.core.world_tick().0, 4);
    }

    fn owner_for_checkpoint_test(world: WorldState, spec: SimSpec) -> Simulation {
        let mut core = HostCore::new(
            fresh_browser_session().unwrap(),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: false,
                    speed_multiplier: 1.0,
                },
                ..Default::default()
            },
        )
        .unwrap();
        core.drive(ManualInstant::from_nanos(0)).unwrap();
        let controls = NullFrontend::new(core.local_port(), 1);
        Simulation {
            core,
            controls,
            spec,
            now_nanos: 0,
            environment_cache: RemoteEnvironmentCache::default(),
            environment_js: None,
        }
    }

    fn mixed_checkpoint_world(
        presets: &[BrainPreset],
        founders_per_family: usize,
        dying: bool,
    ) -> Simulation {
        let mut spec = checkpoint_world(None, SeedStrategy::None).spec;
        spec.initial_population = presets.len() * founders_per_family;
        spec.base_config.food_intake_rate = 0.0;
        spec.base_config.food_sharing_rate = 0.0;
        spec.base_config.food_transfer_rate = 0.0;
        spec.base_config.metabolism_drain = 0.0;
        spec.base_config.movement_drain = 0.0;
        spec.base_config.spike_damage = 0.0;
        spec.base_config.spike_energy_cost = 0.0;
        spec.base_config.temperature_discomfort_rate = 0.0;
        spec.base_config.aging_health_decay_rate = 0.0;
        spec.launch = None;
        spec.continuation_brains = presets.to_vec();
        let mut world = WorldState::new(spec.config()).unwrap();
        for &preset in presets {
            seed_agents(
                &mut world,
                founders_per_family,
                SeedStrategy::None,
                Some(preset),
                &mut None,
            )
            .unwrap();
        }
        if dying {
            let ids = world.agents().iter_handles().collect::<Vec<_>>();
            for id in ids {
                assert!(
                    world
                        .try_update_agent(id, |agent, runtime| {
                            agent.health = 0.0;
                            runtime.energy = 0.0;
                        })
                        .unwrap()
                );
            }
        }
        owner_for_checkpoint_test(world, spec)
    }

    fn assert_same_mixed_science(original: &Simulation, restored: &Simulation) {
        assert_eq!(
            original.core.scientific_digest_v1().unwrap(),
            restored.core.scientific_digest_v1().unwrap()
        );
        let original = original.core.world();
        let restored = restored.core.world();
        assert_eq!(original.agent_count(), restored.agent_count());
        for id in original.agents().iter_handles() {
            let uid = original.agent_uid(id).unwrap();
            let restored_id = restored
                .agents()
                .iter_handles()
                .find(|candidate| restored.agent_uid(*candidate) == Some(uid))
                .unwrap();
            assert_eq!(
                original.agent_runtime(id).unwrap().brain.registry_key(),
                restored
                    .agent_runtime(restored_id)
                    .unwrap()
                    .brain
                    .registry_key()
            );
            assert_eq!(
                original.agent_brain_genome(id).unwrap().payload(),
                restored.agent_brain_genome(restored_id).unwrap().payload()
            );
            assert_eq!(
                original
                    .agent_brain_evaluator_state(id)
                    .unwrap()
                    .unwrap()
                    .payload(),
                restored
                    .agent_brain_evaluator_state(restored_id)
                    .unwrap()
                    .unwrap()
                    .payload()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_founder_options_refuse_conflicts_and_preserve_default_science() {
        for (brain, strategy) in [
            (Some(BrainPreset::Mlp), None),
            (Some(BrainPreset::Assembly), Some(SeedStrategy::None)),
            (None, Some(SeedStrategy::Wander)),
        ] {
            let options = InitOptions {
                mixed_brains: true,
                default_brain: brain,
                seed_strategy: strategy,
                ..InitOptions::default()
            };
            assert!(Simulation::new(options.into_spec()).is_err());
        }
        let config = checkpoint_world(None, SeedStrategy::None).spec.base_config;
        let mut implicit = Simulation::new(
            InitOptions {
                seed: Some(89),
                population: 4,
                config: Some(config.clone()),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .unwrap();
        let mut explicit = Simulation::new(
            InitOptions {
                seed: Some(89),
                population: 4,
                config: Some(config),
                default_brain: Some(BrainPreset::Mlp),
                seed_strategy: Some(SeedStrategy::None),
                mixed_brains: false,
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .unwrap();
        for steps in [0, 1, 7] {
            implicit.tick(steps).unwrap();
            explicit.tick(steps).unwrap();
            assert_eq!(
                implicit.core.world().world_digest_v1().unwrap(),
                explicit.core.world().world_digest_v1().unwrap()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_founder_choices_replace_only_explicitly_and_clear_old_recipes() {
        let handle = SimHandle {
            inner: Rc::new(RefCell::new(checkpoint_world(
                Some(BrainPreset::Mlp),
                SeedStrategy::None,
            ))),
        };
        handle.register_brain_js("mixed").unwrap();
        assert_eq!(handle.brain_preset_js(), "mixed");
        assert_eq!(
            handle.inner.borrow().spec.brain_families(),
            BrainPreset::ALL
        );
        assert_eq!(handle.launch_info().recipe_version, Some(2));
        let bytes = handle.inner.borrow_mut().checkpoint().unwrap();
        assert!(handle.register_brain_js("unknown").is_err());
        assert_eq!(handle.inner.borrow_mut().checkpoint().unwrap(), bytes);
        let continued = SimHandle {
            inner: Rc::new(RefCell::new(Simulation::from_checkpoint(&bytes).unwrap())),
        };
        assert!(!continued.inner.borrow().spec.mixed_brains);
        continued.register_brain_js("mixed").unwrap();
        assert!(continued.inner.borrow().spec.mixed_brains);
        assert_eq!(
            continued.inner.borrow().spec.continuation_brains,
            [] as [BrainPreset; 0]
        );
        assert!(continued.launch_info().shareable);
        continued.inner.borrow_mut().reset(Some(97)).unwrap();
        assert_eq!(continued.launch_info().recipe_version, Some(2));
        for preset in ["mlp", "dwraon", "assembly", "wander", "none"] {
            continued.register_brain_js("mixed").unwrap();
            continued.register_brain_js(preset).unwrap();
            assert!(!continued.inner.borrow().spec.mixed_brains);
            assert_eq!(
                continued.inner.borrow().spec.continuation_brains,
                [] as [BrainPreset; 0]
            );
            assert_eq!(continued.brain_preset_js(), preset);
            assert_eq!(continued.launch_info().recipe_version, Some(1));
        }
    }

    fn mixed_reproduction_config() -> ScriptBotsConfig {
        ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            initial_food: 0.0,
            food_respawn_interval: 0,
            food_intake_rate: 0.0,
            food_sharing_rate: 0.0,
            food_transfer_rate: 0.0,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            bot_speed: 0.0,
            spike_damage: 0.0,
            spike_energy_cost: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            population_minimum: 0,
            population_spawn_interval: 0,
            reproduction_energy_threshold: 0.5,
            reproduction_energy_cost: 0.0,
            reproduction_cooldown: 1,
            reproduction_attempt_interval: 1,
            reproduction_attempt_chance: 1.0,
            reproduction_child_energy: 1.0,
            reproduction_spawn_jitter: 0.0,
            reproduction_color_jitter: 0.0,
            reproduction_spawn_back_distance: 0.0,
            reproduction_partner_chance: 0.0,
            reproduction_meta_mutation_chance: 0.0,
            reproduction_meta_mutation_scale: 0.0,
            persistence_interval: 0,
            chart_flush_interval: 0,
            rng_seed: Some(0xB2CA_2026),
            ..ScriptBotsConfig::default()
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_founders_produce_real_inherited_offspring_and_continue() {
        let mut spec = SimSpec::new(
            mixed_reproduction_config(),
            3,
            Some(0xB2CA_2026),
            SnapshotFormat::Json,
            SeedStrategy::None,
            None,
        );
        spec.continuation_brains = BrainPreset::ALL.to_vec();
        let mut world = WorldState::new(spec.config()).unwrap();
        seed_mixed_agents(&mut world, 3).unwrap();
        let parents = world.agents().iter_handles().collect::<Vec<_>>();
        for (family, parent) in parents.into_iter().enumerate() {
            assert_eq!(
                world.agent_runtime(parent).unwrap().brain.kind(),
                Some(BrainPreset::ALL[family].kind())
            );
            let ids = world.agents().iter_handles().collect::<Vec<_>>();
            for id in ids {
                assert!(
                    world
                        .try_update_agent(id, |_, runtime| {
                            runtime.energy = 0.0;
                            runtime.reproduction_counter = 0.0;
                        })
                        .unwrap()
                );
            }
            assert!(
                world
                    .try_update_agent(parent, |_, runtime| {
                        runtime.energy = 5.0;
                        runtime.reproduction_counter = f32::MAX;
                        runtime.mutation_rates = scriptbots_core::MutationRates {
                            primary: 0.0,
                            secondary: 0.0,
                        };
                    })
                    .unwrap()
            );
            let parent_uid = world.agent_uid(parent).unwrap();
            let completion = world.step_outcome().unwrap();
            assert!(completion.fault.is_none());
            let born = completion
                .outcome
                .births
                .iter()
                .filter(|record| record.origin == scriptbots_core::BirthOrigin::Born)
                .collect::<Vec<_>>();
            assert_eq!(
                born.len(),
                1,
                "each actual family must produce a real child"
            );
            let birth = born[0];
            assert_eq!(birth.parent_a, Some(parent_uid));
            assert_eq!(birth.parent_b, None);
            assert_eq!(birth.generation, Generation(1));
            let child = world
                .agents()
                .iter_handles()
                .find(|id| world.agent_uid(*id) == Some(birth.agent_uid))
                .unwrap();
            let parent_genome = world.agent_brain_genome(parent).unwrap();
            let child_genome = world.agent_brain_genome(child).unwrap();
            assert_eq!(child_genome.family_id(), parent_genome.family_id());
            assert_eq!(child_genome.payload(), parent_genome.payload());
            assert_eq!(
                world.agent_runtime(child).unwrap().brain.registry_key(),
                world.agent_runtime(parent).unwrap().brain.registry_key()
            );
            assert_eq!(
                world.agent_runtime(child).unwrap().brain.kind(),
                Some(BrainPreset::ALL[family].kind())
            );
            assert!(world.agent_brain_evaluator_state(child).unwrap().is_some());
        }
        assert_eq!(world.agent_count(), 6);
        let mut original = owner_for_checkpoint_test(world, spec);
        let mut restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        assert_same_mixed_science(&original, &restored);
        original.tick(3).unwrap();
        restored.tick(3).unwrap();
        assert_same_mixed_science(&original, &restored);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_checkpoint_continues_every_family_and_reexports_exact_science() {
        for presets in [
            vec![BrainPreset::Assembly, BrainPreset::Mlp],
            vec![BrainPreset::Dwraon, BrainPreset::Assembly, BrainPreset::Mlp],
        ] {
            let mut original = mixed_checkpoint_world(&presets, 2, false);
            original.tick(5).unwrap();
            assert_eq!(original.core.world().agent_count(), presets.len() * 2);
            let bytes = original.checkpoint().unwrap();
            let decoded = scriptbots_runtime::VolatileHostCheckpointV1::decode(&bytes).unwrap();
            let required = decoded
                .host_checkpoint()
                .world_checkpoint()
                .required_brain_registry();
            let mut restored = Simulation::from_checkpoint(&bytes).unwrap();
            assert_eq!(restored.spec.continuation_brains, presets);
            assert_eq!(restored.spec.default_brain, None);
            assert!(restored.spec.launch.is_none());
            assert_same_mixed_science(&original, &restored);
            for steps in [1, 3, 2] {
                original.tick(steps).unwrap();
                restored.tick(steps).unwrap();
                assert_same_mixed_science(&original, &restored);
                let continued = restored.checkpoint().unwrap();
                let decoded =
                    scriptbots_runtime::VolatileHostCheckpointV1::decode(&continued).unwrap();
                assert_eq!(
                    decoded
                        .host_checkpoint()
                        .world_checkpoint()
                        .required_brain_registry(),
                    required
                );
                restored = Simulation::from_checkpoint(&continued).unwrap();
                assert_eq!(restored.spec.continuation_brains, presets);
                assert_same_mixed_science(&original, &restored);
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_checkpoint_retains_empty_and_extinct_families() {
        let presets = [BrainPreset::Assembly, BrainPreset::Mlp, BrainPreset::Dwraon];
        for (founders, dying) in [(0, false), (2, true)] {
            let mut original = mixed_checkpoint_world(&presets, founders, dying);
            if dying {
                original.tick(1).unwrap();
            }
            assert_eq!(original.core.world().agent_count(), 0);
            let mut restored =
                Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
            assert_eq!(restored.spec.continuation_brains, presets);
            assert_same_mixed_science(&original, &restored);
            original.tick(3).unwrap();
            restored.tick(3).unwrap();
            assert_same_mixed_science(&original, &restored);
            let bytes = restored.checkpoint().unwrap();
            let decoded = scriptbots_runtime::VolatileHostCheckpointV1::decode(&bytes).unwrap();
            assert_eq!(
                decoded
                    .host_checkpoint()
                    .world_checkpoint()
                    .required_brain_registry()
                    .entries
                    .len(),
                presets.len()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_checkpoint_requires_an_explicit_new_world_before_reset() {
        let mut original =
            mixed_checkpoint_world(&[BrainPreset::Dwraon, BrainPreset::Mlp], 2, false);
        original.tick(3).unwrap();
        let restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        let handle = SimHandle {
            inner: Rc::new(RefCell::new(restored)),
        };
        assert_eq!(handle.brain_preset_js(), "mixed");
        assert!(!handle.launch_info().shareable);
        assert!(handle.permalink_string().is_err());
        assert!(
            handle
                .fork_patch(&[("food_growth_rate".to_owned(), 0.1)])
                .is_err()
        );
        let before = handle.inner.borrow_mut().checkpoint().unwrap();
        for seed in [None, Some(41)] {
            let error = handle.inner.borrow_mut().reset(seed).unwrap_err();
            assert!(format!("{error:#}").contains("choose a new-world brain preset"));
            assert_eq!(handle.inner.borrow_mut().checkpoint().unwrap(), before);
        }
        assert!(handle.register_brain_js("unknown").is_err());
        assert_eq!(handle.inner.borrow_mut().checkpoint().unwrap(), before);
        handle.register_brain_js("assembly").unwrap();
        assert_eq!(handle.brain_preset_js(), "assembly");
        assert!(handle.launch_info().shareable);
        assert!(handle.permalink_string().is_ok());
        let simulation = handle.inner.borrow();
        assert_eq!(simulation.spec.continuation_brains, [] as [BrainPreset; 0]);
        assert_eq!(simulation.core.world_tick().0, 0);
        assert_eq!(simulation.core.world().agent_count(), 4);
        for id in simulation.core.world().agents().iter_handles() {
            assert_eq!(
                simulation
                    .core
                    .world()
                    .agent_runtime(id)
                    .unwrap()
                    .brain
                    .kind(),
                Some(BrainPreset::Assembly.kind())
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_mixed_checkpoint_refuses_unknown_aliases_and_registry_gaps() {
        for defect in ["unknown", "wrong_adapter", "duplicate_label", "retired_key"] {
            let spec = checkpoint_world(None, SeedStrategy::None).spec;
            let mut world = WorldState::new(spec.config()).unwrap();
            if defect == "retired_key" {
                let key = BrainPreset::Assembly
                    .register(world.brain_registry_mut().unwrap())
                    .unwrap();
                assert!(world.brain_registry_mut().unwrap().unregister(key));
            }
            seed_agents(
                &mut world,
                2,
                SeedStrategy::None,
                Some(BrainPreset::Mlp),
                &mut None,
            )
            .unwrap();
            let registry = world.brain_registry_mut().unwrap();
            match defect {
                "unknown" => {
                    registry
                        .register_family(
                            "not-compiled-for-browser",
                            Box::new(DwraonFamilyAdapter::default()),
                        )
                        .unwrap();
                }
                "wrong_adapter" => {
                    registry
                        .register_family(
                            BrainPreset::Dwraon.kind(),
                            Box::new(AssemblyFamilyAdapter::new().unwrap()),
                        )
                        .unwrap();
                }
                "duplicate_label" => {
                    registry
                        .register_family(
                            BrainPreset::Mlp.kind(),
                            Box::new(DwraonFamilyAdapter::default()),
                        )
                        .unwrap();
                }
                "retired_key" => {
                    BrainPreset::Dwraon.register(registry).unwrap();
                }
                _ => unreachable!(),
            }
            let mut source = owner_for_checkpoint_test(world, spec);
            source.tick(1).unwrap();
            let before = source.core.scientific_digest_v1().unwrap();
            let bytes = source.checkpoint().unwrap();
            assert!(Simulation::from_checkpoint(&bytes).is_err(), "{defect}");
            let science = source
                .core
                .capture_checkpoint_v1()
                .unwrap()
                .encode()
                .unwrap();
            assert!(
                Simulation::from_world_checkpoint(&science).is_err(),
                "scientific interchange must refuse {defect}"
            );
            assert_eq!(source.core.scientific_digest_v1().unwrap(), before);
            assert_eq!(source.checkpoint().unwrap(), bytes);
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_saves_fresh_families_without_advancing_science() {
        for preset in [BrainPreset::Mlp, BrainPreset::Dwraon, BrainPreset::Assembly] {
            for population in [0, 3] {
                let mut spec = checkpoint_world(Some(preset), SeedStrategy::None).spec;
                spec.initial_population = population;
                let mut original = Simulation::new(spec).unwrap();
                let before = original.core.scientific_digest_v1().unwrap();
                let revisions = original.core.latest_snapshot().revisions;
                let bytes = original.checkpoint().unwrap();
                assert_eq!(original.core.world_tick().0, 0);
                assert_eq!(original.core.scientific_digest_v1().unwrap(), before);
                assert_eq!(original.core.latest_snapshot().revisions, revisions);
                let decoded = scriptbots_runtime::VolatileHostCheckpointV1::decode(&bytes).unwrap();
                assert_eq!(
                    decoded
                        .host_checkpoint()
                        .journal_cut()
                        .last_journal_sequence,
                    0
                );
                assert_eq!(
                    decoded
                        .host_checkpoint()
                        .journal_cut()
                        .last_scientific_event_sequence,
                    0
                );
                let mut restored = Simulation::from_checkpoint(&bytes).unwrap();
                assert_eq!(restored.spec.default_brain, Some(preset));
                assert_eq!(restored.core.world().agent_count(), population);
                assert_eq!(restored.checkpoint().unwrap(), bytes);
                for steps in [1, 4] {
                    original.tick(steps).unwrap();
                    restored.tick(steps).unwrap();
                    assert_eq!(
                        original.core.scientific_digest_v1().unwrap(),
                        restored.core.scientific_digest_v1().unwrap(),
                        "{} with {population} founders must continue exactly",
                        preset.name()
                    );
                }
            }
        }
    }

    fn web_intervention_request(simulation: &Simulation) -> BrowserInterventionRequest {
        let source = simulation.core.latest_snapshot();
        BrowserInterventionRequest {
            request_id: "web-intervention-local-regression".to_owned(),
            session_id: source.session_id.get().to_string(),
            epoch: source.world.epoch.to_string(),
            expected_control_revision: source.revisions.control.get().to_string(),
            intervention: scriptbots_core::Intervention::Drought {
                region: scriptbots_core::Region::All,
                ticks: 5,
                growth_scale: 0.0,
            },
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_intervention_stages_paused_retries_and_observes_effect_after_step() {
        let mut simulation = checkpoint_world(None, SeedStrategy::None);
        let running_request = web_intervention_request(&simulation);
        assert!(simulation.intervene(&running_request).is_err());
        assert_eq!(simulation.core.world_tick().0, 0);
        simulation.set_speed(0.0).unwrap();
        let request = web_intervention_request(&simulation);
        let first = simulation.intervene(&request).unwrap();
        assert_eq!(first.application_state, "applied");
        assert_eq!(first.application_boundary.as_ref().unwrap().tick, "0");
        assert_eq!(first.journal_state, "pending");
        assert!(
            simulation
                .core
                .latest_snapshot()
                .applied_interventions
                .is_empty()
        );
        assert!(simulation.core.latest_snapshot().playback.paused);

        let retry = simulation.intervene(&request).unwrap();
        assert_eq!(retry.command_id, first.command_id);
        assert_eq!(retry.admission_sequence, first.admission_sequence);
        assert_eq!(retry.application_boundary, first.application_boundary);
        assert_eq!(retry.journal_state, "committed_volatile");
        assert_eq!(simulation.core.world_tick().0, 0);
        let mut changed = request.clone();
        changed.intervention = scriptbots_core::Intervention::Bloom {
            region: scriptbots_core::Region::All,
            amount: 0.1,
        };
        assert!(simulation.intervene(&changed).is_err());
        assert!(
            simulation
                .intervention_status("00000000000000000000000000000000", &request.session_id)
                .unwrap()
                .is_none()
        );

        simulation.tick(1).unwrap();
        let page = BrowserInterventionHistory::capture(
            &simulation.core.latest_snapshot(),
            &request.session_id,
            &request.epoch,
            "0",
            32,
        )
        .unwrap();
        assert_eq!(page.records.len(), 1);
        assert_eq!(page.records[0].kind, "drought");
        assert_eq!(page.records[0].tick, "1");
        assert!(simulation.core.latest_snapshot().playback.paused);
        simulation.set_speed(1.0).unwrap();
        let running_retry = simulation.intervene(&request).unwrap();
        assert_eq!(running_retry.command_id, first.command_id);
        assert_eq!(
            running_retry.application_boundary,
            first.application_boundary
        );
        assert_eq!(
            simulation
                .core
                .latest_snapshot()
                .applied_interventions
                .len(),
            1
        );
        assert!(!simulation.core.latest_snapshot().playback.paused);
        let mut fresh = web_intervention_request(&simulation);
        fresh.request_id = "fresh-running-action".to_owned();
        assert!(simulation.intervene(&fresh).is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn same_seed_browser_owners_have_distinct_authority_and_identical_science() {
        let mut first = checkpoint_world(None, SeedStrategy::None);
        let second = checkpoint_world(None, SeedStrategy::None);
        let original_session = first.core.latest_snapshot().session_id;
        let digest = first.core.world().world_digest_v1().unwrap();
        assert_ne!(original_session, second.core.latest_snapshot().session_id);
        assert_eq!(digest, second.core.world().world_digest_v1().unwrap());
        first.set_speed(0.0).unwrap();
        let request = web_intervention_request(&first);
        first.intervene(&request).unwrap();
        first.reset(Some(17)).unwrap();
        first.set_speed(0.0).unwrap();
        assert_ne!(original_session, first.core.latest_snapshot().session_id);
        assert_eq!(digest, first.core.world().world_digest_v1().unwrap());
        assert!(first.intervene(&request).is_err());
        assert!(
            first
                .core
                .latest_snapshot()
                .applied_interventions
                .is_empty()
        );
        assert_eq!(first.core.world().active_effects(), []);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_pause_rules_preserve_a_preceding_queued_configuration() {
        let mut simulation = checkpoint_world(None, SeedStrategy::None);
        let mut preceding = simulation.core.world().config().clone();
        preceding.food_max *= 2.0;
        preceding.control.auto_pause_age_above = Some(123);
        let expected_food_max = preceding.food_max;
        let expected_rules = preceding.control.clone();
        let queued = simulation
            .controls
            .submit(HostCommand::UpdateConfig(Box::new(preceding)), None)
            .unwrap();

        assert!(
            simulation
                .set_pause_rules(scriptbots_core::ControlSettings {
                    auto_pause_on_spike_hit: true,
                    auto_pause_age_above: None,
                    auto_pause_population_below: None,
                })
                .is_err()
        );
        let status = simulation
            .controls
            .command_status(queued.command_id())
            .unwrap()
            .unwrap();
        assert!(matches!(status.application(), ApplicationState::Applied(_)));
        let publication = simulation.core.latest_snapshot();
        assert_eq!(publication.world.tick, 0);
        assert_eq!(
            publication.config.food_max.to_bits(),
            expected_food_max.to_bits()
        );
        assert_eq!(publication.config.control, expected_rules);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn browser_pause_rules_js_rejects_incomplete_or_malformed_replacements() {
        let mut simulation = checkpoint_world(None, SeedStrategy::None);
        simulation
            .set_pause_rules(scriptbots_core::ControlSettings {
                auto_pause_on_spike_hit: false,
                auto_pause_age_above: Some(7),
                auto_pause_population_below: Some(2),
            })
            .unwrap();
        let before = simulation.core.latest_snapshot();
        let handle = SimHandle {
            inner: Rc::new(RefCell::new(simulation)),
        };
        for json in [
            r#"{"auto_pause_on_spike_hit":false}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":null}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":null,"auto_pause_population_below":null,"unknown":true}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":-1,"auto_pause_population_below":null}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":1.5,"auto_pause_population_below":null}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":null,"auto_pause_population_below":4294967296}"#,
            r#"{"auto_pause_on_spike_hit":false,"auto_pause_age_above":null,"auto_pause_population_below":"3"}"#,
            r#"{"auto_pause_on_spike_hit":"false","auto_pause_age_above":null,"auto_pause_population_below":null}"#,
        ] {
            assert!(
                handle
                    .set_pause_rules_js(js_sys::JSON::parse(json).unwrap())
                    .is_err()
            );
            let publication = handle.inner.borrow().core.latest_snapshot();
            assert_eq!(publication.revision, before.revision);
            assert_eq!(publication.config.control, before.config.control);
        }
        let rules = js_sys::JSON::parse(
            r#"{"auto_pause_on_spike_hit":true,"auto_pause_age_above":7,"auto_pause_population_below":null}"#,
        )
        .unwrap();
        for invalid in [
            JsValue::UNDEFINED,
            JsValue::from_f64(f64::NAN),
            JsValue::from_f64(f64::INFINITY),
        ] {
            js_sys::Reflect::set(&rules, &JsValue::from_str("auto_pause_age_above"), &invalid)
                .unwrap();
            assert!(handle.set_pause_rules_js(rules.clone()).is_err());
            let publication = handle.inner.borrow().core.latest_snapshot();
            assert_eq!(publication.revision, before.revision);
            assert_eq!(publication.config.control, before.config.control);
        }
        js_sys::Reflect::set(
            &rules,
            &JsValue::from_str("auto_pause_age_above"),
            &JsValue::from_f64(f64::from(u32::MAX)),
        )
        .unwrap();
        handle.set_pause_rules_js(rules).unwrap();
        let publication = handle.inner.borrow().core.latest_snapshot();
        assert!(publication.config.control.auto_pause_on_spike_hit);
        assert_eq!(
            publication.config.control.auto_pause_age_above,
            Some(u32::MAX)
        );
        assert_eq!(publication.config.control.auto_pause_population_below, None);
        assert_eq!(publication.world.tick, 0);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_auto_pause_stops_catch_up_and_restores_the_observed_rule() {
        let mut original = checkpoint_world(None, SeedStrategy::None);
        original
            .set_pause_rules(scriptbots_core::ControlSettings {
                auto_pause_on_spike_hit: false,
                auto_pause_age_above: None,
                auto_pause_population_below: Some(100),
            })
            .unwrap();
        assert_eq!(original.core.world_tick().0, 0);
        original.set_speed(32.0).unwrap();
        assert_eq!(original.drive(1000.0).unwrap().scientific_steps, 1);
        let count = original.snapshot().agents.len();
        let reason = format!("Tick 1: population {count} at or below 100");
        let publication = original.core.latest_snapshot();
        let status = serde_json::to_value(BrowserOwnerStatus::new(
            &publication,
            original.core.drive_interest(),
            original.core.auto_pause_reason(),
        ))
        .unwrap();
        assert_eq!(status["identity"]["tick"], "1");
        assert_eq!(status["paused"], true);
        assert_eq!(status["autoPauseReason"], reason);
        assert_eq!(status["pauseRules"]["auto_pause_population_below"], 100);
        assert_eq!(
            original.core.auto_pause_reason().as_deref(),
            Some(reason.as_str())
        );
        let mut restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        assert_eq!(
            restored.core.auto_pause_reason().as_deref(),
            Some(reason.as_str())
        );
        // Opening a continuation in the worker requests a paused owner.
        restored.set_speed(0.0).unwrap();
        assert_eq!(
            restored.core.auto_pause_reason().as_deref(),
            Some(reason.as_str())
        );
        restored.drive(1000.0).unwrap();
        assert_eq!(restored.core.world_tick().0, 1);
        restored.set_speed(32.0).unwrap();
        assert!(restored.core.auto_pause_reason().is_none());
        assert!(restored.drive(2000.0).unwrap().scientific_steps > 1);
        assert!(!restored.core.latest_snapshot().playback.paused);
        restored.set_speed(0.0).unwrap();
        let paused_tick = restored.core.world_tick().0;
        restored.tick(1).unwrap();
        assert_eq!(restored.core.world_tick().0, paused_tick + 1);
        assert!(restored.core.auto_pause_reason().is_none());
        assert!(restored.core.latest_snapshot().playback.paused);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_continues_exact_science_and_fresh_command_namespaces() {
        for brain in [
            None,
            Some(BrainPreset::Mlp),
            Some(BrainPreset::Dwraon),
            Some(BrainPreset::Assembly),
        ] {
            let mut original = checkpoint_world(brain, SeedStrategy::None);
            original.tick(3).unwrap();
            original.set_speed(0.5).unwrap();
            original.drive(8.0).unwrap();
            let bytes = original.checkpoint().unwrap();
            let mut restored = Simulation::from_checkpoint(&bytes).unwrap();
            assert_eq!(restored.spec.default_brain, brain);
            assert_eq!(original.snapshot(), restored.snapshot());
            assert_eq!(
                original.core.scientific_digest_v1().unwrap(),
                restored.core.scientific_digest_v1().unwrap()
            );
            // Rebase wall time while retaining the owner's fractional credit.
            for elapsed in [5.0, 20.0, 34.0, 50.0] {
                original.drive(8.0 + elapsed).unwrap();
                restored.drive(elapsed).unwrap();
                assert_eq!(
                    original.core.scientific_digest_v1().unwrap(),
                    restored.core.scientific_digest_v1().unwrap()
                );
            }
            for _ in 0..3 {
                let prior = restored
                    .core
                    .latest_snapshot()
                    .last_applied_command
                    .unwrap();
                restored = Simulation::from_checkpoint(&restored.checkpoint().unwrap()).unwrap();
                let tick = restored.snapshot().tick;
                restored.tick(1).unwrap();
                original.tick(1).unwrap();
                assert_eq!(restored.snapshot().tick, tick + 1);
                assert_ne!(
                    restored.core.latest_snapshot().last_applied_command,
                    Some(prior),
                    "a resumed frontend must not replay an already applied command"
                );
                assert_eq!(
                    original.core.scientific_digest_v1().unwrap(),
                    restored.core.scientific_digest_v1().unwrap()
                );
            }
            restored.set_speed(0.0).unwrap();
            let mut paused = Simulation::from_checkpoint(&restored.checkpoint().unwrap()).unwrap();
            assert!(paused.core.latest_snapshot().playback.paused);
            let tick = paused.snapshot().tick;
            paused.drive(10_000.0).unwrap();
            assert_eq!(paused.snapshot().tick, tick);
            paused.set_speed(2.0).unwrap();
            paused.drive(10_050.0).unwrap();
            assert!(paused.snapshot().tick > tick);
            restored.reset(Some(17)).unwrap();
            assert_eq!(restored.spec.default_brain, brain);
            assert_eq!(restored.snapshot().tick, 0);
            assert_eq!(restored.snapshot().agents.len(), 3);
            restored.tick(1).unwrap();
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_commands_do_not_reuse_other_retained_client_namespaces() {
        for rejected in [false, true] {
            let mut original = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
            original.set_speed(0.0).unwrap();
            let prior_id = scriptbots_runtime::CommandId::from_client_sequence(2, 1);
            let prior = original
                .controls
                .submit_envelope(scriptbots_runtime::CommandEnvelope::new(
                    prior_id,
                    if rejected {
                        HostCommand::SetSpeed(-1.0)
                    } else {
                        HostCommand::Step
                    },
                ))
                .unwrap();
            if rejected {
                assert!(matches!(prior.application(), ApplicationState::Rejected(_)));
            }
            original.core.drive(ManualInstant::from_nanos(0)).unwrap();
            original.core.drive(ManualInstant::from_nanos(0)).unwrap();
            let prior = original.controls.command_status(prior_id).unwrap().unwrap();
            assert_eq!(
                matches!(prior.application(), ApplicationState::Rejected(_)),
                rejected
            );
            assert_eq!(
                prior.journal(),
                &scriptbots_runtime::JournalState::CommittedVolatile
            );

            // A later command from the original frontend makes last_applied's
            // namespace smaller than a still-retained command authority.
            original.set_speed(0.0).unwrap();
            assert_eq!(
                original
                    .core
                    .latest_snapshot()
                    .last_applied_command
                    .unwrap()
                    .client_namespace(),
                1
            );
            let mut restored =
                Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
            let tick = restored.snapshot().tick;
            restored.tick(1).unwrap();
            original.tick(1).unwrap();
            assert_eq!(restored.snapshot().tick, tick + 1);
            assert_eq!(
                restored.core.scientific_digest_v1().unwrap(),
                original.core.scientific_digest_v1().unwrap()
            );
            assert_eq!(
                restored.controls.command_status(prior_id).unwrap(),
                Some(prior),
                "continuation must preserve both applied and rejected prior receipts"
            );
            assert_eq!(
                restored
                    .core
                    .latest_snapshot()
                    .last_applied_command
                    .unwrap()
                    .client_namespace(),
                3
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_can_continue_after_a_host_owned_persistence_flush() {
        let mut original = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
        original.tick(2).unwrap();
        original.set_speed(0.0).unwrap();
        let flush = original.core.request_persistence_flush().unwrap();
        original.core.drive(ManualInstant::from_nanos(0)).unwrap();
        original.core.drive(ManualInstant::from_nanos(0)).unwrap();
        assert_eq!(flush.command_id().client_namespace(), u64::MAX);
        let applied = original
            .controls
            .command_status(flush.command_id())
            .unwrap()
            .unwrap();
        assert!(matches!(
            applied.application(),
            ApplicationState::Applied(_)
        ));
        assert_eq!(
            original.core.latest_snapshot().last_applied_command,
            Some(flush.command_id())
        );
        let mut restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        restored.tick(1).unwrap();
        original.tick(1).unwrap();
        assert_eq!(restored.snapshot().tick, 3);
        assert_eq!(
            restored.core.scientific_digest_v1().unwrap(),
            original.core.scientific_digest_v1().unwrap()
        );
        assert_eq!(
            restored
                .controls
                .command_status(flush.command_id())
                .unwrap(),
            Some(applied)
        );
        assert_eq!(
            restored
                .core
                .latest_snapshot()
                .last_applied_command
                .unwrap()
                .client_namespace(),
            2
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_final_completed_scientific_fault_refuses_a_successful_tick_result() {
        for paused in [false, true] {
            let mut spec = checkpoint_world(None, SeedStrategy::None).spec;
            spec.initial_population = 0;
            spec.preserve_population_config = true;
            spec.base_config.population_minimum = 0;
            spec.base_config.population_spawn_interval = 2;
            spec.base_config.population_spawn_count = 1;
            spec.base_config.closed = false;
            let mut world = WorldState::new(spec.config()).unwrap();
            world
                .brain_registry_mut()
                .unwrap()
                .register("test.browser-final-fault", |_rng| {
                    Err(scriptbots_core::BrainSpawnError::new(
                        "test.browser-final-fault",
                        std::io::Error::other("deliberate final browser tick failure"),
                    ))
                });
            let mut simulation = owner_for_checkpoint_test(world, spec);
            if paused {
                simulation.set_speed(0.0).unwrap();
            }

            let error = simulation
                .tick(2)
                .expect_err("an Applied final Step cannot hide a completed scientific fault");
            let publication = simulation.core.latest_snapshot();
            let fault = publication.health.fault().unwrap().clone();
            assert_eq!(publication.world.tick, 2);
            assert!(publication.playback.paused);
            assert!(matches!(
                &fault,
                scriptbots_runtime::HostFault::Scientific { tick, code, message }
                    if tick.0 == 2
                        && code == "brain_spawn"
                        && message.contains("deliberate final browser tick failure")
            ));
            assert_eq!(error.downcast_ref::<BrowserHostFailure>().unwrap().0, fault);
            let last_applied = publication.last_applied_command.unwrap();
            let status = simulation
                .controls
                .command_status(last_applied)
                .unwrap()
                .unwrap();
            assert!(matches!(status.application(), ApplicationState::Applied(_)));

            // An observed failure is stable on retry. No extra Step or automatic
            // Resume is submitted, and read-only snapshot access remains possible.
            let repeated = simulation.tick(1).unwrap_err();
            assert_eq!(
                repeated.downcast_ref::<BrowserHostFailure>().unwrap().0,
                fault
            );
            assert_eq!(simulation.snapshot().tick, 2);
            assert_eq!(
                simulation.core.latest_snapshot().last_applied_command,
                Some(last_applied)
            );
            assert_eq!(simulation.tick(0).unwrap().tick, 2);
        }

        // Ordinary paused stepping must continue to produce a successful result.
        let mut healthy = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
        healthy.set_speed(0.0).unwrap();
        assert_eq!(healthy.tick(2).unwrap().tick, 2);
        assert!(healthy.core.health().fault().is_none());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner must retain its clock, completed tick, journal evidence, and fault through each lifecycle boundary"
    )]
    fn browser_automatic_fault_drains_before_terminal_refusal() {
        use scriptbots_runtime::{EventCommitment, EventPoll};

        for archive_capacity in [1, 64] {
            let mut spec = checkpoint_world(None, SeedStrategy::None).spec;
            spec.initial_population = 1;
            spec.preserve_population_config = true;
            spec.base_config.population_minimum = 0;
            spec.base_config.population_spawn_interval = 2;
            spec.base_config.population_spawn_count = 1;
            spec.base_config.closed = false;
            let mut world = WorldState::new(spec.config()).unwrap();
            world.try_spawn_agent(AgentData::default()).unwrap();
            world
                .brain_registry_mut()
                .unwrap()
                .register("test.browser-clock-fault", |_rng| {
                    Err(scriptbots_core::BrainSpawnError::new(
                        "test.browser-clock-fault",
                        std::io::Error::other("deliberate automatic browser tick failure"),
                    ))
                });
            // The actual volatile adapter can retain fewer outstanding batches
            // than the owner's hot event ring, including after a paired restore.
            let mut core = HostCore::with_journal(
                fresh_browser_session().unwrap(),
                world,
                HostCoreOptions::default(),
                Box::new(scriptbots_runtime::VolatileJournal::with_capacity(
                    archive_capacity,
                )),
            )
            .unwrap();
            core.drive(ManualInstant::from_nanos(0)).unwrap();
            let controls = NullFrontend::new(core.local_port(), 1);
            let mut simulation = Simulation {
                core,
                controls,
                spec,
                now_nanos: 0,
                environment_cache: RemoteEnvironmentCache::default(),
                environment_js: None,
            };
            let completed = simulation.drive(100.0).unwrap();
            assert_eq!(completed.scientific_steps, 2);
            assert_eq!(simulation.snapshot().tick, 2);
            let fault = simulation.core.health().fault().unwrap().clone();
            assert!(matches!(
                &fault,
                HostFault::Scientific { tick, code, message }
                    if tick.0 == 2 && code == "brain_spawn"
                        && message.contains("deliberate automatic browser tick failure")
            ));
            assert_eq!(
                simulation.core.drive_interest(),
                HostDriveInterest::Draining
            );
            assert_eq!(
                simulation.core.journal_full_retry_needed(),
                archive_capacity == 1
            );
            let publication = simulation.core.latest_snapshot();
            let observed = serde_json::to_value(BrowserOwnerStatus::new(
                &publication,
                simulation.core.drive_interest(),
                simulation.core.auto_pause_reason(),
            ))
            .unwrap();
            assert_eq!(observed["health"], "faulted");
            assert_eq!(observed["driveInterest"], "draining");
            assert_eq!(observed["fault"]["tick"], "2");
            let snapshot = serde_json::to_value(simulation.snapshot()).unwrap();
            let frozen_clock = simulation.now_nanos;
            let mut drained = false;
            for elapsed in [200.0, 300.0, 400.0] {
                match simulation.drive(elapsed) {
                    Ok(receipt) => {
                        assert_eq!(receipt.scientific_steps, 0);
                        assert_eq!(
                            simulation.core.drive_interest(),
                            HostDriveInterest::Draining
                        );
                    }
                    Err(error) => {
                        assert_eq!(error.downcast_ref::<BrowserHostFailure>().unwrap().0, fault);
                        drained = true;
                        break;
                    }
                }
                assert_eq!(simulation.now_nanos, frozen_clock);
            }
            assert!(
                drained,
                "the actual volatile journal must reach its terminal commitment"
            );
            assert_eq!(simulation.core.drive_interest(), HostDriveInterest::Faulted);
            assert_eq!(simulation.now_nanos, frozen_clock);
            assert!(simulation.core.pending_journal_batch().is_none());
            let EventPoll::Contiguous(events) = simulation.controls.read_events(8).unwrap() else {
                panic!("the completed tick evidence remains readable after terminal failure");
            };
            assert_eq!(events.events.len(), 2);
            assert!(
                events
                    .events
                    .iter()
                    .all(|event| event.commitment == EventCommitment::CommittedVolatile)
            );
            assert_eq!(
                events.events[1].event.boundary.fault().unwrap().code(),
                "brain_spawn"
            );
            let terminal = simulation.core.latest_snapshot();
            for elapsed in [500.0, f64::NAN, -1.0] {
                let error = simulation.drive(elapsed).unwrap_err();
                assert_eq!(error.downcast_ref::<BrowserHostFailure>().unwrap().0, fault);
                assert_eq!(simulation.now_nanos, frozen_clock);
                assert_eq!(
                    simulation.core.latest_snapshot().revision,
                    terminal.revision
                );
            }
            assert_eq!(
                serde_json::to_value(simulation.tick(0).unwrap()).unwrap(),
                snapshot
            );
            simulation.reset(Some(17)).unwrap();
            assert!(simulation.core.health().fault().is_none());
            assert_eq!(simulation.snapshot().tick, 0);
            assert_eq!(simulation.drive(20.0).unwrap().scientific_steps, 1);
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_owner_status_is_exact_and_read_only() {
        let mut simulation = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
        simulation.tick(2).unwrap();
        simulation.set_speed(0.0).unwrap();
        let before = simulation.checkpoint().unwrap();
        let publication = simulation.core.latest_snapshot();
        let status = serde_json::to_value(BrowserOwnerStatus::new(
            &publication,
            simulation.core.drive_interest(),
            simulation.core.auto_pause_reason(),
        ))
        .unwrap();
        assert_eq!(status["schema"], "scriptbots.browser-owner-status.v1");
        assert_eq!(
            status["identity"],
            serde_json::to_value(BrowserFrame::new(&publication).identity).unwrap()
        );
        assert_eq!(status["lifecycle"], "running");
        assert!(status["fault"].is_null());
        assert_eq!(simulation.checkpoint().unwrap(), before);

        // A wire fixture tests full-width fault identities; it does not claim
        // an owner that actually executed this many ticks or journal batches.
        let mut wide = (*publication).clone();
        wide.health = HostHealth::Faulted(HostFault::Journal {
            batch_id: scriptbots_runtime::JournalBatchId::new(
                HostSessionId::new(u64::MAX),
                u64::MAX,
            ),
            failure: scriptbots_runtime::JournalFailure {
                code: "journal_test".to_owned(),
                message: "journal diagnostic".to_owned(),
            },
        });
        let journal =
            serde_json::to_value(BrowserOwnerStatus::new(&wide, HostDriveInterest::Faulted, None))
                .unwrap();
        assert_eq!(journal["fault"]["session_id"], u64::MAX.to_string());
        assert_eq!(journal["fault"]["batch_sequence"], u64::MAX.to_string());
        assert_eq!(journal["fault"]["code"], "journal_test");
        wide.health = HostHealth::Faulted(HostFault::Scientific {
            tick: scriptbots_core::Tick(u64::MAX),
            code: "science_test".to_owned(),
            message: "scientific diagnostic".to_owned(),
        });
        let scientific =
            serde_json::to_value(BrowserOwnerStatus::new(&wide, HostDriveInterest::Faulted, None))
                .unwrap();
        assert_eq!(scientific["fault"]["tick"], u64::MAX.to_string());
        assert_eq!(scientific["fault"]["message"], "scientific diagnostic");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_corruption_and_bounds_preserve_the_existing_world() {
        let mut original = checkpoint_world(Some(BrainPreset::Mlp), SeedStrategy::None);
        original.tick(2).unwrap();
        let bytes = original.checkpoint().unwrap();
        let digest = original.core.scientific_digest_v1().unwrap();
        for index in [0, bytes.len() / 2, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[index] ^= 1;
            assert!(Simulation::from_checkpoint(&damaged).is_err());
        }
        assert!(Simulation::from_checkpoint(&[]).is_err());
        assert!(Simulation::from_checkpoint(&bytes[..bytes.len() - 1]).is_err());
        let oversized = vec![0; MAX_BROWSER_CHECKPOINT_BYTES + 1];
        assert!(
            Simulation::from_checkpoint(&oversized)
                .err()
                .unwrap()
                .to_string()
                .contains("exceeds")
        );
        assert_eq!(original.core.scientific_digest_v1().unwrap(), digest);
        original.tick(1).unwrap();
        assert_eq!(original.snapshot().tick, 3);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_refuses_explicit_legacy_wander_without_changing_science() {
        let mut original = checkpoint_world(None, SeedStrategy::Wander);
        original.tick(2).unwrap();
        let digest = original.core.scientific_digest_v1().unwrap();
        assert!(original.checkpoint().is_err());
        assert_eq!(original.core.scientific_digest_v1().unwrap(), digest);
        original.tick(1).unwrap();
        assert_eq!(original.snapshot().tick, 3);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_preserves_an_empty_zero_tick_boundary() {
        for preset in [BrainPreset::Mlp, BrainPreset::Dwraon, BrainPreset::Assembly] {
            let mut spec = checkpoint_world(Some(preset), SeedStrategy::None).spec;
            spec.initial_population = 0;
            let mut original = Simulation::new(spec).unwrap();
            original.set_speed(0.0).unwrap();
            let digest = original.core.scientific_digest_v1().unwrap();
            let bytes = original.checkpoint().unwrap();
            assert_eq!(original.core.scientific_digest_v1().unwrap(), digest);
            let mut restored = Simulation::from_checkpoint(&bytes).unwrap();
            assert_eq!(restored.spec.default_brain, Some(preset));
            assert_eq!(restored.snapshot().tick, 0);
            assert_eq!(restored.snapshot().agents.len(), 0);
            restored.tick(1).unwrap();
            original.tick(1).unwrap();
            assert_eq!(restored.snapshot().tick, 1);
            assert_eq!(
                original.core.scientific_digest_v1().unwrap(),
                restored.core.scientific_digest_v1().unwrap()
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_checkpoint_replayed_pause_receipt_cannot_claim_a_fresh_pause() {
        use scriptbots_runtime::{HostAccessError, NullFrontendSubmissionError};

        let mut original = checkpoint_world(None, SeedStrategy::None);
        let initial = original.core.latest_snapshot().revisions.control;
        let pause = original.set_speed(0.0).unwrap();
        original.tick(2).unwrap();
        original.set_speed(2.0).unwrap();
        let mut restored = Simulation::from_checkpoint(&original.checkpoint().unwrap()).unwrap();
        let before = restored.core.latest_snapshot().revisions.control;
        let digest = restored.core.scientific_digest_v1().unwrap();

        // Reusing the old id with today's revision changes the envelope.
        // The owner must reject that collision before it can drive the world.
        let fresh = std::mem::replace(
            &mut restored.controls,
            NullFrontend::new(restored.core.local_port(), 1),
        );
        let error = restored.set_speed(0.0).unwrap_err();
        let Some(NullFrontendSubmissionError::HostAccess {
            envelope,
            source: HostAccessError::CommandIdCollision { command_id },
        }) = error.downcast_ref::<NullFrontendSubmissionError>()
        else {
            panic!("expected a command id collision, got {error:#}");
        };
        assert_eq!(*command_id, pause.command_id());
        assert_eq!(envelope.expected_control_revision, Some(before));
        assert_eq!(restored.core.latest_snapshot().revisions.control, before);
        assert!(!restored.core.latest_snapshot().playback.paused);
        assert_eq!(
            restored.core.latest_snapshot().playback.speed_multiplier,
            2.0
        );

        // Retry the exact original envelope. It returns the old application
        // even when a different command has advanced the snapshot by one.
        restored.controls = fresh;
        let expected = before.checked_next().unwrap();
        restored.set_speed(3.0).unwrap();
        assert_eq!(restored.core.latest_snapshot().revisions.control, expected);
        let retry = envelope
            .as_ref()
            .clone()
            .expecting_control_revision(initial);
        let replay = restored.controls.submit_envelope(retry).unwrap();
        assert_eq!(replay.application(), pause.application());
        let error = restored
            .require_fresh_control(&replay, expected)
            .unwrap_err();
        assert!(error.to_string().contains("fresh control revision"));
        assert!(!restored.core.latest_snapshot().playback.paused);
        assert_eq!(restored.core.latest_snapshot().revisions.control, expected);
        restored.set_speed(0.0).unwrap();
        assert!(restored.core.latest_snapshot().playback.paused);
        assert_eq!(restored.core.scientific_digest_v1().unwrap(), digest);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn genome_page_offsets_convert_exactly_and_reject_invalid_inputs() {
        let maximum = u32::try_from(scriptbots_runtime::inspector::MAX_GENOME_SOURCE_LOCI)
            .expect("genome page bound fits u32");
        for value in 0..=maximum {
            assert_eq!(
                bounded_genome_page_offset(f64::from(value)),
                Some(usize::try_from(value).expect("genome page bound fits usize")),
                "offset {value}"
            );
        }
        assert_eq!(bounded_genome_page_offset(-0.0), Some(0));
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            -f64::EPSILON,
            0.5,
            65_535.5,
            f64::from(maximum) + 1.0,
        ] {
            assert_eq!(
                bounded_genome_page_offset(invalid),
                None,
                "offset {invalid}"
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn numeric_seed_rejects_the_rounded_u64_upper_endpoint() {
        let upper = 2.0_f64.powi(i32::try_from(u64::BITS).expect("u64 width fits i32"));
        let last_representable = upper.next_down();
        let rounded_gap = (1_u64 << (u64::BITS - f64::MANTISSA_DIGITS)) - 1;
        assert_eq!(
            normalize_seed(Some(last_representable)).expect("last f64 below 2^64"),
            Some(u64::MAX - rounded_gap)
        );
        for invalid in [
            upper,
            upper.next_up(),
            -0.1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(normalize_seed(Some(invalid)).is_err(), "accepted {invalid}");
        }
        assert_eq!(normalize_seed(None).expect("omitted seed"), None);
        assert_eq!(normalize_seed(Some(0.0)).expect("zero seed"), Some(0));
        assert_eq!(normalize_seed(Some(1.9)).expect("fractional seed"), Some(1));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn postcard_snapshot_wire_golden_round_trips() {
        let snapshot = SimulationSnapshot {
            tick: 300,
            epoch: 2,
            world: SnapshotWorld {
                width: 640,
                height: 480,
                closed: true,
            },
            summary: SnapshotSummary {
                agent_count: 1,
                births: 2,
                deaths: 3,
                total_energy: 4.5,
                average_energy: 4.5,
                average_health: 0.75,
            },
            agents: vec![AgentSnapshot {
                id: 7,
                uid: AgentUid(11),
                position: [1.25, -2.5],
                velocity: [0.5, -0.25],
                heading: 3.0,
                health: 1.5,
                energy: 4.5,
                color: [0.1, 0.2, 0.3],
                spike_length: 0.75,
                boost: true,
                age: 12,
                generation: Generation(13),
                herbivore_tendency: 0.625,
                brain_key: Some(17),
            }],
        };

        let encoded = to_allocvec(&snapshot).expect("encode postcard snapshot");
        assert_eq!(
            encoded,
            [
                172, 2, 2, 128, 5, 224, 3, 1, 1, 2, 3, 0, 0, 144, 64, 0, 0, 144, 64, 0, 0, 64, 63,
                1, 7, 11, 0, 0, 160, 63, 0, 0, 32, 192, 0, 0, 0, 63, 0, 0, 128, 190, 0, 0, 64, 64,
                0, 0, 192, 63, 0, 0, 144, 64, 205, 204, 204, 61, 205, 204, 76, 62, 154, 153, 153,
                62, 0, 0, 64, 63, 1, 12, 13, 0, 0, 32, 63, 1, 17,
            ],
            "Postcard is positional: changing these bytes requires a versioned snapshot schema"
        );
        let decoded: SimulationSnapshot = from_bytes(&encoded).expect("decode postcard snapshot");
        assert_eq!(decoded.tick, snapshot.tick);
        assert_eq!(decoded.epoch, snapshot.epoch);
        assert_eq!(decoded.world.width, snapshot.world.width);
        assert_eq!(decoded.world.height, snapshot.world.height);
        assert_eq!(decoded.world.closed, snapshot.world.closed);
        assert_eq!(decoded.summary.agent_count, snapshot.summary.agent_count);
        assert_eq!(decoded.summary.births, snapshot.summary.births);
        assert_eq!(decoded.summary.deaths, snapshot.summary.deaths);
        assert_eq!(decoded.summary.total_energy, snapshot.summary.total_energy);
        assert_eq!(
            decoded.summary.average_energy,
            snapshot.summary.average_energy
        );
        assert_eq!(
            decoded.summary.average_health,
            snapshot.summary.average_health
        );
        assert_eq!(decoded.agents.len(), 1);
        assert_eq!(decoded.agents[0].id, snapshot.agents[0].id);
        assert_eq!(decoded.agents[0].uid, snapshot.agents[0].uid);
        assert_eq!(decoded.agents[0].position, snapshot.agents[0].position);
        assert_eq!(decoded.agents[0].velocity, snapshot.agents[0].velocity);
        assert_eq!(decoded.agents[0].heading, snapshot.agents[0].heading);
        assert_eq!(decoded.agents[0].health, snapshot.agents[0].health);
        assert_eq!(decoded.agents[0].energy, snapshot.agents[0].energy);
        assert_eq!(decoded.agents[0].color, snapshot.agents[0].color);
        assert_eq!(
            decoded.agents[0].spike_length,
            snapshot.agents[0].spike_length
        );
        assert_eq!(decoded.agents[0].boost, snapshot.agents[0].boost);
        assert_eq!(decoded.agents[0].age, snapshot.agents[0].age);
        assert_eq!(decoded.agents[0].generation, snapshot.agents[0].generation);
        assert_eq!(
            decoded.agents[0].herbivore_tendency,
            snapshot.agents[0].herbivore_tendency
        );
        assert_eq!(decoded.agents[0].brain_key, snapshot.agents[0].brain_key);
        assert_eq!(
            to_allocvec(&decoded).expect("re-encode postcard snapshot"),
            encoded
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_demo_consumes_the_camel_case_snapshot_contract() {
        let source = include_str!("../web/main.js");
        for access in [
            "snapshot.summary.agentCount",
            "snapshot.summary.averageEnergy",
            "snapshot.summary.averageHealth",
        ] {
            assert!(
                source.contains(access),
                "browser demo must read the serialized camelCase access `{access}`"
            );
        }
        for stale_access in [
            "snapshot.summary.agent_count",
            "snapshot.summary.average_energy",
            "snapshot.summary.average_health",
        ] {
            assert!(
                !source.contains(stale_access),
                "browser demo still reads nonexistent snake_case access `{stale_access}`"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn single_dom_report(stdout: &str, schema: &str) -> Result<serde_json::Value> {
        let mut reports = stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|value| value["schema"] == schema);
        let report = reports
            .next()
            .with_context(|| format!("browser emitted no {schema} report"))?;
        ensure!(
            reports.next().is_none(),
            "browser emitted multiple {schema} reports"
        );
        ensure!(report["status"] == "pass", "browser report did not pass");
        ensure!(
            report["cases_failed"].as_u64() == Some(0),
            "browser failed-case count is missing, invalid, or nonzero"
        );
        Ok(report)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validate_stats_dom_report(stdout: &str) -> Result<()> {
        let report = single_dom_report(stdout, "scriptbots.browser-stats-dom.v1")?;
        let required_cases = [
            "camelCasePositive",
            "snakeCaseNegative",
            "schedulingNegative",
            "realPackage",
        ];
        ensure!(
            report["cases_passed"].as_u64()
                == Some(u64::try_from(required_cases.len()).expect("case count fits u64")),
            "browser case count disagrees with the required observations"
        );
        for name in required_cases {
            ensure!(
                report["observations"][name]["passed"] == true,
                "browser case {name} has no successful observation"
            );
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn stats_dom_report_validation_rejects_incomplete_and_forged_observations() {
        // These are parser inputs only; live browser evidence comes from the DOM test.
        let report = serde_json::json!({
            "schema": "scriptbots.browser-stats-dom.v1",
            "status": "pass",
            "cases_passed": 4,
            "cases_failed": 0,
            "observations": {
                "camelCasePositive": { "passed": true },
                "snakeCaseNegative": { "passed": true },
                "schedulingNegative": { "passed": true },
                "realPackage": { "passed": true }
            }
        });
        validate_stats_dom_report(&format!("browser diagnostic\n{report}\n"))
            .expect("complete four-case report");
        for count in [0, 3, 5, 30] {
            let mut invalid = report.clone();
            invalid["cases_passed"] = count.into();
            assert!(validate_stats_dom_report(&invalid.to_string()).is_err());
        }
        for name in [
            "camelCasePositive",
            "snakeCaseNegative",
            "schedulingNegative",
            "realPackage",
        ] {
            let mut failed = report.clone();
            failed["observations"][name]["passed"] = false.into();
            assert!(
                validate_stats_dom_report(&failed.to_string()).is_err(),
                "accepted failed {name}"
            );
            let mut missing = report.clone();
            missing["observations"]
                .as_object_mut()
                .expect("case map")
                .remove(name);
            assert!(
                validate_stats_dom_report(&missing.to_string()).is_err(),
                "accepted missing {name}"
            );
        }
        let mut failed = report.clone();
        failed["cases_failed"] = 1.into();
        assert!(validate_stats_dom_report(&failed.to_string()).is_err());
        failed = report.clone();
        failed["status"] = "fail".into();
        assert!(validate_stats_dom_report(&failed.to_string()).is_err());
        for (field, value) in [
            ("schema", serde_json::json!("wrong-schema")),
            ("cases_passed", serde_json::json!(4.0)),
            ("cases_passed", serde_json::json!("4")),
            ("cases_failed", serde_json::json!(0.0)),
        ] {
            let mut invalid = report.clone();
            invalid[field] = value;
            assert!(validate_stats_dom_report(&invalid.to_string()).is_err());
        }
        let mut mistyped = report.clone();
        mistyped["observations"]["realPackage"]["passed"] = "true".into();
        assert!(validate_stats_dom_report(&mistyped.to_string()).is_err());
        assert!(validate_stats_dom_report(&format!("{report}\n{report}")).is_err());
        assert!(validate_stats_dom_report("{}").is_err());
        assert!(validate_stats_dom_report("{not-json").is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn browser_demo_executes_stats_refresh_through_real_dom() {
        // Execute the real-browser DOM stats refresh regression proof (bd-2z0.12.6).
        // If bun is available, it launches headless Chromium via Playwright, exercises
        // main.js inside index.html, and verifies the camelCase contract, TPS delta
        // derivation across >= 2 windows, snake_case rejection, and scheduling guards.
        let bun_candidate = std::env::var("BUN_PATH")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let p = std::path::PathBuf::from("/home/ubuntu/.bun/bin/bun");
                if p.exists() { Some(p) } else { None }
            })
            .or_else(|| {
                let home = std::env::var("HOME").ok()?;
                let p = std::path::PathBuf::from(home).join(".bun/bin/bun");
                if p.exists() { Some(p) } else { None }
            })
            .unwrap_or_else(|| std::path::PathBuf::from("bun"));

        let probe = std::process::Command::new(&bun_candidate)
            .arg("--version")
            .output();

        if probe.is_err() || !probe.unwrap().status.success() {
            eprintln!(
                "skipping browser DOM execution test: bun runtime is not available in test environment"
            );
            return;
        }

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let test_script = manifest_dir.join("web/tests/stats_dom.test.js");
        let output = std::process::Command::new(&bun_candidate)
            .arg(&test_script)
            .output()
            .expect("execute stats_dom.test.js via bun");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        if !output.status.success()
            && (stderr.contains("Executable doesn't exist")
                || stderr.contains("Looks like Playwright was just installed")
                || stderr.contains("playwright install"))
        {
            eprintln!(
                "skipping browser DOM execution test: playwright browser executable is not installed on this worker"
            );
            return;
        }

        assert!(
            output.status.success(),
            "real browser DOM execution failed (exit code {:?}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
            output.status.code()
        );

        validate_stats_dom_report(&stdout)
            .unwrap_or_else(|error| panic!("invalid browser stats report: {error:#}\n{stdout}"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn browser_demo_executes_fork_and_mismatch_banner_through_real_dom() {
        // Execute the real-browser DOM permalink & fork UX verification (bd-16g.8.2).
        // Verifies the non-dismissible honest build-mismatch warning banner,
        // parent-diff table rendering, child permalink generation via fork without mutating running world,
        // and negative control bad permalink rejection without instance poisoning.
        let bun_candidate = std::env::var("BUN_PATH")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let p = std::path::PathBuf::from("/home/ubuntu/.bun/bin/bun");
                if p.exists() { Some(p) } else { None }
            })
            .or_else(|| {
                let home = std::env::var("HOME").ok()?;
                let p = std::path::PathBuf::from(home).join(".bun/bin/bun");
                if p.exists() { Some(p) } else { None }
            })
            .unwrap_or_else(|| std::path::PathBuf::from("bun"));

        let probe = std::process::Command::new(&bun_candidate)
            .arg("--version")
            .output();

        if probe.is_err() || !probe.unwrap().status.success() {
            eprintln!(
                "skipping browser DOM fork test: bun runtime is not available in test environment"
            );
            return;
        }

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let test_script = manifest_dir.join("web/tests/permalink_fork_dom.test.js");
        let output = std::process::Command::new(&bun_candidate)
            .arg(&test_script)
            .output()
            .expect("execute permalink_fork_dom.test.js via bun");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        if !output.status.success()
            && (stderr.contains("Executable doesn't exist")
                || stderr.contains("Looks like Playwright was just installed")
                || stderr.contains("playwright install"))
        {
            eprintln!(
                "skipping browser DOM fork test: playwright browser executable is not installed on this worker"
            );
            return;
        }

        assert!(
            output.status.success(),
            "real browser DOM fork execution failed (exit code {:?}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
            output.status.code()
        );

        let report = single_dom_report(&stdout, "scriptbots.browser-permalink-fork-dom.v1")
            .unwrap_or_else(|error| panic!("invalid permalink DOM report: {error:#}\n{stdout}"));
        assert_eq!(report["cases_passed"].as_u64(), Some(7));
        let observations = &report["observations"];
        assert!(observations["ownerLifecycle"].is_object());
        assert!(observations["worldNavigation"].is_object());
        assert_eq!(
            observations["remoteScientificTransfer"]
                .as_array()
                .map(Vec::len),
            Some(2)
        );
        let replay = &observations["narrativeReplay"];
        let reviewed = &replay["reviewed"];
        assert_eq!(replay["live"]["snapshotTick"], "91");
        assert_eq!(reviewed["sourceSessionId"], "18446744073709551610");
        assert_eq!(reviewed["sourceSessionId"], replay["live"]["sessionId"]);
        assert_eq!(reviewed["checkpointId"], "event-source-outside-page");
        assert_eq!(reviewed["sourceTick"], "70");
        assert_eq!(reviewed["targetTick"], "80");
        assert_eq!(reviewed["snapshotTick"], reviewed["targetTick"]);
        assert_eq!(reviewed["verificationKind"], "captured_interval");
        assert_eq!(reviewed["verifiedThroughTick"], "91");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn seeded_birth_records_capture_registry_and_runtime_brains_after_binding() {
        struct BirthCapture {
            batches: Arc<Mutex<Vec<scriptbots_core::PersistenceBatch>>>,
        }

        impl scriptbots_core::WorldPersistence for BirthCapture {
            fn on_tick(
                &mut self,
                payload: &scriptbots_core::PersistenceBatch,
            ) -> std::result::Result<(), scriptbots_core::PersistenceAdmissionError> {
                self.batches
                    .lock()
                    .expect("birth capture lock")
                    .push(payload.clone());
                Ok(())
            }
        }

        let capture = |strategy, default_brain| {
            let batches = Arc::new(Mutex::new(Vec::new()));
            let (mut world, mut persistence) = WorldState::with_persistence(
                ScriptBotsConfig {
                    world_width: 200,
                    world_height: 200,
                    food_cell_size: 20,
                    persistence_interval: 1,
                    population_minimum: 0,
                    population_spawn_interval: 0,
                    reproduction_attempt_chance: 0.0,
                    rng_seed: Some(0xB17A_0A5A),
                    ..ScriptBotsConfig::default()
                },
                Box::new(BirthCapture {
                    batches: Arc::clone(&batches),
                }),
            )
            .expect("world");
            let mut mlp_key = None;
            seed_agents(&mut world, 3, strategy, default_brain, &mut mlp_key)
                .expect("seed web agents");
            if let Some(key) = mlp_key {
                let registry = world.brain_registry();
                assert!(
                    registry.is_protocol_family(key),
                    "WASM MLP seeding must use the versioned family adapter"
                );
                assert_eq!(
                    registry
                        .family(key)
                        .expect("protocol MLP key must expose its family adapter")
                        .family_id()
                        .as_str(),
                    "mlp-baseline"
                );
            }
            let random_streams = world.random_streams_checkpoint();
            persistence
                .step(&mut world)
                .expect("persist seeded lifecycle records");
            let births = batches
                .lock()
                .expect("birth capture lock")
                .last()
                .expect("first persistence cadence batch")
                .births
                .clone();
            (births, mlp_key, random_streams)
        };

        let (mlp_births, mlp_key, _) = capture(SeedStrategy::None, Some(BrainPreset::Mlp));
        let mlp_key = mlp_key.expect("MLP seeding registers its brain family");
        assert_eq!(mlp_births.len(), 3);
        for birth in mlp_births {
            assert_eq!(birth.origin, BirthOrigin::Seeded);
            assert_eq!(birth.brain_kind.as_deref(), Some(MlpBrain::KIND.as_str()));
            assert_eq!(birth.brain_key, Some(mlp_key));
        }

        let (wander_births, wander_key, wander_random_streams) =
            capture(SeedStrategy::Wander, None);
        assert!(wander_key.is_none());
        assert_eq!(wander_births.len(), 3);
        for birth in wander_births {
            assert_eq!(birth.origin, BirthOrigin::Seeded);
            assert_eq!(birth.brain_kind.as_deref(), Some("wasm.wander"));
            assert_eq!(birth.brain_key, None);
        }

        let (_, unbound_key, unbound_random_streams) = capture(SeedStrategy::None, None);
        assert!(unbound_key.is_none());
        assert_eq!(
            wander_random_streams, unbound_random_streams,
            "installing per-agent wander runners and refreshing their seeded origin records must not consume any world RNG domain"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn nested_config_seed_controls_world_when_top_level_is_omitted() {
        let simulation = Simulation::new(
            InitOptions {
                population: 0,
                config: Some(ScriptBotsConfig {
                    rng_seed: Some(11),
                    ..ScriptBotsConfig::default()
                }),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .expect("nested-seeded web simulation");

        assert_eq!(simulation.core.world().config().rng_seed, Some(11));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn top_level_seed_overrides_nested_config_for_world() {
        let simulation = Simulation::new(
            InitOptions {
                seed: Some(22),
                population: 0,
                config: Some(ScriptBotsConfig {
                    rng_seed: Some(11),
                    ..ScriptBotsConfig::default()
                }),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .expect("top-level-seeded web simulation");

        assert_eq!(simulation.core.world().config().rng_seed, Some(22));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn omitted_seeds_record_the_actual_entropy_seed() {
        let simulation = Simulation::new(
            InitOptions {
                population: 0,
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .expect("entropy-seeded web simulation");

        let seed = simulation
            .core
            .world()
            .config()
            .rng_seed
            .expect("resolved seed");
        assert_eq!(
            simulation
                .core
                .world()
                .agent_substream_protocol_v1()
                .root_seed(),
            seed
        );
        assert_eq!(
            simulation.spec.launch.as_ref().unwrap().info().seed,
            Some(seed.to_string())
        );
        assert_eq!(
            simulation.spec.effective_seed(),
            None,
            "reset options retain entropy semantics"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn reset_uses_explicit_seed_then_falls_back_to_nested_config_seed() {
        let mut simulation = Simulation::new(
            InitOptions {
                population: 3,
                config: Some(ScriptBotsConfig {
                    rng_seed: Some(11),
                    ..ScriptBotsConfig::default()
                }),
                seed_strategy: Some(SeedStrategy::None),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .expect("nested-seeded web simulation");
        let nested_seed_digest = simulation
            .core
            .world()
            .world_digest_v1()
            .expect("nested-seed digest");
        let nested_session = simulation.core.latest_snapshot().session_id;

        simulation.reset(Some(22)).expect("explicit-seed web reset");
        assert_eq!(simulation.core.world().config().rng_seed, Some(22));
        let explicit_session = simulation.core.latest_snapshot().session_id;
        assert_ne!(explicit_session, nested_session);

        simulation.reset(None).expect("nested-seed web reset");
        assert_eq!(simulation.core.world().config().rng_seed, Some(11));
        assert_ne!(simulation.core.latest_snapshot().session_id, nested_session);
        assert_ne!(
            simulation.core.latest_snapshot().session_id,
            explicit_session
        );
        assert_eq!(
            simulation
                .core
                .world()
                .world_digest_v1()
                .expect("repeated nested-seed digest"),
            nested_seed_digest,
            "reset without an explicit seed must reproduce the nested seeded world"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn reset_rebuilds_environment_when_owner_revisions_and_seed_repeat() {
        let mut simulation = Simulation::new(
            InitOptions {
                population: 0,
                seed: Some(11),
                config: Some(ScriptBotsConfig {
                    world_width: 80,
                    world_height: 80,
                    food_cell_size: 40,
                    initial_food: 0.25,
                    ..ScriptBotsConfig::default()
                }),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .unwrap();
        let initial = simulation.core.latest_snapshot();
        let first = simulation.environment_cache.snapshot(&initial).unwrap();
        assert_eq!(first.cells[0].food.to_bits(), 0.25_f32.to_bits());
        simulation.spec.base_config.initial_food = 0.0;
        simulation.reset(Some(11)).unwrap();
        let replacement = simulation.core.latest_snapshot();
        assert_ne!(replacement.session_id, initial.session_id);
        assert_eq!(replacement.layers.revisions, initial.layers.revisions);
        let next = simulation.environment_cache.snapshot(&replacement).unwrap();
        assert_eq!(next.cells[0].food.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            *next,
            RemoteEnvironmentSnapshot::capture(&replacement).unwrap()
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn parity_regression_tick_advances_every_requested_science_step() {
        let mut simulation = Simulation::new(
            InitOptions {
                population: 0,
                seed: Some(91),
                ..InitOptions::default()
            }
            .into_spec(),
        )
        .expect("seeded web simulation");

        assert_eq!(simulation.tick(0).expect("zero-step snapshot").tick, 0);
        assert_eq!(simulation.tick(1).expect("first requested step").tick, 1);
        assert_eq!(
            simulation
                .tick(2)
                .expect("two additional requested steps")
                .tick,
            3
        );

        simulation.reset(None).expect("reset web simulation");
        assert_eq!(simulation.tick(1).expect("first step after reset").tick, 1);
    }

    fn browser_clock_simulation() -> Simulation {
        Simulation::new(SimSpec::new(
            ScriptBotsConfig {
                world_width: 200,
                world_height: 200,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                ..ScriptBotsConfig::default()
            },
            4,
            Some(91),
            SnapshotFormat::Json,
            SeedStrategy::None,
            Some(BrainPreset::Mlp),
        ))
        .expect("seeded nonempty browser host")
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn browser_inspector_exposes_null_parents_and_absent_subject_without_science() {
        let simulation = browser_clock_simulation();
        let uid = simulation.core.latest_snapshot().world.agents[0]
            .uid
            .to_string();
        let before = simulation.core.scientific_digest_v1().unwrap();
        let handle = SimHandle {
            inner: Rc::new(RefCell::new(simulation)),
        };
        let inspected = handle.inspect_agent_js(&uid).unwrap();
        let observed_uid = js_sys::Reflect::get(&inspected, &JsValue::from_str("uid")).unwrap();
        assert_eq!(observed_uid.as_string(), Some(uid));
        let lineage = js_sys::Reflect::get(&inspected, &JsValue::from_str("lineage")).unwrap();
        let parents = js_sys::Array::from(&lineage);
        assert_eq!(parents.length(), 2);
        assert!(parents.get(0).is_null());
        assert!(parents.get(1).is_null());
        assert!(
            handle
                .inspect_agent_js(&u64::MAX.to_string())
                .unwrap()
                .is_null()
        );
        let brain = handle
            .inspect_brain_js(&observed_uid.as_string().unwrap())
            .unwrap();
        assert_eq!(
            js_sys::Reflect::get(&brain, &JsValue::from_str("schema"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("scriptbots.brain-activity.v1")
        );
        assert_eq!(
            js_sys::Reflect::get(&brain, &JsValue::from_str("status"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("ready")
        );
        let missing_brain = handle.inspect_brain_js(&u64::MAX.to_string()).unwrap();
        assert_eq!(
            js_sys::Reflect::get(&missing_brain, &JsValue::from_str("reason"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("missing_agent")
        );
        assert_eq!(
            handle.inner.borrow().core.scientific_digest_v1().unwrap(),
            before
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_brain_activity_matches_real_mlp_and_preserves_continuation() {
        let mut observed = browser_clock_simulation();
        let mut twin = browser_clock_simulation();
        for _ in 0..4 {
            observed.tick(1).unwrap();
            twin.tick(1).unwrap();
            let uid = observed.core.latest_snapshot().world.agents[0].uid;
            let digest = observed.core.scientific_digest_v1().unwrap();
            let detail = observed.core.inspect_brain_activity(uid).unwrap();
            let scriptbots_runtime::inspector::BrainActivityOutcome::Ready {
                activations,
                build,
                outputs,
                ..
            } = detail.outcome
            else {
                panic!("real MLP activity must be available");
            };
            assert_ne!(
                activations.layers,
                [] as [scriptbots_core::ActivationLayer; 0]
            );
            assert_ne!(
                activations.connections,
                [] as [scriptbots_core::ActivationEdge; 0]
            );
            assert_eq!(outputs.len(), scriptbots_core::OUTPUT_SIZE);
            assert_eq!(
                build.retained_values,
                activations
                    .layers
                    .iter()
                    .map(|layer| layer.values.len())
                    .sum::<usize>()
            );
            assert_eq!(build.retained_edges, activations.connections.len());
            assert_eq!(observed.core.scientific_digest_v1().unwrap(), digest);
            assert_eq!(digest, twin.core.scientific_digest_v1().unwrap());
        }
        observed.tick(1).unwrap();
        twin.tick(1).unwrap();
        assert_eq!(
            observed.core.scientific_digest_v1().unwrap(),
            twin.core.scientific_digest_v1().unwrap()
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_genome_pages_preserve_real_mlp_material_and_continuation() {
        use scriptbots_runtime::inspector::{GenomeInspectionOutcome, GenomeParentDiff};
        let mut observed = browser_clock_simulation();
        let mut twin = browser_clock_simulation();
        observed.tick(1).unwrap();
        twin.tick(1).unwrap();
        let uid = observed.core.latest_snapshot().world.agents[0].uid;
        let before = observed.core.scientific_digest_v1().unwrap();
        let mut offset = 0;
        let mut digest = None;
        let mut indices = Vec::new();
        loop {
            let page = observed.core.inspect_genome_page(uid, offset, 0).unwrap();
            assert_eq!(page.uid, uid.get().to_string());
            let GenomeInspectionOutcome::Ready { genome } = page.outcome else {
                panic!("real registered MLP must expose bounded canonical loci");
            };
            assert_eq!(genome.family_id, "mlp-baseline");
            assert!(matches!(genome.parent_diff, GenomeParentDiff::Founder));
            if let Some(expected) = &digest {
                assert_eq!(&genome.genome_digest, expected);
            } else {
                digest = Some(genome.genome_digest);
            }
            indices.extend(genome.loci.iter().map(|row| row.index));
            assert_eq!(observed.core.scientific_digest_v1().unwrap(), before);
            if !genome.paging.has_more {
                assert_eq!(indices, (0..genome.paging.total).collect::<Vec<_>>());
                break;
            }
            offset += genome.paging.limit;
        }
        assert!(indices.len() > scriptbots_runtime::inspector::GENOME_LOCUS_PAGE_SIZE);
        observed.tick(1).unwrap();
        twin.tick(1).unwrap();
        assert_eq!(
            observed.core.scientific_digest_v1().unwrap(),
            twin.core.scientific_digest_v1().unwrap()
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_clock_observers_do_not_authorize_science() {
        let mut unobserved = browser_clock_simulation();
        let mut observed = browser_clock_simulation();
        let origin = observed.core.scientific_digest_v1().expect("origin digest");
        for boundary in 1..=12 {
            let elapsed_ms = f64::from(boundary * 20);
            let receipt = unobserved.drive(elapsed_ms).expect("unobserved timer");
            let observed_receipt = observed.drive(elapsed_ms).expect("observed timer");
            assert_eq!(receipt, observed_receipt);
            let before = observed.core.scientific_digest_v1().expect("before reads");
            for _ in 0..boundary {
                assert_eq!(observed.snapshot().tick, observed.core.world_tick().0);
                let publication = observed.core.latest_snapshot();
                let frame = BrowserFrame::new(&publication);
                assert_eq!(frame.identity.tick, observed.snapshot().tick.to_string());
                let mut expected =
                    serde_json::to_value(observed.snapshot()).expect("existing projection JSON");
                expected["epoch"] = publication.world.epoch.to_string().into();
                for agent in expected["agents"].as_array_mut().unwrap() {
                    for field in ["id", "uid", "brainKey"] {
                        if let Some(value) = agent[field].as_u64() {
                            agent[field] = value.to_string().into();
                        }
                    }
                }
                assert_eq!(
                    serde_json::to_value(&frame).expect("browser frame JSON")["snapshot"],
                    expected
                );
                let selected = publication.world.agents[0].uid;
                let detail = observed
                    .core
                    .inspect_agent_basic(selected)
                    .unwrap()
                    .unwrap();
                assert!(detail.source.matches_snapshot(&publication));
                assert_eq!(detail.uid, selected);
            }
            assert_eq!(
                observed.core.scientific_digest_v1().expect("after reads"),
                before
            );
        }
        assert!(observed.snapshot().tick > 0);
        assert_eq!(observed.snapshot().agents.len(), 4);
        let final_digest = observed.core.scientific_digest_v1().expect("final digest");
        assert_ne!(final_digest, origin, "a frozen host cannot pass this test");
        assert_eq!(
            unobserved
                .core
                .scientific_digest_v1()
                .expect("unobserved digest"),
            final_digest
        );
        let repeated = observed.drive(240.0).expect("same time boundary");
        assert_eq!(repeated.scientific_steps, 0);
        assert_eq!(
            observed
                .core
                .scientific_digest_v1()
                .expect("repeated digest"),
            final_digest
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_frame_names_independent_host_revisions_exactly() {
        let mut simulation = browser_clock_simulation();
        let initial = simulation.core.latest_snapshot();
        let initial_identity = BrowserFrame::new(&initial).identity;
        simulation.set_speed(0.0).expect("pause through host");
        let paused = simulation.core.latest_snapshot();
        let paused_identity = BrowserFrame::new(&paused).identity;
        assert_eq!(paused_identity.tick, initial_identity.tick);
        assert_eq!(
            paused_identity.scientific_revision,
            initial_identity.scientific_revision
        );
        assert_ne!(
            paused_identity.control_revision,
            initial_identity.control_revision
        );
        assert_ne!(
            paused_identity.publication_revision,
            initial_identity.publication_revision
        );
        simulation.tick(1).expect("one manual science tick");
        let stepped = simulation.core.latest_snapshot();
        let stepped_identity = BrowserFrame::new(&stepped).identity;
        assert_ne!(
            stepped_identity.scientific_revision,
            paused_identity.scientific_revision
        );
        assert_ne!(stepped_identity.tick, paused_identity.tick);
        assert_eq!(
            stepped_identity.config_revision,
            paused_identity.config_revision
        );

        // A declared wire fixture checks full-width identities, not a host that
        // has actually executed u64::MAX scientific steps.
        let mut wide = (*stepped).clone();
        wide.session_id = HostSessionId::new(u64::MAX);
        wide.revision = scriptbots_runtime::SnapshotRevision::new(u64::MAX - 1);
        wide.revisions.scientific = scriptbots_runtime::ScientificRevision::new(u64::MAX - 2);
        wide.revisions.control = scriptbots_runtime::ControlRevision::new(u64::MAX - 3);
        wide.revisions.config = scriptbots_runtime::ConfigRevision::new(u64::MAX - 4);
        wide.world.tick = u64::MAX - 5;
        let identity = BrowserFrame::new(&wide).identity;
        let encoded = serde_json::to_value(&identity).expect("exact decimal identity JSON");
        assert_eq!(encoded["sessionId"], wide.session_id.get().to_string());
        assert_eq!(
            encoded["publicationRevision"],
            wide.revision.get().to_string()
        );
        assert_eq!(
            encoded["scientificRevision"],
            wide.revisions.scientific.get().to_string()
        );
        assert_eq!(
            encoded["controlRevision"],
            wide.revisions.control.get().to_string()
        );
        assert_eq!(
            encoded["configRevision"],
            wide.revisions.config.get().to_string()
        );
        assert_eq!(encoded["tick"], wide.world.tick.to_string());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_clock_speed_pause_manual_steps_and_reset_use_the_host() {
        let mut simulation = browser_clock_simulation();
        let speed = simulation.set_speed(2.0).expect("canonical speed command");
        assert!(matches!(
            speed.application(),
            ApplicationState::Applied { .. }
        ));
        assert_eq!(
            simulation.core.latest_snapshot().playback.speed_multiplier,
            2.0
        );
        let first = simulation.drive(50.0).expect("double-speed interval");
        assert!(first.scientific_steps > 0);
        let paused = simulation.set_speed(0.0).expect("pause automatic science");
        assert_ne!(speed.command_id(), paused.command_id());
        let before_pause = simulation
            .core
            .scientific_digest_v1()
            .expect("pause digest");
        assert_eq!(
            simulation
                .drive(1000.0)
                .expect("hidden interval")
                .scientific_steps,
            0
        );
        assert_eq!(
            simulation
                .core
                .scientific_digest_v1()
                .expect("hidden digest"),
            before_pause
        );
        let paused_tick = simulation.snapshot().tick;
        assert_eq!(
            simulation
                .tick(2)
                .expect("manual steps while speed is zero")
                .tick,
            paused_tick + 2
        );
        simulation.set_speed(2.0).expect("resume speed");
        let resumed = simulation.drive(1050.0).expect("resumed interval");
        assert_eq!(resumed.scientific_steps, first.scientific_steps);
        assert_eq!(resumed.automatic_steps_skipped, 0);
        let tick = simulation.snapshot().tick;
        assert_eq!(
            simulation
                .tick(2)
                .expect("manual steps at double speed")
                .tick,
            tick + 2
        );
        simulation.reset(Some(91)).expect("reset scheduled host");
        assert_eq!(simulation.now_nanos, 0);
        assert_eq!(simulation.snapshot().tick, 0);
        assert_eq!(
            simulation.core.latest_snapshot().playback.speed_multiplier,
            1.0
        );
        assert_eq!(
            simulation
                .drive(0.0)
                .expect("reset origin")
                .scientific_steps,
            0
        );
        assert_eq!(simulation.tick(1).expect("manual step after reset").tick, 1);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_clock_rejects_invalid_time_and_speed_without_mutation() {
        let mut simulation = browser_clock_simulation();
        simulation.drive(50.0).expect("valid boundary");
        let before = simulation
            .core
            .scientific_digest_v1()
            .expect("before digest");
        let revisions = simulation.core.latest_snapshot().revisions;
        for elapsed_ms in [
            49.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::MAX,
            js_sys::Number::MAX_SAFE_INTEGER / 1_000_000.0 + 1.0,
        ] {
            assert!(
                simulation.drive(elapsed_ms).is_err(),
                "invalid time {elapsed_ms}"
            );
            assert_eq!(simulation.now_nanos, 50_000_000);
            assert_eq!(
                simulation
                    .core
                    .scientific_digest_v1()
                    .expect("refused time digest"),
                before
            );
            assert_eq!(simulation.core.latest_snapshot().revisions, revisions);
        }
        for speed in [-1.0, 33.0, f32::NAN, f32::INFINITY] {
            assert!(
                simulation.set_speed(speed).is_err(),
                "invalid speed {speed}"
            );
            assert_eq!(
                simulation
                    .core
                    .scientific_digest_v1()
                    .expect("refused speed digest"),
                before
            );
            assert_eq!(simulation.core.latest_snapshot().revisions, revisions);
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_clock_long_gap_uses_the_existing_bounded_catch_up_receipt() {
        let mut simulation = browser_clock_simulation();
        let max_steps = simulation.core.max_automatic_steps_per_drive();
        let receipt = simulation.drive(20_000.0).expect("late timer boundary");
        assert_eq!(receipt.scientific_steps, max_steps);
        assert!(receipt.automatic_steps_skipped > 0);
        assert_eq!(
            receipt.automatic_steps_due,
            receipt.automatic_steps_skipped + u64::try_from(max_steps).expect("bounded steps")
        );
        assert_eq!(
            simulation.snapshot().tick,
            u64::try_from(max_steps).expect("bounded tick")
        );
        assert_eq!(
            simulation
                .drive(20_000.0)
                .expect("repeated late boundary")
                .scientific_steps,
            0
        );
        let safe_ms = (js_sys::Number::MAX_SAFE_INTEGER / 1_000_000.0).floor();
        let safe = simulation
            .drive(safe_ms)
            .expect("representable late boundary");
        assert_eq!(safe.scientific_steps, max_steps);
        assert!(safe.now.as_nanos() < (1_u64 << f64::MANTISSA_DIGITS));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn browser_bounded_drive_and_pause_preserve_explicit_step_science() {
        let mut interactive = browser_clock_simulation();
        let mut legacy = browser_clock_simulation();
        let bounded = interactive
            .drive_with_automatic_step_limit(100.0, 1)
            .expect("bounded late turn");
        assert_eq!(bounded.scientific_steps, 1);
        assert!(bounded.automatic_steps_skipped > 0);
        assert_eq!(legacy.drive(25.0).unwrap().scientific_steps, 1);

        let boundary = interactive
            .drive_with_automatic_step_limit(140.0, 0)
            .expect("elapsed time before pause");
        assert_eq!(boundary.now.as_nanos(), 140_000_000);
        assert_eq!(boundary.scientific_steps, 0);
        assert!(boundary.automatic_steps_due > 0);
        assert_eq!(
            boundary.automatic_steps_due,
            boundary.automatic_steps_skipped
        );
        assert!(
            interactive
                .drive_with_automatic_step_limit(139.0, 1)
                .is_err()
        );

        for simulation in [&mut interactive, &mut legacy] {
            let pause = simulation.set_speed(0.0).expect("canonical pause");
            assert!(matches!(pause.application(), ApplicationState::Applied(_)));
            assert_eq!(simulation.snapshot().tick, 1);
            assert_eq!(simulation.tick(1).expect("explicit step").tick, 2);
        }
        assert_eq!(
            interactive.core.scientific_digest_v1().unwrap(),
            legacy.core.scientific_digest_v1().unwrap(),
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn reset_replaces_the_matching_persistence_session_and_remains_step_capable() {
        let mut simulation = Simulation::new(SimSpec::new(
            ScriptBotsConfig {
                world_width: 200,
                world_height: 200,
                food_cell_size: 20,
                persistence_interval: 1,
                population_minimum: 0,
                population_spawn_interval: 0,
                rng_seed: Some(11),
                ..ScriptBotsConfig::default()
            },
            3,
            Some(11),
            SnapshotFormat::Json,
            SeedStrategy::None,
            None,
        ))
        .expect("persistence-enabled web simulation");

        let before_reset = simulation.tick(1).expect("pre-reset session step");
        assert_eq!(before_reset.tick, 1);
        assert_eq!(
            simulation.core.persistence().last_admitted_tick(),
            Some(scriptbots_core::Tick(1))
        );

        simulation.reset(Some(22)).expect("reset web simulation");
        assert_eq!(simulation.core.world().tick().0, 0);
        assert_eq!(simulation.core.world().config().rng_seed, Some(22));
        assert_eq!(simulation.core.world().agent_count(), 3);
        assert_eq!(simulation.core.persistence().last_admitted_tick(), None);

        let after_reset = simulation
            .tick(2)
            .expect("replacement session must remain bound to the replacement world");
        assert_eq!(after_reset.tick, 2);
        assert_eq!(
            simulation.core.persistence().last_admitted_tick(),
            Some(scriptbots_core::Tick(2))
        );
        assert!(!simulation.core.persistence().has_pending_batch());
        assert!(simulation.core.persistence().fault().is_none());
    }

    /// One scenario of the parity matrix, used identically by the same-runtime
    /// determinism test, the native fixture generator, and the cross-architecture
    /// comparison test — one shared table so no side can silently drift onto a
    /// different scenario, which is exactly how the old test went wrong.
    #[derive(Clone, Copy)]
    struct ParityCase {
        width: u32,
        height: u32,
        population: usize,
        same_runtime_ticks: u32,
        seed: u64,
        strategy: SeedStrategy,
        default_brain: Option<BrainPreset>,
    }

    /// Cumulative checkpoint ticks captured in the committed fixture.
    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    const PARITY_CHECKPOINT_TICKS: [u32; 4] = [1, 8, 64, 150];
    /// Absolute floor for per-field float parity comparison. The fixture records
    /// this value so a consumer cannot silently weaken the comparator contract.
    const PARITY_TOLERANCE: f32 = 1e-5;
    /// Positions integrate scalar-WASM versus SIMD-native trigonometry over many
    /// ticks. Their policy therefore combines a bounded accumulated-drift floor
    /// with a one-part-per-hundred-thousand relative bound for larger world
    /// coordinates.
    ///
    /// This does not excuse a different initialization stream: the tick-1 RNG
    /// regression was tens of world units, while this policy remains at one
    /// hundredth of a world unit throughout the parity matrix and retains an
    /// injected negative control.
    const PARITY_POSITION_ABSOLUTE_TOLERANCE: f32 = 1e-2;
    const PARITY_POSITION_RELATIVE_TOLERANCE: f32 = 1e-5;
    /// Locomotion records velocity by subtracting two world-coordinate positions,
    /// while heading integrates the same scalar/SIMD trigonometric path. Both
    /// therefore inherit bounded accumulated drift rather than a single-operation
    /// `f32` ULP.
    const PARITY_KINEMATIC_TOLERANCE: f32 = 1e-2;
    /// Display color and spike length are derived from accumulated scientific
    /// state and may inherit the same bounded scalar/SIMD drift; this remains far
    /// tighter than a visible presentation change.
    const PARITY_PRESENTATION_TOLERANCE: f32 = 1e-4;
    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    const PARITY_FIXTURE_SCHEMA: &str = "scriptbots-web.native-parity.v2";

    fn parity_cases() -> [ParityCase; 3] {
        [
            ParityCase {
                width: 480,
                height: 360,
                population: 32,
                same_runtime_ticks: 24,
                seed: 8102,
                strategy: SeedStrategy::Wander,
                default_brain: None,
            },
            ParityCase {
                width: 640,
                height: 480,
                population: 48,
                same_runtime_ticks: 40,
                seed: 1337,
                strategy: SeedStrategy::None,
                default_brain: Some(BrainPreset::Mlp),
            },
            ParityCase {
                // 160 ticks is past the default population_spawn_interval (100): if
                // either side ever runs a raw config again instead of the shared
                // spec.config(), scheduled spawning fires on one side only and this
                // case goes red instead of hiding the mismatch below tick 100.
                // A 17x13 food grid and 17 agents exercise both four-lane SIMD
                // chunks and their scalar remainders.
                width: 340,
                height: 260,
                population: 17,
                same_runtime_ticks: 160,
                seed: 202_501,
                strategy: SeedStrategy::Wander,
                default_brain: None,
            },
        ]
    }

    fn parity_spec(case: ParityCase) -> SimSpec {
        SimSpec::new(
            ScriptBotsConfig {
                world_width: case.width,
                world_height: case.height,
                // Ensure food_cell_size divides world dimensions evenly.
                food_cell_size: 20,
                rng_seed: Some(case.seed),
                // Force the temperature SIMD/scalar fork to execute. The zero
                // comfort band makes every non-identical preference observable.
                temperature_discomfort_rate: 0.001,
                temperature_comfort_band: 0.0,
                ..ScriptBotsConfig::default()
            },
            case.population,
            Some(case.seed),
            SnapshotFormat::Json,
            case.strategy,
            case.default_brain,
        )
    }

    /// FNV-1a64 over the JSON encoding of the effective config, so a divergence
    /// report identifies WHICH scenario diverged from CI output alone.
    ///
    /// JSON is deliberate here: the hash crosses a native/WASM boundary and must
    /// describe the config's values rather than a binary codec implementation.
    /// The serialized struct field order is fixed, while numeric values have a
    /// target-independent textual representation.
    fn parity_config_hash(config: &ScriptBotsConfig) -> u64 {
        const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let bytes = serde_json::to_vec(config).expect("config JSON-encodes");
        let mut hash = OFFSET_BASIS;
        for byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
        hash
    }

    fn parity_float_tolerance(field: &str, expected: f32, actual: f32) -> f32 {
        match field {
            "position.x" | "position.y" => PARITY_POSITION_ABSOLUTE_TOLERANCE
                .max(expected.abs().max(actual.abs()) * PARITY_POSITION_RELATIVE_TOLERANCE),
            "velocity.x" | "velocity.y" | "heading" => PARITY_KINEMATIC_TOLERANCE,
            "color.r" | "color.g" | "color.b" | "spike_length" => PARITY_PRESENTATION_TOLERANCE,
            _ => PARITY_TOLERANCE,
        }
    }

    /// Compare two snapshots field by field; `Err` carries the FIRST divergence with
    /// tick, agent index, field name, both values, absolute delta, and the config
    /// hash — enough to diagnose from CI output alone.
    fn assert_snapshot_projection_is_exhaustively_named(snapshot: &SimulationSnapshot) {
        let SimulationSnapshot {
            tick: _,
            epoch: _,
            world,
            summary,
            agents,
        } = snapshot;
        let SnapshotWorld {
            width: _,
            height: _,
            closed: _,
        } = world;
        let SnapshotSummary {
            agent_count: _,
            births: _,
            deaths: _,
            total_energy: _,
            average_energy: _,
            average_health: _,
        } = summary;
        for agent in agents {
            let AgentSnapshot {
                id: _,
                uid: _,
                position: _,
                velocity: _,
                heading: _,
                health: _,
                energy: _,
                color: _,
                spike_length: _,
                boost: _,
                age: _,
                generation: _,
                herbivore_tendency: _,
                brain_key: _,
            } = agent;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn compare_snapshots(
        config_hash: u64,
        tick: u32,
        expected: &SimulationSnapshot,
        actual: &SimulationSnapshot,
    ) -> std::result::Result<(), String> {
        assert_snapshot_projection_is_exhaustively_named(expected);
        assert_snapshot_projection_is_exhaustively_named(actual);
        let report = |subject: &str, field: &str, expected: f64, actual: f64, tolerance: f64| {
            format!(
                "first divergence at tick {tick}, {subject}, field `{field}`: \
                 expected {expected:.9}, actual {actual:.9}, |delta|={:.9}, \
                 allowed={tolerance:.9}, config_hash={config_hash:#018x}",
                (expected - actual).abs()
            )
        };
        let float_field = |subject: &str,
                           field: &str,
                           expected: f32,
                           actual: f32|
         -> std::result::Result<(), String> {
            let tolerance = parity_float_tolerance(field, expected, actual);
            if (expected - actual).abs() <= tolerance {
                Ok(())
            } else {
                Err(report(
                    subject,
                    field,
                    f64::from(expected),
                    f64::from(actual),
                    f64::from(tolerance),
                ))
            }
        };
        let exact = |subject: &str, field: &str, matches: bool, detail: String| {
            if matches {
                Ok(())
            } else {
                Err(format!(
                    "first divergence at tick {tick}, {subject}, field `{field}`: {detail}, \
                     config_hash={config_hash:#018x}"
                ))
            }
        };

        exact(
            "summary",
            "tick",
            expected.tick == u64::from(tick) && actual.tick == u64::from(tick),
            format!(
                "checkpoint {tick}, expected snapshot {}, actual snapshot {}",
                expected.tick, actual.tick
            ),
        )?;
        exact(
            "summary",
            "epoch",
            expected.epoch == actual.epoch,
            format!("expected {}, actual {}", expected.epoch, actual.epoch),
        )?;
        exact(
            "summary",
            "world.width",
            expected.world.width == actual.world.width,
            format!(
                "expected {}, actual {}",
                expected.world.width, actual.world.width
            ),
        )?;
        exact(
            "summary",
            "world.height",
            expected.world.height == actual.world.height,
            format!(
                "expected {}, actual {}",
                expected.world.height, actual.world.height
            ),
        )?;
        exact(
            "summary",
            "world.closed",
            expected.world.closed == actual.world.closed,
            format!(
                "expected {}, actual {}",
                expected.world.closed, actual.world.closed
            ),
        )?;
        exact(
            "summary",
            "agent_count",
            expected.summary.agent_count == actual.summary.agent_count,
            format!(
                "expected {}, actual {}",
                expected.summary.agent_count, actual.summary.agent_count
            ),
        )?;
        exact(
            "summary",
            "agents.len",
            expected.agents.len() == actual.agents.len(),
            format!(
                "expected {}, actual {}",
                expected.agents.len(),
                actual.agents.len()
            ),
        )?;
        exact(
            "summary",
            "births",
            expected.summary.births == actual.summary.births,
            format!(
                "expected {}, actual {}",
                expected.summary.births, actual.summary.births
            ),
        )?;
        exact(
            "summary",
            "deaths",
            expected.summary.deaths == actual.summary.deaths,
            format!(
                "expected {}, actual {}",
                expected.summary.deaths, actual.summary.deaths
            ),
        )?;
        for (index, (want, got)) in expected.agents.iter().zip(actual.agents.iter()).enumerate() {
            let subject = format!("agent[{index}] (uid {:?})", want.uid);
            exact(
                &subject,
                "id",
                want.id == got.id,
                format!("expected {:?}, actual {:?}", want.id, got.id),
            )?;
            exact(
                &subject,
                "uid",
                want.uid == got.uid,
                format!("expected {:?}, actual {:?}", want.uid, got.uid),
            )?;
            float_field(&subject, "position.x", want.position[0], got.position[0])?;
            float_field(&subject, "position.y", want.position[1], got.position[1])?;
            float_field(&subject, "velocity.x", want.velocity[0], got.velocity[0])?;
            float_field(&subject, "velocity.y", want.velocity[1], got.velocity[1])?;
            float_field(&subject, "heading", want.heading, got.heading)?;
            float_field(&subject, "health", want.health, got.health)?;
            float_field(&subject, "energy", want.energy, got.energy)?;
            float_field(
                &subject,
                "spike_length",
                want.spike_length,
                got.spike_length,
            )?;
            float_field(
                &subject,
                "herbivore_tendency",
                want.herbivore_tendency,
                got.herbivore_tendency,
            )?;
            float_field(&subject, "color.r", want.color[0], got.color[0])?;
            float_field(&subject, "color.g", want.color[1], got.color[1])?;
            float_field(&subject, "color.b", want.color[2], got.color[2])?;
            exact(
                &subject,
                "boost",
                want.boost == got.boost,
                format!("expected {}, actual {}", want.boost, got.boost),
            )?;
            exact(
                &subject,
                "age",
                want.age == got.age,
                format!("expected {}, actual {}", want.age, got.age),
            )?;
            exact(
                &subject,
                "generation",
                want.generation == got.generation,
                format!(
                    "expected {:?}, actual {:?}",
                    want.generation, got.generation
                ),
            )?;
            exact(
                &subject,
                "brain_key",
                want.brain_key == got.brain_key,
                format!("expected {:?}, actual {:?}", want.brain_key, got.brain_key),
            )?;
        }

        // Aggregates are downstream consequences of the per-agent state above.
        // Check them last so the diagnostic names the causal agent field rather
        // than stopping at a less-actionable total or average.
        float_field(
            "summary",
            "total_energy",
            expected.summary.total_energy,
            actual.summary.total_energy,
        )?;
        float_field(
            "summary",
            "average_energy",
            expected.summary.average_energy,
            actual.summary.average_energy,
        )?;
        float_field(
            "summary",
            "average_health",
            expected.summary.average_health,
            actual.summary.average_health,
        )?;
        Ok(())
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn parity_regression_comparator_covers_every_exported_non_agent_field() {
        let spec = parity_spec(parity_cases()[0]);
        let expected =
            SimulationSnapshot::from_world(&WorldState::new(spec.config()).expect("world"))
                .expect("fresh parity world has coherent agent companions");

        let mut actual = expected.clone();
        actual.epoch = actual.epoch.saturating_add(1);
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("epoch divergence must be rejected")
                .contains("epoch")
        );

        let mut actual = expected.clone();
        actual.world.width = actual.world.width.saturating_add(1);
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("world width divergence must be rejected")
                .contains("world.width")
        );

        let mut actual = expected.clone();
        actual.world.height = actual.world.height.saturating_add(1);
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("world height divergence must be rejected")
                .contains("world.height")
        );

        let mut actual = expected.clone();
        actual.world.closed = !actual.world.closed;
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("closed-world divergence must be rejected")
                .contains("world.closed")
        );

        let mut actual = expected.clone();
        actual.summary.births = actual.summary.births.saturating_add(1);
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("birth-count divergence must be rejected")
                .contains("births")
        );

        let mut actual = expected.clone();
        actual.summary.deaths = actual.summary.deaths.saturating_add(1);
        assert!(
            compare_snapshots(0xABCD, 0, &expected, &actual)
                .expect_err("death-count divergence must be rejected")
                .contains("deaths")
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn parity_regression_divergence_report_identifies_the_first_agent_field() {
        let case = parity_cases()[0];
        let spec = parity_spec(case);
        let config_hash = parity_config_hash(&spec.config());
        let simulation = Simulation::new(spec).expect("seeded parity simulation");
        let expected = simulation.snapshot();
        let mut actual = expected.clone();
        let position_tolerance = parity_float_tolerance(
            "position.x",
            expected.agents[0].position[0],
            expected.agents[0].position[0],
        );
        let injected_delta = position_tolerance * 2.0;
        actual.agents[0].position[0] += injected_delta;

        let error = compare_snapshots(config_hash, 0, &expected, &actual)
            .expect_err("injected position divergence must fail");
        let hash_fragment = format!("config_hash={config_hash:#018x}");
        for fragment in [
            "first divergence at tick 0",
            "agent[0]",
            "field `position.x`",
            "expected ",
            "actual ",
            "|delta|=",
            "allowed=",
            hash_fragment.as_str(),
        ] {
            assert!(
                error.contains(fragment),
                "diagnostic must include {fragment:?}: {error}"
            );
        }
    }

    /// Same-runtime determinism of the harness wrapper: a reference world built from
    /// the IDENTICAL effective config must match the wrapped simulation step for
    /// step. This is NOT cross-architecture parity — both sides execute in whatever
    /// runtime runs this test; true native-vs-wasm parity is the committed-fixture
    /// test below. (Renamed from `wasm_harness_matches_native_world`, which claimed
    /// parity this structure cannot prove while its reference side ALSO ran a
    /// different scenario: a raw config whose default `population_spawn_interval=100`
    /// never fired under the old <=64-tick cases, while the harness zeroed it.)
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn wasm_harness_matches_reference_world_in_the_same_runtime() {
        for case in parity_cases() {
            let spec = parity_spec(case);
            let effective_config = spec.config();
            let config_hash = parity_config_hash(&effective_config);

            let mut reference_world = WorldState::new(effective_config).expect("reference world");
            let mut mlp_cache = None;
            seed_agents(
                &mut reference_world,
                case.population,
                case.strategy,
                case.default_brain,
                &mut mlp_cache,
            )
            .expect("seed reference world");
            for _ in 0..case.same_runtime_ticks {
                reference_world
                    .step()
                    .expect("reference world should accept each simulation step");
            }
            let reference_snapshot = SimulationSnapshot::from_world(&reference_world)
                .expect("seeded parity world has coherent agent companions");

            let mut sim = Simulation::new(spec).expect("sim");
            let harness_snapshot = sim
                .tick(case.same_runtime_ticks)
                .expect("harness simulation should accept each step");

            let parity = compare_snapshots(
                config_hash,
                case.same_runtime_ticks,
                &reference_snapshot,
                &harness_snapshot,
            );
            assert!(
                parity.is_ok(),
                "same-runtime harness divergence (seed {}): {parity:?}",
                case.seed
            );
        }
    }

    /// The committed cross-architecture fixture: native-computed snapshots for the
    /// shared parity cases at the checkpoint ticks. Version the SCHEMA, not the
    /// bytes: if the snapshot projection changes (coordinate with bd-2z0.12.1),
    /// regenerate a new fixture version rather than mutating an older one in place.
    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    #[derive(Clone, Serialize, Deserialize)]
    struct ParityFixtureV2 {
        schema: String,
        snapshot_schema: String,
        tolerance: f32,
        native_core_features: ParityCoreFeatureLaneV1,
        cases: Vec<ParityFixtureCase>,
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct ParityCoreFeatureLaneV1 {
        parallel: bool,
        simd_wide: bool,
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    #[derive(Clone, Serialize, Deserialize)]
    struct ParityFixtureCase {
        width: u32,
        height: u32,
        population: u32,
        seed: u64,
        strategy: SeedStrategy,
        default_brain: Option<BrainPreset>,
        config_hash: u64,
        checkpoints: Vec<ParityCheckpoint>,
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    #[derive(Clone, Serialize, Deserialize)]
    struct ParityCheckpoint {
        tick: u32,
        snapshot: SimulationSnapshot,
        food_digest: String,
    }

    // Only the native fixture builder records the lane it ran on.
    #[cfg(not(target_arch = "wasm32"))]
    fn current_core_feature_lane() -> ParityCoreFeatureLaneV1 {
        let build = CoreBuildIdentityV0::current();
        ParityCoreFeatureLaneV1 {
            parallel: build.parallel,
            simd_wide: build.simd_wide,
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    fn expected_native_core_feature_lane() -> ParityCoreFeatureLaneV1 {
        ParityCoreFeatureLaneV1 {
            parallel: true,
            simd_wide: true,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_parity_oracle_uses_production_core_lane() {
        let build = CoreBuildIdentityV0::current();
        assert_ne!(
            build.target_arch, "wasm32",
            "the committed native parity oracle cannot be generated by wasm"
        );
        assert!(
            build.parallel,
            "the committed native parity oracle must exercise core's production `parallel` path: \
             {build:?}"
        );
        assert!(
            build.simd_wide,
            "the committed native parity oracle must exercise core's production `simd_wide` path: \
            {build:?}"
        );
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "native-parity-fixture"))]
    fn validate_parity_fixture(fixture: &ParityFixtureV2) -> std::result::Result<(), String> {
        if fixture.schema != PARITY_FIXTURE_SCHEMA {
            return Err(format!(
                "fixture schema mismatch: expected {PARITY_FIXTURE_SCHEMA}, actual {}",
                fixture.schema
            ));
        }
        if fixture.snapshot_schema != DYNAMIC_WORLD_SNAPSHOT_SCHEMA {
            return Err(format!(
                "snapshot schema mismatch: expected {DYNAMIC_WORLD_SNAPSHOT_SCHEMA}, actual {}",
                fixture.snapshot_schema
            ));
        }
        if fixture.tolerance.to_bits() != PARITY_TOLERANCE.to_bits() {
            return Err(format!(
                "fixture tolerance mismatch: expected {PARITY_TOLERANCE}, actual {}",
                fixture.tolerance
            ));
        }
        let expected_native_lane = expected_native_core_feature_lane();
        if fixture.native_core_features != expected_native_lane {
            return Err(format!(
                "fixture native core feature lane mismatch: expected \
                 {expected_native_lane:?}, actual {:?}",
                fixture.native_core_features
            ));
        }

        let cases = parity_cases();
        if fixture.cases.len() != cases.len() {
            return Err(format!(
                "fixture case count mismatch: expected {}, actual {}",
                cases.len(),
                fixture.cases.len()
            ));
        }

        for (case_index, (case, fixed)) in cases.into_iter().zip(fixture.cases.iter()).enumerate() {
            let expected_population =
                u32::try_from(case.population).expect("parity population fits u32");
            let expected_metadata = (
                case.width,
                case.height,
                expected_population,
                case.seed,
                case.strategy,
                case.default_brain,
            );
            let actual_metadata = (
                fixed.width,
                fixed.height,
                fixed.population,
                fixed.seed,
                fixed.strategy,
                fixed.default_brain,
            );
            if actual_metadata != expected_metadata {
                return Err(format!(
                    "fixture case {case_index} scenario mismatch: expected \
                     {expected_metadata:?}, actual {actual_metadata:?}"
                ));
            }

            let config_hash = parity_config_hash(&parity_spec(case).config());
            if fixed.config_hash != config_hash {
                return Err(format!(
                    "fixture case {case_index} config hash mismatch: expected \
                     {config_hash:#018x}, actual {:#018x}",
                    fixed.config_hash
                ));
            }

            let checkpoint_ticks = fixed
                .checkpoints
                .iter()
                .map(|checkpoint| checkpoint.tick)
                .collect::<Vec<_>>();
            if checkpoint_ticks.as_slice() != PARITY_CHECKPOINT_TICKS.as_slice() {
                return Err(format!(
                    "fixture case {case_index} checkpoint schedule mismatch: expected \
                     {PARITY_CHECKPOINT_TICKS:?}, actual {checkpoint_ticks:?}"
                ));
            }
            for (checkpoint_index, checkpoint) in fixed.checkpoints.iter().enumerate() {
                if checkpoint.snapshot.tick != u64::from(checkpoint.tick) {
                    return Err(format!(
                        "fixture case {case_index} checkpoint {checkpoint_index} is mislabeled: \
                         declared tick {}, embedded snapshot tick {}",
                        checkpoint.tick, checkpoint.snapshot.tick
                    ));
                }
                if checkpoint.food_digest.is_empty() {
                    return Err(format!(
                        "fixture case {case_index} checkpoint {checkpoint_index} has an empty \
                         food digest"
                    ));
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_parity_fixture() -> ParityFixtureV2 {
        let native_core_features = current_core_feature_lane();
        assert_eq!(
            native_core_features,
            expected_native_core_feature_lane(),
            "refusing to build a native parity fixture outside the production core feature lane"
        );
        let cases = parity_cases()
            .into_iter()
            .map(|case| {
                let spec = parity_spec(case);
                let config_hash = parity_config_hash(&spec.config());
                let mut sim = Simulation::new(spec).expect("fixture simulation");
                let mut checkpoints = Vec::with_capacity(PARITY_CHECKPOINT_TICKS.len());
                let mut current_tick = 0_u32;
                for target in PARITY_CHECKPOINT_TICKS {
                    let snapshot = sim
                        .tick(target - current_tick)
                        .expect("fixture simulation should accept each step");
                    assert_eq!(
                        snapshot.tick,
                        u64::from(target),
                        "fixture checkpoint must name the completed scientific tick"
                    );
                    let food_digest = sim
                        .core
                        .world()
                        .world_digest_v1()
                        .expect("fixture world must expose a valid scientific digest")
                        .food;
                    current_tick = target;
                    checkpoints.push(ParityCheckpoint {
                        tick: target,
                        snapshot,
                        food_digest,
                    });
                }
                ParityFixtureCase {
                    width: case.width,
                    height: case.height,
                    population: u32::try_from(case.population).expect("population fits u32"),
                    seed: case.seed,
                    strategy: case.strategy,
                    default_brain: case.default_brain,
                    config_hash,
                    checkpoints,
                }
            })
            .collect();
        ParityFixtureV2 {
            schema: PARITY_FIXTURE_SCHEMA.to_owned(),
            snapshot_schema: DYNAMIC_WORLD_SNAPSHOT_SCHEMA.to_owned(),
            tolerance: PARITY_TOLERANCE,
            native_core_features,
            cases,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parity_fixture_validation_rejects_ceremonial_or_stale_payloads() {
        let valid = build_parity_fixture();
        validate_parity_fixture(&valid).expect("fresh native fixture must validate");

        let mut empty = valid.clone();
        empty.cases[0].checkpoints.clear();
        assert!(
            validate_parity_fixture(&empty)
                .expect_err("empty checkpoint schedule must fail closed")
                .contains("checkpoint schedule")
        );

        let mut mislabeled = valid.clone();
        mislabeled.cases[0].checkpoints[0].snapshot.tick = 0;
        assert!(
            validate_parity_fixture(&mislabeled)
                .expect_err("mislabeled checkpoint must fail closed")
                .contains("mislabeled")
        );

        let mut scenario_drift = valid.clone();
        scenario_drift.cases[0].population = scenario_drift.cases[0].population.saturating_add(1);
        assert!(
            validate_parity_fixture(&scenario_drift)
                .expect_err("scenario metadata drift must fail closed")
                .contains("scenario mismatch")
        );

        let mut schema_drift = valid;
        schema_drift.snapshot_schema = "scriptbots.dynamic-world-snapshot.stale".to_owned();
        assert!(
            validate_parity_fixture(&schema_drift)
                .expect_err("snapshot schema drift must fail closed")
                .contains("snapshot schema mismatch")
        );

        let mut scalar_oracle = build_parity_fixture();
        scalar_oracle.native_core_features.simd_wide = false;
        assert!(
            validate_parity_fixture(&scalar_oracle)
                .expect_err("a scalar native oracle must fail closed")
                .contains("native core feature lane mismatch")
        );

        let mut serial_oracle = build_parity_fixture();
        serial_oracle.native_core_features.parallel = false;
        assert!(
            validate_parity_fixture(&serial_oracle)
                .expect_err("a non-production native oracle must fail closed")
                .contains("native core feature lane mismatch")
        );

        let mut missing_food = build_parity_fixture();
        missing_food.cases[0].checkpoints[0].food_digest.clear();
        assert!(
            validate_parity_fixture(&missing_food)
                .expect_err("missing internal food-state evidence must fail closed")
                .contains("empty food digest")
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn committed_native_parity_fixture_matches_fresh_generation() {
        let committed: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/native_parity_v2.postcard"
        ));
        let decoded: ParityFixtureV2 =
            postcard::from_bytes(committed).expect("decode committed native fixture");
        validate_parity_fixture(&decoded)
            .expect("committed native fixture must satisfy the full fixture contract");

        let regenerated =
            to_allocvec(&build_parity_fixture()).expect("encode freshly generated fixture");
        assert!(
            committed == regenerated.as_slice(),
            "committed native parity fixture is stale (committed {} bytes, regenerated {} bytes); \
             regenerate it deliberately with the guarded native_parity_fixture_generator",
            committed.len(),
            regenerated.len()
        );
    }

    /// Regenerate the committed cross-architecture fixture. NATIVE ONLY. Legitimate
    /// only after an INTENTIONAL semantic change, regenerated in the same commit,
    /// with the digest-change rationale in the commit message (same discipline as a
    /// characterization re-pin). Through the repo's DSR lane, the underlying
    /// command is:
    ///
    /// ```text
    /// SCRIPTBOTS_WEB_WRITE_PARITY_FIXTURE=1 \
    ///   cargo test -p scriptbots-web --lib \
    ///   tests::native_parity_fixture_generator -- --exact --ignored
    /// ```
    ///
    /// Set `SCRIPTBOTS_WEB_PARITY_FIXTURE_OUTPUT` to stage a candidate at a
    /// new path for comparison before updating the committed fixture.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "fixture writer; run explicitly with SCRIPTBOTS_WEB_WRITE_PARITY_FIXTURE=1"]
    fn native_parity_fixture_generator() {
        assert_eq!(
            std::env::var("SCRIPTBOTS_WEB_WRITE_PARITY_FIXTURE").as_deref(),
            Ok("1"),
            "fixture generation requires SCRIPTBOTS_WEB_WRITE_PARITY_FIXTURE=1"
        );
        // Determinism proof before anything is written: two independent builds of
        // the fixture must be byte-identical, or the fixture would encode luck.
        let first_fixture = build_parity_fixture();
        validate_parity_fixture(&first_fixture).expect("generated fixture must validate");
        let first = to_allocvec(&first_fixture).expect("encode fixture");
        let second_fixture = build_parity_fixture();
        validate_parity_fixture(&second_fixture)
            .expect("independently generated fixture must validate");
        let second = to_allocvec(&second_fixture).expect("encode fixture again");
        assert_eq!(
            first, second,
            "fixture generation is not deterministic; refusing to write"
        );
        let path = std::env::var_os("SCRIPTBOTS_WEB_PARITY_FIXTURE_OUTPUT").map_or_else(
            || {
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/native_parity_v2.postcard");
                std::fs::create_dir_all(path.parent().expect("fixture parent"))
                    .expect("create fixture directory");
                std::fs::write(&path, &first).expect("write fixture");
                path
            },
            |output| {
                let path = std::path::PathBuf::from(output);
                let mut file =
                    std::fs::File::create_new(&path).expect("reserve fresh fixture path");
                std::io::Write::write_all(&mut file, &first).expect("write staged fixture");
                path
            },
        );
        eprintln!(
            "wrote {} ({} bytes, schema {PARITY_FIXTURE_SCHEMA})",
            path.display(),
            first.len()
        );
    }

    /// TRUE cross-architecture parity: wasm-computed snapshots against the committed
    /// NATIVE-generated fixture. The authoritative browser lane enables the
    /// `native-parity-fixture` feature explicitly; ordinary library builds do not
    /// carry test-only fixture bytes. If a genuine libm divergence appears, the
    /// deliverable is a documented per-field tolerance policy recorded in the
    /// fixture header — not a silent loosening.
    #[cfg(all(target_arch = "wasm32", feature = "native-parity-fixture"))]
    #[wasm_bindgen_test]
    fn wasm_matches_committed_native_fixture() {
        let bytes: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/native_parity_v2.postcard"
        ));
        let fixture: ParityFixtureV2 =
            postcard::from_bytes(bytes).expect("decode committed native fixture");
        validate_parity_fixture(&fixture)
            .expect("committed native parity fixture must satisfy the full contract");
        let wasm_build = CoreBuildIdentityV0::current();
        assert_eq!(
            wasm_build.target_arch, "wasm32",
            "the fixture consumer must execute in a real wasm32 runtime: {wasm_build:?}"
        );
        assert!(
            !wasm_build.parallel && !wasm_build.simd_wide,
            "the wasm fixture consumer must exercise core's scalar, single-thread path: \
             {wasm_build:?}"
        );
        let cases = parity_cases();

        for (case, fixed) in cases.into_iter().zip(fixture.cases.iter()) {
            let spec = parity_spec(case);
            let config_hash = parity_config_hash(&spec.config());
            let mut sim = Simulation::new(spec).expect("wasm parity simulation");
            let mut current_tick = 0_u32;
            for checkpoint in &fixed.checkpoints {
                let steps = checkpoint
                    .tick
                    .checked_sub(current_tick)
                    .expect("validated parity checkpoints are strictly increasing");
                let snapshot = sim
                    .tick(steps)
                    .expect("wasm parity simulation should accept each step");
                #[cfg(feature = "native-parity-fault-injection")]
                let snapshot = {
                    let mut perturbed = snapshot;
                    if checkpoint.tick == PARITY_CHECKPOINT_TICKS[0] {
                        // Anchor the negative control to the native value so a
                        // pre-existing cross-runtime divergence cannot mask the
                        // deliberate two-tolerance perturbation.
                        let expected = checkpoint.snapshot.agents[0].position[0];
                        let tolerance = parity_float_tolerance("position.x", expected, expected);
                        perturbed.agents[0].position[0] = expected + tolerance * 2.0;
                    }
                    perturbed
                };
                current_tick = checkpoint.tick;
                let parity = compare_snapshots(
                    config_hash,
                    checkpoint.tick,
                    &checkpoint.snapshot,
                    &snapshot,
                );
                assert!(
                    parity.is_ok(),
                    "NATIVE-vs-WASM divergence (seed {}): {parity:?}",
                    case.seed
                );
                let wasm_food_digest = sim
                    .core
                    .world()
                    .world_digest_v1()
                    .expect("wasm parity world must expose a valid scientific digest")
                    .food;
                assert_eq!(
                    checkpoint.food_digest, wasm_food_digest,
                    "NATIVE-vs-WASM divergence at tick {} field `food_digest` \
                     expected {}, actual {}, config_hash={config_hash:#018x}",
                    checkpoint.tick, checkpoint.food_digest, wasm_food_digest
                );
            }
        }
    }

    fn make_test_permalink(scenario_id: &str, seed: u64, knob_diff: Vec<(String, f64)>) -> String {
        scriptbots_core::gallery::create_gallery_permalink(scenario_id, seed, knob_diff)
            .expect("create test permalink")
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn fixture_link_init_from_permalink_and_ticks() {
        let link_str = make_test_permalink("meadow", 42, vec![("food_max".to_string(), 0.6)]);
        let handle = init_from_permalink(&link_str).expect("initialize from valid permalink");
        let snap = handle.tick_snapshot(100).expect("tick 100 times");
        assert_eq!(snap.tick, 100);
        assert!(
            snap.summary.agent_count >= 1,
            "world must have active agents"
        );
        assert!(snap.summary.total_energy > 0.0);
        assert!(snap.summary.average_health > 0.0);
        let current_link = handle.permalink_of().expect("permalink_of");
        assert_eq!(current_link, link_str);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn fork_and_permalink_diff_single_and_chained() {
        let root_str = make_test_permalink("meadow", 42, vec![]);
        let handle = init_from_permalink(&root_str).expect("init root");

        // Fork 1: patch exactly one knob
        let child1_str = handle
            .fork_patch(&[("food_growth_rate".to_string(), 0.05)])
            .expect("fork child 1");
        assert_ne!(child1_str, root_str);

        // Assert root world was not mutated
        assert_eq!(handle.permalink_of().unwrap(), root_str);

        // Decode child1 diff
        let diff1 = permalink_diff_rows(&child1_str).expect("permalink diff child 1");
        assert_eq!(diff1.len(), 1);
        assert_eq!(diff1[0].knob, "food_growth_rate");
        assert!((diff1[0].parent_value - 0.01).abs() < 1e-6);
        assert_eq!(diff1[0].this_value, 0.05);

        // Fork 2 (fork of fork): patch a second knob
        let handle2 = init_from_permalink(&child1_str).expect("init child 1");
        let child2_str = handle2
            .fork_patch(&[("population_minimum".to_string(), 32.0)])
            .expect("fork child 2");

        // Assert child2 diff has exactly 2 rows in stable sorted knob order
        let diff2 = permalink_diff_rows(&child2_str).expect("permalink diff child 2");
        assert_eq!(diff2.len(), 2);
        assert_eq!(diff2[0].knob, "food_growth_rate");
        assert_eq!(diff2[0].this_value, 0.05);
        assert_eq!(diff2[1].knob, "population_minimum");
        assert_eq!(diff2[1].parent_value, 24.0);
        assert_eq!(diff2[1].this_value, 32.0);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn reconstruction_parity_native_and_wasm() {
        let link_str = make_test_permalink(
            "meadow",
            20_260_717,
            vec![
                ("food_growth_rate".to_string(), 0.02),
                ("population_minimum".to_string(), 30.0),
            ],
        );
        let link = Permalink::from_url_string(&link_str).expect("decode permalink");
        let native_config = reconstruct_config_from_permalink(&link).expect("native reconstruct");
        let native_json = serde_json::to_value(&native_config).expect("serialize native config");

        let wasm_handle = init_from_permalink(&link_str).expect("wasm init");
        let wasm_sim = wasm_handle.inner.borrow();
        let wasm_config = wasm_sim.spec.config();
        let wasm_json = serde_json::to_value(&wasm_config).expect("serialize wasm config");

        assert_eq!(
            native_json, wasm_json,
            "native and wasm config trees must match exactly"
        );
        let native_digest = config_digest_with_diff(&native_json, &[]);
        let wasm_digest = config_digest_with_diff(&wasm_json, &[]);
        assert_eq!(
            native_digest, wasm_digest,
            "config digests must match bit-for-bit"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn negative_build_mismatch_surfaced_and_still_runs() {
        let mut permalink = Permalink {
            scenario_id: "meadow".to_string(),
            seed: 42,
            knob_diff: vec![("food_max".to_string(), 0.6)],
            config_digest: 0,
            build: BuildLink {
                toolchain_digest: 0x1111,
                lockfile_digest: 0x2222,
                core_digest: 0x3333, // deliberate mismatch
            },
        };
        let base = base_config_for_scenario("meadow");
        let base_json = serde_json::to_value(&base).unwrap();
        permalink.config_digest = config_digest_with_diff(&base_json, &permalink.knob_diff);
        let link_str = permalink.to_url_string();

        // Check build match reports mismatch
        let match_res = check_build_match_identity(&link_str).expect("check_build_match");
        assert_eq!(match_res.status, "mismatch");

        // Assert that simulation still initializes and runs without panic
        let handle = init_from_permalink(&link_str).expect("init despite mismatch");
        let snap = handle.tick_snapshot(5).expect("step world");
        assert_eq!(snap.tick, 5);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn negative_fuzz_corpus_rejected_and_instance_not_poisoned() {
        let bad_cases = vec![
            "",
            "invalid_prefix",
            "sbw1.bad_base64!!!",
            "sbw1.",
            "sbw1.AAAA",
            "sbw1.c2J3MQEAAAAAAAAAAAAAAAAAAAAA", // truncated payload
        ];

        for bad in bad_cases {
            let res = init_from_permalink(bad);
            assert!(res.is_err(), "bad input '{bad}' must be rejected");
        }

        // Prove the SAME instance is not poisoned: subsequent valid init succeeds
        let valid_link = make_test_permalink("meadow", 42, vec![]);
        let handle =
            init_from_permalink(&valid_link).expect("subsequent init_from_permalink must succeed");
        let snap = handle
            .tick_snapshot(2)
            .expect("subsequent tick must succeed");
        assert_eq!(snap.tick, 2);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn negative_unknown_knob_rejected_no_silent_repair() {
        let mut permalink = Permalink {
            scenario_id: "meadow".to_string(),
            seed: 42,
            knob_diff: vec![("completely_unknown_knob_xyz".to_string(), 123.0)],
            config_digest: 0,
            build: canonical_build_link(),
        };
        let base = base_config_for_scenario("meadow");
        let base_json = serde_json::to_value(&base).unwrap();
        permalink.config_digest = config_digest_with_diff(&base_json, &permalink.knob_diff);
        let link_str = permalink.to_url_string();

        let res = init_from_permalink(&link_str);
        assert!(res.is_err(), "unknown knob must fail init_from_permalink");

        let err = reconstruct_config_from_permalink(&permalink)
            .expect_err("reconstruct must reject unknown knob");
        assert!(
            err.contains("completely_unknown_knob_xyz") || err.contains("unknown knob"),
            "error message must name the unknown knob: {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn web_terrain_surface_srgb_derives_full_field_colors() {
        let cold = evaluate_terrain_surface_srgb(3, 0.5, 0.2, 0.05, 0.1, 0.0, 0.5, 1.0);
        let hot = evaluate_terrain_surface_srgb(3, 0.5, 0.2, 0.95, 0.1, 0.0, 0.5, 1.0);
        let lush = evaluate_terrain_surface_srgb(3, 0.5, 0.95, 0.5, 0.1, 0.0, 0.5, 1.0);
        let arid = evaluate_terrain_surface_srgb(3, 0.5, 0.05, 0.5, 0.1, 0.0, 0.5, 1.0);

        assert_eq!(cold.len(), 3);
        assert_eq!(hot.len(), 3);
        assert_ne!(
            cold, hot,
            "web terrain evaluation must distinguish cold vs hot"
        );
        assert_ne!(
            lush, arid,
            "web terrain evaluation must distinguish lush vs arid"
        );
    }
}

#[cfg(test)]
mod narrative_tests {
    use super::*;
    use scriptbots_core::narrative::{EVENT_RECORD_SCHEMA_VERSION, EventKind, EventRecord};
    use scriptbots_core::{Intervention, Region, Tick};
    use scriptbots_runtime::remote::REMOTE_MAX_EVENTS;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    fn narrative_simulation() -> Simulation {
        Simulation::new(SimSpec::new(
            ScriptBotsConfig {
                world_width: 160,
                world_height: 160,
                food_cell_size: 40,
                closed: true,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                temperature_discomfort_rate: 0.0,
                aging_health_decay_rate: 0.0,
                spike_damage: 0.0,
                spike_energy_cost: 0.0,
                reproduction_energy_threshold: f32::MAX,
                narrative_interval: 8,
                narrative_capacity: 8,
                history_capacity: 128,
                persistence_interval: 0,
                ..ScriptBotsConfig::default()
            },
            12,
            Some(291),
            SnapshotFormat::Json,
            SeedStrategy::None,
            Some(BrainPreset::Mlp),
        ))
        .expect("small real browser owner")
    }

    fn events(frame: &RemoteFrame) -> &RemoteEventPage {
        let RemoteFramePayload::Events(page) = &frame.payload else {
            panic!("narrative reads must return events")
        };
        page
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn local_narrative_reads_real_extinction_without_changing_owner_or_continuation() {
        let mut simulation = narrative_simulation();
        simulation.tick(96).unwrap();
        assert_eq!(simulation.snapshot().agents.len(), 12);
        simulation
            .apply_command(HostCommand::Intervention(Box::new(
                scriptbots_core::interventions::InterventionCommand::new(
                    Intervention::Meteor {
                        region: Region::All,
                        lethality: 10.0,
                        scorch: 0.0,
                    },
                    scriptbots_core::interventions::InterventionSurface::Script,
                    "narrative test",
                ),
            )))
            .unwrap();
        simulation.tick(8).unwrap();
        assert_eq!(
            simulation.snapshot().agents,
            [] as [scriptbots_core::DynamicAgentSnapshot; 0]
        );
        simulation.set_speed(0.0).unwrap();
        let before_bytes = simulation.checkpoint().unwrap();
        let before_digest = simulation.core.scientific_digest_v1().unwrap();
        let snapshot = simulation.core.latest_snapshot();
        let session = snapshot.session_id.get().to_string();
        let frame = browser_narrative_page(&snapshot, "0", &session).unwrap();
        assert_eq!(frame.identity, RemoteFrameIdentity::from(snapshot.as_ref()));
        let page = events(&frame);
        let extinction = page
            .events
            .iter()
            .find(|event| event.record.kind == EventKind::Extinction)
            .expect("real owner must narrate the intervention's extinction");
        assert_eq!(extinction.record.tick, 97);
        assert_eq!(extinction.record.human_text, "population reached zero");
        assert_eq!(extinction.record.before, 12.0);
        assert_eq!(extinction.record.after, 0.0);
        assert_eq!(page.events.len(), snapshot.narrative_events.len());
        let repeated = browser_narrative_page(&snapshot, "0", &session).unwrap();
        assert_eq!(frame, repeated);
        let cursor = page.latest_event.to_string();
        let empty = browser_narrative_page(&snapshot, &cursor, &session).unwrap();
        assert_eq!(
            events(&empty).events,
            [] as [scriptbots_runtime::remote::RemoteSequencedEvent; 0]
        );
        assert_eq!(events(&empty).after_event, page.latest_event);
        assert_eq!(
            simulation.core.scientific_digest_v1().unwrap(),
            before_digest
        );
        assert_eq!(
            simulation.core.latest_snapshot().revisions,
            snapshot.revisions
        );
        assert_eq!(
            simulation.core.latest_snapshot().playback,
            snapshot.playback
        );
        assert_eq!(simulation.checkpoint().unwrap(), before_bytes);
        let restored = Simulation::from_checkpoint(&before_bytes).unwrap();
        let resumed = browser_narrative_page(&restored.core.latest_snapshot(), "0", &session)
            .expect("continuation retains canonical narrative history and session");
        assert_eq!(events(&resumed), page);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn local_narrative_pages_bound_rows_and_preserve_large_ordinals_and_gaps() {
        let simulation = narrative_simulation();
        let mut snapshot = simulation.core.latest_snapshot().as_ref().clone();
        let dropped = (1_u64 << 53) + 11;
        snapshot.narrative_dropped_events = dropped;
        snapshot.narrative_events = Arc::new(vec![
            EventRecord {
                schema_version: EVENT_RECORD_SCHEMA_VERSION,
                tick: Tick(0),
                kind: EventKind::PopulationBoom,
                severity: 0.5,
                magnitude: 5.0,
                window: (0, 0),
                metric: "population".to_owned(),
                before: 1.0,
                after: 6.0,
                score: 0.75,
                subject: None,
                human_text: "population increased".to_owned(),
            };
            REMOTE_MAX_EVENTS + 1
        ]);
        let session = snapshot.session_id.get().to_string();
        let first = browser_narrative_page(&snapshot, "0", &session).unwrap();
        let page = events(&first);
        assert_eq!(page.events.len(), REMOTE_MAX_EVENTS);
        let gap = page.gap.unwrap();
        assert_eq!((gap.first_missing, gap.last_missing), (1, dropped));
        assert_eq!(page.events[0].sequence, dropped + 1);
        let cursor = page.events.last().unwrap().sequence;
        let second = browser_narrative_page(&snapshot, &cursor.to_string(), &session).unwrap();
        assert!(events(&second).gap.is_none());
        assert_eq!(events(&second).events.len(), 1);
        assert_eq!(events(&second).events[0].sequence, cursor + 1);
        assert_eq!(events(&second).latest_event, cursor + 1);
        let json = serde_json::to_value(BrowserRemoteFrame::from(&first)).unwrap();
        assert_eq!(json["payload"]["gap"]["lastMissing"], dropped.to_string());
        assert_eq!(
            json["payload"]["events"][0]["sequence"],
            (dropped + 1).to_string()
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn local_narrative_refuses_foreign_future_noncanonical_and_exhausted_cursors() {
        let mut simulation = narrative_simulation();
        let snapshot = simulation.core.latest_snapshot();
        let session = snapshot.session_id.get().to_string();
        for cursor in ["1", "01", "-1", "", "18446744073709551616"] {
            assert!(browser_narrative_page(&snapshot, cursor, &session).is_err());
        }
        for identity in ["", "01", "-1", "340282366920938463463374607431768211456"] {
            assert!(browser_narrative_page(&snapshot, "0", identity).is_err());
        }
        simulation.reset(Some(291)).unwrap();
        assert!(browser_narrative_page(&simulation.core.latest_snapshot(), "0", &session).is_err());
        let mut exhausted = snapshot.as_ref().clone();
        exhausted.narrative_dropped_events = u64::MAX;
        assert!(browser_narrative_page(&exhausted, "0", &session).is_err());
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn local_narrative_binding_returns_the_canonical_browser_event_shape() {
        let simulation = narrative_simulation();
        let session = simulation
            .core
            .latest_snapshot()
            .session_id
            .get()
            .to_string();
        let handle = SimHandle {
            inner: Rc::new(RefCell::new(simulation)),
        };
        let page = handle.narrative_page_js("0", &session).unwrap();
        let get = |object: &JsValue, key: &str| {
            js_sys::Reflect::get(object, &JsValue::from_str(key)).unwrap()
        };
        assert_eq!(get(&page, "kind").as_string().as_deref(), Some("events"));
        assert_eq!(
            get(&get(&page, "identity"), "sessionId").as_string(),
            Some(session)
        );
        let payload = get(&page, "payload");
        assert_eq!(
            get(&payload, "afterEvent").as_string().as_deref(),
            Some("0")
        );
        assert!(get(&payload, "gap").is_null());
        assert_eq!(js_sys::Array::from(&get(&payload, "events")).length(), 0);
    }
}

/// Evaluate full-field terrain surface sRGB in the WASM target (bd-2z0.14.1.2.4).
#[allow(
    clippy::too_many_arguments,
    reason = "a wasm_bindgen export takes the terrain inputs as flat scalars so JavaScript can call it without constructing a struct"
)]
#[wasm_bindgen]
#[must_use]
pub fn evaluate_terrain_surface_srgb(
    kind: u8,
    elevation: f32,
    moisture: f32,
    temperature: f32,
    slope: f32,
    water_depth: f32,
    accent: f32,
    daylight: f32,
) -> Vec<f32> {
    let terrain_kind = match kind {
        0 => scriptbots_core::TerrainKind::DeepWater,
        1 => scriptbots_core::TerrainKind::ShallowWater,
        2 => scriptbots_core::TerrainKind::Sand,
        3 => scriptbots_core::TerrainKind::Grass,
        4 => scriptbots_core::TerrainKind::Bloom,
        _ => scriptbots_core::TerrainKind::Rock,
    };
    let input = scriptbots_core::visual::SplatInput::new(
        terrain_kind,
        elevation,
        moisture,
        temperature,
        slope,
        water_depth,
    );
    let splat = scriptbots_core::visual::splat_tile(&input);
    let srgb = scriptbots_core::visual::terrain_surface_srgb(
        &scriptbots_core::visual::TerrainSurfaceInput {
            splat_weights: splat.weights,
            moisture,
            elevation,
            slope,
            accent,
            daylight,
            accessibility: scriptbots_core::AccessibilityPalette::Natural,
            temperature,
        },
    );
    srgb.to_vec()
}
