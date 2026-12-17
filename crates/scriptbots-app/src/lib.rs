//! Shared application plumbing for ScriptBots control surfaces.
#![doc = include_str!("../../../docs/ARCHITECTURE.md")]
#![cfg_attr(windows, feature(windows_by_handle))]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use scriptbots_core::{
    AgentRngCounterStateV1, CharacterizationDigestV0, CharacterizationError, CoreBuildIdentityV0,
    PersistenceAdmissionSession, ScriptBotsConfig, TickEvents, WorldDigestV1,
    WorldDigestV1ContractError, WorldState,
    rng_domains::{AgentSubstreamProtocolError, AgentSubstreamProtocolV1, DomainStreamsCheckpoint},
    world_counters_digest_v1,
};
use scriptbots_runtime::RunId;
pub use scriptbots_storage::STORAGE_SIDECAR_SUFFIXES;
use scriptbots_storage::{AnalyticsSnapshotProvider, RunManifestRecord};
pub use scriptbots_world_gfx::{
    SenseBackendId, SenseDeterminism, SenseGateEvidenceV0, SensePolicyV0,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type SharedWorld = Arc<Mutex<WorldState>>;
pub type SharedAnalytics = AnalyticsSnapshotProvider;

pub mod archipelago_report;
pub mod brains;
pub mod branch_study;
pub mod economy_audit;
pub mod experiment_runner;
pub mod host_thread;
pub mod lab_assistant;
pub mod montage;
pub mod persisted_replay;
pub mod render_audio;
pub mod tournament;

pub use archipelago_report::{ReportArchipelagoArgs, run_archipelago_report};
pub use branch_study::{
    BranchEffectSize, BranchOutcomeReport, BranchStudyError, BranchStudyOrchestrator,
    BranchStudyPlan, BranchStudyReport, BranchTickSample, CooperationParams, ExtinctionMeasure,
    FirstDivergence, HysteresisMeasure, RecoveryMeasure, StudyBranchSpec, StudyIntervention,
};
pub use render_audio::{
    AUDIO_RENDER_LOG_TARGET, RenderAudioArgs, RenderAudioError, render_soundtrack_for_frames,
    render_soundtrack_for_range, run_audio_impact_gate, run_render_audio_subcommand,
};

#[cfg(feature = "neuro")]
pub use brains::validated_neuroflow_config;
pub use brains::{
    BrainPreset, InstalledBrains, create_brain_registry, create_brain_registry_for_config,
    install_brains,
};

// The manifest schema tags are defined once, in `scriptbots-storage`, and re-exported here
// (`bd-k0wj`). Each crate previously declared its own copy, and they diverged: `ff937dec6`
// bumped the bootstrap tag here to v3.6 while storage kept validating v3.5, so this crate
// emitted manifests storage refused. The writer and the reader of a wire contract cannot
// hold separate constants for it.
pub use scriptbots_storage::{RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA, RUN_MANIFEST_V3_SCHEMA};
/// Schema identifier for a sequence of V2 world characterization points.
pub const CHARACTERIZATION_TRACE_V2_SCHEMA: &str = "scriptbots.characterization-trace.v2";
/// Safety bound for the temporary characterization runner.
pub const MAX_CHARACTERIZATION_TICKS_V2: u64 = 256;
/// Maximum UTF-8 byte length for an experiment or variant identifier.
pub const MAX_RUN_IDENTITY_ID_BYTES: usize = 128;
/// Maximum UTF-8 byte length for the explicit live-run policy identifier.
pub const MAX_LIVE_RUN_POLICY_BYTES: usize = 256;
/// Maximum UTF-8 byte length for the stable scenario identifier stored by FrankenSQLite.
pub const MAX_SCENARIO_ID_BYTES: usize = 512;
const CARGO_LOCK_BYTES: &[u8] = include_bytes!("../../../Cargo.lock");
const RUST_TOOLCHAIN_BYTES: &[u8] = include_bytes!("../../../rust-toolchain.toml");
const RUST_TOOLCHAIN_TEXT: &str = include_str!("../../../rust-toolchain.toml");
const CARGO_BUILD_RUSTC_VV: &str = include_str!(concat!(env!("OUT_DIR"), "/rustc-vv.txt"));

/// Build identity V0 embedded in the V3 run manifest and characterization trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildProvenanceV0 {
    pub package_name: String,
    pub package_version: String,
    pub source_revision: Option<String>,
    pub source_branch: Option<String>,
    pub source_tree_clean: Option<bool>,
    pub source_status_digest: Option<String>,
    pub source_diff_digest: Option<String>,
    pub declared_toolchain: String,
    pub compiler_toolchain: Option<String>,
    pub rustc_vv: Option<String>,
    /// Cargo's executable target, distinct from the compiler's host platform.
    pub target_triple: Option<String>,
    pub toolchain_file_digest: String,
    pub lockfile_digest: String,
    pub compiled_features: Vec<String>,
    pub core: CoreBuildIdentityV0,
    pub rustflags: Option<String>,
    pub rayon_num_threads: Option<String>,
    pub scriptbots_max_threads: Option<String>,
    pub provenance_complete: bool,
    pub warnings: Vec<String>,
}

/// The mutable runtime environment values provenance records, pinned at launch.
///
/// Startup legitimately mutates the process environment after resolving the thread
/// policy — it is still the only channel to the Rayon pool builder (the bd-3p7i
/// "env-as-IPC" disease note; the value-passing cure belongs to the `HostCore`
/// config lane). Capturing at manifest time therefore recorded OUR OWN write as the
/// user's environment: export 16, pass `--threads 4`, and the capture said "4" — wrong
/// about the one fact it purports to record. The snapshot is pinned by the first
/// caller, which is the binary's first statement, so the record is what the USER
/// launched with rather than what startup smeared over it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchEnvironmentV0 {
    /// `RAYON_NUM_THREADS` exactly as the process was launched.
    pub rayon_num_threads: Option<String>,
    /// `SCRIPTBOTS_MAX_THREADS` exactly as the process was launched.
    pub scriptbots_max_threads: Option<String>,
}

static LAUNCH_ENVIRONMENT: OnceLock<LaunchEnvironmentV0> = OnceLock::new();

impl LaunchEnvironmentV0 {
    /// Pin — or return the already pinned — launch environment snapshot.
    ///
    /// Call before any startup code mutates the process environment; every later call
    /// gets the pinned snapshot regardless of what has been written since.
    #[must_use]
    pub fn pin() -> &'static Self {
        LAUNCH_ENVIRONMENT.get_or_init(|| Self {
            rayon_num_threads: std::env::var("RAYON_NUM_THREADS").ok(),
            scriptbots_max_threads: std::env::var("SCRIPTBOTS_MAX_THREADS").ok(),
        })
    }
}

impl BuildProvenanceV0 {
    /// Capture provenance embedded in the current `scriptbots-app` build.
    ///
    /// Reproducible builds must embed `SCRIPTBOTS_SOURCE_REVISION` (or RCH's build-time
    /// plain hexadecimal `RCH_BUILD_SOURCE` commit stamp when no explicit ScriptBots
    /// revision is supplied),
    /// `SCRIPTBOTS_SOURCE_TREE_CLEAN=true`, `SCRIPTBOTS_SOURCE_STATUS_DIGEST`,
    /// `SCRIPTBOTS_SOURCE_DIFF_DIGEST` while invoking Cargo. Cargo's build script observes the
    /// full selected compiler identity; an explicit reviewed `SCRIPTBOTS_RUSTC_VV` takes
    /// precedence. These are deliberately compile-time inputs: a shipped binary
    /// must never describe the caller's
    /// current directory, current Git checkout, or currently installed compiler as the source of
    /// the already-built executable. Missing values remain visibly unknown; provenance is never
    /// fabricated. The two runtime environment fields come from the pinned
    /// [`LaunchEnvironmentV0`], never from a live read that startup may have overwritten.
    #[must_use]
    pub fn current() -> Self {
        let launch_environment = LaunchEnvironmentV0::pin();
        let source_revision = embedded_source_revision(
            option_env!("SCRIPTBOTS_SOURCE_REVISION"),
            option_env!("RCH_BUILD_SOURCE"),
        );
        let source_branch = compile_time_text(option_env!("SCRIPTBOTS_SOURCE_BRANCH"));
        let source_tree_clean =
            option_env!("SCRIPTBOTS_SOURCE_TREE_CLEAN").and_then(parse_compile_time_bool);
        let source_status_digest =
            compile_time_text(option_env!("SCRIPTBOTS_SOURCE_STATUS_DIGEST"));
        let source_diff_digest = compile_time_text(option_env!("SCRIPTBOTS_SOURCE_DIFF_DIGEST"));
        let compiler_toolchain = compile_time_text(option_env!("RUSTUP_TOOLCHAIN"));
        let rustc_vv = compile_time_text(option_env!("SCRIPTBOTS_RUSTC_VV"))
            .or_else(|| compile_time_text(Some(CARGO_BUILD_RUSTC_VV)));

        let mut compiled_features = Vec::new();
        for (enabled, name) in [
            (cfg!(feature = "bevy_render"), "bevy_render"),
            (cfg!(feature = "brain-ft"), "brain-ft"),
            (cfg!(feature = "fast-alloc"), "fast-alloc"),
            (cfg!(feature = "gui"), "gui"),
            (cfg!(feature = "llm-anthropic"), "llm-anthropic"),
            (cfg!(feature = "ml"), "ml"),
            (cfg!(feature = "neuro"), "neuro"),
        ] {
            if enabled {
                compiled_features.push(name.to_owned());
            }
        }
        compiled_features.sort_unstable();

        let mut warnings = Vec::new();
        if source_revision.is_none() {
            warnings.push("source revision is unavailable".to_owned());
        }
        match source_tree_clean {
            Some(true) => {}
            Some(false) => warnings.push("source tree is dirty".to_owned()),
            None => warnings.push("source tree cleanliness is unavailable".to_owned()),
        }
        if source_status_digest.is_none() {
            warnings.push("source status digest is unavailable".to_owned());
        }
        if source_diff_digest.is_none() {
            warnings.push("source diff digest is unavailable".to_owned());
        }
        if rustc_vv.is_none() {
            warnings.push("build-time rustc -Vv output is unavailable".to_owned());
        }
        let mut provenance = Self {
            package_name: env!("CARGO_PKG_NAME").to_owned(),
            package_version: env!("CARGO_PKG_VERSION").to_owned(),
            source_revision,
            source_branch,
            source_tree_clean,
            source_status_digest,
            source_diff_digest,
            declared_toolchain: tracked_toolchain_spec(),
            compiler_toolchain,
            rustc_vv,
            target_triple: Some(env!("SCRIPTBOTS_COMPILE_TARGET").to_owned()),
            toolchain_file_digest: manifest_digest("rust-toolchain.toml", RUST_TOOLCHAIN_BYTES),
            lockfile_digest: manifest_digest("Cargo.lock", CARGO_LOCK_BYTES),
            compiled_features,
            core: CoreBuildIdentityV0::current(),
            rustflags: option_env!("RUSTFLAGS").map(str::to_owned),
            rayon_num_threads: launch_environment.rayon_num_threads.clone(),
            scriptbots_max_threads: launch_environment.scriptbots_max_threads.clone(),
            provenance_complete: false,
            warnings,
        };
        provenance.provenance_complete = provenance.derived_provenance_complete();
        provenance
    }

    /// Recompute whether every build/source field required for a reproducibility claim exists.
    ///
    /// The serialized boolean is retained so readers can filter without reimplementing this
    /// contract, but constructors and storage projection verify that it equals this derivation.
    #[must_use]
    pub fn derived_provenance_complete(&self) -> bool {
        self.source_revision
            .as_deref()
            .is_some_and(is_nonblank_text)
            && self.source_tree_clean == Some(true)
            && self
                .source_status_digest
                .as_deref()
                .is_some_and(is_nonblank_text)
            && self
                .source_diff_digest
                .as_deref()
                .is_some_and(is_nonblank_text)
            && self.rustc_vv.as_deref().is_some_and(is_nonblank_text)
            && self.target_triple.as_deref().is_some_and(is_nonblank_text)
            && is_nonblank_text(&self.declared_toolchain)
            && is_nonblank_text(&self.toolchain_file_digest)
            && is_nonblank_text(&self.lockfile_digest)
    }

    /// Whether another executable may append science under this build's run identity.
    ///
    /// Both sides must carry complete clean-source provenance. Equal missing fields or
    /// a dirty-tree status/diff digest cannot identify untracked source contents. The
    /// launch environment and observed Rayon pool size are the only excluded fields:
    /// thread-count variation is supported within the same compilation lane.
    #[must_use]
    pub fn permits_same_run_continuation(&self, candidate: &Self) -> bool {
        if !self.provenance_complete
            || !candidate.provenance_complete
            || !self.derived_provenance_complete()
            || !candidate.derived_provenance_complete()
        {
            return false;
        }
        let mut expected = candidate.clone();
        expected
            .rayon_num_threads
            .clone_from(&self.rayon_num_threads);
        expected
            .scriptbots_max_threads
            .clone_from(&self.scriptbots_max_threads);
        expected.core.rayon_threads = self.core.rayon_threads;
        self == &expected
    }
}

/// Temporary identity for the scenario construction used by a V0 characterization run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScenarioIdentityV0 {
    pub id: String,
    pub schema_version: u16,
    pub ordered_config_layer_digests: Vec<String>,
    pub population_recipe: String,
    pub bootstrap_ticks: u64,
    /// Tick-scheduled interventions this run replays at exact boundaries
    /// (empty for derived scenarios and plain config-layer runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<ScenarioInterventionV1>,
}

impl ScenarioIdentityV0 {
    #[must_use]
    pub fn caller_seeded(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            schema_version: 0,
            ordered_config_layer_digests: Vec::new(),
            population_recipe: "caller_seeded_world_v0".to_owned(),
            bootstrap_ticks: 0,
            interventions: Vec::new(),
        }
    }

    /// Append one configuration layer's content digest in application order.
    ///
    /// Each entry is prefixed with the layer kind's wire tag (`file:`, `environment:`,
    /// `cli:`), so a manifest can say not just WHAT the config was but WHICH KINDS of
    /// layer built it, in order. File layers digest their exact source bytes — those
    /// bytes ARE the layer — while the environment and CLI layers digest their
    /// canonical statement bytes.
    pub fn record_config_layer(&mut self, kind: precedence::ConfigLayerKind, bytes: &[u8]) {
        self.ordered_config_layer_digests.push(format!(
            "{}:{}",
            kind.wire_tag(),
            manifest_digest("config-layer-v0", bytes)
        ));
    }
}

/// Schema identifier for a versioned scenario document (`--scenario` files).
pub const SCENARIO_V1_SCHEMA: &str = "scriptbots.scenario.v1";
/// Current schema version accepted for scenario documents.
pub const SCENARIO_V1_VERSION: u16 = 1;
/// Maximum UTF-8 byte length for a scenario document's human description.
pub const MAX_SCENARIO_DESCRIPTION_BYTES: usize = 4_096;

/// Errors returned while loading or validating a versioned scenario document.
#[derive(Debug, Error)]
pub enum ScenarioError {
    /// The TOML/RON top level was not a table.
    #[error("scenario document must be a table at the top level")]
    NotATable,
    /// The schema tag did not match the only accepted v1 identifier.
    #[error("scenario schema must be \"{SCENARIO_V1_SCHEMA}\"; got {actual:?}")]
    WrongSchema {
        /// The schema string actually found.
        actual: String,
    },
    /// The schema version was not the one this binary understands.
    #[error("scenario schema_version must be {SCENARIO_V1_VERSION}; got {actual}")]
    WrongVersion {
        /// The version actually found.
        actual: u64,
    },
    /// The stable scenario identifier was empty or whitespace-only.
    #[error("scenario identity must not be empty")]
    EmptyId,
    /// The stable scenario identifier exceeded the durable storage boundary.
    #[error("scenario identity is {actual} bytes; maximum is {maximum}")]
    IdTooLong {
        /// Actual UTF-8 byte length.
        actual: usize,
        /// Maximum permitted UTF-8 byte length.
        maximum: usize,
    },
    /// The stable scenario identifier contained a control character.
    #[error("scenario identity must not contain control characters")]
    IdControlCharacter,
    /// The human description exceeded its bound.
    #[error("scenario description is {actual} bytes; maximum is {maximum}")]
    DescriptionTooLong {
        /// Actual UTF-8 byte length.
        actual: usize,
        /// Maximum permitted UTF-8 byte length.
        maximum: usize,
    },
    /// The configuration body was not an object.
    #[error("scenario config must be an object of configuration fields; got {actual}")]
    ConfigNotObject {
        /// JSON type name of the offending value.
        actual: &'static str,
    },
    /// The hypothesis text exceeded its bound.
    #[error("scenario hypothesis is {actual} bytes; maximum is {maximum}")]
    HypothesisTooLong {
        /// Actual UTF-8 byte length.
        actual: usize,
        /// Maximum permitted UTF-8 byte length.
        maximum: usize,
    },
    /// The validation envelope declared no horizon or a zero one.
    #[error("scenario envelope ticks must be positive; got {actual}")]
    EnvelopeZeroTicks {
        /// The declared horizon.
        actual: u64,
    },
    /// An intervention was scheduled beyond the envelope horizon.
    #[error("intervention at tick {tick} is beyond the envelope horizon {horizon}")]
    InterventionAfterHorizon {
        /// The intervention's scheduled tick.
        tick: u64,
        /// The envelope horizon.
        horizon: u64,
    },
    /// An intervention's `set` patch was not an object.
    #[error("intervention at tick {tick} must set an object patch; got {actual}")]
    InterventionNotObject {
        /// The intervention's scheduled tick.
        tick: u64,
        /// JSON type name of the offending value.
        actual: &'static str,
    },
    /// The document bytes did not parse as the declared format.
    #[error("failed to parse scenario document: {0}")]
    Parse(String),
}

/// A first-class, versioned scenario: a stable identifier, an explicit bootstrap
/// policy, and a configuration body, bound into the run manifest's
/// [`ScenarioIdentityV0`] so a run names exactly what it is.
///
/// The configuration body is deliberately opaque to this type: it flows through
/// the same layered resolution and finite/range validation as every other
/// configuration layer, so a scenario can never smuggle a value a `--config`
/// file could not carry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDocumentV1 {
    /// Must equal [`SCENARIO_V1_SCHEMA`].
    pub schema: String,
    /// Must equal [`SCENARIO_V1_VERSION`].
    pub schema_version: u16,
    /// Stable scenario identifier, persisted in the run manifest and storage.
    pub id: String,
    /// Optional human description (bounded, free text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Explicit pre-frontend warmup ticks; `None` means the run default (`0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_ticks: Option<u64>,
    /// Configuration fields, resolved exactly like one `--config` file layer.
    #[serde(default = "empty_scenario_config")]
    pub config: serde_json::Value,
    /// Cohort seed schedule: the seeds a validation harness runs to prove the story
    /// is not one attractive seed. Empty means "use the run's normal seed machinery".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<u64>,
    /// The intended phenomenon, in words a lab notebook can quote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis: Option<String>,
    /// Measurable success/failure envelope for cohort validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope: Option<ScenarioEnvelopeV1>,
    /// Tick-scheduled interventions (config patches applied at exact boundaries).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<ScenarioInterventionV1>,
}

/// Measurable success/failure bounds for one scenario's cohort validation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScenarioEnvelopeV1 {
    /// Validation horizon: the number of science ticks each cohort run executes.
    pub ticks: u64,
    /// Minimum final population (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_min: Option<u64>,
    /// Maximum final population (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_max: Option<u64>,
    /// Minimum total births across the run (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub births_min: Option<u64>,
    /// Minimum total deaths across the run (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deaths_min: Option<u64>,
    /// Minimum spike/combat events across the run (inclusive) — combat visibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spike_events_min: Option<u64>,
}

/// One tick-scheduled config patch: applied by the validation runner at the exact
/// completed-tick boundary, validated by the same finite/range machinery as any
/// configuration layer, and replayed identically on every rerun of the scenario.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioInterventionV1 {
    /// The completed-tick boundary at which the patch applies (0 = before tick 1).
    /// Patches at the same tick execute in document order.
    pub tick: u64,
    /// Config patch object (same semantics as a configuration layer body).
    #[schema(value_type = Object)]
    pub set: serde_json::Value,
}

// `serde_json::Value` equality is reflexive, so the marker is honest here and lets
// scenario identities keep their `Eq` contract.
impl Eq for ScenarioInterventionV1 {}

/// Default scenario configuration body: an empty object (never `null`).
fn empty_scenario_config() -> serde_json::Value {
    serde_json::json!({})
}

impl ScenarioDocumentV1 {
    /// Parse and validate a TOML scenario document.
    pub fn parse_toml(bytes: &[u8]) -> Result<Self, ScenarioError> {
        let text = std::str::from_utf8(bytes).map_err(|error| {
            ScenarioError::Parse(format!("document is not valid UTF-8: {error}"))
        })?;
        let value: toml::Value =
            toml::from_str(text).map_err(|error| ScenarioError::Parse(error.to_string()))?;
        if !value.is_table() {
            return Err(ScenarioError::NotATable);
        }
        let document: Self = value
            .try_into()
            .map_err(|error| ScenarioError::Parse(error.to_string()))?;
        document.validate()?;
        Ok(document)
    }

    /// Parse and validate a RON scenario document.
    pub fn parse_ron(bytes: &[u8]) -> Result<Self, ScenarioError> {
        let text = std::str::from_utf8(bytes).map_err(|error| {
            ScenarioError::Parse(format!("document is not valid UTF-8: {error}"))
        })?;
        let value: ron::Value =
            ron::from_str(text).map_err(|error| ScenarioError::Parse(error.to_string()))?;
        if !matches!(value, ron::Value::Map(_)) {
            return Err(ScenarioError::NotATable);
        }
        let document: Self = value
            .into_rust()
            .map_err(|error| ScenarioError::Parse(error.to_string()))?;
        document.validate()?;
        Ok(document)
    }

    /// Enforce the v1 contract: exact schema tag, exact version, identifier
    /// rules identical to the run manifest's scenario identity, and an object
    /// configuration body.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        if self.schema != SCENARIO_V1_SCHEMA {
            return Err(ScenarioError::WrongSchema {
                actual: self.schema.clone(),
            });
        }
        if self.schema_version != SCENARIO_V1_VERSION {
            return Err(ScenarioError::WrongVersion {
                actual: u64::from(self.schema_version),
            });
        }
        validate_scenario_document_id(&self.id)?;
        if let Some(description) = &self.description
            && description.len() > MAX_SCENARIO_DESCRIPTION_BYTES
        {
            return Err(ScenarioError::DescriptionTooLong {
                actual: description.len(),
                maximum: MAX_SCENARIO_DESCRIPTION_BYTES,
            });
        }
        if !self.config.is_object() {
            return Err(ScenarioError::ConfigNotObject {
                actual: json_type_name(&self.config),
            });
        }
        if let Some(hypothesis) = &self.hypothesis
            && hypothesis.len() > MAX_SCENARIO_DESCRIPTION_BYTES
        {
            return Err(ScenarioError::HypothesisTooLong {
                actual: hypothesis.len(),
                maximum: MAX_SCENARIO_DESCRIPTION_BYTES,
            });
        }
        if let Some(envelope) = &self.envelope
            && envelope.ticks == 0
        {
            return Err(ScenarioError::EnvelopeZeroTicks { actual: 0 });
        }
        for intervention in &self.interventions {
            if let Some(envelope) = &self.envelope
                && intervention.tick >= envelope.ticks
            {
                return Err(ScenarioError::InterventionAfterHorizon {
                    tick: intervention.tick,
                    horizon: envelope.ticks,
                });
            }
            if !intervention.set.is_object() {
                return Err(ScenarioError::InterventionNotObject {
                    tick: intervention.tick,
                    actual: json_type_name(&intervention.set),
                });
            }
        }
        Ok(())
    }

    /// Bind this document into the run's scenario identity. Configuration-layer
    /// digests accumulate separately through
    /// [`ScenarioIdentityV0::record_config_layer`]; the population recipe stays
    /// app-derived so the manifest never claims a seeding the binary did not
    /// perform.
    #[must_use]
    pub fn to_identity(&self) -> ScenarioIdentityV0 {
        let mut identity = ScenarioIdentityV0::caller_seeded(self.id.clone());
        identity.schema_version = self.schema_version;
        identity.bootstrap_ticks = self.bootstrap_ticks.unwrap_or(0);
        identity.interventions = self.interventions.clone();
        identity
    }
}

/// Validate a scenario document identifier with exactly the run manifest's rules.
fn validate_scenario_document_id(value: &str) -> Result<(), ScenarioError> {
    if value.trim().is_empty() {
        return Err(ScenarioError::EmptyId);
    }
    if value.len() > MAX_SCENARIO_ID_BYTES {
        return Err(ScenarioError::IdTooLong {
            actual: value.len(),
            maximum: MAX_SCENARIO_ID_BYTES,
        });
    }
    if value.chars().any(char::is_control) {
        return Err(ScenarioError::IdControlCharacter);
    }
    Ok(())
}

/// Name a JSON value's type for error reporting.
fn json_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Human-readable registered brain family recorded in stable key order.
///
/// This roster is a query/provenance projection, not an executable-semantics attestation. Current
/// V3.6 bootstrap evidence carries the authoritative adapter-attested registry fingerprint in each
/// [`WorldDigestV1::brain_registry`] lane; key and kind alone cannot recompute that fingerprint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrainRosterEntryV0 {
    pub registry_key: u64,
    pub kind: String,
}

/// Machine-readable statement of what V0 does and does not prove.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CharacterizationLimitationsV0 {
    pub purpose: String,
    pub agent_identity: String,
    pub source_identity: String,
    pub evaluator_state_covered: bool,
    pub rng_state_restorable: bool,
    /// Whether the product can continue this run's full host/session boundary
    /// from a persisted checkpoint. Core science replay and restorable domain
    /// RNG state alone do not establish that guarantee. Launch manifests retain
    /// `false`; the full-host handoff report scopes its claim to a read-back artifact
    /// whose world is reconstructed with the same prepared adapters as the continuation CLI.
    pub checkpoint_replay_guarantee: bool,
    pub comparison_lane: String,
    pub superseded_by: String,
}

impl Default for CharacterizationLimitationsV0 {
    fn default() -> Self {
        Self {
            purpose: "characterization_only".to_owned(),
            agent_identity: "AgentState snapshots and persistence use stable AgentUid; RunManifestV3 records run identity and allocation counters; legacy CharacterizationDigestV0 still orders agents by transient AgentId and excludes AgentUid".to_owned(),
            source_identity:
                "commit plus status/tracked-diff digests; untracked file contents are not hashed"
                    .to_owned(),
            evaluator_state_covered: false,
            rng_state_restorable: true,
            // Launch provenance does not attest a later full host/session checkpoint.
            checkpoint_replay_guarantee: false,
            comparison_lane: "same pinned toolchain, target, features, and thread lane".to_owned(),
            superseded_by: "WorldDigestV1".to_owned(),
        }
    }
}

/// Errors returned while seeding the founder grid or applying scheduled interventions.
#[derive(Debug, Error)]
pub enum ScenarioRunError {
    /// The founder grid cannot be seeded without at least one registered brain family.
    #[error("cannot seed the scenario without at least one registered brain")]
    EmptyBrainRoster,
    /// A founder failed finite validation at spawn.
    #[error("seeded founder must be finite: {0}")]
    FounderNotFinite(String),
    /// The registered-brain selection invariant broke mid-seed.
    #[error("registered-brain selection invariant failed while seeding founder {0}")]
    FounderSelectionInvariant(u64),
    /// The registered brain family vanished between registration and binding.
    #[error(
        "registered brain {key} disappeared while binding a seeded founder; refusing an unbound fallback"
    )]
    FounderBrainVanished {
        /// The registry key that vanished.
        key: u64,
    },
    /// An intervention patch failed to merge or validate.
    #[error("intervention at tick {tick} failed: {detail}")]
    Intervention {
        /// The intervention's scheduled tick.
        tick: u64,
        /// What failed.
        detail: String,
    },
}

/// How a run places its founders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FounderRecipe {
    /// The fixed 4x4 registered-brain grid in one corner. Scenario documents and every
    /// harness that validates them use it, so their pinned trajectories stay put.
    CornerGrid,
    /// [`SPREAD_FOUNDER_COUNT`] founders at seeded uniform positions and headings across
    /// the whole world, like the C++ original's random bots. Scenario-free launches use it.
    Spread,
}

/// Number of founders placed by [`FounderRecipe::Spread`] (the launch population floor).
pub const SPREAD_FOUNDER_COUNT: usize = 20;

impl FounderRecipe {
    /// Stable identifier recorded as the prefix of a manifest's `population_recipe`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CornerGrid => "fixed-4x4-registered-brain-grid-v1",
            Self::Spread => "seeded-uniform-spread-20-registered-brain-v1",
        }
    }

    /// The recipe named by a `population_recipe` string (`<id>;brain=<preset>`).
    #[must_use]
    pub fn from_population_recipe(population_recipe: &str) -> Option<Self> {
        let id = population_recipe.split(';').next().unwrap_or_default();
        [Self::CornerGrid, Self::Spread]
            .into_iter()
            .find(|recipe| recipe.id() == id)
    }
}

/// Seed founders with `recipe`.
pub fn seed_founders(
    world: &mut WorldState,
    brain_keys: &[u64],
    recipe: FounderRecipe,
) -> Result<(), ScenarioRunError> {
    match recipe {
        FounderRecipe::CornerGrid => seed_founding_population(world, brain_keys),
        FounderRecipe::Spread => seed_spread_founders(world, brain_keys),
    }
}

/// Place [`SPREAD_FOUNDER_COUNT`] founders uniformly across the world, deterministically
/// per `rng_seed`. The generator is an explicit SplitMix64 rather than a `rand` type, so
/// founder placement cannot move with a dependency upgrade. Brains rotate through the
/// roster as in the grid recipe.
fn seed_spread_founders(
    world: &mut WorldState,
    brain_keys: &[u64],
) -> Result<(), ScenarioRunError> {
    if brain_keys.is_empty() {
        return Err(ScenarioRunError::EmptyBrainRoster);
    }
    let width = world.config().world_width as f32;
    let height = world.config().world_height as f32;
    let mut state = world.config().rng_seed.unwrap_or(0) ^ 0x5eed_f0d0_5b12_ead0;
    let mut unit = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // 24 high bits give an exactly representable f32 in [0, 1).
        (z >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut agent = scriptbots_core::AgentData::default();
    for index in 0..SPREAD_FOUNDER_COUNT {
        agent.position.x = unit() * width;
        agent.position.y = unit() * height;
        agent.heading = unit().mul_add(std::f32::consts::TAU, -std::f32::consts::PI);
        agent.spike_length = 10.0;
        let id = world
            .try_spawn_agent(agent)
            .map_err(|error| ScenarioRunError::FounderNotFinite(error.to_string()))?;
        let Some(&key) = brain_keys.get(index % brain_keys.len()) else {
            return Err(ScenarioRunError::FounderSelectionInvariant(index as u64));
        };
        let bound = world
            .bind_agent_brain(id, key)
            .map_err(|error| ScenarioRunError::FounderNotFinite(error.to_string()))?;
        if !bound {
            return Err(ScenarioRunError::FounderBrainVanished { key });
        }
    }
    Ok(())
}

/// Seed the fixed 4x4 registered-brain founder grid ([`FounderRecipe::CornerGrid`],
/// `fixed-4x4-registered-brain-grid-v1`). Shared by scenario launches and the scenario
/// cohort-validation harness so both run the same founders.
pub fn seed_founding_population(
    world: &mut WorldState,
    brain_keys: &[u64],
) -> Result<(), ScenarioRunError> {
    if brain_keys.is_empty() {
        return Err(ScenarioRunError::EmptyBrainRoster);
    }
    let mut agent = scriptbots_core::AgentData::default();
    let spacing = 120.0;
    for row in 0..4 {
        for col in 0..4 {
            agent.position.x = col as f32 * spacing + spacing * 0.5;
            agent.position.y = row as f32 * spacing + spacing * 0.5;
            agent.heading = 0.0;
            agent.spike_length = 10.0;
            let id = world
                .try_spawn_agent(agent)
                .map_err(|error| ScenarioRunError::FounderNotFinite(error.to_string()))?;
            let index = row * 4 + col;
            let Some(&key) = brain_keys.get(index % brain_keys.len()) else {
                return Err(ScenarioRunError::FounderSelectionInvariant(index as u64));
            };
            let bound = world
                .bind_agent_brain(id, key)
                .map_err(|error| ScenarioRunError::FounderNotFinite(error.to_string()))?;
            if !bound {
                return Err(ScenarioRunError::FounderBrainVanished { key });
            }
        }
    }
    Ok(())
}

/// Apply every intervention scheduled at `tick` (the completed-tick boundary before
/// the next science step). Returns how many patches were applied. The merge uses the
/// same resolver as configuration layers, and the merged config is validated by the
/// world's own update path — an invalid intervention fails loudly, never silently.
pub fn apply_scenario_interventions(
    world: &mut WorldState,
    current_config_value: &mut serde_json::Value,
    interventions: &[ScenarioInterventionV1],
    tick: u64,
) -> Result<usize, ScenarioRunError> {
    let mut applied = 0;
    for intervention in interventions.iter().filter(|item| item.tick == tick) {
        let merged_config = resolve_scheduled_config_patch(world.config(), &intervention.set)
            .map_err(|detail| ScenarioRunError::Intervention { tick, detail })?;
        let disposition = scriptbots_core::apply_control_command(
            world,
            scriptbots_core::ControlCommand::UpdateConfig(Box::new(merged_config.clone())),
        )
        .map_err(|error| ScenarioRunError::Intervention {
            tick,
            detail: error.to_string(),
        })?;
        debug_assert!(
            matches!(
                disposition,
                scriptbots_core::ControlDisposition::WorldApplied
            ),
            "a scenario config intervention must apply to the world, not become a playback command"
        );
        *current_config_value = serde_json::to_value(world.config()).map_err(|error| {
            ScenarioRunError::Intervention {
                tick,
                detail: error.to_string(),
            }
        })?;
        applied += 1;
    }
    Ok(applied)
}

/// Resolve a scheduled patch against the owner's current configuration using
/// the same pure precedence resolver as launch layers. No world mutation occurs here.
pub fn resolve_scheduled_config_patch(
    current: &ScriptBotsConfig,
    patch: &serde_json::Value,
) -> Result<ScriptBotsConfig, String> {
    if !patch.is_object() {
        return Err("scheduled config patch must be an object".to_owned());
    }
    let current = serde_json::to_value(current).map_err(|error| error.to_string())?;
    let resolved = precedence::resolve_config_layers(
        &current,
        &[precedence::ConfigLayerStatement {
            kind: precedence::ConfigLayerKind::Cli,
            label: "scheduled-owner-patch".to_owned(),
            fields: patch.clone(),
        }],
    );
    serde_json::from_value(resolved.merged).map_err(|error| error.to_string())
}

/// The thread policy a run actually resolved to, and WHICH LAYER decided it.
///
/// `BuildProvenanceV0` already captures `RAYON_NUM_THREADS` and `SCRIPTBOTS_MAX_THREADS` — but
/// those are what the ENVIRONMENT said, not what the run DECIDED, and those are different facts.
/// A user who exported `SCRIPTBOTS_MAX_THREADS=16` and passed `--threads 8` RAN ON 8, while the
/// environment capture still says 16. A manifest carrying only the environment therefore describes
/// a run that did not happen — and it does so precisely in the case the precedence rules exist to
/// handle.
///
/// `source` matters as much as the number. Two runs that both used 8 threads — one because the
/// operator asked for 8, the other because the auto-tune probe measured its way there — have
/// different provenance, and a reader comparing them needs to tell which is which.
///
/// `overridden` names a layer whose suggestion was DECLINED because a more specific layer had
/// already spoken. That is the normal, correct outcome of the rules rather than a mistake — but it
/// must be visible: a user who passes `--low-power` alongside `--threads 16` deserves to learn
/// that low-power did not lower their thread count from the run's own record, not from a power
/// bill.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThreadPolicyV0 {
    /// The resolved cap. `None` means no layer named a value and Rayon's own default was left
    /// alone — which is itself a decision, recorded as one rather than as a silent absence.
    pub threads: Option<usize>,
    /// Which layer won: `cli-flag`, `environment`, `auto-tune`, `low-power-default`, or
    /// `builtin-default`.
    pub source: String,
    /// The layer whose suggestion was declined, if any.
    pub overridden: Option<String>,
}

/// Exact scientific boundaries proving an explicitly requested startup warmup.
///
/// Both digests are complete [`WorldDigestV1`] values rather than tick-only claims. The start
/// boundary is captured from the seeded launch state before any bootstrap transition, and the end
/// boundary is captured after `completed` persistence-session steps. Their `brain_registry` lanes
/// bind the full adapter identities; [`BrainRosterEntryV0`] remains a deliberately narrower
/// human-readable projection rather than a second, lossy attestation format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BootstrapEvidenceV0 {
    /// Number of bootstrap transitions requested by startup policy.
    pub requested: u64,
    /// Number of persistence-session transitions that completed successfully.
    pub completed: u64,
    /// Launch-state digest captured before the first bootstrap transition.
    pub start: WorldDigestV1,
    /// Final digest captured after the last completed bootstrap transition.
    pub end: WorldDigestV1,
}

/// Run-scoped identity and launch intent embedded in [`RunManifestV3`].
///
/// `started_at_unix_ms` is the launch boundary measured in milliseconds since the Unix epoch. It
/// is metadata, not a deterministic simulation input. Exactly one execution boundary must be
/// present. `requested_tick_budget` is the finite number of scientific transitions requested at
/// launch: `Some(0)` explicitly requests no transitions and `Some(u64::MAX)` is valid.
/// Alternatively, `live_run_policy` is a bounded policy identifier describing how an unbounded or
/// externally controlled run terminates or may be extended. Storage treats that policy as
/// provenance and does not infer behavior from the string.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunIdentityV1 {
    /// Globally stable run identifier, encoded as 32 lowercase hexadecimal characters.
    pub run_id: RunId,
    /// Optional experiment grouping key. When present it must be nonblank and bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment_id: Option<String>,
    /// Optional variant key within an experiment. When present it must be nonblank and bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<String>,
    /// Launch boundary in milliseconds since the Unix epoch.
    pub started_at_unix_ms: u64,
    /// Finite requested scientific transition count; mutually exclusive with `live_run_policy`.
    pub requested_tick_budget: Option<u64>,
    /// Unbounded-run policy identifier; mutually exclusive with `requested_tick_budget`.
    pub live_run_policy: Option<String>,
}

impl RunIdentityV1 {
    /// Construct an identity contract. Validation occurs when it is bound to a manifest.
    #[must_use]
    pub fn new(
        run_id: RunId,
        started_at_unix_ms: u64,
        requested_tick_budget: Option<u64>,
        live_run_policy: Option<String>,
    ) -> Self {
        Self {
            run_id,
            experiment_id: None,
            variant_id: None,
            started_at_unix_ms,
            requested_tick_budget,
            live_run_policy,
        }
    }

    /// Validate bounded human-supplied identity fields without changing their wire values.
    pub fn validate(&self) -> Result<(), RunManifestError> {
        if self.run_id.get() == 0 {
            return Err(RunManifestError::ZeroRunId);
        }
        match (
            self.requested_tick_budget.is_some(),
            self.live_run_policy.is_some(),
        ) {
            (false, false) => return Err(RunManifestError::MissingRunExecutionBoundary),
            (true, true) => return Err(RunManifestError::ConflictingRunExecutionBoundaries),
            (true, false) | (false, true) => {}
        }
        validate_run_identity_text(
            "experiment_id",
            self.experiment_id.as_deref(),
            MAX_RUN_IDENTITY_ID_BYTES,
        )?;
        validate_run_identity_text(
            "variant_id",
            self.variant_id.as_deref(),
            MAX_RUN_IDENTITY_ID_BYTES,
        )?;
        validate_run_identity_text(
            "live_run_policy",
            self.live_run_policy.as_deref(),
            MAX_LIVE_RUN_POLICY_BYTES,
        )
    }
}

/// Version-three record tying run identity, scenario construction, stable identity allocation,
/// domain-separated random-stream continuation, and normalized configuration to a build.
///
/// `reproducible` requires an explicit seed, complete clean-source provenance and exact sensing.
/// Approximate sensing preserves the build evidence but lowers this scientific claim. It does not
/// override the characterization digest's exclusions or claim that replay can reconstruct the world.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RunManifestV3 {
    pub schema: String,
    pub schema_version: u16,
    pub purpose: String,
    /// Required run-scoped identity and launch-intent contract.
    pub identity: RunIdentityV1,
    pub root_seed: u64,
    /// How many threads this run actually used, and which layer decided — see [`ThreadPolicyV0`].
    ///
    /// `None` only for a manifest built outside the binary (tests, tooling), where no policy was
    /// resolved. A real run always records one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_policy: Option<ThreadPolicyV0>,
    /// Cross-layer configuration displacements the composed config resolved — the config
    /// analogue of [`ThreadPolicyV0`]'s `overridden`.
    ///
    /// Empty when no explicit layer displaced another explicit layer's value (displacing a
    /// built-in default is configuration, not a displacement). A user whose scenario file
    /// said one thing and whose environment said another reads it here, in the run's own
    /// record, rather than discovering it from the results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_overrides: Vec<precedence::ConfigFieldOverride>,
    /// Explicit proof of the requested startup warmup, attached only after it completes.
    ///
    /// Attaching it through [`Self::with_bootstrap_evidence`] validates the two digests and
    /// upgrades the schema tag to [`RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_evidence: Option<BootstrapEvidenceV0>,
    pub random_streams: DomainStreamsCheckpoint,
    /// Exact derivation and target-specific generator contract for agent-keyed continuations.
    pub agent_substream_protocol: AgentSubstreamProtocolV1,
    /// Live agent-local continuation counters in strict ascending [`scriptbots_core::AgentUid`] order.
    pub agent_rng_counters: Vec<AgentRngCounterStateV1>,
    pub next_agent_uid: u64,
    pub next_spawn_ordinal: u64,
    pub next_birth_ordinal: u64,
    pub scenario: ScenarioIdentityV0,
    #[serde(deserialize_with = "deserialize_normalized_json")]
    pub normalized_config: serde_json::Value,
    pub config_digest: String,
    pub config_digest_encoding: String,
    pub build: BuildProvenanceV0,
    pub brain_roster: Vec<BrainRosterEntryV0>,
    pub reproducible: bool,
    pub warnings: Vec<String>,
    pub limitations: CharacterizationLimitationsV0,
    /// Sensory accumulation policy and determinism certification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sense_policy: Option<SensePolicyV0>,
}

/// Errors returned while constructing a version-three run manifest.
#[derive(Debug, Error)]
pub enum RunManifestError {
    #[error("scenario identity must not be empty")]
    EmptyScenarioIdentity,
    /// A stable scenario identifier exceeded the durable storage boundary.
    #[error("scenario identity is {actual} bytes; maximum is {maximum}")]
    ScenarioIdentityTooLong {
        /// Actual UTF-8 byte length.
        actual: usize,
        /// Maximum permitted UTF-8 byte length.
        maximum: usize,
    },
    /// A stable scenario identifier contained a control character.
    #[error("scenario identity must not contain control characters")]
    ScenarioIdentityControlCharacter,
    /// Zero is the invalid/sentinel run identity and cannot name a durable run.
    #[error("run identity cannot use the zero RunId sentinel")]
    ZeroRunId,
    /// Neither finite nor live execution semantics were supplied.
    #[error("run identity requires exactly one of requested_tick_budget or live_run_policy")]
    MissingRunExecutionBoundary,
    /// Finite and live execution semantics were both supplied.
    #[error("run identity cannot combine requested_tick_budget with live_run_policy")]
    ConflictingRunExecutionBoundaries,
    /// A required or present identity field contained only whitespace.
    #[error("run identity field {field} must not be blank")]
    BlankRunIdentityField {
        /// Stable wire-field name.
        field: &'static str,
    },
    /// A human-supplied identity field exceeded its explicit UTF-8 byte bound.
    #[error("run identity field {field} is {actual} bytes; maximum is {maximum}")]
    RunIdentityFieldTooLong {
        /// Stable wire-field name.
        field: &'static str,
        /// Actual UTF-8 byte length.
        actual: usize,
        /// Maximum permitted UTF-8 byte length.
        maximum: usize,
    },
    /// A human-supplied identity field contained a control character.
    #[error("run identity field {field} must not contain control characters")]
    RunIdentityControlCharacter {
        /// Stable wire-field name.
        field: &'static str,
    },
    /// The serialized build completeness flag contradicted its required evidence.
    #[error(
        "build provenance_complete={recorded}, but the required embedded evidence derives {derived}"
    )]
    InconsistentBuildProvenance {
        /// Boolean carried by the build record.
        recorded: bool,
        /// Boolean derived from the build record's evidence.
        derived: bool,
    },
    /// The manifest-level reproduction claim contradicted its validated build provenance.
    #[error("run reproducible={recorded}, but validated build provenance derives {derived}")]
    InconsistentReproducibilityClaim {
        /// Boolean carried by the manifest.
        recorded: bool,
        /// Validated build-provenance result.
        derived: bool,
    },
    /// Run manifests attest the complete tick-zero launch continuation set, not an evolved world.
    #[error(
        "run manifest capture requires the tick-zero launch boundary with every allocated UID still live; found tick {tick}, live agents {live_agents}, allocated UIDs {allocated_agents}"
    )]
    LaunchBoundary {
        /// Scientific tick observed during capture.
        tick: u64,
        /// Number of agents still live in the world.
        live_agents: u64,
        /// Number of stable UIDs allocated since launch.
        allocated_agents: u64,
    },
    #[error("run manifest V3 requires an explicit rng_seed")]
    MissingExplicitSeed,
    /// The manifest root seed and the domain-stream checkpoint disagree.
    #[error(
        "run manifest root seed {manifest} does not match random-stream checkpoint root seed {checkpoint}"
    )]
    RandomStreamRootSeedMismatch {
        /// Root seed recorded by the manifest.
        manifest: u64,
        /// Root seed carried by the domain-stream checkpoint.
        checkpoint: u64,
    },
    /// Older V3 minor schemas omit part of the current future-state continuation contract.
    #[error(
        "run manifest schema `{found}` is continuation-incomplete; expected `scriptbots.run-manifest.v3.3` or `scriptbots.run-manifest.v3.6`"
    )]
    ContinuationIncompleteSchema {
        /// Legacy schema tag supplied by a caller or decoded record.
        found: String,
    },
    /// A bootstrap manifest embeds a superseded scientific digest contract.
    #[error(
        "run manifest schema `{found}` embeds the superseded {embedded_world_digest} contract; expected `scriptbots.run-manifest.v3.6` for bootstrap evidence"
    )]
    SupersededBootstrapSchema {
        /// Superseded bootstrap schema tag supplied by a caller or decoded record.
        found: String,
        /// Exact scientific digest contract embedded by that manifest schema.
        embedded_world_digest: &'static str,
    },
    /// The schema tag did not match whether bootstrap evidence is present.
    #[error("run manifest schema `{found}` does not match expected schema `{expected}`")]
    Schema {
        /// Schema tag carried by the manifest.
        found: String,
        /// Schema tag required by the manifest's evidence shape.
        expected: &'static str,
    },
    /// The numeric major schema must remain pinned even as minor tags advance.
    #[error("run manifest schema_version {found} does not match 3")]
    SchemaVersion {
        /// Numeric version carried by the manifest.
        found: u16,
    },
    /// Agent-keyed continuation metadata did not match the world root or compiled RNG lane.
    #[error("invalid agent random-substream protocol: {source}")]
    AgentSubstreamProtocol {
        /// Typed protocol mismatch.
        #[source]
        source: AgentSubstreamProtocolError,
    },
    /// Stable UID and spawn allocation cursors must describe the same next identity.
    #[error(
        "next_agent_uid {next_agent_uid} does not equal next_spawn_ordinal {next_spawn_ordinal} plus one"
    )]
    AgentIdentitySequence {
        /// First unallocated stable UID.
        next_agent_uid: u64,
        /// First unallocated spawn ordinal.
        next_spawn_ordinal: u64,
    },
    /// Successful births are a subset of all spawns.
    #[error(
        "next_birth_ordinal {next_birth_ordinal} exceeds next_spawn_ordinal {next_spawn_ordinal}"
    )]
    BirthOrdinalOutOfRange {
        /// First unallocated birth ordinal.
        next_birth_ordinal: u64,
        /// First unallocated spawn ordinal.
        next_spawn_ordinal: u64,
    },
    /// A launch manifest must carry one continuation record for every allocated UID.
    #[error(
        "agent_rng_counters has {found} entries, expected one launch continuation for each allocated UID ({expected})"
    )]
    AgentRngCounterCount {
        /// Number of serialized records.
        found: u64,
        /// Number implied by the launch identity cursor.
        expected: u64,
    },
    /// A live agent was absent from the world-owned continuation map during manifest capture.
    #[error("failed to capture live agent random continuations: {source}")]
    AgentRngCountersCapture {
        /// Typed characterization failure.
        #[source]
        source: CharacterizationError,
    },
    /// Agent UID zero is reserved and cannot own continuation state.
    #[error("agent_rng_counters[{index}].agent_uid cannot use the zero sentinel")]
    AgentRngCounterUidZero {
        /// Offending array index.
        index: usize,
    },
    /// Canonical continuation records must be strictly ordered and unique by stable UID.
    #[error(
        "agent_rng_counters[{index}].agent_uid is {found}, but the previous UID is {previous}; records must be strictly ascending"
    )]
    AgentRngCounterOrder {
        /// Offending array index.
        index: usize,
        /// Previous stable UID.
        previous: u64,
        /// Current stable UID.
        found: u64,
    },
    /// A live UID cannot reach or exceed the next unallocated UID.
    #[error(
        "agent_rng_counters[{index}].agent_uid is {uid}, but next_agent_uid is {next_agent_uid}"
    )]
    AgentRngCounterUidOutOfRange {
        /// Offending array index.
        index: usize,
        /// Stable UID carried by the record.
        uid: u64,
        /// First unallocated stable UID.
        next_agent_uid: u64,
    },
    /// Bootstrap start evidence must attest the manifest's exact launch continuation state.
    #[error(
        "bootstrap start counters digest `{found}` does not match manifest launch counters digest `{expected}`"
    )]
    BootstrapCounterDigestMismatch {
        /// Digest carried by the bootstrap start boundary.
        found: String,
        /// Digest recomputed from the manifest's launch continuation fields.
        expected: String,
    },
    #[error("failed to normalize ScriptBots configuration: {0}")]
    ConfigSerialization(#[source] serde_json::Error),
    #[error("failed to encode normalized ScriptBots configuration for its BLAKE3 digest: {0}")]
    ConfigDigestSerialization(String),
    /// A canonical JSON projection required by durable storage could not be encoded.
    #[error("failed to encode run-manifest storage field {field}: {source}")]
    StorageProjectionSerialization {
        /// Stable field name in [`RunManifestRecord`].
        field: &'static str,
        /// JSON serialization failure.
        #[source]
        source: serde_json::Error,
    },
    /// Bootstrap evidence was already attached and cannot be silently replaced.
    #[error("run manifest already carries bootstrap evidence")]
    BootstrapEvidenceAlreadyAttached,
    /// The evidence described a different request from the launch scenario.
    #[error(
        "bootstrap evidence requested {evidence_requested} ticks, but the scenario requested {scenario_requested}"
    )]
    BootstrapRequestMismatch {
        /// Bootstrap count recorded in the launch scenario.
        scenario_requested: u64,
        /// Bootstrap count claimed by the evidence.
        evidence_requested: u64,
    },
    /// A manifest may be written only after the requested session transitions all complete.
    #[error("bootstrap completed {completed} of {requested} requested ticks")]
    BootstrapCompletionMismatch {
        /// Bootstrap count requested at launch.
        requested: u64,
        /// Successfully completed persistence-session transitions.
        completed: u64,
    },
    /// Fresh-run bootstrap evidence must begin at the visible tick-zero launch boundary.
    #[error("bootstrap evidence starts at tick {found}, expected tick 0")]
    BootstrapStartTick {
        /// Unexpected starting tick.
        found: u64,
    },
    /// The requested transition count overflowed the tick domain.
    #[error("bootstrap tick arithmetic overflowed: start={start}, completed={completed}")]
    BootstrapTickOverflow {
        /// Starting scientific tick.
        start: u64,
        /// Number of completed transitions.
        completed: u64,
    },
    /// The end digest did not describe the boundary reached by the completed transition count.
    #[error("bootstrap evidence ends at tick {found}, expected tick {expected}")]
    BootstrapEndTick {
        /// Expected ending tick.
        expected: u64,
        /// Ending tick carried by the evidence.
        found: u64,
    },
    /// A zero-transition warmup changed scientific state despite executing no transition.
    #[error("zero-tick bootstrap evidence must carry identical start and end digests")]
    BootstrapZeroChanged,
    /// One of the embedded world digests violated the V1 contract.
    #[error("bootstrap {boundary} digest violates the WorldDigestV1 contract: {source}")]
    BootstrapDigest {
        /// Whether the invalid digest was the `start` or `end` boundary.
        boundary: &'static str,
        /// Typed world-digest contract failure.
        #[source]
        source: WorldDigestV1ContractError,
    },
}

impl RunManifestV3 {
    fn validate_agent_rng_contract(&self) -> Result<(), RunManifestError> {
        if matches!(
            self.schema.as_str(),
            "scriptbots.run-manifest.v3" | "scriptbots.run-manifest.v3.2"
        ) {
            return Err(RunManifestError::ContinuationIncompleteSchema {
                found: self.schema.clone(),
            });
        }
        if let Some(embedded_world_digest) = match self.schema.as_str() {
            "scriptbots.run-manifest.v3.4" => Some("WorldDigestV1.5"),
            "scriptbots.run-manifest.v3.5" => Some("WorldDigestV1.6"),
            _ => None,
        } {
            return Err(RunManifestError::SupersededBootstrapSchema {
                found: self.schema.clone(),
                embedded_world_digest,
            });
        }
        let expected_schema = if self.bootstrap_evidence.is_some() {
            RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA
        } else {
            RUN_MANIFEST_V3_SCHEMA
        };
        if self.schema != expected_schema {
            return Err(RunManifestError::Schema {
                found: self.schema.clone(),
                expected: expected_schema,
            });
        }
        if self.schema_version != 3 {
            return Err(RunManifestError::SchemaVersion {
                found: self.schema_version,
            });
        }
        if self.random_streams.root_seed != self.root_seed {
            return Err(RunManifestError::RandomStreamRootSeedMismatch {
                manifest: self.root_seed,
                checkpoint: self.random_streams.root_seed,
            });
        }
        self.agent_substream_protocol
            .validate(self.random_streams.root_seed)
            .map_err(|source| RunManifestError::AgentSubstreamProtocol { source })?;
        if self.next_spawn_ordinal.checked_add(1) != Some(self.next_agent_uid) {
            return Err(RunManifestError::AgentIdentitySequence {
                next_agent_uid: self.next_agent_uid,
                next_spawn_ordinal: self.next_spawn_ordinal,
            });
        }
        if self.next_birth_ordinal > self.next_spawn_ordinal {
            return Err(RunManifestError::BirthOrdinalOutOfRange {
                next_birth_ordinal: self.next_birth_ordinal,
                next_spawn_ordinal: self.next_spawn_ordinal,
            });
        }
        let found = u64::try_from(self.agent_rng_counters.len()).unwrap_or(u64::MAX);
        let expected = self.next_agent_uid.saturating_sub(1);
        if found != expected {
            return Err(RunManifestError::AgentRngCounterCount { found, expected });
        }

        let mut previous_uid = None;
        for (index, state) in self.agent_rng_counters.iter().enumerate() {
            let uid = state.agent_uid().get();
            if uid == 0 {
                return Err(RunManifestError::AgentRngCounterUidZero { index });
            }
            if uid >= self.next_agent_uid {
                return Err(RunManifestError::AgentRngCounterUidOutOfRange {
                    index,
                    uid,
                    next_agent_uid: self.next_agent_uid,
                });
            }
            if let Some(previous) = previous_uid
                && previous >= uid
            {
                return Err(RunManifestError::AgentRngCounterOrder {
                    index,
                    previous,
                    found: uid,
                });
            }
            previous_uid = Some(uid);
        }
        Ok(())
    }

    fn launch_counters_digest(&self) -> String {
        world_counters_digest_v1(
            &self.agent_substream_protocol,
            scriptbots_core::Tick::zero(),
            0,
            self.next_agent_uid,
            self.next_spawn_ordinal,
            self.next_birth_ordinal,
            &self.agent_rng_counters,
        )
    }

    /// Project the complete manifest into the storage-owned queryable provenance contract.
    ///
    /// The full canonical manifest remains embedded, while frequently filtered provenance fields
    /// are duplicated into validated scalar columns. Storage registers this record in the same
    /// transaction as its feature set and initial persistence watermarks, before tick zero.
    pub fn to_storage_record(&self) -> Result<RunManifestRecord, RunManifestError> {
        self.identity.validate()?;
        validate_scenario_identity(&self.scenario.id)?;
        if self.random_streams.root_seed != self.root_seed {
            return Err(RunManifestError::RandomStreamRootSeedMismatch {
                manifest: self.root_seed,
                checkpoint: self.random_streams.root_seed,
            });
        }
        self.validate_agent_rng_contract()?;
        let derived_provenance = validate_build_provenance_claim(&self.build)?;
        let expected_reproducible = if let Some(ref policy) = self.sense_policy {
            if policy.determinism == SenseDeterminism::Approximate {
                false
            } else {
                derived_provenance
            }
        } else {
            derived_provenance
        };
        if self.reproducible != expected_reproducible {
            return Err(RunManifestError::InconsistentReproducibilityClaim {
                recorded: self.reproducible,
                derived: expected_reproducible,
            });
        }
        let normalized_config_json =
            canonical_json_text(&self.normalized_config).map_err(|source| {
                RunManifestError::StorageProjectionSerialization {
                    field: "normalized_config_json",
                    source,
                }
            })?;
        let brain_roster_json = canonical_json_text(&self.brain_roster).map_err(|source| {
            RunManifestError::StorageProjectionSerialization {
                field: "brain_roster_json",
                source,
            }
        })?;
        let manifest_json = canonical_json_text(self).map_err(|source| {
            RunManifestError::StorageProjectionSerialization {
                field: "manifest_json",
                source,
            }
        })?;
        let target_triple = self
            .build
            .target_triple
            .clone()
            .filter(|target| is_nonblank_text(target))
            .unwrap_or_else(|| {
                format!(
                    "{}-unknown-{}",
                    self.build.core.target_arch, self.build.core.target_os
                )
            });

        Ok(RunManifestRecord {
            run_id: self.identity.run_id,
            manifest_schema_version: self.schema_version,
            experiment_id: self.identity.experiment_id.clone(),
            variant_id: self.identity.variant_id.clone(),
            scenario_id: self.scenario.id.clone(),
            scenario_version: self.scenario.schema_version,
            normalized_config_json,
            config_digest: self.config_digest.clone(),
            root_seed: self.root_seed,
            rng_algorithm: self.random_streams.algorithm.clone(),
            rng_version: self.random_streams.version,
            brain_roster_json,
            source_revision: self.build.source_revision.clone(),
            source_tree_digest: self
                .build
                .source_diff_digest
                .clone()
                .or_else(|| self.build.source_status_digest.clone()),
            source_tree_dirty: self.build.source_tree_clean.map(|clean| !clean),
            source_bundle_digest: None,
            rust_toolchain: self
                .build
                .compiler_toolchain
                .clone()
                .unwrap_or_else(|| self.build.declared_toolchain.clone()),
            cargo_lock_digest: self.build.lockfile_digest.clone(),
            target_triple,
            started_at_unix_ms: self.identity.started_at_unix_ms,
            requested_tick_budget: self.identity.requested_tick_budget,
            live_run_policy: self.identity.live_run_policy.clone(),
            reproducible: self.reproducible,
            features: self.build.compiled_features.clone(),
            manifest_json,
        })
    }

    /// Record the thread policy the startup path actually resolved.
    ///
    /// This is the only way the policy reaches the manifest: `from_world` cannot know it, because
    /// a world does not know how it was launched. Without this call a real run's manifest would
    /// carry only `BuildProvenanceV0`'s environment capture — which reports what the ENVIRONMENT
    /// said rather than what the run DECIDED, and those differ precisely when a more specific
    /// layer overrode the environment. A manifest describing a run that did not happen is worse
    /// than one that says nothing.
    #[must_use]
    pub fn with_thread_policy(mut self, policy: ThreadPolicyV0) -> Self {
        self.thread_policy = Some(policy);
        self
    }

    /// Record the sensory accumulation policy and certified determinism status.
    ///
    /// If the policy's determinism is `Approximate`, this enforces that `reproducible` is set to `false`,
    /// adds the required approximate sense warning, and notes the limitation.
    #[must_use]
    pub fn with_sense_policy(mut self, policy: SensePolicyV0) -> Self {
        if policy.determinism == SenseDeterminism::Approximate {
            self.reproducible = false;
            let warning =
                "gpu sensing is approximate; run is not certified as reproducible".to_string();
            if !self.warnings.contains(&warning) {
                self.warnings.push(warning.clone());
            }
            if !self.build.warnings.contains(&warning) {
                self.build.warnings.push(warning);
            }
            if !self
                .limitations
                .comparison_lane
                .contains("approximate GPU sensing")
            {
                self.limitations.comparison_lane = format!(
                    "{}; approximate GPU sensing (non-reproducible across platforms/drivers)",
                    self.limitations.comparison_lane
                );
            }
        }
        self.sense_policy = Some(policy);
        self
    }

    /// Record the cross-layer configuration displacements the startup path resolved.
    ///
    /// Reaches the manifest the same way the thread policy does, and for the same reason:
    /// a world cannot know which configuration layers fought over its knobs, only the
    /// startup composition path can.
    #[must_use]
    pub fn with_config_overrides(
        mut self,
        overrides: Vec<precedence::ConfigFieldOverride>,
    ) -> Self {
        self.config_overrides = overrides;
        self
    }

    /// Validate and attach exact bootstrap execution evidence.
    ///
    /// This is deliberately fallible: the manifest must never claim a request different from its
    /// launch scenario, claim partial completion as success, start after a hidden warmup, or carry
    /// malformed digest values. A zero-tick request is represented explicitly by two identical
    /// tick-zero digests.
    pub fn with_bootstrap_evidence(
        mut self,
        evidence: BootstrapEvidenceV0,
    ) -> Result<Self, RunManifestError> {
        self.validate_agent_rng_contract()?;
        if self.bootstrap_evidence.is_some() {
            return Err(RunManifestError::BootstrapEvidenceAlreadyAttached);
        }
        if evidence.requested != self.scenario.bootstrap_ticks {
            return Err(RunManifestError::BootstrapRequestMismatch {
                scenario_requested: self.scenario.bootstrap_ticks,
                evidence_requested: evidence.requested,
            });
        }
        if evidence.completed != evidence.requested {
            return Err(RunManifestError::BootstrapCompletionMismatch {
                requested: evidence.requested,
                completed: evidence.completed,
            });
        }
        if evidence.start.tick.0 != 0 {
            return Err(RunManifestError::BootstrapStartTick {
                found: evidence.start.tick.0,
            });
        }
        let expected_end = evidence
            .start
            .tick
            .0
            .checked_add(evidence.completed)
            .ok_or(RunManifestError::BootstrapTickOverflow {
                start: evidence.start.tick.0,
                completed: evidence.completed,
            })?;
        if evidence.end.tick.0 != expected_end {
            return Err(RunManifestError::BootstrapEndTick {
                expected: expected_end,
                found: evidence.end.tick.0,
            });
        }
        if evidence.completed == 0 && evidence.start != evidence.end {
            return Err(RunManifestError::BootstrapZeroChanged);
        }
        evidence
            .start
            .validate_contract()
            .map_err(|source| RunManifestError::BootstrapDigest {
                boundary: "start",
                source,
            })?;
        evidence
            .end
            .validate_contract()
            .map_err(|source| RunManifestError::BootstrapDigest {
                boundary: "end",
                source,
            })?;
        let expected_counters = self.launch_counters_digest();
        if evidence.start.counters != expected_counters {
            return Err(RunManifestError::BootstrapCounterDigestMismatch {
                found: evidence.start.counters.clone(),
                expected: expected_counters,
            });
        }

        self.schema = RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA.to_owned();
        self.bootstrap_evidence = Some(evidence);
        Ok(self)
    }

    /// Capture a tick-zero launch manifest using provenance embedded in the current build.
    ///
    /// Every allocated stable UID must still be live because V3.3 records the complete launch
    /// continuation set. Use a characterization digest or trace for evolved-world boundaries.
    pub fn from_world(
        identity: RunIdentityV1,
        scenario_id: impl Into<String>,
        world: &WorldState,
    ) -> Result<Self, RunManifestError> {
        Self::from_world_with_provenance(
            identity,
            ScenarioIdentityV0::caller_seeded(scenario_id),
            world,
            BuildProvenanceV0::current(),
        )
    }

    /// Capture a tick-zero launch manifest using explicitly supplied build provenance.
    ///
    /// This constructor supports release tooling and tests that obtain source revision and tree
    /// cleanliness through a trusted path outside the library. It rejects evolved worlds because
    /// their live continuation rows cannot represent the complete launch allocation history.
    pub fn from_world_with_provenance(
        identity: RunIdentityV1,
        mut scenario: ScenarioIdentityV0,
        world: &WorldState,
        build: BuildProvenanceV0,
    ) -> Result<Self, RunManifestError> {
        identity.validate()?;
        validate_scenario_identity(&scenario.id)?;
        scenario.id = scenario.id.trim().to_owned();
        let reproducible = validate_build_provenance_claim(&build)?;
        let (next_agent_uid, next_spawn_ordinal, next_birth_ordinal) =
            world.identity_sequence_state();
        let allocated_agents = next_agent_uid.saturating_sub(1);
        let live_agents = u64::try_from(world.agent_count()).unwrap_or(u64::MAX);
        let tick = world.tick().0;
        if tick != 0 || live_agents != allocated_agents {
            return Err(RunManifestError::LaunchBoundary {
                tick,
                live_agents,
                allocated_agents,
            });
        }

        let normalized_config = normalized_config(world.config())?;
        let config_digest_bytes = canonical_json_bytes(&normalized_config)
            .map_err(|error| RunManifestError::ConfigDigestSerialization(error.to_string()))?;
        let config_digest = format!("blake3:{}", blake3::hash(&config_digest_bytes).to_hex());
        let root_seed = world
            .config()
            .rng_seed
            .ok_or(RunManifestError::MissingExplicitSeed)?;
        let brain_roster = world
            .brain_registry()
            .descriptors()
            .into_iter()
            .map(|(registry_key, kind)| BrainRosterEntryV0 { registry_key, kind })
            .collect();
        let warnings = build.warnings.clone();
        let random_streams = world.random_streams_checkpoint();
        if random_streams.root_seed != root_seed {
            return Err(RunManifestError::RandomStreamRootSeedMismatch {
                manifest: root_seed,
                checkpoint: random_streams.root_seed,
            });
        }
        let agent_substream_protocol = world.agent_substream_protocol_v1();
        agent_substream_protocol
            .validate(random_streams.root_seed)
            .map_err(|source| RunManifestError::AgentSubstreamProtocol { source })?;
        let agent_rng_counters = world
            .ordered_agent_rng_counters_v1()
            .map_err(|source| RunManifestError::AgentRngCountersCapture { source })?;

        let manifest = Self {
            schema: RUN_MANIFEST_V3_SCHEMA.to_owned(),
            schema_version: 3,
            purpose: "characterization_only".to_owned(),
            identity,
            root_seed,
            // Left empty here on purpose: a manifest built from a world alone has no way to know
            // what the STARTUP path decided about threads. The binary attaches it via
            // `with_thread_policy`, so a manifest that carries no policy is one that was built
            // outside a real run — which is a true statement, not a missing field.
            thread_policy: None,
            sense_policy: None,
            config_overrides: Vec::new(),
            bootstrap_evidence: None,
            random_streams,
            agent_substream_protocol,
            agent_rng_counters,
            next_agent_uid,
            next_spawn_ordinal,
            next_birth_ordinal,
            scenario,
            normalized_config,
            config_digest,
            config_digest_encoding: "blake3-canonical-json-v1".to_owned(),
            build,
            brain_roster,
            reproducible,
            warnings,
            limitations: CharacterizationLimitationsV0::default(),
        };
        manifest.validate_agent_rng_contract()?;
        Ok(manifest)
    }

    /// Serialize the manifest to deterministic compact JSON bytes.
    pub fn canonical_json_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        canonical_json_bytes(self)
    }

    /// Serialize the manifest to deterministic compact JSON text.
    pub fn canonical_json(&self) -> Result<String, serde_json::Error> {
        self.canonical_json_bytes()
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// One boundary captured in a V2 characterization trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TracePointV0 {
    pub tick: u64,
    pub digest: CharacterizationDigestV0,
    pub tick_events: Option<TickEvents>,
}

/// Bounded fixed-seed characterization trace for the current implementation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CharacterizationTraceV2 {
    pub schema: String,
    pub schema_version: u16,
    pub digest_algorithm: String,
    pub manifest: RunManifestV3,
    pub manifest_digest: String,
    pub points: Vec<TracePointV0>,
}

/// Failures produced while capturing a V2 characterization trace.
#[derive(Debug, Error)]
pub enum CharacterizationTraceErrorV2 {
    #[error("requested {requested} ticks, but characterization V2 is capped at {maximum}")]
    ExcessiveTickCount { requested: u64, maximum: u64 },
    #[error(transparent)]
    Manifest(#[from] RunManifestError),
    #[error(transparent)]
    Characterization(#[from] CharacterizationError),
    #[error(transparent)]
    Intervention(#[from] ScenarioRunError),
    #[error(transparent)]
    Step(#[from] scriptbots_core::WorldStepError),
    #[error("failed to encode characterization artifact: {0}")]
    Serialization(#[from] serde_json::Error),
}

impl CharacterizationTraceV2 {
    /// Capture tick zero and every boundary through `ticks` from a persistence-disabled world.
    ///
    /// When `world.config().persistence_interval` is nonzero, use
    /// [`Self::capture_with_scenario_and_session`] with the world's bound admission session.
    pub fn capture(
        identity: RunIdentityV1,
        scenario_id: impl Into<String>,
        world: &mut WorldState,
        ticks: u64,
    ) -> Result<Self, CharacterizationTraceErrorV2> {
        Self::capture_with_scenario(
            identity,
            ScenarioIdentityV0::caller_seeded(scenario_id),
            world,
            ticks,
        )
    }

    /// Capture a trace with explicit temporary scenario construction metadata.
    ///
    /// This direct stepping entry point is persistence-disabled-only. Persistence-enabled worlds
    /// must use [`Self::capture_with_scenario_and_session`] so no completed batch is discarded.
    pub fn capture_with_scenario(
        identity: RunIdentityV1,
        scenario: ScenarioIdentityV0,
        world: &mut WorldState,
        ticks: u64,
    ) -> Result<Self, CharacterizationTraceErrorV2> {
        Self::capture_with_scenario_and_step(
            identity,
            scenario,
            Vec::new(),
            world,
            ticks,
            |world| world.step(),
        )
    }

    /// Capture through the world's external persistence session with launch provenance.
    pub fn capture_with_scenario_and_session(
        identity: RunIdentityV1,
        scenario: ScenarioIdentityV0,
        config_overrides: Vec<precedence::ConfigFieldOverride>,
        world: &mut WorldState,
        persistence: &mut PersistenceAdmissionSession,
        ticks: u64,
    ) -> Result<Self, CharacterizationTraceErrorV2> {
        Self::capture_with_scenario_and_step(
            identity,
            scenario,
            config_overrides,
            world,
            ticks,
            |world| persistence.step(world),
        )
    }

    fn capture_with_scenario_and_step(
        identity: RunIdentityV1,
        scenario: ScenarioIdentityV0,
        config_overrides: Vec<precedence::ConfigFieldOverride>,
        world: &mut WorldState,
        ticks: u64,
        mut step: impl FnMut(&mut WorldState) -> Result<TickEvents, scriptbots_core::WorldStepError>,
    ) -> Result<Self, CharacterizationTraceErrorV2> {
        if ticks > MAX_CHARACTERIZATION_TICKS_V2 {
            return Err(CharacterizationTraceErrorV2::ExcessiveTickCount {
                requested: ticks,
                maximum: MAX_CHARACTERIZATION_TICKS_V2,
            });
        }

        let manifest = RunManifestV3::from_world_with_provenance(
            identity,
            scenario,
            world,
            BuildProvenanceV0::current(),
        )?
        .with_config_overrides(config_overrides);
        let manifest_bytes = manifest.canonical_json_bytes()?;
        let manifest_digest = manifest_digest("run-manifest-v3", &manifest_bytes);
        let mut points = Vec::with_capacity(usize::try_from(ticks).unwrap_or(0) + 1);
        let initial = world.characterization_digest_v0()?;
        points.push(TracePointV0 {
            tick: initial.tick.0,
            digest: initial,
            tick_events: None,
        });
        let mut current_config = manifest.normalized_config.clone();
        for _ in 0..ticks {
            let boundary = world.tick().0;
            apply_scenario_interventions(
                world,
                &mut current_config,
                &manifest.scenario.interventions,
                boundary,
            )?;
            let events = step(world)?;
            let digest = world.characterization_digest_v0()?;
            points.push(TracePointV0 {
                tick: digest.tick.0,
                digest,
                tick_events: Some(events),
            });
        }

        Ok(Self {
            schema: CHARACTERIZATION_TRACE_V2_SCHEMA.to_owned(),
            schema_version: 2,
            digest_algorithm: "fnv1a64-v0".to_owned(),
            manifest,
            manifest_digest,
            points,
        })
    }

    /// Serialize the trace to deterministic compact JSON bytes.
    pub fn canonical_json_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        canonical_json_bytes(self)
    }

    /// Serialize the trace to deterministic compact JSON text.
    pub fn canonical_json(&self) -> Result<String, serde_json::Error> {
        self.canonical_json_bytes()
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn validate_run_identity_text(
    field: &'static str,
    value: Option<&str>,
    maximum: usize,
) -> Result<(), RunManifestError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.trim().is_empty() {
        return Err(RunManifestError::BlankRunIdentityField { field });
    }
    if value.len() > maximum {
        return Err(RunManifestError::RunIdentityFieldTooLong {
            field,
            actual: value.len(),
            maximum,
        });
    }
    if value.chars().any(char::is_control) {
        return Err(RunManifestError::RunIdentityControlCharacter { field });
    }
    Ok(())
}

fn validate_scenario_identity(value: &str) -> Result<(), RunManifestError> {
    if value.trim().is_empty() {
        return Err(RunManifestError::EmptyScenarioIdentity);
    }
    if value.len() > MAX_SCENARIO_ID_BYTES {
        return Err(RunManifestError::ScenarioIdentityTooLong {
            actual: value.len(),
            maximum: MAX_SCENARIO_ID_BYTES,
        });
    }
    if value.chars().any(char::is_control) {
        return Err(RunManifestError::ScenarioIdentityControlCharacter);
    }
    Ok(())
}

fn validate_build_provenance_claim(build: &BuildProvenanceV0) -> Result<bool, RunManifestError> {
    let derived = build.derived_provenance_complete();
    if build.provenance_complete != derived {
        return Err(RunManifestError::InconsistentBuildProvenance {
            recorded: build.provenance_complete,
            derived,
        });
    }
    Ok(derived)
}

fn normalized_config(config: &ScriptBotsConfig) -> Result<serde_json::Value, RunManifestError> {
    let mut value = serde_json::to_value(config).map_err(RunManifestError::ConfigSerialization)?;
    normalize_json_value(&mut value);
    Ok(value)
}

fn normalize_json_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Array(values) => {
            for value in values {
                normalize_json_value(value);
            }
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = std::mem::take(map).into_iter().collect();
            entries.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
            for (key, mut value) in entries {
                normalize_json_value(&mut value);
                map.insert(key, value);
            }
        }
        serde_json::Value::Number(number) => {
            // serde_json's `arbitrary_precision` feature (enabled through a dependency) keeps
            // each number's source text and compares numbers by that text, so the same float
            // written as `1e-6` and as `0.000001` compared unequal (bd-vhqk). Integers are
            // exact already; floats are re-emitted in serde_json's shortest f64 form.
            if !number.is_i64()
                && !number.is_u64()
                && let Some(float) = number.as_f64()
                && let Some(canonical) = serde_json::Number::from_f64(float)
            {
                *number = canonical;
            }
        }
        _ => {}
    }
}

/// Deserialize a JSON value into the same canonical form [`normalize_json_value`] gives
/// a freshly built one, so a manifest read back from storage compares equal to its source.
fn deserialize_normalized_json<'de, D>(deserializer: D) -> Result<serde_json::Value, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut value = <serde_json::Value as serde::Deserialize>::deserialize(deserializer)?;
    normalize_json_value(&mut value);
    Ok(value)
}

fn canonical_json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, serde_json::Error> {
    let mut value = serde_json::to_value(value)?;
    normalize_json_value(&mut value);
    serde_json::to_vec(&value)
}

fn canonical_json_text<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    canonical_json_bytes(value).map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// Canonical serialization of an arbitrary JSON value.
pub fn canonical_json_value_bytes(value: &serde_json::Value) -> Result<Vec<u8>, serde_json::Error> {
    let mut value = value.clone();
    normalize_json_value(&mut value);
    serde_json::to_vec(&value)
}

/// The explicitly named non-reproducible execution block in a run manifest.
///
/// Holds the legitimately variable run-scoped execution fields:
/// allocation identity (`run_id`), timestamp (`started_at_unix_ms`),
/// duration budget (`requested_tick_budget`), and terminal-state policy (`live_run_policy`).
pub const NON_REPRODUCIBLE_MANIFEST_BLOCK: &str = "identity";

/// Errors returned when masking non-reproducible blocks from a manifest.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ManifestMaskError {
    /// An exclusion path was requested that is not the blessed non-reproducible block.
    #[error(
        "unknown or unauthorized mask exclusion: `{found}`; only `{NON_REPRODUCIBLE_MANIFEST_BLOCK}` may be masked"
    )]
    UnauthorizedExclusion {
        /// The unauthorized exclusion path.
        found: String,
    },
    /// The manifest JSON is missing the required non-reproducible block.
    #[error("manifest JSON is missing required non-reproducible block `{expected}`")]
    MissingBlock {
        /// Expected block name.
        expected: &'static str,
    },
    /// The input bytes could not be parsed as valid JSON.
    #[error("manifest JSON parse error: {0}")]
    Parse(String),
    /// The canonical masked document could not be serialized.
    #[error("manifest JSON canonical serialization error: {0}")]
    Serialization(String),
}

/// Mask the explicitly named non-reproducible block (`identity`) from canonical manifest JSON bytes.
///
/// Refuses any exclusion other than [`NON_REPRODUCIBLE_MANIFEST_BLOCK`].
pub fn mask_canonical_manifest_bytes(
    manifest_bytes: &[u8],
    exclusions: &[&str],
) -> Result<Vec<u8>, ManifestMaskError> {
    for &exclusion in exclusions {
        if exclusion != NON_REPRODUCIBLE_MANIFEST_BLOCK {
            return Err(ManifestMaskError::UnauthorizedExclusion {
                found: exclusion.to_owned(),
            });
        }
    }
    let mut value: serde_json::Value = serde_json::from_slice(manifest_bytes)
        .map_err(|e| ManifestMaskError::Parse(e.to_string()))?;

    let object = value.as_object_mut().ok_or_else(|| {
        ManifestMaskError::Parse("manifest root must be a JSON object".to_owned())
    })?;

    if object.remove(NON_REPRODUCIBLE_MANIFEST_BLOCK).is_none() {
        return Err(ManifestMaskError::MissingBlock {
            expected: NON_REPRODUCIBLE_MANIFEST_BLOCK,
        });
    }

    canonical_json_value_bytes(&value).map_err(|e| ManifestMaskError::Serialization(e.to_string()))
}

/// Errors returned while writing a manifest sidecar atomically to disk.
#[derive(Debug, Error)]
pub enum ManifestSidecarWriteError {
    /// Failed to create the destination's parent directory.
    #[error("failed to create parent directory for {path}: {source}")]
    CreateParentDirectory {
        /// Parent directory path.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Failed to write data to the temporary file.
    #[error("failed to write temporary manifest file {path}: {source}")]
    WriteTemp {
        /// Temporary file path.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Failed to fsync data to durable storage before renaming.
    #[error("failed to sync temporary manifest file {path}: {source}")]
    SyncTemp {
        /// Temporary file path.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Failed to atomically rename the temporary file over the target path.
    #[error("failed to atomically rename temporary manifest {temp} to {target}: {source}")]
    AtomicRename {
        /// Temporary source file path.
        temp: PathBuf,
        /// Target destination file path.
        target: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
}

/// Atomically write manifest bytes to `target_path`.
///
/// Ensures the parent directory exists, writes to a sibling temporary file,
/// flushes and fsyncs the file data, and atomically renames it to `target_path`.
/// If any step fails, cleans up the temporary file (if possible) and returns a typed error.
pub fn write_atomic_manifest_sidecar(
    target_path: &Path,
    encoded: &[u8],
) -> Result<(), ManifestSidecarWriteError> {
    let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent).map_err(|source| {
            ManifestSidecarWriteError::CreateParentDirectory {
                path: parent.to_path_buf(),
                source,
            }
        })?;
    }

    // ubs:ignore[rust.security.non-crypto-random] — manifest temporary filename suffix, not a security token.
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_path = parent.join(format!(
        ".run.manifest.json.tmp-{}-{}",
        std::process::id(),
        nonce
    ));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = std::fs::File::create(&temp_path)?;
        use std::io::Write;
        file.write_all(encoded)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(ManifestSidecarWriteError::WriteTemp {
            path: temp_path,
            source,
        });
    }

    std::fs::rename(&temp_path, target_path).map_err(|source| {
        let _ = std::fs::remove_file(&temp_path);
        ManifestSidecarWriteError::AtomicRename {
            temp: temp_path,
            target: target_path.to_path_buf(),
            source,
        }
    })?;

    Ok(())
}

fn parse_compile_time_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Some(true),
        "0" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn compile_time_text(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn embedded_source_revision(explicit: Option<&str>, rch: Option<&str>) -> Option<String> {
    compile_time_text(explicit).or_else(|| {
        // RCH also emits unknown, dirty and overlay stamps. None identifies the
        // exact source as a Git commit; never strip a qualifier to manufacture one.
        compile_time_text(rch)
            .filter(|revision| revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
    })
}

fn is_nonblank_text(value: &str) -> bool {
    !value.trim().is_empty()
}

fn tracked_toolchain_spec() -> String {
    RUST_TOOLCHAIN_TEXT
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("channel = \"")
                .and_then(|value| value.strip_suffix('"'))
        })
        .unwrap_or("unknown")
        .to_owned()
}

fn manifest_digest(domain: &str, bytes: &[u8]) -> String {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for byte in domain
        .as_bytes()
        .iter()
        .copied()
        .chain(std::iter::once(0))
        .chain(bytes.iter().copied())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("fnv1a64:{hash:016x}")
}

#[cfg(test)]
mod characterization_tests {
    use super::*;
    use scriptbots_core::{NullPersistence, PersistenceSessionError, WorldStepError};

    pub(crate) fn test_world(seed: Option<u64>) -> WorldState {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            initial_food: 0.25,
            food_respawn_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            rng_seed: seed,
            ..ScriptBotsConfig::default()
        })
        .expect("test world");
        for (x, y) in [(10.0, 10.0), (30.0, 30.0)] {
            let agent = scriptbots_core::AgentData {
                position: scriptbots_core::Position::new(x, y),
                ..scriptbots_core::AgentData::default()
            };
            world.try_spawn_agent(agent).expect("test agent is finite");
        }
        world
    }

    pub(crate) fn complete_test_build() -> BuildProvenanceV0 {
        BuildProvenanceV0 {
            package_name: "scriptbots-app".to_owned(),
            package_version: "0.1.0".to_owned(),
            source_revision: Some("0123456789abcdef".to_owned()),
            source_branch: Some("main".to_owned()),
            source_tree_clean: Some(true),
            source_status_digest: Some("fnv1a64:3333333333333333".to_owned()),
            source_diff_digest: Some("fnv1a64:4444444444444444".to_owned()),
            declared_toolchain: "nightly-2026-07-09".to_owned(),
            compiler_toolchain: Some("nightly-2026-07-09-test-target".to_owned()),
            rustc_vv: Some("rustc 1.99.0-nightly test".to_owned()),
            target_triple: Some(env!("SCRIPTBOTS_COMPILE_TARGET").to_owned()),
            toolchain_file_digest: "fnv1a64:1111111111111111".to_owned(),
            lockfile_digest: "fnv1a64:2222222222222222".to_owned(),
            compiled_features: vec!["fast-alloc".to_owned(), "ml".to_owned()],
            core: CoreBuildIdentityV0 {
                parallel: true,
                simd_wide: true,
                rayon_threads: 8,
                target_arch: "x86_64".to_owned(),
                target_os: "linux".to_owned(),
                target_family: "unix".to_owned(),
                target_endian: "little".to_owned(),
                pointer_width: 64,
            },
            rustflags: None,
            rayon_num_threads: Some("1".to_owned()),
            scriptbots_max_threads: Some("1".to_owned()),
            provenance_complete: true,
            warnings: Vec::new(),
        }
    }

    pub(crate) fn test_run_identity(run_id: u128) -> RunIdentityV1 {
        RunIdentityV1::new(RunId::new(run_id), 1_752_515_200_000, Some(256), None)
    }

    #[test]
    fn same_run_continuation_binds_complete_build_identity_but_allows_thread_counts() {
        let recorded = complete_test_build();
        assert!(recorded.permits_same_run_continuation(&recorded));
        let mut threads = recorded.clone();
        threads.rayon_num_threads = Some("2".to_owned());
        threads.scriptbots_max_threads = None;
        threads.core.rayon_threads = 2;
        assert!(recorded.permits_same_run_continuation(&threads));
        assert!(threads.permits_same_run_continuation(&recorded));

        let original = serde_json::to_value(&recorded).unwrap();
        for (field, replacement) in [
            ("/package_name", serde_json::json!("different-app")),
            ("/package_version", serde_json::json!("0.99.0")),
            ("/source_revision", serde_json::json!("fedcba9876543210")),
            ("/source_branch", serde_json::json!("different-branch")),
            (
                "/source_status_digest",
                serde_json::json!("fnv1a64:5555555555555555"),
            ),
            (
                "/source_diff_digest",
                serde_json::json!("fnv1a64:6666666666666666"),
            ),
            (
                "/declared_toolchain",
                serde_json::json!("nightly-2026-08-31"),
            ),
            (
                "/compiler_toolchain",
                serde_json::json!("different-compiler"),
            ),
            (
                "/rustc_vv",
                serde_json::json!("different compiler identity"),
            ),
            (
                "/target_triple",
                serde_json::json!("different-target-triple"),
            ),
            (
                "/toolchain_file_digest",
                serde_json::json!("fnv1a64:7777777777777777"),
            ),
            (
                "/lockfile_digest",
                serde_json::json!("fnv1a64:8888888888888888"),
            ),
            ("/compiled_features", serde_json::json!(["ml"])),
            ("/rustflags", serde_json::json!("-C target-cpu=native")),
            ("/core/parallel", serde_json::json!(false)),
            ("/core/simd_wide", serde_json::json!(false)),
            ("/core/target_arch", serde_json::json!("aarch64")),
            ("/core/target_os", serde_json::json!("macos")),
            ("/core/target_family", serde_json::json!("wasm")),
            ("/core/target_endian", serde_json::json!("big")),
            ("/core/pointer_width", serde_json::json!(32)),
        ] {
            let mut value = original.clone();
            *value.pointer_mut(field).unwrap() = replacement;
            let candidate: BuildProvenanceV0 = serde_json::from_value(value).unwrap();
            assert_ne!(
                candidate, recorded,
                "the {field} control must change identity"
            );
            assert!(candidate.derived_provenance_complete(), "{field}");
            assert!(
                !recorded.permits_same_run_continuation(&candidate),
                "{field}"
            );
            assert!(
                !candidate.permits_same_run_continuation(&recorded),
                "{field}"
            );
        }
    }

    #[test]
    fn same_run_continuation_refuses_equal_missing_dirty_and_forged_provenance() {
        let original = serde_json::to_value(complete_test_build()).unwrap();
        for (field, replacement) in [
            ("/source_revision", serde_json::Value::Null),
            ("/source_tree_clean", serde_json::Value::Null),
            ("/source_tree_clean", serde_json::json!(false)),
            ("/source_status_digest", serde_json::Value::Null),
            ("/source_diff_digest", serde_json::Value::Null),
            ("/rustc_vv", serde_json::Value::Null),
            ("/target_triple", serde_json::Value::Null),
            ("/declared_toolchain", serde_json::json!(" ")),
            ("/toolchain_file_digest", serde_json::json!("")),
            ("/lockfile_digest", serde_json::json!("")),
        ] {
            let mut value = original.clone();
            *value.pointer_mut(field).unwrap() = replacement;
            let mut incomplete: BuildProvenanceV0 = serde_json::from_value(value).unwrap();
            assert!(!incomplete.derived_provenance_complete(), "{field}");
            assert!(
                incomplete.provenance_complete,
                "exercise a forged true claim"
            );
            assert!(
                !incomplete.permits_same_run_continuation(&incomplete),
                "{field}"
            );
            incomplete.provenance_complete = false;
            assert!(
                !incomplete.permits_same_run_continuation(&incomplete),
                "{field}"
            );
        }
        let mut understated = complete_test_build();
        understated.provenance_complete = false;
        assert!(!understated.permits_same_run_continuation(&understated));
    }

    #[test]
    fn current_build_provenance_uses_only_embedded_inputs_and_derives_its_claim() {
        let build = BuildProvenanceV0::current();

        assert_eq!(
            build.source_revision,
            embedded_source_revision(
                option_env!("SCRIPTBOTS_SOURCE_REVISION"),
                option_env!("RCH_BUILD_SOURCE"),
            )
        );
        assert_eq!(
            build.source_branch,
            compile_time_text(option_env!("SCRIPTBOTS_SOURCE_BRANCH"))
        );
        assert_eq!(
            build.source_status_digest,
            compile_time_text(option_env!("SCRIPTBOTS_SOURCE_STATUS_DIGEST"))
        );
        assert_eq!(
            build.source_diff_digest,
            compile_time_text(option_env!("SCRIPTBOTS_SOURCE_DIFF_DIGEST"))
        );
        assert_eq!(
            build.rustc_vv,
            compile_time_text(option_env!("SCRIPTBOTS_RUSTC_VV"))
                .or_else(|| compile_time_text(Some(CARGO_BUILD_RUSTC_VV)))
        );
        assert_eq!(
            build.target_triple.as_deref(),
            Some(env!("SCRIPTBOTS_COMPILE_TARGET"))
        );
        assert_eq!(
            build.provenance_complete,
            build.derived_provenance_complete()
        );

        let mut expected_features = [
            (cfg!(feature = "bevy_render"), "bevy_render"),
            (cfg!(feature = "brain-ft"), "brain-ft"),
            (cfg!(feature = "fast-alloc"), "fast-alloc"),
            (cfg!(feature = "gui"), "gui"),
            (cfg!(feature = "llm-anthropic"), "llm-anthropic"),
            (cfg!(feature = "ml"), "ml"),
            (cfg!(feature = "neuro"), "neuro"),
        ]
        .into_iter()
        .filter_map(|(enabled, feature)| enabled.then_some(feature.to_owned()))
        .collect::<Vec<_>>();
        expected_features.sort_unstable();
        assert_eq!(build.compiled_features, expected_features);
    }

    #[test]
    fn embedded_source_provenance_preserves_explicit_precedence_and_unknown_inputs() {
        let rch_revision = "0123456789abcdef0123456789abcdef01234567";
        for (explicit, rch, expected) in [
            (
                Some("explicit-revision"),
                Some(rch_revision),
                Some("explicit-revision"),
            ),
            (Some("explicit-revision"), None, Some("explicit-revision")),
            (None, Some(rch_revision), Some(rch_revision)),
            (
                Some(" \t"),
                Some(" 0123456789abcdef0123456789abcdef01234567\n"),
                Some(rch_revision),
            ),
            (None, None, None),
            (Some(" \t"), Some("\n"), None),
            (None, Some("unknown"), None),
            (
                None,
                Some("0123456789abcdef0123456789abcdef01234567-dirty"),
                None,
            ),
            (
                None,
                Some("0123456789abcdef0123456789abcdef01234567-overlay-deadbeef"),
                None,
            ),
        ] {
            assert_eq!(
                embedded_source_revision(explicit, rch).as_deref(),
                expected,
                "explicit={explicit:?}, rch={rch:?}"
            );
        }
    }

    #[test]
    fn brain_telemetry_round_trip_uses_stable_agent_uid() {
        let telemetry = scriptbots_brain::BrainTelemetry {
            agent: scriptbots_core::AgentUid(0xfeed_beef),
            tick: scriptbots_core::Tick(17),
            energy_spent: 0.25,
        };
        let encoded = serde_json::to_vec(&telemetry).expect("encode brain telemetry");
        let decoded: scriptbots_brain::BrainTelemetry =
            serde_json::from_slice(&encoded).expect("decode brain telemetry");
        assert_eq!(decoded, telemetry);
        let value: serde_json::Value =
            serde_json::from_slice(&encoded).expect("inspect brain telemetry");
        assert_eq!(value["agent"], 0xfeed_beef_u64);
    }

    #[test]
    fn spread_founders_are_seed_deterministic_and_cover_the_world() {
        let place = |seed: u64| {
            let mut world = WorldState::new(scriptbots_core::ScriptBotsConfig {
                rng_seed: Some(seed),
                persistence_interval: 0,
                ..scriptbots_core::ScriptBotsConfig::default()
            })
            .expect("world");
            let keys = install_brains(&mut world, BrainPreset::Mlp)
                .expect("brains")
                .population;
            seed_founders(&mut world, &keys, FounderRecipe::Spread).expect("spread founders");
            let (width, height) = (
                world.config().world_width as f32,
                world.config().world_height as f32,
            );
            let positions: Vec<(f32, f32)> = world
                .agents()
                .columns()
                .positions()
                .iter()
                .map(|p| (p.x, p.y))
                .collect();
            (positions, width, height)
        };
        let (first, width, height) = place(11);
        let (again, _, _) = place(11);
        let (other, _, _) = place(12);
        assert_eq!(first.len(), SPREAD_FOUNDER_COUNT);
        assert_eq!(first, again, "same seed, same founders");
        assert_ne!(first, other, "a different seed places founders differently");
        let quadrants: std::collections::BTreeSet<(bool, bool)> = first
            .iter()
            .map(|&(x, y)| {
                assert!((0.0..width).contains(&x) && (0.0..height).contains(&y));
                (x < width / 2.0, y < height / 2.0)
            })
            .collect();
        assert_eq!(
            quadrants.len(),
            4,
            "founders reach every quadrant: {first:?}"
        );
        assert_eq!(
            FounderRecipe::from_population_recipe(&format!(
                "{};brain=mlp",
                FounderRecipe::Spread.id()
            )),
            Some(FounderRecipe::Spread)
        );
        assert_eq!(
            FounderRecipe::from_population_recipe("caller_seeded_world_v0"),
            None
        );
    }

    #[test]
    fn normalized_json_numbers_compare_by_value_not_source_text() {
        // Same float, two source texts: equal only after normalization (bd-vhqk).
        let mut exponent: serde_json::Value =
            serde_json::from_str(r#"{"rate": 1e-6, "count": 7}"#).expect("parse exponent");
        let mut decimal: serde_json::Value =
            serde_json::from_str(r#"{"rate": 0.000001, "count": 7}"#).expect("parse decimal");
        normalize_json_value(&mut exponent);
        normalize_json_value(&mut decimal);
        assert_eq!(exponent, decimal);
        assert_eq!(exponent["count"], 7, "integers keep their exact value");

        // A config holding an exponent-form f32 survives the manifest's text round trip.
        let config = scriptbots_core::ScriptBotsConfig {
            reproduction_rate_herbivore: 0.000_001,
            ..scriptbots_core::ScriptBotsConfig::default()
        };
        let built = normalized_config(&config).expect("normalize config");
        let text = canonical_json_text(&built).expect("canonical text");
        let reread: serde_json::Value = serde_json::from_str(&text).expect("reparse");
        let mut renormalized = reread.clone();
        normalize_json_value(&mut renormalized);
        assert_eq!(renormalized, built);
        let mut twice = built.clone();
        normalize_json_value(&mut twice);
        assert_eq!(twice, built, "normalization is idempotent");
    }

    #[test]
    fn canonical_json_sorts_nested_keys_and_round_trips_manifest() {
        let input = serde_json::json!({
            "z": {"beta": 2, "alpha": 1},
            "a": [{"right": true, "left": false}]
        });
        let bytes = canonical_json_value_bytes(&input).expect("canonical JSON");
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            r#"{"a":[{"left":false,"right":true}],"z":{"alpha":1,"beta":2}}"#
        );

        let mut world = test_world(Some(17));
        let mut identity = test_run_identity(0x17);
        identity.experiment_id = Some("canonical-experiment".to_owned());
        identity.variant_id = Some("variant-a".to_owned());
        let manifest = RunManifestV3::from_world_with_provenance(
            identity.clone(),
            ScenarioIdentityV0::caller_seeded("canonical-test"),
            &world,
            complete_test_build(),
        )
        .expect("manifest");
        let normalized_config_bytes =
            canonical_json_bytes(&manifest.normalized_config).expect("canonical config bytes");
        assert_eq!(
            manifest.config_digest,
            format!("blake3:{}", blake3::hash(&normalized_config_bytes).to_hex())
        );
        assert_eq!(manifest.config_digest_encoding, "blake3-canonical-json-v1");
        assert_eq!(manifest.normalized_config["locomotion_model"], "legacy");
        assert!(
            manifest.normalized_config["sense_max_neighbors"].is_null(),
            "the retired neighbor normalizer must not survive in run provenance"
        );
        let mut differential_config = world.config().clone();
        differential_config.locomotion_model = scriptbots_core::LocomotionModel::Differential;
        world
            .apply_config_update(differential_config)
            .expect("select differential locomotion");
        let differential_manifest = RunManifestV3::from_world_with_provenance(
            identity,
            ScenarioIdentityV0::caller_seeded("canonical-test"),
            &world,
            complete_test_build(),
        )
        .expect("differential manifest");
        assert_eq!(
            differential_manifest.normalized_config["locomotion_model"],
            "differential"
        );
        assert_ne!(manifest.config_digest, differential_manifest.config_digest);
        assert_eq!(manifest.random_streams.root_seed, manifest.root_seed);
        assert_eq!(
            manifest.agent_substream_protocol.root_seed(),
            manifest.root_seed
        );
        assert_eq!(
            manifest
                .agent_rng_counters
                .iter()
                .map(|state| state.agent_uid().get())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        let encoded = manifest.canonical_json_bytes().expect("manifest JSON");
        let storage_record = manifest.to_storage_record().expect("storage projection");
        assert_eq!(
            storage_record.rng_algorithm,
            manifest.random_streams.algorithm
        );
        assert_eq!(storage_record.rng_version, manifest.random_streams.version);
        assert_eq!(
            storage_record.manifest_json,
            manifest.canonical_json().expect("canonical manifest text")
        );
        assert_eq!(
            storage_record.normalized_config_json,
            canonical_json_text(&manifest.normalized_config).expect("canonical config text")
        );
        assert_eq!(
            storage_record.brain_roster_json,
            canonical_json_text(&manifest.brain_roster).expect("canonical roster text")
        );
        let decoded: RunManifestV3 = serde_json::from_slice(&encoded).expect("round trip");
        assert_eq!(manifest, decoded);
        assert_eq!(
            decoded.canonical_json_bytes().expect("re-encoded manifest"),
            encoded,
            "canonical bytes must survive the typed round trip"
        );
        let encoded_value: serde_json::Value =
            serde_json::from_slice(&encoded).expect("manifest schema");
        assert_eq!(
            encoded_value["limitations"]["checkpoint_replay_guarantee"].as_bool(),
            Some(false),
            "core science replay must not advertise unverified full host/session continuation"
        );
        assert_eq!(
            encoded_value["limitations"]["rng_state_restorable"].as_bool(),
            Some(true),
            "withholding checkpoint continuation must not hide restorable RNG state"
        );
        let encoded_object = encoded_value.as_object().expect("manifest object");
        assert_eq!(
            encoded_object
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "agent_rng_counters",
                "agent_substream_protocol",
                "brain_roster",
                "build",
                "config_digest",
                "config_digest_encoding",
                "identity",
                "limitations",
                "next_agent_uid",
                "next_birth_ordinal",
                "next_spawn_ordinal",
                "normalized_config",
                "purpose",
                "random_streams",
                "reproducible",
                "root_seed",
                "scenario",
                "schema",
                "schema_version",
                "warnings",
            ]
        );
        assert_eq!(
            encoded_value["agent_substream_protocol"]
                .as_object()
                .expect("agent substream protocol object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "algorithm",
                "codec_version",
                "root_seed",
                "stream_algorithm",
                "version",
            ]
        );
        assert_eq!(
            encoded_value["agent_rng_counters"]
                .as_array()
                .expect("agent counter records")
                .iter()
                .map(|record| record["agent_uid"].as_u64().expect("counter UID"))
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(
            encoded_value["agent_rng_counters"][0]
                .as_object()
                .expect("agent counter record")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["agent_uid", "counters"]
        );
        assert_eq!(
            encoded_value["agent_rng_counters"][0]["counters"]
                .as_object()
                .expect("agent counters object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["birth", "brain_initialization", "reproduction_attempt"]
        );
        assert_eq!(encoded_value["schema"], RUN_MANIFEST_V3_SCHEMA);
        assert_eq!(encoded_value["schema_version"], 3);
        assert_eq!(
            encoded_value["identity"]["experiment_id"],
            "canonical-experiment"
        );
        assert_eq!(encoded_value["identity"]["variant_id"], "variant-a");
        assert_eq!(
            encoded_value["identity"]["run_id"],
            "00000000000000000000000000000017"
        );
    }

    #[test]
    fn run_identity_preserves_max_budget_and_strict_run_id_wire_form() {
        let world = test_world(Some(18));
        let mut identity =
            RunIdentityV1::new(RunId::new(u128::MAX), u64::MAX, Some(u64::MAX), None);
        identity.experiment_id = Some("experiment-max".to_owned());
        identity.variant_id = Some("variant-max".to_owned());
        let manifest = RunManifestV3::from_world_with_provenance(
            identity,
            ScenarioIdentityV0::caller_seeded("identity-max"),
            &world,
            complete_test_build(),
        )
        .expect("maximum unsigned identity values are valid");
        let encoded = manifest.canonical_json_bytes().expect("identity JSON");
        let value: serde_json::Value = serde_json::from_slice(&encoded).expect("identity wire");

        assert_eq!(
            value["identity"]["run_id"],
            "ffffffffffffffffffffffffffffffff"
        );
        assert_eq!(value["identity"]["started_at_unix_ms"], u64::MAX);
        assert_eq!(value["identity"]["requested_tick_budget"], u64::MAX);
        assert_eq!(value["identity"]["experiment_id"], "experiment-max");
        assert_eq!(value["identity"]["variant_id"], "variant-max");
        assert!(value["identity"]["live_run_policy"].is_null());
    }

    #[test]
    fn run_identity_accepts_an_explicit_live_policy_without_a_finite_budget() {
        let world = test_world(Some(20));
        let identity = RunIdentityV1::new(
            RunId::new(0x20),
            1_752_515_200_020,
            None,
            Some("operator-controlled-until-stop-v1".to_owned()),
        );
        let manifest = RunManifestV3::from_world_with_provenance(
            identity,
            ScenarioIdentityV0::caller_seeded("live-identity"),
            &world,
            complete_test_build(),
        )
        .expect("an explicit live policy is a complete execution boundary");

        assert_eq!(manifest.identity.requested_tick_budget, None);
        assert_eq!(
            manifest.identity.live_run_policy.as_deref(),
            Some("operator-controlled-until-stop-v1")
        );
    }

    #[test]
    fn run_identity_rejects_blank_or_oversized_text_fields() {
        let world = test_world(Some(19));
        let manifest_error = |identity| {
            RunManifestV3::from_world_with_provenance(
                identity,
                ScenarioIdentityV0::caller_seeded("invalid-identity"),
                &world,
                complete_test_build(),
            )
            .expect_err("invalid identity text must be rejected")
        };

        let zero_run = RunIdentityV1::new(RunId::new(0), 0, Some(1), None);
        assert!(matches!(
            manifest_error(zero_run),
            RunManifestError::ZeroRunId
        ));

        let missing_boundary = RunIdentityV1::new(RunId::new(0x1900), 0, None, None);
        assert!(matches!(
            manifest_error(missing_boundary),
            RunManifestError::MissingRunExecutionBoundary
        ));

        let conflicting_boundaries = RunIdentityV1::new(
            RunId::new(0x1901),
            0,
            Some(10),
            Some("operator-controlled-v1".to_owned()),
        );
        assert!(matches!(
            manifest_error(conflicting_boundaries),
            RunManifestError::ConflictingRunExecutionBoundaries
        ));

        let mut blank_experiment = test_run_identity(0x1902);
        blank_experiment.experiment_id = Some(" \t ".to_owned());
        assert!(matches!(
            manifest_error(blank_experiment),
            RunManifestError::BlankRunIdentityField {
                field: "experiment_id"
            }
        ));

        let mut blank_variant = test_run_identity(0x1903);
        blank_variant.variant_id = Some("\n".to_owned());
        assert!(matches!(
            manifest_error(blank_variant),
            RunManifestError::BlankRunIdentityField {
                field: "variant_id"
            }
        ));

        let blank_policy = RunIdentityV1::new(RunId::new(0x1904), 0, None, Some("   ".to_owned()));
        assert!(matches!(
            manifest_error(blank_policy),
            RunManifestError::BlankRunIdentityField {
                field: "live_run_policy"
            }
        ));

        let mut oversized_variant = test_run_identity(0x1905);
        oversized_variant.variant_id = Some("v".repeat(MAX_RUN_IDENTITY_ID_BYTES + 1));
        assert!(matches!(
            manifest_error(oversized_variant),
            RunManifestError::RunIdentityFieldTooLong {
                field: "variant_id",
                actual,
                maximum: MAX_RUN_IDENTITY_ID_BYTES,
            } if actual == MAX_RUN_IDENTITY_ID_BYTES + 1
        ));

        let mut controlled_experiment = test_run_identity(0x1906);
        controlled_experiment.experiment_id = Some("experiment\u{0000}hidden".to_owned());
        assert!(matches!(
            manifest_error(controlled_experiment),
            RunManifestError::RunIdentityControlCharacter {
                field: "experiment_id"
            }
        ));

        let scenario_error = |id: String| {
            RunManifestV3::from_world_with_provenance(
                test_run_identity(0x1907),
                ScenarioIdentityV0::caller_seeded(id),
                &world,
                complete_test_build(),
            )
            .expect_err("invalid scenario identity must be rejected")
        };
        assert!(matches!(
            scenario_error("scenario\u{0000}hidden".to_owned()),
            RunManifestError::ScenarioIdentityControlCharacter
        ));
        assert!(matches!(
            scenario_error("s".repeat(MAX_SCENARIO_ID_BYTES + 1)),
            RunManifestError::ScenarioIdentityTooLong {
                actual,
                maximum: MAX_SCENARIO_ID_BYTES,
            } if actual == MAX_SCENARIO_ID_BYTES + 1
        ));
    }

    #[test]
    fn bd_yw1j_bootstrap_evidence_is_explicit_validated_and_schema_tagged() {
        let world = test_world(Some(0xB007_57A4));
        let start = world.world_digest_v1().expect("tick-zero start digest");
        let base = RunManifestV3::from_world_with_provenance(
            test_run_identity(0xB007_57A4),
            ScenarioIdentityV0::caller_seeded("zero-bootstrap"),
            &world,
            complete_test_build(),
        )
        .expect("base manifest");
        assert_eq!(base.schema, RUN_MANIFEST_V3_SCHEMA);
        assert!(base.bootstrap_evidence.is_none());

        let manifest = base
            .clone()
            .with_bootstrap_evidence(BootstrapEvidenceV0 {
                requested: 0,
                completed: 0,
                start: start.clone(),
                end: start.clone(),
            })
            .expect("zero bootstrap evidence");
        assert_eq!(manifest.schema, RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA);
        assert_eq!(
            RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA, "scriptbots.run-manifest.v3.6",
            "WorldDigestV1.7 bootstrap evidence requires the reviewed V3.6 wire"
        );
        let evidence = manifest
            .bootstrap_evidence
            .as_ref()
            .expect("attached bootstrap evidence");
        assert_eq!((evidence.requested, evidence.completed), (0, 0));
        assert_eq!((evidence.start.tick.0, evidence.end.tick.0), (0, 0));
        assert_eq!(evidence.start, evidence.end);

        let encoded = manifest.canonical_json_bytes().expect("evidence JSON");
        let decoded: RunManifestV3 = serde_json::from_slice(&encoded).expect("evidence round trip");
        assert_eq!(decoded, manifest);
        let value: serde_json::Value = serde_json::from_slice(&encoded).expect("evidence wire");
        assert_eq!(value["schema"], RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA);
        assert_eq!(
            value["bootstrap_evidence"]
                .as_object()
                .expect("bootstrap evidence object")
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["completed", "end", "requested", "start"],
            "bootstrap evidence wire changes require another schema boundary"
        );

        let unrelated_start = test_world(Some(0xB007_57A5))
            .world_digest_v1()
            .expect("unrelated valid tick-zero digest");
        let counters_mismatch = base
            .clone()
            .with_bootstrap_evidence(BootstrapEvidenceV0 {
                requested: 0,
                completed: 0,
                start: unrelated_start.clone(),
                end: unrelated_start,
            })
            .expect_err("bootstrap start must bind the manifest's launch counters");
        assert!(matches!(
            counters_mismatch,
            RunManifestError::BootstrapCounterDigestMismatch { .. }
        ));

        let request_mismatch = base
            .clone()
            .with_bootstrap_evidence(BootstrapEvidenceV0 {
                requested: 1,
                completed: 1,
                start: start.clone(),
                end: start.clone(),
            })
            .expect_err("scenario request mismatch must fail");
        assert!(matches!(
            request_mismatch,
            RunManifestError::BootstrapRequestMismatch {
                scenario_requested: 0,
                evidence_requested: 1,
            }
        ));

        let completion_mismatch = base
            .clone()
            .with_bootstrap_evidence(BootstrapEvidenceV0 {
                requested: 0,
                completed: 1,
                start: start.clone(),
                end: start.clone(),
            })
            .expect_err("partial bootstrap evidence must fail");
        assert!(matches!(
            completion_mismatch,
            RunManifestError::BootstrapCompletionMismatch {
                requested: 0,
                completed: 1,
            }
        ));

        let different_zero = test_world(Some(0xB007_57A5))
            .world_digest_v1()
            .expect("different tick-zero digest");
        let zero_changed = base
            .with_bootstrap_evidence(BootstrapEvidenceV0 {
                requested: 0,
                completed: 0,
                start,
                end: different_zero,
            })
            .expect_err("zero bootstrap cannot change state");
        assert!(matches!(
            zero_changed,
            RunManifestError::BootstrapZeroChanged
        ));
    }

    #[test]
    fn bootstrap_evidence_counts_real_world_transitions() {
        let mut world = test_world(Some(0xB007_57A6));
        let start = world.world_digest_v1().expect("start digest");
        world.step().expect("one bootstrap transition");
        let end = world.world_digest_v1().expect("end digest");
        let mut scenario = ScenarioIdentityV0::caller_seeded("one-bootstrap");
        scenario.bootstrap_ticks = 1;
        let manifest = RunManifestV3::from_world_with_provenance(
            test_run_identity(0xB007_57A6),
            scenario,
            &test_world(Some(0xB007_57A6)),
            complete_test_build(),
        )
        .expect("launch-state manifest")
        .with_bootstrap_evidence(BootstrapEvidenceV0 {
            requested: 1,
            completed: 1,
            start,
            end,
        })
        .expect("one-tick evidence");
        let evidence = manifest
            .bootstrap_evidence
            .expect("attached one-tick evidence");
        assert_eq!((evidence.start.tick.0, evidence.end.tick.0), (0, 1));
        assert_ne!(evidence.start.overall, evidence.end.overall);
    }

    #[test]
    fn manifests_are_stable_and_lists_are_sorted() {
        let mut build = complete_test_build();
        build.compiled_features = vec!["neuro".to_owned(), "gui".to_owned()];
        build.compiled_features.sort_unstable();
        let world_a = test_world(Some(33));
        let world_b = test_world(Some(33));
        let scenario = ScenarioIdentityV0::caller_seeded("stable-test");
        let identity = test_run_identity(33);
        let manifest_a = RunManifestV3::from_world_with_provenance(
            identity.clone(),
            scenario.clone(),
            &world_a,
            build.clone(),
        )
        .expect("manifest A");
        let manifest_b =
            RunManifestV3::from_world_with_provenance(identity, scenario, &world_b, build)
                .expect("manifest B");
        assert_eq!(
            manifest_a.canonical_json_bytes().expect("manifest A JSON"),
            manifest_b.canonical_json_bytes().expect("manifest B JSON")
        );
        assert!(
            manifest_a
                .build
                .compiled_features
                .windows(2)
                .all(|pair| pair[0] <= pair[1])
        );
        assert!(
            manifest_a
                .brain_roster
                .windows(2)
                .all(|pair| pair[0].registry_key < pair[1].registry_key)
        );
    }

    #[test]
    fn launch_manifest_and_audit_observe_closed_world_transition() {
        let mut world = test_world(Some(34));
        let build = complete_test_build();
        let scenario = ScenarioIdentityV0::caller_seeded("closed-policy-test");
        let identity = test_run_identity(34);
        let open_manifest = RunManifestV3::from_world_with_provenance(
            identity.clone(),
            scenario.clone(),
            &world,
            build.clone(),
        )
        .expect("open manifest");
        assert_eq!(open_manifest.normalized_config["closed"], false);

        world.set_closed(true).expect("close manifest world");
        let closed_manifest =
            RunManifestV3::from_world_with_provenance(identity, scenario, &world, build)
                .expect("closed manifest");

        assert!(world.is_closed());
        assert_eq!(world.config_revision(), 1);
        assert_eq!(closed_manifest.normalized_config["closed"], true);
        assert_ne!(open_manifest.config_digest, closed_manifest.config_digest);
        assert_eq!(
            world.config_audit(),
            [scriptbots_core::ConfigAuditEntry {
                tick: 0,
                patch: serde_json::json!({ "closed": true }),
            }]
        );
    }

    #[test]
    fn manifest_capture_rejects_evolved_worlds_at_the_launch_boundary() {
        let mut world = test_world(Some(0x1A0C_B0A0));
        world.step().expect("advance beyond launch");

        let error = RunManifestV3::from_world_with_provenance(
            test_run_identity(0x1A0C_B0A0),
            ScenarioIdentityV0::caller_seeded("evolved-world"),
            &world,
            complete_test_build(),
        )
        .expect_err("an evolved world cannot be serialized as launch provenance");

        assert!(matches!(
            error,
            RunManifestError::LaunchBoundary {
                tick: 1,
                live_agents: 2,
                allocated_agents: 2,
            }
        ));
    }

    #[test]
    fn manifest_rejects_entropy_seed_and_marks_provenance_gaps() {
        let entropy_world = test_world(None);
        assert!(matches!(
            RunManifestV3::from_world_with_provenance(
                test_run_identity(1),
                ScenarioIdentityV0::caller_seeded("entropy"),
                &entropy_world,
                complete_test_build(),
            ),
            Err(RunManifestError::MissingExplicitSeed)
        ));

        let mut incomplete = complete_test_build();
        incomplete.source_revision = None;
        incomplete.source_tree_clean = None;
        incomplete.source_status_digest = None;
        incomplete.source_diff_digest = None;
        incomplete.rustc_vv = None;
        incomplete.provenance_complete = false;
        incomplete.warnings = vec!["provenance deliberately incomplete".to_owned()];
        let world = test_world(Some(5));
        let manifest = RunManifestV3::from_world_with_provenance(
            test_run_identity(5),
            ScenarioIdentityV0::caller_seeded("incomplete"),
            &world,
            incomplete,
        )
        .expect("incomplete manifest");
        assert!(!manifest.reproducible);
        assert_eq!(manifest.warnings, ["provenance deliberately incomplete"]);
    }

    #[test]
    fn inconsistent_provenance_and_reproducibility_claims_are_rejected() {
        let world = test_world(Some(0xC1A1_0001));
        let mut inconsistent_build = complete_test_build();
        inconsistent_build.rustc_vv = None;
        assert!(!inconsistent_build.derived_provenance_complete());
        assert!(inconsistent_build.provenance_complete);

        let error = RunManifestV3::from_world_with_provenance(
            test_run_identity(0xC1A1_0001),
            ScenarioIdentityV0::caller_seeded("inconsistent-build"),
            &world,
            inconsistent_build,
        )
        .expect_err("a stored completeness flag must not override missing evidence");
        assert!(matches!(
            error,
            RunManifestError::InconsistentBuildProvenance {
                recorded: true,
                derived: false,
            }
        ));

        let mut manifest = RunManifestV3::from_world_with_provenance(
            test_run_identity(0xC1A1_0002),
            ScenarioIdentityV0::caller_seeded("mutated-claim"),
            &world,
            complete_test_build(),
        )
        .expect("consistent manifest");
        let mut continuation_incomplete = manifest.clone();
        continuation_incomplete.schema = "scriptbots.run-manifest.v3".to_owned();
        let error = continuation_incomplete
            .to_storage_record()
            .expect_err("legacy V3 lacks agent-keyed continuation state");
        assert!(matches!(
            error,
            RunManifestError::ContinuationIncompleteSchema { ref found }
                if found == "scriptbots.run-manifest.v3"
        ));
        let mut prior_bootstrap = manifest.clone();
        prior_bootstrap.schema = "scriptbots.run-manifest.v3.4".to_owned();
        let error = prior_bootstrap
            .to_storage_record()
            .expect_err("V3.4 embeds a superseded WorldDigest contract");
        assert!(matches!(
            error,
            RunManifestError::SupersededBootstrapSchema {
                ref found,
                embedded_world_digest,
            } if found == "scriptbots.run-manifest.v3.4"
                && embedded_world_digest == "WorldDigestV1.5"
        ));
        let mut prior_bootstrap = manifest.clone();
        prior_bootstrap.schema = "scriptbots.run-manifest.v3.5".to_owned();
        let error = prior_bootstrap
            .to_storage_record()
            .expect_err("V3.5 embeds the superseded WorldDigestV1.6 contract");
        assert!(matches!(
            error,
            RunManifestError::SupersededBootstrapSchema {
                ref found,
                embedded_world_digest,
            } if found == "scriptbots.run-manifest.v3.5"
                && embedded_world_digest == "WorldDigestV1.6"
        ));
        let mut missing_counter = manifest.clone();
        missing_counter.agent_rng_counters.pop();
        let error = missing_counter
            .to_storage_record()
            .expect_err("every launch UID requires one continuation record");
        assert!(matches!(
            error,
            RunManifestError::AgentRngCounterCount {
                found: 1,
                expected: 2,
            }
        ));
        let mut reordered_counters = manifest.clone();
        reordered_counters.agent_rng_counters.reverse();
        let error = reordered_counters
            .to_storage_record()
            .expect_err("counter records must remain in strict UID order");
        assert!(matches!(
            error,
            RunManifestError::AgentRngCounterOrder {
                index: 1,
                previous: 2,
                found: 1,
            }
        ));
        let mut mismatched_protocol_json =
            serde_json::to_value(&manifest).expect("manifest JSON value");
        mismatched_protocol_json["agent_substream_protocol"]["root_seed"] =
            serde_json::json!(manifest.root_seed ^ 1);
        let mismatched_protocol: RunManifestV3 =
            serde_json::from_value(mismatched_protocol_json).expect("strict protocol shape");
        let error = mismatched_protocol
            .to_storage_record()
            .expect_err("protocol root must match the domain-stream root");
        assert!(matches!(
            error,
            RunManifestError::AgentSubstreamProtocol { .. }
        ));
        let mut unknown_counter_field =
            serde_json::to_value(&manifest).expect("manifest JSON value");
        unknown_counter_field["agent_rng_counters"][0]["counters"]["future_counter"] =
            serde_json::json!(0);
        assert!(
            serde_json::from_value::<RunManifestV3>(unknown_counter_field).is_err(),
            "counter records must reject unknown continuation fields"
        );
        let mut mismatched_streams = manifest.clone();
        mismatched_streams.random_streams.root_seed ^= 1;
        let error = mismatched_streams
            .to_storage_record()
            .expect_err("storage projection must reject a mismatched stream root seed");
        assert!(matches!(
            error,
            RunManifestError::RandomStreamRootSeedMismatch {
                manifest: 0xC1A1_0001,
                checkpoint,
            } if checkpoint == (0xC1A1_0001 ^ 1)
        ));

        manifest.reproducible = false;
        let error = manifest
            .to_storage_record()
            .expect_err("storage projection must revalidate a mutated public manifest");
        assert!(matches!(
            error,
            RunManifestError::InconsistentReproducibilityClaim {
                recorded: false,
                derived: true,
            }
        ));
    }

    #[test]
    fn characterization_executes_the_recorded_schedule_at_each_boundary() {
        let mut scenario = ScenarioIdentityV0::caller_seeded("scheduled-trace");
        let patch = |tick, drain: f32| ScenarioInterventionV1 {
            tick,
            set: serde_json::json!({ "metabolism_drain": drain }),
        };
        scenario.interventions = vec![
            patch(1, 0.03),
            patch(0, 0.01),
            patch(1, 0.02),
            patch(2, 0.04),
        ];

        let mut world = test_world(Some(42));
        let mut reference = test_world(Some(42));
        let initial = reference.characterization_digest_v0().unwrap();
        let trace = CharacterizationTraceV2::capture_with_scenario(
            test_run_identity(42),
            scenario.clone(),
            &mut world,
            2,
        )
        .unwrap();
        assert_eq!(trace.manifest.scenario, scenario);
        assert_eq!(trace.points[0].digest, initial);
        for (index, drains) in [&[0.01][..], &[0.03, 0.02][..]].into_iter().enumerate() {
            for &drain in drains {
                let mut config = reference.config().clone();
                config.metabolism_drain = drain;
                reference.apply_config_update(config).unwrap();
            }
            let events = reference.step().unwrap();
            assert_eq!(trace.points[index + 1].tick_events, Some(events));
            assert_eq!(
                trace.points[index + 1].digest,
                reference.characterization_digest_v0().unwrap()
            );
        }
        // A patch at the last sampled boundary belongs to the next transition.
        assert_eq!(
            world.config().metabolism_drain.to_bits(),
            0.02_f32.to_bits()
        );
    }

    #[test]
    fn invalid_characterization_intervention_stops_before_its_science_step() {
        let mut scenario = ScenarioIdentityV0::caller_seeded("invalid-scheduled-trace");
        scenario.interventions.push(ScenarioInterventionV1 {
            tick: 1,
            set: serde_json::json!({ "food_cell_size": 0 }),
        });
        let mut world = test_world(Some(42));
        let error = CharacterizationTraceV2::capture_with_scenario(
            test_run_identity(42),
            scenario,
            &mut world,
            2,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CharacterizationTraceErrorV2::Intervention(ScenarioRunError::Intervention {
                tick: 1,
                ..
            })
        ));
        assert_eq!(world.tick().0, 1);
    }

    #[test]
    fn traces_are_bounded_include_tick_zero_and_diverge_by_seed() {
        let trace_for = |seed: u64| {
            let mut world = test_world(Some(seed));
            CharacterizationTraceV2::capture(
                test_run_identity(u128::from(seed)),
                "trace-test",
                &mut world,
                4,
            )
            .expect("characterization trace")
        };
        let trace_a = trace_for(0xC0FFEE);
        let trace_b = trace_for(0xC0FFEE);
        let trace_c = trace_for(0xBAD5EED);
        assert_eq!(trace_a.schema, CHARACTERIZATION_TRACE_V2_SCHEMA);
        assert_eq!(trace_a.schema_version, 2);
        let sequence = |trace: &CharacterizationTraceV2| {
            trace
                .points
                .iter()
                .map(|point| point.digest.overall.clone())
                .collect::<Vec<_>>()
        };

        assert_eq!(trace_a.points.len(), 5);
        assert_eq!(trace_a.points[0].tick, 0);
        assert!(trace_a.points[0].tick_events.is_none());
        assert_eq!(trace_a.points[4].tick, 4);
        assert_eq!(sequence(&trace_a), sequence(&trace_b));
        assert_ne!(sequence(&trace_a), sequence(&trace_c));

        let mut trace_with_unknown_field =
            serde_json::to_value(&trace_a).expect("trace JSON value");
        trace_with_unknown_field["unknown_trace_field"] = serde_json::json!(true);
        assert!(
            serde_json::from_value::<CharacterizationTraceV2>(trace_with_unknown_field).is_err(),
            "the V2 trace contract must reject unknown top-level fields"
        );
        let mut manifest_with_unknown_field =
            serde_json::to_value(&trace_a.manifest).expect("manifest JSON value");
        manifest_with_unknown_field["unknown_manifest_field"] = serde_json::json!(true);
        assert!(
            serde_json::from_value::<RunManifestV3>(manifest_with_unknown_field).is_err(),
            "the V3 manifest contract must reject unknown top-level fields"
        );

        // These post-tick digests freeze the explicit energy-only ground-food
        // policy: eating changes energy and reproduction progress, not health.
        let observed_sequences: [[String; 5]; 2] = [
            sequence(&trace_a)
                .try_into()
                .expect("seed A trace has exactly five boundaries"),
            sequence(&trace_c)
                .try_into()
                .expect("seed C trace has exactly five boundaries"),
        ];
        assert_eq!(
            observed_sequences,
            [
                // Deliberately re-pinned in bd-2cd1 when the V0.1 probe expanded from one global
                // RNG stream to six named domain streams.
                // Re-pinned when the characterization digest was extended to cover active
                // interventions. The trajectory itself was unchanged: no intervention is active.
                // Re-pinned in bd-300o when production sensing moved to the shared Q20 fixed-point
                // accumulator and poly-acos geometry. Tick zero deliberately remains unchanged.
                // Re-pinned in bd-dypt / bd-271o: commit 7555ae3 (bd-drhs) restored C++ clock-channel
                // parity for sensors 16/17 (modcounter++ before setInputs in World.cpp:36), presenting
                // modcounter=1 on tick 1 instead of modcounter=0, intentionally moving brain outputs
                // and world trajectory across stepping ticks 1..4 while preserving tick 0.
                [
                    "9170abeee25b6132",
                    "4a78d644bb987ef5",
                    "886804ce0a6822b3",
                    "e4e5c0ffdc445fef",
                    "c9eaa690d8e7f587",
                ]
                .map(str::to_owned),
                // Re-pinned after sensory bearings moved from the host C math library to
                // deterministic pure-Rust `libm::atan2f`.
                // Re-pinned again in bd-300o for the reviewed fixed-point sensing cutover;
                // this seed's tick-zero boundary is likewise byte-identical to the old golden.
                // Re-pinned in bd-dypt / bd-271o for C++ clock-channel parity (bd-drhs).
                [
                    "67db1d378a2a6d53",
                    "49b17b840bbf433a",
                    "cd73560c3d16369e",
                    "ff18e78bdfeedba7",
                    "f4cc9dfccf064653",
                ]
                .map(str::to_owned),
            ]
        );

        // bd-271o: pin per-lane digests so any future divergence immediately names its subsystem
        // rather than collapsing into an opaque `overall` mismatch.
        #[derive(Debug, PartialEq, Eq)]
        struct DigestLanes {
            overall: String,
            agents: String,
            food: String,
            terrain: String,
            rng_probe: String,
            brain_registry: String,
        }

        let lanes_for = |trace: &CharacterizationTraceV2| -> Vec<DigestLanes> {
            trace
                .points
                .iter()
                .map(|point| DigestLanes {
                    overall: point.digest.overall.clone(),
                    agents: point.digest.agents.clone(),
                    food: point.digest.food.clone(),
                    terrain: point.digest.terrain.clone(),
                    rng_probe: point.digest.rng_probe.clone(),
                    brain_registry: point.digest.brain_registry.clone(),
                })
                .collect()
        };

        assert_eq!(
            lanes_for(&trace_a),
            vec![
                DigestLanes {
                    overall: "9170abeee25b6132".into(),
                    agents: "2b20b39b4fe3cf4b".into(),
                    food: "8fab4ec8e3336b00".into(),
                    terrain: "2d2b619501dda938".into(),
                    rng_probe: "0ed260a44e6a9352".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "4a78d644bb987ef5".into(),
                    agents: "5ff98438b2511628".into(),
                    food: "d6e6c768f774c96a".into(),
                    terrain: "2d2b619501dda938".into(),
                    rng_probe: "0ed260a44e6a9352".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "886804ce0a6822b3".into(),
                    agents: "ed77f29818d6d52f".into(),
                    food: "dc7e281a5806f54d".into(),
                    terrain: "2d2b619501dda938".into(),
                    rng_probe: "0ed260a44e6a9352".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "e4e5c0ffdc445fef".into(),
                    agents: "fe168f39d57a6504".into(),
                    food: "1eafcd0df42eaeaf".into(),
                    terrain: "2d2b619501dda938".into(),
                    rng_probe: "0ed260a44e6a9352".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "c9eaa690d8e7f587".into(),
                    agents: "39534dd16a48687c".into(),
                    food: "6e39ece1674eea04".into(),
                    terrain: "2d2b619501dda938".into(),
                    rng_probe: "0ed260a44e6a9352".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
            ]
        );

        assert_eq!(
            lanes_for(&trace_c),
            vec![
                DigestLanes {
                    overall: "67db1d378a2a6d53".into(),
                    agents: "a337b8e7eca8d2dc".into(),
                    food: "8fab4ec8e3336b00".into(),
                    terrain: "c5196626e6027979".into(),
                    rng_probe: "1c420e84860e3132".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "49b17b840bbf433a".into(),
                    agents: "055f77bf8b81b5bf".into(),
                    food: "f08fee5c4a8c7e4a".into(),
                    terrain: "c5196626e6027979".into(),
                    rng_probe: "1c420e84860e3132".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "cd73560c3d16369e".into(),
                    agents: "3019c11db944b4de".into(),
                    food: "ebc83ee3b06d6514".into(),
                    terrain: "c5196626e6027979".into(),
                    rng_probe: "1c420e84860e3132".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "ff18e78bdfeedba7".into(),
                    agents: "77eed45e267cc8d7".into(),
                    food: "106368541f976c5b".into(),
                    terrain: "c5196626e6027979".into(),
                    rng_probe: "1c420e84860e3132".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
                DigestLanes {
                    overall: "f4cc9dfccf064653".into(),
                    agents: "fb8b6b62d6e88f22".into(),
                    food: "2ec3802128e88fbe".into(),
                    terrain: "c5196626e6027979".into(),
                    rng_probe: "1c420e84860e3132".into(),
                    brain_registry: "2ca5c266a0392036".into(),
                },
            ]
        );

        let mut world = test_world(Some(1));
        assert!(matches!(
            CharacterizationTraceV2::capture(
                test_run_identity(1),
                "too-long",
                &mut world,
                MAX_CHARACTERIZATION_TICKS_V2 + 1,
            ),
            Err(CharacterizationTraceErrorV2::ExcessiveTickCount { .. })
        ));
    }

    #[test]
    fn persistence_enabled_trace_requires_and_accepts_its_bound_session() {
        let (mut world, mut persistence) = WorldState::with_persistence(
            ScriptBotsConfig {
                world_width: 40,
                world_height: 40,
                food_cell_size: 10,
                initial_food: 0.25,
                food_respawn_interval: 0,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 1,
                rng_seed: Some(0x05E5_510A),
                ..ScriptBotsConfig::default()
            },
            Box::new(NullPersistence),
        )
        .expect("persistence-enabled characterization world");
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .expect("characterization founder is finite");

        let identity = test_run_identity(0x05E5_510A);
        let direct_error = CharacterizationTraceV2::capture(
            identity.clone(),
            "direct-enabled-trace",
            &mut world,
            1,
        )
        .expect_err("direct capture must not bypass the bound persistence session");
        assert!(matches!(
            direct_error,
            CharacterizationTraceErrorV2::Step(WorldStepError::PersistenceSession(
                PersistenceSessionError::SessionRequired { tick: 1 }
            ))
        ));
        assert_eq!(
            world.tick().0,
            0,
            "rejected direct capture mutated the world"
        );
        assert_eq!(persistence.last_admitted_tick(), None);

        let trace = CharacterizationTraceV2::capture_with_scenario_and_session(
            identity,
            ScenarioIdentityV0::caller_seeded("session-enabled-trace"),
            Vec::new(),
            &mut world,
            &mut persistence,
            2,
        )
        .expect("bound session capture");
        assert_eq!(
            trace
                .points
                .iter()
                .map(|point| point.tick)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            persistence.last_admitted_tick(),
            Some(scriptbots_core::Tick(2))
        );
        assert!(!persistence.has_pending_batch());
        assert!(persistence.fault().is_none());
    }

    #[test]
    fn mask_canonical_manifest_scope_and_rejections() {
        let manifest_obj = serde_json::json!({
            "schema": "scriptbots.run-manifest.v3.5",
            "schema_version": 3,
            "root_seed": 4242,
            "config_digest": "blake3:abc123",
            "identity": {
                "run_id": "0123456789abcdef0123456789abcdef",
                "started_at_unix_ms": 1780000000000_u64,
                "requested_tick_budget": 100,
                "live_run_policy": null
            }
        });
        let raw_bytes = canonical_json_value_bytes(&manifest_obj).expect("canonical json");

        // Masking the authorized non-reproducible block succeeds and removes `identity`
        let masked = mask_canonical_manifest_bytes(&raw_bytes, &[NON_REPRODUCIBLE_MANIFEST_BLOCK])
            .expect("mask identity");
        let masked_val: serde_json::Value = serde_json::from_slice(&masked).expect("parse masked");
        assert!(masked_val.get("identity").is_none());
        assert_eq!(masked_val["root_seed"], 4242);
        assert_eq!(masked_val["config_digest"], "blake3:abc123");

        // Unauthorized exclusions are refused
        for bad in ["config_digest", "root_seed", "schema", "unknown_block"] {
            let err =
                mask_canonical_manifest_bytes(&raw_bytes, &[NON_REPRODUCIBLE_MANIFEST_BLOCK, bad]);
            assert!(
                matches!(err, Err(ManifestMaskError::UnauthorizedExclusion { ref found }) if found == bad),
                "must refuse unauthorized exclusion `{bad}`"
            );
        }

        // Missing required block is refused
        let without_identity = serde_json::json!({
            "schema": "scriptbots.run-manifest.v3.5",
            "root_seed": 4242
        });
        let without_identity_bytes =
            canonical_json_value_bytes(&without_identity).expect("canonical json");
        let err = mask_canonical_manifest_bytes(
            &without_identity_bytes,
            &[NON_REPRODUCIBLE_MANIFEST_BLOCK],
        );
        assert!(
            matches!(err, Err(ManifestMaskError::MissingBlock { expected }) if expected == NON_REPRODUCIBLE_MANIFEST_BLOCK)
        );

        // Malformed JSON is refused
        let err = mask_canonical_manifest_bytes(b"not json", &[NON_REPRODUCIBLE_MANIFEST_BLOCK]);
        assert!(matches!(err, Err(ManifestMaskError::Parse(_))));
    }

    #[test]
    fn write_atomic_manifest_sidecar_behavior() {
        let temp_dir =
            std::env::temp_dir().join(format!("scriptbots_sidecar_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);

        let target_path = temp_dir.join("sub").join("run.manifest.json");
        let initial_bytes = b"{\"initial\": true}\n";
        write_atomic_manifest_sidecar(&target_path, initial_bytes).expect("initial atomic write");
        assert_eq!(
            std::fs::read(&target_path).expect("read initial"),
            initial_bytes
        );

        // Atomic replacement
        let finalized_bytes = b"{\"finalized\": true}\n";
        write_atomic_manifest_sidecar(&target_path, finalized_bytes).expect("atomic replacement");
        assert_eq!(
            std::fs::read(&target_path).expect("read finalized"),
            finalized_bytes
        );

        // Verify no temporary files were left behind
        let parent = target_path.parent().expect("parent dir");
        let entries = std::fs::read_dir(parent)
            .expect("read dir")
            .filter_map(std::result::Result::ok)
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), "run.manifest.json");

        // Unwritable destination returns typed error
        #[cfg(unix)]
        {
            let unwritable_path = PathBuf::from("/proc/sys/fs/not_writable_manifest.json");
            let err = write_atomic_manifest_sidecar(&unwritable_path, b"{}");
            assert!(err.is_err(), "unwritable destination must return Err");
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn manifest_bootstrap_completion_mismatch_and_double_finalization() {
        let mut world = test_world(Some(42));
        let digest_0 = world.world_digest_v1().expect("digest 0");

        let mut scenario = ScenarioIdentityV0::caller_seeded("bootstrap-test");
        scenario.bootstrap_ticks = 5;

        let manifest = RunManifestV3::from_world_with_provenance(
            test_run_identity(42),
            scenario,
            &world,
            complete_test_build(),
        )
        .expect("manifest");

        // Advance 2 steps for genuine partial digest
        for _ in 0..2 {
            world.step().expect("step world");
        }
        let digest_2 = world.world_digest_v1().expect("digest 2");
        let partial_evidence = BootstrapEvidenceV0 {
            requested: 5,
            completed: 2,
            start: digest_0.clone(),
            end: digest_2,
        };
        let err = manifest.clone().with_bootstrap_evidence(partial_evidence);
        assert!(
            matches!(
                err,
                Err(RunManifestError::BootstrapCompletionMismatch {
                    requested: 5,
                    completed: 2
                })
            ),
            "completed < requested must return BootstrapCompletionMismatch, got {err:?}"
        );

        // Advance 3 more steps to reach tick 5 for genuine full completion digest
        for _ in 0..3 {
            world.step().expect("step world");
        }
        let digest_5 = world.world_digest_v1().expect("digest 5");
        let valid_evidence = BootstrapEvidenceV0 {
            requested: 5,
            completed: 5,
            start: digest_0,
            end: digest_5,
        };
        let finalized = manifest
            .clone()
            .with_bootstrap_evidence(valid_evidence.clone())
            .expect("valid evidence attaches");
        assert_eq!(finalized.schema, RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA);

        // Double finalization must fail
        let double_err = finalized.with_bootstrap_evidence(valid_evidence);
        assert!(
            matches!(
                double_err,
                Err(RunManifestError::BootstrapEvidenceAlreadyAttached)
            ),
            "double finalization must return BootstrapEvidenceAlreadyAttached, got {double_err:?}"
        );
    }
}

#[cfg(test)]
mod scenario_tests {
    use super::*;

    const HAPPY_TOML: &str = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "arctic-baseline"
description = "cold-start equilibrium study"
bootstrap_ticks = 12

[config]
food_max = 0.6
population_minimum = 40
"#;

    #[test]
    fn scenario_document_parses_validates_and_binds_identity() {
        let document = ScenarioDocumentV1::parse_toml(HAPPY_TOML.as_bytes()).expect("scenario");
        assert_eq!(document.schema, SCENARIO_V1_SCHEMA);
        assert_eq!(document.schema_version, SCENARIO_V1_VERSION);
        assert_eq!(document.id, "arctic-baseline");
        assert_eq!(document.bootstrap_ticks, Some(12));
        assert_eq!(document.config["food_max"], serde_json::json!(0.6));

        let identity = document.to_identity();
        assert_eq!(identity.id, "arctic-baseline");
        assert_eq!(identity.schema_version, 1);
        assert_eq!(identity.bootstrap_ticks, 12);
        assert!(identity.ordered_config_layer_digests.is_empty());
        assert_eq!(identity.population_recipe, "caller_seeded_world_v0");
    }

    #[test]
    fn scenario_document_round_trips_ron() {
        let ron = br#"
(
    schema: "scriptbots.scenario.v1",
    schema_version: 1,
    id: "ron-scenario",
    config: {"food_max": 0.4},
)
"#;
        let document = ScenarioDocumentV1::parse_ron(ron).expect("ron scenario");
        assert_eq!(document.id, "ron-scenario");
        assert_eq!(document.bootstrap_ticks, None);
        assert_eq!(document.to_identity().bootstrap_ticks, 0);
    }

    #[test]
    fn scenario_document_rejects_wrong_schema_version_and_unknown_fields() {
        let wrong_schema = HAPPY_TOML.replace("scriptbots.scenario.v1", "scriptbots.scenario.v0");
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(wrong_schema.as_bytes()),
            Err(ScenarioError::WrongSchema { .. })
        ));

        let wrong_version = HAPPY_TOML.replace("schema_version = 1", "schema_version = 2");
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(wrong_version.as_bytes()),
            Err(ScenarioError::WrongVersion { actual: 2 })
        ));

        let unknown_field = HAPPY_TOML.replace(
            "bootstrap_ticks = 12",
            "bootstrap_ticks = 12\nsneaky = true",
        );
        assert!(
            ScenarioDocumentV1::parse_toml(unknown_field.as_bytes()).is_err(),
            "deny_unknown_fields must reject undeclared scenario keys"
        );
    }

    #[test]
    fn scenario_document_enforces_manifest_identity_rules() {
        let empty_id = HAPPY_TOML.replace("arctic-baseline", "  ");
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(empty_id.as_bytes()),
            Err(ScenarioError::EmptyId)
        ));

        let control_id = HAPPY_TOML.replace("arctic-baseline", "arctic\tbaseline");
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(control_id.as_bytes()),
            Err(ScenarioError::IdControlCharacter)
        ));

        let long_id = format!(
            "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"{}\"\n",
            "x".repeat(MAX_SCENARIO_ID_BYTES + 1)
        );
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(long_id.as_bytes()),
            Err(ScenarioError::IdTooLong { actual, maximum })
                if actual == MAX_SCENARIO_ID_BYTES + 1 && maximum == MAX_SCENARIO_ID_BYTES
        ));
    }

    #[test]
    fn scenario_document_requires_an_object_config_body() {
        let array_config = "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"x\"\nconfig = [1, 2]\n";
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(array_config.as_bytes()),
            Err(ScenarioError::ConfigNotObject { actual: "array" })
        ));

        let missing_config =
            "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"bare\"\n";
        let document = ScenarioDocumentV1::parse_toml(missing_config.as_bytes())
            .expect("a config-less scenario is a valid identity-only document");
        assert_eq!(document.config, serde_json::json!({}));
    }

    #[test]
    fn scenario_document_rejects_non_table_toplevel() {
        assert!(matches!(
            ScenarioDocumentV1::parse_ron(b"42"),
            Err(ScenarioError::NotATable)
        ));
        assert!(matches!(
            ScenarioDocumentV1::parse_ron(b"[1, 2, 3]"),
            Err(ScenarioError::NotATable)
        ));
        assert!(matches!(
            ScenarioDocumentV1::parse_ron(b"\"just a string\""),
            Err(ScenarioError::NotATable)
        ));
    }

    #[test]
    fn scenario_document_rejects_description_exceeding_byte_limit() {
        let long_desc = format!(
            "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"valid-id\"\ndescription = \"{}\"\n",
            "d".repeat(MAX_SCENARIO_DESCRIPTION_BYTES + 1)
        );
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(long_desc.as_bytes()),
            Err(ScenarioError::DescriptionTooLong { actual, maximum })
                if actual == MAX_SCENARIO_DESCRIPTION_BYTES + 1 && maximum == MAX_SCENARIO_DESCRIPTION_BYTES
        ));
    }

    #[test]
    fn scenario_document_rejects_hypothesis_exceeding_byte_limit() {
        let long_hyp = format!(
            "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"valid-id\"\nhypothesis = \"{}\"\n",
            "h".repeat(MAX_SCENARIO_DESCRIPTION_BYTES + 1)
        );
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(long_hyp.as_bytes()),
            Err(ScenarioError::HypothesisTooLong { actual, maximum })
                if actual == MAX_SCENARIO_DESCRIPTION_BYTES + 1 && maximum == MAX_SCENARIO_DESCRIPTION_BYTES
        ));
    }

    #[test]
    fn scenario_document_rejects_envelope_with_zero_ticks() {
        let zero_ticks = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "valid-id"
[envelope]
ticks = 0
"#;
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(zero_ticks.as_bytes()),
            Err(ScenarioError::EnvelopeZeroTicks { actual: 0 })
        ));
    }

    #[test]
    fn scenario_document_rejects_intervention_after_or_at_envelope_horizon() {
        let at_horizon = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "valid-id"
[envelope]
ticks = 100

[[interventions]]
tick = 100
[interventions.set]
food_max = 0.5
"#;
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(at_horizon.as_bytes()),
            Err(ScenarioError::InterventionAfterHorizon {
                tick: 100,
                horizon: 100,
            })
        ));

        let after_horizon = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "valid-id"
[envelope]
ticks = 100

[[interventions]]
tick = 150
[interventions.set]
food_max = 0.5
"#;
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(after_horizon.as_bytes()),
            Err(ScenarioError::InterventionAfterHorizon {
                tick: 150,
                horizon: 100,
            })
        ));
    }

    #[test]
    fn scenario_document_rejects_intervention_with_non_object_set() {
        let non_object_set = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "valid-id"

[[interventions]]
tick = 50
set = [1, 2, 3]
"#;
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(non_object_set.as_bytes()),
            Err(ScenarioError::InterventionNotObject {
                tick: 50,
                actual: "array",
            })
        ));

        let scalar_set = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "valid-id"

[[interventions]]
tick = 50
set = 42
"#;
        assert!(matches!(
            ScenarioDocumentV1::parse_toml(scalar_set.as_bytes()),
            Err(ScenarioError::InterventionNotObject {
                tick: 50,
                actual: "number",
            })
        ));
    }

    #[test]
    fn sense_policy_approximate_forces_non_reproducible_and_records_warning_and_limitation() {
        let world = crate::characterization_tests::test_world(Some(42));
        let identity = crate::characterization_tests::test_run_identity(100);
        let scenario = ScenarioIdentityV0::caller_seeded("sense-test");
        let manifest = RunManifestV3::from_world_with_provenance(
            identity,
            scenario,
            &world,
            crate::characterization_tests::complete_test_build(),
        )
        .expect("manifest");

        assert!(manifest.reproducible);

        let approximate_policy = scriptbots_world_gfx::sense_parity::SensePolicyV0 {
            backend: scriptbots_world_gfx::sense_parity::SenseBackendId::Gpu,
            determinism: scriptbots_world_gfx::sense_parity::SenseDeterminism::Approximate,
            source: "cli-flag".to_string(),
            allow_approximate: true,
            gate_evidence: None,
            certified_exact: false,
            reason: "GPU sensing permitted under --allow-approximate-sense".to_string(),
        };

        let updated = manifest.with_sense_policy(approximate_policy);
        assert!(
            !updated.reproducible,
            "Approximate policy MUST force reproducible = false"
        );
        assert!(
            updated
                .warnings
                .iter()
                .any(|w| w.contains("gpu sensing is approximate")),
            "Manifest must contain approximate sense warning"
        );
        assert!(
            updated
                .limitations
                .comparison_lane
                .contains("approximate GPU sensing"),
            "Manifest comparison_lane limitation must name approximate GPU sensing"
        );
        assert_eq!(
            updated.warnings, updated.build.warnings,
            "Manifest warnings must match build.warnings exactly for storage projection"
        );

        let record = updated.to_storage_record().expect("storage record");
        assert!(!record.reproducible);

        let mut invalid = updated;
        invalid.reproducible = true;
        assert!(matches!(
            invalid.to_storage_record(),
            Err(RunManifestError::InconsistentReproducibilityClaim { .. })
        ));
    }
}

pub mod command;
pub mod control;
pub mod lab;
pub mod narrative_search;
pub mod precedence;
pub mod regions;
pub mod scene;
pub mod servers;
pub mod terminal;

pub mod renderer {
    use anyhow::Result;
    use std::sync::Arc;

    use crate::{CommandSubmit, ControlRuntime, ScenarioIdentityV0, SharedAnalytics};
    use scriptbots_runtime::channel::ChannelHostPort;

    /// Bridge the GUI to the same retained checkpoints and verified event replay
    /// used by the terminal. The GUI invokes this on its bounded background worker.
    #[cfg(any(feature = "gui", test))]
    #[must_use]
    pub fn timeline_review_submit(
        control: crate::control::ControlHandle,
    ) -> scriptbots_render::TimelineReviewSubmit {
        use scriptbots_render::{TimelineReviewRequest, TimelineReviewResponse};
        Arc::new(move |request| match request {
            TimelineReviewRequest::SaveCheckpoint => control
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .map(|checkpoint| TimelineReviewResponse::CheckpointSaved {
                    checkpoint_id: checkpoint.checkpoint_id,
                    tick: checkpoint.tick,
                })
                .map_err(|error| error.to_string()),
            TimelineReviewRequest::ReviewEvent { tick } => control
                .event_canvas(tick)
                .map(|review| TimelineReviewResponse::EventFrame {
                    snapshot: review.snapshot,
                    checkpoint_id: review.checkpoint_id,
                    base_tick: review.base_tick,
                })
                .map_err(|error| error.to_string()),
        })
    }

    /// Project application services into the terminal and graphical Lab frontends. All I/O,
    /// verification and statistics execute on the shared bounded Lab worker.
    #[must_use]
    pub fn lab_workflow_submit(
        control: crate::control::ControlHandle,
    ) -> scriptbots_runtime::lab_workflows::LabWorkflowSubmit {
        let export_directory = control
            .lab_export_directory()
            .map(str::to_owned)
            .map_err(|error| error.to_string());
        lab_workflow_submit_with_export_directory(control, export_directory)
    }

    pub(crate) fn configured_lab_export_directory() -> Result<String, String> {
        std::env::current_dir()
            .map_err(|error| format!("Cannot resolve the native export directory: {error}"))
            .and_then(|directory| {
                resolve_lab_export_directory(
                    &directory,
                    std::env::var_os("SCRIPTBOTS_EXPORT_DIR").as_deref(),
                )
            })
    }

    fn resolve_lab_export_directory(
        current_directory: &std::path::Path,
        configured: Option<&std::ffi::OsStr>,
    ) -> Result<String, String> {
        use std::path::{Component, Path, PathBuf};

        let configured = configured.map_or_else(|| Path::new("exports"), Path::new);
        if configured.as_os_str().is_empty() || !current_directory.is_absolute() {
            return Err("The native export directory must resolve to an absolute path.".into());
        }
        let requested = current_directory.join(configured);
        let mut directory = PathBuf::new();
        for component in requested.components() {
            match component {
                Component::ParentDir => {
                    return Err(
                        "The native export directory cannot contain parent traversal.".into(),
                    );
                }
                Component::CurDir => {}
                component => directory.push(component.as_os_str()),
            }
        }
        let directory = directory
            .to_str()
            .ok_or_else(|| "The native export directory must be valid UTF-8.".to_owned())?;
        if directory.len() > 4096 || directory.chars().any(char::is_control) {
            return Err(
                "The native export directory is too long or contains control characters.".into(),
            );
        }
        Ok(directory.to_owned())
    }

    pub(crate) fn project_lab_artifact(
        artifact: crate::control::ArtifactMetadataDto,
    ) -> scriptbots_runtime::lab_workflows::LabArtifact {
        scriptbots_runtime::lab_workflows::LabArtifact {
            artifact_id: artifact.artifact_id,
            filename: artifact.filename,
            content_type: artifact.content_type,
            byte_size: artifact.byte_size,
            checksum_blake3: artifact.checksum_blake3,
            checksum_sha256: artifact.checksum_sha256,
            created_at_utc: artifact.created_at_utc,
            relative_path: artifact.relative_path,
        }
    }

    // Resolve configuration once per provider. A later environment or working
    // directory change cannot redirect an export after the UI displays its path.
    pub(super) fn lab_workflow_submit_with_export_directory(
        control: crate::control::ControlHandle,
        export_directory: Result<String, String>,
    ) -> scriptbots_runtime::lab_workflows::LabWorkflowSubmit {
        use scriptbots_runtime::lab_workflows::{
            LAB_PAGE_SIZE, LabArtifactPage, LabCheckpoint, LabCheckpointPage,
            LabExperimentPage, LabReplayCapabilities, LabWorkflowRequest, LabWorkflowResponse,
        };
        Arc::new(move |request| {
            let result = match request {
                LabWorkflowRequest::ListArtifacts { cursor } => export_directory
                    .as_ref()
                    .map_err(|reason| crate::control::ControlError::BadRequest(reason.clone()))
                    .and_then(|directory| {
                        control
                            .list_artifacts(Some(LAB_PAGE_SIZE), cursor.as_deref())
                            .map(|page| {
                                LabWorkflowResponse::Artifacts(LabArtifactPage {
                                    items: page
                                        .items
                                        .into_iter()
                                        .map(project_lab_artifact)
                                        .collect(),
                                    total: page.total,
                                    offset: page.offset,
                                    next_cursor: page.next_cursor,
                                    export_directory: directory.clone(),
                                })
                            })
                    }),
                LabWorkflowRequest::ExportArtifact {
                    request_id,
                    session_id,
                    artifact,
                    export_directory: requested_directory,
                } => export_directory
                    .as_ref()
                    .map_err(|reason| crate::control::ControlError::BadRequest(reason.clone()))
                    .and_then(|directory| {
                        if requested_directory != *directory {
                            return Err(crate::control::ControlError::Conflict(
                                "Native artifact export destination changed after catalog display."
                                    .into(),
                            ));
                        }
                        control
                            .export_lab_artifact(&request_id, session_id, &artifact, directory)
                            .map(LabWorkflowResponse::ArtifactExported)
                    }),
                LabWorkflowRequest::BranchCapabilities => {
                    native_lab_branch_capabilities().map(LabWorkflowResponse::BranchCapabilities)
                }
                LabWorkflowRequest::CheckpointArchive { checkpoint, cursor } => control
                    .inspect_checkpoint_archive(&checkpoint, cursor.as_deref())
                    .map(LabWorkflowResponse::CheckpointArchive),
                LabWorkflowRequest::CreateCheckpointBranch {
                    request_id,
                    session_id,
                    draft,
                } => create_lab_checkpoint_branch(&control, request_id, session_id, draft),
                LabWorkflowRequest::ListCheckpointBranches { cursor } => control
                    .list_checkpoint_branches(Some(LAB_PAGE_SIZE), cursor.as_deref())
                    .and_then(|page| {
                        Ok(LabWorkflowResponse::CheckpointBranches(
                            scriptbots_runtime::lab_workflows::LabCheckpointBranchPage {
                                items: page
                                    .items
                                    .into_iter()
                                    .map(|branch| project_lab_checkpoint_branch(&control, branch))
                                    .collect::<Result<Vec<_>, _>>()?,
                                total: page.total,
                                offset: page.offset,
                                next_cursor: page.next_cursor,
                            },
                        ))
                    }),
                LabWorkflowRequest::GetCheckpointBranch { branch_id } => control
                    .get_checkpoint_branch(&branch_id)
                    .and_then(|branch| project_lab_checkpoint_branch(&control, branch))
                    .map(LabWorkflowResponse::CheckpointBranch),
                LabWorkflowRequest::CancelCheckpointBranch { branch_id } => control
                    .cancel_checkpoint_branch(&branch_id)
                    .and_then(|branch| project_lab_checkpoint_branch(&control, branch))
                    .map(LabWorkflowResponse::CheckpointBranch),
                LabWorkflowRequest::GetCheckpointBranchReport { branch_id } => {
                    read_lab_checkpoint_branch_report(&control, &branch_id)
                        .map(|report| LabWorkflowResponse::CheckpointBranchReport(Box::new(report)))
                }
                LabWorkflowRequest::ExperimentCapabilities => {
                    Ok(LabWorkflowResponse::ExperimentCapabilities(
                        native_lab_experiment_capabilities(),
                    ))
                }
                LabWorkflowRequest::CreateExperiment {
                    request_id,
                    session_id,
                    draft,
                } => create_lab_experiment(&control, request_id, session_id, draft),
                LabWorkflowRequest::ListExperiments { cursor } => control
                    .list_experiments(Some(LAB_PAGE_SIZE), cursor.as_deref())
                    .map(|page| {
                        LabWorkflowResponse::Experiments(LabExperimentPage {
                            items: page
                                .items
                                .into_iter()
                                .map(|row| {
                                    scriptbots_runtime::lab_workflows::LabExperimentSummary {
                                        experiment_id: row.experiment_id,
                                        status: row.status,
                                        total_runs: row.total_runs,
                                        completed_runs: row.completed_runs,
                                        failed_runs: row.failed_runs,
                                    }
                                })
                                .collect(),
                            total: page.total,
                            offset: page.offset,
                            next_cursor: page.next_cursor,
                            reserved_run_slots: page.execution_capacity.reserved_run_slots,
                            max_run_slots: page.execution_capacity.max_run_slots,
                        })
                    }),
                LabWorkflowRequest::GetExperiment { experiment_id } => control
                    .get_experiment(&experiment_id)
                    .and_then(project_lab_experiment)
                    .map(LabWorkflowResponse::Experiment),
                LabWorkflowRequest::CancelExperiment { experiment_id } => control
                    .cancel_experiment(&experiment_id)
                    .and_then(project_lab_experiment)
                    .map(LabWorkflowResponse::Experiment),
                LabWorkflowRequest::ResumeExperiment { experiment_id } => control
                    .resume_experiment(&experiment_id)
                    .and_then(project_lab_experiment)
                    .map(LabWorkflowResponse::Experiment),
                LabWorkflowRequest::RetryFailedExperiment {
                    experiment_id,
                    session_id,
                    expected_generation,
                } => {
                    retry_lab_experiment(&control, &experiment_id, session_id, expected_generation)
                }
                LabWorkflowRequest::Compare {
                    experiment_id,
                    baseline_variant,
                    challenger_variant,
                    metric,
                } => control
                    .compare_experiment_variants(
                        &experiment_id,
                        &baseline_variant,
                        &challenger_variant,
                        metric.key(),
                    )
                    .and_then(|comparison| project_lab_comparison(comparison, metric))
                    .map(LabWorkflowResponse::Comparison),
                LabWorkflowRequest::CompareFamily {
                    experiment_id,
                    baseline_variant,
                    challenger_variants,
                    metrics,
                } => {
                    let challengers = challenger_variants
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>();
                    let metric_keys = metrics.iter().map(|metric| metric.key()).collect::<Vec<_>>();
                    control
                        .compare_experiment_family(
                            &experiment_id,
                            &baseline_variant,
                            &challengers,
                            &metric_keys,
                        )
                        .and_then(project_lab_comparison_family)
                        .map(LabWorkflowResponse::ComparisonFamily)
                }
                LabWorkflowRequest::ListCheckpoints { cursor } => control
                    .list_checkpoints(Some(LAB_PAGE_SIZE), cursor.as_deref())
                    .map(|page| {
                        LabWorkflowResponse::Checkpoints(LabCheckpointPage {
                            items: page
                                .items
                                .into_iter()
                                .map(|checkpoint| LabCheckpoint {
                                    checkpoint_id: checkpoint.checkpoint_id,
                                    tick: checkpoint.tick,
                                    agent_count: checkpoint.agent_count,
                                    byte_size: checkpoint.byte_size,
                                    world_digest: checkpoint.world_digest_v1,
                                })
                                .collect(),
                            total: page.total,
                            offset: page.offset,
                            next_cursor: page.next_cursor,
                            retained_bytes: page.retention.file_bytes,
                            max_bytes: page.retention.max_bytes,
                        })
                    }),
                LabWorkflowRequest::CreateCheckpoint {
                    request_id,
                    session_id,
                } => create_lab_checkpoint(&control, request_id, session_id),
                LabWorkflowRequest::ReviewCheckpoint {
                    session_id,
                    checkpoint,
                } => control
                    .replay_canvas_from_checkpoint(session_id, &checkpoint, checkpoint.tick)
                    .map(|review| LabWorkflowResponse::CheckpointFrame {
                        checkpoint_id: review.checkpoint_id,
                        snapshot: review.snapshot,
                    }),
                LabWorkflowRequest::ReviewEvent { event } => review_lab_event(&control, event),
                LabWorkflowRequest::ReplayCapabilities => control.read_snapshot().map(|source| {
                    LabWorkflowResponse::ReplayCapabilities(LabReplayCapabilities {
                        session_id: source.session_id,
                        observed_tick: source.world.tick,
                        max_verification_ticks: crate::control::MAX_EVENT_REVIEW_TICKS,
                    })
                }),
                LabWorkflowRequest::ReviewReplay {
                    session_id,
                    checkpoint,
                    target_tick,
                } => review_lab_replay(&control, session_id, checkpoint, target_tick),
            };
            result.map_err(|error| error.to_string())
        })
    }

    fn retry_lab_experiment(
        control: &crate::control::ControlHandle,
        experiment_id: &str,
        session_id: scriptbots_runtime::HostSessionId,
        expected_generation: u64,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        if control.read_snapshot()?.session_id != session_id {
            return Err(crate::control::ControlError::Conflict(
                "native failed-run retry belongs to a different owner session".into(),
            ));
        }
        control
            .retry_failed_experiment(experiment_id, expected_generation)
            .and_then(project_lab_experiment)
            .map(scriptbots_runtime::lab_workflows::LabWorkflowResponse::Experiment)
    }

    pub(crate) fn project_lab_checkpoint(
        checkpoint: crate::control::CheckpointMetadataDto,
    ) -> scriptbots_runtime::lab_workflows::LabCheckpoint {
        scriptbots_runtime::lab_workflows::LabCheckpoint {
            checkpoint_id: checkpoint.checkpoint_id,
            tick: checkpoint.tick,
            agent_count: checkpoint.agent_count,
            byte_size: checkpoint.byte_size,
            world_digest: checkpoint.world_digest_v1,
        }
    }

    fn review_lab_replay(
        control: &crate::control::ControlHandle,
        session_id: scriptbots_runtime::HostSessionId,
        checkpoint: scriptbots_runtime::lab_workflows::LabCheckpoint,
        target_tick: u64,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        use scriptbots_runtime::lab_workflows::{
            LabReplayReview, LabReplaySummary, LabReplayVerification, LabWorkflowResponse,
        };

        // The selected saved cut is part of the request. A newer checkpoint
        // cannot silently replace the source while this worker is running.
        let review = control.replay_canvas_from_checkpoint(session_id, &checkpoint, target_tick)?;
        let current = control.read_snapshot()?;
        let retained = project_lab_checkpoint(control.get_checkpoint(&checkpoint.checkpoint_id)?);
        let verification_matches = match &review.verification {
            LabReplayVerification::SavedCut => target_tick == checkpoint.tick,
            LabReplayVerification::CapturedInterval {
                verified_through_tick,
                ..
            } => {
                target_tick > checkpoint.tick
                    && *verified_through_tick >= target_tick
                    && *verified_through_tick <= current.world.tick
                    && verified_through_tick
                        .checked_sub(checkpoint.tick)
                        .is_some_and(|span| span <= crate::control::MAX_EVENT_REVIEW_TICKS)
            }
        };
        if current.session_id != session_id
            || retained != checkpoint
            || review.checkpoint_id != checkpoint.checkpoint_id
            || review.base_tick != checkpoint.tick
            || review.snapshot.session_id != session_id
            || review.snapshot.world.tick != target_tick
            || !verification_matches
        {
            return Err(crate::control::ControlError::Conflict(
                "replay review changed its source, selected checkpoint, target or verification boundary"
                    .into(),
            ));
        }
        Ok(LabWorkflowResponse::ReplayFrame(LabReplayReview {
            summary: LabReplaySummary {
                session_id,
                checkpoint,
                target_tick,
                verification: review.verification,
            },
            snapshot: review.snapshot,
        }))
    }

    fn retained_lab_event(
        snapshot: &scriptbots_runtime::RenderSnapshot,
        event: scriptbots_runtime::lab_workflows::LabEventIdentity,
    ) -> Result<&scriptbots_core::narrative::EventRecord, crate::control::ControlError> {
        let index = event
            .ordinal
            .checked_sub(snapshot.narrative_dropped_events)
            .and_then(|offset| offset.checked_sub(1))
            .and_then(|index| usize::try_from(index).ok());
        if snapshot.session_id == event.session_id
            && event.tick <= snapshot.world.tick
            && let Some(record) = index.and_then(|index| snapshot.narrative_events.get(index))
            && record.tick.0 == event.tick
        {
            return Ok(record);
        }
        Err(crate::control::ControlError::Conflict(
            "selected narrative event is no longer retained at that identity and tick in this owner".into(),
        ))
    }

    fn review_lab_event(
        control: &crate::control::ControlHandle,
        event: scriptbots_runtime::lab_workflows::LabEventIdentity,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        use scriptbots_runtime::lab_workflows::{LabEventReview, LabWorkflowResponse};

        let source = control.read_snapshot()?;
        let record = retained_lab_event(&source, event)?.clone();
        let review = control.event_canvas(event.tick)?;
        // Reconstruction happens off the render thread. Check the actual source
        // again before returning, rather than attaching an old result to a new owner.
        let current = control.read_snapshot()?;
        if retained_lab_event(&current, event)? != &record
            || review.snapshot.session_id != event.session_id
            || review.snapshot.world.tick != event.tick
            || review.base_tick > event.tick
        {
            return Err(crate::control::ControlError::Conflict(
                "event reconstruction changed its source, canonical evidence or target tick".into(),
            ));
        }
        Ok(LabWorkflowResponse::EventFrame(LabEventReview {
            event,
            record,
            checkpoint_id: review.checkpoint_id,
            base_tick: review.base_tick,
            snapshot: review.snapshot,
        }))
    }

    fn native_lab_branch_capabilities() -> Result<
        scriptbots_runtime::lab_workflows::LabBranchCapabilities,
        crate::control::ControlError,
    > {
        Ok(scriptbots_runtime::lab_workflows::LabBranchCapabilities {
            max_ticks: crate::control::MAX_CHECKPOINT_BRANCH_TICKS,
            max_population: usize::try_from(crate::branch_study::MAX_STUDY_POPULATION).map_err(
                |_| {
                    crate::control::ControlError::PayloadTooLarge(
                        "branch population limit cannot be represented on this target".into(),
                    )
                },
            )?,
        })
    }

    fn project_lab_checkpoint_branch(
        control: &crate::control::ControlHandle,
        branch: crate::control::CheckpointBranchStatusDto,
    ) -> Result<scriptbots_runtime::lab_workflows::LabCheckpointBranch, crate::control::ControlError>
    {
        let intervention_tick = control.checkpoint_branch_intervention_tick(&branch.branch_id)?;
        Ok(scriptbots_runtime::lab_workflows::LabCheckpointBranch {
            branch_id: branch.branch_id,
            checkpoint_id: branch.checkpoint_id,
            branch_name: branch.branch_name,
            status: branch.status,
            source_tick: branch.source_tick,
            target_tick: branch.target_tick,
            intervention_tick,
            world_digest: branch.world_digest_v1,
            artifact_id: branch.artifact_id,
            error_reason: branch
                .error_reason
                .map(|reason| reason.chars().take(512).collect()),
        })
    }

    fn create_lab_checkpoint_branch(
        control: &crate::control::ControlHandle,
        request_id: String,
        session_id: scriptbots_runtime::HostSessionId,
        draft: scriptbots_runtime::lab_workflows::LabBranchDraft,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        use crate::branch_study::{CooperationParams, StudyIntervention};
        use crate::control::{CheckpointBranchRequest, ControlError};
        use scriptbots_runtime::lab_workflows::{
            LabBranchTreatment, LabWorkflowResponse, checkpoint_request_identity_is_valid,
        };

        if !checkpoint_request_identity_is_valid(&request_id) {
            return Err(ControlError::BadRequest(
                "native branch request identity must contain 1..=256 bytes without control characters"
                    .into(),
            ));
        }
        draft
            .validate(&native_lab_branch_capabilities()?)
            .map_err(ControlError::BadRequest)?;
        if control.read_snapshot()?.session_id != session_id {
            return Err(ControlError::Conflict(
                "native checkpoint study belongs to a different owner session".into(),
            ));
        }
        let intervention = match draft.treatment {
            LabBranchTreatment::Unchanged => None,
            LabBranchTreatment::Drought => Some(StudyIntervention::Drought {
                region: None,
                duration_ticks: u32::try_from(draft.ticks - draft.intervention_delay_ticks)
                    .map_err(|_| {
                        ControlError::BadRequest(
                            "drought duration exceeds the core tick range".into(),
                        )
                    })?,
                growth_scale: 0.0,
            }),
            LabBranchTreatment::FoodBloom => Some(StudyIntervention::ResourceShock {
                region: None,
                bloom_amount: 0.5,
                scorch: 0.0,
            }),
            LabBranchTreatment::ClosedWorld => {
                Some(StudyIntervention::ClosedWorld { closed: true })
            }
            LabBranchTreatment::TemperatureStress => Some(StudyIntervention::TemperatureShift {
                discomfort_rate: 0.01,
                comfort_band: 0.1,
            }),
            LabBranchTreatment::Cooperation => {
                Some(StudyIntervention::Cooperation(CooperationParams {
                    food_sharing_rate: 0.9,
                    food_transfer_rate: 0.5,
                    food_sharing_distance: 40.0,
                    reproduction_partner_chance: None,
                }))
            }
            LabBranchTreatment::ArchiveElite(selection) => {
                Some(crate::control::native_archive_intervention(selection))
            }
        };
        let idempotency_key = format!(
            "native-lab-branch-v1:{:016x}:{request_id}",
            session_id.get(),
        );
        let expected_branch_id = format!(
            "branch-{}",
            crate::control::compute_blake3(idempotency_key.as_bytes()),
        );
        match control.get_checkpoint_branch(&expected_branch_id) {
            Ok(_) => {
                // A retained admission owns its exact source independently of
                // later checkpoint eviction. The create service still checks
                // the entire immutable payload below before accepting a retry.
            }
            Err(ControlError::NotFound(_)) => {
                let saved = control.get_checkpoint(&draft.checkpoint.checkpoint_id)?;
                if saved.checkpoint_id != draft.checkpoint.checkpoint_id
                    || saved.tick != draft.checkpoint.tick
                    || saved.agent_count != draft.checkpoint.agent_count
                    || saved.byte_size != draft.checkpoint.byte_size
                    || saved.world_digest_v1 != draft.checkpoint.world_digest
                {
                    return Err(ControlError::Conflict(
                        "selected checkpoint metadata changed before native study admission".into(),
                    ));
                }
            }
            Err(error) => return Err(error),
        }
        let request = CheckpointBranchRequest {
            checkpoint_id: draft.checkpoint.checkpoint_id.clone(),
            branch_name: draft.treatment.key().into(),
            ticks: draft.ticks,
            intervention,
            intervention_delay_ticks: draft.intervention_delay_ticks,
            idempotency_key,
        };
        let branch = match draft.treatment {
            LabBranchTreatment::ArchiveElite(selection) => control.create_checkpoint_branch_from_archive(
                request,
                draft.checkpoint.clone(),
                selection,
            ),
            _ => control.create_checkpoint_branch(request),
        }?;
        if control.read_snapshot()?.session_id != session_id
            || branch.branch_id != expected_branch_id
            || branch.checkpoint_id != draft.checkpoint.checkpoint_id
            || branch.branch_name != draft.treatment.key()
            || branch.source_tick != draft.checkpoint.tick
            || branch.world_digest_v1 != draft.checkpoint.world_digest
            || draft.checkpoint.tick.checked_add(draft.ticks) != Some(branch.target_tick)
            || control.checkpoint_branch_intervention_tick(&branch.branch_id)?
                != draft.intervention_tick()
        {
            return Err(ControlError::Conflict(
                "admitted checkpoint study does not match its source session and frozen request"
                    .into(),
            ));
        }
        Ok(LabWorkflowResponse::CheckpointBranchCreated {
            request_id,
            session_id,
            branch: project_lab_checkpoint_branch(control, branch)?,
        })
    }

    fn native_lab_digest_is_valid(value: &str, bytes: usize) -> bool {
        value.len() == bytes * 2
            && value
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    }

    fn project_lab_branch_outcome(
        outcome: crate::branch_study::BranchOutcomeReport,
        status: &crate::control::CheckpointBranchStatusDto,
        intervention_tick: Option<u64>,
        is_control: bool,
    ) -> Result<scriptbots_runtime::lab_workflows::LabBranchOutcome, crate::control::ControlError>
    {
        use crate::control::ControlError;
        use scriptbots_runtime::lab_workflows::{
            LabBranchDivergence, LabBranchOutcome, LabBranchPopulationDifference, LabBranchRecovery,
        };

        let sample = outcome.terminal_sample;
        let expected_command = if is_control { None } else { intervention_tick };
        let baseline_tick = expected_command.unwrap_or(status.source_tick);
        let recovery = LabBranchRecovery {
            trough_tick: outcome.recovery.trough_tick,
            threshold_population: LabBranchRecovery::population_target(
                outcome.recovery.pre_intervention_population,
            ),
            recovered_at_end: outcome.recovery.recovered,
            ticks_from_trough: outcome.recovery.recovery_ticks,
        };
        let population_difference = LabBranchPopulationDifference {
            integrated_deficit: outcome.hysteresis.integrated_trajectory_deficit,
            normalized_difference: outcome.hysteresis.normalized_trajectory_difference,
            terminal_gap: outcome.hysteresis.terminal_trajectory_gap,
            residual_deficit_fraction: outcome.hysteresis.hysteresis_index,
            exceeds_five_percent: outcome.hysteresis.path_dependence_detected,
        };
        let population_mean_matches = outcome.effect_sizes.get("population").is_none_or(|effect| {
            let Ok(observations) = u32::try_from(effect.n_samples) else {
                return false;
            };
            let expected = -effect.mean_diff * f64::from(observations);
            effect.metric == "population"
                && observations > 0
                && status.target_tick.checked_sub(status.source_tick)
                    == Some(u64::from(observations) - 1)
                && expected.is_finite()
                && (population_difference.integrated_deficit - expected).abs()
                    <= 1e-12 * expected.abs().max(1.0)
        });
        if sample.tick != status.target_tick
            || (!is_control && expected_command.is_none())
            || outcome.command_applied_tick != expected_command
            || !outcome.bundle_verified
            || outcome.final_digest != sample.digest_overall
            || !native_lab_digest_is_valid(&outcome.final_digest, std::mem::size_of::<u64>())
            || !sample.food_total.is_finite()
            || !sample.total_energy.is_finite()
            || !sample.average_health.is_finite()
            || outcome.extinction.final_population != sample.population
            || outcome.recovery.final_population != sample.population
            || outcome.recovery.baseline_tick != baseline_tick
            || outcome.extinction.min_population > sample.population
            || outcome.recovery.trough_population != outcome.extinction.min_population
            || !recovery.matches_observations(
                baseline_tick,
                outcome.recovery.pre_intervention_population,
                outcome.extinction.min_population,
                status.target_tick,
                sample.population,
            )
            || !population_difference.is_bounded()
            || !population_mean_matches
            || (is_control
                && (population_difference.integrated_deficit != 0.0
                    || population_difference.normalized_difference != 0.0
                    || population_difference.terminal_gap != 0.0))
            || !outcome.recovery.recovery_ratio.is_finite()
            || outcome.recovery.recovery_ratio < 0.0
            || outcome.extinction.extinct != outcome.extinction.extinction_tick.is_some()
            || outcome.extinction.extinct != (outcome.extinction.min_population == 0)
            || outcome
                .extinction
                .extinction_tick
                .is_some_and(|tick| tick != recovery.trough_tick)
            || (is_control && outcome.first_divergence.is_some())
        {
            return Err(ControlError::Conflict(
                "checkpoint study outcome does not match its terminal boundary and recorded state"
                    .into(),
            ));
        }
        let first_divergence = outcome
            .first_divergence
            .map(|divergence| {
                if divergence.branch_id != outcome.branch_id
                    || divergence.tick <= baseline_tick
                    || divergence.tick > status.target_tick
                    || Some(divergence.command_applied_tick) != expected_command
                    || divergence.stage.is_empty()
                    || divergence.stage.len() > 128
                    || divergence.stage.chars().any(char::is_control)
                    || divergence.control_digest.is_empty()
                    || divergence.branch_digest.is_empty()
                    || divergence.control_digest.len() > 2048
                    || divergence.branch_digest.len() > 2048
                    || divergence.control_digest == divergence.branch_digest
                {
                    return Err(ControlError::Conflict(
                    "checkpoint study divergence does not match its observed branch and boundary"
                        .into(),
                ));
                }
                Ok(LabBranchDivergence {
                    tick: divergence.tick,
                    stage: divergence.stage,
                    control_digest: divergence.control_digest,
                    branch_digest: divergence.branch_digest,
                    command_applied_tick: divergence.command_applied_tick,
                    details: divergence.details.chars().take(512).collect(),
                })
            })
            .transpose()?;
        Ok(LabBranchOutcome {
            tick: sample.tick,
            population: sample.population,
            total_food: sample.food_total,
            total_energy: f64::from(sample.total_energy),
            average_health: (sample.population > 0).then_some(f64::from(sample.average_health)),
            final_digest: outcome.final_digest,
            command_applied_tick: outcome.command_applied_tick,
            minimum_population: outcome.extinction.min_population,
            extinction_tick: outcome.extinction.extinction_tick,
            baseline_tick,
            baseline_population: outcome.recovery.pre_intervention_population,
            recovery_ratio: (outcome.recovery.pre_intervention_population > 0)
                .then_some(outcome.recovery.recovery_ratio),
            recovery,
            population_difference: (!is_control).then_some(population_difference),
            first_divergence,
        })
    }

    fn project_lab_branch_report(
        status: &crate::control::CheckpointBranchStatusDto,
        intervention_tick: Option<u64>,
        metadata: crate::control::ArtifactMetadataDto,
        report: crate::branch_study::BranchStudyReport,
    ) -> Result<scriptbots_runtime::lab_workflows::LabBranchReport, crate::control::ControlError>
    {
        use crate::branch_study::{BRANCH_STUDY_REPORT_SCHEMA_VERSION, BranchStudySource};
        use crate::control::ControlError;
        use scriptbots_runtime::lab_workflows::{LAB_MAX_BRANCH_REPORT_BYTES, LabBranchReport};

        if status.status != "completed"
            || status.artifact_id.as_deref() != Some(metadata.artifact_id.as_str())
            || metadata.relative_path
                != format!("branches/{}/study/study_report.json", status.branch_id)
            || metadata.byte_size == 0
            || metadata.byte_size > LAB_MAX_BRANCH_REPORT_BYTES as u64
            || !native_lab_digest_is_valid(&metadata.checksum_blake3, blake3::OUT_LEN)
            || !native_lab_digest_is_valid(&metadata.checksum_sha256, 32)
            || report.schema_version != BRANCH_STUDY_REPORT_SCHEMA_VERSION
            || report.study_id != status.branch_id
            || report.checkpoint_tick != status.source_tick
            || report.checkpoint_tick.checked_add(report.horizon_ticks) != Some(status.target_tick)
            || report.horizon_ticks == 0
            || report.horizon_ticks > crate::control::MAX_CHECKPOINT_BRANCH_TICKS
            || report.pre_intervention_digest != status.world_digest_v1
            || !native_lab_digest_is_valid(
                &report.pre_intervention_digest,
                std::mem::size_of::<u64>(),
            )
            || !report.pre_intervention_digest_verified_for_all_branches
            || report.control_branch_id != "control"
            || report.branch_reports.len() != 1 + usize::from(intervention_tick.is_some())
            || intervention_tick
                .is_some_and(|tick| tick < status.source_tick || tick >= status.target_tick)
        {
            return Err(ControlError::Conflict(
                "checkpoint study report does not match its verified artifact and saved-source receipt"
                    .into(),
            ));
        }
        let BranchStudySource::SavedCheckpoint {
            artifact_path,
            byte_size,
            checksum_blake3,
        } = report.source
        else {
            return Err(ControlError::Conflict(
                "checkpoint study report lost its saved source".into(),
            ));
        };
        if artifact_path != "source_checkpoint.bin"
            || byte_size == 0
            || byte_size > scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES as u64
            || !native_lab_digest_is_valid(&checksum_blake3, blake3::OUT_LEN)
        {
            return Err(ControlError::Conflict(
                "checkpoint study source provenance is invalid".into(),
            ));
        }
        let mut control = None;
        let mut treatment = None;
        for outcome in report.branch_reports {
            if outcome.branch_id == "control" && control.is_none() {
                control = Some(project_lab_branch_outcome(
                    outcome,
                    status,
                    intervention_tick,
                    true,
                )?);
            } else if outcome.branch_id == "treatment" && treatment.is_none() {
                treatment = Some(project_lab_branch_outcome(
                    outcome,
                    status,
                    intervention_tick,
                    false,
                )?);
            } else {
                return Err(ControlError::Conflict(
                    "checkpoint study report contains duplicate or unrequested branches".into(),
                ));
            }
        }
        let control = control.ok_or_else(|| {
            ControlError::Conflict("checkpoint study report has no unchanged control".into())
        })?;
        if treatment.is_some() != intervention_tick.is_some()
            || treatment.as_ref().is_some_and(|outcome| {
                !outcome
                    .population_difference
                    .as_ref()
                    .is_some_and(|difference| {
                        difference.matches_terminal(control.population, outcome.population)
                            && (outcome.first_divergence.is_some()
                                || (difference.integrated_deficit == 0.0
                                    && difference.normalized_difference == 0.0))
                    })
                    || (outcome.first_divergence.is_none()
                        && (outcome.final_digest != control.final_digest
                            || outcome.population != control.population
                            || outcome.total_food != control.total_food
                            || outcome.total_energy != control.total_energy
                            || outcome.average_health != control.average_health))
            })
        {
            return Err(ControlError::Conflict(
                "checkpoint study population differences or divergence evidence disagree with its observations"
                    .into(),
            ));
        }
        Ok(LabBranchReport {
            branch_id: status.branch_id.clone(),
            artifact_id: metadata.artifact_id,
            base_seed: report.base_seed,
            source_tick: status.source_tick,
            target_tick: status.target_tick,
            source_world_digest: report.pre_intervention_digest,
            source_byte_size: byte_size,
            source_checksum_blake3: checksum_blake3,
            report_byte_size: metadata.byte_size,
            report_checksum_blake3: metadata.checksum_blake3,
            report_checksum_sha256: metadata.checksum_sha256,
            control,
            treatment,
        })
    }

    fn read_lab_checkpoint_branch_report(
        control: &crate::control::ControlHandle,
        branch_id: &str,
    ) -> Result<scriptbots_runtime::lab_workflows::LabBranchReport, crate::control::ControlError>
    {
        use crate::control::ControlError;
        use scriptbots_runtime::lab_workflows::LAB_MAX_BRANCH_REPORT_BYTES;

        let status = control.get_checkpoint_branch(branch_id)?;
        let intervention_tick = control.checkpoint_branch_intervention_tick(branch_id)?;
        let artifact_id = status
            .artifact_id
            .as_deref()
            .filter(|_| status.status == "completed")
            .ok_or_else(|| {
                ControlError::Conflict(
                    "study outcomes require a completed study with a verified report artifact"
                        .into(),
                )
            })?;
        let metadata = control.get_artifact(artifact_id)?;
        if metadata.byte_size > LAB_MAX_BRANCH_REPORT_BYTES as u64 {
            return Err(ControlError::PayloadTooLarge(format!(
                "native study report exceeds {LAB_MAX_BRANCH_REPORT_BYTES} bytes",
            )));
        }
        // The existing service revalidates retained paths, byte counts and both
        // checksums. Native parsing has its own smaller report-only bound.
        let (verified_metadata, bytes) = control.read_artifact_bytes(artifact_id)?;
        if metadata != verified_metadata || bytes.len() > LAB_MAX_BRANCH_REPORT_BYTES {
            return Err(ControlError::Conflict(
                "study report changed or exceeded its native preview bound".into(),
            ));
        }
        let report = serde_json::from_slice(&bytes)
            .map_err(|error| ControlError::Serialization(error.to_string()))?;
        let projected =
            project_lab_branch_report(&status, intervention_tick, verified_metadata, report)?;
        if control.get_checkpoint_branch(branch_id)? != status {
            return Err(ControlError::Conflict(
                "study receipt changed while its report was being read".into(),
            ));
        }
        Ok(projected)
    }

    fn native_lab_experiment_capabilities()
    -> scriptbots_runtime::lab_workflows::LabExperimentCapabilities {
        use crate::experiment_runner::{
            EXPERIMENT_BRAIN_FAMILIES, MAX_BATCH_TOTAL_TICKS, MAX_TICKS_PER_RUN,
        };
        use scriptbots_runtime::lab_workflows::{
            LabExperimentParameter, LabExperimentParameterCapability,
        };
        let config = scriptbots_core::ScriptBotsConfig::default();
        scriptbots_runtime::lab_workflows::LabExperimentCapabilities {
            families: EXPERIMENT_BRAIN_FAMILIES
                .iter()
                .map(|family| (*family).to_owned())
                .collect(),
            treatment_parameters: LabExperimentParameter::ALL
                .into_iter()
                .filter_map(|parameter| {
                    let range = scriptbots_core::knob_range(parameter.key())?;
                    if range.fresh_world_only {
                        return None;
                    }
                    let baseline_value = match parameter {
                        LabExperimentParameter::FoodGrowth => config.food_growth_rate,
                        LabExperimentParameter::Metabolism => config.metabolism_drain,
                        LabExperimentParameter::MovementCost => config.movement_drain,
                    };
                    Some(LabExperimentParameterCapability {
                        parameter,
                        baseline_value: f64::from(baseline_value),
                        min_value: range.min,
                        max_value: range.max,
                    })
                })
                .collect(),
            max_seed_count: 128,
            max_ticks_per_run: MAX_TICKS_PER_RUN,
            max_total_ticks: MAX_BATCH_TOTAL_TICKS,
            launch_description: format!(
                "Fresh worlds with the experiment runner's default environment ({} x {}; food cell width {}) and founding population. Runs execute sequentially.",
                config.world_width, config.world_height, config.food_cell_size,
            ),
        }
    }

    /// Construct the exact runner plan without creating a world, worker or file.
    /// Both admission and receipt verification use this one treatment mapping.
    fn native_lab_experiment_plan(
        request_id: &str,
        draft: &scriptbots_runtime::lab_workflows::LabExperimentDraft,
    ) -> Result<crate::experiment_runner::MatchedSeedExperimentRunner, crate::control::ControlError>
    {
        use crate::control::ControlError;
        use crate::experiment_runner::{
            MatchedSeedCohort, MatchedSeedExperimentRunner, ScenarioVariant,
        };

        draft
            .validate(&native_lab_experiment_capabilities())
            .map_err(ControlError::BadRequest)?;
        let intervention = draft
            .treatment
            .as_ref()
            .map(|treatment| {
                let value = treatment.value().map_err(ControlError::BadRequest)?;
                let mut patch = serde_json::Map::new();
                patch.insert(treatment.parameter.key().into(), serde_json::json!(value));
                Ok::<_, ControlError>(crate::ScenarioInterventionV1 {
                    tick: treatment.at_tick,
                    set: serde_json::Value::Object(patch),
                })
            })
            .transpose()?;
        let variants = [
            ("baseline", &draft.baseline_family),
            ("challenger", &draft.challenger_family),
        ]
        .into_iter()
        .map(|(variant_id, brain_family)| ScenarioVariant {
            variant_id: variant_id.into(),
            brain_family: brain_family.clone(),
            config_overrides: std::collections::BTreeMap::new(),
            interventions: if variant_id == "challenger" {
                intervention.iter().cloned().collect()
            } else {
                Vec::new()
            },
        })
        .collect();
        Ok(MatchedSeedExperimentRunner::new(
            request_id,
            MatchedSeedCohort {
                cohort_id: request_id.into(),
                seeds: draft.seeds().map_err(ControlError::BadRequest)?,
            },
            variants,
            draft.ticks_per_run,
            1,
            std::path::PathBuf::new(),
        ))
    }

    fn validate_created_lab_experiment(
        batch: &crate::control::ExperimentBatchStatusDto,
        request_id: &str,
        draft: &scriptbots_runtime::lab_workflows::LabExperimentDraft,
    ) -> Result<(), crate::control::ControlError> {
        use crate::control::ControlError;
        use std::collections::BTreeSet;

        let seeds: BTreeSet<_> = draft
            .seeds()
            .map_err(ControlError::BadRequest)?
            .into_iter()
            .collect();
        let expected_runs = seeds.len().checked_mul(2).ok_or_else(|| {
            ControlError::BadRequest("native experiment run count overflowed".into())
        })?;
        let expected_plan = native_lab_experiment_plan(request_id, draft)?
            .plan_digest()
            .map_err(|error| ControlError::BadRequest(error.to_string()))?;
        if batch.experiment_id != request_id
            || batch.plan_digest != expected_plan
            || batch.total_runs != expected_runs
            || batch.runs.len() != expected_runs
        {
            return Err(ControlError::Conflict(
                "created experiment does not match the requested identity, scientific plan and run count".into(),
            ));
        }
        let mut observed = BTreeSet::new();
        for run in &batch.runs {
            let expected_family = match run.variant_id.as_str() {
                "baseline" => &draft.baseline_family,
                "challenger" => &draft.challenger_family,
                _ => {
                    return Err(ControlError::Conflict(
                        "created experiment contains an unrequested arm".into(),
                    ));
                }
            };
            if &run.brain_family != expected_family
                || run.target_ticks != draft.ticks_per_run
                || !seeds.contains(&run.seed)
                || !observed.insert((run.variant_id.as_str(), run.seed))
                || run.run_id != format!("{request_id}-{}-seed{}", run.variant_id, run.seed)
            {
                return Err(ControlError::Conflict(
                    "created experiment does not match the requested families, seeds and horizon"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn create_lab_experiment(
        control: &crate::control::ControlHandle,
        request_id: String,
        session_id: scriptbots_runtime::HostSessionId,
        draft: scriptbots_runtime::lab_workflows::LabExperimentDraft,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        use crate::control::{ControlError, ExperimentCreateRequest, ExperimentVariantDto};
        use scriptbots_runtime::lab_workflows::{
            LabWorkflowResponse, experiment_request_identity_is_valid,
        };

        if !experiment_request_identity_is_valid(&request_id) {
            return Err(ControlError::BadRequest(
                "native experiment identity must be a safe 1..=92 byte path component".into(),
            ));
        }
        if control.read_snapshot()?.session_id != session_id {
            return Err(ControlError::Conflict(
                "native experiment launch belongs to a different owner session".into(),
            ));
        }
        let plan = native_lab_experiment_plan(&request_id, &draft)?;
        // The same pure runner preflight validates the complete scheduled patch
        // before the service can reserve capacity or write an admission record.
        plan.plan_digest()
            .map_err(|error| ControlError::BadRequest(error.to_string()))?;
        // Every optional field is explicit and stable. An unknown admission
        // outcome can be retried without changing the service's payload hash.
        let batch = control.create_experiment(ExperimentCreateRequest {
            experiment_id: Some(request_id.clone()),
            description: Some(if draft.treatment.is_some() {
                "Native Evolution Lab matched-seed ecological treatment comparison".into()
            } else {
                "Native Evolution Lab matched-seed brain-family comparison".into()
            }),
            variants: plan
                .variants
                .into_iter()
                .map(|variant| ExperimentVariantDto {
                    variant_id: variant.variant_id,
                    brain_family: variant.brain_family,
                    config_overrides: None,
                    interventions: variant.interventions,
                })
                .collect(),
            seeds: plan.cohort.seeds,
            ticks_per_run: Some(draft.ticks_per_run),
            max_concurrency: Some(1),
            idempotency_key: Some(format!(
                "native-lab-experiment-v1:{:016x}:{request_id}",
                session_id.get(),
            )),
        })?;
        // Projection omits per-run seeds, horizons and patches. Bind the full
        // source-aware plan and service matrix before reducing that evidence.
        validate_created_lab_experiment(&batch, &request_id, &draft)?;
        if control.read_snapshot()?.session_id != session_id {
            return Err(ControlError::Conflict(
                "native experiment owner changed while admission was being observed".into(),
            ));
        }
        Ok(LabWorkflowResponse::ExperimentCreated {
            request_id,
            session_id,
            experiment: project_lab_experiment(batch)?,
        })
    }

    fn create_lab_checkpoint(
        control: &crate::control::ControlHandle,
        request_id: String,
        session_id: scriptbots_runtime::HostSessionId,
    ) -> Result<scriptbots_runtime::lab_workflows::LabWorkflowResponse, crate::control::ControlError>
    {
        use scriptbots_runtime::lab_workflows::{
            LabCheckpoint, LabWorkflowResponse, checkpoint_request_identity_is_valid,
        };
        if !checkpoint_request_identity_is_valid(&request_id) {
            return Err(crate::control::ControlError::BadRequest(
                "native checkpoint request identity must contain 1..=256 bytes without control characters".into(),
            ));
        }
        // This handle stays attached to one owner session. Check that real
        // source before admitting a save; UI selection alone is not authority.
        if control.read_snapshot()?.session_id != session_id {
            return Err(crate::control::ControlError::Conflict(
                "native checkpoint save belongs to a different owner session".into(),
            ));
        }
        let checkpoint = control.create_checkpoint(crate::control::CheckpointCreateRequest {
            description: Some("Native Evolution Lab checkpoint".into()),
            idempotency_key: Some(format!(
                "native-lab-v1:{:016x}:{request_id}",
                session_id.get()
            )),
        })?;
        Ok(LabWorkflowResponse::CheckpointCreated {
            request_id,
            session_id,
            checkpoint: LabCheckpoint {
                checkpoint_id: checkpoint.checkpoint_id,
                tick: checkpoint.tick,
                agent_count: checkpoint.agent_count,
                byte_size: checkpoint.byte_size,
                world_digest: checkpoint.world_digest_v1,
            },
        })
    }

    fn project_lab_comparison(
        comparison: crate::control::ExperimentComparisonDto,
        metric: scriptbots_runtime::lab_workflows::LabMetric,
    ) -> Result<scriptbots_runtime::lab_workflows::LabComparison, crate::control::ControlError> {
        use scriptbots_runtime::lab_workflows::LabComparison;

        if comparison.metric != metric.key() {
            return Err(crate::control::ControlError::Conflict(
                "comparison service returned a different scientific endpoint".into(),
            ));
        }
        Ok(LabComparison {
            experiment_id: comparison.experiment_id,
            baseline_variant: comparison.baseline_variant,
            challenger_variant: comparison.challenger_variant,
            metric,
            endpoint_tick: comparison.endpoint_tick,
            matched_seeds: comparison.matched_seeds,
            mean_difference: comparison.mean_difference,
            ci_95: comparison.ci_95,
            standardized_effect: comparison.standardized_effect,
            p_value: comparison.p_value,
            adjusted_p_value: comparison.adjusted_p_value,
            descriptive_only: comparison.descriptive_only,
            underpowered_reason: comparison.underpowered_reason,
            undefined_effect_reason: comparison.undefined_effect_reason,
            plan_digest: comparison.plan_digest,
            status_generation: comparison.status_generation,
        })
    }

    fn project_lab_comparison_family(
        family: crate::control::ExperimentComparisonFamilyDto,
    ) -> Result<scriptbots_runtime::lab_workflows::LabComparisonFamily, crate::control::ControlError> {
        use scriptbots_runtime::lab_workflows::{
            LabComparisonFamily, LabComparisonInference, LabMetric,
        };

        let metric_for_key = |key: &str| {
            LabMetric::ALL
                .into_iter()
                .find(|metric| metric.key() == key)
                .ok_or_else(|| {
                    crate::control::ControlError::Conflict(
                        "comparison family contains an unsupported scientific endpoint".into(),
                    )
                })
        };
        let metrics = family
            .metrics
            .iter()
            .map(|key| metric_for_key(key))
            .collect::<Result<Vec<_>, _>>()?;
        let comparisons = family
            .comparisons
            .into_iter()
            .map(|comparison| {
                let metric = metric_for_key(&comparison.metric)?;
                project_lab_comparison(comparison, metric)
            })
            .collect::<Result<Vec<_>, crate::control::ControlError>>()?;
        Ok(LabComparisonFamily {
            schema_version: family.schema_version,
            experiment_id: family.experiment_id,
            baseline_variant: family.baseline_variant,
            challenger_variants: family.challenger_variants,
            metrics,
            endpoint_tick: family.endpoint_tick,
            matched_seeds: family.matched_seeds,
            plan_digest: family.plan_digest,
            status_generation: family.status_generation,
            correction: family.params.correction.as_str().into(),
            alpha: family.params.alpha,
            alternative: family.params.alternative.as_str().into(),
            bootstrap_iterations: family.params.bootstrap_iterations,
            permutation_iterations: family.params.permutation_iterations,
            resampling_seed: family.params.resampling_seed,
            recommended_pairs: family.params.recommended_pairs,
            inference: family.inference.map(|inference| LabComparisonInference {
                p_value_procedure: inference.p_value_procedure.as_str().into(),
                sign_assignments_evaluated: inference.sign_assignments_evaluated,
                confidence_interval_procedure: inference
                    .confidence_interval_procedure
                    .as_str()
                    .into(),
            }),
            comparisons,
        })
    }

    fn project_lab_experiment(
        batch: crate::control::ExperimentBatchStatusDto,
    ) -> Result<scriptbots_runtime::lab_workflows::LabExperiment, crate::control::ControlError>
    {
        use scriptbots_runtime::lab_workflows::{
            LAB_MAX_VARIANTS, LabExperiment, LabExperimentSummary, LabVariantProgress,
        };
        if batch.runs.len() > 4096 {
            return Err(crate::control::ControlError::PayloadTooLarge(
                "experiment exceeds Lab run projection bound".into(),
            ));
        }
        let mut variants = std::collections::BTreeMap::<String, LabVariantProgress>::new();
        for run in batch.runs {
            let row =
                variants
                    .entry(run.variant_id.clone())
                    .or_insert_with(|| LabVariantProgress {
                        variant_id: run.variant_id,
                        brain_family: run.brain_family,
                        total_runs: 0,
                        completed_runs: 0,
                        failed_runs: 0,
                        running_runs: 0,
                    });
            row.total_runs += 1;
            match run.state.as_str() {
                "completed" => row.completed_runs += 1,
                "failed" => row.failed_runs += 1,
                "running" => row.running_runs += 1,
                _ => {}
            }
            if variants.len() > LAB_MAX_VARIANTS {
                return Err(crate::control::ControlError::PayloadTooLarge(
                    "experiment exceeds Lab variant projection bound".into(),
                ));
            }
        }
        Ok(LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: batch.experiment_id,
                status: batch.status,
                total_runs: batch.total_runs,
                completed_runs: batch.completed_runs,
                failed_runs: batch.failed_runs,
            },
            plan_digest: batch.plan_digest,
            generation: batch.generation,
            variants: variants.into_values().collect(),
            error_reason: batch
                .error_reason
                .map(|reason| reason.chars().take(2048).collect()),
        })
    }

    /// Shared context passed to renderer implementations.
    pub struct RendererContext<'a> {
        pub host: ChannelHostPort,
        pub analytics: SharedAnalytics,
        pub control_runtime: &'a ControlRuntime,
        pub command_submit: CommandSubmit,
        /// The run's scenario identity (id, schema version, bootstrap policy).
        pub scenario: Arc<ScenarioIdentityV0>,
    }

    pub trait Renderer {
        /// Stable identifier describing the renderer implementation (e.g., "gpui", "terminal").
        fn name(&self) -> &'static str;

        /// Launch the renderer; blocks until the rendering session completes.
        fn run(&self, ctx: RendererContext<'_>) -> Result<()>;
    }

    #[cfg(test)]
    mod timeline_tests {
        use super::*;
        use crate::control::tests::TestHost;
        use scriptbots_core::ScriptBotsConfig;
        use scriptbots_render::{
            TimelineReviewRequest, TimelineReviewResponse, render_png_offscreen,
        };

        fn finish_native_lab_request(
            model: &mut scriptbots_runtime::lab_workflows::LabWorkflows,
        ) -> Option<(String, Arc<scriptbots_runtime::RenderSnapshot>)> {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while model.is_busy() {
                if let Some(frame) = model.poll() {
                    return Some(frame);
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "native Lab worker timed out"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            None
        }

        fn native_lab_replay_fixture() -> (
            TestHost,
            crate::control::ControlHandle,
            scriptbots_runtime::lab_workflows::LabCheckpoint,
            std::path::PathBuf,
        ) {
            let directory = tempfile::Builder::new()
                .prefix("native-lab-replay-")
                .tempdir()
                .unwrap()
                .keep()
                .canonicalize()
                .unwrap();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                topography_enabled: false,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                reproduction_energy_threshold: f32::MAX,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
            for _ in 0..2 {
                let agent = world
                    .try_spawn_agent(scriptbots_core::AgentData::default())
                    .unwrap();
                assert!(
                    world
                        .bind_agent_brain(agent, brains.population()[0])
                        .unwrap()
                );
            }
            let host = TestHost::spawn(world);
            let handle = host.handle().with_artifacts_dir(directory.clone()).unwrap();
            let checkpoint = project_lab_checkpoint(
                handle
                    .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                    .unwrap(),
            );
            assert_eq!(checkpoint.agent_count, 2);
            (host, handle, checkpoint, directory)
        }

        #[test]
        fn native_lab_replay_provider_uses_selected_cut_and_exact_non_event_target() {
            use scriptbots_runtime::lab_workflows::{
                LabReplayVerification, LabWorkflowRequest as Request,
                LabWorkflowResponse as Response,
            };

            let (host, handle, checkpoint, _) = native_lab_replay_fixture();
            for _ in 0..2 {
                host.wait_applied(&handle.step().unwrap());
            }
            let target = handle.read_snapshot().unwrap();
            assert_eq!(target.world.tick, 2);
            assert!(!target.world.agents.is_empty());
            assert!(
                target
                    .narrative_events
                    .iter()
                    .all(|event| event.tick.0 != target.world.tick),
                "this target must be reachable without a narrative event selection"
            );
            let newer = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            assert_eq!(newer.tick, target.world.tick);
            for _ in 0..3 {
                host.wait_applied(&handle.step().unwrap());
            }
            let live = handle.read_snapshot().unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let Response::ReplayCapabilities(capabilities) =
                provider(Request::ReplayCapabilities).unwrap()
            else {
                panic!("expected actual replay capabilities");
            };
            assert_eq!(capabilities.session_id, live.session_id);
            assert_eq!(capabilities.observed_tick, live.world.tick);
            assert_eq!(
                capabilities.max_verification_ticks,
                crate::control::MAX_EVENT_REVIEW_TICKS
            );

            let Response::ReplayFrame(review) = provider(Request::ReviewReplay {
                session_id: live.session_id,
                checkpoint: checkpoint.clone(),
                target_tick: target.world.tick,
            })
            .unwrap() else {
                panic!("expected the selected checkpoint's replay frame");
            };
            assert_eq!(review.summary.session_id, live.session_id);
            assert_eq!(review.summary.checkpoint, checkpoint);
            assert_ne!(review.summary.checkpoint.checkpoint_id, newer.checkpoint_id);
            assert_eq!(review.summary.target_tick, target.world.tick);
            assert_eq!(
                review.summary.verification,
                LabReplayVerification::CapturedInterval {
                    verified_through_tick: live.world.tick,
                    captured_current_digest: live_digest.overall.clone(),
                }
            );
            assert_eq!(review.snapshot.session_id, live.session_id);
            assert_eq!(review.snapshot.world.tick, target.world.tick);
            assert_eq!(review.snapshot.world.world, target.world.world);
            assert_eq!(review.snapshot.layers.food, target.layers.food);
            assert!(review.snapshot.agent_visuals_complete());
            // Arena handles belong to each reconstructed presentation; stable
            // agent identities and every other published field must agree.
            let logical_agents = |snapshot: &scriptbots_runtime::RenderSnapshot| {
                let mut agents = serde_json::to_value(&snapshot.world.agents).unwrap();
                for agent in agents.as_array_mut().unwrap() {
                    agent.as_object_mut().unwrap().remove("id");
                }
                agents
            };
            assert_eq!(logical_agents(&review.snapshot), logical_agents(&target));

            let Response::ReplayFrame(saved) = provider(Request::ReviewReplay {
                session_id: live.session_id,
                checkpoint: checkpoint.clone(),
                target_tick: checkpoint.tick,
            })
            .unwrap() else {
                panic!("expected the exact saved cut");
            };
            assert_eq!(saved.summary.verification, LabReplayVerification::SavedCut);
            assert_eq!(saved.summary.checkpoint, checkpoint);
            assert_eq!(saved.snapshot.world.tick, checkpoint.tick);

            for field in [
                "checkpoint_id",
                "tick",
                "agent_count",
                "byte_size",
                "world_digest",
            ] {
                let mut stale = checkpoint.clone();
                match field {
                    "checkpoint_id" => stale.checkpoint_id = "missing-replay-cut".into(),
                    "tick" => stale.tick += 1,
                    "agent_count" => stale.agent_count += 1,
                    "byte_size" => stale.byte_size += 1,
                    "world_digest" => {
                        stale.world_digest.replace_range(
                            ..1,
                            if checkpoint.world_digest.starts_with('0') {
                                "1"
                            } else {
                                "0"
                            },
                        );
                    }
                    _ => unreachable!(),
                }
                assert!(
                    provider(Request::ReviewReplay {
                        session_id: live.session_id,
                        checkpoint: stale,
                        target_tick: target.world.tick,
                    })
                    .is_err(),
                    "changed selected checkpoint field was accepted: {field}"
                );
            }
            assert!(
                provider(Request::ReviewReplay {
                    session_id: scriptbots_runtime::HostSessionId::new(live.session_id.get() + 1),
                    checkpoint: checkpoint.clone(),
                    target_tick: target.world.tick,
                })
                .is_err()
            );
            assert!(
                provider(Request::ReviewReplay {
                    session_id: live.session_id,
                    checkpoint,
                    target_tick: live.world.tick + 1,
                })
                .is_err()
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
        }

        #[test]
        fn native_lab_replay_provider_keeps_recovered_cuts_inspectable_without_inventing_history() {
            use scriptbots_runtime::lab_workflows::{
                LabReplayVerification, LabWorkflowRequest as Request,
                LabWorkflowResponse as Response,
            };

            let (checkpoint, directory, original_session) = {
                let (host, handle, checkpoint, directory) = native_lab_replay_fixture();
                let original_session = handle.session_id();
                drop(handle);
                drop(host);
                (checkpoint, directory, original_session)
            };
            let host = TestHost::spawn_with_identity(
                scriptbots_core::WorldState::new(ScriptBotsConfig {
                    rng_seed: Some(91),
                    world_width: 120,
                    world_height: 120,
                    food_cell_size: 20,
                    population_minimum: 0,
                    population_spawn_interval: 0,
                    persistence_interval: 0,
                    closed: true,
                    ..ScriptBotsConfig::default()
                })
                .unwrap(),
                None,
                scriptbots_runtime::HostSessionId::new(original_session.get() + 1),
            );
            let handle = host.handle().with_artifacts_dir(directory).unwrap();
            let live = handle.read_snapshot().unwrap();
            assert_ne!(live.session_id, original_session);
            let digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let Response::ReplayFrame(saved) = provider(Request::ReviewReplay {
                session_id: live.session_id,
                checkpoint: checkpoint.clone(),
                target_tick: checkpoint.tick,
            })
            .unwrap() else {
                panic!("a verified recovered cut remains inspectable");
            };
            assert_eq!(saved.summary.verification, LabReplayVerification::SavedCut);
            assert_eq!(saved.summary.checkpoint, checkpoint);
            assert_eq!(saved.snapshot.world.agents.len(), checkpoint.agent_count);

            // Advancing this new owner does not supply the old owner's input history.
            host.wait_applied(&handle.step().unwrap());
            let advanced = handle.read_snapshot().unwrap();
            let advanced_digest = host.port.scientific_digest_v1().unwrap();
            assert!(
                provider(Request::ReviewReplay {
                    session_id: live.session_id,
                    checkpoint,
                    target_tick: 1,
                })
                .is_err()
            );
            assert_ne!(advanced_digest, digest);
            assert_eq!(host.port.scientific_digest_v1().unwrap(), advanced_digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &advanced));
        }

        #[test]
        fn native_lab_export_directory_resolution_is_explicit_and_side_effect_free() {
            use std::ffi::OsStr;

            let temporary = tempfile::tempdir().unwrap();
            let root = temporary.path().canonicalize().unwrap();
            let default = resolve_lab_export_directory(&root, None).unwrap();
            assert_eq!(std::path::Path::new(&default), root.join("exports"));
            assert!(!root.join("exports").exists());
            let nested = root.join("chosen").join("files");
            let explicit = resolve_lab_export_directory(&root, Some(nested.as_os_str())).unwrap();
            assert_eq!(std::path::Path::new(&explicit), nested);
            assert!(!nested.exists());
            let relative =
                resolve_lab_export_directory(&root, Some(OsStr::new("./chosen/files"))).unwrap();
            assert_eq!(relative, explicit);
            for invalid in ["", "../outside", "chosen/../outside", "line\nbreak"] {
                assert!(
                    resolve_lab_export_directory(&root, Some(OsStr::new(invalid))).is_err(),
                    "invalid export configuration accepted: {invalid:?}"
                );
            }
            assert!(
                resolve_lab_export_directory(&root, Some(OsStr::new(&"x".repeat(4097)))).is_err()
            );
            assert!(resolve_lab_export_directory(std::path::Path::new("relative"), None).is_err());
        }

        #[test]
        fn native_lab_artifact_provider_exports_real_checkpoint_and_experiment_bytes() {
            use scriptbots_runtime::lab_workflows::{
                LAB_PAGE_SIZE, LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };

            let temporary = tempfile::tempdir().unwrap();
            let root = temporary.path().canonicalize().unwrap();
            let destination = root.join("exports");
            let destination_text = destination.to_str().unwrap().to_owned();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp)
                .unwrap()
                .population;
            crate::seed_founders(&mut world, &brains, crate::FounderRecipe::Spread).unwrap();
            let host = TestHost::spawn(world);
            let handle = host.handle().with_artifacts_dir(root.clone()).unwrap();
            let checkpoint = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            assert!(checkpoint.agent_count > 0);
            let runner = crate::control::tests::comparison_catalog_runner(
                &root,
                "native-artifact-export",
                vec![7],
                0.0,
            );
            runner
                .execute_batch(&runner.output_dir.join("status.json"))
                .unwrap();
            let before = handle.read_snapshot().unwrap();
            let digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit_with_export_directory(
                handle.clone(),
                Ok(destination_text.clone()),
            );
            let mut cursor = None;
            let mut offset = 0;
            let mut artifacts = std::collections::BTreeMap::new();
            loop {
                let Response::Artifacts(page) =
                    provider(Request::ListArtifacts { cursor }).unwrap()
                else {
                    panic!("expected the actual artifact catalog");
                };
                assert_eq!(page.export_directory, destination_text);
                assert_eq!(page.offset, offset);
                assert!(page.items.len() <= LAB_PAGE_SIZE);
                offset += page.items.len();
                for artifact in page.items {
                    assert!(
                        artifacts
                            .insert(artifact.artifact_id.clone(), artifact)
                            .is_none()
                    );
                }
                if page.next_cursor.is_none() {
                    assert_eq!(artifacts.len(), page.total);
                    break;
                }
                assert!(offset < page.total);
                cursor = page.next_cursor;
            }
            assert!(
                !destination.exists(),
                "catalog reads must not create export files"
            );
            let saved = artifacts.get(&checkpoint.checkpoint_id).unwrap().clone();
            let experiment = artifacts
                .values()
                .find(|artifact| artifact.artifact_id != checkpoint.checkpoint_id)
                .expect("the completed experiment exposes a verified artifact")
                .clone();
            let redirected = root.join("not-displayed");
            let refusal = provider(Request::ExportArtifact {
                request_id: "redirected-export".into(),
                session_id: before.session_id,
                artifact: saved.clone(),
                export_directory: redirected.to_str().unwrap().into(),
            })
            .err()
            .expect("a changed destination must be refused");
            assert!(refusal.contains("destination changed"));
            assert!(!redirected.exists());
            assert!(!destination.exists());

            for (index, artifact) in [saved, experiment].into_iter().enumerate() {
                let request_id = format!("native-export-{index}");
                let (metadata, expected) =
                    handle.read_artifact_bytes(&artifact.artifact_id).unwrap();
                assert_eq!(
                    serde_json::to_value(&artifact).unwrap(),
                    serde_json::to_value(metadata).unwrap()
                );
                let request = Request::ExportArtifact {
                    request_id: request_id.clone(),
                    session_id: before.session_id,
                    artifact: artifact.clone(),
                    export_directory: destination_text.clone(),
                };
                let Response::ArtifactExported(receipt) = provider(request.clone()).unwrap() else {
                    panic!("only a completed file export may return this receipt");
                };
                assert_eq!(receipt.request_id, request_id);
                assert_eq!(receipt.session_id, before.session_id);
                assert_eq!(receipt.artifact, artifact);
                assert_eq!(receipt.export_directory, destination_text);
                let expected_path = destination.join(&request_id).join(&artifact.filename);
                assert_eq!(std::path::Path::new(&receipt.output_path), expected_path);
                assert_eq!(
                    std::path::Path::new(&receipt.manifest_path),
                    destination.join(&request_id).join("export-manifest.json")
                );
                let written = std::fs::read(&receipt.output_path).unwrap();
                assert_eq!(written, expected);
                assert_eq!(
                    crate::control::compute_blake3(&written),
                    artifact.checksum_blake3
                );
                assert_eq!(
                    crate::control::compute_sha256(&written),
                    artifact.checksum_sha256
                );
                let manifest_bytes = std::fs::read(&receipt.manifest_path).unwrap();
                let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
                assert_eq!(manifest["schema"], "scriptbots.native-artifact-export.v1");
                assert_eq!(manifest["request_id"], request_id);
                assert_eq!(
                    manifest["source_session_id"],
                    before.session_id.get().to_string()
                );
                assert_eq!(
                    manifest["artifact"],
                    serde_json::to_value(&artifact).unwrap()
                );
                assert_eq!(manifest["output_path"], receipt.output_path);
                assert_eq!(manifest["manifest_path"], receipt.manifest_path);
                assert!(
                    provider(request).is_err(),
                    "repeated export must preserve the existing operation directory"
                );
                assert_eq!(std::fs::read(&receipt.output_path).unwrap(), expected);
                assert_eq!(
                    std::fs::read(&receipt.manifest_path).unwrap(),
                    manifest_bytes
                );
            }
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &before));
            handle.data_services().shutdown_experiments().unwrap();
        }

        #[test]
        fn native_lab_export_configuration_failure_keeps_other_services_available() {
            use scriptbots_runtime::lab_workflows::{
                LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };

            let temporary = tempfile::tempdir().unwrap();
            let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(17),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(temporary.path().to_path_buf())
                .unwrap();
            let provider = lab_workflow_submit_with_export_directory(
                handle,
                Err("Export directory configuration is invalid.".into()),
            );
            let refusal = provider(Request::ListArtifacts { cursor: None })
                .err()
                .expect("export configuration failure remains visible");
            assert!(refusal.contains("Export directory configuration is invalid."));
            let Response::Checkpoints(page) =
                provider(Request::ListCheckpoints { cursor: None }).unwrap()
            else {
                panic!("an unavailable export directory must not disable checkpoint inspection");
            };
            assert_eq!(page.total, 0);
        }

        #[test]
        fn native_lab_failed_run_retry_uses_real_generation_guard_and_retains_completed_results() {
            use crate::experiment_runner::RunState;
            use scriptbots_runtime::lab_workflows::{
                LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };
            let root = tempfile::tempdir().unwrap();
            let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let runner = crate::control::tests::comparison_catalog_runner(
                root.path(),
                "native-failed-retry",
                vec![7],
                0.0,
            );
            let completed = [0, 1].map(|index| {
                runner
                    .execute_single_run(&runner.variants[index], 7)
                    .unwrap()
            });
            let directory = runner.output_dir.clone();
            let state_file = directory.join("status.json");
            let mut failed = runner.load_or_create_status(&state_file).unwrap();
            for run in &mut failed.runs {
                run.state = RunState::Running;
            }
            runner.save_status(&state_file, &mut failed).unwrap();
            // Model an interrupted terminal-status publication with real owner
            // continuations and a successful peer retained in the same batch.
            failed.runs[0].state = RunState::Failed;
            failed.runs[0].error_reason = Some("completion status publication failed".into());
            failed.runs[1] = completed[1].clone();
            failed.completed_runs = 1;
            failed.failed_runs = 1;
            runner.save_status(&state_file, &mut failed).unwrap();
            let source = handle.read_snapshot().unwrap().session_id;
            let before = host.port.scientific_digest_v1().unwrap();
            let original_status = std::fs::read(&state_file).unwrap();
            let peer_path = directory.join(format!("{}.checkpoint", completed[1].run_id));
            let completed_peer = std::fs::read(&peer_path).unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let request = |session_id, expected_generation| Request::RetryFailedExperiment {
                experiment_id: "native-failed-retry".into(),
                session_id,
                expected_generation,
            };
            let foreign = scriptbots_runtime::HostSessionId::new(source.get().wrapping_add(1));
            assert!(
                provider(request(foreign, failed.generation))
                    .is_err_and(|error| error.contains("owner session"))
            );
            assert!(
                provider(request(source, failed.generation + 1))
                    .is_err_and(|error| error.contains("generation changed"))
            );
            assert_eq!(std::fs::read(&state_file).unwrap(), original_status);
            let Response::Experiment(admitted) =
                provider(request(source, failed.generation)).unwrap()
            else {
                panic!("retry must return an observed experiment status");
            };
            assert!(admitted.generation > failed.generation);
            assert!(admitted.summary.completed_runs >= 1);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            let observed = loop {
                let Response::Experiment(observed) = provider(Request::GetExperiment {
                    experiment_id: "native-failed-retry".into(),
                })
                .unwrap() else {
                    panic!("expected retained experiment status");
                };
                if observed.summary.status == "completed" {
                    break observed;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "native retry did not complete: {observed:?}"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            assert_eq!(observed.summary.completed_runs, 2);
            assert_eq!(observed.summary.failed_runs, 0);
            assert_eq!(observed.plan_digest, admitted.plan_digest);
            assert_eq!(std::fs::read(peer_path).unwrap(), completed_peer);
            let retained = handle.get_experiment("native-failed-retry").unwrap();
            assert_eq!(retained.runs[1].final_digest, completed[1].final_digest);
            assert!(directory.join("status.json.retries").is_dir());
            assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        }

        #[test]
        fn native_lab_family_preserves_joint_correction_and_exact_source_without_advancing_owner() {
            use scriptbots_runtime::lab_workflows::{
                LabMetric, LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };

            let root = tempfile::tempdir().unwrap();
            let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let runner = crate::control::tests::comparison_catalog_family_runner(
                root.path(),
                "native-family",
                vec![29, 7, 11],
                0.0,
                &[("baseline", 0.0), ("food", 10.0), ("null", 0.0)],
            );
            let status_path = runner.output_dir.join("status.json");
            let completed = runner.execute_batch(&status_path).unwrap();
            assert_eq!(completed.completed_runs, 9);
            let saved_status = std::fs::read(&status_path).unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let Response::ComparisonFamily(family) = provider(Request::CompareFamily {
                experiment_id: "native-family".into(),
                baseline_variant: "baseline".into(),
                challenger_variants: vec!["food".into(), "null".into()],
                metrics: vec![LabMetric::TotalFood, LabMetric::AliveAgents],
            })
            .unwrap() else {
                panic!("expected one complete comparison family");
            };
            assert_eq!(family.schema_version, 1);
            assert_eq!(family.challenger_variants, ["food", "null"]);
            assert_eq!(family.metrics, [LabMetric::TotalFood, LabMetric::AliveAgents]);
            assert_eq!(family.matched_seeds, [7, 11, 29]);
            assert_eq!(family.endpoint_tick, 2);
            assert_eq!(family.plan_digest, completed.plan_digest);
            assert_eq!(family.status_generation, completed.generation);
            assert_eq!(family.correction, "benjamini_hochberg");
            assert_eq!(family.alternative, "two_sided");
            assert_eq!(family.alpha, 0.05);
            let inference = family.inference.as_ref().unwrap();
            assert_eq!(inference.p_value_procedure, "paired_sign_flip_exact");
            assert_eq!(inference.sign_assignments_evaluated, 8);
            assert_eq!(inference.confidence_interval_procedure, "percentile_bootstrap");
            assert_eq!(family.comparisons.len(), 4);
            assert_eq!(
                family.comparisons.iter().map(|row| {
                    (row.challenger_variant.as_str(), row.metric)
                }).collect::<Vec<_>>(),
                [
                    ("food", LabMetric::TotalFood),
                    ("food", LabMetric::AliveAgents),
                    ("null", LabMetric::TotalFood),
                    ("null", LabMetric::AliveAgents),
                ]
            );
            // The real food contrast has p=2/8; the other three cells are null.
            // Correcting four cells together yields 1, rather than the 0.25
            // produced by separately requesting just this pair and endpoint.
            assert!(family.comparisons[0].mean_difference > 0.0);
            assert_eq!(family.comparisons[0].p_value, Some(0.25));
            assert_eq!(family.comparisons[0].adjusted_p_value, Some(1.0));
            assert_eq!(
                handle.compare_experiment_variants(
                    "native-family", "baseline", "food", "total_food"
                ).unwrap().adjusted_p_value,
                Some(0.25)
            );
            for row in &family.comparisons {
                assert_eq!(row.matched_seeds, family.matched_seeds);
                assert_eq!(row.endpoint_tick, family.endpoint_tick);
                assert_eq!(row.plan_digest, family.plan_digest);
                assert_eq!(row.status_generation, family.status_generation);
            }
            for row in &family.comparisons[1..] {
                assert_eq!(row.mean_difference, 0.0);
                assert_eq!(row.p_value, Some(1.0));
            }
            assert!(provider(Request::CompareFamily {
                experiment_id: "native-family".into(),
                baseline_variant: "baseline".into(),
                challenger_variants: vec!["food".into(), "missing".into()],
                metrics: vec![LabMetric::TotalFood],
            }).is_err(), "a missing member must refuse the whole requested matrix");
            assert!(provider(Request::CompareFamily {
                experiment_id: "native-family".into(),
                baseline_variant: "baseline".into(),
                challenger_variants: vec!["food".into()],
                metrics: vec![LabMetric::TotalFood, LabMetric::TotalFood],
            }).is_err(), "duplicate endpoints must not change the correction family");
            assert_eq!(std::fs::read(&status_path).unwrap(), saved_status);
            assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
        }

        #[test]
        fn native_lab_provider_uses_verified_experiment_bundles_and_saved_checkpoint_cuts() {
            use scriptbots_runtime::lab_workflows::{
                LabMetric, LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };
            let root = tempfile::tempdir().unwrap();
            let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let runner = crate::control::tests::comparison_catalog_runner(
                root.path(),
                "gui-lab",
                vec![29, 7],
                0.0,
            );
            runner
                .execute_batch(&runner.output_dir.join("status.json"))
                .unwrap();
            let checkpoint = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            host.wait_applied(&handle.step().unwrap());
            let before = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            match provider(Request::ListExperiments { cursor: None }).unwrap() {
                Response::Experiments(page) => {
                    assert_eq!(page.total, 1);
                    assert_eq!(page.items[0].experiment_id, "gui-lab");
                    assert_eq!(page.items[0].completed_runs, 4);
                }
                _ => panic!("wrong catalog response"),
            }
            match provider(Request::GetExperiment {
                experiment_id: "gui-lab".into(),
            })
            .unwrap()
            {
                Response::Experiment(batch) => {
                    assert_eq!(batch.variants.len(), 2);
                    assert_eq!(batch.variants[0].variant_id, "baseline");
                    assert_eq!(batch.variants[1].variant_id, "challenger");
                    assert!(
                        batch
                            .variants
                            .iter()
                            .all(|variant| variant.completed_runs == 2)
                    );
                }
                _ => panic!("wrong details response"),
            }
            for metric in LabMetric::ALL {
                let direct = handle
                    .compare_experiment_variants("gui-lab", "baseline", "challenger", metric.key())
                    .unwrap();
                match provider(Request::Compare {
                    experiment_id: "gui-lab".into(),
                    baseline_variant: "baseline".into(),
                    challenger_variant: "challenger".into(),
                    metric,
                })
                .unwrap()
                {
                    Response::Comparison(comparison) => {
                        assert_eq!(comparison.metric, metric);
                        assert_eq!(comparison.matched_seeds, vec![7, 29]);
                        assert_eq!(
                            comparison.mean_difference.to_bits(),
                            direct.mean_difference.to_bits()
                        );
                        assert_eq!(comparison.ci_95, direct.ci_95);
                        assert_eq!(comparison.p_value, direct.p_value);
                        assert_eq!(comparison.adjusted_p_value, direct.adjusted_p_value);
                        assert_eq!(comparison.standardized_effect, direct.standardized_effect);
                        assert_eq!(comparison.plan_digest, direct.plan_digest);
                        assert_eq!(comparison.status_generation, direct.status_generation);
                        assert_eq!(comparison.endpoint_tick, 2);
                        // The fixture's arms retain different food but the same
                        // population. Stamping a requested metric over the former
                        // population-only result must fail this control.
                        if metric == LabMetric::TotalFood {
                            assert!(comparison.mean_difference > 0.0);
                        } else if metric == LabMetric::AliveAgents {
                            assert_eq!(comparison.mean_difference, 0.0);
                        }
                    }
                    _ => panic!("wrong comparison response"),
                }
            }
            assert!(
                provider(Request::Compare {
                    experiment_id: "gui-lab".into(),
                    baseline_variant: "baseline".into(),
                    challenger_variant: "baseline".into(),
                    metric: LabMetric::AliveAgents,
                })
                .is_err()
            );
            assert!(
                provider(Request::ResumeExperiment {
                    experiment_id: "gui-lab".into()
                })
                .is_err(),
                "a completed batch has no unfinished runs"
            );
            assert!(
                provider(Request::CancelExperiment {
                    experiment_id: "unknown".into()
                })
                .is_err()
            );
            match provider(Request::ListCheckpoints { cursor: None }).unwrap() {
                Response::Checkpoints(page) => {
                    assert_eq!(page.total, 1);
                    assert_eq!(page.items[0].checkpoint_id, checkpoint.checkpoint_id);
                    assert_eq!(page.items[0].world_digest, checkpoint.world_digest_v1);
                }
                _ => panic!("wrong checkpoint catalog response"),
            }
            let cut = project_lab_checkpoint(checkpoint.clone());
            let session_id = handle.session_id();
            let mut changed = cut.clone();
            changed.byte_size += 1;
            assert!(matches!(
                provider(Request::ReviewCheckpoint {
                    session_id,
                    checkpoint: changed,
                }),
                Err(reason) if reason.contains("metadata changed")
            ));
            match provider(Request::ReviewCheckpoint {
                session_id,
                checkpoint: cut.clone(),
            })
            .unwrap()
            {
                Response::CheckpointFrame {
                    checkpoint_id,
                    snapshot,
                } => {
                    assert_eq!(checkpoint_id, checkpoint.checkpoint_id);
                    assert_eq!(snapshot.world.tick, 0);
                    assert_eq!(snapshot.world.agents.len(), checkpoint.agent_count);
                }
                _ => panic!("wrong checkpoint review response"),
            }
            // Both native frontends use the same consumer. Exercise the real
            // application worker boundary as well as the individual projections.
            use scriptbots_runtime::lab_workflows::{LabAction, LabPanel, LabWorkflows};
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::clone(&provider));
            model.synchronize(
                host.port.snapshot_hub().latest().session_id,
                LabPanel::Checkpoints,
            );
            model.dispatch(LabAction::Refresh);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(model.checkpoints.as_ref().unwrap().items.len(), 1);
            model.dispatch(LabAction::SelectCheckpoint(
                checkpoint.checkpoint_id.clone(),
            ));
            model.dispatch(model.checkpoint_review_action().unwrap());
            let (reviewed_id, reviewed_frame) =
                finish_native_lab_request(&mut model).expect("saved frame");
            assert_eq!(reviewed_id, checkpoint.checkpoint_id);
            assert_eq!(reviewed_frame.world.tick, 0);
            assert_eq!(host.port.scientific_digest_v1().unwrap(), before);

            let artifact = handle.get_artifact(&checkpoint.checkpoint_id).unwrap();
            let path = root.path().join(artifact.relative_path);
            std::fs::copy(&path, path.with_extension("preserved-original")).unwrap();
            std::fs::write(&path, b"intentional checkpoint tamper").unwrap();
            assert!(
                provider(Request::ReviewCheckpoint {
                    session_id,
                    checkpoint: cut,
                })
                .is_err(),
                "native review must retain artifact-integrity refusal"
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
            assert_eq!(host.port.snapshot_hub().latest().world.tick, 1);
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn native_lab_thermal_and_cooperation_presets_retain_exact_plans_and_delayed_observations()
        {
            use crate::branch_study::{
                BranchStudyPlan, BranchStudyReport, CooperationParams, StudyIntervention,
            };
            use scriptbots_runtime::lab_workflows::{
                LabBranchDraft, LabBranchTreatment, LabWorkflowRequest as Request,
                LabWorkflowResponse as Response,
            };

            struct StopExperiments(crate::control::ControlHandle);
            impl Drop for StopExperiments {
                fn drop(&mut self) {
                    let _ = self.0.data_services().shutdown_experiments();
                }
            }

            let root = tempfile::tempdir().unwrap();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(739),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                topography_enabled: false,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                temperature_discomfort_rate: 0.0,
                temperature_comfort_band: 0.3,
                food_sharing_rate: 0.2,
                food_transfer_rate: 0.05,
                food_sharing_distance: 20.0,
                food_sharing_radius: 12.0,
                reproduction_partner_chance: 0.37,
                aging_health_decay_rate: 0.0,
                reproduction_energy_threshold: f32::MAX,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
            for _ in 0..2 {
                let id = world
                    .try_spawn_agent(scriptbots_core::AgentData::default())
                    .unwrap();
                assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
            }
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let _stop = StopExperiments(handle.clone());
            host.wait_applied(&handle.step().unwrap());
            let saved = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            let (_, saved_bytes) = handle.read_artifact_bytes(&saved.checkpoint_id).unwrap();
            host.wait_applied(&handle.step().unwrap());
            let live = handle.read_snapshot().unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());

            for (preset, expected) in [
                (
                    LabBranchTreatment::TemperatureStress,
                    StudyIntervention::TemperatureShift {
                        discomfort_rate: 0.01,
                        comfort_band: 0.1,
                    },
                ),
                (
                    LabBranchTreatment::Cooperation,
                    StudyIntervention::Cooperation(CooperationParams {
                        food_sharing_rate: 0.9,
                        food_transfer_rate: 0.5,
                        food_sharing_distance: 40.0,
                        reproduction_partner_chance: None,
                    }),
                ),
            ] {
                for delay in [0, 1] {
                    let response = provider(Request::CreateCheckpointBranch {
                        request_id: format!("preset-{}-delay-{delay}", preset.key()),
                        session_id: live.session_id,
                        draft: LabBranchDraft {
                            checkpoint: project_lab_checkpoint(saved.clone()),
                            ticks: 2,
                            treatment: preset,
                            intervention_delay_ticks: delay,
                        },
                    })
                    .unwrap();
                    let Response::CheckpointBranchCreated { branch, .. } = response else {
                        panic!("native preset must return its admitted saved-source study");
                    };
                    assert_eq!(branch.branch_name, preset.key());
                    assert_eq!(branch.source_tick, saved.tick);
                    assert_eq!(branch.target_tick, saved.tick + 2);
                    assert_eq!(branch.intervention_tick, Some(saved.tick + delay));
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                    let completed = loop {
                        let observed = handle.get_checkpoint_branch(&branch.branch_id).unwrap();
                        if !matches!(observed.status.as_str(), "running" | "cancelling") {
                            break observed;
                        }
                        assert!(
                            std::time::Instant::now() < deadline,
                            "study timed out: {observed:?}"
                        );
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    };
                    assert_eq!(
                        completed.status, "completed",
                        "{:?}",
                        completed.error_reason
                    );
                    let artifacts = handle
                        .list_checkpoint_branch_artifacts(&branch.branch_id, Some(100), None)
                        .unwrap();
                    let plan_artifact = artifacts
                        .items
                        .iter()
                        .find(|artifact| artifact.filename == "study_plan.json")
                        .expect("a native study must retain its executable plan");
                    let (_, plan_bytes) = handle
                        .read_artifact_bytes(&plan_artifact.artifact_id)
                        .unwrap();
                    let plan: BranchStudyPlan = serde_json::from_slice(&plan_bytes).unwrap();
                    assert_eq!(plan.base_seed, 739);
                    assert_eq!(plan.checkpoint_tick, saved.tick);
                    assert_eq!(plan.horizon_ticks, 2);
                    assert_eq!(plan.config.temperature_discomfort_rate, 0.0);
                    assert_eq!(plan.config.temperature_comfort_band, 0.3);
                    assert_eq!(plan.config.food_sharing_rate, 0.2);
                    assert_eq!(plan.config.food_transfer_rate, 0.05);
                    assert_eq!(plan.config.food_sharing_distance, 20.0);
                    assert_eq!(plan.config.food_sharing_radius, 12.0);
                    assert_eq!(plan.config.reproduction_partner_chance, 0.37);
                    assert_eq!(plan.branches.len(), 2);
                    let control = plan
                        .branches
                        .iter()
                        .find(|arm| arm.branch_id == "control")
                        .unwrap();
                    let treatment = plan
                        .branches
                        .iter()
                        .find(|arm| arm.branch_id == "treatment")
                        .unwrap();
                    assert_eq!(control.intervention, None);
                    assert_eq!(control.scheduled_tick, None);
                    assert_eq!(treatment.intervention.as_ref(), Some(&expected));
                    assert_eq!(treatment.scheduled_tick, Some(saved.tick + delay));
                    assert_eq!(
                        std::fs::read(plan.source_checkpoint.unwrap()).unwrap(),
                        saved_bytes
                    );

                    let (_, report_bytes) = handle
                        .read_artifact_bytes(completed.artifact_id.as_deref().unwrap())
                        .unwrap();
                    let report: BranchStudyReport = serde_json::from_slice(&report_bytes).unwrap();
                    let control = report
                        .branch_reports
                        .iter()
                        .find(|arm| arm.branch_id == "control")
                        .unwrap();
                    let treatment = report
                        .branch_reports
                        .iter()
                        .find(|arm| arm.branch_id == "treatment")
                        .unwrap();
                    assert!(control.bundle_verified && treatment.bundle_verified);
                    assert_eq!(control.command_applied_tick, None);
                    assert_eq!(treatment.command_applied_tick, Some(saved.tick + delay));
                    assert_eq!(treatment.recovery.baseline_tick, saved.tick + delay);
                    let preceding_rows = |arm: &crate::branch_study::BranchOutcomeReport| {
                        std::fs::read_to_string(
                            std::path::Path::new(arm.bundle_path.as_deref().unwrap())
                                .join("exports/summary.csv"),
                        )
                        .unwrap()
                        .lines()
                        .skip(1)
                        .take(usize::try_from(delay).unwrap() + 1)
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                    };
                    let control_rows = preceding_rows(control);
                    assert_eq!(control_rows.len(), usize::try_from(delay).unwrap() + 1);
                    assert_eq!(control_rows, preceding_rows(treatment));
                    assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
                    assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
                }
            }
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn native_lab_saved_archive_injects_the_inspected_genome_and_retains_exact_retry() {
            use crate::branch_study::{BranchStudyPlan, BranchStudyReport, StudyIntervention};
            use scriptbots_runtime::lab_workflows::{
                LabArchiveAvailability, LabBranchDraft, LabBranchTreatment,
                LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };

            struct StopExperiments(crate::control::ControlHandle);
            impl Drop for StopExperiments {
                fn drop(&mut self) {
                    let _ = self.0.data_services().shutdown_experiments();
                }
            }

            let root = tempfile::tempdir().unwrap();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(739),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                topography_enabled: false,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                temperature_discomfort_rate: 0.0,
                aging_health_decay_rate: 0.0,
                reproduction_energy_threshold: f32::MAX,
                archive_enabled: true,
                archive_interval: 1,
                archive_min_lifetime_ticks: 1,
                ..ScriptBotsConfig::default()
            }).unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
            let id = world.try_spawn_agent(scriptbots_core::AgentData::default()).unwrap();
            assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
            world.step().unwrap();
            world.step().unwrap();
            assert!(world.archive().unwrap().coverage_count() > 0);
            let host = TestHost::spawn(world);
            let handle = host.handle().with_artifacts_dir(root.path().to_path_buf()).unwrap();
            let stop = StopExperiments(handle.clone());
            let saved = handle.create_checkpoint(crate::control::CheckpointCreateRequest::default()).unwrap();
            let (_, source_bytes) = handle.read_artifact_bytes(&saved.checkpoint_id).unwrap();
            let checkpoint = project_lab_checkpoint(saved.clone());
            host.wait_applied(&handle.apply_patch(serde_json::json!({"archive_enabled": false})).unwrap());
            host.wait_applied(&handle.step().unwrap());
            let live = handle.read_snapshot().unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let Response::CheckpointArchive(page) = provider(Request::CheckpointArchive {
                checkpoint: checkpoint.clone(), cursor: None,
            }).unwrap() else { panic!("expected the actual saved archive"); };
            assert_eq!(page.checkpoint, checkpoint);
            assert_eq!(page.availability, LabArchiveAvailability::Available);
            assert!(page.is_valid(&native_lab_branch_capabilities().unwrap()));
            assert_eq!(page.source_checksum, *blake3::hash(&source_bytes).as_bytes());
            assert_eq!(page.archive.as_ref().unwrap().quality_metric, "lifetime_intake");
            let selection = page.select(page.items[0].cell_id, 137).unwrap();
            let draft = LabBranchDraft {
                checkpoint: checkpoint.clone(),
                ticks: 1,
                treatment: LabBranchTreatment::ArchiveElite(selection),
                intervention_delay_ticks: 0,
            };
            let create = |identity: &str, draft: LabBranchDraft| Request::CreateCheckpointBranch {
                request_id: identity.into(), session_id: live.session_id, draft,
            };
            let mut wrong_source = checkpoint.clone();
            wrong_source.tick += 1;
            assert!(provider(Request::CheckpointArchive { checkpoint: wrong_source, cursor: None }).is_err());
            for cursor in ["0", "06", "7", "18446744073709551616"] {
                assert!(provider(Request::CheckpointArchive {
                    checkpoint: checkpoint.clone(), cursor: Some(cursor.into()),
                }).is_err(), "{cursor}");
            }
            for mismatch in 0..4 {
                let mut wrong = selection;
                match mismatch {
                    0 => wrong.agent_uid += 1,
                    1 => wrong.genome_hash[0] ^= 1,
                    2 => wrong.source_checksum[0] ^= 1,
                    _ => wrong.cell_id = u64::MAX,
                }
                assert!(provider(create(&format!("rejected-elite-{mismatch}"), LabBranchDraft {
                    treatment: LabBranchTreatment::ArchiveElite(wrong),
                    ..draft.clone()
                })).is_err(), "mismatch {mismatch}");
            }
            assert!(provider(create("rejected-delayed-elite", LabBranchDraft {
                ticks: 2, intervention_delay_ticks: 1, ..draft.clone()
            })).is_err());
            let mut full = draft.clone();
            full.checkpoint.agent_count = native_lab_branch_capabilities().unwrap().max_population;
            assert!(provider(create("rejected-full-source", full)).is_err());
            assert_eq!(handle.list_checkpoint_branches(None, None).unwrap().total, 0);

            let owner = scriptbots_runtime::HostCheckpointV1::decode(&source_bytes).unwrap();
            let registry = crate::brains::create_brain_registry_for_checkpoint(owner.world_checkpoint()).unwrap();
            let mut oracle = owner.restore_science_projection(registry).unwrap();
            let original_uids = oracle.agents().iter_handles().map(|id| oracle.agent_uid(id).unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            let genome = oracle.archive().unwrap()
                .get(scriptbots_core::CellId(selection.cell_id)).unwrap().genome.clone();
            assert_eq!(*genome.material_hash().as_bytes(), selection.genome_hash);
            let expected_intervention = crate::control::native_archive_intervention(selection);
            let StudyIntervention::Core(intervention) = expected_intervention.clone() else {
                panic!("the exact inspected-cell treatment must be a core injection");
            };
            oracle.enqueue_intervention(intervention).unwrap();
            oracle.step().unwrap();
            let newcomers = oracle.agents().iter_handles()
                .filter(|id| !original_uids.contains(&oracle.agent_uid(*id).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(newcomers.len(), 1);
            assert_eq!(oracle.agent_brain_genome(newcomers[0]), Some(&genome));

            let request = create("native-selected-archive", draft.clone());
            let Response::CheckpointBranchCreated { branch, .. } = provider(request.clone()).unwrap() else {
                panic!("expected the managed archive study admission");
            };
            assert_eq!(branch.intervention_tick, Some(saved.tick));
            let artifact = handle.get_artifact(&saved.checkpoint_id).unwrap();
            let source_path = root.path().join(&artifact.relative_path);
            std::fs::rename(&source_path, source_path.with_extension("preserved-original")).unwrap();
            assert!(handle.read_artifact_bytes(&saved.checkpoint_id).is_err());
            let Response::CheckpointBranchCreated { branch: retry, .. } = provider(request.clone()).unwrap() else {
                panic!("expected the same retained admission after original source eviction");
            };
            assert_eq!(retry.branch_id, branch.branch_id);
            let mut wrong = selection;
            wrong.genome_hash[0] ^= 1;
            let Err(conflict) = provider(create(
                "native-selected-archive",
                LabBranchDraft {
                    treatment: LabBranchTreatment::ArchiveElite(wrong),
                    ..draft.clone()
                },
            )) else {
                panic!("a retry with a different genome must be rejected");
            };
            assert!(conflict.contains("different request"), "{conflict}");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let completed = loop {
                let observed = handle.get_checkpoint_branch(&branch.branch_id).unwrap();
                if !matches!(observed.status.as_str(), "running" | "cancelling") { break observed; }
                assert!(std::time::Instant::now() < deadline, "study timed out: {observed:?}");
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            assert_eq!(completed.status, "completed", "{:?}", completed.error_reason);
            let (_, report_bytes) = handle.read_artifact_bytes(completed.artifact_id.as_deref().unwrap()).unwrap();
            let report: BranchStudyReport = serde_json::from_slice(&report_bytes).unwrap();
            assert_eq!(report.branch_reports.len(), 2);
            let treatment = report.branch_reports.iter().find(|arm| arm.branch_id == "treatment").unwrap();
            let control = report.branch_reports.iter().find(|arm| arm.branch_id == "control").unwrap();
            assert_eq!(treatment.final_digest, oracle.world_digest_v1().unwrap().overall);
            assert_eq!(treatment.terminal_sample.population, control.terminal_sample.population + 1);
            assert_eq!(treatment.command_applied_tick, Some(saved.tick));
            let artifacts = handle.list_checkpoint_branch_artifacts(&branch.branch_id, Some(100), None).unwrap();
            let plan_artifact = artifacts.items.iter().find(|item| item.filename == "study_plan.json").unwrap();
            let (_, plan_bytes) = handle.read_artifact_bytes(&plan_artifact.artifact_id).unwrap();
            let plan: BranchStudyPlan = serde_json::from_slice(&plan_bytes).unwrap();
            assert_eq!(plan.base_seed, 739);
            assert_eq!(plan.checkpoint_tick, saved.tick);
            assert!(plan.config.archive_enabled);
            assert_eq!(plan.branches[1].intervention.as_ref(), Some(&expected_intervention));
            assert_eq!(plan.branches[1].scheduled_tick, Some(saved.tick));
            assert_eq!(std::fs::read(plan.source_checkpoint.unwrap()).unwrap(), source_bytes);
            let retained: serde_json::Value = serde_json::from_slice(&std::fs::read(
                root.path().join("branches").join(&branch.branch_id).join("definition.json"),
            ).unwrap()).unwrap();
            assert_eq!(retained["definition"]["native_archive_admission"]["selection"], serde_json::to_value(selection).unwrap());

            handle.data_services().shutdown_experiments().unwrap();
            // Shutdown joins branch workers. Every clone still holds the
            // directory's writer lease until its data services are dropped.
            drop(provider);
            drop(stop);
            drop(handle);
            let cold = host.handle().with_artifacts_dir(root.path().to_path_buf()).unwrap();
            let Response::CheckpointBranchCreated { branch: reopened, .. } =
                lab_workflow_submit(cold.clone())(request).unwrap() else { panic!("expected recovered exact retry"); };
            assert_eq!(reopened.branch_id, branch.branch_id);
            assert_eq!(reopened.status, "completed");
            assert_eq!(cold.list_checkpoint_branches(None, None).unwrap().total, 1);
            assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
            assert!(Arc::ptr_eq(&cold.read_snapshot().unwrap(), &live));
        }

        #[test]
        fn native_lab_saved_archive_discovery_explains_disabled_and_empty_sources() {
            use scriptbots_runtime::lab_workflows::{
                LabArchiveAvailability, LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };
            for enabled in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                    rng_seed: Some(17), world_width: 120, world_height: 120, food_cell_size: 20,
                    population_minimum: 0, population_spawn_interval: 0, persistence_interval: 0,
                    archive_enabled: enabled, closed: true, ..ScriptBotsConfig::default()
                }).unwrap();
                let host = TestHost::spawn(world);
                let handle = host.handle().with_artifacts_dir(root.path().to_path_buf()).unwrap();
                let saved = handle.create_checkpoint(crate::control::CheckpointCreateRequest::default()).unwrap();
                let before = host.port.scientific_digest_v1().unwrap();
                let Response::CheckpointArchive(page) = lab_workflow_submit(handle)(Request::CheckpointArchive {
                    checkpoint: project_lab_checkpoint(saved), cursor: None,
                }).unwrap() else { panic!("expected saved archive capability evidence"); };
                assert_eq!(page.availability, if enabled { LabArchiveAvailability::Empty } else { LabArchiveAvailability::Disabled });
                assert_eq!(page.archive.is_some(), enabled);
                assert!(page.items.is_empty());
                assert!(page.select(0, 0).is_none());
                assert!(page.is_valid(&native_lab_branch_capabilities().unwrap()));
                assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
            }
        }

        #[test]
        fn native_lab_checkpoint_study_preserves_its_saved_source_and_verified_outcome() {
            native_lab_checkpoint_study_preserves_timing(0);
        }

        #[test]
        fn native_lab_delayed_checkpoint_study_preserves_timing_retries_and_observed_baseline() {
            native_lab_checkpoint_study_preserves_timing(1);
        }

        // Real saved source, isolated treatment, exact retry and verified outcome reader.
        #[allow(clippy::too_many_lines)]
        fn native_lab_checkpoint_study_preserves_timing(delay: u64) {
            use scriptbots_runtime::lab_workflows::{
                LabAction, LabBranchDraft, LabBranchTreatment, LabCheckpointView, LabPanel,
                LabWorkflowRequest as Request, LabWorkflowResponse as Response, LabWorkflows,
            };
            use std::sync::{
                Mutex,
                atomic::{AtomicBool, Ordering},
            };

            struct StopExperiments(crate::control::ControlHandle);
            impl Drop for StopExperiments {
                fn drop(&mut self) {
                    let _ = self.0.data_services().shutdown_experiments();
                }
            }

            let root = tempfile::tempdir().unwrap();
            let seed = u64::MAX - 17;
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(seed),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                topography_enabled: false,
                initial_food: 0.1,
                food_growth_rate: 0.0,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                temperature_discomfort_rate: 0.0,
                aging_health_decay_rate: 0.0,
                reproduction_energy_threshold: f32::MAX,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
            for _ in 0..2 {
                let id = world
                    .try_spawn_agent(scriptbots_core::AgentData::default())
                    .unwrap();
                assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
            }
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let _stop = StopExperiments(handle.clone());
            host.wait_applied(&handle.step().unwrap());
            let saved = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            host.wait_applied(&handle.step().unwrap());
            host.wait_applied(&handle.step().unwrap());
            let live = handle.read_snapshot().unwrap();
            let digest = host.port.scientific_digest_v1().unwrap();
            assert!(live.world.tick > saved.tick);
            let provider = lab_workflow_submit(handle.clone());
            let observed = Arc::new(Mutex::new(Vec::new()));
            let recorded = Arc::clone(&observed);
            let service = Arc::clone(&provider);
            let lose_first = AtomicBool::new(true);
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::new(move |request| {
                let creates = matches!(&request, Request::CreateCheckpointBranch { .. });
                if creates {
                    recorded.lock().unwrap().push(request.clone());
                }
                let response = service(request)?;
                if creates && lose_first.swap(false, Ordering::SeqCst) {
                    Err("study admitted, but its first receipt was lost".into())
                } else {
                    Ok(response)
                }
            }));
            model.synchronize(live.session_id, LabPanel::Checkpoints);
            model.dispatch(LabAction::Refresh);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::SelectCheckpoint(saved.checkpoint_id.clone()));
            model.dispatch(LabAction::NewCheckpointBranch);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::BranchTreatment(LabBranchTreatment::FoodBloom));
            model.dispatch(LabAction::BranchTicks(2));
            model.dispatch(LabAction::BranchDelay(delay));
            let draft = model.branch_draft.as_ref().unwrap().clone();
            assert_eq!(draft.checkpoint.tick, saved.tick);
            assert_eq!(draft.checkpoint.world_digest, saved.world_digest_v1);
            assert_eq!(draft.intervention_delay_ticks, delay);
            assert!(model.can_create_checkpoint_branch());

            assert!(
                provider(Request::CreateCheckpointBranch {
                    request_id: "wrong-owner".into(),
                    session_id: scriptbots_runtime::HostSessionId::new(
                        live.session_id.get().wrapping_add(1)
                    ),
                    draft: draft.clone(),
                })
                .is_err()
            );
            let mut changed_source = draft.clone();
            changed_source.checkpoint.tick += 1;
            for (index, invalid) in [
                changed_source,
                LabBranchDraft {
                    ticks: 0,
                    ..draft.clone()
                },
                LabBranchDraft {
                    ticks: crate::control::MAX_CHECKPOINT_BRANCH_TICKS + 1,
                    ..draft.clone()
                },
                LabBranchDraft {
                    intervention_delay_ticks: draft.ticks,
                    ..draft.clone()
                },
                LabBranchDraft {
                    treatment: LabBranchTreatment::Unchanged,
                    intervention_delay_ticks: 1,
                    ..draft.clone()
                },
            ]
            .into_iter()
            .enumerate()
            {
                assert!(
                    provider(Request::CreateCheckpointBranch {
                        request_id: format!("invalid-source-{index}"),
                        session_id: live.session_id,
                        draft: invalid,
                    })
                    .is_err()
                );
            }
            assert_eq!(
                handle.list_checkpoint_branches(None, None).unwrap().total,
                0
            );

            model.dispatch(LabAction::CreateCheckpointBranch);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(model.will_retry_branch_creation());
            let creation = model.latest_branch_creation.as_ref().unwrap().clone();
            let admitted = handle.list_checkpoint_branches(None, None).unwrap();
            assert_eq!(admitted.total, 1);
            let branch_id = admitted.items[0].branch_id.clone();
            model.dispatch(LabAction::BranchTicks(10));
            model.dispatch(LabAction::BranchDelay(1 - delay));
            assert_eq!(model.branch_draft.as_ref(), Some(&draft));

            // Retained study identity outlives the original cut's availability.
            // Preserve its bytes under another name to exercise that real boundary.
            let cut_artifact = handle.get_artifact(&saved.checkpoint_id).unwrap();
            let cut_path = root.path().join(&cut_artifact.relative_path);
            std::fs::rename(&cut_path, cut_path.with_extension("preserved-original")).unwrap();
            assert!(handle.read_artifact_bytes(&saved.checkpoint_id).is_err());
            model.dispatch(LabAction::CreateCheckpointBranch);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(model.checkpoint_view, LabCheckpointView::BranchDetail);
            assert_eq!(model.selected_branch.as_deref(), Some(branch_id.as_str()));
            assert_eq!(
                handle.list_checkpoint_branches(None, None).unwrap().total,
                1
            );
            {
                let requests = observed.lock().unwrap();
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0], requests[1]);
            }
            let conflict = provider(Request::CreateCheckpointBranch {
                request_id: creation.request_id,
                session_id: live.session_id,
                draft: LabBranchDraft {
                    ticks: 3,
                    ..draft.clone()
                },
            })
            .err()
            .expect("retry must retain the complete scientific request");
            assert!(conflict.contains("different request"), "{conflict}");

            let changed_timing = provider(Request::CreateCheckpointBranch {
                request_id: model
                    .latest_branch_creation
                    .as_ref()
                    .unwrap()
                    .request_id
                    .clone(),
                session_id: live.session_id,
                draft: LabBranchDraft {
                    intervention_delay_ticks: 1 - delay,
                    ..draft.clone()
                },
            })
            .err()
            .expect("retry must retain the treatment boundary");
            assert!(
                changed_timing.contains("different request"),
                "{changed_timing}"
            );

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let completed = loop {
                let status = handle.get_checkpoint_branch(&branch_id).unwrap();
                if !matches!(status.status.as_str(), "running" | "cancelling") {
                    break status;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "study timed out: {status:?}"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            assert_eq!(
                completed.status, "completed",
                "{:?}",
                completed.error_reason
            );
            model.dispatch(LabAction::Refresh);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::ReadCheckpointBranchReport);
            assert!(finish_native_lab_request(&mut model).is_none());
            let report = model.branch_report.as_ref().unwrap().clone();
            assert_eq!(report.base_seed, seed);
            assert_eq!(report.source_tick, saved.tick);
            assert_eq!(report.target_tick, saved.tick + 2);
            assert_eq!(report.source_world_digest, saved.world_digest_v1);
            let treatment = report.treatment.as_ref().unwrap();
            let intervention_tick = Some(saved.tick + delay);
            assert_eq!(treatment.command_applied_tick, intervention_tick);
            assert_eq!(treatment.baseline_tick, saved.tick + delay);
            assert_eq!(report.control.baseline_tick, saved.tick);
            assert_eq!(
                handle
                    .checkpoint_branch_intervention_tick(&branch_id)
                    .unwrap(),
                intervention_tick
            );
            assert!(treatment.total_food > report.control.total_food);
            assert!(treatment.first_divergence.is_some());
            assert_eq!(report.control.population, treatment.population);

            let (metadata, bytes) = handle.read_artifact_bytes(&report.artifact_id).unwrap();
            let raw: crate::branch_study::BranchStudyReport =
                serde_json::from_slice(&bytes).unwrap();
            assert_eq!(report.report_byte_size, bytes.len() as u64);
            assert_eq!(report.report_checksum_blake3, metadata.checksum_blake3);
            assert_eq!(
                report.control.total_food,
                raw.branch_reports[0].terminal_sample.food_total
            );
            assert_eq!(treatment.final_digest, raw.branch_reports[1].final_digest);
            for (projected, retained) in [
                (&report.control, &raw.branch_reports[0]),
                (treatment, &raw.branch_reports[1]),
            ] {
                assert_eq!(
                    projected.recovery.trough_tick,
                    retained.recovery.trough_tick
                );
                assert_eq!(
                    projected.recovery.recovered_at_end,
                    retained.recovery.recovered
                );
                assert_eq!(
                    projected.recovery.ticks_from_trough,
                    retained.recovery.recovery_ticks
                );
                assert_eq!(
                    projected.recovery.threshold_population,
                    scriptbots_runtime::lab_workflows::LabBranchRecovery::population_target(
                        retained.recovery.pre_intervention_population,
                    ),
                );
            }
            assert!(report.control.population_difference.is_none());
            let difference = treatment.population_difference.as_ref().unwrap();
            let retained = &raw.branch_reports[1].hysteresis;
            assert_eq!(
                difference.integrated_deficit,
                retained.integrated_trajectory_deficit
            );
            assert_eq!(
                difference.normalized_difference,
                retained.normalized_trajectory_difference
            );
            assert_eq!(difference.terminal_gap, retained.terminal_trajectory_gap);
            assert_eq!(
                difference.residual_deficit_fraction,
                retained.hysteresis_index
            );
            assert_eq!(
                difference.exceeds_five_percent,
                retained.path_dependence_detected
            );
            let project = |report| {
                project_lab_branch_report(&completed, intervention_tick, metadata.clone(), report)
            };
            let mut wrong_source = raw.clone();
            wrong_source.checkpoint_tick += 1;
            assert!(project(wrong_source).is_err());
            let mut duplicate = raw.clone();
            duplicate.branch_reports[1] = duplicate.branch_reports[0].clone();
            assert!(project(duplicate).is_err());
            let mut invalid_metric = raw.clone();
            invalid_metric.branch_reports[1].terminal_sample.food_total = f64::NAN;
            assert!(project(invalid_metric).is_err());
            let mut untraced_difference = raw.clone();
            assert_ne!(
                untraced_difference.branch_reports[0].final_digest,
                untraced_difference.branch_reports[1].final_digest
            );
            untraced_difference.branch_reports[1].first_divergence = None;
            assert!(project(untraced_difference).is_err());
            let mut wrong_timing = raw.clone();
            wrong_timing.branch_reports[1].command_applied_tick = Some(saved.tick + 1 - delay);
            assert!(project(wrong_timing).is_err());
            let mut premature_divergence = raw.clone();
            premature_divergence.branch_reports[1]
                .first_divergence
                .as_mut()
                .unwrap()
                .tick = saved.tick + delay;
            assert!(project(premature_divergence).is_err());
            let mut wrong_baseline = raw.clone();
            wrong_baseline.branch_reports[1].recovery.baseline_tick = saved.tick + 1 - delay;
            assert!(project(wrong_baseline).is_err());
            for mismatch in 0..8 {
                let mut changed = raw.clone();
                let outcome = &mut changed.branch_reports[1];
                match mismatch {
                    0 => outcome.recovery.recovered = !outcome.recovery.recovered,
                    1 => outcome.recovery.trough_tick = completed.target_tick + 1,
                    2 => outcome.recovery.recovery_ticks = Some(u64::MAX),
                    3 => outcome.recovery.trough_population += 1,
                    4 => outcome.hysteresis.terminal_trajectory_gap = 0.5,
                    5 => outcome.hysteresis.integrated_trajectory_deficit += 1.0,
                    6 => outcome.hysteresis.normalized_trajectory_difference = f64::NAN,
                    7 => {
                        outcome.hysteresis.path_dependence_detected =
                            !outcome.hysteresis.path_dependence_detected
                    }
                    _ => unreachable!(),
                }
                assert!(
                    project(changed).is_err(),
                    "population observation mismatch {mismatch}"
                );
            }
            let mut wrong_boundary = raw;
            wrong_boundary.branch_reports[1].terminal_sample.tick += 1;
            assert!(project(wrong_boundary).is_err());

            model.dispatch(LabAction::CheckpointBranchesPage(None));
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(model.checkpoint_branches.as_ref().unwrap().total, 1);
            model.dispatch(LabAction::SelectCheckpointBranch(branch_id.clone()));
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(
                observed.lock().unwrap().len(),
                2,
                "reopening must not create work"
            );
            match provider(Request::CancelCheckpointBranch { branch_id }).unwrap() {
                Response::CheckpointBranch(status) => assert_eq!(status.status, "completed"),
                _ => panic!("wrong cancellation response"),
            }

            model.dispatch(LabAction::ReadCheckpointBranchReport);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(model.branch_report.is_some());

            let report_path = root.path().join(&metadata.relative_path);
            std::fs::copy(
                &report_path,
                report_path.with_extension("preserved-original"),
            )
            .unwrap();
            std::fs::write(&report_path, b"intentional report corruption").unwrap();
            model.dispatch(LabAction::ReadCheckpointBranchReport);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(
                model.branch_report.is_none(),
                "failed integrity must clear prior displayed evidence"
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
            handle.data_services().shutdown_experiments().unwrap();
        }

        #[test]
        fn native_lab_ecological_plans_use_actual_defaults_and_one_scheduled_parameter() {
            use scriptbots_runtime::lab_workflows::{
                LabExperimentDraft, LabExperimentParameter, LabExperimentTreatment,
            };

            let capabilities = native_lab_experiment_capabilities();
            capabilities.validate().unwrap();
            assert_eq!(
                capabilities.treatment_parameters.len(),
                LabExperimentParameter::ALL.len()
            );
            let defaults = serde_json::to_value(ScriptBotsConfig::default()).unwrap();
            for parameter in &capabilities.treatment_parameters {
                let path = parameter.parameter.key();
                assert_eq!(
                    parameter.baseline_value.to_bits(),
                    defaults[path].as_f64().unwrap().to_bits()
                );
                let range = scriptbots_core::knob_range(path).unwrap();
                assert!(!range.fresh_world_only);
                assert_eq!(parameter.min_value.to_bits(), range.min.to_bits());
                assert_eq!(parameter.max_value.to_bits(), range.max.to_bits());
                for scale_percent in [0, 50, 100, 200, 400] {
                    let treatment = LabExperimentTreatment {
                        parameter: parameter.parameter,
                        baseline_value: parameter.baseline_value,
                        scale_percent,
                        at_tick: 1,
                    };
                    let draft = LabExperimentDraft {
                        baseline_family: "mlp.baseline".into(),
                        challenger_family: "mlp.baseline".into(),
                        treatment: Some(treatment),
                        first_seed: 17,
                        seed_count: 2,
                        ticks_per_run: 2,
                    };
                    let plan = native_lab_experiment_plan("native-treatment-plan", &draft).unwrap();
                    assert_eq!(plan.plan_batch().unwrap().len(), 4);
                    assert_eq!(plan.cohort.seeds, [17, 18]);
                    assert_eq!(plan.variants[0].brain_family, plan.variants[1].brain_family);
                    assert!(
                        plan.variants
                            .iter()
                            .all(|arm| arm.config_overrides.is_empty())
                    );
                    assert!(plan.variants[0].interventions.is_empty());
                    let [patch] = plan.variants[1].interventions.as_slice() else {
                        panic!("one treatment must produce exactly one scheduled patch");
                    };
                    assert_eq!(patch.tick, 1);
                    assert_eq!(patch.set.as_object().unwrap().len(), 1);
                    assert_eq!(
                        patch.set[path],
                        serde_json::json!(treatment.value().unwrap())
                    );
                    let original_digest = plan.plan_digest().unwrap();
                    let mut different_boundary = draft.clone();
                    different_boundary.treatment.as_mut().unwrap().at_tick = 0;
                    assert_ne!(
                        original_digest,
                        native_lab_experiment_plan("native-treatment-plan", &different_boundary)
                            .unwrap()
                            .plan_digest()
                            .unwrap(),
                        "the complete plan must bind the application boundary",
                    );
                    if scale_percent == 100 {
                        assert_eq!(
                            treatment.value().unwrap().to_bits(),
                            parameter.baseline_value.to_bits()
                        );
                    }
                }
            }
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn native_lab_treatment_experiments_retry_and_compare_real_paired_endpoints() {
            use scriptbots_runtime::lab_workflows::{
                LabAction, LabExperimentDesign, LabExperimentParameter, LabMetric, LabPanel,
                LabWorkflowRequest as Request, LabWorkflowResponse as Response, LabWorkflows,
            };
            use std::sync::{
                Mutex,
                atomic::{AtomicBool, Ordering},
            };

            struct StopExperiments(crate::control::ControlHandle);
            impl Drop for StopExperiments {
                fn drop(&mut self) {
                    let _ = self.0.data_services().shutdown_experiments();
                }
            }

            let root = tempfile::tempdir().unwrap();
            let host = TestHost::spawn(
                scriptbots_core::WorldState::new(ScriptBotsConfig {
                    rng_seed: Some(42),
                    world_width: 120,
                    world_height: 120,
                    food_cell_size: 20,
                    food_growth_rate: 0.17,
                    population_minimum: 0,
                    persistence_interval: 0,
                    closed: true,
                    ..ScriptBotsConfig::default()
                })
                .unwrap(),
            );
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let _stop = StopExperiments(handle.clone());
            let live = handle.read_snapshot().unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let seen = Arc::new(Mutex::new(Vec::new()));
            let recorded = Arc::clone(&seen);
            let service = Arc::clone(&provider);
            let lose_first = AtomicBool::new(true);
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::new(move |request| {
                let creates = matches!(&request, Request::CreateExperiment { .. });
                if creates {
                    recorded.lock().unwrap().push(request.clone());
                }
                let result = service(request)?;
                if creates && lose_first.swap(false, Ordering::SeqCst) {
                    Err("treatment admitted, but its first receipt was lost".into())
                } else {
                    Ok(result)
                }
            }));
            model.synchronize(live.session_id, LabPanel::Experiments);
            model.dispatch(LabAction::NewExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::DraftBaseline("mlp.baseline".into()));
            model.dispatch(LabAction::ExperimentDesign(
                LabExperimentDesign::EcologicalTreatment,
            ));
            model.dispatch(LabAction::TreatmentParameter(
                LabExperimentParameter::FoodGrowth,
            ));
            model.dispatch(LabAction::TreatmentPercent(0));
            model.dispatch(LabAction::FirstSeed(17));
            model.dispatch(LabAction::SeedCount(2));
            model.dispatch(LabAction::TicksPerRun(2));
            model.dispatch(LabAction::TreatmentTick(1));
            let draft = model.experiment_draft.clone();
            let treatment = draft.treatment.unwrap();
            assert_eq!(draft.baseline_family, draft.challenger_family);
            assert_eq!(
                treatment.baseline_value.to_bits(),
                f64::from(ScriptBotsConfig::default().food_growth_rate).to_bits()
            );
            assert_ne!(
                treatment.baseline_value.to_bits(),
                f64::from(live.config.food_growth_rate).to_bits()
            );
            assert!(model.can_create_experiment());

            let mut late = draft.clone();
            late.treatment.as_mut().unwrap().at_tick = late.ticks_per_run;
            let mut foreign_baseline = draft.clone();
            foreign_baseline.treatment.as_mut().unwrap().baseline_value = 0.123;
            let mut confounded = draft.clone();
            confounded.challenger_family = "dwraon.baseline".into();
            for (index, invalid) in [late, foreign_baseline, confounded].into_iter().enumerate() {
                assert!(
                    provider(Request::CreateExperiment {
                        request_id: format!("invalid-treatment-{index}"),
                        session_id: live.session_id,
                        draft: invalid,
                    })
                    .is_err()
                );
            }
            assert_eq!(handle.list_experiments(None, None).unwrap().total, 0);

            model.dispatch(LabAction::CreateExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(model.will_retry_experiment_creation());
            let creation = model.latest_experiment_creation.as_ref().unwrap().clone();
            for action in [
                LabAction::TreatmentPercent(100),
                LabAction::TreatmentTick(0),
                LabAction::TreatmentParameter(LabExperimentParameter::Metabolism),
                LabAction::DraftBaseline("dwraon.baseline".into()),
                LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
            ] {
                model.dispatch(action);
                assert_eq!(model.experiment_draft, draft);
            }
            model.dispatch(LabAction::CreateExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(
                model.selected_experiment.as_deref(),
                Some(creation.request_id.as_str())
            );
            assert_eq!(handle.list_experiments(None, None).unwrap().total, 1);
            {
                let requests = seen.lock().unwrap();
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0], requests[1]);
            }

            let wait_for_batch = |experiment_id: &str| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(45);
                loop {
                    let batch = handle.get_experiment(experiment_id).unwrap();
                    assert_eq!(batch.failed_runs, 0, "{batch:?}");
                    assert!(batch.error_reason.is_none(), "{batch:?}");
                    if batch.status == "completed" {
                        assert_eq!(batch.completed_runs, batch.total_runs);
                        break batch;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "treatment experiment timed out: {batch:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            };
            let completed = wait_for_batch(&creation.request_id);
            validate_created_lab_experiment(&completed, &creation.request_id, &draft).unwrap();
            let mut unchanged = draft.clone();
            unchanged.treatment.as_mut().unwrap().scale_percent = 100;
            let mut wrong_schedule = draft.clone();
            wrong_schedule.treatment.as_mut().unwrap().at_tick = 0;
            for substituted in [&unchanged, &wrong_schedule] {
                let mut foreign = completed.clone();
                foreign.plan_digest = native_lab_experiment_plan(&creation.request_id, substituted)
                    .unwrap()
                    .plan_digest()
                    .unwrap();
                assert!(
                    validate_created_lab_experiment(&foreign, &creation.request_id, &draft)
                        .is_err(),
                    "identical family/seed/horizon rows cannot substitute another treatment plan"
                );
            }
            let conflict = provider(Request::CreateExperiment {
                request_id: creation.request_id.clone(),
                session_id: live.session_id,
                draft: unchanged.clone(),
            })
            .err()
            .expect("changed treatment must conflict with retained admission");
            assert!(conflict.contains("different payload"), "{conflict}");

            model.dispatch(LabAction::Refresh);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::Metric(LabMetric::TotalFood));
            model.dispatch(LabAction::Compare);
            assert!(finish_native_lab_request(&mut model).is_none());
            let comparison = model.comparison.as_ref().unwrap();
            assert_eq!(comparison.matched_seeds, [17, 18]);
            assert_eq!(comparison.endpoint_tick, 2);
            assert!(
                comparison.mean_difference < 0.0,
                "food-growth suppression must reduce the actual endpoint: {comparison:?}"
            );
            assert!(!comparison.descriptive_only);
            assert!(comparison.ci_95.is_some());

            let mut endpoints = std::collections::BTreeMap::new();
            for run in &completed.runs {
                let directory = root
                    .path()
                    .join("experiments")
                    .join(&creation.request_id)
                    .join(&run.run_id);
                let verified = crate::experiment_runner::verify_portable_run_bundle(&directory)
                    .unwrap()
                    .final_state
                    .unwrap();
                let bundle: scriptbots_storage::RunBundleV1 = serde_json::from_slice(
                    &std::fs::read(directory.join("bundle_manifest.json")).unwrap(),
                )
                .unwrap();
                let manifest: crate::RunManifestV3 =
                    serde_json::from_str(&bundle.manifest.manifest_json).unwrap();
                assert_eq!(manifest.root_seed, run.seed);
                assert_eq!(verified.tick, 2);
                assert_eq!(
                    verified.scientific_digest,
                    run.final_digest.as_ref().unwrap().as_str()
                );
                if run.variant_id == "baseline" {
                    assert!(manifest.scenario.interventions.is_empty());
                } else {
                    assert_eq!(
                        manifest.scenario.interventions,
                        [crate::ScenarioInterventionV1 {
                            tick: 1,
                            set: serde_json::json!({"food_growth_rate": treatment.value().unwrap()}),
                        }]
                    );
                }
                endpoints.insert(
                    (run.variant_id.as_str(), run.seed),
                    verified.summary.total_food,
                );
            }
            for seed in [17, 18] {
                assert!(endpoints[&("challenger", seed)] < endpoints[&("baseline", seed)]);
            }

            let null_id = "native-treatment-unchanged-value";
            assert!(matches!(
                provider(Request::CreateExperiment {
                    request_id: null_id.into(),
                    session_id: live.session_id,
                    draft: unchanged,
                })
                .unwrap(),
                Response::ExperimentCreated { .. }
            ));
            let null_batch = wait_for_batch(null_id);
            let null = handle
                .compare_experiment_variants(null_id, "baseline", "challenger", "total_food")
                .unwrap();
            assert_eq!(null.matched_seeds, [17, 18]);
            assert_eq!(null.mean_difference.classify(), std::num::FpCategory::Zero);
            assert_eq!(null.ci_95, Some((0.0, 0.0)));
            for seed in [17, 18] {
                let baseline = null_batch
                    .runs
                    .iter()
                    .find(|run| run.variant_id == "baseline" && run.seed == seed)
                    .unwrap();
                let challenger = null_batch
                    .runs
                    .iter()
                    .find(|run| run.variant_id == "challenger" && run.seed == seed)
                    .unwrap();
                assert_eq!(
                    baseline.final_digest, challenger.final_digest,
                    "an unchanged-value control must preserve physical science"
                );
            }
            assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
            handle.data_services().shutdown_experiments().unwrap();
        }

        #[test]
        // Real admission, unknown outcome, exact retry and authoritative matrix binding.
        #[allow(clippy::too_many_lines)]
        fn native_lab_experiment_creation_retries_the_exact_admitted_seed_matrix() {
            use scriptbots_runtime::lab_workflows::{
                LabAction, LabExperimentDraft, LabPanel, LabWorkflowRequest as Request,
                LabWorkflowResponse as Response, LabWorkflows,
            };
            use std::sync::{
                Mutex,
                atomic::{AtomicBool, Ordering},
            };

            struct StopExperiments(crate::control::ControlHandle);
            impl Drop for StopExperiments {
                fn drop(&mut self) {
                    let _ = self.0.data_services().shutdown_experiments();
                }
            }

            let root = tempfile::tempdir().unwrap();
            let host = TestHost::spawn(
                scriptbots_core::WorldState::new(ScriptBotsConfig {
                    rng_seed: Some(42),
                    world_width: 120,
                    world_height: 120,
                    food_cell_size: 20,
                    population_minimum: 0,
                    persistence_interval: 0,
                    closed: true,
                    ..ScriptBotsConfig::default()
                })
                .unwrap(),
            );
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let _stop = StopExperiments(handle.clone());
            let live = handle.read_snapshot().unwrap();
            let live_digest = host.port.scientific_digest_v1().unwrap();
            let session_id = live.session_id;
            let provider = lab_workflow_submit(handle.clone());
            let capabilities = match provider(Request::ExperimentCapabilities).unwrap() {
                Response::ExperimentCapabilities(capabilities) => capabilities,
                _ => panic!("wrong experiment capabilities response"),
            };
            capabilities.validate().unwrap();
            let draft = LabExperimentDraft {
                baseline_family: "mlp.baseline".into(),
                challenger_family: "dwraon.baseline".into(),
                treatment: None,
                first_seed: u64::MAX - 1,
                seed_count: 2,
                ticks_per_run: 1,
            };
            draft.validate(&capabilities).unwrap();
            assert!(
                provider(Request::CreateExperiment {
                    request_id: "wrong-source".into(),
                    session_id: scriptbots_runtime::HostSessionId::new(
                        session_id.get().wrapping_add(1),
                    ),
                    draft: draft.clone(),
                })
                .is_err()
            );
            for request_id in [
                String::new(),
                ".".into(),
                "bad..identity".into(),
                "has space".into(),
                "x".repeat(93),
            ] {
                assert!(
                    provider(Request::CreateExperiment {
                        request_id,
                        session_id,
                        draft: draft.clone(),
                    })
                    .is_err()
                );
            }
            for (index, invalid) in [
                LabExperimentDraft {
                    challenger_family: draft.baseline_family.clone(),
                    ..draft.clone()
                },
                LabExperimentDraft {
                    first_seed: u64::MAX,
                    ..draft.clone()
                },
                LabExperimentDraft {
                    baseline_family: "unsupported-family".into(),
                    ..draft.clone()
                },
                LabExperimentDraft {
                    seed_count: capabilities.max_seed_count + 1,
                    first_seed: 7,
                    ..draft.clone()
                },
                LabExperimentDraft {
                    ticks_per_run: capabilities.max_total_ticks,
                    ..draft.clone()
                },
            ]
            .into_iter()
            .enumerate()
            {
                assert!(
                    provider(Request::CreateExperiment {
                        request_id: format!("invalid-draft-{index}"),
                        session_id,
                        draft: invalid,
                    })
                    .is_err()
                );
            }
            assert_eq!(handle.list_experiments(None, None).unwrap().total, 0);

            let seen = Arc::new(Mutex::new(Vec::new()));
            let recorded = Arc::clone(&seen);
            let service = Arc::clone(&provider);
            let lose_first_receipt = AtomicBool::new(true);
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::new(move |request| {
                let creates = matches!(&request, Request::CreateExperiment { .. });
                if creates {
                    recorded.lock().unwrap().push(request.clone());
                }
                let response = service(request)?;
                if creates && lose_first_receipt.swap(false, Ordering::SeqCst) {
                    Err("experiment admitted, but its response was lost".into())
                } else {
                    Ok(response)
                }
            }));
            model.synchronize(session_id, LabPanel::Experiments);
            model.dispatch(LabAction::NewExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            model.dispatch(LabAction::DraftBaseline(draft.baseline_family.clone()));
            model.dispatch(LabAction::DraftChallenger(draft.challenger_family.clone()));
            model.dispatch(LabAction::FirstSeed(draft.first_seed));
            model.dispatch(LabAction::SeedCount(draft.seed_count));
            model.dispatch(LabAction::TicksPerRun(draft.ticks_per_run));
            assert_eq!(model.experiment_draft, draft);
            assert!(model.can_create_experiment());
            model.dispatch(LabAction::CreateExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(model.will_retry_experiment_creation());
            let creation = model.latest_experiment_creation.as_ref().unwrap().clone();
            assert_eq!(creation.draft, draft);
            assert_eq!(handle.list_experiments(None, None).unwrap().total, 1);

            // An uncertain admission freezes all draft fields until the same
            // request is confirmed or the user explicitly abandons that receipt.
            model.dispatch(LabAction::TicksPerRun(2));
            assert_eq!(model.experiment_draft, draft);
            model.dispatch(LabAction::CreateExperiment);
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(!model.composing_experiment);
            assert_eq!(
                model.selected_experiment.as_deref(),
                Some(creation.request_id.as_str()),
            );
            assert_eq!(model.batch.as_ref().unwrap().summary.total_runs, 4);
            assert_eq!(model.batch.as_ref().unwrap().variants.len(), 2);
            assert_eq!(handle.list_experiments(None, None).unwrap().total, 1);
            {
                let requests = seen.lock().unwrap();
                assert_eq!(requests.len(), 2);
                assert_eq!(requests[0], requests[1]);
            }
            let conflict = provider(Request::CreateExperiment {
                request_id: creation.request_id.clone(),
                session_id,
                draft: LabExperimentDraft {
                    ticks_per_run: 2,
                    ..draft.clone()
                },
            })
            .err()
            .expect("the same admission key must not accept a changed payload");
            assert!(conflict.contains("different payload"), "{conflict}");

            // Join every real experiment worker before dropping its artifact
            // directory. The guard also performs this cleanup after an assertion.
            handle.data_services().shutdown_experiments().unwrap();
            let batch = handle.get_experiment(&creation.request_id).unwrap();
            validate_created_lab_experiment(&batch, &creation.request_id, &draft).unwrap();
            for arm in ["baseline", "challenger"] {
                let seeds: std::collections::BTreeSet<_> = batch
                    .runs
                    .iter()
                    .filter(|run| run.variant_id == arm)
                    .map(|run| run.seed)
                    .collect();
                assert_eq!(
                    seeds,
                    [u64::MAX - 1, u64::MAX]
                        .into_iter()
                        .collect::<std::collections::BTreeSet<_>>(),
                );
            }
            let mut duplicate = batch.clone();
            duplicate.runs[1] = duplicate.runs[0].clone();
            assert!(
                validate_created_lab_experiment(&duplicate, &creation.request_id, &draft).is_err()
            );
            let mut wrong_family = batch.clone();
            wrong_family.runs[0].brain_family = "unrequested-family".into();
            assert!(
                validate_created_lab_experiment(&wrong_family, &creation.request_id, &draft)
                    .is_err()
            );
            let mut wrong_horizon = batch.clone();
            wrong_horizon.runs[0].target_ticks = 2;
            assert!(
                validate_created_lab_experiment(&wrong_horizon, &creation.request_id, &draft)
                    .is_err()
            );
            let mut missing = batch.clone();
            assert!(missing.runs.pop().is_some());
            assert!(
                validate_created_lab_experiment(&missing, &creation.request_id, &draft).is_err()
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
        }

        #[test]
        fn native_lab_metric_comparison_preserves_extinct_endpoint_refusals() {
            use scriptbots_runtime::lab_workflows::{
                LabMetric, LabWorkflowRequest as Request, LabWorkflowResponse as Response,
            };
            let root = tempfile::tempdir().unwrap();
            let host = TestHost::spawn(
                scriptbots_core::WorldState::new(ScriptBotsConfig {
                    rng_seed: Some(42),
                    population_minimum: 0,
                    persistence_interval: 0,
                    closed: true,
                    ..ScriptBotsConfig::default()
                })
                .unwrap(),
            );
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let runner = crate::control::tests::comparison_catalog_runner(
                root.path(),
                "native-extinct",
                vec![7],
                1.0,
            );
            let completed = runner
                .execute_batch(&runner.output_dir.join("status.json"))
                .unwrap();
            assert_eq!(completed.completed_runs, completed.total_runs);
            let before = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle);
            let compare = |metric| {
                provider(Request::Compare {
                    experiment_id: "native-extinct".into(),
                    baseline_variant: "baseline".into(),
                    challenger_variant: "challenger".into(),
                    metric,
                })
            };
            for metric in [
                LabMetric::AverageEnergy,
                LabMetric::AverageHealth,
                LabMetric::MeanAge,
                LabMetric::MaxAge,
                LabMetric::MaxGeneration,
            ] {
                let error = match compare(metric) {
                    Ok(_) => panic!("extinct {} must be unavailable", metric.key()),
                    Err(error) => error,
                };
                assert!(error.contains("unavailable"), "{error}");
            }
            match compare(LabMetric::TotalEnergy).unwrap() {
                Response::Comparison(comparison) => {
                    assert_eq!(comparison.metric, LabMetric::TotalEnergy);
                    assert_eq!(comparison.mean_difference, 0.0);
                    assert!(comparison.descriptive_only);
                    assert_eq!(comparison.ci_95, None);
                    assert_eq!(comparison.p_value, None);
                }
                _ => panic!("wrong comparison response"),
            }
            assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        }

        #[test]
        // Real detector evidence, recorded interventions, saved source and async consumer.
        #[allow(clippy::too_many_lines)]
        fn native_lab_event_review_reconstructs_a_real_narrative_event_without_changing_live() {
            use scriptbots_core::{
                CohortSource, Intervention, InterventionCommand, InterventionSurface, Placement,
                Region, narrative::EventKind,
            };
            use scriptbots_runtime::lab_workflows::{
                LabAction, LabEventIdentity, LabPanel, LabWorkflowRequest, LabWorkflows,
            };

            let directory = tempfile::tempdir().unwrap();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                persistence_interval: 0,
                closed: true,
                topography_enabled: false,
                population_minimum: 0,
                population_spawn_interval: 0,
                initial_food: 0.0,
                food_growth_rate: 0.0,
                metabolism_drain: 0.0,
                movement_drain: 0.0,
                temperature_discomfort_rate: 0.0,
                aging_health_decay_rate: 0.0,
                spike_damage: 0.0,
                spike_energy_cost: 0.0,
                reproduction_energy_threshold: f32::MAX,
                narrative_interval: 1,
                narrative_capacity: 32,
                history_capacity: 128,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp)
                .unwrap()
                .population;
            crate::seed_founders(&mut world, &brains, crate::FounderRecipe::Spread).unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(directory.path().to_path_buf())
                .unwrap();
            let checkpoint = handle
                .create_checkpoint(crate::control::CheckpointCreateRequest::default())
                .unwrap();
            for _ in 0..16 {
                host.wait_applied(&handle.step().unwrap());
            }
            assert!(!handle.read_snapshot().unwrap().world.agents.is_empty());
            host.wait_applied(
                &handle
                    .intervene(
                        InterventionCommand::new(
                            Intervention::Meteor {
                                region: Region::All,
                                lethality: 10.0,
                                scorch: 0.0,
                            },
                            InterventionSurface::Script,
                            "native-narrative-review",
                        ),
                        None,
                    )
                    .unwrap(),
            );
            host.wait_applied(&handle.step().unwrap());
            let target = handle.read_snapshot().unwrap();
            assert_eq!(target.world.tick, 17);
            assert!(target.world.agents.is_empty());
            let (index, record) = target
                .narrative_events
                .iter()
                .enumerate()
                .find(|(_, record)| record.kind == EventKind::Extinction)
                .expect("production detector must narrate the actual extinction");
            assert_eq!(record.tick.0, target.world.tick);
            let record = record.clone();
            let event = LabEventIdentity {
                session_id: target.session_id,
                ordinal: target.narrative_dropped_events + u64::try_from(index).unwrap() + 1,
                tick: record.tick.0,
            };

            // Make the live canvas observably different from the extinct target.
            host.wait_applied(
                &handle
                    .intervene(
                        InterventionCommand::new(
                            Intervention::InjectCohort {
                                count: 3,
                                genome: CohortSource::RegisteredBrain { key: brains[0] },
                                placement: Placement::Seeded {
                                    region: Region::All,
                                    seed: 91,
                                },
                                herbivore_tendency: 0.75,
                            },
                            InterventionSurface::Script,
                            "native-narrative-review",
                        ),
                        None,
                    )
                    .unwrap(),
            );
            for _ in 0..4 {
                host.wait_applied(&handle.step().unwrap());
            }
            let live = handle.read_snapshot().unwrap();
            assert_eq!(live.world.agents.len(), 3);
            let digest = host.port.scientific_digest_v1().unwrap();
            let provider = lab_workflow_submit(handle.clone());
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::clone(&provider));
            model.synchronize(event.session_id, LabPanel::Narrative);
            model.select_event(Some((event, &record)));
            model.dispatch(LabAction::ReviewEvent(event));
            assert!(finish_native_lab_request(&mut model).is_none());
            let review = model
                .take_event_review()
                .unwrap_or_else(|| panic!("actual event review failed: {:?}", model.notice));
            assert_eq!(review.event, event);
            assert_eq!(review.record, record);
            assert_eq!(review.checkpoint_id, checkpoint.checkpoint_id);
            assert_eq!(review.base_tick, checkpoint.tick);
            assert_eq!(review.snapshot.session_id, target.session_id);
            assert_eq!(review.snapshot.world.tick, target.world.tick);
            assert_eq!(review.snapshot.world.world, target.world.world);
            assert_eq!(review.snapshot.world.agents, target.world.agents);
            assert_ne!(review.snapshot.world.agents, live.world.agents);
            assert_eq!(review.snapshot.layers.food, target.layers.food);
            assert!(review.snapshot.agent_visuals_complete());

            for invalid in [
                LabEventIdentity {
                    session_id: scriptbots_runtime::HostSessionId::new(99),
                    ..event
                },
                LabEventIdentity {
                    ordinal: 0,
                    ..event
                },
                LabEventIdentity {
                    tick: event.tick + 1,
                    ..event
                },
            ] {
                assert!(provider(LabWorkflowRequest::ReviewEvent { event: invalid }).is_err());
            }
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &live));
        }

        #[test]
        fn native_lab_checkpoint_retry_preserves_the_real_cut_after_a_lost_receipt() {
            use scriptbots_runtime::lab_workflows::{
                LabCheckpointSaveState, LabPanel, LabWorkflowRequest, LabWorkflows,
            };
            use std::sync::{
                Mutex,
                atomic::{AtomicBool, Ordering},
            };

            let root = tempfile::tempdir().unwrap();
            let world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                population_minimum: 0,
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let host = TestHost::spawn(world);
            let handle = host
                .handle()
                .with_artifacts_dir(root.path().to_path_buf())
                .unwrap();
            let before = handle.read_snapshot().unwrap();
            let digest_before = host.port.scientific_digest_v1().unwrap();
            let session_id = before.session_id;
            let provider = lab_workflow_submit(handle.clone());
            assert!(
                provider(LabWorkflowRequest::CreateCheckpoint {
                    request_id: "wrong-source".into(),
                    session_id: scriptbots_runtime::HostSessionId::new(
                        session_id.get().wrapping_add(1)
                    ),
                })
                .is_err()
            );
            for request_id in [String::new(), "x".repeat(257), "line\nbreak".into()] {
                assert!(
                    provider(LabWorkflowRequest::CreateCheckpoint {
                        request_id,
                        session_id
                    })
                    .is_err()
                );
            }
            assert_eq!(
                handle.list_checkpoints(None, None).unwrap().total,
                0,
                "invalid identities and sources must fail before capturing or retaining a cut"
            );

            let seen = Arc::new(Mutex::new(Vec::new()));
            let recorded = Arc::clone(&seen);
            let lose_first_receipt = AtomicBool::new(true);
            let mut model = LabWorkflows::default();
            model.submit = Some(Arc::new(move |request| {
                recorded.lock().unwrap().push(request.clone());
                let response = provider(request)?;
                if lose_first_receipt.swap(false, Ordering::SeqCst) {
                    Err("service completed, but its response was lost".into())
                } else {
                    Ok(response)
                }
            }));
            model.synchronize(session_id, LabPanel::Checkpoints);
            model.dispatch(model.checkpoint_save_action());
            assert!(finish_native_lab_request(&mut model).is_none());
            assert!(model.will_retry_checkpoint_save());
            assert!(matches!(
                model.latest_checkpoint_save.as_ref().unwrap().state,
                LabCheckpointSaveState::Retryable { .. }
            ));
            let retained = handle.list_checkpoints(None, None).unwrap();
            assert_eq!(
                retained.total, 1,
                "the lost response follows a real retained artifact"
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest_before);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &before));

            let retry = model.checkpoint_save_action();
            host.wait_applied(&handle.step().unwrap());
            let live_after_step = handle.read_snapshot().unwrap();
            let digest_after_step = host.port.scientific_digest_v1().unwrap();
            model.dispatch(retry.clone());
            assert!(finish_native_lab_request(&mut model).is_none());
            let saved = model
                .selected_checkpoint_metadata()
                .expect("verified saved receipt")
                .clone();
            assert_eq!(saved.checkpoint_id, retained.items[0].checkpoint_id);
            assert_eq!(
                saved.tick, before.world.tick,
                "retry cannot capture the later live tick"
            );
            assert_ne!(saved.tick, live_after_step.world.tick);
            assert_eq!(saved.agent_count, before.world.agents.len());
            assert_eq!(saved.world_digest, digest_before.overall);
            assert_eq!(saved.byte_size, retained.items[0].byte_size);
            assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 1);
            {
                let requests = seen.lock().unwrap();
                assert_eq!(
                    requests[0], requests[1],
                    "retry must preserve the exact service request"
                );
            }
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest_after_step);
            assert!(Arc::ptr_eq(
                &handle.read_snapshot().unwrap(),
                &live_after_step
            ));

            model.dispatch(model.checkpoint_review_action().unwrap());
            let (reviewed_id, frame) = finish_native_lab_request(&mut model).unwrap();
            assert_eq!(reviewed_id, saved.checkpoint_id);
            assert_eq!(frame.world.tick, saved.tick);
            assert_eq!(frame.world.agents.len(), saved.agent_count);
            model.dispatch(retry);
            assert!(!model.is_busy());
            assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 1);
            model.dispatch(model.checkpoint_save_action());
            assert!(finish_native_lab_request(&mut model).is_none());
            assert_eq!(
                model.selected_checkpoint_metadata().unwrap().tick,
                live_after_step.world.tick
            );
            assert_eq!(
                handle.list_checkpoints(None, None).unwrap().total,
                2,
                "a deliberate save after verification must create a distinct cut"
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest_after_step);
        }

        #[test]
        fn gui_lab_projection_aggregates_every_variant_before_paging() {
            let runs = (0..64).flat_map(|variant| (0..64).map(move |seed| crate::control::ExperimentRunRecordDto {
                run_id: format!("arm-{variant}-{seed}"), variant_id: format!("arm-{variant:02}"), brain_family: "mlp".into(), seed,
                state: if seed == 0 { "completed" } else { "pending" }.into(), total_ticks: if seed == 0 { 2 } else { 0 },
                target_ticks: 2, checkpoint_progress: crate::experiment_runner::ExperimentCheckpointProgress::Unavailable {
                    reason: crate::experiment_runner::CheckpointProgressUnavailable::NotStarted,
                },
                final_digest: None, bundle_path: None, error_reason: None,
            })).collect();
            let batch = project_lab_experiment(crate::control::ExperimentBatchStatusDto {
                schema_version: 1,
                generation: 1,
                plan_digest: "projection-test".into(),
                experiment_id: "all-variants".into(),
                status: "running".into(),
                total_runs: 4096,
                completed_runs: 64,
                failed_runs: 0,
                runs,
                error_reason: None,
                created_at_utc: "0".into(),
                updated_at_utc: "0".into(),
            })
            .unwrap();
            assert_eq!(batch.variants.len(), 64);
            assert_eq!(batch.variants.last().unwrap().variant_id, "arm-63");
            assert!(
                batch
                    .variants
                    .iter()
                    .all(|row| row.total_runs == 64 && row.completed_runs == 1)
            );
        }

        #[test]
        // One real owner, retained artifact, historical oracle and refusal journey.
        #[allow(clippy::too_many_lines)]
        fn gui_timeline_canvas_provider_reconstructs_actual_pixels_without_changing_the_owner() {
            let directory = tempfile::Builder::new()
                .prefix("gui-provider-canvas-")
                .tempdir()
                .unwrap()
                .keep();
            let mut world = scriptbots_core::WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                world_width: 120,
                world_height: 120,
                food_cell_size: 20,
                persistence_interval: 0,
                closed: true,
                topography_enabled: false,
                initial_food: 0.0,
                food_growth_rate: 0.001,
                ..ScriptBotsConfig::default()
            })
            .unwrap();
            let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp)
                .unwrap()
                .population;
            crate::seed_founders(&mut world, &brains, crate::FounderRecipe::Spread).unwrap();
            let host = TestHost::spawn(world);
            let handle = host.handle().with_artifacts_dir(directory.clone()).unwrap();
            let provider = timeline_review_submit(handle.clone());
            assert!(provider(TimelineReviewRequest::ReviewEvent { tick: 0 }).is_err());
            let (checkpoint_id, saved_tick) =
                match provider(TimelineReviewRequest::SaveCheckpoint).unwrap() {
                    TimelineReviewResponse::CheckpointSaved {
                        checkpoint_id,
                        tick,
                    } => (checkpoint_id, tick),
                    TimelineReviewResponse::EventFrame { .. } => panic!("save returned a frame"),
                };
            assert_eq!(saved_tick, 0);
            assert_eq!(handle.get_checkpoint(&checkpoint_id).unwrap().tick, 0);
            host.wait_applied(&handle.step().unwrap());
            host.wait_applied(
                &handle
                    .apply_patch(serde_json::json!({"food_growth_rate":0.004}))
                    .unwrap(),
            );
            host.wait_applied(&handle.step().unwrap());
            let target = handle.read_snapshot().unwrap();
            let target_digest = host.port.scientific_digest_v1().unwrap();
            host.wait_applied(&handle.step().unwrap());
            host.wait_applied(
                &handle
                    .apply_patch(serde_json::json!({"food_growth_rate":0.001}))
                    .unwrap(),
            );
            for _ in 3..8 {
                host.wait_applied(&handle.step().unwrap());
            }
            let current = handle.read_snapshot().unwrap();
            let digest = host.port.scientific_digest_v1().unwrap();
            let reviewed = match provider(TimelineReviewRequest::ReviewEvent {
                tick: target.world.tick,
            })
            .unwrap()
            {
                TimelineReviewResponse::EventFrame {
                    snapshot,
                    checkpoint_id: source,
                    base_tick,
                } => {
                    assert_eq!(source, checkpoint_id);
                    assert_eq!(base_tick, saved_tick);
                    snapshot
                }
                TimelineReviewResponse::CheckpointSaved { .. } => {
                    panic!("review returned a save receipt")
                }
            };
            assert_eq!(reviewed.world.tick, target.world.tick);
            assert_eq!(
                reviewed.config.food_growth_rate.to_bits(),
                target.config.food_growth_rate.to_bits()
            );
            let target_pixels = render_png_offscreen(&target, 360, 360);
            let live_pixels = render_png_offscreen(&current, 360, 360);
            let reviewed_pixels = render_png_offscreen(&reviewed, 360, 360);
            assert_ne!(
                target_pixels, live_pixels,
                "target/live visual oracles must differ"
            );
            assert_eq!(
                reviewed_pixels, target_pixels,
                "GUI provider must show the actual historical world"
            );
            assert!(
                provider(TimelineReviewRequest::ReviewEvent {
                    tick: current.world.tick + 1
                })
                .is_err()
            );
            assert_eq!(host.port.scientific_digest_v1().unwrap(), digest);
            assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &current));
            for (name, bytes) in [
                ("target.png", target_pixels),
                ("live.png", live_pixels),
                ("review.png", reviewed_pixels),
            ] {
                std::fs::write(directory.join(name), bytes).unwrap();
            }
            std::fs::write(
                directory.join("target-digest.json"),
                serde_json::to_vec_pretty(&target_digest).unwrap(),
            )
            .unwrap();
            std::fs::write(
                directory.join("current-digest.json"),
                serde_json::to_vec_pretty(&digest).unwrap(),
            )
            .unwrap();
            eprintln!(
                "GUI provider canvas: source={saved_tick} target={} live={} digest={}; {}",
                target.world.tick,
                current.world.tick,
                digest.overall,
                directory.display()
            );
        }
    }
}

/// Process-wide destination for diagnostic logs.
///
/// Logs go to stderr until a full-screen terminal UI claims the terminal. Stderr is the same
/// TTY the UI draws on, so any line written there while it is active lands on top of the
/// frame and stays until the next full redraw. The UI diverts logs to a file for its lifetime
/// and restores stderr when it hands the terminal back.
pub mod log_sink {
    use std::fs::File;
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// Where escape-sequence parsing stands between writes.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Escape {
        None,
        /// Saw ESC; the next byte decides the sequence.
        Start,
        /// Inside `ESC [ ...`, which ends at a byte in `0x40..=0x7E`.
        Csi,
    }

    struct Diverted {
        path: PathBuf,
        file: File,
        escape: Escape,
    }

    impl Diverted {
        /// Append `buf` without terminal colour escapes. The formatter decided on colour once,
        /// for the stderr TTY, so diverted lines arrive styled; a log file should be plain text.
        /// The parse state persists across calls, so a sequence split between writes is still
        /// removed whole.
        fn write_plain(&mut self, buf: &[u8]) -> io::Result<()> {
            let mut plain = Vec::with_capacity(buf.len());
            for &byte in buf {
                self.escape = match (self.escape, byte) {
                    (Escape::None, 0x1b) => Escape::Start,
                    (Escape::None, _) => {
                        plain.push(byte);
                        Escape::None
                    }
                    (Escape::Start, b'[') => Escape::Csi,
                    // A two-byte escape (ESC + one byte): drop both.
                    (Escape::Start, _) => Escape::None,
                    (Escape::Csi, 0x40..=0x7e) => Escape::None,
                    (Escape::Csi, _) => Escape::Csi,
                };
            }
            self.file.write_all(&plain)
        }
    }

    static DIVERTED: Mutex<Option<Diverted>> = Mutex::new(None);

    /// Writer handed to the tracing subscriber: the diversion file when one is set, else stderr.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct LogSinkWriter;

    impl Write for LogSinkWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut diverted = DIVERTED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match diverted.as_mut() {
                Some(diverted) => diverted.write_plain(buf).map(|()| buf.len()),
                None => io::stderr().write(buf),
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            let mut diverted = DIVERTED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match diverted.as_mut() {
                Some(diverted) => diverted.file.flush(),
                None => io::stderr().flush(),
            }
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogSinkWriter {
        type Writer = Self;

        fn make_writer(&'a self) -> Self::Writer {
            *self
        }
    }

    /// Append every later log line to `path` instead of stderr.
    ///
    /// # Errors
    ///
    /// Returns the I/O error when the file or its parent directory cannot be created; logs then
    /// keep going to stderr.
    pub fn divert_to_file(path: &Path) -> io::Result<()> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        *DIVERTED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Diverted {
            path: path.to_path_buf(),
            file,
            escape: Escape::None,
        });
        Ok(())
    }

    /// Send logs back to stderr, returning the file they were diverted to, if any.
    pub fn restore_stderr() -> Option<PathBuf> {
        DIVERTED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .map(|mut diverted| {
                let _ = diverted.file.flush();
                diverted.path
            })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The only test touching the process-wide diversion, so no other test can observe it.
        #[test]
        fn diverted_lines_reach_the_file_and_restoring_ends_the_diversion() {
            let dir = tempfile::tempdir().expect("temp dir");
            let path = dir.path().join("nested").join("session.log");
            assert_eq!(restore_stderr(), None, "nothing is diverted by default");

            divert_to_file(&path).expect("diversion file opens, parent created");
            // A coloured line as the formatter emits it for a TTY, with one escape split across
            // two writes, lands as plain text.
            LogSinkWriter
                .write_all(b"\x1b[2mfirst\x1b[0m line\x1b[")
                .expect("diverted write");
            LogSinkWriter.write_all(b"33m\n").expect("diverted write");
            assert_eq!(restore_stderr(), Some(path.clone()));
            LogSinkWriter
                .write_all(b"")
                .expect("an empty write after restoring goes to stderr");
            assert_eq!(restore_stderr(), None, "restoring twice is a no-op");

            assert_eq!(
                std::fs::read_to_string(&path).expect("session log"),
                "first line\n",
                "only the line written while diverted lands in the file"
            );
        }
    }
}

pub use command::{
    CommandBusTelemetry, CommandDrain, CommandReceiver, CommandRecvError, CommandSendError,
    CommandSender, CommandSubmit, create_command_bus, drain_pending_commands, make_command_drain,
    make_command_submit,
};
pub use control::{
    AppliedInterventionDto, CommandStatusDto, ConfigSnapshot, ControlError, ControlHandle,
    HydrologySnapshot, InterveneRequestBody, InterventionsPollDto, KnobEntry, KnobKind, KnobUpdate,
    MapApplyRequestBody, MapGenerateRequestBody, SelectionSnapshotDto, SimulationStatusDto,
    SpeedRequest, parse_intervention_command, parse_map_artifact,
};
pub use scriptbots_core::ControlCommand;
pub use servers::{
    ConfigPatchRequest, ControlRuntime, ControlRuntimeStatus, ControlServerConfig,
    ControlServerReservation, DEFAULT_CONTROL_MCP_HTTP_ADDRESS, DEFAULT_CONTROL_REST_ADDRESS,
    DEFAULT_CONTROL_SWAGGER_PATH, KnobApplyRequest, McpTransportConfig,
    default_control_rest_base_url,
};
