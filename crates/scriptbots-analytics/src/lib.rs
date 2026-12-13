//! Offline science layer for `ScriptBots` (bd-2z0.11.5, program bd-2js6).
//!
//! This crate is the ONE blessed offline reader of finished run databases:
//! a report framework plus the `sb-analyze` CLI. Boundary rules it exists to
//! uphold (`docs/franken_integration.md` §4):
//!
//! - **Read-only**: all access goes through [`scriptbots_storage::StorageReader`],
//!   which exposes no mutating API. This crate never opens a writable
//!   connection and never competes with a live run's storage worker.
//! - **Native-only**: never a dependency of the app binaries and never part
//!   of any wasm graph (`ci/check_wasm_graph.sh` guard B enforces the
//!   reverse boundary).
//! - **Franken analytics adapters land here** (fsci-stats: bd-2z0.11.6,
//!   fnx graphs: bd-2z0.11.7, frankenpandas exports: bd-2z0.11.8) behind
//!   this crate's report registry — never in the tick path, never in core.
//! - **Export successor**: report coverage lands here before the app's direct-DB
//!   `control_cli Export` path is retired under bd-2z0.8.9.5.
//!
//! Every report execution is wrapped in a tracing span carrying the report
//! name, parameter set, row counts, and wall time, so detailed logging is a
//! property of the framework rather than a per-report afterthought.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use scriptbots_core::narrative::{EventRecord, NarrativeInputRecordV1, NarrativeReplay};
use scriptbots_core::rng_domains::IslandId;
use scriptbots_core::{AgentUid, ScriptBotsConfig, Tick};
use scriptbots_runtime::RunId;
use scriptbots_storage::{
    FinishedIslandNarrativeInputs, FinishedRunView, IslandNarrativeInputBindingV1,
    IslandNarrativeInputCursorV1, MetricEndpoint, NarrativeInputBindingV1, NarrativeInputCursorV1,
    NarrativeInputPageV1, NarrativeInputPolicyV1, NarrativeInputStreamError,
    PersistedAgentObservation, PersistedAncestryLedger, PersistedInteraction,
    PersistedInteractionCapture, PersistedMetric, PersistedReplayEvent, PersistedRunEvent,
    PersistenceBatchId, ReplayTimelineCursor, RunEventBindingV1, RunEventCursorV1,
    RunEventIdentity, RunEventSelection, RunManifestRecord, StorageError, StorageReader,
};
use serde::{Deserialize, Serialize};

pub use stats::StatsError;

/// Native, dependency-free statistics for offline detector certification (bd-2z0.11.6).
///
/// Bootstrap confidence intervals, permutation tests, and effect sizes as pure functions over
/// `&[f64]`. Implemented natively rather than via `fsci-stats` because the latter is git-only and
/// nightly-only, and the four estimators the certification actually needs require neither — the
/// module's calibration tests demonstrate the native path is sufficient, which is the evidence
/// bd-2z0.11.3's adapter decision consumes. Never enters core or any tick path.
pub mod stats;

/// Exploratory statistical analysis of narrative events (bd-2z0.11.6, item 1).
///
/// Temporal-block resampling measures shifts without treating every tick as an
/// independent observation. Nominal Benjamini-Hochberg decisions do not correct
/// for selecting events from the same series. Reports retain these assumptions
/// and expose the exact method and controls alongside the observed effect.
pub mod certify;

/// Matched-seed treatment-effect analysis (bd-2z0.11.6 item 3; serves bd-16g.1.4).
///
/// Given the same seeds run under a control and a treatment, measures whether the treatment
/// changed each metric — with a paired design (sign-flip permutation, paired bootstrap CI,
/// Cohen's `d_z`) that exploits the matched seeds, and Benjamini-Hochberg across metrics so a
/// study measuring many outcomes cannot report a chance "effect". The report adapter extracts
/// one declared endpoint per seed from cohort databases; a single run pair remains descriptive.
pub mod compare;

/// Single change-point detection over a metric series (bd-2z0.11.6).
///
/// Finds the split that maximizes the absolute mean shift in a metric — the "if this run had one
/// regime shift, where was it?" question — which the `metric-changepoints` report then certifies
/// via [`certify`]. Pure; the certification that consumes it is where the resampling lives.
pub mod changepoint;

/// Native distribution characterization (bd-2z0.11.6 item 2).
///
/// Moment-based shape summary — skewness, kurtosis, and the Jarque-Bera normality test with an
/// exact chi-square(2) p-value — so "is this metric normal, and how is it shaped?" is answered
/// natively, with no `erf` and no `fsci` dependency. Full distribution fitting (lognormal/gamma +
/// KS) is left for the adapter decision (bd-2z0.11.3). Pure functions over a slice.
pub mod distribution;

mod receiver_response;
mod resource_episodes;

/// Run-scoped lineage fitness, uncertainty, and evolutionary explanations (bd-2z0.11.10).
pub mod lineage;

/// FrankenPandas export and summary layer (bd-2z0.11.8).
pub mod dataframe;
pub use dataframe::*;

/// NetworkX-parity graph analysis and report layer (bd-2z0.11.7).
pub mod graphs;
pub use graphs::*;

/// Statistical certification of narrative events (bd-2z0.11.6).
pub mod narrative_validate;

/// Quiet and curated scenario budgets evaluated alongside complete saved-event replay.
pub mod narrative_budget;
pub use narrative_validate::*;

pub use lineage::{
    EvolutionaryChangeExplanation, FounderLineageRecord, GenerationMetricRow,
    LINEAGE_FITNESS_SCHEMA_ID_V3, LINEAGE_FITNESS_SCHEMA_VERSION, LineageFitness,
    LineageFitnessMachine, LineageLifespanSummary, LineageRunReconciliation,
};

/// Default schema version for unchanged machine-readable report payloads.
///
/// Bump ONLY with a migration note in the owning Bead/release evidence. Full
/// envelope goldens assert the value so an accidental schema change is loud.
/// Reports with a changed payload use their own explicit version, such as
/// [`NARRATIVE_TIMELINE_SCHEMA_VERSION`], without relabeling unrelated reports.
pub const REPORT_SCHEMA_VERSION: u32 = 1;

/// Metric distribution v2 reports descriptive KS distance for fitted candidates.
pub const METRIC_DISTRIBUTION_SCHEMA_VERSION: u32 = 2;

/// Typed narrative timeline schema; v1 exposed low-level replay records instead.
///
/// V2 preserves complete narrative identities and records, identifies the selected
/// run, and explicitly scopes kind counts to the returned page. The original
/// low-level replay stream remains available as the `replay-timeline` report.
/// V3 records the island/tick selection and the continuation for chronological pages.
pub const NARRATIVE_TIMELINE_SCHEMA_VERSION: u32 = 3;

/// Low-level replay timeline with explicit island-scoped event identities.
///
/// V2 adds the source island to every event. Tick, sequence and agent UID can
/// overlap across islands, so v1's unscoped rows cannot identify these events.
/// V3 adds island and tick selection, scoped counts and forward navigation.
pub const REPLAY_TIMELINE_SCHEMA_VERSION: u32 = 3;

/// Island-scoped run summary with explicit recent-window provenance and migration counts.
///
/// V2 identifies the scientific population, distinguishes complete lifecycle totals from
/// recent trajectory observations, and labels persistence watermarks as whole-run state.
pub const RUN_SUMMARY_SCHEMA_VERSION: u32 = 2;

/// Narrative reconstruction with event-time selection over complete detector inputs.
///
/// V3 adds an inclusive lower/exclusive upper event tick, echoes the selection,
/// and counts all matching events before applying the output limit.
///
/// V2 adds the effective policy-change count and final policy. Reconstruction
/// uses the current detector implementation; this is not a claim of historical
/// equivalence across different source revisions.
pub const NARRATIVE_RECONSTRUCT_SCHEMA_VERSION: u32 = 3;

/// Maximum metric rows sampled by `metric-summary` in one bounded SQL page.
///
/// Keeping report reads capped prevents a finished multi-run database from being
/// materialized wholesale merely to compute an interactive summary.
const METRIC_SUMMARY_ROW_LIMIT: usize = 4_096;

/// Maximum recent tick summaries sampled by `run-summary` in one bounded SQL page.
const RUN_SUMMARY_TICK_LIMIT: usize = 4_096;

/// Default number of recent events rendered by either timeline report.
const NARRATIVE_TIMELINE_DEFAULT_LIMIT: usize = 1_024;

/// Hard ceiling for a caller-selected replay timeline SQL page.
const NARRATIVE_TIMELINE_MAX_LIMIT: usize = 4_096;

/// Reserve one row of the bounded SQL page to observe narrative truncation.
const NARRATIVE_TIMELINE_EVENT_LIMIT: usize = NARRATIVE_TIMELINE_MAX_LIMIT - 1;

/// Detector inputs are traversed in bounded pages, independently of the output limit.
const NARRATIVE_RECONSTRUCT_PAGE_SIZE: usize = 256;

/// Stable schema identifier shared by reports and downstream behavior consumers.
pub const PHENOTYPE_FEATURE_SCHEMA_ID_V1: &str = "scriptbots.phenotype-features.v1";
/// Stable schema identifier for the directed interaction graph.
pub const INTERACTION_GRAPH_SCHEMA_ID_V1: &str = "scriptbots.interaction-graph.v1";
/// Number and order of canonical phenotype axes.
pub const PHENOTYPE_AXIS_COUNT_V1: usize = 6;

/// Provenance class of one phenotype feature.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FeatureEvidenceV1 {
    /// Directly measured from persisted state snapshots.
    PersistedObservation,
    /// A persisted heritable trait used explicitly as a proxy, not realized behavior.
    PersistedTraitProxy,
    /// A completed directed interaction persisted by core.
    PersistedInteraction,
    /// A parent edge from the persisted arrival ledger.
    PersistedArrival,
}

/// Immutable definition of one ordered phenotype axis.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct PhenotypeAxisV1 {
    /// Stable machine identifier.
    pub id: &'static str,
    /// Human-readable unit.
    pub unit: &'static str,
    /// Declared value domain.
    pub domain: &'static str,
    /// Exact aggregation rule.
    pub aggregation: &'static str,
    /// What happens when evidence is absent.
    pub missingness: &'static str,
    /// Whether this is direct behavior, a trait proxy, an interaction, or lineage evidence.
    pub evidence: FeatureEvidenceV1,
}

/// Canonical six-axis phenotype schema.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct PhenotypeFeatureSchemaV1 {
    /// Stable schema identifier.
    pub schema_id: &'static str,
    /// Version within the identifier family.
    pub version: u16,
    /// Ordered axes; array position is part of the schema.
    pub axes: [PhenotypeAxisV1; PHENOTYPE_AXIS_COUNT_V1],
}

/// The canonical schema value used by every v1 extractor.
pub const PHENOTYPE_FEATURE_SCHEMA_V1: PhenotypeFeatureSchemaV1 = PhenotypeFeatureSchemaV1 {
    schema_id: PHENOTYPE_FEATURE_SCHEMA_ID_V1,
    version: 1,
    axes: [
        PhenotypeAxisV1 {
            id: "movement.speed.mean",
            unit: "world_unit_per_tick",
            domain: "finite_nonnegative",
            aggregation: "mean_hypot_velocity_over_persisted_observations",
            missingness: "reject_agent_without_observation",
            evidence: FeatureEvidenceV1::PersistedObservation,
        },
        PhenotypeAxisV1 {
            id: "diet.herbivore_trait.mean",
            unit: "ratio",
            domain: "finite",
            aggregation: "mean_persisted_herbivore_tendency",
            missingness: "reject_agent_without_observation",
            evidence: FeatureEvidenceV1::PersistedTraitProxy,
        },
        PhenotypeAxisV1 {
            id: "sensing.trait_modifier.mean",
            unit: "trait_multiplier",
            domain: "finite",
            aggregation: "mean_of_smell_sound_hearing_eye_blood_traits_over_observations",
            missingness: "reject_agent_without_observation",
            evidence: FeatureEvidenceV1::PersistedTraitProxy,
        },
        PhenotypeAxisV1 {
            id: "interaction.combat.actor_rate",
            unit: "event_per_tick",
            domain: "finite_nonnegative",
            aggregation: "completed_combat_events_as_actor_divided_by_window_ticks",
            missingness: "zero_only_when_run_wide_capture_is_complete",
            evidence: FeatureEvidenceV1::PersistedInteraction,
        },
        PhenotypeAxisV1 {
            id: "interaction.food_share.actor_rate",
            unit: "event_per_tick",
            domain: "finite_nonnegative",
            aggregation: "completed_food_share_events_as_actor_divided_by_window_ticks",
            missingness: "zero_only_when_run_wide_capture_is_complete",
            evidence: FeatureEvidenceV1::PersistedInteraction,
        },
        PhenotypeAxisV1 {
            id: "reproduction.parent_rate",
            unit: "offspring_per_tick",
            domain: "finite_nonnegative",
            aggregation: "distinct_parent_edges_divided_by_window_ticks",
            missingness: "zero_when_no_persisted_child_edge",
            evidence: FeatureEvidenceV1::PersistedArrival,
        },
    ],
};

impl PhenotypeFeatureSchemaV1 {
    /// BLAKE3 digest of the canonical JSON schema bytes.
    pub fn digest(self) -> Result<String, PhenotypeExtractionError> {
        canonical_json_digest(&self)
    }
}

/// Half-open simulation tick window.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct PhenotypeTickWindowV1 {
    /// Inclusive start tick of the window.
    pub start_tick: u64,
    /// Exclusive end tick of the window.
    pub end_tick: u64,
}

impl PhenotypeTickWindowV1 {
    const fn validate(self) -> Result<(), PhenotypeExtractionError> {
        if self.start_tick >= self.end_tick {
            return Err(PhenotypeExtractionError::InvalidWindow {
                start_tick: self.start_tick,
                end_tick: self.end_tick,
            });
        }
        Ok(())
    }

    const fn duration(self) -> u64 {
        self.end_tick - self.start_tick
    }

    const fn contains(self, tick: u64) -> bool {
        self.start_tick <= tick && tick < self.end_tick
    }
}

/// Typed refusal from the canonical phenotype/interaction extractor.
#[allow(missing_docs)]
#[derive(Debug, thiserror::Error)]
pub enum PhenotypeExtractionError {
    #[error("invalid empty or reversed tick window [{start_tick}, {end_tick})")]
    InvalidWindow { start_tick: u64, end_tick: u64 },
    #[error("schema id mismatch: expected {expected}, found {found}")]
    SchemaIdMismatch { expected: String, found: String },
    #[error("schema digest mismatch: expected {expected}, found {found}")]
    SchemaDigestMismatch { expected: String, found: String },
    #[error("{source_name} row {index} belongs to run {found}, expected {expected}")]
    CrossRunSource {
        source_name: &'static str,
        index: usize,
        expected: String,
        found: String,
    },
    #[error("duplicate observation for uid {agent_uid:?} at tick {tick}")]
    DuplicateObservation { agent_uid: AgentUid, tick: u64 },
    #[error("duplicate interaction source key at tick {tick}, seq {seq}")]
    DuplicateInteraction { tick: u64, seq: u64 },
    #[error("duplicate arrival identity {agent_uid:?}")]
    DuplicateArrival { agent_uid: AgentUid },
    #[error("{source_name} references unknown agent identity {agent_uid:?}")]
    MissingAgentIdentity {
        source_name: &'static str,
        agent_uid: AgentUid,
    },
    #[error("non-finite {field} for uid {agent_uid:?} at tick {tick}")]
    NonFinite {
        field: &'static str,
        agent_uid: AgentUid,
        tick: u64,
    },
    #[error("interaction at tick {tick}, seq {seq} has no finite positive magnitude")]
    InvalidInteractionMagnitude { tick: u64, seq: u64 },
    #[error("interaction at tick {tick}, seq {seq} targets its actor {agent_uid:?}")]
    SelfInteraction {
        tick: u64,
        seq: u64,
        agent_uid: AgentUid,
    },
    #[error("unsupported interaction kind {kind:?} at tick {tick}, seq {seq}")]
    UnsupportedInteractionKind { tick: u64, seq: u64, kind: String },
    #[error("{source_name} tick {tick} is outside [{start_tick}, {end_tick})")]
    TickOutsideWindow {
        source_name: &'static str,
        tick: u64,
        start_tick: u64,
        end_tick: u64,
    },
    #[error(
        "interaction evidence is incomplete: observed={observed}, persisted={persisted}, sampled_out={sampled_out}, truncated={truncated}"
    )]
    IncompleteInteractionEvidence {
        observed: u64,
        persisted: u64,
        sampled_out: u64,
        truncated: u64,
    },
    #[error("interaction row count {rows} does not match certified persisted count {persisted}")]
    InteractionCountMismatch { rows: usize, persisted: u64 },
    #[error("no agent observations exist in [{start_tick}, {end_tick})")]
    InsufficientWindow { start_tick: u64, end_tick: u64 },
    #[error("canonical JSON serialization failed: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("counter overflow while accumulating {0}")]
    CounterOverflow(&'static str),
}

/// One run-tagged persisted state observation.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RunScopedAgentObservationV1 {
    /// Source run identifier.
    pub run_id: String,
    /// Simulation tick.
    pub tick: u64,
    /// Stable agent identity.
    pub agent_uid: AgentUid,
    /// X velocity component.
    pub velocity_x: f64,
    /// Y velocity component.
    pub velocity_y: f64,
    /// Trait proxy, not realized diet.
    pub herbivore_tendency: f64,
    /// Trait proxy: smell.
    pub trait_smell: f64,
    /// Trait proxy: sound.
    pub trait_sound: f64,
    /// Trait proxy: hearing.
    pub trait_hearing: f64,
    /// Trait proxy: eye.
    pub trait_eye: f64,
    /// Trait proxy: blood.
    pub trait_blood: f64,
}

/// One run-tagged canonical directed interaction.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RunScopedInteractionV1 {
    /// Source run identifier.
    pub run_id: String,
    /// Simulation tick.
    pub tick: u64,
    /// Monotonic sequence within the tick.
    pub seq: u64,
    /// String interaction category.
    pub kind: String,
    /// Acting agent identity.
    pub actor: AgentUid,
    /// Target agent identity.
    pub target: AgentUid,
    /// Interaction magnitude if defined.
    pub magnitude: Option<f64>,
}

/// One run-tagged stable-identity arrival/parent record.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RunScopedArrivalV1 {
    /// Source run identifier.
    pub run_id: String,
    /// Arrival simulation tick.
    pub tick: u64,
    /// Stable agent identity.
    pub agent_uid: AgentUid,
    /// First parent identity if born.
    pub parent_a: Option<AgentUid>,
    /// Second parent identity if sexually reproduced.
    pub parent_b: Option<AgentUid>,
}

/// Run-tagged interaction-capture accounting.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RunScopedInteractionCaptureV1 {
    /// Source run identifier.
    pub run_id: String,
    /// Total interaction events observed.
    pub observed: u64,
    /// Total interaction events persisted.
    pub persisted: u64,
    /// Total interaction events dropped by sampling.
    pub sampled_out: u64,
    /// Total interaction events truncated by capacity.
    pub truncated: u64,
}

/// Immutable source ledger consumed by the pure extractor.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PhenotypeLedgerV1 {
    /// Canonical schema identifier.
    pub schema_id: String,
    /// Blake3 digest of the feature schema.
    pub schema_digest: String,
    /// Blake3 digest of the simulation configuration.
    pub config_digest: String,
    /// Source run identifier.
    pub run_id: String,
    /// Bounded analysis tick window.
    pub window: PhenotypeTickWindowV1,
    /// Ordered run-scoped observations.
    pub observations: Vec<RunScopedAgentObservationV1>,
    /// Ordered run-scoped interactions.
    pub interactions: Vec<RunScopedInteractionV1>,
    /// Ordered ancestry arrivals.
    pub arrivals: Vec<RunScopedArrivalV1>,
    /// Certified interaction completeness counters.
    pub interaction_capture: RunScopedInteractionCaptureV1,
}

/// Directed interaction category retained by the v1 graph.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum InteractionEdgeKindV1 {
    /// Directed combat event.
    Combat,
    /// Directed food sharing event.
    FoodShare,
}

/// Canonical aggregate of directed source events.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DirectedInteractionEdgeV1 {
    /// Acting agent identity.
    pub actor: AgentUid,
    /// Target agent identity.
    pub target: AgentUid,
    /// Interaction classification.
    pub kind: InteractionEdgeKindV1,
    /// Total events along this directed edge.
    pub event_count: u64,
    /// Sum of positive event magnitudes.
    pub magnitude_sum: f64,
    /// Earliest tick observed.
    pub first_tick: u64,
    /// Latest tick observed.
    pub last_tick: u64,
}

/// Permutation-invariant directed graph for one run and window.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DirectedInteractionGraphV1 {
    /// Schema identifier.
    pub schema_id: &'static str,
    /// Source run identifier.
    pub run_id: String,
    /// Tick window.
    pub window: PhenotypeTickWindowV1,
    /// Certified interaction capture counters.
    pub capture: RunScopedInteractionCaptureV1,
    /// Sorted unique agent identities.
    pub nodes: Vec<AgentUid>,
    /// Canonical directed interaction edges.
    pub edges: Vec<DirectedInteractionEdgeV1>,
    /// Blake3 digest of the graph payload.
    pub canonical_digest: String,
}

/// One canonical ordered phenotype vector.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PhenotypeFeatureRowV1 {
    /// Source run identifier.
    pub run_id: String,
    /// Stable agent identity.
    pub agent_uid: AgentUid,
    /// Number of ticks this agent was observed.
    pub observed_tick_count: u64,
    /// Values follow [`PHENOTYPE_FEATURE_SCHEMA_V1`] exactly.
    pub values: [f64; PHENOTYPE_AXIS_COUNT_V1],
}

impl From<&PhenotypeFeatureRowV1> for scriptbots_core::species::AgentPhenotypeVector {
    fn from(row: &PhenotypeFeatureRowV1) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        Self {
            agent_uid: row.agent_uid,
            movement_speed_mean: row.values[0] as f32,
            diet_herbivore_ratio: row.values[1] as f32,
            sensing_range_mean: row.values[2] as f32,
            aggression_index: row.values[3] as f32,
            giving_altruism_index: row.values[4] as f32,
            reproduction_rate: row.values[5] as f32,
        }
    }
}

impl PhenotypeFeatureRowV1 {
    /// Converts this row to a core [`scriptbots_core::species::AgentPhenotypeVector`].
    ///
    /// This establishes exact schema parity with the species segmentation pipeline (bd-2z0.11.2, bd-16g.3.6).
    #[must_use]
    pub fn to_agent_phenotype_vector(&self) -> scriptbots_core::species::AgentPhenotypeVector {
        self.into()
    }

    /// Extracts the canonical behavioral descriptor for MAP-Elites archive binning (bd-2z0.11.2, bd-16g.6.1).
    #[must_use]
    pub const fn behavior_descriptor(&self) -> [f64; PHENOTYPE_AXIS_COUNT_V1] {
        self.values
    }
}

/// Production analysis read model derived from persisted run facts.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PhenotypeInteractionAnalysisV1 {
    /// Canonical schema definition.
    pub schema: PhenotypeFeatureSchemaV1,
    /// Digest of the schema definition.
    pub schema_digest: String,
    /// Digest of the simulation configuration.
    pub config_digest: String,
    /// Source run identifier.
    pub run_id: String,
    /// Analyzed tick window.
    pub window: PhenotypeTickWindowV1,
    /// Extracted phenotype feature rows.
    pub features: Vec<PhenotypeFeatureRowV1>,
    /// Directed interaction network.
    pub interaction_graph: DirectedInteractionGraphV1,
    /// Blake3 digest of the full analysis model.
    pub canonical_digest: String,
}

/// Errors surfaced by the analytics layer.
#[derive(Debug, thiserror::Error)]
pub enum AnalyticsError {
    /// The underlying read-only storage access failed.
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    /// The requested report is not registered.
    #[error("unknown report '{0}' (run `sb-analyze <db> list` for the registry)")]
    UnknownReport(String),
    /// A parameter failed to parse or validate.
    #[error("bad parameter '{name}': {reason}")]
    BadParam {
        /// Parameter key as supplied by the caller.
        name: String,
        /// Human-readable validation failure.
        reason: String,
    },
    /// Serialization of the machine payload failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Writing a requested report artifact failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Canonical phenotype extraction refused invalid or censored evidence.
    #[error("phenotype extraction error: {0}")]
    Phenotype(#[from] PhenotypeExtractionError),
    /// Rebuilding or querying the ancestry graph failed.
    #[error("ancestry error: {0}")]
    Ancestry(#[from] scriptbots_core::ancestry::AncestryError),
    /// Dataframe export or summary error.
    #[error("dataframe error: {0}")]
    DataFrame(#[from] crate::dataframe::DataFrameError),
    /// Graph construction, algorithm, or export error (bd-2z0.11.7).
    #[error("graph error: {0}")]
    Graph(String),
    /// A receiver's recorded hearing or steering evidence is inconsistent.
    #[error("invalid receiver response evidence: {0}")]
    ReceiverResponse(String),
    /// The information estimator refused the selected receiver series.
    #[error(transparent)]
    Information(#[from] scriptbots_core::infotheory::InfoTheoryError),
    /// The completed narrative budget report recorded at least one failed condition.
    #[error("saved narrative failed the requested budget")]
    NarrativeBudgetFailed,
    /// The canonical narrative detector refused a recorded input or policy.
    #[error("narrative reconstruction error: {0}")]
    NarrativeInput(#[from] scriptbots_core::narrative::NarrativeInputError),
    /// Complete narrative verification refused an unsupported or incoherent source.
    #[error("narrative verification error: {0}")]
    NarrativeVerification(#[from] NarrativeVerificationError),
    /// Complete archipelago verification could not reconstruct one island's evidence.
    #[error("narrative verification failed for island {island}: {source}")]
    IslandEvidence {
        /// Configured island under inspection.
        island: u32,
        /// Typed underlying source or replay failure.
        #[source]
        source: Box<Self>,
    },
}

/// Read-only context handed to every report.
pub struct ReaderCtx {
    /// Open read-only handle over the finished run database.
    pub reader: StorageReader,
    /// Path of the database, for provenance stamping in outputs.
    pub db_path: String,
}

impl ReaderCtx {
    /// Open one explicitly selected finished run in a multi-run database.
    pub fn open_for_run(
        db_path: &str,
        run_id: scriptbots_runtime::RunId,
    ) -> Result<Self, AnalyticsError> {
        Ok(Self {
            reader: StorageReader::open_finished_for_run(db_path, run_id)?,
            db_path: db_path.to_owned(),
        })
    }

    /// Opens a finished run database read-only.
    ///
    /// Fails (rather than creating anything) when the path does not exist —
    /// asserted by the scaffold tests as the read-only contract. The finished-run
    /// lease rejects a live writer and remains held for every report query.
    pub fn open(db_path: &str) -> Result<Self, AnalyticsError> {
        let reader = StorageReader::open_finished(db_path)?;
        Ok(Self {
            reader,
            db_path: db_path.to_owned(),
        })
    }
}

/// Load the complete immutable run ledger needed by the v1 extractor.
///
/// The production adapter intentionally selects the whole persisted run. Core
/// records interaction-completeness counters at enclosing persistence
/// boundaries while edges retain their source ticks, so a sub-window cannot be
/// certified from the current schema without fabricating precision.
pub fn load_persisted_phenotype_ledger(
    reader: &StorageReader,
) -> Result<PhenotypeLedgerV1, AnalyticsError> {
    let max_tick = reader
        .max_tick()?
        .ok_or(PhenotypeExtractionError::InsufficientWindow {
            start_tick: 0,
            end_tick: 0,
        })?;
    let end_tick = max_tick
        .checked_add(1)
        .ok_or(PhenotypeExtractionError::CounterOverflow(
            "analysis end tick",
        ))?;
    let window = PhenotypeTickWindowV1 {
        start_tick: 0,
        end_tick,
    };
    let run_id = reader.run_id().to_string();
    let manifest = reader.run_manifest()?;
    let schema_digest = PHENOTYPE_FEATURE_SCHEMA_V1.digest()?;

    let observations = reader
        .load_agent_observations(window.start_tick, window.end_tick)?
        .into_iter()
        .map(|observation| run_scoped_observation(&run_id, &observation))
        .collect();
    let interactions = reader
        .load_interactions_window(window.start_tick, window.end_tick)?
        .into_iter()
        .map(|interaction| run_scoped_interaction(&run_id, &interaction))
        .collect();
    let arrivals = reader
        .load_ancestry_births()?
        .into_iter()
        .filter(|arrival| arrival.tick.0 < window.end_tick)
        .map(|arrival| RunScopedArrivalV1 {
            run_id: run_id.clone(),
            tick: arrival.tick.0,
            agent_uid: arrival.agent_uid,
            parent_a: arrival.parent_a,
            parent_b: arrival.parent_b,
        })
        .collect();
    let PersistedInteractionCapture {
        observed,
        persisted,
        sampled_out,
        truncated,
    } = reader.load_interaction_capture()?;

    Ok(PhenotypeLedgerV1 {
        schema_id: PHENOTYPE_FEATURE_SCHEMA_ID_V1.to_owned(),
        schema_digest,
        config_digest: manifest.config_digest,
        run_id: run_id.clone(),
        window,
        observations,
        interactions,
        arrivals,
        interaction_capture: RunScopedInteractionCaptureV1 {
            run_id,
            observed,
            persisted,
            sampled_out,
            truncated,
        },
    })
}

fn run_scoped_observation(
    run_id: &str,
    observation: &PersistedAgentObservation,
) -> RunScopedAgentObservationV1 {
    RunScopedAgentObservationV1 {
        run_id: run_id.to_owned(),
        tick: observation.tick,
        agent_uid: observation.agent_uid,
        velocity_x: observation.velocity_x,
        velocity_y: observation.velocity_y,
        herbivore_tendency: observation.herbivore_tendency,
        trait_smell: observation.trait_smell,
        trait_sound: observation.trait_sound,
        trait_hearing: observation.trait_hearing,
        trait_eye: observation.trait_eye,
        trait_blood: observation.trait_blood,
    }
}

fn run_scoped_interaction(
    run_id: &str,
    interaction: &PersistedInteraction,
) -> RunScopedInteractionV1 {
    RunScopedInteractionV1 {
        run_id: run_id.to_owned(),
        tick: interaction.tick,
        seq: interaction.seq,
        kind: interaction.kind.clone(),
        actor: interaction.actor,
        target: interaction.target,
        magnitude: interaction.value,
    }
}

#[derive(Debug, Default)]
struct FeatureAccumulator {
    observations: u64,
    movement_sum: f64,
    herbivore_trait_sum: f64,
    sensing_trait_sum: f64,
    combat_events: u64,
    food_share_events: u64,
    offspring_edges: u64,
}

#[derive(Debug)]
struct EdgeAccumulator {
    event_count: u64,
    magnitude_sum: f64,
    first_tick: u64,
    last_tick: u64,
}

fn validate_row_run(
    expected: &str,
    found: &str,
    source_name: &'static str,
    index: usize,
) -> Result<(), PhenotypeExtractionError> {
    if found == expected {
        Ok(())
    } else {
        Err(PhenotypeExtractionError::CrossRunSource {
            source_name,
            index,
            expected: expected.to_owned(),
            found: found.to_owned(),
        })
    }
}

const fn require_finite(
    value: f64,
    field: &'static str,
    observation: &RunScopedAgentObservationV1,
) -> Result<f64, PhenotypeExtractionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PhenotypeExtractionError::NonFinite {
            field,
            agent_uid: observation.agent_uid,
            tick: observation.tick,
        })
    }
}

fn interaction_kind(
    interaction: &RunScopedInteractionV1,
) -> Result<InteractionEdgeKindV1, PhenotypeExtractionError> {
    match interaction.kind.as_str() {
        "combat" => Ok(InteractionEdgeKindV1::Combat),
        "food_share" => Ok(InteractionEdgeKindV1::FoodShare),
        _ => Err(PhenotypeExtractionError::UnsupportedInteractionKind {
            tick: interaction.tick,
            seq: interaction.seq,
            kind: interaction.kind.clone(),
        }),
    }
}

fn checked_increment(
    value: &mut u64,
    context: &'static str,
) -> Result<(), PhenotypeExtractionError> {
    *value = value
        .checked_add(1)
        .ok_or(PhenotypeExtractionError::CounterOverflow(context))?;
    Ok(())
}

fn canonical_json_digest<T: Serialize>(value: &T) -> Result<String, PhenotypeExtractionError> {
    let bytes = serde_json::to_vec(value)?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

/// Derive canonical finite feature rows and a directed interaction graph.
///
/// This function is pure: callers may use hand-audited fixtures, while
/// [`load_persisted_phenotype_ledger`] is the production storage adapter.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn extract_phenotype_interactions(
    ledger: &PhenotypeLedgerV1,
) -> Result<PhenotypeInteractionAnalysisV1, PhenotypeExtractionError> {
    ledger.window.validate()?;
    if ledger.schema_id != PHENOTYPE_FEATURE_SCHEMA_ID_V1 {
        return Err(PhenotypeExtractionError::SchemaIdMismatch {
            expected: PHENOTYPE_FEATURE_SCHEMA_ID_V1.to_owned(),
            found: ledger.schema_id.clone(),
        });
    }
    let expected_schema_digest = PHENOTYPE_FEATURE_SCHEMA_V1.digest()?;
    if ledger.schema_digest != expected_schema_digest {
        return Err(PhenotypeExtractionError::SchemaDigestMismatch {
            expected: expected_schema_digest,
            found: ledger.schema_digest.clone(),
        });
    }

    validate_row_run(
        &ledger.run_id,
        &ledger.interaction_capture.run_id,
        "interaction_capture",
        0,
    )?;
    let capture = &ledger.interaction_capture;
    let accounted = capture
        .persisted
        .checked_add(capture.sampled_out)
        .and_then(|value| value.checked_add(capture.truncated))
        .ok_or(PhenotypeExtractionError::CounterOverflow(
            "interaction capture",
        ))?;
    if capture.observed != accounted || capture.sampled_out != 0 || capture.truncated != 0 {
        return Err(PhenotypeExtractionError::IncompleteInteractionEvidence {
            observed: capture.observed,
            persisted: capture.persisted,
            sampled_out: capture.sampled_out,
            truncated: capture.truncated,
        });
    }
    let interaction_rows = u64::try_from(ledger.interactions.len())
        .map_err(|_| PhenotypeExtractionError::CounterOverflow("interaction row count"))?;
    if interaction_rows != capture.persisted {
        return Err(PhenotypeExtractionError::InteractionCountMismatch {
            rows: ledger.interactions.len(),
            persisted: capture.persisted,
        });
    }

    let mut arrivals = ledger.arrivals.clone();
    arrivals.sort_by_key(|arrival| (arrival.tick, arrival.agent_uid));
    let mut known_agents = BTreeSet::new();
    for (index, arrival) in arrivals.iter().enumerate() {
        validate_row_run(&ledger.run_id, &arrival.run_id, "arrival", index)?;
        if arrival.tick >= ledger.window.end_tick {
            return Err(PhenotypeExtractionError::TickOutsideWindow {
                source_name: "arrival",
                tick: arrival.tick,
                start_tick: 0,
                end_tick: ledger.window.end_tick,
            });
        }
        if !known_agents.insert(arrival.agent_uid) {
            return Err(PhenotypeExtractionError::DuplicateArrival {
                agent_uid: arrival.agent_uid,
            });
        }
    }

    let mut observations = ledger.observations.clone();
    observations.sort_by_key(|observation| (observation.agent_uid, observation.tick));
    let mut previous_observation = None;
    let mut feature_accumulators = BTreeMap::<AgentUid, FeatureAccumulator>::new();
    for (index, observation) in observations.iter().enumerate() {
        validate_row_run(&ledger.run_id, &observation.run_id, "observation", index)?;
        if !ledger.window.contains(observation.tick) {
            return Err(PhenotypeExtractionError::TickOutsideWindow {
                source_name: "observation",
                tick: observation.tick,
                start_tick: ledger.window.start_tick,
                end_tick: ledger.window.end_tick,
            });
        }
        if previous_observation == Some((observation.agent_uid, observation.tick)) {
            return Err(PhenotypeExtractionError::DuplicateObservation {
                agent_uid: observation.agent_uid,
                tick: observation.tick,
            });
        }
        previous_observation = Some((observation.agent_uid, observation.tick));
        if !known_agents.contains(&observation.agent_uid) {
            return Err(PhenotypeExtractionError::MissingAgentIdentity {
                source_name: "observation",
                agent_uid: observation.agent_uid,
            });
        }

        let velocity_x = require_finite(observation.velocity_x, "velocity_x", observation)?;
        let velocity_y = require_finite(observation.velocity_y, "velocity_y", observation)?;
        let movement = velocity_x.hypot(velocity_y);
        let herbivore = require_finite(
            observation.herbivore_tendency,
            "herbivore_tendency",
            observation,
        )?;
        let sensing = [
            ("trait_smell", observation.trait_smell),
            ("trait_sound", observation.trait_sound),
            ("trait_hearing", observation.trait_hearing),
            ("trait_eye", observation.trait_eye),
            ("trait_blood", observation.trait_blood),
        ]
        .into_iter()
        .try_fold(0.0, |sum, (field, value)| {
            require_finite(value, field, observation).map(|value| sum + value)
        })? / 5.0;
        if !movement.is_finite() || !sensing.is_finite() {
            return Err(PhenotypeExtractionError::NonFinite {
                field: "derived_observation",
                agent_uid: observation.agent_uid,
                tick: observation.tick,
            });
        }
        let accumulator = feature_accumulators
            .entry(observation.agent_uid)
            .or_default();
        checked_increment(&mut accumulator.observations, "observation count")?;
        accumulator.movement_sum += movement;
        accumulator.herbivore_trait_sum += herbivore;
        accumulator.sensing_trait_sum += sensing;
    }
    if feature_accumulators.is_empty() {
        return Err(PhenotypeExtractionError::InsufficientWindow {
            start_tick: ledger.window.start_tick,
            end_tick: ledger.window.end_tick,
        });
    }

    let mut interactions = ledger.interactions.clone();
    interactions.sort_by_key(|interaction| (interaction.tick, interaction.seq));
    let mut previous_interaction = None;
    let mut graph_edges =
        BTreeMap::<(AgentUid, AgentUid, InteractionEdgeKindV1), EdgeAccumulator>::new();
    for (index, interaction) in interactions.iter().enumerate() {
        validate_row_run(&ledger.run_id, &interaction.run_id, "interaction", index)?;
        if !ledger.window.contains(interaction.tick) {
            return Err(PhenotypeExtractionError::TickOutsideWindow {
                source_name: "interaction",
                tick: interaction.tick,
                start_tick: ledger.window.start_tick,
                end_tick: ledger.window.end_tick,
            });
        }
        if previous_interaction == Some((interaction.tick, interaction.seq)) {
            return Err(PhenotypeExtractionError::DuplicateInteraction {
                tick: interaction.tick,
                seq: interaction.seq,
            });
        }
        previous_interaction = Some((interaction.tick, interaction.seq));
        if interaction.actor == interaction.target {
            return Err(PhenotypeExtractionError::SelfInteraction {
                tick: interaction.tick,
                seq: interaction.seq,
                agent_uid: interaction.actor,
            });
        }
        for (source_name, agent_uid) in [
            ("interaction.actor", interaction.actor),
            ("interaction.target", interaction.target),
        ] {
            if !known_agents.contains(&agent_uid) {
                return Err(PhenotypeExtractionError::MissingAgentIdentity {
                    source_name,
                    agent_uid,
                });
            }
        }
        let magnitude = interaction
            .magnitude
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or(PhenotypeExtractionError::InvalidInteractionMagnitude {
                tick: interaction.tick,
                seq: interaction.seq,
            })?;
        let kind = interaction_kind(interaction)?;
        if let Some(accumulator) = feature_accumulators.get_mut(&interaction.actor) {
            match kind {
                InteractionEdgeKindV1::Combat => {
                    checked_increment(&mut accumulator.combat_events, "combat event count")?;
                }
                InteractionEdgeKindV1::FoodShare => {
                    checked_increment(
                        &mut accumulator.food_share_events,
                        "food-share event count",
                    )?;
                }
            }
        }
        let edge = graph_edges
            .entry((interaction.actor, interaction.target, kind))
            .or_insert(EdgeAccumulator {
                event_count: 0,
                magnitude_sum: 0.0,
                first_tick: interaction.tick,
                last_tick: interaction.tick,
            });
        checked_increment(&mut edge.event_count, "graph edge event count")?;
        edge.magnitude_sum += magnitude;
        if !edge.magnitude_sum.is_finite() {
            return Err(PhenotypeExtractionError::InvalidInteractionMagnitude {
                tick: interaction.tick,
                seq: interaction.seq,
            });
        }
        edge.first_tick = edge.first_tick.min(interaction.tick);
        edge.last_tick = edge.last_tick.max(interaction.tick);
    }

    for arrival in arrivals
        .iter()
        .filter(|arrival| ledger.window.contains(arrival.tick))
    {
        let mut parents = BTreeSet::new();
        parents.extend(arrival.parent_a);
        parents.extend(arrival.parent_b);
        for parent in parents {
            if !known_agents.contains(&parent) {
                return Err(PhenotypeExtractionError::MissingAgentIdentity {
                    source_name: "arrival.parent",
                    agent_uid: parent,
                });
            }
            if let Some(accumulator) = feature_accumulators.get_mut(&parent) {
                checked_increment(&mut accumulator.offspring_edges, "offspring edge count")?;
            }
        }
    }

    let window_ticks = ledger.window.duration() as f64;
    let mut features = Vec::with_capacity(feature_accumulators.len());
    for (agent_uid, accumulator) in feature_accumulators {
        let observations = accumulator.observations as f64;
        let values = [
            accumulator.movement_sum / observations,
            accumulator.herbivore_trait_sum / observations,
            accumulator.sensing_trait_sum / observations,
            accumulator.combat_events as f64 / window_ticks,
            accumulator.food_share_events as f64 / window_ticks,
            accumulator.offspring_edges as f64 / window_ticks,
        ];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PhenotypeExtractionError::NonFinite {
                field: "feature_vector",
                agent_uid,
                tick: ledger.window.end_tick - 1,
            });
        }
        features.push(PhenotypeFeatureRowV1 {
            run_id: ledger.run_id.clone(),
            agent_uid,
            observed_tick_count: accumulator.observations,
            values,
        });
    }

    let edges = graph_edges
        .into_iter()
        .map(
            |((actor, target, kind), accumulator)| DirectedInteractionEdgeV1 {
                actor,
                target,
                kind,
                event_count: accumulator.event_count,
                magnitude_sum: accumulator.magnitude_sum,
                first_tick: accumulator.first_tick,
                last_tick: accumulator.last_tick,
            },
        )
        .collect::<Vec<_>>();
    let nodes = known_agents.into_iter().collect::<Vec<_>>();
    let graph_capture = ledger.interaction_capture.clone();
    let graph_digest = canonical_json_digest(&(
        INTERACTION_GRAPH_SCHEMA_ID_V1,
        &ledger.run_id,
        ledger.window,
        &graph_capture,
        &nodes,
        &edges,
    ))?;
    let interaction_graph = DirectedInteractionGraphV1 {
        schema_id: INTERACTION_GRAPH_SCHEMA_ID_V1,
        run_id: ledger.run_id.clone(),
        window: ledger.window,
        capture: graph_capture,
        nodes,
        edges,
        canonical_digest: graph_digest,
    };
    let canonical_digest = canonical_json_digest(&(
        PHENOTYPE_FEATURE_SCHEMA_ID_V1,
        &ledger.schema_digest,
        &ledger.config_digest,
        &ledger.run_id,
        ledger.window,
        &features,
        &interaction_graph,
    ))?;

    Ok(PhenotypeInteractionAnalysisV1 {
        schema: PHENOTYPE_FEATURE_SCHEMA_V1,
        schema_digest: ledger.schema_digest.clone(),
        config_digest: ledger.config_digest.clone(),
        run_id: ledger.run_id.clone(),
        window: ledger.window,
        features,
        interaction_graph,
        canonical_digest,
    })
}

/// Load and extract canonical phenotype/interaction analysis from a finished run.
pub fn analyze_persisted_phenotypes(
    reader: &StorageReader,
) -> Result<PhenotypeInteractionAnalysisV1, AnalyticsError> {
    let ledger = load_persisted_phenotype_ledger(reader)?;
    Ok(extract_phenotype_interactions(&ledger)?)
}

/// Single-feature comparison between two cohorts with effect size and bootstrap uncertainty.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct FeatureCohortComparison {
    /// Stable axis name.
    pub feature_name: &'static str,
    /// Physical unit.
    pub unit: &'static str,
    /// Mean value for cohort A.
    pub mean_a: f64,
    /// Mean value for cohort B.
    pub mean_b: f64,
    /// Standard deviation for cohort A.
    pub std_dev_a: f64,
    /// Standard deviation for cohort B.
    pub std_dev_b: f64,
    /// Cohen's d standardized mean difference (B minus A).
    pub cohens_d: f64,
    /// Hedges' g small-sample-corrected effect size.
    pub hedges_g: f64,
    /// Cliff's delta non-parametric effect size.
    pub cliffs_delta: f64,
    /// 95% bootstrap confidence interval of the mean difference (B minus A).
    pub mean_diff_ci_95: Option<[f64; 2]>,
    /// Two-sided permutation test p-value for the mean difference.
    pub permutation_p_value: Option<f64>,
}

/// Comprehensive statistical comparison between two cohorts of phenotypes (bd-2z0.11.2).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PhenotypeCohortComparisonReport {
    /// Label for cohort A.
    pub cohort_a_name: String,
    /// Label for cohort B.
    pub cohort_b_name: String,
    /// Number of agents in cohort A.
    pub sample_size_a: usize,
    /// Number of agents in cohort B.
    pub sample_size_b: usize,
    /// Per-axis statistical comparisons with effect sizes and uncertainty.
    pub feature_comparisons: Vec<FeatureCohortComparison>,
    /// Multivariate Mahalanobis distance and covariance status.
    pub multivariate_cluster_comparison: scriptbots_core::species::PhenotypeClusterComparison,
}

/// Parent-to-offspring phenotype shift along canonical axes (bd-2z0.11.2).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct LineagePhenotypeShift {
    /// Parent agent identity.
    pub parent_uid: AgentUid,
    /// Offspring agent identity.
    pub child_uid: AgentUid,
    /// Offspring feature value minus parent feature value along each canonical axis.
    pub deltas: [f64; PHENOTYPE_AXIS_COUNT_V1],
}

/// Lineage phenotype shift summary across a population.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct LineagePhenotypeShiftSummary {
    /// Number of parent-offspring pairs observed.
    pub pair_count: usize,
    /// Mean feature shifts (child minus parent).
    pub mean_deltas: [f64; PHENOTYPE_AXIS_COUNT_V1],
    /// Standard deviation of feature shifts.
    pub std_dev_deltas: [f64; PHENOTYPE_AXIS_COUNT_V1],
}

/// Compares two phenotype cohorts across canonical axes with effect sizes and bootstrap uncertainty (bd-2z0.11.2).
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
pub fn compare_phenotype_cohorts(
    cohort_a_name: &str,
    cohort_a: &[PhenotypeFeatureRowV1],
    cohort_b_name: &str,
    cohort_b: &[PhenotypeFeatureRowV1],
    seed: u64,
) -> Result<PhenotypeCohortComparisonReport, stats::StatsError> {
    let mut feature_comparisons = Vec::with_capacity(PHENOTYPE_AXIS_COUNT_V1);

    let vectors_a: Vec<scriptbots_core::species::AgentPhenotypeVector> = cohort_a
        .iter()
        .map(PhenotypeFeatureRowV1::to_agent_phenotype_vector)
        .collect();
    let vectors_b: Vec<scriptbots_core::species::AgentPhenotypeVector> = cohort_b
        .iter()
        .map(PhenotypeFeatureRowV1::to_agent_phenotype_vector)
        .collect();

    let multivariate_cluster_comparison = scriptbots_core::species::compare_phenotype_clusters(
        cohort_a_name,
        &vectors_a,
        cohort_b_name,
        &vectors_b,
    );

    for axis_idx in 0..PHENOTYPE_AXIS_COUNT_V1 {
        let axis = &PHENOTYPE_FEATURE_SCHEMA_V1.axes[axis_idx];
        let values_a: Vec<f64> = cohort_a.iter().map(|r| r.values[axis_idx]).collect();
        let values_b: Vec<f64> = cohort_b.iter().map(|r| r.values[axis_idx]).collect();

        if values_a.is_empty() || values_b.is_empty() {
            feature_comparisons.push(FeatureCohortComparison {
                feature_name: axis.id,
                unit: axis.unit,
                mean_a: if values_a.is_empty() {
                    0.0
                } else {
                    stats::mean(&values_a)?
                },
                mean_b: if values_b.is_empty() {
                    0.0
                } else {
                    stats::mean(&values_b)?
                },
                std_dev_a: if values_a.is_empty() {
                    0.0
                } else {
                    stats::std_dev(&values_a)?
                },
                std_dev_b: if values_b.is_empty() {
                    0.0
                } else {
                    stats::std_dev(&values_b)?
                },
                cohens_d: 0.0,
                hedges_g: 0.0,
                cliffs_delta: 0.0,
                mean_diff_ci_95: None,
                permutation_p_value: None,
            });
            continue;
        }

        let mean_a = stats::mean(&values_a)?;
        let mean_b = stats::mean(&values_b)?;
        let std_dev_a = stats::std_dev(&values_a)?;
        let std_dev_b = stats::std_dev(&values_b)?;
        let cohens_d = stats::cohens_d(&values_a, &values_b)?;
        let hedges_g = stats::hedges_g(&values_a, &values_b)?;
        let cliffs_delta = stats::cliffs_delta(&values_a, &values_b)?;

        // Resampling with deterministic seed offset by axis index
        let axis_seed = seed.wrapping_add((axis_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let ci =
            stats::bootstrap_mean_difference_ci(&values_a, &values_b, 1_000, 0.95, axis_seed).ok();
        let mean_diff_ci_95 = ci.map(|c| [c.lower, c.upper]);

        let perm = stats::permutation_test_mean_difference(
            &values_a,
            &values_b,
            1_000,
            axis_seed.wrapping_add(1),
        )
        .ok();
        let permutation_p_value = perm.map(|p| p.p_value);

        feature_comparisons.push(FeatureCohortComparison {
            feature_name: axis.id,
            unit: axis.unit,
            mean_a,
            mean_b,
            std_dev_a,
            std_dev_b,
            cohens_d,
            hedges_g,
            cliffs_delta,
            mean_diff_ci_95,
            permutation_p_value,
        });
    }

    Ok(PhenotypeCohortComparisonReport {
        cohort_a_name: cohort_a_name.to_owned(),
        cohort_b_name: cohort_b_name.to_owned(),
        sample_size_a: cohort_a.len(),
        sample_size_b: cohort_b.len(),
        feature_comparisons,
        multivariate_cluster_comparison,
    })
}

/// Clusters a cohort of phenotype feature rows into species using the canonical segmentation engine (bd-2z0.11.2, bd-16g.3.6).
#[must_use]
pub fn cluster_cohort_species(
    cohort: &[PhenotypeFeatureRowV1],
    params: &scriptbots_core::species::SpeciesParams,
    previous: &scriptbots_core::species::SpeciesTable,
    tick: Tick,
) -> (
    scriptbots_core::species::SpeciesTable,
    scriptbots_core::species::SegmentReport,
) {
    let samples: Vec<(AgentUid, Vec<f32>)> = cohort
        .iter()
        .map(|r| {
            (
                r.agent_uid,
                r.to_agent_phenotype_vector().features().to_vec(),
            )
        })
        .collect();
    scriptbots_core::species::segment_species(tick, &samples, previous, params)
}

/// Derives the core [`scriptbots_core::species::PhenotypeAnalysisReport`] across cohorts (bd-2z0.11.2).
#[must_use]
pub fn compute_core_phenotype_analysis(
    run_id: &str,
    tick: Tick,
    cohorts: &[(&str, &[PhenotypeFeatureRowV1])],
) -> scriptbots_core::species::PhenotypeAnalysisReport {
    let mut all_vectors = Vec::new();
    let converted_cohorts: Vec<(&str, Vec<scriptbots_core::species::AgentPhenotypeVector>)> =
        cohorts
            .iter()
            .map(|(name, rows)| {
                let vecs: Vec<scriptbots_core::species::AgentPhenotypeVector> = rows
                    .iter()
                    .map(PhenotypeFeatureRowV1::to_agent_phenotype_vector)
                    .collect();
                all_vectors.extend(vecs.clone());
                (*name, vecs)
            })
            .collect();

    let cohort_refs: Vec<(&str, &[scriptbots_core::species::AgentPhenotypeVector])> =
        converted_cohorts
            .iter()
            .map(|(name, vecs)| (*name, vecs.as_slice()))
            .collect();

    scriptbots_core::species::compute_phenotype_analysis(run_id, tick, &all_vectors, &cohort_refs)
}

/// Measures parent-to-offspring phenotype shifts without causal overclaim (bd-2z0.11.2).
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn compute_lineage_phenotype_shifts(
    features: &[PhenotypeFeatureRowV1],
    arrivals: &[RunScopedArrivalV1],
) -> (Vec<LineagePhenotypeShift>, LineagePhenotypeShiftSummary) {
    let feature_map: BTreeMap<AgentUid, &[f64; PHENOTYPE_AXIS_COUNT_V1]> =
        features.iter().map(|f| (f.agent_uid, &f.values)).collect();

    let mut shifts = Vec::new();

    for arrival in arrivals {
        let Some(&child_vals) = feature_map.get(&arrival.agent_uid) else {
            continue;
        };

        for parent_uid in [arrival.parent_a, arrival.parent_b].into_iter().flatten() {
            if let Some(&parent_vals) = feature_map.get(&parent_uid) {
                let mut deltas = [0.0; PHENOTYPE_AXIS_COUNT_V1];
                for i in 0..PHENOTYPE_AXIS_COUNT_V1 {
                    deltas[i] = child_vals[i] - parent_vals[i];
                }
                shifts.push(LineagePhenotypeShift {
                    parent_uid,
                    child_uid: arrival.agent_uid,
                    deltas,
                });
            }
        }
    }

    let pair_count = shifts.len();
    let mut mean_deltas = [0.0; PHENOTYPE_AXIS_COUNT_V1];
    let mut std_dev_deltas = [0.0; PHENOTYPE_AXIS_COUNT_V1];

    if pair_count > 0 {
        for i in 0..PHENOTYPE_AXIS_COUNT_V1 {
            let sum: f64 = shifts.iter().map(|s| s.deltas[i]).sum();
            mean_deltas[i] = sum / pair_count as f64;
            let sq_diff: f64 = shifts
                .iter()
                .map(|s| (s.deltas[i] - mean_deltas[i]).powi(2))
                .sum();
            std_dev_deltas[i] = (sq_diff / pair_count as f64).sqrt();
        }
    }

    let summary = LineagePhenotypeShiftSummary {
        pair_count,
        mean_deltas,
        std_dev_deltas,
    };

    (shifts, summary)
}

/// String-keyed report parameters with typed accessors.
#[derive(Debug, Default, Clone)]
pub struct ReportParams(BTreeMap<String, String>);

impl ReportParams {
    /// Reject misspelled or unsupported options before choosing a scientific population.
    pub fn validate_keys(&self, allowed: &[&str]) -> Result<(), AnalyticsError> {
        for key in self.0.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(AnalyticsError::BadParam {
                    name: key.clone(),
                    reason: format!(
                        "unsupported parameter; expected one of {}",
                        allowed.join(", ")
                    ),
                });
            }
        }
        Ok(())
    }

    /// Builds parameters from `key=value` pairs, rejecting malformed input.
    pub fn from_pairs<I: IntoIterator<Item = String>>(pairs: I) -> Result<Self, AnalyticsError> {
        let mut map = BTreeMap::new();
        for pair in pairs {
            let Some((k, v)) = pair.split_once('=') else {
                return Err(AnalyticsError::BadParam {
                    name: pair,
                    reason: "expected key=value".into(),
                });
            };
            let key = k.trim();
            if key.is_empty() {
                return Err(AnalyticsError::BadParam {
                    name: pair,
                    reason: "parameter name must not be empty".into(),
                });
            }
            if map.insert(key.to_owned(), v.trim().to_owned()).is_some() {
                return Err(AnalyticsError::BadParam {
                    name: key.to_owned(),
                    reason: "parameter was supplied more than once".into(),
                });
            }
        }
        Ok(Self(map))
    }

    /// Raw string lookup.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    /// Parses an optional `usize` parameter.
    pub fn get_usize(&self, key: &str) -> Result<Option<usize>, AnalyticsError> {
        self.get(key)
            .map(|raw| {
                raw.parse::<usize>().map_err(|e| AnalyticsError::BadParam {
                    name: key.to_owned(),
                    reason: e.to_string(),
                })
            })
            .transpose()
    }

    /// Parses an optional `u64` parameter.
    pub fn get_u64(&self, key: &str) -> Result<Option<u64>, AnalyticsError> {
        self.get(key)
            .map(|raw| {
                raw.parse::<u64>().map_err(|e| AnalyticsError::BadParam {
                    name: key.to_owned(),
                    reason: e.to_string(),
                })
            })
            .transpose()
    }

    /// Parses an optional `f64` parameter.
    pub fn get_f64(&self, key: &str) -> Result<Option<f64>, AnalyticsError> {
        self.get(key)
            .map(|raw| {
                raw.parse::<f64>().map_err(|e| AnalyticsError::BadParam {
                    name: key.to_owned(),
                    reason: e.to_string(),
                })
            })
            .transpose()
    }

    /// Iterates the raw pairs (stable order) for logging.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }
}

/// A finished report: stable machine payload plus human-readable markdown.
#[derive(Debug, Serialize)]
pub struct ReportOutput {
    /// Machine payload schema version ([`REPORT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Registered report name.
    pub report: String,
    /// Database path the report ran against (provenance).
    pub db_path: String,
    /// Database paths actually read by the report, protected during output publication.
    #[serde(skip)]
    pub input_databases: Vec<PathBuf>,
    /// Observed cohort specification, when this report read one.
    #[serde(skip)]
    pub input_spec: Option<PathBuf>,
    /// Latest tick present in the database when the report ran, if any.
    pub latest_tick: Option<u64>,
    /// Number of primary rows rendered by this report.
    pub row_count: usize,
    /// Machine-readable payload (stable per `schema_version`).
    pub machine: serde_json::Value,
    /// Human-readable markdown rendering of the same content.
    #[serde(skip)]
    pub human_md: String,
}

/// A single offline report over a finished run database.
pub trait Report {
    /// Stable registry name (kebab-case).
    fn name(&self) -> &'static str;
    /// One-line description shown by `sb-analyze list`.
    fn description(&self) -> &'static str;
    /// Executes the report read-only.
    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError>;
}

/// Registry of available reports.
pub struct Registry {
    reports: Vec<Box<dyn Report>>,
}

impl Registry {
    /// Builds the built-in registry.
    ///
    /// Franken-adapter reports (fsci/fnx/frankenpandas) register here as
    /// their beads land (bd-2z0.11.6/.7/.8).
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            reports: vec![
                Box::new(RunSummary),
                Box::new(NarrativeTimeline),
                Box::new(NarrativeReconstruct),
                Box::new(ReplayTimeline),
                Box::new(MetricSummary),
                Box::new(MetricChangepoints),
                Box::new(RunComparison),
                Box::new(MetricDistribution),
                Box::new(PhenotypeInteractions),
                Box::new(lineage::LineageFitness),
                Box::new(graphs::LineageStructure),
                Box::new(graphs::DynastyCommunities),
                Box::new(graphs::InteractionCentrality),
                Box::new(narrative_validate::NarrativeValidate),
                Box::new(receiver_response::ReceiverHearingResponse),
                Box::new(resource_episodes::ResourceEpisodes),
            ],
        }
    }

    /// Lists `(name, description)` pairs in registration order.
    #[must_use]
    pub fn list(&self) -> Vec<(&'static str, &'static str)> {
        self.reports
            .iter()
            .map(|r| (r.name(), r.description()))
            .collect()
    }

    /// Runs a report by name with framework-level tracing.
    pub fn run(
        &self,
        name: &str,
        cx: &ReaderCtx,
        params: &ReportParams,
    ) -> Result<ReportOutput, AnalyticsError> {
        let report = self
            .reports
            .iter()
            .find(|r| r.name() == name)
            .ok_or_else(|| AnalyticsError::UnknownReport(name.to_owned()))?;
        let span = tracing::info_span!("report", name = %name, db = %cx.db_path);
        let _guard = span.enter();
        for (k, v) in params.iter() {
            tracing::debug!(param = %k, value = %v, "report parameter");
        }
        let started = Instant::now();
        tracing::info!("report started");
        let result = report.run(cx, params);
        match &result {
            Ok(out) => tracing::info!(
                elapsed_ms = elapsed_millis(&started),
                latest_tick = ?out.latest_tick,
                rows = out.row_count,
                "report completed"
            ),
            Err(err) => tracing::error!(
                elapsed_ms = elapsed_millis(&started),
                error = %err,
                "report failed"
            ),
        }
        result
    }
}

fn elapsed_millis(started: &Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn log_report_stage(stage: &'static str, started: &Instant, rows: usize) {
    tracing::debug!(
        stage,
        elapsed_ms = elapsed_millis(started),
        rows,
        "report stage completed"
    );
}

/// `metric-summary`: a per-metric distribution summary over a finished run.
///
/// This is the first report to put the native [`stats`] module (bd-2z0.11.6) to work on real
/// persisted data: for every metric present in the newest bounded SQL page, it reports n, mean,
/// standard deviation, the 5/50/95 quantiles, min/max, and the coefficient of variation — the
/// foundation of the `distribution-report` (bd-2z0.11.6 item 2). Distribution FITTING (the
/// candidate normal/lognormal/gamma fits + KS test) is the piece where `fsci`'s distribution zoo
/// would earn its keep and is left for the adapter decision (bd-2z0.11.3); the summary itself
/// needs nothing beyond the native estimators.
struct MetricSummary;

/// Exact scientific population and observed row window behind a scalar report.
#[derive(Debug, Serialize)]
struct ScientificSource {
    run_id: RunId,
    island_id: u32,
    explicit_island_selection: bool,
    row_limit: usize,
    row_count: usize,
    first_tick: Option<u64>,
    last_tick: Option<u64>,
    truncated: bool,
}

fn report_island_selection(
    params: &ReportParams,
    name: &str,
) -> Result<Option<IslandId>, AnalyticsError> {
    params
        .get(name)
        .map(|raw| {
            if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(AnalyticsError::BadParam {
                    name: name.to_owned(),
                    reason: "expected an unsigned decimal island ID".to_owned(),
                });
            }
            raw.parse::<u32>()
                .map(IslandId)
                .map_err(|error| AnalyticsError::BadParam {
                    name: name.to_owned(),
                    reason: error.to_string(),
                })
        })
        .transpose()
}

/// Recorded population and observation horizon used by every lineage report and export.
///
/// Agent UIDs are local to one island. This source describes a complete retained
/// arrival/death ledger for that island, not a union of independent populations
/// or a reconstructed migratory pedigree. The storage reader refuses migrations
/// whose departures and cross-island parentage cannot be represented by that ledger.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LineageSourceV1 {
    /// Versioned provenance contract.
    pub schema: String,
    /// Selected recorded run.
    pub run_id: RunId,
    /// Island whose local agent identities form this genealogy.
    pub island_id: u32,
    /// Whether the caller explicitly supplied an island selector.
    pub explicit_island_selection: bool,
    /// Digest of the retained manifest, not a claim of replay verification.
    pub manifest_digest: String,
    /// Last observation in the selected island's tick/lifecycle records.
    pub latest_tick: u64,
    /// Complete retained arrival count, including seeded and injected founders.
    pub birth_rows: usize,
    /// Complete retained death count.
    pub death_rows: usize,
    /// Identity namespace used by node keys and founder/agent UIDs.
    pub identity_scope: String,
}

/// Load one finished island's complete ancestry and its shared report provenance.
///
/// Callers validate their full parameter set before invoking this helper. The
/// finished reader holds the source lease throughout all manifest and ledger reads.
pub fn load_lineage_input(
    cx: &ReaderCtx,
    params: &ReportParams,
) -> Result<(PersistedAncestryLedger, LineageSourceV1), AnalyticsError> {
    let island = report_island_selection(params, "island_id")?;
    let ledger = cx.reader.load_ancestry_ledger(island)?;
    let source = LineageSourceV1 {
        schema: "scriptbots.lineage-source.v1".to_owned(),
        run_id: ledger.run_id,
        island_id: ledger.island_id.0,
        explicit_island_selection: island.is_some(),
        manifest_digest: cx.reader.run_manifest()?.manifest_digest()?,
        latest_tick: ledger.latest_tick,
        birth_rows: ledger.births.len(),
        death_rows: ledger.deaths.len(),
        identity_scope: "island_local_agent_uid".to_owned(),
    };
    Ok((ledger, source))
}

/// Explain the common lineage identity and observation scope in a human report.
#[must_use]
pub fn render_lineage_source_md(source: &LineageSourceV1) -> String {
    let selection = if source.explicit_island_selection {
        "explicitly selected"
    } else {
        "verified island-zero run"
    };
    format!(
        "Run `{}`, island **{}** ({selection}). Complete retained ancestry: **{} arrivals**, **{} deaths**; latest observed tick **{}**.\n\n\
         Agent and founder UIDs belong to this island. Migration involving this island, or applied migration without sufficient island attribution, is refused because this ledger cannot establish cross-island parentage or departure-adjusted survival.\n\n\
         Recorded manifest digest: `{}`. This identifies the recorded inputs; it does not certify replay equivalence.\n\n",
        source.run_id, source.island_id, source.birth_rows, source.death_rows,
        source.latest_tick, source.manifest_digest,
    )
}

fn report_metric_page(
    cx: &ReaderCtx,
    params: &ReportParams,
) -> Result<(Vec<PersistedMetric>, ScientificSource), AnalyticsError> {
    let island = report_island_selection(params, "island_id")?;
    let page = cx
        .reader
        .recent_metric_page(METRIC_SUMMARY_ROW_LIMIT, island)?;
    let source = ScientificSource {
        run_id: page.run_id,
        island_id: page.island_id.0,
        explicit_island_selection: island.is_some(),
        row_limit: page.row_limit,
        row_count: page.readings.len(),
        first_tick: page.readings.first().map(|row| row.tick),
        last_tick: page.readings.last().map(|row| row.tick),
        truncated: page.truncated,
    };
    Ok((page.readings, source))
}

fn render_metric_source(md: &mut String, source: &ScientificSource) {
    let selection = if source.explicit_island_selection {
        "explicitly selected"
    } else {
        "verified island-zero run"
    };
    let _ = writeln!(
        md,
        "Run `{}`, island **{}** ({selection}). {} recorded metric rows; row limit {}.\n",
        source.run_id, source.island_id, source.row_count, source.row_limit,
    );
    if let (Some(first), Some(last)) = (source.first_tick, source.last_tick) {
        let _ = writeln!(md, "Observed metric ticks: **{first}–{last}**.\n");
    }
    if source.truncated {
        let _ = writeln!(
            md,
            "> Older metric rows were omitted; the first included tick may be partial.\n"
        );
    }
}

#[derive(Debug, Serialize)]
struct MetricSummaryMachine {
    source: ScientificSource,
    metrics: Vec<MetricSummaryRow>,
}

#[derive(Debug, Serialize)]
struct MetricSummaryRow {
    name: String,
    n: usize,
    mean: f64,
    std_dev: f64,
    min: f64,
    q05: f64,
    median: f64,
    q95: f64,
    max: f64,
    /// `std_dev / |mean|` — a scale-free measure of spread. `None` when the mean is within
    /// `f64::EPSILON` of zero, where the ratio is meaningless rather than merely large.
    coefficient_of_variation: Option<f64>,
}

impl Report for MetricSummary {
    fn name(&self) -> &'static str {
        "metric-summary"
    }

    fn description(&self) -> &'static str {
        "Per-metric distribution summary over the newest bounded row page of a finished run"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&["island_id"])?;
        let read_started = Instant::now();
        let (readings, source) = report_metric_page(cx, params)?;
        log_report_stage("read", &read_started, readings.len());

        let render_started = Instant::now();
        // Group values by metric name. BTreeMap keeps the output in a stable, name-sorted order so
        // two runs of the report over the same data render identically — a report whose row order
        // wobbled could not be diffed across runs.
        let mut by_metric: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for PersistedMetric { name, value, .. } in readings {
            by_metric.entry(name).or_default().push(value);
        }

        let mut rows = Vec::with_capacity(by_metric.len());
        for (name, values) in by_metric {
            // A metric with non-finite values is a real problem worth surfacing, but the stats
            // functions already reject it; map that to a report-level error rather than a panic.
            let mean = stats::mean(&values).map_err(|error| metric_stats_error(&error))?;
            let std_dev = stats::std_dev(&values).map_err(|error| metric_stats_error(&error))?;
            let q05 = stats::quantile(&values, 0.05).map_err(|error| metric_stats_error(&error))?;
            let median =
                stats::quantile(&values, 0.50).map_err(|error| metric_stats_error(&error))?;
            let q95 = stats::quantile(&values, 0.95).map_err(|error| metric_stats_error(&error))?;
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let coefficient_of_variation =
                (mean.abs() > f64::EPSILON).then(|| std_dev / mean.abs());
            rows.push(MetricSummaryRow {
                name,
                n: values.len(),
                mean,
                std_dev,
                min,
                q05,
                median,
                q95,
                max,
                coefficient_of_variation,
            });
        }

        let machine = MetricSummaryMachine {
            source,
            metrics: rows,
        };

        let mut md = String::new();
        let _ = writeln!(md, "# Metric summary\n");
        render_metric_source(&mut md, &machine.source);
        if machine.metrics.is_empty() {
            let _ = writeln!(md, "_No metrics persisted in the selected island._");
        } else {
            let _ = writeln!(
                md,
                "| metric | n | mean | sd | min | p05 | median | p95 | max | CV |"
            );
            let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|");
            for row in &machine.metrics {
                let _ = writeln!(
                    md,
                    "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} |",
                    row.name,
                    row.n,
                    row.mean,
                    row.std_dev,
                    row.min,
                    row.q05,
                    row.median,
                    row.q95,
                    row.max,
                    row.coefficient_of_variation
                        .map_or_else(|| "-".to_owned(), |cv| format!("{cv:.4}")),
                );
            }
        }

        let output = base_output(
            self.name(),
            cx,
            machine.metrics.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

/// Map a statistics error to a report error. The stats module only errors on genuinely bad data
/// (empty or non-finite), which for persisted metrics means the run wrote something impossible —
/// a report-level failure, not a panic.
fn metric_stats_error(error: &crate::stats::StatsError) -> AnalyticsError {
    AnalyticsError::Storage(StorageError::InvalidData {
        context: "analytics.metric_summary",
        reason: error.to_string(),
    })
}

/// `metric-changepoints`: locate prominent shifts and report exploratory block inference.
///
/// The largest shift is selected from the same series used for its interval and
/// p-value. Temporal blocks preserve local dependence, but neither resampling nor
/// Benjamini-Hochberg corrects for that selection. The report records the actual
/// procedures and their assumptions instead of certifying a selected split as real.
struct MetricChangepoints;

#[derive(Debug, Serialize)]
struct ChangepointsMachine {
    source: ScientificSource,
    /// Analysis window (recorded samples on each side of the selected shift).
    window: usize,
    /// Nominal Benjamini-Hochberg threshold across the selected metrics.
    fdr: f64,
    /// Actual inference procedures, controls and assumptions.
    inference: certify::CertificationMethod,
    /// Metrics whose series was long enough to admit a change-point.
    metrics_examined: usize,
    /// Selected metrics crossing the nominal Benjamini-Hochberg threshold.
    significant: usize,
    /// True when the bounded metric read hit its cap and excluded earlier history.
    truncated: bool,
    changepoints: Vec<ChangepointRow>,
}

#[derive(Debug, Serialize)]
struct ChangepointRow {
    metric: String,
    /// The tick at which the selected new regime begins.
    change_tick: u64,
    /// Difference between the means of the full segments on each side of the split.
    shift: f64,
    before_mean: f64,
    after_mean: f64,
    /// Difference between the two fixed windows used for the confidence interval.
    window_shift: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
    cohens_d: f64,
    cliffs_delta: f64,
    /// Nominal BH decision; does not correct for selecting the largest shift.
    significant_fdr: bool,
}

struct ChangepointCandidate {
    metric: String,
    change_tick: u64,
    shift: f64,
    before_mean: f64,
    after_mean: f64,
    certification: certify::EventCertification,
}

fn parse_changepoint_params(
    params: &ReportParams,
) -> Result<certify::CertificationParams, AnalyticsError> {
    params.validate_keys(&[
        "window",
        "fdr",
        "block_len",
        "resamples",
        "permutations",
        "island_id",
    ])?;
    let window = params.get_usize("window")?.unwrap_or(30);
    if window.checked_mul(2).is_none() {
        return Err(AnalyticsError::BadParam {
            name: "window".to_owned(),
            reason: "two analysis windows exceed the addressable sample count".to_owned(),
        });
    }
    let controls = certify::CertificationParams {
        window,
        fdr: params
            .get("fdr")
            .map(str::parse::<f64>)
            .transpose()
            .map_err(|error| AnalyticsError::BadParam {
                name: "fdr".to_owned(),
                reason: error.to_string(),
            })?
            .unwrap_or(0.05),
        block_len: params.get_usize("block_len")?.unwrap_or(5),
        n_resamples: params.get_usize("resamples")?.unwrap_or(2000),
        n_permutations: params.get_usize("permutations")?.unwrap_or(2000),
        ..certify::CertificationParams::default()
    };
    controls
        .validate()
        .map_err(|error| AnalyticsError::BadParam {
            name: "certification".to_owned(),
            reason: error.to_string(),
        })?;
    Ok(controls)
}

fn certify_metric_changepoints(
    by_metric: BTreeMap<String, Vec<(u64, f64)>>,
    window: usize,
    cert_params: &certify::CertificationParams,
) -> Result<Vec<ChangepointCandidate>, AnalyticsError> {
    let mut candidates = Vec::new();
    for (metric, mut points) in by_metric {
        points.sort_by_key(|(tick, _)| *tick);
        let series: Vec<f64> = points.iter().map(|(_, value)| *value).collect();
        let Some(cp) = changepoint::largest_shift(&series, window) else {
            continue;
        };
        let certification = certify::certify_event(&series, cp.index, cert_params)
            .map_err(|error| metric_stats_error(&error))?;
        candidates.push(ChangepointCandidate {
            metric,
            change_tick: points[cp.index].0,
            shift: cp.shift,
            before_mean: cp.before_mean,
            after_mean: cp.after_mean,
            certification,
        });
    }
    Ok(candidates)
}

fn render_changepoints_markdown(machine: &ChangepointsMachine) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Metric change-points\n");
    render_metric_source(&mut md, &machine.source);
    let _ = writeln!(
        md,
        "> **Exploratory:** each split maximizes the observed shift in the same series being tested. Nominal Benjamini-Hochberg decisions do not correct for this selection or guarantee false-discovery control.\n"
    );
    let _ = writeln!(
        md,
        "Shift intervals: `{}` ({} resamples, confidence {}). P-values: `{}` ({} permutations). Both use blocks of {} consecutive recorded samples and resampling seed {}. Recorded samples need not be adjacent simulation ticks.\n\n{}\n",
        machine.inference.confidence_interval,
        machine.inference.resamples,
        machine.inference.confidence,
        machine.inference.p_value,
        machine.inference.permutations,
        machine.inference.block_len,
        machine.inference.seed,
        machine.inference.assumptions,
    );
    if machine.truncated {
        let _ = writeln!(
            md,
            "> **Note:** the metric read hit its {METRIC_SUMMARY_ROW_LIMIT}-row cap; early \
             history was not analysed and a shift in it is not reported here.\n"
        );
    }
    let _ = writeln!(
        md,
        "_window={}, nominal FDR={}, {} of {} selected metrics cross the BH threshold._\n",
        machine.window, machine.fdr, machine.significant, machine.metrics_examined
    );
    if machine.changepoints.is_empty() {
        let _ = writeln!(
            md,
            "_No metric series was long enough to analyse a change-point._"
        );
        return md;
    }

    let _ = writeln!(
        md,
        "Split shift uses all observations on either side. Window shift and its interval use the adjacent windows.\n"
    );
    let _ = writeln!(
        md,
        "| metric | tick | Split shift | Window shift | block p | 95% block CI | d | δ | BH threshold? |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|");
    for row in &machine.changepoints {
        let _ = writeln!(
            md,
            "| {} | {} | {:+.4} | {:+.4} | {:.4} | [{:.3}, {:.3}] | {:.3} | {:.3} | {} |",
            row.metric,
            row.change_tick,
            row.shift,
            row.window_shift,
            row.p_value,
            row.ci_lower,
            row.ci_upper,
            row.cohens_d,
            row.cliffs_delta,
            if row.significant_fdr { "yes" } else { "no" },
        );
    }
    md
}

impl Report for MetricChangepoints {
    fn name(&self) -> &'static str {
        "metric-changepoints"
    }

    fn description(&self) -> &'static str {
        "Locate the largest metric shifts with exploratory temporal-block inference"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        // Validate even for an empty database, before any metric read or split selection.
        let cert_params = parse_changepoint_params(params)?;
        let window = cert_params.window;
        let read_started = Instant::now();
        let (readings, source) = report_metric_page(cx, params)?;
        let truncated = source.truncated;
        log_report_stage("read", &read_started, readings.len());

        let render_started = Instant::now();
        let mut by_metric: BTreeMap<String, Vec<(u64, f64)>> = BTreeMap::new();
        for PersistedMetric { tick, name, value } in readings {
            by_metric.entry(name).or_default().push((tick, value));
        }

        // The split finder leaves a complete window on each side. Selection is
        // still data-dependent; the method metadata and prose retain that fact.
        let candidates = certify_metric_changepoints(by_metric, window, &cert_params)?;
        let p_values: Vec<f64> = candidates.iter().map(|c| c.certification.p_value).collect();
        let rejected = certify::benjamini_hochberg(&p_values, cert_params.fdr);

        let mut rows = Vec::with_capacity(candidates.len());
        let mut significant = 0usize;
        for (candidate, &is_rejected) in candidates.into_iter().zip(&rejected) {
            if is_rejected {
                significant += 1;
            }
            rows.push(ChangepointRow {
                metric: candidate.metric,
                change_tick: candidate.change_tick,
                shift: candidate.shift,
                before_mean: candidate.before_mean,
                after_mean: candidate.after_mean,
                window_shift: candidate.certification.shift_ci.point,
                p_value: candidate.certification.p_value,
                ci_lower: candidate.certification.shift_ci.lower,
                ci_upper: candidate.certification.shift_ci.upper,
                cohens_d: candidate.certification.cohens_d,
                cliffs_delta: candidate.certification.cliffs_delta,
                significant_fdr: is_rejected,
            });
        }

        let machine = ChangepointsMachine {
            source,
            window,
            fdr: cert_params.fdr,
            inference: cert_params.method(),
            metrics_examined: rows.len(),
            significant,
            truncated,
            changepoints: rows,
        };
        let md = render_changepoints_markdown(&machine);
        let mut output = base_output(
            self.name(),
            cx,
            machine.changepoints.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        // V2 changes both inference procedures and adds explicit method metadata.
        output.schema_version = 2;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

/// Input contract for a predeclared matched-seed endpoint comparison.
pub const RUN_COMPARISON_COHORT_SCHEMA_V1: &str = "scriptbots.run-comparison-cohort.v1";
/// Report contract retaining exact run/island endpoint provenance and independent-pair status.
pub const RUN_COMPARISON_SCHEMA_V4: &str = "scriptbots.run-comparison.v4";

/// Maximum encoded cohort JSON size; enforced again while reading a growing file.
pub const MAX_COMPARISON_COHORT_BYTES: usize = 1_048_576;
/// Maximum independent seeds in either arm of one cohort comparison.
pub const MAX_COMPARISON_PAIRS: usize = 128;
/// Maximum predeclared outcomes in one cohort's multiple-testing family.
pub const MAX_COMPARISON_METRICS: usize = 64;
const MAX_COMPARISON_ENDPOINT_ROWS: usize = 4_096;

/// One finished database and, when necessary, an explicit run within it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunComparisonInputV1 {
    /// Database path, relative to the cohort JSON file unless absolute.
    pub db: String,
    /// Canonical 32-character run ID. Required when the database contains multiple runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
}

/// Bounded input to `compare-runs --params cohort_file=study.json`.
///
/// The CLI's selected database/run must be a declared control. Root seeds come from revalidated
/// run manifests, not array positions or user-supplied seed labels. Every requested metric must
/// have an exact observation at `endpoint_tick` in every run. Each run contributes one value per
/// metric; increasing a trajectory's length or sampling cadence does not increase replication.
///
/// ```json
/// {
///   "schema": "scriptbots.run-comparison-cohort.v1",
///   "endpoint_tick": 1000,
///   "metrics": ["total_energy", "average_energy"],
///   "control": [{"db": "control-seed-7.sqlite"}, {"db": "control-seed-8.sqlite"}],
///   "treatment": [{"db": "treatment-seed-8.sqlite"}, {"db": "treatment-seed-7.sqlite"}]
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunComparisonCohortV1 {
    /// Must equal [`RUN_COMPARISON_COHORT_SCHEMA_V1`].
    pub schema: String,
    /// Predeclared scientific tick, which may precede the complete run's terminal tick.
    pub endpoint_tick: u64,
    /// Complete multiple-testing family, declared before outcomes are read.
    pub metrics: Vec<String>,
    /// Control runs, with a unique attributable root seed per entry.
    pub control: Vec<RunComparisonInputV1>,
    /// Treatment runs with exactly the same seed set as the control arm.
    pub treatment: Vec<RunComparisonInputV1>,
}

/// Seed-level endpoint inference, or a descriptive comparison when only two runs are supplied.
struct RunComparison;

#[derive(Debug, Serialize)]
struct RunComparisonMachine {
    schema: &'static str,
    mode: &'static str,
    inference_status: &'static str,
    seed_pairing: &'static str,
    endpoint_tick: u64,
    declared_pairs: usize,
    independent_pairs: usize,
    cohort_file: Option<String>,
    cohort_digest: Option<String>,
    treatment_db: Option<String>,
    fdr: f64,
    confidence: f64,
    resampling_seed: u64,
    n_resamples: usize,
    /// Requested Monte Carlo budget; each metric records its actual procedure and work.
    n_permutations: usize,
    metrics_compared: usize,
    significant: usize,
    control_only_metrics: Vec<String>,
    treatment_only_metrics: Vec<String>,
    pairs: Vec<RunComparisonPair>,
    metrics: Vec<RunComparisonRow>,
}

#[derive(Debug, Serialize)]
struct RunComparisonSource {
    db: String,
    run_id: RunId,
    island_id: u32,
    explicit_island_selection: bool,
    /// Exact retained island-construction configuration, when that evidence exists.
    island_config: Option<ScriptBotsConfig>,
    island_config_digest: Option<String>,
    /// The validated run manifest applies only to an island-zero-only source.
    uses_run_configuration: bool,
    root_seed_hex: Option<String>,
    experiment_id: Option<String>,
    variant_id: Option<String>,
    scenario_id: String,
    scenario_version: u16,
    manifest_schema_version: u16,
    manifest_digest: String,
    /// These identify the run manifest; they do not describe neighboring islands.
    run_config_digest: String,
    run_condition_digest: String,
    source_revision: Option<String>,
    source_tree_digest: Option<String>,
    rust_toolchain: String,
    cargo_lock_digest: String,
    target_triple: String,
    reproducible: bool,
    /// Last retained summary for the selected island, not the longest neighboring island.
    terminal_tick: u64,
    run_terminal_tick: u64,
    requested_tick_budget: Option<u64>,
    values: BTreeMap<String, f64>,
}

#[derive(Debug, Serialize)]
struct RunComparisonPair {
    seed_hex: Option<String>,
    /// Different islands in one run never constitute independent seed replication.
    shared_run: bool,
    control: RunComparisonSource,
    treatment: RunComparisonSource,
}

#[derive(Debug, Serialize)]
struct RunComparisonRow {
    metric: String,
    /// Number of run pairs, never the number of ticks within a run.
    n_pairs: usize,
    mean_difference: f64,
    /// Inference is absent for a single run pair, including an arbitrarily long trajectory.
    ci_lower: Option<f64>,
    ci_upper: Option<f64>,
    p_value: Option<f64>,
    /// Absent for descriptive rows, which evaluate no sign assignments.
    p_value_procedure: Option<&'static str>,
    sign_assignments_evaluated: usize,
    /// Also absent when a zero-spread difference has no finite standardized effect size.
    cohens_dz: Option<f64>,
    fraction_positive: f64,
    significant_fdr: bool,
}

fn comparison_error(reason: impl Into<String>) -> AnalyticsError {
    AnalyticsError::BadParam {
        name: "compare-runs".to_owned(),
        reason: reason.into(),
    }
}

fn read_comparison_cohort(
    path: &str,
) -> Result<(RunComparisonCohortV1, PathBuf, String), AnalyticsError> {
    let file = std::fs::File::open(path)?;
    let metadata = file.metadata()?;
    let max_bytes = u64::try_from(MAX_COMPARISON_COHORT_BYTES)
        .map_err(|error| comparison_error(error.to_string()))?;
    if !metadata.is_file() || metadata.len() > max_bytes {
        return Err(comparison_error(format!(
            "cohort_file must be a regular JSON file no larger than {MAX_COMPARISON_COHORT_BYTES} bytes"
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_COMPARISON_COHORT_BYTES {
        return Err(comparison_error("cohort_file grew beyond its byte bound"));
    }
    let cohort: RunComparisonCohortV1 = serde_json::from_slice(&bytes)
        .map_err(|error| comparison_error(format!("invalid cohort_file: {error}")))?;
    if cohort.schema != RUN_COMPARISON_COHORT_SCHEMA_V1 {
        return Err(comparison_error(format!(
            "cohort_file schema must be {RUN_COMPARISON_COHORT_SCHEMA_V1}"
        )));
    }
    if cohort.control.is_empty()
        || cohort.control.len() > MAX_COMPARISON_PAIRS
        || cohort.control.len() != cohort.treatment.len()
    {
        return Err(comparison_error(format!(
            "cohort arms must have equal lengths in 1..={MAX_COMPARISON_PAIRS}"
        )));
    }
    if cohort.metrics.is_empty() || cohort.metrics.len() > MAX_COMPARISON_METRICS {
        return Err(comparison_error(format!(
            "declare 1..={MAX_COMPARISON_METRICS} endpoint metrics"
        )));
    }
    let mut names = BTreeSet::new();
    for name in &cohort.metrics {
        if name.trim().is_empty()
            || name.len() > 256
            || name.chars().any(char::is_control)
            || !names.insert(name)
        {
            return Err(comparison_error(
                "metric names must be unique, nonblank, control-free, and at most 256 bytes",
            ));
        }
    }
    for input in cohort.control.iter().chain(&cohort.treatment) {
        if input.db.trim().is_empty()
            || input.db.len() > 4_096
            || input.db.chars().any(char::is_control)
        {
            return Err(comparison_error(
                "database paths must be nonblank, control-free, and at most 4096 bytes",
            ));
        }
    }
    let digest = format!("blake3:{}", blake3::hash(&bytes).to_hex());
    Ok((cohort, std::fs::canonicalize(path)?, digest))
}

fn comparison_condition_digest(
    manifest: &RunManifestRecord,
    manifest_value: &serde_json::Value,
    mut config: serde_json::Value,
    require_cohort_evidence: bool,
) -> Result<String, AnalyticsError> {
    // A cohort arm represents one declared launch condition. Its seed-dependent streams
    // differ, but configuration, roster, implementation and execution policy must agree.
    if let Some(object) = config.as_object_mut() {
        let _ = object.remove("rng_seed");
    }
    let interventions = manifest_value
        .pointer("/scenario/interventions")
        .cloned()
        .unwrap_or_else(|| serde_json::json!([]));
    if require_cohort_evidence && !interventions.is_array() {
        return Err(comparison_error("scenario interventions must be an array"));
    }
    let mut condition = serde_json::json!({
        "normalized_config_without_seed": config,
        // The producer uses a unique caller_seeded scenario ID per run. This descriptive
        // label is retained in source provenance, not condition equality.
        "scenario_version": manifest.scenario_version,
        "population_recipe": manifest_value.pointer("/scenario/population_recipe"),
        "bootstrap_ticks": manifest_value.pointer("/scenario/bootstrap_ticks"),
        "interventions": interventions,
        "brain_roster": manifest_value.get("brain_roster"),
        "build": manifest_value.get("build"),
        "threads": manifest_value.pointer("/thread_policy/threads"),
        "sense_backend": manifest_value.pointer("/sense_policy/backend"),
        "sense_determinism": manifest_value.pointer("/sense_policy/determinism"),
        "rng_algorithm": manifest.rng_algorithm,
        "rng_version": manifest.rng_version,
    });
    // preserve_order is enabled in the workspace. Equivalent manifest objects may arrive
    // with different insertion order; condition equality must compare their content.
    condition.sort_all_objects();
    Ok(format!(
        "blake3:{}",
        blake3::hash(&serde_json::to_vec(&condition)?).to_hex()
    ))
}

fn comparison_endpoint_values(
    endpoint: &mut MetricEndpoint,
    endpoint_tick: u64,
    metrics: Option<&[String]>,
) -> Result<(u64, BTreeMap<String, f64>), AnalyticsError> {
    let terminal_tick = endpoint.terminal_tick.ok_or_else(|| {
        comparison_error(format!(
            "run {} island {} has no recorded summary tick",
            endpoint.run_id, endpoint.island_id.0
        ))
    })?;
    if endpoint_tick > terminal_tick {
        return Err(comparison_error(format!(
            "run {} island {} ends at tick {terminal_tick}, before declared endpoint {endpoint_tick}",
            endpoint.run_id, endpoint.island_id.0
        )));
    }
    let mut values: BTreeMap<String, f64> = std::mem::take(&mut endpoint.readings)
        .into_iter()
        .map(|metric| (metric.name, metric.value))
        .collect();
    if let Some(metrics) = metrics {
        for name in metrics {
            if !values.contains_key(name) {
                return Err(comparison_error(format!(
                    "run {} island {} has no exact value for metric {name:?} at endpoint {endpoint_tick}; recent values are not substituted",
                    endpoint.run_id, endpoint.island_id.0
                )));
            }
        }
        values.retain(|name, _| metrics.contains(name));
    }
    if values.is_empty() {
        return Err(comparison_error(format!(
            "run {} island {} has no metrics at exact endpoint {endpoint_tick}",
            endpoint.run_id, endpoint.island_id.0
        )));
    }
    Ok((terminal_tick, values))
}

fn read_comparison_source(
    reader: &FinishedRunView<'_>,
    db: &str,
    endpoint_tick: u64,
    island: Option<IslandId>,
    metrics: Option<&[String]>,
    require_cohort_evidence: bool,
) -> Result<(Option<u64>, RunComparisonSource), AnalyticsError> {
    reader.verify_database_path(db)?;
    let manifest = reader.run_manifest()?;
    let manifest_value: serde_json::Value = serde_json::from_str(&manifest.manifest_json)?;
    let config: serde_json::Value = serde_json::from_str(&manifest.normalized_config_json)?;
    let seed = (manifest.manifest_schema_version != 0
        && config.get("rng_seed").and_then(serde_json::Value::as_u64) == Some(manifest.root_seed))
    .then_some(manifest.root_seed);
    if require_cohort_evidence && seed.is_none() {
        return Err(comparison_error(format!(
            "run {} in {db} lacks attributable seed evidence; cohort runs require a validated manifest and matching normalized_config.rng_seed",
            manifest.run_id
        )));
    }
    let run_terminal_tick = reader.max_tick()?.ok_or_else(|| {
        comparison_error(format!(
            "run {} in {db} has no durable tick",
            manifest.run_id
        ))
    })?;
    if require_cohort_evidence && manifest.requested_tick_budget != Some(run_terminal_tick) {
        return Err(comparison_error(format!(
            "run {} has not completed an attributable finite tick budget: requested {:?}, durable terminal tick {run_terminal_tick}",
            manifest.run_id, manifest.requested_tick_budget
        )));
    }
    let mut endpoint = reader.metric_endpoint(endpoint_tick, MAX_COMPARISON_ENDPOINT_ROWS, island)?;
    let (terminal_tick, values) = comparison_endpoint_values(&mut endpoint, endpoint_tick, metrics)?;

    let condition_digest =
        comparison_condition_digest(&manifest, &manifest_value, config, require_cohort_evidence)?;
    let manifest_digest = manifest.manifest_digest()?;
    reader.verify_database_path(db)?;
    Ok((
        seed,
        RunComparisonSource {
            db: db.to_owned(),
            run_id: manifest.run_id,
            island_id: endpoint.island_id.0,
            explicit_island_selection: island.is_some(),
            island_config: endpoint.island_config,
            island_config_digest: endpoint.island_config_digest,
            uses_run_configuration: endpoint.uses_run_configuration,
            root_seed_hex: seed.map(|value| format!("{value:016x}")),
            experiment_id: manifest.experiment_id,
            variant_id: manifest.variant_id,
            scenario_id: manifest.scenario_id,
            scenario_version: manifest.scenario_version,
            manifest_schema_version: manifest.manifest_schema_version,
            manifest_digest,
            run_config_digest: manifest.config_digest,
            run_condition_digest: condition_digest,
            source_revision: manifest.source_revision,
            source_tree_digest: manifest.source_tree_digest,
            rust_toolchain: manifest.rust_toolchain,
            cargo_lock_digest: manifest.cargo_lock_digest,
            target_triple: manifest.target_triple,
            reproducible: manifest.reproducible,
            terminal_tick,
            run_terminal_tick,
            requested_tick_budget: manifest.requested_tick_budget,
            values,
        },
    ))
}

struct ComparisonInputReader<'a> {
    context: &'a ReaderCtx,
    context_path: PathBuf,
    base_dir: &'a Path,
    endpoint_tick: u64,
    metrics: &'a [String],
}

impl ComparisonInputReader<'_> {
    fn read(
        &self,
        input: &RunComparisonInputV1,
    ) -> Result<(u64, RunComparisonSource, bool), AnalyticsError> {
        let path = self.base_dir.join(&input.db);
        let canonical_path = std::fs::canonicalize(&path)?;
        let db = path
            .to_str()
            .ok_or_else(|| comparison_error("database path is not UTF-8"))?;
        let same_database = canonical_path == self.context_path;
        let observation = if same_database {
            read_comparison_source(
                &self.context.reader.select_finished_run(input.run_id)?,
                db,
                self.endpoint_tick,
                None,
                Some(self.metrics),
                true,
            )?
        } else {
            // Preserve the original path for storage's symlink/identity refusal checks.
            let reader = input.run_id.map_or_else(
                || StorageReader::open_finished(db),
                |run_id| StorageReader::open_finished_for_run(db, run_id),
            )?;
            let result = (|| {
                read_comparison_source(
                    &reader.select_finished_run(Some(reader.run_id()))?,
                    db,
                    self.endpoint_tick,
                    None,
                    Some(self.metrics),
                    true,
                )
            })();
            let close_result = reader.close();
            let observation = result?;
            close_result?;
            observation
        };
        let (seed, source) = observation;
        let seed =
            seed.ok_or_else(|| comparison_error("cohort source has no verified root seed"))?;
        let is_context = same_database && source.run_id == self.context.reader.run_id();
        Ok((seed, source, is_context))
    }

    fn arm(
        &self,
        label: &str,
        inputs: &[RunComparisonInputV1],
        identities: &mut BTreeSet<RunId>,
    ) -> Result<(BTreeMap<u64, RunComparisonSource>, bool), AnalyticsError> {
        let mut runs = BTreeMap::new();
        let mut condition = None;
        let mut includes_context = false;
        for input in inputs {
            let (seed, source, is_context) = self.read(input)?;
            if !identities.insert(source.run_id) {
                return Err(comparison_error(format!(
                    "reused run identity {} in cohort; every arm/seed observation must come from a distinct run",
                    source.run_id
                )));
            }
            if runs.contains_key(&seed) {
                return Err(comparison_error(format!(
                    "{label} arm contains duplicate root seed {seed:016x}"
                )));
            }
            if condition
                .as_ref()
                .is_some_and(|value| value != &source.run_condition_digest)
            {
                return Err(comparison_error(format!(
                    "{label} arm mixes conditions: configuration excluding rng_seed, brain roster, build and execution policies must agree"
                )));
            }
            condition.get_or_insert_with(|| source.run_condition_digest.clone());
            includes_context |= is_context;
            runs.insert(seed, source);
        }
        Ok((runs, includes_context))
    }
}

struct PairedMetricSeries {
    name: String,
    control: Vec<f64>,
    treatment: Vec<f64>,
}

#[allow(
    clippy::too_many_lines,
    reason = "one bounded endpoint projection handles descriptive and inferential result fields"
)]
fn compare_endpoint_metrics(
    pairs: &[RunComparisonPair],
    names: &[String],
    params: &compare::CompareParams,
    infer: bool,
) -> Result<Vec<RunComparisonRow>, AnalyticsError> {
    let mut series = Vec::with_capacity(names.len());
    for name in names {
        let mut control = Vec::with_capacity(pairs.len());
        let mut treatment = Vec::with_capacity(pairs.len());
        for pair in pairs {
            control.push(*pair.control.values.get(name).ok_or_else(|| {
                comparison_error(format!("control endpoint metric {name:?} is missing"))
            })?);
            treatment.push(*pair.treatment.values.get(name).ok_or_else(|| {
                comparison_error(format!("treatment endpoint metric {name:?} is missing"))
            })?);
        }
        series.push(PairedMetricSeries {
            name: name.clone(),
            control,
            treatment,
        });
    }
    if !infer {
        if pairs.len() != 1 {
            return Err(comparison_error(
                "descriptive comparison requires exactly one run pair",
            ));
        }
        return series
            .into_iter()
            .map(|metric| {
                let difference = metric.treatment[0] - metric.control[0];
                if !difference.is_finite() {
                    return Err(comparison_error("endpoint difference is not finite"));
                }
                Ok(RunComparisonRow {
                    metric: metric.name,
                    n_pairs: 1,
                    mean_difference: difference,
                    ci_lower: None,
                    ci_upper: None,
                    p_value: None,
                    p_value_procedure: None,
                    sign_assignments_evaluated: 0,
                    cohens_dz: None,
                    fraction_positive: if difference > 0.0 { 1.0 } else { 0.0 },
                    significant_fdr: false,
                })
            })
            .collect();
    }
    let borrowed: Vec<compare::MetricSeries<'_>> = series
        .iter()
        .map(|metric| compare::MetricSeries {
            name: &metric.name,
            control: &metric.control,
            treatment: &metric.treatment,
        })
        .collect();
    let study =
        compare::compare_metrics(&borrowed, params).map_err(|error| metric_stats_error(&error))?;
    study
        .metrics
        .into_iter()
        .map(|named| {
            let comparison = named.comparison;
            if [
                comparison.mean_difference,
                comparison.difference_ci.lower,
                comparison.difference_ci.upper,
                comparison.p_value,
                comparison.fraction_positive,
            ]
            .iter()
            .any(|value| !value.is_finite())
            {
                return Err(comparison_error(
                    "endpoint inference produced a non-finite statistic",
                ));
            }
            Ok(RunComparisonRow {
                metric: named.metric,
                n_pairs: comparison.n_pairs,
                mean_difference: comparison.mean_difference,
                ci_lower: Some(comparison.difference_ci.lower),
                ci_upper: Some(comparison.difference_ci.upper),
                p_value: Some(comparison.p_value),
                p_value_procedure: Some(comparison.p_value_procedure.as_str()),
                sign_assignments_evaluated: comparison.sign_assignments_evaluated,
                cohens_dz: comparison
                    .cohens_dz
                    .is_finite()
                    .then_some(comparison.cohens_dz),
                fraction_positive: comparison.fraction_positive,
                significant_fdr: comparison.significant_fdr,
            })
        })
        .collect()
}

fn comparison_machine(
    pairs: Vec<RunComparisonPair>,
    names: &[String],
    endpoint_tick: u64,
    params: &compare::CompareParams,
    cohort: Option<(String, String)>,
) -> Result<RunComparisonMachine, AnalyticsError> {
    let matched = pairs.iter().all(|pair| pair.seed_hex.is_some());
    let shared_run = pairs.iter().any(|pair| pair.shared_run);
    let independent_pairs = if matched && !shared_run {
        pairs.len()
    } else {
        0
    };
    let infer = cohort.is_some() && independent_pairs > 1;
    let metrics = compare_endpoint_metrics(&pairs, names, params, infer)?;
    let seed_pairing = if shared_run {
        "shared_run"
    } else if matched {
        "matched"
    } else if pairs
        .iter()
        .any(|pair| pair.control.root_seed_hex.is_none() || pair.treatment.root_seed_hex.is_none())
    {
        "unknown"
    } else {
        "mismatched"
    };
    let treatment_db = (cohort.is_none()).then(|| pairs[0].treatment.db.clone());
    let (cohort_file, cohort_digest) =
        cohort.map_or((None, None), |(file, digest)| (Some(file), Some(digest)));
    let control_only_metrics = pairs[0]
        .control
        .values
        .keys()
        .filter(|name| !pairs[0].treatment.values.contains_key(*name))
        .cloned()
        .collect();
    let treatment_only_metrics = pairs[0]
        .treatment
        .values
        .keys()
        .filter(|name| !pairs[0].control.values.contains_key(*name))
        .cloned()
        .collect();
    Ok(RunComparisonMachine {
        schema: RUN_COMPARISON_SCHEMA_V4,
        mode: if infer {
            "matched_seed_cohort"
        } else {
            "descriptive_pair"
        },
        inference_status: if infer {
            "computed"
        } else if shared_run {
            "shared_run_not_independent"
        } else {
            "insufficient_independent_pairs"
        },
        seed_pairing,
        endpoint_tick,
        declared_pairs: pairs.len(),
        independent_pairs,
        cohort_file,
        cohort_digest,
        treatment_db,
        fdr: params.fdr,
        confidence: params.confidence,
        resampling_seed: params.seed,
        n_resamples: if infer { params.n_resamples } else { 0 },
        n_permutations: if infer { params.n_permutations } else { 0 },
        metrics_compared: metrics.len(),
        significant: metrics
            .iter()
            .filter(|metric| metric.significant_fdr)
            .count(),
        control_only_metrics,
        treatment_only_metrics,
        pairs,
        metrics,
    })
}

fn compare_cohort_file(
    cx: &ReaderCtx,
    path: &str,
    params: &compare::CompareParams,
) -> Result<RunComparisonMachine, AnalyticsError> {
    let (cohort, cohort_path, digest) = read_comparison_cohort(path)?;
    let input_reader = ComparisonInputReader {
        context: cx,
        context_path: std::fs::canonicalize(&cx.db_path)?,
        base_dir: cohort_path
            .parent()
            .ok_or_else(|| comparison_error("cohort_file has no parent"))?,
        endpoint_tick: cohort.endpoint_tick,
        metrics: &cohort.metrics,
    };
    let mut identities = BTreeSet::new();
    let (control, includes_context) =
        input_reader.arm("control", &cohort.control, &mut identities)?;
    if !includes_context {
        return Err(comparison_error(
            "the selected database/run must be a declared control in cohort_file",
        ));
    }
    let (mut treatment, _) = input_reader.arm("treatment", &cohort.treatment, &mut identities)?;
    if control.keys().ne(treatment.keys()) {
        return Err(comparison_error(
            "control and treatment have unmatched root seed sets",
        ));
    }
    let mut pairs = Vec::with_capacity(control.len());
    for (seed, control) in control {
        let treatment = treatment
            .remove(&seed)
            .ok_or_else(|| comparison_error("treatment root seed is missing"))?;
        pairs.push(RunComparisonPair {
            seed_hex: Some(format!("{seed:016x}")),
            shared_run: false,
            control,
            treatment,
        });
    }
    comparison_machine(
        pairs,
        &cohort.metrics,
        cohort.endpoint_tick,
        params,
        Some((cohort_path.display().to_string(), digest)),
    )
}

fn render_run_comparison_sources(md: &mut String, pairs: &[RunComparisonPair]) {
    let _ = writeln!(md, "\n## Source runs\n");
    for pair in pairs {
        let _ = writeln!(
            md,
            "- Seed `{}`: control `{}` island **{}** (`{}`); treatment `{}` island **{}** (`{}`).",
            pair.seed_hex.as_deref().unwrap_or("unknown or unmatched"),
            pair.control.run_id,
            pair.control.island_id,
            pair.control.db,
            pair.treatment.run_id,
            pair.treatment.island_id,
            pair.treatment.db,
        );
        for (arm, source) in [("Control", &pair.control), ("Treatment", &pair.treatment)] {
            let selection = if source.explicit_island_selection {
                "explicitly selected"
            } else {
                "verified island-zero run"
            };
            let configuration = source.island_config_digest.as_ref().map_or_else(
                || {
                    if source.uses_run_configuration {
                        "validated run manifest".to_owned()
                    } else {
                        "unavailable; no island configuration is inferred".to_owned()
                    }
                },
                |digest| format!("retained island construction `{digest}`"),
            );
            let _ = writeln!(
                md,
                "  {arm} scope: {selection}; selected island terminal tick {}; whole-run \
                 terminal tick {}. Configuration evidence: {configuration}.\n",
                source.terminal_tick, source.run_terminal_tick,
            );
        }
    }
}

fn render_run_comparison_markdown(machine: &RunComparisonMachine) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Run endpoint comparison\n");
    let _ = writeln!(
        md,
        "_Endpoint tick: {}. Declared run pairs: {}. Independently matched seed pairs: {}._\n",
        machine.endpoint_tick, machine.declared_pairs, machine.independent_pairs
    );
    if machine.inference_status == "computed" {
        let _ = writeln!(
            md,
            "{} of {} predeclared metrics meet the Benjamini–Hochberg FDR threshold {}. \
             Confidence intervals resample seed pairs, and permutation tests flip paired \
             endpoint differences. Each run contributes one observation per metric. \
             Cohorts of at most twelve pairs enumerate all sign assignments; larger cohorts \
             use Monte Carlo sampling. Both require within-pair exchangeability under the null. \
             The requested Monte Carlo budget is {}; actual evaluations appear per metric.\n",
            machine.significant, machine.metrics_compared, machine.fdr, machine.n_permutations
        );
    } else {
        let _ = writeln!(
            md,
            "**Descriptive comparison: insufficient independent seed pairs for inference.** \
             Seed pairing is `{}`. Confidence intervals, p-values and inferential decisions \
             are unavailable for this single run pair. Repeated ticks within the pair do \
             not provide independent seed replication.\n",
            machine.seed_pairing
        );
        if machine.inference_status == "shared_run_not_independent" {
            let _ = writeln!(
                md,
                "These endpoints belong to different islands of the same run. Shared \
                 conditions and possible migration prevent treating those islands as \
                 independent seed pairs. This comparison reports their observed difference.\n"
            );
        }
    }
    if !machine.control_only_metrics.is_empty() || !machine.treatment_only_metrics.is_empty() {
        let _ = writeln!(
            md,
            "Endpoint metrics without a counterpart are listed separately: control only `{}`; \
             treatment only `{}`. The table contains the shared endpoint metrics.\n",
            machine.control_only_metrics.join(", "),
            machine.treatment_only_metrics.join(", "),
        );
    }
    let _ = writeln!(
        md,
        "| metric | run pairs | Δ (treat−ctrl) | {:.0}% CI | p | p procedure | \
         sign assignments | d_z | +frac | FDR discovery |",
        machine.confidence * 100.0
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|");
    for row in &machine.metrics {
        let interval = row.ci_lower.zip(row.ci_upper).map_or_else(
            || "—".to_owned(),
            |(lower, upper)| format!("[{lower:.3}, {upper:.3}]"),
        );
        let p_value = row
            .p_value
            .map_or_else(|| "—".to_owned(), |value| format!("{value:.4}"));
        let procedure = row.p_value_procedure.unwrap_or("—");
        let assignments = row.p_value_procedure.map_or_else(
            || "—".to_owned(),
            |_| row.sign_assignments_evaluated.to_string(),
        );
        let effect = row
            .cohens_dz
            .map_or_else(|| "—".to_owned(), |value| format!("{value:.3}"));
        let _ = writeln!(
            md,
            "| {} | {} | {:+.4} | {} | {} | {} | {} | {} | {:.2} | {} |",
            row.metric,
            row.n_pairs,
            row.mean_difference,
            interval,
            p_value,
            procedure,
            assignments,
            effect,
            row.fraction_positive,
            if machine.inference_status != "computed" {
                "unavailable"
            } else if row.significant_fdr {
                "yes"
            } else {
                "no"
            },
        );
    }
    render_run_comparison_sources(&mut md, &machine.pairs);
    md
}

#[derive(Clone, Copy)]
struct DescriptivePairSelection {
    control_island: Option<IslandId>,
    treatment_island: Option<IslandId>,
    same_database: bool,
}

fn read_descriptive_pair(
    control_reader: &FinishedRunView<'_>,
    control_db: &str,
    treatment_reader: &FinishedRunView<'_>,
    treatment_db: &str,
    endpoint_tick: Option<u64>,
    selection: DescriptivePairSelection,
    comparison_params: &compare::CompareParams,
) -> Result<RunComparisonMachine, AnalyticsError> {
    let endpoint_tick = match endpoint_tick {
        Some(tick) => tick,
        None => match (
            control_reader.max_tick_for_island(selection.control_island)?,
            treatment_reader.max_tick_for_island(selection.treatment_island)?,
        ) {
            (Some(control), Some(treatment)) if control == treatment => control,
            _ => {
                return Err(comparison_error(
                    "selected populations have no shared terminal tick; declare endpoint_tick explicitly",
                ));
            }
        },
    };
    let (control_seed, control) = read_comparison_source(
        control_reader,
        control_db,
        endpoint_tick,
        selection.control_island,
        None,
        false,
    )?;
    let (treatment_seed, treatment) = read_comparison_source(
        treatment_reader,
        treatment_db,
        endpoint_tick,
        selection.treatment_island,
        None,
        false,
    )?;
    let shared_run = control.run_id == treatment.run_id
        && (selection.same_database || (control_seed.is_some() && treatment_seed.is_some()));
    if shared_run && control.island_id == treatment.island_id {
        return Err(comparison_error(
            "control and treatment reuse the same attributed run and island identity",
        ));
    }
    let names: Vec<String> = control
        .values
        .keys()
        .filter(|name| treatment.values.contains_key(*name))
        .cloned()
        .collect();
    if names.is_empty() {
        return Err(comparison_error(
            "the exact endpoint has no metrics shared by both runs",
        ));
    }
    let seed_hex = control_seed
        .filter(|seed| Some(*seed) == treatment_seed)
        .map(|seed| format!("{seed:016x}"));
    comparison_machine(
        vec![RunComparisonPair {
            seed_hex,
            shared_run,
            control,
            treatment,
        }],
        &names,
        endpoint_tick,
        comparison_params,
        None,
    )
}

fn compare_descriptive_pair(
    cx: &ReaderCtx,
    params: &ReportParams,
    comparison_params: &compare::CompareParams,
) -> Result<RunComparisonMachine, AnalyticsError> {
    let path = params.get("treatment_db").ok_or_else(|| {
        comparison_error("supply cohort_file=<path> for a matched-seed study or treatment_db=<path> for a descriptive pair")
    })?;
    let run_id = params
        .get("treatment_run_id")
        .map(str::parse::<RunId>)
        .transpose()
        .map_err(|error| comparison_error(format!("invalid treatment_run_id: {error}")))?;
    let endpoint_tick = params.get_u64("endpoint_tick")?;
    let selection = DescriptivePairSelection {
        control_island: report_island_selection(params, "control_island_id")?,
        treatment_island: report_island_selection(params, "treatment_island_id")?,
        same_database: std::fs::canonicalize(path)? == std::fs::canonicalize(&cx.db_path)?,
    };
    let control = cx.reader.select_finished_run(Some(cx.reader.run_id()))?;
    if selection.same_database {
        let treatment = cx.reader.select_finished_run(run_id)?;
        if treatment.run_id() == control.run_id()
            && selection.control_island.unwrap_or(IslandId(0))
                == selection.treatment_island.unwrap_or(IslandId(0))
        {
            return Err(comparison_error(
                "control and treatment in the same database must select distinct run identities or distinct explicit islands",
            ));
        }
        return read_descriptive_pair(
            &control,
            &cx.db_path,
            &treatment,
            path,
            endpoint_tick,
            selection,
            comparison_params,
        );
    }
    let reader = run_id.map_or_else(
        || StorageReader::open_finished(path),
        |run_id| StorageReader::open_finished_for_run(path, run_id),
    )?;
    let result = (|| {
        read_descriptive_pair(
            &control,
            &cx.db_path,
            &reader.select_finished_run(Some(reader.run_id()))?,
            path,
            endpoint_tick,
            selection,
            comparison_params,
        )
    })();
    let close_result = reader.close();
    let machine = result?;
    close_result?;
    Ok(machine)
}

impl Report for RunComparison {
    fn name(&self) -> &'static str {
        "compare-runs"
    }

    fn description(&self) -> &'static str {
        "Matched-seed endpoint inference (cohort_file), or descriptive run/island differences (treatment_db, optional control_island_id/treatment_island_id)"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&[
            "cohort_file",
            "treatment_db",
            "treatment_run_id",
            "control_island_id",
            "treatment_island_id",
            "endpoint_tick",
            "fdr",
        ])?;
        let fdr = params
            .get("fdr")
            .map(str::parse::<f64>)
            .transpose()
            .map_err(|e| AnalyticsError::BadParam {
                name: "fdr".to_owned(),
                reason: e.to_string(),
            })?
            .unwrap_or(0.05);
        if !fdr.is_finite() || fdr <= 0.0 || fdr >= 1.0 {
            return Err(comparison_error(
                "fdr must be finite and strictly between 0 and 1",
            ));
        }
        let comparison_params = compare::CompareParams {
            fdr,
            ..compare::CompareParams::default()
        };
        let started = Instant::now();
        let machine = if let Some(path) = params.get("cohort_file") {
            if [
                "treatment_db",
                "treatment_run_id",
                "endpoint_tick",
                "control_island_id",
                "treatment_island_id",
            ]
                .iter()
                .any(|key| params.get(key).is_some())
            {
                return Err(comparison_error(
                    "cohort_file declares all runs and the endpoint; do not combine it with descriptive run, island or endpoint selectors",
                ));
            }
            compare_cohort_file(cx, path, &comparison_params)?
        } else {
            compare_descriptive_pair(cx, params, &comparison_params)?
        };
        log_report_stage("read_and_compare", &started, machine.declared_pairs * 2);

        let render_started = Instant::now();
        let md = render_run_comparison_markdown(&machine);

        let mut output = base_output(
            self.name(),
            cx,
            machine.metrics.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = 3;
        output
            .input_databases
            .extend(machine.pairs.iter().flat_map(|pair| {
                [
                    PathBuf::from(&pair.control.db),
                    PathBuf::from(&pair.treatment.db),
                ]
            }));
        output.input_databases.sort();
        output.input_databases.dedup();
        output.input_spec = machine.cohort_file.as_ref().map(PathBuf::from);
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

/// `metric-distribution`: per-metric shape and normality (bd-2z0.11.6 item 2).
///
/// For every metric the run recorded, reports its skewness and excess kurtosis and runs a
/// Jarque-Bera normality test ([`distribution`]). The best-fitting distribution is chosen by
/// descriptive Kolmogorov-Smirnov distance among the candidate families.
struct MetricDistribution;

#[derive(Debug, Serialize)]
struct MetricDistributionMachine {
    source: ScientificSource,
    /// Significance level for the normality verdict.
    alpha: f64,
    /// True when the bounded metric read hit its cap.
    truncated: bool,
    /// Metrics with at least four values (the minimum for a shape test).
    metrics_examined: usize,
    /// How many were flagged non-normal at `alpha`.
    non_normal: usize,
    metrics: Vec<MetricDistributionRow>,
}

#[derive(Debug, Serialize)]
struct MetricDistributionRow {
    name: String,
    n: usize,
    mean: f64,
    std_dev: f64,
    skewness: f64,
    excess_kurtosis: f64,
    jarque_bera: f64,
    jb_p_value: f64,
    /// A constant metric: no shape, reported as such rather than as "looks normal".
    degenerate: bool,
    /// Jarque-Bera rejects normality at `alpha`. Never true for a degenerate metric.
    non_normal: bool,
    /// Best fitting continuous candidate distribution (Normal, Lognormal, Uniform).
    #[serde(skip_serializing_if = "Option::is_none")]
    best_fit: Option<String>,
    /// Kolmogorov-Smirnov distance to the best-fitting candidate CDF.
    #[serde(skip_serializing_if = "Option::is_none")]
    ks_statistic: Option<f64>,
    /// Continuous bimodality score in [0, 1] from `scriptbots-core::detect`.
    bimodality_score: f64,
    /// Whether the detector's bimodality criterion was met.
    is_bimodal: bool,
}

fn summarize_metric_distributions(
    readings: Vec<PersistedMetric>,
    alpha: f64,
) -> Result<Vec<MetricDistributionRow>, AnalyticsError> {
    let mut by_metric: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for PersistedMetric { name, value, .. } in readings {
        by_metric.entry(name).or_default().push(value);
    }

    let mut rows = Vec::with_capacity(by_metric.len());
    for (name, values) in by_metric {
        if values.len() < 4 {
            continue;
        }
        let summary =
            distribution::summarize(&values).map_err(|error| metric_stats_error(&error))?;
        let best_fit = summary.best_fit.as_ref();
        rows.push(MetricDistributionRow {
            name,
            n: summary.n,
            mean: summary.mean,
            std_dev: summary.std_dev,
            skewness: summary.skewness,
            excess_kurtosis: summary.excess_kurtosis,
            jarque_bera: summary.jarque_bera,
            jb_p_value: summary.jb_p_value,
            degenerate: summary.degenerate,
            non_normal: summary.rejects_normality(alpha),
            best_fit: best_fit.map(|fit| fit.distribution.clone()),
            ks_statistic: best_fit.map(|fit| fit.ks_statistic),
            bimodality_score: summary.bimodality.score,
            is_bimodal: summary.bimodality.is_bimodal,
        });
    }
    Ok(rows)
}

fn render_metric_distribution_markdown(machine: &MetricDistributionMachine) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Metric distributions\n");
    render_metric_source(&mut md, &machine.source);
    let _ = writeln!(
        md,
        "_alpha={}, {} of {} metrics flagged non-normal (Jarque-Bera)._\n",
        machine.alpha, machine.non_normal, machine.metrics_examined
    );
    if machine.truncated {
        let _ = writeln!(
            md,
            "> **Note:** the metric read hit its {METRIC_SUMMARY_ROW_LIMIT}-row cap; the shape \
             is over recent history, not the whole run.\n"
        );
    }
    if machine.metrics.is_empty() {
        let _ = writeln!(md, "_No metric had at least four values to characterize._");
        return md;
    }

    let _ = writeln!(
        md,
        "| metric | n | mean | sd | skew | ex.kurt | JB | JB p | Normality | best fit (KS D) | bimodal? |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|---|");
    for row in &machine.metrics {
        let verdict = if row.degenerate {
            "constant"
        } else if row.non_normal {
            "rejected"
        } else {
            "no rejection"
        };
        let fit_str = match (&row.best_fit, row.ks_statistic) {
            (Some(dist), Some(distance)) => format!("{dist} ({distance:.3})"),
            (Some(dist), None) => dist.clone(),
            _ => "-".to_string(),
        };
        let bimodal_str = if row.is_bimodal {
            format!("yes ({:.2})", row.bimodality_score)
        } else {
            format!("no ({:.2})", row.bimodality_score)
        };
        let _ = writeln!(
            md,
            "| {} | {} | {:.4} | {:.4} | {:+.3} | {:+.3} | {:.2} | {:.4} | {} | {} | {} |",
            row.name,
            row.n,
            row.mean,
            row.std_dev,
            row.skewness,
            row.excess_kurtosis,
            row.jarque_bera,
            row.jb_p_value,
            verdict,
            fit_str,
            bimodal_str,
        );
    }
    let _ = writeln!(
        md,
        "\nKS D measures distance to a CDF fitted to the same sample. Smaller values indicate a closer fit."
    );
    md
}

impl Report for MetricDistribution {
    fn name(&self) -> &'static str {
        "metric-distribution"
    }

    fn description(&self) -> &'static str {
        "Per-metric shape (skewness, kurtosis) and a Jarque-Bera normality test over a finished run"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&["alpha", "island_id"])?;
        let alpha = params.get_f64("alpha")?.unwrap_or(0.05);
        if !(0.0 < alpha && alpha < 1.0) {
            return Err(AnalyticsError::BadParam {
                name: "alpha".to_owned(),
                reason: "expected a significance level strictly between 0 and 1".to_owned(),
            });
        }

        let read_started = Instant::now();
        let (readings, source) = report_metric_page(cx, params)?;
        let truncated = source.truncated;
        log_report_stage("read", &read_started, readings.len());

        let render_started = Instant::now();
        let rows = summarize_metric_distributions(readings, alpha)?;
        let non_normal = rows.iter().filter(|row| row.non_normal).count();

        let machine = MetricDistributionMachine {
            source,
            alpha,
            truncated,
            metrics_examined: rows.len(),
            non_normal,
            metrics: rows,
        };

        let md = render_metric_distribution_markdown(&machine);

        let mut output = base_output(
            self.name(),
            cx,
            machine.metrics.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = METRIC_DISTRIBUTION_SCHEMA_VERSION;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

fn base_output(
    name: &str,
    cx: &ReaderCtx,
    row_count: usize,
    machine: serde_json::Value,
    human_md: String,
) -> Result<ReportOutput, AnalyticsError> {
    Ok(ReportOutput {
        schema_version: REPORT_SCHEMA_VERSION,
        report: name.to_owned(),
        db_path: cx.db_path.clone(),
        input_databases: vec![PathBuf::from(&cx.db_path)],
        input_spec: None,
        latest_tick: cx.reader.max_tick()?,
        row_count,
        machine,
        human_md,
    })
}

/// `phenotype-interactions`: canonical run-wide phenotype and interaction analysis.
struct PhenotypeInteractions;

impl Report for PhenotypeInteractions {
    fn name(&self) -> &'static str {
        "phenotype-interactions"
    }

    fn description(&self) -> &'static str {
        "Versioned phenotype features and directed interaction graph from persisted AgentUid histories"
    }

    fn run(&self, cx: &ReaderCtx, _params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        let read_started = Instant::now();
        let analysis = analyze_persisted_phenotypes(&cx.reader)?;
        log_report_stage("read_and_extract", &read_started, analysis.features.len());
        tracing::info!(
            run_id = %analysis.run_id,
            start_tick = analysis.window.start_tick,
            end_tick = analysis.window.end_tick,
            schema_id = analysis.schema.schema_id,
            schema_digest = %analysis.schema_digest,
            config_digest = %analysis.config_digest,
            accepted_agents = analysis.features.len(),
            graph_nodes = analysis.interaction_graph.nodes.len(),
            graph_edges = analysis.interaction_graph.edges.len(),
            canonical_digest = %analysis.canonical_digest,
            "canonical phenotype and interaction analysis completed"
        );

        let render_started = Instant::now();
        let mut md = String::new();
        let _ = writeln!(md, "# Phenotype and interaction analysis\n");
        let _ = writeln!(md, "- run: `{}`", analysis.run_id);
        let _ = writeln!(
            md,
            "- window: `[{}, {})`",
            analysis.window.start_tick, analysis.window.end_tick
        );
        let _ = writeln!(
            md,
            "- feature schema: `{}` (`{}`)",
            analysis.schema.schema_id, analysis.schema_digest
        );
        let _ = writeln!(md, "- config digest: `{}`", analysis.config_digest);
        let _ = writeln!(md, "- canonical digest: `{}`", analysis.canonical_digest);
        let _ = writeln!(
            md,
            "- agents / graph nodes / graph edges: {} / {} / {}\n",
            analysis.features.len(),
            analysis.interaction_graph.nodes.len(),
            analysis.interaction_graph.edges.len()
        );
        let _ = writeln!(
            md,
            "| uid | observations | speed | herbivore trait proxy | sensing trait proxy | combat/tick | share/tick | offspring/tick |"
        );
        let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|---:|");
        for row in &analysis.features {
            let _ = writeln!(
                md,
                "| {} | {} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} |",
                row.agent_uid.0,
                row.observed_tick_count,
                row.values[0],
                row.values[1],
                row.values[2],
                row.values[3],
                row.values[4],
                row.values[5],
            );
        }

        let output = base_output(
            self.name(),
            cx,
            analysis.features.len(),
            serde_json::to_value(&analysis)?,
            md,
        )?;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

/// `run-summary`: island lifecycle totals and bounded recent population trajectory statistics.
struct RunSummary;

#[derive(Debug, Serialize)]
struct RunSummaryMachine {
    source: ScientificSource,
    tick_count: u64,
    birth_records: u64,
    death_records: u64,
    immigration_records: u64,
    emigration_records: u64,
    population_first: Option<usize>,
    population_last: Option<usize>,
    population_min: Option<usize>,
    population_max: Option<usize>,
    population_mean: Option<f64>,
    total_energy_first: Option<f64>,
    total_energy_last: Option<f64>,
    watermarks: WatermarksMachine,
}

#[derive(Debug, Serialize)]
struct WatermarksMachine {
    scope: &'static str,
    admitted: Option<u64>,
    applied: Option<u64>,
    durable: Option<u64>,
}

impl Report for RunSummary {
    fn name(&self) -> &'static str {
        "run-summary"
    }

    fn description(&self) -> &'static str {
        "Island lifecycle totals, recent bounded population trajectory, and whole-run persistence watermarks"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&["island_id"])?;
        let island = report_island_selection(params, "island_id")?;
        let read_started = Instant::now();
        let page = cx.reader.recent_tick_page(RUN_SUMMARY_TICK_LIMIT, island)?;
        // ReaderCtx holds a finished-run lease across the page and complete ledger reads.
        let ledger = cx.reader.island_ledger_summary(island)?;
        let source = ScientificSource {
            run_id: page.run_id,
            island_id: page.island_id.0,
            explicit_island_selection: island.is_some(),
            row_limit: page.row_limit,
            row_count: page.ticks.len(),
            first_tick: page.ticks.first().map(|row| row.tick),
            last_tick: page.ticks.last().map(|row| row.tick),
            truncated: page.truncated,
        };
        let ticks = page.ticks;
        let watermarks = cx.reader.persistence_watermarks()?;
        log_report_stage("read", &read_started, ticks.len());

        let render_started = Instant::now();
        let mut population_first = None;
        let mut population_last = None;
        let mut population_min = None;
        let mut population_max = None;
        let mut population_mean = 0.0_f64;
        let mut population_count = 0_u64;
        for tick in &ticks {
            population_first.get_or_insert(tick.agent_count);
            population_last = Some(tick.agent_count);
            population_min = Some(
                population_min.map_or(tick.agent_count, |value: usize| value.min(tick.agent_count)),
            );
            population_max = Some(
                population_max.map_or(tick.agent_count, |value: usize| value.max(tick.agent_count)),
            );
            population_count += 1;
            #[allow(clippy::cast_precision_loss)]
            let observation = tick.agent_count as f64;
            #[allow(clippy::cast_precision_loss)]
            let count = population_count as f64;
            population_mean += (observation - population_mean) / count;
        }
        let machine = RunSummaryMachine {
            source,
            tick_count: ledger.tick_count,
            birth_records: ledger.birth_records,
            death_records: ledger.death_records,
            immigration_records: ledger.immigration_records,
            emigration_records: ledger.emigration_records,
            population_first,
            population_last,
            population_min,
            population_max,
            population_mean: (population_count > 0).then_some(population_mean),
            total_energy_first: ticks.first().map(|t| t.total_energy),
            total_energy_last: ticks.last().map(|t| t.total_energy),
            watermarks: WatermarksMachine {
                scope: "whole_run",
                admitted: watermarks.admitted.map(PersistenceBatchId::get),
                applied: watermarks.applied.map(PersistenceBatchId::get),
                durable: watermarks.durable.map(PersistenceBatchId::get),
            },
        };

        let mut md = String::new();
        let _ = writeln!(md, "# Run summary\n");
        let selection = if machine.source.explicit_island_selection {
            "explicitly selected"
        } else {
            "verified island-zero run"
        };
        let _ = writeln!(
            md,
            "Run `{}`, island **{}** ({selection}).\n",
            machine.source.run_id, machine.source.island_id,
        );
        let _ = writeln!(
            md,
            "Population statistics use the newest {} recorded summaries (limit {}); persisted cadence gaps remain gaps.\n",
            machine.source.row_count, machine.source.row_limit,
        );
        if let (Some(first), Some(last)) = (machine.source.first_tick, machine.source.last_tick) {
            let _ = writeln!(md, "Observed summary ticks: **{first}–{last}**.\n");
        }
        if machine.source.truncated {
            let _ = writeln!(
                md,
                "> Older summary rows were omitted from population statistics.\n"
            );
        }
        let _ = writeln!(
            md,
            "Lifecycle counts cover all retained records for this island.\n"
        );
        let _ = writeln!(md, "| field | value |");
        let _ = writeln!(md, "|---|---|");
        let _ = writeln!(md, "| recorded tick summaries | {} |", machine.tick_count);
        let _ = writeln!(
            md,
            "| biological birth records / death records | {} / {} |",
            machine.birth_records, machine.death_records
        );
        let _ = writeln!(
            md,
            "| immigration records / emigration records | {} / {} |",
            machine.immigration_records, machine.emigration_records
        );
        let _ = writeln!(
            md,
            "| recent-window population first→last (min/mean/max) | {:?}→{:?} ({:?}/{}/{:?}) |",
            machine.population_first,
            machine.population_last,
            machine.population_min,
            machine
                .population_mean
                .map_or_else(|| "-".into(), |m| format!("{m:.1}")),
            machine.population_max,
        );
        let _ = writeln!(
            md,
            "| total energy first→last | {:?}→{:?} |",
            machine.total_energy_first, machine.total_energy_last
        );
        let _ = writeln!(
            md,
            "\nWhole-run persistence batch watermarks: admitted {:?}, applied {:?}, durable {:?}. These apply to the run, not only the selected island.\n",
            machine.watermarks.admitted, machine.watermarks.applied, machine.watermarks.durable,
        );

        let mut output = base_output(
            self.name(),
            cx,
            ticks.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = RUN_SUMMARY_SCHEMA_VERSION;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

/// Schema of the complete saved-event comparison emitted by `verify-narrative`.
pub const NARRATIVE_VERIFICATION_SCHEMA_VERSION: u32 = 1;

/// Maximum recorded history, display ring, or pending sort entries accepted by verification.
/// Larger policies are refused explicitly; they are never replayed with reduced retention.
pub const NARRATIVE_VERIFICATION_CAPACITY: u64 = 65_536;

/// Refusals distinct from an observed difference between two complete event streams.
#[derive(Debug, thiserror::Error)]
pub enum NarrativeVerificationError {
    /// The recorded detector would exceed the verifier's memory budget.
    #[error("narrative {resource} at tick {tick} needs {requested} entries, maximum {maximum}")]
    Capacity {
        /// Completed input tick at the refusal.
        tick: u64,
        /// Bounded collection that would exceed its budget.
        resource: &'static str,
        /// Requested or observed number of entries.
        requested: u64,
        /// Verifier's hard limit.
        maximum: u64,
    },
    /// The existing complete input reader covers only the default single world.
    #[error("complete narrative verification requires single-world inputs; found island {island}")]
    UnsupportedIsland {
        /// Island whose independent input stream is not available to this verifier.
        island: u32,
    },
    /// The independently read inputs and events are not bound to the same finished run.
    #[error("narrative input and event source bindings disagree")]
    SourceBinding,
    /// The detector emitted an event outside the window used to order its output.
    #[error("reconstructed narrative event at tick {tick} is outside [{oldest}, {completed}]")]
    EventOutsideHistory {
        /// Emitted event tick.
        tick: u64,
        /// Oldest input retained by the detector at emission.
        oldest: u64,
        /// Latest completed input tick.
        completed: u64,
    },
    /// Reconstruction repeated an identity or moved behind the already compared prefix.
    #[error("reconstructed narrative identity is duplicated or out of order: {identity}")]
    EventOrder {
        /// First identity that violates the canonical stream.
        identity: RunEventIdentity,
    },
    /// A complete input traversal did not reach its validated source boundary.
    #[error("narrative traversal read {actual} inputs, expected {expected}")]
    IncompleteInputs {
        /// Number actually consumed.
        actual: u64,
        /// Number named by the validated finished-run binding.
        expected: u64,
    },
    /// A count cannot be represented without losing evidence.
    #[error("narrative verification counter overflow: {counter}")]
    CounterOverflow {
        /// Counter whose next value cannot be represented.
        counter: &'static str,
    },
    /// Result fields do not describe one complete, internally consistent comparison.
    #[error("narrative verification result has inconsistent counts, digests, or verdict")]
    IncoherentResult,
    /// The completed comparison found a difference; the CLI has already written its report.
    #[error("saved narrative differs from reconstruction at canonical event {index}: {identity}")]
    Diverged {
        /// Zero-based position in the merged canonical identity stream.
        index: u64,
        /// First mismatched, missing, or unexpected identity.
        identity: RunEventIdentity,
    },
}

/// Classification of an observed saved-event difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrativeDifferenceKind {
    /// Reconstruction emitted an event absent from saved output.
    MissingStoredEvent,
    /// Saved output contains an event absent from reconstruction.
    UnexpectedStoredEvent,
    /// Both streams name the identity but disagree on a complete record field.
    ChangedRecord,
}

/// The first difference in canonical tick/kind/metric/island order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NarrativeDifferenceV1 {
    /// Zero-based position in the union of the two ordered identity streams.
    pub index: u64,
    /// Stable identity at the divergence.
    pub identity: RunEventIdentity,
    /// Missing, unexpected, or changed record.
    pub kind: NarrativeDifferenceKind,
    /// First differing serialized field, when both records exist.
    pub field: Option<String>,
    /// Complete independently reconstructed record, when present.
    pub reconstructed: Option<EventRecord>,
    /// Complete saved record, when present.
    pub persisted: Option<EventRecord>,
}

/// Complete comparison of persisted outputs with the current canonical detector.
///
/// A successful return has traversed both complete streams. `equivalent` describes
/// observed record equality, not source-version compatibility or scenario qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NarrativeVerificationV1 {
    /// Version of this result contract.
    pub schema_version: u32,
    /// Exact run, manifest, configuration, policy, and complete input boundary.
    pub input_binding: NarrativeInputBindingV1,
    /// Complete input records independently replayed.
    pub inputs_replayed: u64,
    /// Bounded input pages consumed.
    pub input_pages: u64,
    /// Bounded saved-event pages consumed, including an empty first page.
    pub event_pages: u64,
    /// Complete reconstructed event count, independent of display-ring capacity.
    pub events_reconstructed: u64,
    /// Complete saved event count, with no newest-only cap.
    pub events_persisted: u64,
    /// Records equal in every serialized field.
    pub events_matched: u64,
    /// Reconstructed identities missing from saved output.
    pub events_missing: u64,
    /// Saved identities absent from reconstruction.
    pub events_unexpected: u64,
    /// Shared identities with different complete records.
    pub events_changed: u64,
    /// Authenticated detector policy transitions applied during replay.
    pub policy_changes: u64,
    /// Largest number of events retained while establishing canonical order.
    pub peak_pending_events: u64,
    /// Length-framed BLAKE3 digest of every canonical input record in tick order.
    pub input_digest: String,
    /// Length-framed BLAKE3 digest of reconstructed identity/record pairs in canonical order.
    pub reconstructed_digest: String,
    /// Same digest encoding over the independent complete saved-event stream.
    pub persisted_digest: String,
    /// True only when both complete streams have identical records.
    pub equivalent: bool,
    /// First canonical difference, with both exact records available for diagnosis.
    pub first_difference: Option<NarrativeDifferenceV1>,
}

impl NarrativeVerificationV1 {
    /// Render the complete comparison and its first observed difference.
    #[must_use]
    pub fn markdown(&self) -> String {
        let mut md = String::from("# Saved narrative verification\n\n");
        let _ = writeln!(md, "Run: `{}`\n", self.input_binding.run_id);
        let _ = writeln!(
            md,
            "**{}** Replayed all {} inputs (ticks {}–{}) and compared all {} reconstructed events with all {} saved events.\n",
            if self.equivalent {
                "Equivalent."
            } else {
                "Diverged."
            },
            self.inputs_replayed,
            self.input_binding.first_tick,
            self.input_binding.terminal_tick,
            self.events_reconstructed,
            self.events_persisted,
        );
        let _ = writeln!(
            md,
            "Matched: {}. Missing saved events: {}. Unexpected saved events: {}. Changed records: {}.\n\nInput pages: {}. Event pages: {}. Policy changes: {}. Peak pending sort entries: {}.\n",
            self.events_matched,
            self.events_missing,
            self.events_unexpected,
            self.events_changed,
            self.input_pages,
            self.event_pages,
            self.policy_changes,
            self.peak_pending_events,
        );
        if let Some(difference) = &self.first_difference {
            let _ = writeln!(
                md,
                "First difference at canonical event {}: `{}`, {:?}, field `{}`. The JSON result retains both complete records.\n",
                difference.index,
                timeline_markdown_cell(&difference.identity.to_string()),
                difference.kind,
                difference.field.as_deref().unwrap_or("identity"),
            );
        }
        let _ = writeln!(
            md,
            "Input digest: `{}`\n\nReconstructed digest: `{}`\n\nSaved digest: `{}`\n\nThis comparison uses the current detector and independently stored inputs and outputs. It does not certify a historical build, scenario budgets, or cross-platform equivalence.\n",
            self.input_digest, self.reconstructed_digest, self.persisted_digest,
        );
        md
    }

    /// Require equality after a caller has retained the complete comparison result.
    pub fn require_equivalent(&self) -> Result<(), NarrativeVerificationError> {
        if let Some(difference) = &self.first_difference {
            return Err(NarrativeVerificationError::Diverged {
                index: difference.index,
                identity: difference.identity.clone(),
            });
        }
        if !self.equivalent
            || self.inputs_replayed != self.input_binding.input_count
            || self.events_reconstructed != self.events_matched
            || self.events_persisted != self.events_matched
            || self.events_missing != 0
            || self.events_unexpected != 0
            || self.events_changed != 0
            || self.reconstructed_digest != self.persisted_digest
        {
            return Err(NarrativeVerificationError::IncoherentResult);
        }
        Ok(())
    }
}

/// Complete comparison for one selected island, with its independent construction identity.
///
/// The inner comparison traverses every input and every saved event belonging to this island.
/// It does not certify other islands or claim that an archipelago is one detector stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IslandNarrativeVerificationV1 {
    /// Version of this explicitly scoped result contract.
    pub schema_version: u32,
    /// Selected island, construction configuration and complete input boundary.
    pub input_binding: IslandNarrativeInputBindingV1,
    /// Exact per-island input/output comparison.
    pub verification: NarrativeVerificationV1,
}

impl IslandNarrativeVerificationV1 {
    /// Render the selected island's provenance before the complete comparison.
    #[must_use]
    pub fn markdown(&self) -> String {
        format!(
            "# Island {} narrative verification\n\nIsland configuration digest: `{}`\n\n{}",
            self.input_binding.island_id.0,
            self.input_binding.island_config_digest,
            self.verification.markdown(),
        )
    }

    /// Require coherent selected-island evidence and exact event equality.
    pub fn require_equivalent(&self) -> Result<(), NarrativeVerificationError> {
        if self.schema_version != 1
            || self.input_binding.stream != self.verification.input_binding
            || self
                .verification
                .first_difference
                .as_ref()
                .is_some_and(|difference| {
                    difference.identity.island() != self.input_binding.island_id
                })
        {
            return Err(NarrativeVerificationError::IncoherentResult);
        }
        self.verification.require_equivalent()
    }
}

struct NarrativeInputPages<'a> {
    reader: &'a StorageReader,
    island: Option<FinishedIslandNarrativeInputs<'a>>,
    island_binding: Option<IslandNarrativeInputBindingV1>,
    next_after: Option<NarrativeInputCursorV1>,
    next_island_after: Option<IslandNarrativeInputCursorV1>,
}

impl<'a> NarrativeInputPages<'a> {
    fn new(reader: &'a StorageReader, island: Option<IslandId>) -> Result<Self, AnalyticsError> {
        Ok(Self {
            reader,
            island: island
                .map(|id| reader.island_narrative_inputs(id))
                .transpose()?,
            island_binding: None,
            next_after: None,
            next_island_after: None,
        })
    }

    fn next(&mut self) -> Result<NarrativeInputPageV1, AnalyticsError> {
        if let Some(island) = &self.island {
            let page = island.page_v1(
                self.next_island_after.as_ref(),
                NARRATIVE_RECONSTRUCT_PAGE_SIZE,
                0,
            )?;
            if let Some(previous) = &self.island_binding
                && previous != &page.binding
            {
                return Err(NarrativeVerificationError::SourceBinding.into());
            }
            self.island_binding = Some(page.binding.clone());
            self.next_island_after = page.next_after;
            Ok(NarrativeInputPageV1 {
                binding: page.binding.stream,
                inputs: page.inputs,
                next_after: self
                    .next_island_after
                    .as_ref()
                    .map(|cursor| cursor.input.clone()),
            })
        } else {
            let page = self.reader.narrative_input_page_v1(
                self.next_after.as_ref(),
                NARRATIVE_RECONSTRUCT_PAGE_SIZE,
                0,
            )?;
            self.next_after.clone_from(&page.next_after);
            Ok(page)
        }
    }
}

#[derive(Clone, Copy)]
enum NarrativeComparisonScope {
    SingleWorld,
    SelectedIsland(IslandId),
    ArchipelagoMember(IslandId),
}

impl NarrativeComparisonScope {
    const fn island(self) -> Option<IslandId> {
        match self {
            Self::SingleWorld => None,
            Self::SelectedIsland(id) | Self::ArchipelagoMember(id) => Some(id),
        }
    }

    fn event_page(
        self,
        reader: &StorageReader,
        after: Option<&RunEventCursorV1>,
    ) -> Result<scriptbots_storage::RunEventPageV1, StorageError> {
        match self {
            Self::ArchipelagoMember(id) => {
                reader.island_run_event_page_v1(id, after, NARRATIVE_RECONSTRUCT_PAGE_SIZE)
            }
            Self::SingleWorld | Self::SelectedIsland(_) => {
                reader.run_event_page_v1(after, NARRATIVE_RECONSTRUCT_PAGE_SIZE)
            }
        }
    }
}

struct StoredNarrativeEvents<'a> {
    reader: &'a StorageReader,
    binding: RunEventBindingV1,
    events: std::vec::IntoIter<PersistedRunEvent>,
    next_after: Option<RunEventCursorV1>,
    pages: u64,
    scope: NarrativeComparisonScope,
}

impl<'a> StoredNarrativeEvents<'a> {
    fn new(
        reader: &'a StorageReader,
        input_binding: &NarrativeInputBindingV1,
        scope: NarrativeComparisonScope,
    ) -> Result<Self, AnalyticsError> {
        let page = scope.event_page(reader, None)?;
        if page.binding.run_id != input_binding.run_id
            || page.binding.config_digest != input_binding.config_digest
            || page.binding.manifest_digest != input_binding.manifest_digest
        {
            return Err(NarrativeVerificationError::SourceBinding.into());
        }
        Ok(Self {
            reader,
            binding: page.binding,
            events: page.events.into_iter(),
            next_after: page.next_after,
            pages: 1,
            scope,
        })
    }

    fn next(&mut self) -> Result<Option<PersistedRunEvent>, AnalyticsError> {
        loop {
            if let Some(event) = self.events.next() {
                if let Some(island) = self.scope.island() {
                    if event.identity().island() != island {
                        continue;
                    }
                } else if event.identity().island().0 != 0 {
                    return Err(NarrativeVerificationError::UnsupportedIsland {
                        island: event.identity().island().0,
                    }
                    .into());
                }
                return Ok(Some(event));
            }
            let Some(cursor) = self.next_after.take() else {
                return Ok(None);
            };
            let page = self.scope.event_page(self.reader, Some(&cursor))?;
            if page.binding != self.binding {
                return Err(NarrativeVerificationError::SourceBinding.into());
            }
            increment_narrative_counter(&mut self.pages, "saved event pages")?;
            self.events = page.events.into_iter();
            self.next_after = page.next_after;
        }
    }
}

struct NarrativeComparison<'a> {
    stored: StoredNarrativeEvents<'a>,
    next_stored: Option<PersistedRunEvent>,
    result: NarrativeVerificationV1,
    index: u64,
    last_reconstructed: Option<RunEventIdentity>,
    reconstructed_hash: blake3::Hasher,
    persisted_hash: blake3::Hasher,
}

impl NarrativeComparison<'_> {
    fn take_stored(&mut self) -> Result<Option<PersistedRunEvent>, AnalyticsError> {
        let Some(event) = self.next_stored.take() else {
            return Ok(None);
        };
        increment_narrative_counter(&mut self.result.events_persisted, "saved events")?;
        hash_narrative_value(
            &mut self.persisted_hash,
            &(event.identity(), event.record()),
        )?;
        self.next_stored = self.stored.next()?;
        Ok(Some(event))
    }

    fn difference(
        &mut self,
        identity: RunEventIdentity,
        kind: NarrativeDifferenceKind,
        field: Option<String>,
        reconstructed: Option<EventRecord>,
        persisted: Option<EventRecord>,
    ) {
        if self.result.first_difference.is_none() {
            self.result.first_difference = Some(NarrativeDifferenceV1 {
                index: self.index,
                identity,
                kind,
                field,
                reconstructed,
                persisted,
            });
        }
    }

    fn unexpected(&mut self, event: PersistedRunEvent) -> Result<(), AnalyticsError> {
        increment_narrative_counter(&mut self.result.events_unexpected, "unexpected events")?;
        let (identity, record) = event.into_parts();
        self.difference(
            identity,
            NarrativeDifferenceKind::UnexpectedStoredEvent,
            None,
            None,
            Some(record),
        );
        increment_narrative_counter(&mut self.index, "comparison position")
    }

    fn reconstructed(
        &mut self,
        identity: RunEventIdentity,
        record: EventRecord,
        budget: Option<&mut narrative_budget::BudgetTally<'_>>,
    ) -> Result<(), AnalyticsError> {
        if self
            .last_reconstructed
            .as_ref()
            .is_some_and(|previous| previous >= &identity)
        {
            return Err(NarrativeVerificationError::EventOrder { identity }.into());
        }
        self.last_reconstructed = Some(identity.clone());
        if let Some(tally) = budget {
            tally.event(record.kind, record.tick.0);
        }
        increment_narrative_counter(
            &mut self.result.events_reconstructed,
            "reconstructed events",
        )?;
        hash_narrative_value(&mut self.reconstructed_hash, &(&identity, &record))?;
        while self
            .next_stored
            .as_ref()
            .is_some_and(|event| event.identity() < &identity)
        {
            if let Some(event) = self.take_stored()? {
                self.unexpected(event)?;
            }
        }
        if self
            .next_stored
            .as_ref()
            .is_some_and(|event| event.identity() == &identity)
        {
            if let Some(event) = self.take_stored()? {
                if let Some(field) = narrative_record_difference(&record, event.record())? {
                    increment_narrative_counter(&mut self.result.events_changed, "changed events")?;
                    self.difference(
                        identity,
                        NarrativeDifferenceKind::ChangedRecord,
                        Some(field),
                        Some(record),
                        Some(event.into_parts().1),
                    );
                } else {
                    increment_narrative_counter(&mut self.result.events_matched, "matched events")?;
                }
            }
        } else {
            increment_narrative_counter(&mut self.result.events_missing, "missing events")?;
            self.difference(
                identity,
                NarrativeDifferenceKind::MissingStoredEvent,
                None,
                Some(record),
                None,
            );
        }
        increment_narrative_counter(&mut self.index, "comparison position")
    }
}

fn increment_narrative_counter(
    value: &mut u64,
    counter: &'static str,
) -> Result<(), AnalyticsError> {
    *value = value
        .checked_add(1)
        .ok_or(NarrativeVerificationError::CounterOverflow { counter })?;
    Ok(())
}

fn hash_narrative_value(
    hash: &mut blake3::Hasher,
    value: &impl Serialize,
) -> Result<(), AnalyticsError> {
    let bytes = serde_json::to_vec(value)?;
    let length =
        u64::try_from(bytes.len()).map_err(|_| NarrativeVerificationError::CounterOverflow {
            counter: "encoded record bytes",
        })?;
    hash.update(&length.to_le_bytes());
    hash.update(&bytes);
    Ok(())
}

#[expect(
    clippy::needless_collect,
    reason = "The ordered union selects the same first differing field regardless of which record owns it."
)]
fn narrative_record_difference(
    reconstructed: &EventRecord,
    persisted: &EventRecord,
) -> Result<Option<String>, AnalyticsError> {
    let expected = serde_json::to_value(reconstructed)?;
    let actual = serde_json::to_value(persisted)?;
    // Compare serialized fields, including signed zero and optional subjects. A newly added
    // record field participates automatically instead of silently escaping an old comparator.
    let expected: BTreeMap<String, serde_json::Value> = serde_json::from_value(expected)?;
    let actual: BTreeMap<String, serde_json::Value> = serde_json::from_value(actual)?;
    for field in expected
        .keys()
        .chain(actual.keys())
        .collect::<BTreeSet<_>>()
    {
        if serde_json::to_vec(&expected.get(field))? != serde_json::to_vec(&actual.get(field))? {
            return Ok(Some(field.clone()));
        }
    }
    Ok(None)
}

fn verify_narrative_policy(record: NarrativeInputRecordV1) -> Result<(), AnalyticsError> {
    for (resource, requested) in [
        ("history capacity", record.history_capacity),
        ("event-ring capacity", record.event_capacity),
    ] {
        if requested > NARRATIVE_VERIFICATION_CAPACITY {
            return Err(NarrativeVerificationError::Capacity {
                tick: record.input.tick.0,
                resource,
                requested,
                maximum: NARRATIVE_VERIFICATION_CAPACITY,
            }
            .into());
        }
    }
    Ok(())
}

/// Compare every saved event with an independent replay of every persisted detector input.
///
/// Uses one finished-reader lease, bounded input/event pages, the canonical detector, and
/// an ordered merge. Detector outputs can refer to earlier ticks in their retained window,
/// so only events older than its oldest remaining input are emitted into the merge. The
/// final pending window is flushed at the terminal input. No output cap limits comparison.
///
/// # Errors
///
/// Refuses missing/corrupt inputs, unauthenticated policy changes, invalid event pages,
/// non-default islands, and recorded capacities above [`NARRATIVE_VERIFICATION_CAPACITY`].
/// Observed record differences return a complete result with `equivalent = false`.
pub fn verify_narrative(reader: &StorageReader) -> Result<NarrativeVerificationV1, AnalyticsError> {
    require_single_world_narrative(reader)?;
    verify_narrative_inputs(reader, NarrativeComparisonScope::SingleWorld, None)
        .map(|(verification, _)| verification)
}

fn require_single_world_narrative(reader: &StorageReader) -> Result<(), AnalyticsError> {
    for island in reader.archipelago_islands()? {
        if island.island_id != 0 {
            return Err(NarrativeVerificationError::UnsupportedIsland {
                island: island.island_id,
            }
            .into());
        }
    }
    Ok(())
}

/// Independently reconstruct and compare every narrative event from one configured island.
///
/// Requires complete consecutive inputs through that island's own terminal tick, retained
/// construction metadata, and one immutable finished-run lease. Saved events from other
/// islands are traversed and validated but never attributed to the selected detector.
/// The complete selected event stream is compared, independently of display output limits.
pub fn verify_island_narrative(
    reader: &StorageReader,
    island: IslandId,
) -> Result<IslandNarrativeVerificationV1, AnalyticsError> {
    compare_island_narrative(reader, NarrativeComparisonScope::SelectedIsland(island))
}

fn compare_island_narrative(
    reader: &StorageReader,
    scope: NarrativeComparisonScope,
) -> Result<IslandNarrativeVerificationV1, AnalyticsError> {
    let (verification, binding) = verify_narrative_inputs(reader, scope, None)?;
    let input_binding = binding.ok_or(NarrativeVerificationError::SourceBinding)?;
    Ok(IslandNarrativeVerificationV1 {
        schema_version: 1,
        input_binding,
        verification,
    })
}

/// Independent comparisons for all configured islands, in ascending ID order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchipelagoNarrativeVerificationV1 {
    /// Version of the aggregate result format.
    pub schema_version: u32,
    /// Selected durable run.
    pub run_id: RunId,
    /// True when every configured island matched its saved outputs.
    pub equivalent: bool,
    /// Complete per-island comparisons with independent source cuts.
    pub islands: Vec<IslandNarrativeVerificationV1>,
}

impl ArchipelagoNarrativeVerificationV1 {
    /// Require complete record equality for every island in the returned comparison.
    pub fn require_equivalent(&self) -> Result<(), NarrativeVerificationError> {
        let Some(first) = self.islands.first() else {
            return Err(NarrativeVerificationError::IncoherentResult);
        };
        if self.schema_version != 1
            || self.islands.len() > scriptbots_runtime::MAX_ISLANDS
            || self
                .islands
                .windows(2)
                .any(|pair| pair[0].input_binding.island_id >= pair[1].input_binding.island_id)
            || self.islands.iter().any(|result| {
                let stream = &result.input_binding.stream;
                stream.run_id != self.run_id
                    || stream.manifest_digest != first.input_binding.stream.manifest_digest
                    || stream.config_digest != first.input_binding.stream.config_digest
            })
            || self.equivalent
                != self
                    .islands
                    .iter()
                    .all(|result| result.verification.equivalent)
        {
            return Err(NarrativeVerificationError::IncoherentResult);
        }
        for result in &self.islands {
            result.require_equivalent()?;
        }
        Ok(())
    }

    /// Render every island's source cut and any observed difference.
    #[must_use]
    pub fn markdown(&self) -> String {
        let mut result = format!(
            "# Archipelago narrative verification\n\nRun `{}` compared {} configured islands. Overall result: **{}**.\n",
            self.run_id,
            self.islands.len(),
            if self.equivalent {
                "equivalent"
            } else {
                "diverged"
            }
        );
        for island in &self.islands {
            let _ = write!(result, "\n{}", island.markdown());
        }
        result
    }
}

/// Compare all configured island narratives on one immutable finished-run lease.
///
/// Membership is checked against inputs, tick summaries and saved events before
/// replay. Each independent detector is released before the next island. A
/// divergent output does not short-circuit comparison of subsequent islands.
/// Unreadable evidence returns an error with the affected island and typed cause.
pub fn verify_archipelago_narrative(
    reader: &StorageReader,
) -> Result<ArchipelagoNarrativeVerificationV1, AnalyticsError> {
    let ids = reader.finished_narrative_island_ids()?;
    let mut islands = Vec::with_capacity(ids.len());
    for id in ids {
        let comparison =
            compare_island_narrative(reader, NarrativeComparisonScope::ArchipelagoMember(id))
                .map_err(|source| AnalyticsError::IslandEvidence {
                    island: id.0,
                    source: Box::new(source),
                })?;
        islands.push(comparison);
    }
    Ok(ArchipelagoNarrativeVerificationV1 {
        schema_version: 1,
        run_id: reader.run_id(),
        equivalent: islands.iter().all(|result| result.verification.equivalent),
        islands,
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "keep the independent complete-stream replay and canonical merge boundary together"
)]
fn verify_narrative_inputs(
    reader: &StorageReader,
    scope: NarrativeComparisonScope,
    mut budget: Option<&mut narrative_budget::BudgetTally<'_>>,
) -> Result<
    (
        NarrativeVerificationV1,
        Option<IslandNarrativeInputBindingV1>,
    ),
    AnalyticsError,
> {
    let island = scope.island();
    let mut inputs = NarrativeInputPages::new(reader, island)?;
    let mut page = inputs.next()?;
    let binding = page.binding.clone();
    let first = page
        .inputs
        .first()
        .ok_or(StorageError::NarrativeInputStream(
            NarrativeInputStreamError::MissingEvidence {
                first_offending_tick: binding.first_tick,
            },
        ))?;
    verify_narrative_policy(*first)?;
    let mut replay = NarrativeReplay::new(first.replay_policy()?)?;
    let mut policy = NarrativeInputPolicyV1::from(*first);
    let mut stored = StoredNarrativeEvents::new(reader, &binding, scope)?;
    let next_stored = stored.next()?;
    let mut comparison = NarrativeComparison {
        stored,
        next_stored,
        result: NarrativeVerificationV1 {
            schema_version: NARRATIVE_VERIFICATION_SCHEMA_VERSION,
            input_binding: binding.clone(),
            inputs_replayed: 0,
            input_pages: 0,
            event_pages: 0,
            events_reconstructed: 0,
            events_persisted: 0,
            events_matched: 0,
            events_missing: 0,
            events_unexpected: 0,
            events_changed: 0,
            policy_changes: 0,
            peak_pending_events: 0,
            input_digest: String::new(),
            reconstructed_digest: String::new(),
            persisted_digest: String::new(),
            equivalent: false,
            first_difference: None,
        },
        index: 0,
        last_reconstructed: None,
        reconstructed_hash: blake3::Hasher::new_derive_key("scriptbots.narrative.verify.v1.events"),
        persisted_hash: blake3::Hasher::new_derive_key("scriptbots.narrative.verify.v1.events"),
    };
    let mut input_hash = blake3::Hasher::new_derive_key("scriptbots.narrative.verify.v1.inputs");
    let mut pending = BTreeMap::new();
    loop {
        increment_narrative_counter(&mut comparison.result.input_pages, "input pages")?;
        for record in page.inputs {
            verify_narrative_policy(record)?;
            replay_narrative_record(&mut replay, record)?;
            hash_narrative_value(&mut input_hash, &record)?;
            increment_narrative_counter(&mut comparison.result.inputs_replayed, "inputs")?;
            let next_policy = NarrativeInputPolicyV1::from(record);
            if next_policy != policy {
                increment_narrative_counter(
                    &mut comparison.result.policy_changes,
                    "policy changes",
                )?;
                policy = next_policy;
            }
            let oldest = replay
                .history()
                .front()
                .map_or(record.input.tick.0, |input| input.tick.0);
            if let Some(tally) = budget.as_deref_mut() {
                tally.input(record, oldest);
            }
            for event in replay.drain_pending_persistence() {
                if event.tick.0 < oldest || event.tick > record.input.tick {
                    return Err(NarrativeVerificationError::EventOutsideHistory {
                        tick: event.tick.0,
                        oldest,
                        completed: record.input.tick.0,
                    }
                    .into());
                }
                let identity =
                    RunEventIdentity::from_island_record(&event, island.unwrap_or(IslandId(0)));
                if pending.contains_key(&identity) {
                    return Err(NarrativeVerificationError::EventOrder { identity }.into());
                }
                let requested = u64::try_from(pending.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(1);
                if requested > NARRATIVE_VERIFICATION_CAPACITY {
                    return Err(NarrativeVerificationError::Capacity {
                        tick: record.input.tick.0,
                        resource: "pending canonical events",
                        requested,
                        maximum: NARRATIVE_VERIFICATION_CAPACITY,
                    }
                    .into());
                }
                comparison.result.peak_pending_events =
                    comparison.result.peak_pending_events.max(requested);
                pending.insert(identity, event);
            }
            while pending
                .first_key_value()
                .is_some_and(|(identity, _)| identity.tick().0 < oldest)
            {
                if let Some((identity, event)) = pending.pop_first() {
                    comparison.reconstructed(identity, event, budget.as_deref_mut())?;
                }
            }
        }
        if page.next_after.is_none() {
            break;
        }
        page = inputs.next()?;
        if page.binding != binding {
            return Err(NarrativeVerificationError::SourceBinding.into());
        }
    }
    if comparison.result.inputs_replayed != binding.input_count {
        return Err(NarrativeVerificationError::IncompleteInputs {
            actual: comparison.result.inputs_replayed,
            expected: binding.input_count,
        }
        .into());
    }
    for (identity, event) in pending {
        comparison.reconstructed(identity, event, budget.as_deref_mut())?;
    }
    while let Some(event) = comparison.take_stored()? {
        comparison.unexpected(event)?;
    }
    comparison.result.event_pages = comparison.stored.pages;
    comparison.result.input_digest = input_hash.finalize().to_hex().to_string();
    comparison.result.reconstructed_digest = comparison
        .reconstructed_hash
        .finalize()
        .to_hex()
        .to_string();
    comparison.result.persisted_digest = comparison.persisted_hash.finalize().to_hex().to_string();
    comparison.result.equivalent = comparison.result.first_difference.is_none();
    if comparison.result.equivalent {
        comparison.result.require_equivalent()?;
    }
    Ok((comparison.result, inputs.island_binding))
}

/// `narrative-reconstruct`: independently replay the complete persisted detector input stream.
struct NarrativeReconstruct;

#[derive(Debug, Serialize)]
struct NarrativeReconstructionMachine {
    input_binding: NarrativeInputBindingV1,
    #[serde(skip_serializing_if = "Option::is_none")]
    island_input_binding: Option<IslandNarrativeInputBindingV1>,
    selection: RunEventSelection,
    events_matching_selection: u64,
    policy_changes: u64,
    final_policy: NarrativeInputPolicyV1,
    inputs_replayed: u64,
    input_pages: u64,
    events_reconstructed: u64,
    event_counts_scope: &'static str,
    event_counts: Vec<(String, u64)>,
    events: Vec<EventRecord>,
    truncated_to: Option<usize>,
    history_inputs_evicted: u64,
    detector_events_evicted: u64,
}

impl Report for NarrativeReconstruct {
    fn name(&self) -> &'static str {
        "narrative-reconstruct"
    }

    fn description(&self) -> &'static str {
        "Independently reconstruct narrative events from complete persisted detector inputs"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&["limit", "island_id", "from_tick", "to_tick"])?;
        let selection = timeline_selection(params)?;
        if let (Some(start), Some(end)) = (selection.from_tick, selection.to_tick)
            && start >= end
        {
            return Err(AnalyticsError::BadParam {
                name: "to_tick".to_owned(),
                reason: "must be greater than from_tick".to_owned(),
            });
        }
        let limit = timeline_limit(params, NARRATIVE_TIMELINE_MAX_LIMIT)?;
        let read_started = Instant::now();
        let machine = reconstruct_narrative(&cx.reader, limit, selection)?;
        log_report_stage("reconstruct", &read_started, machine.events.len());

        let render_started = Instant::now();
        let mut md = String::from("# Narrative reconstruction\n\n");
        let binding = &machine.input_binding;
        let _ = writeln!(md, "Run: `{}`\n", binding.run_id);
        if let Some(selected) = &machine.island_input_binding {
            let _ = writeln!(
                md,
                "Selected island: **{}**. Effective configuration digest: `{}`. Every input and reconstructed event below belongs to this island.\n",
                selected.island_id.0, selected.island_config_digest,
            );
        }
        let _ = writeln!(
            md,
            "Replayed all {} detector inputs from tick {} through {} in {} bounded pages. The initial recorded policy uses an interval of {} ticks, {} history entries, and an event ring of {}.\n",
            machine.inputs_replayed,
            binding.first_tick,
            binding.terminal_tick,
            machine.input_pages,
            binding.policy.narrative_interval,
            binding.policy.history_capacity,
            binding.policy.event_capacity,
        );
        let _ = writeln!(
            md,
            "Applied {} authenticated policy changes at their completed tick boundaries, preserving detector cooldowns. The final policy uses an interval of {} ticks, {} history entries, and an event ring of {}.\n",
            machine.policy_changes,
            machine.final_policy.narrative_interval,
            machine.final_policy.history_capacity,
            machine.final_policy.event_capacity,
        );
        let _ = writeln!(
            md,
            "Reconstructed {} events with the current detector implementation, independently of persisted narrative output rows. Event counts cover the {}; historical equivalence across different source revisions is not asserted.\n",
            machine.events_reconstructed,
            if machine.island_input_binding.is_some() {
                "complete selected island"
            } else {
                "complete run"
            },
        );
        if let Some(from) = machine.selection.from_tick {
            let _ = writeln!(md, "From event tick {from} (inclusive).\n");
        }
        if let Some(to) = machine.selection.to_tick {
            let _ = writeln!(md, "Before event tick {to} (exclusive).\n");
        }
        if machine.events_reconstructed == 0 {
            let _ = writeln!(
                md,
                "_The complete recorded input stream produced no narrative events._"
            );
        } else if machine.events_matching_selection == 0 {
            let _ = writeln!(md, "_No reconstructed events fall in this tick range._");
        } else if machine.events.is_empty() {
            let _ = writeln!(
                md,
                "_Events were reconstructed; limit=0 requested an empty output window._"
            );
        } else {
            let _ = writeln!(md, "| tick | kind | severity | metric | narrative |");
            let _ = writeln!(md, "|---|---|---|---|---|");
            for event in &machine.events {
                let _ = writeln!(
                    md,
                    "| {} | {} | {:.3} | {} | {} |",
                    event.tick.0,
                    event.kind.as_str(),
                    event.severity,
                    timeline_markdown_cell(&event.metric),
                    timeline_markdown_cell(&event.human_text),
                );
            }
        }
        if let Some(count) = machine.truncated_to {
            let _ = writeln!(
                md,
                "\n_Showing the newest {count} of {} matching events in canonical tick/kind/metric order._",
                machine.events_matching_selection
            );
        }
        let mut output = base_output(
            self.name(),
            cx,
            machine.events.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = NARRATIVE_RECONSTRUCT_SCHEMA_VERSION;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

fn reconstruct_narrative(
    reader: &StorageReader,
    limit: usize,
    selection: RunEventSelection,
) -> Result<NarrativeReconstructionMachine, AnalyticsError> {
    // This finished-reader API validates the entire input stream before returning
    // its first page. A missing stream is a scientific refusal, not a quiet run.
    let mut inputs = NarrativeInputPages::new(reader, selection.island_id)?;
    let mut page = inputs.next()?;
    let binding = page.binding.clone();
    let first = page
        .inputs
        .first()
        .ok_or(StorageError::NarrativeInputStream(
            NarrativeInputStreamError::MissingEvidence {
                first_offending_tick: binding.first_tick,
            },
        ))?;
    let mut replay = NarrativeReplay::new(first.replay_policy()?)?;
    let mut final_policy = NarrativeInputPolicyV1::from(*first);
    let mut policy_changes = 0_u64;
    let mut inputs_replayed = 0_u64;
    let mut input_pages = 0_u64;
    let mut events_reconstructed = 0_u64;
    let mut events_matching_selection = 0_u64;
    let mut counts = BTreeMap::new();
    let mut events = BTreeMap::new();
    loop {
        input_pages = input_pages.saturating_add(1);
        for record in page.inputs {
            let policy = NarrativeInputPolicyV1::from(record);
            replay_narrative_record(&mut replay, record)?;
            if policy != final_policy {
                policy_changes = policy_changes.saturating_add(1);
                final_policy = policy;
            }
            inputs_replayed = inputs_replayed.saturating_add(1);
            // Drain each tick so complete-run counting neither depends on the
            // production event-ring capacity nor accumulates an unbounded tail.
            for event in replay.drain_pending_persistence() {
                events_reconstructed = events_reconstructed.saturating_add(1);
                *counts.entry(event.kind.as_str()).or_insert(0_u64) += 1;
                // A detector pass can report an earlier transition in its history.
                // Filter the emitted event, never the input tick that revealed it.
                if selection.from_tick.is_some_and(|from| event.tick.0 < from)
                    || selection.to_tick.is_some_and(|to| event.tick.0 >= to)
                {
                    continue;
                }
                events_matching_selection += 1;
                events.insert(RunEventIdentity::from_record(&event), event);
                if events.len() > limit {
                    events.pop_first();
                }
            }
        }
        if page.next_after.is_none() {
            break;
        }
        page = inputs.next()?;
        if page.binding != binding {
            return Err(NarrativeVerificationError::SourceBinding.into());
        }
    }
    Ok(NarrativeReconstructionMachine {
        input_binding: binding,
        island_input_binding: inputs.island_binding,
        selection,
        events_matching_selection,
        policy_changes,
        final_policy,
        inputs_replayed,
        input_pages,
        events_reconstructed,
        event_counts_scope: if selection.island_id.is_some() {
            "complete_island"
        } else {
            "complete_run"
        },
        event_counts: counts
            .into_iter()
            .map(|(kind, count)| (kind.to_owned(), count))
            .collect(),
        events: events.into_values().collect(),
        truncated_to: (events_matching_selection > u64::try_from(limit).unwrap_or(u64::MAX))
            .then_some(limit),
        history_inputs_evicted: replay.dropped_inputs(),
        detector_events_evicted: replay.dropped_events(),
    })
}

fn replay_narrative_record(
    replay: &mut NarrativeReplay,
    record: NarrativeInputRecordV1,
) -> Result<(), AnalyticsError> {
    // StorageReader authenticates revision/policy transitions against the owner
    // journal before returning a page. Reuse the live tick-boundary retention
    // semantics without resetting history, event identities or cooldown state.
    record.validate()?;
    replay.push_with_policy(record.input, record.replay_policy()?)?;
    Ok(())
}

#[cfg(test)]
mod narrative_reconstruction_tests {
    use super::*;
    use scriptbots_core::narrative::NarrativeInputV1;

    #[test]
    fn replay_applies_policy_changes_and_rejects_invalid_records_atomically() {
        let original = NarrativeInputRecordV1 {
            record_schema_version: 1,
            input: NarrativeInputV1::new(Tick(1), 12, 1.0, 0).expect("valid input"),
            config_revision: 0,
            narrative_interval: 16,
            history_capacity: 128,
            event_capacity: 32,
        };
        let mut replay =
            NarrativeReplay::new(original.replay_policy().expect("policy")).expect("replay");
        replay_narrative_record(&mut replay, original).expect("first input");
        let next = NarrativeInputRecordV1 {
            input: NarrativeInputV1::new(Tick(2), 12, 1.0, 0).expect("valid input"),
            config_revision: 1,
            ..original
        };
        for changed in [
            NarrativeInputRecordV1 {
                record_schema_version: original.record_schema_version + 1,
                ..next
            },
            NarrativeInputRecordV1 {
                history_capacity: 0,
                ..next
            },
            NarrativeInputRecordV1 {
                input: original.input,
                narrative_interval: 0,
                history_capacity: 1,
                event_capacity: 0,
                ..next
            },
        ] {
            assert!(matches!(
                replay_narrative_record(&mut replay, changed),
                Err(AnalyticsError::NarrativeInput(_))
            ));
            assert_eq!(replay.policy(), original.replay_policy().unwrap());
            assert_eq!(replay.history().len(), 1);
            assert_eq!(replay.history().front(), Some(&original.input));
        }
        replay_narrative_record(&mut replay, next)
            .expect("an unrelated authenticated config revision preserves detector policy");
        assert_eq!(replay.history().len(), 2);
        let smaller = NarrativeInputRecordV1 {
            input: NarrativeInputV1::new(Tick(3), 12, 1.0, 0).unwrap(),
            config_revision: 2,
            narrative_interval: 0,
            history_capacity: 1,
            event_capacity: 0,
            ..next
        };
        replay_narrative_record(&mut replay, smaller).expect("authenticated retention change");
        assert_eq!(replay.policy(), smaller.replay_policy().unwrap());
        assert_eq!(replay.history().len(), 1);
        assert_eq!(replay.history().front(), Some(&smaller.input));
        assert_eq!(replay.dropped_inputs(), 2);
        let resumed = NarrativeInputRecordV1 {
            input: NarrativeInputV1::new(Tick(4), 12, 1.0, 0).unwrap(),
            config_revision: 3,
            ..next
        };
        replay_narrative_record(&mut replay, resumed).expect("re-enable detector without reset");
        assert_eq!(replay.policy(), original.replay_policy().unwrap());
        assert_eq!(replay.history().len(), 2);
        assert_eq!(replay.history().front(), Some(&smaller.input));
        assert_eq!(replay.history().back(), Some(&resumed.input));
        assert_eq!(replay.dropped_inputs(), 2);
    }
}

/// `narrative-timeline`: complete typed explanations in canonical identity order.
struct NarrativeTimeline;

#[derive(Debug, Serialize)]
struct NarrativeTimelineMachine {
    run_id: String,
    selection: RunEventSelection,
    page_mode: &'static str,
    next_page: Option<TimelineContinuation>,
    event_counts_scope: &'static str,
    event_counts: Vec<(String, u64)>,
    events: Vec<PersistedRunEvent>,
    truncated_to: Option<usize>,
}

/// Continue with the original selection and revalidate the exact retained row.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimelineContinuation {
    selection: RunEventSelection,
    after: RunEventCursorV1,
}

fn timeline_selection(params: &ReportParams) -> Result<RunEventSelection, AnalyticsError> {
    Ok(RunEventSelection {
        island_id: params
            .get("island_id")
            .map(|id| {
                id.parse::<u32>()
                    .map(IslandId)
                    .map_err(|err| AnalyticsError::BadParam {
                        name: "island_id".to_owned(),
                        reason: err.to_string(),
                    })
            })
            .transpose()?,
        from_tick: params.get_u64("from_tick")?,
        to_tick: params.get_u64("to_tick")?,
    })
}

fn saved_timeline_page(
    reader: &StorageReader,
    params: &ReportParams,
) -> Result<NarrativeTimelineMachine, AnalyticsError> {
    params.validate_keys(&["limit", "from_tick", "to_tick", "island_id", "page"])?;
    let limit = timeline_limit(params, NARRATIVE_TIMELINE_EVENT_LIMIT)?;
    let mut selection = timeline_selection(params)?;
    let (events, truncated_to, next_page, page_mode) = if let Some(page) = params.get("page") {
        let after = if page == "first" {
            None
        } else {
            if selection != RunEventSelection::default() {
                return Err(AnalyticsError::BadParam {
                    name: "page".to_owned(),
                    reason: "a continuation already specifies its tick range and island".to_owned(),
                });
            }
            let continuation: TimelineContinuation =
                serde_json::from_str(page).map_err(|error| AnalyticsError::BadParam {
                    name: "page".to_owned(),
                    reason: error.to_string(),
                })?;
            selection = continuation.selection;
            Some(continuation.after)
        };
        let page = reader.selected_run_event_page(after.as_ref(), limit, selection)?;
        let next_page = page
            .next_after
            .map(|after| TimelineContinuation { selection, after });
        (page.events, None, next_page, "forward")
    } else {
        let mut events = reader.recent_selected_run_events(limit + 1, selection)?;
        let truncated_to = (events.len() > limit).then_some(limit);
        if truncated_to.is_some() {
            events.remove(0);
        }
        (events, truncated_to, None, "newest")
    };
    let mut counts = BTreeMap::new();
    for event in &events {
        *counts
            .entry(event.record().kind.as_str().to_owned())
            .or_insert(0_u64) += 1;
    }
    Ok(NarrativeTimelineMachine {
        run_id: reader.run_id().to_string(),
        selection,
        page_mode,
        next_page,
        events,
        truncated_to,
        event_counts_scope: "returned_page",
        event_counts: counts.into_iter().collect(),
    })
}

impl Report for NarrativeTimeline {
    fn name(&self) -> &'static str {
        "narrative-timeline"
    }

    fn description(&self) -> &'static str {
        "Typed narrative events with canonical identities, subjects, evidence, and explanations"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        let read_started = Instant::now();
        let machine = saved_timeline_page(&cx.reader, params)?;
        log_report_stage("read", &read_started, machine.events.len());

        let render_started = Instant::now();
        let mut md = String::from("# Narrative timeline\n\n");
        let _ = writeln!(md, "Run: `{}`\n", machine.run_id);
        if let Some(island) = machine.selection.island_id {
            let _ = writeln!(md, "Selected island: **{}**.\n", island.0);
        }
        if let Some(from) = machine.selection.from_tick {
            let _ = writeln!(md, "From tick {from} (inclusive).\n");
        }
        if let Some(to) = machine.selection.to_tick {
            let _ = writeln!(md, "Before tick {to} (exclusive).\n");
        }
        if machine.events.is_empty() {
            let message = if machine.truncated_to.is_some() {
                "_Narrative events are present; limit=0 requested an empty page._"
            } else {
                "_No narrative events matched this page of the selected history._"
            };
            let _ = writeln!(md, "{message}");
        } else {
            let _ = writeln!(
                md,
                "| tick | island | kind | severity | metric | narrative |"
            );
            let _ = writeln!(md, "|---|---|---|---|---|---|");
            for event in &machine.events {
                let record = event.record();
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {:.3} | {} | {} |",
                    record.tick.0,
                    event.identity().island().0,
                    record.kind.as_str(),
                    record.severity,
                    timeline_markdown_cell(&record.metric),
                    timeline_markdown_cell(&record.human_text),
                );
            }
        }
        if let Some(count) = machine.truncated_to {
            let _ = writeln!(
                md,
                "\n_Showing the newest {count} events; older events are omitted. Kind counts describe this page only._"
            );
        }
        if machine.next_page.is_some() {
            let _ = writeln!(
                md,
                "\n_More matching events follow. Pass the JSON report's `machine.next_page` as the next `page` parameter._"
            );
        }
        let mut output = base_output(
            self.name(),
            cx,
            machine.events.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = NARRATIVE_TIMELINE_SCHEMA_VERSION;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

fn timeline_markdown_cell(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\\', "\\\\")
        .replace('|', "\\|")
        .replace(['\r', '\n'], " ")
}

/// `replay-timeline`: bounded low-level replay records and whole-run kind counts.
struct ReplayTimeline;

#[derive(Debug, Serialize)]
struct TimelineMachine {
    run_id: String,
    selection: RunEventSelection,
    page_mode: &'static str,
    next_page: Option<String>,
    events_matching_selection: u64,
    event_counts_scope: &'static str,
    event_counts: Vec<(String, u64)>,
    events: Vec<PersistedReplayEvent>,
    truncated_to: Option<usize>,
}

fn saved_replay_page(
    reader: &StorageReader,
    params: &ReportParams,
) -> Result<TimelineMachine, AnalyticsError> {
    params.validate_keys(&["limit", "from_tick", "to_tick", "island_id", "page"])?;
    let limit = timeline_limit(params, NARRATIVE_TIMELINE_MAX_LIMIT)?;
    let mut selection = timeline_selection(params)?;
    let read_started = Instant::now();
    let (events, next_page, page_mode) = if let Some(page) = params.get("page") {
        let cursor = if page == "first" {
            None
        } else {
            if selection != RunEventSelection::default() {
                return Err(AnalyticsError::BadParam {
                    name: "page".to_owned(),
                    reason: "a continuation already specifies its tick range and island".to_owned(),
                });
            }
            let cursor: ReplayTimelineCursor =
                serde_json::from_str(page).map_err(|error| AnalyticsError::BadParam {
                    name: "page".to_owned(),
                    reason: error.to_string(),
                })?;
            selection = cursor.selection;
            Some(cursor)
        };
        let (events, next) = reader.replay_timeline_page(limit, selection, cursor.as_ref())?;
        // Keep the continuation opaque through JSON readers with binary64 numbers.
        (
            events,
            next.as_ref().map(serde_json::to_string).transpose()?,
            "forward",
        )
    } else {
        (
            reader.recent_selected_replay_events(limit, selection)?,
            None,
            "newest",
        )
    };
    let counts = reader.selected_replay_event_counts(selection)?;
    let total = counts
        .iter()
        .fold(0_u64, |sum, count| sum.saturating_add(count.count));
    log_report_stage("read", &read_started, events.len());

    Ok(TimelineMachine {
        run_id: reader.run_id().to_string(),
        selection,
        page_mode,
        next_page,
        events_matching_selection: total,
        event_counts_scope: if selection == RunEventSelection::default() {
            "complete_run"
        } else {
            "matching_selection"
        },
        event_counts: counts
            .iter()
            .map(|c| (c.event_type.clone(), c.count))
            .collect(),
        events,
        truncated_to: (page_mode == "newest" && total > u64::try_from(limit).unwrap_or(u64::MAX))
            .then_some(limit),
    })
}

impl Report for ReplayTimeline {
    fn name(&self) -> &'static str {
        "replay-timeline"
    }

    fn description(&self) -> &'static str {
        "Chronological low-level replay events and kind counts for a selected run, island and tick range"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        let machine = saved_replay_page(&cx.reader, params)?;
        let render_started = Instant::now();
        let mut md = String::from("# Replay timeline\n\n");
        let _ = writeln!(md, "Run: `{}`\n", machine.run_id);
        if let Some(island) = machine.selection.island_id {
            let _ = writeln!(md, "Selected island: {}.\n", island.0);
        }
        if let Some(from) = machine.selection.from_tick {
            let _ = writeln!(md, "From tick {from} (inclusive).\n");
        }
        if let Some(to) = machine.selection.to_tick {
            let _ = writeln!(md, "Before tick {to} (exclusive).\n");
        }
        if machine.events.is_empty() {
            if machine.events_matching_selection == 0 {
                let _ = writeln!(md, "_No replay events match this selection._");
            } else if machine.truncated_to == Some(0) {
                let _ = writeln!(
                    md,
                    "_Matching replay events: {}. The requested output limit is zero._",
                    machine.events_matching_selection
                );
            } else {
                let _ = writeln!(md, "_End of the selected replay stream._");
            }
        } else {
            let _ = writeln!(md, "| tick | island | seq | event |");
            let _ = writeln!(md, "|---|---|---|---|");
            for row in &machine.events {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | `{}` |",
                    row.tick,
                    row.island_id.0,
                    row.seq,
                    timeline_markdown_cell(&serde_json::to_string(&row.event)?)
                );
            }
        }
        if machine.next_page.is_some() {
            let _ = writeln!(
                md,
                "\n_More matching replay events follow. Continue with the JSON next_page token._"
            );
        } else if let Some(t) = machine.truncated_to
            && t > 0
        {
            let _ = writeln!(
                md,
                "\n_Showing the newest {t} of {} matching events._",
                machine.events_matching_selection
            );
        }

        let mut output = base_output(
            self.name(),
            cx,
            machine.events.len(),
            serde_json::to_value(&machine)?,
            md,
        )?;
        output.schema_version = REPLAY_TIMELINE_SCHEMA_VERSION;
        log_report_stage("render", &render_started, output.row_count);
        Ok(output)
    }
}

fn timeline_limit(params: &ReportParams, maximum: usize) -> Result<usize, AnalyticsError> {
    let limit = params
        .get_usize("limit")?
        .unwrap_or(NARRATIVE_TIMELINE_DEFAULT_LIMIT);
    if limit > maximum {
        return Err(AnalyticsError::BadParam {
            name: "limit".to_owned(),
            reason: format!("must be at most {maximum}"),
        });
    }
    Ok(limit)
}

#[cfg(test)]
#[allow(clippy::all, clippy::pedantic, clippy::nursery)]
mod phenotype_tests {
    use super::*;

    const RUN_A: &str = "0000000000000000000000000000000a";
    const RUN_B: &str = "0000000000000000000000000000000b";

    fn observation(
        uid: u64,
        tick: u64,
        velocity: (f64, f64),
        herbivore: f64,
        sensing: f64,
    ) -> RunScopedAgentObservationV1 {
        RunScopedAgentObservationV1 {
            run_id: RUN_A.to_owned(),
            tick,
            agent_uid: AgentUid(uid),
            velocity_x: velocity.0,
            velocity_y: velocity.1,
            herbivore_tendency: herbivore,
            trait_smell: sensing,
            trait_sound: sensing,
            trait_hearing: sensing,
            trait_eye: sensing,
            trait_blood: sensing,
        }
    }

    fn arrival(
        uid: u64,
        tick: u64,
        parent_a: Option<u64>,
        parent_b: Option<u64>,
    ) -> RunScopedArrivalV1 {
        RunScopedArrivalV1 {
            run_id: RUN_A.to_owned(),
            tick,
            agent_uid: AgentUid(uid),
            parent_a: parent_a.map(AgentUid),
            parent_b: parent_b.map(AgentUid),
        }
    }

    fn interaction(
        tick: u64,
        seq: u64,
        kind: &str,
        actor: u64,
        target: u64,
        magnitude: f64,
    ) -> RunScopedInteractionV1 {
        RunScopedInteractionV1 {
            run_id: RUN_A.to_owned(),
            tick,
            seq,
            kind: kind.to_owned(),
            actor: AgentUid(actor),
            target: AgentUid(target),
            magnitude: Some(magnitude),
        }
    }

    fn fixture() -> PhenotypeLedgerV1 {
        PhenotypeLedgerV1 {
            schema_id: PHENOTYPE_FEATURE_SCHEMA_ID_V1.to_owned(),
            schema_digest: PHENOTYPE_FEATURE_SCHEMA_V1.digest().expect("schema digest"),
            config_digest: "config-a".to_owned(),
            run_id: RUN_A.to_owned(),
            window: PhenotypeTickWindowV1 {
                start_tick: 0,
                end_tick: 4,
            },
            observations: vec![
                observation(1, 0, (3.0, 4.0), 0.25, 1.0),
                observation(1, 1, (0.0, 0.0), 0.5, 3.0),
                observation(2, 1, (0.0, 2.0), 0.8, 2.0),
                observation(3, 2, (1.0, 0.0), 0.5, 1.5),
            ],
            interactions: vec![
                interaction(1, 100, "combat", 1, 2, 2.0),
                interaction(2, 101, "food_share", 1, 2, 3.0),
                interaction(3, 102, "combat", 2, 1, 1.0),
            ],
            arrivals: vec![
                arrival(1, 0, None, None),
                arrival(2, 0, None, None),
                arrival(3, 2, Some(1), Some(2)),
            ],
            interaction_capture: RunScopedInteractionCaptureV1 {
                run_id: RUN_A.to_owned(),
                observed: 3,
                persisted: 3,
                sampled_out: 0,
                truncated: 0,
            },
        }
    }

    fn row(analysis: &PhenotypeInteractionAnalysisV1, uid: u64) -> &PhenotypeFeatureRowV1 {
        analysis
            .features
            .iter()
            .find(|row| row.agent_uid == AgentUid(uid))
            .expect("feature row")
    }

    #[test]
    fn schema_axes_pin_ids_units_evidence_and_order() {
        let axes = PHENOTYPE_FEATURE_SCHEMA_V1.axes;
        assert_eq!(
            axes.map(|axis| axis.id),
            [
                "movement.speed.mean",
                "diet.herbivore_trait.mean",
                "sensing.trait_modifier.mean",
                "interaction.combat.actor_rate",
                "interaction.food_share.actor_rate",
                "reproduction.parent_rate",
            ]
        );
        assert_eq!(axes[0].unit, "world_unit_per_tick");
        assert_eq!(axes[1].unit, "ratio");
        assert_eq!(axes[2].unit, "trait_multiplier");
        assert_eq!(axes[3].unit, "event_per_tick");
        assert_eq!(axes[4].unit, "event_per_tick");
        assert_eq!(axes[5].unit, "offspring_per_tick");
        assert_eq!(axes[1].evidence, FeatureEvidenceV1::PersistedTraitProxy);
        assert_eq!(axes[2].evidence, FeatureEvidenceV1::PersistedTraitProxy);
    }

    #[test]
    fn derives_every_axis_and_directed_edge_from_audited_ledger() {
        let analysis = extract_phenotype_interactions(&fixture()).expect("extract");

        assert_eq!(analysis.features.len(), 3);
        assert_eq!(row(&analysis, 1).observed_tick_count, 2);
        assert_eq!(
            row(&analysis, 1).values,
            [2.5, 0.375, 2.0, 0.25, 0.25, 0.25]
        );
        assert_eq!(row(&analysis, 2).values, [2.0, 0.8, 2.0, 0.25, 0.0, 0.25]);
        assert_eq!(row(&analysis, 3).values, [1.0, 0.5, 1.5, 0.0, 0.0, 0.0]);
        assert!(analysis.features.iter().all(|row| {
            row.values
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        }));

        let graph = &analysis.interaction_graph;
        assert_eq!(graph.nodes, vec![AgentUid(1), AgentUid(2), AgentUid(3)]);
        assert_eq!(graph.edges.len(), 3);
        assert_eq!(
            (
                graph.edges[0].actor,
                graph.edges[0].target,
                graph.edges[0].kind,
                graph.edges[0].magnitude_sum,
            ),
            (AgentUid(1), AgentUid(2), InteractionEdgeKindV1::Combat, 2.0,)
        );
        assert_eq!(
            (
                graph.edges[2].actor,
                graph.edges[2].target,
                graph.edges[2].kind,
            ),
            (AgentUid(2), AgentUid(1), InteractionEdgeKindV1::Combat,)
        );
        assert_ne!(graph.canonical_digest, analysis.canonical_digest);
    }

    #[test]
    fn shuffled_sources_produce_byte_identical_analysis() {
        let baseline = fixture();
        let expected =
            serde_json::to_vec(&extract_phenotype_interactions(&baseline).expect("baseline"))
                .expect("serialize baseline");
        let mut shuffled = baseline;
        shuffled.observations.reverse();
        shuffled.interactions.reverse();
        shuffled.arrivals.reverse();
        let actual =
            serde_json::to_vec(&extract_phenotype_interactions(&shuffled).expect("shuffled"))
                .expect("serialize shuffled");
        assert_eq!(actual, expected);
    }

    #[test]
    fn complete_absence_is_zero_but_censored_absence_is_rejected() {
        let mut no_events = fixture();
        no_events.interactions.clear();
        no_events.interaction_capture.observed = 0;
        no_events.interaction_capture.persisted = 0;
        let analysis = extract_phenotype_interactions(&no_events).expect("complete empty graph");
        assert!(analysis.interaction_graph.edges.is_empty());
        assert_eq!(row(&analysis, 1).values[3], 0.0);
        assert_eq!(row(&analysis, 1).values[4], 0.0);

        no_events.interaction_capture.observed = 1;
        no_events.interaction_capture.sampled_out = 1;
        assert!(matches!(
            extract_phenotype_interactions(&no_events),
            Err(PhenotypeExtractionError::IncompleteInteractionEvidence {
                observed: 1,
                persisted: 0,
                sampled_out: 1,
                truncated: 0,
            })
        ));
    }

    #[test]
    fn schema_run_identity_and_window_drift_fail_typed() {
        let mut bad_schema = fixture();
        bad_schema.schema_digest = "drift".to_owned();
        assert!(matches!(
            extract_phenotype_interactions(&bad_schema),
            Err(PhenotypeExtractionError::SchemaDigestMismatch { .. })
        ));

        let mut cross_run = fixture();
        cross_run.observations[0].run_id = RUN_B.to_owned();
        assert!(matches!(
            extract_phenotype_interactions(&cross_run),
            Err(PhenotypeExtractionError::CrossRunSource {
                source_name: "observation",
                ..
            })
        ));

        let mut outside = fixture();
        outside.observations[0].tick = outside.window.end_tick;
        assert!(matches!(
            extract_phenotype_interactions(&outside),
            Err(PhenotypeExtractionError::TickOutsideWindow {
                source_name: "observation",
                ..
            })
        ));

        let mut empty = fixture();
        empty.window.end_tick = empty.window.start_tick;
        assert!(matches!(
            extract_phenotype_interactions(&empty),
            Err(PhenotypeExtractionError::InvalidWindow { .. })
        ));
    }

    #[test]
    fn duplicate_and_missing_identities_fail_typed() {
        let mut duplicate_observation = fixture();
        duplicate_observation
            .observations
            .push(duplicate_observation.observations[0].clone());
        assert!(matches!(
            extract_phenotype_interactions(&duplicate_observation),
            Err(PhenotypeExtractionError::DuplicateObservation { .. })
        ));

        let mut duplicate_interaction = fixture();
        duplicate_interaction
            .interactions
            .push(duplicate_interaction.interactions[0].clone());
        duplicate_interaction.interaction_capture.observed += 1;
        duplicate_interaction.interaction_capture.persisted += 1;
        assert!(matches!(
            extract_phenotype_interactions(&duplicate_interaction),
            Err(PhenotypeExtractionError::DuplicateInteraction { .. })
        ));

        let mut duplicate_arrival = fixture();
        duplicate_arrival
            .arrivals
            .push(duplicate_arrival.arrivals[0].clone());
        assert!(matches!(
            extract_phenotype_interactions(&duplicate_arrival),
            Err(PhenotypeExtractionError::DuplicateArrival { .. })
        ));

        let mut missing = fixture();
        missing
            .arrivals
            .retain(|arrival| arrival.agent_uid != AgentUid(2));
        assert!(matches!(
            extract_phenotype_interactions(&missing),
            Err(PhenotypeExtractionError::MissingAgentIdentity {
                source_name: "observation",
                agent_uid: AgentUid(2),
            })
        ));
    }

    #[test]
    fn nonfinite_and_invalid_interactions_fail_typed() {
        for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut ledger = fixture();
            ledger.observations[0].velocity_x = nonfinite;
            assert!(matches!(
                extract_phenotype_interactions(&ledger),
                Err(PhenotypeExtractionError::NonFinite {
                    field: "velocity_x",
                    ..
                })
            ));
        }

        for magnitude in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            let mut ledger = fixture();
            ledger.interactions[0].magnitude = magnitude;
            assert!(matches!(
                extract_phenotype_interactions(&ledger),
                Err(PhenotypeExtractionError::InvalidInteractionMagnitude { .. })
            ));
        }

        let mut self_edge = fixture();
        self_edge.interactions[0].target = self_edge.interactions[0].actor;
        assert!(matches!(
            extract_phenotype_interactions(&self_edge),
            Err(PhenotypeExtractionError::SelfInteraction { .. })
        ));

        let mut unknown_kind = fixture();
        unknown_kind.interactions[0].kind = "courtship".to_owned();
        assert!(matches!(
            extract_phenotype_interactions(&unknown_kind),
            Err(PhenotypeExtractionError::UnsupportedInteractionKind { .. })
        ));
    }

    #[test]
    fn empty_observation_window_is_insufficient_not_a_nan_report() {
        let mut ledger = fixture();
        ledger.observations.clear();
        assert!(matches!(
            extract_phenotype_interactions(&ledger),
            Err(PhenotypeExtractionError::InsufficientWindow {
                start_tick: 0,
                end_tick: 4,
            })
        ));
    }

    #[test]
    fn test_phenotype_row_conversion_and_map_elites_descriptor() {
        let row = PhenotypeFeatureRowV1 {
            run_id: RUN_A.to_owned(),
            agent_uid: AgentUid(42),
            observed_tick_count: 10,
            values: [1.5, 0.8, 0.4, 0.2, 0.1, 0.05],
        };

        let vec = row.to_agent_phenotype_vector();
        assert_eq!(vec.agent_uid, AgentUid(42));
        assert!((vec.movement_speed_mean - 1.5).abs() < 1e-6);
        assert!((vec.diet_herbivore_ratio - 0.8).abs() < 1e-6);
        assert!((vec.sensing_range_mean - 0.4).abs() < 1e-6);
        assert!((vec.aggression_index - 0.2).abs() < 1e-6);
        assert!((vec.giving_altruism_index - 0.1).abs() < 1e-6);
        assert!((vec.reproduction_rate - 0.05).abs() < 1e-6);

        let desc = row.behavior_descriptor();
        assert_eq!(desc, [1.5, 0.8, 0.4, 0.2, 0.1, 0.05]);
    }

    #[test]
    fn test_compare_phenotype_cohorts_statistical_metrics() {
        let cohort_a: Vec<PhenotypeFeatureRowV1> = (0..20)
            .map(|i| PhenotypeFeatureRowV1 {
                run_id: RUN_A.to_owned(),
                agent_uid: AgentUid(i),
                observed_tick_count: 5,
                values: [1.0 + (i as f64) * 0.01, 0.2, 0.3, 0.1, 0.0, 0.01],
            })
            .collect();

        let cohort_b: Vec<PhenotypeFeatureRowV1> = (20..40)
            .map(|i| PhenotypeFeatureRowV1 {
                run_id: RUN_B.to_owned(),
                agent_uid: AgentUid(i),
                observed_tick_count: 5,
                values: [5.0 + (i as f64) * 0.01, 0.8, 0.7, 0.4, 0.2, 0.05],
            })
            .collect();

        let report = compare_phenotype_cohorts("cohort_a", &cohort_a, "cohort_b", &cohort_b, 42)
            .expect("cohort comparison succeeds");

        assert_eq!(report.sample_size_a, 20);
        assert_eq!(report.sample_size_b, 20);
        assert_eq!(report.feature_comparisons.len(), PHENOTYPE_AXIS_COUNT_V1);

        // Speed comparison (axis 0): cohort_b is significantly faster (~5.3 vs ~1.1)
        let speed_comp = &report.feature_comparisons[0];
        assert_eq!(speed_comp.feature_name, "movement.speed.mean");
        assert!(speed_comp.mean_b > speed_comp.mean_a);
        assert!(speed_comp.cohens_d > 10.0, "large effect size on speed");
        assert_eq!(
            speed_comp.cliffs_delta, 1.0,
            "cohort B completely dominates cohort A on speed"
        );
        assert!(speed_comp.mean_diff_ci_95.is_some());
        let ci = speed_comp.mean_diff_ci_95.unwrap();
        assert!(
            ci[0] > 3.0 && ci[1] < 5.0,
            "95% CI covers true difference ~4.0"
        );
        assert!(
            speed_comp.permutation_p_value.unwrap() < 0.01,
            "significant difference"
        );
    }

    #[test]
    fn test_cluster_cohort_species() {
        let cohort: Vec<PhenotypeFeatureRowV1> = (0..10)
            .map(|i| PhenotypeFeatureRowV1 {
                run_id: RUN_A.to_owned(),
                agent_uid: AgentUid(i),
                observed_tick_count: 5,
                values: [1.0, 0.5, 0.5, 0.1, 0.1, 0.01],
            })
            .collect();

        let params = scriptbots_core::species::SpeciesParams::default();
        let prev = scriptbots_core::species::SpeciesTable {
            tick: Tick(0),
            species: Vec::new(),
            next_id: scriptbots_core::species::SpeciesId(1),
        };

        let (table, report) = cluster_cohort_species(&cohort, &params, &prev, Tick(10));
        assert_eq!(report.total_agents_segmented, 10);
        assert!(!table.species.is_empty(), "minted at least one species");
    }

    #[test]
    fn test_compute_lineage_phenotype_shifts() {
        let parent = PhenotypeFeatureRowV1 {
            run_id: RUN_A.to_owned(),
            agent_uid: AgentUid(1),
            observed_tick_count: 10,
            values: [2.0, 0.5, 0.5, 0.1, 0.1, 0.02],
        };
        let child = PhenotypeFeatureRowV1 {
            run_id: RUN_A.to_owned(),
            agent_uid: AgentUid(2),
            observed_tick_count: 5,
            values: [2.5, 0.6, 0.4, 0.1, 0.1, 0.03],
        };

        let arrivals = vec![RunScopedArrivalV1 {
            run_id: RUN_A.to_owned(),
            tick: 5,
            agent_uid: AgentUid(2),
            parent_a: Some(AgentUid(1)),
            parent_b: None,
        }];

        let (shifts, summary) = compute_lineage_phenotype_shifts(&[parent, child], &arrivals);
        assert_eq!(shifts.len(), 1);
        assert_eq!(shifts[0].parent_uid, AgentUid(1));
        assert_eq!(shifts[0].child_uid, AgentUid(2));
        assert!((shifts[0].deltas[0] - 0.5).abs() < 1e-6); // speed child - parent = 0.5
        assert!((shifts[0].deltas[1] - 0.1).abs() < 1e-6); // diet child - parent = 0.1
        assert!((shifts[0].deltas[2] - (-0.1)).abs() < 1e-6); // sensing child - parent = -0.1

        assert_eq!(summary.pair_count, 1);
        assert!((summary.mean_deltas[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_compute_core_phenotype_analysis() {
        let cohort_a: Vec<PhenotypeFeatureRowV1> = (0..5)
            .map(|i| PhenotypeFeatureRowV1 {
                run_id: RUN_A.to_owned(),
                agent_uid: AgentUid(i),
                observed_tick_count: 5,
                values: [1.0, 0.2, 0.3, 0.1, 0.0, 0.01],
            })
            .collect();

        let cohort_b: Vec<PhenotypeFeatureRowV1> = (5..10)
            .map(|i| PhenotypeFeatureRowV1 {
                run_id: RUN_A.to_owned(),
                agent_uid: AgentUid(i),
                observed_tick_count: 5,
                values: [3.0, 0.8, 0.6, 0.4, 0.2, 0.05],
            })
            .collect();

        let report = compute_core_phenotype_analysis(
            RUN_A,
            Tick(50),
            &[("cohort_a", &cohort_a), ("cohort_b", &cohort_b)],
        );

        assert_eq!(report.run_id, RUN_A);
        assert_eq!(report.tick, Tick(50));
        assert_eq!(report.total_agents_analyzed, 10);
        assert_eq!(report.comparisons.len(), 1);
        assert_eq!(report.comparisons[0].cluster_a_name, "cohort_a");
        assert_eq!(report.comparisons[0].cluster_b_name, "cohort_b");
    }
}
