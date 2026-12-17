//! Renderer-independent consumers of application-owned Lab services.
//!
//! A single bounded worker performs application reads and requests. Frontends
//! render these observations and apply returned checkpoint or event frames only
//! to their presentation; this module never owns a world, database or experiment runner.

use crate::{HostSessionId, RenderSnapshot};
use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, TryRecvError},
    },
    time::{Duration, Instant},
};

/// Maximum rows in an application catalog page.
pub const LAB_PAGE_SIZE: usize = 12;
/// Saved-elite rows displayed beside the complete native study composer.
pub const LAB_ARCHIVE_PAGE_SIZE: usize = 6;
/// Maximum retained variants, independently of seed/run cardinality.
pub const LAB_MAX_VARIANTS: usize = 64;
/// Variant rows presented together by native frontends.
pub const VARIANTS_PER_PAGE: usize = 8;
/// Maximum challengers in one application-owned, jointly corrected comparison.
pub const LAB_MAX_COMPARISON_CHALLENGERS: usize = 7;
/// Comparison rows displayed at once; paging never performs another analysis.
pub const COMPARISONS_PER_PAGE: usize = 8;
/// Hard bound on compiled family choices retained by the native composer.
pub const LAB_MAX_EXPERIMENT_FAMILIES: usize = 8;
/// Hard bound on the seed vector before any capability-driven allocation.
pub const LAB_MAX_EXPERIMENT_SEEDS: usize = 128;
/// Largest disclosed multiplier of a fresh-run ecological coefficient.
pub const LAB_MAX_TREATMENT_PERCENT: u16 = 400;
/// Maximum verified JSON bytes decoded for a native saved-study preview.
pub const LAB_MAX_BRANCH_REPORT_BYTES: usize = 1024 * 1024;
/// Maximum bytes copied by one explicit native artifact export.
pub const LAB_MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
// Run IDs append "-challenger-seed" and up to twenty decimal seed digits to
// the experiment identity. Reserve that suffix within the runner's 128-byte bound.
const MAX_EXPERIMENT_REQUEST_ID_BYTES: usize = 92;
const REFRESH_INTERVAL: Duration = Duration::from_secs(2);
// Application verification can read FrankenSQLite on this worker. Match the
// control worker's stack, including its existing reader recursion requirements.
const LAB_WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;
static CHECKPOINT_CLIENT_NAMESPACE: OnceLock<u128> = OnceLock::new();
static NEXT_CHECKPOINT_REQUEST: AtomicU64 = AtomicU64::new(1);

/// Final-state observations supported by the experiment runner and native Lab.
///
/// These describe one completed boundary, not time averages or cumulative
/// lifecycle counts. Population means and maxima require a living population;
/// the application service refuses an unavailable endpoint instead of zero-filling it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabMetric {
    /// Number of living agents.
    #[default]
    AliveAgents,
    /// Sum of current live-agent energy reserves.
    TotalEnergy,
    /// Mean current live-agent energy reserve.
    AverageEnergy,
    /// Mean current live-agent health.
    AverageHealth,
    /// Mean live-agent age counter, advanced at the configured aging cadence.
    MeanAge,
    /// Largest live-agent age counter, not elapsed simulation ticks.
    MaxAge,
    /// Largest living lineage generation.
    MaxGeneration,
    /// Sum of current food-grid cell energy values.
    TotalFood,
}

impl LabMetric {
    /// Canonical endpoint order shared with runner summaries and API schemas.
    pub const ALL: [Self; 8] = [
        Self::AliveAgents,
        Self::TotalEnergy,
        Self::AverageEnergy,
        Self::AverageHealth,
        Self::MeanAge,
        Self::MaxAge,
        Self::MaxGeneration,
        Self::TotalFood,
    ];

    /// Exact wire key used by the runner and application comparison service.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::AliveAgents => "alive_agents",
            Self::TotalEnergy => "total_energy",
            Self::AverageEnergy => "average_energy",
            Self::AverageHealth => "average_health",
            Self::MeanAge => "mean_age",
            Self::MaxAge => "max_age",
            Self::MaxGeneration => "max_generation",
            Self::TotalFood => "total_food",
        }
    }

    /// Human-readable observation named by this endpoint.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AliveAgents => "Population",
            Self::TotalEnergy => "Total live-agent energy",
            Self::AverageEnergy => "Mean live-agent energy",
            Self::AverageHealth => "Mean live-agent health",
            Self::MeanAge => "Mean age counter",
            Self::MaxAge => "Maximum age counter",
            Self::MaxGeneration => "Maximum living generation",
            Self::TotalFood => "Total food",
        }
    }

    /// Scientific units of the observed value and its unstandardized difference.
    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::AliveAgents => "agents",
            Self::TotalEnergy => "energy units",
            Self::AverageEnergy => "energy units per agent",
            Self::AverageHealth => "health units",
            Self::MeanAge | Self::MaxAge => "age increments",
            Self::MaxGeneration => "generations",
            Self::TotalFood => "food energy units",
        }
    }

    /// Canonical wire vocabulary, derived from the same catalog as UI choices.
    #[must_use]
    pub const fn keys() -> [&'static str; Self::ALL.len()] {
        let mut keys = [""; Self::ALL.len()];
        let mut index = 0;
        while index < Self::ALL.len() {
            keys[index] = Self::ALL[index].key();
            index += 1;
        }
        keys
    }
}

/// One live numeric coefficient supported by native ecological comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabExperimentParameter {
    /// Logistic food regrowth coefficient.
    FoodGrowth,
    /// Basal energy-drain coefficient.
    Metabolism,
    /// Additional drain proportional to wheel effort.
    MovementCost,
}

impl LabExperimentParameter {
    /// Bounded vocabulary of editable ecological coefficients.
    pub const ALL: [Self; 3] = [Self::FoodGrowth, Self::Metabolism, Self::MovementCost];

    /// Canonical core configuration key used by the actual runner patch.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::FoodGrowth => "food_growth_rate",
            Self::Metabolism => "metabolism_drain",
            Self::MovementCost => "movement_drain",
        }
    }

    /// Native control label for this coefficient.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FoodGrowth => "Food regrowth",
            Self::Metabolism => "Basal metabolism",
            Self::MovementCost => "Movement cost",
        }
    }

    /// Coefficient vocabulary without implying an observed resource flow.
    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::FoodGrowth => "food growth coefficient",
            Self::Metabolism => "energy drain coefficient",
            Self::MovementCost => "movement drain coefficient",
        }
    }
}

/// One coefficient's actual fresh-run value and supported core bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabExperimentParameterCapability {
    /// Canonical coefficient offered by the compiled application.
    pub parameter: LabExperimentParameter,
    /// Exact f32 default promoted to f64, never inherited from the live owner.
    pub baseline_value: f64,
    /// Inclusive lower bound from the application's core knob schema.
    pub min_value: f64,
    /// Inclusive upper bound from the application's core knob schema.
    pub max_value: f64,
}

/// One frozen challenger-only assignment at a completed-tick boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabExperimentTreatment {
    /// The single coefficient changed by this design.
    pub parameter: LabExperimentParameter,
    /// Exact observed fresh-run baseline, retained unchanged across retries.
    pub baseline_value: f64,
    /// Percentage of the baseline, including an explicit 100% null control.
    pub scale_percent: u16,
    /// Completed-tick boundary; transition `at_tick + 1` first uses the assignment.
    pub at_tick: u64,
}

impl LabExperimentTreatment {
    /// Compute the exact f32 value the core will receive, promoted back to f64.
    ///
    /// # Errors
    /// Rejects negative or non-finite baselines, excessive percentages, and
    /// values that overflow f32. Draft validation separately checks offered bounds.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the treatment explicitly rounds once to the core coefficient's f32 representation"
    )]
    pub fn value(&self) -> Result<f64, String> {
        if !self.baseline_value.is_finite()
            || self.baseline_value.is_sign_negative()
            || self.baseline_value > f64::from(f32::MAX)
            || self.scale_percent > LAB_MAX_TREATMENT_PERCENT
        {
            return Err(format!(
                "Treatment requires a finite nonnegative f32 baseline and 0..={LAB_MAX_TREATMENT_PERCENT}% scale."
            ));
        }
        let value = f64::from((self.baseline_value * f64::from(self.scale_percent) / 100.0) as f32);
        if !value.is_finite() {
            return Err("Treatment value exceeds the core's finite f32 range.".into());
        }
        Ok(value)
    }
}

/// The single experimental factor selected by the native composer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabExperimentDesign {
    /// Two different brain families under the same fresh-run configuration.
    #[default]
    BrainFamilies,
    /// One shared brain family and one scheduled ecological coefficient.
    EcologicalTreatment,
}

/// Executable choices and admission limits supplied by the application runner.
#[derive(Clone, Debug, PartialEq)]
pub struct LabExperimentCapabilities {
    /// Canonical installed families that support experiment execution and continuation.
    pub families: Vec<String>,
    /// Bounded unique ecological choices with actual fresh-run values and core limits.
    pub treatment_parameters: Vec<LabExperimentParameterCapability>,
    /// Maximum independent matched seed pairs admitted by the runner.
    pub max_seed_count: usize,
    /// Maximum scientific transitions in each arm's run.
    pub max_ticks_per_run: u64,
    /// Maximum total transitions across both complete seed cohorts.
    pub max_total_ticks: u64,
    /// Actual fresh-world configuration description supplied by the application.
    pub launch_description: String,
}

impl LabExperimentCapabilities {
    /// Validate the bounded native capability envelope before using its limits.
    ///
    /// # Errors
    ///
    /// Rejects excessive or duplicate family choices, invalid limits, or an
    /// empty, overlong or control-character-containing launch description. Ecological
    /// choices must be unique, finite, ordered within their limits and exactly f32-valued.
    pub fn validate(&self) -> Result<(), String> {
        if self.families.len() > LAB_MAX_EXPERIMENT_FAMILIES
            || self.families.iter().any(|family| {
                family.is_empty()
                    || family.len() > 128
                    || !family.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
                    })
            })
            || self
                .families
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != self.families.len()
        {
            return Err(
                "Experiment family capabilities are invalid or exceed their bounds.".into(),
            );
        }
        if self.treatment_parameters.len() > LabExperimentParameter::ALL.len()
            || self
                .treatment_parameters
                .iter()
                .enumerate()
                .any(|(index, offered)| {
                    let canonical_baseline = LabExperimentTreatment {
                        parameter: offered.parameter,
                        baseline_value: offered.baseline_value,
                        scale_percent: 100,
                        at_tick: 0,
                    }
                    .value();
                    [offered.min_value, offered.max_value, offered.baseline_value]
                        .iter()
                        .any(|value| {
                            !value.is_finite()
                                || value.is_sign_negative()
                                || *value > f64::from(f32::MAX)
                        })
                        || offered.min_value > offered.max_value
                        || offered.baseline_value < offered.min_value
                        || offered.baseline_value > offered.max_value
                        || !canonical_baseline
                            .is_ok_and(|value| value.to_bits() == offered.baseline_value.to_bits())
                        || self.treatment_parameters[..index]
                            .iter()
                            .any(|other| other.parameter == offered.parameter)
                })
        {
            return Err(
                "Ecological capabilities are invalid, duplicated or exceed their bounds.".into(),
            );
        }
        if self.max_seed_count == 0
            || self.max_seed_count > LAB_MAX_EXPERIMENT_SEEDS
            || self.max_ticks_per_run == 0
            || self.max_total_ticks == 0
        {
            return Err("Experiment execution capabilities contain invalid limits.".into());
        }
        if self.launch_description.trim().is_empty()
            || self.launch_description.len() > 2048
            || self.launch_description.chars().any(char::is_control)
        {
            return Err("Experiment launch description is missing or exceeds its bounds.".into());
        }
        Ok(())
    }
}

/// One explicit two-arm comparison in independent fresh runner worlds.
///
/// The two arms use the same checked consecutive seed cohort and horizon.
/// Scientific execution is sequential; this draft never inherits the live owner.
#[derive(Clone, Debug, PartialEq)]
pub struct LabExperimentDraft {
    /// Reference family's canonical installed identity.
    pub baseline_family: String,
    /// Comparison family, equal to the baseline only for ecological treatment designs.
    pub challenger_family: String,
    /// Optional single-factor assignment; absent for a brain-family comparison.
    pub treatment: Option<LabExperimentTreatment>,
    /// First disclosed seed; later seeds increment by one without wrapping.
    pub first_seed: u64,
    /// Independent matched seed pairs, not the total number of runs.
    pub seed_count: usize,
    /// Exact scientific transitions requested for every run.
    pub ticks_per_run: u64,
}

impl Default for LabExperimentDraft {
    fn default() -> Self {
        Self {
            baseline_family: String::new(),
            challenger_family: String::new(),
            treatment: None,
            first_seed: 42,
            seed_count: 3,
            ticks_per_run: 100,
        }
    }
}

impl LabExperimentDraft {
    /// Design inferred from the actual frozen scientific inputs.
    #[must_use]
    pub const fn design(&self) -> LabExperimentDesign {
        if self.treatment.is_some() {
            LabExperimentDesign::EcologicalTreatment
        } else {
            LabExperimentDesign::BrainFamilies
        }
    }

    /// At most five shared rows describing the exact requested scientific contrast.
    #[must_use]
    pub fn question_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(treatment) = self.treatment {
            lines.push(format!(
                "{} at completed tick {}; the following transition first uses the assignment.",
                treatment.parameter.label(),
                treatment.at_tick,
            ));
            match treatment.value() {
                Ok(value) => {
                    lines.push(format!(
                        "Baseline {} → challenger {} {} ({}% of baseline).",
                        treatment.baseline_value,
                        value,
                        treatment.parameter.unit(),
                        treatment.scale_percent,
                    ));
                    if value.to_bits() == treatment.baseline_value.to_bits() {
                        lines.push("Unchanged-value control: the challenger assignment equals the baseline value.".into());
                    }
                }
                Err(error) => lines.push(error),
            }
            lines.push(if self.baseline_family == self.challenger_family {
                format!(
                    "Both arms use {}; only one ecological coefficient is assigned.",
                    self.baseline_family,
                )
            } else {
                "Invalid ecological draft: both arms must use one shared brain family.".into()
            });
        } else {
            lines.push(format!(
                "Brain-family comparison: baseline {} → challenger {}.",
                self.baseline_family, self.challenger_family,
            ));
            lines.push("Both arms use the same fresh-run configuration.".into());
        }
        lines.push(
            "One independent matched pair per seed; current-world state is not inherited.".into(),
        );
        lines
    }

    /// Materialize the exact bounded cohort without wrapping its last seed.
    ///
    /// # Errors
    ///
    /// Rejects zero or excessive seed counts and a cohort that exceeds u64.
    pub fn seeds(&self) -> Result<Vec<u64>, String> {
        if self.seed_count == 0 || self.seed_count > LAB_MAX_EXPERIMENT_SEEDS {
            return Err(format!(
                "Seed count must be in 1..={LAB_MAX_EXPERIMENT_SEEDS}."
            ));
        }
        let span = u64::try_from(self.seed_count - 1)
            .map_err(|_| "Seed count cannot be represented.".to_owned())?;
        let last_seed = self.first_seed.checked_add(span).ok_or_else(|| {
            "The seed cohort would overflow u64; choose an earlier first seed.".to_owned()
        })?;
        Ok((self.first_seed..=last_seed).collect())
    }

    /// Check the complete two-arm request against the observed application limits.
    ///
    /// # Errors
    ///
    /// Rejects unavailable or confounded family choices, unoffered/changed baseline
    /// coefficients, invalid treatment values or boundaries, seed overflow, unsupported
    /// seed/horizon choices, or excessive/overflowing total scientific work.
    pub fn validate(&self, capabilities: &LabExperimentCapabilities) -> Result<(), String> {
        capabilities.validate()?;
        if !capabilities.families.contains(&self.baseline_family)
            || !capabilities.families.contains(&self.challenger_family)
        {
            return Err("Choose executable brain families offered by the current runner.".into());
        }
        if let Some(treatment) = self.treatment {
            if self.baseline_family != self.challenger_family {
                return Err(
                    "Ecological treatment comparisons require the same brain family in both arms."
                        .into(),
                );
            }
            let offered = capabilities
                .treatment_parameters
                .iter()
                .find(|offered| offered.parameter == treatment.parameter)
                .ok_or_else(|| {
                    "This ecological coefficient was not offered by the current runner.".to_owned()
                })?;
            if treatment.baseline_value.to_bits() != offered.baseline_value.to_bits() {
                return Err("The frozen treatment baseline differs from the current runner's fresh-run value.".into());
            }
            let value = treatment.value()?;
            if value < offered.min_value || value > offered.max_value {
                return Err(format!(
                    "{} must remain within {}..={} {}.",
                    treatment.parameter.label(),
                    offered.min_value,
                    offered.max_value,
                    treatment.parameter.unit(),
                ));
            }
            if treatment.at_tick >= self.ticks_per_run {
                return Err(
                    "Treatment must apply at a completed-tick boundary before the run horizon."
                        .into(),
                );
            }
        } else if self.baseline_family == self.challenger_family {
            return Err(
                "Brain-family comparisons require two distinct executable families.".into(),
            );
        }
        if self.seed_count == 0 || self.seed_count > capabilities.max_seed_count {
            return Err(format!(
                "Seed count must be in 1..={}.",
                capabilities.max_seed_count,
            ));
        }
        if self.ticks_per_run == 0 || self.ticks_per_run > capabilities.max_ticks_per_run {
            return Err(format!(
                "Ticks per run must be in 1..={}.",
                capabilities.max_ticks_per_run,
            ));
        }
        let total_ticks = u64::try_from(self.seed_count)
            .ok()
            .and_then(|count| count.checked_mul(2))
            .and_then(|runs| runs.checked_mul(self.ticks_per_run))
            .ok_or_else(|| "The two-arm scientific work count overflows u64.".to_owned())?;
        if total_ticks > capabilities.max_total_ticks {
            return Err(format!(
                "The two-arm cohort needs {total_ticks} transitions, exceeding {}.",
                capabilities.max_total_ticks,
            ));
        }
        self.seeds().map(|_| ())
    }
}

/// Exact request retained until creation is observed or explicitly abandoned.
#[derive(Clone, Debug, PartialEq)]
pub struct LabExperimentCreation {
    /// Explicit experiment identity and idempotency key.
    pub request_id: String,
    /// Application source from which this creation was requested.
    pub session_id: HostSessionId,
    /// Frozen scientific inputs, reused unchanged on every retry.
    pub draft: LabExperimentDraft,
    /// Latest observed admission result.
    pub state: LabExperimentCreationState,
}

/// A creation request is not a running or completed scientific experiment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabExperimentCreationState {
    /// The sole worker is awaiting the application response.
    Pending,
    /// Admission is unconfirmed; a retry must preserve every original input.
    Retryable {
        /// Bounded error or invalidation explanation.
        reason: String,
    },
    /// The application's bounded batch identity and shape have been checked.
    Created {
        /// Verified retained experiment identity.
        experiment_id: String,
    },
}

/// One canonical narrative event within a publishing owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabEventIdentity {
    /// Owner whose bounded narrative ring supplied the event.
    pub session_id: HostSessionId,
    /// One-based absolute ordinal, including events evicted before the ring.
    pub ordinal: u64,
    /// Exact historical tick named by the canonical event.
    pub tick: u64,
}

/// A reconstructed event observation with its actual saved source.
pub struct LabEventReview {
    /// Event requested by the user and checked against the owner's ring.
    pub event: LabEventIdentity,
    /// Complete canonical evidence captured before reconstruction.
    pub record: scriptbots_core::narrative::EventRecord,
    /// Retained checkpoint from which the application reconstructed the target.
    pub checkpoint_id: String,
    /// Actual tick of that source checkpoint.
    pub base_tick: u64,
    /// Historical presentation, never a replacement for the live owner.
    pub snapshot: Arc<RenderSnapshot>,
}

struct SelectedEvent {
    identity: LabEventIdentity,
    record: scriptbots_core::narrative::EventRecord,
}

/// A request to application data services, never a direct world operation.
#[derive(Clone, Debug, PartialEq)]
pub enum LabWorkflowRequest {
    /// Read compiled experiment families and actual fresh-world admission limits.
    ExperimentCapabilities,
    /// Explicitly create, or retry, one immutable two-arm experiment request.
    CreateExperiment {
        /// Explicit experiment identity reused as the application idempotency key.
        request_id: String,
        /// Application source observed when the draft was submitted.
        session_id: HostSessionId,
        /// Complete frozen scientific choices for this creation identity.
        draft: LabExperimentDraft,
    },
    /// Read one experiment catalog page.
    ListExperiments {
        /// Application page cursor.
        cursor: Option<String>,
    },
    /// Read one complete bounded batch projection.
    GetExperiment {
        /// Stable experiment identity.
        experiment_id: String,
    },
    /// Request cancellation through the existing experiment runner.
    CancelExperiment {
        /// Stable experiment identity.
        experiment_id: String,
    },
    /// Ask the application to validate and resume a stopped batch.
    ResumeExperiment {
        /// Stable experiment identity.
        experiment_id: String,
    },
    /// Explicitly retry failed runs from the observed retained generation.
    RetryFailedExperiment {
        /// Stable experiment identity.
        experiment_id: String,
        /// Application source on which the failed status was observed.
        session_id: HostSessionId,
        /// Exact failed status observed before the user requested another attempt.
        expected_generation: u64,
    },
    /// Compare verified observations from two distinct arms.
    Compare {
        /// Stable experiment identity.
        experiment_id: String,
        /// Reference variant identity.
        baseline_variant: String,
        /// Variant whose observations have the reference subtracted from them.
        challenger_variant: String,
        /// Final-state observation to compare across the matched seed pairs.
        metric: LabMetric,
    },
    /// Compare every requested challenger and endpoint as one correction family.
    CompareFamily {
        /// Stable experiment identity.
        experiment_id: String,
        /// Shared reference variant.
        baseline_variant: String,
        /// Complete ordered challenger selection; never silently truncated.
        challenger_variants: Vec<String>,
        /// Complete ordered endpoint selection.
        metrics: Vec<LabMetric>,
    },
    /// Read one bounded application-wide artifact catalog page.
    ListArtifacts {
        /// Canonical offset cursor; the application chooses the displayed destination.
        cursor: Option<String>,
    },
    /// Export one exact catalog observation to the displayed application destination.
    ExportArtifact {
        /// Unique capsule identity, allocated only on explicit user submission.
        request_id: String,
        /// Application source from which the artifact was observed.
        session_id: HostSessionId,
        /// Complete frozen catalog descriptor, including both content checksums.
        artifact: LabArtifact,
        /// Exact absolute destination root displayed before submission.
        export_directory: String,
    },
    /// Read one checkpoint catalog page.
    ListCheckpoints {
        /// Application page cursor.
        cursor: Option<String>,
    },
    /// Save a live owner cut through the existing idempotent checkpoint service.
    CreateCheckpoint {
        /// Stable identity reused after any unconfirmed outcome.
        request_id: String,
        /// Actual owner session observed when the user requested the save.
        session_id: HostSessionId,
    },
    /// Reconstruct a saved cut without changing the live owner.
    ReviewCheckpoint {
        /// Application session that offered the cut for review.
        session_id: HostSessionId,
        /// Exact catalog row or save receipt shown to the user.
        checkpoint: LabCheckpoint,
    },
    /// Read the current source tick and bounded replay-verification budget.
    ReplayCapabilities,
    /// Reconstruct an exact target from the explicitly selected saved source.
    ReviewReplay {
        /// Application source observed when the seek was offered.
        session_id: HostSessionId,
        /// Complete frozen saved checkpoint metadata.
        checkpoint: LabCheckpoint,
        /// Exact integer scientific boundary requested for presentation.
        target_tick: u64,
    },
    /// Read the compiled saved-study runner's admission limits.
    BranchCapabilities,
    /// Inspect a bounded page of the selected saved scientific archive.
    CheckpointArchive {
        /// Exact saved source displayed by the composer.
        checkpoint: LabCheckpoint,
        /// Canonical archive page offset.
        cursor: Option<String>,
    },
    /// Explicitly admit or exactly retry one frozen saved-source study.
    CreateCheckpointBranch {
        /// Stable client retry identity.
        request_id: String,
        /// Observed application owner to which this operation belongs.
        session_id: HostSessionId,
        /// Complete selected source and scientific choices.
        draft: LabBranchDraft,
    },
    /// Discover retained study receipts without creating scientific work.
    ListCheckpointBranches {
        /// Application page cursor.
        cursor: Option<String>,
    },
    /// Observe one admitted study.
    GetCheckpointBranch {
        /// Stable managed study identity.
        branch_id: String,
    },
    /// Request cancellation of one managed study.
    CancelCheckpointBranch {
        /// Stable managed study identity.
        branch_id: String,
    },
    /// Read and verify the selected completed study's bounded report.
    GetCheckpointBranchReport {
        /// Stable managed study identity.
        branch_id: String,
    },
    /// Reconstruct a retained canonical event through the existing replay service.
    ReviewEvent {
        /// Observed owner, absolute event ordinal and exact historical tick.
        event: LabEventIdentity,
    },
}

/// Bounded experiment list row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabExperimentSummary {
    /// Stable experiment identity.
    pub experiment_id: String,
    /// Observed runner state, not a command acknowledgement.
    pub status: String,
    /// Planned run count.
    pub total_runs: usize,
    /// Runs with terminal completed evidence.
    pub completed_runs: usize,
    /// Runs with terminal failure evidence.
    pub failed_runs: usize,
}

/// A bounded experiment page and its observed execution capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabExperimentPage {
    /// Visible catalog rows.
    pub items: Vec<LabExperimentSummary>,
    /// Total catalog rows.
    pub total: usize,
    /// Offset of the first visible row.
    pub offset: usize,
    /// Cursor for the next page, if any.
    pub next_cursor: Option<String>,
    /// Reserved slots; this is not simultaneous science activity.
    pub reserved_run_slots: usize,
    /// Configured slot ceiling.
    pub max_run_slots: usize,
}

/// Run-state counts for one experimental arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabVariantProgress {
    /// Stable arm identity.
    pub variant_id: String,
    /// Actual configured brain family.
    pub brain_family: String,
    /// Planned independent seed runs.
    pub total_runs: usize,
    /// Completed runs.
    pub completed_runs: usize,
    /// Failed runs.
    pub failed_runs: usize,
    /// Runs currently marked running.
    pub running_runs: usize,
}

/// Complete bounded batch projection with source identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabExperiment {
    /// Batch-level progress.
    pub summary: LabExperimentSummary,
    /// Digest of the admitted source-aware plan.
    pub plan_digest: String,
    /// Observed status generation.
    pub generation: u64,
    /// Every arm, independently of the number of seed/run rows.
    pub variants: Vec<LabVariantProgress>,
    /// Batch-level verification or execution failure.
    pub error_reason: Option<String>,
}

/// Source-bound paired final-state endpoint comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct LabComparison {
    /// Stable experiment identity.
    pub experiment_id: String,
    /// Reference arm.
    pub baseline_variant: String,
    /// Arm whose observations are compared with the reference.
    pub challenger_variant: String,
    /// Verified final-state observation, including its scientific units.
    pub metric: LabMetric,
    /// Common observed endpoint.
    pub endpoint_tick: u64,
    /// Ordered unique independent seed pairs.
    pub matched_seeds: Vec<u64>,
    /// Challenger minus baseline mean, in the selected metric's units.
    pub mean_difference: f64,
    /// Optional confidence interval.
    pub ci_95: Option<(f64, f64)>,
    /// Optional paired Cohen's `d_z`.
    pub standardized_effect: Option<f64>,
    /// Optional raw inferential p value.
    pub p_value: Option<f64>,
    /// Optional multiplicity-adjusted p value.
    pub adjusted_p_value: Option<f64>,
    /// Whether inference is unavailable for this cohort.
    pub descriptive_only: bool,
    /// Explanation of insufficient inference support.
    pub underpowered_reason: Option<String>,
    /// Explanation of an undefined standardized effect.
    pub undefined_effect_reason: Option<String>,
    /// Source plan digest used by the comparison.
    pub plan_digest: String,
    /// Exact source status generation.
    pub status_generation: u64,
}

/// Actual inferential procedures observed in one complete comparison family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabComparisonInference {
    /// Paired sign-flip procedure used by the analysis service.
    pub p_value_procedure: String,
    /// Actual sign assignments evaluated for each endpoint.
    pub sign_assignments_evaluated: usize,
    /// Confidence-interval procedure used by the analysis service.
    pub confidence_interval_procedure: String,
}

/// One complete challenger-by-endpoint matrix from a single verified source cut.
///
/// Presentation checks scope, provenance, procedure metadata and joint correction;
/// it never reconstructs statistical inference from individual run observations.
#[derive(Clone, Debug, PartialEq)]
pub struct LabComparisonFamily {
    /// Application comparison schema.
    pub schema_version: u16,
    /// Stable experiment identity.
    pub experiment_id: String,
    /// Shared reference variant.
    pub baseline_variant: String,
    /// Challenger-major row order.
    pub challenger_variants: Vec<String>,
    /// Endpoint order within each challenger.
    pub metrics: Vec<LabMetric>,
    /// Common observed completed boundary.
    pub endpoint_tick: u64,
    /// Exact ordered independent seed cohort shared by every row.
    pub matched_seeds: Vec<u64>,
    /// Source plan verified by the application.
    pub plan_digest: String,
    /// Exact source status generation.
    pub status_generation: u64,
    /// Multiplicity correction applied once across the complete matrix.
    pub correction: String,
    /// Declared significance threshold.
    pub alpha: f64,
    /// Declared directional alternative.
    pub alternative: String,
    /// Requested paired bootstrap budget.
    pub bootstrap_iterations: usize,
    /// Requested Monte Carlo budget; exact inference reports actual assignments.
    pub permutation_iterations: u32,
    /// Exact reproducible resampling seed.
    pub resampling_seed: u64,
    /// Interpretation floor disclosed by the analysis service.
    pub recommended_pairs: usize,
    /// Absent only when one independent pair cannot support inference.
    pub inference: Option<LabComparisonInference>,
    /// Complete ordered rectangle, retained independently of its visible page.
    pub comparisons: Vec<LabComparison>,
}

/// Complete catalog observation for one retained application artifact.
///
/// Size is metadata, not admission: oversized records remain visible in the
/// catalog, while export refuses them before reading or creating any files.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabArtifact {
    /// Canonical artifact identity used by application lookup.
    pub artifact_id: String,
    /// Safe single-component name used inside the new export capsule.
    pub filename: String,
    /// Declared content type; exporting never opens or executes this content.
    pub content_type: String,
    /// Exact stored byte count, including a valid empty artifact.
    pub byte_size: u64,
    /// Canonical lowercase BLAKE3 checksum of the exact artifact bytes.
    pub checksum_blake3: String,
    /// Canonical lowercase SHA-256 checksum of the exact artifact bytes.
    pub checksum_sha256: String,
    /// Bounded original catalog creation timestamp.
    pub created_at_utc: String,
    /// Safe catalog-relative source path, never a caller-chosen filesystem path.
    pub relative_path: String,
}

impl LabArtifact {
    /// Validate metadata shape without excluding an oversized catalog record.
    ///
    /// # Errors
    ///
    /// Refuses unsafe identifiers, filenames or relative paths, unbounded text,
    /// the reserved receipt-manifest filename, and noncanonical checksums.
    pub fn validate(&self) -> Result<(), String> {
        if !branch_identifier_is_valid(&self.artifact_id)
            || !artifact_filename_is_valid(&self.filename)
            || self.filename.eq_ignore_ascii_case("export-manifest.json")
            || !artifact_text_is_bounded(&self.content_type, 128)
            || !artifact_text_is_bounded(&self.created_at_utc, 64)
            || self.relative_path.len() > 4096
            || !self
                .relative_path
                .split('/')
                .all(artifact_filename_is_valid)
            || !lowercase_hex_is_valid(&self.checksum_blake3, 64)
            || !lowercase_hex_is_valid(&self.checksum_sha256, 64)
        {
            return Err("Artifact metadata is unsafe, malformed or exceeds its bounds.".into());
        }
        Ok(())
    }
}

/// One bounded page of the application's complete retained artifact catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabArtifactPage {
    /// At most twelve complete catalog observations.
    pub items: Vec<LabArtifact>,
    /// Total retained artifacts, including files above the export byte limit.
    pub total: usize,
    /// Canonical offset of this page.
    pub offset: usize,
    /// Canonical offset of the next full page, if one exists.
    pub next_cursor: Option<String>,
    /// Actual absolute destination root chosen by the application provider.
    pub export_directory: String,
}

/// Application-observed export after file and manifest verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabArtifactExportReceipt {
    /// Exact submitted capsule identity.
    pub request_id: String,
    /// Original application source, even if the frontend has since switched.
    pub session_id: HostSessionId,
    /// Complete source descriptor verified by the exporting service.
    pub artifact: LabArtifact,
    /// Exact destination root disclosed before the request.
    pub export_directory: String,
    /// Actual verified copied file in the request's exclusive capsule.
    pub output_path: String,
    /// Actual verified export manifest beside the copied file.
    pub manifest_path: String,
}

/// Latest explicit file export, independent of the current viewing context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabArtifactExport {
    /// Unique capsule identity; a later explicit export receives a different one.
    pub request_id: String,
    /// Frozen source session, never attached to a newly selected owner.
    pub session_id: HostSessionId,
    /// Frozen source metadata, never refreshed during file export.
    pub artifact: LabArtifact,
    /// Frozen destination root, never taken from a later catalog response.
    pub export_directory: String,
    /// Actual worker outcome; viewing cancellation never cancels a file operation.
    pub state: LabArtifactExportState,
}

/// Observed lifecycle of the most recent explicit native artifact export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabArtifactExportState {
    /// The worker is still occupied and the file operation may complete.
    Pending,
    /// The service returned a fully matching verified output receipt.
    Exported(Box<LabArtifactExportReceipt>),
    /// A worker did not start, or the service returned a failure.
    Failed {
        /// Bounded error; partial files may remain when the service failed.
        reason: String,
    },
    /// The worker disconnected or returned a mismatched response.
    Unconfirmed {
        /// Bounded explanation; no automatic retry can duplicate a file operation.
        reason: String,
    },
}

/// Retained checkpoint catalog row.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LabCheckpoint {
    /// Stable checkpoint identity.
    pub checkpoint_id: String,
    /// Scientific tick of the saved cut.
    pub tick: u64,
    /// Saved living-agent count.
    pub agent_count: usize,
    /// Encoded artifact size.
    pub byte_size: u64,
    /// Scientific state digest, distinct from an artifact checksum.
    pub world_digest: String,
}

/// Current application observation used to admit a bounded replay request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabReplayCapabilities {
    /// Application owner whose retained input history may be reconstructed.
    pub session_id: HostSessionId,
    /// Actual scientific tick observed by the application service.
    pub observed_tick: u64,
    /// Largest complete saved-source-to-current interval the service will verify.
    pub max_verification_ticks: u64,
}

/// Evidence actually checked before the application returns a replay frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabReplayVerification {
    /// The saved source itself was restored and its scientific digest checked.
    SavedCut,
    /// The complete interval matched an atomically captured current digest.
    CapturedInterval {
        /// Actual captured current endpoint; the requested target may precede it.
        verified_through_tick: u64,
        /// `WorldDigestV1` overall FNV-1a64 digest, encoded as sixteen lowercase hex digits.
        captured_current_digest: String,
    },
}

/// Provenance of one accepted historical frame, independent of the editable target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabReplaySummary {
    /// Application source checked before the reconstruction was returned.
    pub session_id: HostSessionId,
    /// Exact selected saved cut, including its original scientific digest.
    pub checkpoint: LabCheckpoint,
    /// Exact reconstructed scientific boundary.
    pub target_tick: u64,
    /// Saved-cut or complete-interval validation; no per-tick oracle is implied.
    pub verification: LabReplayVerification,
}

/// One reconstructed presentation; it never replaces the running owner.
pub struct LabReplayReview {
    /// Actual source, target and verification scope.
    pub summary: LabReplaySummary,
    /// Immutable historical projection, including valid pending boundary inputs.
    pub snapshot: Arc<RenderSnapshot>,
}

/// A bounded checkpoint page and actual retention usage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabCheckpointPage {
    /// Visible saved cuts.
    pub items: Vec<LabCheckpoint>,
    /// Total retained cuts.
    pub total: usize,
    /// Offset of the first row.
    pub offset: usize,
    /// Cursor for the next page.
    pub next_cursor: Option<String>,
    /// Actual retained file bytes.
    pub retained_bytes: u64,
    /// Configured retention ceiling.
    pub max_bytes: u64,
}

/// Latest checkpoint save, including the identity needed for an exact retry.
///
/// Only one record is retained. A deliberate save of a newly attached source
/// replaces an older record after its worker has drained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabCheckpointSave {
    /// Stable application idempotency identity.
    pub request_id: String,
    /// Owner session to which the request belongs.
    pub session_id: HostSessionId,
    /// Observed result, distinct from merely submitting a request.
    pub state: LabCheckpointSaveState,
}

/// Bounded progress for the most recent checkpoint save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabCheckpointSaveState {
    /// A worker is awaiting the service's verified receipt.
    Pending,
    /// The outcome is unconfirmed; retry the same identity on the same source.
    Retryable {
        /// Bounded refusal, disconnection or invalidation explanation.
        reason: String,
    },
    /// Exact saved metadata returned by the existing checkpoint service.
    Saved(LabCheckpoint),
}

/// Subviews of the existing native Checkpoints panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabCheckpointView {
    /// Retained scientific checkpoints and save/review controls.
    #[default]
    SavedCuts,
    /// Explicit saved-source study choices and frozen admission receipt.
    BranchComposer,
    /// Bounded retained study catalog.
    BranchCatalog,
    /// Observed study status and verified terminal outcomes.
    BranchDetail,
}

/// Exact archived material and saved source inspected before study admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabArchiveSelection {
    /// Occupied behavior-space cell in the saved archive.
    pub cell_id: u64,
    /// Original archived individual, distinct from the new injected agent.
    pub agent_uid: u64,
    /// Canonical identity of the archived heritable brain material.
    pub genome_hash: [u8; 32],
    /// Verified complete checkpoint artifact, including scientific continuity.
    pub source_checksum: [u8; 32],
    /// Deterministic whole-world placement seed for the one new agent.
    pub placement_seed: u64,
}

impl LabArchiveSelection {
    /// Exact selected genome identity for display and durable admission evidence.
    #[must_use]
    pub fn genome_hex(self) -> String {
        archive_hash_hex(&self.genome_hash)
    }

    /// Exact selected source artifact identity.
    #[must_use]
    pub fn source_checksum_hex(self) -> String {
        archive_hash_hex(&self.source_checksum)
    }
}

fn archive_hash_hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Why a verified saved source can or cannot inject an archived elite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabArchiveAvailability {
    /// At least one occupied cell and one place below the study population limit.
    Available,
    /// The old raw checkpoint format does not retain the behavioral archive.
    RawCheckpoint,
    /// The archive was disabled at this saved cut.
    Disabled,
    /// The enabled saved archive has no occupied cells.
    Empty,
    /// No extra agent fits below the study population limit.
    PopulationLimit,
}

impl LabArchiveAvailability {
    /// Source-specific explanation, shown before a study is submitted.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Available => "Select one inspected elite to inject its brain genome into a new agent.",
            Self::RawCheckpoint => "Unavailable: this raw checkpoint does not retain the behavioral archive. Save a complete checkpoint from an archive-enabled world.",
            Self::Disabled => "Unavailable: the behavioral archive was disabled at this saved cut.",
            Self::Empty => "Unavailable: the saved behavioral archive has no occupied cells.",
            Self::PopulationLimit => "Unavailable: the saved population leaves no room for one injected agent under the study limit.",
        }
    }
}

/// Meaning of the quality and cell coordinates in one saved archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabArchiveMetadata {
    /// Version of the saved behavioral space.
    pub space_version: u16,
    /// Actual quality metric used to select the saved elites.
    pub quality_metric: String,
    /// Capacity of the saved behavioral grid.
    pub total_cells: u64,
    /// Number of occupied cells in that exact saved source.
    pub occupied_cells: usize,
}

/// One inspected saved elite; no genome payload or live-owner state is exposed.
#[derive(Clone, Debug, PartialEq)]
pub struct LabArchiveElite {
    /// Saved behavioral cell identity.
    pub cell_id: u64,
    /// Original archived agent identity.
    pub agent_uid: u64,
    /// Completed scientific tick at which this elite entered the archive.
    pub inserted_tick: u64,
    /// Archived lineage generation.
    pub generation: u32,
    /// Finite saved quality under the page's disclosed metric.
    pub quality: f32,
    /// Registered brain family owning this genome.
    pub brain_family: String,
    /// Exact archived heritable material identity.
    pub genome_hash: [u8; 32],
}

/// Bounded, source-bound archive observations from the application's worker.
#[derive(Clone, Debug, PartialEq)]
pub struct LabCheckpointArchive {
    /// Complete selected source metadata, never substituted with the live world.
    pub checkpoint: LabCheckpoint,
    /// Verified artifact checksum, including the saved auxiliary scientific state.
    pub source_checksum: [u8; 32],
    /// Actual enabled archive metadata; absent for raw or disabled sources.
    pub archive: Option<LabArchiveMetadata>,
    /// Source-specific admission availability.
    pub availability: LabArchiveAvailability,
    /// Exact remaining population capacity before injecting one agent.
    pub population_headroom: usize,
    /// At most one native catalog page, sorted by cell identity.
    pub items: Vec<LabArchiveElite>,
    /// Occupied-cell offset in the saved archive.
    pub offset: usize,
    /// Canonical next-page offset, if another occupied cell exists.
    pub next_cursor: Option<String>,
}

impl LabCheckpointArchive {
    /// Validate bounded observations and all availability/identity relationships.
    #[must_use]
    pub fn is_valid(&self, capabilities: &LabBranchCapabilities) -> bool {
        let total = self.archive.as_ref().map_or(0, |archive| archive.occupied_cells);
        let metadata_valid = self.archive.as_ref().is_none_or(|archive| {
            archive.total_cells > 0
                && u64::try_from(archive.occupied_cells)
                    .is_ok_and(|occupied| occupied <= archive.total_cells)
                && matches!(archive.quality_metric.as_str(), "lifetime_intake" | "age_at_evaluation" | "offspring_count")
        });
        let expected = if self.archive.is_none() {
            matches!(self.availability, LabArchiveAvailability::RawCheckpoint | LabArchiveAvailability::Disabled)
        } else if total == 0 {
            self.availability == LabArchiveAvailability::Empty
        } else if self.population_headroom == 0 {
            self.availability == LabArchiveAvailability::PopulationLimit
        } else {
            self.availability == LabArchiveAvailability::Available
        };
        checkpoint_receipt_is_bounded(&self.checkpoint)
            && capabilities.validate().is_ok()
            && self.population_headroom == capabilities.max_population.saturating_sub(self.checkpoint.agent_count)
            && metadata_valid
            && expected
            && page_is_bounded(&self.items, self.offset, total, self.next_cursor.as_deref())
            && self.items.len() == total.saturating_sub(self.offset).min(LAB_ARCHIVE_PAGE_SIZE)
            && self.offset.is_multiple_of(LAB_ARCHIVE_PAGE_SIZE)
            && self.next_cursor.as_deref().is_none_or(|cursor| {
                archive_cursor_offset(Some(cursor)) == self.offset.checked_add(self.items.len())
            })
            && self.items.iter().enumerate().all(|(index, elite)| {
                elite.quality.is_finite()
                    && elite.inserted_tick <= self.checkpoint.tick
                    && artifact_text_is_bounded(&elite.brain_family, 128)
                    && self.archive.as_ref().is_some_and(|archive| elite.cell_id < archive.total_cells)
                    && (index == 0 || self.items[index - 1].cell_id < elite.cell_id)
            })
    }

    /// Freeze one actually observed elite, preserving exact source and material.
    #[must_use]
    pub fn select(&self, cell_id: u64, placement_seed: u64) -> Option<LabArchiveSelection> {
        if self.availability != LabArchiveAvailability::Available {
            return None;
        }
        self.items.iter().find(|elite| elite.cell_id == cell_id).map(|elite| LabArchiveSelection {
            cell_id,
            agent_uid: elite.agent_uid,
            genome_hash: elite.genome_hash,
            source_checksum: self.source_checksum,
            placement_seed,
        })
    }
}

/// Bounded treatments shared by native frontends and the application adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabBranchTreatment {
    /// One unchanged scientific future.
    #[default]
    Unchanged,
    /// Halt food growth throughout the world from the chosen treatment boundary.
    Drought,
    /// Add 0.5 food units per world cell at the chosen treatment boundary.
    FoodBloom,
    /// Disable newcomer restocking from the chosen treatment boundary.
    ClosedWorld,
    /// Set discomfort health/energy drain to 0.01 with a comfort band of 0.1.
    TemperatureStress,
    /// Set bounded sharing controls while retaining the saved partner chance.
    Cooperation,
    /// Inject the exact inspected saved brain genome into one new agent.
    ArchiveElite(LabArchiveSelection),
}

impl LabBranchTreatment {
    /// Static presets; archive choices require inspected source-bound evidence.
    pub const ALL: [Self; 6] = [
        Self::Unchanged,
        Self::Drought,
        Self::FoodBloom,
        Self::ClosedWorld,
        Self::TemperatureStress,
        Self::Cooperation,
    ];

    /// Exact human-readable branch name submitted to the managed service.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Drought => "drought",
            Self::FoodBloom => "food-bloom",
            Self::ClosedWorld => "closed-world",
            Self::TemperatureStress => "temperature-stress",
            Self::Cooperation => "cooperation",
            Self::ArchiveElite(_) => "archive-elite",
        }
    }

    /// Short treatment choice displayed by both native frontends.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unchanged => "Unchanged future",
            Self::Drought => "Whole-world drought",
            Self::FoodBloom => "Whole-world food bloom",
            Self::ClosedWorld => "Closed world",
            Self::TemperatureStress => "Temperature discomfort",
            Self::Cooperation => "Cooperation",
            Self::ArchiveElite(_) => "Selected archived brain",
        }
    }

    /// Exact preset semantics disclosed before explicit admission.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Unchanged => "One unchanged control future from the saved scientific state.",
            Self::Drought => {
                "Treatment halts food growth throughout the world from the chosen intervention boundary through the remaining horizon; an unchanged control uses the same saved source."
            }
            Self::FoodBloom => {
                "Treatment adds 0.5 food units per world cell at the chosen intervention boundary, with no scorch; an unchanged control uses the same source."
            }
            Self::ClosedWorld => {
                "Treatment disables newcomer restocking at the chosen intervention boundary; an unchanged control uses the same source."
            }
            Self::TemperatureStress => {
                "From the treatment boundary, set the discomfort health and energy drain multiplier to 0.01 and comfort band to 0.1. The saved temperature field, gradient and discomfort exponent remain in use; this does not warm the world. An unchanged control uses the same saved source."
            }
            Self::Cooperation => {
                "From the treatment boundary, set the donor fraction to 0.9, maximum transfer to 0.5 energy per recipient, and sharing distance to 40 world units. Transfers depend on giving behavior and are capped by the donor's current reserve fraction and recipient capacity; distance remains capped by the saved sharing radius. Keep the saved crossover partner chance. An unchanged control uses the same source."
            }
            Self::ArchiveElite(_) => {
                "Immediately inject one new agent with the inspected archived brain genome, fresh evaluator state and a new body, at a seeded whole-world position. Diet tendency is 0.5. The historical body, age, energy and evaluator state are not restored. An unchanged control uses the same saved source."
            }
        }
    }

    /// Number of independent worlds advanced, not independent seed replicates.
    #[must_use]
    pub const fn branch_count(self) -> u64 {
        match self {
            Self::Unchanged => 1,
            Self::Drought
            | Self::FoodBloom
            | Self::ClosedWorld
            | Self::TemperatureStress
            | Self::Cooperation
            | Self::ArchiveElite(_) => 2,
        }
    }

    /// Whether a treatment can wait while its source world evolves.
    #[must_use]
    pub const fn allows_delay(self) -> bool {
        !matches!(self, Self::Unchanged | Self::ArchiveElite(_))
    }
}

/// Actual saved-study limits supplied by the application runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabBranchCapabilities {
    /// Maximum post-checkpoint transitions per branch.
    pub max_ticks: u64,
    /// Maximum living population accepted in the selected source.
    pub max_population: usize,
}

impl LabBranchCapabilities {
    /// Refuse impossible limits before using them in native controls.
    ///
    /// # Errors
    /// Returns an explanation when limits cannot represent a bounded drought.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_ticks == 0
            || self.max_ticks > u64::from(u32::MAX)
            || self.max_population == 0
            || u32::try_from(self.max_population).is_err()
        {
            return Err(
                "Saved-study limits must be positive and fit the runner's bounded inputs.".into(),
            );
        }
        Ok(())
    }
}

/// Exact saved source and scientific choices shown before admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabBranchDraft {
    /// Complete observed metadata, revalidated by the application before admission.
    pub checkpoint: LabCheckpoint,
    /// Number of transitions after the saved source boundary.
    pub ticks: u64,
    /// Explicit bounded treatment; treatments include an unchanged control.
    pub treatment: LabBranchTreatment,
    /// Completed future transitions before applying the treatment; zero is immediate.
    pub intervention_delay_ticks: u64,
}

impl LabBranchDraft {
    /// Validate exact choices without clamping the source, treatment or horizon.
    ///
    /// # Errors
    /// Returns a refusal for invalid source evidence, bounds or tick overflow.
    pub fn validate(&self, capabilities: &LabBranchCapabilities) -> Result<(), String> {
        capabilities.validate()?;
        if !checkpoint_receipt_is_bounded(&self.checkpoint)
            || !branch_identifier_is_valid(&self.checkpoint.checkpoint_id)
        {
            return Err(
                "Select a complete, valid saved checkpoint before starting a study.".into(),
            );
        }
        if self.checkpoint.agent_count > capabilities.max_population {
            return Err(format!(
                "Saved population exceeds the runner's {}-agent limit.",
                capabilities.max_population
            ));
        }
        if self.ticks == 0 || self.ticks > capabilities.max_ticks {
            return Err(format!(
                "Study horizon must be in 1..={} ticks.",
                capabilities.max_ticks
            ));
        }
        if self.intervention_delay_ticks >= self.ticks {
            return Err(
                "Treatment delay must be shorter than the horizon, leaving an observed transition after application.".into(),
            );
        }
        if self.treatment == LabBranchTreatment::Unchanged && self.intervention_delay_ticks != 0 {
            return Err("An unchanged future has no intervention; select an immediate delay or a treatment.".into());
        }
        if matches!(self.treatment, LabBranchTreatment::ArchiveElite(_)) {
            if self.intervention_delay_ticks != 0 {
                return Err("An inspected archived brain must be injected immediately; a delayed archive cell could contain a different elite.".into());
            }
            if self.checkpoint.agent_count >= capabilities.max_population {
                return Err("The saved population leaves no headroom for one archived brain injection.".into());
            }
        }
        if self.checkpoint.tick.checked_add(self.ticks).is_none() {
            return Err("Saved tick plus study horizon overflows the tick counter.".into());
        }
        Ok(())
    }

    /// Requested absolute treatment boundary, absent for an unchanged future or overflow.
    #[must_use]
    pub fn intervention_tick(&self) -> Option<u64> {
        if self.treatment == LabBranchTreatment::Unchanged {
            None
        } else {
            self.checkpoint
                .tick
                .checked_add(self.intervention_delay_ticks)
        }
    }

    /// Exact timing disclosed by native composers, including invalid drafts.
    #[must_use]
    pub fn timing_description(&self) -> String {
        if self.treatment == LabBranchTreatment::Unchanged {
            return "No intervention is scheduled for this unchanged future.".into();
        }
        let boundary = self
            .intervention_tick()
            .map_or_else(|| "overflow".into(), |tick| tick.to_string());
        format!(
            "Treatment after {} future ticks, at completed tick {boundary}. Both futures evolve unchanged until that boundary; the next transition first uses the treatment.",
            self.intervention_delay_ticks,
        )
    }
}

/// Immutable latest study admission, retained across invalidation and exact retry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabBranchCreation {
    /// Stable application retry identity.
    pub request_id: String,
    /// Original observed owner session.
    pub session_id: HostSessionId,
    /// Complete source and choices locked until confirmation or explicit abandonment.
    pub draft: LabBranchDraft,
    /// Observed admission outcome.
    pub state: LabBranchCreationState,
}

/// Admission evidence, distinct from study completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabBranchCreationState {
    /// A service worker is awaiting the admission receipt.
    Pending,
    /// Delivery is unconfirmed; reuse the exact original request.
    Retryable {
        /// Bounded reason for the unconfirmed outcome.
        reason: String,
    },
    /// The managed service returned a bound admission receipt.
    Created {
        /// Actual managed study identity.
        branch_id: String,
    },
}

/// Latest managed study receipt; source and target ticks are not live progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabCheckpointBranch {
    /// Stable managed study identity.
    pub branch_id: String,
    /// Exact saved checkpoint identity.
    pub checkpoint_id: String,
    /// Actual human-readable request name, not an inferred treatment.
    pub branch_name: String,
    /// running, cancelling, completed, cancelled, failed or stopped.
    pub status: String,
    /// Actual saved source boundary.
    pub source_tick: u64,
    /// Admitted terminal boundary, not a current progress observation.
    pub target_tick: u64,
    /// Requested treatment boundary from the retained admission; absent for an unchanged study.
    pub intervention_tick: Option<u64>,
    /// Scientific digest of the saved source.
    pub world_digest: String,
    /// Verified report identity exposed only for completed work.
    pub artifact_id: Option<String>,
    /// Bounded terminal failure or interruption explanation.
    pub error_reason: Option<String>,
}

/// One bounded page of retained study receipts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabCheckpointBranchPage {
    /// Visible study receipts.
    pub items: Vec<LabCheckpointBranch>,
    /// Total retained studies.
    pub total: usize,
    /// Offset of this page.
    pub offset: usize,
    /// Cursor for the next page.
    pub next_cursor: Option<String>,
}

/// First observed differing digest lane at a completed tick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabBranchDivergence {
    /// Completed tick at which the lane differed.
    pub tick: u64,
    /// Diagnostic digest lane; not an internal transition ordering claim.
    pub stage: String,
    /// Actual bounded control lane evidence.
    pub control_digest: String,
    /// Actual bounded treatment lane evidence.
    pub branch_digest: String,
    /// Actual boundary at which the intervention was applied.
    pub command_applied_tick: u64,
    /// Bounded explanation retained from the report.
    pub details: String,
}

/// Observed population recovery from the actual intervention baseline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabBranchRecovery {
    /// Earliest completed boundary at the minimum population since the baseline.
    pub trough_tick: u64,
    /// Integer population required by the report's 80% recovery rule, with a floor of one.
    pub threshold_population: usize,
    /// Whether the terminal population meets that threshold.
    pub recovered_at_end: bool,
    /// First post-trough threshold observation, measured in ticks from the trough.
    /// Absent if the terminal population does not recover or no later sample exists.
    pub ticks_from_trough: Option<u64>,
}

impl LabBranchRecovery {
    /// Exact integer ceiling of 80% of the baseline, with the producer's one-agent floor.
    #[must_use]
    pub fn population_target(baseline_population: usize) -> usize {
        (baseline_population - baseline_population / 5).max(1)
    }

    /// Check recovery metadata against its retained baseline, trough and terminal observations.
    #[must_use]
    pub fn matches_observations(
        &self,
        baseline_tick: u64,
        baseline_population: usize,
        minimum_population: usize,
        terminal_tick: u64,
        terminal_population: usize,
    ) -> bool {
        let target = Self::population_target(baseline_population);
        let later_ticks = terminal_tick.checked_sub(self.trough_tick);
        self.threshold_population == target
            && (baseline_tick..=terminal_tick).contains(&self.trough_tick)
            && minimum_population <= baseline_population
            && minimum_population <= terminal_population
            && (self.trough_tick != baseline_tick || minimum_population == baseline_population)
            && (minimum_population != baseline_population || self.trough_tick == baseline_tick)
            && (self.trough_tick != terminal_tick || minimum_population == terminal_population)
            && self.recovered_at_end == (terminal_population >= target)
            && match (self.recovered_at_end, later_ticks, self.ticks_from_trough) {
                (false, Some(_), None) | (true, Some(0), None) => true,
                (true, Some(remaining), Some(elapsed)) => {
                    elapsed > 0
                        && elapsed <= remaining
                        && (minimum_population < target || elapsed == 1)
                }
                _ => false,
            }
    }
}

/// Descriptive differences across the complete recorded control/treatment trajectories.
/// These observations do not establish statistical significance or causal hysteresis.
#[derive(Clone, Debug, PartialEq)]
pub struct LabBranchPopulationDifference {
    /// Sum of control population minus treatment population over all recorded boundaries.
    pub integrated_deficit: f64,
    /// Sum of absolute population differences divided by max(sum of control populations, 1).
    pub normalized_difference: f64,
    /// Terminal control-minus-treatment population divided by max(control population, 1).
    pub terminal_gap: f64,
    /// Positive terminal population deficit divided by the peak positive deficit, or zero.
    pub residual_deficit_fraction: f64,
    /// Whether the absolute reported terminal gap exceeds the descriptive 5% threshold.
    pub exceeds_five_percent: bool,
}

impl LabBranchPopulationDifference {
    /// Validate the producer's descriptive ratios without inventing missing trajectory samples.
    #[must_use]
    pub fn is_bounded(&self) -> bool {
        self.integrated_deficit.is_finite()
            && self.normalized_difference.is_finite()
            && self.normalized_difference >= 0.0
            && self.terminal_gap.is_finite()
            && self.terminal_gap <= 1.0
            && self.residual_deficit_fraction.is_finite()
            && (0.0..=1.0).contains(&self.residual_deficit_fraction)
            && self.exceeds_five_percent == (self.terminal_gap.abs() > 0.05)
            && ((self.terminal_gap > 0.0) == (self.residual_deficit_fraction > 0.0))
            && (self.normalized_difference > 0.0
                || (self.integrated_deficit == 0.0 && self.terminal_gap == 0.0))
    }

    /// Bind the reported terminal gap to the two actual endpoint populations.
    #[must_use]
    pub fn matches_terminal(&self, control_population: usize, treatment_population: usize) -> bool {
        let (Ok(control), Ok(treatment)) = (
            u32::try_from(control_population),
            u32::try_from(treatment_population),
        ) else {
            return false;
        };
        let expected = (f64::from(control) - f64::from(treatment)) / f64::from(control.max(1));
        self.is_bounded() && (self.terminal_gap - expected).abs() <= 1e-12 * expected.abs().max(1.0)
    }
}

/// Compact terminal observations for one verified branch.
#[derive(Clone, Debug, PartialEq)]
pub struct LabBranchOutcome {
    /// Actual last recorded boundary.
    pub tick: u64,
    /// Living agents at the last boundary.
    pub population: usize,
    /// Ground-food energy units at the last boundary.
    pub total_food: f64,
    /// Sum of current live-agent energy reserves.
    pub total_energy: f64,
    /// Mean health units, unavailable when no agent is alive.
    pub average_health: Option<f64>,
    /// Scientific digest at the terminal boundary.
    pub final_digest: String,
    /// Intervention boundary; absent for the unchanged control.
    pub command_applied_tick: Option<u64>,
    /// Minimum population from the outcome's baseline through the final boundary.
    pub minimum_population: usize,
    /// First zero-population boundary, if observed.
    pub extinction_tick: Option<u64>,
    /// Boundary from which recovery and extinction observations are measured.
    /// Controls use the source; treatments use their actual intervention boundary.
    pub baseline_tick: u64,
    /// Living population at the baseline before the intervention.
    pub baseline_population: usize,
    /// Final/baseline population ratio, unavailable for an empty baseline population.
    pub recovery_ratio: Option<f64>,
    /// Retained trough and recovery timing, including a final-threshold observation.
    pub recovery: LabBranchRecovery,
    /// Whole-trajectory observations against control; absent on the control itself.
    pub population_difference: Option<LabBranchPopulationDifference>,
    /// First observed divergence against control, absent for control.
    pub first_divergence: Option<LabBranchDivergence>,
}

/// Verified compact report for one saved seed, with exact artifact provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct LabBranchReport {
    /// Managed study identity.
    pub branch_id: String,
    /// Verified report artifact identity.
    pub artifact_id: String,
    /// Exact scientific seed retained by the saved source.
    pub base_seed: u64,
    /// Saved source boundary.
    pub source_tick: u64,
    /// Actual terminal boundary of every reported arm.
    pub target_tick: u64,
    /// Shared saved scientific digest.
    pub source_world_digest: String,
    /// Exact retained source envelope byte count.
    pub source_byte_size: u64,
    /// BLAKE3 of the retained source envelope.
    pub source_checksum_blake3: String,
    /// Verified report JSON byte count.
    pub report_byte_size: u64,
    /// BLAKE3 of the verified report JSON bytes.
    pub report_checksum_blake3: String,
    /// SHA-256 of the verified report JSON bytes.
    pub report_checksum_sha256: String,
    /// Unchanged future from the saved source.
    pub control: LabBranchOutcome,
    /// Matched treatment, absent for an unchanged-only study.
    pub treatment: Option<LabBranchOutcome>,
}

/// Application evidence returned by the shared native worker.
pub enum LabWorkflowResponse {
    /// Bounded compiled-family and fresh-world capabilities.
    ExperimentCapabilities(LabExperimentCapabilities),
    /// Source-bound creation response after application admission.
    ExperimentCreated {
        /// Explicit experiment identity and retry key.
        request_id: String,
        /// Application source checked by the adapter.
        session_id: HostSessionId,
        /// Actual bounded batch observation, not a completed-science claim.
        experiment: LabExperiment,
    },
    /// Experiment catalog page.
    Experiments(LabExperimentPage),
    /// Batch details after a read or mutation request.
    Experiment(LabExperiment),
    /// Verified endpoint comparison.
    Comparison(LabComparison),
    /// Complete jointly corrected family with shared provenance and procedures.
    ComparisonFamily(LabComparisonFamily),
    /// Complete bounded retained-artifact page and its displayed destination.
    Artifacts(LabArtifactPage),
    /// Verified receipt for the exact frozen file export.
    ArtifactExported(LabArtifactExportReceipt),
    /// Retained checkpoint catalog page.
    Checkpoints(LabCheckpointPage),
    /// Verified service receipt for one source-bound save request.
    CheckpointCreated {
        /// Stable request identity, unchanged by retry.
        request_id: String,
        /// Owner session checked by the application provider.
        session_id: HostSessionId,
        /// Authoritative saved cut; it may precede the current live tick.
        checkpoint: LabCheckpoint,
    },
    /// Reconstructed immutable frame, never a live-owner replacement.
    CheckpointFrame {
        /// Requested checkpoint identity.
        checkpoint_id: String,
        /// Reconstructed scientific presentation.
        snapshot: Arc<RenderSnapshot>,
    },
    /// Current source observation and bounded replay limits.
    ReplayCapabilities(LabReplayCapabilities),
    /// Historical frame with its exact selected source and checked endpoint.
    ReplayFrame(LabReplayReview),
    /// Actual saved-study runner limits.
    BranchCapabilities(LabBranchCapabilities),
    /// Verified bounded archive catalog for one exact saved source.
    CheckpointArchive(LabCheckpointArchive),
    /// Source-bound managed study admission receipt.
    CheckpointBranchCreated {
        /// Original client retry identity.
        request_id: String,
        /// Application source checked by the adapter.
        session_id: HostSessionId,
        /// Actual managed study receipt.
        branch: LabCheckpointBranch,
    },
    /// Retained study catalog page.
    CheckpointBranches(LabCheckpointBranchPage),
    /// Managed study observation after read or cancellation.
    CheckpointBranch(LabCheckpointBranch),
    /// Verified report for the selected completed study.
    CheckpointBranchReport(Box<LabBranchReport>),
    /// Verified event target and its retained checkpoint provenance.
    EventFrame(LabEventReview),
}

/// Application adapter invoked on the model's bounded background worker.
pub type LabWorkflowSubmit =
    Arc<dyn Fn(LabWorkflowRequest) -> Result<LabWorkflowResponse, String> + Send + Sync>;

/// Active native panel; inactive panels do not schedule refreshes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabPanel {
    /// No Lab panel is visible.
    #[default]
    Inactive,
    /// Experiment catalog, progress and comparisons.
    Experiments,
    /// Saved scientific cuts.
    Checkpoints,
    /// Canonical events read from immutable live publications.
    Narrative,
}

/// Frontend intent reduced by the shared model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabAction {
    /// Open the fresh-world experiment composer and refresh its capabilities.
    NewExperiment,
    /// Leave the composer without cancelling any submitted creation.
    BackToExperiments,
    /// Choose a brain-family contrast or a single ecological treatment.
    ExperimentDesign(LabExperimentDesign),
    /// Choose an offered ecological coefficient and freeze its actual baseline.
    TreatmentParameter(LabExperimentParameter),
    /// Set the disclosed baseline multiplier without silently clamping it.
    TreatmentPercent(u16),
    /// Set the exact completed-tick boundary for the challenger assignment.
    TreatmentTick(u64),
    /// Select an offered reference family in the editable draft.
    DraftBaseline(String),
    /// Select an offered comparison family in the editable draft.
    DraftChallenger(String),
    /// Set the exact first seed without silently changing the cohort size.
    FirstSeed(u64),
    /// Set the exact number of independent matched seed pairs.
    SeedCount(usize),
    /// Set the exact scientific horizon for each run.
    TicksPerRun(u64),
    /// Explicitly submit or retry the frozen two-arm creation.
    CreateExperiment,
    /// Forget an unconfirmed idle request; its admitted experiment may still exist.
    AbandonExperimentRequest,
    /// Refresh visible application evidence.
    Refresh,
    /// Move to another experiment page.
    ExperimentsPage(Option<String>),
    /// Inspect a catalog experiment.
    SelectExperiment(String),
    /// Return to the experiment catalog.
    AllExperiments,
    /// Choose the reference arm.
    Baseline(String),
    /// Choose the comparison arm.
    Challenger(String),
    /// Choose the final-state observation used by the next comparison.
    Metric(LabMetric),
    /// Choose a bounded variant-page offset.
    VariantsPage(usize),
    /// Request a verified comparison.
    Compare,
    /// Compare all other admitted arms with the selected baseline.
    CompareFamily {
        /// False selects the current endpoint; true selects every supported endpoint.
        all_metrics: bool,
    },
    /// Page the retained complete matrix without starting another analysis.
    ComparisonFamilyPage(usize),
    /// Return to comparison setup, preserving selections and issuing no request.
    ClearComparisonFamily,
    /// Request cancellation of the selected batch.
    CancelExperiment,
    /// Request validated resume of the selected batch.
    ResumeExperiment,
    /// Retry failed runs from the exact status shown when this action was offered.
    RetryFailedExperiment {
        /// Selected retained experiment identity.
        experiment_id: String,
        /// Application source shown when the action was offered.
        session_id: HostSessionId,
        /// Observed failed generation; never refreshed implicitly during submission.
        expected_generation: u64,
    },
    /// Open or page retained artifacts within Experiments or Checkpoints.
    ArtifactsPage(Option<String>),
    /// Return to the prior panel without cancelling any file operation.
    BackFromArtifacts,
    /// Select one exact descriptor on the currently observed catalog page.
    SelectArtifact(String),
    /// Explicit frozen source and destination, checked again before submission.
    ExportArtifact {
        /// Owner observed when the button was rendered.
        session_id: HostSessionId,
        /// Complete catalog descriptor observed when the button was rendered.
        artifact: LabArtifact,
        /// Exact absolute destination displayed when the button was rendered.
        export_directory: String,
    },
    /// Open arbitrary-tick review for the selected saved checkpoint.
    OpenReplay,
    /// Leave the replay editor without replacing the presented world.
    BackFromReplay,
    /// Edit the exact decimal target; invalid text never becomes a different tick.
    ReplayTickText(String),
    /// Move the editable tick with checked signed integer arithmetic.
    ReplayStep(i64),
    /// Explicit reconstruction using the exact source and target shown by the control.
    SeekReplay {
        /// Application source observed when the seek control was rendered.
        session_id: HostSessionId,
        /// Complete frozen saved checkpoint metadata.
        checkpoint: LabCheckpoint,
        /// Exact requested scientific tick.
        target_tick: u64,
    },
    /// Move to another checkpoint catalog page.
    CheckpointsPage(Option<String>),
    /// Select a retained cut.
    SelectCheckpoint(String),
    /// Save or retry exactly as offered by the displayed control.
    CreateCheckpoint {
        /// Owner at paint time. A missing owner can never admit a save.
        session_id: Option<HostSessionId>,
        /// Detect duplicate clicks even after the previous save completes.
        previous_request_id: Option<String>,
        /// A confirmed receipt must not turn a queued retry into a new save.
        retry: bool,
    },
    /// Request a presentation-only reconstruction of the displayed cut.
    ReviewCheckpoint {
        /// Owner session at paint time.
        session_id: HostSessionId,
        /// Frozen selection, including its scientific digest.
        checkpoint: LabCheckpoint,
    },
    /// Configure a saved-source study or reopen its frozen unconfirmed request.
    NewCheckpointBranch,
    /// Return to saved checkpoints without cancelling admitted study work.
    BackToCheckpoints,
    /// Open or page the retained study catalog without creating work.
    CheckpointBranchesPage(Option<String>),
    /// Inspect an actual retained study receipt.
    SelectCheckpointBranch(String),
    /// Choose one disclosed saved-study treatment.
    BranchTreatment(LabBranchTreatment),
    /// Inspect or page the exact saved archive before choosing an elite.
    CheckpointArchivePage(Option<String>),
    /// Select one occupied cell from the currently inspected archive page.
    SelectArchiveElite(u64),
    /// Edit the deterministic placement seed of the selected archived brain.
    ArchivePlacementSeed(u64),
    /// Set the exact post-checkpoint horizon.
    BranchTicks(u64),
    /// Set the exact completed-tick wait before the saved-study treatment.
    BranchDelay(u64),
    /// Submit or exactly retry the frozen saved-source study.
    CreateCheckpointBranch,
    /// Forget only the local retry identity after its worker has finished.
    AbandonCheckpointBranchRequest,
    /// Request cooperative cancellation of the selected managed study.
    CancelCheckpointBranch,
    /// Read the selected completed study's verified terminal report.
    ReadCheckpointBranchReport,
    /// Review exactly the event that was selected when this action was rendered.
    ReviewEvent(LabEventIdentity),
    /// Discard a pending result, retaining its occupied worker slot.
    CancelRequest,
    /// Invalidate pending review; the frontend restores its own live view.
    ReturnLive,
}

struct LabJob {
    request: LabWorkflowRequest,
    generation: u64,
    context: u64,
    session: HostSessionId,
    result: Receiver<Result<LabWorkflowResponse, String>>,
}

/// One application-service worker and bounded, source-validated UI observations.
///
/// Frontends read the public projections and route intents through dispatch.
/// Changing session, selection or tab invalidates a result without releasing its
/// worker slot. A slow cancelled request therefore cannot spawn parallel reads.
#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Native frontends read the separate view flags, while replay request admission tracks a separate lifecycle."
)]
pub struct LabWorkflows {
    /// Optional application data-service adapter.
    pub submit: Option<LabWorkflowSubmit>,
    job: Option<LabJob>,
    generation: u64,
    context: u64,
    session: Option<HostSessionId>,
    panel: LabPanel,
    /// Whether the fresh-world composer replaces the experiment catalog.
    pub composing_experiment: bool,
    /// Last bounded capabilities observed from this application source.
    pub experiment_capabilities: Option<LabExperimentCapabilities>,
    /// Editable choices, distinct from a frozen pending creation request.
    pub experiment_draft: LabExperimentDraft,
    /// One immutable creation request retained through invalidation and retry.
    pub latest_experiment_creation: Option<LabExperimentCreation>,
    /// Last accepted experiment page.
    pub experiments: Option<LabExperimentPage>,
    experiment_cursor: Option<String>,
    /// Selected experiment identity.
    pub selected_experiment: Option<String>,
    /// Last accepted complete detail projection.
    pub batch: Option<LabExperiment>,
    /// Selected reference arm.
    pub baseline: Option<String>,
    /// Selected comparison arm.
    pub challenger: Option<String>,
    /// Selected final-state endpoint, independent of the chosen arms.
    pub metric: LabMetric,
    /// First visible variant row.
    pub variant_offset: usize,
    /// Last accepted comparison for the current plan and status generation.
    pub comparison: Option<LabComparison>,
    /// Last complete comparison family for the selected source and scientific scope.
    pub comparison_family: Option<LabComparisonFamily>,
    /// First displayed row of the retained complete family.
    pub comparison_family_offset: usize,
    /// Whether retained artifacts replace the current Experiments or Checkpoints view.
    pub viewing_artifacts: bool,
    /// Last validated complete artifact page from the current application source.
    pub artifacts: Option<LabArtifactPage>,
    artifact_cursor: Option<String>,
    /// Selected catalog identity; its complete metadata comes only from this page.
    pub selected_artifact: Option<String>,
    /// Historical file-operation observation retained across panel and source changes.
    pub latest_artifact_export: Option<LabArtifactExport>,
    /// Last accepted checkpoint page.
    pub checkpoints: Option<LabCheckpointPage>,
    checkpoint_cursor: Option<String>,
    /// Selected retained cut.
    pub selected_checkpoint: Option<String>,
    /// One bounded save record; an old-source record is informational only.
    pub latest_checkpoint_save: Option<LabCheckpointSave>,
    /// Whether arbitrary-tick review replaces the `SavedCuts` checkpoint view.
    pub viewing_replay: bool,
    /// Exact saved metadata frozen when the replay editor was opened.
    pub replay_checkpoint: Option<LabCheckpoint>,
    /// Bounded editable decimal target; more than twenty digits remains invalid.
    pub replay_tick_text: String,
    /// Current source observation and replay budget, never inferred from a frame.
    pub replay_capabilities: Option<LabReplayCapabilities>,
    /// Last successfully observed review; editing a target does not relabel it.
    pub replay_summary: Option<LabReplaySummary>,
    replay_review: Option<LabReplayReview>,
    replay_capabilities_requested: bool,
    /// Current subview of the existing Checkpoints panel.
    pub checkpoint_view: LabCheckpointView,
    /// Actual application limits for saved-source studies.
    pub branch_capabilities: Option<LabBranchCapabilities>,
    /// Exact displayed source and choices, also retained while admission is unconfirmed.
    pub branch_draft: Option<LabBranchDraft>,
    /// Most recent verified bounded archive page for this saved-study source.
    pub checkpoint_archive: Option<LabCheckpointArchive>,
    archive_cursor: Option<String>,
    /// Latest immutable saved-study admission and its receipt state.
    pub latest_branch_creation: Option<LabBranchCreation>,
    /// One bounded retained study catalog page.
    pub checkpoint_branches: Option<LabCheckpointBranchPage>,
    branch_cursor: Option<String>,
    /// Selected retained study identity.
    pub selected_branch: Option<String>,
    /// Latest accepted status for the selected study.
    pub branch: Option<LabCheckpointBranch>,
    /// Verified compact report bound to the selected completed receipt.
    pub branch_report: Option<LabBranchReport>,
    selected_event: Option<SelectedEvent>,
    event_review: Option<LabEventReview>,
    /// Bounded user-facing operation state or failure.
    pub notice: Option<String>,
    last_refresh: Option<Instant>,
}

fn bounded_message(message: &str) -> String {
    message.chars().take(2048).collect()
}

fn identity_is_bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= 256 && !value.chars().any(char::is_control)
}

fn artifact_text_is_bounded(value: &str, limit: usize) -> bool {
    !value.trim().is_empty()
        && value.len() <= limit
        && value
            .bytes()
            .all(|byte| byte.is_ascii() && !byte.is_ascii_control())
}

fn artifact_filename_is_valid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && !matches!(value, "." | "..")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn artifact_directory_is_valid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 4096
        && !value.chars().any(char::is_control)
        && std::path::Path::new(value).is_absolute()
        && !std::path::Path::new(value)
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
}

/// Whether an export capsule identity is one bounded safe path component.
#[must_use]
pub fn artifact_export_request_identity_is_valid(request_id: &str) -> bool {
    !request_id.is_empty()
        && request_id.len() <= 256
        && request_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn artifact_cursor_offset(cursor: Option<&str>) -> Option<usize> {
    cursor.map_or(Some(0), |value| {
        value.parse::<usize>().ok().filter(|offset| {
            value.len() <= 20
                && *offset > 0
                && offset.is_multiple_of(LAB_PAGE_SIZE)
                && offset.to_string() == value
        })
    })
}

fn archive_cursor_offset(cursor: Option<&str>) -> Option<usize> {
    cursor.map_or(Some(0), |value| {
        value.parse::<usize>().ok().filter(|offset| {
            value.len() <= 20
                && *offset > 0
                && offset.is_multiple_of(LAB_ARCHIVE_PAGE_SIZE)
                && offset.to_string() == value
        })
    })
}

fn artifact_export_receipt_matches(
    receipt: &LabArtifactExportReceipt,
    export: &LabArtifactExport,
) -> bool {
    let capsule = std::path::Path::new(&export.export_directory).join(&export.request_id);
    receipt.request_id == export.request_id
        && receipt.session_id == export.session_id
        && receipt.artifact == export.artifact
        && receipt.export_directory == export.export_directory
        && receipt.artifact.validate().is_ok()
        && receipt.artifact.byte_size <= LAB_MAX_ARTIFACT_BYTES as u64
        && artifact_export_request_identity_is_valid(&receipt.request_id)
        && artifact_directory_is_valid(&receipt.export_directory)
        && capsule.join(&receipt.artifact.filename).to_str() == Some(receipt.output_path.as_str())
        && capsule.join("export-manifest.json").to_str() == Some(receipt.manifest_path.as_str())
}

/// Whether a save identity can cross the native application boundary.
#[must_use]
pub fn checkpoint_request_identity_is_valid(request_id: &str) -> bool {
    identity_is_bounded(request_id)
}

/// Whether an explicit experiment identity leaves room for the longest run suffix.
#[must_use]
pub fn experiment_request_identity_is_valid(request_id: &str) -> bool {
    !request_id.is_empty()
        && request_id.len() <= MAX_EXPERIMENT_REQUEST_ID_BYTES
        && request_id != "."
        && !request_id.contains("..")
        && request_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn reserve_checkpoint_sequence(counter: &AtomicU64) -> Option<u64> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1)?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(reserved) => return Some(reserved),
            Err(observed) => current = observed,
        }
    }
}

fn next_checkpoint_request(session: HostSessionId) -> Option<String> {
    let sequence = reserve_checkpoint_sequence(&NEXT_CHECKPOINT_REQUEST)?;
    // This client namespace uses independent thread entropy, never the world's
    // scientific RNG. The checked process-wide sequence prevents reuse across
    // frontend instances and source resets even if they share a namespace.
    let namespace = CHECKPOINT_CLIENT_NAMESPACE.get_or_init(rand::random::<u128>);
    Some(format!(
        "native-lab-{:016x}-{namespace:032x}-{sequence:016x}",
        session.get(),
    ))
}

pub(crate) fn checkpoint_receipt_is_bounded(checkpoint: &LabCheckpoint) -> bool {
    identity_is_bounded(&checkpoint.checkpoint_id)
        && checkpoint.byte_size > 0
        && checkpoint.byte_size <= scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES as u64
        && u64::try_from(checkpoint.agent_count).is_ok_and(|count| count <= checkpoint.byte_size)
        // WorldDigestV1 is FNV-1a64; artifact BLAKE3/SHA-256 checksums are
        // separate fields and must never stand in for this scientific digest.
        && checkpoint.world_digest.len() == std::mem::size_of::<u64>() * 2
        && checkpoint
            .world_digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn branch_identifier_is_valid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn lowercase_hex_is_valid(value: &str, bytes: usize) -> bool {
    value.len() == bytes
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn branch_is_bounded(branch: &LabCheckpointBranch) -> bool {
    branch_identifier_is_valid(&branch.branch_id)
        && branch_identifier_is_valid(&branch.checkpoint_id)
        && branch_identifier_is_valid(&branch.branch_name)
        && branch.branch_name.len() <= 64
        && matches!(
            branch.status.as_str(),
            "running" | "cancelling" | "completed" | "cancelled" | "failed" | "stopped"
        )
        && branch
            .target_tick
            .checked_sub(branch.source_tick)
            .is_some_and(|ticks| ticks > 0 && u32::try_from(ticks).is_ok())
        && branch
            .intervention_tick
            .is_none_or(|tick| (branch.source_tick..branch.target_tick).contains(&tick))
        && lowercase_hex_is_valid(&branch.world_digest, std::mem::size_of::<u64>() * 2)
        && branch
            .artifact_id
            .as_ref()
            .is_none_or(|id| branch_identifier_is_valid(id))
        && (branch.status == "completed") == branch.artifact_id.is_some()
        && branch
            .error_reason
            .as_ref()
            .is_none_or(|reason| reason.len() <= 2048)
}

fn branch_matches_draft(branch: &LabCheckpointBranch, draft: &LabBranchDraft) -> bool {
    branch_is_bounded(branch)
        && branch.checkpoint_id == draft.checkpoint.checkpoint_id
        && branch.branch_name == draft.treatment.key()
        && branch.source_tick == draft.checkpoint.tick
        && Some(branch.target_tick) == draft.checkpoint.tick.checked_add(draft.ticks)
        && branch.intervention_tick == draft.intervention_tick()
        && branch.world_digest == draft.checkpoint.world_digest
}

fn branch_has_same_source(previous: &LabCheckpointBranch, next: &LabCheckpointBranch) -> bool {
    previous.branch_id == next.branch_id
        && previous.checkpoint_id == next.checkpoint_id
        && previous.branch_name == next.branch_name
        && previous.source_tick == next.source_tick
        && previous.target_tick == next.target_tick
        && previous.intervention_tick == next.intervention_tick
        && previous.world_digest == next.world_digest
}

fn branch_transition_is_valid(previous: &LabCheckpointBranch, next: &LabCheckpointBranch) -> bool {
    branch_has_same_source(previous, next)
        && match previous.status.as_str() {
            "running" => true,
            "cancelling" => next.status != "running",
            _ => previous.status == next.status && previous.artifact_id == next.artifact_id,
        }
}

fn branch_outcome_is_bounded(
    outcome: &LabBranchOutcome,
    source_tick: u64,
    target_tick: u64,
    intervention_tick: Option<u64>,
) -> bool {
    let (Ok(population), Ok(baseline_population)) = (
        u32::try_from(outcome.population),
        u32::try_from(outcome.baseline_population),
    ) else {
        return false;
    };
    let ratio_valid = if outcome.baseline_population == 0 {
        outcome.recovery_ratio.is_none()
    } else {
        let expected = f64::from(population) / f64::from(baseline_population);
        outcome.recovery_ratio.is_some_and(|ratio| {
            ratio.is_finite()
                && ratio >= 0.0
                && (ratio - expected).abs() <= 1e-12 * expected.max(1.0)
        })
    };
    let health_valid = if outcome.population == 0 {
        outcome.average_health.is_none()
            && outcome.total_energy.classify() == std::num::FpCategory::Zero
    } else {
        outcome
            .average_health
            .is_some_and(|health| health.is_finite() && health >= 0.0)
    };
    outcome.tick == target_tick
        && outcome.total_food.is_finite()
        && outcome.total_food >= 0.0
        && outcome.total_energy.is_finite()
        && outcome.total_energy >= 0.0
        && health_valid
        && lowercase_hex_is_valid(&outcome.final_digest, std::mem::size_of::<u64>() * 2)
        && outcome.command_applied_tick == intervention_tick
        && outcome.baseline_tick == intervention_tick.unwrap_or(source_tick)
        && outcome.minimum_population <= outcome.population
        && outcome.minimum_population <= outcome.baseline_population
        && (outcome.minimum_population == 0) == outcome.extinction_tick.is_some()
        && outcome
            .extinction_tick
            .is_none_or(|tick| tick == outcome.recovery.trough_tick)
        && ratio_valid
        && outcome.recovery.matches_observations(
            outcome.baseline_tick,
            outcome.baseline_population,
            outcome.minimum_population,
            target_tick,
            outcome.population,
        )
        && outcome.population_difference.is_some() == intervention_tick.is_some()
        && outcome
            .population_difference
            .as_ref()
            .is_none_or(LabBranchPopulationDifference::is_bounded)
        && outcome.first_divergence.as_ref().is_none_or(|divergence| {
            intervention_tick.is_some_and(|tick| divergence.tick > tick)
                && divergence.tick <= target_tick
                && Some(divergence.command_applied_tick) == intervention_tick
                && identity_is_bounded(&divergence.stage)
                && divergence.stage.len() <= 128
                && !divergence.control_digest.is_empty()
                && !divergence.branch_digest.is_empty()
                && divergence.control_digest.len() <= 2048
                && divergence.branch_digest.len() <= 2048
                && divergence.control_digest != divergence.branch_digest
                && divergence.details.len() <= 2048
        })
}

pub(crate) fn branch_report_matches_receipt(
    report: &LabBranchReport,
    branch: &LabCheckpointBranch,
) -> bool {
    branch_is_bounded(branch)
        && branch.status == "completed"
        && report.branch_id == branch.branch_id
        && Some(&report.artifact_id) == branch.artifact_id.as_ref()
        && report.source_tick == branch.source_tick
        && report.target_tick == branch.target_tick
        && report.source_world_digest == branch.world_digest
        && report.source_byte_size > 0
        && report.source_byte_size <= scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES as u64
        && report.report_byte_size > 0
        && report.report_byte_size <= LAB_MAX_BRANCH_REPORT_BYTES as u64
        && lowercase_hex_is_valid(&report.source_checksum_blake3, 64)
        && lowercase_hex_is_valid(&report.report_checksum_blake3, 64)
        && lowercase_hex_is_valid(&report.report_checksum_sha256, 64)
        && branch_outcome_is_bounded(
            &report.control,
            report.source_tick,
            report.target_tick,
            None,
        )
        && report.treatment.is_some() == branch.intervention_tick.is_some()
        && report.treatment.as_ref().is_none_or(|treatment| {
            (branch.intervention_tick != Some(report.source_tick)
                || treatment.baseline_population == report.control.baseline_population)
                && (treatment.first_divergence.is_some()
                    || (treatment.final_digest == report.control.final_digest
                        && treatment.population == report.control.population
                        && treatment.total_food == report.control.total_food
                        && treatment.total_energy == report.control.total_energy
                        && treatment.average_health == report.control.average_health))
                && branch_outcome_is_bounded(
                    treatment,
                    report.source_tick,
                    report.target_tick,
                    branch.intervention_tick,
                )
                && treatment
                    .population_difference
                    .as_ref()
                    .is_some_and(|difference| {
                        difference.matches_terminal(report.control.population, treatment.population)
                            && (treatment.first_divergence.is_some()
                                || (difference.integrated_deficit == 0.0
                                    && difference.normalized_difference == 0.0))
                    })
        })
}

fn page_is_bounded<T>(items: &[T], offset: usize, total: usize, next: Option<&str>) -> bool {
    items.len() <= LAB_PAGE_SIZE
        && offset <= total
        && items.len() <= total.saturating_sub(offset)
        && next.map_or(offset + items.len() == total, |cursor| {
            cursor.len() <= 20
                && cursor
                    .parse::<usize>()
                    .is_ok_and(|next| next == offset + items.len() && next > offset && next < total)
        })
}

fn summary_is_bounded(summary: &LabExperimentSummary) -> bool {
    identity_is_bounded(&summary.experiment_id)
        && summary.status.len() <= 64
        && summary.total_runs <= 4096
        && summary.completed_runs <= summary.total_runs
        && summary.failed_runs <= summary.total_runs - summary.completed_runs
}

fn batch_is_bounded(batch: &LabExperiment) -> bool {
    summary_is_bounded(&batch.summary)
        && identity_is_bounded(&batch.plan_digest)
        && !batch.variants.is_empty()
        && batch.variants.len() <= LAB_MAX_VARIANTS
        && batch.variants.iter().all(|row| {
            identity_is_bounded(&row.variant_id)
                && row.brain_family.len() <= 256
                && row.total_runs <= 128
                && row.completed_runs <= row.total_runs
                && row.failed_runs <= row.total_runs - row.completed_runs
                && row.running_runs <= row.total_runs - row.completed_runs - row.failed_runs
        })
        && batch
            .variants
            .iter()
            .map(|row| row.total_runs)
            .sum::<usize>()
            == batch.summary.total_runs
        && batch
            .variants
            .iter()
            .map(|row| row.completed_runs)
            .sum::<usize>()
            == batch.summary.completed_runs
        && batch
            .variants
            .iter()
            .map(|row| row.failed_runs)
            .sum::<usize>()
            == batch.summary.failed_runs
        && batch
            .variants
            .iter()
            .map(|row| &row.variant_id)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == batch.variants.len()
}

fn created_experiment_matches_draft(
    experiment: &LabExperiment,
    request_id: &str,
    draft: &LabExperimentDraft,
) -> bool {
    if !batch_is_bounded(experiment)
        || experiment.summary.experiment_id != request_id
        || experiment.variants.len() != 2
        || draft.seed_count.checked_mul(2) != Some(experiment.summary.total_runs)
    {
        return false;
    }
    [
        ("baseline", &draft.baseline_family),
        ("challenger", &draft.challenger_family),
    ]
    .into_iter()
    .all(|(id, family)| {
        experiment.variants.iter().any(|variant| {
            variant.variant_id == id
                && &variant.brain_family == family
                && variant.total_runs == draft.seed_count
        })
    })
}

fn comparison_matches_batch(comparison: &LabComparison, batch: &LabExperiment) -> bool {
    let same_generation = comparison.status_generation == batch.generation;
    comparison.plan_digest == batch.plan_digest && same_generation
}

fn comparison_family_matches_batch(family: &LabComparisonFamily, batch: &LabExperiment) -> bool {
    batch_is_bounded(batch)
        && family.experiment_id == batch.summary.experiment_id
        && family.plan_digest == batch.plan_digest
        && family.status_generation == batch.generation
        && batch.variants.iter().any(|row| row.variant_id == family.baseline_variant)
        && batch.variants.iter().all(|row| {
            row.total_runs == family.matched_seeds.len()
                && row.completed_runs == row.total_runs
        })
        && batch.variants.iter()
            .filter(|row| row.variant_id != family.baseline_variant)
            .map(|row| &row.variant_id)
            .eq(family.challenger_variants.iter())
}

impl LabWorkflows {
    /// Invalidate pending results without releasing an occupied worker slot.
    pub fn invalidate(&mut self) {
        // Saturation cannot resurrect an old generation: request admission also
        // refuses when this counter is exhausted.
        self.context = self.context.saturating_add(1);
        self.last_refresh = None;
        self.comparison_family = None;
        self.comparison_family_offset = 0;
        self.event_review = None;
        self.replay_review = None;
        if let Some(creation) = &mut self.latest_experiment_creation
            && matches!(creation.state, LabExperimentCreationState::Pending)
        {
            creation.state = LabExperimentCreationState::Retryable {
                reason: "Creation result discarded; the application may still admit it. Retry the exact request on its original source.".into(),
            };
        }
        if let Some(save) = &mut self.latest_checkpoint_save
            && matches!(save.state, LabCheckpointSaveState::Pending)
        {
            save.state = LabCheckpointSaveState::Retryable {
                reason: "Save result discarded; the service may still complete. Retry the same identity only on the original source.".into(),
            };
        }
        if let Some(creation) = &mut self.latest_branch_creation
            && matches!(creation.state, LabBranchCreationState::Pending)
        {
            creation.state = LabBranchCreationState::Retryable {
                reason: "Study admission result discarded; work may still be admitted. Retry the exact saved source and choices on their original application source.".into(),
            };
        }
    }

    /// Bind observations and future work to the actual owner and visible panel.
    pub fn synchronize(&mut self, session: HostSessionId, panel: LabPanel) {
        if self.session != Some(session) {
            self.reset_observations();
            self.session = Some(session);
            self.note_prior_checkpoint_save();
            self.note_prior_experiment_creation();
            self.note_prior_branch_creation();
        }
        if self.panel != panel {
            self.invalidate();
            self.clear_replay_state();
            self.viewing_artifacts = false;
            self.artifacts = None;
            self.artifact_cursor = None;
            self.selected_artifact = None;
            self.panel = panel;
        }
    }

    /// Bind a selection to its complete canonical evidence, without cloning on
    /// every live publication. Eviction or changed content invalidates pending
    /// narrative work, without disturbing services in another visible panel.
    pub fn select_event(
        &mut self,
        selection: Option<(LabEventIdentity, &scriptbots_core::narrative::EventRecord)>,
    ) {
        let selection = selection.filter(|(event, record)| {
            self.session == Some(event.session_id)
                && event.ordinal > 0
                && event.tick == record.tick.0
        });
        let unchanged = match (&self.selected_event, &selection) {
            (None, None) => true,
            (Some(previous), Some((event, record))) => {
                previous.identity == *event && &previous.record == *record
            }
            _ => false,
        };
        if unchanged {
            return;
        }
        // Live retention still changes while another panel is open. Its
        // checkpoint save or experiment read does not depend on this selection;
        // the panel transition already invalidated any older event request.
        if self.panel == LabPanel::Narrative {
            self.invalidate();
        }
        self.selected_event = selection.map(|(identity, record)| SelectedEvent {
            identity,
            record: record.clone(),
        });
    }

    /// Take one accepted event frame after polling the bounded worker.
    /// Any intervening selection, source or panel change clears this result.
    pub const fn take_event_review(&mut self) -> Option<LabEventReview> {
        self.event_review.take()
    }

    fn note_prior_experiment_creation(&mut self) {
        if let Some(creation) = &self.latest_experiment_creation
            && self.session != Some(creation.session_id)
            && !matches!(creation.state, LabExperimentCreationState::Created { .. })
        {
            self.notice = Some(format!(
                "Previous source creation {} is unconfirmed. Return to that source to retry, or explicitly abandon its local retry identity before composing a new request.",
                creation.request_id,
            ));
        }
    }

    fn has_unconfirmed_experiment_creation(&self) -> bool {
        self.latest_experiment_creation
            .as_ref()
            .is_some_and(|creation| {
                !matches!(creation.state, LabExperimentCreationState::Created { .. })
            })
    }

    /// Whether the next creation retries an unconfirmed request on this exact source.
    #[must_use]
    pub fn will_retry_experiment_creation(&self) -> bool {
        self.latest_experiment_creation
            .as_ref()
            .is_some_and(|creation| {
                self.session == Some(creation.session_id)
                    && !matches!(creation.state, LabExperimentCreationState::Created { .. })
            })
    }

    /// Whether the composer may change scientific choices before explicit submission.
    #[must_use]
    pub fn can_edit_experiment_draft(&self) -> bool {
        self.composing_experiment
            && self.panel == LabPanel::Experiments
            && self.session.is_some()
            && self.experiment_capabilities.is_some()
            && !self.is_busy()
            && !self.has_unconfirmed_experiment_creation()
    }

    /// Whether one bounded new creation or exact same-source retry can be submitted.
    #[must_use]
    pub fn can_create_experiment(&self) -> bool {
        if !self.composing_experiment
            || self.panel != LabPanel::Experiments
            || self.session.is_none()
            || self.submit.is_none()
            || self.is_busy()
            || (self.has_unconfirmed_experiment_creation()
                && !self.will_retry_experiment_creation())
        {
            return false;
        }
        let Some(capabilities) = &self.experiment_capabilities else {
            return false;
        };
        let draft = self
            .latest_experiment_creation
            .as_ref()
            .filter(|_| self.will_retry_experiment_creation())
            .map_or(&self.experiment_draft, |creation| &creation.draft);
        draft.validate(capabilities).is_ok()
    }

    /// Whether an idle unconfirmed request can be forgotten locally.
    ///
    /// Forgetting the identity does not cancel an experiment that was admitted.
    #[must_use]
    pub fn can_abandon_experiment_request(&self) -> bool {
        !self.is_busy() && self.has_unconfirmed_experiment_creation()
    }

    fn accept_experiment_capabilities(&mut self, capabilities: LabExperimentCapabilities) -> bool {
        if !self.composing_experiment || self.panel != LabPanel::Experiments {
            return false;
        }
        if capabilities.validate().is_err() {
            self.experiment_capabilities = None;
            return false;
        }
        if self.experiment_draft.baseline_family.is_empty()
            && self.experiment_draft.challenger_family.is_empty()
            && !self.has_unconfirmed_experiment_creation()
        {
            self.experiment_draft.baseline_family = capabilities
                .families
                .iter()
                .find(|family| family.as_str() == "mlp.baseline")
                .or_else(|| capabilities.families.first())
                .cloned()
                .unwrap_or_default();
            self.experiment_draft.challenger_family = capabilities
                .families
                .iter()
                .find(|family| {
                    family.as_str() == "dwraon.baseline"
                        && *family != &self.experiment_draft.baseline_family
                })
                .or_else(|| {
                    capabilities
                        .families
                        .iter()
                        .find(|family| *family != &self.experiment_draft.baseline_family)
                })
                .cloned()
                .unwrap_or_default();
        }
        self.experiment_capabilities = Some(capabilities);
        true
    }

    fn create_experiment(&mut self) {
        if !self.can_create_experiment() {
            self.set_notice("Creation requires a valid disclosed draft, current application capabilities, the Experiments composer and a free worker slot.");
            return;
        }
        let Some(session_id) = self.session else {
            return;
        };
        let (request_id, draft) = if self.will_retry_experiment_creation() {
            let Some(creation) = &self.latest_experiment_creation else {
                return;
            };
            (creation.request_id.clone(), creation.draft.clone())
        } else {
            let Some(request_id) = next_checkpoint_request(session_id)
                .filter(|identity| experiment_request_identity_is_valid(identity))
            else {
                self.set_notice("Experiment request identities are exhausted.");
                return;
            };
            (request_id, self.experiment_draft.clone())
        };
        let request = LabWorkflowRequest::CreateExperiment {
            request_id: request_id.clone(),
            session_id,
            draft: draft.clone(),
        };
        self.latest_experiment_creation = Some(LabExperimentCreation {
            request_id,
            session_id,
            draft,
            state: LabExperimentCreationState::Pending,
        });
        self.start(request.clone());
        if self.is_busy() {
            self.set_notice(
                "Submitting the frozen experiment request; awaiting application admission.",
            );
        } else {
            let reason = self
                .notice
                .clone()
                .unwrap_or_else(|| "Experiment worker did not start.".into());
            self.experiment_creation_unconfirmed(&request, &reason);
        }
    }

    fn experiment_creation_unconfirmed(&mut self, request: &LabWorkflowRequest, reason: &str) {
        let LabWorkflowRequest::CreateExperiment {
            request_id,
            session_id,
            draft,
        } = request
        else {
            return;
        };
        if let Some(creation) = &mut self.latest_experiment_creation
            && creation.request_id == *request_id
            && creation.session_id == *session_id
            && creation.draft == *draft
            && !matches!(creation.state, LabExperimentCreationState::Created { .. })
        {
            creation.state = LabExperimentCreationState::Retryable {
                reason: bounded_message(reason),
            };
        }
    }

    fn finish_experiment_creation(
        &mut self,
        request: &LabWorkflowRequest,
        result: Result<LabWorkflowResponse, String>,
    ) {
        let LabWorkflowRequest::CreateExperiment {
            request_id,
            session_id,
            draft,
        } = request
        else {
            return;
        };
        let reason = match result {
            Ok(LabWorkflowResponse::ExperimentCreated {
                request_id: returned_id,
                session_id: returned_session,
                experiment,
            }) if returned_id == *request_id
                && returned_session == *session_id
                && self.session == Some(*session_id)
                && self.panel == LabPanel::Experiments
                && self.composing_experiment
                && self
                    .latest_experiment_creation
                    .as_ref()
                    .is_some_and(|creation| {
                        creation.request_id == *request_id
                            && creation.session_id == *session_id
                            && creation.draft == *draft
                    })
                && experiment_request_identity_is_valid(request_id)
                && created_experiment_matches_draft(&experiment, request_id, draft) =>
            {
                self.notice = Some(format!(
                    "Experiment {} admitted; observed status: {}.",
                    experiment.summary.experiment_id, experiment.summary.status,
                ));
                self.latest_experiment_creation = Some(LabExperimentCreation {
                    request_id: returned_id,
                    session_id: returned_session,
                    draft: draft.clone(),
                    state: LabExperimentCreationState::Created {
                        experiment_id: experiment.summary.experiment_id.clone(),
                    },
                });
                self.composing_experiment = false;
                self.experiments = None;
                self.experiment_cursor = None;
                self.selected_experiment = Some(experiment.summary.experiment_id.clone());
                self.baseline = Some("baseline".into());
                self.challenger = Some("challenger".into());
                self.comparison = None;
                self.variant_offset = 0;
                self.accept_batch(experiment);
                self.last_refresh = Some(Instant::now());
                return;
            }
            Ok(_) => {
                "Experiment receipt did not match the frozen request, source or two-arm cohort."
                    .into()
            }
            Err(error) => bounded_message(&error),
        };
        self.experiment_creation_unconfirmed(request, &reason);
        self.set_notice(format!(
            "Experiment creation is unconfirmed: {reason}. Retry preserves the exact identity and inputs."
        ));
    }

    fn has_unconfirmed_branch_creation(&self) -> bool {
        self.latest_branch_creation
            .as_ref()
            .is_some_and(|creation| {
                !matches!(creation.state, LabBranchCreationState::Created { .. })
            })
    }

    fn note_prior_branch_creation(&mut self) {
        if let Some(creation) = &self.latest_branch_creation
            && self.session != Some(creation.session_id)
            && !matches!(creation.state, LabBranchCreationState::Created { .. })
        {
            self.set_notice(format!(
                "Study request {} belongs to a previous application source and remains unconfirmed. Return to that source for exact retry, or explicitly abandon the local identity after its worker finishes. Its study may already exist.",
                creation.request_id,
            ));
        }
    }

    /// Whether the next admission retries one unconfirmed request on its original source.
    #[must_use]
    pub fn will_retry_branch_creation(&self) -> bool {
        self.latest_branch_creation
            .as_ref()
            .is_some_and(|creation| {
                self.session == Some(creation.session_id)
                    && !matches!(creation.state, LabBranchCreationState::Created { .. })
            })
    }

    /// Whether the displayed saved-study draft is still editable.
    #[must_use]
    pub fn can_edit_branch_draft(&self) -> bool {
        self.panel == LabPanel::Checkpoints
            && self.checkpoint_view == LabCheckpointView::BranchComposer
            && self.session.is_some()
            && self.branch_capabilities.is_some()
            && self.branch_draft.is_some()
            && !self.is_busy()
            && !self.has_unconfirmed_branch_creation()
    }

    /// Whether a valid disclosed study or an exact same-source retry can be submitted.
    #[must_use]
    pub fn can_create_checkpoint_branch(&self) -> bool {
        if self.panel != LabPanel::Checkpoints
            || self.checkpoint_view != LabCheckpointView::BranchComposer
            || self.session.is_none()
            || self.submit.is_none()
            || self.is_busy()
            || (self.has_unconfirmed_branch_creation() && !self.will_retry_branch_creation())
        {
            return false;
        }
        let Some(capabilities) = &self.branch_capabilities else {
            return false;
        };
        self.branch_draft
            .as_ref()
            .filter(|draft| {
                self.latest_branch_creation
                    .as_ref()
                    .filter(|_| self.has_unconfirmed_branch_creation())
                    .is_none_or(|creation| creation.draft == **draft)
            })
            .is_some_and(|draft| {
                draft.validate(capabilities).is_ok()
                    && match draft.treatment {
                        LabBranchTreatment::ArchiveElite(selection) if !self.will_retry_branch_creation() => {
                            self.checkpoint_archive.as_ref().is_some_and(|page| {
                                page.checkpoint == draft.checkpoint
                                    && page.source_checksum == selection.source_checksum
                                    && page.availability == LabArchiveAvailability::Available
                            })
                        }
                        _ => true,
                    }
            })
    }

    /// Whether local unconfirmed study identity may be forgotten without a live worker.
    #[must_use]
    pub fn can_abandon_branch_request(&self) -> bool {
        !self.is_busy() && self.has_unconfirmed_branch_creation()
    }

    /// Whether the selected observed study can receive a cancellation request.
    #[must_use]
    pub fn can_cancel_checkpoint_branch(&self) -> bool {
        self.panel == LabPanel::Checkpoints
            && self.checkpoint_view == LabCheckpointView::BranchDetail
            && self.submit.is_some()
            && !self.is_busy()
            && self.branch.as_ref().is_some_and(|branch| {
                self.selected_branch.as_ref() == Some(&branch.branch_id)
                    && branch.status == "running"
            })
    }

    /// Whether a completed selected receipt supports a verified report read.
    #[must_use]
    pub fn can_read_branch_report(&self) -> bool {
        self.panel == LabPanel::Checkpoints
            && self.checkpoint_view == LabCheckpointView::BranchDetail
            && self.submit.is_some()
            && !self.is_busy()
            && self.branch.as_ref().is_some_and(|branch| {
                self.selected_branch.as_ref() == Some(&branch.branch_id)
                    && branch.status == "completed"
                    && branch.artifact_id.is_some()
            })
    }

    fn open_branch_composer(&mut self) {
        if self.panel != LabPanel::Checkpoints {
            self.set_notice("Open Checkpoints before configuring a saved-source study.");
            return;
        }
        let draft = if let Some(creation) = &self.latest_branch_creation
            && !matches!(creation.state, LabBranchCreationState::Created { .. })
        {
            Some(creation.draft.clone())
        } else {
            self.selected_checkpoint_metadata()
                .map(|checkpoint| LabBranchDraft {
                    checkpoint: checkpoint.clone(),
                    ticks: 100,
                    treatment: LabBranchTreatment::Unchanged,
                    intervention_delay_ticks: 0,
                })
        };
        let Some(draft) = draft else {
            self.set_notice("Select an actual retained checkpoint before configuring its future.");
            return;
        };
        self.invalidate();
        self.checkpoint_view = LabCheckpointView::BranchComposer;
        self.branch_draft = Some(draft);
        self.branch_capabilities = None;
        self.checkpoint_archive = None;
        self.archive_cursor = None;
        self.branch_report = None;
        self.note_prior_branch_creation();
        if !self.is_busy() {
            self.start(LabWorkflowRequest::BranchCapabilities);
        }
    }

    fn create_checkpoint_branch(&mut self) {
        if !self.can_create_checkpoint_branch() {
            self.set_notice("Study admission requires a valid disclosed saved source, current runner limits, its original application source and a free worker slot.");
            return;
        }
        let (Some(session_id), Some(draft)) = (self.session, self.branch_draft.clone()) else {
            return;
        };
        let request_id = if self.will_retry_branch_creation() {
            let Some(creation) = &self.latest_branch_creation else {
                return;
            };
            creation.request_id.clone()
        } else {
            let Some(identity) = next_checkpoint_request(session_id) else {
                self.set_notice("Study request identities are exhausted.");
                return;
            };
            identity
        };
        let request = LabWorkflowRequest::CreateCheckpointBranch {
            request_id: request_id.clone(),
            session_id,
            draft: draft.clone(),
        };
        self.latest_branch_creation = Some(LabBranchCreation {
            request_id,
            session_id,
            draft,
            state: LabBranchCreationState::Pending,
        });
        self.start(request.clone());
        if self.is_busy() {
            self.set_notice(
                "Submitting the frozen saved-source study; awaiting managed admission.",
            );
        } else {
            let reason = self
                .notice
                .clone()
                .unwrap_or_else(|| "Study worker did not start.".into());
            self.branch_creation_unconfirmed(&request, &reason);
        }
    }

    fn checkpoint_archive_page(&mut self, cursor: Option<String>) {
        if !self.allow_branch_draft_edit() {
            return;
        }
        if archive_cursor_offset(cursor.as_deref()).is_none() {
            self.set_notice("The saved archive page cursor is invalid.");
            return;
        }
        let Some(draft) = &self.branch_draft else {
            return;
        };
        let checkpoint = draft.checkpoint.clone();
        self.invalidate();
        self.archive_cursor = cursor.clone();
        self.checkpoint_archive = None;
        self.start(LabWorkflowRequest::CheckpointArchive { checkpoint, cursor });
    }

    fn select_archive_elite(&mut self, cell_id: u64) {
        if !self.allow_branch_draft_edit() {
            return;
        }
        let seed = self.branch_draft.as_ref().map_or(0, |draft| match draft.treatment {
            LabBranchTreatment::ArchiveElite(selection) => selection.placement_seed,
            _ => 0,
        });
        let selection = self.checkpoint_archive.as_ref().and_then(|page| {
            self.branch_draft.as_ref().filter(|draft| draft.checkpoint == page.checkpoint)?;
            page.select(cell_id, seed)
        });
        let Some(selection) = selection else {
            self.set_notice("Select an available elite from the inspected saved-archive page.");
            return;
        };
        if let Some(draft) = &mut self.branch_draft {
            draft.treatment = LabBranchTreatment::ArchiveElite(selection);
            draft.intervention_delay_ticks = 0;
        }
        self.report_branch_draft_validation();
    }

    fn branch_creation_unconfirmed(&mut self, request: &LabWorkflowRequest, reason: &str) {
        let LabWorkflowRequest::CreateCheckpointBranch {
            request_id,
            session_id,
            draft,
        } = request
        else {
            return;
        };
        if let Some(creation) = &mut self.latest_branch_creation
            && creation.request_id == *request_id
            && creation.session_id == *session_id
            && creation.draft == *draft
            && !matches!(creation.state, LabBranchCreationState::Created { .. })
        {
            creation.state = LabBranchCreationState::Retryable {
                reason: bounded_message(reason),
            };
        }
    }

    fn finish_branch_creation(
        &mut self,
        request: &LabWorkflowRequest,
        result: Result<LabWorkflowResponse, String>,
    ) {
        let LabWorkflowRequest::CreateCheckpointBranch {
            request_id,
            session_id,
            draft,
        } = request
        else {
            return;
        };
        let reason = match result {
            Ok(LabWorkflowResponse::CheckpointBranchCreated { request_id: returned_id, session_id: returned_session, branch })
                if returned_id == *request_id
                    && returned_session == *session_id
                    && self.session == Some(*session_id)
                    && self.panel == LabPanel::Checkpoints
                    && self.checkpoint_view == LabCheckpointView::BranchComposer
                    && self.latest_branch_creation.as_ref().is_some_and(|creation| {
                        creation.request_id == *request_id
                            && creation.session_id == *session_id
                            && creation.draft == *draft
                    })
                    && checkpoint_request_identity_is_valid(request_id)
                    && branch_matches_draft(&branch, draft) => {
                self.set_notice(format!("Saved-source study {} admitted; observed status: {}.", branch.branch_id, branch.status));
                self.latest_branch_creation = Some(LabBranchCreation {
                    request_id: returned_id,
                    session_id: returned_session,
                    draft: draft.clone(),
                    state: LabBranchCreationState::Created { branch_id: branch.branch_id.clone() },
                });
                self.checkpoint_view = LabCheckpointView::BranchDetail;
                self.selected_branch = Some(branch.branch_id.clone());
                self.branch = Some(branch);
                self.branch_report = None;
                self.checkpoint_branches = None;
                self.branch_cursor = None;
                self.last_refresh = Some(Instant::now());
                return;
            }
            Ok(_) => "Study admission receipt did not match the frozen source, horizon, treatment or application session.".into(),
            Err(error) => bounded_message(&error),
        };
        self.branch_creation_unconfirmed(request, &reason);
        self.set_notice(format!("Study admission is unconfirmed: {reason}. Retry preserves the exact identity and choices."));
    }

    fn note_prior_checkpoint_save(&mut self) {
        if let Some(save) = &self.latest_checkpoint_save
            && self.session != Some(save.session_id)
            && !matches!(save.state, LabCheckpointSaveState::Saved(_))
        {
            self.notice = Some(format!(
                "Previous source save {} is unconfirmed. After its worker drains, a save of this source receives a fresh identity.",
                save.request_id,
            ));
        }
    }

    fn replay_context_is_current(&self) -> bool {
        self.viewing_replay
            && !self.viewing_artifacts
            && self.panel == LabPanel::Checkpoints
            && self.checkpoint_view == LabCheckpointView::SavedCuts
            && self.replay_checkpoint.as_ref().is_some_and(|checkpoint| {
                checkpoint_receipt_is_bounded(checkpoint)
                    && self.selected_checkpoint_metadata() == Some(checkpoint)
            })
    }

    /// Parse the editable target without floating-point conversion, trimming or clamping.
    #[must_use]
    pub fn parsed_replay_tick(&self) -> Option<u64> {
        let text = &self.replay_tick_text;
        (!text.is_empty() && text.len() <= 20 && text.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| text.parse::<u64>().ok())
            .flatten()
    }

    /// Exact saved source and integer target shown by the replay control.
    ///
    /// A busy worker does not remove this action; frontends retain the same
    /// disabled button while dispatch separately enforces the occupied slot.
    #[must_use]
    pub fn replay_seek_action(&self) -> Option<LabAction> {
        if !self.replay_context_is_current() || self.submit.is_none() {
            return None;
        }
        let session_id = self.session?;
        let checkpoint = self.replay_checkpoint.as_ref()?;
        let capabilities = self.replay_capabilities.as_ref()?;
        let target_tick = self.parsed_replay_tick()?;
        if capabilities.session_id != session_id
            || capabilities.max_verification_ticks == 0
            || target_tick < checkpoint.tick
            || (target_tick != checkpoint.tick
                && (target_tick > capabilities.observed_tick
                    || capabilities
                        .observed_tick
                        .checked_sub(checkpoint.tick)
                        .is_none_or(|span| span > capabilities.max_verification_ticks)))
        {
            return None;
        }
        Some(LabAction::SeekReplay {
            session_id,
            checkpoint: checkpoint.clone(),
            target_tick,
        })
    }

    /// Whether the requested historical read can acquire the sole Lab worker.
    #[must_use]
    pub fn can_seek_replay(&self) -> bool {
        !self.is_busy() && self.replay_seek_action().is_some()
    }

    /// Take one accepted reconstruction without attaching it to another viewing context.
    pub const fn take_replay_review(&mut self) -> Option<LabReplayReview> {
        self.replay_review.take()
    }

    fn clear_replay_state(&mut self) {
        self.viewing_replay = false;
        self.replay_checkpoint = None;
        self.replay_tick_text.clear();
        self.replay_capabilities = None;
        self.replay_summary = None;
        self.replay_review = None;
        self.replay_capabilities_requested = false;
    }

    fn open_replay(&mut self) {
        if self.panel != LabPanel::Checkpoints
            || self.checkpoint_view != LabCheckpointView::SavedCuts
            || self.viewing_artifacts
            || self.session.is_none()
        {
            self.set_notice("Select a saved checkpoint in this source's Checkpoints panel before opening replay.");
            return;
        }
        let Some(checkpoint) = self
            .selected_checkpoint_metadata()
            .filter(|checkpoint| checkpoint_receipt_is_bounded(checkpoint))
            .cloned()
        else {
            self.set_notice("Replay requires complete verified saved metadata, including its scientific digest.");
            return;
        };
        let same_source = self.replay_checkpoint.as_ref() == Some(&checkpoint);
        self.invalidate();
        self.viewing_replay = true;
        if !same_source {
            self.replay_tick_text = checkpoint.tick.to_string();
            self.replay_summary = None;
        }
        self.replay_checkpoint = Some(checkpoint);
        self.replay_capabilities = None;
        self.replay_capabilities_requested = false;
        if self.is_busy() {
            self.set_notice("Replay source selected. Waiting for the occupied Lab worker before reading current replay limits.");
        } else {
            self.start(LabWorkflowRequest::ReplayCapabilities);
        }
    }

    fn back_from_replay(&mut self) {
        self.invalidate();
        self.viewing_replay = false;
        self.replay_capabilities = None;
        self.replay_capabilities_requested = false;
        self.set_notice("Returned to saved checkpoints. A pending replay read keeps its worker until completion; its discarded frame cannot replace the presentation.");
    }

    // A current limits read describes the source, not the editable target.
    // Preserve only that read across draft edits. The pre-invalidation identity
    // checks prevent a later edit from reviving a cancelled or stale request.
    fn invalidate_replay_target(&mut self) {
        let current_capability_read = self.job.as_ref().is_some_and(|job| {
            matches!(&job.request, LabWorkflowRequest::ReplayCapabilities)
                && job.context == self.context
                && job.generation == self.generation
                && self.session == Some(job.session)
        });
        self.invalidate();
        if current_capability_read
            && self.context < u64::MAX
            && let Some(job) = &mut self.job
        {
            job.context = self.context;
        }
    }

    fn edit_replay_tick(&mut self, text: &str) {
        if !self.replay_context_is_current() {
            self.set_notice(
                "Open replay for the same selected checkpoint before editing its target.",
            );
            return;
        }
        self.invalidate_replay_target();
        // Retain one character beyond the valid decimal width. Truncating an
        // oversized edit to twenty digits could silently authorize another tick.
        self.replay_tick_text = text.chars().take(21).collect();
        self.note_replay_target();
    }

    fn step_replay_tick(&mut self, delta: i64) {
        if !self.replay_context_is_current() {
            self.set_notice(
                "Open replay for the same selected checkpoint before changing its target.",
            );
            return;
        }
        self.invalidate_replay_target();
        let Some(tick) = self.parsed_replay_tick() else {
            self.note_replay_target();
            return;
        };
        let Some(next) = tick.checked_add_signed(delta) else {
            self.set_notice("The requested tick step exceeds the exact unsigned 64-bit range; the target is unchanged.");
            return;
        };
        if self
            .replay_checkpoint
            .as_ref()
            .is_some_and(|checkpoint| next < checkpoint.tick)
        {
            self.set_notice("The requested tick step precedes the selected saved source; the target is unchanged.");
            return;
        }
        self.replay_tick_text = next.to_string();
        self.note_replay_target();
    }

    fn note_replay_target(&mut self) {
        let Some(target) = self.parsed_replay_tick() else {
            self.set_notice("Enter one to twenty ASCII decimal digits representing an exact unsigned 64-bit tick. Invalid input cannot start replay.");
            return;
        };
        let (Some(checkpoint), Some(capabilities)) =
            (&self.replay_checkpoint, &self.replay_capabilities)
        else {
            self.set_notice(
                "Refresh the current replay limits before submitting the exact target.",
            );
            return;
        };
        let notice = if target < checkpoint.tick {
            format!(
                "Tick {target} precedes the selected saved cut at {}.",
                checkpoint.tick
            )
        } else if self.session != Some(capabilities.session_id)
            || capabilities.max_verification_ticks == 0
        {
            "Refresh replay limits for the current application source.".to_owned()
        } else if target == checkpoint.tick {
            format!(
                "Ready to review the verified saved cut at tick {target}; no interval replay is required."
            )
        } else if target > capabilities.observed_tick {
            format!(
                "Tick {target} is after the observed current tick {}. Refresh before seeking a newer boundary.",
                capabilities.observed_tick
            )
        } else if capabilities
            .observed_tick
            .checked_sub(checkpoint.tick)
            .is_none_or(|span| span > capabilities.max_verification_ticks)
        {
            format!(
                "The complete interval from saved tick {} to observed tick {} exceeds the {}-tick verification limit. Choose a newer saved source or review this cut itself.",
                checkpoint.tick, capabilities.observed_tick, capabilities.max_verification_ticks
            )
        } else {
            format!(
                "Ready to reconstruct tick {target} from saved tick {}. The application will verify through its captured current endpoint before returning a frame.",
                checkpoint.tick
            )
        };
        self.set_notice(notice);
    }

    fn seek_replay(&mut self, action: LabAction) {
        if !self.can_seek_replay() || self.replay_seek_action().as_ref() != Some(&action) {
            self.set_notice("Replay requires the same selected saved metadata, application source and exact target, current limits, and a free worker slot.");
            return;
        }
        let LabAction::SeekReplay {
            session_id,
            checkpoint,
            target_tick,
        } = action
        else {
            return;
        };
        self.invalidate();
        self.start(LabWorkflowRequest::ReviewReplay {
            session_id,
            checkpoint,
            target_tick,
        });
    }

    fn accept_replay_review(
        &mut self,
        request: &LabWorkflowRequest,
        review: LabReplayReview,
    ) -> bool {
        let LabWorkflowRequest::ReviewReplay {
            session_id,
            checkpoint,
            target_tick,
        } = request
        else {
            return false;
        };
        let expected = LabAction::SeekReplay {
            session_id: *session_id,
            checkpoint: checkpoint.clone(),
            target_tick: *target_tick,
        };
        let Some(capabilities) = &self.replay_capabilities else {
            return false;
        };
        if self.replay_seek_action().as_ref() != Some(&expected)
            || review.summary.session_id != *session_id
            || review.summary.checkpoint != *checkpoint
            || review.summary.target_tick != *target_tick
            || review.snapshot.session_id != *session_id
            || review.snapshot.world.tick != *target_tick
        {
            return false;
        }
        let verified = match &review.summary.verification {
            LabReplayVerification::SavedCut => {
                *target_tick == checkpoint.tick
                    && review.snapshot.world.agents.len() == checkpoint.agent_count
            }
            LabReplayVerification::CapturedInterval {
                verified_through_tick,
                captured_current_digest,
            } => {
                *target_tick > checkpoint.tick
                    && *target_tick <= *verified_through_tick
                    && verified_through_tick
                        .checked_sub(checkpoint.tick)
                        .is_some_and(|span| span <= capabilities.max_verification_ticks)
                    && lowercase_hex_is_valid(
                        captured_current_digest,
                        std::mem::size_of::<u64>() * 2,
                    )
            }
        };
        if !verified {
            return false;
        }
        self.replay_summary = Some(review.summary.clone());
        self.replay_review = Some(review);
        true
    }

    /// Metadata selected from the current validated application artifact page.
    #[must_use]
    pub fn selected_artifact_metadata(&self) -> Option<&LabArtifact> {
        let selected = self.selected_artifact.as_deref()?;
        self.artifacts
            .as_ref()?
            .items
            .iter()
            .find(|artifact| artifact.artifact_id == selected)
    }

    /// Exact source and destination shown by the export button.
    ///
    /// The action stays available while busy so frontends can keep a disabled
    /// button stable. Dispatch separately requires the sole worker to be free.
    #[must_use]
    pub fn export_artifact_action(&self) -> Option<LabAction> {
        if !self.viewing_artifacts
            || !matches!(self.panel, LabPanel::Experiments | LabPanel::Checkpoints)
            || self.submit.is_none()
        {
            return None;
        }
        let session_id = self.session?;
        let page = self.artifacts.as_ref()?;
        let artifact = self.selected_artifact_metadata()?;
        if artifact.validate().is_err()
            || artifact.byte_size > LAB_MAX_ARTIFACT_BYTES as u64
            || !artifact_directory_is_valid(&page.export_directory)
        {
            return None;
        }
        Some(LabAction::ExportArtifact {
            session_id,
            artifact: artifact.clone(),
            export_directory: page.export_directory.clone(),
        })
    }

    /// Whether one explicit file export may acquire the shared worker slot.
    #[must_use]
    pub fn can_export_artifact(&self) -> bool {
        !self.is_busy() && self.export_artifact_action().is_some()
    }

    fn artifacts_page(&mut self, cursor: Option<String>) {
        if !matches!(self.panel, LabPanel::Experiments | LabPanel::Checkpoints)
            || artifact_cursor_offset(cursor.as_deref()).is_none()
        {
            self.set_notice("Open Experiments or Checkpoints and use a canonical artifact page.");
            return;
        }
        self.invalidate();
        self.clear_replay_state();
        self.viewing_artifacts = true;
        self.artifact_cursor = cursor;
        self.artifacts = None;
        self.selected_artifact = None;
        if !self.is_busy() {
            self.start(LabWorkflowRequest::ListArtifacts {
                cursor: self.artifact_cursor.clone(),
            });
        }
    }

    fn back_from_artifacts(&mut self) {
        self.invalidate();
        self.viewing_artifacts = false;
        self.set_notice("Returned from artifacts. An active file export may still complete; its observed outcome is retained.");
    }

    fn select_artifact(&mut self, id: String) {
        if self.viewing_artifacts
            && matches!(self.panel, LabPanel::Experiments | LabPanel::Checkpoints)
            && self
                .artifacts
                .as_ref()
                .is_some_and(|page| page.items.iter().any(|artifact| artifact.artifact_id == id))
        {
            self.invalidate();
            self.selected_artifact = Some(id);
        } else {
            self.set_notice("Select a retained artifact from the current application catalog.");
        }
    }

    fn export_artifact(&mut self, action: LabAction) {
        if !self.can_export_artifact() || self.export_artifact_action().as_ref() != Some(&action) {
            self.set_notice("Artifact export requires the same observed file, source and destination, a supported byte size, and a free worker slot. Refresh before submitting a changed selection.");
            return;
        }
        let LabAction::ExportArtifact {
            session_id,
            artifact,
            export_directory,
        } = action
        else {
            return;
        };
        let Some(request_id) = next_checkpoint_request(session_id) else {
            self.set_notice("Artifact export request identities are exhausted.");
            return;
        };
        let request = LabWorkflowRequest::ExportArtifact {
            request_id: request_id.clone(),
            session_id,
            artifact: artifact.clone(),
            export_directory: export_directory.clone(),
        };
        self.latest_artifact_export = Some(LabArtifactExport {
            request_id,
            session_id,
            artifact,
            export_directory,
            state: LabArtifactExportState::Pending,
        });
        self.start(request);
        if self.is_busy() {
            self.set_notice("Exporting the selected artifact to a new exclusive capsule. The application is verifying the copied bytes and manifest.");
        } else {
            let reason = self
                .notice
                .clone()
                .unwrap_or_else(|| "Export worker did not start.".into());
            if let Some(export) = &mut self.latest_artifact_export {
                export.state = LabArtifactExportState::Failed {
                    reason: bounded_message(&reason),
                };
            }
        }
    }

    fn finish_artifact_export(
        &mut self,
        request: &LabWorkflowRequest,
        result: Result<LabWorkflowResponse, String>,
        disconnected: bool,
    ) {
        let LabWorkflowRequest::ExportArtifact {
            request_id,
            session_id,
            artifact,
            export_directory,
        } = request
        else {
            return;
        };
        let Some(export) = &mut self.latest_artifact_export else {
            return;
        };
        if export.request_id != *request_id
            || export.session_id != *session_id
            || export.artifact != *artifact
            || export.export_directory != *export_directory
        {
            self.set_notice("Artifact export finished without matching its retained request; its file outcome is unconfirmed.");
            return;
        }
        let (state, notice) = match result {
            Ok(LabWorkflowResponse::ArtifactExported(receipt))
                if artifact_export_receipt_matches(&receipt, export) =>
            {
                let notice = format!(
                    "Export verified for source {}: {}. The receipt is retained independently of the current view.",
                    session_id.get(),
                    receipt.output_path,
                );
                (LabArtifactExportState::Exported(Box::new(receipt)), notice)
            }
            Ok(_) => {
                let reason = "Export response did not match the exact request, source, catalog descriptor or destination paths.".to_owned();
                (
                    LabArtifactExportState::Unconfirmed {
                        reason: reason.clone(),
                    },
                    format!(
                        "Artifact export is unconfirmed: {reason} No automatic retry was started."
                    ),
                )
            }
            Err(error) => {
                let reason = bounded_message(&error);
                let state = if disconnected {
                    LabArtifactExportState::Unconfirmed {
                        reason: reason.clone(),
                    }
                } else {
                    LabArtifactExportState::Failed {
                        reason: reason.clone(),
                    }
                };
                (
                    state,
                    format!(
                        "Artifact export did not return a verified receipt: {reason} Partial files may remain; no automatic retry was started."
                    ),
                )
            }
        };
        export.state = state;
        self.set_notice(notice);
    }

    /// Whether the current source can admit one save request.
    ///
    /// The frontend must additionally require its live presentation, because
    /// historical presentation is deliberately not owned by this model.
    #[must_use]
    pub fn can_create_checkpoint(&self) -> bool {
        self.panel == LabPanel::Checkpoints
            && self.session.is_some()
            && self.submit.is_some()
            && !self.is_busy()
    }

    /// Whether the next save would retry an unconfirmed request for this exact
    /// session, rather than capture a newly requested cut.
    #[must_use]
    pub fn will_retry_checkpoint_save(&self) -> bool {
        self.latest_checkpoint_save.as_ref().is_some_and(|save| {
            self.session == Some(save.session_id)
                && !matches!(save.state, LabCheckpointSaveState::Saved(_))
        })
    }

    /// Bind a button to this owner and its save history. Scientific ticks can
    /// advance while the button is visible without invalidating its intent.
    #[must_use]
    pub fn checkpoint_save_action(&self) -> LabAction {
        LabAction::CreateCheckpoint {
            session_id: self.session,
            previous_request_id: self
                .latest_checkpoint_save
                .as_ref()
                .filter(|save| self.session == Some(save.session_id))
                .map(|save| save.request_id.clone()),
            retry: self.will_retry_checkpoint_save(),
        }
    }

    fn create_checkpoint(&mut self, action: &LabAction) {
        if *action != self.checkpoint_save_action() {
            self.set_notice("The world or save changed. Check the current save and try again.");
            return;
        }
        if !self.can_create_checkpoint() {
            self.set_notice("Saving requires the Checkpoints panel, an identified live source, application services and a free worker slot.");
            return;
        }
        let Some(session_id) = self.session else {
            return;
        };
        let request_id = if self.will_retry_checkpoint_save() {
            self.latest_checkpoint_save
                .as_ref()
                .map(|save| save.request_id.clone())
        } else {
            next_checkpoint_request(session_id)
        };
        let Some(request_id) = request_id else {
            self.set_notice("Checkpoint request identities are exhausted.");
            return;
        };
        let request = LabWorkflowRequest::CreateCheckpoint {
            request_id: request_id.clone(),
            session_id,
        };
        self.latest_checkpoint_save = Some(LabCheckpointSave {
            request_id,
            session_id,
            state: LabCheckpointSaveState::Pending,
        });
        self.start(request.clone());
        if self.is_busy() {
            self.set_notice("Saving checkpoint; awaiting the application's verified receipt.");
        } else {
            let reason = self
                .notice
                .clone()
                .unwrap_or_else(|| "Checkpoint worker did not start.".into());
            self.checkpoint_save_unconfirmed(&request, &reason);
        }
    }

    fn checkpoint_save_unconfirmed(&mut self, request: &LabWorkflowRequest, reason: &str) {
        let LabWorkflowRequest::CreateCheckpoint {
            request_id,
            session_id,
        } = request
        else {
            return;
        };
        if let Some(save) = &mut self.latest_checkpoint_save
            && save.request_id == *request_id
            && save.session_id == *session_id
            && !matches!(save.state, LabCheckpointSaveState::Saved(_))
        {
            save.state = LabCheckpointSaveState::Retryable {
                reason: bounded_message(reason),
            };
        }
    }

    fn finish_checkpoint_save(
        &mut self,
        request: &LabWorkflowRequest,
        result: Result<LabWorkflowResponse, String>,
    ) {
        let LabWorkflowRequest::CreateCheckpoint {
            request_id,
            session_id,
        } = request
        else {
            return;
        };
        let reason = match result {
            Ok(LabWorkflowResponse::CheckpointCreated {
                request_id: returned_id,
                session_id: returned_session,
                checkpoint,
            }) if returned_id == *request_id
                && returned_session == *session_id
                && self.session == Some(*session_id)
                && self.latest_checkpoint_save.as_ref().is_some_and(|save| {
                    save.request_id == *request_id && save.session_id == *session_id
                })
                && checkpoint_receipt_is_bounded(&checkpoint) =>
            {
                self.notice = Some(format!(
                    "Saved checkpoint {} at tick {} ({} agents).",
                    checkpoint.checkpoint_id, checkpoint.tick, checkpoint.agent_count,
                ));
                self.selected_checkpoint = Some(checkpoint.checkpoint_id.clone());
                self.latest_checkpoint_save = Some(LabCheckpointSave {
                    request_id: returned_id,
                    session_id: returned_session,
                    state: LabCheckpointSaveState::Saved(checkpoint),
                });
                self.checkpoints = None;
                self.checkpoint_cursor = None;
                self.last_refresh = None;
                return;
            }
            Ok(_) => {
                "Checkpoint receipt did not match the request, source or saved-cut bounds.".into()
            }
            Err(error) => bounded_message(&error),
        };
        self.checkpoint_save_unconfirmed(request, &reason);
        self.set_notice(format!(
            "Checkpoint save is unconfirmed: {reason}. Retry preserves the same request identity."
        ));
    }

    fn start(&mut self, request: LabWorkflowRequest) {
        if self.job.is_some() {
            self.notice =
                Some("A Lab request is still running; its worker slot remains occupied.".into());
            return;
        }
        if matches!(&request, LabWorkflowRequest::ReplayCapabilities) {
            self.replay_capabilities_requested = true;
        }
        let Some(submit) = self.submit.clone() else {
            self.notice =
                Some("Application experiment and checkpoint services are unavailable.".into());
            self.last_refresh = Some(Instant::now());
            return;
        };
        let Some(session) = self.session else { return };
        let Some(generation) = self
            .generation
            .checked_add(1)
            .filter(|_| self.context < u64::MAX)
        else {
            self.notice = Some("Lab request identities are exhausted.".into());
            return;
        };
        let (send, result) = std::sync::mpsc::sync_channel(1);
        let worker_request = request.clone();
        match std::thread::Builder::new()
            .name("scriptbots-native-lab".into())
            .stack_size(LAB_WORKER_STACK_BYTES)
            .spawn(move || {
                let _ = send.send(submit(worker_request));
            }) {
            Ok(_) => {
                self.generation = generation;
                self.job = Some(LabJob {
                    request,
                    generation,
                    context: self.context,
                    session,
                    result,
                });
                self.notice = Some("Loading application evidence…".into());
                self.last_refresh = Some(Instant::now());
            }
            Err(error) => {
                self.notice = Some(format!("Lab worker unavailable: {error}"));
                self.last_refresh = Some(Instant::now());
            }
        }
    }

    /// Explicit retry intent bound to the selected failed status and source.
    ///
    /// A pending request or missing fresh status cannot offer another retry. Both
    /// graphical and terminal frontends use this same eligibility decision.
    #[must_use]
    pub fn failed_experiment_retry_action(&self) -> Option<LabAction> {
        if self.panel != LabPanel::Experiments
            || self.composing_experiment
            || self.submit.is_none()
            || self.is_busy()
        {
            return None;
        }
        let session_id = self.session?;
        let batch = self.batch.as_ref()?;
        if self.selected_experiment.as_ref() != Some(&batch.summary.experiment_id)
            || !batch_is_bounded(batch)
            || batch.summary.failed_runs == 0
            || !matches!(
                batch.summary.status.as_str(),
                "failed" | "cancelled" | "stopped"
            )
        {
            return None;
        }
        Some(LabAction::RetryFailedExperiment {
            experiment_id: batch.summary.experiment_id.clone(),
            session_id,
            expected_generation: batch.generation,
        })
    }

    fn clear_failed_retry_observation(&mut self, request: &LabWorkflowRequest) {
        if let LabWorkflowRequest::RetryFailedExperiment {
            experiment_id,
            session_id,
            expected_generation,
        } = request
            && self.session == Some(*session_id)
            && self.batch.as_ref().is_some_and(|batch| {
                batch.summary.experiment_id == *experiment_id
                    && batch.generation == *expected_generation
            })
        {
            // The runner may have admitted this retry before the reply was lost.
            // Only a fresh read can offer another explicit generation-bound attempt.
            self.batch = None;
            self.comparison = None;
            self.comparison_family = None;
            self.comparison_family_offset = 0;
            self.last_refresh = None;
        }
    }

    /// Selected metadata from a verified catalog page or the latest save receipt.
    #[must_use]
    pub fn selected_checkpoint_metadata(&self) -> Option<&LabCheckpoint> {
        let selected = self.selected_checkpoint.as_deref()?;
        self.checkpoints
            .as_ref()
            .and_then(|page| page.items.iter().find(|row| row.checkpoint_id == selected))
            .or_else(|| {
                self.saved_checkpoint_metadata()
                    .filter(|row| row.checkpoint_id == selected)
            })
    }

    /// The current owner's last verified save when the catalog has no button
    /// for it. Keep the shortcut available after selecting an older page row.
    #[must_use]
    pub fn off_page_checkpoint_save(&self) -> Option<&LabCheckpoint> {
        let saved = self.saved_checkpoint_metadata()?;
        if self.checkpoints.as_ref().is_some_and(|page| {
            page.items
                .iter()
                .any(|row| row.checkpoint_id == saved.checkpoint_id)
        }) {
            return None;
        }
        Some(saved)
    }

    /// Freeze the same source the user sees. Recheck this intent on dispatch
    /// so a queued click can never review a replacement selection.
    #[must_use]
    pub fn checkpoint_review_action(&self) -> Option<LabAction> {
        if self.panel != LabPanel::Checkpoints
            || self.checkpoint_view != LabCheckpointView::SavedCuts
            || self.viewing_artifacts
            || self.viewing_replay
            || self.submit.is_none()
        {
            return None;
        }
        let checkpoint = self.selected_checkpoint_metadata()?;
        if !checkpoint_receipt_is_bounded(checkpoint) {
            return None;
        }
        Some(LabAction::ReviewCheckpoint {
            session_id: self.session?,
            checkpoint: checkpoint.clone(),
        })
    }

    fn saved_checkpoint_metadata(&self) -> Option<&LabCheckpoint> {
        let save = self.latest_checkpoint_save.as_ref()?;
        if self.session != Some(save.session_id) {
            return None;
        }
        match &save.state {
            LabCheckpointSaveState::Saved(checkpoint) => Some(checkpoint),
            LabCheckpointSaveState::Pending | LabCheckpointSaveState::Retryable { .. } => None,
        }
    }

    /// Current request for two distinct admitted variants.
    #[must_use]
    pub fn comparison_request(&self) -> Option<LabWorkflowRequest> {
        if self.composing_experiment {
            return None;
        }
        let batch = self.batch.as_ref()?;
        let baseline = self.baseline.as_ref()?;
        let challenger = self.challenger.as_ref()?;
        if baseline == challenger
            || !batch.variants.iter().any(|row| &row.variant_id == baseline)
            || !batch
                .variants
                .iter()
                .any(|row| &row.variant_id == challenger)
        {
            return None;
        }
        Some(LabWorkflowRequest::Compare {
            experiment_id: batch.summary.experiment_id.clone(),
            baseline_variant: baseline.clone(),
            challenger_variant: challenger.clone(),
            metric: self.metric,
        })
    }

    /// Request all other admitted arms with one shared baseline and correction.
    ///
    /// Incomplete arms, unknown selections and over-wide families are refused;
    /// no hidden subset of an admitted experiment is substituted.
    #[must_use]
    pub fn comparison_family_request(&self, all_metrics: bool) -> Option<LabWorkflowRequest> {
        if self.panel != LabPanel::Experiments
            || self.composing_experiment
            || self.viewing_artifacts
            || self.session.is_none()
        {
            return None;
        }
        let batch = self.batch.as_ref()?;
        let baseline = self.baseline.as_ref()?;
        if self.selected_experiment.as_ref() != Some(&batch.summary.experiment_id)
            || !batch_is_bounded(batch)
            || !(2..=LAB_MAX_COMPARISON_CHALLENGERS + 1).contains(&batch.variants.len())
            || !batch.variants.iter().any(|row| &row.variant_id == baseline)
            || batch.variants.iter().any(|row| {
                row.total_runs == 0 || row.completed_runs != row.total_runs
            })
        {
            return None;
        }
        Some(LabWorkflowRequest::CompareFamily {
            experiment_id: batch.summary.experiment_id.clone(),
            baseline_variant: baseline.clone(),
            challenger_variants: batch
                .variants
                .iter()
                .filter(|row| &row.variant_id != baseline)
                .map(|row| row.variant_id.clone())
                .collect(),
            metrics: if all_metrics {
                LabMetric::ALL.to_vec()
            } else {
                vec![self.metric]
            },
        })
    }

    /// Render only the current page while disclosing the full correction scope.
    #[must_use]
    pub fn comparison_family_lines(&self) -> Vec<String> {
        let Some(family) = &self.comparison_family else {
            return Vec::new();
        };
        let total = family.comparisons.len();
        let first = self.comparison_family_offset.min(total.saturating_sub(1));
        let last = first.saturating_add(COMPARISONS_PER_PAGE).min(total);
        let mut lines = vec![
            format!(
                "Complete comparison family: {} challengers × {} endpoints = {total} comparisons.",
                family.challenger_variants.len(), family.metrics.len(),
            ),
            format!(
                "Experiment {} · baseline {} · endpoint tick {}.",
                family.experiment_id, family.baseline_variant, family.endpoint_tick,
            ),
            format!(
                "Challengers: {}. Endpoints: {}.",
                family.challenger_variants.join(", "),
                family.metrics.iter().map(|metric| metric.key()).collect::<Vec<_>>().join(", "),
            ),
            format!(
                "One joint {} correction across all {total} comparisons; alpha {:.6}, alternative {}.",
                family.correction, family.alpha, family.alternative,
            ),
            format!(
                "{} independent seed pairs: {}.",
                family.matched_seeds.len(),
                family.matched_seeds.iter().map(u64::to_string).collect::<Vec<_>>().join(", "),
            ),
            format!(
                "Verified source generation {} · plan {}.",
                family.status_generation, family.plan_digest,
            ),
            format!(
                "Resampling seed {} · bootstrap budget {} · Monte Carlo budget {} · recommended pairs {}.",
                family.resampling_seed, family.bootstrap_iterations,
                family.permutation_iterations, family.recommended_pairs,
            ),
        ];
        if let Some(inference) = &family.inference {
            lines.push(format!(
                "Observed procedures: {} ({} sign assignments per endpoint); 95% CI {}.",
                inference.p_value_procedure, inference.sign_assignments_evaluated,
                inference.confidence_interval_procedure,
            ));
            if family.matched_seeds.len() < family.recommended_pairs {
                lines.push(format!(
                    "Underpowered: {} pairs are fewer than the reported recommendation of {}.",
                    family.matched_seeds.len(), family.recommended_pairs,
                ));
            }
        } else {
            lines.push("Descriptive only: one independent seed pair cannot support inference; p-values, intervals and standardized effects are unavailable.".into());
        }
        lines.push(format!(
            "Showing comparisons {}–{last} of {total}; paging retains the same joint analysis.",
            first.saturating_add(1).min(total),
        ));
        for comparison in family.comparisons.iter().skip(first).take(COMPARISONS_PER_PAGE) {
            lines.extend(comparison_family_row_lines(comparison));
        }
        lines.push("Each value describes a final-state endpoint, not a fitness ranking or winner.".into());
        lines
    }

    /// Consume one worker result without blocking the frontend.
    ///
    /// An accepted, still-selected checkpoint returns a frame. Accepted event and
    /// arbitrary-tick reviews are available through [`Self::take_event_review`] and
    /// [`Self::take_replay_review`]. Frontends must honor any newer live-view intent.
    pub fn poll(&mut self) -> Option<(String, Arc<RenderSnapshot>)> {
        let job = self.job.as_ref()?;
        let (result, disconnected) = match job.result.try_recv() {
            Ok(result) => (result, false),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => (Err("Lab worker disconnected".to_owned()), true),
        };
        let job = self.job.take()?;
        // A file operation outlives a viewing context. Verify its outcome against
        // the frozen request even after cancellation, selection or owner changes;
        // this never selects an artifact or authorizes work on the new source.
        if matches!(&job.request, LabWorkflowRequest::ExportArtifact { .. }) {
            self.finish_artifact_export(&job.request, result, disconnected);
            return None;
        }
        if job.generation != self.generation
            || job.context != self.context
            || self.session != Some(job.session)
        {
            self.clear_failed_retry_observation(&job.request);
            self.experiment_creation_unconfirmed(
                &job.request,
                "Creation finished after its selection or source changed; its receipt was discarded.",
            );
            self.checkpoint_save_unconfirmed(
                &job.request,
                "Save finished after the selection or session changed; its receipt was discarded.",
            );
            self.branch_creation_unconfirmed(
                &job.request,
                "Study admission finished after its selection or application source changed; its receipt was discarded.",
            );
            self.notice = Some(
                "Lab request finished after its selection or session changed; result discarded."
                    .into(),
            );
            return None;
        }
        if matches!(&job.request, LabWorkflowRequest::CreateExperiment { .. }) {
            self.finish_experiment_creation(&job.request, result);
            return None;
        }
        if matches!(&job.request, LabWorkflowRequest::CreateCheckpoint { .. }) {
            self.finish_checkpoint_save(&job.request, result);
            return None;
        }
        if matches!(
            &job.request,
            LabWorkflowRequest::CreateCheckpointBranch { .. }
        ) {
            self.finish_branch_creation(&job.request, result);
            return None;
        }
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                self.request_failed(&job.request, &error);
                return None;
            }
        };
        self.accept_response(&job.request, response)
    }

    fn request_failed(&mut self, request: &LabWorkflowRequest, error: &str) {
        match request {
            LabWorkflowRequest::RetryFailedExperiment { .. } => {
                self.clear_failed_retry_observation(request);
                self.set_notice(format!(
                    "Failed-run retry outcome is unconfirmed: {}. Refresh status before another explicit retry.",
                    bounded_message(error),
                ));
                return;
            }
            LabWorkflowRequest::ExperimentCapabilities => self.experiment_capabilities = None,
            LabWorkflowRequest::BranchCapabilities => self.branch_capabilities = None,
            LabWorkflowRequest::CheckpointArchive { .. } => self.checkpoint_archive = None,
            LabWorkflowRequest::ReplayCapabilities => self.replay_capabilities = None,
            LabWorkflowRequest::ReviewReplay { .. } => self.replay_review = None,
            LabWorkflowRequest::ListArtifacts { .. } => {
                self.artifacts = None;
                self.selected_artifact = None;
            }
            LabWorkflowRequest::GetCheckpointBranch { .. }
            | LabWorkflowRequest::CancelCheckpointBranch { .. }
            | LabWorkflowRequest::GetCheckpointBranchReport { .. } => self.branch_report = None,
            LabWorkflowRequest::GetExperiment { .. }
            | LabWorkflowRequest::CancelExperiment { .. }
            | LabWorkflowRequest::ResumeExperiment { .. }
            | LabWorkflowRequest::Compare { .. }
            | LabWorkflowRequest::CompareFamily { .. } => {
                self.comparison = None;
                self.comparison_family = None;
                self.comparison_family_offset = 0;
            }
            _ => {}
        }
        self.notice = Some(format!("Lab request failed: {}", bounded_message(error)));
    }

    fn accept_response(
        &mut self,
        request: &LabWorkflowRequest,
        response: LabWorkflowResponse,
    ) -> Option<(String, Arc<RenderSnapshot>)> {
        let accepted = match (request, response) {
            (
                LabWorkflowRequest::ExperimentCapabilities,
                LabWorkflowResponse::ExperimentCapabilities(capabilities),
            ) => self.accept_experiment_capabilities(capabilities),
            (
                LabWorkflowRequest::ListExperiments { cursor },
                LabWorkflowResponse::Experiments(page),
            ) => self.accept_experiment_page(cursor.as_deref(), page),
            (
                LabWorkflowRequest::GetExperiment { experiment_id }
                | LabWorkflowRequest::CancelExperiment { experiment_id }
                | LabWorkflowRequest::ResumeExperiment { experiment_id },
                LabWorkflowResponse::Experiment(batch),
            ) if self.selected_experiment.as_ref() == Some(experiment_id)
                && batch.summary.experiment_id == *experiment_id
                && batch_is_bounded(&batch) =>
            {
                self.accept_batch(batch);
                true
            }
            (
                LabWorkflowRequest::RetryFailedExperiment {
                    experiment_id,
                    session_id,
                    expected_generation,
                },
                LabWorkflowResponse::Experiment(batch),
            ) => self.accept_retry_result(*session_id, experiment_id, *expected_generation, batch),
            (
                request @ LabWorkflowRequest::Compare { .. },
                LabWorkflowResponse::Comparison(comparison),
            ) => self.accept_comparison(request, comparison),
            (
                request @ LabWorkflowRequest::CompareFamily { .. },
                LabWorkflowResponse::ComparisonFamily(family),
            ) => self.accept_comparison_family(request, family),
            (
                LabWorkflowRequest::ReplayCapabilities,
                LabWorkflowResponse::ReplayCapabilities(capabilities),
            ) if self.replay_context_is_current()
                && self.session == Some(capabilities.session_id)
                && capabilities.max_verification_ticks > 0 =>
            {
                self.replay_capabilities = Some(capabilities);
                true
            }
            (
                request @ LabWorkflowRequest::ReviewReplay { .. },
                LabWorkflowResponse::ReplayFrame(review),
            ) => self.accept_replay_review(request, review),
            (
                LabWorkflowRequest::ListArtifacts { cursor },
                LabWorkflowResponse::Artifacts(page),
            ) => self.accept_artifact_page(cursor.as_deref(), page),
            (
                LabWorkflowRequest::ListCheckpoints { cursor },
                LabWorkflowResponse::Checkpoints(page),
            ) => self.accept_checkpoint_page(cursor.as_deref(), page),
            (
                LabWorkflowRequest::ReviewCheckpoint {
                    session_id,
                    checkpoint,
                },
                LabWorkflowResponse::CheckpointFrame {
                    checkpoint_id: returned_id,
                    snapshot,
                },
            ) if self.panel == LabPanel::Checkpoints
                && self.session == Some(*session_id)
                && snapshot.session_id == *session_id
                && self.selected_checkpoint_metadata() == Some(checkpoint)
                && checkpoint.checkpoint_id == returned_id
                && checkpoint.tick == snapshot.world.tick
                && checkpoint.agent_count == snapshot.world.agents.len() =>
            {
                self.notice = Some(format!(
                    "Verified checkpoint {returned_id} at tick {}.",
                    snapshot.world.tick
                ));
                return Some((returned_id, snapshot));
            }
            (
                LabWorkflowRequest::ReviewEvent { event },
                LabWorkflowResponse::EventFrame(review),
            ) => {
                if self.accept_event_review(event, review) {
                    return None;
                }
                false
            }
            (
                request @ (LabWorkflowRequest::BranchCapabilities
                | LabWorkflowRequest::CheckpointArchive { .. }
                | LabWorkflowRequest::ListCheckpointBranches { .. }
                | LabWorkflowRequest::GetCheckpointBranch { .. }
                | LabWorkflowRequest::CancelCheckpointBranch { .. }
                | LabWorkflowRequest::GetCheckpointBranchReport { .. }),
                response,
            ) => self.accept_branch_response(request, response),
            _ => false,
        };
        self.finish_response(request, accepted);
        None
    }

    fn accept_retry_result(
        &mut self,
        session_id: HostSessionId,
        experiment_id: &str,
        expected_generation: u64,
        batch: LabExperiment,
    ) -> bool {
        if self.session != Some(session_id)
            || self.selected_experiment.as_deref() != Some(experiment_id)
            || batch.summary.experiment_id != experiment_id
            || batch.generation <= expected_generation
            || !batch_is_bounded(&batch)
            || self.batch.as_ref().is_none_or(|previous| {
                previous.generation != expected_generation
                    || previous.plan_digest != batch.plan_digest
                    || previous.summary.total_runs != batch.summary.total_runs
                    || previous.variants.len() != batch.variants.len()
                    || !previous.variants.iter().all(|before| {
                        batch.variants.iter().any(|after| {
                            before.variant_id == after.variant_id
                                && before.brain_family == after.brain_family
                                && before.total_runs == after.total_runs
                                && before.completed_runs <= after.completed_runs
                        })
                    })
            })
        {
            return false;
        }
        self.accept_batch(batch);
        true
    }

    fn accept_event_review(&mut self, event: &LabEventIdentity, review: LabEventReview) -> bool {
        if self.panel != LabPanel::Narrative
            || self.session != Some(event.session_id)
            || self.selected_event.as_ref().is_none_or(|selected| {
                selected.identity != *event || selected.record != review.record
            })
            || review.event != *event
            || review.record.tick.0 != event.tick
            || review.snapshot.session_id != event.session_id
            || review.snapshot.world.tick != event.tick
            || review.base_tick > event.tick
            || !identity_is_bounded(&review.checkpoint_id)
        {
            return false;
        }
        self.notice = Some(format!(
            "Reconstructed event #{} at tick {} from checkpoint {} at tick {}.",
            event.ordinal, event.tick, review.checkpoint_id, review.base_tick,
        ));
        self.event_review = Some(review);
        true
    }

    fn accept_comparison(
        &mut self,
        request: &LabWorkflowRequest,
        comparison: LabComparison,
    ) -> bool {
        let LabWorkflowRequest::Compare {
            experiment_id,
            baseline_variant,
            challenger_variant,
            metric,
        } = request
        else {
            return false;
        };
        if self.comparison_request().as_ref() != Some(request)
            || comparison.experiment_id != *experiment_id
            || comparison.baseline_variant != *baseline_variant
            || comparison.challenger_variant != *challenger_variant
            || comparison.metric != *metric
            || !self
                .batch
                .as_ref()
                .is_some_and(|batch| comparison_matches_batch(&comparison, batch))
            || !comparison_is_bounded(&comparison)
        {
            return false;
        }
        self.comparison = Some(comparison);
        true
    }

    fn accept_comparison_family(
        &mut self,
        request: &LabWorkflowRequest,
        family: LabComparisonFamily,
    ) -> bool {
        let LabWorkflowRequest::CompareFamily {
            experiment_id, baseline_variant, challenger_variants, metrics,
        } = request else {
            return false;
        };
        let all_metrics = metrics.as_slice() == LabMetric::ALL.as_slice();
        if self.comparison_family_request(all_metrics).as_ref() != Some(request)
            || family.experiment_id != *experiment_id
            || family.baseline_variant != *baseline_variant
            || family.challenger_variants != *challenger_variants
            || family.metrics != *metrics
            || !self.batch.as_ref().is_some_and(|batch| {
                comparison_family_matches_batch(&family, batch)
            })
            || !comparison_family_is_bounded(&family)
        {
            return false;
        }
        self.comparison_family = Some(family);
        self.comparison_family_offset = 0;
        true
    }

    fn accept_branch_response(
        &mut self,
        request: &LabWorkflowRequest,
        response: LabWorkflowResponse,
    ) -> bool {
        match (request, response) {
            (LabWorkflowRequest::BranchCapabilities, LabWorkflowResponse::BranchCapabilities(capabilities))
                if self.panel == LabPanel::Checkpoints
                    && self.checkpoint_view == LabCheckpointView::BranchComposer
                    && capabilities.validate().is_ok() => {
                self.branch_capabilities = Some(capabilities);
                true
            }
            (LabWorkflowRequest::CheckpointArchive { checkpoint, cursor }, LabWorkflowResponse::CheckpointArchive(page))
                if self.panel == LabPanel::Checkpoints
                    && self.checkpoint_view == LabCheckpointView::BranchComposer
                    && self.branch_draft.as_ref().is_some_and(|draft| draft.checkpoint == *checkpoint)
                    && page.checkpoint == *checkpoint
                    && cursor == &self.archive_cursor
                    && archive_cursor_offset(cursor.as_deref()) == Some(page.offset)
                    && self.branch_capabilities.as_ref().is_some_and(|capabilities| page.is_valid(capabilities)) => {
                self.checkpoint_archive = Some(page);
                true
            }
            (LabWorkflowRequest::ListCheckpointBranches { cursor }, LabWorkflowResponse::CheckpointBranches(page)) => {
                self.accept_branch_page(cursor.as_deref(), page)
            }
            (LabWorkflowRequest::GetCheckpointBranch { branch_id } | LabWorkflowRequest::CancelCheckpointBranch { branch_id },
                LabWorkflowResponse::CheckpointBranch(branch))
                if self.panel == LabPanel::Checkpoints
                    && self.checkpoint_view == LabCheckpointView::BranchDetail
                    && self.selected_branch.as_ref() == Some(branch_id)
                    && branch.branch_id == *branch_id
                    && branch_is_bounded(&branch)
                    && self.branch.as_ref().is_none_or(|previous| branch_transition_is_valid(previous, &branch)) => {
                if self.branch_report.as_ref().is_some_and(|report| !branch_report_matches_receipt(report, &branch)) {
                    self.branch_report = None;
                }
                self.branch = Some(branch);
                true
            }
            (LabWorkflowRequest::GetCheckpointBranchReport { branch_id }, LabWorkflowResponse::CheckpointBranchReport(report))
                if self.panel == LabPanel::Checkpoints
                    && self.checkpoint_view == LabCheckpointView::BranchDetail
                    && self.selected_branch.as_ref() == Some(branch_id)
                    && report.branch_id == *branch_id
                    && self.branch.as_ref().is_some_and(|branch| branch_report_matches_receipt(&report, branch))
                    && self.latest_branch_creation.as_ref()
                        .filter(|creation| matches!(&creation.state, LabBranchCreationState::Created { branch_id: id } if id == branch_id))
                        .is_none_or(|creation| {
                            report.treatment.is_some() == (creation.draft.treatment != LabBranchTreatment::Unchanged)
                                && report.source_byte_size == creation.draft.checkpoint.byte_size
                                && report.control.baseline_population == creation.draft.checkpoint.agent_count
                        }) => {
                self.branch_report = Some(*report);
                true
            }
            _ => false,
        }
    }

    fn finish_response(&mut self, request: &LabWorkflowRequest, accepted: bool) {
        if !accepted {
            self.clear_failed_retry_observation(request);
        }
        if !accepted && matches!(request, LabWorkflowRequest::ExperimentCapabilities) {
            self.experiment_capabilities = None;
        }
        if !accepted && matches!(request, LabWorkflowRequest::BranchCapabilities) {
            self.branch_capabilities = None;
        }
        if !accepted && matches!(request, LabWorkflowRequest::CheckpointArchive { .. }) {
            self.checkpoint_archive = None;
        }
        if !accepted && matches!(request, LabWorkflowRequest::ReplayCapabilities) {
            self.replay_capabilities = None;
        }
        if !accepted && matches!(request, LabWorkflowRequest::ReviewReplay { .. }) {
            self.replay_review = None;
        }
        if !accepted && matches!(request, LabWorkflowRequest::ListArtifacts { .. }) {
            self.artifacts = None;
            self.selected_artifact = None;
        }
        if !accepted
            && matches!(
                request,
                LabWorkflowRequest::GetCheckpointBranch { .. }
                    | LabWorkflowRequest::CancelCheckpointBranch { .. }
                    | LabWorkflowRequest::GetCheckpointBranchReport { .. }
            )
        {
            self.branch_report = None;
        }
        if !accepted
            && matches!(
                request,
                LabWorkflowRequest::GetExperiment { .. }
                    | LabWorkflowRequest::CancelExperiment { .. }
                    | LabWorkflowRequest::ResumeExperiment { .. }
                    | LabWorkflowRequest::Compare { .. }
                    | LabWorkflowRequest::CompareFamily { .. }
            )
        {
            self.comparison = None;
            self.comparison_family = None;
            self.comparison_family_offset = 0;
        }
        self.notice = Some(if accepted {
            "Application evidence refreshed.".into()
        } else {
            "Lab response changed, exceeded its bounds, or did not match the request; refresh before retrying.".into()
        });
        if accepted && matches!(request, LabWorkflowRequest::ExperimentCapabilities) {
            self.note_prior_experiment_creation();
        }
        if accepted && matches!(request, LabWorkflowRequest::BranchCapabilities) {
            self.note_prior_branch_creation();
        }
        if accepted && matches!(request, LabWorkflowRequest::ReplayCapabilities) {
            self.note_replay_target();
        }
        if accepted
            && matches!(request, LabWorkflowRequest::ReviewReplay { .. })
            && let Some(summary) = &self.replay_summary
        {
            self.notice = Some(format!(
                "Reconstructed tick {} from saved checkpoint {} at tick {}. Review changes presentation only.",
                summary.target_tick, summary.checkpoint.checkpoint_id, summary.checkpoint.tick,
            ));
        }
    }

    fn accept_experiment_page(&mut self, cursor: Option<&str>, page: LabExperimentPage) -> bool {
        if cursor != self.experiment_cursor.as_deref()
            || page.offset != cursor.and_then(|value| value.parse().ok()).unwrap_or(0)
            || !page_is_bounded(
                &page.items,
                page.offset,
                page.total,
                page.next_cursor.as_deref(),
            )
            || !page.items.iter().all(summary_is_bounded)
        {
            return false;
        }
        self.experiments = Some(page);
        true
    }

    fn accept_artifact_page(&mut self, cursor: Option<&str>, page: LabArtifactPage) -> bool {
        if !self.viewing_artifacts
            || !matches!(self.panel, LabPanel::Experiments | LabPanel::Checkpoints)
            || cursor != self.artifact_cursor.as_deref()
            || artifact_cursor_offset(cursor) != Some(page.offset)
            || !page_is_bounded(
                &page.items,
                page.offset,
                page.total,
                page.next_cursor.as_deref(),
            )
            || page.items.len() != LAB_PAGE_SIZE.min(page.total.saturating_sub(page.offset))
            || page.next_cursor.as_ref().is_some_and(|next| {
                artifact_cursor_offset(Some(next)) != page.offset.checked_add(page.items.len())
            })
            || !artifact_directory_is_valid(&page.export_directory)
            || page
                .items
                .iter()
                .any(|artifact| artifact.validate().is_err())
            || page.items.iter().enumerate().any(|(index, artifact)| {
                page.items[..index]
                    .iter()
                    .any(|previous| previous.artifact_id == artifact.artifact_id)
            })
        {
            return false;
        }
        if self.selected_artifact.as_ref().is_some_and(|id| {
            !page
                .items
                .iter()
                .any(|artifact| &artifact.artifact_id == id)
        }) {
            self.selected_artifact = None;
        }
        self.artifacts = Some(page);
        true
    }

    fn accept_checkpoint_page(&mut self, cursor: Option<&str>, page: LabCheckpointPage) -> bool {
        if cursor != self.checkpoint_cursor.as_deref()
            || page.offset != cursor.and_then(|value| value.parse().ok()).unwrap_or(0)
            || !page_is_bounded(
                &page.items,
                page.offset,
                page.total,
                page.next_cursor.as_deref(),
            )
            || !page
                .items
                .iter()
                .all(|row| identity_is_bounded(&row.checkpoint_id) && row.world_digest.len() <= 128)
        {
            return false;
        }
        if self.selected_checkpoint.as_ref().is_some_and(|id| {
            !page.items.iter().any(|row| &row.checkpoint_id == id)
                && self
                    .saved_checkpoint_metadata()
                    .is_none_or(|row| &row.checkpoint_id != id)
        }) {
            self.selected_checkpoint = None;
        }
        self.checkpoints = Some(page);
        true
    }

    fn accept_branch_page(&mut self, cursor: Option<&str>, page: LabCheckpointBranchPage) -> bool {
        if self.panel != LabPanel::Checkpoints
            || self.checkpoint_view != LabCheckpointView::BranchCatalog
            || cursor != self.branch_cursor.as_deref()
            || page.offset != cursor.and_then(|value| value.parse().ok()).unwrap_or(0)
            || !page_is_bounded(
                &page.items,
                page.offset,
                page.total,
                page.next_cursor.as_deref(),
            )
            || !page.items.iter().all(branch_is_bounded)
            || page.items.iter().enumerate().any(|(index, item)| {
                page.items[..index]
                    .iter()
                    .any(|previous| previous.branch_id == item.branch_id)
            })
        {
            return false;
        }
        self.checkpoint_branches = Some(page);
        true
    }

    fn branch_refresh_request(&self) -> Option<LabWorkflowRequest> {
        match self.checkpoint_view {
            LabCheckpointView::SavedCuts => Some(LabWorkflowRequest::ListCheckpoints {
                cursor: self.checkpoint_cursor.clone(),
            }),
            LabCheckpointView::BranchComposer => Some(LabWorkflowRequest::BranchCapabilities),
            LabCheckpointView::BranchCatalog => Some(LabWorkflowRequest::ListCheckpointBranches {
                cursor: self.branch_cursor.clone(),
            }),
            LabCheckpointView::BranchDetail => {
                self.selected_branch
                    .as_ref()
                    .map(|id| LabWorkflowRequest::GetCheckpointBranch {
                        branch_id: id.clone(),
                    })
            }
        }
    }

    fn refresh_request(&self) -> Option<LabWorkflowRequest> {
        if self.viewing_replay {
            return self
                .replay_context_is_current()
                .then_some(LabWorkflowRequest::ReplayCapabilities);
        }
        if self.viewing_artifacts
            && matches!(self.panel, LabPanel::Experiments | LabPanel::Checkpoints)
        {
            return Some(LabWorkflowRequest::ListArtifacts {
                cursor: self.artifact_cursor.clone(),
            });
        }
        match self.panel {
            LabPanel::Inactive | LabPanel::Narrative => None,
            LabPanel::Experiments if self.composing_experiment => {
                Some(LabWorkflowRequest::ExperimentCapabilities)
            }
            LabPanel::Experiments => Some(self.selected_experiment.as_ref().map_or_else(
                || LabWorkflowRequest::ListExperiments {
                    cursor: self.experiment_cursor.clone(),
                },
                |id| LabWorkflowRequest::GetExperiment {
                    experiment_id: id.clone(),
                },
            )),
            LabPanel::Checkpoints => self.branch_refresh_request(),
        }
    }

    /// Refresh visible changing evidence at most once every two seconds.
    pub fn maybe_refresh(&mut self) {
        if self.job.is_some()
            || self.submit.is_none()
            || self
                .last_refresh
                .is_some_and(|last| last.elapsed() < REFRESH_INTERVAL)
        {
            return;
        }
        let needs_refresh = match self.panel {
            LabPanel::Checkpoints if self.viewing_replay => {
                self.replay_context_is_current() && !self.replay_capabilities_requested
            }
            LabPanel::Experiments | LabPanel::Checkpoints if self.viewing_artifacts => {
                self.artifacts.is_none()
            }
            LabPanel::Inactive | LabPanel::Narrative => false,
            LabPanel::Checkpoints => match self.checkpoint_view {
                LabCheckpointView::SavedCuts => self.checkpoints.is_none(),
                LabCheckpointView::BranchComposer => self.branch_capabilities.is_none(),
                LabCheckpointView::BranchCatalog => true,
                LabCheckpointView::BranchDetail => self.branch.as_ref().is_none_or(|branch| {
                    matches!(branch.status.as_str(), "running" | "cancelling")
                }),
            },
            LabPanel::Experiments if self.composing_experiment => {
                self.experiment_capabilities.is_none()
            }
            LabPanel::Experiments => {
                self.selected_experiment.is_none()
                    || self.batch.as_ref().is_none_or(|batch| {
                        matches!(
                            batch.summary.status.as_str(),
                            "running" | "pending" | "cancelling"
                        )
                    })
            }
        };
        if needs_refresh && let Some(request) = self.refresh_request() {
            self.start(request);
        }
    }

    fn accept_batch(&mut self, mut batch: LabExperiment) {
        batch.error_reason = batch.error_reason.as_deref().map(bounded_message);
        if self.comparison_family.as_ref().is_some_and(|family| {
            !comparison_family_matches_batch(family, &batch)
        }) {
            self.comparison_family = None;
            self.comparison_family_offset = 0;
        }
        if self
            .comparison
            .as_ref()
            .is_some_and(|comparison| !comparison_matches_batch(comparison, &batch))
        {
            self.comparison = None;
        }
        if self
            .baseline
            .as_ref()
            .is_none_or(|id| !batch.variants.iter().any(|row| &row.variant_id == id))
        {
            self.baseline = batch.variants.first().map(|row| row.variant_id.clone());
        }
        if self
            .challenger
            .as_ref()
            .is_none_or(|id| !batch.variants.iter().any(|row| &row.variant_id == id))
        {
            self.challenger = batch
                .variants
                .iter()
                .find(|row| Some(&row.variant_id) != self.baseline.as_ref())
                .map(|row| row.variant_id.clone());
        }
        self.variant_offset = self
            .variant_offset
            .min(batch.variants.len().saturating_sub(1) / VARIANTS_PER_PAGE * VARIANTS_PER_PAGE);
        self.batch = Some(batch);
    }
    /// Whether the sole worker slot is occupied, including cancelled work.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.job.is_some()
    }

    /// Set a bounded notice after a frontend applies a returned frame.
    pub fn set_notice(&mut self, message: impl AsRef<str>) {
        self.notice = Some(bounded_message(message.as_ref()));
    }

    /// Clear presentation observations, preserving the occupied worker slot,
    /// application adapter, actual session and any unconfirmed save identity.
    pub fn reset_observations(&mut self) {
        self.invalidate();
        self.composing_experiment = false;
        self.experiment_capabilities = None;
        self.experiment_draft = self
            .latest_experiment_creation
            .as_ref()
            .filter(|_| self.has_unconfirmed_experiment_creation())
            .map_or_else(LabExperimentDraft::default, |creation| {
                creation.draft.clone()
            });
        self.experiments = None;
        self.experiment_cursor = None;
        self.selected_experiment = None;
        self.batch = None;
        self.baseline = None;
        self.challenger = None;
        self.comparison = None;
        self.viewing_artifacts = false;
        self.artifacts = None;
        self.artifact_cursor = None;
        self.selected_artifact = None;
        self.clear_replay_state();
        self.checkpoints = None;
        self.checkpoint_cursor = None;
        self.selected_checkpoint = None;
        self.checkpoint_view = LabCheckpointView::SavedCuts;
        self.branch_capabilities = None;
        self.checkpoint_archive = None;
        self.archive_cursor = None;
        self.branch_draft = self
            .latest_branch_creation
            .as_ref()
            .filter(|_| self.has_unconfirmed_branch_creation())
            .map(|creation| creation.draft.clone());
        self.checkpoint_branches = None;
        self.branch_cursor = None;
        self.selected_branch = None;
        self.branch = None;
        self.branch_report = None;
        self.selected_event = None;
        self.notice = None;
        self.variant_offset = 0;
    }

    fn allow_draft_edit(&mut self) -> bool {
        if self.can_edit_experiment_draft() {
            true
        } else {
            self.set_notice("Draft inputs are locked while work is pending or a creation is unconfirmed. Retry its exact inputs, or explicitly abandon it after the worker finishes.");
            false
        }
    }

    fn report_draft_validation(&mut self) {
        let message = self.experiment_capabilities.as_ref().map_or_else(
            || "Load current experiment capabilities before submitting.".to_owned(),
            |capabilities| {
                self.experiment_draft.validate(capabilities).map_or_else(
                    |reason| format!("Draft cannot be submitted: {reason}"),
                    |()| "Draft ready. Creation starts only when requested explicitly.".into(),
                )
            },
        );
        self.set_notice(message);
    }

    fn set_experiment_design(&mut self, design: LabExperimentDesign) {
        if !self.allow_draft_edit() || self.experiment_draft.design() == design {
            return;
        }
        let Some(capabilities) = &self.experiment_capabilities else {
            return;
        };
        if !capabilities
            .families
            .contains(&self.experiment_draft.baseline_family)
        {
            self.set_notice(
                "Choose an offered baseline family before changing the experimental design.",
            );
            return;
        }
        match design {
            LabExperimentDesign::BrainFamilies => {
                let Some(challenger) = capabilities
                    .families
                    .iter()
                    .find(|family| *family != &self.experiment_draft.baseline_family)
                    .cloned()
                else {
                    self.set_notice(
                        "The current runner does not offer two distinct executable families.",
                    );
                    return;
                };
                self.experiment_draft.treatment = None;
                self.experiment_draft.challenger_family = challenger;
            }
            LabExperimentDesign::EcologicalTreatment => {
                let Some(offered) = capabilities.treatment_parameters.first().copied() else {
                    self.set_notice("The current runner does not offer ecological treatments.");
                    return;
                };
                self.experiment_draft.treatment = Some(LabExperimentTreatment {
                    parameter: offered.parameter,
                    baseline_value: offered.baseline_value,
                    scale_percent: 0,
                    at_tick: 0,
                });
                self.experiment_draft.challenger_family =
                    self.experiment_draft.baseline_family.clone();
            }
        }
        self.report_draft_validation();
    }

    fn set_treatment_parameter(&mut self, parameter: LabExperimentParameter) {
        if !self.allow_draft_edit() {
            return;
        }
        let Some(offered) = self
            .experiment_capabilities
            .as_ref()
            .and_then(|capabilities| {
                capabilities
                    .treatment_parameters
                    .iter()
                    .find(|offered| offered.parameter == parameter)
            })
            .copied()
        else {
            self.set_notice("This ecological coefficient was not offered by the current runner.");
            return;
        };
        let Some(treatment) = &mut self.experiment_draft.treatment else {
            self.set_notice(
                "Choose the ecological treatment design before editing its coefficient.",
            );
            return;
        };
        treatment.parameter = parameter;
        treatment.baseline_value = offered.baseline_value;
        self.report_draft_validation();
    }

    fn allow_branch_draft_edit(&mut self) -> bool {
        if self.can_edit_branch_draft() {
            true
        } else {
            self.set_notice("Saved-study choices are frozen while work is pending or admission is unconfirmed. Retry exactly, or explicitly abandon the local request after its worker finishes.");
            false
        }
    }

    fn report_branch_draft_validation(&mut self) {
        let message = match (&self.branch_draft, &self.branch_capabilities) {
            (Some(draft), Some(capabilities)) => draft.validate(capabilities).map_or_else(
                |reason| format!("Study cannot be submitted: {reason}"),
                |()| {
                    "Saved-source study ready; execution starts only after explicit submission."
                        .into()
                },
            ),
            _ => "Select a saved source and load current study limits before submission.".into(),
        };
        self.set_notice(message);
    }

    fn back_to_checkpoints(&mut self) {
        self.invalidate();
        self.clear_replay_state();
        self.checkpoint_view = LabCheckpointView::SavedCuts;
        self.selected_branch = None;
        self.branch = None;
        self.branch_report = None;
        self.set_notice("Returned to saved checkpoints. Admitted studies continue independently; an unconfirmed request keeps its exact retry identity.");
    }

    fn checkpoint_branches_page(&mut self, cursor: Option<String>) {
        if self.panel != LabPanel::Checkpoints
            || cursor
                .as_ref()
                .is_some_and(|value| value.parse::<usize>().is_err())
        {
            self.set_notice("Open Checkpoints and use an observed study page cursor.");
            return;
        }
        self.invalidate();
        self.checkpoint_view = LabCheckpointView::BranchCatalog;
        self.branch_cursor = cursor;
        self.checkpoint_branches = None;
        self.selected_branch = None;
        self.branch = None;
        self.branch_report = None;
        if !self.is_busy() {
            self.start(LabWorkflowRequest::ListCheckpointBranches {
                cursor: self.branch_cursor.clone(),
            });
        }
    }

    fn abandon_checkpoint_branch_request(&mut self) {
        if !self.can_abandon_branch_request() {
            self.set_notice(
                "Only an unconfirmed study whose worker has finished can be abandoned locally.",
            );
            return;
        }
        if let Some(creation) = self.latest_branch_creation.take() {
            self.invalidate();
            self.set_notice(format!(
                "Forgot local study retry identity {}. Its study may already exist; inspect retained studies before submitting another request. This does not cancel admitted work.",
                creation.request_id,
            ));
        }
    }

    fn cancel_checkpoint_branch(&mut self) {
        if self.can_cancel_checkpoint_branch() {
            if let Some(branch_id) = self.selected_branch.clone() {
                self.branch_report = None;
                self.start(LabWorkflowRequest::CancelCheckpointBranch { branch_id });
            }
        } else {
            self.set_notice(
                "Cancellation requires a selected running study and a free worker slot.",
            );
        }
    }

    fn read_checkpoint_branch_report(&mut self) {
        if self.can_read_branch_report() {
            if let Some(branch_id) = self.selected_branch.clone() {
                self.branch_report = None;
                self.start(LabWorkflowRequest::GetCheckpointBranchReport { branch_id });
            }
        } else {
            self.set_notice("Read results after the selected study has a completed receipt and a verified report identity.");
        }
    }

    fn new_experiment(&mut self) {
        if self.panel != LabPanel::Experiments {
            self.set_notice("Open the Experiments panel before creating a batch.");
            return;
        }
        self.invalidate();
        self.composing_experiment = true;
        if let Some(creation) = &self.latest_experiment_creation
            && !matches!(creation.state, LabExperimentCreationState::Created { .. })
        {
            self.experiment_draft = creation.draft.clone();
        }
        self.experiment_capabilities = None;
        self.comparison = None;
        if !self.is_busy() {
            self.start(LabWorkflowRequest::ExperimentCapabilities);
        }
    }

    fn set_draft_family(&mut self, family: String, baseline: bool) {
        if !self.allow_draft_edit() {
            return;
        }
        if self.experiment_draft.treatment.is_some() && !baseline {
            self.set_notice("Ecological treatment arms share the baseline brain family; changing a second factor is refused.");
            return;
        }
        if !self
            .experiment_capabilities
            .as_ref()
            .is_some_and(|capabilities| capabilities.families.contains(&family))
        {
            self.set_notice("This brain family was not offered by the current runner.");
            return;
        }
        if baseline {
            self.experiment_draft.baseline_family.clone_from(&family);
            if self.experiment_draft.treatment.is_some() {
                self.experiment_draft.challenger_family = family;
            }
        } else {
            self.experiment_draft.challenger_family = family;
        }
        self.report_draft_validation();
    }

    fn abandon_experiment_request(&mut self) {
        if !self.can_abandon_experiment_request() {
            self.set_notice(
                "Only an unconfirmed creation whose worker has finished can be abandoned locally.",
            );
            return;
        }
        if let Some(creation) = self.latest_experiment_creation.take() {
            self.invalidate();
            self.set_notice(format!(
                "Forgot local retry identity {}. Its experiment may already exist; inspect the catalog before submitting another batch.",
                creation.request_id,
            ));
        }
    }

    fn allows_view_action(&mut self, action: &LabAction) -> bool {
        if self.viewing_replay
            && !matches!(
                action,
                LabAction::OpenReplay
                    | LabAction::BackFromReplay
                    | LabAction::ReplayTickText(_)
                    | LabAction::ReplayStep(_)
                    | LabAction::SeekReplay { .. }
                    | LabAction::ArtifactsPage(_)
                    | LabAction::SelectCheckpoint(_)
                    | LabAction::CheckpointsPage(_)
                    | LabAction::BackToCheckpoints
                    | LabAction::Refresh
                    | LabAction::CancelRequest
                    | LabAction::ReturnLive
            )
        {
            self.set_notice(
                "Return from replay before submitting an action from another Lab view.",
            );
            return false;
        }
        if self.viewing_artifacts
            && !matches!(
                action,
                LabAction::ArtifactsPage(_)
                    | LabAction::BackFromArtifacts
                    | LabAction::SelectArtifact(_)
                    | LabAction::ExportArtifact { .. }
                    | LabAction::Refresh
                    | LabAction::CancelRequest
                    | LabAction::ReturnLive
            )
        {
            self.set_notice(
                "Return from artifacts before submitting an action from another Lab view.",
            );
            return false;
        }
        true
    }

    /// Apply one native UI intent, preserving request identity and bounded state.
    pub fn dispatch(&mut self, action: LabAction) {
        if !self.allows_view_action(&action) {
            return;
        }
        match action {
            LabAction::OpenReplay => self.open_replay(),
            LabAction::BackFromReplay => self.back_from_replay(),
            LabAction::ReplayTickText(text) => self.edit_replay_tick(&text),
            LabAction::ReplayStep(delta) => self.step_replay_tick(delta),
            action @ LabAction::SeekReplay { .. } => self.seek_replay(action),
            LabAction::ArtifactsPage(cursor) => self.artifacts_page(cursor),
            LabAction::BackFromArtifacts => self.back_from_artifacts(),
            LabAction::SelectArtifact(id) => self.select_artifact(id),
            action @ LabAction::ExportArtifact { .. } => self.export_artifact(action),
            LabAction::NewCheckpointBranch => self.open_branch_composer(),
            LabAction::BackToCheckpoints => self.back_to_checkpoints(),
            LabAction::CheckpointBranchesPage(cursor) => self.checkpoint_branches_page(cursor),
            LabAction::SelectCheckpointBranch(id) => self.select_checkpoint_branch(id),
            LabAction::CheckpointArchivePage(cursor) => self.checkpoint_archive_page(cursor),
            LabAction::SelectArchiveElite(cell_id) => self.select_archive_elite(cell_id),
            action @ (LabAction::BranchTreatment(_)
            | LabAction::BranchTicks(_)
            | LabAction::BranchDelay(_)
            | LabAction::ArchivePlacementSeed(_)
            | LabAction::TreatmentPercent(_)
            | LabAction::TreatmentTick(_)
            | LabAction::FirstSeed(_)
            | LabAction::SeedCount(_)
            | LabAction::TicksPerRun(_)) => self.edit_draft(&action),
            LabAction::CreateCheckpointBranch => self.create_checkpoint_branch(),
            LabAction::AbandonCheckpointBranchRequest => self.abandon_checkpoint_branch_request(),
            LabAction::CancelCheckpointBranch => self.cancel_checkpoint_branch(),
            LabAction::ReadCheckpointBranchReport => self.read_checkpoint_branch_report(),
            LabAction::NewExperiment => self.new_experiment(),
            LabAction::ExperimentDesign(design) => self.set_experiment_design(design),
            LabAction::TreatmentParameter(parameter) => self.set_treatment_parameter(parameter),
            LabAction::DraftBaseline(family) => self.set_draft_family(family, true),
            LabAction::DraftChallenger(family) => self.set_draft_family(family, false),
            LabAction::CreateExperiment => self.create_experiment(),
            LabAction::AbandonExperimentRequest => self.abandon_experiment_request(),
            LabAction::ReturnLive => self.invalidate(),
            LabAction::CancelRequest => self.cancel_result(),
            LabAction::SelectExperiment(id) => self.select_experiment(id),
            LabAction::AllExperiments | LabAction::BackToExperiments => self.back_to_experiments(),
            LabAction::ExperimentsPage(cursor) => {
                self.invalidate();
                self.experiment_cursor = cursor;
                self.experiments = None;
            }
            LabAction::CheckpointsPage(cursor) => {
                self.invalidate();
                self.clear_replay_state();
                self.checkpoint_view = LabCheckpointView::SavedCuts;
                self.checkpoint_cursor = cursor;
                self.checkpoints = None;
                self.selected_checkpoint = None;
            }
            LabAction::SelectCheckpoint(id) => self.select_checkpoint(id),
            LabAction::Baseline(id) => self.select_variant(id, true),
            LabAction::Challenger(id) => self.select_variant(id, false),
            LabAction::Metric(metric) => self.select_metric(metric),
            LabAction::VariantsPage(offset) => {
                let maximum = self.batch.as_ref().map_or(0, |batch| {
                    batch.variants.len().saturating_sub(1) / VARIANTS_PER_PAGE * VARIANTS_PER_PAGE
                });
                self.variant_offset = (offset / VARIANTS_PER_PAGE * VARIANTS_PER_PAGE).min(maximum);
            }
            LabAction::Compare => {
                if let Some(request) = self.comparison_request() {
                    self.comparison = None;
                    self.start(request);
                }
            }
            LabAction::CompareFamily { all_metrics } => {
                if self.is_busy() {
                    self.set_notice("The Lab worker is still occupied; wait before requesting another comparison family.");
                } else if let Some(request) = self.comparison_family_request(all_metrics) {
                    self.comparison_family = None;
                    self.comparison_family_offset = 0;
                    self.start(request);
                } else {
                    self.set_notice(format!(
                        "Whole-experiment comparison requires a current baseline and two to {} complete admitted arms. No arms are silently omitted; refresh completed cohorts before retrying.",
                        LAB_MAX_COMPARISON_CHALLENGERS + 1,
                    ));
                }
            }
            LabAction::ClearComparisonFamily => {
                self.comparison_family = None;
                self.comparison_family_offset = 0;
                self.set_notice("Returned to comparison setup. No analysis was rerun.");
            }
            LabAction::ComparisonFamilyPage(offset) => {
                let maximum = self.comparison_family.as_ref().map_or(0, |family| {
                    family.comparisons.len().saturating_sub(1) / COMPARISONS_PER_PAGE
                        * COMPARISONS_PER_PAGE
                });
                self.comparison_family_offset =
                    (offset / COMPARISONS_PER_PAGE * COMPARISONS_PER_PAGE).min(maximum);
            }
            LabAction::CancelExperiment | LabAction::ResumeExperiment => {
                if let Some(id) = self.selected_experiment.clone() {
                    let request = if matches!(action, LabAction::CancelExperiment) {
                        LabWorkflowRequest::CancelExperiment { experiment_id: id }
                    } else {
                        LabWorkflowRequest::ResumeExperiment { experiment_id: id }
                    };
                    self.start(request);
                }
            }
            action @ LabAction::RetryFailedExperiment { .. } => {
                self.retry_failed_experiment(action);
            }
            action @ LabAction::ReviewCheckpoint { .. } => self.review_checkpoint(action),
            LabAction::ReviewEvent(event) => self.review_event(event),
            action @ LabAction::CreateCheckpoint { .. } => self.create_checkpoint(&action),
            LabAction::Refresh => {
                if let Some(request) = self.refresh_request() {
                    self.start(request);
                }
            }
        }
    }

    fn cancel_result(&mut self) {
        self.invalidate();
        if self
            .job
            .as_ref()
            .is_some_and(|job| matches!(&job.request, LabWorkflowRequest::ExportArtifact { .. }))
        {
            self.set_notice("Viewing context discarded. The file export is still running and may complete; its observed receipt will be retained. The worker slot remains occupied.");
        } else {
            self.set_notice("Result cancelled. The worker remains occupied until it finishes; submitted actions may still complete. Unconfirmed saves and admissions retain their retry identity.");
        }
    }

    fn retry_failed_experiment(&mut self, action: LabAction) {
        if self.failed_experiment_retry_action().as_ref() != Some(&action) {
            self.set_notice("Refresh the selected failed experiment before retrying; its source or observed generation changed, or a request is still pending.");
            return;
        }
        if let LabAction::RetryFailedExperiment {
            experiment_id,
            session_id,
            expected_generation,
        } = action
        {
            self.comparison = None;
            self.comparison_family = None;
            self.comparison_family_offset = 0;
            self.start(LabWorkflowRequest::RetryFailedExperiment {
                experiment_id,
                session_id,
                expected_generation,
            });
        }
    }

    fn edit_draft(&mut self, action: &LabAction) {
        match action {
            LabAction::BranchTreatment(treatment) => {
                if self.allow_branch_draft_edit() {
                    if let LabBranchTreatment::ArchiveElite(selection) = treatment
                        && !self.checkpoint_archive.as_ref().is_some_and(|page| {
                            self.branch_draft.as_ref().is_some_and(|draft| draft.checkpoint == page.checkpoint)
                                && page.select(selection.cell_id, selection.placement_seed) == Some(*selection)
                        })
                    {
                        self.set_notice("The archived brain choice must match a currently inspected saved elite.");
                        return;
                    }
                    if let Some(draft) = &mut self.branch_draft {
                        draft.treatment = *treatment;
                    }
                    self.report_branch_draft_validation();
                }
            }
            LabAction::BranchTicks(ticks) => {
                if self.allow_branch_draft_edit() {
                    if let Some(draft) = &mut self.branch_draft {
                        draft.ticks = *ticks;
                    }
                    self.report_branch_draft_validation();
                }
            }
            LabAction::BranchDelay(ticks) => {
                if self.allow_branch_draft_edit() {
                    if let Some(draft) = &mut self.branch_draft {
                        draft.intervention_delay_ticks = *ticks;
                    }
                    self.report_branch_draft_validation();
                }
            }
            LabAction::ArchivePlacementSeed(seed) => {
                if self.allow_branch_draft_edit()
                    && let Some(draft) = &mut self.branch_draft
                    && let LabBranchTreatment::ArchiveElite(selection) = &mut draft.treatment
                {
                    selection.placement_seed = *seed;
                    self.report_branch_draft_validation();
                }
            }
            LabAction::TreatmentPercent(percent) => {
                if self.allow_draft_edit()
                    && let Some(treatment) = &mut self.experiment_draft.treatment
                {
                    treatment.scale_percent = *percent;
                    self.report_draft_validation();
                }
            }
            LabAction::TreatmentTick(tick) => {
                if self.allow_draft_edit()
                    && let Some(treatment) = &mut self.experiment_draft.treatment
                {
                    treatment.at_tick = *tick;
                    self.report_draft_validation();
                }
            }
            LabAction::FirstSeed(seed) => {
                if self.allow_draft_edit() {
                    self.experiment_draft.first_seed = *seed;
                    self.report_draft_validation();
                }
            }
            LabAction::SeedCount(count) => {
                if self.allow_draft_edit() {
                    self.experiment_draft.seed_count = *count;
                    self.report_draft_validation();
                }
            }
            LabAction::TicksPerRun(ticks) => {
                if self.allow_draft_edit() {
                    self.experiment_draft.ticks_per_run = *ticks;
                    self.report_draft_validation();
                }
            }
            _ => unreachable!("only draft edits are routed to this handler"),
        }
    }

    fn back_to_experiments(&mut self) {
        self.invalidate();
        self.composing_experiment = false;
        self.selected_experiment = None;
        self.batch = None;
        self.comparison = None;
        self.experiments = None;
        self.experiment_cursor = None;
        self.set_notice(
            "Returned to the experiment catalog. Any admitted experiment continues independently.",
        );
    }

    fn review_checkpoint(&mut self, action: LabAction) {
        if self.checkpoint_review_action().as_ref() != Some(&action) {
            self.set_notice("Checkpoint selection changed. Review the current selection again.");
            return;
        }
        if let LabAction::ReviewCheckpoint {
            session_id,
            checkpoint,
        } = action
        {
            self.start(LabWorkflowRequest::ReviewCheckpoint {
                session_id,
                checkpoint,
            });
        }
    }

    fn select_checkpoint(&mut self, id: String) {
        if self
            .checkpoints
            .as_ref()
            .is_some_and(|page| page.items.iter().any(|row| row.checkpoint_id == id))
            || self
                .saved_checkpoint_metadata()
                .is_some_and(|row| row.checkpoint_id == id)
        {
            self.invalidate();
            self.clear_replay_state();
            self.selected_checkpoint = Some(id);
        }
    }

    fn select_variant(&mut self, id: String, baseline: bool) {
        if self
            .batch
            .as_ref()
            .is_some_and(|batch| batch.variants.iter().any(|row| row.variant_id == id))
        {
            self.invalidate();
            if baseline {
                self.baseline = Some(id);
            } else {
                self.challenger = Some(id);
            }
            self.comparison = None;
        }
    }

    fn select_metric(&mut self, metric: LabMetric) {
        if self.metric != metric {
            self.invalidate();
            self.metric = metric;
            self.comparison = None;
            self.set_notice(format!(
                "Selected {} ({}). Request a comparison for this endpoint.",
                metric.label(),
                metric.unit(),
            ));
        }
    }

    fn review_event(&mut self, event: LabEventIdentity) {
        if self.panel == LabPanel::Narrative
            && self.session == Some(event.session_id)
            && self
                .selected_event
                .as_ref()
                .is_some_and(|selected| selected.identity == event)
        {
            self.event_review = None;
            self.start(LabWorkflowRequest::ReviewEvent { event });
        } else {
            self.set_notice("Select the same retained event in the current owner's timeline before reviewing it.");
        }
    }

    fn select_experiment(&mut self, id: String) {
        if !identity_is_bounded(&id) {
            self.set_notice("Invalid experiment identity.");
            return;
        }
        self.invalidate();
        self.composing_experiment = false;
        self.selected_experiment = Some(id.clone());
        self.batch = None;
        self.baseline = None;
        self.challenger = None;
        self.comparison = None;
        self.variant_offset = 0;
        if !self.is_busy() {
            self.start(LabWorkflowRequest::GetExperiment { experiment_id: id });
        }
    }

    fn select_checkpoint_branch(&mut self, id: String) {
        if self.panel != LabPanel::Checkpoints || !branch_identifier_is_valid(&id) {
            self.set_notice("Select a valid retained study from Checkpoints.");
            return;
        }
        let branch = self
            .checkpoint_branches
            .as_ref()
            .and_then(|page| page.items.iter().find(|branch| branch.branch_id == id))
            .or_else(|| self.branch.as_ref().filter(|branch| branch.branch_id == id))
            .cloned();
        let Some(branch) = branch else {
            self.set_notice("Refresh retained studies before selecting a missing receipt.");
            return;
        };
        self.invalidate();
        self.checkpoint_view = LabCheckpointView::BranchDetail;
        self.selected_branch = Some(id.clone());
        self.branch = Some(branch);
        self.branch_report = None;
        if !self.is_busy() {
            self.start(LabWorkflowRequest::GetCheckpointBranch { branch_id: id });
        }
    }
}

/// Shared presentation of the actual validation scope of one accepted replay frame.
///
/// The requested boundary can contain pending inputs and need not have a
/// standalone scientific digest. Only the saved cut or captured endpoint below
/// was checked; these lines do not imply a per-tick oracle or first divergence.
#[must_use]
pub fn replay_summary_lines(summary: &LabReplaySummary) -> Vec<String> {
    let mut lines = vec![
        format!(
            "Reviewed tick {} · original application source {}.",
            summary.target_tick,
            summary.session_id.get(),
        ),
        format!(
            "Exact saved source: {} at tick {}.",
            summary.checkpoint.checkpoint_id, summary.checkpoint.tick,
        ),
        format!(
            "Saved scientific digest: {}.",
            summary.checkpoint.world_digest
        ),
    ];
    match &summary.verification {
        LabReplayVerification::SavedCut => {
            lines.push("Verified the saved cut itself; no interval replay was required.".into());
        }
        LabReplayVerification::CapturedInterval {
            verified_through_tick,
            captured_current_digest,
        } => {
            lines.push(format!(
                "Replayed and verified the complete saved-source interval through captured current tick {verified_through_tick}.",
            ));
            lines.push(format!(
                "Captured current scientific digest: {captured_current_digest}."
            ));
            lines.push("This check does not identify a first divergent tick or provide an independently recorded digest for every intermediate boundary.".into());
        }
    }
    lines.push(
        "Historical review changes presentation only; the running owner continues independently."
            .into(),
    );
    lines
}

/// Bounded historical file-operation details shared by native frontends.
///
/// This reports the original source and destination even after a source switch;
/// it does not attach the exported artifact to the current scientific selection.
#[must_use]
pub fn artifact_export_lines(export: &LabArtifactExport) -> Vec<String> {
    let capsule = std::path::Path::new(&export.export_directory).join(&export.request_id);
    let mut lines = vec![
        format!(
            "Export request {} · original source {}.",
            export.request_id,
            export.session_id.get()
        ),
        format!(
            "Artifact {} · {} · {} bytes.",
            export.artifact.artifact_id, export.artifact.filename, export.artifact.byte_size
        ),
        format!("Disclosed destination: {}.", export.export_directory),
        format!(
            "Requested output: {}.",
            capsule.join(&export.artifact.filename).display()
        ),
    ];
    match &export.state {
        LabArtifactExportState::Pending => lines.push(
            "Export pending: its worker is still occupied. Leaving this view cannot cancel the file operation; it may still complete.".into(),
        ),
        LabArtifactExportState::Exported(receipt) => {
            lines.push(format!("Verified copied file: {}.", receipt.output_path));
            lines.push(format!("Verified export manifest: {}.", receipt.manifest_path));
            lines.push(format!("BLAKE3: {}.", receipt.artifact.checksum_blake3));
            lines.push(format!("SHA-256: {}.", receipt.artifact.checksum_sha256));
        }
        LabArtifactExportState::Failed { reason } => {
            lines.push(format!("Export failed: {reason}"));
            lines.push("No verified export receipt was returned. Partial files may remain; no automatic retry is performed.".into());
        }
        LabArtifactExportState::Unconfirmed { reason } => {
            lines.push(format!("Export outcome unconfirmed: {reason}"));
            lines.push("The file operation may have completed. Inspect the requested capsule before explicitly exporting again.".into());
        }
    }
    lines
}

/// Shared bounded presentation of actual terminal observations from one saved seed.
///
/// These lines do not turn repeated ticks into independent replication, infer a
/// historical treatment, or substitute trajectory averages for endpoint values.
#[must_use]
pub fn branch_report_lines(report: &LabBranchReport) -> Vec<String> {
    let mut lines = vec![
        format!(
            "Verified endpoints at tick {} from saved tick {}.",
            report.target_tick, report.source_tick
        ),
        format!(
            "Exact source seed: {}. One saved seed: descriptive outcomes, without independent-seed inference.",
            report.base_seed
        ),
        format!("Saved scientific digest: {}.", report.source_world_digest),
    ];
    for (label, outcome) in [
        ("Control", Some(&report.control)),
        ("Treatment", report.treatment.as_ref()),
    ] {
        let Some(outcome) = outcome else { continue };
        append_branch_outcome_metrics(&mut lines, label, outcome);
    }
    if let Some(treatment) = &report.treatment {
        let control = &report.control;
        if let Some(tick) = treatment.command_applied_tick {
            lines.push(format!(
                "Treatment applied at completed tick {tick}, after {} future ticks.",
                tick.saturating_sub(report.source_tick),
            ));
        }
        let population_difference = if treatment.population >= control.population {
            format!("+{}", treatment.population - control.population)
        } else {
            format!("-{}", control.population - treatment.population)
        };
        lines.push(format!(
            "Treatment minus control at the terminal tick: {population_difference} agents; food {:+.3} food energy units; energy {:+.3} energy units.",
            treatment.total_food - control.total_food,
            treatment.total_energy - control.total_energy,
        ));
        lines.push(match (treatment.average_health, control.average_health) {
            (Some(treatment), Some(control)) => format!("Terminal mean-health difference: {:+.3} health units.", treatment - control),
            _ => "Terminal mean-health difference: unavailable because at least one arm has no living agents.".into(),
        });
        if let Some(difference) = &treatment.population_difference {
            lines.push(format!(
                "Whole-trajectory population difference (control minus treatment): {:+.3} agent-ticks; normalized absolute difference {:.6}.",
                difference.integrated_deficit, difference.normalized_difference,
            ));
            lines.push(if control.population == 0 {
                "Terminal population gap relative to control: unavailable (empty control population); the 5% marker is also unavailable.".into()
            } else {
                format!(
                    "Terminal population gap relative to control: {:+.2}%; absolute gap above 5%: {}.",
                    100.0 * difference.terminal_gap,
                    if difference.exceeds_five_percent { "yes" } else { "no" },
                )
            });
            lines.push(format!(
                "Positive terminal population deficit / largest observed positive deficit: {:.6}.",
                difference.residual_deficit_fraction,
            ));
            lines.push("Trajectory differences include the saved boundary and any observations before intervention. Positive accumulated control minus treatment means fewer treatment agents across those observations.".into());
            lines.push("Normalized absolute difference divides by the sum of control populations, with a denominator of at least one. The residual fraction is zero when no positive terminal deficit remains.".into());
            lines.push("These are descriptive population observations. The 5% marker does not establish causality, irreversible change or statistical significance.".into());
        }
        if let Some(divergence) = &treatment.first_divergence {
            lines.push(format!(
                "First observed divergence: tick {}, digest lane {}; intervention applied at completed boundary {}.",
                divergence.tick, divergence.stage, divergence.command_applied_tick,
            ));
            lines.push(format!(
                "Divergence control evidence: {}.",
                divergence.control_digest
            ));
            lines.push(format!(
                "Divergence treatment evidence: {}.",
                divergence.branch_digest
            ));
            if !divergence.details.is_empty() {
                lines.push(format!("Divergence detail: {}", divergence.details));
            }
        } else {
            lines.push(
                "No differing digest lane was observed against control over the recorded horizon."
                    .into(),
            );
        }
    } else {
        lines.push("Unchanged future only; this report has no treatment arm.".into());
    }
    lines.push(format!(
        "Report artifact {}: {} verified bytes.",
        report.artifact_id, report.report_byte_size
    ));
    lines.push(format!("Report BLAKE3: {}.", report.report_checksum_blake3));
    lines.push(format!(
        "Report SHA-256: {}.",
        report.report_checksum_sha256
    ));
    lines.push(format!(
        "Retained source: {} bytes; BLAKE3 {}.",
        report.source_byte_size, report.source_checksum_blake3
    ));
    lines
}

fn comparison_family_metadata_is_bounded(family: &LabComparisonFamily) -> bool {
    family.schema_version == 1
        && identity_is_bounded(&family.experiment_id)
        && identity_is_bounded(&family.baseline_variant)
        && identity_is_bounded(&family.plan_digest)
        && (1..=LAB_MAX_COMPARISON_CHALLENGERS).contains(&family.challenger_variants.len())
        && family.challenger_variants.iter().enumerate().all(|(index, id)| {
            identity_is_bounded(id)
                && id != &family.baseline_variant
                && !family.challenger_variants[..index].contains(id)
        })
        && (1..=LabMetric::ALL.len()).contains(&family.metrics.len())
        && family.metrics.iter().enumerate().all(|(index, metric)| {
            !family.metrics[..index].contains(metric)
        })
        && family.endpoint_tick > 0
        && (1..=LAB_MAX_EXPERIMENT_SEEDS).contains(&family.matched_seeds.len())
        && family.matched_seeds.windows(2).all(|pair| pair[0] < pair[1])
        && family.comparisons.len() == family.challenger_variants.len() * family.metrics.len()
        && family.correction == "benjamini_hochberg"
        && family.alpha.is_finite()
        && family.alpha > 0.0
        && family.alpha < 1.0
        && family.alternative == "two_sided"
        && (1..=1_000_000).contains(&family.bootstrap_iterations)
        && (1..=1_000_000).contains(&family.permutation_iterations)
        && (1..=LAB_MAX_EXPERIMENT_SEEDS).contains(&family.recommended_pairs)
}

fn comparison_family_inference_is_valid(family: &LabComparisonFamily) -> bool {
    let pairs = family.matched_seeds.len();
    if pairs < 2 {
        return family.inference.is_none();
    }
    let Some(inference) = &family.inference else {
        return false;
    };
    if inference.confidence_interval_procedure != "percentile_bootstrap" {
        return false;
    }
    // Schema 1's canonical service enumerates the complete null through twelve
    // pairs. Larger cohorts disclose the requested Monte Carlo budget instead.
    if pairs <= 12 {
        inference.p_value_procedure == "paired_sign_flip_exact"
            && inference.sign_assignments_evaluated == 1_usize << pairs
    } else {
        inference.p_value_procedure == "paired_sign_flip_monte_carlo"
            && usize::try_from(family.permutation_iterations)
                .is_ok_and(|count| inference.sign_assignments_evaluated == count)
    }
}

fn comparison_explanation_is_bounded(reason: &Option<String>) -> bool {
    reason.as_deref().is_none_or(|reason| {
        !reason.is_empty() && reason.len() <= 2048 && !reason.chars().any(char::is_control)
    })
}

fn comparison_family_is_bounded(family: &LabComparisonFamily) -> bool {
    if !comparison_family_metadata_is_bounded(family)
        || !comparison_family_inference_is_valid(family)
    {
        return false;
    }
    let descriptive = family.matched_seeds.len() < 2;
    if !family.comparisons.iter().enumerate().all(|(index, comparison)| {
        comparison.experiment_id == family.experiment_id
            && comparison.baseline_variant == family.baseline_variant
            && comparison.challenger_variant
                == family.challenger_variants[index / family.metrics.len()]
            && comparison.metric == family.metrics[index % family.metrics.len()]
            && comparison.endpoint_tick == family.endpoint_tick
            && comparison.matched_seeds == family.matched_seeds
            && comparison.plan_digest == family.plan_digest
            && comparison.status_generation == family.status_generation
            && comparison.descriptive_only == descriptive
            && comparison_is_bounded(comparison)
            && comparison_explanation_is_bounded(&comparison.underpowered_reason)
            && comparison_explanation_is_bounded(&comparison.undefined_effect_reason)
            && (comparison.standardized_effect.is_none()
                == comparison.undefined_effect_reason.is_some())
            && (descriptive
                || (comparison.ci_95.is_some()
                    && comparison.p_value.is_some()
                    && comparison.adjusted_p_value.is_some()))
    }) {
        return false;
    }
    descriptive || comparison_family_adjustment_is_valid(family)
}

fn comparison_family_adjustment_is_valid(family: &LabComparisonFamily) -> bool {
    // Check the reported joint correction using only already reported p-values;
    // all raw inference remains the application service's responsibility.
    let mut ranked = family.comparisons.iter().filter_map(|row| {
        row.p_value.map(|p| (p, row.adjusted_p_value))
    }).collect::<Vec<_>>();
    if ranked.len() != family.comparisons.len() {
        return false;
    }
    let Ok(count) = u32::try_from(ranked.len()) else {
        return false;
    };
    ranked.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut adjusted = 1.0_f64;
    for (index, (p, observed)) in ranked.iter().enumerate().rev() {
        let (Ok(rank), Some(observed)) = (u32::try_from(index + 1), observed) else {
            return false;
        };
        adjusted = adjusted.min(f64::from(count) * p / f64::from(rank));
        if (observed - adjusted).abs() > 8.0 * f64::EPSILON {
            return false;
        }
    }
    true
}

fn comparison_family_row_lines(comparison: &LabComparison) -> Vec<String> {
    let optional = |value: Option<f64>| {
        value.map_or_else(|| "unavailable".into(), |value| format!("{value:.6}"))
    };
    let mut lines = vec![
        format!(
            "{} · {}: challenger − baseline {:.6} {} · 95% CI {}.",
            comparison.challenger_variant, comparison.metric.label(),
            comparison.mean_difference, comparison.metric.unit(),
            comparison.ci_95.map_or_else(
                || "unavailable".into(),
                |(low, high)| format!("[{low:.6}, {high:.6}]"),
            ),
        ),
        format!(
            "p {} · joint adjusted p {} · paired Cohen's d_z {}.",
            optional(comparison.p_value), optional(comparison.adjusted_p_value),
            optional(comparison.standardized_effect),
        ),
    ];
    if let Some(reason) = &comparison.underpowered_reason {
        lines.push(format!("Interpretation limit: {reason}."));
    }
    if let Some(reason) = &comparison.undefined_effect_reason {
        lines.push(format!("Undefined standardized effect: {reason}."));
    }
    lines
}

fn append_branch_outcome_metrics(lines: &mut Vec<String>, label: &str, outcome: &LabBranchOutcome) {
    lines.push(format!(
        "{label}: {} living agents; food {:.3} food energy units; live-agent energy {:.3} energy units.",
        outcome.population, outcome.total_food, outcome.total_energy,
    ));
    lines.push(outcome.average_health.map_or_else(
        || format!("{label} mean health: unavailable (no living agents)."),
        |health| format!("{label} mean live-agent health: {health:.3} health units."),
    ));
    lines.push(format!(
        "{label} population baseline at tick {}: {}; minimum since baseline {}; first zero population tick since baseline {}.",
        outcome.baseline_tick,
        outcome.baseline_population,
        outcome.minimum_population,
        outcome
            .extinction_tick
            .map_or_else(|| "not observed".into(), |tick| tick.to_string()),
    ));
    lines.push(outcome.recovery_ratio.map_or_else(
        || {
            format!(
                "{label} final/baseline population ratio: unavailable (empty baseline population)."
            )
        },
        |ratio| format!("{label} final/baseline population ratio: {ratio:.3}."),
    ));
    lines.push(format!(
        "{label} earliest population trough: {} agents at tick {}.",
        outcome.minimum_population, outcome.recovery.trough_tick,
    ));
    if outcome.baseline_population == 0 {
        lines.push(format!(
            "{label} baseline-relative recovery: unavailable (empty baseline population)."
        ));
    } else {
        lines.push(format!(
            "{label} recovery threshold: {} living agents (80% of baseline, rounded up); final population {} threshold.",
            outcome.recovery.threshold_population,
            if outcome.recovery.recovered_at_end { "meets" } else { "is below" },
        ));
        if let Some(elapsed) = outcome.recovery.ticks_from_trough {
            if let Some(tick) = outcome.recovery.trough_tick.checked_add(elapsed) {
                lines.push(format!(
                    "{label} first qualifying observation after the trough: tick {tick}, {elapsed} ticks after the trough."
                ));
            }
        } else if outcome.recovery.recovered_at_end {
            lines.push(format!(
                "{label} earliest trough is the terminal observation; no later observation exists to measure a recovery duration."
            ));
        } else {
            lines.push(format!(
                "{label} recovery duration: unavailable because the final population is below the threshold."
            ));
        }
    }
    lines.push(format!(
        "{label} terminal scientific digest: {}.",
        outcome.final_digest
    ));
}

fn comparison_is_bounded(comparison: &LabComparison) -> bool {
    !comparison.matched_seeds.is_empty()
        && comparison.matched_seeds.len() <= 128
        && comparison
            .matched_seeds
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        && comparison.mean_difference.is_finite()
        && comparison
            .ci_95
            .is_none_or(|(low, high)| low.is_finite() && high.is_finite() && low <= high)
        && comparison.standardized_effect.is_none_or(f64::is_finite)
        && comparison
            .p_value
            .is_none_or(|p| p.is_finite() && (0.0..=1.0).contains(&p))
        && comparison
            .adjusted_p_value
            .is_none_or(|p| p.is_finite() && (0.0..=1.0).contains(&p))
        && (comparison.matched_seeds.len() > 1
            || (comparison.descriptive_only
                && comparison.ci_95.is_none()
                && comparison.standardized_effect.is_none()
                && comparison.p_value.is_none()
                && comparison.adjusted_p_value.is_none()))
}

/// Human-readable statistical observations shared by native Lab frontends.
#[must_use]
pub fn comparison_lines(comparison: &LabComparison) -> Vec<String> {
    let optional = |value: Option<f64>| {
        value.map_or_else(|| "unavailable".into(), |value| format!("{value:.6}"))
    };
    let mut lines = vec![
        format!(
            "Verified {} ({}), endpoint tick {}, {} matched seed pairs",
            comparison.metric.label(),
            comparison.metric.unit(),
            comparison.endpoint_tick,
            comparison.matched_seeds.len()
        ),
        format!(
            "Challenger − baseline: {:.6} {}",
            comparison.mean_difference,
            comparison.metric.unit(),
        ),
        format!(
            "95% CI: {}",
            comparison.ci_95.map_or_else(
                || "unavailable".into(),
                |(low, high)| format!("[{low:.6}, {high:.6}] {}", comparison.metric.unit())
            )
        ),
        format!(
            "p: {} · adjusted p: {} · paired Cohen's d_z: {}",
            optional(comparison.p_value),
            optional(comparison.adjusted_p_value),
            optional(comparison.standardized_effect)
        ),
        format!(
            "Verified source generation {} · plan {}",
            comparison.status_generation, comparison.plan_digest
        ),
    ];
    if comparison.descriptive_only {
        lines.push("Descriptive only: one independent seed pair cannot support inference.".into());
    }
    if let Some(reason) = &comparison.underpowered_reason {
        lines.push(bounded_message(reason));
    }
    if let Some(reason) = &comparison.undefined_effect_reason {
        lines.push(bounded_message(reason));
    }
    lines
        .push("Values describe the selected final-state endpoint across the matched seeds.".into());
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    };

    fn artifact_fixture(index: usize) -> LabArtifact {
        LabArtifact {
            artifact_id: format!("artifact-{index}"),
            filename: format!("world-{index}.json"),
            content_type: "application/json".into(),
            byte_size: 17,
            checksum_blake3: "a".repeat(64),
            checksum_sha256: "b".repeat(64),
            created_at_utc: "2026-11-23T12:00:00Z".into(),
            relative_path: format!("runs/artifact-{index}.json"),
        }
    }

    fn artifact_page(offset: usize, total: usize) -> LabArtifactPage {
        let end = offset.saturating_add(LAB_PAGE_SIZE).min(total);
        LabArtifactPage {
            items: (offset..end).map(artifact_fixture).collect(),
            total,
            offset,
            next_cursor: (end < total).then(|| end.to_string()),
            export_directory: std::env::temp_dir()
                .join("scriptbots-native-artifact-contract")
                .to_str()
                .unwrap()
                .into(),
        }
    }

    fn artifact_state() -> LabWorkflows {
        let mut state = LabWorkflows {
            submit: Some(Arc::new(|_| Err("unexpected service invocation".into()))),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(7), LabPanel::Experiments);
        state.viewing_artifacts = true;
        assert!(state.accept_artifact_page(None, artifact_page(0, 2)));
        state.dispatch(LabAction::SelectArtifact("artifact-0".into()));
        state
    }

    fn artifact_receipt(request: &LabWorkflowRequest) -> LabArtifactExportReceipt {
        let LabWorkflowRequest::ExportArtifact {
            request_id,
            session_id,
            artifact,
            export_directory,
        } = request
        else {
            panic!("expected an artifact export");
        };
        let capsule = std::path::Path::new(export_directory).join(request_id);
        LabArtifactExportReceipt {
            request_id: request_id.clone(),
            session_id: *session_id,
            artifact: artifact.clone(),
            export_directory: export_directory.clone(),
            output_path: capsule.join(&artifact.filename).to_str().unwrap().into(),
            manifest_path: capsule
                .join("export-manifest.json")
                .to_str()
                .unwrap()
                .into(),
        }
    }

    fn pending_artifact_export(state: &mut LabWorkflows) -> LabWorkflowRequest {
        let artifact = state.selected_artifact_metadata().unwrap().clone();
        let export_directory = state.artifacts.as_ref().unwrap().export_directory.clone();
        let request_id = "native-lab-test-artifact".to_owned();
        let session_id = state.session.unwrap();
        state.latest_artifact_export = Some(LabArtifactExport {
            request_id: request_id.clone(),
            session_id,
            artifact: artifact.clone(),
            export_directory: export_directory.clone(),
            state: LabArtifactExportState::Pending,
        });
        LabWorkflowRequest::ExportArtifact {
            request_id,
            session_id,
            artifact,
            export_directory,
        }
    }

    #[test]
    fn artifact_metadata_retains_empty_and_oversized_rows_but_bounds_export_authority() {
        let mut state = artifact_state();
        for size in [0, LAB_MAX_ARTIFACT_BYTES as u64, u64::MAX] {
            state.artifacts.as_mut().unwrap().items[0].byte_size = size;
            assert!(
                state
                    .selected_artifact_metadata()
                    .unwrap()
                    .validate()
                    .is_ok()
            );
            assert_eq!(
                state.can_export_artifact(),
                size <= LAB_MAX_ARTIFACT_BYTES as u64
            );
        }
        for filename in [
            "",
            ".",
            "..",
            "../world.json",
            "dir/world.json",
            "dir\\world.json",
            "C:world.json",
            "line\nbreak",
            "export-manifest.json",
            "Export-Manifest.json",
            "naïve.json",
        ] {
            let mut artifact = artifact_fixture(0);
            artifact.filename = filename.into();
            assert!(artifact.validate().is_err(), "{filename:?}");
        }
        for path in [
            "",
            "/world.json",
            "../world.json",
            "runs//world.json",
            "runs/./world.json",
        ] {
            let mut artifact = artifact_fixture(0);
            artifact.relative_path = path.into();
            assert!(artifact.validate().is_err(), "{path:?}");
        }
        for checksum in [
            "A".repeat(64),
            "z".repeat(64),
            "a".repeat(63),
            "b".repeat(65),
        ] {
            let mut artifact = artifact_fixture(0);
            artifact.checksum_blake3.clone_from(&checksum);
            assert!(artifact.validate().is_err());
            artifact = artifact_fixture(0);
            artifact.checksum_sha256 = checksum;
            assert!(artifact.validate().is_err());
        }
        let artifact = artifact_fixture(0);
        let mut value = serde_json::to_value(&artifact).unwrap();
        assert_eq!(
            serde_json::from_value::<LabArtifact>(value.clone()).unwrap(),
            artifact
        );
        value["source_file"] = serde_json::json!("/unexpected/source");
        assert!(serde_json::from_value::<LabArtifact>(value).is_err());
        for request_id in [
            "",
            ".",
            "..",
            "nested/request",
            "nested\\request",
            "drive:request",
        ] {
            assert!(!artifact_export_request_identity_is_valid(request_id));
        }
    }

    #[test]
    fn artifact_pages_require_complete_canonical_rows_and_disclosed_absolute_destination() {
        let mut state = artifact_state();
        assert!(state.accept_artifact_page(None, artifact_page(0, 13)));
        for corruption in 0..9 {
            let mut page = artifact_page(0, 13);
            match corruption {
                0 => page.items.push(artifact_fixture(12)),
                1 => {
                    page.items.pop();
                }
                2 => page.items[1] = page.items[0].clone(),
                3 => page.next_cursor = Some("012".into()),
                4 => page.next_cursor = None,
                5 => page.offset = 1,
                6 => page.export_directory = "relative/exports".into(),
                7 => page.items[0].filename = "../escape".into(),
                8 => {
                    page.export_directory = std::env::temp_dir()
                        .join("exports/../escape")
                        .to_str()
                        .unwrap()
                        .into();
                }
                _ => unreachable!(),
            }
            state.artifacts = Some(artifact_page(0, 13));
            state.selected_artifact = Some("artifact-0".into());
            assert!(
                deliver(
                    &mut state,
                    LabWorkflowRequest::ListArtifacts { cursor: None },
                    LabWorkflowResponse::Artifacts(page),
                )
                .is_none()
            );
            assert!(state.artifacts.is_none(), "malformed page {corruption}");
            assert!(state.selected_artifact.is_none());
            assert!(!state.can_export_artifact());
        }
        state.artifact_cursor = Some("12".into());
        assert!(state.accept_artifact_page(Some("12"), artifact_page(12, 13)));
        assert!(!state.accept_artifact_page(Some("012"), artifact_page(12, 13)));
        state.artifact_cursor = None;
        assert!(state.accept_artifact_page(None, artifact_page(0, 0)));
        assert_eq!(
            state.artifacts.as_ref().unwrap().items,
            [] as [LabArtifact; 0]
        );
    }

    #[test]
    fn artifact_export_actions_refuse_changed_descriptor_destination_selection_and_source() {
        for change in 0..6 {
            let mut state = artifact_state();
            let action = state.export_artifact_action().unwrap();
            match change {
                0 => state.artifacts.as_mut().unwrap().items[0].checksum_sha256 = "c".repeat(64),
                1 => state
                    .artifacts
                    .as_mut()
                    .unwrap()
                    .export_directory
                    .push_str("-changed"),
                2 => state.artifacts.as_mut().unwrap().items[0].byte_size += 1,
                3 => state.dispatch(LabAction::SelectArtifact("artifact-1".into())),
                4 => state.synchronize(HostSessionId::new(8), LabPanel::Experiments),
                5 => state.dispatch(LabAction::BackFromArtifacts),
                _ => unreachable!(),
            }
            state.dispatch(action);
            assert!(!state.is_busy(), "stale rendered action {change}");
            assert!(state.latest_artifact_export.is_none());
        }
        let mut state = artifact_state();
        assert_eq!(
            state.refresh_request(),
            Some(LabWorkflowRequest::ListArtifacts { cursor: None })
        );
        state.dispatch(LabAction::CreateExperiment);
        assert!(!state.is_busy());
        assert!(state.latest_experiment_creation.is_none());
    }

    #[test]
    fn artifact_export_retains_occupied_worker_and_historical_receipt_through_invalidation() {
        for invalidation in 0..6 {
            let (started, observed_start) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            let released = Mutex::new(released);
            let calls = Arc::new(AtomicUsize::new(0));
            let observed_calls = Arc::clone(&calls);
            let mut state = artifact_state();
            state.submit = Some(Arc::new(move |request| {
                observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
                started.send(request.clone()).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(LabWorkflowResponse::ArtifactExported(artifact_receipt(
                    &request,
                )))
            }));
            let action = state.export_artifact_action().unwrap();
            state.dispatch(action.clone());
            let original = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(state.is_busy());
            assert!(!state.can_export_artifact());
            assert_eq!(state.export_artifact_action(), Some(action.clone()));
            match invalidation {
                0 => state.dispatch(LabAction::CancelRequest),
                1 => state.dispatch(LabAction::BackFromArtifacts),
                2 => state.dispatch(LabAction::SelectArtifact("artifact-1".into())),
                3 => state.synchronize(HostSessionId::new(7), LabPanel::Checkpoints),
                4 => state.synchronize(HostSessionId::new(8), LabPanel::Experiments),
                5 => state.reset_observations(),
                _ => unreachable!(),
            }
            assert!(state.is_busy(), "invalidation cannot free the file worker");
            assert!(matches!(
                state.latest_artifact_export.as_ref().unwrap().state,
                LabArtifactExportState::Pending
            ));
            let selected_after_invalidation = state.selected_artifact.clone();
            state.dispatch(action);
            state.maybe_refresh();
            assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
            release.send(()).unwrap();
            drain_worker(&mut state);
            let expected = artifact_receipt(&original);
            let export = state.latest_artifact_export.as_ref().unwrap();
            assert_eq!(export.session_id, HostSessionId::new(7));
            assert_eq!(
                export.state,
                LabArtifactExportState::Exported(Box::new(expected.clone()))
            );
            assert_eq!(state.selected_artifact, selected_after_invalidation);
            let lines = artifact_export_lines(export).join("\n");
            assert!(lines.contains(&expected.output_path));
            assert!(lines.contains(&expected.manifest_path));
            assert!(lines.contains("original source 7"));
            assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
        }
    }

    #[test]
    fn artifact_export_receipt_must_match_frozen_request_source_descriptor_and_paths() {
        for corruption in 0..7 {
            let mut state = artifact_state();
            let request = pending_artifact_export(&mut state);
            let mut receipt = artifact_receipt(&request);
            match corruption {
                0 => receipt.request_id.push_str("-changed"),
                1 => receipt.session_id = HostSessionId::new(8),
                2 => receipt.artifact.checksum_blake3 = "c".repeat(64),
                3 => receipt.artifact.relative_path = "runs/other.json".into(),
                4 => receipt.export_directory.push_str("-changed"),
                5 => receipt.output_path.push_str("-changed"),
                6 => receipt.manifest_path.push_str("-changed"),
                _ => unreachable!(),
            }
            state.finish_artifact_export(
                &request,
                Ok(LabWorkflowResponse::ArtifactExported(receipt)),
                false,
            );
            assert!(
                matches!(
                    state.latest_artifact_export.as_ref().unwrap().state,
                    LabArtifactExportState::Unconfirmed { .. }
                ),
                "receipt mismatch {corruption}"
            );
            assert!(!state.is_busy());
        }
    }

    #[test]
    fn artifact_export_failures_and_disconnects_preserve_evidence_without_retry() {
        let mut state = artifact_state();
        let request = pending_artifact_export(&mut state);
        state.finish_artifact_export(&request, Err("failure".repeat(500)), false);
        let LabArtifactExportState::Failed { reason } =
            &state.latest_artifact_export.as_ref().unwrap().state
        else {
            panic!("service failure must be recorded");
        };
        assert_eq!(reason.chars().count(), 2048);
        let request = pending_artifact_export(&mut state);
        let (send, result) = std::sync::mpsc::channel();
        drop(send);
        state.job = Some(LabJob {
            request,
            generation: state.generation,
            context: state.context,
            session: state.session.unwrap(),
            result,
        });
        state.synchronize(HostSessionId::new(8), LabPanel::Experiments);
        assert!(state.poll().is_none());
        assert!(matches!(
            state.latest_artifact_export.as_ref().unwrap().state,
            LabArtifactExportState::Unconfirmed { .. }
        ));
        let historical_export = state.latest_artifact_export.clone();
        state.submit = None;
        state.dispatch(LabAction::ArtifactsPage(None));
        assert!(
            state.viewing_artifacts,
            "history stays accessible without services"
        );
        assert_eq!(state.latest_artifact_export, historical_export);
        assert!(state.selected_artifact.is_none());
        assert!(!state.is_busy());
    }

    fn batch(variants: usize) -> LabExperiment {
        LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: "actual-batch".into(),
                status: "completed".into(),
                total_runs: variants,
                completed_runs: variants,
                failed_runs: 0,
            },
            plan_digest: "recorded-plan".into(),
            generation: 9,
            variants: (0..variants)
                .map(|index| LabVariantProgress {
                    variant_id: format!("arm-{index:02}"),
                    brain_family: "mlp".into(),
                    total_runs: 1,
                    completed_runs: 1,
                    failed_runs: 0,
                    running_runs: 0,
                })
                .collect(),
            error_reason: None,
        }
    }

    fn comparison(challenger: &str) -> LabComparison {
        LabComparison {
            experiment_id: "actual-batch".into(),
            baseline_variant: "arm-00".into(),
            challenger_variant: challenger.into(),
            metric: LabMetric::AliveAgents,
            endpoint_tick: 2,
            matched_seeds: vec![7],
            mean_difference: 3.0,
            ci_95: None,
            standardized_effect: None,
            p_value: None,
            adjusted_p_value: None,
            descriptive_only: true,
            underpowered_reason: Some("one seed pair".into()),
            undefined_effect_reason: Some("one observation".into()),
            plan_digest: "recorded-plan".into(),
            status_generation: 9,
        }
    }

    fn failed_batch() -> LabExperiment {
        let mut failed = batch(2);
        failed.summary.status = "failed".into();
        failed.summary.completed_runs = 1;
        failed.summary.failed_runs = 1;
        failed.variants[1].completed_runs = 0;
        failed.variants[1].failed_runs = 1;
        failed.error_reason = Some("retained run failure".into());
        failed
    }

    #[test]
    fn failed_run_retry_requires_observed_source_generation_and_preserves_completed_arms() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                recorded.lock().unwrap().push(request);
                let mut response = failed_batch();
                response.summary.status = "running".into();
                response.summary.failed_runs = 0;
                response.variants[1].failed_runs = 0;
                response.variants[1].running_runs = 1;
                response.generation += 1;
                Ok(LabWorkflowResponse::Experiment(response))
            })),
            ..LabWorkflows::default()
        };
        let session = HostSessionId::new(1);
        state.synchronize(session, LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.batch = Some(failed_batch());
        let action = state.failed_experiment_retry_action().unwrap();
        state.batch.as_mut().unwrap().generation += 1;
        state.dispatch(action.clone());
        assert!(
            !state.is_busy(),
            "a stale rendered action cannot refresh its generation"
        );
        state.batch.as_mut().unwrap().generation -= 1;
        state.synchronize(HostSessionId::new(2), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.batch = Some(failed_batch());
        state.dispatch(action.clone());
        assert!(
            !state.is_busy(),
            "matching IDs and generations on another source are insufficient"
        );
        state.synchronize(session, LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.batch = Some(failed_batch());
        for status in ["running", "pending", "cancelling", "completed", "unknown"] {
            state.batch.as_mut().unwrap().summary.status = status.into();
            assert!(state.failed_experiment_retry_action().is_none());
            state.dispatch(action.clone());
            assert!(!state.is_busy());
        }
        state.batch = Some(failed_batch());
        state.comparison = Some(comparison("arm-01"));
        state.dispatch(action.clone());
        assert!(state.is_busy());
        assert!(state.failed_experiment_retry_action().is_none());
        state.dispatch(action);
        drain_worker(&mut state);
        assert_eq!(
            *calls.lock().unwrap(),
            vec![LabWorkflowRequest::RetryFailedExperiment {
                experiment_id: "actual-batch".into(),
                session_id: session,
                expected_generation: 9,
            }]
        );
        let observed = state.batch.as_ref().unwrap();
        assert_eq!(observed.generation, 10);
        assert_eq!(observed.variants[0], failed_batch().variants[0]);
        assert_eq!(observed.summary.completed_runs, 1);
        assert!(
            state.comparison.is_none(),
            "old-generation inference is not a retry receipt"
        );
        assert!(state.failed_experiment_retry_action().is_none());
    }

    #[test]
    fn failed_run_retry_lost_reply_requires_status_read_before_another_attempt() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                recorded.lock().unwrap().push(request.clone());
                match request {
                    LabWorkflowRequest::RetryFailedExperiment {
                        expected_generation: 9,
                        ..
                    } => Err("reply lost after retry admission".into()),
                    LabWorkflowRequest::GetExperiment { .. } => {
                        // The admitted attempt can fail before the next status read.
                        let mut observed = failed_batch();
                        observed.generation = 12;
                        Ok(LabWorkflowResponse::Experiment(observed))
                    }
                    _ => panic!("only an explicit retry and a status read are permitted"),
                }
            })),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.batch = Some(failed_batch());
        let original = state.failed_experiment_retry_action().unwrap();
        state.dispatch(original.clone());
        drain_worker(&mut state);
        assert!(state.batch.is_none());
        assert!(state.notice.as_deref().unwrap().contains("unconfirmed"));
        state.dispatch(original.clone());
        assert!(
            !state.is_busy(),
            "a missing response must not authorize another write"
        );
        state.maybe_refresh();
        drain_worker(&mut state);
        assert_eq!(state.batch.as_ref().unwrap().generation, 12);
        state.dispatch(original);
        assert!(
            !state.is_busy(),
            "a delayed click retains its old generation"
        );
        assert!(matches!(
            state.failed_experiment_retry_action(),
            Some(LabAction::RetryFailedExperiment {
                expected_generation: 12,
                ..
            })
        ));
        let calls = requests.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(matches!(calls[1], LabWorkflowRequest::GetExperiment { .. }));
        drop(calls);
    }

    #[test]
    fn failed_run_retry_refuses_stale_or_changed_receipts_and_dropped_results() {
        let session = HostSessionId::new(1);
        let request = LabWorkflowRequest::RetryFailedExperiment {
            experiment_id: "actual-batch".into(),
            session_id: session,
            expected_generation: 9,
        };
        for defect in ["generation", "plan", "identity", "completed peer", "family"] {
            let mut state = LabWorkflows {
                submit: Some(Arc::new(|_| panic!("fixture only delivers observations"))),
                ..LabWorkflows::default()
            };
            state.synchronize(session, LabPanel::Experiments);
            state.selected_experiment = Some("actual-batch".into());
            state.batch = Some(failed_batch());
            let mut response = failed_batch();
            response.generation += 1;
            match defect {
                "generation" => response.generation = 9,
                "plan" => response.plan_digest = "different-plan".into(),
                "identity" => response.summary.experiment_id = "other-batch".into(),
                "completed peer" => {
                    response.summary.completed_runs = 0;
                    response.variants[0].completed_runs = 0;
                }
                "family" => response.variants[0].brain_family = "different-family".into(),
                _ => unreachable!(),
            }
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::Experiment(response),
            );
            assert!(state.batch.is_none(), "{defect} cannot confirm a retry");
            assert!(state.failed_experiment_retry_action().is_none());
        }
        let mut state = LabWorkflows::default();
        state.synchronize(session, LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.batch = Some(failed_batch());
        let (send, result) = std::sync::mpsc::sync_channel(1);
        state.job = Some(LabJob {
            request,
            generation: state.generation,
            context: state.context,
            session,
            result,
        });
        state.invalidate();
        send.send(Err("discarded after admission".into())).unwrap();
        state.poll();
        assert!(
            state.batch.is_none(),
            "discarding a retry also requires a fresh status read"
        );
    }

    fn deliver(
        state: &mut LabWorkflows,
        request: LabWorkflowRequest,
        response: LabWorkflowResponse,
    ) -> Option<(String, Arc<RenderSnapshot>)> {
        let (send, result) = std::sync::mpsc::sync_channel(1);
        assert!(send.send(Ok(response)).is_ok());
        state.generation += 1;
        state.job = Some(LabJob {
            request,
            generation: state.generation,
            context: state.context,
            session: state.session.unwrap(),
            result,
        });
        state.poll()
    }

    #[test]
    fn lab_worker_retains_one_slot_through_cancellation_and_rejects_old_sessions() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |_| {
                observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
                started.send(()).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(LabWorkflowResponse::Experiments(LabExperimentPage {
                    items: vec![],
                    total: 0,
                    offset: 0,
                    next_cursor: None,
                    reserved_run_slots: 0,
                    max_run_slots: 1,
                }))
            })),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        let request = LabWorkflowRequest::ListExperiments { cursor: None };
        state.start(request.clone());
        observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        state.invalidate();
        state.start(request.clone());
        assert_eq!(
            calls.load(AtomicOrdering::SeqCst),
            1,
            "discarding a result must not create a second worker"
        );
        state.synchronize(HostSessionId::new(2), LabPanel::Experiments);
        state.reset_observations();
        assert!(
            state.is_busy(),
            "epoch reset retains the occupied worker slot"
        );
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.job.is_some() {
            assert!(Instant::now() < deadline);
            assert!(state.poll().is_none());
            std::thread::yield_now();
        }
        assert!(
            state.experiments.is_none(),
            "an old-session catalog must not become the new session's catalog"
        );
        assert!(state.notice.as_deref().unwrap().contains("discarded"));
        state.start(request);
        observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(()).unwrap();
        while state.job.is_some() {
            assert!(Instant::now() < deadline);
            state.poll();
            std::thread::yield_now();
        }
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 2);
        assert!(
            state.experiments.is_some(),
            "the slot must reopen after the original worker exits"
        );
    }

    fn branch_test_capabilities() -> LabBranchCapabilities {
        LabBranchCapabilities {
            max_ticks: 10_000,
            max_population: 10_000,
        }
    }

    fn branch_test_draft() -> LabBranchDraft {
        LabBranchDraft {
            checkpoint: saved_checkpoint(),
            ticks: 11,
            treatment: LabBranchTreatment::FoodBloom,
            intervention_delay_ticks: 0,
        }
    }

    fn branch_test_receipt(draft: &LabBranchDraft, status: &str) -> LabCheckpointBranch {
        LabCheckpointBranch {
            branch_id: "managed-study".into(),
            checkpoint_id: draft.checkpoint.checkpoint_id.clone(),
            branch_name: draft.treatment.key().into(),
            status: status.into(),
            source_tick: draft.checkpoint.tick,
            target_tick: draft.checkpoint.tick.checked_add(draft.ticks).unwrap(),
            intervention_tick: draft.intervention_tick(),
            world_digest: draft.checkpoint.world_digest.clone(),
            artifact_id: (status == "completed").then(|| "verified-study-report".into()),
            error_reason: None,
        }
    }

    fn branch_test_creation_response(request: &LabWorkflowRequest) -> LabWorkflowResponse {
        let LabWorkflowRequest::CreateCheckpointBranch {
            request_id,
            session_id,
            draft,
        } = request
        else {
            panic!("expected saved-study creation");
        };
        LabWorkflowResponse::CheckpointBranchCreated {
            request_id: request_id.clone(),
            session_id: *session_id,
            branch: branch_test_receipt(draft, "running"),
        }
    }

    fn open_branch_test_composer(submit: LabWorkflowSubmit) -> LabWorkflows {
        let mut state = LabWorkflows {
            submit: Some(submit),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
        let checkpoint = saved_checkpoint();
        state.selected_checkpoint = Some(checkpoint.checkpoint_id.clone());
        state.checkpoints = Some(LabCheckpointPage {
            retained_bytes: checkpoint.byte_size,
            max_bytes: checkpoint.byte_size * 2,
            items: vec![checkpoint],
            total: 1,
            offset: 0,
            next_cursor: None,
        });
        state.dispatch(LabAction::NewCheckpointBranch);
        drain_worker(&mut state);
        assert!(state.branch_capabilities.is_some());
        assert!(state.latest_branch_creation.is_none());
        state
    }

    fn archive_test_page(checkpoint: LabCheckpoint, offset: usize) -> LabCheckpointArchive {
        let total = 7;
        let end = (offset + LAB_ARCHIVE_PAGE_SIZE).min(total);
        LabCheckpointArchive {
            population_headroom: branch_test_capabilities().max_population - checkpoint.agent_count,
            source_checksum: [0x42; 32],
            archive: Some(LabArchiveMetadata {
                space_version: 0,
                quality_metric: "lifetime_intake".into(),
                total_cells: 128,
                occupied_cells: total,
            }),
            availability: LabArchiveAvailability::Available,
            items: (offset..end).map(|index| LabArchiveElite {
                cell_id: u64::try_from(index * 2 + 1).unwrap(),
                agent_uid: u64::try_from(100 + index).unwrap(),
                inserted_tick: checkpoint.tick.saturating_sub(1),
                generation: 2,
                quality: 2.5,
                brain_family: "mlp".into(),
                genome_hash: [u8::try_from(index + 1).unwrap(); 32],
            }).collect(),
            checkpoint,
            offset,
            next_cursor: (end < total).then(|| end.to_string()),
        }
    }

    #[test]
    fn saved_archive_pages_bind_complete_observations_and_refuse_invalid_evidence() {
        let capabilities = branch_test_capabilities();
        let page = archive_test_page(saved_checkpoint(), 0);
        assert!(page.is_valid(&capabilities));
        assert_eq!(page.items.len(), LAB_ARCHIVE_PAGE_SIZE);
        assert_eq!(page.next_cursor.as_deref(), Some("6"));
        assert!(page.select(13, 137).is_none(), "an unseen final-page cell is not selectable");
        let last = archive_test_page(saved_checkpoint(), LAB_ARCHIVE_PAGE_SIZE);
        assert!(last.is_valid(&capabilities));
        assert_eq!(last.items.len(), 1);
        assert!(last.next_cursor.is_none());
        let selected = last.select(13, u64::MAX).unwrap();
        assert_eq!(selected.agent_uid, 106);
        assert_eq!(selected.genome_hash, [7; 32]);
        assert_eq!(selected.source_checksum, page.source_checksum);
        assert_eq!(selected.placement_seed, u64::MAX);

        for mutation in 0..14 {
            let mut invalid = page.clone();
            match mutation {
                0 => invalid.population_headroom += 1,
                1 => invalid.items[0].quality = f32::NAN,
                2 => invalid.items[0].inserted_tick = invalid.checkpoint.tick + 1,
                3 => invalid.items[1].cell_id = invalid.items[0].cell_id,
                4 => invalid.items[0].cell_id = 128,
                5 => invalid.archive.as_mut().unwrap().quality_metric = "unknown".into(),
                6 => invalid.availability = LabArchiveAvailability::Disabled,
                7 => invalid.archive.as_mut().unwrap().total_cells = 0,
                8 => { invalid.items.pop(); }
                9 => invalid.next_cursor = Some("06".into()),
                10 => invalid.offset = 1,
                11 => invalid.next_cursor = None,
                12 => invalid.items[0].brain_family.clear(),
                _ => invalid.archive.as_mut().unwrap().occupied_cells = 129,
            }
            assert!(!invalid.is_valid(&capabilities), "mutation {mutation}");
        }
        for availability in [LabArchiveAvailability::RawCheckpoint, LabArchiveAvailability::Disabled] {
            let unavailable = LabCheckpointArchive {
                archive: None,
                availability,
                items: Vec::new(),
                next_cursor: None,
                ..page.clone()
            };
            assert!(unavailable.is_valid(&capabilities));
            assert!(unavailable.select(1, 0).is_none());
            assert!(unavailable.availability.description().contains("Unavailable"));
        }
        let mut empty = page.clone();
        empty.archive.as_mut().unwrap().occupied_cells = 0;
        empty.availability = LabArchiveAvailability::Empty;
        empty.items.clear();
        empty.next_cursor = None;
        assert!(empty.is_valid(&capabilities));
        assert!(empty.select(1, 0).is_none());

        let full_capabilities = LabBranchCapabilities {
            max_population: page.checkpoint.agent_count,
            ..capabilities
        };
        let full = LabCheckpointArchive {
            population_headroom: 0,
            availability: LabArchiveAvailability::PopulationLimit,
            ..page
        };
        assert!(full.is_valid(&full_capabilities));
        assert!(full.select(1, 0).is_none());
        let draft = LabBranchDraft {
            treatment: LabBranchTreatment::ArchiveElite(selected),
            ..branch_test_draft()
        };
        assert!(draft.validate(&full_capabilities).is_err());
    }

    #[test]
    fn saved_archive_selection_is_immediate_source_bound_and_frozen_for_exact_retry() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let mut state = open_branch_test_composer(Arc::new(move |request| {
            match request {
                LabWorkflowRequest::BranchCapabilities => Ok(LabWorkflowResponse::BranchCapabilities(
                    branch_test_capabilities(),
                )),
                LabWorkflowRequest::CheckpointArchive { checkpoint, cursor } => {
                    assert_eq!(checkpoint, saved_checkpoint());
                    let offset = cursor.as_deref().map_or(0, |value| value.parse().unwrap());
                    Ok(LabWorkflowResponse::CheckpointArchive(archive_test_page(checkpoint, offset)))
                }
                request @ LabWorkflowRequest::CreateCheckpointBranch { .. } => {
                    let mut recorded = recorded.lock().unwrap();
                    recorded.push(request.clone());
                    if recorded.len() == 1 {
                        Err("admitted study response was lost".into())
                    } else {
                        Ok(branch_test_creation_response(&request))
                    }
                }
                other => panic!("unexpected archive workflow request: {other:?}"),
            }
        }));
        let original = state.branch_draft.clone();
        state.dispatch(LabAction::SelectArchiveElite(1));
        assert_eq!(state.branch_draft, original);
        state.dispatch(LabAction::CheckpointArchivePage(None));
        drain_worker(&mut state);
        state.dispatch(LabAction::SelectArchiveElite(3));
        state.dispatch(LabAction::ArchivePlacementSeed(u64::MAX));
        let mut selection = state.checkpoint_archive.as_ref().unwrap().select(3, u64::MAX).unwrap();
        assert_eq!(state.branch_draft.as_ref().unwrap().treatment, LabBranchTreatment::ArchiveElite(selection));
        selection.agent_uid += 1;
        state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::ArchiveElite(selection)));
        assert_ne!(state.branch_draft.as_ref().unwrap().treatment, LabBranchTreatment::ArchiveElite(selection));
        state.dispatch(LabAction::BranchDelay(1));
        assert!(!state.can_create_checkpoint_branch());
        state.dispatch(LabAction::CreateCheckpointBranch);
        assert!(requests.lock().unwrap().is_empty());
        state.dispatch(LabAction::BranchDelay(0));
        state.dispatch(LabAction::CheckpointArchivePage(Some("6".into())));
        drain_worker(&mut state);
        assert!(state.can_create_checkpoint_branch(), "paging retains an observed source-bound choice");
        state.dispatch(LabAction::SelectArchiveElite(13));
        state.dispatch(LabAction::ArchivePlacementSeed(137));
        let chosen = state.branch_draft.clone().unwrap();
        assert_eq!(chosen.intervention_tick(), Some(chosen.checkpoint.tick));
        assert!(!chosen.treatment.allows_delay());
        assert_eq!(chosen.treatment.branch_count(), 2);
        assert!(chosen.treatment.description().contains("fresh evaluator state"));
        state.dispatch(LabAction::CreateCheckpointBranch);
        drain_worker(&mut state);
        assert!(state.will_retry_branch_creation());
        state.dispatch(LabAction::ArchivePlacementSeed(42));
        state.dispatch(LabAction::CheckpointArchivePage(None));
        state.dispatch(LabAction::SelectArchiveElite(1));
        assert_eq!(state.branch_draft.as_ref(), Some(&chosen));
        state.dispatch(LabAction::NewCheckpointBranch);
        drain_worker(&mut state);
        assert!(state.checkpoint_archive.is_none());
        assert!(state.can_create_checkpoint_branch(), "exact retry does not require the evictable original catalog");
        state.dispatch(LabAction::CreateCheckpointBranch);
        drain_worker(&mut state);
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0], requests[1]);
    }

    #[test]
    fn saved_archive_response_cannot_replace_the_selected_source_or_page() {
        let mut state = open_branch_test_composer(Arc::new(|_| {
            Ok(LabWorkflowResponse::BranchCapabilities(branch_test_capabilities()))
        }));
        let checkpoint = saved_checkpoint();
        let request = LabWorkflowRequest::CheckpointArchive { checkpoint: checkpoint.clone(), cursor: None };
        let mut changed = archive_test_page(checkpoint.clone(), 0);
        changed.checkpoint.tick += 1;
        state.accept_response(&request, LabWorkflowResponse::CheckpointArchive(changed));
        assert!(state.checkpoint_archive.is_none());
        state.accept_response(&request, LabWorkflowResponse::CheckpointArchive(
            archive_test_page(checkpoint.clone(), 6),
        ));
        assert!(state.checkpoint_archive.is_none());
        state.accept_response(&request, LabWorkflowResponse::CheckpointArchive(
            archive_test_page(checkpoint, 0),
        ));
        assert!(state.checkpoint_archive.is_some());
    }

    fn branch_test_report() -> LabBranchReport {
        let draft = branch_test_draft();
        let receipt = branch_test_receipt(&draft, "completed");
        let control = LabBranchOutcome {
            tick: receipt.target_tick,
            population: 3,
            total_food: 4.0,
            total_energy: 6.0,
            average_health: Some(1.0),
            final_digest: "b".repeat(16),
            command_applied_tick: None,
            minimum_population: 3,
            extinction_tick: None,
            baseline_tick: receipt.source_tick,
            baseline_population: 3,
            recovery_ratio: Some(1.0),
            recovery: LabBranchRecovery {
                trough_tick: receipt.source_tick,
                threshold_population: 3,
                recovered_at_end: true,
                ticks_from_trough: Some(1),
            },
            population_difference: None,
            first_divergence: None,
        };
        let treatment = LabBranchOutcome {
            population: 2,
            total_food: 8.0,
            total_energy: 3.0,
            average_health: Some(0.75),
            final_digest: "c".repeat(16),
            command_applied_tick: Some(receipt.source_tick),
            minimum_population: 2,
            recovery_ratio: Some(2.0 / 3.0),
            recovery: LabBranchRecovery {
                trough_tick: receipt.target_tick,
                threshold_population: 3,
                recovered_at_end: false,
                ticks_from_trough: None,
            },
            population_difference: Some(LabBranchPopulationDifference {
                integrated_deficit: 1.0,
                normalized_difference: 1.0 / 36.0,
                terminal_gap: 1.0 / 3.0,
                residual_deficit_fraction: 1.0,
                exceeds_five_percent: true,
            }),
            first_divergence: Some(LabBranchDivergence {
                tick: receipt.source_tick + 1,
                stage: "food".into(),
                control_digest: "d".repeat(16),
                branch_digest: "e".repeat(16),
                command_applied_tick: receipt.source_tick,
                details: "Ground-food digest first differed at the completed boundary.".into(),
            }),
            ..control
        };
        LabBranchReport {
            branch_id: receipt.branch_id,
            artifact_id: receipt.artifact_id.unwrap(),
            base_seed: u64::MAX,
            source_tick: receipt.source_tick,
            target_tick: receipt.target_tick,
            source_world_digest: receipt.world_digest,
            source_byte_size: draft.checkpoint.byte_size,
            source_checksum_blake3: "a".repeat(64),
            report_byte_size: 4096,
            report_checksum_blake3: "b".repeat(64),
            report_checksum_sha256: "c".repeat(64),
            control,
            treatment: Some(treatment),
        }
    }

    #[test]
    fn observed_recovery_preserves_terminal_troughs_and_exact_large_boundaries() {
        // Observed populations [10, 3, 8, 9] at the last four representable ticks.
        let recovered = LabBranchRecovery {
            trough_tick: u64::MAX - 2,
            threshold_population: 8,
            recovered_at_end: true,
            ticks_from_trough: Some(1),
        };
        assert!(recovered.matches_observations(u64::MAX - 3, 10, 3, u64::MAX, 9));
        let mut invalid = recovered.clone();
        invalid.ticks_from_trough = Some(3);
        assert!(!invalid.matches_observations(u64::MAX - 3, 10, 3, u64::MAX, 9));

        // [10, 9, 8] still meets the threshold, but no sample follows its trough.
        let terminal_trough = LabBranchRecovery {
            trough_tick: 42,
            threshold_population: 8,
            recovered_at_end: true,
            ticks_from_trough: None,
        };
        assert!(terminal_trough.matches_observations(40, 10, 8, 42, 8));
        assert!(!terminal_trough.matches_observations(40, 10, 7, 42, 8));
        let mut invalid = terminal_trough.clone();
        invalid.ticks_from_trough = Some(1);
        assert!(!invalid.matches_observations(40, 10, 8, 42, 8));

        // [10, 10, 10] qualifies immediately after the earliest trough.
        let mut constant = terminal_trough;
        constant.trough_tick = 40;
        constant.ticks_from_trough = Some(1);
        assert!(constant.matches_observations(40, 10, 10, 42, 10));
        constant.ticks_from_trough = Some(2);
        assert!(!constant.matches_observations(40, 10, 10, 42, 10));

        // An empty baseline can acquire agents, but has no baseline-relative percentage.
        let empty = LabBranchRecovery {
            trough_tick: 40,
            threshold_population: 1,
            recovered_at_end: true,
            ticks_from_trough: Some(2),
        };
        assert!(empty.matches_observations(40, 0, 0, 42, 1));
        assert_eq!(LabBranchRecovery::population_target(0), 1);
        assert_eq!(LabBranchRecovery::population_target(6), 5);
        assert_eq!(
            LabBranchRecovery::population_target(usize::MAX),
            usize::MAX - usize::MAX / 5,
        );
    }

    #[test]
    fn saved_study_recovery_and_population_path_evidence_is_validated_and_displayed() {
        let receipt = branch_test_receipt(&branch_test_draft(), "completed");
        let report = branch_test_report();
        assert!(branch_report_matches_receipt(&report, &receipt));
        let lines = branch_report_lines(&report).join("\n");
        assert!(lines.contains("Control recovery threshold: 3 living agents"));
        assert!(lines.contains(
            "Treatment recovery duration: unavailable because the final population is below"
        ));
        assert!(lines.contains(
            "Whole-trajectory population difference (control minus treatment): +1.000 agent-ticks"
        ));
        assert!(lines.contains("Terminal population gap relative to control: +33.33%"));
        assert!(lines.contains(
            "does not establish causality, irreversible change or statistical significance"
        ));

        for mismatch in 0..14 {
            let mut changed = report.clone();
            let treatment = changed.treatment.as_mut().unwrap();
            match mismatch {
                0 => treatment.recovery.threshold_population = 2,
                1 => treatment.recovery.recovered_at_end = true,
                2 => treatment.recovery.ticks_from_trough = Some(1),
                3 => treatment.recovery.trough_tick = changed.source_tick,
                4 => treatment.recovery.trough_tick = changed.target_tick + 1,
                5 => treatment.population_difference = None,
                6 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .terminal_gap = 0.5
                }
                7 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .normalized_difference = -1.0
                }
                8 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .integrated_deficit = f64::NAN
                }
                9 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .residual_deficit_fraction = 1.1
                }
                10 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .residual_deficit_fraction = 0.0
                }
                11 => {
                    treatment
                        .population_difference
                        .as_mut()
                        .unwrap()
                        .exceeds_five_percent = false
                }
                12 => {
                    changed.control.population_difference = treatment.population_difference.clone()
                }
                13 => changed.control.recovery.ticks_from_trough = Some(2),
                _ => unreachable!(),
            }
            assert!(
                !branch_report_matches_receipt(&changed, &receipt),
                "mismatch {mismatch}"
            );
        }

        // More treatment agents produces a negative signed deficit, without a positive residual.
        let mut increased = report;
        let treatment = increased.treatment.as_mut().unwrap();
        treatment.population = 4;
        treatment.minimum_population = 3;
        treatment.recovery_ratio = Some(4.0 / 3.0);
        treatment.recovery = increased.control.recovery.clone();
        treatment.population_difference = Some(LabBranchPopulationDifference {
            integrated_deficit: -1.0,
            normalized_difference: 1.0 / 36.0,
            terminal_gap: -1.0 / 3.0,
            residual_deficit_fraction: 0.0,
            exceeds_five_percent: true,
        });
        assert!(branch_report_matches_receipt(&increased, &receipt));
        assert!(
            branch_report_lines(&increased)
                .join("\n")
                .contains("-1.000 agent-ticks")
        );
    }

    #[test]
    fn saved_study_drafts_preserve_exact_source_and_refuse_horizon_overflow() {
        let capabilities = branch_test_capabilities();
        let draft = branch_test_draft();
        assert!(draft.validate(&capabilities).is_ok());
        for treatment in LabBranchTreatment::ALL {
            let mut chosen = draft.clone();
            chosen.treatment = treatment;
            assert!(chosen.validate(&capabilities).is_ok());
            assert_eq!(chosen.checkpoint, draft.checkpoint);
            assert!(branch_identifier_is_valid(treatment.key()));
            assert_ne!(treatment.description(), "");
            assert_eq!(
                treatment.branch_count(),
                if treatment == LabBranchTreatment::Unchanged {
                    1
                } else {
                    2
                }
            );
        }
        let keys: std::collections::BTreeSet<_> = LabBranchTreatment::ALL
            .into_iter()
            .map(LabBranchTreatment::key)
            .collect();
        assert_eq!(keys.len(), LabBranchTreatment::ALL.len());
        for ticks in [0, capabilities.max_ticks + 1, u64::MAX] {
            let mut invalid = draft.clone();
            invalid.ticks = ticks;
            assert!(invalid.validate(&capabilities).is_err());
            assert_eq!(invalid.ticks, ticks, "invalid intent must not be clamped");
        }
        let mut boundary = draft.clone();
        boundary.checkpoint.tick = u64::MAX - boundary.ticks;
        assert!(boundary.validate(&capabilities).is_ok());
        boundary.checkpoint.tick += 1;
        assert!(boundary.validate(&capabilities).is_err());
        let mut invalid = draft.clone();
        invalid.checkpoint.agent_count = capabilities.max_population + 1;
        invalid.checkpoint.byte_size = 20_000;
        assert!(checkpoint_receipt_is_bounded(&invalid.checkpoint));
        assert!(invalid.validate(&capabilities).is_err());
        invalid = draft.clone();
        invalid.checkpoint.world_digest = "a".repeat(64);
        assert!(
            invalid.validate(&capabilities).is_err(),
            "an artifact checksum is not the source world digest"
        );
        invalid = draft;
        invalid.checkpoint.checkpoint_id = "../source".into();
        assert!(invalid.validate(&capabilities).is_err());
        for limits in [
            LabBranchCapabilities {
                max_ticks: 0,
                ..capabilities.clone()
            },
            LabBranchCapabilities {
                max_ticks: u64::MAX,
                ..capabilities.clone()
            },
            LabBranchCapabilities {
                max_population: 0,
                ..capabilities
            },
        ] {
            assert!(limits.validate().is_err());
        }
    }

    #[test]
    fn saved_study_delay_requires_an_intervention_and_a_remaining_observed_transition() {
        let capabilities = branch_test_capabilities();
        let mut draft = branch_test_draft();
        for delay in [0, 1, draft.ticks - 1] {
            draft.intervention_delay_ticks = delay;
            assert!(draft.validate(&capabilities).is_ok());
            assert_eq!(
                draft.intervention_tick(),
                Some(draft.checkpoint.tick + delay)
            );
            assert!(
                draft
                    .timing_description()
                    .contains(&format!("after {delay} future ticks"))
            );
        }
        for delay in [draft.ticks, draft.ticks + 1, u64::MAX] {
            draft.intervention_delay_ticks = delay;
            assert!(draft.validate(&capabilities).is_err());
            assert_eq!(
                draft.intervention_delay_ticks, delay,
                "invalid timing is not clamped"
            );
        }
        draft.intervention_delay_ticks = 1;
        draft.treatment = LabBranchTreatment::Unchanged;
        assert!(draft.validate(&capabilities).is_err());
        assert_eq!(draft.intervention_tick(), None);
        draft.intervention_delay_ticks = 0;
        assert!(draft.validate(&capabilities).is_ok());
        assert!(draft.timing_description().contains("No intervention"));

        draft.treatment = LabBranchTreatment::Drought;
        draft.intervention_delay_ticks = draft.ticks - 1;
        draft.checkpoint.tick = u64::MAX - draft.ticks;
        assert!(draft.validate(&capabilities).is_ok());
        assert_eq!(draft.intervention_tick(), Some(u64::MAX - 1));
        draft.checkpoint.tick = u64::MAX;
        assert!(draft.validate(&capabilities).is_err());
        assert_eq!(draft.intervention_tick(), None);
        assert!(draft.timing_description().contains("overflow"));
    }

    #[test]
    fn saved_study_delay_edits_preserve_invalid_intent_without_admitting_science() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let mut state = open_branch_test_composer(Arc::new(move |request| {
            if request == LabWorkflowRequest::BranchCapabilities {
                return Ok(LabWorkflowResponse::BranchCapabilities(
                    branch_test_capabilities(),
                ));
            }
            observed.fetch_add(1, AtomicOrdering::SeqCst);
            Ok(branch_test_creation_response(&request))
        }));
        state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::Drought));
        state.dispatch(LabAction::BranchTicks(11));
        state.dispatch(LabAction::BranchDelay(10));
        assert!(state.can_create_checkpoint_branch());
        state.dispatch(LabAction::BranchTicks(10));
        assert_eq!(
            state
                .branch_draft
                .as_ref()
                .unwrap()
                .intervention_delay_ticks,
            10
        );
        assert!(!state.can_create_checkpoint_branch());
        state.dispatch(LabAction::CreateCheckpointBranch);
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 0);
        state.dispatch(LabAction::BranchTicks(11));
        state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::Unchanged));
        assert!(!state.can_create_checkpoint_branch());
        state.dispatch(LabAction::BranchDelay(0));
        assert!(state.can_create_checkpoint_branch());
        state.dispatch(LabAction::CreateCheckpointBranch);
        drain_worker(&mut state);
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(state.branch.as_ref().unwrap().intervention_tick, None);
    }

    #[test]
    fn thermal_and_cooperation_studies_retain_delayed_choices_after_uncertain_admission() {
        for treatment in [
            LabBranchTreatment::TemperatureStress,
            LabBranchTreatment::Cooperation,
        ] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let observed = Arc::clone(&calls);
            let mut state = open_branch_test_composer(Arc::new(move |request| {
                if request == LabWorkflowRequest::BranchCapabilities {
                    return Ok(LabWorkflowResponse::BranchCapabilities(
                        branch_test_capabilities(),
                    ));
                }
                let mut observed = observed.lock().unwrap();
                observed.push(request.clone());
                if observed.len() == 1 {
                    Err("study admitted but its receipt was lost".into())
                } else {
                    Ok(branch_test_creation_response(&request))
                }
            }));
            let source = state.branch_draft.as_ref().unwrap().checkpoint.clone();
            state.dispatch(LabAction::BranchTreatment(treatment));
            state.dispatch(LabAction::BranchTicks(11));
            state.dispatch(LabAction::BranchDelay(11));
            state.dispatch(LabAction::CreateCheckpointBranch);
            assert!(calls.lock().unwrap().is_empty());
            state.dispatch(LabAction::BranchDelay(10));
            assert!(state.can_create_checkpoint_branch());
            let chosen = state.branch_draft.clone().unwrap();
            assert_eq!(chosen.checkpoint, source);
            assert_eq!(chosen.intervention_tick(), Some(source.tick + 10));
            assert_eq!(chosen.treatment.branch_count(), 2);
            state.dispatch(LabAction::CreateCheckpointBranch);
            drain_worker(&mut state);
            assert!(state.will_retry_branch_creation());
            state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::Unchanged));
            state.dispatch(LabAction::BranchDelay(0));
            assert_eq!(state.branch_draft.as_ref(), Some(&chosen));
            state.dispatch(LabAction::CreateCheckpointBranch);
            drain_worker(&mut state);
            let requests = calls.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0], requests[1]);
            let LabWorkflowRequest::CreateCheckpointBranch { draft, .. } = &requests[0] else {
                panic!("the composer must submit a saved-source study");
            };
            assert_eq!(draft, &chosen);
            let receipt = state.branch.as_ref().unwrap();
            assert_eq!(receipt.branch_name, treatment.key());
            assert_eq!(receipt.intervention_tick, Some(source.tick + 10));
        }
    }

    #[test]
    fn saved_study_uncertain_admission_keeps_full_source_through_owner_changes() {
        for abandon_elsewhere in [false, true] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let observed = Arc::clone(&calls);
            let mut state = open_branch_test_composer(Arc::new(move |request| {
                if request == LabWorkflowRequest::BranchCapabilities {
                    return Ok(LabWorkflowResponse::BranchCapabilities(
                        branch_test_capabilities(),
                    ));
                }
                let mut observed = observed.lock().unwrap();
                observed.push(request.clone());
                if observed.len() == 1 {
                    Err("managed admission receipt lost".into())
                } else {
                    Ok(branch_test_creation_response(&request))
                }
            }));
            assert!(
                calls.lock().unwrap().is_empty(),
                "opening the composer never creates a study"
            );
            state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::FoodBloom));
            state.dispatch(LabAction::BranchTicks(11));
            state.dispatch(LabAction::BranchDelay(7));
            state.dispatch(LabAction::CreateCheckpointBranch);
            drain_worker(&mut state);
            let frozen = state.latest_branch_creation.clone().unwrap();
            assert_eq!(
                frozen.draft,
                LabBranchDraft {
                    intervention_delay_ticks: 7,
                    ..branch_test_draft()
                }
            );
            assert!(state.will_retry_branch_creation());
            state.dispatch(LabAction::BranchTreatment(LabBranchTreatment::ClosedWorld));
            state.dispatch(LabAction::BranchTicks(1));
            state.dispatch(LabAction::BranchDelay(0));
            assert_eq!(state.branch_draft.as_ref(), Some(&frozen.draft));

            state.synchronize(HostSessionId::new(2), LabPanel::Checkpoints);
            state.dispatch(LabAction::NewCheckpointBranch);
            drain_worker(&mut state);
            assert_eq!(state.branch_draft.as_ref(), Some(&frozen.draft));
            assert!(!state.can_edit_branch_draft());
            assert!(!state.can_create_checkpoint_branch());
            state.dispatch(LabAction::CreateCheckpointBranch);
            assert_eq!(calls.lock().unwrap().len(), 1);
            if abandon_elsewhere {
                state.dispatch(LabAction::AbandonCheckpointBranchRequest);
                assert!(
                    state
                        .notice
                        .as_deref()
                        .unwrap()
                        .contains("may already exist")
                );
                assert!(state.can_edit_branch_draft());
                state.dispatch(LabAction::BranchTicks(1));
                state.dispatch(LabAction::BranchDelay(0));
            } else {
                state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
                state.dispatch(LabAction::NewCheckpointBranch);
                drain_worker(&mut state);
                assert_eq!(state.branch_draft.as_ref(), Some(&frozen.draft));
                assert!(state.will_retry_branch_creation());
            }
            state.dispatch(LabAction::CreateCheckpointBranch);
            drain_worker(&mut state);
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 2);
            if abandon_elsewhere {
                assert_ne!(calls[0], calls[1]);
                assert_ne!(
                    state.latest_branch_creation.as_ref().unwrap().request_id,
                    frozen.request_id
                );
            } else {
                assert_eq!(
                    calls[0], calls[1],
                    "source, horizon, treatment, delay and retry identity remain exact"
                );
            }
            assert_eq!(state.checkpoint_view, LabCheckpointView::BranchDetail);
            assert_eq!(state.selected_branch.as_deref(), Some("managed-study"));
            assert!(
                state.branch_report.is_none(),
                "admission is not scientific completion"
            );
        }
    }

    #[test]
    fn saved_study_invalidation_retains_the_worker_until_late_admission_drains() {
        for change in 0..7 {
            let calls = Arc::new(AtomicUsize::new(0));
            let observed_calls = Arc::clone(&calls);
            let (started, observed_start) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            let released = Mutex::new(released);
            let mut state = open_branch_test_composer(Arc::new(move |request| {
                if request == LabWorkflowRequest::BranchCapabilities {
                    return Ok(LabWorkflowResponse::BranchCapabilities(
                        branch_test_capabilities(),
                    ));
                }
                observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
                started.send(request.clone()).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(branch_test_creation_response(&request))
            }));
            state.dispatch(LabAction::CreateCheckpointBranch);
            let original = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
            let frozen = state.latest_branch_creation.clone().unwrap();
            match change {
                0 => state.dispatch(LabAction::CancelRequest),
                1 => state.dispatch(LabAction::BackToCheckpoints),
                2 => state.dispatch(LabAction::NewCheckpointBranch),
                3 => state.dispatch(LabAction::CheckpointBranchesPage(None)),
                4 => state.synchronize(HostSessionId::new(1), LabPanel::Experiments),
                5 => state.synchronize(HostSessionId::new(2), LabPanel::Checkpoints),
                6 => state.reset_observations(),
                _ => unreachable!(),
            }
            assert!(state.is_busy(), "change {change} must retain the worker");
            assert!(!state.can_abandon_branch_request());
            state.dispatch(LabAction::AbandonCheckpointBranchRequest);
            state.dispatch(LabAction::CreateCheckpointBranch);
            assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
            assert_eq!(state.job.as_ref().unwrap().request, original);
            assert_eq!(state.branch_draft.as_ref(), Some(&frozen.draft));
            release.send(()).unwrap();
            drain_worker(&mut state);
            assert!(state.selected_branch.is_none());
            assert!(state.branch.is_none());
            assert!(matches!(
                state.latest_branch_creation.as_ref().unwrap().state,
                LabBranchCreationState::Retryable { .. }
            ));
            assert!(state.can_abandon_branch_request());
        }
    }

    #[test]
    fn saved_study_creation_receipts_bind_the_original_source_horizon_and_treatment() {
        for mismatch in 0..12 {
            let mut state = LabWorkflows::default();
            let session = HostSessionId::new(1);
            state.synchronize(session, LabPanel::Checkpoints);
            state.checkpoint_view = LabCheckpointView::BranchComposer;
            let draft = branch_test_draft();
            state.branch_draft = Some(draft.clone());
            state.latest_branch_creation = Some(LabBranchCreation {
                request_id: "native-branch-request".into(),
                session_id: session,
                draft: draft.clone(),
                state: LabBranchCreationState::Pending,
            });
            let request = LabWorkflowRequest::CreateCheckpointBranch {
                request_id: "native-branch-request".into(),
                session_id: session,
                draft,
            };
            let mut response = branch_test_creation_response(&request);
            let LabWorkflowResponse::CheckpointBranchCreated {
                request_id,
                session_id,
                branch,
            } = &mut response
            else {
                unreachable!();
            };
            match mismatch {
                0 => {}
                1 => *request_id = "other-request".into(),
                2 => *session_id = HostSessionId::new(2),
                3 => branch.checkpoint_id = "different-cut".into(),
                4 => branch.source_tick += 1,
                5 => branch.target_tick += 1,
                6 => branch.world_digest = "f".repeat(16),
                7 => branch.branch_name = LabBranchTreatment::Drought.key().into(),
                8 => branch.status = "completed".into(),
                9 => branch.branch_id = "../other-study".into(),
                10 => {
                    state
                        .latest_branch_creation
                        .as_mut()
                        .unwrap()
                        .draft
                        .checkpoint
                        .byte_size += 1;
                }
                11 => branch.intervention_tick = Some(branch.source_tick + 1),
                _ => unreachable!(),
            }
            assert!(deliver(&mut state, request, response).is_none());
            if mismatch == 0 {
                assert!(matches!(
                    state.latest_branch_creation.as_ref().unwrap().state,
                    LabBranchCreationState::Created { .. }
                ));
                assert_eq!(state.branch.as_ref().unwrap().status, "running");
            } else {
                assert!(
                    state.branch.is_none(),
                    "malformed receipt {mismatch} cannot navigate to a study"
                );
                assert!(state.selected_branch.is_none());
                assert!(!matches!(
                    state.latest_branch_creation.as_ref().unwrap().state,
                    LabBranchCreationState::Created { .. }
                ));
            }
        }
    }

    #[test]
    fn retained_study_navigation_and_cancellation_do_not_admit_new_science() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::clone(&observed);
        let status = Arc::new(Mutex::new("running".to_owned()));
        let service_status = Arc::clone(&status);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                calls.lock().unwrap().push(request.clone());
                let status = {
                    let mut status = service_status.lock().unwrap();
                    if matches!(request, LabWorkflowRequest::CancelCheckpointBranch { .. }) {
                        *status = "cancelling".into();
                    }
                    status.clone()
                };
                match request {
                    LabWorkflowRequest::ListCheckpointBranches { .. } => Ok(
                        LabWorkflowResponse::CheckpointBranches(LabCheckpointBranchPage {
                            items: vec![branch_test_receipt(&branch_test_draft(), &status)],
                            total: 1,
                            offset: 0,
                            next_cursor: None,
                        }),
                    ),
                    LabWorkflowRequest::GetCheckpointBranch { .. }
                    | LabWorkflowRequest::CancelCheckpointBranch { .. } => {
                        Ok(LabWorkflowResponse::CheckpointBranch(branch_test_receipt(
                            &branch_test_draft(),
                            &status,
                        )))
                    }
                    other => panic!("read-only navigation must not submit {other:?}"),
                }
            })),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
        state.dispatch(LabAction::CheckpointBranchesPage(None));
        drain_worker(&mut state);
        assert_eq!(state.checkpoint_branches.as_ref().unwrap().items.len(), 1);
        state.dispatch(LabAction::SelectCheckpointBranch("managed-study".into()));
        drain_worker(&mut state);
        assert!(state.can_cancel_checkpoint_branch());
        assert!(!state.can_read_branch_report());
        state.dispatch(LabAction::CancelCheckpointBranch);
        drain_worker(&mut state);
        assert_eq!(state.branch.as_ref().unwrap().status, "cancelling");
        assert!(!state.can_cancel_checkpoint_branch());
        *status.lock().unwrap() = "stopped".into();
        state.dispatch(LabAction::Refresh);
        drain_worker(&mut state);
        assert_eq!(state.branch.as_ref().unwrap().status, "stopped");
        let reads = observed.lock().unwrap().len();
        state.dispatch(LabAction::ReadCheckpointBranchReport);
        state.dispatch(LabAction::CancelCheckpointBranch);
        state.maybe_refresh();
        assert_eq!(
            observed.lock().unwrap().len(),
            reads,
            "stopped work is not silently resumed or reported completed"
        );
        assert!(state.latest_branch_creation.is_none());
        assert!(
            state.branch_draft.is_none(),
            "catalog receipts do not invent original treatment choices"
        );
        assert!(state.branch_report.is_none());

        let original = state.branch.clone().unwrap();
        let mut regressed = original.clone();
        regressed.status = "running".into();
        deliver(
            &mut state,
            LabWorkflowRequest::GetCheckpointBranch {
                branch_id: original.branch_id.clone(),
            },
            LabWorkflowResponse::CheckpointBranch(regressed),
        );
        assert_eq!(
            state.branch.as_ref(),
            Some(&original),
            "terminal receipts cannot regress to live work"
        );
        let mut changed = original.clone();
        changed.world_digest = "f".repeat(16);
        deliver(
            &mut state,
            LabWorkflowRequest::GetCheckpointBranch {
                branch_id: original.branch_id.clone(),
            },
            LabWorkflowResponse::CheckpointBranch(changed),
        );
        assert_eq!(
            state.branch.as_ref(),
            Some(&original),
            "a study cannot change its saved source"
        );
    }

    #[test]
    fn saved_study_reports_bind_terminal_values_and_artifacts_without_inventing_replication() {
        let draft = branch_test_draft();
        let receipt = branch_test_receipt(&draft, "completed");
        let report = branch_test_report();
        assert!(branch_report_matches_receipt(&report, &receipt));
        let lines = branch_report_lines(&report);
        assert!(lines.len() <= 48);
        let rendered = lines.join("\n");
        assert!(rendered.contains(&u64::MAX.to_string()));
        assert!(rendered.contains("descriptive outcomes"));
        assert!(
            rendered
                .contains("-1 agents; food +4.000 food energy units; energy -3.000 energy units")
        );
        assert!(rendered.contains("First observed divergence: tick 43"));

        for mismatch in 0..19 {
            let mut state = LabWorkflows::default();
            state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
            state.checkpoint_view = LabCheckpointView::BranchDetail;
            state.selected_branch = Some(receipt.branch_id.clone());
            state.branch = Some(receipt.clone());
            state.branch_report = Some(report.clone());
            state.latest_branch_creation = Some(LabBranchCreation {
                request_id: "created-study-request".into(),
                session_id: HostSessionId::new(1),
                draft: draft.clone(),
                state: LabBranchCreationState::Created {
                    branch_id: receipt.branch_id.clone(),
                },
            });
            let mut changed = report.clone();
            match mismatch {
                0 => changed.branch_id = "different-study".into(),
                1 => changed.artifact_id = "different-report".into(),
                2 => changed.source_world_digest = "d".repeat(16),
                3 => changed.control.tick -= 1,
                4 => changed.control.total_energy = f64::NAN,
                5 => changed.treatment.as_mut().unwrap().total_food = f64::INFINITY,
                6 => changed.source_byte_size += 1,
                7 => changed.report_byte_size = LAB_MAX_BRANCH_REPORT_BYTES as u64 + 1,
                8 => changed.report_checksum_sha256 = "a".repeat(16),
                9 => changed.treatment = None,
                10 => changed.control.command_applied_tick = Some(changed.source_tick),
                11 => changed.treatment.as_mut().unwrap().average_health = None,
                12 => changed.treatment.as_mut().unwrap().recovery_ratio = Some(2.0),
                13 => {
                    changed.treatment.as_mut().unwrap().extinction_tick = Some(changed.source_tick);
                }
                14 => {
                    changed
                        .treatment
                        .as_mut()
                        .unwrap()
                        .first_divergence
                        .as_mut()
                        .unwrap()
                        .tick = changed.source_tick;
                }
                15 => {
                    changed
                        .treatment
                        .as_mut()
                        .unwrap()
                        .first_divergence
                        .as_mut()
                        .unwrap()
                        .branch_digest = "d".repeat(16);
                }
                16 => {
                    changed
                        .treatment
                        .as_mut()
                        .unwrap()
                        .first_divergence
                        .as_mut()
                        .unwrap()
                        .details = "x".repeat(2049);
                }
                17 => changed.treatment.as_mut().unwrap().first_divergence = None,
                18 => changed.treatment.as_mut().unwrap().baseline_tick += 1,
                _ => unreachable!(),
            }
            deliver(
                &mut state,
                LabWorkflowRequest::GetCheckpointBranchReport {
                    branch_id: receipt.branch_id.clone(),
                },
                LabWorkflowResponse::CheckpointBranchReport(Box::new(changed)),
            );
            assert!(
                state.branch_report.is_none(),
                "malformed report {mismatch} must clear the previous preview"
            );
        }
    }

    #[test]
    fn saved_study_delayed_reports_use_the_actual_intervention_baseline_and_receipt() {
        let mut draft = branch_test_draft();
        draft.intervention_delay_ticks = draft.ticks - 1;
        let receipt = branch_test_receipt(&draft, "completed");
        let due = receipt.intervention_tick.unwrap();
        let mut report = branch_test_report();
        let treatment = report.treatment.as_mut().unwrap();
        treatment.command_applied_tick = Some(due);
        treatment.baseline_tick = due;
        treatment.baseline_population = 4;
        treatment.recovery_ratio = Some(0.5);
        treatment.recovery.threshold_population = 4;
        let divergence = treatment.first_divergence.as_mut().unwrap();
        divergence.tick = due + 1;
        divergence.command_applied_tick = due;
        assert!(branch_report_matches_receipt(&report, &receipt));
        let lines = branch_report_lines(&report).join("\n");
        assert!(lines.contains(&format!("Treatment population baseline at tick {due}: 4")));
        assert!(lines.contains("Treatment final/baseline population ratio: 0.500"));
        assert!(lines.contains(&format!(
            "Treatment applied at completed tick {due}, after 10 future ticks"
        )));

        // A cold catalog consumer has no local draft. The retained admission
        // still owns the timing; a report cannot quietly move it to another tick.
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
        state.checkpoint_view = LabCheckpointView::BranchDetail;
        state.selected_branch = Some(receipt.branch_id.clone());
        state.branch = Some(receipt.clone());
        let request = LabWorkflowRequest::GetCheckpointBranchReport {
            branch_id: receipt.branch_id.clone(),
        };
        deliver(
            &mut state,
            request.clone(),
            LabWorkflowResponse::CheckpointBranchReport(Box::new(report.clone())),
        );
        assert_eq!(state.branch_report.as_ref(), Some(&report));
        for mismatch in 0..6 {
            let mut changed = report.clone();
            let treatment = changed.treatment.as_mut().unwrap();
            match mismatch {
                0 => treatment.command_applied_tick = Some(due - 1),
                1 => treatment.baseline_tick = changed.source_tick,
                2 => treatment.first_divergence.as_mut().unwrap().tick = due,
                3 => {
                    treatment
                        .first_divergence
                        .as_mut()
                        .unwrap()
                        .command_applied_tick = due - 1;
                }
                4 => {
                    treatment.minimum_population = 0;
                    treatment.extinction_tick = Some(due - 1);
                }
                5 => changed.treatment = None,
                _ => unreachable!(),
            }
            assert!(
                !branch_report_matches_receipt(&changed, &receipt),
                "mismatch {mismatch}"
            );
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::CheckpointBranchReport(Box::new(changed)),
            );
            assert!(state.branch_report.is_none());
        }
        let mut changed_receipt = receipt.clone();
        changed_receipt.intervention_tick = Some(due - 1);
        assert!(!branch_transition_is_valid(&receipt, &changed_receipt));
        for tick in [receipt.source_tick - 1, receipt.target_tick, u64::MAX] {
            changed_receipt.intervention_tick = Some(tick);
            assert!(!branch_is_bounded(&changed_receipt));
        }
    }

    #[test]
    fn saved_study_reports_preserve_historical_and_empty_population_evidence() {
        let receipt = branch_test_receipt(&branch_test_draft(), "completed");
        let report = branch_test_report();
        let mut historical = report.clone();
        let divergence = historical
            .treatment
            .as_mut()
            .unwrap()
            .first_divergence
            .as_mut()
            .unwrap();
        divergence.stage = "hydrology".into();
        divergence.control_digest = "absent".into();
        assert!(
            branch_report_matches_receipt(&historical, &receipt),
            "actual lane evidence is not always a hexadecimal digest"
        );
        historical.treatment.as_mut().unwrap().final_digest =
            historical.control.final_digest.clone();
        assert!(
            branch_report_matches_receipt(&historical, &receipt),
            "matching terminal digests do not erase an earlier observed divergence"
        );
        let mut extinct = report;
        let treatment = extinct.treatment.as_mut().unwrap();
        treatment.population = 0;
        treatment.minimum_population = 0;
        treatment.extinction_tick = Some(extinct.target_tick);
        treatment.total_energy = 0.0;
        treatment.average_health = None;
        treatment.recovery_ratio = Some(0.0);
        let difference = treatment.population_difference.as_mut().unwrap();
        difference.integrated_deficit = 3.0;
        difference.normalized_difference = 3.0 / 36.0;
        difference.terminal_gap = 1.0;
        assert!(branch_report_matches_receipt(&extinct, &receipt));
        assert!(
            branch_report_lines(&extinct)
                .iter()
                .any(|line| line.contains("unavailable (no living agents)"))
        );
        let mut empty_source = extinct;
        empty_source.control.population = 0;
        empty_source.control.minimum_population = 0;
        empty_source.control.baseline_population = 0;
        empty_source.control.extinction_tick = Some(empty_source.source_tick);
        empty_source.control.average_health = None;
        empty_source.control.total_energy = 0.0;
        empty_source.control.recovery_ratio = None;
        empty_source.control.recovery = LabBranchRecovery {
            trough_tick: empty_source.source_tick,
            threshold_population: 1,
            recovered_at_end: false,
            ticks_from_trough: None,
        };
        let treatment = empty_source.treatment.as_mut().unwrap();
        treatment.baseline_population = 0;
        treatment.recovery_ratio = None;
        treatment.extinction_tick = Some(empty_source.source_tick);
        treatment.recovery = empty_source.control.recovery.clone();
        treatment.population_difference = Some(LabBranchPopulationDifference {
            integrated_deficit: 0.0,
            normalized_difference: 0.0,
            terminal_gap: 0.0,
            residual_deficit_fraction: 0.0,
            exceeds_five_percent: false,
        });
        assert!(branch_report_matches_receipt(&empty_source, &receipt));
        assert!(
            branch_report_lines(&empty_source)
                .iter()
                .any(|line| line.contains("unavailable (empty baseline population)"))
        );
    }

    #[test]
    fn retained_study_catalog_refuses_duplicate_rows_and_stale_report_reads() {
        let receipt = branch_test_receipt(&branch_test_draft(), "completed");
        let mut catalog = LabWorkflows::default();
        catalog.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
        catalog.checkpoint_view = LabCheckpointView::BranchCatalog;
        for items in [
            vec![receipt.clone(), receipt.clone()],
            vec![receipt.clone(); LAB_PAGE_SIZE + 1],
        ] {
            let total = items.len();
            deliver(
                &mut catalog,
                LabWorkflowRequest::ListCheckpointBranches { cursor: None },
                LabWorkflowResponse::CheckpointBranches(LabCheckpointBranchPage {
                    items,
                    total,
                    offset: 0,
                    next_cursor: None,
                }),
            );
            assert!(catalog.checkpoint_branches.is_none());
        }

        for change in 0..3 {
            let mut state = LabWorkflows::default();
            let session = HostSessionId::new(1);
            state.synchronize(session, LabPanel::Checkpoints);
            state.checkpoint_view = LabCheckpointView::BranchDetail;
            state.selected_branch = Some(receipt.branch_id.clone());
            state.branch = Some(receipt.clone());
            let mut other = receipt.clone();
            other.branch_id = "other-retained-study".into();
            state.checkpoint_branches = Some(LabCheckpointBranchPage {
                items: vec![receipt.clone(), other],
                total: 2,
                offset: 0,
                next_cursor: None,
            });
            let (send, result) = std::sync::mpsc::sync_channel(1);
            state.generation += 1;
            state.job = Some(LabJob {
                request: LabWorkflowRequest::GetCheckpointBranchReport {
                    branch_id: receipt.branch_id.clone(),
                },
                generation: state.generation,
                context: state.context,
                session,
                result,
            });
            match change {
                0 => state.dispatch(LabAction::CheckpointBranchesPage(None)),
                1 => state.dispatch(LabAction::SelectCheckpointBranch(
                    "other-retained-study".into(),
                )),
                2 => {
                    state.synchronize(HostSessionId::new(2), LabPanel::Checkpoints);
                    state.synchronize(session, LabPanel::Checkpoints);
                }
                _ => unreachable!(),
            }
            assert!(state.is_busy());
            assert!(
                send.send(Ok(LabWorkflowResponse::CheckpointBranchReport(Box::new(
                    branch_test_report()
                ))))
                .is_ok()
            );
            assert!(state.poll().is_none());
            assert!(!state.is_busy());
            assert!(
                state.branch_report.is_none(),
                "late report {change} must not appear under a different selection or source"
            );
        }
    }

    fn composer_test_capabilities() -> LabExperimentCapabilities {
        LabExperimentCapabilities {
            families: vec!["mlp.baseline".into(), "dwraon.baseline".into()],
            treatment_parameters: [
                (LabExperimentParameter::FoodGrowth, 0.05_f32),
                (LabExperimentParameter::Metabolism, 0.0002_f32),
                (LabExperimentParameter::MovementCost, 0.005_f32),
            ]
            .into_iter()
            .map(|(parameter, baseline)| LabExperimentParameterCapability {
                parameter,
                baseline_value: f64::from(baseline),
                min_value: 0.0,
                max_value: 1.0,
            })
            .collect(),
            max_seed_count: LAB_MAX_EXPERIMENT_SEEDS,
            max_ticks_per_run: 1000,
            max_total_ticks: 100_000,
            launch_description: "Fresh runner defaults; sequential independent worlds.".into(),
        }
    }

    fn composer_test_response(request: &LabWorkflowRequest) -> LabWorkflowResponse {
        let LabWorkflowRequest::CreateExperiment {
            request_id,
            session_id,
            draft,
        } = request
        else {
            panic!("expected creation request");
        };
        LabWorkflowResponse::ExperimentCreated {
            request_id: request_id.clone(),
            session_id: *session_id,
            experiment: LabExperiment {
                summary: LabExperimentSummary {
                    experiment_id: request_id.clone(),
                    status: "pending".into(),
                    total_runs: draft.seed_count * 2,
                    completed_runs: 0,
                    failed_runs: 0,
                },
                plan_digest: "admitted-plan".into(),
                generation: 1,
                variants: [
                    ("baseline", &draft.baseline_family),
                    ("challenger", &draft.challenger_family),
                ]
                .into_iter()
                .map(|(id, family)| LabVariantProgress {
                    variant_id: id.into(),
                    brain_family: family.clone(),
                    total_runs: draft.seed_count,
                    completed_runs: 0,
                    failed_runs: 0,
                    running_runs: 0,
                })
                .collect(),
                error_reason: None,
            },
        }
    }

    fn open_test_composer(submit: LabWorkflowSubmit) -> LabWorkflows {
        let mut state = LabWorkflows {
            submit: Some(submit),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.dispatch(LabAction::NewExperiment);
        drain_worker(&mut state);
        assert!(state.experiment_capabilities.is_some());
        assert!(state.latest_experiment_creation.is_none());
        state
    }

    #[test]
    fn experiment_draft_refuses_seed_wrap_and_total_work_before_submission() {
        let capabilities = composer_test_capabilities();
        let mut draft = LabExperimentDraft {
            baseline_family: "mlp.baseline".into(),
            challenger_family: "dwraon.baseline".into(),
            ..LabExperimentDraft::default()
        };
        assert_eq!(draft.seeds().unwrap(), vec![42, 43, 44]);
        draft.validate(&capabilities).unwrap();
        let mut exact_work = capabilities.clone();
        exact_work.max_total_ticks = 600;
        draft.validate(&exact_work).unwrap();
        exact_work.max_total_ticks -= 1;
        assert!(draft.validate(&exact_work).is_err());

        draft.first_seed = u64::MAX - 1;
        draft.seed_count = 2;
        assert_eq!(draft.seeds().unwrap(), vec![u64::MAX - 1, u64::MAX]);
        draft.validate(&capabilities).unwrap();
        draft.seed_count = 3;
        assert!(draft.seeds().is_err());
        assert!(draft.validate(&capabilities).is_err());
        draft.seed_count = usize::MAX;
        assert!(
            draft.seeds().is_err(),
            "reject before allocating from the count"
        );
        draft.seed_count = 0;
        assert!(draft.seeds().is_err());

        draft.first_seed = 42;
        draft.seed_count = LAB_MAX_EXPERIMENT_SEEDS;
        draft.ticks_per_run = u64::MAX;
        let mut overflowing_work = capabilities.clone();
        overflowing_work.max_ticks_per_run = u64::MAX;
        overflowing_work.max_total_ticks = u64::MAX;
        assert!(
            draft
                .validate(&overflowing_work)
                .unwrap_err()
                .contains("overflows")
        );
        draft.seed_count = 1;
        draft.ticks_per_run = 100;
        draft.challenger_family = draft.baseline_family.clone();
        assert!(draft.validate(&capabilities).is_err());
        draft.challenger_family = "unavailable.family".into();
        assert!(draft.validate(&capabilities).is_err());
    }

    #[test]
    fn ecological_capabilities_refuse_unbounded_or_inexact_scientific_values() {
        let keys: std::collections::BTreeSet<_> = LabExperimentParameter::ALL
            .into_iter()
            .map(LabExperimentParameter::key)
            .collect();
        assert_eq!(keys.len(), 3);
        assert!(keys.contains("food_growth_rate"));
        assert!(keys.contains("metabolism_drain"));
        assert!(keys.contains("movement_drain"));
        for case in 0..14 {
            let mut capabilities = composer_test_capabilities();
            match case {
                0 => capabilities.treatment_parameters[1] = capabilities.treatment_parameters[0],
                1 => capabilities
                    .treatment_parameters
                    .push(capabilities.treatment_parameters[0]),
                2 => capabilities.treatment_parameters[0].baseline_value = f64::NAN,
                3 => capabilities.treatment_parameters[0].baseline_value = f64::INFINITY,
                4 => capabilities.treatment_parameters[0].min_value = f64::NAN,
                5 => capabilities.treatment_parameters[0].max_value = f64::INFINITY,
                6 => capabilities.treatment_parameters[0].min_value = -1.0,
                7 => capabilities.treatment_parameters[0].min_value = 2.0,
                8 => capabilities.treatment_parameters[0].min_value = 0.1,
                9 => capabilities.treatment_parameters[0].max_value = 0.01,
                10 => capabilities.treatment_parameters[0].baseline_value = 0.05_f64,
                11 => capabilities.treatment_parameters[0].baseline_value = f64::MAX,
                12 => capabilities.treatment_parameters[0].max_value = f64::from(f32::MAX) * 2.0,
                13 => capabilities.treatment_parameters[0].baseline_value = -0.0,
                _ => unreachable!(),
            }
            assert!(
                capabilities.validate().is_err(),
                "capability mutation {case}"
            );
        }
        let mut unsupported = composer_test_capabilities();
        unsupported.treatment_parameters.clear();
        unsupported.validate().unwrap();
    }

    #[test]
    fn ecological_treatment_uses_canonical_values_and_refuses_confounded_or_unobserved_changes() {
        let capabilities = composer_test_capabilities();
        let treatment = LabExperimentTreatment {
            parameter: LabExperimentParameter::FoodGrowth,
            baseline_value: capabilities.treatment_parameters[0].baseline_value,
            scale_percent: 150,
            at_tick: 99,
        };
        assert_eq!(
            treatment.value().unwrap().to_bits(),
            f64::from(0.075_f32).to_bits()
        );
        let mut draft = LabExperimentDraft {
            baseline_family: "mlp.baseline".into(),
            challenger_family: "mlp.baseline".into(),
            treatment: Some(treatment),
            ..LabExperimentDraft::default()
        };
        draft.validate(&capabilities).unwrap();
        assert_eq!(draft.design(), LabExperimentDesign::EcologicalTreatment);
        assert!(draft.question_lines().len() <= 5);
        assert!(
            draft
                .question_lines()
                .join(" ")
                .contains("completed tick 99")
        );

        for boundary in [100, u64::MAX] {
            draft.treatment.as_mut().unwrap().at_tick = boundary;
            assert!(
                draft.validate(&capabilities).is_err(),
                "boundary {boundary}"
            );
        }
        draft.treatment = Some(treatment);
        draft.challenger_family = "dwraon.baseline".into();
        assert!(
            draft.validate(&capabilities).is_err(),
            "do not change two scientific factors"
        );
        draft.challenger_family = draft.baseline_family.clone();
        draft.treatment = None;
        assert!(
            draft.validate(&capabilities).is_err(),
            "identical families need an explicit treatment design"
        );
    }

    #[test]
    fn ecological_treatment_checks_value_limits_and_exact_baseline() {
        let capabilities = composer_test_capabilities();
        let mut treatment = LabExperimentTreatment {
            parameter: LabExperimentParameter::FoodGrowth,
            baseline_value: capabilities.treatment_parameters[0].baseline_value,
            scale_percent: 100,
            at_tick: 99,
        };
        let mut draft = LabExperimentDraft {
            baseline_family: "mlp.baseline".into(),
            challenger_family: "mlp.baseline".into(),
            treatment: Some(treatment),
            ..LabExperimentDraft::default()
        };
        draft.validate(&capabilities).unwrap();
        assert_eq!(
            treatment.value().unwrap().to_bits(),
            treatment.baseline_value.to_bits()
        );
        assert!(
            draft
                .question_lines()
                .join(" ")
                .contains("Unchanged-value control")
        );
        treatment.scale_percent = LAB_MAX_TREATMENT_PERCENT + 1;
        assert!(treatment.value().is_err());
        draft.treatment = Some(treatment);
        assert!(draft.validate(&capabilities).is_err());

        treatment.scale_percent = LAB_MAX_TREATMENT_PERCENT;
        draft.treatment = Some(treatment);
        draft.validate(&capabilities).unwrap();
        let mut bounded = capabilities.clone();
        bounded.treatment_parameters[0].max_value = 0.1;
        assert!(
            draft.validate(&bounded).is_err(),
            "application limit still binds below400%"
        );
        treatment.scale_percent = 0;
        draft.treatment = Some(treatment);
        bounded.treatment_parameters[0].min_value = 0.01;
        assert!(
            draft.validate(&bounded).is_err(),
            "zero scale cannot bypass a positive minimum"
        );

        treatment.scale_percent = 100;
        treatment.baseline_value = f64::from_bits(treatment.baseline_value.to_bits() + 1);
        draft.treatment = Some(treatment);
        assert!(
            draft.validate(&capabilities).is_err(),
            "a changed baseline is refused even when its f32 rounding matches"
        );
        for baseline in [f64::NAN, f64::INFINITY, -1.0, -0.0, f64::MAX] {
            treatment.baseline_value = baseline;
            assert!(treatment.value().is_err());
        }
        treatment.baseline_value = f64::from(f32::MAX);
        treatment.scale_percent = LAB_MAX_TREATMENT_PERCENT;
        assert!(
            treatment.value().is_err(),
            "finite f64 arithmetic may overflow f32"
        );
        treatment.baseline_value = 0.0;
        assert_eq!(treatment.value().unwrap().to_bits(), 0.0_f64.to_bits());
        draft.treatment = Some(treatment);
        let mut zero_baseline = capabilities;
        zero_baseline.treatment_parameters[0].baseline_value = 0.0;
        draft.validate(&zero_baseline).unwrap();
        assert!(
            draft
                .question_lines()
                .join(" ")
                .contains("Unchanged-value control")
        );
    }

    #[test]
    fn ecological_draft_actions_keep_one_factor_and_never_submit_implicitly() {
        let mut state = open_test_composer(Arc::new(|request| {
            assert_eq!(request, LabWorkflowRequest::ExperimentCapabilities);
            Ok(LabWorkflowResponse::ExperimentCapabilities(
                composer_test_capabilities(),
            ))
        }));
        let original = state.experiment_draft.clone();
        state.dispatch(LabAction::ExperimentDesign(
            LabExperimentDesign::EcologicalTreatment,
        ));
        assert_eq!(
            state.experiment_draft.baseline_family,
            original.baseline_family
        );
        assert_eq!(
            state.experiment_draft.challenger_family,
            original.baseline_family
        );
        let treatment = state.experiment_draft.treatment.unwrap();
        assert_eq!(treatment.parameter, LabExperimentParameter::FoodGrowth);
        assert_eq!(treatment.scale_percent, 0);
        assert_eq!(treatment.at_tick, 0);
        state.dispatch(LabAction::TreatmentPercent(175));
        state.dispatch(LabAction::TreatmentTick(10));
        state.dispatch(LabAction::TreatmentParameter(
            LabExperimentParameter::MovementCost,
        ));
        let treatment = state.experiment_draft.treatment.unwrap();
        assert_eq!(treatment.parameter, LabExperimentParameter::MovementCost);
        assert_eq!(
            treatment.baseline_value.to_bits(),
            f64::from(0.005_f32).to_bits()
        );
        assert_eq!(treatment.scale_percent, 175);
        assert_eq!(treatment.at_tick, 10);
        state.dispatch(LabAction::DraftBaseline("dwraon.baseline".into()));
        let single_factor = state.experiment_draft.clone();
        assert_eq!(single_factor.baseline_family, "dwraon.baseline");
        assert_eq!(single_factor.challenger_family, "dwraon.baseline");
        state.dispatch(LabAction::DraftChallenger("mlp.baseline".into()));
        assert_eq!(state.experiment_draft, single_factor);
        state.dispatch(LabAction::ExperimentDesign(
            LabExperimentDesign::EcologicalTreatment,
        ));
        assert_eq!(
            state.experiment_draft, single_factor,
            "reselecting a mode does not reset its choices"
        );
        state.dispatch(LabAction::TreatmentPercent(u16::MAX));
        assert!(!state.can_create_experiment());
        assert_eq!(
            state.experiment_draft.treatment.unwrap().scale_percent,
            u16::MAX
        );
        state.dispatch(LabAction::TreatmentPercent(175));
        state.dispatch(LabAction::TreatmentTick(100));
        assert!(!state.can_create_experiment());
        state.dispatch(LabAction::TreatmentTick(10));
        assert!(state.can_create_experiment());

        state.dispatch(LabAction::ExperimentDesign(
            LabExperimentDesign::BrainFamilies,
        ));
        assert!(state.experiment_draft.treatment.is_none());
        assert_ne!(
            state.experiment_draft.baseline_family,
            state.experiment_draft.challenger_family
        );
        assert_eq!(state.experiment_draft.baseline_family, "dwraon.baseline");
        assert_eq!(state.experiment_draft.first_seed, original.first_seed);
        assert_eq!(state.experiment_draft.seed_count, original.seed_count);
        assert_eq!(state.experiment_draft.ticks_per_run, original.ticks_per_run);
        let families = state.experiment_draft.clone();
        state.dispatch(LabAction::TreatmentParameter(
            LabExperimentParameter::Metabolism,
        ));
        state.dispatch(LabAction::TreatmentPercent(0));
        state.dispatch(LabAction::TreatmentTick(0));
        assert_eq!(state.experiment_draft, families);
        let mut capabilities = composer_test_capabilities();
        capabilities.treatment_parameters.clear();
        assert!(state.accept_experiment_capabilities(capabilities));
        state.dispatch(LabAction::ExperimentDesign(
            LabExperimentDesign::EcologicalTreatment,
        ));
        assert_eq!(state.experiment_draft, families);
        assert!(state.latest_experiment_creation.is_none());
        assert!(!state.is_busy());
    }

    #[test]
    fn composer_refuses_unbounded_capabilities_and_never_clamps_its_disclosed_defaults() {
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.composing_experiment = true;
        for case in 0..10 {
            let mut capabilities = composer_test_capabilities();
            match case {
                0 => capabilities.families = vec!["same".into(); 2],
                1 => {
                    capabilities.families = (0..=LAB_MAX_EXPERIMENT_FAMILIES)
                        .map(|index| format!("family{index}"))
                        .collect();
                }
                2 => capabilities.families[0] = "x".repeat(129),
                3 => capabilities.families[0] = "invalid family".into(),
                4 => capabilities.max_seed_count = usize::MAX,
                5 => capabilities.max_seed_count = 0,
                6 => capabilities.max_ticks_per_run = 0,
                7 => capabilities.max_total_ticks = 0,
                8 => capabilities.launch_description = "x".repeat(2049),
                9 => capabilities.launch_description = "invalid\nmultiline".into(),
                _ => unreachable!(),
            }
            assert!(capabilities.validate().is_err(), "case {case}");
            assert!(
                !state.accept_experiment_capabilities(capabilities),
                "case {case}"
            );
            assert!(state.experiment_capabilities.is_none());
        }
        let mut capabilities = composer_test_capabilities();
        capabilities.families.insert(0, "assembly.baseline".into());
        capabilities.max_seed_count = 1;
        capabilities.max_ticks_per_run = 1;
        capabilities.max_total_ticks = 2;
        assert!(state.accept_experiment_capabilities(capabilities));
        assert_eq!(state.experiment_draft.baseline_family, "mlp.baseline");
        assert_eq!(state.experiment_draft.challenger_family, "dwraon.baseline");
        assert_eq!(state.experiment_draft.first_seed, 42);
        assert_eq!(state.experiment_draft.seed_count, 3);
        assert_eq!(state.experiment_draft.ticks_per_run, 100);
        assert!(
            state
                .experiment_draft
                .validate(state.experiment_capabilities.as_ref().unwrap())
                .is_err()
        );
        assert!(state.latest_experiment_creation.is_none());
        assert!(
            !state.is_busy(),
            "capability observation starts no experiment"
        );
    }

    #[test]
    fn experiment_identity_leaves_room_for_the_full_width_run_seed() {
        let identity = next_checkpoint_request(HostSessionId::new(u64::MAX)).unwrap();
        assert!(experiment_request_identity_is_valid(&identity));
        assert!(format!("{identity}-challenger-seed{}", u64::MAX).len() <= 128);
        assert!(experiment_request_identity_is_valid(&"x".repeat(92)));
        for invalid in [
            String::new(),
            ".".into(),
            "contains..traversal".into(),
            " leading".into(),
            "trailing ".into(),
            "a/b".into(),
            "a\\b".into(),
            "x".repeat(93),
        ] {
            assert!(
                !experiment_request_identity_is_valid(&invalid),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn experiment_creation_retries_frozen_inputs_after_an_unconfirmed_admission() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let observed_requests = Arc::clone(&requests);
        let mut state = open_test_composer(Arc::new(move |request| {
            if request == LabWorkflowRequest::ExperimentCapabilities {
                return Ok(LabWorkflowResponse::ExperimentCapabilities(
                    composer_test_capabilities(),
                ));
            }
            let mut requests = observed_requests.lock().unwrap();
            requests.push(request.clone());
            if requests.len() == 1 {
                Err("admission receipt was lost".into())
            } else {
                Ok(composer_test_response(&request))
            }
        }));
        assert!(requests.lock().unwrap().is_empty(), "opening is read-only");
        state.dispatch(LabAction::ExperimentDesign(
            LabExperimentDesign::EcologicalTreatment,
        ));
        state.dispatch(LabAction::TreatmentParameter(
            LabExperimentParameter::Metabolism,
        ));
        state.dispatch(LabAction::TreatmentPercent(250));
        state.dispatch(LabAction::FirstSeed(u64::MAX - 1));
        state.dispatch(LabAction::SeedCount(2));
        state.dispatch(LabAction::TicksPerRun(1));
        assert!(state.can_create_experiment());
        state.dispatch(LabAction::CreateExperiment);
        drain_worker(&mut state);
        let frozen = state.latest_experiment_creation.clone().unwrap();
        assert!(state.will_retry_experiment_creation());
        assert!(!state.can_edit_experiment_draft());
        for edit in [
            LabAction::FirstSeed(99),
            LabAction::SeedCount(1),
            LabAction::TicksPerRun(500),
            LabAction::DraftBaseline("dwraon.baseline".into()),
            LabAction::DraftChallenger("mlp.baseline".into()),
            LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
            LabAction::TreatmentParameter(LabExperimentParameter::FoodGrowth),
            LabAction::TreatmentPercent(0),
            LabAction::TreatmentTick(1),
        ] {
            state.dispatch(edit);
            assert_eq!(state.experiment_draft, frozen.draft);
        }
        let mut changed_capabilities = composer_test_capabilities();
        changed_capabilities.treatment_parameters[1].baseline_value = f64::from(0.0003_f32);
        assert!(state.accept_experiment_capabilities(changed_capabilities));
        assert_eq!(state.experiment_draft, frozen.draft);
        assert!(
            !state.can_create_experiment(),
            "a changed runner baseline must not rewrite an exact retry"
        );
        state.dispatch(LabAction::NewExperiment);
        drain_worker(&mut state);
        assert_eq!(state.experiment_draft, frozen.draft);
        state.dispatch(LabAction::CreateExperiment);
        drain_worker(&mut state);
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0], requests[1]);
        assert!(!state.composing_experiment);
        assert_eq!(state.selected_experiment.as_ref(), Some(&frozen.request_id));
        assert_eq!(state.batch.as_ref().unwrap().summary.status, "pending");
        assert_eq!(state.batch.as_ref().unwrap().summary.total_runs, 4);
        assert!(matches!(
            state.latest_experiment_creation.as_ref().unwrap().state,
            LabExperimentCreationState::Created { .. }
        ));
    }

    #[test]
    fn unconfirmed_creation_survives_source_switches_until_exact_retry_or_explicit_abandon() {
        for abandon_on_other_source in [false, true] {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let observed_requests = Arc::clone(&requests);
            let mut state = open_test_composer(Arc::new(move |request| {
                if request == LabWorkflowRequest::ExperimentCapabilities {
                    return Ok(LabWorkflowResponse::ExperimentCapabilities(
                        composer_test_capabilities(),
                    ));
                }
                let mut requests = observed_requests.lock().unwrap();
                requests.push(request.clone());
                if requests.len() == 1 {
                    Err("response unavailable after submission".into())
                } else {
                    Ok(composer_test_response(&request))
                }
            }));
            state.dispatch(LabAction::ExperimentDesign(
                LabExperimentDesign::EcologicalTreatment,
            ));
            state.dispatch(LabAction::TreatmentParameter(
                LabExperimentParameter::MovementCost,
            ));
            state.dispatch(LabAction::TreatmentPercent(350));
            state.dispatch(LabAction::TreatmentTick(17));
            state.dispatch(LabAction::FirstSeed(137));
            state.dispatch(LabAction::SeedCount(8));
            state.dispatch(LabAction::CreateExperiment);
            drain_worker(&mut state);
            let frozen = state.latest_experiment_creation.clone().unwrap();

            state.synchronize(HostSessionId::new(2), LabPanel::Experiments);
            state.dispatch(LabAction::NewExperiment);
            drain_worker(&mut state);
            assert_eq!(state.experiment_draft, frozen.draft);
            assert_eq!(
                state
                    .latest_experiment_creation
                    .as_ref()
                    .unwrap()
                    .request_id,
                frozen.request_id
            );
            assert!(!state.will_retry_experiment_creation());
            assert!(!state.can_edit_experiment_draft());
            assert!(!state.can_create_experiment());
            for edit in [
                LabAction::FirstSeed(11),
                LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
                LabAction::TreatmentParameter(LabExperimentParameter::FoodGrowth),
                LabAction::TreatmentPercent(100),
                LabAction::TreatmentTick(0),
                LabAction::DraftBaseline("dwraon.baseline".into()),
            ] {
                state.dispatch(edit);
                assert_eq!(state.experiment_draft, frozen.draft);
            }
            state.dispatch(LabAction::CreateExperiment);
            assert_eq!(requests.lock().unwrap().len(), 1);
            assert_eq!(state.experiment_draft, frozen.draft);

            if abandon_on_other_source {
                assert!(state.can_abandon_experiment_request());
                state.dispatch(LabAction::AbandonExperimentRequest);
                assert!(
                    state
                        .notice
                        .as_deref()
                        .unwrap()
                        .contains("may already exist")
                );
                assert!(state.latest_experiment_creation.is_none());
                assert!(state.can_edit_experiment_draft());
                state.dispatch(LabAction::FirstSeed(11));
            } else {
                state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
                state.dispatch(LabAction::NewExperiment);
                drain_worker(&mut state);
                assert_eq!(state.experiment_draft, frozen.draft);
                assert!(state.will_retry_experiment_creation());
            }
            state.dispatch(LabAction::CreateExperiment);
            drain_worker(&mut state);
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            if abandon_on_other_source {
                assert_ne!(requests[0], requests[1]);
                assert_ne!(state.selected_experiment.as_ref(), Some(&frozen.request_id));
            } else {
                assert_eq!(requests[0], requests[1]);
                assert_eq!(state.selected_experiment.as_ref(), Some(&frozen.request_id));
            }
        }
    }

    #[test]
    fn creation_context_changes_retain_the_worker_and_discard_late_admission_receipts() {
        for change in 0..5 {
            let calls = Arc::new(AtomicUsize::new(0));
            let observed_calls = Arc::clone(&calls);
            let (started, observed_start) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            let released = Mutex::new(released);
            let mut state = open_test_composer(Arc::new(move |request| {
                if request == LabWorkflowRequest::ExperimentCapabilities {
                    return Ok(LabWorkflowResponse::ExperimentCapabilities(
                        composer_test_capabilities(),
                    ));
                }
                observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
                started.send(request.clone()).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(composer_test_response(&request))
            }));
            state.dispatch(LabAction::ExperimentDesign(
                LabExperimentDesign::EcologicalTreatment,
            ));
            state.dispatch(LabAction::TreatmentPercent(175));
            state.dispatch(LabAction::TreatmentTick(10));
            state.dispatch(LabAction::CreateExperiment);
            let original = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
            let frozen = state.latest_experiment_creation.clone().unwrap();
            for edit in [
                LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
                LabAction::TreatmentParameter(LabExperimentParameter::Metabolism),
                LabAction::TreatmentPercent(100),
                LabAction::TreatmentTick(0),
            ] {
                state.dispatch(edit);
                assert_eq!(state.experiment_draft, frozen.draft);
            }
            match change {
                0 => state.dispatch(LabAction::CancelRequest),
                1 => state.dispatch(LabAction::BackToExperiments),
                2 => state.dispatch(LabAction::NewExperiment),
                3 => state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints),
                4 => state.synchronize(HostSessionId::new(2), LabPanel::Experiments),
                _ => unreachable!(),
            }
            assert!(state.is_busy(), "change {change} must retain the worker");
            assert!(!state.can_abandon_experiment_request());
            state.dispatch(LabAction::AbandonExperimentRequest);
            state.dispatch(LabAction::CreateExperiment);
            assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
            assert_eq!(
                state
                    .latest_experiment_creation
                    .as_ref()
                    .unwrap()
                    .request_id,
                frozen.request_id
            );
            assert_eq!(state.experiment_draft, frozen.draft);
            assert_eq!(state.job.as_ref().unwrap().request, original);
            release.send(()).unwrap();
            drain_worker(&mut state);
            assert!(state.selected_experiment.is_none());
            assert!(matches!(
                state.latest_experiment_creation.as_ref().unwrap().state,
                LabExperimentCreationState::Retryable { .. }
            ));
            assert!(state.can_abandon_experiment_request());
            state.dispatch(LabAction::AbandonExperimentRequest);
            assert!(state.latest_experiment_creation.is_none());
            assert!(
                state
                    .notice
                    .as_deref()
                    .unwrap()
                    .contains("may already exist")
            );
        }
    }

    #[test]
    fn creation_receipts_bind_request_source_and_both_declared_cohorts() {
        for mismatch in 0..8 {
            let mut state = LabWorkflows::default();
            let session = HostSessionId::new(1);
            state.synchronize(session, LabPanel::Experiments);
            state.composing_experiment = true;
            assert!(state.accept_experiment_capabilities(composer_test_capabilities()));
            let request = LabWorkflowRequest::CreateExperiment {
                request_id: "native-comparison".into(),
                session_id: session,
                draft: state.experiment_draft.clone(),
            };
            state.latest_experiment_creation = Some(LabExperimentCreation {
                request_id: "native-comparison".into(),
                session_id: session,
                draft: state.experiment_draft.clone(),
                state: LabExperimentCreationState::Pending,
            });
            let mut response = composer_test_response(&request);
            let LabWorkflowResponse::ExperimentCreated {
                request_id,
                session_id,
                experiment,
            } = &mut response
            else {
                unreachable!();
            };
            match mismatch {
                0 => *request_id = "another-request".into(),
                1 => *session_id = HostSessionId::new(2),
                2 => experiment.summary.experiment_id = "another-experiment".into(),
                3 => experiment.variants[0].brain_family = "assembly.baseline".into(),
                4 => {
                    experiment.summary.total_runs += 2;
                    for variant in &mut experiment.variants {
                        variant.total_runs += 1;
                    }
                }
                5 => experiment.variants[0].variant_id = "another-arm".into(),
                6 => {
                    let _ = experiment.variants.pop();
                }
                7 => experiment.variants.swap(0, 1),
                _ => unreachable!(),
            }
            deliver(&mut state, request, response);
            if mismatch == 7 {
                assert_eq!(
                    state.selected_experiment.as_deref(),
                    Some("native-comparison")
                );
                assert!(
                    !state.composing_experiment,
                    "valid cohort order is immaterial"
                );
                assert_eq!(state.baseline.as_deref(), Some("baseline"));
                assert_eq!(state.challenger.as_deref(), Some("challenger"));
            } else {
                assert!(state.selected_experiment.is_none(), "mismatch {mismatch}");
                assert!(state.composing_experiment);
                assert!(matches!(
                    state.latest_experiment_creation.as_ref().unwrap().state,
                    LabExperimentCreationState::Retryable { .. }
                ));
            }
        }
    }

    fn family_comparison_fixture(
        challengers: usize,
        metrics: &[LabMetric],
        seeds: &[u64],
    ) -> LabComparisonFamily {
        let descriptive = seeds.len() == 1;
        let mut comparisons = Vec::new();
        let challenger_variants = (1..=challengers)
            .map(|index| format!("arm-{index:02}"))
            .collect::<Vec<_>>();
        for challenger in &challenger_variants {
            for metric in metrics {
                let mut row = comparison(challenger);
                row.metric = *metric;
                row.matched_seeds = seeds.to_vec();
                row.mean_difference = f64::from(u32::try_from(comparisons.len() + 1).unwrap());
                row.descriptive_only = descriptive;
                if !descriptive {
                    row.ci_95 = Some((row.mean_difference - 0.5, row.mean_difference + 0.5));
                    row.standardized_effect = Some(1.25);
                    row.p_value = Some(0.5);
                    row.adjusted_p_value = Some(0.5);
                    row.undefined_effect_reason = None;
                    row.underpowered_reason = (seeds.len() < 10).then(|| "small cohort".into());
                }
                comparisons.push(row);
            }
        }
        LabComparisonFamily {
            schema_version: 1,
            experiment_id: "actual-batch".into(),
            baseline_variant: "arm-00".into(),
            challenger_variants,
            metrics: metrics.to_vec(),
            endpoint_tick: 2,
            matched_seeds: seeds.to_vec(),
            plan_digest: "recorded-plan".into(),
            status_generation: 9,
            correction: "benjamini_hochberg".into(),
            alpha: 0.05,
            alternative: "two_sided".into(),
            bootstrap_iterations: 2_000,
            permutation_iterations: 4_000,
            resampling_seed: 0x7453,
            recommended_pairs: 10,
            inference: (!descriptive).then(|| LabComparisonInference {
                p_value_procedure: if seeds.len() <= 12 {
                    "paired_sign_flip_exact"
                } else {
                    "paired_sign_flip_monte_carlo"
                }.into(),
                sign_assignments_evaluated: if seeds.len() <= 12 {
                    1_usize << seeds.len()
                } else {
                    4_000
                },
                confidence_interval_procedure: "percentile_bootstrap".into(),
            }),
            comparisons,
        }
    }

    fn family_comparison_state(variants: usize, seeds: usize) -> LabWorkflows {
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        let mut observed = batch(variants);
        observed.summary.total_runs = variants * seeds;
        observed.summary.completed_runs = variants * seeds;
        for row in &mut observed.variants {
            row.total_runs = seeds;
            row.completed_runs = seeds;
        }
        state.accept_batch(observed);
        state
    }

    #[test]
    fn comparison_family_request_includes_every_other_admitted_arm_without_truncation() {
        let mut state = family_comparison_state(8, 3);
        state.dispatch(LabAction::Baseline("arm-03".into()));
        state.dispatch(LabAction::Metric(LabMetric::TotalFood));
        let LabWorkflowRequest::CompareFamily {
            baseline_variant, challenger_variants, metrics, ..
        } = state.comparison_family_request(false).unwrap() else {
            panic!("the whole-experiment request has its own protocol variant");
        };
        assert_eq!(baseline_variant, "arm-03");
        assert_eq!(challenger_variants, [
            "arm-00", "arm-01", "arm-02", "arm-04", "arm-05", "arm-06", "arm-07",
        ]);
        assert_eq!(metrics, [LabMetric::TotalFood]);
        let complete = state.comparison_family_request(true).unwrap();
        state.dispatch(LabAction::Challenger("arm-07".into()));
        assert_eq!(state.comparison_family_request(true), Some(complete.clone()));
        assert!(matches!(complete,
            LabWorkflowRequest::CompareFamily { metrics, .. } if metrics == LabMetric::ALL
        ));
        for count in [1, 9, LAB_MAX_VARIANTS] {
            let state = family_comparison_state(count, 1);
            assert!(state.comparison_family_request(true).is_none(),
                "{count} arms cannot be silently narrowed to a supported family");
        }
        let mut incomplete = family_comparison_state(3, 3);
        let observed = incomplete.batch.as_mut().unwrap();
        observed.variants[2].completed_runs -= 1;
        observed.summary.completed_runs -= 1;
        assert!(incomplete.comparison_family_request(false).is_none());
        incomplete.dispatch(LabAction::CompareFamily { all_metrics: false });
        assert!(incomplete.notice.as_deref().unwrap().contains("No arms are silently omitted"));
        let mut foreign = family_comparison_state(3, 3);
        foreign.selected_experiment = Some("another-batch".into());
        assert!(foreign.comparison_family_request(true).is_none());
    }

    type FamilyMutation = (&'static str, fn(&mut LabComparisonFamily));

    fn assert_family_mutations_are_refused(mutations: &[FamilyMutation]) {
        let exact = family_comparison_fixture(2, &LabMetric::ALL, &[7, 11, 13]);
        let mut state = family_comparison_state(3, 3);
        let request = state.comparison_family_request(true).unwrap();
        for (reason, mutate) in mutations {
            deliver(&mut state, request.clone(),
                LabWorkflowResponse::ComparisonFamily(exact.clone()));
            assert_eq!(state.comparison_family.as_ref(), Some(&exact));
            let mut changed = exact.clone();
            mutate(&mut changed);
            deliver(&mut state, request.clone(), LabWorkflowResponse::ComparisonFamily(changed));
            assert!(state.comparison_family.is_none(), "accepted {reason}");
            assert_eq!(state.comparison_family_offset, 0);
            assert!(state.notice.as_deref().unwrap().contains("did not match"));
        }
    }

    #[test]
    fn comparison_family_refuses_partial_reordered_or_foreign_evidence() {
        assert_family_mutations_are_refused(&[
            ("missing cell", |f| { f.comparisons.pop(); }),
            ("extra cell", |f| { f.comparisons.push(f.comparisons[0].clone()); }),
            ("reordered cells", |f| f.comparisons.swap(0, 1)),
            ("duplicate cell", |f| f.comparisons[1] = f.comparisons[0].clone()),
            ("dropped challenger", |f| { f.challenger_variants.pop(); }),
            ("reordered challengers", |f| f.challenger_variants.swap(0, 1)),
            ("different endpoint order", |f| f.metrics.swap(0, 1)),
            ("foreign baseline", |f| f.baseline_variant = "arm-02".into()),
            ("foreign experiment", |f| f.experiment_id = "other-batch".into()),
            ("foreign plan", |f| f.plan_digest = "other-plan".into()),
            ("stale generation", |f| f.status_generation -= 1),
            ("row plan", |f| f.comparisons[0].plan_digest = "other-plan".into()),
            ("row generation", |f| f.comparisons[0].status_generation += 1),
            ("different row endpoint", |f| f.comparisons[0].endpoint_tick += 1),
            ("different row seeds", |f| f.comparisons[0].matched_seeds[1] = 12),
            ("duplicate seed", |f| f.matched_seeds[1] = f.matched_seeds[0]),
            ("schema change", |f| f.schema_version += 1),
        ]);
    }

    #[test]
    fn comparison_family_refuses_incomplete_inference_and_invalid_numeric_evidence() {
        assert_family_mutations_are_refused(&[
            ("nonfinite estimate", |f| f.comparisons[0].mean_difference = f64::NAN),
            ("reversed interval", |f| f.comparisons[0].ci_95 = Some((2.0, 1.0))),
            ("infinite effect", |f| f.comparisons[0].standardized_effect = Some(f64::INFINITY)),
            ("missing effect explanation", |f| f.comparisons[0].standardized_effect = None),
            ("missing interval", |f| f.comparisons[0].ci_95 = None),
            ("missing raw p", |f| f.comparisons[0].p_value = None),
            ("missing adjusted p", |f| f.comparisons[0].adjusted_p_value = None),
            ("out-of-range p", |f| f.comparisons[0].p_value = Some(1.01)),
            ("false descriptive flag", |f| f.comparisons[0].descriptive_only = true),
            ("missing procedures", |f| f.inference = None),
            ("wrong assignment count", |f| f.inference.as_mut().unwrap().sign_assignments_evaluated = 4),
            ("wrong interval procedure", |f| f.inference.as_mut().unwrap().confidence_interval_procedure = "unobserved".into()),
            ("wrong correction", |f| f.correction = "none".into()),
            ("invalid alpha", |f| f.alpha = 0.0),
            ("invalid bootstrap budget", |f| f.bootstrap_iterations = 0),
            ("terminal controls in reason", |f| f.comparisons[0].underpowered_reason = Some("\u{1b}[2J".into())),
        ]);
    }

    #[test]
    fn comparison_family_checks_joint_adjustment_and_actual_resampling_procedures() {
        let mut family = family_comparison_fixture(2, &[LabMetric::AliveAgents], &[7, 11, 13]);
        family.comparisons[0].p_value = Some(0.01);
        family.comparisons[0].adjusted_p_value = Some(0.02);
        assert!(comparison_family_is_bounded(&family));
        family.comparisons[0].adjusted_p_value = Some(0.01);
        assert!(!comparison_family_is_bounded(&family),
            "an isolated pair's adjustment is not the joint two-comparison adjustment");
        family.comparisons[0].adjusted_p_value = Some(0.02 + 2.0 * f64::EPSILON);
        assert!(comparison_family_is_bounded(&family));
        family.inference.as_mut().unwrap().p_value_procedure =
            "paired_sign_flip_monte_carlo".into();
        assert!(!comparison_family_is_bounded(&family));

        let seeds = (0..13).collect::<Vec<u64>>();
        let mut monte_carlo = family_comparison_fixture(2, &[LabMetric::AliveAgents], &seeds);
        assert!(comparison_family_is_bounded(&monte_carlo));
        monte_carlo.permutation_iterations += 1;
        assert!(!comparison_family_is_bounded(&monte_carlo));
        monte_carlo.inference.as_mut().unwrap().sign_assignments_evaluated += 1;
        assert!(comparison_family_is_bounded(&monte_carlo));

        let mut descriptive = family_comparison_fixture(2, &[LabMetric::TotalFood], &[u64::MAX]);
        assert!(comparison_family_is_bounded(&descriptive));
        descriptive.comparisons[0].p_value = Some(0.5);
        assert!(!comparison_family_is_bounded(&descriptive));
        descriptive.comparisons[0].p_value = None;
        descriptive.inference = family.inference.clone();
        assert!(!comparison_family_is_bounded(&descriptive));
    }

    #[test]
    fn comparison_family_pages_show_every_cell_without_another_read_or_analysis() {
        let mut state = family_comparison_state(8, 3);
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        state.submit = Some(Arc::new(move |_| {
            observed.fetch_add(1, AtomicOrdering::SeqCst);
            Err("paging must not submit work".into())
        }));
        let family = family_comparison_fixture(7, &LabMetric::ALL, &[7, 11, u64::MAX]);
        let request = state.comparison_family_request(true).unwrap();
        deliver(&mut state, request, LabWorkflowResponse::ComparisonFamily(family.clone()));
        let context = state.context;
        let baseline = state.baseline.clone();
        let challenger = state.challenger.clone();
        let metric = state.metric;
        let mut seen = std::collections::BTreeSet::new();
        for offset in (0..family.comparisons.len()).step_by(COMPARISONS_PER_PAGE) {
            state.dispatch(LabAction::ComparisonFamilyPage(offset));
            let lines = state.comparison_family_lines();
            assert!(lines.len() <= 11 + 4 * COMPARISONS_PER_PAGE);
            assert!(lines.iter().any(|line| line.contains("all 56 comparisons")));
            assert!(lines.iter().any(|line| line.contains(&u64::MAX.to_string())));
            let cells = lines.iter().filter(|line| line.starts_with("arm-")).collect::<Vec<_>>();
            assert_eq!(cells.len(), COMPARISONS_PER_PAGE);
            for cell in cells {
                assert!(seen.insert(cell.clone()), "a page repeated a matrix cell");
            }
            assert_eq!(state.context, context);
            assert!(!state.is_busy());
            assert_eq!(state.comparison_family.as_ref(), Some(&family));
        }
        assert_eq!(seen.len(), family.comparisons.len());
        state.dispatch(LabAction::ComparisonFamilyPage(usize::MAX));
        assert_eq!(state.comparison_family_offset, 48);
        state.dispatch(LabAction::ClearComparisonFamily);
        assert!(state.comparison_family.is_none());
        assert_eq!(state.comparison_family_offset, 0);
        assert_eq!((state.baseline.clone(), state.challenger.clone(), state.metric),
            (baseline, challenger, metric));
        assert_eq!(state.context, context);
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 0);
    }

    #[test]
    fn comparison_family_keeps_same_generation_refresh_but_rejects_changed_scope_or_source() {
        let family = family_comparison_fixture(2, &LabMetric::ALL, &[7, 11, 13]);
        let actions = [
            LabAction::Baseline("arm-01".into()),
            LabAction::Challenger("arm-02".into()),
            LabAction::Metric(LabMetric::TotalFood),
            LabAction::AllExperiments,
            LabAction::CancelRequest,
        ];
        for action in actions {
            let mut state = family_comparison_state(3, 3);
            let request = state.comparison_family_request(true).unwrap();
            deliver(&mut state, request, LabWorkflowResponse::ComparisonFamily(family.clone()));
            state.dispatch(LabAction::ComparisonFamilyPage(COMPARISONS_PER_PAGE));
            let unchanged = state.batch.as_ref().unwrap().clone();
            state.accept_batch(unchanged);
            assert_eq!(state.comparison_family.as_ref(), Some(&family));
            assert_eq!(state.comparison_family_offset, COMPARISONS_PER_PAGE);
            state.dispatch(action);
            assert!(state.comparison_family.is_none());
            assert_eq!(state.comparison_family_offset, 0);
        }
        for change_source in [false, true] {
            let mut state = family_comparison_state(3, 3);
            let request = state.comparison_family_request(true).unwrap();
            deliver(&mut state, request, LabWorkflowResponse::ComparisonFamily(family.clone()));
            if change_source {
                state.synchronize(HostSessionId::new(2), LabPanel::Experiments);
            } else {
                let mut changed = state.batch.as_ref().unwrap().clone();
                changed.generation += 1;
                state.accept_batch(changed);
            }
            assert!(state.comparison_family.is_none());
        }
    }

    #[test]
    fn comparison_family_changed_scope_retains_one_worker_and_discards_late_matrix() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        let mut state = family_comparison_state(3, 1);
        state.submit = Some(Arc::new(move |request| {
            let LabWorkflowRequest::CompareFamily { metrics, .. } = request else {
                panic!("only a complete family request is expected");
            };
            observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
            started.send(metrics.clone()).unwrap();
            released.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(LabWorkflowResponse::ComparisonFamily(
                family_comparison_fixture(2, &metrics, &[7]),
            ))
        }));
        state.dispatch(LabAction::CompareFamily { all_metrics: true });
        assert_eq!(observed_start.recv_timeout(Duration::from_secs(5)).unwrap(), LabMetric::ALL);
        state.dispatch(LabAction::Metric(LabMetric::TotalFood));
        state.dispatch(LabAction::CompareFamily { all_metrics: false });
        assert!(state.is_busy());
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
        release.send(()).unwrap();
        drain_worker(&mut state);
        assert!(state.comparison_family.is_none());
        assert!(state.notice.as_deref().unwrap().contains("discarded"));

        state.dispatch(LabAction::CompareFamily { all_metrics: false });
        assert_eq!(observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
            [LabMetric::TotalFood]);
        release.send(()).unwrap();
        drain_worker(&mut state);
        assert_eq!(state.comparison_family.as_ref().unwrap().metrics, [LabMetric::TotalFood]);
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 2);
        assert!(state.comparison_family_lines().iter().any(|line| line.contains("Descriptive only")));
    }

    #[test]
    fn endpoint_catalog_preserves_wire_keys_and_renders_the_observed_units() {
        const KEYS: [&str; LabMetric::ALL.len()] = LabMetric::keys();
        assert_eq!(
            KEYS,
            [
                "alive_agents",
                "total_energy",
                "average_energy",
                "average_health",
                "mean_age",
                "max_age",
                "max_generation",
                "total_food",
            ]
        );
        assert_eq!(
            KEYS.iter().collect::<std::collections::BTreeSet<_>>().len(),
            KEYS.len(),
            "each supported endpoint has a distinct wire identity"
        );
        assert_eq!(LabMetric::default(), LabMetric::AliveAgents);
        let expected = [
            ("Population", "agents"),
            ("Total live-agent energy", "energy units"),
            ("Mean live-agent energy", "energy units per agent"),
            ("Mean live-agent health", "health units"),
            ("Mean age counter", "age increments"),
            ("Maximum age counter", "age increments"),
            ("Maximum living generation", "generations"),
            ("Total food", "food energy units"),
        ];
        for (metric, (label, unit)) in LabMetric::ALL.into_iter().zip(expected) {
            let mut observed = comparison("arm-01");
            observed.metric = metric;
            observed.matched_seeds = vec![7, 11, 13];
            observed.descriptive_only = false;
            observed.ci_95 = Some((-1.5, 7.5));
            observed.underpowered_reason = None;
            observed.undefined_effect_reason = None;
            let lines = comparison_lines(&observed);
            assert_eq!(
                lines[0],
                format!("Verified {label} ({unit}), endpoint tick 2, 3 matched seed pairs")
            );
            assert_eq!(lines[1], format!("Challenger − baseline: 3.000000 {unit}"));
            assert_eq!(lines[2], format!("95% CI: [-1.500000, 7.500000] {unit}"));
            assert!(!lines.join("\n").contains("winner"));
        }
    }

    #[test]
    fn comparison_refuses_a_different_metric_even_with_matching_source_and_arms() {
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.accept_batch(batch(2));
        for metric in LabMetric::ALL {
            state.dispatch(LabAction::Metric(metric));
            let request = state.comparison_request().unwrap();
            let mut exact = comparison("arm-01");
            exact.metric = metric;
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::Comparison(exact.clone()),
            );
            assert_eq!(state.comparison.as_ref(), Some(&exact));

            let different = if metric == LabMetric::AliveAgents {
                LabMetric::TotalEnergy
            } else {
                LabMetric::AliveAgents
            };
            let mut wrong_endpoint = exact.clone();
            wrong_endpoint.metric = different;
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::Comparison(wrong_endpoint),
            );
            assert!(
                state.comparison.is_none(),
                "another endpoint cannot retain or replace a verified {metric:?} comparison"
            );
            assert!(state.notice.as_deref().unwrap().contains("did not match"));

            deliver(&mut state, request, LabWorkflowResponse::Comparison(exact));
            assert!(state.comparison.is_some());
            state.dispatch(LabAction::Metric(different));
            assert!(
                state.comparison.is_none(),
                "changing endpoint clears the previously verified result"
            );
        }
    }

    #[test]
    fn changing_metric_during_comparison_keeps_one_worker_and_discards_its_late_result() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                let LabWorkflowRequest::Compare { metric, .. } = request else {
                    panic!("expected an endpoint comparison");
                };
                observed_calls.fetch_add(1, AtomicOrdering::SeqCst);
                started.send(metric).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                let mut result = comparison("arm-01");
                result.metric = metric;
                Ok(LabWorkflowResponse::Comparison(result))
            })),
            ..LabWorkflows::default()
        };
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        state.accept_batch(batch(2));
        state.dispatch(LabAction::Compare);
        assert_eq!(
            observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
            LabMetric::AliveAgents
        );
        state.dispatch(LabAction::Metric(LabMetric::TotalEnergy));
        state.dispatch(LabAction::Compare);
        assert!(state.is_busy());
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 1);
        // Returning to the old endpoint must not revive its discarded request.
        state.dispatch(LabAction::Metric(LabMetric::AliveAgents));
        release.send(()).unwrap();
        drain_worker(&mut state);
        assert!(state.comparison.is_none());
        assert!(state.notice.as_deref().unwrap().contains("discarded"));

        state.dispatch(LabAction::Metric(LabMetric::AverageEnergy));
        state.dispatch(LabAction::Compare);
        assert_eq!(
            observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
            LabMetric::AverageEnergy
        );
        let context = state.context;
        state.dispatch(LabAction::Metric(LabMetric::AverageEnergy));
        assert_eq!(
            state.context, context,
            "reselecting the same endpoint preserves its pending request"
        );
        release.send(()).unwrap();
        drain_worker(&mut state);
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 2);
        assert_eq!(
            state.comparison.as_ref().unwrap().metric,
            LabMetric::AverageEnergy,
            "a new request carries the selected endpoint after the old worker drains"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "every projection variant and each refusal case, checked against one fixture"
    )]
    fn lab_projection_keeps_every_variant_and_refuses_mismatched_or_unbounded_evidence() {
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        state.selected_experiment = Some("actual-batch".into());
        let request = LabWorkflowRequest::GetExperiment {
            experiment_id: "actual-batch".into(),
        };
        deliver(
            &mut state,
            request.clone(),
            LabWorkflowResponse::Experiment(batch(64)),
        );
        assert_eq!(state.batch.as_ref().unwrap().variants.len(), 64);
        state.dispatch(LabAction::Challenger("arm-63".into()));
        state.dispatch(LabAction::VariantsPage(usize::MAX));
        assert_eq!(
            state.variant_offset, 56,
            "variant pages stay within retained arms"
        );
        let compare = state.comparison_request().unwrap();
        deliver(
            &mut state,
            compare.clone(),
            LabWorkflowResponse::Comparison(comparison("arm-63")),
        );
        let lines = comparison_lines(state.comparison.as_ref().unwrap()).join("\n");
        assert!(lines.contains("Descriptive only"));
        assert!(lines.contains("p: unavailable"));
        assert!(lines.contains("3.000000 agents"));
        let mut mismatched = comparison("arm-63");
        mismatched.plan_digest = "another-plan".into();
        deliver(
            &mut state,
            compare.clone(),
            LabWorkflowResponse::Comparison(mismatched),
        );
        assert!(
            state.comparison.is_none(),
            "inconsistent source evidence invalidates an earlier displayed comparison"
        );
        let mut unsupported_inference = comparison("arm-63");
        unsupported_inference.p_value = Some(0.01);
        deliver(
            &mut state,
            compare.clone(),
            LabWorkflowResponse::Comparison(unsupported_inference),
        );
        assert!(
            state.comparison.is_none(),
            "one seed cannot acquire an inferential p value"
        );
        let mut unsupported_interval = comparison("arm-63");
        unsupported_interval.ci_95 = Some((1.0, 4.0));
        deliver(
            &mut state,
            compare.clone(),
            LabWorkflowResponse::Comparison(unsupported_interval),
        );
        assert!(
            state.comparison.is_none(),
            "one seed cannot acquire an inferential confidence interval"
        );
        deliver(
            &mut state,
            compare,
            LabWorkflowResponse::Comparison(comparison("arm-63")),
        );
        assert!(state.comparison.is_some());
        let (send, result) = std::sync::mpsc::sync_channel(1);
        assert!(
            send.send(Err("retained artifact verification failed".into()))
                .is_ok()
        );
        state.generation += 1;
        state.job = Some(LabJob {
            request: request.clone(),
            generation: state.generation,
            context: state.context,
            session: state.session.unwrap(),
            result,
        });
        state.poll();
        assert!(
            state.comparison.is_none(),
            "a known artifact refusal must clear prior verified output"
        );
        let compare = state.comparison_request().unwrap();
        deliver(
            &mut state,
            compare,
            LabWorkflowResponse::Comparison(comparison("arm-63")),
        );
        assert!(state.comparison.is_some());
        let mut changed = batch(64);
        changed.generation += 1;
        deliver(
            &mut state,
            request,
            LabWorkflowResponse::Experiment(changed),
        );
        assert!(
            state.comparison.is_none(),
            "a new source generation invalidates the displayed comparison"
        );
        state.selected_experiment = None;
        let rows = vec![batch(2).summary; LAB_PAGE_SIZE + 1];
        deliver(
            &mut state,
            LabWorkflowRequest::ListExperiments { cursor: None },
            LabWorkflowResponse::Experiments(LabExperimentPage {
                total: rows.len(),
                items: rows,
                offset: 0,
                next_cursor: None,
                reserved_run_slots: 0,
                max_run_slots: 1,
            }),
        );
        assert!(
            state.experiments.is_none(),
            "an oversized page is rejected, not silently truncated"
        );
        assert!(
            !page_is_bounded(&[1], 0, 2, None),
            "remaining rows require a cursor"
        );
        assert!(
            !page_is_bounded(&[1], 0, 2, Some("0")),
            "pagination must move forward"
        );
    }

    #[test]
    fn checkpoint_review_validates_the_saved_cut_and_discards_late_results_after_return_live() {
        use crate::{HostCore, HostCoreOptions};
        use scriptbots_core::{ScriptBotsConfig, WorldState};
        let world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 120,
            world_height: 120,
            food_cell_size: 20,
            closed: true,
            population_minimum: 0,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let owner =
            HostCore::new(HostSessionId::new(1), world, HostCoreOptions::default()).unwrap();
        let frame = owner.snapshot_hub().latest();
        let mut state = LabWorkflows::default();
        state.synchronize(frame.session_id, LabPanel::Checkpoints);
        deliver(
            &mut state,
            LabWorkflowRequest::ListCheckpoints { cursor: None },
            LabWorkflowResponse::Checkpoints(LabCheckpointPage {
                items: vec![LabCheckpoint {
                    checkpoint_id: "saved-cut".into(),
                    tick: frame.world.tick,
                    agent_count: frame.world.agents.len(),
                    byte_size: 1,
                    world_digest: "a".repeat(16),
                }],
                total: 1,
                offset: 0,
                next_cursor: None,
                retained_bytes: 1,
                max_bytes: 100,
            }),
        );
        state.dispatch(LabAction::SelectCheckpoint("saved-cut".into()));
        let request = LabWorkflowRequest::ReviewCheckpoint {
            session_id: frame.session_id,
            checkpoint: state.selected_checkpoint_metadata().unwrap().clone(),
        };
        let response = || LabWorkflowResponse::CheckpointFrame {
            checkpoint_id: "saved-cut".into(),
            snapshot: Arc::clone(&frame),
        };
        assert!(deliver(&mut state, request.clone(), response()).is_some());
        let mut foreign = Arc::clone(&frame);
        Arc::make_mut(&mut foreign).session_id = HostSessionId::new(2);
        assert!(
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::CheckpointFrame {
                    checkpoint_id: "saved-cut".into(),
                    snapshot: foreign,
                },
            )
            .is_none(),
            "the same tick and population cannot authorize a different owner's frame"
        );
        state.checkpoints.as_mut().unwrap().items[0].world_digest = "b".repeat(16);
        assert!(
            deliver(&mut state, request.clone(), response()).is_none(),
            "a digest change while the worker is running must invalidate the result"
        );
        state.checkpoints.as_mut().unwrap().items[0].world_digest = "a".repeat(16);
        state.checkpoints.as_mut().unwrap().items[0].tick += 1;
        assert!(
            deliver(&mut state, request.clone(), response()).is_none(),
            "a different cut cannot be presented as the selected checkpoint"
        );
        state.checkpoints.as_mut().unwrap().items[0].tick -= 1;
        state.checkpoints.as_mut().unwrap().items[0].agent_count += 1;
        assert!(
            deliver(&mut state, request.clone(), response()).is_none(),
            "a different saved population is not the catalog cut"
        );
        state.checkpoints.as_mut().unwrap().items[0].agent_count -= 1;
        let (send, result) = std::sync::mpsc::sync_channel(1);
        state.generation += 1;
        state.job = Some(LabJob {
            request,
            generation: state.generation,
            context: state.context,
            session: frame.session_id,
            result,
        });
        state.dispatch(LabAction::ReturnLive);
        assert!(state.is_busy());
        assert!(send.send(Ok(response())).is_ok());
        assert!(
            state.poll().is_none(),
            "return-to-live invalidates a late reconstructed frame"
        );
        assert!(
            Arc::ptr_eq(&owner.snapshot_hub().latest(), &frame),
            "review never advances the actual owner"
        );
        state.reset_observations();
        assert!(state.checkpoints.is_none() && state.selected_checkpoint.is_none());
        assert!(state.submit.is_none());
        assert_eq!(state.session, Some(frame.session_id));
    }

    #[test]
    fn stale_review_click_cannot_follow_a_new_selection_or_owner() {
        let mut state = LabWorkflows::default();
        state.synchronize(HostSessionId::new(1), LabPanel::Checkpoints);
        state.submit = Some(Arc::new(|_| Err("unexpected review".into())));
        state.selected_checkpoint = Some("retained-cut".into());
        state.checkpoints = Some(LabCheckpointPage {
            items: vec![saved_checkpoint()],
            total: 1,
            offset: 0,
            next_cursor: None,
            retained_bytes: 1024,
            max_bytes: 4096,
        });
        let painted = state.checkpoint_review_action().expect("reviewable cut");
        state.checkpoints.as_mut().unwrap().items[0].world_digest = "b".repeat(16);
        state.dispatch(painted.clone());
        assert!(!state.is_busy(), "a stale click cannot start a worker");
        let notice = state.notice.as_deref().unwrap();
        assert!(notice.contains("selection changed"), "{notice}");
        let page = state.checkpoints.take();
        state.synchronize(HostSessionId::new(2), LabPanel::Checkpoints);
        state.checkpoints = page;
        state.checkpoints.as_mut().unwrap().items[0] = saved_checkpoint();
        state.dispatch(LabAction::SelectCheckpoint("retained-cut".into()));
        assert!(state.checkpoint_review_action().is_some());
        state.dispatch(painted);
        assert!(
            !state.is_busy(),
            "the same cut on a new owner needs a fresh click"
        );
        state.dispatch(state.checkpoint_review_action().unwrap());
        assert!(state.is_busy(), "a fresh click starts the real worker");
        drain_worker(&mut state);
    }

    // Synthetic protocol evidence isolates source, identity and completion guards.
    // Application tests separately reconstruct a real production detector event.
    fn event_protocol_fixture() -> (
        Arc<RenderSnapshot>,
        LabEventIdentity,
        scriptbots_core::narrative::EventRecord,
    ) {
        let world = scriptbots_core::WorldState::new(scriptbots_core::ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            population_minimum: 0,
            persistence_interval: 0,
            ..scriptbots_core::ScriptBotsConfig::default()
        })
        .unwrap();
        let frame = crate::HostCore::new(
            HostSessionId::new(17),
            world,
            crate::HostCoreOptions::default(),
        )
        .unwrap()
        .latest_snapshot();
        let event = LabEventIdentity {
            session_id: frame.session_id,
            ordinal: 41,
            tick: frame.world.tick,
        };
        let record = scriptbots_core::narrative::EventRecord {
            schema_version: 1,
            tick: scriptbots_core::Tick(event.tick),
            kind: scriptbots_core::narrative::EventKind::Extinction,
            severity: 1.0,
            magnitude: 20.0,
            window: (0, event.tick),
            metric: "population".into(),
            before: 20.0,
            after: 0.0,
            score: 5.0,
            subject: None,
            human_text: "protocol fixture: population reached zero".into(),
        };
        (frame, event, record)
    }

    #[test]
    fn event_review_requires_the_selected_evidence_owner_target_and_source_checkpoint() {
        let (frame, event, record) = event_protocol_fixture();
        let mut state = LabWorkflows::default();
        state.synchronize(event.session_id, LabPanel::Narrative);
        state.select_event(Some((event, &record)));
        let context = state.context;
        state.select_event(Some((event, &record)));
        assert_eq!(
            state.context, context,
            "unchanged evidence stays reviewable"
        );
        let response = || LabEventReview {
            event,
            record: record.clone(),
            checkpoint_id: "actual-retained-cut".into(),
            base_tick: 0,
            snapshot: Arc::clone(&frame),
        };
        let request = LabWorkflowRequest::ReviewEvent { event };
        assert!(
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::EventFrame(response())
            )
            .is_none()
        );
        let accepted = state.take_event_review().expect("exact selected event");
        assert_eq!(accepted.event, event);
        assert_eq!(accepted.record, record);
        assert!(Arc::ptr_eq(&accepted.snapshot, &frame));
        assert!(
            state.take_event_review().is_none(),
            "one result is consumed once"
        );

        for mismatch in 0..8 {
            let mut changed = response();
            match mismatch {
                0 => changed.event.ordinal += 1,
                1 => Arc::make_mut(&mut changed.snapshot).session_id = HostSessionId::new(99),
                2 => Arc::make_mut(&mut changed.snapshot).world.tick += 1,
                3 => changed.base_tick = event.tick + 1,
                4 => changed.record.before += 1.0,
                5 => changed.checkpoint_id.clear(),
                6 => changed.record.tick.0 += 1,
                7 => changed.event.tick += 1,
                _ => unreachable!(),
            }
            assert!(
                deliver(
                    &mut state,
                    request.clone(),
                    LabWorkflowResponse::EventFrame(changed)
                )
                .is_none()
            );
            assert!(
                state.take_event_review().is_none(),
                "mismatch {mismatch} must be refused"
            );
        }
    }

    #[test]
    fn event_review_discards_late_results_after_every_selection_or_live_view_change() {
        let (frame, event, record) = event_protocol_fixture();
        for change in 0..6 {
            let mut state = LabWorkflows::default();
            state.synchronize(event.session_id, LabPanel::Narrative);
            state.select_event(Some((event, &record)));
            let (send, result) = std::sync::mpsc::sync_channel(1);
            state.generation += 1;
            state.job = Some(LabJob {
                request: LabWorkflowRequest::ReviewEvent { event },
                generation: state.generation,
                context: state.context,
                session: event.session_id,
                result,
            });
            match change {
                0 => state.dispatch(LabAction::ReturnLive),
                1 => state.select_event(None),
                2 => {
                    let mut replacement = record.clone();
                    replacement.human_text = "different evidence at the same identity".into();
                    state.select_event(Some((event, &replacement)));
                }
                3 => state.synchronize(HostSessionId::new(99), LabPanel::Narrative),
                4 => state.synchronize(event.session_id, LabPanel::Checkpoints),
                5 => state.select_event(Some((
                    LabEventIdentity {
                        ordinal: event.ordinal + 1,
                        ..event
                    },
                    &record,
                ))),
                _ => unreachable!(),
            }
            assert!(
                state.is_busy(),
                "change {change} cannot release an occupied worker"
            );
            assert!(
                send.send(Ok(LabWorkflowResponse::EventFrame(LabEventReview {
                    event,
                    record: record.clone(),
                    checkpoint_id: "actual-retained-cut".into(),
                    base_tick: 0,
                    snapshot: Arc::clone(&frame),
                })))
                .is_ok()
            );
            assert!(state.poll().is_none());
            assert!(!state.is_busy());
            assert!(
                state.take_event_review().is_none(),
                "change {change} invalidates the old result"
            );
        }
    }

    #[test]
    fn event_review_refuses_stale_actions_before_starting_a_worker() {
        let (_, event, record) = event_protocol_fixture();
        let mut state = LabWorkflows {
            submit: Some(Arc::new(|_| Err("unexpected stale action".into()))),
            ..LabWorkflows::default()
        };
        state.synchronize(event.session_id, LabPanel::Narrative);
        state.select_event(Some((event, &record)));
        for stale in [
            LabEventIdentity {
                session_id: HostSessionId::new(99),
                ..event
            },
            LabEventIdentity {
                ordinal: event.ordinal + 1,
                ..event
            },
            LabEventIdentity {
                tick: event.tick + 1,
                ..event
            },
        ] {
            state.dispatch(LabAction::ReviewEvent(stale));
            assert!(!state.is_busy());
        }
        state.select_event(None);
        state.dispatch(LabAction::ReviewEvent(event));
        assert!(
            !state.is_busy(),
            "evicted evidence cannot be reconstructed by a stale button"
        );
    }

    #[test]
    fn narrative_eviction_preserves_a_pending_checkpoint_save_in_its_own_panel() {
        let (_, event, record) = event_protocol_fixture();
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                started.send(()).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(saved_response(&request, saved_checkpoint()))
            })),
            ..LabWorkflows::default()
        };
        state.synchronize(event.session_id, LabPanel::Narrative);
        state.select_event(Some((event, &record)));
        state.synchronize(event.session_id, LabPanel::Checkpoints);
        state.dispatch(state.checkpoint_save_action());
        observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(state.is_busy());
        state.select_event(None);
        assert!(
            state.selected_event.is_none(),
            "eviction still updates cached evidence"
        );
        assert!(matches!(
            state.latest_checkpoint_save.as_ref().unwrap().state,
            LabCheckpointSaveState::Pending
        ));
        release.send(()).unwrap();
        drain_worker(&mut state);
        assert_eq!(
            state.latest_checkpoint_save.as_ref().unwrap().state,
            LabCheckpointSaveState::Saved(saved_checkpoint())
        );
        assert_eq!(state.selected_checkpoint.as_deref(), Some("retained-cut"));
    }

    // Synthetic presentation fixtures exercise the reducer protocol, not
    // scientific reconstruction. Application tests verify real pending-input
    // boundaries and complete checkpoint-to-current replay with the engine.
    fn replay_protocol_fixture() -> (LabWorkflows, LabWorkflowRequest, LabReplayReview) {
        let (mut frame, _, _) = event_protocol_fixture();
        Arc::make_mut(&mut frame).world.tick = 43;
        let session_id = frame.session_id;
        let checkpoint = LabCheckpoint {
            agent_count: frame.world.agents.len(),
            ..saved_checkpoint()
        };
        let mut state = LabWorkflows {
            submit: Some(Arc::new(|_| Err("unexpected replay submission".into()))),
            ..LabWorkflows::default()
        };
        state.synchronize(session_id, LabPanel::Checkpoints);
        state.selected_checkpoint = Some(checkpoint.checkpoint_id.clone());
        state.checkpoints = Some(LabCheckpointPage {
            items: vec![checkpoint.clone()],
            total: 1,
            offset: 0,
            next_cursor: None,
            retained_bytes: checkpoint.byte_size,
            max_bytes: checkpoint.byte_size,
        });
        state.viewing_replay = true;
        state.replay_checkpoint = Some(checkpoint.clone());
        state.replay_tick_text = "43".into();
        state.replay_capabilities = Some(LabReplayCapabilities {
            session_id,
            observed_tick: 50,
            max_verification_ticks: 16,
        });
        state.replay_capabilities_requested = true;
        let request = LabWorkflowRequest::ReviewReplay {
            session_id,
            checkpoint: checkpoint.clone(),
            target_tick: 43,
        };
        let review = LabReplayReview {
            summary: LabReplaySummary {
                session_id,
                checkpoint,
                target_tick: 43,
                verification: LabReplayVerification::CapturedInterval {
                    verified_through_tick: 50,
                    captured_current_digest: "b".repeat(16),
                },
            },
            snapshot: frame,
        };
        (state, request, review)
    }

    #[test]
    fn replay_targets_preserve_exact_u64_values_and_refuse_invalid_or_overflowing_edits() {
        let (mut state, _, _) = replay_protocol_fixture();
        state.replay_capabilities.as_mut().unwrap().observed_tick = u64::MAX;
        state
            .replay_capabilities
            .as_mut()
            .unwrap()
            .max_verification_ticks = u64::MAX;
        for (text, expected) in [
            ("0", 0),
            ("9007199254740993", 9_007_199_254_740_993),
            ("18446744073709551615", u64::MAX),
        ] {
            state.dispatch(LabAction::ReplayTickText(text.into()));
            assert_eq!(state.parsed_replay_tick(), Some(expected));
            assert_eq!(state.replay_tick_text, text);
            assert!(!state.is_busy(), "editing must never submit a seek");
        }
        state.dispatch(LabAction::ReplayStep(1));
        assert_eq!(state.parsed_replay_tick(), Some(u64::MAX));
        assert!(state.notice.as_deref().unwrap().contains("unchanged"));
        state.dispatch(LabAction::ReplayStep(-1));
        assert_eq!(state.parsed_replay_tick(), Some(u64::MAX - 1));
        state.dispatch(LabAction::ReplayTickText("9007199254740993".into()));
        state.dispatch(LabAction::ReplayStep(10));
        assert_eq!(state.parsed_replay_tick(), Some(9_007_199_254_741_003));
        state.dispatch(LabAction::ReplayStep(-10));
        assert_eq!(state.parsed_replay_tick(), Some(9_007_199_254_740_993));
        state.dispatch(LabAction::ReplayTickText("42".into()));
        state.dispatch(LabAction::ReplayStep(-1));
        assert_eq!(
            state.parsed_replay_tick(),
            Some(42),
            "never clamp below the saved source"
        );

        for invalid in [
            "",
            " 43",
            "43 ",
            "+43",
            "-1",
            "4.3",
            "4e3",
            "４３",
            "43\n",
            "18446744073709551616",
            "000000000000000000043",
        ] {
            state.dispatch(LabAction::ReplayTickText(invalid.into()));
            assert!(
                state.parsed_replay_tick().is_none(),
                "invalid target {invalid:?}"
            );
            assert!(state.replay_seek_action().is_none());
            assert!(!state.can_seek_replay());
        }
        state.dispatch(LabAction::ReplayTickText("9".repeat(10_000)));
        assert_eq!(state.replay_tick_text.len(), 21);
        assert!(
            state.parsed_replay_tick().is_none(),
            "overlong input must not become a valid truncated target"
        );
        state.dispatch(LabAction::ReplayTickText("43".into()));
        assert!(
            state.can_seek_replay(),
            "an explicit valid replacement recovers the editor"
        );
    }

    #[test]
    fn replay_admission_uses_the_complete_interval_but_saved_cuts_bypass_its_range() {
        let (mut state, _, _) = replay_protocol_fixture();
        state.dispatch(LabAction::ReplayTickText("42".into()));
        let capabilities = state.replay_capabilities.as_mut().unwrap();
        capabilities.observed_tick = 0;
        capabilities.max_verification_ticks = 1;
        assert!(
            state.can_seek_replay(),
            "an older-run saved source is independently reviewable"
        );
        state.dispatch(LabAction::ReplayTickText("43".into()));
        assert!(!state.can_seek_replay());
        state.replay_capabilities.as_mut().unwrap().observed_tick = 60;
        state
            .replay_capabilities
            .as_mut()
            .unwrap()
            .max_verification_ticks = 17;
        assert!(
            !state.can_seek_replay(),
            "the target distance is not the full verification work"
        );
        state
            .replay_capabilities
            .as_mut()
            .unwrap()
            .max_verification_ticks = 18;
        assert!(state.can_seek_replay());
        for target in ["41", "61"] {
            state.dispatch(LabAction::ReplayTickText(target.into()));
            assert!(!state.can_seek_replay());
        }
        state.dispatch(LabAction::ReplayTickText("43".into()));
        state
            .replay_capabilities
            .as_mut()
            .unwrap()
            .max_verification_ticks = 0;
        assert!(!state.can_seek_replay());
        state
            .replay_capabilities
            .as_mut()
            .unwrap()
            .max_verification_ticks = 18;
        state.replay_capabilities.as_mut().unwrap().session_id = HostSessionId::new(99);
        assert!(!state.can_seek_replay());
    }

    #[test]
    fn replay_refuses_actions_with_changed_source_metadata_or_target_before_submission() {
        let (mut state, _, _) = replay_protocol_fixture();
        let exact = state.replay_seek_action().unwrap();
        for mismatch in 0..7 {
            let mut conflicting_intent = exact.clone();
            let LabAction::SeekReplay {
                session_id,
                checkpoint,
                target_tick,
            } = &mut conflicting_intent
            else {
                unreachable!();
            };
            match mismatch {
                0 => *session_id = HostSessionId::new(99),
                1 => *target_tick += 1,
                2 => checkpoint.checkpoint_id.push_str("-changed"),
                3 => checkpoint.tick -= 1,
                4 => checkpoint.agent_count += 1,
                5 => checkpoint.byte_size += 1,
                6 => checkpoint.world_digest = "c".repeat(16),
                _ => unreachable!(),
            }
            state.dispatch(conflicting_intent);
            assert!(
                !state.is_busy(),
                "changed field {mismatch} must not reach the provider"
            );
        }
        let original = state.checkpoints.as_ref().unwrap().items[0].clone();
        for mismatch in 0..5 {
            let observed = &mut state.checkpoints.as_mut().unwrap().items[0];
            *observed = original.clone();
            match mismatch {
                0 => observed.tick -= 1,
                1 => observed.agent_count += 1,
                2 => observed.byte_size += 1,
                3 => observed.world_digest = "d".repeat(16),
                4 => observed.checkpoint_id.push_str("-replaced"),
                _ => unreachable!(),
            }
            assert!(state.replay_seek_action().is_none());
            state.dispatch(exact.clone());
            assert!(
                !state.is_busy(),
                "same row identity cannot hide changed descriptor fields"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "The accepted review and its negative controls share one captured endpoint."
    )]
    fn replay_responses_require_exact_source_and_captured_endpoint_evidence() {
        let (mut state, request, review) = replay_protocol_fixture();
        let response = || LabReplayReview {
            summary: review.summary.clone(),
            snapshot: Arc::clone(&review.snapshot),
        };
        assert!(
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::ReplayFrame(response())
            )
            .is_none()
        );
        let accepted = state
            .take_replay_review()
            .expect("complete interval evidence");
        assert_eq!(accepted.summary, review.summary);
        assert!(
            state.take_replay_review().is_none(),
            "a presentation is consumed once"
        );
        let lines = replay_summary_lines(&accepted.summary).join("\n");
        assert!(lines.contains("captured current tick 50"));
        assert!(lines.contains("does not identify a first divergent tick"));
        assert!(lines.contains("running owner continues"));
        // There is deliberately no target-digest requirement: pending target
        // boundary inputs are legitimate and are checked by application tests.
        for mismatch in 0..16 {
            let mut changed = response();
            match mismatch {
                0 => changed.summary.session_id = HostSessionId::new(99),
                1 => changed
                    .summary
                    .checkpoint
                    .checkpoint_id
                    .push_str("-changed"),
                2 => changed.summary.checkpoint.tick -= 1,
                3 => changed.summary.checkpoint.agent_count += 1,
                4 => changed.summary.checkpoint.byte_size += 1,
                5 => changed.summary.checkpoint.world_digest = "c".repeat(16),
                6 => changed.summary.target_tick += 1,
                7 => Arc::make_mut(&mut changed.snapshot).session_id = HostSessionId::new(99),
                8 => Arc::make_mut(&mut changed.snapshot).world.tick += 1,
                9 => changed.summary.verification = LabReplayVerification::SavedCut,
                10..=15 => {
                    changed.summary.verification = LabReplayVerification::CapturedInterval {
                        verified_through_tick: match mismatch {
                            10 => 42,
                            11 => 59,
                            _ => 50,
                        },
                        captured_current_digest: match mismatch {
                            12 => "a".repeat(64),
                            13 => "A".repeat(16),
                            14 => "g".repeat(16),
                            15 => String::new(),
                            _ => "b".repeat(16),
                        },
                    };
                }
                _ => unreachable!(),
            }
            assert!(
                deliver(
                    &mut state,
                    request.clone(),
                    LabWorkflowResponse::ReplayFrame(changed)
                )
                .is_none()
            );
            assert!(
                state.take_replay_review().is_none(),
                "mismatch {mismatch} must not paint a frame"
            );
            assert_eq!(
                state.replay_summary.as_ref(),
                Some(&review.summary),
                "rejected reads preserve the last verified presentation's provenance"
            );
        }
        state.dispatch(LabAction::ReplayTickText("42".into()));
        state.replay_capabilities.as_mut().unwrap().observed_tick = 0;
        let mut saved = response();
        saved.summary.target_tick = 42;
        saved.summary.verification = LabReplayVerification::SavedCut;
        Arc::make_mut(&mut saved.snapshot).world.tick = 42;
        let LabWorkflowRequest::ReviewReplay {
            session_id,
            checkpoint,
            ..
        } = request
        else {
            unreachable!();
        };
        deliver(
            &mut state,
            LabWorkflowRequest::ReviewReplay {
                session_id,
                checkpoint,
                target_tick: 42,
            },
            LabWorkflowResponse::ReplayFrame(saved),
        );
        assert!(matches!(
            state.take_replay_review().unwrap().summary.verification,
            LabReplayVerification::SavedCut
        ));
    }

    #[test]
    fn replay_discards_late_frames_after_edits_or_view_changes_without_releasing_the_worker() {
        for change in 0..11 {
            let (mut state, request, review) = replay_protocol_fixture();
            state.replay_summary = Some(review.summary.clone());
            state.replay_review = Some(LabReplayReview {
                summary: review.summary.clone(),
                snapshot: Arc::clone(&review.snapshot),
            });
            let (send, result) = std::sync::mpsc::sync_channel(1);
            state.generation += 1;
            state.job = Some(LabJob {
                request,
                generation: state.generation,
                context: state.context,
                session: review.summary.session_id,
                result,
            });
            assert!(
                state.replay_seek_action().is_some(),
                "busy buttons retain their frozen target"
            );
            assert!(!state.can_seek_replay());
            match change {
                0 => state.dispatch(LabAction::ReplayTickText("44".into())),
                1 => state.dispatch(LabAction::ReplayStep(1)),
                2 => state.dispatch(LabAction::CancelRequest),
                3 => state.dispatch(LabAction::ReturnLive),
                4 => state.dispatch(LabAction::BackFromReplay),
                5 => state.dispatch(LabAction::SelectCheckpoint("retained-cut".into())),
                6 => state.dispatch(LabAction::CheckpointsPage(None)),
                7 => state.synchronize(review.summary.session_id, LabPanel::Narrative),
                8 => state.synchronize(HostSessionId::new(99), LabPanel::Checkpoints),
                9 => state.dispatch(LabAction::ArtifactsPage(None)),
                10 => state.reset_observations(),
                _ => unreachable!(),
            }
            assert!(
                state.is_busy(),
                "change {change} must preserve the sole worker"
            );
            assert!(
                state.take_replay_review().is_none(),
                "change {change} clears queued presentation"
            );
            if let Some(action) = state.replay_seek_action() {
                state.dispatch(action);
                assert!(
                    state.is_busy(),
                    "a changed target cannot start a second worker"
                );
            }
            assert!(
                send.send(Ok(LabWorkflowResponse::ReplayFrame(review)))
                    .is_ok()
            );
            assert!(state.poll().is_none());
            assert!(!state.is_busy());
            assert!(
                state.take_replay_review().is_none(),
                "late frame {change} cannot replace the presentation"
            );
            assert_eq!(state.replay_summary.is_some(), change <= 4);
        }
    }

    #[test]
    fn replay_open_uses_saved_receipts_and_retains_only_the_same_source_draft() {
        let (mut state, _, review) = replay_protocol_fixture();
        state.submit = None;
        state.checkpoints = None;
        state.latest_checkpoint_save = Some(LabCheckpointSave {
            request_id: "saved-replay-source".into(),
            session_id: review.summary.session_id,
            state: LabCheckpointSaveState::Saved(review.summary.checkpoint.clone()),
        });
        state.dispatch(LabAction::ReplayTickText("invalid draft".into()));
        state.dispatch(LabAction::BackFromReplay);
        state.dispatch(LabAction::OpenReplay);
        assert!(state.viewing_replay);
        assert_eq!(
            state.replay_checkpoint.as_ref(),
            Some(&review.summary.checkpoint)
        );
        assert_eq!(state.replay_tick_text, "invalid draft");
        assert!(!state.is_busy(), "missing services cannot start a worker");
        state.dispatch(LabAction::BackFromReplay);
        let LabCheckpointSaveState::Saved(checkpoint) =
            &mut state.latest_checkpoint_save.as_mut().unwrap().state
        else {
            unreachable!();
        };
        checkpoint.tick = 46;
        state.dispatch(LabAction::OpenReplay);
        assert_eq!(
            state.replay_tick_text, "46",
            "changed saved metadata starts a distinct draft"
        );
        state.dispatch(LabAction::BackFromReplay);
        state.checkpoint_view = LabCheckpointView::BranchComposer;
        state.dispatch(LabAction::OpenReplay);
        assert!(!state.viewing_replay, "replay is only a saved-cuts subview");
        state.checkpoint_view = LabCheckpointView::SavedCuts;
        state.dispatch(LabAction::ArtifactsPage(None));
        state.dispatch(LabAction::OpenReplay);
        assert!(!state.viewing_replay && state.viewing_artifacts);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "One request spans the target edits and completion of the same worker."
    )]
    fn replay_capabilities_survive_initial_target_edits_without_retrying_or_seeking() {
        let (mut state, _, review) = replay_protocol_fixture();
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        state.submit = Some(Arc::new(move |request| {
            started.send(request).unwrap();
            released
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
        }));
        state.dispatch(LabAction::BackFromReplay);
        state.dispatch(LabAction::OpenReplay);
        assert_eq!(
            observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
            LabWorkflowRequest::ReplayCapabilities
        );
        state.dispatch(LabAction::ReplayTickText("44".into()));
        state.dispatch(LabAction::ReplayStep(1));
        assert_eq!(state.parsed_replay_tick(), Some(45));
        assert!(
            state.is_busy(),
            "draft edits cannot release an active capability read"
        );
        assert!(state.replay_capabilities.is_none());
        assert!(
            observed_start.try_recv().is_err(),
            "edits must retain the same limits request"
        );
        assert!(
            release
                .send(Ok(LabWorkflowResponse::ReplayCapabilities(
                    LabReplayCapabilities {
                        session_id: review.summary.session_id,
                        observed_tick: 50,
                        max_verification_ticks: 16,
                    }
                )))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(
            state.can_seek_replay(),
            "initial source limits remain valid after editing and stepping the target"
        );
        assert!(
            state.take_replay_review().is_none(),
            "limits alone cannot publish a frame"
        );
        state.last_refresh = None;
        state.maybe_refresh();
        assert!(
            !state.is_busy(),
            "completing the original limits read must not retry it or seek"
        );
        assert!(observed_start.try_recv().is_err());
        for capabilities in [
            LabReplayCapabilities {
                session_id: HostSessionId::new(99),
                observed_tick: 50,
                max_verification_ticks: 16,
            },
            LabReplayCapabilities {
                session_id: review.summary.session_id,
                observed_tick: 50,
                max_verification_ticks: 0,
            },
            LabReplayCapabilities {
                session_id: review.summary.session_id,
                observed_tick: 50,
                max_verification_ticks: 16,
            },
        ] {
            let valid = capabilities.session_id == review.summary.session_id
                && capabilities.max_verification_ticks > 0;
            state.dispatch(LabAction::Refresh);
            assert_eq!(
                observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
                LabWorkflowRequest::ReplayCapabilities
            );
            assert!(
                release
                    .send(Ok(LabWorkflowResponse::ReplayCapabilities(capabilities)))
                    .is_ok()
            );
            drain_worker(&mut state);
            assert_eq!(state.can_seek_replay(), valid);
            state.last_refresh = None;
            state.maybe_refresh();
            assert!(
                !state.is_busy(),
                "capability completion cannot reconstruct a frame"
            );
            assert!(observed_start.try_recv().is_err());
        }
        let action = state.replay_seek_action().unwrap();
        state.dispatch(action);
        let requested = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(
            requested,
            LabWorkflowRequest::ReviewReplay {
                target_tick: 45,
                ..
            }
        ));
        assert!(
            release
                .send(Err("captured interval no longer verifiable".into()))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(state.take_replay_review().is_none());
        state.last_refresh = None;
        state.maybe_refresh();
        assert!(
            !state.is_busy(),
            "failed reconstruction never retries automatically"
        );
        assert!(observed_start.try_recv().is_err());
    }

    #[test]
    fn replay_target_edits_cannot_revive_cancelled_or_superseded_capability_reads() {
        for (discard, exhaust_context) in [
            (LabAction::CancelRequest, false),
            (LabAction::ReturnLive, false),
            (LabAction::CancelRequest, true),
        ] {
            let (mut state, _, review) = replay_protocol_fixture();
            let (started, observed_start) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            let released = Mutex::new(released);
            state.submit = Some(Arc::new(move |request| {
                started.send(request).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap()
            }));
            state.dispatch(LabAction::BackFromReplay);
            state.dispatch(LabAction::OpenReplay);
            assert_eq!(
                observed_start.recv_timeout(Duration::from_secs(5)).unwrap(),
                LabWorkflowRequest::ReplayCapabilities
            );
            if exhaust_context {
                state.context = u64::MAX - 1;
                state.job.as_mut().unwrap().context = state.context;
                state.dispatch(LabAction::ReplayTickText("44".into()));
                assert_eq!(state.context, u64::MAX);
                assert_eq!(
                    state.job.as_ref().unwrap().context,
                    u64::MAX - 1,
                    "an exhausted context cannot retain a read that cancellation could no longer invalidate"
                );
            }
            state.dispatch(discard);
            state.dispatch(LabAction::ReplayTickText("44".into()));
            state.dispatch(LabAction::ReplayStep(1));
            assert_eq!(state.parsed_replay_tick(), Some(45));
            assert!(
                state.is_busy(),
                "discarding a result still retains the occupied worker"
            );
            assert!(
                release
                    .send(Ok(LabWorkflowResponse::ReplayCapabilities(
                        LabReplayCapabilities {
                            session_id: review.summary.session_id,
                            observed_tick: 50,
                            max_verification_ticks: 16,
                        }
                    )))
                    .is_ok()
            );
            drain_worker(&mut state);
            assert!(
                state.replay_capabilities.is_none(),
                "later draft edits cannot revive a previously discarded source-limits read"
            );
            assert!(!state.can_seek_replay());
            assert!(state.take_replay_review().is_none());
            state.last_refresh = None;
            state.maybe_refresh();
            assert!(!state.is_busy(), "a discarded read needs explicit refresh");
            assert!(observed_start.try_recv().is_err());
        }
    }

    fn saved_checkpoint() -> LabCheckpoint {
        LabCheckpoint {
            checkpoint_id: "retained-cut".into(),
            tick: 42,
            agent_count: 3,
            byte_size: 1024,
            world_digest: "a".repeat(std::mem::size_of::<u64>() * 2),
        }
    }

    #[test]
    fn checkpoint_receipt_accepts_the_actual_world_digest_format() {
        let world = scriptbots_core::WorldState::new(scriptbots_core::ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            population_minimum: 0,
            persistence_interval: 0,
            ..scriptbots_core::ScriptBotsConfig::default()
        })
        .unwrap();
        let digest = world.world_digest_v1().unwrap();
        digest.validate_contract().unwrap();
        let mut checkpoint = saved_checkpoint();
        checkpoint.world_digest = digest.overall;
        assert!(checkpoint_receipt_is_bounded(&checkpoint));

        for invalid in [
            String::new(),
            "a".repeat(15),
            "a".repeat(17),
            "a".repeat(64),
            "A".repeat(16),
            "g".repeat(16),
        ] {
            checkpoint.world_digest = invalid;
            assert!(
                !checkpoint_receipt_is_bounded(&checkpoint),
                "a malformed digest or artifact checksum is not a scientific state digest"
            );
        }
    }

    fn saved_response(
        request: &LabWorkflowRequest,
        checkpoint: LabCheckpoint,
    ) -> LabWorkflowResponse {
        let LabWorkflowRequest::CreateCheckpoint {
            request_id,
            session_id,
        } = request
        else {
            panic!("expected checkpoint creation request");
        };
        LabWorkflowResponse::CheckpointCreated {
            request_id: request_id.clone(),
            session_id: *session_id,
            checkpoint,
        }
    }

    fn drain_worker(state: &mut LabWorkflows) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.is_busy() {
            assert!(Instant::now() < deadline, "Lab worker timed out");
            assert!(state.poll().is_none());
            std::thread::yield_now();
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one save lifecycle: retry identity and worker capacity held until verification"
    )]
    fn checkpoint_saves_retain_retry_identity_and_worker_capacity_until_verified() {
        let (started, observed_start) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = Mutex::new(released);
        let mut state = LabWorkflows {
            submit: Some(Arc::new(move |request| {
                started.send(request).unwrap();
                released
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap()
            })),
            ..LabWorkflows::default()
        };
        state.dispatch(state.checkpoint_save_action());
        assert!(
            !state.is_busy() && state.latest_checkpoint_save.is_none(),
            "an unidentified source cannot save"
        );
        let session = HostSessionId::new(7);
        state.synchronize(session, LabPanel::Experiments);
        state.dispatch(state.checkpoint_save_action());
        assert!(
            !state.is_busy(),
            "a stale checkpoint button cannot submit from another panel"
        );
        state.synchronize(session, LabPanel::Checkpoints);
        let first_click = state.checkpoint_save_action();
        state.dispatch(first_click.clone());
        let original = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        let original_id = state
            .latest_checkpoint_save
            .as_ref()
            .unwrap()
            .request_id
            .clone();
        assert!(checkpoint_request_identity_is_valid(&original_id));
        assert!(!state.can_create_checkpoint());
        assert!(matches!(
            state.latest_checkpoint_save.as_ref().unwrap().state,
            LabCheckpointSaveState::Pending
        ));
        state.dispatch(LabAction::CancelRequest);
        state.dispatch(state.checkpoint_save_action());
        assert!(
            observed_start.try_recv().is_err(),
            "cancellation must not free the sole worker"
        );
        state.synchronize(session, LabPanel::Inactive);
        state.synchronize(session, LabPanel::Checkpoints);
        assert!(
            release
                .send(Ok(saved_response(&original, saved_checkpoint())))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(state.will_retry_checkpoint_save());
        assert!(
            state.selected_checkpoint.is_none(),
            "a discarded receipt cannot select a saved cut"
        );
        let retry_click = state.checkpoint_save_action();
        state.synchronize(HostSessionId::new(8), LabPanel::Checkpoints);
        assert!(state.notice.as_deref().unwrap().contains("fresh identity"));
        state.dispatch(retry_click.clone());
        state.dispatch(first_click.clone());
        assert!(
            !state.is_busy(),
            "old clicks cannot save a new owner's world"
        );
        assert!(observed_start.try_recv().is_err());
        state.synchronize(session, LabPanel::Checkpoints);
        assert!(state.will_retry_checkpoint_save());
        assert!(
            state.notice.is_none(),
            "reattaching the original source must not promise a fresh capture"
        );

        state.dispatch(first_click.clone());
        assert!(!state.is_busy(), "a duplicate Save cannot submit a retry");
        state.dispatch(state.checkpoint_save_action());
        let retry = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            retry, original,
            "discarding a completed result must retry the same logical save"
        );
        assert!(
            release
                .send(Err("unconfirmed receipt ".repeat(300)))
                .is_ok()
        );
        drain_worker(&mut state);
        let LabCheckpointSaveState::Retryable { reason } =
            &state.latest_checkpoint_save.as_ref().unwrap().state
        else {
            panic!("a service error must retain a retryable save");
        };
        assert!(reason.chars().count() <= 2048);
        state.dispatch(state.checkpoint_save_action());
        let retry = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            retry, original,
            "a service error must not allocate another capture identity"
        );
        assert!(
            release
                .send(Ok(saved_response(&retry, saved_checkpoint())))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(!state.will_retry_checkpoint_save());
        assert_eq!(
            state.selected_checkpoint_metadata(),
            Some(&saved_checkpoint())
        );

        state.dispatch(retry_click);
        state.dispatch(first_click);
        assert!(
            !state.is_busy(),
            "stale clicks cannot allocate another save"
        );
        assert!(observed_start.try_recv().is_err());
        state.dispatch(state.checkpoint_save_action());
        let later = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_ne!(
            later, original,
            "a verified save permits a distinct requested cut"
        );
        state.synchronize(HostSessionId::new(8), LabPanel::Checkpoints);
        assert!(
            !state.can_create_checkpoint(),
            "changing source retains the occupied worker"
        );
        assert!(
            release
                .send(Ok(saved_response(&later, saved_checkpoint())))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(
            state.can_create_checkpoint(),
            "an old session's ambiguous result cannot lock out a newly attached owner"
        );
        assert!(!state.will_retry_checkpoint_save());
        state.dispatch(state.checkpoint_save_action());
        let new_source = observed_start.recv_timeout(Duration::from_secs(5)).unwrap();
        let LabWorkflowRequest::CreateCheckpoint {
            request_id,
            session_id,
        } = &new_source
        else {
            panic!("wrong request kind");
        };
        assert_eq!(*session_id, HostSessionId::new(8));
        assert_ne!(request_id, &original_id);
        assert!(
            release
                .send(Ok(saved_response(&new_source, saved_checkpoint())))
                .is_ok()
        );
        drain_worker(&mut state);
        assert!(matches!(
            state.latest_checkpoint_save.as_ref().unwrap().state,
            LabCheckpointSaveState::Saved(_)
        ));
        assert_ne!(
            next_checkpoint_request(session).unwrap(),
            original_id,
            "another model in this process must not reuse a frontend's save identity"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one receipt lifecycle: identity, source and cut checks before review opens"
    )]
    fn checkpoint_receipts_validate_identity_source_and_cut_before_enabling_review() {
        let session = HostSessionId::new(1);
        let request = LabWorkflowRequest::CreateCheckpoint {
            request_id: "bounded-save".into(),
            session_id: session,
        };
        let mut state = LabWorkflows::default();
        state.synchronize(session, LabPanel::Checkpoints);
        state.latest_checkpoint_save = Some(LabCheckpointSave {
            request_id: "bounded-save".into(),
            session_id: session,
            state: LabCheckpointSaveState::Pending,
        });
        for (request_id, session_id) in [
            ("wrong-save", session),
            ("bounded-save", HostSessionId::new(2)),
        ] {
            deliver(
                &mut state,
                request.clone(),
                LabWorkflowResponse::CheckpointCreated {
                    request_id: request_id.into(),
                    session_id,
                    checkpoint: saved_checkpoint(),
                },
            );
            assert!(
                state.selected_checkpoint_metadata().is_none(),
                "a mismatched receipt must not authorize review"
            );
            assert!(state.will_retry_checkpoint_save());
        }
        let mut invalid_cuts = Vec::new();
        let mut checkpoint = saved_checkpoint();
        checkpoint.checkpoint_id.clear();
        invalid_cuts.push(checkpoint);
        let mut checkpoint = saved_checkpoint();
        checkpoint.byte_size = 0;
        invalid_cuts.push(checkpoint);
        let mut checkpoint = saved_checkpoint();
        checkpoint.byte_size = scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES as u64 + 1;
        invalid_cuts.push(checkpoint);
        let mut checkpoint = saved_checkpoint();
        checkpoint.agent_count = usize::MAX;
        invalid_cuts.push(checkpoint);
        let mut checkpoint = saved_checkpoint();
        checkpoint.world_digest = "A".repeat(16);
        invalid_cuts.push(checkpoint);
        let mut checkpoint = saved_checkpoint();
        checkpoint.world_digest = "a".repeat(64);
        invalid_cuts.push(checkpoint);
        for checkpoint in invalid_cuts {
            deliver(
                &mut state,
                request.clone(),
                saved_response(&request, checkpoint),
            );
            assert!(
                state.selected_checkpoint_metadata().is_none(),
                "an invalid saved cut must not become a review source"
            );
            assert!(state.will_retry_checkpoint_save());
        }
        deliver(
            &mut state,
            request.clone(),
            saved_response(&request, saved_checkpoint()),
        );
        assert_eq!(
            state.selected_checkpoint_metadata(),
            Some(&saved_checkpoint())
        );
        deliver(
            &mut state,
            LabWorkflowRequest::ListCheckpoints { cursor: None },
            LabWorkflowResponse::Checkpoints(LabCheckpointPage {
                items: Vec::new(),
                total: 0,
                offset: 0,
                next_cursor: None,
                retained_bytes: 1024,
                max_bytes: 4096,
            }),
        );
        assert_eq!(
            state.selected_checkpoint_metadata(),
            Some(&saved_checkpoint()),
            "catalog paging cannot hide a verified just-saved cut from immediate review"
        );
        assert_eq!(state.off_page_checkpoint_save(), Some(&saved_checkpoint()));
        let page = state.checkpoints.as_mut().unwrap();
        page.items.push(saved_checkpoint());
        page.total = 1;
        assert!(state.off_page_checkpoint_save().is_none());
        state.synchronize(HostSessionId::new(2), LabPanel::Checkpoints);
        assert!(state.off_page_checkpoint_save().is_none());
        state.dispatch(LabAction::SelectCheckpoint("retained-cut".into()));
        assert!(
            state.selected_checkpoint_metadata().is_none(),
            "a prior-session receipt is informational and cannot authorize review on another owner"
        );
        assert!(state.selected_checkpoint.is_none());
        state.synchronize(session, LabPanel::Checkpoints);
        state.dispatch(LabAction::SelectCheckpoint("retained-cut".into()));
        assert_eq!(
            state.selected_checkpoint_metadata(),
            Some(&saved_checkpoint()),
            "reattaching the original owner can recover its verified receipt"
        );
        for invalid in [String::new(), "a".repeat(257), "line\nbreak".into()] {
            assert!(!checkpoint_request_identity_is_valid(&invalid));
        }
    }

    #[test]
    fn checkpoint_sequence_reservations_are_unique_and_refuse_concurrent_exhaustion() {
        let initial = u64::MAX - 3;
        let counter = AtomicU64::new(initial);
        let contenders = 8;
        let start = std::sync::Barrier::new(contenders);
        let mut reserved = std::thread::scope(|scope| {
            let workers = (0..contenders)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        reserve_checkpoint_sequence(&counter)
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .filter_map(|worker| worker.join().expect("reservation worker"))
                .collect::<Vec<_>>()
        });
        reserved.sort_unstable();
        assert_eq!(
            reserved,
            (initial..u64::MAX).collect::<Vec<_>>(),
            "each remaining identity must be reserved exactly once under contention"
        );
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
        assert!(reserve_checkpoint_sequence(&counter).is_none());
        assert!(reserve_checkpoint_sequence(&counter).is_none());
        assert_eq!(
            counter.load(Ordering::Relaxed),
            u64::MAX,
            "exhaustion must never wrap or reopen the identity domain"
        );
    }
}
