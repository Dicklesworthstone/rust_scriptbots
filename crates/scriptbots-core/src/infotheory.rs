//! Information-theoretic estimators: Mutual Information (MI) and Transfer Entropy (TE).
//!
//! Includes Miller-Madow bias correction, circular time-shift surrogate null controls,
//! bootstrap confidence intervals, and minimum sample size validation.
//!
//! # Pure Module Policy
//! This module is a pure mathematical leaf: no simulation dependencies, no database I/O,
//! and no unseeded or non-reproducible randomness.

use crate::SmallRngStream;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// Error variants for infotheory estimations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum InfoTheoryError {
    /// Paired series contain different numbers of samples.
    #[error("input slices have mismatched lengths: {len_a} vs {len_b}")]
    LengthMismatch {
        /// Number of samples in the first series.
        len_a: usize,
        /// Number of samples in the second series.
        len_b: usize,
    },
    /// The estimator cannot run on the supplied sample count.
    #[error("insufficient sample size: have {have}, need {need}")]
    InsufficientSamples {
        /// Number of supplied samples.
        have: usize,
        /// Minimum number required by this estimation path.
        need: usize,
    },
    /// Requested discretization count is outside the supported range.
    #[error("bins count {0} is out of valid range (2..=32)")]
    InvalidBinCount(usize),
    /// The series admits no shift in the circular surrogate's allowed range.
    #[error(
        "circular-shift surrogate needs at least {need} samples to form a non-degenerate shift, have {samples}"
    )]
    SurrogateInfeasible {
        /// Series length that was offered.
        samples: usize,
        /// Shortest length admitting a non-degenerate circular shift.
        need: usize,
    },
    /// The requested null does not preserve the estimator's required structure.
    #[error("{estimator} does not support the {requested} surrogate null: {why}")]
    SurrogateUnsupported {
        /// Which estimator refused.
        estimator: &'static str,
        /// The null the caller asked for.
        requested: &'static str,
        /// Why it is not meaningful here.
        why: &'static str,
    },
    /// A sampled input is infinite or NaN.
    #[error("non-finite value encountered in input series")]
    NonFiniteInput,
}

/// Statistics describing a surrogate null distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurrogateStats {
    /// Number of null comparisons evaluated. Circular shifts are distinct.
    pub r: usize,
    /// Mean of the surrogate distribution.
    pub mean: f64,
    /// Standard deviation of the surrogate distribution.
    pub sd: f64,
    /// 95th percentile value of the surrogate distribution.
    pub q95: f64,
}

/// Resampling rule used to construct a percentile confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapMethod {
    /// Sample aligned observations independently with replacement.
    PairedRows,
    /// Sample circular blocks of adjacent, aligned observations with replacement.
    CircularMovingBlocks,
}

/// Reproducible interval design. TE block lengths count observed one-step transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapDesign {
    /// How rows are grouped for resampling.
    pub method: BootstrapMethod,
    /// Number of adjacent observations per full block.
    pub block_length: usize,
    /// Actual number of bootstrap replicates.
    pub replicates: usize,
}

impl BootstrapDesign {
    fn for_series(n: usize, requested_runs: usize, surrogate: SurrogateKind) -> Self {
        // ceil(cube_root(n)) is a deterministic bandwidth for weakly dependent
        // time series. The estimator does not measure a mixing time.
        let mut block_length = 1_usize;
        let method = match surrogate {
            SurrogateKind::CircularShift => {
                while block_length.saturating_pow(3) < n {
                    block_length += 1;
                }
                BootstrapMethod::CircularMovingBlocks
            }
            SurrogateKind::PairingPermutation => BootstrapMethod::PairedRows,
        };
        Self {
            method,
            block_length,
            replicates: requested_runs.max(10),
        }
    }

    /// Emit exactly n row indices. All components of an observed pair or
    /// transition use the same source index, including at block boundaries.
    fn sample_rows(self, n: usize, rng: &mut SmallRngStream, mut take: impl FnMut(usize, usize)) {
        let mut written = 0;
        while written < n {
            let start = rng.random_range(0..n);
            let count = self.block_length.min(n - written);
            for offset in 0..count {
                take(written + offset, (start + offset) % n);
            }
            written += count;
        }
    }
}

/// Full Mutual Information estimate report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiEstimate {
    /// Uncorrected plug-in mutual information (in bits).
    pub bits_plugin: f64,
    /// Miller-Madow bias-corrected mutual information (in bits), floored at zero.
    ///
    /// This is the reportable point estimate: mutual information cannot be negative, so a
    /// correction that overshoots is reported as zero.
    pub bits_corrected: f64,
    /// The same correction WITHOUT the non-negativity floor (bd-r4ja).
    ///
    /// Use this, never [`Self::bits_corrected`], to measure residual bias. Averaging the floored
    /// value estimates `E[max(0, MI_MM)]`, which is strictly greater than `E[MI_MM]` whenever the
    /// null distribution has negative mass -- so a bias guard built on the floored value reports
    /// the truncation, not the bias. bd-270k measured 29 of 100 runs on independent noise hitting
    /// the floor, which is most of the gap between the observed 0.0398 and the ~0.01 the
    /// Miller-Madow residual predicts at these bin counts.
    pub bits_corrected_unclamped: f64,
    /// Number of sample pairs evaluated.
    pub n: usize,
    /// Number of uniform discretization bins.
    pub bins: usize,
    /// Base estimator identity, before any bias correction ("plug-in").
    pub estimator: Cow<'static, str>,
    /// Bias correction applied on top of the base estimator ("miller-madow").
    ///
    /// Reported separately from [`Self::estimator`] because they are independent choices: a
    /// consumer comparing two estimates has to know both, and "miller-madow" in a single field
    /// cannot say whether the plug-in value was corrected or merely labelled (bd-r4ja).
    pub correction: Cow<'static, str>,
    /// Which null the p-value was tested against ("circular-shift").
    ///
    /// This module previously substituted an i.i.d. shuffle for short series without telling the
    /// caller, which silently changed what the p-value meant. Recording the null makes that
    /// guarantee auditable from the record instead of from the source (bd-r4ja).
    pub surrogate_kind: Cow<'static, str>,
    /// Seed that generated the surrogate and bootstrap draws.
    ///
    /// Without it the p-value and confidence interval are not reproducible from the report, and
    /// two estimates that differ only by seed are indistinguishable (bd-r4ja).
    pub surrogate_seed: u64,
    /// The `bins + 1` uniform bin boundaries the discretization used.
    ///
    /// Derivable from `bins` today, and reported anyway: `bins` alone cannot distinguish this
    /// binning from a future non-uniform or data-driven one, and a comparison across that change
    /// would be silently wrong (bd-r4ja).
    pub bin_edges: Vec<f64>,
    /// Surrogate null distribution statistics.
    pub surrogate: SurrogateStats,
    /// p-value against the circular time-shift surrogate null.
    pub p_value: f64,
    /// Interval provenance. Older saved reports omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapDesign>,
    /// Lower bound of the 95% bootstrap confidence interval.
    pub ci_lo: f64,
    /// Upper bound of the 95% bootstrap confidence interval.
    pub ci_hi: f64,
    /// Indicates whether sample size criteria were met.
    pub sufficient: bool,
    /// Fraction of samples occupying extreme (first or last) bins.
    pub saturated_fraction: f64,
}

/// Structured-log target for communication mutual-information windows.
pub const COMMUNICATION_MI_LOG_TARGET: &str = "scriptbots::comms::mi";

/// Fraction of samples in extreme bins that triggers a channel-saturation warning.
pub const COMMUNICATION_MI_SATURATION_WARN_FRACTION: f64 = 0.05;

/// Caller-owned identity for one aligned communication-analysis window.
///
/// The estimator cannot infer these fields from two slices. Keeping them beside the estimate
/// prevents an offline caller from logging a context-free MI value that cannot be related back to
/// a run interval or signal/response pairing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunicationMiWindow {
    /// Inclusive first tick represented by the aligned samples.
    pub tick_lo: u64,
    /// Exclusive tick after the last represented sample.
    pub tick_hi: u64,
    /// Stable lowercase metric key identifying the aligned pair.
    pub pair: String,
}

impl CommunicationMiWindow {
    /// Construct a non-empty half-open window with a metric-safe pair identity.
    pub fn new(
        tick_lo: u64,
        tick_hi: u64,
        pair: impl Into<String>,
    ) -> Result<Self, CommunicationMiWindowError> {
        if tick_lo >= tick_hi {
            return Err(CommunicationMiWindowError::InvalidTickWindow { tick_lo, tick_hi });
        }
        let pair = pair.into();
        if pair.is_empty()
            || !pair.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
            })
        {
            return Err(CommunicationMiWindowError::InvalidPair { pair });
        }
        Ok(Self {
            tick_lo,
            tick_hi,
            pair,
        })
    }
}

/// Why a communication MI window could not be reported.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommunicationMiWindowError {
    /// A half-open window must contain at least one tick.
    #[error("communication MI window [{tick_lo}, {tick_hi}) is empty or reversed")]
    InvalidTickWindow {
        /// Inclusive lower boundary supplied by the caller.
        tick_lo: u64,
        /// Exclusive upper boundary supplied by the caller.
        tick_hi: u64,
    },
    /// Pair identities become log fields and metric keys, so ambiguous free text is refused.
    #[error(
        "communication MI pair {pair:?} must be non-empty lowercase ASCII using only [a-z0-9._-]"
    )]
    InvalidPair {
        /// Rejected caller-supplied pair identity.
        pair: String,
    },
    /// The underlying estimator refused the supplied samples or parameters.
    #[error(transparent)]
    Estimator(#[from] InfoTheoryError),
}

/// Testable sufficiency and saturation state emitted with a communication MI window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CommunicationMiDiagnostics {
    /// Aligned observations supplied to the estimator.
    pub have: usize,
    /// Miller-Madow adequacy floor for the selected bin count.
    pub need: usize,
    /// Whether `have >= need`.
    pub sufficient: bool,
    /// Fraction of observations whose pair touches the first or last bin.
    pub saturated_fraction: f64,
    /// Fixed warning threshold applied to [`Self::saturated_fraction`].
    pub saturation_warn_fraction: f64,
    /// Whether the saturation warning must be emitted.
    pub saturation_warning: bool,
}

/// Context-bearing communication MI result used by offline study callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunicationMiWindowReport {
    /// Caller-owned interval and pair identity.
    pub window: CommunicationMiWindow,
    /// Full estimator result, including null and reproducibility provenance.
    pub estimate: MiEstimate,
}

impl CommunicationMiWindowReport {
    /// Derive the warning state from the estimator's single source of truth.
    #[must_use]
    pub const fn diagnostics(&self) -> CommunicationMiDiagnostics {
        let need = self.estimate.bins * self.estimate.bins * 2;
        CommunicationMiDiagnostics {
            have: self.estimate.n,
            need,
            sufficient: self.estimate.sufficient,
            saturated_fraction: self.estimate.saturated_fraction,
            saturation_warn_fraction: COMMUNICATION_MI_SATURATION_WARN_FRACTION,
            saturation_warning: self.estimate.saturated_fraction
                > COMMUNICATION_MI_SATURATION_WARN_FRACTION,
        }
    }

    /// Emit the required context-rich info row and any scientific warning rows.
    ///
    /// This is deliberately a method on the caller-facing report rather than inside
    /// [`compute_mi`]: the estimator kernel remains a pure mathematical leaf, while a caller that
    /// chooses to produce a communication report cannot accidentally omit window or pair context.
    pub fn emit_diagnostics(&self) {
        let diagnostics = self.diagnostics();
        diag_info!(
            target: "scriptbots::comms::mi",
            tick_lo = self.window.tick_lo,
            tick_hi = self.window.tick_hi,
            pair = self.window.pair.as_str(),
            estimator = self.estimate.estimator.as_ref(),
            correction = self.estimate.correction.as_ref(),
            surrogate_kind = self.estimate.surrogate_kind.as_ref(),
            n = self.estimate.n,
            required_n = diagnostics.need,
            bins = self.estimate.bins,
            mi_plugin = self.estimate.bits_plugin,
            mi_corrected = self.estimate.bits_corrected,
            mi_corrected_unclamped = self.estimate.bits_corrected_unclamped,
            surrogate_runs = self.estimate.surrogate.r,
            surrogate_mean = self.estimate.surrogate.mean,
            surrogate_sd = self.estimate.surrogate.sd,
            surrogate_q95 = self.estimate.surrogate.q95,
            p_value = self.estimate.p_value,
            bootstrap = ?self.estimate.bootstrap,
            ci_lo = self.estimate.ci_lo,
            ci_hi = self.estimate.ci_hi,
            sufficient = self.estimate.sufficient,
            saturated_fraction = self.estimate.saturated_fraction,
            surrogate_seed = self.estimate.surrogate_seed,
            "communication mutual-information window estimated"
        );
        if !diagnostics.sufficient {
            diag_warn!(
                target: "scriptbots::comms::mi",
                tick_lo = self.window.tick_lo,
                tick_hi = self.window.tick_hi,
                pair = self.window.pair.as_str(),
                have = diagnostics.have,
                need = diagnostics.need,
                "communication mutual-information window has insufficient samples"
            );
        }
        if diagnostics.saturation_warning {
            diag_warn!(
                target: "scriptbots::comms::mi",
                tick_lo = self.window.tick_lo,
                tick_hi = self.window.tick_hi,
                pair = self.window.pair.as_str(),
                saturated_fraction = diagnostics.saturated_fraction,
                warn_fraction = diagnostics.saturation_warn_fraction,
                "communication channel saturation exceeds the reporting threshold"
            );
        }
    }
}

/// Compute and emit one context-bearing communication mutual-information report.
///
/// The surrogate remains an explicit positional argument. Selecting
/// [`SurrogateKind::PairingPermutation`] here is therefore still a visible assertion that these
/// aligned samples are i.i.d.; it is never hidden inside [`MiParams`].
pub fn report_communication_mi_window(
    window: CommunicationMiWindow,
    emitter: &[f64],
    receiver: &[f64],
    params: &MiParams,
    surrogate: SurrogateKind,
) -> Result<CommunicationMiWindowReport, CommunicationMiWindowError> {
    let estimate = compute_mi_with_surrogate(emitter, receiver, params, surrogate)?;
    let report = CommunicationMiWindowReport { window, estimate };
    report.emit_diagnostics();
    Ok(report)
}

/// Full Transfer Entropy estimate report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeEstimate {
    /// Bias-corrected transfer entropy (in bits).
    pub te_bits: f64,
    /// Number of valid consecutive triplets.
    pub n: usize,
    /// Number of discretization bins.
    pub bins: usize,
    /// Base estimator identity, before any bias correction ("plug-in").
    ///
    /// Transfer entropy reported no estimator identity at all, while mutual information reported
    /// one -- an asymmetry with no justification, since both go through Miller-Madow (bd-r4ja).
    pub estimator: Cow<'static, str>,
    /// Bias correction applied on top of the base estimator ("miller-madow").
    pub correction: Cow<'static, str>,
    /// Which null the p-value was tested against ("circular-shift").
    pub surrogate_kind: Cow<'static, str>,
    /// Seed that generated the surrogate and bootstrap draws.
    pub surrogate_seed: u64,
    /// The `bins + 1` uniform bin boundaries the discretization used.
    pub bin_edges: Vec<f64>,
    /// Surrogate null distribution statistics.
    pub surrogate: SurrogateStats,
    /// p-value against the surrogate null.
    pub p_value: f64,
    /// Interval provenance. Older saved reports omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapDesign>,
    /// Lower bound of the 95% bootstrap confidence interval.
    pub ci_lo: f64,
    /// Upper bound of 95% bootstrap CI.
    pub ci_hi: f64,
    /// Indicates whether sample size criteria were met.
    pub sufficient: bool,
}

/// Verdict returned by pre-registered study evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmergenceVerdict {
    /// Communication emerged: all 3 pre-registered criteria met.
    Positive,
    /// Communication did not emerge or criteria were not met.
    Negative,
}

/// Pre-registered study evaluation report for communication emergence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunicationStudyReport {
    /// Caller-supplied scenario identity.
    pub scenario_id: String,
    /// Caller-supplied configuration digest.
    pub config_digest: String,
    /// I/O layout version used by the study.
    pub io_layout_version: u16,
    /// Number of communication bands in that layout.
    pub bands: u8,
    /// Whether the signal-arm p-value is below 0.01.
    pub criterion_1_signal_mi: bool,
    /// Whether the scrambled-arm p-value is at least 0.05.
    pub criterion_2_scrambled_null: bool,
    /// Whether the behavioral conditioning delta exceeds 0.05.
    pub criterion_3_behavioral_conditioning: bool,
    /// Positive only when all three pre-registered criteria hold.
    pub verdict: EmergenceVerdict,
    /// Supplied signal-arm mutual-information p-value.
    pub signal_arm_p_value: f64,
    /// Supplied scrambled-arm mutual-information p-value.
    pub scrambled_arm_p_value: f64,
    /// Supplied behavioral conditioning effect delta.
    pub behavioral_effect_delta: f64,
}

/// Invalid measurements cannot establish either a positive or a negative result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CommunicationEvidenceError {
    /// The measurements cannot be attributed to an experiment.
    #[error("the study requires a scenario and configuration digest")]
    MissingIdentity,
    /// The reported signal arm cannot have used the registered channel layout.
    #[error("the study requires the registered three-band signal layout")]
    WrongSignalLayout,
    /// A significance estimate lies outside the probability domain.
    #[error("the signal and scrambled p-values must both be in [0, 1]")]
    InvalidProbability,
    /// The conditioning contrast is undefined or infinite.
    #[error("the behavioral conditioning effect must be finite")]
    NonFiniteEffect,
}

/// Evaluate supplied estimates against the three pre-registered criteria.
/// This does not establish that the complete study matrix was executed.
///
/// # Errors
/// Reject missing provenance, an incompatible signal arm or invalid estimates.
///
/// For valid inputs, returns `EmergenceVerdict::Positive` if and only if:
/// 1) `signal_mi_p_value < 0.01`
/// 2) `scrambled_mi_p_value >= 0.05`
/// 3) `behavioral_conditioning_delta > 0.05`
pub fn evaluate_study_emergence(
    signal_mi_p_value: f64,
    scrambled_mi_p_value: f64,
    behavioral_conditioning_delta: f64,
    scenario_id: &str,
    config_digest: &str,
    io_layout_version: u16,
    bands: u8,
) -> Result<CommunicationStudyReport, CommunicationEvidenceError> {
    if scenario_id.trim().is_empty() || config_digest.trim().is_empty() {
        return Err(CommunicationEvidenceError::MissingIdentity);
    }
    if bands != CommunicationStudyArm::Signal.expected_bands()
        || !crate::WorldIoLayout::new(bands).is_ok_and(|layout| layout.version == io_layout_version)
    {
        return Err(CommunicationEvidenceError::WrongSignalLayout);
    }
    if !(0.0..=1.0).contains(&signal_mi_p_value) || !(0.0..=1.0).contains(&scrambled_mi_p_value) {
        return Err(CommunicationEvidenceError::InvalidProbability);
    }
    if !behavioral_conditioning_delta.is_finite() {
        return Err(CommunicationEvidenceError::NonFiniteEffect);
    }
    let criterion_1 = signal_mi_p_value < 0.01;
    let criterion_2 = scrambled_mi_p_value >= 0.05;
    let criterion_3 = behavioral_conditioning_delta > 0.05;

    let verdict = if criterion_1 && criterion_2 && criterion_3 {
        EmergenceVerdict::Positive
    } else {
        EmergenceVerdict::Negative
    };

    Ok(CommunicationStudyReport {
        scenario_id: scenario_id.to_owned(),
        config_digest: config_digest.to_owned(),
        io_layout_version,
        bands,
        criterion_1_signal_mi: criterion_1,
        criterion_2_scrambled_null: criterion_2,
        criterion_3_behavioral_conditioning: criterion_3,
        verdict,
        signal_arm_p_value: signal_mi_p_value,
        scrambled_arm_p_value: scrambled_mi_p_value,
        behavioral_effect_delta: behavioral_conditioning_delta,
    })
}

/// Number of predeclared seeds in each communication-study arm.
pub const COMMUNICATION_STUDY_SEEDS_PER_ARM: usize = 10;

/// Fixed tick budget for every run in the pre-registered communication study.
pub const COMMUNICATION_STUDY_TICKS_PER_RUN: u64 = 100_000;

/// Total number of runs in the three-arm communication study.
pub const COMMUNICATION_STUDY_TOTAL_RUNS: usize = 3 * COMMUNICATION_STUDY_SEEDS_PER_ARM;

/// One arm of the pre-registered communication-emergence study.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommunicationStudyArm {
    /// Existing one-band channel.
    Legacy,
    /// Three-band channel whose emitter-to-listener mapping is preserved.
    Signal,
    /// Three-band channel with the matched-cost deterministic scramble enabled.
    ScrambledControl,
}

impl CommunicationStudyArm {
    const ALL: [Self; 3] = [Self::Legacy, Self::Signal, Self::ScrambledControl];

    const fn expected_bands(self) -> u8 {
        match self {
            Self::Legacy => crate::WorldIoLayout::DEFAULT.bands,
            Self::Signal | Self::ScrambledControl => 3,
        }
    }
}

/// Immutable design registered before any communication-study run begins.
///
/// Deserialized plans must call [`Self::validate`] before execution. The fixed
/// seed count, tick budget, and band counts make post-hoc extension observable
/// instead of allowing a study to keep running until it finds a preferred
/// result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunicationStudyPlan {
    /// Versioned scenario identifier, such as `sentinel-v1`.
    pub scenario_id: String,
    /// Canonically sorted root seeds used once in every arm.
    pub root_seeds: Vec<u64>,
    /// Completed ticks required from every run.
    pub ticks_per_run: u64,
    /// Band count for the legacy arm.
    pub legacy_bands: u8,
    /// Band count shared by the signal and scrambled-control arms.
    pub signal_bands: u8,
}

impl CommunicationStudyPlan {
    /// Build the fixed three-arm plan, sorting seed identity into canonical order.
    pub fn new(
        scenario_id: impl Into<String>,
        mut root_seeds: Vec<u64>,
    ) -> Result<Self, CommunicationStudyMatrixError> {
        root_seeds.sort_unstable();
        let plan = Self {
            scenario_id: scenario_id.into(),
            root_seeds,
            ticks_per_run: COMMUNICATION_STUDY_TICKS_PER_RUN,
            legacy_bands: CommunicationStudyArm::Legacy.expected_bands(),
            signal_bands: CommunicationStudyArm::Signal.expected_bands(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Reject a plan that changes the pre-registered sample count, stopping rule,
    /// or matched-cost arm layout.
    pub fn validate(&self) -> Result<(), CommunicationStudyMatrixError> {
        if self.scenario_id.trim().is_empty() {
            return Err(CommunicationStudyMatrixError::EmptyScenarioId);
        }
        if self.root_seeds.len() != COMMUNICATION_STUDY_SEEDS_PER_ARM {
            return Err(CommunicationStudyMatrixError::SeedCount {
                expected: COMMUNICATION_STUDY_SEEDS_PER_ARM,
                actual: self.root_seeds.len(),
            });
        }
        for pair in self.root_seeds.windows(2) {
            if pair[0] == pair[1] {
                return Err(CommunicationStudyMatrixError::DuplicateSeed { seed: pair[0] });
            }
            if pair[0] > pair[1] {
                return Err(CommunicationStudyMatrixError::NonCanonicalSeedOrder);
            }
        }
        if self.ticks_per_run != COMMUNICATION_STUDY_TICKS_PER_RUN {
            return Err(CommunicationStudyMatrixError::PlanTickBudget {
                expected: COMMUNICATION_STUDY_TICKS_PER_RUN,
                actual: self.ticks_per_run,
            });
        }
        if self.legacy_bands != CommunicationStudyArm::Legacy.expected_bands()
            || self.signal_bands != CommunicationStudyArm::Signal.expected_bands()
        {
            return Err(CommunicationStudyMatrixError::PlanBandLayout {
                legacy: self.legacy_bands,
                signal: self.signal_bands,
            });
        }
        Ok(())
    }
}

/// Provenance and completion identity for one arm/seed execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunicationStudyRunIdentity {
    /// Study arm executed by this run.
    pub arm: CommunicationStudyArm,
    /// Root seed from the pre-registered plan.
    pub root_seed: u64,
    /// Number of completed ticks, which must equal the stopping rule exactly.
    pub completed_ticks: u64,
    /// Digest of the resolved run configuration.
    pub config_digest: String,
    /// Version of the brain/world I/O layout.
    pub io_layout_version: u16,
    /// Active signalling-band count.
    pub bands: u8,
    /// Exact source/build identity shared by every matched arm.
    pub build_identity: String,
}

/// Canonically ordered, complete execution matrix for one pre-registered study.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedCommunicationStudyMatrix {
    /// Validated immutable plan.
    pub plan: CommunicationStudyPlan,
    /// All 30 runs ordered by arm and then root seed.
    pub runs: Vec<CommunicationStudyRunIdentity>,
    /// Exact source/build identity common to every run.
    pub build_identity: String,
}

/// Why a communication-study plan or execution matrix is inadmissible.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum CommunicationStudyMatrixError {
    /// The versioned scenario identity is absent.
    #[error("communication study scenario_id must not be empty")]
    EmptyScenarioId,
    /// The plan does not contain exactly ten seeds.
    #[error("communication study requires {expected} seeds per arm, got {actual}")]
    SeedCount {
        /// Required seed count.
        expected: usize,
        /// Supplied seed count.
        actual: usize,
    },
    /// A seed appears more than once in the pre-registration.
    #[error("communication study seed {seed} is duplicated")]
    DuplicateSeed {
        /// Duplicated seed.
        seed: u64,
    },
    /// A deserialized plan did not preserve canonical ascending seed order.
    #[error("communication study root_seeds must be strictly increasing")]
    NonCanonicalSeedOrder,
    /// The plan changed the fixed no-peeking stopping rule.
    #[error("communication study requires {expected} ticks per run, got {actual}")]
    PlanTickBudget {
        /// Required tick budget.
        expected: u64,
        /// Supplied tick budget.
        actual: u64,
    },
    /// The plan changed the matched-cost band layout.
    #[error(
        "communication study requires legacy=1 and signal/control=3 bands, got legacy={legacy}, signal={signal}"
    )]
    PlanBandLayout {
        /// Supplied legacy-arm band count.
        legacy: u8,
        /// Supplied signal/control band count.
        signal: u8,
    },
    /// The supplied matrix has the wrong number of runs.
    #[error("communication study requires {expected} total runs, got {actual}")]
    RunCount {
        /// Required total run count.
        expected: usize,
        /// Supplied total run count.
        actual: usize,
    },
    /// A run references a seed that was not pre-registered.
    #[error("communication study run uses unregistered seed {seed}")]
    UnregisteredSeed {
        /// Unexpected seed.
        seed: u64,
    },
    /// The same arm/seed cell appears twice.
    #[error("communication study duplicates arm {arm:?} seed {seed}")]
    DuplicateRun {
        /// Duplicated arm.
        arm: CommunicationStudyArm,
        /// Duplicated seed.
        seed: u64,
    },
    /// One pre-registered arm/seed cell is absent.
    #[error("communication study is missing arm {arm:?} seed {seed}")]
    MissingRun {
        /// Missing arm.
        arm: CommunicationStudyArm,
        /// Missing seed.
        seed: u64,
    },
    /// A run stopped early or extended past the pre-registered budget.
    #[error(
        "communication study arm {arm:?} seed {seed} completed {actual} ticks, expected {expected}"
    )]
    RunTickBudget {
        /// Affected arm.
        arm: CommunicationStudyArm,
        /// Affected seed.
        seed: u64,
        /// Required completed tick count.
        expected: u64,
        /// Reported completed tick count.
        actual: u64,
    },
    /// A run used the wrong band count for its arm.
    #[error("communication study arm {arm:?} seed {seed} used {actual} bands, expected {expected}")]
    RunBandCount {
        /// Affected arm.
        arm: CommunicationStudyArm,
        /// Affected seed.
        seed: u64,
        /// Required band count.
        expected: u8,
        /// Reported band count.
        actual: u8,
    },
    /// The arm claims a version incompatible with its band count.
    #[error(
        "communication study arm {arm:?} seed {seed} used layout {actual}, expected {expected}"
    )]
    RunLayoutVersion {
        /// Affected arm.
        arm: CommunicationStudyArm,
        /// Affected seed.
        seed: u64,
        /// Canonical protocol version for this arm.
        expected: u16,
        /// Reported protocol version.
        actual: u16,
    },
    /// A run omitted its config digest.
    #[error("communication study arm {arm:?} seed {seed} has an empty config digest")]
    EmptyConfigDigest {
        /// Affected arm.
        arm: CommunicationStudyArm,
        /// Affected seed.
        seed: u64,
    },
    /// A run omitted its exact build identity.
    #[error("communication study arm {arm:?} seed {seed} has an empty build identity")]
    EmptyBuildIdentity {
        /// Affected arm.
        arm: CommunicationStudyArm,
        /// Affected seed.
        seed: u64,
    },
    /// Matched arms were executed from different source/build identities.
    #[error("communication study build identity mismatch: expected {expected}, got {actual}")]
    BuildIdentityMismatch {
        /// Identity established by the first canonical run.
        expected: String,
        /// Conflicting identity.
        actual: String,
    },
}

/// Validate that a study executed exactly its pre-registered 3x10 matrix.
///
/// The returned order is independent of completion order, making its serialized
/// bytes deterministic. This validates execution identity only; estimator rows
/// and the positive/negative scientific verdict remain separate so a complete
/// negative study is still an admissible artifact.
pub fn validate_communication_study_matrix(
    plan: &CommunicationStudyPlan,
    runs: &[CommunicationStudyRunIdentity],
) -> Result<ValidatedCommunicationStudyMatrix, CommunicationStudyMatrixError> {
    plan.validate()?;
    if runs.len() != COMMUNICATION_STUDY_TOTAL_RUNS {
        return Err(CommunicationStudyMatrixError::RunCount {
            expected: COMMUNICATION_STUDY_TOTAL_RUNS,
            actual: runs.len(),
        });
    }

    let registered_seeds: BTreeSet<u64> = plan.root_seeds.iter().copied().collect();
    let mut by_identity = BTreeMap::new();

    for run in runs {
        if !registered_seeds.contains(&run.root_seed) {
            return Err(CommunicationStudyMatrixError::UnregisteredSeed {
                seed: run.root_seed,
            });
        }
        if run.completed_ticks != plan.ticks_per_run {
            return Err(CommunicationStudyMatrixError::RunTickBudget {
                arm: run.arm,
                seed: run.root_seed,
                expected: plan.ticks_per_run,
                actual: run.completed_ticks,
            });
        }
        let expected_bands = run.arm.expected_bands();
        let layout = crate::WorldIoLayout::new(run.bands)
            .ok()
            .filter(|layout| layout.bands == expected_bands)
            .ok_or(CommunicationStudyMatrixError::RunBandCount {
                arm: run.arm,
                seed: run.root_seed,
                expected: expected_bands,
                actual: run.bands,
            })?;
        if run.io_layout_version != layout.version {
            return Err(CommunicationStudyMatrixError::RunLayoutVersion {
                arm: run.arm,
                seed: run.root_seed,
                expected: layout.version,
                actual: run.io_layout_version,
            });
        }
        if run.config_digest.trim().is_empty() {
            return Err(CommunicationStudyMatrixError::EmptyConfigDigest {
                arm: run.arm,
                seed: run.root_seed,
            });
        }
        if run.build_identity.trim().is_empty() {
            return Err(CommunicationStudyMatrixError::EmptyBuildIdentity {
                arm: run.arm,
                seed: run.root_seed,
            });
        }

        let key = (run.arm, run.root_seed);
        if by_identity.insert(key, run.clone()).is_some() {
            return Err(CommunicationStudyMatrixError::DuplicateRun {
                arm: run.arm,
                seed: run.root_seed,
            });
        }
    }

    for arm in CommunicationStudyArm::ALL {
        for &seed in &plan.root_seeds {
            if !by_identity.contains_key(&(arm, seed)) {
                return Err(CommunicationStudyMatrixError::MissingRun { arm, seed });
            }
        }
    }

    let build_identity = by_identity
        .values()
        .next()
        .map(|run| run.build_identity.clone())
        .ok_or(CommunicationStudyMatrixError::RunCount {
            expected: COMMUNICATION_STUDY_TOTAL_RUNS,
            actual: 0,
        })?;
    for run in by_identity.values() {
        if run.build_identity != build_identity {
            return Err(CommunicationStudyMatrixError::BuildIdentityMismatch {
                expected: build_identity,
                actual: run.build_identity.clone(),
            });
        }
    }

    Ok(ValidatedCommunicationStudyMatrix {
        plan: plan.clone(),
        runs: by_identity.into_values().collect(),
        build_identity,
    })
}

/// Configuration parameters for Mutual Information estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiParams {
    /// Number of uniform discretization bins (default 8, max 32).
    pub bins: usize,
    /// Surrogate budget (default 200). Circular tests use at most the available distinct shifts.
    pub surrogate_runs: usize,
    /// Number of bootstrap iterations for CI (default 1000).
    pub bootstrap_runs: usize,
    /// Seed for reproducible surrogate and bootstrap PRNG.
    pub seed: u64,
}

/// The null distribution a p-value is tested against (bd-r4ja).
///
/// The two are NOT interchangeable and the right choice depends on the data, which is why this is
/// an explicit caller decision recorded on every estimate rather than something the estimator
/// picks. An earlier version silently substituted a permutation null for short series, so the
/// meaning of a p-value depended on a sample-size branch no caller could see; that substitution is
/// what bd-r4ja removed. Offering the choice openly and reporting which one ran is the opposite of
/// that defect, not a return to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SurrogateKind {
    /// Circularly shift the emitter against the receiver.
    ///
    /// Preserves each series' own autocorrelation and destroys only the cross-series alignment, so
    /// it asks "is this dependence more than the series' own structure explains". Required for
    /// autocorrelated data, which is most population-dynamics signal, and therefore the default.
    #[default]
    CircularShift,
    /// Randomly re-pair the two series, destroying temporal structure entirely.
    ///
    /// The textbook permutation test. It is the more powerful null when the samples really are
    /// i.i.d., because it does not spend any of the null's variance preserving structure that is
    /// not there. It is ANTI-CONSERVATIVE on autocorrelated data -- see
    /// `bd_r4ja_iid_shuffle_null_manufactures_significance_the_circular_null_avoids`, which
    /// measures exactly that failure -- so choosing it is an assertion about the data.
    PairingPermutation,
}

impl SurrogateKind {
    /// Stable identity for the estimate's provenance record.
    #[must_use]
    pub const fn identity(self) -> &'static str {
        match self {
            Self::CircularShift => SURROGATE_IDENTITY,
            Self::PairingPermutation => PAIRING_PERMUTATION_IDENTITY,
        }
    }
}

impl Default for MiParams {
    fn default() -> Self {
        Self {
            bins: 8,
            surrogate_runs: 200,
            bootstrap_runs: 1000,
            seed: 0x4D49_5345_4544,
        }
    }
}

/// Smallest series length admitting a non-degenerate circular time-shift surrogate (bd-r4ja).
///
/// The shift is drawn from `k_min..=k_max`, where `k_min` is the series' measured decorrelation
/// lag (see [`decorrelation_lag`]) and `k_max = n - k_min`. That range is empty until `n > 2` even
/// at the smallest possible lag, so below this a circular surrogate cannot be formed at all and
/// the estimator must refuse rather than fall back to a different null.
///
/// The measured lag is bounded above by `n/4` so a degenerate series still receives its point
/// estimate: a perfectly periodic signal never decorrelates under any shift, but its mutual
/// information is still well defined, and only its p-value is uninformative.
pub const MIN_CIRCULAR_SURROGATE_SAMPLES: usize = 3;

/// Largest bin count the dense estimators will allocate for (bd-r4ja).
///
/// Transfer entropy builds a dense `bins^3` joint histogram, so an unvalidated bin count is an
/// unbounded allocation driven by caller input: `bins = 1024` asks for a billion cells. The
/// ceiling matches [`compute_mi`]'s existing `2..=32` contract, keeping the worst case at
/// `32^3 = 32768` cells, and it must be enforced BEFORE the allocation, not after.
pub const MAX_ESTIMATOR_BINS: usize = 32;

/// Base estimator identity reported by both [`compute_mi`] and [`compute_te`] (bd-r4ja).
pub const ESTIMATOR_IDENTITY: &str = "plug-in";

/// Bias correction identity reported by both [`compute_mi`] and [`compute_te`] (bd-r4ja).
pub const CORRECTION_IDENTITY: &str = "miller-madow";

/// Null-distribution identity reported by both estimators (bd-r4ja).
///
/// There is exactly one null now. The i.i.d.-shuffle branch that used to replace it for short
/// series was removed in favour of an explicit refusal, so this constant is a guarantee rather
/// than a label on a branch.
pub const SURROGATE_IDENTITY: &str = "circular-shift";

/// Null-distribution identity for the permutation surrogate (bd-r4ja).
pub const PAIRING_PERMUTATION_IDENTITY: &str = "pairing-permutation";

/// The `bins + 1` boundaries of the uniform discretization over `[0.0, 1.0]` (bd-r4ja).
///
/// Mirrors [`discretize`], which clamps to that closed interval and splits it evenly. Reported on
/// every estimate so a stored record stays interpretable if the binning strategy ever changes.
// Bin counts are capped at MAX_ESTIMATOR_BINS and series lengths are far below 2^52, so every
// cast here is exact.
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn uniform_bin_edges(bins: usize) -> Vec<f64> {
    (0..=bins).map(|i| i as f64 / bins as f64).collect()
}

/// First lag at which a series' sample autocorrelation falls inside the white-noise band
/// `2/sqrt(n)`, capped at `max_lag` (bd-r4ja).
///
/// The circular-shift null is only a valid null if the shifted copy is decorrelated from the
/// original. The previous fixed `n/10` offset asserted that without measuring it, and it is wrong
/// in both directions: for a strongly autocorrelated series `n/10` can be shorter than the
/// decorrelation time, so the "null" still carries the very dependence it exists to remove and
/// the test loses power; for white noise it needlessly shrinks the space of admissible shifts.
///
/// A constant series has no autocorrelation structure to respect -- every shift is equivalent --
/// so it reports lag 1 rather than dividing by a zero variance.
// Series lengths are far below 2^52, so the length casts below are exact.
#[allow(clippy::cast_precision_loss)]
fn decorrelation_lag(series: &[f64], max_lag: usize) -> usize {
    let n = series.len();
    if n < 3 || max_lag == 0 {
        return 1;
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let variance: f64 = series.iter().map(|v| (v - mean) * (v - mean)).sum();
    if variance <= 0.0 {
        return 1;
    }
    let band = 2.0 / (n as f64).sqrt();
    for lag in 1..=max_lag {
        let covariance: f64 = (0..n - lag)
            .map(|i| (series[i] - mean) * (series[i + lag] - mean))
            .sum();
        if (covariance / variance).abs() <= band {
            return lag;
        }
    }
    max_lag
}

/// Computes discretized bin index for `v` in `[0.0, 1.0]` over `bins`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "uniform binning uses floating multiplication followed by a floored saturating index conversion; preserve the public boundary and NaN behavior"
)]
pub fn discretize(v: f64, bins: usize) -> usize {
    if v <= 0.0 {
        0
    } else if v >= 1.0 {
        bins - 1
    } else {
        ((v * (bins as f64)).floor() as usize).min(bins - 1)
    }
}

/// Computes Mutual Information between `emitter` and `receiver` series.
pub fn compute_mi(
    emitter: &[f64],
    receiver: &[f64],
    params: &MiParams,
) -> Result<MiEstimate, InfoTheoryError> {
    compute_mi_with_surrogate(emitter, receiver, params, SurrogateKind::CircularShift)
}

/// Mutual information tested against an explicitly chosen null (bd-r4ja).
///
/// The null is a positional argument rather than a field on [`MiParams`] on purpose: choosing
/// [`SurrogateKind::PairingPermutation`] is a scientific assertion that the samples are i.i.d.,
/// and an assertion that strong should be visible at the call site instead of defaulting quietly
/// inside a struct literal. [`compute_mi`] is the safe default and picks the circular shift.
///
/// # Errors
/// Propagates every validation error [`compute_mi`] can return.
pub fn compute_mi_with_surrogate(
    emitter: &[f64],
    receiver: &[f64],
    params: &MiParams,
    surrogate: SurrogateKind,
) -> Result<MiEstimate, InfoTheoryError> {
    if emitter.len() != receiver.len() {
        return Err(InfoTheoryError::LengthMismatch {
            len_a: emitter.len(),
            len_b: receiver.len(),
        });
    }

    // Reject caller-supplied widths before squaring them for the sample floor.
    if params.bins < 2 || params.bins > MAX_ESTIMATOR_BINS {
        return Err(InfoTheoryError::InvalidBinCount(params.bins));
    }

    let n = emitter.len();
    let min_required = params.bins * params.bins * 2;
    let sufficient = n >= min_required;

    if n == 0 {
        return Err(InfoTheoryError::InsufficientSamples {
            have: 0,
            need: min_required,
        });
    }

    let mut saturated_count = 0usize;
    for (&e, &r) in emitter.iter().zip(receiver.iter()) {
        if !e.is_finite() || !r.is_finite() {
            return Err(InfoTheoryError::NonFiniteInput);
        }
        let be = discretize(e, params.bins);
        let br = discretize(r, params.bins);
        if be == 0 || be == params.bins - 1 || br == 0 || br == params.bins - 1 {
            saturated_count += 1;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the saturation report is an f64 ratio of integer sample counts, not an exact integer identity"
    )]
    let saturated_fraction = saturated_count as f64 / n as f64;

    let b = params.bins;
    // bd-r4ja: the reported point estimate keeps the non-negativity floor -- mutual information
    // cannot be negative -- while the unclamped value is carried alongside it for bias work.
    let (plugin, corrected_unclamped) = calc_mi_mm(emitter, receiver, b);
    let corrected = corrected_unclamped.max(0.0);

    // Surrogate null: Circular Time-Shift
    let mut rng = SmallRngStream::seed_from_u64(params.seed);
    let r_runs = params.surrogate_runs.max(1);
    let mut surrogates = Vec::new();
    let mut ge_count = 0usize;

    // bd-r4ja: the minimum shift is the emitter's measured decorrelation lag, not a fixed n/10,
    // bounded above by n/4 so the shift range stays non-empty.
    //
    // The bound is not cosmetic. A perfectly periodic series -- the analytic copy-channel fixture
    // below is `i % 2` -- has |autocorrelation| = 1 at every lag and never enters the white-noise
    // band, so an unbounded lag would collapse the range and refuse the call. That would be the
    // wrong answer: the point estimate is perfectly well defined (exactly 1 bit for that fixture)
    // and only the NULL is degenerate. Refusing the estimate because the surrogate is weak
    // conflates two separate things. A series with no decorrelating shift still gets its estimate;
    // its p-value simply approaches 1, which is the honest report that a circular null cannot
    // distinguish this dependence from the series' own structure.
    let k_min = decorrelation_lag(emitter, n / 2).clamp(1, (n / 4).max(1));
    let k_max = n.saturating_sub(k_min);

    // bd-r4ja: an explicitly requested permutation null re-pairs the series instead of shifting
    // it. This is the caller asserting the samples are i.i.d.; it is NOT the silent short-series
    // fallback that was removed, which is why it is unconditional here and reported on the
    // estimate as `surrogate_kind`.
    if surrogate == SurrogateKind::PairingPermutation {
        let mut permuted = emitter.to_vec();
        for _ in 0..r_runs {
            for i in (1..n).rev() {
                let j = rng.random_range(0..=i);
                permuted.swap(i, j);
            }
            let (_, surr_corr) = calc_mi_mm(&permuted, receiver, b);
            let surr_corr = surr_corr.max(0.0);
            surrogates.push(surr_corr);
            if surr_corr >= corrected {
                ge_count += 1;
            }
        }
    } else if k_max > k_min {
        let mut shifted = vec![0.0f64; n];
        for shift in circular_shifts(k_min, k_max, r_runs, &mut rng) {
            for i in 0..n {
                shifted[i] = emitter[(i + shift) % n];
            }
            // Clamped to keep the p-value comparison exactly as it was: surrogate and observed are
            // both floored, so this change exposes the raw value without moving any p-value.
            let (_, surr_corr) = calc_mi_mm(&shifted, receiver, b);
            let surr_corr = surr_corr.max(0.0);
            surrogates.push(surr_corr);
            if surr_corr >= corrected {
                ge_count += 1;
            }
        }
    } else {
        // bd-r4ja: refuse rather than substitute an i.i.d. shuffle. The two nulls are not
        // interchangeable. A circular shift preserves each series' autocorrelation and destroys
        // only the cross-series alignment, so it tests "is this dependence more than the series'
        // own structure explains". A shuffle destroys autocorrelation as well, making the null
        // distribution narrower than the data warrants and the resulting p-value
        // anti-conservative -- it manufactures significance for autocorrelated signals, which is
        // exactly the population-dynamics case this module exists to measure. Silently swapping
        // one for the other reports a p-value whose meaning depends on a sample-size branch the
        // caller never sees.
        return Err(InfoTheoryError::SurrogateInfeasible {
            samples: n,
            need: MIN_CIRCULAR_SURROGATE_SAMPLES,
        });
    }

    let (p_value, surrogate_stats) = summarize_surrogates(&surrogates, ge_count);
    let bootstrap = BootstrapDesign::for_series(n, params.bootstrap_runs, surrogate);
    let (ci_lo, ci_hi) = bootstrap_mi(emitter, receiver, b, bootstrap, &mut rng);

    Ok(MiEstimate {
        bits_plugin: plugin,
        bits_corrected: corrected,
        bits_corrected_unclamped: corrected_unclamped,
        n,
        bins: b,
        estimator: Cow::Borrowed(ESTIMATOR_IDENTITY),
        correction: Cow::Borrowed(CORRECTION_IDENTITY),
        // bd-r4ja: reports the null that actually ran, not a constant.
        surrogate_kind: Cow::Borrowed(surrogate.identity()),
        surrogate_seed: params.seed,
        bin_edges: uniform_bin_edges(b),
        surrogate: surrogate_stats,
        p_value,
        bootstrap: Some(bootstrap),
        ci_lo,
        ci_hi,
        sufficient,
        saturated_fraction,
    })
}

/// Distinct admissible circular alignments. When the budget covers the finite
/// null, enumerate it exactly. The unshifted observation supplies the +1 in
/// the p-value. Duplicating an offset cannot improve a window's resolution.
fn circular_shifts(
    minimum: usize,
    maximum: usize,
    budget: usize,
    rng: &mut SmallRngStream,
) -> Vec<usize> {
    let available = maximum - minimum + 1;
    if budget >= available {
        (minimum..=maximum).collect()
    } else {
        rand::seq::index::sample(rng, available, budget)
            .into_iter()
            .map(|offset| minimum + offset)
            .collect()
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "surrogate probabilities and moments are f64 estimates of integer run counts; retain the existing ratio and reduction order"
)]
fn summarize_surrogates(surrogates: &[f64], ge_count: usize) -> (f64, SurrogateStats) {
    let r_runs = surrogates.len();
    let p_value = (1.0 + ge_count as f64) / (r_runs as f64 + 1.0);
    let surr_sum: f64 = surrogates.iter().sum();
    let surr_mean = surr_sum / r_runs as f64;
    let surr_var: f64 = surrogates
        .iter()
        .map(|v| (v - surr_mean) * (v - surr_mean))
        .sum::<f64>()
        / r_runs as f64;
    let surr_sd = surr_var.sqrt();
    let mut sorted_surr = surrogates.to_vec();
    sorted_surr.sort_by(f64::total_cmp);
    let q95 = sorted_quantile(&sorted_surr, 0.95);
    (
        p_value,
        SurrogateStats {
            r: r_runs,
            mean: surr_mean,
            sd: surr_sd,
            q95,
        },
    )
}

// Callers supply nonempty sorted samples and one of the fixed 0.025, 0.95, 0.975 quantiles.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the estimator's quantile convention is floor(f64 sample count times quantile), clamped to the final sample; integer reformulation can select a different boundary"
)]
fn sorted_quantile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() as f64) * quantile).floor() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn bootstrap_mi(
    emitter: &[f64],
    receiver: &[f64],
    bins: usize,
    bootstrap: BootstrapDesign,
    rng: &mut SmallRngStream,
) -> (f64, f64) {
    let n = emitter.len();
    let boot_runs = bootstrap.replicates;
    let mut boot_mis = Vec::with_capacity(boot_runs);
    let mut boot_e = vec![0.0f64; n];
    let mut boot_r = vec![0.0f64; n];
    for _ in 0..boot_runs {
        bootstrap.sample_rows(n, rng, |i, idx| {
            boot_e[i] = emitter[idx];
            boot_r[i] = receiver[idx];
        });
        let (_, b_corr) = calc_mi_mm(&boot_e, &boot_r, bins);
        boot_mis.push(b_corr.max(0.0));
    }
    boot_mis.sort_by(f64::total_cmp);
    (
        sorted_quantile(&boot_mis, 0.025),
        sorted_quantile(&boot_mis, 0.975),
    )
}

/// Helper calculating plug-in and Miller-Madow corrected MI.
#[expect(
    clippy::cast_precision_loss,
    reason = "the plug-in and Miller-Madow estimators convert integer histogram frequencies to f64 probabilities; the report retains exact sample counts separately"
)]
fn calc_mi_mm(emitter: &[f64], receiver: &[f64], b: usize) -> (f64, f64) {
    let n = emitter.len() as f64;
    let mut joint = vec![0usize; b * b];
    let mut margin_e = vec![0usize; b];
    let mut margin_r = vec![0usize; b];

    for (&e, &r) in emitter.iter().zip(receiver.iter()) {
        let be = discretize(e, b);
        let br = discretize(r, b);
        joint[be * b + br] += 1;
        margin_e[be] += 1;
        margin_r[br] += 1;
    }

    let mut plugin = 0.0f64;
    let mut occupied_joint = 0usize;
    for be in 0..b {
        for br in 0..b {
            let count = joint[be * b + br];
            if count > 0 {
                occupied_joint += 1;
                let joint_probability = count as f64 / n;
                let emitter_probability = margin_e[be] as f64 / n;
                let receiver_probability = margin_r[br] as f64 / n;
                #[expect(
                    clippy::suboptimal_flops,
                    reason = "MI is accumulated in deterministic bin order with separately rounded multiplication and addition; FMA can change reported estimator bits"
                )]
                {
                    plugin += joint_probability
                        * (joint_probability / (emitter_probability * receiver_probability)).log2();
                }
            }
        }
    }

    let occupied_emitter = margin_e.iter().filter(|&&c| c > 0).count();
    let occupied_receiver = margin_r.iter().filter(|&&c| c > 0).count();

    let mm_correction =
        (occupied_joint as f64 - occupied_emitter as f64 - occupied_receiver as f64 + 1.0)
            / (2.0 * n * std::f64::consts::LN_2);

    // bd-r4ja: returns the correction UNCLAMPED. Callers that report a point estimate apply the
    // non-negativity floor themselves; callers that measure bias must not, because averaging
    // `max(0, x)` estimates `E[max(0, X)]`, which is strictly greater than `E[X]` whenever the
    // distribution has negative mass. bd-270k measured 29 of 100 runs hitting that floor on
    // independent noise, so the difference is not a rounding detail.
    (plugin.max(0.0), plugin - mm_correction)
}

/// Computes Transfer Entropy `TE(E -> R)` given emitter and receiver series.
pub fn compute_te(
    emitter: &[f64],
    receiver: &[f64],
    params: &MiParams,
) -> Result<TeEstimate, InfoTheoryError> {
    compute_te_with_surrogate(emitter, receiver, params, SurrogateKind::CircularShift)
}

/// Transfer entropy tested against an explicitly chosen null (bd-r4ja).
///
/// Exists for symmetry with [`compute_mi_with_surrogate`] and so the refusal below is reachable
/// and testable rather than a comment nobody can exercise.
///
/// # Errors
/// Returns [`InfoTheoryError::SurrogateUnsupported`] for
/// [`SurrogateKind::PairingPermutation`], plus every validation error [`compute_te`] can return.
pub fn compute_te_with_surrogate(
    emitter: &[f64],
    receiver: &[f64],
    params: &MiParams,
    surrogate: SurrogateKind,
) -> Result<TeEstimate, InfoTheoryError> {
    if emitter.len() != receiver.len() {
        return Err(InfoTheoryError::LengthMismatch {
            len_a: emitter.len(),
            len_b: receiver.len(),
        });
    }

    // bd-r4ja: transfer entropy refuses the permutation null rather than silently running a
    // circular shift instead. TE is a statement about temporal structure, and a pairing
    // permutation destroys exactly that structure -- the resulting "null" would not be a null for
    // the quantity being measured. Ignoring the caller's choice and reporting a p-value against a
    // different null than the one requested is the precise defect this bead exists to remove.
    if surrogate == SurrogateKind::PairingPermutation {
        return Err(InfoTheoryError::SurrogateUnsupported {
            estimator: "transfer entropy",
            requested: PAIRING_PERMUTATION_IDENTITY,
            why: "a pairing permutation destroys the temporal structure transfer entropy measures",
        });
    }

    // bd-r4ja: validate the bin count BEFORE anything allocates. `calc_te_mm` builds a dense
    // `bins^3` histogram, so an unchecked caller-supplied count is an unbounded allocation.
    // `compute_mi` already enforced this range; transfer entropy did not, despite being the
    // path that cubes it.
    if params.bins < 2 || params.bins > MAX_ESTIMATOR_BINS {
        return Err(InfoTheoryError::InvalidBinCount(params.bins));
    }

    let raw_n = emitter.len();
    // A triplet needs two consecutive samples; the surrogate then needs a shiftable series.
    if raw_n < MIN_CIRCULAR_SURROGATE_SAMPLES + 1 {
        return Err(InfoTheoryError::InsufficientSamples {
            have: raw_n,
            need: MIN_CIRCULAR_SURROGATE_SAMPLES + 1,
        });
    }

    // Triplets: (R_{t+1}, E_t, R_t) for t in 0..N-1
    let n = raw_n - 1;
    let b = params.bins;
    let min_required = b * b * b * 5;
    let sufficient = n >= min_required;

    let mut r_next = Vec::with_capacity(n);
    let mut e_curr = Vec::with_capacity(n);
    let mut r_curr = Vec::with_capacity(n);

    for t in 0..n {
        let e_t = emitter[t];
        let r_t = receiver[t];
        let r_tp1 = receiver[t + 1];
        if !e_t.is_finite() || !r_t.is_finite() || !r_tp1.is_finite() {
            return Err(InfoTheoryError::NonFiniteInput);
        }
        e_curr.push(e_t);
        r_curr.push(r_t);
        r_next.push(r_tp1);
    }

    let te_bits = calc_te_mm(&r_next, &e_curr, &r_curr, b);

    // Surrogate null: Circular shift of E_curr relative to R
    let mut rng = SmallRngStream::seed_from_u64(params.seed);
    let r_runs = params.surrogate_runs.max(1);
    let mut surrogates = Vec::new();
    let mut ge_count = 0usize;

    // bd-r4ja: same autocorrelation-grounded, n/4-bounded offset as `compute_mi`, measured on the
    // series that actually gets shifted -- the emitter's current-value column.
    let k_min = decorrelation_lag(&e_curr, n / 2).clamp(1, (n / 4).max(1));
    let k_max = n.saturating_sub(k_min);
    let mut shifted_e = vec![0.0f64; n];

    if k_max > k_min {
        for shift in circular_shifts(k_min, k_max, r_runs, &mut rng) {
            for i in 0..n {
                shifted_e[i] = e_curr[(i + shift) % n];
            }
            let surr_te = calc_te_mm(&r_next, &shifted_e, &r_curr, b);
            surrogates.push(surr_te);
            if surr_te >= te_bits {
                ge_count += 1;
            }
        }
    } else {
        // bd-r4ja: same refusal as `compute_mi`. Transfer entropy is a statement about temporal
        // structure, so replacing the circular-shift null with a shuffle here is worse still: it
        // destroys the very autocorrelation the estimator conditions on.
        return Err(InfoTheoryError::SurrogateInfeasible {
            samples: n,
            need: MIN_CIRCULAR_SURROGATE_SAMPLES,
        });
    }

    let (p_value, surrogate_stats) = summarize_surrogates(&surrogates, ge_count);
    let bootstrap = BootstrapDesign::for_series(n, params.bootstrap_runs, surrogate);
    let (ci_lo, ci_hi) = bootstrap_te(&r_next, &e_curr, &r_curr, b, bootstrap, &mut rng);

    Ok(TeEstimate {
        te_bits,
        n,
        bins: b,
        estimator: Cow::Borrowed(ESTIMATOR_IDENTITY),
        correction: Cow::Borrowed(CORRECTION_IDENTITY),
        surrogate_kind: Cow::Borrowed(SURROGATE_IDENTITY),
        surrogate_seed: params.seed,
        bin_edges: uniform_bin_edges(b),
        surrogate: surrogate_stats,
        p_value,
        bootstrap: Some(bootstrap),
        ci_lo,
        ci_hi,
        sufficient,
    })
}

fn bootstrap_te(
    r_next: &[f64],
    e_curr: &[f64],
    r_curr: &[f64],
    bins: usize,
    bootstrap: BootstrapDesign,
    rng: &mut SmallRngStream,
) -> (f64, f64) {
    let n = r_next.len();
    let boot_runs = bootstrap.replicates;
    let mut boot_tes = Vec::with_capacity(boot_runs);
    let mut boot_next_receiver = vec![0.0f64; n];
    let mut boot_emitter = vec![0.0f64; n];
    let mut boot_current_receiver = vec![0.0f64; n];
    for _ in 0..boot_runs {
        bootstrap.sample_rows(n, rng, |i, idx| {
            boot_next_receiver[i] = r_next[idx];
            boot_emitter[i] = e_curr[idx];
            boot_current_receiver[i] = r_curr[idx];
        });
        let b_te = calc_te_mm(
            &boot_next_receiver,
            &boot_emitter,
            &boot_current_receiver,
            bins,
        );
        boot_tes.push(b_te);
    }
    boot_tes.sort_by(f64::total_cmp);
    (
        sorted_quantile(&boot_tes, 0.025),
        sorted_quantile(&boot_tes, 0.975),
    )
}

/// Helper calculating TE with Miller-Madow bias correction.
#[expect(
    clippy::cast_precision_loss,
    reason = "the transfer-entropy estimator converts integer histogram frequencies to f64 probabilities; the report retains exact sample counts separately"
)]
fn calc_te_mm(r_next: &[f64], e_curr: &[f64], r_curr: &[f64], b: usize) -> f64 {
    let n = r_next.len() as f64;
    let mut counts_3d = vec![0usize; b * b * b];
    let mut counts_rn_rc = vec![0usize; b * b];
    let mut counts_ec_rc = vec![0usize; b * b];
    let mut counts_rc = vec![0usize; b];

    for i in 0..r_next.len() {
        let brn = discretize(r_next[i], b);
        let bec = discretize(e_curr[i], b);
        let brc = discretize(r_curr[i], b);

        counts_3d[brn * b * b + bec * b + brc] += 1;
        counts_rn_rc[brn * b + brc] += 1;
        counts_ec_rc[bec * b + brc] += 1;
        counts_rc[brc] += 1;
    }

    let mut plugin = 0.0f64;
    for brn in 0..b {
        for bec in 0..b {
            for brc in 0..b {
                let c_3d = counts_3d[brn * b * b + bec * b + brc];
                if c_3d > 0 {
                    let p_3d = c_3d as f64 / n;
                    let p_rn_rc = counts_rn_rc[brn * b + brc] as f64 / n;
                    let p_ec_rc = counts_ec_rc[bec * b + brc] as f64 / n;
                    let p_rc = counts_rc[brc] as f64 / n;

                    let arg = (p_3d * p_rc) / (p_rn_rc * p_ec_rc);
                    if arg > 0.0 {
                        #[expect(
                            clippy::suboptimal_flops,
                            reason = "TE is accumulated in deterministic bin order with separately rounded multiplication and addition; FMA can change reported estimator bits"
                        )]
                        {
                            plugin += p_3d * arg.log2();
                        }
                    }
                }
            }
        }
    }

    let k_3d = counts_3d.iter().filter(|&&c| c > 0).count();
    let k_rn_rc = counts_rn_rc.iter().filter(|&&c| c > 0).count();
    let k_ec_rc = counts_ec_rc.iter().filter(|&&c| c > 0).count();
    let k_rc = counts_rc.iter().filter(|&&c| c > 0).count();

    let mm_bias = (k_3d as f64 - k_rn_rc as f64 - k_ec_rc as f64 + k_rc as f64)
        / (2.0 * n * std::f64::consts::LN_2);
    (plugin - mm_bias).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_intervals_preserve_adjacent_rows_and_report_their_design() {
        let design = BootstrapDesign::for_series(35, 28, SurrogateKind::CircularShift);
        assert_eq!(design.block_length, 4);
        let mut rows = [usize::MAX; 35];
        design.sample_rows(35, &mut SmallRngStream::seed_from_u64(17), |out, src| {
            rows[out] = src;
        });
        for block in rows.chunks(4) {
            assert!(block.iter().all(|row| *row < 35));
            assert!(block.windows(2).all(|pair| pair[1] == (pair[0] + 1) % 35));
        }

        // Persistent runs of binary joint outcomes. Row-wise resampling
        // loses the sampling variability contributed by consecutive ticks.
        let emitter: Vec<_> = (0..512).map(|i| f64::from((i / 64) % 2)).collect();
        let receiver: Vec<_> = emitter
            .iter()
            .enumerate()
            .map(|(i, &e)| if matches!(i / 64, 2 | 5) { 1.0 - e } else { e })
            .collect();
        let params = MiParams {
            bins: 2,
            surrogate_runs: 20,
            bootstrap_runs: 256,
            seed: 17,
        };
        let temporal = compute_mi(&emitter, &receiver, &params).unwrap();
        let iid = compute_mi_with_surrogate(
            &emitter,
            &receiver,
            &params,
            SurrogateKind::PairingPermutation,
        )
        .unwrap();
        assert_eq!(temporal.bits_corrected, iid.bits_corrected);
        assert_eq!(temporal.bootstrap.unwrap().block_length, 8);
        assert_eq!(iid.bootstrap.unwrap().method, BootstrapMethod::PairedRows);
        assert_eq!(iid.bootstrap.unwrap().block_length, 1);
        assert!(temporal.ci_hi - temporal.ci_lo > 1.5 * (iid.ci_hi - iid.ci_lo));
        let te = compute_te(&emitter, &receiver, &params).unwrap();
        let te_bootstrap = te.bootstrap.unwrap();
        assert_eq!(te_bootstrap.method, BootstrapMethod::CircularMovingBlocks);
        assert_eq!(te_bootstrap.block_length, 8);
        assert_eq!(te_bootstrap.replicates, 256);

        let mut old = serde_json::to_value(&temporal).unwrap();
        old.as_object_mut().unwrap().remove("bootstrap");
        let restored: MiEstimate = serde_json::from_value(old.clone()).unwrap();
        assert!(restored.bootstrap.is_none());
        assert_eq!(serde_json::to_value(restored).unwrap(), old);
    }

    #[test]
    fn finite_circular_null_cannot_manufacture_significance_by_repeating_shifts() {
        let emitter = [
            0., 0., 1., 0., 1., 1., 0., 1., 0., 0., 0., 1., 1., 1., 0., 1.,
        ];
        let receiver: Vec<_> = std::iter::once(0.0)
            .chain(emitter.iter().copied().take(emitter.len() - 1))
            .collect();
        let params = MiParams {
            bins: 2,
            surrogate_runs: 5000,
            bootstrap_runs: 10,
            seed: 27,
        };
        let mi = compute_mi(&emitter, &emitter, &params).unwrap();
        let te = compute_te(&emitter, &receiver, &params).unwrap();
        for (n, count, p_value) in [
            (mi.n, mi.surrogate.r, mi.p_value),
            (te.n, te.surrogate.r, te.p_value),
        ] {
            let lag = decorrelation_lag(&emitter[..n], n / 2).clamp(1, (n / 4).max(1));
            assert_eq!(count, n - 2 * lag + 1);
            assert_eq!(p_value, 1.0 / f64::from(u32::try_from(count + 1).unwrap()));
        }
        let other = MiParams {
            seed: 812,
            surrogate_runs: 50,
            ..params
        };
        assert_eq!(
            mi.surrogate,
            compute_mi(&emitter, &emitter, &other).unwrap().surrogate
        );
        assert_eq!(
            te.surrogate,
            compute_te(&emitter, &receiver, &other).unwrap().surrogate
        );
        let mut rng = SmallRngStream::seed_from_u64(9);
        let sampled = circular_shifts(3, 500, 40, &mut rng);
        assert_eq!(sampled.len(), 40);
        assert!(sampled.iter().all(|value| (3..=500).contains(value)));
        assert_eq!(sampled.into_iter().collect::<BTreeSet<_>>().len(), 40);
    }

    #[test]
    fn test_analytic_copy_channel() {
        let n = 1000;
        let mut e = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        for i in 0..n {
            let val = f64::from(u8::from(!i.is_multiple_of(2)));
            e.push(val);
            r.push(val);
        }
        let params = MiParams {
            bins: 2,
            surrogate_runs: 50,
            bootstrap_runs: 50,
            seed: 42,
        };
        let est = compute_mi(&e, &r, &params).unwrap();
        assert!(
            (est.bits_corrected - 1.0).abs() < 0.05,
            "Copy channel 2 symbols should be ~1 bit, got {}",
            est.bits_corrected
        );
    }

    /// A seeded estimate must be reproducible bit-for-bit, and a different seed must actually
    /// move the seeded quantities (bd-r4ja).
    ///
    /// Reproducibility is the premise of every other assertion in this module: a fixture that
    /// silently varies run to run turns a bound into a flakiness allowance. The second half
    /// matters just as much -- if the seed were ignored, the first half would pass trivially.
    #[test]
    fn bd_r4ja_estimates_are_reproducible_under_a_fixed_seed_and_move_with_it() {
        let (e, r) = independent_ar1_pair(600, 31337);
        let params = MiParams {
            bins: 8,
            surrogate_runs: 32,
            bootstrap_runs: 32,
            seed: 5150,
        };

        let first = compute_mi(&e, &r, &params).expect("first");
        let second = compute_mi(&e, &r, &params).expect("second");

        assert_eq!(
            first.bits_corrected.to_bits(),
            second.bits_corrected.to_bits(),
            "the point estimate is a pure function of the data and must be bit-identical"
        );
        assert_eq!(
            first.p_value.to_bits(),
            second.p_value.to_bits(),
            "the surrogate p-value must be bit-identical under a fixed seed"
        );
        assert_eq!(
            (first.ci_lo.to_bits(), first.ci_hi.to_bits()),
            (second.ci_lo.to_bits(), second.ci_hi.to_bits()),
            "the bootstrap interval must be bit-identical under a fixed seed"
        );

        let moved = compute_mi(
            &e,
            &r,
            &MiParams {
                seed: 5151,
                ..params
            },
        )
        .expect("different seed");
        assert_eq!(
            moved.bits_corrected.to_bits(),
            first.bits_corrected.to_bits(),
            "the point estimate does not depend on the seed at all"
        );
        assert_ne!(
            (moved.p_value, moved.ci_lo, moved.ci_hi),
            (first.p_value, first.ci_lo, first.ci_hi),
            "changing the seed must move the seeded quantities; if it does not, the seed is \
             being ignored and the reproducibility assertion above is vacuous"
        );
    }

    /// Saturation must be reported honestly, because it is the signal that a bin range is wrong
    /// for the data (bd-r4ja).
    #[test]
    fn bd_r4ja_saturated_fraction_reflects_how_much_data_sits_in_the_extreme_bins() {
        let n = 400;
        let bins = 8;
        let params = MiParams {
            bins,
            surrogate_runs: 8,
            bootstrap_runs: 8,
            seed: 99,
        };

        // Everything crammed into the first and last bins: fully saturated.
        let extreme: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 1))).collect();
        let saturated = compute_mi(&extreme, &extreme, &params).expect("extreme");
        assert!(
            (saturated.saturated_fraction - 1.0).abs() < f64::EPSILON,
            "every sample sits in bin 0 or bin {}, so saturation is total, got {}",
            bins - 1,
            saturated.saturated_fraction
        );

        // Spread across the interior bins: nothing in the extremes.
        let interior: Vec<f64> = (0..n)
            .map(|i| bin_center(1 + (i % (bins - 2)), bins))
            .collect();
        let clean = compute_mi(&interior, &interior, &params).expect("interior");
        assert!(
            clean.saturated_fraction.abs() < f64::EPSILON,
            "no sample occupies an extreme bin, so saturation is zero, got {}",
            clean.saturated_fraction
        );
    }

    /// A channel can be silent because it is genuinely constant or because it is pinned against
    /// the top of its declared range. Both carry zero information; only the saturation diagnostic
    /// distinguishes the broken measurement from an honestly quiet channel (bd-r4ja).
    #[test]
    fn bd_r4ja_constant_channels_are_zero_without_hiding_top_bin_saturation() {
        let params = MiParams {
            bins: 8,
            surrogate_runs: 8,
            bootstrap_runs: 10,
            seed: 0xC0DE,
        };

        for (label, value, expected_saturation) in [
            ("interior silent channel", 0.5_f64, 0.0_f64),
            ("top-bin saturated channel", 1.0_f64, 1.0_f64),
        ] {
            let emitter = vec![value; 256];
            let receiver = vec![value; 256];
            let estimate = compute_mi(&emitter, &receiver, &params).expect(label);

            assert_eq!(
                estimate.bits_plugin.to_bits(),
                0.0_f64.to_bits(),
                "{label} has no variable symbol and therefore no plug-in information"
            );
            assert_eq!(
                estimate.bits_corrected.to_bits(),
                0.0_f64.to_bits(),
                "{label} has no reportable mutual information"
            );
            assert_eq!(
                estimate.bits_corrected_unclamped.to_bits(),
                0.0_f64.to_bits(),
                "{label} has no Miller-Madow bias term with one occupied joint cell"
            );
            assert_eq!(
                estimate.saturated_fraction.to_bits(),
                expected_saturation.to_bits(),
                "{label} must remain distinguishable through its saturation diagnostic"
            );
            assert_eq!(
                estimate.p_value.to_bits(),
                1.0_f64.to_bits(),
                "{label} cannot beat an identical zero-information null"
            );
            assert!(
                [
                    estimate.surrogate.mean,
                    estimate.surrogate.sd,
                    estimate.surrogate.q95,
                    estimate.ci_lo,
                    estimate.ci_hi,
                ]
                .into_iter()
                .all(f64::is_finite),
                "{label} must not leak NaN or infinity through a degenerate histogram"
            );
        }
    }

    /// The logging adapter must derive warnings from report data and retain explicit caller
    /// context. This pins the distinction between "estimable but underpowered" and "saturated"
    /// without coupling the mathematical estimator to a simulation or database (bd-r4ja).
    #[test]
    fn bd_r4ja_communication_window_reports_sufficiency_and_saturation() {
        assert_eq!(COMMUNICATION_MI_LOG_TARGET, "scriptbots::comms::mi");
        assert!(matches!(
            CommunicationMiWindow::new(9, 9, "band0_sound_to_hearing"),
            Err(CommunicationMiWindowError::InvalidTickWindow {
                tick_lo: 9,
                tick_hi: 9
            })
        ));
        assert!(matches!(
            CommunicationMiWindow::new(0, 10, "Band 0"),
            Err(CommunicationMiWindowError::InvalidPair { .. })
        ));

        let params = MiParams {
            bins: 8,
            surrogate_runs: 8,
            bootstrap_runs: 10,
            seed: 0x51_6E_A1,
        };
        let underpowered = report_communication_mi_window(
            CommunicationMiWindow::new(10, 20, "band0_sound_to_hearing").expect("valid window"),
            &[0.5; 10],
            &[0.5; 10],
            &params,
            SurrogateKind::CircularShift,
        )
        .expect("ten samples admit a circular null even though they are underpowered");
        let diagnostics = underpowered.diagnostics();
        assert_eq!(diagnostics.have, 10);
        assert_eq!(diagnostics.need, 128);
        assert!(!diagnostics.sufficient);
        assert!(!diagnostics.saturation_warning);
        assert_eq!(
            underpowered.estimate.surrogate_kind, SURROGATE_IDENTITY,
            "the report must retain the null that actually ran"
        );

        let saturated = report_communication_mi_window(
            CommunicationMiWindow::new(20, 148, "band0_sound_to_hearing").expect("valid window"),
            &[1.0; 128],
            &[1.0; 128],
            &params,
            SurrogateKind::CircularShift,
        )
        .expect("saturated constant channel remains estimable");
        let diagnostics = saturated.diagnostics();
        assert!(diagnostics.sufficient);
        assert!(diagnostics.saturation_warning);
        assert_eq!(diagnostics.saturated_fraction.to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            diagnostics.saturation_warn_fraction.to_bits(),
            COMMUNICATION_MI_SATURATION_WARN_FRACTION.to_bits()
        );
    }

    /// Two independent AR(1) processes, normalized to `[0, 1]`.
    ///
    /// Strong autocorrelation (rho = 0.95) makes both series smooth, which inflates the plug-in
    /// mutual information between them even though they share no information at all. That gap
    /// between "looks related" and "is related" is the whole point of the trap.
    fn independent_ar1_pair(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = SmallRngStream::seed_from_u64(seed);
        let mut e = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        for t in 1..n {
            e[t] = 0.95f64.mul_add(e[t - 1], 0.05 * rng.random_range(-1.0..1.0));
            r[t] = 0.95f64.mul_add(r[t - 1], 0.05 * rng.random_range(-1.0..1.0));
        }
        let normalize = |series: &mut Vec<f64>| {
            let lo = series.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = series.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for v in series.iter_mut() {
                *v = (*v - lo) / (hi - lo);
            }
        };
        normalize(&mut e);
        normalize(&mut r);
        (e, r)
    }

    /// The i.i.d.-shuffle null calls independent AR(1) series significant; the circular-shift null
    /// does not. This is why the shuffle fallback was removed (bd-r4ja).
    ///
    /// `test_autocorrelation_trap_circular_vs_iid` asserts only that the circular null behaves.
    /// It never demonstrates the failure it is named for, so nothing in the suite showed what the
    /// removed fallback actually did wrong. This reconstructs that null in test code -- the only
    /// place it should ever exist again -- and measures the anti-conservatism directly.
    #[test]
    fn bd_r4ja_iid_shuffle_null_manufactures_significance_the_circular_null_avoids() {
        let n = 2000;
        let bins = 8;
        let (e, r) = independent_ar1_pair(n, 888);
        let params = MiParams {
            bins,
            surrogate_runs: 100,
            bootstrap_runs: 20,
            seed: 777,
        };

        let est = compute_mi(&e, &r, &params).expect("independent AR(1) pair");

        // The trap's premise: the point estimate is visibly positive despite true independence.
        assert!(
            est.bits_corrected > 0.0,
            "smooth series should show spurious plug-in dependence, got {}",
            est.bits_corrected
        );

        // The forbidden null, rebuilt here solely to show why it is forbidden.
        let (_, observed) = calc_mi_mm(&e, &r, bins);
        let mut shuffle_rng = SmallRngStream::seed_from_u64(params.seed);
        let mut shuffled = e;
        let runs = 100_u32;
        let mut ge = 0_u32;
        for _ in 0..runs {
            for i in (1..n).rev() {
                let j = shuffle_rng.random_range(0..=i);
                shuffled.swap(i, j);
            }
            let (_, surrogate) = calc_mi_mm(&shuffled, &r, bins);
            if surrogate >= observed {
                ge += 1;
            }
        }
        let shuffle_p = (1.0 + f64::from(ge)) / (f64::from(runs) + 1.0);

        assert!(
            shuffle_p < 0.05,
            "the i.i.d. shuffle null must (wrongly) call these independent series significant; \
             if it does not, this fixture no longer demonstrates the trap. got {shuffle_p}"
        );
        assert!(
            est.p_value >= 0.05,
            "the circular-shift null must not call independent AR(1) series significant, got {}",
            est.p_value
        );
        assert!(
            est.p_value > shuffle_p,
            "circular p={} must exceed shuffle p={shuffle_p}: destroying autocorrelation narrows \
             the null and inflates significance",
            est.p_value
        );
    }

    /// Midpoint of bin `k` under [`discretize`], so a fixture lands in the bin it intends.
    fn bin_center(k: usize, bins: usize) -> f64 {
        let index = u32::try_from(k).expect("fixture bin index fits u32");
        let count = u32::try_from(bins).expect("fixture bin count fits u32");
        (f64::from(index) + 0.5) / f64::from(count)
    }

    /// A noiseless 8-symbol channel carries exactly `log2(8) = 3` bits (bd-r4ja).
    ///
    /// The existing copy-channel fixture uses 2 symbols, which cannot distinguish a correct
    /// estimator from one that saturates at 1 bit or that mishandles more than two occupied bins.
    #[test]
    fn bd_r4ja_analytic_eight_symbol_channel_carries_three_bits() {
        let bins = 8;
        let n = 1000;
        let e: Vec<f64> = (0..n).map(|i| bin_center(i % bins, bins)).collect();
        let r = e.clone();
        let params = MiParams {
            bins,
            surrogate_runs: 20,
            bootstrap_runs: 20,
            seed: 4242,
        };

        let est = compute_mi(&e, &r, &params).expect("eight-symbol channel");

        let expected = f64::from(u32::try_from(bins).expect("eight fixture bins fit u32")).log2();
        assert!(
            (est.bits_corrected - expected).abs() < 0.05,
            "a noiseless {bins}-symbol channel carries {expected} bits, got {}",
            est.bits_corrected
        );
        assert!(
            est.sufficient,
            "n={n} is far above the {}-sample floor for {bins} bins",
            bins * bins * 2
        );
    }

    /// A binary symmetric channel with crossover `p` carries exactly `1 - H(p)` bits (bd-r4ja).
    ///
    /// Unlike the noiseless fixtures this has a non-trivial closed form, so it catches an
    /// estimator that is right only at the extremes of zero and full information.
    #[test]
    fn bd_r4ja_analytic_binary_symmetric_channel_matches_one_minus_entropy() {
        let n = 1000;
        // Alternating input; flip 1 in 10 of each symbol, so the crossover is symmetric at 0.2.
        // Flipping only on `i % 10 == 0` would hit even indices exclusively and make the channel
        // asymmetric, which is a different (and analytically messier) object.
        let e: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 1))).collect();
        let r: Vec<f64> = (0..n)
            .map(|i| {
                let bit = i % 2 == 1;
                let flipped = i % 10 == 0 || i % 10 == 5;
                f64::from(u8::from(bit != flipped))
            })
            .collect();
        let params = MiParams {
            bins: 2,
            surrogate_runs: 20,
            bootstrap_runs: 20,
            seed: 2424,
        };

        let est = compute_mi(&e, &r, &params).expect("binary symmetric channel");

        let p = 0.2_f64;
        #[expect(
            clippy::suboptimal_flops,
            reason = "retain the independently calculated entropy oracle's separate product and subtraction rounding"
        )]
        let entropy = -p * p.log2() - (1.0 - p) * (1.0 - p).log2();
        let expected = 1.0 - entropy;
        assert!(
            (est.bits_corrected - expected).abs() < 0.02,
            "a BSC with crossover {p} carries 1 - H(p) = {expected} bits, got {}",
            est.bits_corrected
        );
        // Guards the fixture itself: if the construction stopped being symmetric this would drift.
        assert!(
            expected > 0.2 && expected < 0.35,
            "fixture sanity: 1 - H(0.2) should be about 0.278, computed {expected}"
        );
    }

    /// The circular offset must be measured from the data, not assumed (bd-r4ja).
    ///
    /// Pins the property that actually matters: a slowly varying signal must demand a longer
    /// minimum shift than white noise, because a shift shorter than its decorrelation time leaves
    /// the surrogate still carrying the dependence the null is supposed to remove.
    #[test]
    fn bd_r4ja_decorrelation_lag_is_longer_for_a_correlated_series_than_for_noise() {
        let mut rng = SmallRngStream::seed_from_u64(0x000F_F1CE);
        let noise: Vec<f64> = (0..400).map(|_| rng.random_range(0.0..1.0)).collect();

        // A slow triangular sweep: adjacent samples are nearly identical, so the autocorrelation
        // decays only over many lags.
        let correlated: Vec<f64> = (0..400)
            .map(|i| {
                let phase = f64::from(i % 200) / 200.0;
                if phase < 0.5 {
                    phase * 2.0
                } else {
                    (1.0 - phase) * 2.0
                }
            })
            .collect();

        let noise_lag = decorrelation_lag(&noise, 200);
        let correlated_lag = decorrelation_lag(&correlated, 200);

        assert!(
            noise_lag < correlated_lag,
            "white noise decorrelates faster than a slow sweep: noise={noise_lag}, \
             correlated={correlated_lag}"
        );
        assert!(
            noise_lag <= 4,
            "independent draws should fall inside the 2/sqrt(n) band almost immediately, got \
             {noise_lag}"
        );
    }

    /// A constant series has no autocorrelation structure and must not divide by a zero variance
    /// (bd-r4ja).
    #[test]
    fn bd_r4ja_decorrelation_lag_handles_a_constant_series() {
        assert_eq!(decorrelation_lag(&[0.5; 64], 32), 1);
    }

    /// The chosen null must be honoured and reported, not defaulted (bd-r4ja).
    #[test]
    fn bd_r4ja_pairing_permutation_is_selectable_and_recorded() {
        let (e, r) = independent_ar1_pair(600, 2468);
        let params = MiParams {
            bins: 8,
            surrogate_runs: 40,
            bootstrap_runs: 16,
            seed: 24680,
        };

        let circular = compute_mi(&e, &r, &params).expect("circular");
        let permuted =
            compute_mi_with_surrogate(&e, &r, &params, SurrogateKind::PairingPermutation)
                .expect("permutation");

        assert_eq!(circular.surrogate_kind, SURROGATE_IDENTITY);
        assert_eq!(permuted.surrogate_kind, PAIRING_PERMUTATION_IDENTITY);

        // The point estimate is a property of the data, so the null cannot move it.
        assert_eq!(
            circular.bits_corrected.to_bits(),
            permuted.bits_corrected.to_bits(),
            "choosing a different null must not change the estimate itself"
        );

        // On autocorrelated data the permutation null is anti-conservative, which is exactly why
        // it is opt-in. This asserts the two nulls genuinely differ rather than aliasing.
        assert!(
            permuted.p_value < circular.p_value,
            "permutation p={} should fall below circular p={} on AR(1) data; if they match, the \
             requested null is being ignored",
            permuted.p_value,
            circular.p_value
        );
    }

    /// Transfer entropy refuses a null that would destroy what it measures (bd-r4ja).
    #[test]
    fn bd_r4ja_transfer_entropy_refuses_the_pairing_permutation_null() {
        let (e, r) = independent_ar1_pair(400, 1357);
        let params = MiParams {
            bins: 4,
            surrogate_runs: 8,
            bootstrap_runs: 8,
            seed: 13570,
        };

        let error = compute_te_with_surrogate(&e, &r, &params, SurrogateKind::PairingPermutation)
            .expect_err("TE must refuse a null that destroys temporal structure");

        assert!(
            matches!(
                error,
                InfoTheoryError::SurrogateUnsupported {
                    requested: PAIRING_PERMUTATION_IDENTITY,
                    ..
                }
            ),
            "expected SurrogateUnsupported, got {error:?}"
        );
        // Silently running a circular shift instead would be the defect this bead removed.
        assert!(
            compute_te_with_surrogate(&e, &r, &params, SurrogateKind::CircularShift).is_ok(),
            "the supported null must still work"
        );
    }

    /// Both estimators must report enough provenance to reproduce and compare their own output:
    /// which estimator, which correction, which null, which seed, and which bin edges (bd-r4ja).
    #[test]
    fn bd_r4ja_both_estimators_report_their_full_identity() {
        let series: Vec<f64> = (0..96).map(|i| f64::from(i % 11) / 11.0).collect();
        let other: Vec<f64> = (0..96).map(|i| f64::from((i * 3) % 7) / 7.0).collect();
        let params = MiParams {
            bins: 4,
            surrogate_runs: 4,
            bootstrap_runs: 4,
            seed: 0xABCD_1234,
        };

        let mi = compute_mi(&series, &other, &params).expect("mi");
        let te = compute_te(&series, &other, &params).expect("te");

        for (label, estimator, correction, surrogate_kind, seed, edges) in [
            (
                "mi",
                mi.estimator,
                mi.correction,
                mi.surrogate_kind,
                mi.surrogate_seed,
                &mi.bin_edges,
            ),
            (
                "te",
                te.estimator,
                te.correction,
                te.surrogate_kind,
                te.surrogate_seed,
                &te.bin_edges,
            ),
        ] {
            assert_eq!(estimator, ESTIMATOR_IDENTITY, "{label} estimator identity");
            assert_eq!(
                correction, CORRECTION_IDENTITY,
                "{label} correction identity"
            );
            assert_eq!(
                surrogate_kind, SURROGATE_IDENTITY,
                "{label} must name the null its p-value was tested against"
            );
            assert_eq!(
                seed, 0xABCD_1234,
                "{label} must report the seed that produced its surrogate and bootstrap draws"
            );
            assert_eq!(
                edges,
                &vec![0.0, 0.25, 0.5, 0.75, 1.0],
                "{label} must report the actual bin boundaries, not just the bin count"
            );
        }
    }

    #[test]
    fn mi_validates_bin_bounds_before_sample_size_arithmetic() {
        for bins in [0, 1, MAX_ESTIMATOR_BINS + 1, usize::MAX] {
            let params = MiParams {
                bins,
                surrogate_runs: 1,
                bootstrap_runs: 10,
                seed: 7,
            };
            for series in [&[][..], &[0.25, 0.75][..]] {
                assert_eq!(
                    compute_mi(series, series, &params).expect_err("invalid bin count"),
                    InfoTheoryError::InvalidBinCount(bins)
                );
                assert_eq!(
                    compute_mi_with_surrogate(
                        series,
                        series,
                        &params,
                        SurrogateKind::PairingPermutation,
                    )
                    .expect_err("invalid bin count with permutation null"),
                    InfoTheoryError::InvalidBinCount(bins)
                );
            }
        }

        let invalid = MiParams {
            bins: usize::MAX,
            ..MiParams::default()
        };
        assert_eq!(
            compute_mi(&[0.25], &[], &invalid).expect_err("length mismatch remains first"),
            InfoTheoryError::LengthMismatch { len_a: 1, len_b: 0 }
        );

        for bins in [2, MAX_ESTIMATOR_BINS] {
            let params = MiParams {
                bins,
                surrogate_runs: 1,
                bootstrap_runs: 10,
                seed: 7,
            };
            let minimum_samples = bins * bins * 2;
            assert_eq!(
                compute_mi(&[], &[], &params).expect_err("empty series"),
                InfoTheoryError::InsufficientSamples {
                    have: 0,
                    need: minimum_samples,
                }
            );
            assert_eq!(
                compute_mi(&[0.25, 0.75], &[0.25, 0.75], &params)
                    .expect_err("two samples admit no circular surrogate"),
                InfoTheoryError::SurrogateInfeasible {
                    samples: 2,
                    need: MIN_CIRCULAR_SURROGATE_SAMPLES,
                }
            );
            let series: Vec<f64> = (0..minimum_samples)
                .map(|i| if i.is_multiple_of(2) { 0.25 } else { 0.75 })
                .collect();
            let estimate = compute_mi(&series, &series, &params).expect("valid bin endpoint");
            assert_eq!(estimate.bins, bins);
            assert_eq!(estimate.n, minimum_samples);
            assert!(estimate.sufficient);
            assert!(estimate.bits_plugin.is_finite());
        }
    }

    /// Transfer entropy cubes the bin count into a dense histogram, so the count must be
    /// rejected before anything allocates (bd-r4ja).
    #[test]
    fn bd_r4ja_te_rejects_an_oversized_bin_count_before_allocating() {
        let series: Vec<f64> = (0..64).map(|i| f64::from(i % 7) / 7.0).collect();
        let params = MiParams {
            bins: 1024,
            surrogate_runs: 2,
            bootstrap_runs: 2,
            seed: 7,
        };

        let error = compute_te(&series, &series, &params)
            .expect_err("an oversized bin count must be refused, not allocated for");

        assert!(
            matches!(error, InfoTheoryError::InvalidBinCount(1024)),
            "expected InvalidBinCount, got {error:?}"
        );
    }

    /// A series too short to admit a non-degenerate circular shift must be refused, never
    /// silently rerouted through an i.i.d. shuffle null (bd-r4ja).
    #[test]
    fn bd_r4ja_mi_refuses_when_no_circular_surrogate_exists() {
        let params = MiParams {
            bins: 4,
            surrogate_runs: 4,
            bootstrap_runs: 4,
            seed: 11,
        };

        let error = compute_mi(&[0.1, 0.9], &[0.2, 0.8], &params)
            .expect_err("two samples admit no circular shift, so there is no null to test against");

        assert!(
            matches!(
                error,
                InfoTheoryError::SurrogateInfeasible {
                    samples: 2,
                    need: MIN_CIRCULAR_SURROGATE_SAMPLES,
                }
            ),
            "expected SurrogateInfeasible, got {error:?}"
        );
    }

    /// The refusal boundary must be exact: three samples is the shortest series that does admit a
    /// shift, and it must be accepted rather than swept up by an over-broad guard (bd-r4ja).
    #[test]
    fn bd_r4ja_mi_admits_the_shortest_series_that_has_a_circular_surrogate() {
        let params = MiParams {
            bins: 4,
            surrogate_runs: 4,
            bootstrap_runs: 4,
            seed: 11,
        };

        let estimate = compute_mi(&[0.1, 0.5, 0.9], &[0.2, 0.6, 0.8], &params)
            .expect("three samples admit a shift of 1 or 2 and must be accepted");

        assert!(
            !estimate.sufficient,
            "three samples is far below the adequacy floor and must still be reported as \
             insufficient evidence, even though the surrogate is formable"
        );
    }

    /// Transfer entropy needs one more sample than MI: a triplet consumes a lag (bd-r4ja).
    #[test]
    fn bd_r4ja_te_refuses_a_series_too_short_for_a_shiftable_surrogate() {
        let params = MiParams {
            bins: 4,
            surrogate_runs: 4,
            bootstrap_runs: 4,
            seed: 11,
        };

        let error = compute_te(&[0.1, 0.5, 0.9], &[0.2, 0.6, 0.8], &params)
            .expect_err("three samples yield only two triplets, which admit no circular shift");

        assert!(
            matches!(
                error,
                InfoTheoryError::InsufficientSamples { have: 3, need: 4 }
            ),
            "expected InsufficientSamples{{have:3, need:4}}, got {error:?}"
        );
    }

    #[test]
    fn test_negative_bias_correction() {
        let n = 200;
        let mut rng = SmallRngStream::seed_from_u64(12345);
        let mut uncorrected_sum = 0.0;
        let mut corrected_sum = 0.0;
        let runs = 100;

        let params = MiParams {
            bins: 8,
            surrogate_runs: 10,
            bootstrap_runs: 10,
            seed: 99,
        };

        // bd-270k: count how often the estimator's `.max(0.0)` floor is the value being averaged.
        // calc_mi_mm clamps a negative Miller-Madow result to zero, which is defensible for a
        // single point estimate (mutual information cannot be negative) but is not neutral under
        // averaging: every run the correction pushes below zero contributes 0 instead of its
        // negative value, so the mean is pulled upward by exactly the mass that was truncated.
        let mut clamped_runs = 0usize;
        // bd-r4ja: the untruncated sum is what the bias bound is now asserted on.
        let mut unclamped_sum = 0.0;

        for _ in 0..runs {
            let e: Vec<f64> = (0..n).map(|_| rng.random_range(0.0..1.0)).collect();
            let r: Vec<f64> = (0..n).map(|_| rng.random_range(0.0..1.0)).collect();
            let est = compute_mi(&e, &r, &params).unwrap();
            uncorrected_sum += est.bits_plugin;
            corrected_sum += est.bits_corrected;
            unclamped_sum += est.bits_corrected_unclamped;
            if est.bits_corrected == 0.0 {
                clamped_runs += 1;
            }
        }

        let mean_uncorrected = uncorrected_sum / f64::from(runs);
        let mean_corrected = corrected_sum / f64::from(runs);
        let mean_unclamped = unclamped_sum / f64::from(runs);

        // Self-reporting, visible under `--nocapture` (bd-270k). Both means are facts about a
        // fully seeded fixture, so the only way to observe them used to be tightening a bound
        // until the assertion printed and then restoring the file byte-for-byte. That is a
        // destructive way to read a number that the test already holds, and it leaves no record
        // when the value moves for a legitimate reason -- such as the scientific RNG becoming
        // project-owned Xoshiro256++ in aaac3fd99, which reseeded every fixture in this module.
        println!("bd-270k mean_uncorrected={mean_uncorrected:.17}");
        println!("bd-r4ja mean_unclamped={mean_unclamped:.17}");
        println!("bd-270k mean_corrected={mean_corrected:.17}");
        println!("bd-270k clamped_runs={clamped_runs}/{runs}");

        assert!(
            mean_uncorrected > 0.05,
            "Uncorrected MI on noise should be positively biased, got {mean_uncorrected}"
        );
        // This fixture is fully deterministic (seed 12345, 100 runs, fixed MiParams), so this
        // bound is a fact about one fixed number, not a flakiness allowance. Measured value:
        // 0.03979384312202239. The previous bound of 0.03 sat BELOW that, so this test was
        // failing outright until it was raised.
        //
        // The bound is deliberately not tightened to hug the measurement: with bins = 8 the
        // estimator fills 64 joint cells from n = 200 samples, just above this module's own
        // admissibility floor of bins * bins * 2 = 128, which is exactly where residual
        // Miller-Madow bias is largest. 0.05 keeps a real margin while still being far below
        // the uncorrected bias asserted above, so the test continues to prove the correction
        // does substantive work.
        //
        // If this value drifts again, investigate calc_mi_mm before moving the bound (bd-270k).
        assert!(
            mean_corrected < 0.05,
            "Corrected MI on noise should be near zero, got {mean_corrected}"
        );

        // bd-r4ja: the guard that actually measures BIAS asserts on the untruncated statistic.
        // The bound above is a report on `E[max(0, MI_MM)]`; this one is a report on `E[MI_MM]`,
        // which is what "the correction does substantive work" means. The two are not the same
        // number and the floored one can never go negative no matter how badly the estimator
        // over-corrects, so on its own it could not distinguish a working correction from one
        // that overshoots every run.
        assert!(
            mean_unclamped.abs() < 0.05,
            "unclamped Miller-Madow mean on independent noise should sit near zero in BOTH \
             directions, got {mean_unclamped}"
        );
        assert!(
            mean_unclamped < mean_corrected,
            "with {clamped_runs}/{runs} runs truncated at the floor, the unclamped mean \
             ({mean_unclamped}) must sit below the floored mean ({mean_corrected}); if it does \
             not, the floor is no longer the thing separating them"
        );
    }

    #[test]
    fn test_autocorrelation_trap_circular_vs_iid() {
        let n = 2000;
        let mut rng = SmallRngStream::seed_from_u64(888);

        let mut e = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        #[expect(
            clippy::suboptimal_flops,
            reason = "the seeded AR(1) fixture uses separately rounded products and sums; FMA can change its samples and downstream significance result"
        )]
        for t in 1..n {
            e[t] = 0.95 * e[t - 1] + 0.05 * rng.random_range(-1.0..1.0);
            r[t] = 0.95 * r[t - 1] + 0.05 * rng.random_range(-1.0..1.0);
        }
        let min_e = e.iter().copied().fold(f64::INFINITY, f64::min);
        let max_e = e.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_r = r.iter().copied().fold(f64::INFINITY, f64::min);
        let max_r = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        for t in 0..n {
            e[t] = (e[t] - min_e) / (max_e - min_e);
            r[t] = (r[t] - min_r) / (max_r - min_r);
        }

        let params = MiParams {
            bins: 8,
            surrogate_runs: 100,
            bootstrap_runs: 50,
            seed: 777,
        };

        let est = compute_mi(&e, &r, &params).unwrap();
        // Circular-shift null should yield high p-value (>= 0.05) for independent AR(1) series
        assert!(
            est.p_value >= 0.05,
            "Circular shift null p-value should be >= 0.05 for independent AR(1) processes, got {}",
            est.p_value
        );
    }

    #[test]
    fn test_directionality_transfer_entropy() {
        let n = 1000;
        let mut rng = SmallRngStream::seed_from_u64(999);
        let mut e = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];

        for value in &mut e {
            *value = rng.random_range(0.0..1.0);
        }
        r[1..n].copy_from_slice(&e[..n - 1]); // Lagged copy

        let params = MiParams {
            bins: 4,
            surrogate_runs: 50,
            bootstrap_runs: 50,
            seed: 555,
        };

        let te_forward = compute_te(&e, &r, &params).unwrap();
        let te_backward = compute_te(&r, &e, &params).unwrap();

        assert!(
            te_forward.te_bits > te_backward.te_bits,
            "TE(E->R) ({}) should be greater than TE(R->E) ({})",
            te_forward.te_bits,
            te_backward.te_bits
        );
        assert!(
            te_backward.te_bits < 0.1,
            "Backward TE should be ~0, got {}",
            te_backward.te_bits
        );
    }

    #[test]
    fn test_small_sample_refusal() {
        let e = vec![0.5f64; 10];
        let r = vec![0.5f64; 10];
        let params = MiParams {
            bins: 8,
            surrogate_runs: 10,
            bootstrap_runs: 10,
            seed: 1,
        };

        let est = compute_mi(&e, &r, &params).unwrap();
        assert!(
            !est.sufficient,
            "Small N=10 with B=8 should return sufficient=false"
        );
    }

    #[test]
    fn test_anti_p_hacking_emergence_verdict() {
        // Positive case: all 3 criteria met
        let report_pos =
            evaluate_study_emergence(0.005, 0.20, 0.12, "sentinel", "digest_123", 2, 3).unwrap();
        assert_eq!(report_pos.verdict, EmergenceVerdict::Positive);
        assert!(report_pos.criterion_1_signal_mi);
        assert!(report_pos.criterion_2_scrambled_null);
        assert!(report_pos.criterion_3_behavioral_conditioning);

        // Negative case: Criterion 1 passes but Criterion 2 fails (scrambled arm ALSO shows low p-value)
        let report_neg2 =
            evaluate_study_emergence(0.005, 0.01, 0.12, "sentinel", "digest_123", 2, 3).unwrap();
        assert_eq!(report_neg2.verdict, EmergenceVerdict::Negative);
        assert!(report_neg2.criterion_1_signal_mi);
        assert!(!report_neg2.criterion_2_scrambled_null);

        // Negative case: Criterion 3 fails (no behavioral effect)
        let report_neg3 =
            evaluate_study_emergence(0.005, 0.20, 0.01, "sentinel", "digest_123", 2, 3).unwrap();
        assert_eq!(report_neg3.verdict, EmergenceVerdict::Negative);
        assert!(!report_neg3.criterion_3_behavioral_conditioning);
    }

    #[test]
    fn multiband_verdict_distinguishes_invalid_evidence_from_negative_results() {
        use CommunicationEvidenceError::{
            InvalidProbability, MissingIdentity, NonFiniteEffect, WrongSignalLayout,
        };
        let evaluate = |signal, control, effect| {
            evaluate_study_emergence(signal, control, effect, "sentinel", "digest", 2, 3)
        };
        for p in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(evaluate(p, 0.2, 0.1), Err(InvalidProbability));
            assert_eq!(evaluate(0.0, p, 0.1), Err(InvalidProbability));
        }
        for effect in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(evaluate(0.0, 0.2, effect), Err(NonFiniteEffect));
        }
        for (scenario, digest) in [(" ", "digest"), ("sentinel", "")] {
            assert_eq!(
                evaluate_study_emergence(0.0, 0.2, 0.1, scenario, digest, 2, 3),
                Err(MissingIdentity)
            );
        }
        for (version, bands) in [(1, 3), (1, 1), (2, 2), (2, 8)] {
            assert_eq!(
                evaluate_study_emergence(0.0, 0.2, 0.1, "sentinel", "digest", version, bands),
                Err(WrongSignalLayout)
            );
        }
        assert_eq!(
            evaluate(0.0, 0.05, 0.1).unwrap().verdict,
            EmergenceVerdict::Positive
        );
        assert_eq!(
            evaluate(0.01, 1.0, 0.1).unwrap().verdict,
            EmergenceVerdict::Negative
        );
        assert_eq!(
            evaluate(0.0, 1.0, 0.05).unwrap().verdict,
            EmergenceVerdict::Negative
        );
    }

    fn study_plan() -> CommunicationStudyPlan {
        CommunicationStudyPlan::new("sentinel-v1", (100..110).collect())
            .expect("canonical pre-registration")
    }

    fn complete_study_runs(plan: &CommunicationStudyPlan) -> Vec<CommunicationStudyRunIdentity> {
        let mut runs = Vec::with_capacity(COMMUNICATION_STUDY_TOTAL_RUNS);
        for arm in CommunicationStudyArm::ALL {
            for &root_seed in &plan.root_seeds {
                runs.push(CommunicationStudyRunIdentity {
                    arm,
                    root_seed,
                    completed_ticks: plan.ticks_per_run,
                    config_digest: format!("{arm:?}-{root_seed}"),
                    io_layout_version: crate::WorldIoLayout::new(arm.expected_bands())
                        .unwrap()
                        .version,
                    bands: arm.expected_bands(),
                    build_identity: "source-abc123-toolchain-nightly".to_owned(),
                });
            }
        }
        runs
    }

    #[test]
    fn multiband_study_refuses_crossed_versions_even_with_correct_band_counts() {
        let plan = study_plan();
        for (arm, expected, actual) in [
            (CommunicationStudyArm::Legacy, 1, 2),
            (CommunicationStudyArm::Signal, 2, 1),
            (CommunicationStudyArm::ScrambledControl, 2, 1),
        ] {
            let mut runs = complete_study_runs(&plan);
            let run = runs.iter_mut().find(|run| run.arm == arm).unwrap();
            run.io_layout_version = actual;
            assert_eq!(
                validate_communication_study_matrix(&plan, &runs),
                Err(CommunicationStudyMatrixError::RunLayoutVersion {
                    arm,
                    seed: 100,
                    expected,
                    actual,
                })
            );
        }
    }

    #[test]
    fn communication_study_matrix_is_complete_and_order_independent() {
        let plan = study_plan();
        let forward = complete_study_runs(&plan);
        let mut reverse = forward.clone();
        reverse.reverse();

        let validated_forward =
            validate_communication_study_matrix(&plan, &forward).expect("complete matrix");
        let validated_reverse =
            validate_communication_study_matrix(&plan, &reverse).expect("same complete matrix");

        assert_eq!(validated_forward, validated_reverse);
        assert_eq!(
            serde_json::to_vec(&validated_forward).expect("serialize matrix"),
            serde_json::to_vec(&validated_reverse).expect("serialize matrix"),
            "completion order must not change canonical report bytes"
        );
        assert_eq!(validated_forward.runs.len(), 30);
        assert_eq!(
            validated_forward.runs.first().map(|run| run.arm),
            Some(CommunicationStudyArm::Legacy)
        );
        assert_eq!(
            validated_forward.runs.last().map(|run| run.arm),
            Some(CommunicationStudyArm::ScrambledControl)
        );
    }

    #[test]
    fn communication_study_plan_refuses_post_hoc_extension_and_seed_aliases() {
        let mut extended = study_plan();
        extended.ticks_per_run += 1;
        assert_eq!(
            extended.validate(),
            Err(CommunicationStudyMatrixError::PlanTickBudget {
                expected: COMMUNICATION_STUDY_TICKS_PER_RUN,
                actual: COMMUNICATION_STUDY_TICKS_PER_RUN + 1,
            })
        );

        let duplicate =
            CommunicationStudyPlan::new("sentinel-v1", vec![1, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            duplicate,
            Err(CommunicationStudyMatrixError::DuplicateSeed { seed: 1 })
        );

        let mut noncanonical = study_plan();
        noncanonical.root_seeds.swap(0, 1);
        assert_eq!(
            noncanonical.validate(),
            Err(CommunicationStudyMatrixError::NonCanonicalSeedOrder)
        );
    }

    #[test]
    fn communication_study_matrix_refuses_early_stop_and_wrong_cost() {
        let plan = study_plan();
        let mut early = complete_study_runs(&plan);
        early[0].completed_ticks -= 1;
        assert_eq!(
            validate_communication_study_matrix(&plan, &early),
            Err(CommunicationStudyMatrixError::RunTickBudget {
                arm: CommunicationStudyArm::Legacy,
                seed: 100,
                expected: COMMUNICATION_STUDY_TICKS_PER_RUN,
                actual: COMMUNICATION_STUDY_TICKS_PER_RUN - 1,
            })
        );

        let mut wrong_cost = complete_study_runs(&plan);
        let signal = wrong_cost
            .iter_mut()
            .find(|run| run.arm == CommunicationStudyArm::Signal)
            .expect("signal arm");
        signal.bands = 2;
        assert_eq!(
            validate_communication_study_matrix(&plan, &wrong_cost),
            Err(CommunicationStudyMatrixError::RunBandCount {
                arm: CommunicationStudyArm::Signal,
                seed: 100,
                expected: 3,
                actual: 2,
            })
        );
    }

    #[test]
    fn communication_study_matrix_refuses_duplicates_and_mixed_builds() {
        let plan = study_plan();
        let mut duplicate = complete_study_runs(&plan);
        duplicate[29] = duplicate[0].clone();
        assert_eq!(
            validate_communication_study_matrix(&plan, &duplicate),
            Err(CommunicationStudyMatrixError::DuplicateRun {
                arm: CommunicationStudyArm::Legacy,
                seed: 100,
            })
        );

        let mut mixed_build = complete_study_runs(&plan);
        mixed_build[1].build_identity = "different-source".to_owned();
        assert_eq!(
            validate_communication_study_matrix(&plan, &mixed_build),
            Err(CommunicationStudyMatrixError::BuildIdentityMismatch {
                expected: "source-abc123-toolchain-nightly".to_owned(),
                actual: "different-source".to_owned(),
            })
        );
    }
}
