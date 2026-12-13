//! Autonomous LLM lab assistant: canonical proposal -> validation -> matched-seed execution.

#[cfg(test)]
use crate::experiment_runner::MAX_BUNDLE_ARTIFACT_BYTES;
use crate::experiment_runner::{
    ExperimentBatchStatus, MAX_EXPERIMENT_SUMMARY_BYTES, MatchedSeedCohort,
    MatchedSeedExperimentRunner, RunState, ScenarioVariant, config_for_run, validate_scenario_arm,
    verify_portable_run_bundle,
};
use crate::lab::llm::{
    LlmClient, LlmError, LlmMessage, LlmRequest, PROPOSE_EXPERIMENT_TOOL_NAME, StopReason,
    propose_experiment_tool,
};
#[cfg(test)]
use crate::lab::notebook::claims_from_analysis;
use crate::lab::notebook::{
    NotebookRenderError, NotebookRenderer, claims_from_analysis_with_interactions, run_refs,
};
use crate::lab::spec::{
    Arm, ExperimentSpec, SpecBudget, SpecError, ValidatedSpec, render_errors, validate_spec,
};
#[cfg(test)]
use crate::lab::stats::analyze_matched_seed_runs;
use crate::lab::stats::{
    AnalysisParams, MatchedSeedAnalysis, RunSummary, RunSummaryParts, StatsError,
    analyze_matched_seed_runs_with_interactions,
};
use scriptbots_storage::RunBundleV1;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

const MAX_ANALYSIS_BUNDLE_MANIFEST_BYTES: usize = 512 * 1_024;
/// Maximum automatic corrections after the initial experiment proposal.
/// Every correction still consumes the session's ordinary token and iteration budgets.
pub const MAX_PROPOSAL_REPAIR_ATTEMPTS: usize = 2;

/// A rejected proposal retained with its complete canonical error set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProposalRejection {
    /// Identity of the exact rejected tool arguments.
    pub proposal_id: String,
    /// Complete ordered validation errors; empty for schema or configuration refusals.
    pub errors: Vec<SpecError>,
    /// Actionable explanation, also sent to the model on a repair turn.
    pub message: String,
}

/// State machine phases for autonomous lab execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LabPhase {
    Propose,
    Validate,
    Execute,
    Analyze,
    Report,
    Finished,
}

/// Multi-axis budget constraints for autonomous lab execution (bd-16g.1.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabBudget {
    pub max_runs: usize,
    pub max_ticks: u64,
    pub max_tokens: usize,
    pub max_iterations: usize,
}

impl Default for LabBudget {
    fn default() -> Self {
        Self {
            max_runs: 10,
            max_ticks: 10_000,
            max_tokens: 100_000,
            max_iterations: 20,
        }
    }
}

/// Parse a multi-axis budget string such as "40-runs", "20", or "runs=20,ticks=10000,tokens=50000".
pub fn parse_lab_budget(s: &str) -> Result<LabBudget, String> {
    let mut budget = LabBudget::default();
    let s = s.trim();
    if s.is_empty() {
        return Ok(budget);
    }
    let lower = s.to_ascii_lowercase();
    if let Some(prefix) = lower
        .strip_suffix("-runs")
        .or_else(|| lower.strip_suffix("_runs"))
        .or_else(|| lower.strip_suffix(" runs"))
        .or_else(|| lower.strip_suffix("runs"))
    {
        let n = prefix
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid runs in budget '{s}': {e}"))?;
        budget.max_runs = n;
        return Ok(budget);
    }
    if let Ok(n) = s.parse::<usize>() {
        budget.max_runs = n;
        return Ok(budget);
    }
    for part in s.split([',', ';', ' ']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once('=').or_else(|| part.split_once(':')) {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            match k.as_str() {
                "runs" | "max_runs" | "max-runs" => {
                    budget.max_runs = v
                        .parse::<usize>()
                        .map_err(|e| format!("invalid budget runs '{v}': {e}"))?;
                }
                "ticks" | "max_ticks" | "max-ticks" => {
                    budget.max_ticks = v
                        .parse::<u64>()
                        .map_err(|e| format!("invalid budget ticks '{v}': {e}"))?;
                }
                "tokens" | "max_tokens" | "max-tokens" => {
                    budget.max_tokens = v
                        .parse::<usize>()
                        .map_err(|e| format!("invalid budget tokens '{v}': {e}"))?;
                }
                "iterations" | "max_iterations" | "max-iterations" => {
                    budget.max_iterations = v
                        .parse::<usize>()
                        .map_err(|e| format!("invalid budget iterations '{v}': {e}"))?;
                }
                unknown => {
                    return Err(format!(
                        "unknown budget key '{unknown}', expected runs, ticks, tokens, or iterations"
                    ));
                }
            }
        } else if let Some(prefix) = part
            .strip_suffix("-runs")
            .or_else(|| part.strip_suffix("_runs"))
            .or_else(|| part.strip_suffix("runs"))
        {
            if let Ok(n) = prefix.trim().parse::<usize>() {
                budget.max_runs = n;
            } else {
                return Err(format!("invalid budget component '{part}'"));
            }
        } else {
            return Err(format!(
                "invalid budget component '{part}', expected format like '20-runs' or 'runs=20,ticks=10000'"
            ));
        }
    }
    Ok(budget)
}

impl std::str::FromStr for LabBudget {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_lab_budget(s)
    }
}

/// Generate a canonical offline scripted fixture turn for a given goal and budget.
#[must_use]
pub fn builtin_offline_fixture(goal: &str, budget: &LabBudget) -> crate::lab::llm::ScriptedTurn {
    let arm_count = 2;
    let seed_count = (budget.max_runs / arm_count).max(1);
    let runs = arm_count * seed_count;
    let ticks_per_run = (budget.max_ticks / (runs as u64)).clamp(2, 50);
    let total_ticks = (runs as u64) * ticks_per_run;

    let hypothesis = if goal.trim().is_empty() {
        "faster food growth raises the final population"
    } else {
        goal.trim()
    };

    crate::lab::llm::ScriptedTurn::from_body(serde_json::json!({
    "stop_reason": "tool_use",
        "usage": { "input_tokens": 120, "output_tokens": 80 },
        "content": [{
            "type": "tool_use",
            "name": PROPOSE_EXPERIMENT_TOOL_NAME,
            "input": {
                "hypothesis": hypothesis,
                "falsifier": "matched seeds show no increase in alive agents across conditions",
                "factors": [{
                    "knob_path": "food_growth_rate",
                    "values": [0.01, 0.02]
                }],
                "seeds": { "base": 41, "count": seed_count },
                "ticks_per_run": ticks_per_run,
                "metrics": ["alive_agents"],
                "budget": { "runs": runs, "ticks": total_ticks }
            }
        }]
    }))
}

/// Successful execution accounting returned by an experiment executor.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionReceipt {
    /// Runs allocated by the executor.
    pub runs: usize,
    /// Ticks allocated across those runs.
    pub ticks: u64,
    /// Verified per-run scientific summaries in canonical variant/seed order.
    pub summaries: Vec<RunSummary>,
}

/// Side-effect boundary invoked only after canonical validation succeeds.
pub trait ExperimentExecutor: Send + Sync {
    /// Execute one validated deterministic experiment.
    ///
    /// # Errors
    ///
    /// Returns an actionable execution failure. Implementations must not accept
    /// an unvalidated proposal.
    fn execute(&self, spec: &ValidatedSpec) -> Result<ExecutionReceipt, String>;
}

#[derive(Debug)]
pub struct MatchedSeedExecutor {
    output_root: PathBuf,
}

impl MatchedSeedExecutor {
    #[must_use]
    pub fn new(output_root: impl Into<PathBuf>) -> Self {
        Self {
            output_root: output_root.into(),
        }
    }
}

impl ExperimentExecutor for MatchedSeedExecutor {
    fn execute(&self, spec: &ValidatedSpec) -> Result<ExecutionReceipt, String> {
        let cohort = MatchedSeedCohort {
            cohort_id: format!("{}-matched-seeds", spec.spec_id),
            seeds: spec.seeds.clone(),
        };
        let variants = spec
            .arms
            .iter()
            .enumerate()
            .map(|(index, arm)| ScenarioVariant {
                variant_id: format!("arm-{index:03}"),
                brain_family: arm.brain_family.clone(),
                config_overrides: arm.config_overrides.clone(),
                interventions: arm.interventions.clone(),
            })
            .collect();
        let output_dir = self.output_root.join(&spec.spec_id);
        let runner = MatchedSeedExperimentRunner::new(
            &spec.spec_id,
            cohort,
            variants,
            spec.spec.ticks_per_run,
            2,
            &output_dir,
        );
        let status = runner
            .execute_batch(&output_dir.join("status.json"))
            .map_err(|error| error.to_string())?;
        let summaries = completed_run_summaries(&spec.arms, &status)?;
        execution_receipt(spec, &status, summaries)
    }
}

fn execution_receipt(
    spec: &ValidatedSpec,
    status: &ExperimentBatchStatus,
    summaries: Vec<RunSummary>,
) -> Result<ExecutionReceipt, String> {
    let cost = spec.cost();
    let expected_runs = usize::try_from(cost.runs)
        .map_err(|_| format!("validated run count {} does not fit usize", cost.runs))?;
    if status.total_runs != expected_runs || !status.is_finished() || status.failed_runs != 0 {
        return Err(format!(
            "experiment {} finished with {}/{} completed and {} failed; expected {} successful runs",
            spec.spec_id,
            status.completed_runs,
            status.total_runs,
            status.failed_runs,
            expected_runs
        ));
    }
    Ok(ExecutionReceipt {
        runs: expected_runs,
        ticks: cost.ticks,
        summaries,
    })
}

fn read_bounded_analysis_file(path: &std::path::Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("inspect {}: {error}", path.display()))?;
    if !metadata.is_file() || metadata.len() > u64::try_from(limit).unwrap_or(u64::MAX) {
        return Err(format!(
            "{} must be a regular file no larger than {limit} bytes",
            path.display()
        ));
    }
    let mut bytes = Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(limit).min(limit));
    file.take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if bytes.len() > limit {
        return Err(format!(
            "{} exceeded the {limit}-byte analysis bound while reading",
            path.display()
        ));
    }
    Ok(bytes)
}

pub(crate) fn completed_run_summaries(
    arms: &[Arm],
    status: &ExperimentBatchStatus,
) -> Result<Vec<RunSummary>, String> {
    let mut summaries = Vec::with_capacity(status.runs.len());
    for record in &status.runs {
        if record.state != RunState::Completed {
            return Err(format!(
                "experiment run {} is not completed and cannot supply final endpoints",
                record.run_id
            ));
        }
        let arm_id = record
            .variant_id
            .strip_prefix("arm-")
            .ok_or_else(|| {
                format!(
                    "run {} has non-canonical variant_id {}",
                    record.run_id, record.variant_id
                )
            })?
            .parse::<u16>()
            .map_err(|error| {
                format!(
                    "run {} has invalid variant_id {}: {error}",
                    record.run_id, record.variant_id
                )
            })?;
        let arm = arms.get(usize::from(arm_id)).ok_or_else(|| {
            format!(
                "run {} references arm {} outside validated arm count {}",
                record.run_id,
                arm_id,
                arms.len()
            )
        })?;
        if record.brain_family != arm.brain_family {
            return Err(format!(
                "completed run {} family {} differs from planned arm {arm_id} family {}",
                record.run_id, record.brain_family, arm.brain_family
            ));
        }
        let bundle_path = record.bundle_path.as_ref().ok_or_else(|| {
            format!(
                "completed experiment run {} has no verified bundle path",
                record.run_id
            )
        })?;
        let bundle_dir = PathBuf::from(bundle_path);
        let bundle_manifest_path = bundle_dir.join("bundle_manifest.json");
        let bundle_bytes =
            read_bounded_analysis_file(&bundle_manifest_path, MAX_ANALYSIS_BUNDLE_MANIFEST_BYTES)?;
        let bundle: RunBundleV1 = serde_json::from_slice(&bundle_bytes)
            .map_err(|error| format!("parse {}: {error}", bundle_manifest_path.display()))?;
        let manifest: crate::RunManifestV3 = serde_json::from_str(&bundle.manifest.manifest_json)
            .map_err(|error| {
            format!(
                "parse {} embedded run manifest: {error}",
                bundle_manifest_path.display()
            )
        })?;
        if manifest.scenario.interventions != arm.interventions {
            return Err(format!(
                "bundle {} intervention schedule differs from planned Lab arm {arm_id}",
                bundle_dir.display()
            ));
        }
        let expected_config = config_for_run(&arm.config_overrides, record.seed)
            .map_err(|error| format!("derive planned arm {arm_id} configuration: {error}"))?;
        let expected_config = serde_json::to_value(expected_config)
            .map_err(|error| format!("encode planned arm {arm_id} configuration: {error}"))?;
        let observed_config: serde_json::Value =
            serde_json::from_str(&bundle.manifest.normalized_config_json).map_err(|error| {
                format!(
                    "parse {} normalized configuration: {error}",
                    bundle_manifest_path.display()
                )
            })?;
        if observed_config != expected_config {
            return Err(format!(
                "bundle {} normalized configuration differs from planned arm {arm_id} at seed {}",
                bundle_dir.display(),
                record.seed
            ));
        }
        let summary_entries = bundle
            .artifacts
            .iter()
            .filter(|entry| {
                entry.relative_path == "exports/summary.csv"
                    && entry.artifact_type == "experiment-summary"
            })
            .collect::<Vec<_>>();
        let [summary_entry] = summary_entries.as_slice() else {
            return Err(format!(
                "bundle {} must index exports/summary.csv exactly once as experiment-summary",
                bundle_dir.display()
            ));
        };
        for (matches, field) in [
            (
                bundle.manifest.variant_id.as_deref() == Some(record.variant_id.as_str()),
                "variant_id",
            ),
            (bundle.manifest.root_seed == record.seed, "root_seed"),
            (
                bundle.manifest.requested_tick_budget == Some(record.total_ticks),
                "requested_tick_budget",
            ),
            (bundle.digests.max_tick == record.total_ticks, "max_tick"),
        ] {
            if !matches {
                return Err(format!(
                    "bundle {} disagrees with completed run {} on {field}",
                    bundle_dir.display(),
                    record.run_id
                ));
            }
        }

        let summary_path = bundle_dir.join("exports/summary.csv");
        let bytes = read_bounded_analysis_file(&summary_path, MAX_EXPERIMENT_SUMMARY_BYTES)?;
        if summary_entry.bytes_len != u64::try_from(bytes.len()).unwrap_or(u64::MAX)
            || summary_entry.blake3_hex != blake3::hash(&bytes).to_hex().as_str()
        {
            return Err(format!(
                "summary {} no longer matches its verified bundle artifact entry",
                summary_path.display()
            ));
        }
        let verified = verify_portable_run_bundle(&bundle_dir).map_err(|error| {
            format!(
                "bundle {} failed final-state endpoint verification: {error}",
                bundle_dir.display()
            )
        })?;
        if verified.bundle_manifest_digest != blake3::hash(&bundle_bytes).to_hex().as_str() {
            return Err(format!(
                "bundle {} manifest changed during analysis ingestion",
                bundle_dir.display()
            ));
        }
        let final_state = verified.final_state.ok_or_else(|| {
            format!(
                "bundle {} has no verified experiment endpoint summary",
                bundle_dir.display()
            )
        })?;
        if final_state.run_id != record.run_id
            || final_state.summary_artifact_digest != summary_entry.blake3_hex
        {
            return Err(format!(
                "summary {} no longer matches its verified run or bundle artifact entry",
                summary_path.display()
            ));
        }
        let row = final_state.summary;
        let final_digest = record.final_digest.as_ref().ok_or_else(|| {
            format!(
                "completed experiment run {} has no final digest",
                record.run_id
            )
        })?;
        for (matches, field) in [
            (row.tick == record.total_ticks, "tick"),
            (row.seed == record.seed, "seed"),
            (row.brain_family == record.brain_family, "brain_family"),
            (row.final_digest == *final_digest, "final_digest"),
        ] {
            if !matches {
                return Err(format!(
                    "summary {} disagrees with verified run {} on {field}",
                    summary_path.display(),
                    record.run_id
                ));
            }
        }
        let metrics = row.available_metrics();
        summaries.push(RunSummary::from_verified_parts(RunSummaryParts {
            run_id: record.run_id.clone(),
            arm_id,
            seed: row.seed,
            config_digest: bundle.manifest.config_digest.clone(),
            digest: row.final_digest,
            ticks: row.tick,
            metrics,
            summary_artifact_digest: summary_entry.blake3_hex.clone(),
            summary_path: Some(summary_path.to_string_lossy().into_owned()),
            variant_id: record.variant_id.clone(),
            config_overrides: arm.config_overrides.clone(),
            interventions: arm.interventions.clone(),
            brain_family: row.brain_family,
        }));
    }
    Ok(summaries)
}

/// Typed state-machine failure. Validation failures retain the complete ordered
/// canonical error set for a repair turn.
#[derive(Debug, thiserror::Error)]
pub enum LabError {
    /// Provider failure.
    #[error(transparent)]
    Llm(#[from] LlmError),
    /// The provider did not make exactly one proposal call.
    #[error("expected exactly one `propose_experiment` call, received {found}")]
    ProposalToolCall {
        /// Calls returned by the model.
        found: usize,
    },
    /// The tool arguments do not deserialize as the canonical spec.
    #[error("proposal does not match the canonical ExperimentSpec: {0}")]
    InvalidProposal(String),
    /// The canonical validator rejected the proposal.
    #[error("experiment proposal failed validation:\n{rendered}")]
    Validation {
        /// Complete stable error list.
        errors: Vec<SpecError>,
        /// Actionable rendering for the next repair prompt.
        rendered: String,
    },
    /// The model consumed more tokens than the hard session ceiling.
    #[error("token budget exceeded: used {used}, allowed {allowed}")]
    TokenBudgetExceeded {
        /// Tokens actually reported by the provider.
        used: usize,
        /// Session limit.
        allowed: usize,
    },
    /// A validated arm cannot become a typed fresh-world configuration.
    #[error("validated arm {arm} cannot be executed: {reason}")]
    InvalidExecutionPlan {
        /// Arm index in deterministic expansion order.
        arm: usize,
        /// Strict typed-config failure.
        reason: String,
    },
    /// A state invariant was violated.
    #[error("lab state invariant violated: {0}")]
    State(String),
    /// The same validated experiment was submitted twice.
    #[error("experiment `{0}` was already executed")]
    DuplicateExperiment(String),
    /// Execution failed after the budget was allocated.
    #[error("experiment execution failed: {0}")]
    Execution(String),
    /// Executor accounting did not match the validated pre-flight cost.
    #[error(
        "executor accounting mismatch: expected {expected_runs} runs/{expected_ticks} ticks, \
         got {actual_runs} runs/{actual_ticks} ticks"
    )]
    AccountingMismatch {
        /// Canonical run count.
        expected_runs: usize,
        /// Canonical tick count.
        expected_ticks: u64,
        /// Executor-reported run count.
        actual_runs: usize,
        /// Executor-reported tick count.
        actual_ticks: u64,
    },
    /// The canonical statistics authority rejected completed run evidence.
    #[error("lab analysis failed: {0}")]
    Analysis(#[source] StatsError),
    /// The notebook rejected statistical or run provenance.
    #[error("lab notebook failed: {0}")]
    Notebook(#[source] NotebookRenderError),
    /// Reporting failed while preserving an earlier terminal lab failure.
    #[error("{failure}; partial report also failed: {report}")]
    PartialReport {
        /// Original execution, provider, or proposal failure.
        #[source]
        failure: Box<Self>,
        /// Failure to materialize the partial report.
        report: Box<Self>,
    },
}

/// Autonomous lab assistant state machine runner (bd-16g.1.3).
pub struct LabStateMachine {
    pub phase: LabPhase,
    /// Optional research goal from the operator.
    pub goal: Option<String>,
    pub spec: Option<ExperimentSpec>,
    pub validated_spec: Option<ValidatedSpec>,
    pub validation_errors: Vec<SpecError>,
    pub proposal_id: Option<String>,
    pub budget: LabBudget,
    pub runs_spent: usize,
    pub ticks_spent: u64,
    pub tokens_spent: usize,
    pub iterations: usize,
    pub executed_spec_hashes: BTreeSet<String>,
    /// Verified completed summaries retained for the Analyze phase.
    pub run_summaries: Vec<RunSummary>,
    /// Canonical structured report produced by the Analyze phase.
    pub analysis: Option<MatchedSeedAnalysis>,
    /// Provenance-checked Markdown produced by the Report phase.
    pub rendered_notebook: Option<String>,
    /// Materialized notebook path for production runs.
    pub notebook_path: Option<PathBuf>,
    /// Exact terminal failure retained when a phase refuses to continue.
    pub failure_reason: Option<String>,
    client: Box<dyn LlmClient>,
    executor: Box<dyn ExperimentExecutor>,
    notebook_root: Option<PathBuf>,
    proposal_rejections: Vec<ProposalRejection>,
    proposal_repairs_started: usize,
    proposal_input: Option<serde_json::Value>,
    repair_pending: bool,
}

impl LabStateMachine {
    /// Build the production state machine. Merely constructing it performs no
    /// filesystem or world side effect.
    #[must_use]
    pub fn new(
        client: Box<dyn LlmClient>,
        budget: LabBudget,
        output_root: impl Into<PathBuf>,
    ) -> Self {
        let output_root = output_root.into();
        Self::with_executor_and_notebook_root(
            client,
            budget,
            Box::new(MatchedSeedExecutor::new(output_root.clone())),
            Some(output_root),
        )
    }

    /// Build a state machine around an explicit execution boundary.
    #[must_use]
    pub fn with_executor(
        client: Box<dyn LlmClient>,
        budget: LabBudget,
        executor: Box<dyn ExperimentExecutor>,
    ) -> Self {
        Self::with_executor_and_notebook_root(client, budget, executor, None)
    }

    /// Attach an operator research goal to guide experiment proposals.
    #[must_use]
    pub fn with_goal(mut self, goal: impl Into<String>) -> Self {
        self.goal = Some(goal.into());
        self
    }

    /// Rejections retained from the initial proposal and its bounded repair turns.
    #[must_use]
    pub fn proposal_rejections(&self) -> &[ProposalRejection] {
        &self.proposal_rejections
    }

    /// Repair provider calls actually started, excluding the initial proposal.
    #[must_use]
    pub const fn proposal_repairs_started(&self) -> usize {
        self.proposal_repairs_started
    }

    fn with_executor_and_notebook_root(
        client: Box<dyn LlmClient>,
        budget: LabBudget,
        executor: Box<dyn ExperimentExecutor>,
        notebook_root: Option<PathBuf>,
    ) -> Self {
        Self {
            phase: LabPhase::Propose,
            goal: None,
            spec: None,
            validated_spec: None,
            validation_errors: Vec::new(),
            proposal_id: None,
            budget,
            runs_spent: 0,
            ticks_spent: 0,
            tokens_spent: 0,
            iterations: 0,
            executed_spec_hashes: BTreeSet::new(),
            run_summaries: Vec::new(),
            analysis: None,
            rendered_notebook: None,
            notebook_path: None,
            failure_reason: None,
            client,
            executor,
            notebook_root,
            proposal_rejections: Vec::new(),
            proposal_repairs_started: 0,
            proposal_input: None,
            repair_pending: false,
        }
    }

    /// Advance exactly one phase.
    ///
    /// # Errors
    ///
    /// Returns a typed provider, validation, planning, budget, or execution
    /// error. A proposal refusal with phase `Propose` and a pending repair is
    /// recoverable by the next step; [`Self::run_to_completion`] drives those
    /// bounded corrections automatically. No executor call is possible before
    /// `Validate` succeeds.
    pub fn step(&mut self) -> Result<LabPhase, LabError> {
        if self.phase == LabPhase::Propose {
            // Reopening a session starts new scientific work. Even admission or
            // provider failures must not reuse an earlier proposal's results.
            // Rejected arguments and diagnostics remain available for repair.
            self.spec = None;
            self.validated_spec = None;
            self.proposal_id = None;
            self.run_summaries.clear();
            self.analysis = None;
            self.rendered_notebook = None;
            self.notebook_path = None;
        }
        if !matches!(self.phase, LabPhase::Report | LabPhase::Finished) {
            if self.iterations >= self.budget.max_iterations {
                self.failure_reason = Some(self.with_proposal_rejections(format!(
                    "iteration budget exhausted after {} transitions (limit {})",
                    self.iterations, self.budget.max_iterations
                )));
                self.phase = LabPhase::Report;
                return Ok(self.phase);
            }
            self.iterations += 1;
        }

        let transition = match self.phase {
            LabPhase::Propose => self.propose(),
            LabPhase::Validate => self.validate(),
            LabPhase::Execute => self.execute(),
            LabPhase::Analyze => self.analyze(),
            LabPhase::Report => self.report(),
            LabPhase::Finished => Ok(()),
        };
        if let Err(error) = &transition {
            self.failure_reason = Some(self.with_proposal_rejections(error.to_string()));
        }
        transition?;
        Ok(self.phase)
    }

    fn with_proposal_rejections(&self, reason: String) -> String {
        if self.proposal_rejections.is_empty() {
            return reason;
        }
        let mut rendered = format!(
            "{reason}\nProposal corrections started: {} / {MAX_PROPOSAL_REPAIR_ATTEMPTS}.",
            self.proposal_repairs_started
        );
        for rejected in &self.proposal_rejections {
            rendered.push_str("\nRejected proposal ");
            rendered.push_str(&rejected.proposal_id);
            rendered.push_str(": ");
            rendered.push_str(&rejected.message);
        }
        rendered
    }

    fn reject_proposal(&mut self, error: LabError) -> LabError {
        let errors = match &error {
            LabError::Validation { errors, .. } => errors.clone(),
            _ => Vec::new(),
        };
        // Manual callers can reopen the public phase. Retained diagnostics still
        // stay bounded to the initial proposal plus its two corrections.
        if self.proposal_rejections.len() <= MAX_PROPOSAL_REPAIR_ATTEMPTS {
            self.proposal_rejections.push(ProposalRejection {
                proposal_id: self.proposal_id.clone().unwrap_or_default(),
                errors,
                message: error.to_string(),
            });
        }
        self.repair_pending = self.proposal_repairs_started < MAX_PROPOSAL_REPAIR_ATTEMPTS;
        self.phase = if self.repair_pending {
            LabPhase::Propose
        } else {
            LabPhase::Report
        };
        tracing::warn!(
            phase = "validate",
            proposal_id = self.proposal_id.as_deref().unwrap_or("unavailable"),
            repairs_started = self.proposal_repairs_started,
            repair_limit = MAX_PROPOSAL_REPAIR_ATTEMPTS,
            decision = if self.repair_pending { "repair" } else { "abandon" },
            rationale = %error,
            "lab proposal rejected without allocating scientific work"
        );
        error
    }

    fn propose(&mut self) -> Result<(), LabError> {
        let remaining_tokens = self.budget.max_tokens.saturating_sub(self.tokens_spent);
        if remaining_tokens == 0 {
            self.phase = LabPhase::Report;
            return Err(LabError::TokenBudgetExceeded {
                used: self.tokens_spent,
                allowed: self.budget.max_tokens,
            });
        }
        let mut user_content = match &self.goal {
            Some(goal) if !goal.trim().is_empty() => {
                format!(
                    "Propose one matched-seed experiment within the supplied schema to investigate this goal:\n\n{}",
                    goal.trim()
                )
            }
            _ => "Propose one matched-seed experiment within the supplied schema.".to_owned(),
        };
        if self.repair_pending {
            let Some(rejection) = self.proposal_rejections.last() else {
                self.phase = LabPhase::Report;
                return Err(LabError::State("proposal repair has no retained refusal".to_owned()));
            };
            let feedback = serde_json::json!({
                "rejected_proposal": self.proposal_input,
                "validation_errors": rejection.errors,
                "refusal": rejection.message,
                "remaining_runs": self.budget.max_runs.saturating_sub(self.runs_spent),
                "remaining_ticks": self.budget.max_ticks.saturating_sub(self.ticks_spent),
                "repair_attempt": self.proposal_repairs_started + 1,
                "repair_limit": MAX_PROPOSAL_REPAIR_ATTEMPTS,
            });
            user_content.push_str(
                "\n\nThe previous proposal was refused before any runs were started. \
                 Correct every reported error and call propose_experiment once with a complete \
                 replacement proposal. Rejected arguments and validator feedback follow as JSON:\n",
            );
            user_content.push_str(&feedback.to_string());
        }
        let request = LlmRequest {
            system: "You propose bounded, falsifiable ScriptBots experiments. Call the offered \
                     tool exactly once; prose is not an experiment. Config factors, brain families \
                     and intervention_schedules form a full treatment product over matched seeds. \
                     The first expanded arm is the baseline; put an empty schedule first to compare \
                     an untreated control with timed numeric config patches. Same-tick patch order matters. \
                     Set include_pairwise_interactions=true only when the hypothesis calls for interactions \
                     between at least two varying axes. This predeclares every two-axis contrast against \
                     the first levels, with other axes held at their first levels; it does not estimate \
                     interactions averaged over the full grid."
                .to_owned(),
            messages: vec![LlmMessage {
                role: "user".to_owned(),
                content: user_content,
            }],
            tools: vec![propose_experiment_tool()?],
            max_tokens: u32::try_from(remaining_tokens.min(2_048)).unwrap_or(2_048),
        };
        if self.repair_pending {
            self.proposal_repairs_started += 1;
            self.repair_pending = false;
        }
        let response = match self.client.complete(&request) {
            Ok(resp) => resp,
            Err(err) => {
                if let Some(usage) = err.partial_usage() {
                    let used = usize::try_from(u64::from(usage.input) + u64::from(usage.output))
                        .unwrap_or(usize::MAX);
                    self.tokens_spent = self.tokens_spent.saturating_add(used);
                }
                self.phase = LabPhase::Report;
                return Err(LabError::Llm(err));
            }
        };
        let used =
            usize::try_from(u64::from(response.usage.input) + u64::from(response.usage.output))
                .unwrap_or(usize::MAX);
        self.tokens_spent = self.tokens_spent.saturating_add(used);
        if self.tokens_spent > self.budget.max_tokens {
            self.phase = LabPhase::Report;
            return Err(LabError::TokenBudgetExceeded {
                used: self.tokens_spent,
                allowed: self.budget.max_tokens,
            });
        }
        if response.stop_reason != StopReason::ToolUse || response.tool_calls.len() != 1 {
            self.phase = LabPhase::Report;
            return Err(LabError::ProposalToolCall {
                found: response.tool_calls.len(),
            });
        }
        let call = response
            .tool_calls
            .into_iter()
            .next()
            .ok_or(LabError::ProposalToolCall { found: 0 })?;
        if call.name != PROPOSE_EXPERIMENT_TOOL_NAME {
            self.phase = LabPhase::Report;
            return Err(LabError::ProposalToolCall { found: 1 });
        }
        let proposal_id = stable_value_id(&call.arguments);
        self.proposal_input = Some(call.arguments.clone());
        // The newly observed arguments replace the current proposal even when
        // schema decoding fails. Earlier refusals remain in their own history.
        self.proposal_id = Some(proposal_id.clone());
        self.spec = None;
        self.validated_spec = None;
        self.validation_errors.clear();
        let spec: ExperimentSpec = match serde_json::from_value(call.arguments) {
            Ok(spec) => spec,
            Err(error) => {
                tracing::warn!(
                    phase = "propose",
                    proposal_id = %proposal_id,
                    hypothesis_id = %proposal_id,
                    knobs = ?["unknown"],
                    seeds = ?[0u64; 0],
                    runs_spent = self.runs_spent,
                    tokens_spent = self.tokens_spent,
                    decision = "rejected",
                    rationale = "lab proposal failed canonical schema decoding",
                    stage = "propose",
                    error_codes = ?["invalid_proposal"],
                    budget_decision = "not_allocated",
                    "lab proposal failed canonical schema decoding"
                );
                self.proposal_id = Some(proposal_id);
                return Err(self.reject_proposal(LabError::InvalidProposal(error.to_string())));
            }
        };
        let knob_names: Vec<String> = spec.factors.iter().map(|f| f.knob_path.clone()).collect();
        tracing::info!(
            phase = "propose",
            proposal_id = %proposal_id,
            hypothesis_id = %proposal_id,
            hypothesis = %spec.hypothesis,
            knobs = ?knob_names,
            seeds = ?spec.seeds,
            runs_spent = self.runs_spent,
            tokens_spent = self.tokens_spent,
            decision = "proposed",
            rationale = "decoded through canonical tool schema",
            stage = "propose",
            model_id = self.client.model_id(),
            "lab proposal decoded through canonical tool schema"
        );
        if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
            eprintln!(
                "[lab_trace] propose: proposal_id={} hypothesis=\"{}\" knobs={:?} seeds={:?} runs_spent={} tokens_spent={}",
                proposal_id,
                spec.hypothesis,
                knob_names,
                spec.seeds,
                self.runs_spent,
                self.tokens_spent
            );
        }
        self.proposal_id = Some(proposal_id);
        self.spec = Some(spec);
        self.phase = LabPhase::Validate;
        Ok(())
    }

    fn validate(&mut self) -> Result<(), LabError> {
        let spec = self
            .spec
            .as_ref()
            .ok_or_else(|| LabError::State("Validate phase has no proposal".to_owned()))?;
        let remaining_runs = self.budget.max_runs.saturating_sub(self.runs_spent);
        let operator_budget = SpecBudget {
            runs: u32::try_from(remaining_runs).unwrap_or(u32::MAX),
            ticks: self.budget.max_ticks.saturating_sub(self.ticks_spent),
        };
        let validated = match validate_spec(spec, operator_budget) {
            Ok(validated) => validated,
            Err(errors) => {
                let codes = errors.iter().map(SpecError::code).collect::<Vec<_>>();
                let knob_names: Vec<String> =
                    spec.factors.iter().map(|f| f.knob_path.clone()).collect();
                tracing::warn!(
                    phase = "validate",
                    proposal_id = self.proposal_id.as_deref().unwrap_or("unavailable"),
                    hypothesis_id = self.proposal_id.as_deref().unwrap_or("unavailable"),
                    knobs = ?knob_names,
                    seeds = ?spec.seeds,
                    runs_spent = self.runs_spent,
                    tokens_spent = self.tokens_spent,
                    decision = "rejected",
                    rationale = "proposal failed canonical validation",
                    stage = "validate",
                    error_codes = ?codes,
                    budget_decision = "rejected",
                    "lab proposal rejected before execution"
                );
                if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
                    eprintln!(
                        "[lab_trace] validate: REJECTED proposal_id={} errors={:?}",
                        self.proposal_id.as_deref().unwrap_or("unavailable"),
                        codes
                    );
                }
                self.validation_errors.clone_from(&errors);
                let error = LabError::Validation {
                    rendered: render_errors(&errors),
                    errors,
                };
                return Err(self.reject_proposal(error));
            }
        };
        for (arm_index, arm) in validated.arms.iter().enumerate() {
            if let Err(reason) = validate_scenario_arm(&arm.config_overrides) {
                return Err(self.reject_proposal(LabError::InvalidExecutionPlan {
                    arm: arm_index,
                    reason,
                }));
            }
        }
        if self.executed_spec_hashes.contains(&validated.spec_id) {
            self.phase = LabPhase::Report;
            return Err(LabError::DuplicateExperiment(validated.spec_id.clone()));
        }
        let knob_names: Vec<String> = validated
            .spec
            .factors
            .iter()
            .map(|f| f.knob_path.clone())
            .collect();
        let cost = validated.cost();
        tracing::info!(
            phase = "validate",
            proposal_id = self.proposal_id.as_deref().unwrap_or("unavailable"),
            hypothesis_id = %validated.spec_id,
            spec_id = %validated.spec_id,
            knobs = ?knob_names,
            seeds = ?validated.seeds,
            runs_spent = self.runs_spent,
            tokens_spent = self.tokens_spent,
            stage = "validate",
            expanded_arms = validated.arms.len(),
            arm_assignments = ?validated.arms,
            runs = cost.runs,
            ticks = cost.ticks,
            max_runs = operator_budget.runs,
            max_ticks = operator_budget.ticks,
            decision = "accepted",
            rationale = "passed canonical validation",
            budget_decision = "accepted",
            "lab proposal passed canonical validation"
        );
        if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
            eprintln!(
                "[lab_trace] validate: ACCEPTED spec_id={} arms={} seeds={:?} runs={} ticks={}",
                validated.spec_id,
                validated.arms.len(),
                validated.seeds,
                cost.runs,
                cost.ticks
            );
        }
        self.validation_errors.clear();
        self.failure_reason = None;
        self.validated_spec = Some(validated);
        self.phase = LabPhase::Execute;
        Ok(())
    }

    fn execute(&mut self) -> Result<(), LabError> {
        let validated = self
            .validated_spec
            .as_ref()
            .ok_or_else(|| LabError::State("Execute phase has no validated spec".to_owned()))?;
        let cost = validated.cost();
        let expected_runs = usize::try_from(cost.runs)
            .map_err(|_| LabError::State(format!("run count {} does not fit usize", cost.runs)))?;

        // Crossing this line allocates the complete preflight cost even if the
        // executor later reports a failed run. A failed experiment is not free.
        self.runs_spent = self.runs_spent.saturating_add(expected_runs);
        self.ticks_spent = self.ticks_spent.saturating_add(cost.ticks);
        let receipt = match self.executor.execute(validated) {
            Ok(receipt) => receipt,
            Err(error) => {
                self.phase = LabPhase::Report;
                return Err(LabError::Execution(error));
            }
        };
        if receipt.runs != expected_runs || receipt.ticks != cost.ticks {
            self.phase = LabPhase::Report;
            return Err(LabError::AccountingMismatch {
                expected_runs,
                expected_ticks: cost.ticks,
                actual_runs: receipt.runs,
                actual_ticks: receipt.ticks,
            });
        }
        if receipt.summaries.len() != expected_runs {
            self.phase = LabPhase::Report;
            return Err(LabError::Execution(format!(
                "experiment {} returned {} summaries for {expected_runs} completed runs",
                validated.spec_id,
                receipt.summaries.len()
            )));
        }
        let knob_names: Vec<String> = validated
            .spec
            .factors
            .iter()
            .map(|f| f.knob_path.clone())
            .collect();
        tracing::info!(
            phase = "execute",
            hypothesis_id = %validated.spec_id,
            spec_id = %validated.spec_id,
            knobs = ?knob_names,
            seeds = ?validated.seeds,
            runs_spent = self.runs_spent,
            tokens_spent = self.tokens_spent,
            decision = "executed",
            rationale = "runs completed and verified",
            stage = "execute",
            runs = expected_runs,
            ticks = cost.ticks,
            "matched-seed runs executed successfully"
        );
        if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
            eprintln!(
                "[lab_trace] execute: spec_id={} runs_spent={} ticks_spent={} summaries={}",
                validated.spec_id,
                self.runs_spent,
                self.ticks_spent,
                receipt.summaries.len()
            );
        }
        self.run_summaries = receipt.summaries;
        self.executed_spec_hashes.insert(validated.spec_id.clone());
        self.phase = LabPhase::Analyze;
        Ok(())
    }

    fn analyze(&mut self) -> Result<(), LabError> {
        let validated = self
            .validated_spec
            .as_ref()
            .ok_or_else(|| LabError::State("Analyze phase has no validated spec".to_owned()))?;
        let started = std::time::Instant::now();
        let analysis = match analyze_matched_seed_runs_with_interactions(
            &self.run_summaries,
            &validated.spec.metrics,
            AnalysisParams::default(),
            &validated.interaction_contrasts,
        ) {
            Ok(analysis) => analysis,
            Err(error) => {
                self.phase = LabPhase::Report;
                return Err(LabError::Analysis(error));
            }
        };
        let knob_names: Vec<String> = validated
            .spec
            .factors
            .iter()
            .map(|f| f.knob_path.clone())
            .collect();
        tracing::info!(
            phase = "analyze",
            hypothesis_id = %validated.spec_id,
            spec_id = %validated.spec_id,
            knobs = ?knob_names,
            seeds = ?validated.seeds,
            runs_spent = self.runs_spent,
            tokens_spent = self.tokens_spent,
            decision = "analyzed",
            rationale = "canonical statistics computed",
            stage = "analyze",
            inputs = self.run_summaries.len(),
            effects = analysis.effects.len(),
            interactions = analysis.interactions.len(),
            correction = analysis.params.correction.as_str(),
            alternative = analysis.params.alternative.as_str(),
            bootstrap_iterations = analysis.params.bootstrap_iterations,
            permutation_iterations = analysis.params.permutation_iterations,
            resampling_seed = analysis.params.resampling_seed,
            elapsed_micros = started.elapsed().as_micros(),
            "matched-seed summaries analyzed by the canonical statistics authority"
        );
        if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
            eprintln!(
                "[lab_trace] analyze: spec_id={} effects={} correction={}",
                validated.spec_id,
                analysis.effects.len(),
                analysis.params.correction.as_str()
            );
        }
        self.analysis = Some(analysis);
        self.phase = LabPhase::Report;
        Ok(())
    }

    /// Report metadata and charged budget for the notebook contract.
    fn notebook_context(&self) -> crate::lab::notebook::NotebookContext {
        crate::lab::notebook::NotebookContext {
            model_id: self.client.model_id().to_owned(),
            build: crate::BuildProvenanceV0::current(),
            max_runs: self.budget.max_runs,
            runs_charged: self.runs_spent,
            max_ticks: self.budget.max_ticks,
            ticks_charged: self.ticks_spent,
            max_tokens: self.budget.max_tokens,
            tokens_charged: self.tokens_spent,
            max_iterations: self.budget.max_iterations,
            iterations: self.iterations,
            failure_reason: self.failure_reason.clone(),
        }
    }

    fn report(&mut self) -> Result<(), LabError> {
        // Reporting is terminal even if an artifact cannot be written. Preserve
        // the in-memory report, but never advertise a path that failed admission.
        self.phase = LabPhase::Finished;
        let (Some(validated), Some(analysis)) =
            (self.validated_spec.as_ref(), self.analysis.as_ref())
        else {
            let mut context = self.notebook_context();
            context
                .failure_reason
                .get_or_insert_with(|| "no validated statistical analysis was produced".to_owned());
            let goal = self.goal.as_deref().unwrap_or_else(|| {
                self.spec
                    .as_ref()
                    .map_or("No validated experiment hypothesis is available.", |spec| {
                        spec.hypothesis.as_str()
                    })
            });
            let rendered = match NotebookRenderer::render_markdown(goal, &[], &[], &context) {
                Ok(rendered) => rendered,
                Err(_) => self.generate_notebook(),
            };
            self.rendered_notebook = Some(rendered);
            if let Some(root) = &self.notebook_root {
                let report_id = self
                    .proposal_id
                    .as_deref()
                    .unwrap_or("unvalidated-proposal");
                let directory = root.join(report_id).join("notebook");
                let path = NotebookRenderer::render_notebook(
                    report_id,
                    goal,
                    &[],
                    &[],
                    &directory,
                    &context,
                )
                .map_err(LabError::Notebook)?;
                self.notebook_path = Some(path);
            }
            return Ok(());
        };
        let known_runs = run_refs(&self.run_summaries);
        let goal = if let Some(ref user_goal) = self.goal {
            if user_goal.trim() == validated.spec.hypothesis.trim() {
                format!(
                    "{}\n\n- Validated Spec ID: {}",
                    validated.spec.hypothesis, validated.spec_id
                )
            } else {
                format!(
                    "{}\n\n- Research Goal: {}\n- Validated Spec ID: {}",
                    validated.spec.hypothesis,
                    user_goal.trim(),
                    validated.spec_id
                )
            }
        } else {
            format!(
                "{}\n\n- Validated Spec ID: {}",
                validated.spec.hypothesis, validated.spec_id
            )
        };
        let claims = match claims_from_analysis_with_interactions(
            analysis,
            &self.run_summaries,
            &validated.interaction_contrasts,
            &validated.spec.hypothesis,
            &validated.spec.falsifier,
        ) {
            Ok(claims) => claims,
            Err(error) => {
                self.phase = LabPhase::Finished;
                return Err(LabError::Notebook(error));
            }
        };
        let context = self.notebook_context();
        let rendered =
            match NotebookRenderer::render_markdown(&goal, &claims, &known_runs, &context) {
                Ok(rendered) => rendered,
                Err(error) => {
                    self.phase = LabPhase::Finished;
                    return Err(LabError::Notebook(error));
                }
            };
        if let Some(root) = &self.notebook_root {
            let directory = root.join(&validated.spec_id).join("notebook");
            let path = NotebookRenderer::render_notebook(
                &validated.spec_id,
                &goal,
                &claims,
                &known_runs,
                &directory,
                &context,
            )
            .map_err(LabError::Notebook)?;
            self.notebook_path = Some(path);
        }
        let knob_names: Vec<String> = validated
            .spec
            .factors
            .iter()
            .map(|f| f.knob_path.clone())
            .collect();
        tracing::info!(
            phase = "report",
            hypothesis_id = %validated.spec_id,
            spec_id = %validated.spec_id,
            knobs = ?knob_names,
            seeds = ?validated.seeds,
            runs_spent = self.runs_spent,
            tokens_spent = self.tokens_spent,
            decision = "reported",
            rationale = "notebook rendered and verified",
            stage = "report",
            effects = analysis.effects.len(),
            interactions = analysis.interactions.len(),
            notebook_bytes = rendered.len(),
            "provenance-checked lab notebook rendered"
        );
        if std::env::var("SCRIPTBOTS_LAB_TRACE").is_ok() {
            eprintln!(
                "[lab_trace] report: spec_id={} notebook_bytes={} path={:?}",
                validated.spec_id,
                rendered.len(),
                self.notebook_path
            );
        }
        self.rendered_notebook = Some(rendered);
        self.phase = LabPhase::Finished;
        Ok(())
    }

    /// Return the completed report, or an explicitly provisional state summary.
    #[must_use]
    pub fn generate_notebook(&self) -> String {
        if let Some(rendered) = &self.rendered_notebook {
            return rendered.clone();
        }
        let hypothesis = self
            .spec
            .as_ref()
            .map(|s| s.hypothesis.as_str())
            .unwrap_or("N/A");
        let spec_id = self
            .validated_spec
            .as_ref()
            .map_or("unvalidated", |spec| spec.spec_id.as_str());
        let seeds = self
            .validated_spec
            .as_ref()
            .map_or_else(|| "[]".to_owned(), |spec| format!("{:?}", spec.seeds));
        let arms = self.validated_spec.as_ref().map_or_else(
            || "[]".to_owned(),
            |spec| serde_json::to_string(&spec.arms).unwrap_or_else(|_| "[]".to_owned()),
        );
        format!(
            "# ScriptBots Autonomous Science Lab Notebook\n\n\
             ## Hypothesis\n\
             {hypothesis}\n\n\
             ## Provisional State\n\
             No completed statistical report has been rendered yet.\n\n\
             - Spec ID: {spec_id}\n\
             - Matched Seeds: {seeds}\n\
             - Ordered Arms: {arms}\n\
             - Runs Spent: {} / {}\n\
             - Ticks Spent: {} / {}\n\
             - Iterations: {} / {}\n\
             - Failure: {}\n",
            self.runs_spent,
            self.budget.max_runs,
            self.ticks_spent,
            self.budget.max_ticks,
            self.iterations,
            self.budget.max_iterations,
            self.failure_reason.as_deref().unwrap_or("none recorded")
        )
    }

    /// Return the written notebook path, if one was persisted.
    #[must_use]
    pub fn notebook_path(&self) -> Option<&PathBuf> {
        self.notebook_path.as_ref()
    }

    /// Advance the state machine repeatedly until reaching Finished or an unrecoverable error.
    pub fn run_to_completion(&mut self) -> Result<LabPhase, LabError> {
        while self.phase != LabPhase::Finished {
            let phase = match self.step() {
                Ok(phase) => phase,
                Err(
                    LabError::Validation { .. }
                    | LabError::InvalidProposal(_)
                    | LabError::InvalidExecutionPlan { .. },
                ) if self.phase == LabPhase::Propose && self.repair_pending => continue,
                Err(error) => {
                    if self.phase == LabPhase::Report {
                        if let Err(report) = self.report() {
                            return Err(LabError::PartialReport {
                                failure: Box::new(error),
                                report: Box::new(report),
                            });
                        }
                    }
                    return Err(error);
                }
            };
            if phase == LabPhase::Finished {
                break;
            }
        }
        Ok(self.phase)
    }
}

fn stable_value_id(value: &serde_json::Value) -> String {
    let encoded = serde_json::to_vec(value).unwrap_or_default();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in encoded {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::llm::{ScriptedClient, ScriptedTurn};
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::{Arc, Mutex};

    type RecordedRequests = Arc<Mutex<Vec<LlmRequest>>>;

    struct RecordingClient {
        client: ScriptedClient,
        requests: RecordedRequests,
    }

    impl LlmClient for RecordingClient {
        fn complete(
            &self,
            request: &LlmRequest,
        ) -> Result<crate::lab::llm::LlmResponse, LlmError> {
            self.requests
                .lock()
                .map_err(|error| LlmError::Transport(error.to_string()))?
                .push(request.clone());
            self.client.complete(request)
        }

        fn model_id(&self) -> &str {
            self.client.model_id()
        }
    }

    #[derive(Debug)]
    struct RecordingExecutor {
        calls: Arc<Mutex<Vec<ValidatedSpec>>>,
        marker: PathBuf,
    }

    impl ExperimentExecutor for RecordingExecutor {
        fn execute(&self, spec: &ValidatedSpec) -> Result<ExecutionReceipt, String> {
            std::fs::create_dir_all(&self.marker).map_err(|error| error.to_string())?;
            self.calls
                .lock()
                .map_err(|error| error.to_string())?
                .push(spec.clone());
            let cost = spec.cost();
            let mut summaries = Vec::new();
            for (arm_index, arm) in spec.arms.iter().enumerate() {
                let arm_id = u16::try_from(arm_index)
                    .map_err(|_| "arm index does not fit u16".to_owned())?;
                let config_bytes =
                    serde_json::to_vec(&arm.config_overrides).map_err(|error| error.to_string())?;
                let config_digest = blake3::hash(&config_bytes).to_hex().to_string();
                for &seed in &spec.seeds {
                    let seed_component = u32::try_from(seed % 17)
                        .map_err(|_| "bounded seed component does not fit u32".to_owned())?;
                    let arm_component = u32::from(arm_id)
                        .checked_mul(seed_component + 1)
                        .ok_or_else(|| "synthetic test outcome overflowed u32".to_owned())?;
                    let run_id = format!("{}-arm-{arm_id:03}-seed{seed}", spec.spec_id);
                    summaries.push(RunSummary::from_verified_parts(RunSummaryParts {
                        run_id: run_id.clone(),
                        arm_id,
                        seed,
                        config_digest: config_digest.clone(),
                        digest: format!("digest-{arm_id}-{seed}"),
                        ticks: spec.spec.ticks_per_run,
                        metrics: BTreeMap::from([(
                            "alive_agents".to_owned(),
                            f64::from(100 + seed_component + arm_component),
                        )]),
                        summary_artifact_digest: format!("summary-{run_id}"),
                        summary_path: None,
                        variant_id: format!("arm-{arm_id:03}"),
                        config_overrides: arm.config_overrides.clone(),
                        interventions: arm.interventions.clone(),
                        brain_family: arm.brain_family.clone(),
                    }));
                }
            }
            Ok(ExecutionReceipt {
                runs: usize::try_from(cost.runs)
                    .map_err(|_| "run count does not fit usize".to_owned())?,
                ticks: cost.ticks,
                summaries,
            })
        }
    }

    fn valid_input() -> serde_json::Value {
        serde_json::json!({
            "hypothesis": "faster food growth raises the final population",
            "falsifier": "matched seeds show no increase in alive agents",
            "factors": [{
                "knob_path": "food_growth_rate",
                "values": [0.01, 0.02]
            }],
            "seeds": {"base": 41, "count": 2},
            "ticks_per_run": 2,
            "metrics": ["alive_agents"],
            "budget": {"runs": 4, "ticks": 8}
        })
    }

    fn three_arm_input() -> serde_json::Value {
        serde_json::json!({
            "hypothesis": "faster food growth changes the final population",
            "falsifier": "matched-seed final populations are unchanged",
            "factors": [{
                "knob_path": "food_growth_rate",
                "values": [0.01, 0.02, 0.03]
            }],
            "seeds": {"base": 101, "count": 3},
            "ticks_per_run": 2,
            "metrics": ["alive_agents"],
            "budget": {"runs": 9, "ticks": 18}
        })
    }

    fn tool_turn(input: serde_json::Value) -> ScriptedTurn {
        ScriptedTurn::from_body(serde_json::json!({
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 4, "output_tokens": 6},
            "content": [{
                "type": "tool_use",
                "name": PROPOSE_EXPERIMENT_TOOL_NAME,
                "input": input
            }]
        }))
    }

    fn state_machine(
        input: serde_json::Value,
        marker: PathBuf,
        calls: Arc<Mutex<Vec<ValidatedSpec>>>,
    ) -> LabStateMachine {
        let client = ScriptedClient::new("offline-scripted", vec![tool_turn(input)]);
        LabStateMachine::with_executor(
            Box::new(client),
            LabBudget {
                max_runs: 64,
                max_ticks: 10_000,
                max_tokens: 1_000,
                max_iterations: 10,
            },
            Box::new(RecordingExecutor { calls, marker }),
        )
    }

    fn repair_state_machine(
        turns: Vec<ScriptedTurn>,
        marker: PathBuf,
        calls: Arc<Mutex<Vec<ValidatedSpec>>>,
    ) -> (LabStateMachine, RecordedRequests) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let client = RecordingClient {
            client: ScriptedClient::new("offline-scripted", turns),
            requests: Arc::clone(&requests),
        };
        let runner = LabStateMachine::with_executor(
            Box::new(client),
            LabBudget {
                max_runs: 64,
                max_ticks: 10_000,
                max_tokens: 1_000,
                max_iterations: 10,
            },
            Box::new(RecordingExecutor { calls, marker }),
        );
        (runner, requests)
    }

    #[test]
    fn proposal_repair_sends_all_errors_and_executes_only_the_valid_replacement() {
        let temp = tempfile::tempdir().expect("temporary repair root");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let marker = temp.path().join("accepted-only");
        let mut rejected = valid_input();
        rejected["falsifier"] = serde_json::json!("");
        rejected["metrics"] = serde_json::json!(["vibes"]);
        rejected["factors"][0]["knob_path"] = serde_json::json!("unknown.knob");
        let (mut lab, requests) = repair_state_machine(
            vec![tool_turn(rejected.clone()), tool_turn(valid_input())],
            marker.clone(),
            Arc::clone(&calls),
        );
        assert_eq!(lab.step().unwrap(), LabPhase::Validate);
        let error = lab.step().expect_err("invalid proposal is observable");
        let LabError::Validation { errors, rendered } = error else {
            panic!("expected a canonical validation refusal");
        };
        assert_eq!(
            errors.iter().map(SpecError::code).collect::<Vec<_>>(),
            ["empty_falsifier", "unknown_metric", "unknown_knob"]
        );
        assert_eq!(lab.phase, LabPhase::Propose);
        assert_eq!(lab.proposal_repairs_started(), 0);
        assert_eq!((lab.runs_spent, lab.ticks_spent), (0, 0));
        assert!(calls.lock().unwrap().is_empty());
        assert!(!marker.exists());

        assert_eq!(lab.step().unwrap(), LabPhase::Validate);
        let captured = requests.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[1].tools, captured[0].tools);
        assert_eq!(captured[1].max_tokens, 990);
        let prompt = &captured[1].messages[0].content;
        let feedback: serde_json::Value = serde_json::from_str(
            prompt.split_once("follow as JSON:\n").expect("repair feedback").1,
        )
        .unwrap();
        assert_eq!(feedback["rejected_proposal"], rejected);
        assert_eq!(
            feedback["validation_errors"],
            serde_json::to_value(&errors).unwrap()
        );
        assert!(feedback["refusal"].as_str().unwrap().contains(&rendered));
        assert_eq!(feedback["remaining_runs"], 64);
        assert_eq!(feedback["remaining_ticks"], 10_000);
        assert_eq!(feedback["repair_attempt"], 1);
        drop(captured);
        assert_eq!(lab.proposal_repairs_started(), 1);
        assert_eq!(lab.tokens_spent, 20);
        assert_eq!(lab.step().unwrap(), LabPhase::Execute);
        assert!(lab.validation_errors.is_empty());
        assert!(lab.failure_reason.is_none());
        assert_eq!(lab.run_to_completion().unwrap(), LabPhase::Finished);
        let executed = calls.lock().unwrap();
        assert_eq!(executed.len(), 1);
        assert_eq!(executed[0].seeds, [41, 42]);
        assert_eq!(executed[0].spec.metrics, ["alive_agents"]);
        assert_eq!((lab.runs_spent, lab.ticks_spent), (4, 8));
        assert_eq!(lab.proposal_rejections()[0].errors, errors);
        assert_eq!(requests.lock().unwrap().len(), 2);
    }

    #[test]
    fn proposal_repair_abandons_after_two_corrections_and_retains_every_refusal() {
        let temp = tempfile::tempdir().expect("temporary repair root");
        let marker = temp.path().join("never-executed");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut rejected = valid_input();
        rejected["metrics"] = serde_json::json!(["unmeasured_outcome"]);
        let (mut lab, requests) = repair_state_machine(
            vec![
                tool_turn(rejected.clone()),
                tool_turn(rejected.clone()),
                tool_turn(rejected),
                tool_turn(valid_input()),
            ],
            marker.clone(),
            Arc::clone(&calls),
        );
        assert!(matches!(
            lab.run_to_completion(),
            Err(LabError::Validation { .. })
        ));
        assert_eq!(lab.phase, LabPhase::Finished);
        assert_eq!(lab.proposal_repairs_started(), 2);
        assert_eq!(lab.proposal_rejections().len(), 3);
        assert_eq!(requests.lock().unwrap().len(), 3, "fourth turn stays unused");
        assert_eq!(lab.tokens_spent, 30);
        assert_eq!((lab.runs_spent, lab.ticks_spent), (0, 0));
        assert!(calls.lock().unwrap().is_empty());
        assert!(!marker.exists());
        let report = lab.rendered_notebook.as_deref().unwrap();
        assert!(report.contains("Proposal corrections started\\: 2 / 2"));
        for rejection in lab.proposal_rejections() {
            assert!(report.contains(&rejection.proposal_id));
            assert_eq!(rejection.errors.len(), 1);
            assert_eq!(rejection.errors[0].code(), "unknown_metric");
        }
    }

    #[test]
    fn proposal_repair_can_correct_schema_errors_without_running_malformed_input() {
        let temp = tempfile::tempdir().expect("temporary repair root");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut rejected = valid_input();
        rejected["target_knobs"] = serde_json::json!({"food_growth_rate": 0.2});
        let (mut lab, requests) = repair_state_machine(
            vec![tool_turn(rejected.clone()), tool_turn(valid_input())],
            temp.path().join("accepted-only"),
            Arc::clone(&calls),
        );
        assert!(matches!(
            lab.step(),
            Err(LabError::InvalidProposal(message)) if message.contains("target_knobs")
        ));
        assert_eq!(lab.phase, LabPhase::Propose);
        assert!(lab.spec.is_none());
        assert!(lab.validated_spec.is_none());
        assert!(calls.lock().unwrap().is_empty());
        assert_eq!(lab.run_to_completion().unwrap(), LabPhase::Finished);
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert_eq!(lab.proposal_repairs_started(), 1);
        assert_eq!(lab.proposal_rejections().len(), 1);
        assert!(lab.proposal_rejections()[0].errors.is_empty());
        let captured = requests.lock().unwrap();
        let feedback: serde_json::Value = serde_json::from_str(
            captured[1].messages[0]
                .content
                .split_once("follow as JSON:\n")
                .unwrap()
                .1,
        )
        .unwrap();
        assert_eq!(feedback["rejected_proposal"], rejected);
        assert!(feedback["refusal"].as_str().unwrap().contains("target_knobs"));
    }

    #[test]
    fn malformed_repair_cannot_report_the_previous_proposal_as_current() {
        let temp = tempfile::tempdir().expect("temporary repair root");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut rejected = valid_input();
        rejected["hypothesis"] = serde_json::json!("prior invalid hypothesis");
        rejected["falsifier"] = serde_json::json!("");
        let mut malformed = valid_input();
        malformed["target_knobs"] = serde_json::json!({});
        let malformed_id = stable_value_id(&malformed);
        let (mut lab, _) = repair_state_machine(
            vec![
                tool_turn(rejected),
                tool_turn(malformed.clone()),
                tool_turn(malformed),
            ],
            temp.path().join("never-executed"),
            Arc::clone(&calls),
        );
        assert_eq!(lab.step().unwrap(), LabPhase::Validate);
        assert!(matches!(lab.step(), Err(LabError::Validation { .. })));
        assert_eq!(lab.spec.as_ref().unwrap().hypothesis, "prior invalid hypothesis");
        assert!(matches!(lab.step(), Err(LabError::InvalidProposal(_))));
        assert_eq!(lab.proposal_id.as_deref(), Some(malformed_id.as_str()));
        assert!(lab.spec.is_none());
        assert!(lab.validated_spec.is_none());
        assert!(lab.validation_errors.is_empty());
        assert!(matches!(
            lab.run_to_completion(),
            Err(LabError::InvalidProposal(_))
        ));
        let report = lab.rendered_notebook.as_deref().unwrap();
        assert!(report.contains("No validated experiment hypothesis is available"));
        assert!(!report.contains("prior invalid hypothesis"));
        assert_eq!(lab.proposal_rejections()[0].errors[0].code(), "empty_falsifier");
        assert!(calls.lock().unwrap().is_empty());
        assert_eq!((lab.runs_spent, lab.ticks_spent), (0, 0));
    }

    #[test]
    fn proposal_repair_provider_failures_are_terminal_and_charge_partial_usage() {
        let cases = [
            (ScriptedTurn::from_raw("{truncated"), "invalid response", 10),
            (
                ScriptedTurn::from_body(serde_json::json!({
                    "stop_reason": "refusal",
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                    "content": []
                })),
                "model refused",
                10,
            ),
            (
                ScriptedTurn::from_status(
                    500,
                    r#"{"error":{"message":"partial response failed"},"usage":{"input_tokens":7,"output_tokens":3}}"#,
                ),
                "partial response failed",
                20,
            ),
        ];
        for (failure, expected, tokens) in cases {
            let temp = tempfile::tempdir().expect("temporary repair root");
            let marker = temp.path().join("never-executed");
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut rejected = valid_input();
            rejected["falsifier"] = serde_json::json!("");
            let (mut lab, requests) = repair_state_machine(
                vec![tool_turn(rejected), failure, tool_turn(valid_input())],
                marker.clone(),
                Arc::clone(&calls),
            );
            let error = lab.run_to_completion().expect_err("provider failure is terminal");
            assert!(matches!(error, LabError::Llm(_)));
            assert!(error.to_string().contains(expected), "{error}");
            assert_eq!(requests.lock().unwrap().len(), 2);
            assert_eq!(lab.proposal_repairs_started(), 1);
            assert_eq!(lab.tokens_spent, tokens);
            assert_eq!(lab.phase, LabPhase::Finished);
            assert_eq!((lab.runs_spent, lab.ticks_spent), (0, 0));
            assert!(calls.lock().unwrap().is_empty());
            assert!(!marker.exists());
            assert!(lab.rendered_notebook.as_deref().unwrap().contains("Rejected proposal"));
            assert_eq!(lab.proposal_rejections()[0].errors[0].code(), "empty_falsifier");
        }
    }

    #[test]
    fn proposal_repair_respects_remaining_token_and_iteration_admission() {
        for token_limit in [true, false] {
            let temp = tempfile::tempdir().expect("temporary repair root");
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut rejected = valid_input();
            rejected["falsifier"] = serde_json::json!("");
            let (mut lab, requests) = repair_state_machine(
                vec![tool_turn(rejected), tool_turn(valid_input())],
                temp.path().join("never-executed"),
                Arc::clone(&calls),
            );
            if token_limit {
                lab.budget.max_tokens = 10;
                assert!(matches!(
                    lab.run_to_completion(),
                    Err(LabError::TokenBudgetExceeded { used: 10, allowed: 10 })
                ));
            } else {
                lab.budget.max_iterations = 2;
                assert_eq!(lab.run_to_completion().unwrap(), LabPhase::Finished);
                assert!(lab.failure_reason.as_deref().unwrap().contains("iteration budget"));
            }
            assert_eq!(requests.lock().unwrap().len(), 1, "no unfunded correction call");
            assert_eq!(lab.proposal_repairs_started(), 0);
            assert_eq!(lab.tokens_spent, 10);
            assert!(lab.iterations <= lab.budget.max_iterations);
            assert_eq!((lab.runs_spent, lab.ticks_spent), (0, 0));
            assert!(calls.lock().unwrap().is_empty());
            assert!(lab.rendered_notebook.is_some());
        }
    }

    #[test]
    fn proposal_repair_report_failure_preserves_both_errors_and_no_false_path() {
        let temp = tempfile::tempdir().expect("temporary repair root");
        let blocked_root = temp.path().join("existing-file");
        fs::write(&blocked_root, b"retained evidence").unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut rejected = valid_input();
        rejected["falsifier"] = serde_json::json!("");
        let (mut lab, _) = repair_state_machine(
            vec![tool_turn(rejected); 3],
            temp.path().join("never-executed"),
            Arc::clone(&calls),
        );
        lab.notebook_root = Some(blocked_root.clone());
        let error = lab.run_to_completion().expect_err("partial report cannot be written");
        let LabError::PartialReport { failure, report } = error else {
            panic!("both proposal and report failures must be observable");
        };
        assert!(matches!(*failure, LabError::Validation { .. }));
        assert!(matches!(*report, LabError::Notebook(_)));
        assert_eq!(lab.phase, LabPhase::Finished);
        assert!(lab.notebook_path().is_none());
        assert!(lab.rendered_notebook.is_some());
        assert_eq!(fs::read(blocked_root).unwrap(), b"retained evidence");
        assert!(calls.lock().unwrap().is_empty());
    }

    #[test]
    fn reopened_session_failures_do_not_reuse_prior_science_or_report_paths() {
        struct RefusingExecutor;

        impl ExperimentExecutor for RefusingExecutor {
            fn execute(&self, _spec: &ValidatedSpec) -> Result<ExecutionReceipt, String> {
                Err("replacement execution failed".to_owned())
            }
        }

        for stage in ["provider", "execution", "analysis", "iterations"] {
            let temp = tempfile::tempdir().expect("temporary reopened session");
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut replacement = valid_input();
            replacement["hypothesis"] = serde_json::json!("replacement hypothesis");
            replacement["falsifier"] = serde_json::json!("replacement outcome is unchanged");
            replacement["seeds"]["base"] = serde_json::json!(101);
            if stage == "analysis" {
                // The executor fixture emits only alive_agents, so a different
                // admissible metric must be refused by the real analysis path.
                replacement["metrics"] = serde_json::json!(["average_energy"]);
            }
            let second_turn = if stage == "provider" {
                ScriptedTurn::from_status(
                    400,
                    r#"{"error":{"message":"replacement provider failed"}}"#,
                )
            } else {
                tool_turn(replacement)
            };
            let (mut lab, requests) = repair_state_machine(
                vec![tool_turn(valid_input()), second_turn],
                temp.path().join("executed"),
                Arc::clone(&calls),
            );
            assert_eq!(lab.run_to_completion().unwrap(), LabPhase::Finished);
            let prior_spec_id = lab.validated_spec.as_ref().unwrap().spec_id.clone();
            let prior_hashes = lab.executed_spec_hashes.clone();
            let prior_repairs = lab.proposal_repairs_started();
            let prior_report = lab.generate_notebook();
            assert!(prior_report.contains("Estimator**: paired_difference"));
            // Represent an already retained public report path without making
            // the synthetic executor claim production bundle artifacts.
            let prior_path = temp.path().join("prior-notebook.md");
            fs::write(&prior_path, &prior_report).unwrap();
            lab.notebook_path = Some(prior_path.clone());
            if stage == "execution" {
                lab.executor = Box::new(RefusingExecutor);
            } else if stage == "iterations" {
                lab.budget.max_iterations = lab.iterations;
            }
            lab.goal = Some("replacement hypothesis".to_owned());
            lab.phase = LabPhase::Propose;

            let result = lab.run_to_completion();
            match stage {
                "provider" => assert!(matches!(result, Err(LabError::Llm(_)))),
                "execution" => assert!(matches!(result, Err(LabError::Execution(_)))),
                "analysis" => assert!(matches!(result, Err(LabError::Analysis(_)))),
                "iterations" => {
                    assert_eq!(result.unwrap(), LabPhase::Finished);
                    assert!(
                        lab.failure_reason.as_deref().unwrap().contains("iteration budget")
                    );
                }
                _ => unreachable!("the fixture declares every failure stage"),
            }
            assert_eq!(lab.phase, LabPhase::Finished);
            assert!(lab.analysis.is_none(), "{stage}: old analysis survived");
            assert!(
                lab.notebook_path().is_none(),
                "{stage}: old report path survived"
            );
            let report = lab.generate_notebook();
            assert!(report.contains("replacement hypothesis"));
            assert!(report.contains("No completed cohort exists to reproduce"));
            assert!(!report.contains("Estimator**"), "{stage}: prior effect leaked");
            assert!(!report.contains(&prior_spec_id), "{stage}: prior spec leaked");
            assert_eq!(fs::read_to_string(prior_path).unwrap(), prior_report);
            assert_eq!(
                requests.lock().unwrap().len(),
                if stage == "iterations" { 1 } else { 2 }
            );
            assert_eq!(lab.proposal_repairs_started(), prior_repairs);
            assert!(lab.executed_spec_hashes.is_superset(&prior_hashes));
            let charges = (lab.runs_spent, lab.ticks_spent, lab.tokens_spent);
            if matches!(stage, "provider" | "iterations") {
                assert_eq!(charges, (4, 8, 10));
                assert!(lab.spec.is_none());
                assert!(lab.validated_spec.is_none());
                assert!(lab.proposal_id.is_none());
            } else {
                assert_eq!(charges, (8, 16, 20));
            }
            if stage == "analysis" {
                assert_eq!(lab.run_summaries.len(), 4);
                assert!(lab.run_summaries.iter().all(|run| run.seed >= 101));
                assert_eq!(lab.executed_spec_hashes.len(), 2);
            } else {
                assert!(
                    lab.run_summaries.is_empty(),
                    "{stage}: prior summaries survived"
                );
                assert_eq!(lab.executed_spec_hashes, prior_hashes);
            }
        }
    }

    #[test]
    fn zero_completed_runs_preserve_partial_budget_and_escape_failure() {
        let temp = tempfile::tempdir().expect("temp dir");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut runner = state_machine(valid_input(), temp.path().join("unused"), calls);
        runner.runs_spent = 4;
        runner.ticks_spent = 8;
        runner.failure_reason = Some("<script>alert(1)</script>".to_owned());
        runner.notebook_root = Some(temp.path().to_path_buf());
        runner.phase = LabPhase::Report;
        assert_eq!(runner.step().expect("partial report"), LabPhase::Finished);
        let report = runner.generate_notebook();
        for section in [
            "Goal",
            "Methods",
            "Results",
            "Claims",
            "What Would Falsify This",
            "What I Did Not Test",
            "Budget Ledger",
            "Reproduce",
            "Environment / non-reproducible",
        ] {
            let heading = report
                .lines()
                .find(|line| line.starts_with("## ") && line.ends_with(section))
                .expect("required partial report section");
            let content = report.split_once(heading).expect("section").1;
            assert!(
                !content
                    .split("\n## ")
                    .next()
                    .expect("section body")
                    .trim()
                    .is_empty()
            );
        }
        assert!(!report.contains("<script>"));
        assert!(report.contains("&lt;script&gt;"));
        assert!(report.contains("| Runs | 4 | 64 | 0 |"));
        assert!(report.contains("| Ticks | 8 | 10000 | 0 |"));
        assert!(report.contains("No completed cohort exists to reproduce"));
        assert_eq!(
            fs::read_to_string(runner.notebook_path.as_ref().expect("partial artifact")).unwrap(),
            report
        );
    }

    #[test]
    fn rejected_proposal_retains_partial_report_before_returning_error() {
        let temp = tempfile::tempdir().expect("temp dir");
        let marker = temp.path().join("executor-called");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut runner = state_machine(valid_input(), marker.clone(), Arc::clone(&calls));
        runner.client = Box::new(ScriptedClient::new(
            "offline-scripted",
            vec![tool_turn(valid_input()); 3],
        ));
        runner.budget.max_runs = 1;
        runner.notebook_root = Some(temp.path().to_path_buf());
        assert!(matches!(
            runner.run_to_completion(),
            Err(LabError::Validation { .. })
        ));
        assert_eq!(runner.phase, LabPhase::Finished);
        assert!(!marker.exists());
        let report =
            fs::read_to_string(runner.notebook_path.as_ref().expect("failure notebook")).unwrap();
        assert!(report.contains("| Runs | 0 | 1 | 0 |"));
        assert!(report.contains("No completed cohort exists to reproduce"));
    }

    #[test]
    fn valid_tool_proposal_reaches_the_executor_as_the_canonical_plan() {
        let temp = tempfile::tempdir().expect("temp dir");
        let marker = temp.path().join("executor-called");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut runner = state_machine(valid_input(), marker.clone(), Arc::clone(&calls));

        assert_eq!(runner.step().expect("proposal"), LabPhase::Validate);
        assert_eq!(runner.tokens_spent, 10);
        assert!(runner.proposal_id.is_some());
        assert_eq!(runner.step().expect("validation"), LabPhase::Execute);
        let validated = runner
            .validated_spec
            .as_ref()
            .expect("validated spec")
            .clone();
        assert_eq!(validated.arms.len(), 2);
        assert_eq!(validated.seeds, [41, 42]);
        assert_eq!(validated.cost().runs, 4);

        assert_eq!(runner.step().expect("execution"), LabPhase::Analyze);
        assert_eq!(runner.runs_spent, 4);
        assert_eq!(runner.ticks_spent, 8);
        assert!(marker.is_dir());
        let recorded = calls.lock().expect("recorded calls");
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0], validated);
        drop(recorded);

        assert_eq!(runner.step().expect("analysis"), LabPhase::Report);
        let analysis = runner.analysis.as_ref().expect("analysis retained");
        assert_eq!(analysis.effects.len(), 1);
        assert_eq!(analysis.effects[0].metric, "alive_agents");
        assert_eq!(runner.run_summaries.len(), 4);
        assert_eq!(runner.step().expect("report"), LabPhase::Finished);
        let notebook = runner.generate_notebook();
        assert!(notebook.contains("faster food growth"));
        assert!(notebook.contains(&validated.spec_id));
        assert!(notebook.contains("Estimator**: paired_difference"));
        assert!(notebook.contains("Correction**: benjamini_hochberg"));
        assert!(notebook.contains("Matched Pairs**: 2"));
        assert!(notebook.contains("reproduce.sh"));
        assert_eq!(runner.rendered_notebook.as_deref(), Some(notebook.as_str()));
    }

    #[test]
    fn real_matched_seed_pipeline_is_byte_stable_and_data_responsive() {
        let temp = tempfile::tempdir().expect("temporary experiment root");
        // Notebook output rejects symlinked ancestors; macOS's default /var
        // temporary path is an alias, so use the canonical fixture root.
        let temp_root = temp.path().canonicalize().expect("canonical fixture root");
        let run_lab = |output_root: PathBuf| {
            // The provider response is an offline canonical tool fixture; validation, world
            // execution, bundle verification, statistics, and notebook materialization are real.
            let client =
                ScriptedClient::new("offline-scripted", vec![tool_turn(three_arm_input())]);
            let mut lab = LabStateMachine::new(
                Box::new(client),
                LabBudget {
                    max_runs: 9,
                    max_ticks: 18,
                    max_tokens: 1_000,
                    max_iterations: 10,
                },
                output_root,
            );
            for expected in [
                LabPhase::Validate,
                LabPhase::Execute,
                LabPhase::Analyze,
                LabPhase::Report,
                LabPhase::Finished,
            ] {
                assert_eq!(lab.step().expect("real lab transition"), expected);
            }
            lab
        };
        let first_lab = run_lab(temp_root.join("first"));
        assert_eq!(first_lab.runs_spent, 9);
        assert_eq!(first_lab.ticks_spent, 18);
        assert_eq!(first_lab.run_summaries.len(), 9);
        assert_eq!(
            first_lab
                .run_summaries
                .iter()
                .map(|summary| summary.config_digest.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            9,
            "the authoritative executed-config digest must include each matched seed"
        );
        assert_eq!(
            first_lab
                .analysis
                .as_ref()
                .expect("analysis retained")
                .effects
                .len(),
            2
        );
        let first = first_lab
            .rendered_notebook
            .as_ref()
            .expect("notebook retained");
        let notebook_path = first_lab
            .notebook_path
            .as_ref()
            .expect("production report materialized");
        assert_eq!(
            fs::read_to_string(notebook_path).expect("materialized notebook readable"),
            first.as_str()
        );

        let repeated_lab = run_lab(temp_root.join("repeated"));
        assert_eq!(
            repeated_lab.rendered_notebook.as_ref(),
            Some(first),
            "independent executions of the same seeds must produce a byte-stable report"
        );

        let validated = first_lab
            .validated_spec
            .as_ref()
            .expect("validated spec retained");
        let render = |summaries: &[RunSummary]| {
            let analysis = analyze_matched_seed_runs(
                summaries,
                &validated.spec.metrics,
                AnalysisParams::default(),
            )
            .expect("verified summaries analyze");
            assert_eq!(analysis.effects.len(), 2);
            let claims = claims_from_analysis(
                &analysis,
                summaries,
                &validated.spec.hypothesis,
                &validated.spec.falsifier,
            )
            .expect("analysis retains exact run provenance");
            let goal = format!(
                "{}\n\n- Validated Spec ID: {}",
                validated.spec.hypothesis, validated.spec_id
            );
            NotebookRenderer::render_markdown(
                &goal,
                &claims,
                &run_refs(summaries),
                &first_lab.notebook_context(),
            )
            .expect("verified analysis renders")
        };
        let mut reordered = first_lab.run_summaries.clone();
        reordered.reverse();
        assert_eq!(
            render(&reordered),
            first.as_str(),
            "input order must not change the scientific report"
        );

        let mut changed = first_lab.run_summaries.clone();
        let treatment_index = changed
            .iter()
            .position(|summary| summary.arm_id == 1)
            .expect("treatment run");
        let treatment = &changed[treatment_index];
        let mut changed_metrics = treatment.metrics.clone();
        *changed_metrics
            .get_mut("alive_agents")
            .expect("reported metric") += 1.0;
        changed[treatment_index] = RunSummary::from_verified_parts(RunSummaryParts {
            run_id: treatment.run_id.clone(),
            arm_id: treatment.arm_id,
            seed: treatment.seed,
            config_digest: treatment.config_digest.clone(),
            digest: blake3::hash(b"independently changed world fixture")
                .to_hex()
                .to_string(),
            ticks: treatment.ticks,
            metrics: changed_metrics,
            summary_artifact_digest: blake3::hash(
                b"independently changed verified summary fixture",
            )
            .to_hex()
            .to_string(),
            summary_path: None,
            variant_id: treatment.variant_id.clone(),
            config_overrides: treatment.config_overrides.clone(),
            interventions: treatment.interventions.clone(),
            brain_family: treatment.brain_family.clone(),
        });
        assert_ne!(
            render(&changed),
            first.as_str(),
            "a changed observed outcome must change the report"
        );
    }

    #[test]
    fn real_lab_pipeline_analyzes_and_reports_verified_energy_and_food_endpoints() {
        let temp = tempfile::tempdir().expect("temporary experiment root");
        let root = temp.path().canonicalize().expect("canonical fixture root");
        let mut input = valid_input();
        input["metrics"] = serde_json::json!(["average_energy", "total_food"]);
        let client = ScriptedClient::new("offline-scripted", vec![tool_turn(input)]);
        let mut lab = LabStateMachine::new(
            Box::new(client),
            LabBudget {
                max_runs: 4,
                max_ticks: 8,
                max_tokens: 1_000,
                max_iterations: 10,
            },
            root,
        );
        for expected in [
            LabPhase::Validate,
            LabPhase::Execute,
            LabPhase::Analyze,
            LabPhase::Report,
            LabPhase::Finished,
        ] {
            assert_eq!(lab.step().expect("real endpoint pipeline"), expected);
        }
        let analysis = lab.analysis.as_ref().expect("analysis retained");
        assert_eq!(analysis.effects.len(), 2);
        assert_eq!(
            analysis
                .effects
                .iter()
                .map(|effect| effect.metric.as_str())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["average_energy", "total_food"])
        );
        for run in &lab.run_summaries {
            assert_eq!(run.metrics.len(), crate::lab::spec::KNOWN_METRICS.len());
            assert!(run.metrics.values().all(|value| value.is_finite()));
            let summary_path = std::path::Path::new(run.summary_path.as_ref().unwrap());
            let bundle = summary_path.parent().unwrap().parent().unwrap();
            let observed = verify_portable_run_bundle(bundle)
                .unwrap()
                .final_state
                .unwrap();
            assert_eq!(run.metrics, observed.summary.available_metrics());
            assert_eq!(
                run.summary_artifact_digest,
                observed.summary_artifact_digest
            );
        }
        let notebook = lab.rendered_notebook.as_ref().expect("report retained");
        assert!(notebook.contains(r"**Metric**: average\_energy"));
        assert!(notebook.contains(r"**Metric**: total\_food"));
        assert!(notebook.contains("Matched Pairs**: 2"));
    }

    #[test]
    fn real_lab_family_comparison_binds_each_matched_run_to_its_planned_treatment() {
        let temp = tempfile::tempdir().expect("temporary experiment root");
        let root = temp.path().canonicalize().expect("canonical fixture root");
        let mut input = valid_input();
        input["hypothesis"] = "brain family changes the final energy at matched seeds".into();
        input["falsifier"] = "matched-seed total energy is unchanged across families".into();
        input["factors"] = serde_json::json!([]);
        input["brain_families"] = serde_json::json!(["mlp", "dwraon"]);
        input["metrics"] = serde_json::json!(["total_energy", "average_health"]);
        let client = ScriptedClient::new("offline-scripted", vec![tool_turn(input)]);
        let mut lab = LabStateMachine::new(
            Box::new(client),
            LabBudget {
                max_runs: 4,
                max_ticks: 8,
                max_tokens: 1_000,
                max_iterations: 10,
            },
            root.clone(),
        );
        for expected in [
            LabPhase::Validate,
            LabPhase::Execute,
            LabPhase::Analyze,
            LabPhase::Report,
            LabPhase::Finished,
        ] {
            assert_eq!(lab.step().expect("real family pipeline"), expected);
        }
        assert_eq!(lab.runs_spent, 4);
        assert_eq!(lab.ticks_spent, 8);
        assert_eq!(lab.run_summaries.len(), 4);
        let validated = lab
            .validated_spec
            .as_ref()
            .expect("canonical family proposal");
        assert_eq!(
            validated.spec.brain_families,
            ["mlp.baseline", "dwraon.baseline"]
        );
        for (arm_id, family) in ["mlp.baseline", "dwraon.baseline"].into_iter().enumerate() {
            let runs = lab
                .run_summaries
                .iter()
                .filter(|run| usize::from(run.arm_id) == arm_id)
                .collect::<Vec<_>>();
            assert_eq!(
                runs.iter().map(|run| run.seed).collect::<Vec<_>>(),
                [41, 42]
            );
            for run in runs {
                assert_eq!(run.brain_family, family);
                assert!(run.config_overrides.is_empty());
                let summary_path = std::path::Path::new(run.summary_path.as_ref().unwrap());
                let bundle = summary_path.parent().unwrap().parent().unwrap();
                let observed = verify_portable_run_bundle(bundle)
                    .unwrap()
                    .final_state
                    .unwrap();
                assert_eq!(observed.summary.brain_family, family);
                assert_eq!(observed.scientific_digest, run.digest);
            }
        }
        for seed in [41, 42] {
            let pair = lab
                .run_summaries
                .iter()
                .filter(|run| run.seed == seed)
                .collect::<Vec<_>>();
            assert_eq!(pair.len(), 2);
            assert_eq!(pair[0].config_digest, pair[1].config_digest);
            assert_ne!(
                pair[0].digest, pair[1].digest,
                "the family axis must produce different executed brain states"
            );
        }
        let analysis = lab.analysis.as_ref().expect("matched family analysis");
        assert_eq!(analysis.effects.len(), 2);
        let notebook = lab.rendered_notebook.as_ref().expect("family report");
        for family in [r"brain: mlp\.baseline", r"brain: dwraon\.baseline"] {
            assert!(notebook.contains(family));
        }
        let notebook_dir = lab.notebook_path.as_ref().unwrap().parent().unwrap();
        let reproduction: serde_json::Value =
            serde_json::from_slice(&fs::read(notebook_dir.join("reproduction.json")).unwrap())
                .unwrap();
        assert_eq!(reproduction["variants"][0]["brain_family"], "mlp.baseline");
        assert_eq!(
            reproduction["variants"][1]["brain_family"],
            "dwraon.baseline"
        );

        // Unchanged, internally consistent bundles still cannot be attributed
        // to a different family or configuration than the validated plan.
        let status: ExperimentBatchStatus = serde_json::from_slice(
            &fs::read(root.join(&validated.spec_id).join("status.json")).unwrap(),
        )
        .unwrap();
        let mut wrong_family = validated.arms.clone();
        wrong_family[0].brain_family = "dwraon.baseline".to_owned();
        let error = completed_run_summaries(&wrong_family, &status).unwrap_err();
        assert!(
            error.contains("differs from planned arm 0 family"),
            "{error}"
        );
        let mut wrong_config = validated.arms.clone();
        wrong_config[0]
            .config_overrides
            .insert("food_growth_rate".to_owned(), serde_json::json!(0.123));
        let error = completed_run_summaries(&wrong_config, &status).unwrap_err();
        assert!(
            error.contains("normalized configuration differs from planned arm 0"),
            "{error}"
        );
    }

    #[test]
    fn real_scheduled_bundle_requires_exact_ordered_lab_arm_provenance() {
        let temp = tempfile::tempdir().expect("temporary scheduled experiment root");
        let arm = Arm {
            brain_family: crate::experiment_runner::DEFAULT_EXPERIMENT_BRAIN_FAMILY.to_owned(),
            config_overrides: BTreeMap::new(),
            interventions: Vec::new(),
        };
        let interventions = vec![
            crate::ScenarioInterventionV1 {
                tick: 0,
                set: serde_json::json!({"food_growth_rate": 0.01}),
            },
            crate::ScenarioInterventionV1 {
                tick: 0,
                set: serde_json::json!({"food_growth_rate": 0.02}),
            },
            crate::ScenarioInterventionV1 {
                tick: 1,
                set: serde_json::json!({"food_growth_rate": 0.03}),
            },
        ];
        let runner = MatchedSeedExperimentRunner::new(
            "scheduled-outside-lab",
            MatchedSeedCohort {
                cohort_id: "matched-seeds".to_owned(),
                seeds: vec![41],
            },
            vec![ScenarioVariant {
                variant_id: "arm-000".to_owned(),
                brain_family: arm.brain_family.clone(),
                config_overrides: arm.config_overrides.clone(),
                interventions: interventions.clone(),
            }],
            2,
            1,
            temp.path().join("bundles"),
        );
        let status = runner
            .execute_batch(&temp.path().join("status.json"))
            .unwrap();
        assert_eq!(status.completed_runs, 1, "{status:?}");
        assert_eq!(status.failed_runs, 0, "{status:?}");
        let record = &status.runs[0];
        let verified =
            verify_portable_run_bundle(std::path::Path::new(record.bundle_path.as_ref().unwrap()))
                .expect("the scheduled bundle has valid restored scientific evidence");
        assert_eq!(
            verified.final_state.unwrap().scientific_digest,
            record.final_digest.as_ref().unwrap().as_str()
        );
        let error = completed_run_summaries(std::slice::from_ref(&arm), &status)
            .expect_err("Lab provenance cannot discard a real scheduled treatment");
        assert!(
            error.contains("intervention schedule differs from planned Lab arm 0"),
            "{error}"
        );
        let mut declared = arm;
        declared.interventions = interventions.clone();
        let summaries = completed_run_summaries(std::slice::from_ref(&declared), &status)
            .expect("the exact planned schedule admits verified scientific evidence");
        assert_eq!(summaries[0].interventions, interventions);
        assert!(summaries[0].verify_analysis_input().is_valid());
        let mut reordered = declared.clone();
        reordered.interventions.swap(0, 1);
        let mut retimed = declared;
        retimed.interventions[1].tick = 1;
        for different in [reordered, retimed] {
            let error = completed_run_summaries(&[different], &status)
                .expect_err("matching final configuration cannot hide changed timing or ordering");
            assert!(
                error.contains("intervention schedule differs from planned Lab arm 0"),
                "{error}"
            );
        }
    }

    #[test]
    fn extinct_cohorts_keep_totals_but_refuse_unobserved_population_endpoints() {
        let temp = tempfile::tempdir().unwrap();
        let common = BTreeMap::from([
            ("food_intake_rate".to_owned(), serde_json::json!(0.0)),
            ("movement_drain".to_owned(), serde_json::json!(0.0)),
            ("spike_damage".to_owned(), serde_json::json!(0.0)),
            (
                "temperature_discomfort_rate".to_owned(),
                serde_json::json!(0.0),
            ),
            ("population_minimum".to_owned(), serde_json::json!(0)),
            ("population_spawn_interval".to_owned(), serde_json::json!(0)),
        ]);
        let arms = [0.0, 1.0]
            .into_iter()
            .map(|drain| {
                let mut config_overrides = common.clone();
                config_overrides.insert("metabolism_drain".to_owned(), serde_json::json!(drain));
                Arm {
                    brain_family: crate::experiment_runner::DEFAULT_EXPERIMENT_BRAIN_FAMILY
                        .to_owned(),
                    config_overrides,
                    interventions: Vec::new(),
                }
            })
            .collect::<Vec<_>>();
        let variants = arms
            .iter()
            .enumerate()
            .map(|(index, arm)| ScenarioVariant {
                variant_id: format!("arm-{index:03}"),
                brain_family: arm.brain_family.clone(),
                config_overrides: arm.config_overrides.clone(),
                interventions: Vec::new(),
            })
            .collect();
        let runner = MatchedSeedExperimentRunner::new(
            "extinct-endpoints",
            MatchedSeedCohort {
                cohort_id: "matched-seeds".to_owned(),
                seeds: vec![41, 42],
            },
            variants,
            3,
            2,
            temp.path().join("bundles"),
        );
        let status = runner
            .execute_batch(&temp.path().join("status.json"))
            .unwrap();
        assert_eq!(status.completed_runs, 4);
        assert_eq!(status.failed_runs, 0);
        let summaries = completed_run_summaries(&arms, &status).unwrap();
        for run in summaries.iter().filter(|run| run.arm_id == 1) {
            assert_eq!(run.metrics["alive_agents"].to_bits(), 0.0_f64.to_bits());
            assert_eq!(run.metrics["total_energy"].to_bits(), 0.0_f64.to_bits());
            for missing in [
                "average_energy",
                "average_health",
                "mean_age",
                "max_age",
                "max_generation",
            ] {
                assert!(!run.metrics.contains_key(missing), "{missing} was imputed");
            }
        }
        analyze_matched_seed_runs(
            &summaries,
            &["alive_agents".to_owned(), "total_energy".to_owned()],
            AnalysisParams::default(),
        )
        .expect("observed zero totals remain valid endpoints");
        assert_eq!(
            analyze_matched_seed_runs(
                &summaries,
                &["average_energy".to_owned()],
                AnalysisParams::default(),
            )
            .unwrap_err(),
            StatsError::MissingMetric("average_energy".to_owned())
        );
    }

    #[test]
    fn analysis_ingestion_rejects_a_summary_changed_after_bundle_verification() {
        let proposed: ExperimentSpec =
            serde_json::from_value(valid_input()).expect("canonical proposal");
        let validated = validate_spec(&proposed, SpecBudget { runs: 4, ticks: 8 })
            .expect("bounded proposal validates");
        let temp = tempfile::tempdir().expect("temporary experiment root");
        MatchedSeedExecutor::new(temp.path())
            .execute(&validated)
            .expect("real bundle cohort");
        let status_path = temp.path().join(&validated.spec_id).join("status.json");
        let status: ExperimentBatchStatus = serde_json::from_slice(
            &fs::read(&status_path).expect("completed status remains readable"),
        )
        .expect("completed status schema");
        let bundle_dir = PathBuf::from(
            status.runs[0]
                .bundle_path
                .as_ref()
                .expect("completed run bundle"),
        );
        let manifest_path = bundle_dir.join("bundle_manifest.json");
        let manifest_bytes = fs::read(&manifest_path).expect("bundle manifest");
        let mut manifest: RunBundleV1 =
            serde_json::from_slice(&manifest_bytes).expect("bundle manifest schema");
        let checkpoint = manifest
            .artifacts
            .iter_mut()
            .find(|entry| entry.relative_path == "checkpoints/final.checkpoint")
            .expect("final checkpoint entry");
        assert!(checkpoint.bytes_len > 512 * 1_024);
        checkpoint.bytes_len = MAX_BUNDLE_ARTIFACT_BYTES + 1;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap())
            .expect("write deliberately oversized declaration");
        let error = completed_run_summaries(&validated.arms, &status)
            .expect_err("an artifact above the producer limit must be refused");
        assert!(
            error.contains("artifact_bytes"),
            "unexpected refusal: {error}"
        );
        fs::write(&manifest_path, &manifest_bytes).expect("restore original manifest");
        let summary_path = PathBuf::from(
            status.runs[0]
                .bundle_path
                .as_ref()
                .expect("completed run bundle"),
        )
        .join("exports/summary.csv");
        let summary = fs::read_to_string(&summary_path).expect("summary fixture");
        let mut lines = summary.lines();
        let header = lines.next().expect("summary header");
        let row = lines.next().expect("summary row");
        let mut cells = row.split(',').map(str::to_owned).collect::<Vec<_>>();
        let alive = cells[1].parse::<u32>().expect("alive count");
        cells[1] = alive.saturating_add(1).to_string();
        fs::write(&summary_path, format!("{header}\n{}\n", cells.join(",")))
            .expect("deliberate post-verification mutation");

        let error = completed_run_summaries(&validated.arms, &status)
            .expect_err("artifact mutation must fail closed");
        assert!(
            error.contains("no longer matches its verified bundle artifact entry"),
            "unexpected refusal: {error}"
        );

        // Coherent outer checksums cannot turn invented endpoints, missing values,
        // non-finite observations or a legacy schema into scientific evidence.
        let original: RunBundleV1 = serde_json::from_slice(&manifest_bytes).unwrap();
        let headers = header.split(',').collect::<Vec<_>>();
        let original_cells = row.split(',').map(str::to_owned).collect::<Vec<_>>();
        for (field, value) in [
            ("total_energy", "123456789.5"),
            ("average_energy", "123456789.5"),
            ("average_health", "123456789.5"),
            ("mean_age", "123456789.5"),
            ("max_age", "123456789"),
            ("max_generation", "123456789"),
            ("total_food", "123456789.5"),
            ("average_energy", ""),
            ("average_health", "NaN"),
            ("schema_version", "1"),
        ] {
            let index = headers.iter().position(|header| *header == field).unwrap();
            let mut cells = original_cells.clone();
            cells[index] = value.to_owned();
            let forged = format!("{header}\n{}\n", cells.join(","));
            fs::write(&summary_path, forged.as_bytes()).unwrap();
            let mut manifest = original.clone();
            let entry = manifest
                .artifacts
                .iter_mut()
                .find(|entry| entry.relative_path == "exports/summary.csv")
                .unwrap();
            entry.bytes_len = u64::try_from(forged.len()).unwrap();
            entry.blake3_hex = blake3::hash(forged.as_bytes()).to_hex().to_string();
            fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            scriptbots_storage::verify_run_bundle(&bundle_dir)
                .expect("forged endpoint retains coherent artifact hashes");
            let error = completed_run_summaries(&validated.arms, &status)
                .expect_err("only restored observations may enter cohort analysis");
            assert!(
                error.contains("V2 endpoint summary differs"),
                "{field}={value:?}: {error}"
            );
        }
        fs::write(&summary_path, summary.as_bytes()).unwrap();
        fs::write(&manifest_path, manifest_bytes).unwrap();
    }

    #[test]
    fn invalid_tool_proposals_report_all_codes_before_any_side_effect() {
        let temp = tempfile::tempdir().expect("temp dir");
        let marker = temp.path().join("must-not-exist");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let input = serde_json::json!({
            "hypothesis": "a malformed but decodable proposal",
            "falsifier": "",
            "factors": [
                {"knob_path": "unknown.knob", "values": [1]},
                {"knob_path": "food_growth_rate", "values": [2.0, 2.0, "NaN"]}
            ],
            "seeds": {"base": u64::MAX, "count": 2},
            "ticks_per_run": 100,
            "metrics": ["vibes"],
            "budget": {"runs": 1, "ticks": 1}
        });
        let mut runner = state_machine(input, marker.clone(), Arc::clone(&calls));
        assert_eq!(runner.step().expect("proposal"), LabPhase::Validate);
        let error = runner.step().expect_err("canonical validation must reject");
        let LabError::Validation { errors, .. } = error else {
            panic!("expected complete validation error set, got {error:?}");
        };
        assert_eq!(
            errors.iter().map(SpecError::code).collect::<Vec<_>>(),
            [
                "empty_falsifier",
                "unknown_metric",
                "unknown_knob",
                "out_of_range",
                "out_of_range",
                "non_finite",
                "duplicate_arm",
                "seed_overflow",
                "cost_exceeds_budget",
            ]
        );
        assert_eq!(runner.phase, LabPhase::Propose);
        assert_eq!(runner.runs_spent, 0);
        assert_eq!(runner.ticks_spent, 0);
        assert!(runner.validated_spec.is_none());
        assert!(calls.lock().expect("calls").is_empty());
        assert!(!marker.exists());
        assert!(matches!(
            runner.run_to_completion(),
            Err(LabError::Llm(LlmError::FixtureExhausted))
        ));
        assert_eq!(runner.phase, LabPhase::Finished);
        let report = runner
            .rendered_notebook
            .as_deref()
            .expect("typed refusal report retained");
        assert!(report.contains("experiment proposal failed validation"));
    }

    #[test]
    fn unavailable_family_is_refused_before_execution_or_run_budget_charges() {
        let temp = tempfile::tempdir().expect("temporary experiment root");
        let marker = temp.path().join("must-not-exist");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut input = valid_input();
        input["brain_families"] = serde_json::json!(["neuroflow"]);
        let mut lab = state_machine(input, marker.clone(), Arc::clone(&calls));
        assert_eq!(lab.step().expect("proposal"), LabPhase::Validate);
        let error = lab
            .step()
            .expect_err("unexecutable family must fail preflight");
        let LabError::Validation { errors, .. } = error else {
            panic!("expected canonical validation refusal, got {error:?}");
        };
        assert!(errors.iter().any(|error| matches!(
            error,
            SpecError::InvalidBrainFamily { name, .. } if name == "neuroflow"
        )));
        assert_eq!(lab.runs_spent, 0);
        assert_eq!(lab.ticks_spent, 0);
        assert!(lab.validated_spec.is_none());
        assert!(calls.lock().unwrap().is_empty());
        assert!(!marker.exists());
    }

    #[test]
    fn malformed_legacy_shape_never_reaches_validation_or_execution() {
        let temp = tempfile::tempdir().expect("temp dir");
        let marker = temp.path().join("must-not-exist");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut input = valid_input();
        input
            .as_object_mut()
            .expect("proposal object")
            .insert("target_knobs".to_owned(), serde_json::json!({}));
        let mut runner = state_machine(input, marker.clone(), Arc::clone(&calls));
        assert!(matches!(
            runner.step(),
            Err(LabError::InvalidProposal(message)) if message.contains("target_knobs")
        ));
        assert!(runner.proposal_id.is_some());
        assert_eq!(runner.phase, LabPhase::Propose);
        assert_eq!(runner.runs_spent, 0);
        assert_eq!(runner.ticks_spent, 0);
        assert!(calls.lock().expect("calls").is_empty());
        assert!(!marker.exists());
    }

    #[test]
    fn parse_lab_budget_variants() {
        let b1 = parse_lab_budget("40-runs").expect("40-runs");
        assert_eq!(b1.max_runs, 40);

        let b2 = parse_lab_budget("20_runs").expect("20_runs");
        assert_eq!(b2.max_runs, 20);

        let b3 = parse_lab_budget("15").expect("15");
        assert_eq!(b3.max_runs, 15);

        let b4 =
            parse_lab_budget("runs=25,ticks=5000,tokens=80000,iterations=15").expect("multi-axis");
        assert_eq!(b4.max_runs, 25);
        assert_eq!(b4.max_ticks, 5000);
        assert_eq!(b4.max_tokens, 80000);
        assert_eq!(b4.max_iterations, 15);

        assert!("invalid".parse::<LabBudget>().is_err());
        assert!("unknown_key=10".parse::<LabBudget>().is_err());
    }

    #[test]
    fn builtin_offline_fixture_generates_valid_spec() {
        let budget = LabBudget {
            max_runs: 4,
            max_ticks: 16,
            max_tokens: 100_000,
            max_iterations: 20,
        };
        let turn = builtin_offline_fixture("test goal", &budget);
        let content = &turn.body["content"][0]["input"];
        assert_eq!(content["hypothesis"], "test goal");
        assert_eq!(content["budget"]["runs"], 4);
        assert_eq!(content["budget"]["ticks"], 16);
    }

    #[test]
    fn with_goal_configures_state_machine() {
        let budget = LabBudget::default();
        let turn = builtin_offline_fixture("custom research goal", &budget);
        let client = Box::new(ScriptedClient::new("test", vec![turn]));
        let lab = LabStateMachine::new(client, budget, "/tmp").with_goal("custom research goal");
        assert_eq!(lab.goal.as_deref(), Some("custom research goal"));
    }
}
