//! FrankenTUI Model shell, command receipts, and ProgramSimulator harness (bd-2z0.6.8 / bd-2z0.6.3).
//!
//! The read-only model queues typed effects for the live adapter and displays
//! observed host receipts. Application and journal outcomes remain separate;
//! creating an intent does not create a checkpoint, branch, comparison or export.
//! The deterministic `ProgramSimulator` harness operates without a live world.

use super::science_screens::{self, *};
use super::science_widgets::*;
use crate::control::CommandStatusDto;
use ftui::core::event::{Event, KeyCode, KeyEvent};
use ftui::render::buffer::Buffer;
use ftui::render::cell::Cell;
use ftui::render::drawing::Draw;
use ftui::render::frame::Frame;
use ftui::runtime::subscription::{StopSignal, SubId, Subscription};
use ftui::runtime::{Cmd, Model, ProgramSimulator};
use scriptbots_core::ControlCommand;
use scriptbots_runtime::{
    ApplicationState, CommandId, CommandStatus, HostSessionId, JournalState, RejectionReason,
    lab_guide::{LabGuide, LabGuideStep},
    lab_workflows::{
        LabArchiveSelection, LabBranchCapabilities, LabCheckpoint, LabCheckpointArchive, LabMetric,
    },
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::mpsc::Sender;
use std::time::Duration;

/// Render text within the row's cell bounds, preserving complete Unicode graphemes.
pub fn print_to_frame(frame: &mut Frame, x: u16, y: u16, text: &str) {
    let width = frame.width();
    if x >= width || y >= frame.height() {
        return;
    }
    frame.print_text_clipped(x, y, text, Cell::default(), width);
}

/// Maximum number of receipts retained in the shell history.
pub(super) const MAX_RECEIPTS: usize = 32;

/// Divider and status rows reserved below science screen content.
pub(super) const SHELL_FOOTER_ROWS: u16 = 2;

/// Maximum number of effects awaiting the live adapter. Overflow rejects the
/// new intent without discarding any previously queued work.
const MAX_PENDING_EFFECTS: usize = 32;

/// Work requested by the model and performed by the live adapter.
#[derive(Debug, Clone)]
pub enum ShellEffect {
    SubmitCommand(ControlCommand),
    CreateCheckpoint {
        request_id: String,
    },
    ReviewCheckpoint {
        checkpoint_id: String,
    },
    InspectCheckpointArchive {
        request: u64,
        checkpoint: LabCheckpoint,
        cursor: Option<String>,
    },
    ReviewNarrative {
        route: ShellRoute,
        event: scriptbots_core::narrative::EventRecord,
    },
    BranchCheckpoint {
        request_id: String,
        checkpoint_id: String,
        branch_name: String,
        ticks: u64,
        intervention: Option<crate::branch_study::StudyIntervention>,
        intervention_delay_ticks: u64,
        archive: Option<(LabCheckpoint, LabArchiveSelection)>,
    },
    CancelCheckpointBranch,
    CompareExperiments {
        experiment_id: String,
        plan_digest: String,
        status_generation: u64,
        baseline: String,
        challenger: String,
        metric: LabMetric,
    },
    ExportScreenData {
        format: String,
    },
}

/// View routes in the FrankenTUI Evolution Lab shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShellRoute {
    Dashboard,
    WorldCanvas,
    Inspector,
    Lineages,
    BrainArena,
    Experiments,
    Replay,
    Environment,
    Diagnostics,
    HelpOverlay,
}

impl ShellRoute {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Dashboard => "Dashboard",
            Self::WorldCanvas => "WorldCanvas",
            Self::Inspector => "Inspector",
            Self::Lineages => "Lineages",
            Self::BrainArena => "BrainArena",
            Self::Experiments => "Experiments",
            Self::Replay => "Replay",
            Self::Environment => "Environment",
            Self::Diagnostics => "Diagnostics",
            Self::HelpOverlay => "HelpOverlay",
        }
    }

    pub fn tab_number(&self) -> Option<usize> {
        match self {
            Self::Dashboard => Some(1),
            Self::WorldCanvas => Some(2),
            Self::Inspector => Some(3),
            Self::Lineages => Some(4),
            Self::BrainArena => Some(5),
            Self::Experiments => Some(6),
            Self::Replay => Some(7),
            Self::Environment => Some(8),
            Self::Diagnostics => Some(9),
            Self::HelpOverlay => None,
        }
    }

    pub fn all_screens() -> &'static [ShellRoute] {
        &[
            Self::Dashboard,
            Self::WorldCanvas,
            Self::Inspector,
            Self::Lineages,
            Self::BrainArena,
            Self::Experiments,
            Self::Replay,
            Self::Environment,
            Self::Diagnostics,
        ]
    }
}

/// Lifecycle status for an action submitted to the HostCore command bus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReceiptStatusKind {
    /// Command envelope created and queued for host admission.
    Pending,
    /// Admitted by host; assigned admission sequence and control revision.
    Admitted,
    /// Applied by HostCore; scientific/control revisions advanced.
    Applied,
    /// Persisted to FrankenSQLite storage journal; durability receipt received.
    Durable,
    /// Rejected by host authority (e.g. invalid parameter, conflicting state).
    Rejected(String),
    /// Execution failed on host.
    Failed(String),
    /// Command rejected due to control revision drift; recovering target revision.
    StaleRevision { observed: u64, expected: u64 },
}

/// Structured receipt entry displayed in the TUI receipt rail and status bar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandReceiptEntry {
    pub command_id: String,
    pub action: String,
    pub status: ReceiptStatusKind,
    /// Actual runtime journal state, independent of whether application succeeded.
    /// Locally queued intents have no observed journal state.
    pub journal_state: Option<JournalState>,
    pub control_revision: u64,
    pub scientific_revision: u64,
    pub timestamp_tick: u64,
}

impl CommandReceiptEntry {
    pub fn new(
        command_id: impl Into<String>,
        action: impl Into<String>,
        status: ReceiptStatusKind,
    ) -> Self {
        Self {
            command_id: command_id.into(),
            action: action.into(),
            status,
            journal_state: None,
            control_revision: 0,
            scientific_revision: 0,
            timestamp_tick: 0,
        }
    }

    pub fn from_dto(dto: &CommandStatusDto, action: impl Into<String>, tick: u64) -> Self {
        let status = match dto.application_state.as_str() {
            "rejected" => {
                ReceiptStatusKind::Rejected(format!("rejected at rev {}", dto.control_revision))
            }
            "failed" => {
                ReceiptStatusKind::Failed(format!("failed at rev {}", dto.control_revision))
            }
            "applied" if dto.journal_state == "durable" => ReceiptStatusKind::Durable,
            "applied" => ReceiptStatusKind::Applied,
            "admitted" => ReceiptStatusKind::Admitted,
            _ => ReceiptStatusKind::Pending,
        };
        Self {
            command_id: dto.command_id.clone(),
            action: action.into(),
            status,
            journal_state: match dto.journal_state.as_str() {
                "not_required" => Some(JournalState::NotRequired),
                "pending" => Some(JournalState::Pending),
                "committed_volatile" => Some(JournalState::CommittedVolatile),
                "durable" => Some(JournalState::Durable),
                // The DTO does not carry JournalFailure diagnostic details.
                _ => None,
            },
            control_revision: dto.control_revision,
            scientific_revision: dto.scientific_revision,
            timestamp_tick: tick,
        }
    }

    pub fn from_runtime_status(
        command_id: &CommandId,
        action: impl Into<String>,
        status: &CommandStatus,
        tick: u64,
        control_revision: u64,
        scientific_revision: u64,
    ) -> Self {
        let receipt_status = match status.application() {
            ApplicationState::Applied(_) if matches!(status.journal(), JournalState::Durable) => {
                ReceiptStatusKind::Durable
            }
            ApplicationState::Applied(_) => ReceiptStatusKind::Applied,
            ApplicationState::Admitted => ReceiptStatusKind::Admitted,
            ApplicationState::Rejected(RejectionReason::ControlRevisionConflict {
                expected,
                actual,
            }) => ReceiptStatusKind::StaleRevision {
                expected: expected.get(),
                observed: actual.get(),
            },
            ApplicationState::Rejected(reason) => {
                ReceiptStatusKind::Rejected(format!("{reason:?}"))
            }
            ApplicationState::Failed(failure) => ReceiptStatusKind::Failed(format!("{failure:?}")),
        };
        let (tick, control_revision, scientific_revision) = match status.application() {
            ApplicationState::Applied(applied) => (
                applied.tick.0,
                applied.revisions.control.get(),
                applied.revisions.scientific.get(),
            ),
            _ => (tick, control_revision, scientific_revision),
        };
        Self {
            command_id: command_id.to_string(),
            action: action.into(),
            status: receipt_status,
            journal_state: Some(status.journal().clone()),
            control_revision,
            scientific_revision,
            timestamp_tick: tick,
        }
    }

    /// Application completion and journal finality are independent observations.
    pub fn awaits_observation(&self) -> bool {
        matches!(
            self.status,
            ReceiptStatusKind::Pending | ReceiptStatusKind::Admitted
        ) || matches!(self.journal_state, Some(JournalState::Pending))
    }

    pub fn badge(&self) -> &'static str {
        match &self.status {
            ReceiptStatusKind::Pending => "[PENDING]",
            ReceiptStatusKind::Admitted => "[ADMITTED]",
            ReceiptStatusKind::Applied => "[APPLIED]",
            ReceiptStatusKind::Durable => "[DURABLE]",
            ReceiptStatusKind::Rejected(_) => "[REJECTED]",
            ReceiptStatusKind::Failed(_) => "[FAILED]",
            ReceiptStatusKind::StaleRevision { .. } => "[STALE_REV]",
        }
    }

    pub fn journal_label(&self) -> &'static str {
        match self.journal_state.as_ref() {
            Some(JournalState::NotRequired) => "not_required",
            Some(JournalState::Pending) => "pending",
            Some(JournalState::CommittedVolatile) => "volatile",
            Some(JournalState::Durable) => "durable",
            Some(JournalState::Failed(_)) => "failed",
            None => "unobserved",
        }
    }

    /// One-line observation for shared receipt strips and the retained native panels.
    /// The command journal never replaces its independent application outcome.
    pub fn summary(&self) -> String {
        let application = match &self.status {
            ReceiptStatusKind::Pending => "awaiting execution".into(),
            ReceiptStatusKind::Admitted => "admitted".into(),
            ReceiptStatusKind::Applied | ReceiptStatusKind::Durable => "applied".into(),
            ReceiptStatusKind::Rejected(reason) => format!("rejected: {reason}"),
            ReceiptStatusKind::Failed(error) => format!("failed: {error}"),
            ReceiptStatusKind::StaleRevision { observed, expected } => {
                format!("stale revision: expected {expected}, observed {observed}")
            }
        };
        let journal = match &self.journal_state {
            Some(JournalState::Failed(failure)) => {
                format!("failed ({}: {})", failure.code, failure.message)
            }
            _ => self.journal_label().into(),
        };
        format!(
            "{} journal={journal} {}: {application} id={}",
            self.badge(),
            self.action,
            self.command_id
        )
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status,
            ReceiptStatusKind::Durable
                | ReceiptStatusKind::Rejected(_)
                | ReceiptStatusKind::Failed(_)
                | ReceiptStatusKind::StaleRevision { .. }
        )
    }
}

/// Actions and messages processed by the FrankenTUI Model.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "ShellMessage is a short-lived enum moved by value through the FrankenTUI update               queue; clippy measures it at >=400 bytes, where the largest variant is a screen-data               payload SetExperimentsData(ScreenDataState<ExperimentsViewData>) (>=400 bytes) and               the second-largest is CommandReceipt(CommandReceiptEntry) (>=152 bytes). The               Set*Data(ScreenDataState<_>) screen-data variants are the common update path, so               boxing them would route that hot path through a heap allocation on every screen               refresh and ripple Box/deref across 100+ construct and match sites for no measurable               gain -- the value is stack-moved briefly and never held in bulk, so the transient               size is acceptable"
)]
pub enum ShellMessage {
    /// Raw terminal input event.
    Event(Event),
    /// Navigate to a different shell route.
    Navigate(ShellRoute),
    /// Toggle help overlay.
    ToggleHelp,
    /// Open or hide the optional, receipt-driven first-run guide.
    ToggleLabGuide,
    /// Mutating command intent submitted for host transmission.
    SubmitCommand(ControlCommand),
    /// Command receipt update from HostClient.
    CommandReceipt(CommandReceiptEntry),
    /// Reconcile stale revision conflict.
    RecoverStaleRevision {
        command_id: String,
        observed: u64,
        expected: u64,
    },
    /// Ingest fresh immutable snapshot telemetry from HostClient.
    UpdateSnapshot {
        tick: u64,
        epoch: u64,
        agent_count: usize,
        food_energy: f32,
        control_revision: u64,
        scientific_revision: u64,
    },
    /// Terminal display capability change (e.g. reduced-color fallback).
    CapabilityChanged {
        reduced_color: bool,
        reduced_motion: bool,
    },
    /// Set transient status banner text.
    SetStatus(String),
    /// Periodic tick from runtime subscription.
    Tick,
    /// Request clean application shutdown.
    Quit,
    /// Error notification from runtime or subscription.
    Error(String),
    /// Begin an asynchronous cancellable query for a science screen.
    StartQuery {
        route: ShellRoute,
        operation: String,
    },
    /// Cancel an active query by ID.
    CancelQuery(u64),
    /// Cancel any active query on the current screen.
    CancelActiveQuery,
    /// Set Lineages screen state.
    SetLineagesData(ScreenDataState<LineagesViewData>),
    /// Set Brain Arena screen state.
    SetBrainArenaData(ScreenDataState<BrainArenaViewData>),
    /// Set Experiments screen state.
    SetExperimentsData(ScreenDataState<ExperimentsViewData>),
    /// Set Replay screen state.
    SetReplayData(ScreenDataState<ReplayViewData>),
    /// Set Environment screen state.
    SetEnvironmentData(ScreenDataState<EnvironmentViewData>),
    /// Set Diagnostics screen state.
    SetDiagnosticsData(ScreenDataState<DiagnosticsViewData>),
    /// Trigger simulation checkpoint creation workflow.
    CreateCheckpoint,
    /// Inspect the selected saved cut without changing the live owner.
    ReviewSelectedCheckpoint,
    /// Replay an out-of-cache narrative event from a source-bound checkpoint.
    ReviewNarrativeEvent(scriptbots_core::narrative::EventRecord),
    /// Configure an independent future from the selected saved checkpoint.
    ConfigureCheckpointBranch,
    /// Observed saved archive page from the bounded application worker.
    CheckpointArchive {
        request: u64,
        result: Result<LabCheckpointArchive, String>,
    },
    /// Run an independent scientific future, preserving the live owner.
    BranchCheckpoint {
        checkpoint_id: String,
        branch_name: String,
        ticks: u64,
        intervention: Option<crate::branch_study::StudyIntervention>,
        intervention_delay_ticks: u64,
        archive: Option<(LabCheckpoint, LabArchiveSelection)>,
    },
    /// Run statistical comparison between two experiment arms.
    CompareExperiments {
        baseline: String,
        challenger: String,
    },
    /// Pin the selected variant as the baseline for the next comparison.
    PinComparisonBaseline,
    /// Resolve distinct baseline/challenger variants from the experiment selection.
    CompareSelectedExperiments,
    /// Choose the previous or next final-state endpoint without running a comparison.
    CycleComparisonMetric {
        forward: bool,
    },
    /// Export screen or replay artifact.
    ExportScreenData {
        format: String,
    },
    /// Move selection cursor in active screen table.
    SelectNextItem,
    SelectPreviousItem,
    /// Cycle chart rolling window.
    CycleChartWindow,
    /// Cycle event feed filter kind.
    CycleEventFilter,
    /// Focus agent or location for selected event.
    FocusSelectedEvent,
    /// Ingest a typed event record.
    IngestTypedEvent(TypedEventRecord),
    /// Ingest a time-series chart sample.
    IngestChartSample(ChartSample),
    /// Ingest deep brain activation grid telemetry.
    SetBrainGridData(BrainActivationGridData),
    /// Ingest persistence watermark status.
    UpdateWatermarkStatus(WatermarkStatusData),
}

impl From<Event> for ShellMessage {
    fn from(ev: Event) -> Self {
        ShellMessage::Event(ev)
    }
}

/// State transitions and Model state for the FrankenTUI Evolution Lab shell.
#[derive(Debug, Clone)]
pub struct FrankenTuiModel {
    pub route: ShellRoute,
    pub previous_route: Option<ShellRoute>,
    pub help_visible: bool,
    pub(super) guide: LabGuide,
    pub(super) guide_growth_draft: Option<String>,
    pub(super) guide_notice: Option<String>,
    pub(super) guide_selected_uid: Option<u64>,
    guide_scroll: std::cell::Cell<usize>,
    guide_layout: std::cell::Cell<(usize, usize)>,
    guide_view_identity: std::cell::Cell<Option<(HostSessionId, u64, LabGuideStep)>>,
    pub paused: bool,
    pub speed_multiplier: f32,
    pub tick: u64,
    pub epoch: u64,
    pub agent_count: usize,
    pub food_energy: f32,
    pub control_revision: u64,
    pub scientific_revision: u64,
    pub receipts: VecDeque<CommandReceiptEntry>,
    /// A live request keeps its receipt until the exact final cells are presented.
    pub(super) presentation_receipt: Option<String>,
    pub status_message: Option<String>,
    pub reduced_color: bool,
    pub reduced_motion: bool,
    pub errors: Vec<String>,
    pub shutdown_called: bool,
    pub command_counter: u64,
    effects: VecDeque<ShellEffect>,
    pub science: ScienceScreensState,
    pub chart_data: ScienceChartData,
    pub event_feed: TypedEventFeedData,
    pub brain_grid: BrainActivationGridData,
    pub watermark_status: WatermarkStatusData,
    pub(super) branch_draft: Option<CheckpointBranchDraft>,
    archive_query_counter: u64,
    pub(super) branch_request_pending: bool,
    pub(super) checkpoint_branch: Option<crate::control::CheckpointBranchStatusDto>,
}

/// Explicit bounded inputs shown before a branch study is requested.
#[derive(Debug, Clone)]
pub(super) struct CheckpointBranchDraft {
    pub checkpoint_id: String,
    pub source_tick: u64,
    pub branch_name: String,
    pub ticks: u64,
    pub intervention_delay_ticks: u64,
    treatment: BranchTreatment,
    saved_source: Option<LabCheckpoint>,
    archive: Option<LabCheckpointArchive>,
    archive_request: Option<(u64, usize)>,
    archive_visible: bool,
    archive_selected_index: usize,
    archive_scroll: std::cell::Cell<usize>,
    archive_seed_text: Option<String>,
}

impl CheckpointBranchDraft {
    fn timing_error(&self) -> Option<&'static str> {
        if self.intervention_delay_ticks >= self.ticks {
            Some("Treatment delay must be shorter than the study horizon.")
        } else if self.intervention_delay_ticks != 0 && self.treatment == BranchTreatment::Unchanged
        {
            Some("Choose a treatment or reset the delay to zero for an unchanged future.")
        } else if matches!(self.treatment, BranchTreatment::ArchiveElite(_))
            && self.intervention_delay_ticks != 0
        {
            Some("An inspected archived brain must be injected immediately; reset the delay to zero.")
        } else if matches!(self.treatment, BranchTreatment::ArchiveElite(_))
            && self.archive_admission().is_none()
        {
            Some("Inspect the saved archive and select its current displayed elite before admission.")
        } else if self.source_tick.checked_add(self.ticks).is_none() {
            Some("Saved tick plus study horizon exceeds the tick counter.")
        } else {
            None
        }
    }

    fn archive_admission(&self) -> Option<(LabCheckpoint, LabArchiveSelection)> {
        let BranchTreatment::ArchiveElite(selection) = self.treatment else {
            return None;
        };
        let source = self.saved_source.as_ref()?;
        let page = self.archive.as_ref()?;
        (self.archive_request.is_none()
            && page.checkpoint == *source
            && page.select(selection.cell_id, selection.placement_seed) == Some(selection))
        .then(|| (source.clone(), selection))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchTreatment {
    Unchanged,
    Drought,
    FoodBloom,
    ClosedWorld,
    TemperatureStress,
    Cooperation,
    ArchiveElite(LabArchiveSelection),
}

impl BranchTreatment {
    fn cycle(self, forward: bool) -> Self {
        match (self, forward) {
            (Self::Unchanged, true) | (Self::FoodBloom, false) => Self::Drought,
            (Self::Drought, true) | (Self::ClosedWorld, false) => Self::FoodBloom,
            (Self::FoodBloom, true) | (Self::TemperatureStress, false) => Self::ClosedWorld,
            (Self::ClosedWorld, true) | (Self::Cooperation, false) => Self::TemperatureStress,
            (Self::TemperatureStress, true) | (Self::Unchanged, false) => Self::Cooperation,
            (Self::Cooperation, true) | (Self::Drought, false) => Self::Unchanged,
            (Self::ArchiveElite(_), true) => Self::Unchanged,
            (Self::ArchiveElite(_), false) => Self::Cooperation,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Unchanged => "Unchanged future (one control branch)",
            Self::Drought => "Drought (halt growth from treatment through finish) + control",
            Self::FoodBloom => "Food bloom (+0.5 per cell) + control",
            Self::ClosedWorld => "Close world (disable restocking) + control",
            Self::TemperatureStress => "Temperature discomfort + control",
            Self::Cooperation => "Cooperation (sharing limits) + control",
            Self::ArchiveElite(_) => "One inspected archived brain + control",
        }
    }

    fn details(self) -> &'static [&'static str] {
        match self {
            Self::TemperatureStress => &[
                "Sets health/energy discomfort multiplier 0.01 and comfort band 0.1.",
                "Saved temperature field, gradient and exponent stay in use.",
            ],
            Self::Cooperation => &[
                "Sets max transfer 0.5 energy and donor fraction 0.9 per recipient.",
                "Uses current donor energy, recipient capacity and giving intent >0.5.",
                "Sets distance 40 world units, capped by saved sharing radius.",
                "Keeps the saved crossover partner chance.",
            ],
            Self::ArchiveElite(_) => &[
                "Immediately inject one brain genome with fresh evaluator state and a new body.",
                "Seeded whole-world placement; diet tendency 0.5.",
                "Historical body, age, energy and evaluator state are not restored.",
            ],
            Self::Unchanged | Self::Drought | Self::FoodBloom | Self::ClosedWorld => &[],
        }
    }

    fn intervention(self, ticks: u64) -> Option<crate::branch_study::StudyIntervention> {
        use crate::branch_study::{CooperationParams, StudyIntervention};
        match self {
            Self::Unchanged => None,
            Self::Drought => Some(StudyIntervention::Drought {
                region: None,
                duration_ticks: u32::try_from(ticks).unwrap_or(u32::MAX),
                growth_scale: 0.0,
            }),
            Self::FoodBloom => Some(StudyIntervention::ResourceShock {
                region: None,
                bloom_amount: 0.5,
                scorch: 0.0,
            }),
            Self::ClosedWorld => Some(StudyIntervention::ClosedWorld { closed: true }),
            Self::TemperatureStress => Some(StudyIntervention::TemperatureShift {
                discomfort_rate: 0.01,
                comfort_band: 0.1,
            }),
            Self::Cooperation => Some(StudyIntervention::Cooperation(CooperationParams {
                food_sharing_rate: 0.9,
                food_transfer_rate: 0.5,
                food_sharing_distance: 40.0,
                reproduction_partner_chance: None,
            })),
            Self::ArchiveElite(selection) => {
                Some(crate::control::native_archive_intervention(selection))
            }
        }
    }
}

impl Default for FrankenTuiModel {
    fn default() -> Self {
        Self {
            route: ShellRoute::Dashboard,
            previous_route: None,
            help_visible: false,
            guide: LabGuide::default(),
            guide_growth_draft: None,
            guide_notice: None,
            guide_selected_uid: None,
            guide_scroll: std::cell::Cell::new(0),
            guide_layout: std::cell::Cell::new((0, 1)),
            guide_view_identity: std::cell::Cell::new(None),
            paused: true,
            speed_multiplier: 1.0,
            tick: 0,
            epoch: 0,
            agent_count: 0,
            food_energy: 0.0,
            control_revision: 0,
            scientific_revision: 0,
            receipts: VecDeque::with_capacity(MAX_RECEIPTS),
            presentation_receipt: None,
            status_message: None,
            reduced_color: false,
            reduced_motion: false,
            errors: Vec::new(),
            shutdown_called: false,
            command_counter: 0,
            effects: VecDeque::with_capacity(MAX_PENDING_EFFECTS),
            science: ScienceScreensState::default(),
            chart_data: ScienceChartData::default(),
            event_feed: TypedEventFeedData::default(),
            brain_grid: BrainActivationGridData::default(),
            watermark_status: WatermarkStatusData::default(),
            branch_draft: None,
            archive_query_counter: 0,
            branch_request_pending: false,
            checkpoint_branch: None,
        }
    }
}

impl FrankenTuiModel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_route(route: ShellRoute) -> Self {
        Self {
            route,
            ..Self::default()
        }
    }

    pub(super) fn archive_request_is_current(
        &self,
        request: u64,
        checkpoint: &LabCheckpoint,
    ) -> bool {
        self.route == ShellRoute::Replay
            && self.branch_draft.as_ref().is_some_and(|draft| {
                draft.archive_visible
                    && draft.saved_source.as_ref() == Some(checkpoint)
                    && draft.archive_request.is_some_and(|(pending, _)| pending == request)
            })
    }

    fn inspect_branch_archive(&mut self, cursor: Option<String>) {
        let Some(draft) = &mut self.branch_draft else {
            return;
        };
        draft.archive_visible = true;
        if draft.archive_request.is_some() {
            self.status_message = Some("Saved archive inspection is still running.".into());
            return;
        }
        let Some(checkpoint) = draft.saved_source.clone() else {
            self.status_message = Some(
                "Archive unavailable: select a saved checkpoint with population and scientific digest metadata."
                    .into(),
            );
            return;
        };
        let offset = match cursor.as_deref() {
            None => 0,
            Some(value) => {
                let Ok(offset) = value.parse::<usize>() else {
                    self.status_message = Some("Invalid saved archive page cursor.".into());
                    return;
                };
                if offset == 0
                    || !offset.is_multiple_of(
                        scriptbots_runtime::lab_workflows::LAB_ARCHIVE_PAGE_SIZE,
                    )
                    || offset.to_string() != value
                {
                    self.status_message = Some("Invalid saved archive page cursor.".into());
                    return;
                }
                offset
            }
        };
        let Some(request) = self.archive_query_counter.checked_add(1) else {
            self.status_message = Some("Saved archive request identities exhausted.".into());
            return;
        };
        if !self.enqueue_effect(ShellEffect::InspectCheckpointArchive {
            request,
            checkpoint,
            cursor,
        }) {
            return;
        }
        self.archive_query_counter = request;
        if let Some(draft) = &mut self.branch_draft {
            draft.archive_request = Some((request, offset));
            draft.archive = None;
            draft.archive_selected_index = 0;
            draft.archive_scroll.set(0);
        }
        self.status_message = Some("Inspecting the selected saved archive; live owner unchanged.".into());
    }

    fn handle_archive_key(&mut self, key: KeyCode) -> bool {
        if !self
            .branch_draft
            .as_ref()
            .is_some_and(|draft| draft.archive_visible)
        {
            return false;
        }
        match key {
            KeyCode::Escape | KeyCode::Left => {
                if let Some(draft) = &mut self.branch_draft {
                    draft.archive_visible = false;
                    draft.archive_scroll.set(0);
                    // Closing a pending view invalidates its result without
                    // releasing the adapter's still-occupied worker slot.
                    draft.archive_request = None;
                }
                self.status_message = Some("Returned to the study choices; no work submitted.".into());
            }
            KeyCode::Char('x' | 'X' | 'q' | 'Q') => {
                self.branch_draft = None;
                self.status_message = Some("Branch draft cancelled; no work submitted".into());
            }
            KeyCode::Char('[') => self.inspect_branch_archive(None),
            KeyCode::Char(']') => {
                let cursor = self
                    .branch_draft
                    .as_ref()
                    .and_then(|draft| draft.archive.as_ref())
                    .and_then(|page| page.next_cursor.clone());
                if let Some(cursor) = cursor {
                    self.inspect_branch_archive(Some(cursor));
                } else {
                    self.status_message = Some("No next occupied archive page is available.".into());
                }
            }
            KeyCode::Char('r' | 'R') => {
                let cursor = self
                    .branch_draft
                    .as_ref()
                    .and_then(|draft| draft.archive.as_ref())
                    .filter(|page| page.offset != 0)
                    .map(|page| page.offset.to_string());
                self.inspect_branch_archive(cursor);
            }
            KeyCode::Up | KeyCode::Down => {
                if let Some(draft) = &mut self.branch_draft {
                    let count = draft.archive.as_ref().map_or(0, |page| page.items.len());
                    draft.archive_selected_index = if key == KeyCode::Down {
                        draft
                            .archive_selected_index
                            .saturating_add(1)
                            .min(count.saturating_sub(1))
                    } else {
                        draft.archive_selected_index.saturating_sub(1)
                    };
                }
            }
            KeyCode::PageUp | KeyCode::PageDown => {
                if let Some(draft) = &self.branch_draft {
                    let scroll = draft.archive_scroll.get();
                    draft.archive_scroll.set(if key == KeyCode::PageDown {
                        scroll.saturating_add(6)
                    } else {
                        scroll.saturating_sub(6)
                    });
                }
            }
            KeyCode::Enter => {
                let Some(draft) = &mut self.branch_draft else {
                    return true;
                };
                let selection = draft.archive.as_ref().and_then(|page| {
                    if draft.archive_request.is_some()
                        || draft.saved_source.as_ref() != Some(&page.checkpoint)
                    {
                        return None;
                    }
                    let elite = page.items.get(draft.archive_selected_index)?;
                    let seed = match draft.treatment {
                        BranchTreatment::ArchiveElite(selected) => selected.placement_seed,
                        _ => 0,
                    };
                    page.select(elite.cell_id, seed)
                });
                if let Some(selection) = selection {
                    draft.treatment = BranchTreatment::ArchiveElite(selection);
                    draft.intervention_delay_ticks = 0;
                    draft.archive_visible = false;
                    draft.archive_scroll.set(0);
                    draft.archive_seed_text = None;
                    self.status_message = Some(
                        "Selected the inspected brain. S edits placement seed; Enter admits the immediate study."
                            .into(),
                    );
                } else {
                    self.status_message = Some(
                        draft.archive.as_ref().map_or(
                            "Wait for a verified saved archive page before choosing an elite.",
                            |page| page.availability.description(),
                        ).into(),
                    );
                }
            }
            _ => {}
        }
        true
    }

    fn handle_archive_seed_key(&mut self, key: KeyCode) -> bool {
        let Some(draft) = &mut self.branch_draft else {
            return false;
        };
        let Some(text) = &mut draft.archive_seed_text else {
            return false;
        };
        match key {
            KeyCode::Escape => {
                draft.archive_seed_text = None;
                self.status_message = Some("Placement seed edit cancelled.".into());
            }
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Home => text.clear(),
            KeyCode::Char(digit @ '0'..='9') => {
                // Retain one excess digit so overlong input is visibly invalid,
                // rather than silently accepting its truncated prefix.
                if text.len() < 21 {
                    text.push(digit);
                }
            }
            KeyCode::Enter => {
                let seed = text.parse::<u64>().ok().filter(|seed| seed.to_string() == *text);
                if let Some(seed) = seed
                    && let BranchTreatment::ArchiveElite(selection) = &mut draft.treatment
                {
                    selection.placement_seed = seed;
                    draft.archive_seed_text = None;
                    self.status_message = Some("Placement seed updated; no study submitted.".into());
                } else {
                    self.status_message = Some(
                        "Enter a whole placement seed from 0 through 18446744073709551615, without leading zeroes."
                            .into(),
                    );
                }
            }
            _ => {}
        }
        true
    }

    /// Guide navigation is presentation-only. Actions are performed with the
    /// existing controls after hiding this view; the guide keeps observing them.
    pub(super) fn handle_guide_key(&mut self, key: KeyCode) -> bool {
        if key == KeyCode::F(1) {
            self.update(ShellMessage::ToggleLabGuide);
            return true;
        }
        if !self.guide.visible {
            return false;
        }
        let (maximum, page) = self.guide_layout.get();
        let current = self.guide_scroll.get().min(maximum);
        match key {
            KeyCode::Escape => self.guide.visible = false,
            KeyCode::Enter => {
                if !self.guide_view_is_current() {
                    self.guide_notice = Some(
                        "The live owner or guide step changed; review the refreshed guide first."
                            .into(),
                    );
                    return true;
                }
                if self.guide.advance() {
                    self.guide_scroll.set(0);
                    self.guide_notice = None;
                }
            }
            KeyCode::Char('r' | 'R') => {
                self.guide.restart();
                self.guide_scroll.set(0);
                self.guide_growth_draft = None;
                self.guide_notice = None;
            }
            KeyCode::Up => self.guide_scroll.set(current.saturating_sub(1)),
            KeyCode::Down => self
                .guide_scroll
                .set(current.saturating_add(1).min(maximum)),
            KeyCode::PageUp => self.guide_scroll.set(current.saturating_sub(page)),
            KeyCode::PageDown => self
                .guide_scroll
                .set(current.saturating_add(page).min(maximum)),
            KeyCode::Home => self.guide_scroll.set(0),
            KeyCode::End => self.guide_scroll.set(maximum),
            _ => {}
        }
        true
    }

    pub(super) fn guide_view_is_current(&self) -> bool {
        self.guide_view_identity.get()
            == self.guide.source().map(|source| {
                (
                    source.session_id,
                    self.guide.generation(),
                    self.guide.step(),
                )
            })
    }

    fn guide_lines(&self) -> Vec<String> {
        let mut lines = vec![
            self.guide.step().title().to_owned(),
            self.guide.step().instruction().to_owned(),
            String::new(),
            format!("Observed: {}", self.guide.status()),
            if self.guide.finished() {
                "Guide complete. R starts a new walkthrough; Esc returns to your work.".into()
            } else if self.guide.ready() {
                "READY: Enter advances the guide without changing the simulation.".into()
            } else {
                "WAITING: Next is locked until this step's evidence is observed.".into()
            },
            String::new(),
        ];
        if !self.guide.evidence().is_empty() {
            lines.push(format!("Evidence: {}", self.guide.evidence()));
            lines.push(String::new());
        }
        let controls = match self.guide.step() {
            LabGuideStep::Identify => {
                "Confirm the live owner, seed and scientific tick below. Enter continues."
            }
            LabGuideStep::Inspect => {
                "Esc hides this guide. Press 3 for the Inspector; Left/Right selects an agent when the timeline rail is hidden (r toggles the rail). F1 reopens the guide."
            }
            LabGuideStep::Pause => {
                "Esc hides this guide. Open : or Ctrl+P, search Pause and choose Pause. The guide waits for that command's application and journal receipt."
            }
            LabGuideStep::Step => {
                "Esc hides this guide. Press s to request one scientific tick while paused. F1 reopens after the owner publishes the result."
            }
            LabGuideStep::Configure => {
                "E edits only the food growth rate. Type a finite nonnegative value different from the displayed value; Enter submits the explicit proposal through the normal guarded command receipt."
            }
            LabGuideStep::Checkpoint => {
                "Esc hides this guide. Press 7 for Replay, then k to save the current cut. The guide requires a fresh completed save from this owner, not a catalog row."
            }
            LabGuideStep::Branch => {
                "Esc hides this guide. In Replay, select the saved cut below and press N. Choose a treatment with Right and a horizon with Up/Down; Enter starts the study. After completion, B opens Studies; select its row and press Enter, then Enter again to verify its report."
            }
            LabGuideStep::Outcome => {
                "Esc returns to Replay's study detail. Inspect the control and treatment metrics, source and final digests, and first divergence. One saved seed is descriptive evidence, not independent replication or statistical significance."
            }
        };
        lines.push(controls.into());
        if let Some(draft) = &self.guide_growth_draft {
            lines.push(String::new());
            lines.push(format!("Food growth proposal: {draft}_"));
            lines.push(
                "Enter submits this value; Esc cancels editing; Backspace removes a character."
                    .into(),
            );
        }
        if let Some(notice) = &self.guide_notice {
            lines.push(notice.chars().take(1024).collect());
        }
        lines.push(String::new());
        if let Some(source) = self.guide.source() {
            lines.push(format!("Live owner session: {}", source.session_id.get()));
            lines.push(format!("Observed publication: {}", source.revision.get()));
            lines.push(format!("Scientific tick: {}", source.tick));
            lines.push(format!("Population: {} living agents", source.population));
            lines.push(format!(
                "Seed: {}",
                source
                    .seed
                    .map_or_else(|| "unavailable".into(), |seed| seed.to_string())
            ));
            lines.push(format!("Paused: {}", source.paused));
            lines.push(format!("Food growth rate: {}", source.food_growth_rate));
            lines.push(format!(
                "Control revision: {}",
                source.revisions.control.get()
            ));
            lines.push(format!(
                "Scientific revision: {}",
                source.revisions.scientific.get()
            ));
        } else {
            lines.push("Live source unavailable; waiting for an owner publication.".into());
        }
        if let Some(uid) = self.guide_selected_uid {
            lines.push(format!("Agent shown in Inspector: {uid}"));
        }
        if let Some(checkpoint) = self.guide.saved_checkpoint() {
            lines.push(String::new());
            lines.push(format!("Guide checkpoint: {}", checkpoint.checkpoint_id));
            lines.push(format!("Saved tick: {}", checkpoint.tick));
            lines.push(format!(
                "Saved scientific digest: {}",
                checkpoint.world_digest
            ));
            lines.push(format!("Artifact size: {} bytes", checkpoint.byte_size));
        }
        lines.push(String::new());
        lines.push("Enter: next when ready | Esc: hide | F1: reopen | R: restart".into());
        lines.push(
            "Up/Down, PageUp/PageDown, Home/End scroll all evidence on small screens.".into(),
        );
        lines
    }

    fn render_guide(&self, frame: &mut Frame) {
        self.guide_view_identity
            .set(self.guide.source().map(|source| {
                (
                    source.session_id,
                    self.guide.generation(),
                    self.guide.step(),
                )
            }));
        let width = usize::from(frame.width().saturating_sub(2).max(1));
        let mut lines = Vec::new();
        for line in self.guide_lines() {
            let mut row = String::new();
            let mut columns = 0;
            for mut ch in line.chars() {
                if ch.is_control() {
                    ch = ' ';
                }
                let mut bytes = [0_u8; 4];
                let text: &str = ch.encode_utf8(&mut bytes);
                let char_width = ftui::core::text_width::display_width(text);
                if columns + char_width > width && !row.is_empty() {
                    lines.push(std::mem::take(&mut row));
                    columns = 0;
                }
                row.push(ch);
                columns += char_width;
            }
            lines.push(row);
        }
        let end = frame.height().saturating_sub(SHELL_FOOTER_ROWS);
        let page = usize::from(end.saturating_sub(5)).max(1);
        let maximum = lines.len().saturating_sub(page);
        let offset = self.guide_scroll.get().min(maximum);
        self.guide_scroll.set(offset);
        self.guide_layout.set((maximum, page));
        print_to_frame(
            frame,
            1,
            3,
            &format!(
                "FIRST-RUN LAB GUIDE {}/{}",
                self.guide.step().index() + 1,
                LabGuideStep::ALL.len(),
            ),
        );
        print_to_frame(frame, 1, 4, "Enter: next | Esc: hide | F1: guide");
        for (row, line) in (5..end).zip(lines.iter().skip(offset)) {
            print_to_frame(frame, 1, row, line);
        }
    }

    /// Drain pending work once, in input order. The adapter owns execution and
    /// sends observed results back through the model's receipt/data messages.
    pub fn drain_effects(&mut self) -> impl Iterator<Item = ShellEffect> + '_ {
        self.effects.drain(..)
    }

    fn enqueue_effect(&mut self, effect: ShellEffect) -> bool {
        if self.effects.len() >= MAX_PENDING_EFFECTS {
            self.status_message = Some("Action unavailable: pending effect queue is full".into());
            return false;
        }
        self.effects.push_back(effect);
        true
    }

    /// Whether a new command can retain its receipt without losing unfinished work.
    pub fn has_receipt_capacity(&self) -> bool {
        self.receipts.len() < MAX_RECEIPTS
            || self
                .receipts
                .iter()
                .any(|receipt| self.receipt_can_be_evicted(receipt))
    }

    fn receipt_can_be_evicted(&self, receipt: &CommandReceiptEntry) -> bool {
        !receipt.awaits_observation()
            && self.presentation_receipt.as_deref() != Some(receipt.command_id.as_str())
    }

    /// Existing identities can advance even while every receipt slot is unfinished.
    pub fn can_record_receipt(&self, command_id: &str) -> bool {
        self.receipts
            .iter()
            .any(|receipt| receipt.command_id == command_id)
            || self.has_receipt_capacity()
    }

    /// Record observed status in bounded history, evicting only finished entries.
    pub fn record_receipt(&mut self, receipt: CommandReceiptEntry) -> bool {
        if let Some(existing) = self
            .receipts
            .iter_mut()
            .find(|r| r.command_id == receipt.command_id)
        {
            *existing = receipt;
            return true;
        }
        if self.receipts.len() >= MAX_RECEIPTS {
            let Some(finished) = self
                .receipts
                .iter()
                .position(|entry| self.receipt_can_be_evicted(entry))
            else {
                self.status_message = Some(
                    "Receipt unavailable: unfinished or unpresented receipt history is full".into(),
                );
                return false;
            };
            self.receipts.remove(finished);
        }
        self.receipts.push_back(receipt);
        true
    }

    /// Ingest updated snapshot telemetry from HostClient.
    pub fn update_from_snapshot(
        &mut self,
        tick: u64,
        epoch: u64,
        agent_count: usize,
        food_energy: f32,
        control_revision: u64,
        scientific_revision: u64,
    ) {
        self.tick = tick;
        self.epoch = epoch;
        self.agent_count = agent_count;
        self.food_energy = food_energy;
        self.control_revision = control_revision;
        self.scientific_revision = scientific_revision;
    }

    /// Ingest a science chart sample into the rolling window.
    pub fn ingest_chart_sample(&mut self, sample: ChartSample, current_tick: u64) {
        self.chart_data.push_sample(sample, current_tick);
    }

    /// Ingest a typed event into the event feed.
    pub fn ingest_event(&mut self, record: TypedEventRecord) {
        self.event_feed.push_event(record);
    }

    /// Update 2D brain activation grid inspection data.
    pub fn set_brain_grid(&mut self, data: BrainActivationGridData) {
        self.brain_grid = data;
    }

    /// Update storage persistence watermarks.
    pub fn update_watermarks(&mut self, snapshot: &scriptbots_storage::AnalyticsSnapshot) {
        self.watermark_status.update(snapshot);
    }

    pub fn latest_receipt(&self) -> Option<&CommandReceiptEntry> {
        self.receipts.back()
    }

    /// Latest observed receipt, including application and journal diagnostic detail.
    pub fn latest_receipt_summary(&self) -> Option<String> {
        self.latest_receipt().map(CommandReceiptEntry::summary)
    }

    pub fn receipt_for(&self, command_id: &str) -> Option<&CommandReceiptEntry> {
        self.receipts.iter().find(|r| r.command_id == command_id)
    }

    pub fn has_pending_receipts(&self) -> bool {
        self.receipts.iter().any(|r| {
            matches!(
                r.status,
                ReceiptStatusKind::Pending | ReceiptStatusKind::Admitted
            )
        })
    }

    pub fn has_rejected_receipt(&self) -> bool {
        self.receipts
            .iter()
            .any(|r| matches!(r.status, ReceiptStatusKind::Rejected(_)))
    }

    pub fn has_failed_receipt(&self) -> bool {
        self.receipts
            .iter()
            .any(|r| matches!(r.status, ReceiptStatusKind::Failed(_)))
    }

    pub fn has_stale_receipt(&self) -> bool {
        self.receipts
            .iter()
            .any(|r| matches!(r.status, ReceiptStatusKind::StaleRevision { .. }))
    }
}

/// Periodic tick subscription for the running simulation.
struct SimulationTickSubscription {
    id: SubId,
    interval: Duration,
}

impl Subscription<ShellMessage> for SimulationTickSubscription {
    fn id(&self) -> SubId {
        self.id
    }

    fn run(&self, sender: Sender<ShellMessage>, stop: StopSignal) {
        while !stop.wait_timeout(self.interval) {
            if sender.send(ShellMessage::Tick).is_err() {
                break;
            }
        }
    }
}

impl Model for FrankenTuiModel {
    type Message = ShellMessage;

    fn init(&mut self) -> Cmd<Self::Message> {
        Cmd::none()
    }

    fn update(&mut self, msg: Self::Message) -> Cmd<Self::Message> {
        match msg {
            ShellMessage::Event(Event::Key(key)) if self.handle_guide_key(key.code) => Cmd::none(),
            ShellMessage::Event(Event::Key(key)) if self.handle_archive_seed_key(key.code) => Cmd::none(),
            ShellMessage::Event(Event::Key(key)) if self.handle_archive_key(key.code) => Cmd::none(),
            ShellMessage::Event(Event::Key(key)) if self.branch_draft.is_some() => {
                match key.code {
                    KeyCode::Escape | KeyCode::Char('x' | 'X' | 'q' | 'Q') => {
                        self.branch_draft = None;
                        self.status_message =
                            Some("Branch draft cancelled; no work submitted".into());
                    }
                    KeyCode::Enter => {
                        if let Some(reason) = self
                            .branch_draft
                            .as_ref()
                            .and_then(CheckpointBranchDraft::timing_error)
                        {
                            self.status_message = Some(reason.into());
                            return Cmd::none();
                        }
                        let draft = self.branch_draft.take().expect("guarded branch draft");
                        let archive = draft.archive_admission();
                        return self.update(ShellMessage::BranchCheckpoint {
                            checkpoint_id: draft.checkpoint_id,
                            branch_name: draft.branch_name,
                            ticks: draft.ticks,
                            intervention: draft
                                .treatment
                                .intervention(draft.ticks - draft.intervention_delay_ticks),
                            intervention_delay_ticks: draft.intervention_delay_ticks,
                            archive,
                        });
                    }
                    KeyCode::Char('a' | 'A') => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        if draft.archive.is_some() {
                            draft.archive_visible = true;
                            draft.archive_scroll.set(0);
                        } else {
                            self.inspect_branch_archive(None);
                        }
                    }
                    KeyCode::Char('s' | 'S') => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        if let BranchTreatment::ArchiveElite(selection) = draft.treatment {
                            draft.archive_seed_text = Some(selection.placement_seed.to_string());
                            draft.archive_scroll.set(0);
                            self.status_message = Some(
                                "Placement seed: Home clears, digits edit, Enter accepts, Esc cancels."
                                    .into(),
                            );
                        }
                    }
                    KeyCode::Left | KeyCode::Right => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        draft.treatment = draft.treatment.cycle(key.code == KeyCode::Right);
                    }
                    KeyCode::Char('+' | '=') | KeyCode::Up => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        draft.ticks = draft
                            .ticks
                            .saturating_add(120)
                            .min(crate::control::MAX_CHECKPOINT_BRANCH_TICKS);
                    }
                    KeyCode::Char('-') | KeyCode::Down => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        draft.ticks = draft.ticks.saturating_sub(120).max(1);
                    }
                    KeyCode::PageUp | KeyCode::PageDown => {
                        let draft = self.branch_draft.as_ref().expect("guarded branch draft");
                        let scroll = draft.archive_scroll.get();
                        draft.archive_scroll.set(if key.code == KeyCode::PageDown {
                            scroll.saturating_add(6)
                        } else {
                            scroll.saturating_sub(6)
                        });
                    }
                    KeyCode::Char('[' | '{') => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        let step = if key.code == KeyCode::Char('{') {
                            120
                        } else {
                            1
                        };
                        draft.intervention_delay_ticks =
                            draft.intervention_delay_ticks.saturating_sub(step);
                    }
                    KeyCode::Char(']' | '}') => {
                        let draft = self.branch_draft.as_mut().expect("guarded branch draft");
                        let step = if key.code == KeyCode::Char('}') {
                            120
                        } else {
                            1
                        };
                        draft.intervention_delay_ticks = draft
                            .intervention_delay_ticks
                            .saturating_add(step)
                            .min(crate::control::MAX_CHECKPOINT_BRANCH_TICKS - 1);
                    }
                    _ => {}
                }
                Cmd::none()
            }
            ShellMessage::Event(Event::Key(key)) => match key.code {
                KeyCode::Char('q') | KeyCode::Char('Q') => Cmd::quit(),
                KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Char('1') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Dashboard))
                }
                KeyCode::Char('w') | KeyCode::Char('W') | KeyCode::Char('2') => {
                    self.update(ShellMessage::Navigate(ShellRoute::WorldCanvas))
                }
                KeyCode::Tab => self.update(ShellMessage::CycleChartWindow),
                KeyCode::Char('i') | KeyCode::Char('I') | KeyCode::Char('3') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Inspector))
                }
                KeyCode::Char('l') | KeyCode::Char('L') | KeyCode::Char('4') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Lineages))
                }
                KeyCode::Char('b') | KeyCode::Char('B') | KeyCode::Char('5') => {
                    self.update(ShellMessage::Navigate(ShellRoute::BrainArena))
                }
                KeyCode::Char('e') | KeyCode::Char('E') | KeyCode::Char('6') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Experiments))
                }
                KeyCode::Char('r') | KeyCode::Char('R') | KeyCode::Char('7') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Replay))
                }
                KeyCode::Char('v') | KeyCode::Char('V') | KeyCode::Char('8') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Environment))
                }
                KeyCode::Char('x') | KeyCode::Char('X') | KeyCode::Char('9') => {
                    self.update(ShellMessage::Navigate(ShellRoute::Diagnostics))
                }
                KeyCode::Escape => self.update(ShellMessage::CancelActiveQuery),
                KeyCode::Char('k') | KeyCode::Char('K') => {
                    self.update(ShellMessage::CreateCheckpoint)
                }
                KeyCode::Char('n') | KeyCode::Char('N') => {
                    self.update(ShellMessage::ConfigureCheckpointBranch)
                }
                KeyCode::Char('c') | KeyCode::Char('C') => {
                    self.update(ShellMessage::CompareSelectedExperiments)
                }
                KeyCode::Char('[' | ']') if self.route == ShellRoute::Experiments => {
                    self.update(ShellMessage::CycleComparisonMetric {
                        forward: key.code == KeyCode::Char(']'),
                    })
                }
                KeyCode::Down | KeyCode::Char('j') => self.update(ShellMessage::SelectNextItem),
                KeyCode::Up => self.update(ShellMessage::SelectPreviousItem),
                KeyCode::Char('f') | KeyCode::Char('F') => {
                    self.update(ShellMessage::CycleEventFilter)
                }
                KeyCode::Enter if self.route == ShellRoute::Replay => {
                    self.update(ShellMessage::ReviewSelectedCheckpoint)
                }
                KeyCode::Enter if self.route == ShellRoute::Experiments => {
                    self.update(ShellMessage::PinComparisonBaseline)
                }
                KeyCode::Enter => self.update(ShellMessage::FocusSelectedEvent),
                KeyCode::Char('?') => self.update(ShellMessage::ToggleHelp),
                KeyCode::Char(' ') => {
                    let cmd = if self.paused {
                        ControlCommand::Resume
                    } else {
                        ControlCommand::Pause
                    };
                    self.update(ShellMessage::SubmitCommand(cmd))
                }
                KeyCode::Char('.') => {
                    self.update(ShellMessage::SubmitCommand(ControlCommand::Step))
                }
                KeyCode::Char('+') | KeyCode::Char('=') => {
                    let new_speed = self.speed_multiplier * 1.5;
                    self.update(ShellMessage::SubmitCommand(ControlCommand::SetSpeed(
                        new_speed,
                    )))
                }
                KeyCode::Char('-') => {
                    let new_speed = (self.speed_multiplier / 1.5).max(0.1);
                    self.update(ShellMessage::SubmitCommand(ControlCommand::SetSpeed(
                        new_speed,
                    )))
                }
                _ => Cmd::none(),
            },
            ShellMessage::Event(_) => Cmd::none(),
            ShellMessage::Navigate(route) => {
                if self.route != route {
                    self.branch_draft = None;
                    self.previous_route = Some(self.route);
                    self.route = route;
                }
                Cmd::none()
            }
            ShellMessage::ToggleHelp => {
                self.help_visible = !self.help_visible;
                Cmd::none()
            }
            ShellMessage::ToggleLabGuide => {
                if self.guide.visible {
                    self.guide.visible = false;
                } else {
                    self.guide.open();
                    self.help_visible = false;
                }
                Cmd::none()
            }
            ShellMessage::SubmitCommand(cmd) => {
                let action_name = match &cmd {
                    ControlCommand::Pause => "Pause",
                    ControlCommand::Resume => "Resume",
                    ControlCommand::Step => "Step",
                    ControlCommand::SetSpeed(_) => "SetSpeed",
                    ControlCommand::SpawnAgent { .. } => "SpawnAgent",
                    ControlCommand::SpawnCrossover { .. } => "SpawnCrossover",
                    ControlCommand::UpdateConfig(_) => "UpdateConfig",
                    ControlCommand::UpdateSelection(_) => "UpdateSelection",
                    ControlCommand::AdjustAgentMutationRates { .. } => "AdjustMutation",
                    ControlCommand::UpdateSimulation(_) => "UpdateSim",
                    ControlCommand::Shutdown => "Shutdown",
                    ControlCommand::ApplyMap { .. } => "ApplyMap",
                    ControlCommand::Intervention(_) => "Intervention",
                };
                if self.enqueue_effect(ShellEffect::SubmitCommand(cmd)) {
                    self.status_message =
                        Some(format!("Pending: {action_name} awaiting host submission"));
                }
                Cmd::none()
            }
            ShellMessage::CommandReceipt(receipt) => {
                let action = receipt.action.clone();
                let status = receipt.status.clone();
                let cmd_id = receipt.command_id.clone();
                let control_revision = receipt.control_revision;
                if !self.record_receipt(receipt) {
                    return Cmd::none();
                }

                match &status {
                    ReceiptStatusKind::Applied | ReceiptStatusKind::Durable => {
                        if action == "Pause" || action == "Step" {
                            self.paused = true;
                        } else if action == "Resume" {
                            self.paused = false;
                        }
                        self.status_message = Some(format!(
                            "✓ OK: Command {cmd_id} applied (rev {})",
                            control_revision
                        ));
                    }
                    ReceiptStatusKind::Rejected(reason) => {
                        self.status_message =
                            Some(format!("✗ REJECTED: Command {cmd_id} rejected: {reason}"));
                    }
                    ReceiptStatusKind::Failed(err) => {
                        self.status_message =
                            Some(format!("✗ FAILED: Command {cmd_id} failed: {err}"));
                    }
                    ReceiptStatusKind::StaleRevision { observed, expected } => {
                        self.status_message = Some(format!(
                            "⚠ STALE REVISION: Command {cmd_id} expected rev {expected} but observed {observed}"
                        ));
                    }
                    _ => {}
                }
                Cmd::none()
            }
            ShellMessage::RecoverStaleRevision {
                command_id,
                observed,
                expected,
            } => {
                let stale_receipt = CommandReceiptEntry {
                    command_id: command_id.clone(),
                    action: "Reconcile".into(),
                    status: ReceiptStatusKind::StaleRevision { observed, expected },
                    journal_state: None,
                    control_revision: observed,
                    scientific_revision: self.scientific_revision,
                    timestamp_tick: self.tick,
                };
                if !self.record_receipt(stale_receipt) {
                    return Cmd::none();
                }
                self.control_revision = observed;
                self.status_message = Some(format!(
                    "⚠ Reconciled stale revision for {command_id} -> rev {observed}"
                ));
                Cmd::none()
            }
            ShellMessage::UpdateSnapshot {
                tick,
                epoch,
                agent_count,
                food_energy,
                control_revision,
                scientific_revision,
            } => {
                self.update_from_snapshot(
                    tick,
                    epoch,
                    agent_count,
                    food_energy,
                    control_revision,
                    scientific_revision,
                );
                Cmd::none()
            }
            ShellMessage::CapabilityChanged {
                reduced_color,
                reduced_motion,
            } => {
                self.reduced_color = reduced_color;
                self.reduced_motion = reduced_motion;
                if reduced_color || reduced_motion {
                    self.status_message = Some("[REDUCED-CAPABILITY MODE ACTIVATED]".into());
                }
                Cmd::none()
            }
            ShellMessage::SetStatus(status) => {
                self.status_message = Some(status);
                Cmd::none()
            }
            ShellMessage::StartQuery { route, operation } => {
                let query_id = self.science.next_query_id();
                match route {
                    ShellRoute::Lineages => {
                        self.science.lineages = ScreenDataState::loading(query_id, &operation);
                    }
                    ShellRoute::BrainArena => {
                        self.science.brain_arena = ScreenDataState::loading(query_id, &operation);
                    }
                    ShellRoute::Experiments => {
                        self.science.experiments = ScreenDataState::loading(query_id, &operation);
                    }
                    ShellRoute::Replay => {
                        self.science.replay = ScreenDataState::loading(query_id, &operation);
                    }
                    ShellRoute::Environment => {
                        self.science.environment = ScreenDataState::loading(query_id, &operation);
                    }
                    ShellRoute::Diagnostics => {
                        self.science.diagnostics = ScreenDataState::loading(query_id, &operation);
                    }
                    _ => {}
                }
                self.status_message = Some(format!("Started query #{query_id}: {operation}"));
                Cmd::none()
            }
            ShellMessage::CancelQuery(query_id) => {
                let cancelled = self.science.cancel_query(query_id);
                if cancelled {
                    self.status_message = Some(format!("✓ Cancelled in-flight query #{query_id}"));
                }
                Cmd::none()
            }
            ShellMessage::CancelActiveQuery => {
                if self.branch_draft.take().is_some() {
                    self.status_message = Some("Branch draft cancelled; no work submitted".into());
                    return Cmd::none();
                }
                if self.route == ShellRoute::Replay
                    && (self.branch_request_pending
                        || self.checkpoint_branch.as_ref().is_some_and(|job| {
                            matches!(job.status.as_str(), "running" | "cancelling")
                        }))
                {
                    if self.enqueue_effect(ShellEffect::CancelCheckpointBranch) {
                        self.status_message =
                            Some("Branch cancellation requested; awaiting worker outcome".into());
                    }
                    return Cmd::none();
                }
                let mut target_id = None;
                match self.route {
                    ShellRoute::Lineages => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.lineages {
                            target_id = Some(query_id);
                        }
                    }
                    ShellRoute::BrainArena => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.brain_arena
                        {
                            target_id = Some(query_id);
                        }
                    }
                    ShellRoute::Experiments => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.experiments
                        {
                            target_id = Some(query_id);
                        }
                    }
                    ShellRoute::Replay => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.replay {
                            target_id = Some(query_id);
                        }
                    }
                    ShellRoute::Environment => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.environment
                        {
                            target_id = Some(query_id);
                        }
                    }
                    ShellRoute::Diagnostics => {
                        if let ScreenDataState::Loading { query_id, .. } = self.science.diagnostics
                        {
                            target_id = Some(query_id);
                        }
                    }
                    _ => {}
                }
                if let Some(qid) = target_id {
                    self.update(ShellMessage::CancelQuery(qid))
                } else if self.help_visible {
                    self.help_visible = false;
                    Cmd::none()
                } else {
                    Cmd::none()
                }
            }
            ShellMessage::SetLineagesData(data) => {
                self.science.lineages = data;
                Cmd::none()
            }
            ShellMessage::SetBrainArenaData(data) => {
                self.science.brain_arena = data;
                Cmd::none()
            }
            ShellMessage::SetExperimentsData(data) => {
                self.science.experiments = data;
                Cmd::none()
            }
            ShellMessage::SetReplayData(data) => {
                self.science.replay = data;
                Cmd::none()
            }
            ShellMessage::SetEnvironmentData(data) => {
                self.science.environment = data;
                Cmd::none()
            }
            ShellMessage::SetDiagnosticsData(data) => {
                self.science.diagnostics = data;
                Cmd::none()
            }
            ShellMessage::CreateCheckpoint => {
                if !self.has_receipt_capacity() {
                    self.status_message = Some(
                        "Checkpoint not requested: unfinished or unpresented receipt history is full"
                            .into(),
                    );
                    return Cmd::none();
                }
                let Some(next_request) = self.command_counter.checked_add(1) else {
                    self.status_message =
                        Some("Checkpoint unavailable: request IDs exhausted".into());
                    return Cmd::none();
                };
                let request_id = format!("checkpoint-request-{next_request}");
                if !self.enqueue_effect(ShellEffect::CreateCheckpoint {
                    request_id: request_id.clone(),
                }) {
                    return Cmd::none();
                }
                self.command_counter = next_request;
                let receipt = CommandReceiptEntry {
                    command_id: request_id.clone(),
                    action: "CreateCheckpoint".into(),
                    status: ReceiptStatusKind::Pending,
                    journal_state: None,
                    control_revision: self.control_revision,
                    scientific_revision: self.scientific_revision,
                    timestamp_tick: self.tick,
                };
                self.record_receipt(receipt);
                self.status_message = Some(format!(
                    "Pending: checkpoint {request_id} awaiting host result"
                ));
                Cmd::none()
            }
            ShellMessage::ReviewNarrativeEvent(event) => {
                if self.enqueue_effect(ShellEffect::ReviewNarrative {
                    route: self.route,
                    event,
                }) {
                    self.status_message =
                        Some("Loading event canvas from a saved checkpoint".into());
                }
                Cmd::none()
            }
            ShellMessage::ReviewSelectedCheckpoint => {
                let selected = self
                    .science
                    .replay
                    .data()
                    .and_then(|data| data.checkpoints.get(data.selected_checkpoint_index))
                    .map(|checkpoint| checkpoint.checkpoint_id.clone());
                if let Some(checkpoint_id) = selected {
                    if self.enqueue_effect(ShellEffect::ReviewCheckpoint { checkpoint_id }) {
                        self.status_message = Some("Loading selected saved canvas".into());
                    }
                } else {
                    self.status_message =
                        Some("Review unavailable: no checkpoint is selected".into());
                }
                Cmd::none()
            }
            ShellMessage::ConfigureCheckpointBranch => {
                if self.branch_request_pending
                    || self
                        .checkpoint_branch
                        .as_ref()
                        .is_some_and(|job| matches!(job.status.as_str(), "running" | "cancelling"))
                {
                    self.status_message =
                        Some("A branch study is active; X cancels it from Replay".into());
                    return Cmd::none();
                }
                let selected = (self.route == ShellRoute::Replay)
                    .then(|| self.science.replay.data())
                    .flatten()
                    .and_then(|data| data.checkpoints.get(data.selected_checkpoint_index));
                if let Some(checkpoint) = selected {
                    self.branch_draft = Some(CheckpointBranchDraft {
                        checkpoint_id: checkpoint.checkpoint_id.clone(),
                        source_tick: checkpoint.tick,
                        branch_name: format!("branch-rev-{}", self.control_revision),
                        ticks: 240,
                        intervention_delay_ticks: 0,
                        treatment: BranchTreatment::Unchanged,
                        saved_source: checkpoint.agent_count.zip(checkpoint.digest.as_ref()).map(
                            |(agent_count, digest)| LabCheckpoint {
                                checkpoint_id: checkpoint.checkpoint_id.clone(),
                                tick: checkpoint.tick,
                                agent_count,
                                byte_size: checkpoint.file_size_bytes,
                                world_digest: digest.clone(),
                            },
                        ),
                        archive: None,
                        archive_request: None,
                        archive_visible: false,
                        archive_selected_index: 0,
                        archive_scroll: std::cell::Cell::new(0),
                        archive_seed_text: None,
                    });
                    self.status_message =
                        Some("Choose a horizon and treatment; A inspects saved brains; Enter starts the study".into());
                } else {
                    self.status_message =
                        Some("Branch unavailable: select a saved checkpoint in Replay".into());
                }
                Cmd::none()
            }
            ShellMessage::CheckpointArchive { request, result } => {
                let Some(draft) = &mut self.branch_draft else {
                    return Cmd::none();
                };
                let Some((pending, offset)) = draft.archive_request else {
                    return Cmd::none();
                };
                if request != pending || !draft.archive_visible {
                    return Cmd::none();
                }
                draft.archive_request = None;
                let capabilities = usize::try_from(crate::branch_study::MAX_STUDY_POPULATION)
                    .ok()
                    .map(|max_population| LabBranchCapabilities {
                        max_ticks: crate::control::MAX_CHECKPOINT_BRANCH_TICKS,
                        max_population,
                    });
                match result {
                    Ok(page)
                        if draft.saved_source.as_ref() == Some(&page.checkpoint)
                            && page.offset == offset
                            && capabilities.as_ref().is_some_and(|caps| page.is_valid(caps)) =>
                    {
                        self.status_message = Some(page.availability.description().into());
                        draft.archive = Some(page);
                        draft.archive_selected_index = 0;
                        draft.archive_scroll.set(0);
                    }
                    Ok(_) => {
                        draft.archive = None;
                        self.status_message = Some(
                            "Saved archive response did not match the requested source, page or bounded evidence."
                                .into(),
                        );
                    }
                    Err(error) => {
                        draft.archive = None;
                        self.status_message = Some(format!(
                            "Saved archive unavailable: {}",
                            error.chars().take(240).collect::<String>(),
                        ));
                    }
                }
                Cmd::none()
            }
            ShellMessage::BranchCheckpoint {
                checkpoint_id,
                branch_name,
                ticks,
                intervention,
                intervention_delay_ticks,
                archive,
            } => {
                if ticks == 0
                    || ticks > crate::control::MAX_CHECKPOINT_BRANCH_TICKS
                    || intervention_delay_ticks >= ticks
                    || (intervention_delay_ticks != 0 && intervention.is_none())
                    || archive.as_ref().is_some_and(|(source, selection)| {
                        source.checkpoint_id != checkpoint_id
                            || intervention_delay_ticks != 0
                            || intervention.as_ref()
                                != Some(&crate::control::native_archive_intervention(*selection))
                            || source.tick.checked_add(ticks).is_none()
                            || source.agent_count as u64 >= crate::branch_study::MAX_STUDY_POPULATION
                    })
                {
                    self.status_message =
                        Some("Branch not requested: invalid horizon, treatment delay or archive selection".into());
                    return Cmd::none();
                }
                if self.branch_request_pending
                    || self
                        .checkpoint_branch
                        .as_ref()
                        .is_some_and(|job| matches!(job.status.as_str(), "running" | "cancelling"))
                    || !self.has_receipt_capacity()
                {
                    self.status_message =
                        Some("Branch not requested: active study or receipt capacity limit".into());
                    return Cmd::none();
                }
                let Some(next_request) = self.command_counter.checked_add(1) else {
                    self.status_message = Some("Branch unavailable: request IDs exhausted".into());
                    return Cmd::none();
                };
                let request_id = format!("branch-request-{next_request}");
                if !self.enqueue_effect(ShellEffect::BranchCheckpoint {
                    request_id: request_id.clone(),
                    checkpoint_id,
                    branch_name,
                    ticks,
                    intervention,
                    intervention_delay_ticks,
                    archive,
                }) {
                    return Cmd::none();
                }
                self.command_counter = next_request;
                self.branch_request_pending = true;
                self.checkpoint_branch = None;
                self.update(ShellMessage::CommandReceipt(CommandReceiptEntry {
                    command_id: request_id,
                    action: "StartCheckpointBranch".into(),
                    status: ReceiptStatusKind::Pending,
                    journal_state: None,
                    control_revision: self.control_revision,
                    scientific_revision: self.scientific_revision,
                    timestamp_tick: self.tick,
                }));
                self.status_message =
                    Some("Pending: branch study awaiting service admission".into());
                Cmd::none()
            }
            ShellMessage::CompareExperiments {
                baseline,
                challenger,
            } => {
                let source = self
                    .science
                    .experiments
                    .data()
                    .filter(|data| {
                        baseline != challenger
                            && data
                                .active_arms
                                .iter()
                                .any(|arm| arm.variant_id == baseline)
                            && data
                                .active_arms
                                .iter()
                                .any(|arm| arm.variant_id == challenger)
                    })
                    .map(|data| {
                        (
                            data.experiment_id.clone(),
                            data.plan_digest.clone(),
                            data.status_generation,
                            data.comparison_metric,
                        )
                    });
                let Some((experiment_id, plan_digest, status_generation, metric)) = source else {
                    self.status_message = Some(
                        "Comparison unavailable: select two distinct variants in this experiment"
                            .into(),
                    );
                    return Cmd::none();
                };
                if self.enqueue_effect(ShellEffect::CompareExperiments {
                    experiment_id,
                    plan_digest,
                    status_generation,
                    baseline,
                    challenger,
                    metric,
                }) {
                    self.status_message = Some(format!(
                        "Pending: {} ({}) comparison awaiting measured result",
                        metric.label(),
                        metric.unit()
                    ));
                }
                Cmd::none()
            }
            ShellMessage::CycleComparisonMetric { forward } => {
                if let ScreenDataState::Data(data) = &mut self.science.experiments {
                    data.cycle_comparison_metric(forward);
                    self.status_message = Some(format!(
                        "Endpoint: {} ({}); press C for a new matched-seed comparison",
                        data.comparison_metric.label(),
                        data.comparison_metric.unit()
                    ));
                } else {
                    self.status_message = Some(
                        "Endpoint selection unavailable: load an experiment batch first".into(),
                    );
                }
                Cmd::none()
            }
            ShellMessage::PinComparisonBaseline => {
                if let ScreenDataState::Data(data) = &mut self.science.experiments
                    && let Some(arm) = data.active_arms.get(data.selected_arm_index)
                {
                    data.comparison_baseline = Some(arm.variant_id.clone());
                    self.status_message = Some(format!(
                        "Baseline {} pinned; select a different variant and press C",
                        arm.variant_id
                    ));
                }
                Cmd::none()
            }
            ShellMessage::CompareSelectedExperiments => {
                if let Some((baseline, challenger)) = self
                    .science
                    .experiments
                    .data()
                    .and_then(ExperimentsViewData::comparison_pair)
                {
                    self.update(ShellMessage::CompareExperiments {
                        baseline,
                        challenger,
                    })
                } else {
                    self.status_message = Some(
                        "Comparison unavailable: select a variant different from the baseline"
                            .into(),
                    );
                    Cmd::none()
                }
            }
            ShellMessage::ExportScreenData { format } => {
                if self.enqueue_effect(ShellEffect::ExportScreenData { format }) {
                    self.status_message =
                        Some("Pending: export awaiting artifact write result".into());
                }
                Cmd::none()
            }
            ShellMessage::SelectNextItem => {
                match self.route {
                    ShellRoute::Lineages => {
                        if let ScreenDataState::Data(d) = &mut self.science.lineages {
                            let count = if d.founder_rows.is_empty() {
                                d.clades.len()
                            } else {
                                d.founder_rows.len()
                            };
                            if count > 0 {
                                d.selected_index = (d.selected_index % count + 1) % count;
                            }
                        }
                    }
                    ShellRoute::BrainArena => {
                        if let ScreenDataState::Data(d) = &mut self.science.brain_arena
                            && !d.family_breakdown.is_empty()
                        {
                            d.selected_family_index =
                                (d.selected_family_index + 1) % d.family_breakdown.len();
                        }
                    }
                    ShellRoute::Experiments => {
                        if let ScreenDataState::Data(d) = &mut self.science.experiments
                            && !d.active_arms.is_empty()
                        {
                            d.selected_arm_index = (d.selected_arm_index + 1) % d.active_arms.len();
                        }
                    }
                    ShellRoute::Replay => {
                        if let ScreenDataState::Data(d) = &mut self.science.replay
                            && !d.checkpoints.is_empty()
                        {
                            d.selected_checkpoint_index =
                                (d.selected_checkpoint_index + 1) % d.checkpoints.len();
                        }
                    }
                    ShellRoute::Dashboard => {
                        self.event_feed.select_next();
                    }
                    _ => {}
                }
                Cmd::none()
            }
            ShellMessage::SelectPreviousItem => {
                match self.route {
                    ShellRoute::Lineages => {
                        if let ScreenDataState::Data(d) = &mut self.science.lineages {
                            let count = if d.founder_rows.is_empty() {
                                d.clades.len()
                            } else {
                                d.founder_rows.len()
                            };
                            if count > 0 {
                                let selected = d.selected_index % count;
                                d.selected_index = if selected == 0 {
                                    count - 1
                                } else {
                                    selected - 1
                                };
                            }
                        }
                    }
                    ShellRoute::BrainArena => {
                        if let ScreenDataState::Data(d) = &mut self.science.brain_arena
                            && !d.family_breakdown.is_empty()
                        {
                            d.selected_family_index = if d.selected_family_index == 0 {
                                d.family_breakdown.len() - 1
                            } else {
                                d.selected_family_index - 1
                            };
                        }
                    }
                    ShellRoute::Experiments => {
                        if let ScreenDataState::Data(d) = &mut self.science.experiments
                            && !d.active_arms.is_empty()
                        {
                            d.selected_arm_index = if d.selected_arm_index == 0 {
                                d.active_arms.len() - 1
                            } else {
                                d.selected_arm_index - 1
                            };
                        }
                    }
                    ShellRoute::Replay => {
                        if let ScreenDataState::Data(d) = &mut self.science.replay
                            && !d.checkpoints.is_empty()
                        {
                            d.selected_checkpoint_index = if d.selected_checkpoint_index == 0 {
                                d.checkpoints.len() - 1
                            } else {
                                d.selected_checkpoint_index - 1
                            };
                        }
                    }
                    ShellRoute::Dashboard => {
                        self.event_feed.select_prev();
                    }
                    _ => {}
                }
                Cmd::none()
            }
            ShellMessage::CycleChartWindow => {
                self.chart_data.cycle_window();
                Cmd::none()
            }
            ShellMessage::CycleEventFilter => {
                self.event_feed.cycle_filter_kind();
                Cmd::none()
            }
            ShellMessage::FocusSelectedEvent => {
                if let Some(intent) = self.event_feed.focus_intent_for_selected() {
                    match intent {
                        EventFocusIntent::FocusAgent(uid) => {
                            self.status_message = Some(format!("Focused agent #{}", uid));
                            self.update(ShellMessage::SubmitCommand(
                                ControlCommand::UpdateSelection(scriptbots_core::SelectionUpdate {
                                    mode: scriptbots_core::SelectionMode::Replace,
                                    agent_ids: vec![uid],
                                    state: scriptbots_core::SelectionState::Selected,
                                }),
                            ))
                        }
                        EventFocusIntent::PanLocation(x, y) => {
                            self.status_message = Some(format!("Pan to ({:.1}, {:.1})", x, y));
                            Cmd::none()
                        }
                        EventFocusIntent::StaleTarget { uid, reason } => {
                            self.status_message =
                                Some(format!("Cannot focus #{} (stale: {})", uid, reason));
                            Cmd::none()
                        }
                    }
                } else {
                    Cmd::none()
                }
            }
            ShellMessage::IngestTypedEvent(rec) => {
                self.event_feed.push_event(rec);
                Cmd::none()
            }
            ShellMessage::IngestChartSample(sample) => {
                let tick = sample.tick;
                self.chart_data.push_sample(sample, tick);
                Cmd::none()
            }
            ShellMessage::SetBrainGridData(grid) => {
                self.brain_grid = grid;
                Cmd::none()
            }
            ShellMessage::UpdateWatermarkStatus(status) => {
                self.watermark_status = status;
                Cmd::none()
            }
            ShellMessage::Tick => {
                if !self.paused {
                    // Science progression is decoupled and driven by HostCore;
                    // the shell only monitors timing.
                }
                Cmd::none()
            }
            ShellMessage::Quit => Cmd::quit(),
            ShellMessage::Error(error) => self.on_error(&error),
        }
    }

    fn view(&self, frame: &mut Frame) {
        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return;
        }

        // 1. Header Navigation Bar
        let mode_str = if self.paused { "PAUSED" } else { "RUNNING" };
        let header = format!(
            " [ScriptBots Evolution Lab] [?]Help | Tick: {} | Pop: {} | {}",
            self.tick, self.agent_count, mode_str
        );
        print_to_frame(frame, 0, 0, &header);

        // Header Tabs Navigation Ribbon
        let tab_tag = |target: ShellRoute, num: usize, label: &str| -> String {
            if self.route == target {
                format!("*[{num}]{label}*")
            } else {
                format!(" [{num}]{label}")
            }
        };
        let tabs = format!(
            " Tabs:{}{}{}{}{}{}{}{}{}",
            tab_tag(ShellRoute::Dashboard, 1, "Dash"),
            tab_tag(ShellRoute::WorldCanvas, 2, "World"),
            tab_tag(ShellRoute::Inspector, 3, "Insp"),
            tab_tag(ShellRoute::Lineages, 4, "Lin"),
            tab_tag(ShellRoute::BrainArena, 5, "Brain"),
            tab_tag(ShellRoute::Experiments, 6, "Exp"),
            tab_tag(ShellRoute::Replay, 7, "Repl"),
            tab_tag(ShellRoute::Environment, 8, "Env"),
            tab_tag(ShellRoute::Diagnostics, 9, "Diag"),
        );
        if height > 1 {
            print_to_frame(frame, 0, 1, &tabs);
        }

        // Shared receipt strip remains visible while navigating science screens.
        let divider: String = "-".repeat(width as usize);
        if height > 2 {
            if let Some(summary) = self.latest_receipt_summary() {
                print_to_frame(frame, 0, 2, &summary);
            } else {
                print_to_frame(frame, 0, 2, &divider);
            }
        }

        // 2. Active Route Display
        if self.guide.visible {
            self.render_guide(frame);
        } else if self.help_visible || self.route == ShellRoute::HelpOverlay {
            if height > 3 {
                print_to_frame(frame, 2, 3, "KEYBOARD SHORTCUTS:");
                print_to_frame(frame, 4, 4, "  [F1]     First-run Lab guide (optional)");
                print_to_frame(frame, 4, 5, "  [Space]  Pause / Resume simulation");
                print_to_frame(frame, 4, 6, "  [.]      Single step simulation");
                print_to_frame(frame, 4, 7, "  [+] / [-] Adjust playback speed");
                print_to_frame(frame, 4, 8, "  [1]/[D]  Dashboard view");
                print_to_frame(frame, 4, 9, "  [2]/[W]  World Canvas view");
                print_to_frame(frame, 4, 10, "  [3]/[I]  Inspector view");
                print_to_frame(frame, 4, 11, "  [4]/[L]  Lineages & Phylogeny screen");
                print_to_frame(frame, 4, 12, "  [5]/[B]  Brain Arena & Cohorts screen");
                print_to_frame(frame, 4, 13, "  [6]/[E]  Experiments & Interventions");
                print_to_frame(frame, 4, 14, "  [7]/[R]  Replay & Checkpoints screen");
                print_to_frame(frame, 4, 15, "  [8]/[V]  Environment & Biomes screen");
                print_to_frame(frame, 4, 16, "  [9]/[X]  System Diagnostics screen");
                print_to_frame(frame, 4, 17, "  [K]      Create Checkpoint");
                print_to_frame(
                    frame,
                    4,
                    18,
                    "  [N]      Configure a saved-checkpoint branch study",
                );
                print_to_frame(
                    frame,
                    4,
                    19,
                    "  [C] compare endpoint; [ / ] choose endpoint (Experiments)",
                );
                print_to_frame(frame, 4, 20, "  [Esc]    Cancel In-Flight Query / Dismiss");
                print_to_frame(frame, 4, 21, "  [?]      Toggle help overlay");
                print_to_frame(frame, 4, 22, "  [Q]      Quit application");
            }
        } else if let Some(draft) = &self.branch_draft {
            let rows = if draft.archive_visible {
                science_screens::terminal_checkpoint_archive_lines(
                    draft.saved_source.as_ref(),
                    draft.archive.as_ref(),
                    draft.archive_selected_index,
                    draft.archive_request.is_some(),
                )
            } else if let Some(text) = &draft.archive_seed_text {
                vec![
                    "ARCHIVED BRAIN PLACEMENT SEED".to_owned(),
                    format!("Source: {}", draft.checkpoint_id),
                    format!("Seed: {text}_"),
                    "Digits edit; Backspace removes; Home clears.".into(),
                    "Enter accepts the seed; Esc discards this edit.".into(),
                    "Range: 0 through 18446744073709551615, without leading zeroes.".into(),
                    "Placement covers the whole world. No study is submitted while editing.".into(),
                ]
            } else {
                let mut rows = vec![
                    "CHECKPOINT BRANCH STUDY".to_owned(),
                    format!("Source: {}", draft.checkpoint_id),
                    format!("Name: {}", draft.branch_name),
                    format!("Horizon: {} ticks after the saved boundary", draft.ticks),
                    format!("Treatment: {}", draft.treatment.label()),
                    if draft.treatment == BranchTreatment::Unchanged {
                        format!(
                            "Treatment delay: {} ticks (unchanged requires zero)",
                            draft.intervention_delay_ticks
                        )
                    } else if let Some(tick) = draft
                        .source_tick
                        .checked_add(draft.intervention_delay_ticks)
                    {
                        format!(
                            "Apply after {} ticks, at saved-world tick {tick}",
                            draft.intervention_delay_ticks
                        )
                    } else {
                        "Treatment boundary exceeds the tick counter".into()
                    },
                ];
                if let BranchTreatment::ArchiveElite(selection) = draft.treatment {
                    rows.extend([
                        format!(
                            "Cell {} / archived UID {} / placement seed {}",
                            selection.cell_id, selection.agent_uid, selection.placement_seed,
                        ),
                        format!("Genome: {}", selection.genome_hex()),
                        format!("Source: {}", selection.source_checksum_hex()),
                    ]);
                }
                rows.extend(
                    draft
                        .treatment
                        .details()
                        .iter()
                        .map(|line| (*line).to_owned()),
                );
                rows.extend([
                    "Left/Right: treatment    +/- or Up/Down: horizon".into(),
                    "[/]: delay -/+1 tick    {/}: delay -/+120 ticks".into(),
                    "A: inspect saved brains    S: edit selected brain placement seed".into(),
                    "Enter: start    Esc/X: discard draft    PgUp/PgDn: details".into(),
                    draft.timing_error().unwrap_or("").into(),
                    "Runs an independent scientific future; the live run stays attached.".into(),
                    "Treatments include an unchanged control from the same saved state.".into(),
                    "Reports compare trajectories; one source is not independent replication.".into(),
                ]);
                rows
            };
            let visible = usize::from(height.saturating_sub(3 + SHELL_FOOTER_ROWS));
            let offset = draft.archive_scroll.get().min(rows.len().saturating_sub(visible));
            draft.archive_scroll.set(offset);
            for (row, text) in rows.iter().skip(offset).take(visible).enumerate() {
                print_to_frame(frame, 2, 3 + row as u16, text);
            }
        } else {
            match self.route {
                ShellRoute::Dashboard => {
                    if height > 3 {
                        print_to_frame(frame, 2, 3, "SIMULATION DASHBOARD");
                        let metrics = format!(
                            "  Tick: {:<8} Epoch: {:<6} Control Rev: {:<6} Sci Rev: {:<6}",
                            self.tick, self.epoch, self.control_revision, self.scientific_revision
                        );
                        print_to_frame(frame, 2, 5, &metrics);
                        let pop_stats = format!(
                            "  Active Agents: {:<6} Food Energy: {:.1}  Playback: {}",
                            self.agent_count, self.food_energy, mode_str
                        );
                        print_to_frame(frame, 2, 6, &pop_stats);

                        // Truthful Watermark Status Strip
                        if height > 7 {
                            let wm = self
                                .watermark_status
                                .format_strip((width.saturating_sub(4)) as usize);
                            print_to_frame(frame, 2, 7, &format!("  {}", wm));
                        }

                        let receipts_start_y = if height > 28 {
                            let half_w = (width / 2).saturating_sub(3);
                            let chart_h = 8u16.min(height.saturating_sub(18));
                            self.chart_data.render_ftui(
                                frame,
                                2,
                                9,
                                half_w,
                                chart_h,
                                self.reduced_color,
                            );
                            self.event_feed.render_ftui(
                                frame,
                                half_w + 3,
                                9,
                                half_w,
                                chart_h,
                                self.tick,
                                !self.reduced_color,
                            );
                            9 + chart_h + 1
                        } else {
                            8
                        };

                        // Receipt History Section
                        print_to_frame(
                            frame,
                            2,
                            receipts_start_y,
                            "COMMAND BUS RECEIPTS (Decoupled HostClient):",
                        );
                        if self.receipts.is_empty() {
                            print_to_frame(
                                frame,
                                4,
                                receipts_start_y + 2,
                                "  (No mutating commands submitted yet)",
                            );
                        } else {
                            for (idx, r) in self.receipts.iter().rev().take(6).enumerate() {
                                let row = receipts_start_y + 2 + idx as u16;
                                if row + 2 >= height {
                                    break;
                                }
                                let line = format!(
                                    "  {} Journal: {} {:<12} {:<10} Tick: {:<6} Rev: {}",
                                    r.badge(),
                                    r.journal_label(),
                                    r.action,
                                    r.command_id,
                                    r.timestamp_tick,
                                    r.control_revision
                                );
                                print_to_frame(frame, 4, row, &line);
                            }
                        }
                    }
                }
                ShellRoute::WorldCanvas => {
                    if height > 3 {
                        print_to_frame(
                            frame,
                            2,
                            3,
                            "WORLD CANVAS PRESENTATION (Decoupled Snapshot)",
                        );
                        let info = format!(
                            "  Snapshot Population: {}  World bounds supplied by live canvas",
                            self.agent_count
                        );
                        print_to_frame(frame, 2, 5, &info);
                        print_to_frame(
                            frame,
                            2,
                            6,
                            "  Terrain and hydrology details require the live snapshot renderer",
                        );
                        print_to_frame(
                            frame,
                            2,
                            8,
                            "  [Live canvas displays the immutable HostClient snapshot]",
                        );
                    }
                }
                ShellRoute::Inspector => {
                    if height > 3 {
                        print_to_frame(frame, 2, 3, "AGENT INSPECTOR");
                        let sel = format!(
                            "  Active Population: {}  Selection supplied by live inspector",
                            self.agent_count
                        );
                        print_to_frame(frame, 2, 5, &sel);
                        print_to_frame(
                            frame,
                            2,
                            6,
                            "  Sensor details are available when selected-agent telemetry is supplied",
                        );
                        print_to_frame(
                            frame,
                            2,
                            7,
                            "  Brain telemetry below contains only supplied activation observations",
                        );
                        if height > 12 {
                            self.brain_grid.render_ftui(
                                frame,
                                2,
                                9,
                                width.saturating_sub(4),
                                height.saturating_sub(11),
                            );
                        }
                    }
                }
                ShellRoute::Lineages => {
                    if height > 4 {
                        science_screens::render_lineages_screen(frame, &self.science.lineages, 3);
                    }
                }
                ShellRoute::BrainArena => {
                    if height > 4 {
                        science_screens::render_brain_arena_screen(
                            frame,
                            &self.science.brain_arena,
                            3,
                        );
                    }
                }
                ShellRoute::Experiments => {
                    if height > 4 {
                        science_screens::render_experiments_screen(
                            frame,
                            &self.science.experiments,
                            3,
                        );
                    }
                }
                ShellRoute::Replay => {
                    if height > 4 {
                        science_screens::render_replay_screen(frame, &self.science.replay, 3);
                    }
                    if let Some(job) = &self.checkpoint_branch
                        && height >= 14
                    {
                        let rows = [
                            format!("BRANCH STUDY {}: {}", job.branch_name, job.status),
                            format!(
                                "Saved tick {} -> target {} | {}",
                                job.source_tick, job.target_tick, job.branch_id
                            ),
                            format!("Source digest: {}", job.world_digest_v1),
                            job.artifact_id.as_ref().map_or_else(
                                || {
                                    job.error_reason.clone().unwrap_or_else(|| {
                                        "X cancels this study; live owner is unchanged".into()
                                    })
                                },
                                |id| format!("Completed report artifact: {id}"),
                            ),
                        ];
                        let first_row = height - SHELL_FOOTER_ROWS - rows.len() as u16;
                        let blank = " ".repeat(usize::from(width));
                        for (offset, text) in rows.iter().enumerate() {
                            let row = first_row + offset as u16;
                            print_to_frame(frame, 0, row, &blank);
                            print_to_frame(frame, 1, row, text);
                        }
                    }
                }
                ShellRoute::Environment => {
                    if height > 4 {
                        science_screens::render_environment_screen(
                            frame,
                            &self.science.environment,
                            3,
                        );
                    }
                }
                ShellRoute::Diagnostics => {
                    if height > 4 {
                        science_screens::render_diagnostics_screen(
                            frame,
                            &self.science.diagnostics,
                            &self.watermark_status,
                            3,
                        );
                    }
                }
                ShellRoute::HelpOverlay => {}
            }
        }

        // 3. Footer Status and Capability Bar
        if height > SHELL_FOOTER_ROWS {
            print_to_frame(frame, 0, height - SHELL_FOOTER_ROWS, &divider);
        }
        if height > 1 {
            let status_row = height - 1;
            let cap_prefix = if self.reduced_color || self.reduced_motion {
                "[REDUCED CAPABILITY] "
            } else {
                ""
            };
            let status = self.status_message.as_deref().unwrap_or("Ready");
            let footer = format!(" {cap_prefix}{status}");
            print_to_frame(frame, 0, status_row, &footer);
        }
    }

    fn subscriptions(&self) -> Vec<Box<dyn Subscription<Self::Message>>> {
        if self.paused {
            vec![]
        } else {
            vec![Box::new(SimulationTickSubscription {
                id: 1001,
                interval: Duration::from_millis(50),
            })]
        }
    }

    fn on_shutdown(&mut self) -> Cmd<Self::Message> {
        self.shutdown_called = true;
        Cmd::none()
    }

    fn on_error(&mut self, error: &str) -> Cmd<Self::Message> {
        self.errors.push(error.to_string());
        self.status_message = Some(format!("Runtime error captured: {error}"));
        Cmd::none()
    }
}

/// Helper function to extract text from a buffer row.
pub fn buffer_row_text(buffer: &Buffer, y: u16) -> String {
    let mut s = String::new();
    for x in 0..buffer.width() {
        if let Some(cell) = buffer.get(x, y) {
            if let Some(c) = cell.content.as_char() {
                s.push(c);
            } else if cell.is_empty() {
                s.push(' ');
            }
        }
    }
    s
}

/// Convert an entire buffer into a multiline string for inspection and golden comparisons.
pub fn buffer_to_string(buffer: &Buffer) -> String {
    let mut lines = Vec::new();
    for y in 0..buffer.height() {
        lines.push(buffer_row_text(buffer, y));
    }
    lines.join("\n")
}

/// Deterministic simulator harness for testing FrankenTUI shell transitions without a live world.
pub struct FrankenTuiSimulatorHarness {
    pub sim: ProgramSimulator<FrankenTuiModel>,
    pub history: Vec<ShellMessage>,
}

impl Default for FrankenTuiSimulatorHarness {
    fn default() -> Self {
        Self {
            sim: ProgramSimulator::new(FrankenTuiModel::default()),
            history: Vec::new(),
        }
    }
}

impl FrankenTuiSimulatorHarness {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_model(model: FrankenTuiModel) -> Self {
        Self {
            sim: ProgramSimulator::new(model),
            history: Vec::new(),
        }
    }

    pub fn init(&mut self) {
        self.sim.init();
    }

    pub fn dispatch(&mut self, msg: ShellMessage) {
        self.history.push(msg.clone());
        self.sim.send(msg);
    }

    pub fn inject_key(&mut self, code: KeyCode) {
        let ev = Event::Key(KeyEvent::new(code));
        self.sim.inject_event(ev);
    }

    pub fn advance_time(&mut self, duration: Duration) -> usize {
        self.sim.advance_time(duration)
    }

    pub fn tick(&mut self) {
        self.sim.tick();
    }

    pub fn capture_frame(&mut self, width: u16, height: u16) -> &Buffer {
        self.sim.capture_frame(width, height)
    }

    pub fn capture_frame_str(&mut self, width: u16, height: u16) -> String {
        let buf = self.sim.capture_frame(width, height);
        buffer_to_string(buf)
    }

    pub fn model(&self) -> &FrankenTuiModel {
        self.sim.model()
    }

    pub fn model_mut(&mut self) -> &mut FrankenTuiModel {
        self.sim.model_mut()
    }

    pub fn is_running(&self) -> bool {
        self.sim.is_running()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_lab_guide_navigation_is_bounded_and_requires_observed_evidence() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();
        harness.inject_key(KeyCode::F(1));
        assert!(harness.model().guide.visible);
        assert!(!harness.model().guide.ready());
        for _ in 0..12 {
            harness.inject_key(KeyCode::Enter);
        }
        assert_eq!(harness.model().guide.step(), LabGuideStep::Identify);
        for (width, height) in [(40, 12), (80, 24)] {
            harness.inject_key(KeyCode::Home);
            let mut evidence = String::new();
            for _ in 0..64 {
                let frame = harness.capture_frame_str(width, height);
                evidence.extend(
                    frame
                        .lines()
                        .skip(5)
                        .take(usize::from(height - 7))
                        .flat_map(|line| line.chars().filter(|ch| !ch.is_whitespace())),
                );
                let before = harness.model().guide_scroll.get();
                harness.inject_key(KeyCode::PageDown);
                if harness.model().guide_scroll.get() == before {
                    break;
                }
            }
            assert!(evidence.contains("WAITING:Nextislocked"));
            assert!(evidence.contains("Livesourceunavailable"));
            assert!(evidence.contains("F1:reopen"));
        }
        harness.inject_key(KeyCode::Escape);
        assert!(!harness.model().guide.visible);
        harness.inject_key(KeyCode::F(1));
        assert_eq!(harness.model().guide.step(), LabGuideStep::Identify);
        harness.inject_key(KeyCode::Char('R'));
        for (width, height) in [(0, 0), (1, 1), (2, 5)] {
            let _ = harness.capture_frame_str(width, height);
        }
        assert_eq!(harness.model().command_counter, 0);
        assert!(harness.model().receipts.is_empty());
        assert!(harness.model_mut().drain_effects().next().is_none());
    }

    fn checkpoint_branch_harness() -> FrankenTuiSimulatorHarness {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();
        harness.dispatch(ShellMessage::Navigate(ShellRoute::Replay));
        harness.dispatch(ShellMessage::SetReplayData(ScreenDataState::Data(
            ReplayViewData {
                checkpoints: vec![CheckpointViewEntry {
                    checkpoint_id: "saved-source".into(),
                    tick: 12,
                    agent_count: Some(2),
                    digest: Some("fixture-source-digest".into()),
                    file_size_bytes: 1024,
                }],
                observed_live_tick: Some(20),
                first_divergence: None,
                selected_checkpoint_index: 0,
                export_receipt: None,
            },
        )));
        harness
    }

    fn archive_branch_harness() -> (FrankenTuiSimulatorHarness, LabCheckpoint) {
        let mut harness = checkpoint_branch_harness();
        let source = LabCheckpoint {
            checkpoint_id: "saved-source".into(),
            tick: 12,
            agent_count: 2,
            byte_size: 1024,
            world_digest: "0123456789abcdef".into(),
        };
        harness.dispatch(ShellMessage::SetReplayData(ScreenDataState::Data(
            ReplayViewData {
                checkpoints: vec![CheckpointViewEntry {
                    checkpoint_id: source.checkpoint_id.clone(),
                    tick: source.tick,
                    agent_count: Some(source.agent_count),
                    digest: Some(source.world_digest.clone()),
                    file_size_bytes: source.byte_size,
                }],
                ..ReplayViewData::default()
            },
        )));
        harness.inject_key(KeyCode::Char('N'));
        (harness, source)
    }

    fn archive_branch_page(source: LabCheckpoint, offset: usize) -> LabCheckpointArchive {
        use scriptbots_runtime::lab_workflows::{
            LAB_ARCHIVE_PAGE_SIZE, LabArchiveAvailability, LabArchiveElite, LabArchiveMetadata,
        };
        let total = LAB_ARCHIVE_PAGE_SIZE + 1;
        let end = (offset + LAB_ARCHIVE_PAGE_SIZE).min(total);
        LabCheckpointArchive {
            population_headroom: usize::try_from(crate::branch_study::MAX_STUDY_POPULATION)
                .unwrap() - source.agent_count,
            checkpoint: source,
            source_checksum: [0x42; 32],
            archive: Some(LabArchiveMetadata {
                space_version: 1,
                quality_metric: "lifetime_intake".into(),
                total_cells: 128,
                occupied_cells: total,
            }),
            availability: LabArchiveAvailability::Available,
            items: (offset..end).map(|index| {
                let number = u8::try_from(index + 1).unwrap();
                LabArchiveElite {
                    cell_id: u64::from(number) * 2 - 1,
                    agent_uid: u64::from(number) + 100,
                    inserted_tick: 2,
                    generation: 3,
                    quality: f32::from(number),
                    brain_family: "mlp.stable".into(),
                    genome_hash: [number; 32],
                }
            }).collect(),
            offset,
            next_cursor: (end < total).then(|| end.to_string()),
        }
    }

    fn take_archive_request(
        harness: &mut FrankenTuiSimulatorHarness,
    ) -> (u64, LabCheckpoint, Option<String>) {
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        let [ShellEffect::InspectCheckpointArchive { request, checkpoint, cursor }] =
            effects.as_slice()
        else {
            panic!("one bounded saved archive inspection expected: {effects:?}");
        };
        (*request, checkpoint.clone(), cursor.clone())
    }

    #[test]
    fn terminal_archive_pages_select_exact_saved_material_and_disclose_seeded_study() {
        use scriptbots_runtime::lab_workflows::LAB_ARCHIVE_PAGE_SIZE;
        let (mut harness, source) = archive_branch_harness();
        harness.inject_key(KeyCode::Char('A'));
        let (request, inspected, cursor) = take_archive_request(&mut harness);
        assert_eq!(inspected, source);
        assert!(cursor.is_none());
        assert_eq!(harness.model().command_counter, 0);
        assert!(harness.model().receipts.is_empty());
        let page = archive_branch_page(source.clone(), 0);
        let expected_checksum = page.source_checksum;
        harness.dispatch(ShellMessage::CheckpointArchive { request, result: Ok(page) });
        let displayed = harness.capture_frame_str(120, 40);
        assert!(displayed.contains("SAVED ARCHIVED BRAINS"));
        assert!(displayed.contains("Quality: lifetime_intake"));
        assert!(displayed.contains("Selected archived UID 101 / generation 3"));
        assert!(displayed.contains("Inserted at tick 2 / family mlp.stable"));
        assert!(displayed.contains(&"01".repeat(32)));
        assert!(displayed.contains(&"42".repeat(32)));

        harness.inject_key(KeyCode::Char(']'));
        let (request, inspected, cursor) = take_archive_request(&mut harness);
        assert_eq!(inspected, source);
        assert_eq!(cursor, Some(LAB_ARCHIVE_PAGE_SIZE.to_string()));
        let final_page = archive_branch_page(source.clone(), LAB_ARCHIVE_PAGE_SIZE);
        let expected = final_page.select(final_page.items[0].cell_id, u64::MAX).unwrap();
        harness.dispatch(ShellMessage::CheckpointArchive { request, result: Ok(final_page) });
        harness.inject_key(KeyCode::Enter);
        assert_eq!(harness.model().command_counter, 0, "selection is not admission");
        assert!(harness.model_mut().drain_effects().next().is_none());
        assert_eq!(harness.model().branch_draft.as_ref().unwrap().intervention_delay_ticks, 0);
        harness.inject_key(KeyCode::Char('S'));
        harness.inject_key(KeyCode::Home);
        for digit in u64::MAX.to_string().chars() {
            harness.inject_key(KeyCode::Char(digit));
        }
        harness.inject_key(KeyCode::Enter);
        let choice = harness.capture_frame_str(120, 40);
        assert!(choice.contains("placement seed 18446744073709551615"));
        assert!(choice.contains("fresh evaluator state and a new body"));
        assert!(choice.contains("Historical body, age, energy and evaluator state are not restored."));
        assert!(choice.contains("unchanged control"));
        for _ in 0..2 {
            harness.inject_key(KeyCode::Down);
        }
        harness.inject_key(KeyCode::Char(']'));
        harness.inject_key(KeyCode::Enter);
        assert!(harness.model().branch_draft.is_some());
        assert_eq!(harness.model().command_counter, 0);
        harness.inject_key(KeyCode::Char('['));
        harness.inject_key(KeyCode::Enter);
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        let [ShellEffect::BranchCheckpoint {
            checkpoint_id, ticks, intervention_delay_ticks, intervention, archive, ..
        }] = effects.as_slice() else { panic!("expected one source-bound archived study"); };
        assert_eq!(checkpoint_id, &source.checkpoint_id);
        assert_eq!(*ticks, 1);
        assert_eq!(*intervention_delay_ticks, 0);
        assert_eq!(archive, &Some((source, expected)));
        assert_eq!(expected.source_checksum, expected_checksum);
        assert_eq!(intervention.as_ref(), Some(&crate::control::native_archive_intervention(expected)));
        assert!(harness.model().branch_request_pending);
    }

    #[test]
    fn terminal_archive_results_are_bound_to_request_source_page_and_valid_evidence() {
        for mismatch in 0..6 {
            let (mut harness, source) = archive_branch_harness();
            harness.inject_key(KeyCode::Char('A'));
            let (request, _, _) = take_archive_request(&mut harness);
            let mut page = archive_branch_page(source, 0);
            match mismatch {
                0 => page.checkpoint.tick += 1,
                1 => page.checkpoint.world_digest = "fedcba9876543210".into(),
                2 => page.offset += 1,
                3 => page.items.reverse(),
                4 => page.items[0].quality = f32::NAN,
                _ => page.population_headroom += 1,
            }
            harness.dispatch(ShellMessage::CheckpointArchive { request, result: Ok(page) });
            assert!(harness.model().branch_draft.as_ref().unwrap().archive.is_none());
            harness.inject_key(KeyCode::Enter);
            assert!(harness.model().branch_draft.as_ref().unwrap().archive_visible);
            assert!(harness.model_mut().drain_effects().next().is_none());
            assert!(harness.model().receipts.is_empty());
        }

        let (mut harness, source) = archive_branch_harness();
        harness.inject_key(KeyCode::Char('A'));
        let (old, _, _) = take_archive_request(&mut harness);
        harness.inject_key(KeyCode::Char('X'));
        harness.inject_key(KeyCode::Char('N'));
        harness.inject_key(KeyCode::Char('A'));
        let (current, _, _) = take_archive_request(&mut harness);
        assert!(current > old);
        harness.dispatch(ShellMessage::CheckpointArchive {
            request: old, result: Ok(archive_branch_page(source.clone(), 0)),
        });
        assert!(harness.model().branch_draft.as_ref().unwrap().archive.is_none());
        assert_eq!(harness.model().branch_draft.as_ref().unwrap().archive_request, Some((current, 0)));
        harness.dispatch(ShellMessage::CheckpointArchive {
            request: current, result: Ok(archive_branch_page(source, 0)),
        });
        assert!(harness.model().branch_draft.as_ref().unwrap().archive.is_some());
        harness.inject_key(KeyCode::Char(']'));
        let (next, _, _) = take_archive_request(&mut harness);
        harness.inject_key(KeyCode::Escape);
        harness.dispatch(ShellMessage::CheckpointArchive {
            request: next, result: Err("late cancelled read".into()),
        });
        assert!(!harness.model().status_message.as_deref().unwrap().contains("late cancelled read"));
        assert!(harness.model().receipts.is_empty());
    }

    #[test]
    fn terminal_archive_unavailable_sources_and_invalid_seed_never_submit_science() {
        use scriptbots_runtime::lab_workflows::LabArchiveAvailability;
        for availability in [
            LabArchiveAvailability::RawCheckpoint,
            LabArchiveAvailability::Disabled,
            LabArchiveAvailability::Empty,
            LabArchiveAvailability::PopulationLimit,
        ] {
            let (mut harness, source) = archive_branch_harness();
            let mut page = archive_branch_page(source, 0);
            page.availability = availability;
            match availability {
                LabArchiveAvailability::RawCheckpoint | LabArchiveAvailability::Disabled => {
                    page.archive = None;
                    page.items.clear();
                    page.next_cursor = None;
                }
                LabArchiveAvailability::Empty => {
                    page.archive.as_mut().unwrap().occupied_cells = 0;
                    page.items.clear();
                    page.next_cursor = None;
                }
                LabArchiveAvailability::PopulationLimit => {
                    page.checkpoint.agent_count =
                        usize::try_from(crate::branch_study::MAX_STUDY_POPULATION).unwrap();
                    page.population_headroom = 0;
                }
                LabArchiveAvailability::Available => unreachable!(),
            }
            harness.model_mut().branch_draft.as_mut().unwrap().saved_source =
                Some(page.checkpoint.clone());
            harness.inject_key(KeyCode::Char('A'));
            let (request, _, _) = take_archive_request(&mut harness);
            harness.dispatch(ShellMessage::CheckpointArchive { request, result: Ok(page) });
            assert!(harness.model().branch_draft.as_ref().unwrap().archive.is_some());
            harness.inject_key(KeyCode::Enter);
            assert!(harness.model().branch_draft.as_ref().unwrap().archive_visible);
            assert_eq!(harness.model().command_counter, 0);
            assert!(harness.model().receipts.is_empty());
        }

        let (mut harness, source) = archive_branch_harness();
        harness.inject_key(KeyCode::Char('A'));
        let (request, _, _) = take_archive_request(&mut harness);
        harness.dispatch(ShellMessage::CheckpointArchive {
            request, result: Ok(archive_branch_page(source, 0)),
        });
        harness.inject_key(KeyCode::Enter);
        harness.inject_key(KeyCode::Char('S'));
        harness.inject_key(KeyCode::Home);
        for digit in "184467440737095516150".chars() {
            harness.inject_key(KeyCode::Char(digit));
        }
        harness.inject_key(KeyCode::Enter);
        assert!(harness.model().branch_draft.as_ref().unwrap().archive_seed_text.is_some());
        assert_eq!(harness.model().command_counter, 0);
        harness.inject_key(KeyCode::Home);
        for digit in "137".chars() {
            harness.inject_key(KeyCode::Char(digit));
        }
        harness.inject_key(KeyCode::Enter);
        let draft = harness.model().branch_draft.as_ref().unwrap();
        assert!(draft.archive_seed_text.is_none());
        let BranchTreatment::ArchiveElite(selection) = draft.treatment else {
            panic!("selected archived material must be retained through seed editing");
        };
        assert_eq!(selection.placement_seed, 137);
        assert!(harness.model_mut().drain_effects().next().is_none());
        for (width, height) in [(0, 0), (1, 1), (80, 24)] {
            let _ = harness.capture_frame_str(width, height);
        }
    }

    #[test]
    fn checkpoint_branch_draft_cancellation_never_spends_a_request_or_creates_work() {
        let mut harness = checkpoint_branch_harness();
        for key in [
            KeyCode::Escape,
            KeyCode::Char('x'),
            KeyCode::Char('X'),
            KeyCode::Char('q'),
            KeyCode::Char('Q'),
        ] {
            harness.inject_key(KeyCode::Char('N'));
            assert!(
                harness
                    .capture_frame_str(80, 24)
                    .contains("CHECKPOINT BRANCH STUDY")
            );
            harness.inject_key(KeyCode::Right);
            harness.inject_key(KeyCode::Up);
            harness.inject_key(key);
            assert!(harness.model().branch_draft.is_none());
            assert_eq!(harness.model().command_counter, 0);
            assert!(harness.model().receipts.is_empty());
            assert!(!harness.model().branch_request_pending);
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
            assert!(
                harness.is_running(),
                "dismissing a draft must keep the live UI open"
            );
        }
        harness.inject_key(KeyCode::Char('n'));
        harness.dispatch(ShellMessage::Navigate(ShellRoute::Experiments));
        assert!(harness.model().branch_draft.is_none());
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        assert!(harness.model().receipts.is_empty());
    }

    #[test]
    fn checkpoint_branch_delay_is_presented_and_invalid_timing_never_spends_an_identity() {
        let mut harness = checkpoint_branch_harness();
        harness.inject_key(KeyCode::Char('n'));
        harness.inject_key(KeyCode::Char('}'));
        harness.inject_key(KeyCode::Enter);
        assert!(harness.model().branch_draft.is_some());
        assert_eq!(harness.model().command_counter, 0);
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        assert!(
            harness
                .capture_frame_str(120, 24)
                .contains("Choose a treatment")
        );

        harness.inject_key(KeyCode::Right);
        harness.inject_key(KeyCode::Down);
        harness.inject_key(KeyCode::Enter);
        let draft = harness.model().branch_draft.as_ref().unwrap();
        assert_eq!(draft.source_tick, 12);
        assert_eq!(draft.ticks, 120);
        assert_eq!(draft.intervention_delay_ticks, 120);
        assert_eq!(harness.model().command_counter, 0);
        assert!(harness.model().receipts.is_empty());
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        let frame = harness.capture_frame_str(120, 24);
        assert!(frame.contains("at saved-world tick 132"));
        assert!(frame.contains("delay must be shorter"));

        // Keep the chosen horizon/source and explicitly move treatment to the
        // last boundary that still has an observed scientific transition.
        harness.inject_key(KeyCode::Char('['));
        assert!(
            harness
                .capture_frame_str(120, 24)
                .contains("at saved-world tick 131")
        );
        harness.inject_key(KeyCode::Enter);
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        let [
            ShellEffect::BranchCheckpoint {
                checkpoint_id,
                ticks,
                intervention_delay_ticks,
                intervention,
                ..
            },
        ] = effects.as_slice()
        else {
            panic!("one frozen branch request expected: {effects:?}");
        };
        assert_eq!(checkpoint_id, "saved-source");
        assert_eq!(*ticks, 120);
        assert_eq!(*intervention_delay_ticks, 119);
        assert!(matches!(
            intervention,
            Some(crate::branch_study::StudyIntervention::Drought {
                duration_ticks: 1,
                ..
            })
        ));
        assert_eq!(harness.model().command_counter, 1);
        assert!(harness.model().branch_request_pending);
    }

    #[test]
    fn checkpoint_branch_messages_reject_invalid_delays_before_receipts_or_effects() {
        for (ticks, delay, intervention) in [
            (0, 0, None),
            (3, 1, None),
            (
                3,
                3,
                Some(crate::branch_study::StudyIntervention::ClosedWorld { closed: true }),
            ),
            (
                3,
                u64::MAX,
                Some(crate::branch_study::StudyIntervention::ClosedWorld { closed: true }),
            ),
        ] {
            let mut harness = checkpoint_branch_harness();
            harness.dispatch(ShellMessage::BranchCheckpoint {
                checkpoint_id: "saved-source".into(),
                branch_name: "invalid-timing".into(),
                ticks,
                intervention,
                intervention_delay_ticks: delay,
                archive: None,
            });
            assert_eq!(harness.model().command_counter, 0);
            assert!(harness.model().receipts.is_empty());
            assert!(!harness.model().branch_request_pending);
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
        }
    }

    #[test]
    fn checkpoint_branch_draft_bounds_choices_and_retains_pending_intent_until_observation() {
        use crate::branch_study::{CooperationParams, StudyIntervention};
        use crate::control::MAX_CHECKPOINT_BRANCH_TICKS;
        for (steps_right, expected) in [
            (0, None),
            (
                1,
                Some(StudyIntervention::Drought {
                    region: None,
                    duration_ticks: 1,
                    growth_scale: 0.0,
                }),
            ),
            (
                2,
                Some(StudyIntervention::ResourceShock {
                    region: None,
                    bloom_amount: 0.5,
                    scorch: 0.0,
                }),
            ),
            (3, Some(StudyIntervention::ClosedWorld { closed: true })),
            (
                4,
                Some(StudyIntervention::TemperatureShift {
                    discomfort_rate: 0.01,
                    comfort_band: 0.1,
                }),
            ),
            (
                5,
                Some(StudyIntervention::Cooperation(CooperationParams {
                    food_sharing_rate: 0.9,
                    food_transfer_rate: 0.5,
                    food_sharing_distance: 40.0,
                    reproduction_partner_chance: None,
                })),
            ),
        ] {
            let mut harness = checkpoint_branch_harness();
            harness.inject_key(KeyCode::Char('n'));
            // Exercise both ends through real draft input, including saturation.
            for _ in 0..(MAX_CHECKPOINT_BRANCH_TICKS / 120 + 2) {
                harness.inject_key(KeyCode::Up);
            }
            assert_eq!(
                harness.model().branch_draft.as_ref().unwrap().ticks,
                MAX_CHECKPOINT_BRANCH_TICKS
            );
            for _ in 0..(MAX_CHECKPOINT_BRANCH_TICKS / 120 + 2) {
                harness.inject_key(KeyCode::Down);
            }
            assert_eq!(harness.model().branch_draft.as_ref().unwrap().ticks, 1);
            // Left then Right must restore the original choice before selecting it.
            harness.inject_key(KeyCode::Left);
            harness.inject_key(KeyCode::Right);
            for _ in 0..steps_right {
                harness.inject_key(KeyCode::Right);
            }
            assert!(harness.model().receipts.is_empty());
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
            harness.inject_key(KeyCode::Enter);
            let effects: Vec<_> = harness.model_mut().drain_effects().collect();
            let [
                ShellEffect::BranchCheckpoint {
                    request_id,
                    checkpoint_id,
                    ticks,
                    intervention,
                    ..
                },
            ] = effects.as_slice()
            else {
                panic!("one branch intent: {effects:?}");
            };
            assert_eq!(request_id, "branch-request-1");
            assert_eq!(checkpoint_id, "saved-source");
            assert_eq!(*ticks, 1);
            assert_eq!(intervention, &expected);
            assert!(harness.model().branch_request_pending);
            assert!(harness.model().checkpoint_branch.is_none());
            assert_eq!(
                harness.model().latest_receipt().unwrap().status,
                ReceiptStatusKind::Pending
            );
            harness.dispatch(ShellMessage::ConfigureCheckpointBranch);
            assert!(harness.model().branch_draft.is_none());
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
            harness.dispatch(ShellMessage::Navigate(ShellRoute::Experiments));
            harness.dispatch(ShellMessage::Navigate(ShellRoute::Replay));
            harness.dispatch(ShellMessage::CancelActiveQuery);
            assert!(matches!(
                harness
                    .model_mut()
                    .drain_effects()
                    .collect::<Vec<_>>()
                    .as_slice(),
                [ShellEffect::CancelCheckpointBranch]
            ));
            assert!(
                harness.model().branch_request_pending,
                "requesting cancellation does not fabricate an observed stop"
            );
            assert_eq!(harness.model().receipts.len(), 1);
            assert_eq!(
                harness.model().latest_receipt().unwrap().status,
                ReceiptStatusKind::Pending
            );
        }
    }

    #[test]
    fn checkpoint_branch_thermal_and_cooperation_presets_disclose_and_freeze_delayed_inputs() {
        use crate::branch_study::{CooperationParams, StudyIntervention};
        for (steps_right, expected, disclosures) in [
            (
                4,
                StudyIntervention::TemperatureShift {
                    discomfort_rate: 0.01,
                    comfort_band: 0.1,
                },
                vec![
                    "Temperature discomfort + control",
                    "health/energy discomfort multiplier 0.01 and comfort band 0.1",
                    "Saved temperature field, gradient and exponent stay in use",
                ],
            ),
            (
                5,
                StudyIntervention::Cooperation(CooperationParams {
                    food_sharing_rate: 0.9,
                    food_transfer_rate: 0.5,
                    food_sharing_distance: 40.0,
                    reproduction_partner_chance: None,
                }),
                vec![
                    "Cooperation (sharing limits) + control",
                    "max transfer 0.5 energy and donor fraction 0.9 per recipient",
                    "current donor energy, recipient capacity and giving intent >0.5",
                    "distance 40 world units, capped by saved sharing radius",
                    "Keeps the saved crossover partner chance",
                ],
            ),
        ] {
            let mut harness = checkpoint_branch_harness();
            let live_tick = harness.model().tick;
            harness.inject_key(KeyCode::Char('n'));
            for _ in 0..steps_right {
                harness.inject_key(KeyCode::Right);
            }
            harness.inject_key(KeyCode::Down);
            harness.inject_key(KeyCode::Char('}'));
            harness.inject_key(KeyCode::Enter);
            assert_eq!(harness.model().command_counter, 0);
            assert!(harness.model().branch_draft.is_some());
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
            harness.inject_key(KeyCode::Char('['));
            let frame = harness.capture_frame_str(80, 24);
            for disclosure in disclosures {
                assert!(
                    frame.contains(disclosure),
                    "missing visible preset detail: {disclosure}"
                );
            }
            assert!(frame.contains("Apply after 119 ticks, at saved-world tick 131"));
            assert!(frame.contains("Enter: start"));
            assert!(frame.contains("one source is not independent replication"));
            assert_eq!(harness.model().tick, live_tick);
            assert!(harness.model().receipts.is_empty());
            harness.inject_key(KeyCode::Enter);
            let effects: Vec<_> = harness.model_mut().drain_effects().collect();
            let [
                ShellEffect::BranchCheckpoint {
                    request_id,
                    checkpoint_id,
                    branch_name,
                    ticks,
                    intervention_delay_ticks,
                    intervention,
                    archive,
                },
            ] = effects.as_slice()
            else {
                panic!("expected one frozen scientific request: {effects:?}");
            };
            assert_eq!(request_id, "branch-request-1");
            assert_eq!(checkpoint_id, "saved-source");
            assert_eq!(branch_name, "branch-rev-0");
            assert_eq!(*ticks, 120);
            assert_eq!(*intervention_delay_ticks, 119);
            assert_eq!(intervention.as_ref(), Some(&expected));
            assert!(archive.is_none());
            assert_eq!(harness.model().tick, live_tick);
            assert!(harness.model().branch_request_pending);
            assert!(harness.model().branch_draft.is_none());
        }

        // Both navigation directions visit all six choices and wrap to the same source draft.
        let mut harness = checkpoint_branch_harness();
        harness.inject_key(KeyCode::Char('n'));
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..6 {
            let draft = harness.model().branch_draft.as_ref().unwrap();
            assert_eq!(draft.checkpoint_id, "saved-source");
            seen.insert(draft.treatment.label());
            harness.inject_key(KeyCode::Right);
        }
        assert_eq!(seen.len(), 6);
        assert_eq!(
            harness.model().branch_draft.as_ref().unwrap().treatment,
            BranchTreatment::Unchanged
        );
        for _ in 0..6 {
            harness.inject_key(KeyCode::Left);
        }
        assert_eq!(
            harness.model().branch_draft.as_ref().unwrap().treatment,
            BranchTreatment::Unchanged
        );
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        assert_eq!(harness.model().command_counter, 0);
    }

    #[test]
    fn checkpoint_branch_queue_refusal_preserves_the_original_requests_and_identity() {
        let mut harness = checkpoint_branch_harness();
        for _ in 0..MAX_PENDING_EFFECTS {
            harness.dispatch(ShellMessage::SubmitCommand(ControlCommand::Step));
        }
        harness.inject_key(KeyCode::Char('n'));
        harness.inject_key(KeyCode::Enter);
        assert!(!harness.model().branch_request_pending);
        assert!(harness.model().receipts.is_empty());
        assert_eq!(harness.model().command_counter, 0);
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert_eq!(effects.len(), MAX_PENDING_EFFECTS);
        assert!(
            effects
                .iter()
                .all(|effect| matches!(effect, ShellEffect::SubmitCommand(ControlCommand::Step)))
        );
        assert!(
            harness
                .model()
                .status_message
                .as_deref()
                .unwrap()
                .contains("queue is full")
        );
    }

    fn observed_comparison_fixture(effect: f64, p_value: f64) -> ExperimentComparisonSummary {
        ExperimentComparisonSummary {
            experiment_id: "exp-darwin-01".into(),
            baseline_variant: "arm-mlp".into(),
            challenger_variant: "arm-dwraon".into(),
            metric: "alive_agents".into(),
            endpoint_tick: 1000,
            matched_seeds: vec![1001, 1002, 1003],
            mean_difference: 5.0,
            ci_95: Some(if p_value < 0.05 {
                (2.0, 8.0)
            } else {
                (-2.0, 12.0)
            }),
            standardized_effect: Some(effect),
            p_value: Some(p_value),
            adjusted_p_value: Some(p_value),
            significant: Some(p_value < 0.05),
            descriptive_only: false,
            underpowered_reason: None,
            undefined_effect_reason: None,
            plan_digest: "fixture-plan".into(),
            status_generation: 1,
        }
    }

    #[test]
    fn experiment_comparison_selects_distinct_variants_and_supports_a_pinned_baseline() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.dispatch(ShellMessage::Navigate(ShellRoute::Experiments));
        let arms = ["baseline", "baseline", "treatment", "treatment", "third"]
            .into_iter()
            .enumerate()
            .map(|(index, variant)| ExperimentArmView {
                variant_id: variant.into(),
                brain_family: "mlp".into(),
                seed: index as u64,
                current_tick: Some(10),
                target_ticks: 10,
                mean_fitness: None,
                uncertainty_ci_95: None,
                digest: format!("fixture-{index}"),
            })
            .collect();
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            ExperimentsViewData {
                experiment_id: "distinct-variants".into(),
                plan_digest: "fixture-plan".into(),
                status_generation: 1,
                batch_status: "completed".into(),
                active_arms: arms,
                ..ExperimentsViewData::default()
            },
        )));
        harness.inject_key(KeyCode::Char('c'));
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(effects.as_slice(),
            [ShellEffect::CompareExperiments { experiment_id, baseline, challenger, metric: LabMetric::AliveAgents, .. }]
                if experiment_id == "distinct-variants" && baseline == "baseline" && challenger == "treatment"));

        harness.inject_key(KeyCode::Enter);
        assert_eq!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .comparison_baseline
                .as_deref(),
            Some("baseline")
        );
        harness.inject_key(KeyCode::Down);
        harness.inject_key(KeyCode::Char('c'));
        assert_eq!(
            harness.model_mut().drain_effects().count(),
            0,
            "a second seed from the pinned variant is not a different treatment"
        );
        for _ in 0..3 {
            harness.inject_key(KeyCode::Down);
        }
        harness.inject_key(KeyCode::Char('c'));
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(effects.as_slice(),
            [ShellEffect::CompareExperiments { baseline, challenger, .. }]
                if baseline == "baseline" && challenger == "third"));
        harness.dispatch(ShellMessage::CompareExperiments {
            baseline: "baseline".into(),
            challenger: "missing-variant".into(),
        });
        assert_eq!(harness.model_mut().drain_effects().count(), 0);

        let mut data = harness.model().science.experiments.data().unwrap().clone();
        data.comparison_summary = Some(ExperimentComparisonSummary {
            experiment_id: data.experiment_id.clone(),
            baseline_variant: "baseline".into(),
            challenger_variant: "third".into(),
            metric: "alive_agents".into(),
            endpoint_tick: 10,
            matched_seeds: vec![42],
            mean_difference: 0.0,
            ci_95: None,
            standardized_effect: None,
            p_value: None,
            adjusted_p_value: None,
            significant: None,
            descriptive_only: true,
            underpowered_reason: Some("One matched seed cannot support inference".into()),
            undefined_effect_reason: Some("Paired variance is unavailable".into()),
            plan_digest: "fixture-plan".into(),
            status_generation: 1,
        });
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            data,
        )));
        let frame = harness.capture_frame_str(100, 24);
        assert!(frame.contains("paired n=1"));
        assert!(frame.contains("Descriptive only; no significance claim"));
        assert!(frame.contains("Paired variance is unavailable"));
        assert!(!frame.contains("Hedges' g"));
        assert!(!frame.contains("Paired p: 0.0000"));
    }

    #[test]
    fn experiment_endpoint_keys_route_every_shared_metric_and_clear_previous_evidence() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.dispatch(ShellMessage::Navigate(ShellRoute::Experiments));
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            ExperimentsViewData {
                experiment_id: "exp-darwin-01".into(),
                plan_digest: "fixture-plan".into(),
                status_generation: 1,
                active_arms: ["arm-mlp", "arm-dwraon"]
                    .into_iter()
                    .map(|variant| ExperimentArmView {
                        variant_id: variant.into(),
                        brain_family: "mlp.baseline".into(),
                        seed: 42,
                        current_tick: Some(1000),
                        target_ticks: 1000,
                        mean_fitness: None,
                        uncertainty_ci_95: None,
                        digest: format!("fixture-{variant}"),
                    })
                    .collect(),
                ..ExperimentsViewData::default()
            },
        )));
        for expected in LabMetric::ALL {
            let data = harness.model().science.experiments.data().unwrap();
            assert_eq!(data.comparison_metric, expected);
            assert!(data.comparison_summary.is_none());
            let encoded = serde_json::to_value(data).unwrap();
            assert_eq!(encoded["comparison_metric"], expected.key());
            assert_eq!(
                serde_json::from_value::<ExperimentsViewData>(encoded).unwrap(),
                *data
            );
            let mut observed = data.clone();
            let mut comparison = observed_comparison_fixture(0.5, 0.1);
            comparison.metric = expected.key().into();
            observed.comparison_summary = Some(comparison);
            harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
                observed,
            )));
            let frame = harness.capture_frame_str(120, 28);
            assert!(frame.contains(&format!(
                "[ / ] endpoint: {} ({})",
                expected.label(),
                expected.unit()
            )));
            assert!(frame.contains(&format!(
                "{} ({}) at tick 1000: paired n=3",
                expected.label(),
                expected.unit()
            )));
            if matches!(expected, LabMetric::MeanAge | LabMetric::MaxAge) {
                assert!(frame.contains("age increments"));
                assert!(!frame.contains("age (ticks)"));
            }
            harness.inject_key(KeyCode::Char('c'));
            let effects: Vec<_> = harness.model_mut().drain_effects().collect();
            assert!(matches!(effects.as_slice(),
                [ShellEffect::CompareExperiments { metric, plan_digest, status_generation: 1, .. }]
                if *metric == expected && plan_digest == "fixture-plan"));
            harness.inject_key(KeyCode::Char(']'));
            assert_eq!(harness.model_mut().drain_effects().count(), 0);
            assert!(
                harness
                    .model()
                    .science
                    .experiments
                    .data()
                    .unwrap()
                    .comparison_summary
                    .is_none()
            );
        }
        assert_eq!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .comparison_metric,
            LabMetric::AliveAgents
        );
        harness.inject_key(KeyCode::Char('['));
        assert_eq!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .comparison_metric,
            LabMetric::TotalFood
        );

        let mut mismatched = harness.model().science.experiments.data().unwrap().clone();
        mismatched.comparison_summary = Some(observed_comparison_fixture(0.5, 0.1));
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            mismatched,
        )));
        let frame = harness.capture_frame_str(120, 28);
        assert!(frame.contains("Total food (food energy units)"));
        assert!(
            !frame.contains("paired n="),
            "a previous endpoint cannot be relabelled as food"
        );

        let mut wrong_source = harness.model().science.experiments.data().unwrap().clone();
        wrong_source.comparison_summary.as_mut().unwrap().metric = "total_food".into();
        wrong_source.status_generation += 1;
        assert!(wrong_source.current_comparison().is_none());
        wrong_source.status_generation -= 1;
        wrong_source.plan_digest = "different-plan".into();
        assert!(wrong_source.current_comparison().is_none());
        let mut encoded = serde_json::to_value(wrong_source).unwrap();
        encoded["comparison_metric"] = serde_json::json!("invented_fitness");
        assert!(serde_json::from_value::<ExperimentsViewData>(encoded).is_err());
    }

    #[test]
    fn test_frankentui_model_route_navigation_and_receipts() {
        let mut model = FrankenTuiModel::new();
        assert_eq!(model.route, ShellRoute::Dashboard);

        model.update(ShellMessage::Navigate(ShellRoute::WorldCanvas));
        assert_eq!(model.route, ShellRoute::WorldCanvas);
        assert_eq!(model.previous_route, Some(ShellRoute::Dashboard));

        model.update(ShellMessage::ToggleHelp);
        assert!(model.help_visible);

        let receipt = CommandReceiptEntry {
            command_id: "cmd-1".into(),
            action: "Step".into(),
            status: ReceiptStatusKind::Durable,
            journal_state: Some(JournalState::Durable),
            control_revision: 1,
            scientific_revision: 10,
            timestamp_tick: 5,
        };

        model.update(ShellMessage::CommandReceipt(receipt));
        assert_eq!(model.receipts.len(), 1);
        assert_eq!(model.receipts[0].command_id, "cmd-1");
        assert_eq!(model.receipts[0].status, ReceiptStatusKind::Durable);
    }

    #[test]
    fn test_mutating_action_transitions_through_receipt_states() {
        let mut model = FrankenTuiModel::new();
        // 1. Queue intent without inventing a host command identity or stepping.
        model.update(ShellMessage::SubmitCommand(ControlCommand::Step));
        assert!(model.receipts.is_empty());
        let effects: Vec<_> = model.drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::SubmitCommand(ControlCommand::Step)]
        ));
        assert_eq!(
            model.tick, 0,
            "SubmitCommand must not optimistically advance ticks"
        );

        // 2. Adapter supplies the actual host identity and admission receipt.
        let mut admitted = CommandReceiptEntry::new(
            CommandId::new(17).to_string(),
            "Step",
            ReceiptStatusKind::Admitted,
        );
        admitted.journal_state = Some(JournalState::Pending);
        admitted.control_revision = 1;
        model.update(ShellMessage::CommandReceipt(admitted));
        assert_eq!(model.receipts[0].status, ReceiptStatusKind::Admitted);

        // 3. Application receipt from host
        let mut applied = model.receipts[0].clone();
        applied.status = ReceiptStatusKind::Applied;
        applied.scientific_revision = 1;
        applied.timestamp_tick = 1;
        model.update(ShellMessage::CommandReceipt(applied));
        assert_eq!(model.receipts[0].status, ReceiptStatusKind::Applied);
        assert!(
            model.paused,
            "Step must transition paused flag to true upon application"
        );

        // 4. Durability receipt from storage worker
        let mut durable = model.receipts[0].clone();
        durable.status = ReceiptStatusKind::Durable;
        durable.journal_state = Some(JournalState::Durable);
        model.update(ShellMessage::CommandReceipt(durable));
        assert_eq!(model.receipts[0].status, ReceiptStatusKind::Durable);
        assert!(model.receipts[0].is_terminal());
    }

    #[test]
    fn test_rejected_receipt_and_stale_revision_recovery() {
        let mut model = FrankenTuiModel::new();
        // Submit command
        model.update(ShellMessage::SubmitCommand(ControlCommand::Resume));
        assert!(model.receipts.is_empty());
        let cmd_id = CommandId::new(18).to_string();

        // Host rejects due to stale revision
        model.update(ShellMessage::RecoverStaleRevision {
            command_id: cmd_id.clone(),
            observed: 42,
            expected: 40,
        });

        assert_eq!(model.control_revision, 42);
        assert!(model.has_stale_receipt());
        let receipt = model.receipt_for(&cmd_id).expect("receipt exists");
        assert_eq!(
            receipt.status,
            ReceiptStatusKind::StaleRevision {
                observed: 42,
                expected: 40,
            }
        );

        // Regular rejection
        let reject_receipt = CommandReceiptEntry {
            command_id: "cmd-reject".into(),
            action: "SpawnAgent".into(),
            status: ReceiptStatusKind::Rejected("capacity exceeded".into()),
            journal_state: Some(JournalState::Durable),
            control_revision: 42,
            scientific_revision: 10,
            timestamp_tick: 5,
        };
        model.update(ShellMessage::CommandReceipt(reject_receipt));
        assert!(model.has_rejected_receipt());
        assert!(model.status_message.as_ref().unwrap().contains("REJECTED"));
    }

    #[test]
    fn test_failed_receipt_state() {
        let mut model = FrankenTuiModel::new();
        let fail_receipt = CommandReceiptEntry {
            command_id: "cmd-fail".into(),
            action: "UpdateConfig".into(),
            status: ReceiptStatusKind::Failed("malformed config payload".into()),
            journal_state: Some(JournalState::Durable),
            control_revision: 1,
            scientific_revision: 1,
            timestamp_tick: 1,
        };
        model.update(ShellMessage::CommandReceipt(fail_receipt));
        assert!(model.has_failed_receipt());
        assert!(model.status_message.as_ref().unwrap().contains("FAILED"));
    }

    #[test]
    fn test_runtime_receipts_preserve_application_when_journal_is_durable() {
        use scriptbots_runtime::{
            AdmissionSequence, ApplicationFailure, AppliedCommand, ControlRevision, HostRevisions,
        };

        let cases = [
            (
                Some(AdmissionSequence::new(1)),
                ApplicationState::Applied(AppliedCommand {
                    tick: scriptbots_core::Tick(7),
                    revisions: HostRevisions::default(),
                }),
                ReceiptStatusKind::Durable,
                "[DURABLE]",
            ),
            (
                None,
                ApplicationState::Rejected(RejectionReason::Validation {
                    message: "invalid mutation rate".into(),
                }),
                ReceiptStatusKind::Rejected(
                    "Validation { message: \"invalid mutation rate\" }".into(),
                ),
                "[REJECTED]",
            ),
            (
                Some(AdmissionSequence::new(2)),
                ApplicationState::Failed(ApplicationFailure {
                    code: "apply_failed".into(),
                    message: "mutation failed".into(),
                }),
                ReceiptStatusKind::Failed(
                    "ApplicationFailure { code: \"apply_failed\", message: \"mutation failed\" }"
                        .into(),
                ),
                "[FAILED]",
            ),
            (
                Some(AdmissionSequence::new(3)),
                ApplicationState::Rejected(RejectionReason::ControlRevisionConflict {
                    expected: ControlRevision::new(5),
                    actual: ControlRevision::new(8),
                }),
                ReceiptStatusKind::StaleRevision {
                    expected: 5,
                    observed: 8,
                },
                "[STALE_REV]",
            ),
        ];
        for (index, (admission, application, expected, badge)) in cases.into_iter().enumerate() {
            let command_id = CommandId::new(index as u128 + 1);
            let runtime_status =
                CommandStatus::try_new(command_id, admission, application, JournalState::Durable)
                    .expect("valid two-axis runtime status");
            let receipt = CommandReceiptEntry::from_runtime_status(
                &command_id,
                "Resume",
                &runtime_status,
                7,
                8,
                7,
            );
            assert_eq!(receipt.status, expected);
            assert_eq!(receipt.journal_state, Some(JournalState::Durable));
            assert_eq!(receipt.badge(), badge);
            let mut harness = FrankenTuiSimulatorHarness::new();
            harness.init();
            harness.dispatch(ShellMessage::CommandReceipt(receipt));
            assert_eq!(harness.model().paused, index != 0);
            let frame = harness.capture_frame_str(100, 24);
            assert!(frame.contains(badge));
            assert!(frame.contains("Journal: durable"));
        }
    }

    #[test]
    fn test_runtime_receipt_revisions_follow_owner_application_boundary() {
        use scriptbots_runtime::{
            AdmissionSequence, AppliedCommand, ControlRevision, HostRevisions, ScientificRevision,
        };

        let command_id = CommandId::new(57);
        let admitted = CommandStatus::try_new(
            command_id,
            Some(AdmissionSequence::new(1)),
            ApplicationState::Admitted,
            JournalState::Pending,
        )
        .expect("valid admitted status");
        let receipt =
            CommandReceiptEntry::from_runtime_status(&command_id, "Step", &admitted, 40, 5, 40);
        assert_eq!(receipt.status, ReceiptStatusKind::Admitted);
        assert_eq!(receipt.timestamp_tick, 40);
        assert_eq!(receipt.control_revision, 5);
        assert_eq!(receipt.scientific_revision, 40);

        let mut model = FrankenTuiModel::new();
        model.update_from_snapshot(40, 0, 0, 0.0, 5, 40);
        model.update(ShellMessage::CommandReceipt(receipt));
        for (journal, expected) in [
            (JournalState::CommittedVolatile, ReceiptStatusKind::Applied),
            (JournalState::Durable, ReceiptStatusKind::Durable),
        ] {
            let applied = CommandStatus::try_new(
                command_id,
                Some(AdmissionSequence::new(1)),
                ApplicationState::Applied(AppliedCommand {
                    tick: scriptbots_core::Tick(41),
                    revisions: HostRevisions {
                        control: ControlRevision::new(8),
                        scientific: ScientificRevision::new(41),
                        ..HostRevisions::default()
                    },
                }),
                journal,
            )
            .expect("valid applied status");
            // The snapshot cache still precedes the owner's application boundary.
            let receipt =
                CommandReceiptEntry::from_runtime_status(&command_id, "Step", &applied, 40, 5, 40);
            assert_eq!(receipt.status, expected);
            assert_eq!(receipt.timestamp_tick, 41);
            assert_eq!(receipt.control_revision, 8);
            assert_eq!(receipt.scientific_revision, 41);
            model.update(ShellMessage::CommandReceipt(receipt));
            assert_eq!(model.receipts.len(), 1);
            assert_eq!(model.receipts[0].timestamp_tick, 41);
            assert_eq!(model.receipts[0].control_revision, 8);
            assert_eq!(model.receipts[0].scientific_revision, 41);
            assert_eq!(
                model.status_message,
                Some(format!("✓ OK: Command {command_id} applied (rev 8)"))
            );
            assert_eq!(model.tick, 40);
            assert_eq!(model.control_revision, 5);
            assert_eq!(model.scientific_revision, 40);
        }
    }

    #[test]
    fn test_effect_queue_is_bounded_and_drains_once_without_losing_admitted_intents() {
        let mut model = FrankenTuiModel::new();
        for _ in 0..MAX_PENDING_EFFECTS {
            model.update(ShellMessage::SubmitCommand(ControlCommand::Step));
        }
        model.update(ShellMessage::SubmitCommand(ControlCommand::Resume));
        assert!(
            model
                .status_message
                .as_deref()
                .unwrap()
                .contains("queue is full")
        );
        assert!(model.receipts.is_empty());
        let effects: Vec<_> = model.drain_effects().collect();
        assert_eq!(effects.len(), MAX_PENDING_EFFECTS);
        assert!(
            effects
                .iter()
                .all(|effect| matches!(effect, ShellEffect::SubmitCommand(ControlCommand::Step)))
        );
        assert_eq!(model.drain_effects().count(), 0);
        model.update(ShellMessage::SubmitCommand(ControlCommand::Resume));
        assert!(matches!(
            model.drain_effects().next(),
            Some(ShellEffect::SubmitCommand(ControlCommand::Resume))
        ));
    }

    #[test]
    fn diagnostics_displays_the_observed_storage_batch_frontiers() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();
        harness.dispatch(ShellMessage::SetDiagnosticsData(ScreenDataState::Data(
            DiagnosticsViewData::default(),
        )));
        harness.dispatch(ShellMessage::UpdateWatermarkStatus(WatermarkStatusData {
            storage_available: true,
            admitted_batch_id: Some(23),
            applied_batch_id: Some(22),
            durable_batch_id: Some(20),
            storage_error: None,
        }));
        harness.dispatch(ShellMessage::Navigate(ShellRoute::Diagnostics));
        let frame = harness.capture_frame_str(160, 36);
        assert!(frame.contains("[APPLY_PENDING]"));
        assert!(frame.contains("Adm batch#23 | Applied batch#22 | Durable batch#20"));
        assert!(!frame.contains("[DURABLE_SYNCED]"));
        assert!(frame.contains("Introspection Neutrality: not measured"));
    }

    #[test]
    fn test_snapshot_does_not_invent_chart_measurements_or_storage_watermarks() {
        let mut model = FrankenTuiModel::new();
        model.ingest_chart_sample(
            ChartSample {
                tick: 24,
                population: 10,
                avg_energy: 2.0,
                births: 3,
                deaths: 1,
            },
            24,
        );
        model.update(ShellMessage::UpdateWatermarkStatus(WatermarkStatusData {
            storage_available: true,
            admitted_batch_id: Some(23),
            applied_batch_id: Some(22),
            durable_batch_id: Some(20),
            storage_error: None,
        }));
        let chart = model.chart_data.clone();
        let watermarks = model.watermark_status.clone();
        model.update_from_snapshot(25, 1, 12, 40.0, 8, 25);
        assert_eq!(model.chart_data.samples, chart.samples);
        assert_eq!(
            model.chart_data.last_snapshot_tick,
            chart.last_snapshot_tick
        );
        assert_eq!(model.watermark_status, watermarks);
        assert_eq!(model.tick, 25);
        assert_eq!(model.food_energy, 40.0);
    }

    #[test]
    fn test_checkpoint_queue_refusal_and_request_exhaustion_create_no_artifact_or_receipt() {
        let mut model = FrankenTuiModel::new();
        for _ in 0..MAX_PENDING_EFFECTS {
            model.update(ShellMessage::SubmitCommand(ControlCommand::Step));
        }
        model.update(ShellMessage::CreateCheckpoint);
        assert!(model.receipts.is_empty());
        assert!(model.science.replay.is_empty());
        assert_eq!(model.command_counter, 0);
        assert_eq!(model.drain_effects().count(), MAX_PENDING_EFFECTS);
        model.command_counter = u64::MAX;
        model.update(ShellMessage::CreateCheckpoint);
        assert!(model.receipts.is_empty());
        assert!(model.science.replay.is_empty());
        assert_eq!(model.drain_effects().count(), 0);
        assert!(
            model
                .status_message
                .as_deref()
                .unwrap()
                .contains("request IDs exhausted")
        );
    }

    #[test]
    fn test_founder_lineage_selection_tracks_visible_rows_and_handles_empty_data() {
        let mut model = FrankenTuiModel::with_route(ShellRoute::Lineages);
        model.update(ShellMessage::SetLineagesData(ScreenDataState::Data(
            LineagesViewData {
                founder_rows: vec![
                    FounderLineageRow {
                        founder_uid: 1,
                        descendants_without_recorded_death: 3,
                        total_descendants: 4,
                        contribution_share: 0.6,
                    },
                    FounderLineageRow {
                        founder_uid: 2,
                        descendants_without_recorded_death: 2,
                        total_descendants: 2,
                        contribution_share: 0.4,
                    },
                ],
                ..LineagesViewData::default()
            },
        )));
        model.update(ShellMessage::SelectNextItem);
        assert_eq!(model.science.lineages.data().unwrap().selected_index, 1);
        model.update(ShellMessage::SelectNextItem);
        assert_eq!(model.science.lineages.data().unwrap().selected_index, 0);
        model.update(ShellMessage::SelectPreviousItem);
        assert_eq!(model.science.lineages.data().unwrap().selected_index, 1);
        model.update(ShellMessage::SetLineagesData(ScreenDataState::Data(
            LineagesViewData::default(),
        )));
        model.update(ShellMessage::SelectNextItem);
        model.update(ShellMessage::SelectPreviousItem);
        assert_eq!(model.science.lineages.data().unwrap().selected_index, 0);
    }

    #[test]
    fn test_common_receipt_strip_shows_both_axes_on_every_route() {
        // Injected model receipts exercise presentation; live host delivery is
        // verified separately by the adapter tests.
        for route in ShellRoute::all_screens() {
            let mut harness =
                FrankenTuiSimulatorHarness::with_model(FrankenTuiModel::with_route(*route));
            harness.init();
            let mut receipt = CommandReceiptEntry::new(
                CommandId::new(55).to_string(),
                "Step",
                ReceiptStatusKind::Pending,
            );
            harness.dispatch(ShellMessage::CommandReceipt(receipt.clone()));
            let frame = harness.capture_frame(100, 24);
            let row = buffer_row_text(frame, 2);
            assert!(
                row.contains("[PENDING] journal=unobserved"),
                "{route:?}: {row}"
            );
            assert!(row.contains("awaiting execution"));

            receipt.status = ReceiptStatusKind::Rejected("quota".into());
            receipt.journal_state = Some(JournalState::Durable);
            harness.dispatch(ShellMessage::CommandReceipt(receipt));
            let frame = harness.capture_frame(100, 24);
            let row = buffer_row_text(frame, 2);
            assert!(
                row.contains("[REJECTED] journal=durable"),
                "{route:?}: {row}"
            );
            assert!(row.contains("rejected: quota"));
            assert!(!row.contains("[DURABLE]"));
            assert_eq!(harness.model().receipts.len(), 1);
        }
    }

    #[test]
    fn test_receipt_summary_preserves_application_success_and_journal_failure_detail() {
        use scriptbots_runtime::{
            AdmissionSequence, AppliedCommand, HostRevisions, JournalFailure,
        };

        let command_id = CommandId::new(56);
        let status = CommandStatus::try_new(
            command_id,
            Some(AdmissionSequence::new(1)),
            ApplicationState::Applied(AppliedCommand {
                tick: scriptbots_core::Tick(7),
                revisions: HostRevisions::default(),
            }),
            JournalState::Failed(JournalFailure {
                code: "disk_full".into(),
                message: "journal write refused".into(),
            }),
        )
        .expect("application and journal failure are independent");
        let receipt =
            CommandReceiptEntry::from_runtime_status(&command_id, "Step", &status, 7, 0, 0);
        let mut model = FrankenTuiModel::new();
        assert_eq!(model.latest_receipt_summary(), None);
        model.record_receipt(receipt);
        let summary = model.latest_receipt_summary().unwrap();
        assert!(summary.contains("[APPLIED]"));
        assert!(summary.contains("journal=failed (disk_full: journal write refused)"));
        assert!(summary.contains("Step: applied"));
        assert!(summary.contains(&command_id.to_string()));
        assert!(!summary.contains("[FAILED]"));
    }

    #[test]
    fn test_print_to_frame_clips_long_input_and_out_of_bounds_coordinates() {
        let mut pool = ftui::render::grapheme_pool::GraphemePool::new();
        let mut frame = Frame::new(4, 2, &mut pool);
        print_to_frame(&mut frame, 0, 1, "keep");
        // A cast of the character index would wrap this final 'z' onto column zero.
        let mut text = "a".repeat(usize::from(u16::MAX) + 1);
        text.push('z');
        print_to_frame(&mut frame, 0, 0, &text);
        assert_eq!(buffer_row_text(&frame.buffer, 0), "aaaa");
        assert_eq!(buffer_row_text(&frame.buffer, 1), "keep");
        print_to_frame(&mut frame, u16::MAX, 0, &text);
        print_to_frame(&mut frame, 0, u16::MAX, &text);
        print_to_frame(&mut frame, 4, 1, "bad");
        assert_eq!(buffer_row_text(&frame.buffer, 0), "aaaa");
        assert_eq!(buffer_row_text(&frame.buffer, 1), "keep");
    }

    #[test]
    fn test_print_to_frame_preserves_wide_and_compound_graphemes_at_cell_boundaries() {
        let mut pool = ftui::render::grapheme_pool::GraphemePool::new();
        let mut frame = Frame::new(4, 3, &mut pool);
        print_to_frame(&mut frame, 0, 0, "界X");
        let head = frame.buffer.get(0, 0).unwrap();
        assert_eq!(head.content.width(), 2);
        assert_eq!(
            frame.pool.get(head.content.grapheme_id().unwrap()),
            Some("界")
        );
        assert!(frame.buffer.get(1, 0).unwrap().is_continuation());
        assert_eq!(frame.buffer.get(2, 0).unwrap().content.as_char(), Some('X'));
        print_to_frame(&mut frame, 3, 0, "界");
        assert!(frame.buffer.get(3, 0).unwrap().is_empty());

        print_to_frame(&mut frame, 1, 1, "👍🏽Z");
        let head = frame.buffer.get(1, 1).unwrap();
        assert_eq!(head.content.width(), 2);
        assert_eq!(
            frame.pool.get(head.content.grapheme_id().unwrap()),
            Some("👍🏽")
        );
        assert!(frame.buffer.get(2, 1).unwrap().is_continuation());
        assert_eq!(frame.buffer.get(3, 1).unwrap().content.as_char(), Some('Z'));

        print_to_frame(&mut frame, 3, 2, "👍🏽");
        assert!(frame.buffer.get(3, 2).unwrap().is_empty());
        print_to_frame(&mut frame, 2, 2, "e\u{301}!");
        let head = frame.buffer.get(2, 2).unwrap();
        assert_eq!(head.content.width(), 1);
        assert_eq!(
            frame.pool.get(head.content.grapheme_id().unwrap()),
            Some("e\u{301}")
        );
        assert_eq!(frame.buffer.get(3, 2).unwrap().content.as_char(), Some('!'));
    }

    #[test]
    fn test_print_to_frame_near_maximum_u16_width_never_wraps_to_row_start() {
        let mut pool = ftui::render::grapheme_pool::GraphemePool::new();
        let mut frame = Frame::new(u16::MAX, 1, &mut pool);
        print_to_frame(&mut frame, u16::MAX - 1, 0, "界");
        assert!(frame.buffer.get(u16::MAX - 1, 0).unwrap().is_empty());
        print_to_frame(&mut frame, u16::MAX - 1, 0, "ABC");
        assert_eq!(
            frame.buffer.get(u16::MAX - 1, 0).unwrap().content.as_char(),
            Some('A')
        );
        assert!(frame.buffer.get(0, 0).unwrap().is_empty());
    }

    #[test]
    fn test_program_simulator_event_and_time_injection() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // 1. Inject keyboard navigation event
        harness.inject_key(KeyCode::Char('w'));
        assert_eq!(harness.model().route, ShellRoute::WorldCanvas);

        harness.inject_key(KeyCode::Char('i'));
        assert_eq!(harness.model().route, ShellRoute::Inspector);

        harness.inject_key(KeyCode::Char('d'));
        assert_eq!(harness.model().route, ShellRoute::Dashboard);

        // 2. Inject help toggle
        harness.inject_key(KeyCode::Char('?'));
        assert!(harness.model().help_visible);
        harness.inject_key(KeyCode::Char('?'));
        assert!(!harness.model().help_visible);

        // 3. Inject time and tick
        harness.advance_time(Duration::from_millis(100));
        harness.tick();

        // 4. Capture rendered frame without live terminal
        let frame_str = harness.capture_frame_str(80, 24);
        assert!(frame_str.contains("ScriptBots Evolution Lab"));
        assert!(frame_str.contains("SIMULATION DASHBOARD"));
    }

    #[test]
    fn test_program_simulator_snapshot_and_capability_injection() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        harness.dispatch(ShellMessage::UpdateSnapshot {
            tick: 500,
            epoch: 2,
            agent_count: 150,
            food_energy: 342.5,
            control_revision: 7,
            scientific_revision: 500,
        });

        assert_eq!(harness.model().tick, 500);
        assert_eq!(harness.model().epoch, 2);
        assert_eq!(harness.model().agent_count, 150);

        harness.dispatch(ShellMessage::CapabilityChanged {
            reduced_color: true,
            reduced_motion: true,
        });
        assert!(harness.model().reduced_color);
        assert!(harness.model().reduced_motion);

        let frame_str = harness.capture_frame_str(80, 24);
        assert!(frame_str.contains("REDUCED CAPABILITY"));
        assert!(frame_str.contains("Tick: 500"));
        assert!(frame_str.contains("Pop: 150"));
    }

    #[test]
    fn test_program_simulator_error_and_shutdown_lifecycle() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // Inject runtime error via message
        harness.dispatch(ShellMessage::Error("simulated subscription fault".into()));
        assert_eq!(harness.model().errors.len(), 1);
        assert!(
            harness
                .model()
                .status_message
                .as_ref()
                .unwrap()
                .contains("simulated subscription fault")
        );

        // Inject quit message
        harness.dispatch(ShellMessage::Quit);
        assert!(!harness.is_running(), "Simulator must halt on quit command");
    }

    #[test]
    fn test_frame_state_assertions_for_normal_reduced_rejected_stale_failed() {
        // State 1: Normal State
        let mut h_normal = FrankenTuiSimulatorHarness::new();
        h_normal.init();
        h_normal.dispatch(ShellMessage::UpdateSnapshot {
            tick: 120,
            epoch: 1,
            agent_count: 85,
            food_energy: 1250.0,
            control_revision: 3,
            scientific_revision: 120,
        });
        h_normal.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: "cmd-1".into(),
            action: "Resume".into(),
            status: ReceiptStatusKind::Durable,
            journal_state: Some(JournalState::Durable),
            control_revision: 3,
            scientific_revision: 120,
            timestamp_tick: 120,
        }));
        let normal_frame = h_normal.capture_frame_str(80, 24);
        assert!(normal_frame.contains("[ScriptBots Evolution Lab]"));
        assert!(normal_frame.contains("SIMULATION DASHBOARD"));
        assert!(normal_frame.contains("[DURABLE]"));
        assert!(normal_frame.contains("✓ OK: Command cmd-1 applied"));

        // State 2: Reduced-Capability State
        let mut h_reduced = FrankenTuiSimulatorHarness::new();
        h_reduced.init();
        h_reduced.dispatch(ShellMessage::CapabilityChanged {
            reduced_color: true,
            reduced_motion: false,
        });
        let reduced_frame = h_reduced.capture_frame_str(80, 24);
        assert!(reduced_frame.contains("[REDUCED CAPABILITY]"));

        // State 3: Rejected Receipt State
        let mut h_rejected = FrankenTuiSimulatorHarness::new();
        h_rejected.init();
        h_rejected.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: "cmd-rej".into(),
            action: "SpawnAgent".into(),
            status: ReceiptStatusKind::Rejected("quota exceeded".into()),
            journal_state: Some(JournalState::Durable),
            control_revision: 3,
            scientific_revision: 120,
            timestamp_tick: 120,
        }));
        let rejected_frame = h_rejected.capture_frame_str(80, 24);
        assert!(rejected_frame.contains("[REJECTED]"));
        assert!(rejected_frame.contains("✗ REJECTED: Command cmd-rej rejected: quota exceeded"));

        // State 4: Stale-Revision State
        let mut h_stale = FrankenTuiSimulatorHarness::new();
        h_stale.init();
        h_stale.dispatch(ShellMessage::RecoverStaleRevision {
            command_id: "cmd-stale".into(),
            observed: 10,
            expected: 8,
        });
        let stale_frame = h_stale.capture_frame_str(80, 24);
        assert!(stale_frame.contains("[STALE_REV]"));
        assert!(stale_frame.contains("⚠ Reconciled stale revision for cmd-stale -> rev 10"));

        // State 5: Failed Receipt State
        let mut h_failed = FrankenTuiSimulatorHarness::new();
        h_failed.init();
        h_failed.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: "cmd-fail".into(),
            action: "SetSpeed".into(),
            status: ReceiptStatusKind::Failed("speed must be positive".into()),
            journal_state: Some(JournalState::Durable),
            control_revision: 3,
            scientific_revision: 120,
            timestamp_tick: 120,
        }));
        let failed_frame = h_failed.capture_frame_str(80, 24);
        assert!(failed_frame.contains("[FAILED]"));
        assert!(failed_frame.contains("✗ FAILED: Command cmd-fail failed: speed must be positive"));
    }

    #[test]
    fn test_terminal_raii_restoration_contract() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TestRestore {
            raw_disabled: Arc<AtomicBool>,
            alt_left: Arc<AtomicBool>,
            cursor_shown: Arc<AtomicBool>,
        }

        impl crate::terminal::TerminalRestore for TestRestore {
            fn disable_raw_mode(&mut self) {
                self.raw_disabled.store(true, Ordering::SeqCst);
            }
            fn leave_alternate_screen(&mut self) {
                self.alt_left.store(true, Ordering::SeqCst);
            }
            fn show_cursor(&mut self) {
                self.cursor_shown.store(true, Ordering::SeqCst);
            }
        }

        // Case 1: Normal clean exit
        let raw_disabled = Arc::new(AtomicBool::new(false));
        let alt_left = Arc::new(AtomicBool::new(false));
        let cursor_shown = Arc::new(AtomicBool::new(false));
        {
            let restore = TestRestore {
                raw_disabled: Arc::clone(&raw_disabled),
                alt_left: Arc::clone(&alt_left),
                cursor_shown: Arc::clone(&cursor_shown),
            };
            let mut guard =
                crate::terminal::TerminalModeGuard::begin_with(restore, || Ok(()), || Ok(()))
                    .unwrap();
            guard.mark_cursor_hidden();
        }
        assert!(
            raw_disabled.load(Ordering::SeqCst),
            "Raw mode must be disabled on drop"
        );
        assert!(
            alt_left.load(Ordering::SeqCst),
            "Alternate screen must be left on drop"
        );
        assert!(
            cursor_shown.load(Ordering::SeqCst),
            "Cursor must be restored on drop"
        );

        // Case 2: Panic unwinding restoration
        let raw_disabled_panic = Arc::new(AtomicBool::new(false));
        let alt_left_panic = Arc::new(AtomicBool::new(false));
        let cursor_shown_panic = Arc::new(AtomicBool::new(false));
        let _ = std::panic::catch_unwind(|| {
            let restore = TestRestore {
                raw_disabled: Arc::clone(&raw_disabled_panic),
                alt_left: Arc::clone(&alt_left_panic),
                cursor_shown: Arc::clone(&cursor_shown_panic),
            };
            let mut guard =
                crate::terminal::TerminalModeGuard::begin_with(restore, || Ok(()), || Ok(()))
                    .unwrap();
            guard.mark_cursor_hidden();
            // ubs:ignore[rust.ownership.panic-macro] — deliberate restoration-test panic.
            panic!("simulated terminal panic");
        });
        assert!(
            raw_disabled_panic.load(Ordering::SeqCst),
            "Raw mode must be disabled after panic unwind"
        );
        assert!(
            alt_left_panic.load(Ordering::SeqCst),
            "Alternate screen must be left after panic unwind"
        );
        assert!(
            cursor_shown_panic.load(Ordering::SeqCst),
            "Cursor must be shown after panic unwind"
        );
    }

    #[test]
    fn test_program_simulator_injected_command_receipts_and_palette() {
        // Injected model lifecycle coverage; this does not prove live host transmission.
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // 1. Initial snapshot state
        harness.dispatch(ShellMessage::UpdateSnapshot {
            tick: 100,
            epoch: 1,
            agent_count: 50,
            food_energy: 800.0,
            control_revision: 5,
            scientific_revision: 100,
        });
        assert_eq!(harness.model().tick, 100);

        // 2. Flow 1: Accepted, Applied, and Durable Mutating Control Flow
        harness.dispatch(ShellMessage::SubmitCommand(ControlCommand::Pause));
        assert!(harness.model().receipts.is_empty());
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::SubmitCommand(ControlCommand::Pause)]
        ));
        let cmd1_id = CommandId::new(19).to_string();

        // Host admission
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: cmd1_id.clone(),
            action: "Pause".into(),
            status: ReceiptStatusKind::Admitted,
            journal_state: Some(JournalState::Pending),
            control_revision: 5,
            scientific_revision: 100,
            timestamp_tick: 100,
        }));
        assert_eq!(
            harness.model().receipt_for(&cmd1_id).unwrap().status,
            ReceiptStatusKind::Admitted
        );

        // Host application
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: cmd1_id.clone(),
            action: "Pause".into(),
            status: ReceiptStatusKind::Applied,
            journal_state: Some(JournalState::Pending),
            control_revision: 5,
            scientific_revision: 100,
            timestamp_tick: 100,
        }));
        assert_eq!(
            harness.model().receipt_for(&cmd1_id).unwrap().status,
            ReceiptStatusKind::Applied
        );

        // Durable persistence
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: cmd1_id.clone(),
            action: "Pause".into(),
            status: ReceiptStatusKind::Durable,
            journal_state: Some(JournalState::Durable),
            control_revision: 5,
            scientific_revision: 100,
            timestamp_tick: 100,
        }));
        assert_eq!(
            harness.model().receipt_for(&cmd1_id).unwrap().status,
            ReceiptStatusKind::Durable
        );

        // 3. Flow 2: Rejected Control Flow (application boundary rejection)
        harness.dispatch(ShellMessage::SubmitCommand(ControlCommand::SpawnAgent {
            herbivore_tendency: 0.5,
        }));
        let cmd2_id = CommandId::new(20).to_string();
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::SubmitCommand(
                ControlCommand::SpawnAgent { .. }
            )]
        ));
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: cmd2_id.clone(),
            action: "SpawnAgent".into(),
            status: ReceiptStatusKind::Rejected("maximum population capacity reached".into()),
            journal_state: Some(JournalState::Durable),
            control_revision: 5,
            scientific_revision: 100,
            timestamp_tick: 100,
        }));
        assert!(harness.model().has_rejected_receipt());

        // 4. Flow 3: Stale Revision Recovery Flow
        harness.dispatch(ShellMessage::RecoverStaleRevision {
            command_id: "cmd-stale-flow".into(),
            observed: 12,
            expected: 5,
        });
        assert!(harness.model().has_stale_receipt());
        assert_eq!(
            harness
                .model()
                .receipt_for("cmd-stale-flow")
                .unwrap()
                .status,
            ReceiptStatusKind::StaleRevision {
                observed: 12,
                expected: 5,
            }
        );

        // 5. Flow 4: Queue-Failed Flow (ingress queue overload)
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry {
            command_id: "cmd-queue-fail".into(),
            action: "SetSpeed".into(),
            status: ReceiptStatusKind::Failed("HostClient queue full: depth 64 exceeded".into()),
            journal_state: None,
            control_revision: 5,
            scientific_revision: 100,
            timestamp_tick: 100,
        }));
        assert!(harness.model().has_failed_receipt());

        // 6. Capture rendered frame without live terminal and verify structured receipt presentation
        let frame_str = harness.capture_frame_str(80, 24);
        assert!(frame_str.contains("ScriptBots Evolution Lab"));
        assert!(frame_str.contains("COMMAND BUS RECEIPTS"));
        assert!(
            frame_str.contains("[DURABLE]"),
            "Must render Durable receipt badge"
        );
        assert!(
            frame_str.contains("[REJECTED]"),
            "Must render Rejected receipt badge"
        );
        assert!(
            frame_str.contains("[STALE_REV]"),
            "Must render StaleRevision receipt badge"
        );
        assert!(
            frame_str.contains("[FAILED]"),
            "Must render Failed receipt badge"
        );
    }

    #[test]
    fn test_science_screens_route_navigation_and_tab_ribbon() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // 1. Initial route is Dashboard
        assert_eq!(harness.model().route, ShellRoute::Dashboard);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[1]Dash*"));

        // 2. Navigation via mnemonic keys
        harness.inject_key(KeyCode::Char('l'));
        assert_eq!(harness.model().route, ShellRoute::Lineages);
        assert_eq!(harness.model().previous_route, Some(ShellRoute::Dashboard));
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[4]Lin*"));
        assert!(frame.contains("LINEAGES & PHYLOGENY LAB"));

        harness.inject_key(KeyCode::Char('b'));
        assert_eq!(harness.model().route, ShellRoute::BrainArena);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[5]Brain*"));
        assert!(frame.contains("BRAIN ARENA & EVALUATOR COHORTS"));

        harness.inject_key(KeyCode::Char('e'));
        assert_eq!(harness.model().route, ShellRoute::Experiments);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[6]Exp*"));
        assert!(frame.contains("MATCHED-SEED EXPERIMENTS & INTERVENTIONS"));

        harness.inject_key(KeyCode::Char('r'));
        assert_eq!(harness.model().route, ShellRoute::Replay);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[7]Repl*"));
        assert!(frame.contains("DETERMINISTIC REPLAY & FIRST-DIVERGENCE TRACKER"));

        harness.inject_key(KeyCode::Char('v'));
        assert_eq!(harness.model().route, ShellRoute::Environment);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[8]Env*"));
        assert!(frame.contains("ENVIRONMENT, HYDROLOGY & BIOME LAYERS"));

        harness.inject_key(KeyCode::Char('x'));
        assert_eq!(harness.model().route, ShellRoute::Diagnostics);
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("*[9]Diag*"));
        assert!(frame.contains("SYSTEM DIAGNOSTICS & PIPELINE HEALTH"));

        // 3. Navigation via number keys
        harness.inject_key(KeyCode::Char('1'));
        assert_eq!(harness.model().route, ShellRoute::Dashboard);

        harness.inject_key(KeyCode::Char('2'));
        assert_eq!(harness.model().route, ShellRoute::WorldCanvas);

        harness.inject_key(KeyCode::Char('3'));
        assert_eq!(harness.model().route, ShellRoute::Inspector);

        harness.inject_key(KeyCode::Char('4'));
        assert_eq!(harness.model().route, ShellRoute::Lineages);

        harness.inject_key(KeyCode::Char('5'));
        assert_eq!(harness.model().route, ShellRoute::BrainArena);

        harness.inject_key(KeyCode::Char('6'));
        assert_eq!(harness.model().route, ShellRoute::Experiments);

        harness.inject_key(KeyCode::Char('7'));
        assert_eq!(harness.model().route, ShellRoute::Replay);

        harness.inject_key(KeyCode::Char('8'));
        assert_eq!(harness.model().route, ShellRoute::Environment);

        harness.inject_key(KeyCode::Char('9'));
        assert_eq!(harness.model().route, ShellRoute::Diagnostics);

        // Help Overlay shows all navigation keys
        harness.inject_key(KeyCode::Char('?'));
        let frame = harness.capture_frame_str(80, 24);
        assert!(frame.contains("[4]/[L]  Lineages & Phylogeny screen"));
        assert!(frame.contains("[5]/[B]  Brain Arena & Cohorts screen"));
        assert!(frame.contains("[6]/[E]  Experiments & Interventions"));
        assert!(frame.contains("[7]/[R]  Replay & Checkpoints screen"));
        assert!(frame.contains("[8]/[V]  Environment & Biomes screen"));
        assert!(frame.contains("[9]/[X]  System Diagnostics screen"));
    }

    #[test]
    fn test_bounded_cancellable_queries_lifecycle() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // 1. Start query for Lineages screen
        harness.inject_key(KeyCode::Char('4'));
        assert_eq!(harness.model().route, ShellRoute::Lineages);

        harness.dispatch(ShellMessage::StartQuery {
            route: ShellRoute::Lineages,
            operation: "Phenotype clustering & speciation detection".into(),
        });

        assert!(harness.model().science.lineages.is_loading());
        if let ScreenDataState::Loading {
            query_id,
            operation,
        } = &harness.model().science.lineages
        {
            assert_eq!(*query_id, 1);
            assert!(operation.contains("Phenotype clustering"));
        } else {
            // ubs:ignore[rust.ownership.panic-macro] — test rejects the wrong query state.
            panic!("Expected Loading state");
        }

        let loading_frame = harness.capture_frame_str(80, 24);
        assert!(loading_frame.contains("[LOADING] Query #1: Phenotype clustering"));
        assert!(loading_frame.contains("Press [Esc] to cancel in-flight query"));

        // 2. Cancel query via Escape key
        harness.inject_key(KeyCode::Escape);
        assert!(harness.model().science.lineages.is_empty());
        if let ScreenDataState::Empty { message } = &harness.model().science.lineages {
            assert!(message.contains("Query 1 cancelled"));
        } else {
            // ubs:ignore[rust.ownership.panic-macro] — test requires query cancellation.
            panic!("Expected Empty state after cancellation");
        }

        let cancelled_frame = harness.capture_frame_str(80, 24);
        assert!(cancelled_frame.contains("[EMPTY]"));
        assert!(cancelled_frame.contains("Query 1 cancelled"));

        // 3. Error state query display
        harness.dispatch(ShellMessage::SetLineagesData(ScreenDataState::error(
            2,
            "SQLite lock timeout while reading ancestry DAG",
        )));
        assert!(harness.model().science.lineages.is_error());

        let error_frame = harness.capture_frame_str(80, 24);
        assert!(error_frame.contains("[ERROR] Query #2 failed: SQLite lock timeout"));
    }

    #[test]
    fn test_model_science_workflows_wait_for_observed_results() {
        // ProgramSimulator covers intent delivery and injected result presentation;
        // live artifact creation and scientific comparison need adapter verification.
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        harness.dispatch(ShellMessage::UpdateSnapshot {
            tick: 250,
            epoch: 3,
            agent_count: 120,
            food_energy: 1800.0,
            control_revision: 10,
            scientific_revision: 250,
        });

        // 1. A checkpoint intent has no artifact or durability before the callback.
        harness.inject_key(KeyCode::Char('k'));
        let request_id = "checkpoint-request-1";
        assert_eq!(
            harness.model().receipt_for(request_id).unwrap().action,
            "CreateCheckpoint"
        );
        assert_eq!(
            harness.model().receipt_for(request_id).unwrap().status,
            ReceiptStatusKind::Pending
        );
        assert_eq!(
            harness
                .model()
                .receipt_for(request_id)
                .unwrap()
                .journal_state,
            None
        );
        assert!(harness.model().science.replay.is_empty());
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::CreateCheckpoint { request_id }] if request_id == "checkpoint-request-1"
        ));

        // An observed adapter result supplies the actual artifact metadata.
        harness.dispatch(ShellMessage::SetReplayData(ScreenDataState::Data(
            ReplayViewData {
                checkpoints: vec![CheckpointViewEntry {
                    checkpoint_id: "observed-checkpoint".into(),
                    tick: 250,
                    agent_count: Some(120),
                    digest: Some("observed-world-digest".into()),
                    file_size_bytes: 12345,
                }],
                observed_live_tick: Some(250),
                first_divergence: None,
                selected_checkpoint_index: 0,
                export_receipt: None,
            },
        )));
        harness.dispatch(ShellMessage::CommandReceipt(CommandReceiptEntry::new(
            request_id,
            "CreateCheckpoint",
            ReceiptStatusKind::Applied,
        )));
        harness.inject_key(KeyCode::Char('7'));
        assert_eq!(harness.model().route, ShellRoute::Replay);
        let replay_frame = harness.capture_frame_str(80, 24);
        assert!(replay_frame.contains("observed-checkpoint"));
        assert!(replay_frame.contains("Observed live tick: 250"));

        // 2. Configure a saved-cut future before admitting work or adding a receipt.
        harness.inject_key(KeyCode::Char('n'));
        assert!(harness.model().branch_draft.is_some());
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        let draft_frame = harness.capture_frame_str(80, 24);
        assert!(draft_frame.contains("240"));
        assert!(draft_frame.contains("observed-checkpoint"));
        harness.inject_key(KeyCode::Right);
        harness.inject_key(KeyCode::Down);
        harness.inject_key(KeyCode::Enter);
        assert!(harness.model().branch_draft.is_none());
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::BranchCheckpoint {
                checkpoint_id,
                ticks: 120,
                intervention: Some(crate::branch_study::StudyIntervention::Drought {
                    duration_ticks: 120, growth_scale: 0.0, ..
                }),
                ..
            }]
                if checkpoint_id == "observed-checkpoint"
        ));
        assert!(
            harness
                .model()
                .status_message
                .as_ref()
                .unwrap()
                .contains("awaiting service admission")
        );
        assert!(harness.model().science.branch_history.is_empty());
        assert_eq!(harness.model().receipts.len(), 2);
        assert_eq!(
            harness.model().latest_receipt().unwrap().status,
            ReceiptStatusKind::Pending
        );

        // 3. Experiments Arm Comparison Workflow
        harness.inject_key(KeyCode::Char('6'));
        assert_eq!(harness.model().route, ShellRoute::Experiments);

        let exp_data = ExperimentsViewData {
            experiment_id: "exp-darwin-01".into(),
            plan_digest: "fixture-plan".into(),
            status_generation: 1,
            batch_status: "Running".into(),
            active_arms: vec![
                ExperimentArmView {
                    variant_id: "arm-mlp".into(),
                    brain_family: "MLP".into(),
                    seed: 1001,
                    current_tick: Some(250),
                    target_ticks: 1000,
                    mean_fitness: Some(1.20),
                    uncertainty_ci_95: Some((1.10, 1.30)),
                    digest: "a1b2c3d4e5f60001".into(),
                },
                ExperimentArmView {
                    variant_id: "arm-dwraon".into(),
                    brain_family: "DWRAON".into(),
                    seed: 1001,
                    current_tick: Some(250),
                    target_ticks: 1000,
                    mean_fitness: Some(1.95),
                    uncertainty_ci_95: Some((1.80, 2.10)),
                    digest: "a1b2c3d4e5f60002".into(),
                },
            ],
            selected_arm_index: 0,
            comparison_baseline: None,
            comparison_metric: LabMetric::AliveAgents,
            comparison_summary: None,
        };
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            exp_data,
        )));

        // A comparison intent cannot derive significance from two summary means.
        harness.inject_key(KeyCode::Char('c'));
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::CompareExperiments { experiment_id, baseline, challenger, metric: LabMetric::AliveAgents, .. }]
                if experiment_id == "exp-darwin-01" && baseline == "arm-mlp" && challenger == "arm-dwraon"
        ));
        assert!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .comparison_summary
                .is_none()
        );
        let exp_frame = harness.capture_frame_str(100, 24);
        assert!(!exp_frame.contains("Hedges' g:"));
        assert!(!exp_frame.contains("Significant advantage"));

        let mut observed_experiments = harness.model().science.experiments.data().unwrap().clone();
        observed_experiments.comparison_summary = Some(observed_comparison_fixture(0.38, 0.16));
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            observed_experiments,
        )));
        let exp_frame = harness.capture_frame_str(100, 24);
        assert!(exp_frame.contains("Cohen dz: +0.380"));
        assert!(exp_frame.contains("No detected difference at alpha=0.05"));
        assert!(exp_frame.contains("Population (agents) at tick 1000: paired n=3"));

        // Test cursor navigation in experiments table
        harness.inject_key(KeyCode::Down);
        assert_eq!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .selected_arm_index,
            1
        );
        harness.inject_key(KeyCode::Up);
        assert_eq!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .selected_arm_index,
            0
        );

        // 4. An export intent cannot claim a file write.
        harness.dispatch(ShellMessage::ExportScreenData {
            format: "bundle".into(),
        });
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::ExportScreenData { format }] if format == "bundle"
        ));
        assert!(harness.model().science.export_history.is_empty());
        assert_eq!(
            harness
                .model()
                .science
                .replay
                .data()
                .unwrap()
                .export_receipt,
            None
        );
        assert!(
            harness
                .model()
                .status_message
                .as_ref()
                .unwrap()
                .contains("awaiting artifact write result")
        );
    }

    #[test]
    fn test_science_screens_goldens_all_states() {
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // Screen 1: Lineages Data Golden
        let clades = vec![
            CladeEntry {
                species_id: 1,
                name: "Apex-Forager-A".into(),
                founder_id: 42,
                population: 68,
                peak_population: 95,
                origin_tick: 10,
                extinction_tick: None,
                mean_diet: 0.15,
                fitness_score: 2.85,
            },
            CladeEntry {
                species_id: 2,
                name: "Shadow-Stalker-B".into(),
                founder_id: 88,
                population: 34,
                peak_population: 40,
                origin_tick: 50,
                extinction_tick: None,
                mean_diet: 0.85,
                fitness_score: 3.42,
            },
        ];
        let events = vec![LineageEventEntry {
            tick: 50,
            event_kind: "Speciation".into(),
            description: "Clade 2 split from Clade 1".into(),
        }];
        harness.dispatch(ShellMessage::SetLineagesData(ScreenDataState::Data(
            LineagesViewData {
                total_founders: Some(2),
                active_clades: Some(2),
                extinct_clades: Some(0),
                founder_rows: Vec::new(),
                observed_tick: None,
                clades,
                recent_events: events,
                selected_index: 0,
            },
        )));
        harness.inject_key(KeyCode::Char('4'));
        let lineages_frame = harness.capture_frame_str(80, 24);
        assert!(lineages_frame.contains("LINEAGES & PHYLOGENY LAB"));
        assert!(lineages_frame.contains("Apex-Forager-A"));
        assert!(lineages_frame.contains("Shadow-Stalker-B"));
        assert!(lineages_frame.contains("Plant"));
        assert!(lineages_frame.contains("Pred"));
        assert!(lineages_frame.contains("Clade 2 split from Clade 1"));

        // Screen 2: Brain Arena Data Golden
        let cohorts = vec![
            BrainFamilyCohort {
                family: "MLP".into(),
                agent_count: 50,
                mean_fitness: Some(1.45),
                mean_eval_nanos: Some(820),
            },
            BrainFamilyCohort {
                family: "DWRAON".into(),
                agent_count: 50,
                mean_fitness: Some(2.10),
                mean_eval_nanos: Some(1450),
            },
        ];
        let selected_brain = BrainInspectionSummary {
            agent_id: 101,
            family: "DWRAON".into(),
            layer_shapes: vec!["8".into(), "16".into(), "6".into()],
            top_sensor_attributions: vec![
                ("Eye0_Food".into(), 0.84),
                ("Scent_Blood".into(), -0.42),
            ],
            effective_outputs: vec![("Thrust".into(), 0.95), ("Steer".into(), -0.15)],
        };
        harness.dispatch(ShellMessage::SetBrainArenaData(ScreenDataState::Data(
            BrainArenaViewData {
                family_breakdown: cohorts,
                selected_brain: Some(selected_brain),
                total_evaluations: Some(25000),
                selected_family_index: 0,
            },
        )));
        harness.inject_key(KeyCode::Char('5'));
        let brain_frame = harness.capture_frame_str(80, 24);
        assert!(brain_frame.contains("BRAIN ARENA & EVALUATOR COHORTS"));
        assert!(brain_frame.contains("Total Brain Evaluations: 25000"));
        assert!(brain_frame.contains("DWRAON"));
        assert!(brain_frame.contains("Eye0_Food:+0.84"));
        assert!(brain_frame.contains("Thrust:+0.95"));

        // Screen 3: Experiments Data Golden
        let exp_data = ExperimentsViewData {
            experiment_id: "exp-darwin-01".into(),
            plan_digest: "fixture-plan".into(),
            status_generation: 1,
            batch_status: "Running".into(),
            active_arms: vec![
                ExperimentArmView {
                    variant_id: "arm-mlp".into(),
                    brain_family: "MLP".into(),
                    seed: 1001,
                    current_tick: Some(500),
                    target_ticks: 1000,
                    mean_fitness: Some(1.25),
                    uncertainty_ci_95: Some((1.15, 1.35)),
                    digest: "beef0001".into(),
                },
                ExperimentArmView {
                    variant_id: "arm-dwraon".into(),
                    brain_family: "DWRAON".into(),
                    seed: 1001,
                    current_tick: Some(500),
                    target_ticks: 1000,
                    mean_fitness: Some(2.10),
                    uncertainty_ci_95: Some((1.95, 2.25)),
                    digest: "beef0002".into(),
                },
            ],
            selected_arm_index: 0,
            comparison_baseline: None,
            comparison_metric: LabMetric::AliveAgents,
            comparison_summary: Some(observed_comparison_fixture(1.88, 0.002)),
        };
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            exp_data,
        )));
        harness.inject_key(KeyCode::Char('6'));
        let exp_frame = harness.capture_frame_str(80, 24);
        assert!(exp_frame.contains("MATCHED-SEED EXPERIMENTS & INTERVENTIONS"));
        assert!(exp_frame.contains("exp-darwin-01"));
        assert!(exp_frame.contains("arm-mlp"));
        assert!(exp_frame.contains("arm-dwraon"));
        assert!(exp_frame.contains("Cohen dz: +1.880"));
        assert!(exp_frame.contains("Difference detected at alpha=0.05"));
        assert!(!exp_frame.contains("Hedges' g"));

        // Screen 4: Replay Data Golden
        let replay_data = ReplayViewData {
            checkpoints: vec![
                CheckpointViewEntry {
                    checkpoint_id: "cp-tick-100".into(),
                    tick: 100,
                    agent_count: Some(50),
                    digest: Some("5c817b0700000064".into()),
                    file_size_bytes: 32768,
                },
                CheckpointViewEntry {
                    checkpoint_id: "cp-tick-200".into(),
                    tick: 200,
                    agent_count: Some(75),
                    digest: Some("5c817b07000000c8".into()),
                    file_size_bytes: 49152,
                },
            ],
            observed_live_tick: Some(150),
            first_divergence: None,
            selected_checkpoint_index: 0,
            export_receipt: Some("export-tick-200-replay.bundle".into()),
        };
        harness.dispatch(ShellMessage::SetReplayData(ScreenDataState::Data(
            replay_data,
        )));
        harness.inject_key(KeyCode::Char('7'));
        let replay_frame = harness.capture_frame_str(80, 24);
        assert!(replay_frame.contains("DETERMINISTIC REPLAY & FIRST-DIVERGENCE TRACKER"));
        assert!(replay_frame.contains("Observed live tick: 150"));
        assert!(replay_frame.contains("cp-tick-100"));
        assert!(replay_frame.contains("cp-tick-200"));
        assert!(
            replay_frame.contains("No replay comparison recorded; divergence status unavailable")
        );
        assert!(replay_frame.contains("export-tick-200-replay.bundle"));

        // Screen 5: Environment Data Golden
        let env_data = EnvironmentViewData {
            world_size: (120, 120),
            terrain_distribution: vec![
                ("Plains".into(), 0.60),
                ("Water".into(), 0.25),
                ("Forest".into(), 0.15),
            ],
            mean_fertility: Some(0.82),
            mean_temperature: Some(21.5),
            total_food_energy: 4200.0,
            current_flow_rate: Some(1.45),
            reported_timed_interventions: vec!["Seasonal drought in East quadrant".into()],
            regrowth_rate: 0.25,
        };
        harness.dispatch(ShellMessage::SetEnvironmentData(ScreenDataState::Data(
            env_data,
        )));
        harness.inject_key(KeyCode::Char('8'));
        let env_frame = harness.capture_frame_str(80, 24);
        assert!(env_frame.contains("ENVIRONMENT, HYDROLOGY & BIOME LAYERS"));
        assert!(env_frame.contains("World Grid: 120x120"));
        assert!(env_frame.contains("Plains"));
        assert!(env_frame.contains("Water"));
        assert!(env_frame.contains("60.0%"));
        assert!(env_frame.contains("Mean Fertility: 0.82"));
        assert!(env_frame.contains("Seasonal drought in East quadrant"));

        // Screen 6: Diagnostics Data Golden
        let diag_data = DiagnosticsViewData {
            host_queue_depth: 4,
            host_queue_capacity: Some(64),
            analytics_committed_tick: Some(400),
            storage_uncommitted_records: Some(0),
            snapshot_timings_ms: vec![
                ("Sensors".into(), 0.35),
                ("Brains".into(), 1.12),
                ("Physics".into(), 0.40),
            ],
            sim_tick_hz: Some(59.8),
            render_fps: Some(60.0),
            build_commit: "git-9af1b0be".into(),
            digest_neutrality_verified: Some(true),
        };
        harness.dispatch(ShellMessage::SetDiagnosticsData(ScreenDataState::Data(
            diag_data,
        )));
        harness.inject_key(KeyCode::Char('9'));
        let diag_frame = harness.capture_frame_str(80, 24);
        assert!(diag_frame.contains("SYSTEM DIAGNOSTICS & PIPELINE HEALTH"));
        assert!(diag_frame.contains("59.8 TPS"));
        assert!(diag_frame.contains("Admitted Command Queue:  4/64"));
        assert!(diag_frame.contains("Committed Tick 400"));
        assert!(diag_frame.contains("Introspection Neutrality: ✓ CONFIRMED"));
        assert!(diag_frame.contains("Brains"));

        // Verify Empty, Loading, and Error Goldens for all screens
        let screens = [
            (ShellRoute::Lineages, KeyCode::Char('4')),
            (ShellRoute::BrainArena, KeyCode::Char('5')),
            (ShellRoute::Experiments, KeyCode::Char('6')),
            (ShellRoute::Replay, KeyCode::Char('7')),
            (ShellRoute::Environment, KeyCode::Char('8')),
            (ShellRoute::Diagnostics, KeyCode::Char('9')),
        ];

        for (route, key) in screens {
            // Empty
            let mut h_empty = FrankenTuiSimulatorHarness::new();
            h_empty.init();
            h_empty.inject_key(key);
            let frame = h_empty.capture_frame_str(80, 24);
            assert!(
                frame.contains("[EMPTY]"),
                "Screen {:?} must render [EMPTY] golden",
                route
            );

            // Loading
            let mut h_loading = FrankenTuiSimulatorHarness::new();
            h_loading.init();
            h_loading.inject_key(key);
            h_loading.dispatch(ShellMessage::StartQuery {
                route,
                operation: format!("Sampling {:?}", route),
            });
            let frame = h_loading.capture_frame_str(80, 24);
            assert!(
                frame.contains("[LOADING]"),
                "Screen {:?} must render [LOADING] golden",
                route
            );

            // Error
            let mut h_error = FrankenTuiSimulatorHarness::new();
            h_error.init();
            h_error.inject_key(key);
            match route {
                ShellRoute::Lineages => {
                    h_error.dispatch(ShellMessage::SetLineagesData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                ShellRoute::BrainArena => {
                    h_error.dispatch(ShellMessage::SetBrainArenaData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                ShellRoute::Experiments => {
                    h_error.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                ShellRoute::Replay => {
                    h_error.dispatch(ShellMessage::SetReplayData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                ShellRoute::Environment => {
                    h_error.dispatch(ShellMessage::SetEnvironmentData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                ShellRoute::Diagnostics => {
                    h_error.dispatch(ShellMessage::SetDiagnosticsData(ScreenDataState::error(
                        404,
                        "Storage unavailable",
                    )));
                }
                _ => {}
            }
            let frame = h_error.capture_frame_str(80, 24);
            assert!(
                frame.contains("[ERROR]"),
                "Screen {:?} must render [ERROR] golden",
                route
            );
        }
    }

    #[test]
    fn test_simulation_digest_neutrality_during_introspection() {
        use scriptbots_core::{ScriptBotsConfig, WorldState};

        // Scenario 1: Baseline simulation without any TUI introspection
        let config1 = ScriptBotsConfig {
            rng_seed: Some(9999),
            ..ScriptBotsConfig::default()
        };
        let world1 = WorldState::new(config1).expect("world1 init");
        for _ in 0..15 {
            let _ = world1.tick();
        }
        let baseline_digest = world1.world_digest_v1().expect("world1 digest");

        // Scenario 2: Identical seed with extensive TUI navigation, queries, and introspection
        let config2 = ScriptBotsConfig {
            rng_seed: Some(9999),
            ..ScriptBotsConfig::default()
        };
        let world2 = WorldState::new(config2).expect("world2 init");

        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        for tick in 1..=15 {
            let _ = world2.tick();

            // Introspection activities on UI harness concurrently
            if tick % 2 == 0 {
                harness.inject_key(KeyCode::Char('4')); // Lineages
                harness.dispatch(ShellMessage::StartQuery {
                    route: ShellRoute::Lineages,
                    operation: format!("Inspect clades at tick {tick}"),
                });
            } else {
                harness.inject_key(KeyCode::Char('5')); // Brain arena
                harness.inject_key(KeyCode::Char('?')); // Help toggle
                harness.inject_key(KeyCode::Char('?'));
            }

            harness.dispatch(ShellMessage::UpdateSnapshot {
                tick,
                epoch: 1,
                agent_count: world2.agents().len(),
                food_energy: 1000.0,
                control_revision: tick,
                scientific_revision: tick,
            });

            // Cancel any in-flight queries
            harness.inject_key(KeyCode::Escape);
        }

        let introspected_digest = world2.world_digest_v1().expect("world2 digest");

        // Assert 100% digest neutrality: zero observer effect
        assert_eq!(
            baseline_digest, introspected_digest,
            "Introspection must preserve exact simulation digest neutrality!"
        );
    }

    #[test]
    fn test_program_simulator_science_lab_intents_do_not_claim_completion() {
        // This is a model fixture journey, not a live scientific run or artifact proof.
        let mut harness = FrankenTuiSimulatorHarness::new();
        harness.init();

        // Step 1: Start simulation and inspect dashboard
        harness.dispatch(ShellMessage::UpdateSnapshot {
            tick: 1,
            epoch: 1,
            agent_count: 50,
            food_energy: 1000.0,
            control_revision: 1,
            scientific_revision: 1,
        });
        assert_eq!(harness.model().route, ShellRoute::Dashboard);

        // Step 2: Navigate to Lineages and inspect clades
        harness.inject_key(KeyCode::Char('4'));
        assert_eq!(harness.model().route, ShellRoute::Lineages);
        assert!(
            harness
                .capture_frame_str(80, 24)
                .contains("LINEAGES & PHYLOGENY LAB")
        );

        // Step 3: Checkpoint simulation
        harness.inject_key(KeyCode::Char('k'));
        assert!(harness.model().latest_receipt().unwrap().action == "CreateCheckpoint");
        assert_eq!(
            harness.model().latest_receipt().unwrap().status,
            ReceiptStatusKind::Pending
        );
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::CreateCheckpoint { .. }]
        ));

        // Step 4: Branch from checkpoint
        harness.inject_key(KeyCode::Char('7')); // Replay
        harness.inject_key(KeyCode::Char('n')); // Branch
        assert!(harness.model().science.branch_history.is_empty());
        assert_eq!(harness.model_mut().drain_effects().count(), 0);
        assert!(
            harness
                .model()
                .status_message
                .as_deref()
                .unwrap()
                .contains("select a saved checkpoint in Replay")
        );

        // Step 5: Compare experiment arms
        harness.inject_key(KeyCode::Char('6')); // Experiments
        let exp_data = ExperimentsViewData {
            experiment_id: "journey-exp".into(),
            plan_digest: "journey-fixture-plan".into(),
            status_generation: 1,
            batch_status: "Running".into(),
            active_arms: vec![
                ExperimentArmView {
                    variant_id: "baseline-mlp".into(),
                    brain_family: "MLP".into(),
                    seed: 42,
                    current_tick: Some(100),
                    target_ticks: 500,
                    mean_fitness: Some(1.10),
                    uncertainty_ci_95: Some((0.95, 1.25)),
                    digest: "01010101".into(),
                },
                ExperimentArmView {
                    variant_id: "challenger-dwraon".into(),
                    brain_family: "DWRAON".into(),
                    seed: 42,
                    current_tick: Some(100),
                    target_ticks: 500,
                    mean_fitness: Some(1.80),
                    uncertainty_ci_95: Some((1.65, 1.95)),
                    digest: "02020202".into(),
                },
            ],
            selected_arm_index: 0,
            comparison_baseline: None,
            comparison_metric: LabMetric::AliveAgents,
            comparison_summary: None,
        };
        harness.dispatch(ShellMessage::SetExperimentsData(ScreenDataState::Data(
            exp_data,
        )));
        harness.inject_key(KeyCode::Char('c')); // Compare
        assert!(
            harness
                .model()
                .science
                .experiments
                .data()
                .unwrap()
                .comparison_summary
                .is_none()
        );
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::CompareExperiments { .. }]
        ));

        // Step 6: Export replay bundle
        harness.dispatch(ShellMessage::ExportScreenData {
            format: "tar.gz".into(),
        });
        assert!(harness.model().science.export_history.is_empty());
        let effects: Vec<_> = harness.model_mut().drain_effects().collect();
        assert!(matches!(
            effects.as_slice(),
            [ShellEffect::ExportScreenData { format }] if format == "tar.gz"
        ));

        // Step 7: Clean exit
        harness.dispatch(ShellMessage::Quit);
        assert!(!harness.is_running());
    }
}
