//! Bevy presentation of the shared, application-owned Lab workflows.
//!
//! The reducer owns one bounded worker request. This module owns only widgets
//! and an optional saved-frame presentation; scientific work continues in the
//! existing host while a checkpoint is being viewed.

use super::*;
use bevy::ecs::message::{MessageCursor, Messages};
use bevy::input::keyboard::{Key as LogicalKey, KeyboardInput};
use bevy::ui::RelativeCursorPosition;
use scriptbots_runtime::{
    HostSessionId,
    lab_workflows::{
        COMPARISONS_PER_PAGE, LAB_MAX_ARTIFACT_BYTES, LAB_MAX_TREATMENT_PERCENT, LAB_PAGE_SIZE, LabAction,
        LabArtifactExportState, LabBranchCreationState, LabBranchTreatment, LabCheckpointSaveState,
        LabCheckpointView, LabEventIdentity, LabEventReview, LabExperimentCapabilities,
        LabExperimentCreationState, LabExperimentDesign, LabExperimentTreatment, LabMetric,
        LabPanel, LabReplayReview, LabReplaySummary, LabReplayVerification, LabWorkflowSubmit,
        LabWorkflows, VARIANTS_PER_PAGE, artifact_export_lines, branch_report_lines,
        comparison_lines, replay_summary_lines,
    },
};

// Eight variant summaries and selectors, comparison evidence and navigation
// fit in this fixed pool. Retention is independent of experiment/run history.
const MAX_PANEL_ROWS: usize = 80;
const ROW_GAP: f32 = 5.0;
const NARRATIVE_PAGE_SIZE: usize = 12;

#[derive(Component)]
pub(super) struct OpenLabButton;

#[derive(Component)]
pub(super) struct LabWorldHeading;

#[derive(Clone, Debug, PartialEq, Eq)]
enum PanelAction {
    Panel(LabPanel),
    Close,
    Workflow(LabAction),
    EditReplayTarget,
    NarrativeOlder,
    NarrativeNewer,
    NarrativeLatest,
    SelectNarrative {
        session_id: HostSessionId,
        ordinal: u64,
    },
}

#[derive(Component, Default)]
pub(super) struct LabRow {
    index: usize,
    action: Option<PanelAction>,
    enabled: bool,
}

#[derive(Component)]
pub(super) struct LabPanelRoot;

#[derive(Component)]
pub(super) struct LabPanelBody;

#[derive(Component)]
pub(super) struct LabReviewBanner;

#[derive(Resource)]
pub(super) struct LabUi {
    rows: Vec<(Entity, Entity)>,
    shown: Vec<PanelRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PanelRow {
    text: String,
    action: Option<PanelAction>,
    enabled: bool,
}

impl PanelRow {
    fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            action: None,
            enabled: false,
        }
    }

    fn button(text: impl Into<String>, action: PanelAction, enabled: bool) -> Self {
        Self {
            text: text.into(),
            action: Some(action),
            enabled,
        }
    }

    fn workflow(text: impl Into<String>, action: LabAction, enabled: bool) -> Self {
        Self::button(text, PanelAction::Workflow(action), enabled)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ReviewSource {
    Checkpoint(String),
    Replay(LabReplaySummary),
    NarrativeEvent {
        event: LabEventIdentity,
        checkpoint_id: String,
        base_tick: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReviewFrame {
    source: ReviewSource,
    tick: u64,
}

impl ReviewFrame {
    fn heading(&self) -> &'static str {
        match &self.source {
            ReviewSource::Checkpoint(_) => "Checkpoint",
            ReviewSource::Replay(_) => "Replay",
            ReviewSource::NarrativeEvent { .. } => "Event review",
        }
    }

    fn return_label(&self) -> String {
        match &self.source {
            ReviewSource::Replay(summary) => {
                let verification = match &summary.verification {
                    LabReplayVerification::SavedCut => "Saved cut verified".to_owned(),
                    LabReplayVerification::CapturedInterval {
                        verified_through_tick,
                        ..
                    } => format!("Verified through tick {verified_through_tick}"),
                };
                format!(
                    "Replay tick {} · {verification} · Return to live (Esc)",
                    self.tick
                )
            }
            _ => format!(
                "{} at tick {} · Return to live (Esc)",
                self.heading(),
                self.tick
            ),
        }
    }

    fn description(&self) -> String {
        match &self.source {
            ReviewSource::Checkpoint(id) => format!("SAVED CHECKPOINT {id} | TICK {}", self.tick),
            ReviewSource::Replay(summary) => {
                let verification = match &summary.verification {
                    LabReplayVerification::SavedCut => "SAVED CUT VERIFIED".to_owned(),
                    LabReplayVerification::CapturedInterval {
                        verified_through_tick,
                        ..
                    } => {
                        format!("VERIFIED THROUGH CAPTURED TICK {verified_through_tick}")
                    }
                };
                format!(
                    "REPLAY | TICK {} | SOURCE CHECKPOINT {} AT TICK {} | {verification} | APPLICATION SESSION {}",
                    summary.target_tick,
                    summary.checkpoint.checkpoint_id,
                    summary.checkpoint.tick,
                    summary.session_id.get(),
                )
            }
            ReviewSource::NarrativeEvent {
                event,
                checkpoint_id,
                base_tick,
            } => format!(
                "EVENT #{} | TICK {} | SOURCE CHECKPOINT {checkpoint_id} AT TICK {base_tick} | SESSION {}",
                event.ordinal,
                self.tick,
                event.session_id.get(),
            ),
        }
    }
}

/// A page into the owner's immutable ring, addressed by absolute event ordinal.
/// New events cannot move a pinned page or silently select another event.
#[derive(Default)]
struct NarrativeTimeline {
    observed_tick: Option<u64>,
    records: Arc<Vec<scriptbots_core::narrative::EventRecord>>,
    dropped: u64,
    newest_on_page: Option<u64>,
    selected: Option<u64>,
    notice: Option<String>,
}

impl NarrativeTimeline {
    fn latest_ordinal(&self) -> Option<u64> {
        self.dropped
            .checked_add(u64::try_from(self.records.len()).ok()?)
    }

    fn record(&self, ordinal: u64) -> Option<&scriptbots_core::narrative::EventRecord> {
        let index = usize::try_from(ordinal.checked_sub(self.dropped)?.checked_sub(1)?).ok()?;
        self.records.get(index)
    }

    fn observe(&mut self, snapshot: &WorldSnapshot) {
        self.observed_tick = Some(snapshot.tick);
        if Arc::ptr_eq(&self.records, &snapshot.narrative_events)
            && self.dropped == snapshot.narrative_dropped_events
        {
            return;
        }
        let previous_latest = self.latest_ordinal();
        let previous_records = Arc::clone(&self.records);
        let previous_dropped = self.dropped;
        self.records = Arc::clone(&snapshot.narrative_events);
        self.dropped = snapshot.narrative_dropped_events;
        let Some(latest) = self.latest_ordinal() else {
            self.selected = None;
            self.newest_on_page = None;
            self.notice = Some("Narrative event ordinals exceed the supported range.".into());
            return;
        };
        if self.dropped < previous_dropped || previous_latest.is_some_and(|value| latest < value) {
            self.selected = None;
            self.newest_on_page = None;
            self.notice =
                Some("Narrative history restarted; the previous selection was cleared.".into());
        } else if let Some(ordinal) = self.selected {
            let previous = ordinal
                .checked_sub(previous_dropped)
                .and_then(|offset| offset.checked_sub(1))
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| previous_records.get(index));
            if self.record(ordinal) != previous {
                self.selected = None;
                self.notice = Some(format!(
                    "Event #{ordinal} is no longer retained unchanged; the previous selection was cleared."
                ));
            }
        }
        if let Some(end) = self.newest_on_page {
            if end <= self.dropped {
                self.newest_on_page = self
                    .dropped
                    .checked_add(NARRATIVE_PAGE_SIZE as u64)
                    .map(|value| value.min(latest));
                self.notice = Some(
                    "The viewed page left retained history; showing the oldest available page."
                        .into(),
                );
            } else {
                self.newest_on_page = Some(end.min(latest));
            }
        }
    }

    fn page(&self) -> Vec<(u64, &scriptbots_core::narrative::EventRecord)> {
        let Some(latest) = self.latest_ordinal() else {
            return Vec::new();
        };
        let end = self.newest_on_page.unwrap_or(latest).min(latest);
        let Some(count) = end
            .checked_sub(self.dropped)
            .and_then(|value| usize::try_from(value).ok())
        else {
            return Vec::new();
        };
        self.records
            .iter()
            .take(count)
            .enumerate()
            .rev()
            .take(NARRATIVE_PAGE_SIZE)
            .map(|(index, record)| (self.dropped + index as u64 + 1, record))
            .collect()
    }

    fn can_show_older(&self) -> bool {
        self.page()
            .last()
            .is_some_and(|(ordinal, _)| *ordinal > self.dropped.saturating_add(1))
    }

    fn can_show_newer(&self) -> bool {
        self.newest_on_page
            .zip(self.latest_ordinal())
            .is_some_and(|(end, latest)| end < latest)
    }

    fn older(&mut self) {
        if self.can_show_older() {
            self.newest_on_page = self.page().last().map(|(ordinal, _)| ordinal - 1);
        }
    }

    fn newer(&mut self) {
        if let Some((end, latest)) = self.newest_on_page.zip(self.latest_ordinal()) {
            let next = end.saturating_add(NARRATIVE_PAGE_SIZE as u64).min(latest);
            self.newest_on_page = (next < latest).then_some(next);
        }
    }

    fn select(&mut self, ordinal: u64) {
        if self.record(ordinal).is_some() {
            self.selected = Some(ordinal);
            self.notice = None;
        }
    }
}

/// At most one saved projection and the newest live projection are retained.
/// A source change exits review rather than mixing observations from owners.
#[derive(Resource, Default)]
pub(super) struct LabPresentation {
    panel: LabPanel,
    // Scientific epoch advances during an ordinary run; it is not an owner identity.
    source: Option<HostSessionId>,
    source_changed: bool,
    live: Option<WorldSnapshot>,
    review: Option<ReviewFrame>,
    narrative: NarrativeTimeline,
    keyboard_captured: bool,
    replay_editing: bool,
    replay_select_all: bool,
    focus: Option<usize>,
    focus_changed: bool,
}

impl LabPresentation {
    pub(super) fn receive_live(
        &mut self,
        snapshot: WorldSnapshot,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) {
        let source = snapshot.owner_source.map(|(source, _)| source.session_id);
        if self.source != source {
            self.source_changed = true;
            self.source = source;
            self.review = None;
            self.live = None;
            self.replay_editing = false;
            self.replay_select_all = false;
            self.narrative = NarrativeTimeline::default();
            // Revision integers are meaningful only within their source.
            state.last_applied_palette = None;
        }
        if source.is_some() {
            self.narrative.observe(&snapshot);
        }
        if self.review.is_some() {
            self.live = Some(snapshot);
        } else {
            motion.enabled = !snapshot.reduced_motion;
            state.install_snapshot(snapshot);
        }
    }

    fn show_checkpoint(
        &mut self,
        checkpoint_id: String,
        snapshot: &RenderSnapshot,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) -> bool {
        if self.source != Some(snapshot.session_id) {
            return false;
        }
        self.show_history(
            ReviewSource::Checkpoint(checkpoint_id),
            snapshot,
            state,
            motion,
        )
    }

    pub(super) fn show_replay_review(
        &mut self,
        review: LabReplayReview,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) -> bool {
        let summary = &review.summary;
        if self.source != Some(summary.session_id)
            || review.snapshot.session_id != summary.session_id
            || review.snapshot.world.tick != summary.target_tick
            || summary.checkpoint.tick > summary.target_tick
            || match &summary.verification {
                LabReplayVerification::SavedCut => summary.target_tick != summary.checkpoint.tick,
                LabReplayVerification::CapturedInterval {
                    verified_through_tick,
                    ..
                } => {
                    summary.target_tick <= summary.checkpoint.tick
                        || *verified_through_tick < summary.target_tick
                }
            }
        {
            return false;
        }
        self.show_history(
            ReviewSource::Replay(review.summary),
            &review.snapshot,
            state,
            motion,
        )
    }

    fn show_event_review(
        &mut self,
        review: LabEventReview,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) -> bool {
        if self
            .selected_event()
            .is_none_or(|(event, record)| event != review.event || record != &review.record)
            || review.snapshot.session_id != review.event.session_id
            || review.snapshot.world.tick != review.event.tick
            || review.base_tick > review.event.tick
        {
            return false;
        }
        self.show_history(
            ReviewSource::NarrativeEvent {
                event: review.event,
                checkpoint_id: review.checkpoint_id,
                base_tick: review.base_tick,
            },
            &review.snapshot,
            state,
            motion,
        )
    }

    fn show_history(
        &mut self,
        source: ReviewSource,
        snapshot: &RenderSnapshot,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) -> bool {
        let Some(mut saved) = WorldSnapshot::from_snapshot(snapshot) else {
            return false;
        };
        // A historical UID must never become a current-owner inspection or
        // selection request. Static vitals remain available in the projection.
        saved.owner_source = None;
        saved.motion = None;
        saved.motion_alpha = 1.0;
        saved.reduced_motion = true;
        saved.paused = true;
        if self.review.is_none() {
            self.live = state.latest.take();
        }
        self.review = Some(ReviewFrame {
            source,
            tick: saved.tick,
        });
        motion.enabled = false;
        state.last_applied_palette = None;
        state.hud_prev_tick = 0;
        state.sim_rate = 0.0;
        state.install_snapshot(saved);
        true
    }

    pub(super) fn return_live(
        &mut self,
        state: &mut SnapshotState,
        motion: &mut AgentMotionSettings,
    ) {
        self.review = None;
        if let Some(live) = self.live.take() {
            motion.enabled = !live.reduced_motion;
            state.last_applied_palette = None;
            state.hud_prev_tick = 0;
            state.sim_rate = 0.0;
            state.install_snapshot(live);
        }
    }

    pub(super) fn change_panel(&mut self, panel: LabPanel) {
        if self.panel != panel {
            self.panel = panel;
            self.replay_editing = false;
            self.replay_select_all = false;
            self.focus = None;
            self.focus_changed = true;
        }
    }

    pub(super) fn panel(&self) -> LabPanel {
        self.panel
    }

    pub(super) fn release_keyboard_capture(&mut self) {
        self.keyboard_captured = false;
    }

    fn select_narrative(&mut self, session_id: HostSessionId, ordinal: u64) {
        if self.source == Some(session_id) {
            self.narrative.select(ordinal);
        }
    }

    fn selected_event(
        &self,
    ) -> Option<(LabEventIdentity, &scriptbots_core::narrative::EventRecord)> {
        let session_id = self.source?;
        let ordinal = self.narrative.selected?;
        let record = self.narrative.record(ordinal)?;
        Some((
            LabEventIdentity {
                session_id,
                ordinal,
                tick: record.tick.0,
            },
            record,
        ))
    }

    pub(super) fn reviewing(&self) -> bool {
        self.review.is_some()
    }

    pub(super) fn review_frame(&self) -> Option<&ReviewFrame> {
        self.review.as_ref()
    }

    pub(super) fn replay_summary(&self) -> Option<&LabReplaySummary> {
        match self.review_frame().map(|review| &review.source) {
            Some(ReviewSource::Replay(summary)) => Some(summary),
            _ => None,
        }
    }

    fn checkpoint_source_is_live(&self) -> bool {
        self.source.is_some() && self.review.is_none()
    }

    pub(super) fn world_controls_allowed(&self) -> bool {
        self.panel == LabPanel::Inactive && self.review.is_none() && !self.keyboard_captured
    }

    fn camera_controls_allowed(&self) -> bool {
        self.panel == LabPanel::Inactive && !self.keyboard_captured
    }
}

pub(super) fn consumer(submit: Option<LabWorkflowSubmit>) -> LabWorkflows {
    let mut model = LabWorkflows::default();
    model.submit = submit;
    model
}

pub(super) fn world_controls_allowed(presentation: Option<Res<LabPresentation>>) -> bool {
    presentation.is_none_or(|presentation| presentation.world_controls_allowed())
}

pub(super) fn camera_controls_allowed(presentation: Option<Res<LabPresentation>>) -> bool {
    presentation.is_none_or(|presentation| presentation.camera_controls_allowed())
}

pub(super) fn setup_panel(commands: &mut Commands, font: Handle<Font>, toolbar: Entity) {
    // The return control participates in the dock layout above the command rail.
    // Full source identifiers remain available in the Lab and the replay receipt.
    let banner = commands
        .spawn((
            Button,
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                ..default()
            },
            BorderRadius::all(Val::Px(6.0)),
            BackgroundColor(Color::srgb(0.20, 0.15, 0.05)),
            Text::new("Return to live (Esc)"),
            TextLayout::new_with_linebreak(bevy::text::LineBreak::WordOrCharacter),
            TextFont {
                font: font.clone(),
                font_size: 12.0,
                ..default()
            },
            TextColor(Color::srgb(1.0, 0.88, 0.57)),
            LabReviewBanner,
        ))
        .id();
    commands.entity(toolbar).add_child(banner);
    let root = commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                right: Val::Px(0.0),
                top: Val::Px(0.0),
                bottom: Val::Px(0.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                padding: UiRect::all(Val::Px(10.0)),
                ..default()
            },
            GlobalZIndex(100),
            BackgroundColor(Color::srgba(0.01, 0.03, 0.025, 0.80)),
            Interaction::default(),
            FocusPolicy::Block,
            LabPanelRoot,
        ))
        .id();
    let body = commands
        .spawn((
            Node {
                width: Val::Px(760.0),
                max_width: Val::Percent(100.0),
                height: Val::Percent(96.0),
                max_height: Val::Px(880.0),
                min_height: Val::Px(0.0),
                padding: UiRect::all(Val::Px(14.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(ROW_GAP),
                overflow: Overflow::scroll_y(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.035, 0.075, 0.062, 0.99)),
            BorderRadius::all(Val::Px(8.0)),
            RelativeCursorPosition::default(),
            ScrollPosition::default(),
            Interaction::default(),
            FocusPolicy::Block,
            LabPanelBody,
        ))
        .id();
    commands.entity(root).add_child(body);
    let mut rows = Vec::with_capacity(MAX_PANEL_ROWS);
    for index in 0..MAX_PANEL_ROWS {
        let text = commands
            .spawn((
                Text::default(),
                TextFont {
                    font: font.clone(),
                    font_size: 14.0,
                    ..default()
                },
                TextColor(Color::srgb(0.85, 0.92, 0.88)),
                TextLayout::new_with_linebreak(bevy::text::LineBreak::WordOrCharacter),
            ))
            .id();
        let row = commands
            .spawn((
                Node {
                    display: Display::None,
                    flex_shrink: 0.0,
                    width: Val::Percent(100.0),
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(7.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                BorderColor::all(Color::NONE),
                BorderRadius::all(Val::Px(4.0)),
                Interaction::default(),
                FocusPolicy::Block,
                LabRow { index, ..default() },
            ))
            .id();
        commands.entity(row).add_child(text);
        commands.entity(body).add_child(row);
        rows.push((row, text));
    }
    commands.insert_resource(LabUi {
        rows,
        shown: Vec::new(),
    });
}

/// Edit only the bounded replay draft, preserving the order of native text events.
/// Optional messages keep headless presentation consumers independent of InputPlugin.
fn replay_target_input(
    model: &mut LabWorkflows,
    presentation: &mut LabPresentation,
    keys: &ButtonInput<KeyCode>,
    keyboard: Option<&Messages<KeyboardInput>>,
    cursor: &mut MessageCursor<KeyboardInput>,
) {
    let Some(keyboard) = keyboard else {
        return;
    };
    let events = cursor.read(keyboard).collect::<Vec<_>>();
    let modifier_keys = [
        KeyCode::ControlLeft,
        KeyCode::ControlRight,
        KeyCode::SuperLeft,
        KeyCode::SuperRight,
        KeyCode::AltLeft,
        KeyCode::AltRight,
    ];
    let mut modifiers = modifier_keys.map(|key| keys.pressed(key));
    // ButtonInput describes the end of this frame. Undo this batch's modifier
    // transitions, then replay them in order so a fast Ctrl+A, release, digit
    // sequence behaves exactly like the same keys arriving in separate frames.
    for event in events.iter().rev() {
        if let Some(index) = modifier_keys.iter().position(|key| *key == event.key_code) {
            match event.state {
                ButtonState::Pressed if !event.repeat => modifiers[index] = false,
                ButtonState::Released => modifiers[index] = true,
                _ => {}
            }
        }
    }
    for event in events {
        if let Some(index) = modifier_keys.iter().position(|key| *key == event.key_code) {
            modifiers[index] = event.state == ButtonState::Pressed;
        }
        if event.state != ButtonState::Pressed
            || !presentation.replay_editing
            || !model.viewing_replay
            || presentation.panel != LabPanel::Checkpoints
        {
            continue;
        }
        presentation.keyboard_captured = true;
        let control = modifiers[0] || modifiers[1];
        let command = modifiers[2] || modifiers[3];
        let alt = modifiers[4] || modifiers[5];
        if control || command {
            if matches!(&event.logical_key, LogicalKey::Character(text) if text.eq_ignore_ascii_case("a"))
            {
                presentation.replay_select_all = true;
            }
            continue;
        }
        if alt {
            continue;
        }
        match &event.logical_key {
            LogicalKey::Escape | LogicalKey::Tab => {
                presentation.replay_editing = false;
                presentation.replay_select_all = false;
            }
            LogicalKey::Enter => {
                if !event.repeat
                    && model.can_seek_replay()
                    && let Some(action) = model.replay_seek_action()
                {
                    // Dispatch at the event's actual position: a later digit in
                    // this same input batch must invalidate this request's view.
                    model.dispatch(action);
                }
                presentation.replay_select_all = false;
            }
            LogicalKey::Backspace => {
                let mut text = if presentation.replay_select_all {
                    String::new()
                } else {
                    model.replay_tick_text.clone()
                };
                if !presentation.replay_select_all {
                    text.pop();
                }
                presentation.replay_select_all = false;
                model.dispatch(LabAction::ReplayTickText(text));
            }
            LogicalKey::Delete => {
                presentation.replay_select_all = false;
                model.dispatch(LabAction::ReplayTickText(String::new()));
            }
            _ => {
                let typed = event.text.as_deref().or_else(|| match &event.logical_key {
                    LogicalKey::Character(text) => Some(text.as_str()),
                    _ => None,
                });
                if let Some(typed) = typed.filter(|text| {
                    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
                }) {
                    let mut text = if presentation.replay_select_all {
                        String::new()
                    } else {
                        model.replay_tick_text.clone()
                    };
                    presentation.replay_select_all = false;
                    // Twenty-one digits cannot form a valid u64. Keep overflow
                    // visibly invalid rather than truncating to a seekable value.
                    text.extend(typed.chars().take(21));
                    model.dispatch(LabAction::ReplayTickText(text));
                }
            }
        }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct LabInput<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    keyboard: Option<Res<'w, Messages<KeyboardInput>>>,
    keyboard_cursor: Local<'s, MessageCursor<KeyboardInput>>,
    open: Query<'w, 's, &'static Interaction, (Changed<Interaction>, With<OpenLabButton>)>,
    rows: Query<'w, 's, (&'static LabRow, &'static Interaction), Changed<Interaction>>,
    banners: Query<'w, 's, &'static Interaction, (Changed<Interaction>, With<LabReviewBanner>)>,
}

/// Handle intent before ordinary world controls and consume results without
/// waiting. Escape stays captured for the whole frame when closing the modal.
pub(super) fn update(
    mut model: NonSendMut<LabWorkflows>,
    mut presentation: ResMut<LabPresentation>,
    mut state: ResMut<SnapshotState>,
    mut motion: ResMut<AgentMotionSettings>,
    input: LabInput,
    ui: Option<Res<LabUi>>,
    mut rig: ResMut<CameraRig>,
) {
    let LabInput {
        keys,
        keyboard,
        mut keyboard_cursor,
        open,
        rows,
        banners,
    } = input;
    presentation.keyboard_captured = false;
    if presentation.source_changed {
        model.reset_observations();
        presentation.source_changed = false;
    }
    if let Some(session) = presentation.source {
        model.synchronize(session, presentation.panel);
    }
    model.select_event(presentation.selected_event());
    if !model.viewing_replay || presentation.panel != LabPanel::Checkpoints {
        presentation.replay_editing = false;
        presentation.replay_select_all = false;
    }
    let mut action = rows.iter().find_map(|(row, interaction)| {
        if row.enabled && *interaction == Interaction::Pressed {
            row.action.clone()
        } else {
            None
        }
    });
    // Activate mouse-selected editing before consuming this frame's ordered text.
    if action == Some(PanelAction::EditReplayTarget) {
        presentation.replay_editing = true;
        presentation.replay_select_all = true;
        presentation.keyboard_captured = true;
        action = None;
    } else if action.is_some() {
        presentation.replay_editing = false;
        presentation.replay_select_all = false;
    }
    let was_editing_replay = presentation.replay_editing;
    replay_target_input(
        &mut model,
        &mut presentation,
        &keys,
        keyboard.as_deref(),
        &mut keyboard_cursor,
    );
    if was_editing_replay && keys.just_pressed(KeyCode::Escape) {
        presentation.replay_editing = false;
        presentation.replay_select_all = false;
        presentation.keyboard_captured = true;
    }
    if open
        .iter()
        .any(|interaction| *interaction == Interaction::Pressed)
        || keys.just_pressed(KeyCode::F6)
    {
        action = Some(if presentation.panel == LabPanel::Inactive {
            PanelAction::Panel(LabPanel::Experiments)
        } else {
            PanelAction::Close
        });
        presentation.keyboard_captured = true;
    }
    if keys.just_pressed(KeyCode::F7) {
        action = Some(PanelAction::Panel(LabPanel::Checkpoints));
        presentation.keyboard_captured = true;
    }
    if keys.just_pressed(KeyCode::F8) {
        action = Some(PanelAction::Panel(LabPanel::Narrative));
        presentation.keyboard_captured = true;
    }
    if banners
        .iter()
        .any(|interaction| *interaction == Interaction::Pressed)
        || (keys.just_pressed(KeyCode::Escape)
            && presentation.review.is_some()
            && presentation.panel == LabPanel::Inactive)
    {
        action = Some(PanelAction::Workflow(LabAction::ReturnLive));
        presentation.keyboard_captured = true;
    }
    if keys.just_pressed(KeyCode::Escape)
        && presentation.panel != LabPanel::Inactive
        && !was_editing_replay
    {
        action = Some(PanelAction::Close);
        presentation.keyboard_captured = true;
    }
    if presentation.panel != LabPanel::Inactive
        && (!was_editing_replay || keys.just_pressed(KeyCode::Tab))
        && let Some(ui) = ui
    {
        let choices = ui
            .shown
            .iter()
            .enumerate()
            .filter(|(_, row)| row.enabled && row.action.is_some())
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let previous = keys.just_pressed(KeyCode::ArrowUp)
            || (keys.just_pressed(KeyCode::Tab)
                && (keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight)));
        let next =
            keys.just_pressed(KeyCode::ArrowDown) || (keys.just_pressed(KeyCode::Tab) && !previous);
        if (previous || next) && !choices.is_empty() {
            let current = presentation
                .focus
                .and_then(|focus| choices.iter().position(|row| *row == focus));
            let index = match (current, previous) {
                (Some(0) | None, true) => choices.len() - 1,
                (Some(index), true) => index - 1,
                (Some(index), false) => (index + 1) % choices.len(),
                (None, false) => 0,
            };
            presentation.focus = Some(choices[index]);
            presentation.focus_changed = true;
        }
        if keys.just_pressed(KeyCode::Enter) && !was_editing_replay {
            action = presentation
                .focus
                .and_then(|focus| ui.shown.get(focus))
                .filter(|row| row.enabled)
                .and_then(|row| row.action.clone())
                .or(action);
        }
    }
    if let Some(action) = action {
        rig.pending_clicked_follow = None;
        rig.clicked_follow_notice = None;
        if action != PanelAction::EditReplayTarget {
            presentation.replay_editing = false;
            presentation.replay_select_all = false;
        }
        match action {
            PanelAction::EditReplayTarget => {
                if model.viewing_replay && presentation.panel == LabPanel::Checkpoints {
                    presentation.replay_editing = true;
                    presentation.replay_select_all = true;
                    presentation.keyboard_captured = true;
                }
            }
            PanelAction::Panel(panel) => presentation.change_panel(panel),
            PanelAction::Close => {
                presentation.keyboard_captured = true;
                presentation.change_panel(LabPanel::Inactive);
            }
            PanelAction::NarrativeOlder => presentation.narrative.older(),
            PanelAction::NarrativeNewer => presentation.narrative.newer(),
            PanelAction::NarrativeLatest => presentation.narrative.newest_on_page = None,
            PanelAction::SelectNarrative {
                session_id,
                ordinal,
            } => {
                presentation.select_narrative(session_id, ordinal);
            }
            PanelAction::Workflow(action) => {
                // A row may have been painted before review/source changed.
                // Never let that stale input capture the hidden live owner.
                if matches!(&action, LabAction::CreateCheckpoint { .. })
                    && !presentation.checkpoint_source_is_live()
                {
                    model.set_notice(
                        "Show the identified live world before saving or retrying a checkpoint.",
                    );
                } else {
                    if action == LabAction::ReturnLive {
                        presentation.keyboard_captured = true;
                        presentation.return_live(&mut state, &mut motion);
                        rig.queue_fit(FitCommand::World);
                    }
                    model.dispatch(action);
                }
            }
        }
    }
    if let Some(session) = presentation.source {
        model.synchronize(session, presentation.panel);
    }
    model.select_event(presentation.selected_event());
    if let Some((id, snapshot)) = model.poll() {
        if presentation.show_checkpoint(id, &snapshot, &mut state, &mut motion) {
            presentation.change_panel(LabPanel::Inactive);
            presentation.keyboard_captured = true;
            if let Some(session) = presentation.source {
                model.synchronize(session, LabPanel::Inactive);
            }
            model.set_notice("Viewing a saved checkpoint. The live owner continues independently.");
            rig.pending_clicked_follow = None;
            rig.clicked_follow_notice = None;
            rig.queue_fit(FitCommand::World);
        } else {
            model.set_notice(
                "The world changed or the saved frame is incomplete. The displayed world is unchanged.",
            );
        }
    }
    if let Some(review) = model.take_event_review() {
        if presentation.show_event_review(review, &mut state, &mut motion) {
            presentation.change_panel(LabPanel::Inactive);
            presentation.keyboard_captured = true;
            if let Some(session) = presentation.source {
                model.synchronize(session, LabPanel::Inactive);
            }
            model.set_notice("Viewing the selected event's reconstructed world. Return live to resume live-world controls.");
            rig.pending_clicked_follow = None;
            rig.clicked_follow_notice = None;
            rig.queue_fit(FitCommand::World);
        } else {
            model.set_notice("Event review could not match the selected evidence or complete visual layers; the displayed world is unchanged.");
        }
    }
    if let Some(review) = model.take_replay_review() {
        if presentation.show_replay_review(review, &mut state, &mut motion) {
            // Keep the replay draft open so editing and explicit step/seek remain usable.
            presentation.keyboard_captured = true;
            model.set_notice(
                "Viewing the reconstructed replay target. The live owner is unchanged; edit the target to seek again or return live.",
            );
            rig.pending_clicked_follow = None;
            rig.clicked_follow_notice = None;
            rig.queue_fit(FitCommand::World);
        } else {
            model.set_notice(
                "Replay source, target or visual layers no longer match; the displayed world is unchanged.",
            );
        }
    }
    model.maybe_refresh();
}

fn panel_rows(model: &LabWorkflows, presentation: &LabPresentation) -> Vec<PanelRow> {
    let mut rows = vec![
        PanelRow::text("EVOLUTION LAB"),
        PanelRow::text(
            "F6: Lab | F7: checkpoints | F8: timeline | Tab / arrows / Enter: select | PageUp / PageDown: scroll | Escape: close",
        ),
        PanelRow::button(
            "Experiments",
            PanelAction::Panel(LabPanel::Experiments),
            true,
        ),
        PanelRow::button(
            "Saved checkpoints",
            PanelAction::Panel(LabPanel::Checkpoints),
            true,
        ),
        PanelRow::button(
            "Narrated timeline",
            PanelAction::Panel(LabPanel::Narrative),
            true,
        ),
        PanelRow::button("Close panel", PanelAction::Close, true),
    ];
    if let Some(review) = &presentation.review {
        rows.push(PanelRow::text(format!(
            "DISPLAYING {}. Return to live to enable world controls.",
            review.description(),
        )));
        rows.push(PanelRow::workflow(
            "Return to live world",
            LabAction::ReturnLive,
            true,
        ));
    }
    if presentation.panel == LabPanel::Narrative {
        narrative_rows(model, presentation, &mut rows);
        return rows;
    }
    if !model.viewing_artifacts {
        rows.push(PanelRow::workflow(
            if model.latest_artifact_export.is_some() {
                "Artifacts / export (previous request retained)"
            } else {
                "Artifacts / export"
            },
            LabAction::ArtifactsPage(None),
            true,
        ));
    }
    if model.submit.is_none() {
        rows.push(PanelRow::text(
            "Lab services are unavailable in this launch.",
        ));
        if !model.viewing_artifacts && !model.viewing_replay {
            return rows;
        }
    }
    if presentation.source.is_none() {
        rows.push(PanelRow::text(
            "Waiting for an identified host publication.",
        ));
        if !model.viewing_artifacts && !model.viewing_replay {
            return rows;
        }
    }
    let idle = !model.is_busy();
    rows.push(PanelRow::workflow(
        if idle {
            "Refresh"
        } else {
            "Request running..."
        },
        LabAction::Refresh,
        idle,
    ));
    if !idle {
        rows.push(PanelRow::workflow(
            if model
                .latest_artifact_export
                .as_ref()
                .is_some_and(|export| matches!(&export.state, LabArtifactExportState::Pending))
            {
                "Leave pending view; export may still complete"
            } else {
                "Discard pending result"
            },
            LabAction::CancelRequest,
            true,
        ));
    }
    if let Some(notice) = &model.notice {
        rows.push(PanelRow::text(notice.clone()));
    }
    if model.viewing_artifacts {
        artifact_rows(model, presentation, idle, &mut rows);
    } else {
        match presentation.panel {
            LabPanel::Experiments => experiment_rows(model, presentation, idle, &mut rows),
            LabPanel::Checkpoints => checkpoint_rows(model, presentation, idle, &mut rows),
            LabPanel::Inactive | LabPanel::Narrative => {}
        }
    }
    // Fail visibly if future extensions outgrow the widget pool; never silently
    // omit the end of a scientific comparison or its provenance.
    if rows.len() > MAX_PANEL_ROWS {
        rows.clear();
        rows.push(PanelRow::text(
            "Lab view exceeds its display capacity. Close the panel and use the control CLI.",
        ));
        rows.push(PanelRow::button("Close panel", PanelAction::Close, true));
    }
    rows
}

fn artifact_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    idle: bool,
    rows: &mut Vec<PanelRow>,
) {
    rows.push(PanelRow::text("ARTIFACTS / EXPORT"));
    rows.push(PanelRow::workflow(
        "Back to previous Lab view",
        LabAction::BackFromArtifacts,
        true,
    ));
    rows.push(PanelRow::text(
        "All retained artifacts from this application source. Export copies one verified artifact and records its source and checksums without changing the live world.",
    ));
    if let Some(export) = &model.latest_artifact_export {
        if presentation.source != Some(export.session_id) {
            rows.push(PanelRow::text(
                "Historical export: this request belongs to a previous application source.",
            ));
        }
        rows.extend(
            artifact_export_lines(export)
                .into_iter()
                .map(PanelRow::text),
        );
    }
    let Some(page) = &model.artifacts else {
        rows.push(PanelRow::text(
            "No artifact page has been observed. Refresh when application services are available; retained export outcomes remain above.",
        ));
        return;
    };
    rows.push(PanelRow::text(format!(
        "{} retained artifacts | export directory on the application host: {}",
        page.total, page.export_directory,
    )));
    if let Some(session) = presentation.source {
        rows.push(PanelRow::text(format!("Source session: {}", session.get())));
    }
    for artifact in page.items.iter().take(LAB_PAGE_SIZE) {
        let selected = model.selected_artifact.as_ref() == Some(&artifact.artifact_id);
        rows.push(PanelRow::workflow(
            format!(
                "{}{} | {} | {} bytes",
                if selected { "Selected: " } else { "" },
                artifact.filename,
                artifact.artifact_id,
                artifact.byte_size,
            ),
            LabAction::SelectArtifact(artifact.artifact_id.clone()),
            true,
        ));
    }
    if page.items.is_empty() {
        rows.push(PanelRow::text(
            "No retained artifacts are available from this source.",
        ));
    }
    if let Some(artifact) = model.selected_artifact_metadata() {
        for line in [
            format!("Artifact: {} | {}", artifact.artifact_id, artifact.content_type),
            format!("Source path: {}", artifact.relative_path),
            format!("Created: {} | {} bytes", artifact.created_at_utc, artifact.byte_size),
            format!("BLAKE3: {}", artifact.checksum_blake3),
            format!("SHA-256: {}", artifact.checksum_sha256),
            format!(
                "Destination: {}",
                std::path::Path::new(&page.export_directory)
                    .join("<unique request ID>")
                    .join(&artifact.filename)
                    .display(),
            ),
            "A new request folder is assigned only when Export selected is pressed. It also contains export-manifest.json; existing paths are refused.".to_owned(),
        ] {
            rows.push(PanelRow::text(line));
        }
        if let Some(action) = model.export_artifact_action() {
            rows.push(PanelRow::workflow(
                "Export selected",
                action,
                model.can_export_artifact(),
            ));
        } else if artifact.byte_size > LAB_MAX_ARTIFACT_BYTES as u64 {
            rows.push(PanelRow::text(format!(
                "Export unavailable: {} bytes exceeds the {LAB_MAX_ARTIFACT_BYTES}-byte native export limit. Metadata remains inspectable.",
                artifact.byte_size,
            )));
        } else {
            rows.push(PanelRow::text(
                "Export unavailable until the current application source and its data services are available.",
            ));
        }
    } else {
        rows.push(PanelRow::text(
            "Select a retained artifact to review its metadata and destination.",
        ));
    }
    rows.push(PanelRow::workflow(
        "Previous artifacts",
        LabAction::ArtifactsPage(previous_cursor(page.offset)),
        idle && page.offset > 0,
    ));
    rows.push(PanelRow::workflow(
        "Next artifacts",
        LabAction::ArtifactsPage(page.next_cursor.clone()),
        idle && page.next_cursor.is_some(),
    ));
}

fn narrative_rows(model: &LabWorkflows, presentation: &LabPresentation, rows: &mut Vec<PanelRow>) {
    use scriptbots_core::narrative_text::fixed;

    let timeline = &presentation.narrative;
    let Some((session, tick)) = presentation.source.zip(timeline.observed_tick) else {
        rows.push(PanelRow::text("Waiting for identified scientific history."));
        return;
    };
    rows.push(PanelRow::text(format!(
        "LIVE NARRATIVE | session {} | observed tick {tick}",
        session.get(),
    )));
    rows.push(PanelRow::text(
        "These are the owner's canonical scientific events. Select an event to inspect its recorded evidence.",
    ));
    if presentation.review.is_some() {
        rows.push(PanelRow::text(
            "The timeline follows the live owner while the world shows a saved observation.",
        ));
    }
    if let Some(notice) = &timeline.notice {
        rows.push(PanelRow::text(notice.clone()));
    }
    if let Some(notice) = &model.notice {
        rows.push(PanelRow::text(notice.clone()));
    }
    if model.is_busy() {
        rows.push(PanelRow::workflow(
            if model
                .latest_artifact_export
                .as_ref()
                .is_some_and(|export| matches!(&export.state, LabArtifactExportState::Pending))
            {
                "Leave pending view; export may still complete"
            } else {
                "Discard pending review result"
            },
            LabAction::CancelRequest,
            true,
        ));
    }
    if timeline.dropped > 0 {
        rows.push(PanelRow::text(format!(
            "Retention gap: {} earlier events are outside the owner's in-memory history.",
            timeline.dropped,
        )));
    }
    rows.push(PanelRow::text(
        "This observation does not confirm durable event storage.",
    ));
    let page = timeline.page();
    if page.is_empty() {
        rows.push(PanelRow::text(
            "No narrative events are retained in this observation.",
        ));
        return;
    }
    rows.push(PanelRow::button(
        "Older events",
        PanelAction::NarrativeOlder,
        timeline.can_show_older(),
    ));
    rows.push(PanelRow::button(
        "Newer events",
        PanelAction::NarrativeNewer,
        timeline.can_show_newer(),
    ));
    rows.push(PanelRow::button(
        if timeline.newest_on_page.is_none() {
            "Following newest events"
        } else {
            "Follow newest events"
        },
        PanelAction::NarrativeLatest,
        timeline.newest_on_page.is_some(),
    ));
    for (ordinal, record) in page {
        rows.push(PanelRow::button(
            format!(
                "{}#{ordinal} | tick {} | {}",
                if timeline.selected == Some(ordinal) {
                    "Selected: "
                } else {
                    ""
                },
                record.tick.0,
                record.human_text,
            ),
            PanelAction::SelectNarrative {
                session_id: session,
                ordinal,
            },
            true,
        ));
    }
    if let Some((ordinal, record)) = timeline
        .selected
        .and_then(|ordinal| timeline.record(ordinal).map(|record| (ordinal, record)))
    {
        rows.push(PanelRow::text(format!(
            "EVENT #{ordinal} | {} | {} | tick {}\n{}",
            record.kind.as_str(),
            record.metric,
            record.tick.0,
            record.human_text,
        )));
        rows.push(PanelRow::text(format!(
            "Recorded window: ticks {}-{} | before {} | after {}\nMagnitude {} | severity {} | subject {}",
            record.window.0,
            record.window.1,
            fixed(record.before, 3),
            fixed(record.after, 3),
            fixed(record.magnitude, 3),
            fixed(f64::from(record.severity), 3),
            record.subject.map_or_else(|| "unspecified".into(), scriptbots_core::narrative::SubjectRef::to_db_string),
        )));
        rows.push(PanelRow::workflow(
            "Review selected event tick in the world",
            LabAction::ReviewEvent(LabEventIdentity {
                session_id: session,
                ordinal,
                tick: record.tick.0,
            }),
            model.submit.is_some() && !model.is_busy(),
        ));
        rows.push(PanelRow::text(if model.submit.is_some() {
            "Review needs a retained checkpoint at or before this event and complete recorded inputs. Save checkpoints from the live world before events you may want to revisit."
        } else {
            "Historical reconstruction is unavailable in this launch; the canonical event evidence remains readable."
        }));
    }
}

fn experiment_treatment_rows(
    treatment: &LabExperimentTreatment,
    capabilities: &LabExperimentCapabilities,
    horizon: u64,
    editing: bool,
    rows: &mut Vec<PanelRow>,
) {
    for offered in &capabilities.treatment_parameters {
        rows.push(PanelRow::workflow(
            format!(
                "{}{}",
                if treatment.parameter == offered.parameter {
                    "Selected: "
                } else {
                    ""
                },
                offered.parameter.label(),
            ),
            LabAction::TreatmentParameter(offered.parameter),
            editing,
        ));
    }
    rows.push(PanelRow::text(format!(
        "Challenger value: {}% of the disclosed baseline (0–{LAB_MAX_TREATMENT_PERCENT}%).",
        treatment.scale_percent,
    )));
    rows.push(PanelRow::workflow(
        "10 percentage points less",
        LabAction::TreatmentPercent(
            treatment
                .scale_percent
                .checked_sub(10)
                .unwrap_or(treatment.scale_percent),
        ),
        editing && treatment.scale_percent >= 10,
    ));
    for percent in [0, 50, 100, 200, LAB_MAX_TREATMENT_PERCENT] {
        rows.push(PanelRow::workflow(
            format!(
                "{}{percent}% of baseline{}",
                if treatment.scale_percent == percent {
                    "Selected: "
                } else {
                    ""
                },
                if percent == 100 {
                    " (unchanged-value control)"
                } else {
                    ""
                },
            ),
            LabAction::TreatmentPercent(percent),
            editing,
        ));
    }
    rows.push(PanelRow::workflow(
        "10 percentage points more",
        LabAction::TreatmentPercent(
            treatment
                .scale_percent
                .checked_add(10)
                .unwrap_or(treatment.scale_percent),
        ),
        editing
            && treatment
                .scale_percent
                .checked_add(10)
                .is_some_and(|percent| percent <= LAB_MAX_TREATMENT_PERCENT),
    ));
    rows.push(PanelRow::text(format!(
        "Apply after completed tick {} and before the next transition; boundary must be earlier than horizon {horizon}.",
        treatment.at_tick,
    )));
    rows.push(PanelRow::workflow(
        "One boundary earlier",
        LabAction::TreatmentTick(
            treatment
                .at_tick
                .checked_sub(1)
                .unwrap_or(treatment.at_tick),
        ),
        editing && treatment.at_tick > 0,
    ));
    for tick in [0, 10, 100] {
        if tick < horizon {
            rows.push(PanelRow::workflow(
                format!(
                    "{}At completed tick {tick}",
                    if treatment.at_tick == tick {
                        "Selected: "
                    } else {
                        ""
                    },
                ),
                LabAction::TreatmentTick(tick),
                editing,
            ));
        }
    }
    rows.push(PanelRow::workflow(
        "One boundary later",
        LabAction::TreatmentTick(
            treatment
                .at_tick
                .checked_add(1)
                .unwrap_or(treatment.at_tick),
        ),
        editing
            && treatment
                .at_tick
                .checked_add(1)
                .is_some_and(|tick| tick < horizon),
    ));
}

fn experiment_creation_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    rows: &mut Vec<PanelRow>,
) {
    let draft = model
        .latest_experiment_creation
        .as_ref()
        .filter(|creation| !matches!(&creation.state, LabExperimentCreationState::Created { .. }))
        .map(|creation| &creation.draft)
        .unwrap_or(&model.experiment_draft);
    let editing = model.can_edit_experiment_draft();
    rows.push(PanelRow::workflow(
        "Back to experiments",
        LabAction::BackToExperiments,
        true,
    ));
    rows.push(PanelRow::text("EXPERIMENT IN FRESH WORLDS"));
    if let Some(session) = presentation.source {
        rows.push(PanelRow::text(format!(
            "Application source session {}.",
            session.get(),
        )));
    }
    if let Some(creation) = &model.latest_experiment_creation {
        let current_source = presentation.source == Some(creation.session_id);
        rows.push(PanelRow::text(format!(
            "{}creation request {} | source session {}",
            if current_source {
                ""
            } else {
                "Previous-source "
            },
            creation.request_id,
            creation.session_id.get(),
        )));
        match &creation.state {
            LabExperimentCreationState::Pending => {
                rows.push(PanelRow::text(
                    "Awaiting the application's experiment receipt.",
                ));
            }
            LabExperimentCreationState::Retryable { reason } => {
                rows.push(PanelRow::text(format!("Creation is unconfirmed: {reason}")));
            }
            LabExperimentCreationState::Created { experiment_id } => {
                rows.push(PanelRow::text(format!(
                    "Experiment receipt: {experiment_id}. Inspect its observed run status in the catalog.",
                )));
            }
        }
        if !matches!(&creation.state, LabExperimentCreationState::Created { .. }) {
            rows.push(PanelRow::text(format!(
                "Retained plan: {} versus {} | first seed {} | {} seeds | {} ticks per run.",
                creation.draft.baseline_family,
                creation.draft.challenger_family,
                creation.draft.first_seed,
                creation.draft.seed_count,
                creation.draft.ticks_per_run,
            )));
            rows.push(PanelRow::text(if current_source {
                "Retry retains the exact request and plan. Abandon clears the local retry; an admitted experiment may still exist in the catalog."
            } else {
                "This previous-source request cannot be retried here. Abandon clears the local retry only; an admitted experiment may still exist in the catalog."
            }));
            rows.push(PanelRow::workflow(
                "Abandon unconfirmed request",
                LabAction::AbandonExperimentRequest,
                model.can_abandon_experiment_request(),
            ));
        }
    }
    rows.extend(draft.question_lines().into_iter().map(PanelRow::text));
    let Some(capabilities) = &model.experiment_capabilities else {
        rows.push(PanelRow::text(
            "Loading available brain families and experiment limits...",
        ));
        return;
    };
    rows.push(PanelRow::text(capabilities.launch_description.clone()));
    rows.push(PanelRow::text(format!(
        "Limits: {} seeds | {} ticks per run | {} total run ticks.",
        capabilities.max_seed_count, capabilities.max_ticks_per_run, capabilities.max_total_ticks,
    )));
    let design = draft.design();
    rows.push(PanelRow::workflow(
        format!(
            "{}Compare brain families{}",
            if design == LabExperimentDesign::BrainFamilies {
                "Selected: "
            } else {
                ""
            },
            if capabilities.families.len() < 2 {
                " (needs two families)"
            } else {
                ""
            }
        ),
        LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
        editing && capabilities.families.len() >= 2,
    ));
    rows.push(PanelRow::workflow(
        format!(
            "{}Compare ecological treatment{}",
            if design == LabExperimentDesign::EcologicalTreatment {
                "Selected: "
            } else {
                ""
            },
            if capabilities.treatment_parameters.is_empty() {
                " (unavailable)"
            } else {
                ""
            }
        ),
        LabAction::ExperimentDesign(LabExperimentDesign::EcologicalTreatment),
        editing && !capabilities.treatment_parameters.is_empty(),
    ));
    let families: &[(bool, &str)] = if design == LabExperimentDesign::EcologicalTreatment {
        &[(true, "Shared brain family in both arms")]
    } else {
        &[
            (true, "Baseline brain family"),
            (false, "Challenger brain family"),
        ]
    };
    for &(baseline, heading) in families {
        rows.push(PanelRow::text(heading));
        let selected = if baseline {
            &draft.baseline_family
        } else {
            &draft.challenger_family
        };
        for family in &capabilities.families {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{}",
                    if selected == family { "Selected: " } else { "" },
                    family,
                ),
                if baseline {
                    LabAction::DraftBaseline(family.clone())
                } else {
                    LabAction::DraftChallenger(family.clone())
                },
                editing,
            ));
        }
    }
    if let Some(treatment) = &draft.treatment {
        experiment_treatment_rows(treatment, capabilities, draft.ticks_per_run, editing, rows);
    }
    rows.push(PanelRow::text(format!("First seed: {}", draft.first_seed)));
    rows.push(PanelRow::workflow(
        "Previous first seed",
        LabAction::FirstSeed(draft.first_seed.checked_sub(1).unwrap_or(draft.first_seed)),
        editing && draft.first_seed > 0,
    ));
    for seed in [11, 42, 137] {
        rows.push(PanelRow::workflow(
            format!(
                "{}First seed {seed}",
                if draft.first_seed == seed {
                    "Selected: "
                } else {
                    ""
                },
            ),
            LabAction::FirstSeed(seed),
            editing,
        ));
    }
    rows.push(PanelRow::workflow(
        "Next first seed",
        LabAction::FirstSeed(draft.first_seed.checked_add(1).unwrap_or(draft.first_seed)),
        editing && draft.first_seed < u64::MAX,
    ));
    rows.push(PanelRow::text(format!(
        "Matched seed cohort: {}",
        draft.seed_count
    )));
    rows.push(PanelRow::workflow(
        "One fewer seed",
        LabAction::SeedCount(draft.seed_count.checked_sub(1).unwrap_or(draft.seed_count)),
        editing && draft.seed_count > 1,
    ));
    for count in [1, 3, 8] {
        if count <= capabilities.max_seed_count {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{count} seed{}",
                    if draft.seed_count == count {
                        "Selected: "
                    } else {
                        ""
                    },
                    if count == 1 { "" } else { "s" },
                ),
                LabAction::SeedCount(count),
                editing,
            ));
        }
    }
    rows.push(PanelRow::workflow(
        "One more seed",
        LabAction::SeedCount(draft.seed_count.checked_add(1).unwrap_or(draft.seed_count)),
        editing
            && draft
                .seed_count
                .checked_add(1)
                .is_some_and(|count| count <= capabilities.max_seed_count),
    ));
    rows.push(PanelRow::text(format!(
        "Scientific horizon: {} ticks",
        draft.ticks_per_run,
    )));
    rows.push(PanelRow::workflow(
        "One fewer tick",
        LabAction::TicksPerRun(
            draft
                .ticks_per_run
                .checked_sub(1)
                .unwrap_or(draft.ticks_per_run),
        ),
        editing && draft.ticks_per_run > 1,
    ));
    for ticks in [1, 10, 100, 500, 1_000, 10_000] {
        if ticks <= capabilities.max_ticks_per_run {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{ticks} ticks per run",
                    if draft.ticks_per_run == ticks {
                        "Selected: "
                    } else {
                        ""
                    },
                ),
                LabAction::TicksPerRun(ticks),
                editing,
            ));
        }
    }
    rows.push(PanelRow::workflow(
        "One more tick",
        LabAction::TicksPerRun(
            draft
                .ticks_per_run
                .checked_add(1)
                .unwrap_or(draft.ticks_per_run),
        ),
        editing
            && draft
                .ticks_per_run
                .checked_add(1)
                .is_some_and(|ticks| ticks <= capabilities.max_ticks_per_run),
    ));
    rows.push(PanelRow::text(match draft.seeds() {
        Ok(seeds) => format!("Exact seeds in each arm: {seeds:?}"),
        Err(error) => format!("Seed schedule refused: {error}"),
    }));
    let total_runs = draft.seed_count.checked_mul(2);
    let total_ticks = total_runs
        .and_then(|runs| u64::try_from(runs).ok())
        .and_then(|runs| runs.checked_mul(draft.ticks_per_run));
    rows.push(PanelRow::text(format!(
        "Review: baseline {} | challenger {} | {} seeds per arm | {} ticks per run | {} total runs | {} total scientific ticks. Runs execute sequentially, one owner at a time.",
        draft.baseline_family,
        draft.challenger_family,
        draft.seed_count,
        draft.ticks_per_run,
        total_runs
            .map(|count| count.to_string())
            .unwrap_or_else(|| "overflow".into()),
        total_ticks
            .map(|ticks| ticks.to_string())
            .unwrap_or_else(|| "overflow".into()),
    )));
    if let Err(reason) = draft.validate(capabilities) {
        rows.push(PanelRow::text(format!("Plan needs attention: {reason}")));
    }
    rows.push(PanelRow::workflow(
        if model.is_busy() {
            "Awaiting experiment service"
        } else if model.will_retry_experiment_creation() {
            "Retry this exact experiment"
        } else {
            "Run this experiment"
        },
        LabAction::CreateExperiment,
        model.can_create_experiment(),
    ));
}

fn experiment_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    idle: bool,
    rows: &mut Vec<PanelRow>,
) {
    if model.composing_experiment {
        experiment_creation_rows(model, presentation, rows);
        return;
    }
    if model.selected_experiment.is_none() {
        rows.push(PanelRow::workflow(
            "New matched-seed experiment",
            LabAction::NewExperiment,
            model.submit.is_some(),
        ));
    }
    if model.selected_experiment.is_some() {
        rows.push(PanelRow::workflow(
            "All experiments",
            LabAction::AllExperiments,
            true,
        ));
        let Some(batch) = &model.batch else {
            rows.push(PanelRow::text(
                "Experiment details have not been observed. Refresh to retry.",
            ));
            return;
        };
        if let Some(family) = &model.comparison_family {
            rows.push(PanelRow::workflow(
                "Back to comparison setup",
                LabAction::ClearComparisonFamily,
                true,
            ));
            rows.extend(model.comparison_family_lines().into_iter().map(PanelRow::text));
            rows.push(PanelRow::workflow(
                "Previous comparison rows",
                LabAction::ComparisonFamilyPage(
                    model.comparison_family_offset.saturating_sub(COMPARISONS_PER_PAGE),
                ),
                model.comparison_family_offset > 0,
            ));
            rows.push(PanelRow::workflow(
                "Next comparison rows",
                LabAction::ComparisonFamilyPage(
                    model.comparison_family_offset.saturating_add(COMPARISONS_PER_PAGE),
                ),
                model.comparison_family_offset.saturating_add(COMPARISONS_PER_PAGE)
                    < family.comparisons.len(),
            ));
            return;
        }
        let summary = &batch.summary;
        rows.push(PanelRow::text(format!(
            "{} | {}\n{} / {} completed; {} failed\nPlan {} | observation generation {}",
            summary.experiment_id,
            summary.status,
            summary.completed_runs,
            summary.total_runs,
            summary.failed_runs,
            batch.plan_digest,
            batch.generation,
        )));
        if let Some(error) = &batch.error_reason {
            rows.push(PanelRow::text(format!("Run failure: {error}")));
        }
        if let Some(creation) = model.latest_experiment_creation.as_ref().filter(|creation| {
            presentation.source == Some(creation.session_id)
                && matches!(&creation.state, LabExperimentCreationState::Created { experiment_id }
                    if experiment_id == &summary.experiment_id)
        }) {
            rows.push(PanelRow::text("Retained launch question:"));
            rows.extend(creation.draft.question_lines().into_iter().map(PanelRow::text));
        }
        rows.push(PanelRow::workflow(
            "Stop at durable boundary",
            LabAction::CancelExperiment,
            idle && matches!(summary.status.as_str(), "running" | "pending"),
        ));
        rows.push(PanelRow::workflow(
            "Resume unfinished runs",
            LabAction::ResumeExperiment,
            idle && !matches!(
                summary.status.as_str(),
                "running" | "pending" | "cancelling"
            ) && summary.completed_runs + summary.failed_runs < summary.total_runs,
        ));
        if let Some(action) = model.failed_experiment_retry_action() {
            rows.push(PanelRow::workflow("Retry failed runs", action, true));
            rows.push(PanelRow::text(
                "Saved continuations resume; completed results and prior failure evidence are retained.",
            ));
        }
        for variant in batch
            .variants
            .iter()
            .skip(model.variant_offset)
            .take(VARIANTS_PER_PAGE)
        {
            rows.push(PanelRow::text(format!(
                "{} | {} | {} / {} completed, {} running, {} failed",
                variant.variant_id,
                variant.brain_family,
                variant.completed_runs,
                variant.total_runs,
                variant.running_runs,
                variant.failed_runs,
            )));
            rows.push(PanelRow::workflow(
                if model.baseline.as_ref() == Some(&variant.variant_id) {
                    "Baseline selected"
                } else {
                    "Use as baseline"
                },
                LabAction::Baseline(variant.variant_id.clone()),
                true,
            ));
            rows.push(PanelRow::workflow(
                if model.challenger.as_ref() == Some(&variant.variant_id) {
                    "Challenger selected"
                } else {
                    "Use as challenger"
                },
                LabAction::Challenger(variant.variant_id.clone()),
                true,
            ));
        }
        rows.push(PanelRow::workflow(
            "Previous variants",
            LabAction::VariantsPage(model.variant_offset.saturating_sub(VARIANTS_PER_PAGE)),
            model.variant_offset > 0,
        ));
        rows.push(PanelRow::workflow(
            "Next variants",
            LabAction::VariantsPage(model.variant_offset.saturating_add(VARIANTS_PER_PAGE)),
            model.variant_offset.saturating_add(VARIANTS_PER_PAGE) < batch.variants.len(),
        ));
        rows.push(PanelRow::text("Compare endpoint"));
        for metric in LabMetric::ALL {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{} ({})",
                    if model.metric == metric {
                        "Selected: "
                    } else {
                        ""
                    },
                    metric.label(),
                    metric.unit(),
                ),
                LabAction::Metric(metric),
                true,
            ));
        }
        rows.push(PanelRow::text(format!(
            "{} comparison ({}): {} minus {}. Complete matched seed cohorts are required.",
            model.metric.label(),
            model.metric.unit(),
            model.challenger.as_deref().unwrap_or("choose challenger"),
            model.baseline.as_deref().unwrap_or("choose baseline"),
        )));
        rows.push(PanelRow::workflow(
            format!("Compare verified {} endpoints", model.metric.label()),
            LabAction::Compare,
            idle && model.comparison_request().is_some(),
        ));
        rows.push(PanelRow::text(
            "Compare every other arm with this baseline in one jointly corrected family (up to seven challengers).",
        ));
        rows.push(PanelRow::workflow(
            format!("Compare all arms: {}", model.metric.label()),
            LabAction::CompareFamily { all_metrics: false },
            idle && model.comparison_family_request(false).is_some(),
        ));
        rows.push(PanelRow::workflow(
            "Compare all arms and all endpoints",
            LabAction::CompareFamily { all_metrics: true },
            idle && model.comparison_family_request(true).is_some(),
        ));
        if let Some(comparison) = &model.comparison {
            rows.extend(comparison_lines(comparison).into_iter().map(PanelRow::text));
        }
    } else if let Some(page) = &model.experiments {
        rows.push(PanelRow::text(format!(
            "{} experiments | {} / {} run slots reserved",
            page.total, page.reserved_run_slots, page.max_run_slots,
        )));
        if page.items.is_empty() {
            rows.push(PanelRow::text(
                "No experiments have been submitted. Start a matched-seed experiment above.",
            ));
        }
        for item in &page.items {
            rows.push(PanelRow::workflow(
                format!(
                    "{} | {} | {} / {} completed | {} failed",
                    item.experiment_id,
                    item.status,
                    item.completed_runs,
                    item.total_runs,
                    item.failed_runs,
                ),
                LabAction::SelectExperiment(item.experiment_id.clone()),
                true,
            ));
        }
        rows.push(PanelRow::workflow(
            "Previous experiments",
            LabAction::ExperimentsPage(previous_cursor(page.offset)),
            idle && page.offset > 0,
        ));
        rows.push(PanelRow::workflow(
            "Next experiments",
            LabAction::ExperimentsPage(page.next_cursor.clone()),
            idle && page.next_cursor.is_some(),
        ));
    } else {
        rows.push(PanelRow::text("No experiment page has been observed yet."));
    }
}

fn previous_cursor(offset: usize) -> Option<String> {
    (offset > LAB_PAGE_SIZE).then(|| (offset - LAB_PAGE_SIZE).to_string())
}

fn saved_archive_rows(model: &LabWorkflows, rows: &mut Vec<PanelRow>) {
    use scriptbots_runtime::lab_workflows::{LAB_ARCHIVE_PAGE_SIZE, LabArchiveAvailability};

    let editing = model.can_edit_branch_draft();
    let Some(draft) = &model.branch_draft else {
        return;
    };
    let selected = match draft.treatment {
        LabBranchTreatment::ArchiveElite(selection) => Some(selection),
        _ => None,
    };
    rows.push(PanelRow::text("Saved behavioral archive"));
    rows.push(PanelRow::workflow(
        "Inspect this saved archive", LabAction::CheckpointArchivePage(None), editing,
    ));
    if let Some(page) = &model.checkpoint_archive {
        rows.push(PanelRow::text(page.availability.description()));
        rows.push(PanelRow::text(format!(
            "Saved population headroom: {} agents; this treatment injects one.", page.population_headroom,
        )));
        if let Some(archive) = &page.archive {
            rows.push(PanelRow::text(format!(
                "{} occupied / {} behavior cells | space version {} | quality metric {}.",
                archive.occupied_cells, archive.total_cells, archive.space_version, archive.quality_metric,
            )));
        }
        for elite in &page.items {
            rows.push(PanelRow::workflow(
                format!(
                    "{}Cell {} | archived UID {} | {} | generation {} | inserted tick {} | quality {}",
                    if selected.is_some_and(|selection| selection.cell_id == elite.cell_id && selection.genome_hash == elite.genome_hash) { "Selected: " } else { "" },
                    elite.cell_id, elite.agent_uid, elite.brain_family, elite.generation, elite.inserted_tick, elite.quality,
                ),
                LabAction::SelectArchiveElite(elite.cell_id),
                editing && page.availability == LabArchiveAvailability::Available,
            ));
        }
        let previous = page.offset.saturating_sub(LAB_ARCHIVE_PAGE_SIZE);
        rows.push(PanelRow::workflow(
            "Previous saved elites",
            LabAction::CheckpointArchivePage((previous > 0).then(|| previous.to_string())),
            editing && page.offset > 0,
        ));
        rows.push(PanelRow::workflow(
            "Next saved elites", LabAction::CheckpointArchivePage(page.next_cursor.clone()),
            editing && page.next_cursor.is_some(),
        ));
    } else {
        rows.push(PanelRow::text("Inspect the selected saved cut to discover its archive, occupied cells and injection headroom."));
    }
    if let Some(selection) = selected {
        rows.push(PanelRow::text(format!(
            "Selected saved cell {} | archived UID {} | placement seed {}.",
            selection.cell_id, selection.agent_uid, selection.placement_seed,
        )));
        rows.push(PanelRow::text(format!("Exact archived brain genome: {}", selection.genome_hex())));
        rows.push(PanelRow::text(format!("Exact saved source checksum: {}", selection.source_checksum_hex())));
        rows.push(PanelRow::workflow(
            "Placement seed -1", LabAction::ArchivePlacementSeed(selection.placement_seed.saturating_sub(1)),
            editing && selection.placement_seed > 0,
        ));
        for seed in [0, 42, 137, u64::MAX] {
            rows.push(PanelRow::workflow(
                format!("Placement seed {seed}"), LabAction::ArchivePlacementSeed(seed), editing,
            ));
        }
        rows.push(PanelRow::workflow(
            "Placement seed +1", LabAction::ArchivePlacementSeed(selection.placement_seed.saturating_add(1)),
            editing && selection.placement_seed < u64::MAX,
        ));
    }
}

fn branch_composer_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    rows: &mut Vec<PanelRow>,
) {
    let editing = model.can_edit_branch_draft();
    let retained = model
        .latest_branch_creation
        .as_ref()
        .filter(|creation| !matches!(&creation.state, LabBranchCreationState::Created { .. }));
    let draft = retained
        .map(|creation| &creation.draft)
        .or(model.branch_draft.as_ref());
    rows.push(PanelRow::text("A FUTURE FROM A SAVED CHECKPOINT"));
    if let Some(session) = presentation.source {
        rows.push(PanelRow::text(format!(
            "Application source session {}.",
            session.get(),
        )));
    }
    if let Some(creation) = retained {
        let current_source = presentation.source == Some(creation.session_id);
        rows.push(PanelRow::text(format!(
            "{}study request {} | source session {}",
            if current_source {
                "Retained "
            } else {
                "Previous-source "
            },
            creation.request_id,
            creation.session_id.get(),
        )));
        match &creation.state {
            LabBranchCreationState::Pending => {
                rows.push(PanelRow::text(
                    "Awaiting the application's study admission receipt.",
                ));
            }
            LabBranchCreationState::Retryable { reason } => {
                rows.push(PanelRow::text(format!(
                    "Study admission is unconfirmed: {reason}"
                )));
            }
            LabBranchCreationState::Created { .. } => {}
        }
        rows.push(PanelRow::text(if current_source {
            "Retry preserves this exact saved source, treatment, delay, horizon and request. Abandon clears the local retry only; an admitted study may still exist in the catalog."
        } else {
            "This previous-source request cannot be retried here. Abandon clears the local retry only; an admitted study may still exist in the catalog."
        }));
        rows.push(PanelRow::workflow(
            "Abandon unconfirmed study request",
            LabAction::AbandonCheckpointBranchRequest,
            model.can_abandon_branch_request(),
        ));
    }
    let Some(draft) = draft else {
        rows.push(PanelRow::text(
            "Select a retained checkpoint to configure its future.",
        ));
        return;
    };
    rows.push(PanelRow::text(format!(
        "Saved source: {} | completed tick {} | {} agents",
        draft.checkpoint.checkpoint_id, draft.checkpoint.tick, draft.checkpoint.agent_count,
    )));
    rows.push(PanelRow::text(format!(
        "Saved world digest: {}",
        draft.checkpoint.world_digest,
    )));
    rows.push(PanelRow::text(
        "Each future starts from this exact saved scientific state. The live owner continues separately; its session, scheduled commands and history are not transferred.",
    ));
    let Some(capabilities) = &model.branch_capabilities else {
        rows.push(PanelRow::text("Loading checkpoint-study limits..."));
        return;
    };
    rows.push(PanelRow::text(format!(
        "Limits: {} future ticks per branch | {} source agents.",
        capabilities.max_ticks, capabilities.max_population,
    )));
    rows.push(PanelRow::text("Treatment"));
    for treatment in LabBranchTreatment::ALL {
        rows.push(PanelRow::workflow(
            format!(
                "{}{}",
                if draft.treatment == treatment {
                    "Selected: "
                } else {
                    ""
                },
                treatment.label(),
            ),
            LabAction::BranchTreatment(treatment),
            editing,
        ));
    }
    saved_archive_rows(model, rows);
    rows.push(PanelRow::text(draft.treatment.description()));
    rows.push(PanelRow::text(format!(
        "Future horizon: {} ticks",
        draft.ticks
    )));
    rows.push(PanelRow::workflow(
        "One fewer future tick",
        LabAction::BranchTicks(draft.ticks.checked_sub(1).unwrap_or(draft.ticks)),
        editing && draft.ticks > 1,
    ));
    for ticks in [1, 10, 100, 240, 1_000, 10_000] {
        if ticks <= capabilities.max_ticks {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{ticks} future ticks",
                    if draft.ticks == ticks {
                        "Selected: "
                    } else {
                        ""
                    },
                ),
                LabAction::BranchTicks(ticks),
                editing,
            ));
        }
    }
    rows.push(PanelRow::workflow(
        "One more future tick",
        LabAction::BranchTicks(draft.ticks.checked_add(1).unwrap_or(draft.ticks)),
        editing
            && draft
                .ticks
                .checked_add(1)
                .is_some_and(|ticks| ticks <= capabilities.max_ticks),
    ));
    rows.push(PanelRow::text(format!(
        "Treatment delay: {} completed future ticks",
        draft.intervention_delay_ticks,
    )));
    rows.push(PanelRow::workflow(
        "Apply treatment one tick earlier",
        LabAction::BranchDelay(draft.intervention_delay_ticks.saturating_sub(1)),
        editing && draft.intervention_delay_ticks > 0,
    ));
    for delay in [0, 1, 10, 100, 1_000] {
        if delay < draft.ticks {
            rows.push(PanelRow::workflow(
                format!(
                    "{}{}",
                    if draft.intervention_delay_ticks == delay {
                        "Selected: "
                    } else {
                        ""
                    },
                    if delay == 0 {
                        "Apply immediately".to_owned()
                    } else {
                        format!("Apply after {delay} future ticks")
                    },
                ),
                LabAction::BranchDelay(delay),
                editing && (delay == 0 || draft.treatment.allows_delay()),
            ));
        }
    }
    rows.push(PanelRow::workflow(
        "Apply treatment one tick later",
        LabAction::BranchDelay(
            draft
                .intervention_delay_ticks
                .checked_add(1)
                .unwrap_or(draft.intervention_delay_ticks),
        ),
        editing
            && draft.treatment.allows_delay()
            && draft
                .intervention_delay_ticks
                .checked_add(1)
                .is_some_and(|delay| delay < draft.ticks),
    ));
    rows.push(PanelRow::text(draft.timing_description()));
    let target = draft.checkpoint.tick.checked_add(draft.ticks);
    let total_ticks = draft.treatment.branch_count().checked_mul(draft.ticks);
    rows.push(PanelRow::text(format!(
        "Review: {} | {} future{} | source tick {} -> target tick {} | {} total scientific transitions.",
        draft.treatment.label(),
        draft.treatment.branch_count(),
        if draft.treatment.branch_count() == 1 { "" } else { "s" },
        draft.checkpoint.tick,
        target.map(|tick| tick.to_string()).unwrap_or_else(|| "overflow".into()),
        total_ticks.map(|ticks| ticks.to_string()).unwrap_or_else(|| "overflow".into()),
    )));
    rows.push(PanelRow::text(
        "Outcomes describe one saved starting state. Repeated ticks are not independent seed replicates. Recovery and extinction observations start at each arm's reported baseline.",
    ));
    if let Err(reason) = draft.validate(capabilities) {
        rows.push(PanelRow::text(format!("Plan needs attention: {reason}")));
    }
    rows.push(PanelRow::workflow(
        if model.is_busy() {
            "Awaiting study service"
        } else if model.will_retry_branch_creation() {
            "Retry this exact checkpoint study"
        } else {
            "Run this checkpoint study"
        },
        LabAction::CreateCheckpointBranch,
        model.can_create_checkpoint_branch(),
    ));
}

fn checkpoint_study_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    idle: bool,
    rows: &mut Vec<PanelRow>,
) {
    rows.push(PanelRow::workflow(
        "Back to saved checkpoints",
        LabAction::BackToCheckpoints,
        true,
    ));
    rows.push(PanelRow::workflow(
        "Retained checkpoint studies",
        LabAction::CheckpointBranchesPage(None),
        true,
    ));
    match model.checkpoint_view {
        LabCheckpointView::BranchComposer => branch_composer_rows(model, presentation, rows),
        LabCheckpointView::BranchCatalog => {
            let Some(page) = &model.checkpoint_branches else {
                rows.push(PanelRow::text("Loading retained checkpoint studies..."));
                return;
            };
            rows.push(PanelRow::text(format!(
                "{} retained studies. Reopen an observation without starting another future.",
                page.total,
            )));
            if page.items.is_empty() {
                rows.push(PanelRow::text("No checkpoint studies are retained yet."));
            }
            for branch in &page.items {
                rows.push(PanelRow::workflow(
                    format!(
                        "{} | {} | source {} at tick {} | target tick {}",
                        branch.branch_name,
                        branch.status,
                        branch.checkpoint_id,
                        branch.source_tick,
                        branch.target_tick,
                    ),
                    LabAction::SelectCheckpointBranch(branch.branch_id.clone()),
                    true,
                ));
            }
            rows.push(PanelRow::workflow(
                "Previous studies",
                LabAction::CheckpointBranchesPage(previous_cursor(page.offset)),
                idle && page.offset > 0,
            ));
            rows.push(PanelRow::workflow(
                "Next studies",
                LabAction::CheckpointBranchesPage(page.next_cursor.clone()),
                idle && page.next_cursor.is_some(),
            ));
        }
        LabCheckpointView::BranchDetail => {
            let Some(branch) = &model.branch else {
                rows.push(PanelRow::text(
                    "No checkpoint study observation has arrived. Refresh to retry.",
                ));
                return;
            };
            rows.push(PanelRow::text(branch.branch_name.clone()));
            rows.push(PanelRow::text(format!(
                "Observed status: {}",
                branch.status
            )));
            rows.push(PanelRow::text(format!("Study: {}", branch.branch_id)));
            rows.push(PanelRow::text(format!(
                "Saved source: {} | tick {} | world digest {}",
                branch.checkpoint_id, branch.source_tick, branch.world_digest,
            )));
            rows.push(PanelRow::text(format!(
                "Requested target tick: {}. Source and target describe the plan; they are not a live progress counter.",
                branch.target_tick,
            )));
            rows.push(PanelRow::text(branch.intervention_tick.map_or_else(
                || "No intervention requested; unchanged future only.".into(),
                |tick| {
                    format!(
                        "Requested intervention boundary: tick {tick}, after {} future ticks.",
                        tick - branch.source_tick
                    )
                },
            )));
            rows.push(PanelRow::workflow(
                "Request study cancellation",
                LabAction::CancelCheckpointBranch,
                model.can_cancel_checkpoint_branch(),
            ));
            if let Some(reason) = &branch.error_reason {
                rows.push(PanelRow::text(format!("Study outcome: {reason}")));
            }
            if let Some(artifact_id) = &branch.artifact_id {
                rows.push(PanelRow::text(format!("Report artifact: {artifact_id}")));
            }
            rows.push(PanelRow::workflow(
                "Read verified outcome report",
                LabAction::ReadCheckpointBranchReport,
                model.can_read_branch_report(),
            ));
            if let Some(report) = &model.branch_report {
                rows.extend(branch_report_lines(report).into_iter().map(PanelRow::text));
            }
        }
        LabCheckpointView::SavedCuts => {}
    }
}

fn replay_rows(model: &LabWorkflows, presentation: &LabPresentation, rows: &mut Vec<PanelRow>) {
    rows.push(PanelRow::text("REPLAY / SEEK"));
    rows.push(PanelRow::workflow(
        "Back to saved checkpoints",
        LabAction::BackFromReplay,
        true,
    ));
    rows.push(PanelRow::workflow(
        "Return to live world",
        LabAction::ReturnLive,
        true,
    ));
    rows.push(PanelRow::text(
        "Review an exact tick from the selected saved cut. Seeking reconstructs an independent historical view; it never steps or replaces the live owner.",
    ));
    let Some(checkpoint) = &model.replay_checkpoint else {
        rows.push(PanelRow::text(
            "Select a saved checkpoint before opening replay.",
        ));
        return;
    };
    rows.push(PanelRow::text(format!(
        "Source checkpoint {} | saved tick {} | {} agents | {} bytes",
        checkpoint.checkpoint_id, checkpoint.tick, checkpoint.agent_count, checkpoint.byte_size,
    )));
    rows.push(PanelRow::text(format!(
        "Saved world digest: {}",
        checkpoint.world_digest,
    )));
    if let Some(capabilities) = &model.replay_capabilities {
        rows.push(PanelRow::text(format!(
            "Application session {} | observed live tick {} | maximum saved-cut-to-current verification interval {} ticks",
            capabilities.session_id.get(),
            capabilities.observed_tick,
            capabilities.max_verification_ticks,
        )));
    } else {
        rows.push(PanelRow::text(
            "Replay bounds have not arrived. Refresh to observe this application's current tick and verification limit.",
        ));
    }
    rows.push(PanelRow::button(
        format!(
            "Target tick: {}{}",
            if model.replay_tick_text.is_empty() {
                "(type decimal digits)"
            } else {
                &model.replay_tick_text
            },
            if presentation.replay_editing {
                if presentation.replay_select_all {
                    " [selected: type to replace]"
                } else {
                    " [editing]"
                }
            } else {
                " [click or select to edit]"
            },
        ),
        PanelAction::EditReplayTarget,
        true,
    ));
    rows.push(PanelRow::text(
        "Activate Target tick and type the exact number. Enter seeks; Backspace edits; Delete or Clear empties; Ctrl+A selects all; Escape leaves editing. Tab returns to panel navigation.",
    ));
    for (label, delta) in [
        ("−10 ticks", -10_i64),
        ("−1 tick", -1),
        ("+1 tick", 1),
        ("+10 ticks", 10),
    ] {
        rows.push(PanelRow::workflow(
            label,
            LabAction::ReplayStep(delta),
            model.parsed_replay_tick().is_some_and(|tick| {
                tick.checked_add_signed(delta)
                    .is_some_and(|next| next >= checkpoint.tick)
            }),
        ));
    }
    rows.push(PanelRow::workflow(
        "Clear target",
        LabAction::ReplayTickText(String::new()),
        true,
    ));
    if let Some(action) = model.replay_seek_action() {
        rows.push(PanelRow::workflow(
            "Seek exact tick",
            action,
            model.can_seek_replay(),
        ));
    }
    if model.parsed_replay_tick().is_none() {
        rows.push(PanelRow::text(
            "Invalid target: enter one unsigned 64-bit decimal tick (0 through 18446744073709551615).",
        ));
    } else if model.replay_seek_action().is_none() {
        rows.push(PanelRow::text(
            "Seek unavailable: the target must be at or after the saved cut. A later tick needs current replay bounds, a target no later than the observed live tick, and the whole saved-cut-to-current interval within the displayed limit.",
        ));
    }
    rows.push(PanelRow::text(
        "The saved tick verifies the saved cut alone. A later target is published only after replay matches the captured-current scientific digest. This does not locate a first divergent tick or provide a per-tick oracle.",
    ));
    if let Some(summary) = &model.replay_summary {
        rows.push(PanelRow::text("Last verified review"));
        rows.extend(
            replay_summary_lines(summary)
                .into_iter()
                .map(PanelRow::text),
        );
    }
}

fn checkpoint_rows(
    model: &LabWorkflows,
    presentation: &LabPresentation,
    idle: bool,
    rows: &mut Vec<PanelRow>,
) {
    if model.viewing_replay {
        replay_rows(model, presentation, rows);
        return;
    }
    if model.checkpoint_view != LabCheckpointView::SavedCuts {
        checkpoint_study_rows(model, presentation, idle, rows);
        return;
    }
    let saving = model.latest_checkpoint_save.as_ref().is_some_and(|save| {
        presentation.source == Some(save.session_id)
            && matches!(&save.state, LabCheckpointSaveState::Pending)
            && model.is_busy()
    });
    let label = if saving {
        "Saving checkpoint..."
    } else if model.will_retry_checkpoint_save() {
        "Retry previous checkpoint save"
    } else {
        "Save live checkpoint"
    };
    rows.push(PanelRow::workflow(
        label,
        model.checkpoint_save_action(),
        presentation.checkpoint_source_is_live() && model.can_create_checkpoint(),
    ));
    rows.push(PanelRow::text(
        "A new save records the live world. Its durable receipt identifies the exact saved tick.",
    ));
    if !presentation.checkpoint_source_is_live() {
        rows.push(PanelRow::text(
            "Return to live before saving or retrying a checkpoint.",
        ));
    }
    if let Some(save) = &model.latest_checkpoint_save {
        let current_source = presentation.source == Some(save.session_id);
        if !current_source {
            rows.push(PanelRow::text(
                "Previous source save: this receipt or unconfirmed request belongs to an earlier world source.",
            ));
        }
        match &save.state {
            LabCheckpointSaveState::Pending => rows.push(PanelRow::text(
                "Saving checkpoint - awaiting a durable receipt.",
            )),
            LabCheckpointSaveState::Retryable { reason } => {
                rows.push(PanelRow::text(format!("Save not confirmed: {reason}")));
                rows.push(PanelRow::text(if current_source {
                    "Retry previous checkpoint save uses the same request identity."
                } else {
                    "Saving this live source starts a new request after the previous worker finishes."
                }));
            }
            LabCheckpointSaveState::Saved(checkpoint) => {
                rows.push(PanelRow::text(format!(
                    "Saved checkpoint {} | tick {} | {} agents | {} bytes",
                    checkpoint.checkpoint_id,
                    checkpoint.tick,
                    checkpoint.agent_count,
                    checkpoint.byte_size,
                )));
                rows.push(PanelRow::text(format!(
                    "Saved world digest: {}",
                    checkpoint.world_digest,
                )));
            }
        }
        rows.push(PanelRow::text(format!("Save request: {}", save.request_id)));
    }
    rows.push(PanelRow::text(
        "Review a saved world without changing the live simulation.",
    ));
    if let Some(saved) = model.off_page_checkpoint_save() {
        let selected = model.selected_checkpoint_metadata() == Some(saved);
        rows.push(PanelRow::workflow(
            if selected {
                format!("Last save selected | tick {}", saved.tick)
            } else {
                format!("Select last save | tick {}", saved.tick)
            },
            LabAction::SelectCheckpoint(saved.checkpoint_id.clone()),
            idle && !selected,
        ));
    }
    if let (Some(cut), Some(action)) = (
        model.selected_checkpoint_metadata(),
        model.checkpoint_review_action(),
    ) {
        rows.push(PanelRow::workflow(
            format!(
                "Review tick {} | {} agents in World",
                cut.tick, cut.agent_count
            ),
            action,
            idle,
        ));
    }
    rows.push(PanelRow::workflow(
        "Replay / seek from selected checkpoint",
        LabAction::OpenReplay,
        model.selected_checkpoint_metadata().is_some(),
    ));
    rows.push(PanelRow::workflow(
        "Configure a checkpoint study",
        LabAction::NewCheckpointBranch,
        model.selected_checkpoint_metadata().is_some()
            || model
                .latest_branch_creation
                .as_ref()
                .is_some_and(|creation| {
                    !matches!(&creation.state, LabBranchCreationState::Created { .. })
                }),
    ));
    rows.push(PanelRow::workflow(
        "Retained checkpoint studies",
        LabAction::CheckpointBranchesPage(None),
        model.submit.is_some(),
    ));
    let Some(page) = &model.checkpoints else {
        rows.push(PanelRow::text("No checkpoint page has been observed yet."));
        return;
    };
    rows.push(PanelRow::text(format!(
        "{} checkpoints | {} / {} retained bytes",
        page.total, page.retained_bytes, page.max_bytes,
    )));
    if page.items.is_empty() && model.off_page_checkpoint_save().is_none() {
        rows.push(PanelRow::text("No checkpoints are retained for this run."));
    }
    for checkpoint in &page.items {
        let selected = model.selected_checkpoint.as_ref() == Some(&checkpoint.checkpoint_id);
        rows.push(PanelRow::workflow(
            format!(
                "{}{} | tick {} | {} agents | {} bytes",
                if selected { "Selected: " } else { "" },
                checkpoint.checkpoint_id,
                checkpoint.tick,
                checkpoint.agent_count,
                checkpoint.byte_size,
            ),
            LabAction::SelectCheckpoint(checkpoint.checkpoint_id.clone()),
            true,
        ));
    }
    if let Some(checkpoint) = model.selected_checkpoint_metadata() {
        rows.push(PanelRow::text(format!(
            "Saved world digest: {}",
            checkpoint.world_digest
        )));
    }
    rows.push(PanelRow::workflow(
        "Previous checkpoints",
        LabAction::CheckpointsPage(previous_cursor(page.offset)),
        idle && page.offset > 0,
    ));
    rows.push(PanelRow::workflow(
        "Next checkpoints",
        LabAction::CheckpointsPage(page.next_cursor.clone()),
        idle && page.next_cursor.is_some(),
    ));
}

fn retained_focus(previous: &[PanelRow], next: &[PanelRow], focus: Option<usize>) -> Option<usize> {
    let action = previous.get(focus?)?.action.as_ref()?;
    next.iter()
        .position(|row| row.enabled && row.action.as_ref() == Some(action))
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct LabPanelInput<'w, 's> {
    roots: Query<'w, 's, Entity, With<LabPanelRoot>>,
    banners: Query<'w, 's, Entity, With<LabReviewBanner>>,
    headings: Query<'w, 's, Entity, With<LabWorldHeading>>,
    wheels: MessageReader<'w, 's, MouseWheel>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    bodies: Query<'w, 's, (&'static ComputedNode, &'static mut ScrollPosition), With<LabPanelBody>>,
    sizes: Query<'w, 's, &'static ComputedNode, With<LabRow>>,
}

/// Update the fixed widget pool. Stable observations do not mark text changed.
pub(super) fn refresh_panel(
    model: NonSend<LabWorkflows>,
    mut presentation: ResMut<LabPresentation>,
    ui: Option<ResMut<LabUi>>,
    mut nodes: Query<&mut Node>,
    mut rows: Query<(
        &mut LabRow,
        &Interaction,
        &mut BackgroundColor,
        &mut BorderColor,
    )>,
    mut texts: Query<&mut Text>,
    input: LabPanelInput,
) {
    let LabPanelInput {
        roots,
        banners,
        headings,
        mut wheels,
        keys,
        mut bodies,
        sizes,
    } = input;
    let Some(mut ui) = ui else {
        return;
    };
    let open = presentation.panel != LabPanel::Inactive;
    for entity in &roots {
        if let Ok(mut node) = nodes.get_mut(entity) {
            let display = if open { Display::Flex } else { Display::None };
            if node.display != display {
                node.display = display;
            }
        }
    }
    for entity in &headings {
        if let Ok(mut text) = texts.get_mut(entity) {
            set_hud_text_if_changed(
                &mut text,
                presentation
                    .review
                    .as_ref()
                    .map_or("Live world", ReviewFrame::heading)
                    .into(),
            );
        }
    }
    for entity in &banners {
        if let Ok(mut node) = nodes.get_mut(entity) {
            let display = if !open && presentation.review.is_some() {
                Display::Flex
            } else {
                Display::None
            };
            if node.display != display {
                node.display = display;
            }
        }
        if let (Some(review), Ok(mut text)) = (&presentation.review, texts.get_mut(entity)) {
            set_hud_text_if_changed(&mut text, review.return_label());
        }
    }
    let desired = if open {
        panel_rows(&model, &presentation)
    } else {
        Vec::new()
    };
    if ui.shown != desired {
        for (index, (entity, label)) in ui.rows.iter().copied().enumerate() {
            let value = desired.get(index);
            if ui.shown.get(index) == value {
                continue;
            }
            if let Ok(mut node) = nodes.get_mut(entity) {
                node.display = if value.is_some() {
                    Display::Flex
                } else {
                    Display::None
                };
            }
            if let Ok((mut row, _, _, _)) = rows.get_mut(entity) {
                row.action = value.and_then(|value| value.action.clone());
                row.enabled = value.is_some_and(|value| value.enabled);
            }
            if let Ok(mut text) = texts.get_mut(label) {
                set_hud_text_if_changed(
                    &mut text,
                    value.map_or_else(String::new, |value| value.text.clone()),
                );
            }
        }
        // Async notices and detail rows can change offsets. Focus follows the
        // same enabled action, never whichever button inherits its row number.
        let focus = retained_focus(&ui.shown, &desired, presentation.focus);
        if presentation.focus != focus {
            presentation.focus = focus;
            presentation.focus_changed = true;
        }
        ui.shown = desired;
    }
    for (row, interaction, mut background, mut border) in &mut rows {
        let focused = presentation.focus == Some(row.index) && row.enabled;
        let color = if row.action.is_none() {
            Color::NONE
        } else if !row.enabled {
            Color::srgba(0.10, 0.13, 0.12, 0.65)
        } else if focused || *interaction != Interaction::None {
            follow_hover_color()
        } else {
            follow_idle_color()
        };
        if background.0 != color {
            background.0 = color;
        }
        let color = BorderColor::all(if focused {
            Color::srgb(0.75, 0.91, 0.65)
        } else {
            Color::NONE
        });
        if *border != color {
            *border = color;
        }
    }
    let wheel_pixels: f32 = wheels
        .read()
        .filter(|wheel| wheel.y.is_finite())
        .map(|wheel| match wheel.unit {
            MouseScrollUnit::Line => wheel.y.clamp(-100.0, 100.0) * 40.0,
            MouseScrollUnit::Pixel => wheel.y.clamp(-4000.0, 4000.0),
        })
        .sum();
    if !open {
        return;
    }
    let mut heights = [0.0_f32; MAX_PANEL_ROWS];
    for (index, (entity, _)) in ui.rows.iter().enumerate() {
        if let Ok(size) = sizes.get(*entity) {
            heights[index] = size.size.y * size.inverse_scale_factor;
        }
    }
    for (computed, mut scroll) in &mut bodies {
        let viewport = computed.size.y * computed.inverse_scale_factor;
        let limit = ((computed.content_size.y - computed.size.y).max(0.0)
            * computed.inverse_scale_factor)
            .max(0.0);
        let page = if keys.just_pressed(KeyCode::PageDown) {
            viewport * 0.8
        } else if keys.just_pressed(KeyCode::PageUp) {
            -viewport * 0.8
        } else {
            0.0
        };
        scroll.0.y = (scroll.0.y - wheel_pixels + page).clamp(0.0, limit);
        if presentation.focus_changed
            && let Some(index) = presentation.focus
            && heights.get(index).is_some_and(|height| *height > 0.0)
        {
            let top: f32 = heights[..index].iter().map(|height| height + ROW_GAP).sum();
            let bottom = top + heights[index];
            if top < scroll.0.y {
                scroll.0.y = top;
            }
            if bottom > scroll.0.y + viewport {
                scroll.0.y = (bottom - viewport).max(0.0);
            }
            scroll.0.y = scroll.0.y.clamp(0.0, limit);
            presentation.focus_changed = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain_tests::{motion_test_source, sample_world_snapshot};
    use scriptbots_runtime::lab_workflows::{
        LAB_MAX_EXPERIMENT_FAMILIES, LAB_MAX_VARIANTS, LabBranchCapabilities, LabBranchCreation,
        LabBranchDivergence, LabBranchDraft, LabBranchOutcome, LabBranchPopulationDifference,
        LabBranchRecovery, LabBranchReport, LabCheckpoint, LabCheckpointBranch,
        LabCheckpointBranchPage, LabCheckpointPage, LabCheckpointSave, LabComparison,
        LabExperiment, LabExperimentCreation, LabExperimentDraft, LabExperimentPage,
        LabExperimentParameter, LabExperimentParameterCapability, LabExperimentSummary,
        LabVariantProgress, LabWorkflowRequest, LabWorkflowResponse,
    };
    use scriptbots_runtime::{HostCore, HostCoreOptions};

    fn live_frame(tick: u64) -> WorldSnapshot {
        let mut frame = sample_world_snapshot();
        frame.tick = tick;
        frame.revision = tick;
        motion_test_source(&mut frame);
        frame
    }

    #[test]
    fn replay_controls_accept_ordered_exact_ticks_and_preserve_the_displayed_world() {
        use scriptbots_runtime::lab_workflows::LabReplayCapabilities;

        let frame = |tick: u64| {
            let mut world = WorldState::new(scriptbots_core::ScriptBotsConfig {
                rng_seed: Some(17),
                world_width: 80,
                world_height: 80,
                food_cell_size: 40,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                closed: true,
                ..default()
            })
            .unwrap();
            for _ in 0..tick {
                world.step().unwrap();
            }
            let digest = world.world_digest_v1().unwrap().overall;
            let snapshot = HostCore::new(
                HostSessionId::new(717),
                world,
                HostCoreOptions {
                    capture_agent_visuals: true,
                    ..default()
                },
            )
            .unwrap()
            .latest_snapshot();
            (snapshot, digest)
        };
        let (saved, saved_digest) = frame(0);
        let (target_twelve, _) = frame(12);
        let (target_thirteen, _) = frame(13);
        let (live, live_digest) = frame(20);
        let (newest, _) = frame(21);
        let session = live.session_id;
        let checkpoint = LabCheckpoint {
            checkpoint_id: "replay-saved-source".into(),
            tick: 0,
            agent_count: saved.world.agents.len(),
            byte_size: 64,
            world_digest: saved_digest,
        };
        let selected = checkpoint.clone();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        let (started, observed) = mpsc::channel();
        let (release, released) = mpsc::channel::<bool>();
        let released = Mutex::new(released);
        // Explicit service double around real host publications: this exercises the
        // shipped ECS input/projection path, not replay science or hardware pixels.
        let provider: LabWorkflowSubmit = Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ListCheckpoints { .. } => {
                    LabWorkflowResponse::Checkpoints(LabCheckpointPage {
                        items: vec![selected.clone()],
                        total: 1,
                        offset: 0,
                        next_cursor: None,
                        retained_bytes: 64,
                        max_bytes: 1_024,
                    })
                }
                LabWorkflowRequest::ReplayCapabilities => {
                    LabWorkflowResponse::ReplayCapabilities(LabReplayCapabilities {
                        session_id: session,
                        observed_tick: 20,
                        max_verification_ticks: 32,
                    })
                }
                request @ LabWorkflowRequest::ReviewReplay { .. } => {
                    recorded.lock().unwrap().push(request.clone());
                    started.send(()).unwrap();
                    if !released
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap()
                    {
                        return Err(
                            "Replay differs from the captured-current scientific digest; earliest divergent tick is unknown."
                                .into(),
                        );
                    }
                    let LabWorkflowRequest::ReviewReplay {
                        session_id,
                        checkpoint,
                        target_tick,
                    } = request
                    else {
                        unreachable!("matched replay request")
                    };
                    let snapshot = match target_tick {
                        12 => Arc::clone(&target_twelve),
                        13 => Arc::clone(&target_thirteen),
                        other => panic!("unexpected requested target {other}"),
                    };
                    LabWorkflowResponse::ReplayFrame(LabReplayReview {
                        summary: LabReplaySummary {
                            session_id,
                            checkpoint,
                            target_tick,
                            verification: LabReplayVerification::CapturedInterval {
                                verified_through_tick: 20,
                                captured_current_digest: live_digest.clone(),
                            },
                        },
                        snapshot,
                    })
                }
                other => panic!("unexpected replay UI request: {other:?}"),
            })
        });
        let mut presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(
            WorldSnapshot::from_snapshot(&live).unwrap(),
            &mut state,
            &mut motion,
        );
        presentation.source_changed = false;
        let mut model = consumer(Some(provider));
        model.synchronize(session, LabPanel::Checkpoints);
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_message::<KeyboardInput>()
            .add_systems(Update, update);
        let window = app.world_mut().spawn_empty().id();
        let button = app
            .world_mut()
            .spawn((LabRow::default(), Interaction::None))
            .id();
        let press = |app: &mut App, action: PanelAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .into_iter()
            .find(|row| row.action.as_ref() == Some(&action))
            .expect("production replay control");
            assert!(row.enabled, "enabled replay control: {}", row.text);
            app.world_mut().entity_mut(button).insert((
                LabRow {
                    index: 0,
                    action: row.action,
                    enabled: row.enabled,
                },
                Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
        };
        let type_digits = |app: &mut App, digits: &str| {
            {
                let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
                for byte in digits.bytes() {
                    let physical = [
                        KeyCode::Digit0,
                        KeyCode::Digit1,
                        KeyCode::Digit2,
                        KeyCode::Digit3,
                        KeyCode::Digit4,
                        KeyCode::Digit5,
                        KeyCode::Digit6,
                        KeyCode::Digit7,
                        KeyCode::Digit8,
                        KeyCode::Digit9,
                    ][usize::from(byte - b'0')];
                    let text = char::from(byte).to_string();
                    messages.write(KeyboardInput {
                        key_code: physical,
                        logical_key: LogicalKey::Character(text.clone().into()),
                        state: ButtonState::Pressed,
                        text: Some(text.into()),
                        repeat: false,
                        window,
                    });
                }
            }
            // All digits arrive before one update, so a render-captured buffer
            // would lose all but the final digit and fail this real input path.
            app.update();
        };
        let key = |app: &mut App, logical_key: LogicalKey, key_code: KeyCode| {
            app.world_mut()
                .resource_mut::<Messages<KeyboardInput>>()
                .write(KeyboardInput {
                    key_code,
                    logical_key,
                    state: ButtonState::Pressed,
                    text: None,
                    repeat: false,
                    window,
                });
            app.update();
        };
        let wait_idle = |app: &mut App| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                app.update();
                if !app.world().non_send_resource::<LabWorkflows>().is_busy() {
                    break;
                }
                assert!(Instant::now() < deadline, "native replay worker deadline");
                std::thread::yield_now();
            }
        };
        wait_idle(&mut app);
        press(
            &mut app,
            PanelAction::Workflow(LabAction::SelectCheckpoint(
                checkpoint.checkpoint_id.clone(),
            )),
        );
        press(&mut app, PanelAction::Workflow(LabAction::OpenReplay));
        wait_idle(&mut app);
        press(&mut app, PanelAction::EditReplayTarget);
        type_digits(&mut app, "18446744073709551616");
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .replay_tick_text,
            "18446744073709551616",
        );
        assert!(
            !app.world()
                .non_send_resource::<LabWorkflows>()
                .can_seek_replay()
        );
        key(&mut app, LogicalKey::Enter, KeyCode::Enter);
        assert!(calls.lock().unwrap().is_empty(), "overflow cannot seek");
        key(&mut app, LogicalKey::Delete, KeyCode::Delete);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ControlLeft);
        {
            let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
            for (key_code, logical_key, text) in [
                (
                    KeyCode::Digit7,
                    LogicalKey::Character("7".into()),
                    Some("7".into()),
                ),
                (KeyCode::ControlLeft, LogicalKey::Control, None),
            ] {
                messages.write(KeyboardInput {
                    key_code,
                    logical_key,
                    state: ButtonState::Pressed,
                    text,
                    repeat: false,
                    window,
                });
            }
        }
        app.update();
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .replay_tick_text,
            "7",
            "a modifier pressed later in the same batch must not suppress an earlier digit",
        );
        app.insert_resource(ButtonInput::<KeyCode>::default());
        {
            let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
            for (key_code, logical_key, state, text) in [
                (
                    KeyCode::ControlLeft,
                    LogicalKey::Control,
                    ButtonState::Released,
                    None,
                ),
                (
                    KeyCode::ControlLeft,
                    LogicalKey::Control,
                    ButtonState::Pressed,
                    None,
                ),
                (
                    KeyCode::KeyA,
                    LogicalKey::Character("a".into()),
                    ButtonState::Pressed,
                    Some("a".into()),
                ),
                (
                    KeyCode::ControlLeft,
                    LogicalKey::Control,
                    ButtonState::Released,
                    None,
                ),
                (
                    KeyCode::Digit1,
                    LogicalKey::Character("1".into()),
                    ButtonState::Pressed,
                    Some("1".into()),
                ),
                (
                    KeyCode::Digit2,
                    LogicalKey::Character("2".into()),
                    ButtonState::Pressed,
                    Some("2".into()),
                ),
            ] {
                messages.write(KeyboardInput {
                    key_code,
                    logical_key,
                    state,
                    text,
                    repeat: false,
                    window,
                });
            }
        }
        app.update();
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .parsed_replay_tick(),
            Some(12),
            "ordered Ctrl+A, release, and digits replace the exact current draft",
        );
        let return_live_row = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        )
        .into_iter()
        .find(|row| row.action == Some(PanelAction::Workflow(LabAction::ReturnLive)))
        .expect("production return-live row");
        app.insert_resource(LabUi {
            rows: Vec::new(),
            shown: vec![return_live_row],
        });
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::Enter);
            keys.press(KeyCode::Tab);
        }
        {
            let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
            for (logical_key, key_code) in [
                (LogicalKey::Enter, KeyCode::Enter),
                (LogicalKey::Tab, KeyCode::Tab),
            ] {
                messages.write(KeyboardInput {
                    key_code,
                    logical_key,
                    state: ButtonState::Pressed,
                    text: None,
                    repeat: false,
                    window,
                });
            }
        }
        app.update();
        app.insert_resource(ButtonInput::<KeyCode>::default());
        assert_eq!(app.world().resource::<LabPresentation>().focus, Some(0));
        // Enter belonged to the editor before Tab moved panel focus. It must
        // not activate the newly focused Return Live row and cancel this seek.
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(app.world().non_send_resource::<LabWorkflows>().is_busy());
        release.send(true).unwrap();
        wait_idle(&mut app);
        let presentation = app.world().resource::<LabPresentation>();
        assert_eq!(presentation.review.as_ref().unwrap().tick, 12);
        assert!(
            presentation
                .review
                .as_ref()
                .unwrap()
                .description()
                .contains("VERIFIED THROUGH CAPTURED TICK 20",)
        );
        assert_eq!(presentation.panel, LabPanel::Checkpoints);
        assert!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .viewing_replay
        );
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12
        );
        assert!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .owner_source
                .is_none()
        );
        assert!(!app.world().resource::<AgentMotionSettings>().enabled);
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            presentation,
        );
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(rows.iter().any(|row| row.text == "Last verified review"));
        assert!(
            rows.iter()
                .any(|row| row.text.contains("captured current tick 20"))
        );

        press(&mut app, PanelAction::Workflow(LabAction::ReplayStep(1)));
        let seek = app
            .world()
            .non_send_resource::<LabWorkflows>()
            .replay_seek_action()
            .unwrap();
        press(&mut app, PanelAction::Workflow(seek));
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        press(&mut app, PanelAction::EditReplayTarget);
        type_digits(&mut app, "14");
        assert!(app.world().non_send_resource::<LabWorkflows>().is_busy());
        release.send(true).unwrap();
        wait_idle(&mut app);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12
        );
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .replay_summary
                .as_ref()
                .unwrap()
                .target_tick,
            12
        );

        press(&mut app, PanelAction::EditReplayTarget);
        type_digits(&mut app, "13");
        key(&mut app, LogicalKey::Enter, KeyCode::Enter);
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(false).unwrap();
        wait_idle(&mut app);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12
        );
        assert!(
            panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .iter()
            .any(|row| row.text.contains("earliest divergent tick is unknown"))
        );

        key(&mut app, LogicalKey::Enter, KeyCode::Enter);
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        app.world_mut()
            .resource_scope(|world, mut presentation: Mut<LabPresentation>| {
                world.resource_scope(|world, mut state: Mut<SnapshotState>| {
                    let mut motion = world.resource_mut::<AgentMotionSettings>();
                    presentation.receive_live(
                        WorldSnapshot::from_snapshot(&newest).unwrap(),
                        &mut state,
                        &mut motion,
                    );
                });
            });
        press(&mut app, PanelAction::Workflow(LabAction::ReturnLive));
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            21
        );
        assert!(app.world().resource::<LabPresentation>().review.is_none());
        assert!(app.world().non_send_resource::<LabWorkflows>().is_busy());
        release.send(true).unwrap();
        wait_idle(&mut app);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            21
        );
        assert!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .owner_source
                .is_some()
        );
        assert!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .viewing_replay
        );
        assert_eq!(calls.lock().unwrap().len(), 4);
        assert!(matches!(
            &calls.lock().unwrap()[0],
            LabWorkflowRequest::ReviewReplay { session_id, checkpoint: observed, target_tick: 12 }
                if *session_id == session && observed == &checkpoint
        ));
    }

    #[test]
    fn artifact_panel_routes_frozen_exports_and_retains_late_historical_receipts() {
        use scriptbots_runtime::lab_workflows::{
            LabArtifact, LabArtifactExportReceipt, LabArtifactPage,
        };
        use std::time::{Duration, Instant};

        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let directory = std::env::temp_dir()
            .join("scriptbots-bevy-artifact-ui-test")
            .to_string_lossy()
            .into_owned();
        let items = (0..LAB_PAGE_SIZE)
            .map(|index| LabArtifact {
                artifact_id: format!("artifact-{index}"),
                filename: format!("report-{index}.json"),
                content_type: "application/json".into(),
                byte_size: if index + 1 == LAB_PAGE_SIZE {
                    LAB_MAX_ARTIFACT_BYTES as u64 + 1
                } else {
                    3
                },
                checksum_blake3: "a".repeat(64),
                checksum_sha256: "b".repeat(64),
                created_at_utc: "2026-11-23T00:00:00Z".into(),
                relative_path: format!("run-42/report-{index}.json"),
            })
            .collect::<Vec<_>>();
        let expected = items[0].clone();
        let page = LabArtifactPage {
            items,
            total: LAB_PAGE_SIZE + 1,
            offset: 0,
            next_cursor: Some(LAB_PAGE_SIZE.to_string()),
            export_directory: directory.clone(),
        };
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let (started, observed) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let released = std::sync::Mutex::new(released);
        // Explicit application-service double: this checks native UI routing and
        // retained worker evidence, not filesystem durability or GPU rendering.
        let mut model = consumer(Some(Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ListExperiments { .. } => {
                    LabWorkflowResponse::Experiments(LabExperimentPage {
                        items: Vec::new(),
                        total: 0,
                        offset: 0,
                        next_cursor: None,
                        reserved_run_slots: 0,
                        max_run_slots: 1,
                    })
                }
                LabWorkflowRequest::ListArtifacts { cursor } => {
                    assert!(cursor.is_none());
                    LabWorkflowResponse::Artifacts(page.clone())
                }
                request @ LabWorkflowRequest::ExportArtifact { .. } => {
                    recorded.lock().unwrap().push(request.clone());
                    started.send(()).unwrap();
                    match released
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                    {
                        Ok(true) => {}
                        Ok(false) => return Err("export readback checksum mismatch".into()),
                        Err(error) => return Err(format!("test release unavailable: {error}")),
                    }
                    let LabWorkflowRequest::ExportArtifact {
                        request_id,
                        session_id,
                        artifact,
                        export_directory,
                    } = request
                    else {
                        unreachable!("matched export request")
                    };
                    let capsule = std::path::Path::new(&export_directory).join(&request_id);
                    LabWorkflowResponse::ArtifactExported(LabArtifactExportReceipt {
                        output_path: capsule
                            .join(&artifact.filename)
                            .to_string_lossy()
                            .into_owned(),
                        manifest_path: capsule
                            .join("export-manifest.json")
                            .to_string_lossy()
                            .into_owned(),
                        request_id,
                        session_id,
                        artifact,
                        export_directory,
                    })
                }
                other => panic!("unexpected artifact UI request: {other:?}"),
            })
        })));
        model.synchronize(session, LabPanel::Experiments);
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        let button = app
            .world_mut()
            .spawn((LabRow::default(), Interaction::None))
            .id();
        let press = |app: &mut App, action: LabAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .into_iter()
            .find(|row| row.action == Some(PanelAction::Workflow(action.clone())))
            .expect("production artifact pane exposes the action");
            let enabled = row.enabled;
            app.world_mut().entity_mut(button).insert((
                LabRow {
                    index: 0,
                    action: row.action,
                    enabled,
                },
                Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
            enabled
        };
        let wait = |app: &mut App, ready: &dyn Fn(&LabWorkflows) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                app.update();
                let model = app.world().non_send_resource::<LabWorkflows>();
                if ready(model) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "artifact worker deadline: {:?}",
                    model.notice,
                );
                std::thread::yield_now();
            }
        };
        wait(&mut app, &|model| {
            model.experiments.is_some() && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::ArtifactsPage(None)));
        wait(&mut app, &|model| {
            model.artifacts.is_some() && !model.is_busy()
        });
        assert!(press(
            &mut app,
            LabAction::SelectArtifact(format!("artifact-{}", LAB_PAGE_SIZE - 1)),
        ));
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(rows.iter().any(|row| row.text.contains("exceeds the")));
        assert!(!rows.iter().any(|row| matches!(
            &row.action,
            Some(PanelAction::Workflow(LabAction::ExportArtifact { .. })),
        )));
        assert!(press(
            &mut app,
            LabAction::SelectArtifact(expected.artifact_id.clone()),
        ));
        let model = app.world().non_send_resource::<LabWorkflows>();
        let action = model.export_artifact_action().unwrap();
        assert_eq!(
            action,
            LabAction::ExportArtifact {
                session_id: session,
                artifact: expected.clone(),
                export_directory: directory.clone(),
            },
        );
        let rows = panel_rows(model, app.world().resource::<LabPresentation>());
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert_eq!(
            rows.iter()
                .filter(|row| matches!(
                    &row.action,
                    Some(PanelAction::Workflow(LabAction::SelectArtifact(_))),
                ))
                .count(),
            LAB_PAGE_SIZE,
        );
        let destination = rows
            .iter()
            .position(|row| row.text.starts_with("Destination:"))
            .unwrap();
        let export = rows
            .iter()
            .position(|row| row.text == "Export selected")
            .unwrap();
        assert!(
            destination < export,
            "review destination before the write action"
        );
        assert!(rows[destination].text.contains(&directory));
        assert!(
            rows.iter()
                .any(|row| row.text.contains(&expected.relative_path))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains(&expected.checksum_sha256))
        );
        assert!(press(&mut app, action.clone()));
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            !press(&mut app, action.clone()),
            "occupied worker disables another export",
        );
        release.send(false).unwrap();
        wait(&mut app, &|model| !model.is_busy());
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("export readback checksum mismatch"))
        );
        assert!(matches!(
            &app.world()
                .non_send_resource::<LabWorkflows>()
                .latest_artifact_export
                .as_ref()
                .unwrap()
                .state,
            LabArtifactExportState::Failed { .. },
        ));
        assert!(press(&mut app, action));
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        let pending_rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            pending_rows
                .iter()
                .any(|row| row.text.contains("export may still complete"))
        );
        app.world_mut().resource_mut::<LabPresentation>().panel = LabPanel::Narrative;
        let narrative_rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(narrative_rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CancelRequest))
                && row.text.contains("export may still complete")
        }));
        app.world_mut().resource_mut::<LabPresentation>().panel = LabPanel::Experiments;
        assert!(press(&mut app, LabAction::CancelRequest));
        assert!(app.world().non_send_resource::<LabWorkflows>().is_busy());
        app.world_mut().resource_mut::<LabPresentation>().source = Some(HostSessionId::new(999));
        app.update();
        assert!(app.world().non_send_resource::<LabWorkflows>().is_busy());
        release.send(true).unwrap();
        wait(&mut app, &|model| !model.is_busy());
        let receipt = {
            let model = app.world().non_send_resource::<LabWorkflows>();
            let LabArtifactExportState::Exported(receipt) =
                &model.latest_artifact_export.as_ref().unwrap().state
            else {
                panic!("matching late export receipt must remain inspectable");
            };
            assert_eq!(receipt.session_id, session);
            receipt.clone()
        };
        {
            let mut model = app.world_mut().non_send_resource_mut::<LabWorkflows>();
            // Reopen read-only history even after application services disappear.
            model.submit = None;
            model.dispatch(LabAction::ArtifactsPage(None));
        }
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(rows.len() <= MAX_PANEL_ROWS);
        for expected in [
            "Historical export",
            &receipt.output_path,
            &receipt.manifest_path,
        ] {
            assert!(
                rows.iter().any(|row| row.text.contains(expected)),
                "missing {expected}",
            );
        }
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12,
        );
    }

    fn saved_snapshot() -> Arc<RenderSnapshot> {
        let world = WorldState::new(scriptbots_core::ScriptBotsConfig {
            world_width: 80,
            world_height: 80,
            food_cell_size: 40,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            rng_seed: Some(17),
            ..default()
        })
        .expect("small world");
        HostCore::new(
            HostSessionId::new(71),
            world,
            HostCoreOptions {
                capture_agent_visuals: true,
                ..default()
            },
        )
        .expect("drawing host")
        .latest_snapshot()
    }

    fn narrative_record(tick: u64) -> scriptbots_core::narrative::EventRecord {
        scriptbots_core::narrative::EventRecord {
            schema_version: 1,
            tick: scriptbots_core::Tick(tick),
            kind: scriptbots_core::narrative::EventKind::PopulationCrash,
            severity: 0.7,
            magnitude: 70.0,
            window: (tick.saturating_sub(10), tick),
            metric: "population".into(),
            before: 100.0,
            after: 30.0,
            score: 9.5,
            subject: None,
            human_text: format!("t={tick} population fell 70% (100 -> 30)"),
        }
    }

    #[test]
    fn narrative_projection_shares_the_canonical_ring_and_observes_same_tick_changes() {
        let original = saved_snapshot();
        let mut snapshot = (*original).clone();
        let mut other_event = narrative_record(0);
        other_event.kind = scriptbots_core::narrative::EventKind::EnergyRecovery;
        other_event.metric = "mean_energy".into();
        other_event.human_text = "the exact second canonical event at this same tick".into();
        snapshot.narrative_events = Arc::new(vec![narrative_record(0), other_event]);
        snapshot.narrative_dropped_events = 40;
        let projected = WorldSnapshot::from_snapshot(&snapshot).unwrap();
        assert!(Arc::ptr_eq(
            &projected.narrative_events,
            &snapshot.narrative_events
        ));
        assert_eq!(projected.narrative_dropped_events, 40);
        assert!(!projected.same_render_content(&WorldSnapshot::from_snapshot(&original).unwrap()));
        let mut timeline = NarrativeTimeline::default();
        timeline.observe(&projected);
        assert_eq!(
            timeline
                .page()
                .iter()
                .map(|(ordinal, _)| *ordinal)
                .collect::<Vec<_>>(),
            [42, 41]
        );
        assert_eq!(timeline.record(42), snapshot.narrative_events.get(1));
        assert!(
            projected.events.is_empty(),
            "tick-summary activity is a separate feed"
        );
    }

    #[test]
    fn narrative_pages_and_selection_survive_new_events_and_refuse_evicted_identity() {
        let mut frame = live_frame(100);
        frame.narrative_events = Arc::new((1..=30).map(narrative_record).collect());
        let mut timeline = NarrativeTimeline::default();
        timeline.observe(&frame);
        assert_eq!(timeline.page().len(), NARRATIVE_PAGE_SIZE);
        assert_eq!(timeline.page().first().unwrap().0, 30);
        timeline.older();
        timeline.select(12);
        assert_eq!(timeline.page().first().unwrap().0, 18);
        assert_eq!(timeline.page().last().unwrap().0, 7);

        frame.narrative_events = Arc::new((1..=35).map(narrative_record).collect());
        timeline.observe(&frame);
        assert_eq!(
            timeline.page().first().unwrap().0,
            18,
            "new events must not move the page"
        );
        assert_eq!(timeline.selected, Some(12));
        timeline.older();
        assert_eq!(timeline.page().last().unwrap().0, 1);
        assert!(!timeline.can_show_older());
        timeline.newer();
        assert_eq!(timeline.page().first().unwrap().0, 18);
        timeline.newer();
        timeline.newer();
        assert_eq!(timeline.page().first().unwrap().0, 35);
        assert!(timeline.newest_on_page.is_none());

        timeline.newest_on_page = Some(18);
        frame.narrative_events = Arc::new((21..=35).map(narrative_record).collect());
        frame.narrative_dropped_events = 20;
        timeline.observe(&frame);
        assert_eq!(
            timeline.selected, None,
            "an evicted ordinal must not select a replacement"
        );
        assert_eq!(timeline.page().last().unwrap().0, 21);
        assert!(
            timeline
                .notice
                .as_ref()
                .unwrap()
                .contains("oldest available")
        );
        timeline.select(12);
        assert_eq!(timeline.selected, None);
        assert!(Arc::ptr_eq(&timeline.records, &frame.narrative_events));
    }

    #[test]
    fn narrative_owner_change_clears_selection_even_when_ticks_and_ordinals_repeat() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        let mut frame = live_frame(100);
        frame.narrative_events = Arc::new(vec![narrative_record(50)]);
        presentation.receive_live(frame.clone(), &mut state, &mut motion);
        presentation.narrative.select(1);
        presentation.narrative.newest_on_page = Some(1);
        frame.owner_source.as_mut().unwrap().0.session_id = HostSessionId::new(99);
        frame.narrative_events = Arc::new(vec![narrative_record(60)]);
        presentation.receive_live(frame, &mut state, &mut motion);
        assert_eq!(presentation.narrative.selected, None);
        assert!(presentation.narrative.newest_on_page.is_none());
        assert_eq!(presentation.narrative.record(1).unwrap().tick.0, 60);
        presentation.select_narrative(HostSessionId::new(71), 1);
        assert_eq!(
            presentation.narrative.selected, None,
            "a previous owner's button must be inert"
        );
        presentation.select_narrative(HostSessionId::new(99), 1);
        assert_eq!(presentation.narrative.selected, Some(1));
    }

    #[test]
    fn narrative_panel_is_bounded_and_readable_without_application_services() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Narrative,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        let mut frame = live_frame(100);
        frame.narrative_events = Arc::new((21..=100).map(narrative_record).collect());
        frame.narrative_dropped_events = 20;
        presentation.receive_live(frame, &mut state, &mut motion);
        presentation.narrative.select(100);
        let rows = panel_rows(&consumer(None), &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert_eq!(
            rows.iter()
                .filter(|row| matches!(&row.action, Some(PanelAction::SelectNarrative { .. })))
                .count(),
            NARRATIVE_PAGE_SIZE
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("t=100 population fell 70% (100 -> 30)"))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("Retention gap: 20"))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("Recorded window: ticks 90-100"))
        );
        assert!(
            !rows
                .iter()
                .any(|row| row.text.contains("services are unavailable"))
        );
        let expected = LabAction::ReviewEvent(LabEventIdentity {
            session_id: HostSessionId::new(71),
            ordinal: 100,
            tick: 100,
        });
        let review = rows
            .iter()
            .find(|row| row.action == Some(PanelAction::Workflow(expected.clone())))
            .expect("selected evidence has a source-bound review action");
        assert!(!review.enabled, "reconstruction needs application services");
        let services = consumer(Some(Arc::new(
            |_| Err("not submitted while drawing".into()),
        )));
        assert!(panel_rows(&services, &presentation).iter().any(|row| {
            row.action == Some(PanelAction::Workflow(expected.clone())) && row.enabled
        }));

        presentation.narrative.records = Arc::new(Vec::new());
        let rows = panel_rows(&consumer(None), &presentation);
        assert!(
            !rows
                .iter()
                .any(|row| matches!(&row.action, Some(PanelAction::SelectNarrative { .. })))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("No narrative events are retained"))
        );
    }

    #[test]
    fn narrative_shortcut_opens_the_existing_modal_and_captures_world_controls() {
        let mut app = App::new();
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::F8);
        app.insert_resource(keys)
            .init_resource::<LabPresentation>()
            .insert_resource(AgentMotionSettings { enabled: true })
            .init_resource::<SnapshotState>()
            .init_resource::<CameraRig>()
            .insert_non_send_resource(consumer(None))
            .add_systems(Update, update);
        app.update();
        let presentation = app.world().resource::<LabPresentation>();
        assert_eq!(presentation.panel, LabPanel::Narrative);
        assert!(presentation.keyboard_captured);
        assert!(!presentation.world_controls_allowed());
        assert!(!presentation.camera_controls_allowed());
    }

    #[test]
    fn checkpoint_review_keeps_latest_live_and_invalidates_equal_revision_caches() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        state.last_applied_revision = 1;
        state.last_applied_palette = Some(ColorPaletteMode::Natural);
        assert!(presentation.show_checkpoint(
            "saved-1".into(),
            &saved_snapshot(),
            &mut state,
            &mut motion
        ));
        let saved = state.latest.as_ref().unwrap();
        assert_eq!(saved.tick, 0);
        assert!(saved.owner_source.is_none());
        assert!(saved.motion.is_none());
        assert!(saved.paused && saved.reduced_motion);
        assert!(!motion.enabled);
        assert!(state.last_applied_palette.is_none());
        assert!(!presentation.world_controls_allowed());

        presentation.receive_live(live_frame(13), &mut state, &mut motion);
        presentation.receive_live(live_frame(29), &mut state, &mut motion);
        assert_eq!(state.latest.as_ref().unwrap().tick, 0);
        assert_eq!(presentation.live.as_ref().unwrap().tick, 29);
        state.last_applied_palette = Some(ColorPaletteMode::Natural);
        presentation.return_live(&mut state, &mut motion);
        assert_eq!(state.latest.as_ref().unwrap().tick, 29);
        assert!(state.latest.as_ref().unwrap().owner_source.is_some());
        assert!(presentation.live.is_none());
        assert!(presentation.review.is_none());
        assert!(state.last_applied_palette.is_none());
        assert!(motion.enabled);
        assert!(presentation.world_controls_allowed());
    }

    fn selected_event_review() -> LabEventReview {
        let mut snapshot = (*saved_snapshot()).clone();
        snapshot.session_id = HostSessionId::new(71);
        LabEventReview {
            event: LabEventIdentity {
                session_id: snapshot.session_id,
                ordinal: 1,
                tick: snapshot.world.tick,
            },
            record: narrative_record(snapshot.world.tick),
            checkpoint_id: "event-source-checkpoint".into(),
            base_tick: 0,
            snapshot: Arc::new(snapshot),
        }
    }

    #[test]
    fn event_review_preserves_source_provenance_and_returns_to_the_newest_live_world() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        let mut live = live_frame(12);
        live.narrative_events = Arc::new(vec![narrative_record(0)]);
        presentation.receive_live(live.clone(), &mut state, &mut motion);
        presentation.narrative.select(1);
        assert!(presentation.show_event_review(selected_event_review(), &mut state, &mut motion));
        let review = presentation.review.as_ref().unwrap();
        assert_eq!(review.heading(), "Event review");
        assert!(review.description().contains("EVENT #1 | TICK 0"));
        assert!(
            review
                .description()
                .contains("SOURCE CHECKPOINT event-source-checkpoint AT TICK 0")
        );
        assert!(review.description().contains("SESSION 71"));
        let historical = state.latest.as_ref().unwrap();
        assert_eq!(historical.tick, 0);
        assert!(historical.owner_source.is_none() && historical.motion.is_none());
        assert!(historical.paused && historical.reduced_motion);
        assert!(!motion.enabled && !presentation.world_controls_allowed());

        live.tick = 29;
        live.revision = 29;
        presentation.receive_live(live, &mut state, &mut motion);
        assert_eq!(state.latest.as_ref().unwrap().tick, 0);
        presentation.return_live(&mut state, &mut motion);
        assert_eq!(state.latest.as_ref().unwrap().tick, 29);
        assert!(state.latest.as_ref().unwrap().owner_source.is_some());
        assert!(presentation.review.is_none() && presentation.live.is_none());
        assert!(motion.enabled && presentation.world_controls_allowed());
    }

    #[test]
    fn event_review_refuses_changed_evidence_or_incomplete_visuals_without_replacing_live() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        let mut live = live_frame(12);
        live.narrative_events = Arc::new(vec![narrative_record(0)]);
        presentation.receive_live(live, &mut state, &mut motion);
        presentation.narrative.select(1);
        for mismatch in 0..6 {
            let mut review = selected_event_review();
            match mismatch {
                0 => review.event.ordinal += 1,
                1 => review.record.human_text = "different canonical evidence".into(),
                2 => Arc::make_mut(&mut review.snapshot).session_id = HostSessionId::new(99),
                3 => Arc::make_mut(&mut review.snapshot).world.tick += 1,
                4 => review.base_tick = review.event.tick + 1,
                5 => Arc::make_mut(&mut Arc::make_mut(&mut review.snapshot).layers.food)
                    .cells
                    .clear(),
                _ => unreachable!(),
            }
            assert!(
                !presentation.show_event_review(review, &mut state, &mut motion),
                "mismatch {mismatch} must be refused"
            );
            assert_eq!(state.latest.as_ref().unwrap().tick, 12);
            assert!(presentation.review.is_none() && presentation.live.is_none());
            assert!(motion.enabled);
        }
    }

    #[test]
    fn new_owner_session_leaves_saved_review_and_clears_old_retention() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        assert!(presentation.show_checkpoint(
            "saved-1".into(),
            &saved_snapshot(),
            &mut state,
            &mut motion
        ));
        presentation.source_changed = false;
        let mut reset = live_frame(1);
        reset.owner_source.as_mut().unwrap().0.session_id = HostSessionId::new(72);
        presentation.receive_live(reset, &mut state, &mut motion);
        assert_eq!(state.latest.as_ref().unwrap().tick, 1);
        assert!(presentation.source_changed);
        assert!(presentation.review.is_none());
        assert!(presentation.live.is_none());
        let previous_motion = motion.enabled;
        assert!(!presentation.show_checkpoint(
            "late".into(),
            &saved_snapshot(),
            &mut state,
            &mut motion
        ));
        assert_eq!(state.latest.as_ref().unwrap().tick, 1);
        assert!(presentation.review.is_none() && presentation.live.is_none());
        assert_eq!(motion.enabled, previous_motion);
    }

    #[test]
    fn incomplete_checkpoint_preserves_live_projection() {
        let mut presentation = LabPresentation::default();
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        let mut saved = (*saved_snapshot()).clone();
        Arc::make_mut(&mut saved.layers.food).cells.clear();
        assert!(!presentation.show_checkpoint("broken".into(), &saved, &mut state, &mut motion));
        assert_eq!(state.latest.as_ref().unwrap().tick, 12);
        assert!(presentation.review.is_none());
        assert!(presentation.live.is_none());
        assert!(motion.enabled);
    }

    #[test]
    fn variant_page_reaches_final_variant_without_growing_the_widget_pool() {
        let mut model = consumer(Some(Arc::new(|_| Err("not used".into()))));
        model.selected_experiment = Some("cohort".into());
        model.batch = Some(LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: "cohort".into(),
                status: "completed".into(),
                total_runs: LAB_MAX_VARIANTS,
                completed_runs: LAB_MAX_VARIANTS,
                failed_runs: 0,
            },
            plan_digest: "verified-plan".into(),
            generation: 3,
            variants: (0..LAB_MAX_VARIANTS)
                .map(|index| LabVariantProgress {
                    variant_id: format!("variant-{index}"),
                    brain_family: "mlp".into(),
                    total_runs: 1,
                    completed_runs: 1,
                    failed_runs: 0,
                    running_runs: 0,
                })
                .collect(),
            error_reason: None,
        });
        let presentation = LabPresentation {
            panel: LabPanel::Experiments,
            source: Some(HostSessionId::new(1)),
            ..default()
        };
        let last_variant = format!("variant-{} |", LAB_MAX_VARIANTS - 1);
        let first = panel_rows(&model, &presentation);
        assert!(first.iter().any(|row| row.text.starts_with("variant-0 |")));
        assert!(!first.iter().any(|row| row.text.starts_with(&last_variant)));
        model.dispatch(LabAction::VariantsPage(
            LAB_MAX_VARIANTS - VARIANTS_PER_PAGE,
        ));
        let last = panel_rows(&model, &presentation);
        assert!(last.iter().any(|row| row.text.starts_with(&last_variant)));
        assert!(!last.iter().any(|row| row.text.starts_with("variant-0 |")));
        assert!(first.len() <= MAX_PANEL_ROWS && last.len() <= MAX_PANEL_ROWS);
    }

    #[test]
    fn family_report_pages_complete_metric_rows_within_the_fixed_widget_pool() {
        use scriptbots_runtime::lab_workflows::{LabComparisonFamily, LabComparisonInference};

        let mut model = consumer(Some(Arc::new(|_| Err("paging must not call the provider".into()))));
        model.synchronize(HostSessionId::new(1), LabPanel::Experiments);
        model.selected_experiment = Some("family-cohort".into());
        model.baseline = Some("baseline".into());
        model.challenger = Some("arm-1".into());
        model.batch = Some(LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: "family-cohort".into(),
                status: "completed".into(),
                total_runs: 6,
                completed_runs: 6,
                failed_runs: 0,
            },
            plan_digest: "family-plan".into(),
            generation: 3,
            variants: ["baseline", "arm-1", "arm-2"].into_iter().map(|id| LabVariantProgress {
                variant_id: id.into(),
                brain_family: "mlp".into(),
                total_runs: 2,
                completed_runs: 2,
                failed_runs: 0,
                running_runs: 0,
            }).collect(),
            error_reason: None,
        });
        let comparisons = ["arm-1", "arm-2"].into_iter().flat_map(|challenger| {
            LabMetric::ALL.into_iter().map(move |metric| LabComparison {
                experiment_id: "family-cohort".into(),
                baseline_variant: "baseline".into(),
                challenger_variant: challenger.into(),
                metric,
                endpoint_tick: 12,
                matched_seeds: vec![7, 11],
                mean_difference: 0.0,
                ci_95: Some((0.0, 0.0)),
                standardized_effect: None,
                p_value: Some(1.0),
                adjusted_p_value: Some(1.0),
                descriptive_only: false,
                underpowered_reason: Some("two independent seed pairs".into()),
                undefined_effect_reason: Some("zero_variance".into()),
                plan_digest: "family-plan".into(),
                status_generation: 3,
            })
        }).collect();
        model.comparison_family = Some(LabComparisonFamily {
            schema_version: 1,
            experiment_id: "family-cohort".into(),
            baseline_variant: "baseline".into(),
            challenger_variants: vec!["arm-1".into(), "arm-2".into()],
            metrics: LabMetric::ALL.to_vec(),
            endpoint_tick: 12,
            matched_seeds: vec![7, 11],
            plan_digest: "family-plan".into(),
            status_generation: 3,
            correction: "benjamini_hochberg".into(),
            alpha: 0.05,
            alternative: "two_sided".into(),
            bootstrap_iterations: 2_000,
            permutation_iterations: 4_000,
            resampling_seed: 0x7453,
            recommended_pairs: 10,
            inference: Some(LabComparisonInference {
                p_value_procedure: "paired_sign_flip_exact".into(),
                sign_assignments_evaluated: 4,
                confidence_interval_procedure: "percentile_bootstrap".into(),
            }),
            comparisons,
        });
        let presentation = LabPresentation {
            panel: LabPanel::Experiments,
            source: Some(HostSessionId::new(1)),
            ..default()
        };
        let first = panel_rows(&model, &presentation);
        for metric in LabMetric::ALL {
            assert!(first.iter().any(|row| {
                row.text.starts_with(&format!("arm-1 · {}:", metric.label()))
            }));
            assert!(!first.iter().any(|row| {
                row.text.starts_with(&format!("arm-2 · {}:", metric.label()))
            }));
        }
        let next = first.iter().find(|row| {
            row.enabled && row.action == Some(PanelAction::Workflow(
                LabAction::ComparisonFamilyPage(COMPARISONS_PER_PAGE),
            ))
        }).expect("the displayed report has a reachable next page");
        let Some(PanelAction::Workflow(action)) = next.action.clone() else {
            panic!("expected comparison page action");
        };
        model.dispatch(action);
        let last = panel_rows(&model, &presentation);
        for metric in LabMetric::ALL {
            assert!(last.iter().any(|row| {
                row.text.starts_with(&format!("arm-2 · {}:", metric.label()))
            }));
            assert!(!last.iter().any(|row| {
                row.text.starts_with(&format!("arm-1 · {}:", metric.label()))
            }));
        }
        assert!(first.len() <= MAX_PANEL_ROWS && last.len() <= MAX_PANEL_ROWS);
        assert!(!model.is_busy(), "paging a retained matrix must not start another read");
        model.dispatch(LabAction::ClearComparisonFamily);
        assert!(model.comparison_family.is_none());
        assert_eq!(model.baseline.as_deref(), Some("baseline"));
        assert!(panel_rows(&model, &presentation).iter().any(|row| {
            row.enabled && row.action == Some(PanelAction::Workflow(
                LabAction::CompareFamily { all_metrics: true },
            ))
        }), "returning to setup restores the whole-family action");
    }

    #[test]
    fn metric_buttons_and_keyboard_compare_use_the_selected_scientific_endpoint() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let (submitted, requests) = std::sync::mpsc::channel();
        let mut model = consumer(Some(Arc::new(move |request| {
            let LabWorkflowRequest::Compare {
                experiment_id,
                baseline_variant,
                challenger_variant,
                metric,
            } = request
            else {
                panic!("the complete fixture needs only a comparison request");
            };
            submitted.send(metric).unwrap();
            Ok(LabWorkflowResponse::Comparison(LabComparison {
                experiment_id,
                baseline_variant,
                challenger_variant,
                metric,
                endpoint_tick: 12,
                matched_seeds: vec![17],
                mean_difference: 0.125,
                ci_95: None,
                standardized_effect: None,
                p_value: None,
                adjusted_p_value: None,
                descriptive_only: true,
                underpowered_reason: Some("one independent seed pair".into()),
                undefined_effect_reason: Some("one observation".into()),
                plan_digest: "metric-plan".into(),
                status_generation: 1,
            }))
        })));
        model.synchronize(session, LabPanel::Experiments);
        model.selected_experiment = Some("metric-cohort".into());
        model.baseline = Some("baseline".into());
        model.challenger = Some("challenger".into());
        model.batch = Some(LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: "metric-cohort".into(),
                status: "completed".into(),
                total_runs: 2,
                completed_runs: 2,
                failed_runs: 0,
            },
            plan_digest: "metric-plan".into(),
            generation: 1,
            variants: ["baseline", "challenger"]
                .into_iter()
                .map(|id| LabVariantProgress {
                    variant_id: id.into(),
                    brain_family: "mlp".into(),
                    total_runs: 1,
                    completed_runs: 1,
                    failed_runs: 0,
                    running_runs: 0,
                })
                .collect(),
            error_reason: None,
        });
        let rows = panel_rows(&model, &presentation);
        assert_eq!(
            rows.iter()
                .filter(|row| {
                    matches!(
                        &row.action,
                        Some(PanelAction::Workflow(LabAction::Metric(_)))
                    )
                })
                .count(),
            LabMetric::ALL.len()
        );
        let energy_action = PanelAction::Workflow(LabAction::Metric(LabMetric::AverageEnergy));
        let energy = rows
            .iter()
            .find(|row| row.action.as_ref() == Some(&energy_action))
            .unwrap();
        assert!(energy.enabled);
        assert!(energy.text.contains(LabMetric::AverageEnergy.unit()));
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        app.world_mut().spawn((
            LabRow {
                index: 0,
                action: energy.action.clone(),
                enabled: energy.enabled,
            },
            Interaction::Pressed,
        ));
        app.update();
        let model = app.world().non_send_resource::<LabWorkflows>();
        assert_eq!(model.metric, LabMetric::AverageEnergy);
        let rows = panel_rows(model, app.world().resource::<LabPresentation>());
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Selected: ") && row.action.as_ref() == Some(&energy_action)
        }));
        let compare = rows
            .iter()
            .position(|row| {
                row.enabled && row.action == Some(PanelAction::Workflow(LabAction::Compare))
            })
            .expect("selected endpoint has an enabled compare control");
        app.insert_resource(LabUi {
            rows: Vec::new(),
            shown: rows,
        });
        app.world_mut().resource_mut::<LabPresentation>().focus = Some(compare);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            requests
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap(),
            LabMetric::AverageEnergy
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            app.update();
            let model = app.world().non_send_resource::<LabWorkflows>();
            if !model.is_busy() {
                let comparison = model.comparison.as_ref().expect("matching endpoint result");
                assert_eq!(comparison.metric, LabMetric::AverageEnergy);
                assert_eq!(comparison.mean_difference, 0.125);
                assert!(
                    panel_rows(model, app.world().resource::<LabPresentation>())
                        .iter()
                        .any(|row| row.text.contains(LabMetric::AverageEnergy.unit()))
                );
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "comparison worker did not finish"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12,
            "comparison input must not advance the live presentation"
        );
    }

    fn experiment_capabilities() -> LabExperimentCapabilities {
        LabExperimentCapabilities {
            families: vec!["mlp".into(), "dwraon".into(), "assembly".into()],
            treatment_parameters: LabExperimentParameter::ALL
                .into_iter()
                .map(|parameter| LabExperimentParameterCapability {
                    parameter,
                    baseline_value: 0.25,
                    min_value: 0.0,
                    max_value: 1.0,
                })
                .collect(),
            max_seed_count: 8,
            max_ticks_per_run: 10_000,
            max_total_ticks: 160_000,
            launch_description: "Fresh worlds with the fixture's declared founder recipe.".into(),
        }
    }

    fn created_experiment(experiment_id: &str, draft: &LabExperimentDraft) -> LabExperiment {
        LabExperiment {
            summary: LabExperimentSummary {
                experiment_id: experiment_id.into(),
                status: "completed".into(),
                total_runs: draft.seed_count * 2,
                completed_runs: draft.seed_count * 2,
                failed_runs: 0,
            },
            plan_digest: "created-plan".into(),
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
                completed_runs: draft.seed_count,
                failed_runs: 0,
                running_runs: 0,
            })
            .collect(),
            error_reason: None,
        }
    }

    #[test]
    fn failed_run_retry_row_captures_generation_and_rejects_a_stale_click() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let (send, calls) = std::sync::mpsc::channel();
        let mut model = consumer(Some(Arc::new(move |request| {
            send.send(request).unwrap();
            Err("fixture reply was lost".into())
        })));
        model.synchronize(session, LabPanel::Experiments);
        let mut failed = created_experiment("failed-batch", &LabExperimentDraft::default());
        failed.summary.status = "failed".into();
        failed.summary.completed_runs = failed.variants[0].total_runs;
        failed.summary.failed_runs = failed.variants[1].total_runs;
        failed.variants[1].completed_runs = 0;
        failed.variants[1].failed_runs = failed.variants[1].total_runs;
        model.selected_experiment = Some("failed-batch".into());
        model.batch = Some(failed);
        let rows = panel_rows(&model, &presentation);
        let row = rows
            .iter()
            .find(|row| row.text == "Retry failed runs")
            .unwrap();
        assert!(row.enabled);
        let Some(PanelAction::Workflow(action)) = &row.action else {
            panic!("retry must use the shared application worker");
        };
        assert!(matches!(action, LabAction::RetryFailedExperiment {
            session_id, expected_generation: 1, ..
        } if *session_id == session));
        model.batch.as_mut().unwrap().generation = 2;
        model.dispatch(action.clone());
        assert!(!model.is_busy());
        assert!(calls.try_recv().is_err());
        let action = model.failed_experiment_retry_action().unwrap();
        model.dispatch(action);
        assert!(matches!(
            calls
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap(),
            LabWorkflowRequest::RetryFailedExperiment {
                expected_generation: 2,
                ..
            }
        ));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while model.is_busy() {
            model.poll();
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(model.batch.is_none());
        assert!(
            panel_rows(&model, &presentation)
                .iter()
                .all(|row| row.text != "Retry failed runs")
        );
    }

    #[test]
    fn ecological_composer_buttons_keep_the_exact_question_through_retry_and_comparison() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_requests = Arc::clone(&requests);
        let retained = std::sync::Mutex::new(None::<(LabExperiment, LabExperimentDraft)>);
        let historical = created_experiment(
            "historical-unknown-design",
            &LabExperimentDraft {
                baseline_family: "mlp".into(),
                challenger_family: "dwraon".into(),
                ..LabExperimentDraft::default()
            },
        );
        let mut model = consumer(Some(Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ExperimentCapabilities => {
                    LabWorkflowResponse::ExperimentCapabilities(experiment_capabilities())
                }
                LabWorkflowRequest::ListExperiments { .. } => {
                    LabWorkflowResponse::Experiments(LabExperimentPage {
                        items: vec![historical.summary.clone()],
                        total: 1,
                        offset: 0,
                        next_cursor: None,
                        reserved_run_slots: 0,
                        max_run_slots: 1,
                    })
                }
                LabWorkflowRequest::CreateExperiment {
                    request_id,
                    session_id,
                    draft,
                } => {
                    assert_eq!(session_id, session);
                    draft.validate(&experiment_capabilities()).unwrap();
                    let first = {
                        let mut observed = observed_requests.lock().unwrap();
                        observed.push((request_id.clone(), session_id, draft.clone()));
                        observed.len() == 1
                    };
                    let mut retained = retained.lock().unwrap();
                    let (experiment, _) = retained
                        .get_or_insert_with(|| (created_experiment(&request_id, &draft), draft));
                    if first {
                        return Err("ecological admission response was lost".into());
                    }
                    LabWorkflowResponse::ExperimentCreated {
                        request_id,
                        session_id,
                        experiment: experiment.clone(),
                    }
                }
                LabWorkflowRequest::GetExperiment { experiment_id } => {
                    LabWorkflowResponse::Experiment(
                        if experiment_id == historical.summary.experiment_id {
                            historical.clone()
                        } else {
                            retained.lock().unwrap().as_ref().unwrap().0.clone()
                        },
                    )
                }
                LabWorkflowRequest::Compare {
                    experiment_id,
                    baseline_variant,
                    challenger_variant,
                    metric,
                } => {
                    let retained = retained.lock().unwrap();
                    let (experiment, draft) = retained.as_ref().unwrap();
                    assert_eq!(experiment_id, experiment.summary.experiment_id);
                    assert_eq!(baseline_variant, "baseline");
                    assert_eq!(challenger_variant, "challenger");
                    assert_eq!(metric, LabMetric::TotalEnergy);
                    LabWorkflowResponse::Comparison(LabComparison {
                        experiment_id,
                        baseline_variant,
                        challenger_variant,
                        metric,
                        endpoint_tick: draft.ticks_per_run,
                        matched_seeds: draft.seeds().unwrap(),
                        mean_difference: -0.25,
                        ci_95: Some((-0.25, -0.25)),
                        standardized_effect: None,
                        p_value: None,
                        adjusted_p_value: None,
                        descriptive_only: false,
                        underpowered_reason: Some("Small fixture cohort.".into()),
                        undefined_effect_reason: Some("Constant paired difference.".into()),
                        plan_digest: experiment.plan_digest.clone(),
                        status_generation: experiment.generation,
                    })
                }
                other => panic!("unexpected ecological request: {other:?}"),
            })
        })));
        model.synchronize(session, LabPanel::Experiments);
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        let button = app
            .world_mut()
            .spawn((LabRow::default(), Interaction::None))
            .id();
        let press = |app: &mut App, action: LabAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .into_iter()
            .find(|row| row.action == Some(PanelAction::Workflow(action.clone())))
            .expect("production ecological composer exposes this action");
            let enabled = row.enabled;
            app.world_mut().entity_mut(button).insert((
                LabRow {
                    index: 0,
                    action: row.action,
                    enabled,
                },
                Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
            enabled
        };
        let wait = |app: &mut App, ready: &dyn Fn(&LabWorkflows) -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                app.update();
                if ready(app.world().non_send_resource::<LabWorkflows>()) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "ecological result did not arrive"
                );
                std::thread::yield_now();
            }
        };
        assert!(press(&mut app, LabAction::NewExperiment));
        wait(&mut app, &|model| {
            model.experiment_capabilities.is_some() && !model.is_busy()
        });
        assert!(press(
            &mut app,
            LabAction::ExperimentDesign(LabExperimentDesign::EcologicalTreatment)
        ));
        assert!(press(&mut app, LabAction::DraftBaseline("dwraon".into())));
        assert!(press(
            &mut app,
            LabAction::TreatmentParameter(LabExperimentParameter::Metabolism)
        ));
        assert!(press(
            &mut app,
            LabAction::TreatmentParameter(LabExperimentParameter::MovementCost)
        ));
        assert!(press(&mut app, LabAction::TreatmentPercent(100)));
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("Unchanged-value control"))
        );
        assert!(!rows.iter().any(|row| matches!(
            &row.action,
            Some(PanelAction::Workflow(LabAction::DraftChallenger(_)))
        )));
        assert!(press(&mut app, LabAction::TreatmentPercent(50)));
        assert!(press(&mut app, LabAction::TreatmentPercent(60)));
        assert!(press(&mut app, LabAction::TreatmentTick(10)));
        assert!(press(&mut app, LabAction::TreatmentTick(11)));
        assert!(press(&mut app, LabAction::TicksPerRun(10)));
        assert!(!press(&mut app, LabAction::CreateExperiment));
        assert!(requests.lock().unwrap().is_empty());
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .experiment_draft
                .treatment
                .unwrap()
                .at_tick,
            11
        );
        assert!(press(&mut app, LabAction::TicksPerRun(100)));
        assert!(press(&mut app, LabAction::SeedCount(2)));
        let expected = app
            .world()
            .non_send_resource::<LabWorkflows>()
            .experiment_draft
            .clone();
        assert_eq!(expected.baseline_family, "dwraon");
        assert_eq!(expected.baseline_family, expected.challenger_family);
        assert_eq!(
            expected.treatment.unwrap(),
            LabExperimentTreatment {
                parameter: LabExperimentParameter::MovementCost,
                baseline_value: 0.25,
                scale_percent: 60,
                at_tick: 11,
            }
        );
        assert_eq!(
            expected.treatment.unwrap().value().unwrap(),
            f64::from(0.15_f32)
        );
        assert!(press(&mut app, LabAction::CreateExperiment));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .latest_experiment_creation
                    .as_ref()
                    .is_some_and(|creation| {
                        matches!(
                            &creation.state,
                            LabExperimentCreationState::Retryable { .. }
                        )
                    })
        });
        assert!(press(&mut app, LabAction::BackToExperiments));
        wait(&mut app, &|model| {
            model.experiments.is_some() && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::NewExperiment));
        wait(&mut app, &|model| {
            model.experiment_capabilities.is_some() && !model.is_busy()
        });
        for action in [
            LabAction::ExperimentDesign(LabExperimentDesign::BrainFamilies),
            LabAction::TreatmentParameter(LabExperimentParameter::FoodGrowth),
            LabAction::TreatmentPercent(100),
            LabAction::TreatmentTick(0),
            LabAction::DraftBaseline("mlp".into()),
        ] {
            assert!(!press(&mut app, action));
        }
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .experiment_draft,
            expected
        );
        assert!(press(&mut app, LabAction::CreateExperiment));
        wait(&mut app, &|model| {
            !model.is_busy() && !model.composing_experiment && model.batch.is_some()
        });
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            rows.iter()
                .any(|row| row.text == "Retained launch question:")
        );
        for line in expected.question_lines() {
            assert!(rows.iter().any(|row| row.text == line));
        }
        assert_eq!(
            rows.iter()
                .filter(|row| matches!(
                    &row.action,
                    Some(PanelAction::Workflow(LabAction::Metric(_)))
                ))
                .count(),
            LabMetric::ALL.len()
        );
        assert!(press(&mut app, LabAction::Metric(LabMetric::TotalEnergy)));
        assert!(press(&mut app, LabAction::Compare));
        wait(&mut app, &|model| {
            !model.is_busy() && model.comparison.is_some()
        });
        let model = app.world().non_send_resource::<LabWorkflows>();
        let comparison = model.comparison.as_ref().unwrap();
        assert_eq!(comparison.metric, LabMetric::TotalEnergy);
        assert_eq!(comparison.matched_seeds, [42, 43]);
        assert_eq!(comparison.endpoint_tick, 100);
        let rows = panel_rows(model, app.world().resource::<LabPresentation>());
        for line in comparison_lines(comparison) {
            assert!(rows.iter().any(|row| row.text == line));
        }
        assert!(press(&mut app, LabAction::AllExperiments));
        wait(&mut app, &|model| {
            !model.is_busy() && model.experiments.is_some()
        });
        assert!(press(
            &mut app,
            LabAction::SelectExperiment("historical-unknown-design".into())
        ));
        wait(&mut app, &|model| !model.is_busy() && model.batch.is_some());
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            !rows
                .iter()
                .any(|row| row.text == "Retained launch question:")
        );
        let observed = requests.lock().unwrap();
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0], observed[1]);
        assert_eq!(observed[0].2, expected);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12
        );
    }

    #[test]
    fn ecological_composer_bounds_include_frozen_foreign_question_and_review_banner() {
        let session = HostSessionId::new(71);
        let presentation = LabPresentation {
            panel: LabPanel::Experiments,
            source: Some(session),
            review: Some(ReviewFrame {
                source: ReviewSource::Checkpoint("saved-cut".into()),
                tick: 7,
            }),
            ..default()
        };
        let mut model = consumer(Some(Arc::new(|request| {
            assert!(matches!(
                request,
                LabWorkflowRequest::ExperimentCapabilities
            ));
            Err("current capabilities cannot be refreshed".into())
        })));
        model.synchronize(session, LabPanel::Experiments);
        model.composing_experiment = true;
        let families = (0..LAB_MAX_EXPERIMENT_FAMILIES)
            .map(|index| format!("family-{index}"))
            .collect::<Vec<_>>();
        let mut capabilities = experiment_capabilities();
        capabilities.families = families.clone();
        capabilities.max_seed_count = 128;
        capabilities.max_total_ticks = 2_560_000;
        for parameter in &mut capabilities.treatment_parameters {
            parameter.baseline_value = 0.5;
        }
        model.experiment_capabilities = Some(capabilities);
        model.experiment_draft = LabExperimentDraft {
            baseline_family: families[0].clone(),
            challenger_family: families[1].clone(),
            ..LabExperimentDraft::default()
        };
        let frozen = LabExperimentDraft {
            baseline_family: families[2].clone(),
            challenger_family: families[2].clone(),
            first_seed: u64::MAX - 127,
            seed_count: 128,
            ticks_per_run: 10_000,
            treatment: Some(LabExperimentTreatment {
                parameter: LabExperimentParameter::FoodGrowth,
                baseline_value: 0.25,
                scale_percent: 100,
                at_tick: 100,
            }),
        };
        model.latest_experiment_creation = Some(LabExperimentCreation {
            request_id: "retained-treatment".into(),
            session_id: HostSessionId::new(70),
            draft: frozen.clone(),
            state: LabExperimentCreationState::Pending,
        });
        model.dispatch(LabAction::Refresh);
        assert!(model.is_busy());
        model.set_notice(
            "Refreshing current capabilities while the previous-source question remains frozen.",
        );
        // The worst-case composer must still fit with a retained export receipt.
        // The receipt remains in its own view instead of consuming extra rows here.
        model.latest_artifact_export = Some(scriptbots_runtime::lab_workflows::LabArtifactExport {
            request_id: "previous-export".into(),
            session_id: HostSessionId::new(70),
            artifact: scriptbots_runtime::lab_workflows::LabArtifact {
                artifact_id: "previous-report".into(),
                filename: "report.json".into(),
                content_type: "application/json".into(),
                byte_size: 3,
                checksum_blake3: "a".repeat(64),
                checksum_sha256: "b".repeat(64),
                created_at_utc: "2026-11-23T00:00:00Z".into(),
                relative_path: "run-42/report.json".into(),
            },
            export_directory: std::env::temp_dir().to_string_lossy().into_owned(),
            state: LabArtifactExportState::Failed {
                reason: "Previous destination was unavailable.".into(),
            },
        });
        let rows = panel_rows(&model, &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(
            rows.iter()
                .any(|row| row.text.starts_with("DISPLAYING SAVED CHECKPOINT"))
        );
        assert!(
            rows.iter()
                .any(|row| row.action == Some(PanelAction::Workflow(LabAction::CancelRequest)))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.starts_with("Plan needs attention:"))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains(&u64::MAX.to_string()))
        );
        assert_eq!(
            rows.iter()
                .filter(|row| matches!(
                    &row.action,
                    Some(PanelAction::Workflow(LabAction::DraftBaseline(_)))
                ))
                .count(),
            LAB_MAX_EXPERIMENT_FAMILIES
        );
        for line in frozen.question_lines() {
            assert!(rows.iter().any(|row| row.text == line));
        }
        assert!(rows.iter().any(|row| row.action
            == Some(PanelAction::Workflow(LabAction::CreateExperiment))
            && !row.enabled));
        assert!(
            rows.iter()
                .filter(|row| matches!(
                    &row.action,
                    Some(PanelAction::Workflow(
                        LabAction::ExperimentDesign(_)
                            | LabAction::TreatmentParameter(_)
                            | LabAction::TreatmentPercent(_)
                            | LabAction::TreatmentTick(_)
                            | LabAction::DraftBaseline(_)
                    ))
                ))
                .all(|row| !row.enabled)
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while model.is_busy() {
            let _ = model.poll();
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let rows = panel_rows(&model, &presentation);
        for line in frozen.question_lines() {
            assert!(rows.iter().any(|row| row.text == line));
        }
        assert!(rows.iter().any(|row| row.action
            == Some(PanelAction::Workflow(LabAction::AbandonExperimentRequest))
            && row.enabled));
    }

    #[test]
    fn experiment_composer_buttons_keep_an_unconfirmed_plan_exact() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_requests = Arc::clone(&requests);
        let mut model = consumer(Some(Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ExperimentCapabilities => {
                    LabWorkflowResponse::ExperimentCapabilities(experiment_capabilities())
                }
                LabWorkflowRequest::ListExperiments { .. } => {
                    LabWorkflowResponse::Experiments(LabExperimentPage {
                        items: Vec::new(),
                        total: 0,
                        offset: 0,
                        next_cursor: None,
                        reserved_run_slots: 0,
                        max_run_slots: 1,
                    })
                }
                LabWorkflowRequest::CreateExperiment {
                    request_id,
                    session_id,
                    draft,
                } => {
                    let first_attempt = {
                        let mut observed = observed_requests.lock().unwrap();
                        observed.push((request_id.clone(), session_id, draft.clone()));
                        observed.len() == 1
                    };
                    if first_attempt {
                        return Err("experiment receipt is unconfirmed".into());
                    }
                    LabWorkflowResponse::ExperimentCreated {
                        experiment: created_experiment(&request_id, &draft),
                        request_id,
                        session_id,
                    }
                }
                other => panic!("unexpected composer request: {other:?}"),
            })
        })));
        model.synchronize(session, LabPanel::Experiments);
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        let button = app
            .world_mut()
            .spawn((LabRow::default(), Interaction::None))
            .id();
        let press = |app: &mut App, action: LabAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .into_iter()
            .find(|row| row.action == Some(PanelAction::Workflow(action.clone())))
            .expect("production composer exposes this action");
            let enabled = row.enabled;
            app.world_mut().entity_mut(button).insert((
                LabRow {
                    index: 0,
                    action: row.action,
                    enabled,
                },
                Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
            enabled
        };
        let wait = |app: &mut App, ready: &dyn Fn(&LabWorkflows) -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                app.update();
                if ready(app.world().non_send_resource::<LabWorkflows>()) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "experiment worker did not finish",
                );
                std::thread::yield_now();
            }
        };
        assert!(press(&mut app, LabAction::NewExperiment));
        wait(&mut app, &|model| {
            model.composing_experiment
                && model.experiment_capabilities.is_some()
                && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::DraftBaseline("dwraon".into())));
        assert!(press(
            &mut app,
            LabAction::DraftChallenger("assembly".into())
        ));
        assert!(press(&mut app, LabAction::FirstSeed(137)));
        // These values are reached through the adjacent-value controls, not presets.
        assert!(press(&mut app, LabAction::SeedCount(2)));
        assert!(press(&mut app, LabAction::TicksPerRun(10)));
        assert!(press(&mut app, LabAction::TicksPerRun(11)));
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(
            rows.iter()
                .any(|row| row.text == "Exact seeds in each arm: [137, 138]")
        );
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Review:")
                && row.text.contains("4 total runs")
                && row.text.contains("44 total scientific ticks")
        }));
        assert!(press(&mut app, LabAction::CreateExperiment));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .latest_experiment_creation
                    .as_ref()
                    .is_some_and(|creation| {
                        matches!(
                            &creation.state,
                            LabExperimentCreationState::Retryable { .. }
                        )
                    })
        });
        assert!(press(&mut app, LabAction::BackToExperiments));
        wait(&mut app, &|model| {
            model.experiments.is_some() && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::NewExperiment));
        wait(&mut app, &|model| {
            model.composing_experiment
                && model.experiment_capabilities.is_some()
                && !model.is_busy()
        });
        assert!(!press(&mut app, LabAction::TicksPerRun(1_000)));
        assert_eq!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .experiment_draft
                .ticks_per_run,
            11,
        );
        assert!(press(&mut app, LabAction::CreateExperiment));
        wait(&mut app, &|model| {
            !model.is_busy()
                && !model.composing_experiment
                && model.latest_experiment_creation.as_ref().is_some_and(|creation| {
                    matches!(&creation.state, LabExperimentCreationState::Created { experiment_id }
                        if model.selected_experiment.as_ref() == Some(experiment_id))
                })
        });
        let observed = requests.lock().unwrap();
        assert_eq!(observed.len(), 2);
        assert_eq!(
            observed[0], observed[1],
            "retry must retain source, identity and draft",
        );
        assert_eq!(observed[0].1, session);
        assert_eq!(observed[0].2.baseline_family, "dwraon");
        assert_eq!(observed[0].2.challenger_family, "assembly");
        assert_eq!(observed[0].2.seeds().unwrap(), [137, 138]);
        assert_eq!(observed[0].2.ticks_per_run, 11);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12,
            "experiment controls must not advance the live presentation",
        );
    }

    #[test]
    fn experiment_composer_bounds_and_foreign_receipt_preview_are_explicit() {
        let session = HostSessionId::new(71);
        let presentation = LabPresentation {
            panel: LabPanel::Experiments,
            source: Some(session),
            ..default()
        };
        let mut model = consumer(Some(Arc::new(|_| panic!("rendering cannot submit work"))));
        model.synchronize(session, LabPanel::Experiments);
        model.composing_experiment = true;
        let families = (0..LAB_MAX_EXPERIMENT_FAMILIES)
            .map(|index| format!("family-{index}"))
            .collect::<Vec<_>>();
        model.experiment_capabilities = Some(LabExperimentCapabilities {
            families: families.clone(),
            treatment_parameters: experiment_capabilities().treatment_parameters,
            max_seed_count: 128,
            max_ticks_per_run: 10_000,
            max_total_ticks: 2_560_000,
            launch_description: "Fresh fixture worlds; the live checkpoint is not inherited."
                .into(),
        });
        model.experiment_draft = LabExperimentDraft {
            baseline_family: families[0].clone(),
            challenger_family: families[1].clone(),
            first_seed: u64::MAX - 127,
            seed_count: 128,
            ticks_per_run: 10_000,
            treatment: None,
        };
        let rows = panel_rows(&model, &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert_eq!(
            rows.iter()
                .filter(|row| {
                    matches!(
                        &row.action,
                        Some(PanelAction::Workflow(
                            LabAction::DraftBaseline(_) | LabAction::DraftChallenger(_)
                        ))
                    )
                })
                .count(),
            LAB_MAX_EXPERIMENT_FAMILIES * 2,
        );
        assert!(rows.iter().any(|row| {
            row.text.contains("Exact seeds") && row.text.contains(&u64::MAX.to_string())
        }));
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CreateExperiment)) && row.enabled
        }));
        assert!(
            rows.iter()
                .any(|row| row.text == "One more seed" && !row.enabled)
        );
        assert!(
            rows.iter()
                .any(|row| row.text == "One more tick" && !row.enabled)
        );
        model.experiment_draft.first_seed = u64::MAX;
        let rows = panel_rows(&model, &presentation);
        assert!(
            rows.iter()
                .any(|row| row.text.starts_with("Seed schedule refused:"))
        );
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CreateExperiment)) && !row.enabled
        }));
        model.latest_experiment_creation = Some(LabExperimentCreation {
            request_id: "retained-previous-source".into(),
            session_id: HostSessionId::new(70),
            draft: LabExperimentDraft {
                baseline_family: families[2].clone(),
                challenger_family: families[3].clone(),
                first_seed: 137,
                seed_count: 2,
                ticks_per_run: 11,
                treatment: None,
            },
            state: LabExperimentCreationState::Pending,
        });
        let rows = panel_rows(&model, &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(
            rows.iter()
                .any(|row| row.text == "Application source session 71.")
        );
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Previous-source creation request")
                && row.text.contains("source session 70")
        }));
        assert!(
            rows.iter()
                .any(|row| row.text == "Exact seeds in each arm: [137, 138]")
        );
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Review:")
                && row.text.contains("baseline family-2")
                && row.text.contains("challenger family-3")
                && row.text.contains("44 total scientific ticks")
        }));
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::AbandonExperimentRequest))
                && row.enabled
        }));
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CreateExperiment)) && !row.enabled
        }));
        assert!(
            rows.iter()
                .filter(|row| {
                    matches!(
                        &row.action,
                        Some(PanelAction::Workflow(
                            LabAction::DraftBaseline(_)
                                | LabAction::DraftChallenger(_)
                                | LabAction::FirstSeed(_)
                                | LabAction::SeedCount(_)
                                | LabAction::TicksPerRun(_)
                        ))
                    )
                })
                .all(|row| !row.enabled)
        );
    }

    fn study_checkpoint_fixture() -> LabCheckpoint {
        LabCheckpoint {
            checkpoint_id: "saved-study-cut".into(),
            tick: 7,
            agent_count: 3,
            byte_size: 1_024,
            world_digest: "1111111111111111".into(),
        }
    }

    fn completed_study_fixture() -> (LabCheckpointBranch, LabBranchReport) {
        let checkpoint = study_checkpoint_fixture();
        let branch = LabCheckpointBranch {
            branch_id: "retained-study-1".into(),
            checkpoint_id: checkpoint.checkpoint_id,
            branch_name: LabBranchTreatment::FoodBloom.key().into(),
            status: "completed".into(),
            source_tick: checkpoint.tick,
            target_tick: 18,
            intervention_tick: Some(checkpoint.tick + 4),
            world_digest: checkpoint.world_digest.clone(),
            artifact_id: Some("retained-report-1".into()),
            error_reason: None,
        };
        // Both populations stay at three until the treatment loses one agent at the target.
        let population_samples =
            u32::try_from(branch.target_tick - branch.source_tick + 1).unwrap();
        let report = LabBranchReport {
            branch_id: branch.branch_id.clone(),
            artifact_id: branch.artifact_id.clone().unwrap(),
            base_seed: u64::MAX,
            source_tick: branch.source_tick,
            target_tick: branch.target_tick,
            source_world_digest: checkpoint.world_digest,
            source_byte_size: checkpoint.byte_size,
            source_checksum_blake3: "a".repeat(64),
            report_byte_size: 2_048,
            report_checksum_blake3: "b".repeat(64),
            report_checksum_sha256: "c".repeat(64),
            control: LabBranchOutcome {
                tick: branch.target_tick,
                population: 3,
                total_food: 4.0,
                total_energy: 6.0,
                average_health: Some(0.8),
                final_digest: "2222222222222222".into(),
                command_applied_tick: None,
                minimum_population: 3,
                extinction_tick: None,
                baseline_tick: branch.source_tick,
                baseline_population: 3,
                recovery_ratio: Some(1.0),
                recovery: LabBranchRecovery {
                    trough_tick: branch.source_tick,
                    threshold_population: 3,
                    recovered_at_end: true,
                    ticks_from_trough: Some(1),
                },
                population_difference: None,
                first_divergence: None,
            },
            treatment: Some(LabBranchOutcome {
                tick: branch.target_tick,
                population: 2,
                total_food: 6.0,
                total_energy: 4.0,
                average_health: Some(0.7),
                final_digest: "3333333333333333".into(),
                command_applied_tick: branch.intervention_tick,
                minimum_population: 2,
                extinction_tick: None,
                baseline_tick: branch.intervention_tick.unwrap(),
                baseline_population: 3,
                recovery_ratio: Some(2.0 / 3.0),
                recovery: LabBranchRecovery {
                    trough_tick: branch.target_tick,
                    threshold_population: 3,
                    recovered_at_end: false,
                    ticks_from_trough: None,
                },
                population_difference: Some(LabBranchPopulationDifference {
                    integrated_deficit: 1.0,
                    normalized_difference: 1.0 / (3.0 * f64::from(population_samples)),
                    terminal_gap: 1.0 / 3.0,
                    residual_deficit_fraction: 1.0,
                    exceeds_five_percent: true,
                }),
                first_divergence: Some(LabBranchDivergence {
                    tick: branch.intervention_tick.unwrap() + 1,
                    stage: "food".into(),
                    control_digest: "4444444444444444".into(),
                    branch_digest: "5555555555555555".into(),
                    command_applied_tick: branch.intervention_tick.unwrap(),
                    details: "Fixture's first differing food lane.".into(),
                }),
            }),
        };
        (branch, report)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn saved_archive_buttons_page_select_and_freeze_the_disclosed_brain_and_seed() {
        use scriptbots_runtime::lab_workflows::{
            LAB_ARCHIVE_PAGE_SIZE, LabArchiveAvailability, LabArchiveElite, LabArchiveMetadata,
            LabCheckpointArchive,
        };
        let mut presentation = LabPresentation { panel: LabPanel::Checkpoints, ..default() };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let checkpoint = study_checkpoint_fixture();
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let mut model = consumer(Some(Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ListCheckpoints { .. } => LabWorkflowResponse::Checkpoints(
                    LabCheckpointPage {
                        items: vec![checkpoint.clone()], total: 1, offset: 0, next_cursor: None,
                        retained_bytes: checkpoint.byte_size, max_bytes: 1_000_000,
                    },
                ),
                LabWorkflowRequest::BranchCapabilities => LabWorkflowResponse::BranchCapabilities(
                    LabBranchCapabilities { max_ticks: 10_000, max_population: 10_000 },
                ),
                LabWorkflowRequest::CheckpointArchive { checkpoint: source, cursor } => {
                    assert_eq!(source, checkpoint);
                    let offset = cursor.as_deref().map_or(0, |value| value.parse::<usize>().unwrap());
                    let end = (offset + LAB_ARCHIVE_PAGE_SIZE).min(7);
                    LabWorkflowResponse::CheckpointArchive(LabCheckpointArchive {
                        checkpoint: source, source_checksum: [0x42; 32],
                        archive: Some(LabArchiveMetadata {
                            space_version: 0, quality_metric: "lifetime_intake".into(),
                            total_cells: 128, occupied_cells: 7,
                        }),
                        availability: LabArchiveAvailability::Available,
                        population_headroom: 10_000 - checkpoint.agent_count,
                        items: (offset..end).map(|index| LabArchiveElite {
                            cell_id: u64::try_from(index * 2 + 1).unwrap(),
                            agent_uid: u64::try_from(100 + index).unwrap(),
                            inserted_tick: checkpoint.tick, generation: 2, quality: 1.25,
                            brain_family: "mlp".into(), genome_hash: [u8::try_from(index + 1).unwrap(); 32],
                        }).collect(),
                        offset, next_cursor: (end < 7).then(|| end.to_string()),
                    })
                }
                LabWorkflowRequest::CreateCheckpointBranch { request_id, session_id, draft } => {
                    assert_eq!(session_id, session);
                    recorded.lock().unwrap().push((request_id, draft));
                    return Err("admitted archive study response was lost".into());
                }
                other => panic!("unexpected archive UI request: {other:?}"),
            })
        })));
        model.synchronize(session, LabPanel::Checkpoints);
        let mut app = App::new();
        app.insert_non_send_resource(model).insert_resource(presentation)
            .insert_resource(state).insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>().init_resource::<CameraRig>()
            .add_systems(Update, update);
        let button = app.world_mut().spawn((LabRow::default(), Interaction::None)).id();
        let press = |app: &mut App, action: LabAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            ).into_iter().find(|row| row.action == Some(PanelAction::Workflow(action.clone())))
                .expect("the production composer exposes this archive action");
            let enabled = row.enabled;
            app.world_mut().entity_mut(button).insert((
                LabRow { index: 0, action: row.action, enabled }, Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
            enabled
        };
        let wait = |app: &mut App, ready: &dyn Fn(&LabWorkflows) -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                app.update();
                let model = app.world().non_send_resource::<LabWorkflows>();
                if !model.is_busy() && ready(model) { break; }
                assert!(std::time::Instant::now() < deadline, "archive UI result did not arrive");
                std::thread::yield_now();
            }
        };
        wait(&mut app, &|model| model.checkpoints.is_some());
        assert!(press(&mut app, LabAction::SelectCheckpoint("saved-study-cut".into())));
        assert!(press(&mut app, LabAction::NewCheckpointBranch));
        wait(&mut app, &|model| model.branch_capabilities.is_some());
        assert!(press(&mut app, LabAction::CheckpointArchivePage(None)));
        wait(&mut app, &|model| model.checkpoint_archive.is_some());
        assert!(press(&mut app, LabAction::CheckpointArchivePage(Some("6".into()))));
        wait(&mut app, &|model| model.checkpoint_archive.as_ref().is_some_and(|page| page.offset == 6));
        assert!(press(&mut app, LabAction::SelectArchiveElite(13)));
        assert!(press(&mut app, LabAction::ArchivePlacementSeed(u64::MAX)));
        let rows = panel_rows(app.world().non_send_resource::<LabWorkflows>(), app.world().resource::<LabPresentation>());
        assert!(rows.iter().any(|row| row.text == "Placement seed +1" && !row.enabled));
        assert!(press(&mut app, LabAction::ArchivePlacementSeed(137)));
        assert!(!press(&mut app, LabAction::BranchDelay(1)));
        assert!(press(&mut app, LabAction::CheckpointArchivePage(None)));
        wait(&mut app, &|model| model.checkpoint_archive.as_ref().is_some_and(|page| page.offset == 0));
        let selected = app.world().non_send_resource::<LabWorkflows>().branch_draft.clone().unwrap();
        let LabBranchTreatment::ArchiveElite(selection) = selected.treatment else { panic!("expected an inspected elite"); };
        assert_eq!(selection.cell_id, 13);
        assert_eq!(selection.agent_uid, 106);
        assert_eq!(selection.genome_hash, [7; 32]);
        assert_eq!(selection.placement_seed, 137);
        assert_eq!(selected.intervention_delay_ticks, 0);
        let rows = panel_rows(app.world().non_send_resource::<LabWorkflows>(), app.world().resource::<LabPresentation>());
        assert!(rows.len() <= MAX_PANEL_ROWS);
        for expected in ["7 occupied / 128", "quality metric lifetime_intake", "Saved population headroom: 9997",
            "Selected saved cell 13", "placement seed 137", "fresh evaluator state", "Diet tendency is 0.5"]
        {
            assert!(rows.iter().any(|row| row.text.contains(expected)), "{expected}");
        }
        assert!(rows.iter().any(|row| row.text.contains(&selection.genome_hex())));
        assert!(rows.iter().any(|row| row.text.contains(&selection.source_checksum_hex())));
        assert!(requests.lock().unwrap().is_empty(), "inspection and seed editing do not start science");
        assert!(press(&mut app, LabAction::CreateCheckpointBranch));
        wait(&mut app, &|model| model.will_retry_branch_creation());
        assert!(!press(&mut app, LabAction::ArchivePlacementSeed(42)));
        assert!(!press(&mut app, LabAction::CheckpointArchivePage(None)));
        assert_eq!(app.world().non_send_resource::<LabWorkflows>().branch_draft.as_ref(), Some(&selected));
        let rows = panel_rows(app.world().non_send_resource::<LabWorkflows>(), app.world().resource::<LabPresentation>());
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(rows.iter().any(|row| row.text.contains(&selection.genome_hex())), "the full-page frozen view still fits the widget pool");
        assert_eq!(requests.lock().unwrap()[0].1, selected);
        assert_eq!(app.world().resource::<SnapshotState>().latest.as_ref().unwrap().tick, 12);
    }

    #[test]
    fn checkpoint_study_buttons_retry_cancel_and_reopen_verified_outcomes() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        presentation.source_changed = false;
        let session = presentation.source.unwrap();
        let checkpoint = study_checkpoint_fixture();
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded_requests = Arc::clone(&requests);
        let cancellations = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded_cancellations = Arc::clone(&cancellations);
        let running = std::sync::Mutex::new(None);
        let (completed, report) = completed_study_fixture();
        let mut model = consumer(Some(Arc::new(move |request| {
            Ok(match request {
                LabWorkflowRequest::ListCheckpoints { .. } => {
                    LabWorkflowResponse::Checkpoints(LabCheckpointPage {
                        items: vec![checkpoint.clone()],
                        total: 1,
                        offset: 0,
                        next_cursor: None,
                        retained_bytes: checkpoint.byte_size,
                        max_bytes: 1_000_000,
                    })
                }
                LabWorkflowRequest::BranchCapabilities => {
                    LabWorkflowResponse::BranchCapabilities(LabBranchCapabilities {
                        max_ticks: 10_000,
                        max_population: 10_000,
                    })
                }
                LabWorkflowRequest::CreateCheckpointBranch {
                    request_id,
                    session_id,
                    draft,
                } => {
                    assert_eq!(session_id, session);
                    assert_eq!(draft.checkpoint, checkpoint);
                    let first = {
                        let mut requests = recorded_requests.lock().unwrap();
                        requests.push((request_id.clone(), session_id, draft.clone()));
                        requests.len() == 1
                    };
                    let mut retained = running.lock().unwrap();
                    let branch = retained.get_or_insert_with(|| LabCheckpointBranch {
                        branch_id: "active-study-1".into(),
                        checkpoint_id: draft.checkpoint.checkpoint_id.clone(),
                        branch_name: draft.treatment.key().into(),
                        status: "running".into(),
                        source_tick: draft.checkpoint.tick,
                        target_tick: draft.checkpoint.tick + draft.ticks,
                        intervention_tick: draft.intervention_tick(),
                        world_digest: draft.checkpoint.world_digest.clone(),
                        artifact_id: None,
                        error_reason: None,
                    });
                    if first {
                        return Err("study admission response was lost".into());
                    }
                    LabWorkflowResponse::CheckpointBranchCreated {
                        request_id,
                        session_id,
                        branch: branch.clone(),
                    }
                }
                LabWorkflowRequest::CancelCheckpointBranch { branch_id } => {
                    let mut retained = running.lock().unwrap();
                    let branch = retained.as_mut().unwrap();
                    assert_eq!(branch_id, branch.branch_id);
                    recorded_cancellations.lock().unwrap().push(branch_id);
                    branch.status = "cancelled".into();
                    LabWorkflowResponse::CheckpointBranch(branch.clone())
                }
                LabWorkflowRequest::ListCheckpointBranches { .. } => {
                    let retained = running.lock().unwrap();
                    LabWorkflowResponse::CheckpointBranches(LabCheckpointBranchPage {
                        items: vec![retained.as_ref().unwrap().clone(), completed.clone()],
                        total: 2,
                        offset: 0,
                        next_cursor: None,
                    })
                }
                LabWorkflowRequest::GetCheckpointBranch { branch_id } => {
                    LabWorkflowResponse::CheckpointBranch(if branch_id == completed.branch_id {
                        completed.clone()
                    } else {
                        let retained = running.lock().unwrap();
                        let branch = retained.as_ref().unwrap();
                        assert_eq!(branch_id, branch.branch_id);
                        branch.clone()
                    })
                }
                LabWorkflowRequest::GetCheckpointBranchReport { branch_id } => {
                    assert_eq!(branch_id, report.branch_id);
                    LabWorkflowResponse::CheckpointBranchReport(Box::new(report.clone()))
                }
                other => panic!("unexpected native study request: {other:?}"),
            })
        })));
        model.synchronize(session, LabPanel::Checkpoints);
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        let button = app
            .world_mut()
            .spawn((LabRow::default(), Interaction::None))
            .id();
        let press = |app: &mut App, action: LabAction| {
            let row = panel_rows(
                app.world().non_send_resource::<LabWorkflows>(),
                app.world().resource::<LabPresentation>(),
            )
            .into_iter()
            .find(|row| row.action == Some(PanelAction::Workflow(action.clone())))
            .expect("production checkpoint pane exposes the action");
            let enabled = row.enabled;
            app.world_mut().entity_mut(button).insert((
                LabRow {
                    index: 0,
                    action: row.action,
                    enabled,
                },
                Interaction::Pressed,
            ));
            app.update();
            app.world_mut().entity_mut(button).insert(Interaction::None);
            enabled
        };
        let wait = |app: &mut App, ready: &dyn Fn(&LabWorkflows) -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                app.update();
                let model = app.world().non_send_resource::<LabWorkflows>();
                if ready(model) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "checkpoint study worker did not finish: {:?}",
                    model.notice,
                );
                std::thread::yield_now();
            }
        };
        wait(&mut app, &|model| {
            model.checkpoints.is_some() && !model.is_busy()
        });
        assert!(press(
            &mut app,
            LabAction::SelectCheckpoint("saved-study-cut".into())
        ));
        assert!(press(&mut app, LabAction::NewCheckpointBranch));
        wait(&mut app, &|model| {
            model.branch_capabilities.is_some() && !model.is_busy()
        });
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(rows.len() <= MAX_PANEL_ROWS);
        let choices = rows
            .iter()
            .filter_map(|row| match &row.action {
                Some(PanelAction::Workflow(LabAction::BranchTreatment(treatment))) => {
                    Some(*treatment)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(choices.as_slice(), LabBranchTreatment::ALL.as_slice());
        for (treatment, label) in [
            (
                LabBranchTreatment::TemperatureStress,
                "Temperature discomfort",
            ),
            (LabBranchTreatment::Cooperation, "Cooperation"),
        ] {
            assert!(rows.iter().any(|row| {
                row.action == Some(PanelAction::Workflow(LabAction::BranchTreatment(treatment)))
                    && row.enabled
                    && row.text == label
            }));
        }
        for treatment in LabBranchTreatment::ALL {
            assert!(press(&mut app, LabAction::BranchTreatment(treatment)));
            let model = app.world().non_send_resource::<LabWorkflows>();
            let draft = model.branch_draft.as_ref().unwrap();
            assert_eq!(draft.treatment, treatment);
            assert_eq!(draft.checkpoint, study_checkpoint_fixture());
            assert_eq!(
                draft.intervention_tick(),
                (treatment != LabBranchTreatment::Unchanged).then_some(draft.checkpoint.tick)
            );
            let rows = panel_rows(model, app.world().resource::<LabPresentation>());
            assert!(rows.len() <= MAX_PANEL_ROWS);
            assert!(rows.iter().any(|row| {
                row.action == Some(PanelAction::Workflow(LabAction::BranchTreatment(treatment)))
                    && row.text == format!("Selected: {}", treatment.label())
            }));
        }
        assert!(
            requests.lock().unwrap().is_empty(),
            "selecting a treatment must not admit a study"
        );
        assert!(press(
            &mut app,
            LabAction::BranchTreatment(LabBranchTreatment::Drought)
        ));
        assert!(press(&mut app, LabAction::BranchTicks(10)));
        assert!(press(&mut app, LabAction::BranchTicks(11)));
        assert!(press(&mut app, LabAction::BranchDelay(10)));
        let rows = panel_rows(
            app.world().non_send_resource::<LabWorkflows>(),
            app.world().resource::<LabPresentation>(),
        );
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Review:")
                && row.text.contains("source tick 7 -> target tick 18")
                && row.text.contains("22 total scientific transitions")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Treatment after 10 future ticks, at completed tick 17")
        }));
        assert!(
            rows.iter()
                .any(|row| row.text == "Apply treatment one tick later" && !row.enabled)
        );
        assert!(press(&mut app, LabAction::CreateCheckpointBranch));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .latest_branch_creation
                    .as_ref()
                    .is_some_and(|creation| {
                        matches!(&creation.state, LabBranchCreationState::Retryable { .. })
                    })
        });
        assert!(!press(
            &mut app,
            LabAction::BranchTreatment(LabBranchTreatment::FoodBloom)
        ));
        assert!(!press(&mut app, LabAction::BranchTicks(1_000)));
        assert!(!press(&mut app, LabAction::BranchDelay(0)));
        assert!(press(&mut app, LabAction::BackToCheckpoints));
        wait(&mut app, &|model| {
            model.checkpoints.is_some() && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::NewCheckpointBranch));
        wait(&mut app, &|model| {
            model.branch_capabilities.is_some() && !model.is_busy()
        });
        assert!(press(&mut app, LabAction::CreateCheckpointBranch));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .branch
                    .as_ref()
                    .is_some_and(|branch| branch.status == "running")
        });
        assert!(press(&mut app, LabAction::CancelCheckpointBranch));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .branch
                    .as_ref()
                    .is_some_and(|branch| branch.status == "cancelled")
        });
        assert!(!press(&mut app, LabAction::ReadCheckpointBranchReport));
        assert_eq!(*cancellations.lock().unwrap(), ["active-study-1"]);
        assert!(press(&mut app, LabAction::CheckpointBranchesPage(None)));
        wait(&mut app, &|model| {
            model.checkpoint_branches.is_some() && !model.is_busy()
        });
        assert!(press(
            &mut app,
            LabAction::SelectCheckpointBranch("retained-study-1".into())
        ));
        wait(&mut app, &|model| {
            !model.is_busy()
                && model
                    .branch
                    .as_ref()
                    .is_some_and(|branch| branch.status == "completed")
        });
        assert!(press(&mut app, LabAction::ReadCheckpointBranchReport));
        wait(&mut app, &|model| {
            model.branch_report.is_some() && !model.is_busy()
        });
        let model = app.world().non_send_resource::<LabWorkflows>();
        let report = model.branch_report.as_ref().unwrap();
        assert_eq!(report.base_seed, u64::MAX);
        assert_eq!(report.control.population, 3);
        assert_eq!(report.treatment.as_ref().unwrap().population, 2);
        assert_eq!(
            report
                .treatment
                .as_ref()
                .unwrap()
                .first_divergence
                .as_ref()
                .unwrap()
                .tick,
            12
        );
        let rows = panel_rows(model, app.world().resource::<LabPresentation>());
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Control recovery threshold: 3 living agents")
                && row.text.contains("final population meets threshold")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Treatment recovery threshold: 3 living agents")
                && row.text.contains("final population is below threshold")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Treatment earliest population trough: 2 agents at tick 18")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Control first qualifying observation after the trough: tick 8")
        }));
        assert!(rows.iter().any(|row| {
            row.text.contains(
                "Whole-trajectory population difference (control minus treatment): +1.000 agent-ticks",
            ) && row.text.contains("normalized absolute difference 0.027778")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Terminal population gap relative to control: +33.33%")
                && row.text.contains("absolute gap above 5%: yes")
        }));
        for line in branch_report_lines(report) {
            assert!(rows.iter().any(|row| row.text == line));
        }
        let recorded = requests.lock().unwrap();
        assert_eq!(
            recorded.len(),
            2,
            "reopening a retained study cannot create another"
        );
        assert_eq!(recorded[0], recorded[1]);
        assert_eq!(recorded[0].2.checkpoint, study_checkpoint_fixture());
        assert_eq!(recorded[0].2.treatment, LabBranchTreatment::Drought);
        assert_eq!(recorded[0].2.ticks, 11);
        assert_eq!(recorded[0].2.intervention_delay_ticks, 10);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12,
            "study controls must preserve the displayed live owner's tick",
        );
    }

    #[test]
    fn checkpoint_study_composer_keeps_foreign_source_frozen_and_reports_tick_overflow() {
        let session = HostSessionId::new(71);
        let presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            source: Some(session),
            ..default()
        };
        let mut model = consumer(Some(Arc::new(|_| panic!("painting cannot submit a study"))));
        model.synchronize(session, LabPanel::Checkpoints);
        model.checkpoint_view = LabCheckpointView::BranchComposer;
        model.branch_capabilities = Some(LabBranchCapabilities {
            max_ticks: 10_000,
            max_population: 10_000,
        });
        model.branch_draft = Some(LabBranchDraft {
            checkpoint: LabCheckpoint {
                tick: u64::MAX,
                ..study_checkpoint_fixture()
            },
            ticks: 10_000,
            treatment: LabBranchTreatment::Unchanged,
            intervention_delay_ticks: 0,
        });
        let rows = panel_rows(&model, &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(
            rows.iter()
                .any(|row| row.text.contains("target tick overflow"))
        );
        assert!(
            rows.iter()
                .any(|row| row.text == "One more future tick" && !row.enabled)
        );
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CreateCheckpointBranch))
                && !row.enabled
        }));
        model.latest_branch_creation = Some(LabBranchCreation {
            request_id: "previous-source-study".into(),
            session_id: HostSessionId::new(70),
            draft: LabBranchDraft {
                checkpoint: study_checkpoint_fixture(),
                ticks: 11,
                treatment: LabBranchTreatment::FoodBloom,
                intervention_delay_ticks: 4,
            },
            state: LabBranchCreationState::Pending,
        });
        let rows = panel_rows(&model, &presentation);
        assert!(rows.len() <= MAX_PANEL_ROWS);
        assert!(
            rows.iter()
                .any(|row| row.text == "Application source session 71.")
        );
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Previous-source study request")
                && row.text.contains("source session 70")
        }));
        assert!(rows.iter().any(|row| {
            row.text.starts_with("Review:")
                && row.text.contains(LabBranchTreatment::FoodBloom.label())
                && row.text.contains("source tick 7 -> target tick 18")
        }));
        assert!(rows.iter().any(|row| {
            row.text
                .contains("Treatment after 4 future ticks, at completed tick 11")
        }));
        assert!(
            rows.iter()
                .filter(|row| {
                    matches!(
                        &row.action,
                        Some(PanelAction::Workflow(
                            LabAction::BranchTreatment(_)
                                | LabAction::BranchTicks(_)
                                | LabAction::BranchDelay(_)
                        ))
                    )
                })
                .all(|row| !row.enabled)
        );
        assert!(rows.iter().any(|row| {
            row.action == Some(PanelAction::Workflow(LabAction::CreateCheckpointBranch))
                && !row.enabled
        }));
        assert!(rows.iter().any(|row| {
            row.action
                == Some(PanelAction::Workflow(
                    LabAction::AbandonCheckpointBranchRequest,
                ))
                && row.enabled
        }));
    }

    #[test]
    fn async_row_changes_keep_keyboard_focus_on_the_same_action() {
        let previous = vec![
            PanelRow::text("status"),
            PanelRow::workflow("refresh", LabAction::Refresh, true),
            PanelRow::workflow("stop", LabAction::CancelExperiment, true),
        ];
        let shifted = vec![
            PanelRow::text("new notice"),
            previous[0].clone(),
            previous[1].clone(),
            previous[2].clone(),
        ];
        assert_eq!(retained_focus(&previous, &shifted, Some(1)), Some(2));
        let replaced = vec![previous[0].clone(), previous[2].clone()];
        assert_eq!(retained_focus(&previous, &replaced, Some(1)), None);
        let disabled = vec![
            previous[0].clone(),
            PanelRow::workflow("refresh", LabAction::Refresh, false),
        ];
        assert_eq!(retained_focus(&previous, &disabled, Some(1)), None);
    }

    fn empty_checkpoint_page() -> LabCheckpointPage {
        LabCheckpointPage {
            items: Vec::new(),
            total: 0,
            offset: 0,
            next_cursor: None,
            retained_bytes: 0,
            max_bytes: 1_000,
        }
    }

    #[test]
    fn stale_save_button_cannot_capture_a_reviewed_or_unidentified_world() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(12), &mut state, &mut motion);
        let session = presentation.source.unwrap();
        assert!(presentation.show_checkpoint(
            "saved-1".into(),
            &saved_snapshot(),
            &mut state,
            &mut motion
        ));
        presentation.source_changed = false;

        let (submitted, requests) = std::sync::mpsc::channel();
        let mut model = consumer(Some(Arc::new(move |request| {
            let LabWorkflowRequest::CreateCheckpoint {
                request_id,
                session_id,
            } = request
            else {
                panic!("this fixture already has its checkpoint catalog");
            };
            submitted.send((request_id, session_id)).unwrap();
            Err("test receipt is unconfirmed".into())
        })));
        model.synchronize(session, LabPanel::Checkpoints);
        model.checkpoints = Some(empty_checkpoint_page());
        let save_row = panel_rows(&model, &presentation)
            .into_iter()
            .find(|row| row.action == Some(PanelAction::Workflow(model.checkpoint_save_action())))
            .expect("visible save control");
        assert!(
            !save_row.enabled,
            "historical display must disable creation"
        );

        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        // Deliberately preserve an enabled row from the earlier live paint.
        let button = app
            .world_mut()
            .spawn((
                LabRow {
                    index: 0,
                    action: save_row.action,
                    enabled: true,
                },
                Interaction::Pressed,
            ))
            .id();
        app.update();
        assert!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .latest_checkpoint_save
                .is_none()
        );
        assert!(requests.try_recv().is_err());

        let mut presentation = app
            .world_mut()
            .remove_resource::<LabPresentation>()
            .unwrap();
        let mut state = app.world_mut().remove_resource::<SnapshotState>().unwrap();
        let mut motion = app
            .world_mut()
            .remove_resource::<AgentMotionSettings>()
            .unwrap();
        presentation.return_live(&mut state, &mut motion);
        // The model still remembers the previous owner. A missing current
        // presentation identity must nevertheless refuse a stale enabled row.
        presentation.source = None;
        app.insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion);
        app.world_mut()
            .entity_mut(button)
            .insert(Interaction::Pressed);
        app.update();
        assert!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .latest_checkpoint_save
                .is_none()
        );
        assert!(requests.try_recv().is_err());

        app.world_mut().resource_mut::<LabPresentation>().source = Some(session);
        app.world_mut()
            .entity_mut(button)
            .insert(Interaction::Pressed);
        app.update();
        let (_, requested_session) = requests
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("live save submitted");
        assert_eq!(requested_session, session);
        assert!(
            app.world()
                .non_send_resource::<LabWorkflows>()
                .latest_checkpoint_save
                .is_some()
        );
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            12
        );
    }

    #[test]
    fn scientific_epoch_progress_preserves_review_and_unconfirmed_save_identity() {
        let mut presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            ..default()
        };
        let mut state = SnapshotState::default();
        let mut motion = AgentMotionSettings { enabled: true };
        presentation.receive_live(live_frame(9_999), &mut state, &mut motion);
        let session = presentation.source.unwrap();
        presentation.source_changed = false;
        assert!(presentation.show_checkpoint(
            "saved-1".into(),
            &saved_snapshot(),
            &mut state,
            &mut motion
        ));
        let mut next_epoch = live_frame(10_000);
        next_epoch.owner_source.as_mut().unwrap().1 = 1;
        presentation.receive_live(next_epoch, &mut state, &mut motion);
        assert!(
            presentation.reviewing(),
            "normal epoch progress must not leave saved review"
        );
        assert!(!presentation.source_changed);
        assert_eq!(state.latest.as_ref().unwrap().tick, 0);
        assert_eq!(presentation.live.as_ref().unwrap().tick, 10_000);

        let (submitted, requests) = std::sync::mpsc::channel();
        let mut model = consumer(Some(Arc::new(move |request| {
            let LabWorkflowRequest::CreateCheckpoint {
                request_id,
                session_id,
            } = request
            else {
                panic!("retry should be the only request");
            };
            submitted.send((request_id, session_id)).unwrap();
            Err("test receipt is unconfirmed".into())
        })));
        model.synchronize(session, LabPanel::Checkpoints);
        model.checkpoints = Some(empty_checkpoint_page());
        model.latest_checkpoint_save = Some(LabCheckpointSave {
            request_id: "save-before-epoch".into(),
            session_id: session,
            state: LabCheckpointSaveState::Retryable {
                reason: "receipt timed out".into(),
            },
        });
        presentation.return_live(&mut state, &mut motion);
        let retry = model.checkpoint_save_action();
        let mut app = App::new();
        app.insert_non_send_resource(model)
            .insert_resource(presentation)
            .insert_resource(state)
            .insert_resource(motion)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<CameraRig>()
            .add_systems(Update, update);
        app.world_mut().spawn((
            LabRow {
                index: 0,
                action: Some(PanelAction::Workflow(retry)),
                enabled: true,
            },
            Interaction::Pressed,
        ));
        app.update();
        let (request_id, requested_session) = requests
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("same-source retry");
        assert_eq!(request_id, "save-before-epoch");
        assert_eq!(requested_session, session);
        assert_eq!(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap()
                .tick,
            10_000
        );
    }

    #[test]
    fn checkpoint_save_rows_distinguish_retry_receipt_and_new_source() {
        let session = HostSessionId::new(71);
        let mut model = consumer(Some(Arc::new(|_| Err("unused".into()))));
        model.synchronize(session, LabPanel::Checkpoints);
        model.checkpoints = Some(empty_checkpoint_page());
        model.latest_checkpoint_save = Some(LabCheckpointSave {
            request_id: "request-1".into(),
            session_id: session,
            state: LabCheckpointSaveState::Retryable {
                reason: "receipt timed out".into(),
            },
        });
        let mut presentation = LabPresentation {
            panel: LabPanel::Checkpoints,
            source: Some(session),
            ..default()
        };
        let rows = panel_rows(&model, &presentation);
        let retry = rows
            .iter()
            .find(|row| row.enabled && row.text == "Retry previous checkpoint save")
            .expect("same-source retry button");
        let Some(PanelAction::Workflow(delayed_retry)) = retry.action.clone() else {
            panic!("retry must retain the displayed request");
        };
        assert!(
            rows.iter()
                .any(|row| row.text.contains("Save not confirmed"))
        );
        assert!(
            rows.iter()
                .any(|row| row.text.contains("same request identity"))
        );

        let next_session = HostSessionId::new(72);
        presentation.source = Some(next_session);
        model.synchronize(next_session, LabPanel::Checkpoints);
        model.dispatch(delayed_retry);
        assert!(!model.is_busy());
        assert_eq!(
            model.latest_checkpoint_save.as_ref().unwrap().request_id,
            "request-1"
        );
        let rows = panel_rows(&model, &presentation);
        assert!(
            rows.iter()
                .any(|row| row.enabled && row.text == "Save live checkpoint")
        );
        assert!(
            rows.iter()
                .any(|row| row.text.starts_with("Previous source save:"))
        );
        assert!(
            !rows
                .iter()
                .any(|row| row.text == "Retry previous checkpoint save")
        );

        model.latest_checkpoint_save.as_mut().unwrap().state =
            LabCheckpointSaveState::Saved(LabCheckpoint {
                checkpoint_id: "saved-cut".into(),
                tick: 37,
                agent_count: 9,
                byte_size: 640,
                world_digest: "a".repeat(16),
            });
        let rows = panel_rows(&model, &presentation);
        assert!(
            rows.iter().any(
                |row| row.text == "Saved checkpoint saved-cut | tick 37 | 9 agents | 640 bytes"
            )
        );
        assert!(
            rows.iter()
                .any(|row| row.text == format!("Saved world digest: {}", "a".repeat(16)))
        );
        assert!(rows.len() <= MAX_PANEL_ROWS);

        let select = LabAction::SelectCheckpoint("saved-cut".into());
        let shortcut = PanelAction::Workflow(select.clone());
        assert!(
            !rows
                .iter()
                .any(|row| row.action.as_ref() == Some(&shortcut))
        );
        presentation.source = Some(session);
        model.synchronize(session, LabPanel::Checkpoints);
        model.checkpoints = Some(empty_checkpoint_page());
        let rows = panel_rows(&model, &presentation);
        assert!(rows.iter().any(|row| {
            row.enabled && row.text.contains("tick 37") && row.action.as_ref() == Some(&shortcut)
        }));
        assert!(!rows.iter().any(|row| row.text.contains("No checkpoints")));
        model.dispatch(select);
        model.checkpoints = None;
        let rows = panel_rows(&model, &presentation);
        let review = PanelAction::Workflow(model.checkpoint_review_action().unwrap());
        assert!(
            rows.iter().any(|row| row.enabled
                && row.text.contains("tick 37")
                && row.action.as_ref() == Some(&review)),
            "a verified saved cut must remain reviewable without a catalog page"
        );
    }

    #[test]
    fn modal_escape_is_consumed_and_optional_capture_context_stays_live() {
        let mut app = App::new();
        let mut presentation = LabPresentation {
            panel: LabPanel::Experiments,
            ..default()
        };
        presentation.source = Some(HostSessionId::new(1));
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Escape);
        app.insert_resource(keys)
            .insert_resource(presentation)
            .insert_resource(AgentMotionSettings { enabled: true })
            .init_resource::<SnapshotState>()
            .init_resource::<CameraRig>()
            .insert_non_send_resource(consumer(None))
            .add_systems(Update, update);
        app.update();
        let presentation = app.world().resource::<LabPresentation>();
        assert_eq!(presentation.panel, LabPanel::Inactive);
        assert!(presentation.keyboard_captured);
        assert!(!presentation.world_controls_allowed());
        assert!(world_controls_allowed(None));
        assert!(camera_controls_allowed(None));
    }

    #[test]
    fn panel_systems_initialize_without_query_conflicts_and_keep_a_fixed_pool() {
        let mut app = App::new();
        app.insert_non_send_resource(consumer(None))
            .init_resource::<LabPresentation>()
            .init_resource::<ButtonInput<KeyCode>>()
            .add_message::<MouseWheel>()
            .add_systems(Startup, |mut commands: Commands| {
                let toolbar = commands.spawn(Node::default()).id();
                setup_panel(&mut commands, Handle::default(), toolbar);
            })
            .add_systems(Update, refresh_panel);
        app.world_mut().resource_mut::<LabPresentation>().panel = LabPanel::Experiments;
        app.update();
        let ui = app.world().resource::<LabUi>();
        assert_eq!(ui.rows.len(), MAX_PANEL_ROWS);
        assert!(ui.shown.iter().any(|row| row.text.contains("unavailable")));
        app.update();
        assert_eq!(
            app.world_mut().query::<&LabRow>().iter(app.world()).count(),
            MAX_PANEL_ROWS
        );

        let mut presentation = app.world_mut().resource_mut::<LabPresentation>();
        presentation.panel = LabPanel::Inactive;
        presentation.review = Some(ReviewFrame {
            source: ReviewSource::Checkpoint("cut-7".into()),
            tick: 7,
        });
        app.update();
        let world = app.world_mut();
        let (node, text, parent) = world
            .query_filtered::<(&Node, &Text, &ChildOf), With<LabReviewBanner>>()
            .single(world)
            .expect("one return button inside the toolbar");
        assert_eq!(node.display, Display::Flex);
        assert_eq!(node.position_type, PositionType::Relative);
        assert!(world.get::<Node>(parent.parent()).is_some());
        assert_eq!(text.0, "Checkpoint at tick 7 · Return to live (Esc)");
    }
}
