//! Typed, bounded commands for the live native view. Fast-forward uses the dock's
//! existing playback command to the science owner.

use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use scriptbots_core::{AccessibilityPalette, RenderQuality, RenderTonemapMode};
use scriptbots_runtime::lab_workflows::{LabPanel, LabReplayReview};
use serde::{Deserialize, Serialize};

pub use super::observatory::{
    CohortSelection, PanelMode as ObservatoryMode, WatchSignal as ObservatorySignal,
};

use super::{CameraRig, CameraView, FitCommand, FollowMode};

/// Navigable pages in the native application.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NativePage {
    /// Return to the live simulation field.
    World,
    /// Open the live whole-population dashboard.
    Observatory,
    /// Open the experiments panel.
    Lab,
    /// Open saved checkpoints.
    Checkpoints,
    /// Open the narrative timeline.
    Timeline,
}

/// Named camera orientations.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewPreset {
    /// Look down from above.
    Overhead,
    /// Look down and across the field.
    Isometric,
    /// Look across the field at creature height.
    Low,
}

/// Follow the selected or oldest creature, or move the camera freely.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewFollow {
    /// Free camera.
    Off,
    /// Follow the applied world selection.
    Selected,
    /// Follow the oldest creature.
    Oldest,
}

/// Choose a group to fit in the viewport.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewFit {
    /// Fit the entire world.
    World,
    /// Fit the current selection.
    Selection,
}

/// An absolute update to one native view. All fields are optional.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeViewUpdate {
    /// Page to show.
    pub page: Option<NativePage>,
    /// Observatory history window, 1–2048 completed samples.
    pub history_window: Option<usize>,
    /// Observatory tab to show when its page is open.
    pub observatory_mode: Option<ObservatoryMode>,
    /// Signal plotted and ranked on the Lineages tab.
    pub observatory_signal: Option<ObservatorySignal>,
    /// Absolute group, trait and optional bin on the Population tab.
    pub cohort_selection: Option<CohortSelection>,
    /// Named camera pitch.
    pub preset: Option<ViewPreset>,
    /// Camera yaw in radians.
    pub yaw: Option<f32>,
    /// Camera pitch in radians, −1.55 through −0.05.
    pub pitch: Option<f32>,
    /// Camera distance in simulation units, 40 through 6000.
    pub distance: Option<f32>,
    /// Absolute free-camera focus in world units. Sets follow to off.
    pub focus: Option<[f32; 2]>,
    /// Absolute follow mode.
    pub follow: Option<ViewFollow>,
    /// Fit the open field on its next visible update.
    pub frame: Option<ViewFit>,
    /// Show or hide native diagnostic readouts.
    pub diagnostics: Option<bool>,
    /// Show or hide the native display settings drawer.
    pub settings: Option<bool>,
    /// Apply the dock's Fast-forward or Show field action on the live owner.
    pub fast_forward: Option<bool>,
    /// Set individual controls in the native sound mixer.
    pub sound: Option<NativeSoundUpdate>,
    /// Adjust the live display settings.
    pub display: Option<NativeDisplayUpdate>,
}

/// Absolute values for the display settings drawer and World dashboard.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeDisplayUpdate {
    /// Select a manual rendering tier.
    pub quality: Option<RenderQuality>,
    /// Choose the palette for semantic colors.
    pub palette: Option<AccessibilityPalette>,
    /// Choose the camera tone curve.
    pub tonemap: Option<RenderTonemapMode>,
    /// Exposure compensation from -5 to 5 EV.
    pub exposure: Option<f32>,
    /// Enable automatic exposure adjustment.
    pub auto_exposure: Option<bool>,
    /// Show the World dashboard.
    pub dashboard: Option<bool>,
}

/// Observed live display settings.
#[derive(Clone, Debug, Serialize)]
pub struct NativeDisplayState {
    /// Active rendering tier.
    pub quality: RenderQuality,
    /// Whether a software renderer prevents manual tier changes.
    pub quality_locked: bool,
    /// Active semantic palette.
    pub palette: AccessibilityPalette,
    /// Active camera tone curve.
    pub tonemap: RenderTonemapMode,
    /// Current exposure compensation in EV.
    pub exposure: f32,
    /// Whether automatic exposure is enabled.
    pub auto_exposure: bool,
    /// Whether the World dashboard is visible when the World page is open.
    pub dashboard: bool,
}

/// Absolute values in the same units as the native mixer controls.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeSoundUpdate {
    /// Opt into sound playback or mute it.
    pub enabled: Option<bool>,
    /// Master volume in ten-percent steps, from 0 through 10.
    pub master: Option<u8>,
    /// Drone layer level, from 0 through 2.
    pub drone: Option<u8>,
    /// Births layer level, from 0 through 2.
    pub births: Option<u8>,
    /// Deaths layer level, from 0 through 2.
    pub deaths: Option<u8>,
    /// Combat layer level, from 0 through 2.
    pub combat: Option<u8>,
    /// Whether to mute when the window is in the background.
    pub mute_on_background: Option<bool>,
}

/// Observed mixer settings and actual device availability.
#[derive(Clone, Debug, Serialize)]
pub struct NativeSoundState {
    /// Whether the operator has sound enabled.
    pub enabled: bool,
    /// Master volume in ten-percent steps.
    pub master: u8,
    /// Drone layer level.
    pub drone: u8,
    /// Births layer level.
    pub births: u8,
    /// Deaths layer level.
    pub deaths: u8,
    /// Combat layer level.
    pub combat: u8,
    /// Whether to mute the background window.
    pub mute_on_background: bool,
    /// Whether the audio backend opened the output device.
    pub device_open: bool,
    /// Mixer status, including pause, review and device failure.
    pub status: &'static str,
    /// Device failure when initialization or playback fails.
    pub device_error: Option<String>,
}

/// Current MCP/native historical view identity.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct NativeReplayState {
    /// Selected saved source.
    pub checkpoint_id: String,
    /// Exact reviewed tick as canonical decimal.
    pub target_tick: String,
}

/// A view request that could not be applied.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct NativeViewRejection {
    /// The ID returned at admission.
    pub request_id: u64,
    /// The reason the request could not be applied.
    pub reason: &'static str,
}

/// Latest observed native navigation state, independent of changing live ticks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Navigation {
    page: NativePage,
    history: Option<super::lab_workflows::ReviewFrame>,
}

/// Source-bound navigation token for an asynchronous reconstruction.
#[derive(Clone, Debug)]
pub struct ReplayNavigation {
    revision: u64,
    state: Navigation,
}

/// Last update observed on the renderer's main schedule.
#[derive(Clone, Debug, Serialize)]
pub struct NativeViewState {
    /// Current page.
    pub page: NativePage,
    /// Whether a saved checkpoint is currently shown instead of the live scene.
    pub reviewing_checkpoint: bool,
    /// Most recent displayed world or checkpoint tick.
    pub tick: Option<u64>,
    /// Current Observatory history window.
    pub history_window: usize,
    /// Current Observatory tab.
    pub observatory_mode: ObservatoryMode,
    /// Signal plotted and ranked on the Lineages tab.
    pub observatory_signal: ObservatorySignal,
    /// Current group, trait and optional bin on the Population tab.
    pub cohort_selection: Option<CohortSelection>,
    /// Current camera yaw in radians.
    pub yaw: f32,
    /// Current camera pitch in radians.
    pub pitch: f32,
    /// Current eased camera distance.
    pub distance: f32,
    /// Current eased focus in world units.
    pub focus: [f32; 2],
    /// Current camera follow mode.
    pub follow: ViewFollow,
    /// Whether a fit remains pending behind a modal page.
    pub framing_pending: bool,
    /// Whether diagnostics are visible.
    pub diagnostics: bool,
    /// Whether display settings are visible.
    pub settings: bool,
    /// Whether the 3D field is suspended for fast-forward.
    pub fast_forward: bool,
    /// Last admitted request actually consumed by the view.
    pub applied_request: u64,
    /// Current replay identity, when reviewing a replay.
    pub replay: Option<NativeReplayState>,
    /// Latest refused request, with the reason the view did not apply it.
    pub rejected_request: Option<NativeViewRejection>,
    /// Mixer observation. Absent when audio is not compiled in.
    pub sound: Option<NativeSoundState>,
    /// Current settings used by the renderer.
    pub display: NativeDisplayState,
}

/// A handle shared by the application and the native view.
#[derive(Clone, Default, Resource)]
pub struct NativeViewControl(Arc<Mutex<Exchange>>);

#[derive(Default)]
struct Exchange {
    next: u64,
    applied: u64,
    pending: Option<(u64, ViewRequest)>,
    latest: Option<NativeViewState>,
    navigation: Option<ReplayNavigation>,
    rejected: Option<NativeViewRejection>,
}

enum ViewRequest {
    Update(NativeViewUpdate),
    Review(Box<LabReplayReview>, ReplayNavigation),
}

impl NativeViewControl {
    /// Read observed presentation state, absent until the native view updates.
    #[must_use]
    pub fn latest(&self) -> Option<NativeViewState> {
        self.0.lock().ok()?.latest.clone()
    }

    /// Admit one absolute update without blocking on rendering.
    ///
    /// # Errors
    /// Returns a reason when invalid, waiting for startup, or when another update is pending.
    pub fn submit(&self, update: NativeViewUpdate) -> Result<u64, &'static str> {
        validate(&update)?;
        self.enqueue(ViewRequest::Update(update))
    }

    /// Bind a requested historical display to the current page and review.
    #[must_use]
    pub fn replay_navigation(&self) -> Option<ReplayNavigation> {
        self.0.lock().ok()?.navigation.clone()
    }

    /// Admit a verified reconstructed frame for the Bevy view.
    ///
    /// # Errors
    /// Returns a reason if another request is pending or navigation has changed.
    pub fn submit_replay(
        &self,
        review: LabReplayReview,
        navigation: ReplayNavigation,
    ) -> Result<u64, &'static str> {
        self.enqueue(ViewRequest::Review(Box::new(review), navigation))
    }

    fn enqueue(&self, request: ViewRequest) -> Result<u64, &'static str> {
        let mut exchange = self.0.lock().map_err(|_| "view control unavailable")?;
        if exchange.latest.is_none() {
            return Err("native view has not published state; call get_native_view");
        }
        if exchange.pending.is_some() {
            return Err("a view request is pending; poll get_native_view before retrying");
        }
        if let ViewRequest::Review(_, expected) = &request
            && exchange
                .navigation
                .as_ref()
                .is_none_or(|actual| actual.revision != expected.revision)
        {
            return Err("native navigation changed while the replay was reconstructed");
        }
        let id = exchange
            .next
            .checked_add(1)
            .ok_or("view request counter exhausted")?;
        exchange.next = id;
        exchange.pending = Some((id, request));
        Ok(id)
    }
}

fn validate(update: &NativeViewUpdate) -> Result<(), &'static str> {
    if let Some(display) = &update.display {
        if display.quality == Some(RenderQuality::Auto)
            || display
                .exposure
                .is_some_and(|value| !(-5.0..=5.0).contains(&value))
        {
            return Err("choose a manual quality tier and exposure within -5–5 EV");
        }
        if display.quality.is_none()
            && display.palette.is_none()
            && display.tonemap.is_none()
            && display.exposure.is_none()
            && display.auto_exposure.is_none()
            && display.dashboard.is_none()
        {
            return Err("provide at least one display change");
        }
    }
    if let Some(sound) = &update.sound {
        if !cfg!(feature = "audio") {
            return Err("native audio is unavailable in this build");
        }
        let layers = [sound.drone, sound.births, sound.deaths, sound.combat];
        if sound.master.is_some_and(|value| value > 10)
            || layers.into_iter().flatten().any(|value| value > 2)
        {
            return Err("sound master must be 0–10 and layer levels must be 0–2");
        }
        if sound.enabled.is_none()
            && sound.master.is_none()
            && sound.mute_on_background.is_none()
            && layers.iter().all(Option::is_none)
        {
            return Err("provide at least one sound mixer change");
        }
    }
    if update.yaw.is_some_and(|yaw| !yaw.is_finite())
        || update
            .pitch
            .is_some_and(|pitch| !(super::CAMERA_OVERHEAD_PITCH..=-0.05).contains(&pitch))
        || update.distance.is_some_and(|distance| {
            !(super::CAMERA_MANUAL_MIN_DISTANCE..=super::CAMERA_MAX_DISTANCE).contains(&distance)
        })
        || update
            .focus
            .is_some_and(|focus| !focus.iter().all(|value| value.is_finite()))
    {
        return Err("camera values must be finite and pitch and distance must be in range");
    }
    if update
        .history_window
        .is_some_and(|window| !(1..=scriptbots_runtime::observatory::MAX_WINDOW).contains(&window))
    {
        return Err("history_window must be between 1 and 2048");
    }
    if update
        .cohort_selection
        .is_some_and(|selection| !selection.is_valid())
    {
        return Err("cohort_selection group or bin is outside its partition or trait");
    }
    if (update.preset.is_some() && update.pitch.is_some())
        || (update.frame.is_some() && (update.focus.is_some() || update.distance.is_some()))
        || (update.focus.is_some()
            && matches!(
                update.follow,
                Some(ViewFollow::Selected | ViewFollow::Oldest)
            ))
    {
        return Err(
            "preset and pitch, frame and manual framing, and focus and creature follow are mutually exclusive",
        );
    }
    if update.page.is_none()
        && update.history_window.is_none()
        && update.observatory_mode.is_none()
        && update.observatory_signal.is_none()
        && update.cohort_selection.is_none()
        && update.preset.is_none()
        && update.yaw.is_none()
        && update.pitch.is_none()
        && update.distance.is_none()
        && update.focus.is_none()
        && update.follow.is_none()
        && update.frame.is_none()
        && update.diagnostics.is_none()
        && update.settings.is_none()
        && update.fast_forward.is_none()
        && update.sound.is_none()
        && update.display.is_none()
    {
        return Err("provide at least one view change");
    }
    Ok(())
}

pub(super) fn install(app: &mut App, control: NativeViewControl) {
    let apply = apply
        .after(super::handle_fast_forward)
        .before(super::sync_world)
        .before(super::observatory::interact)
        .before(super::handle_display_settings)
        .before(super::handle_hud_diagnostics);
    let publish = publish
        .after(super::observatory::interact)
        .after(super::sync_camera_tonemapping);
    #[cfg(feature = "audio")]
    let (apply, publish) = (
        apply.before(super::handle_soundscape_controls),
        publish.after(super::update_live_soundscape),
    );
    app.insert_resource(control)
        .add_systems(Update, (apply, publish));
}

#[expect(
    clippy::too_many_arguments,
    reason = "The Bevy control adapter borrows each independently managed view resource."
)]
fn apply(
    control: Res<NativeViewControl>,
    mut rig: ResMut<CameraRig>,
    mut world: ResMut<super::SnapshotState>,
    mut motion: ResMut<super::AgentMotionSettings>,
    mut lab: ResMut<super::lab_workflows::LabPresentation>,
    mut dashboard: ResMut<super::observatory::PanelState>,
    mut diagnostics: ResMut<super::HudDiagnostics>,
    mut settings: ResMut<super::HudDisplaySettings>,
    mut fast_forward: super::FastForwardControls,
    mut effective: ResMut<super::EffectiveRenderSettings>,
    mut adaptive: ResMut<super::AdaptiveQualityGovernor>,
    mut accessibility: ResMut<super::AccessibilityState>,
    mut tonemapping: ResMut<super::TonemappingState>,
    mut hud: Query<&mut Visibility, With<super::HudScenePanel>>,
    #[cfg(feature = "audio")] mut sound: ResMut<super::SoundscapePreferences>,
    #[cfg(feature = "audio")] soundscape: NonSend<super::BevySoundscape>,
) {
    let command = control.0.try_lock().ok().and_then(|mut exchange| {
        let (id, request) = exchange.pending.take()?;
        Some((
            id,
            request,
            exchange
                .navigation
                .as_ref()
                .map(|navigation| navigation.revision),
        ))
    });
    let Some((id, request, navigation_revision)) = command else {
        return;
    };
    let update = match request {
        ViewRequest::Update(update) => update,
        ViewRequest::Review(review, expected) => {
            let result = if navigation_revision != Some(expected.revision)
                || navigation(&lab, &dashboard) != expected.state
            {
                Err("native navigation changed before the replay reached the view")
            } else if lab.show_replay_review(*review, &mut world, &mut motion) {
                lab.change_panel(LabPanel::Inactive);
                lab.release_keyboard_capture();
                dashboard.request(Some(false), None);
                rig.queue_fit(FitCommand::World);
                Ok(())
            } else {
                Err("the verified replay could not be displayed in this renderer session")
            };
            complete(&control, id, result);
            return;
        }
    };
    if let Some(display) = &update.display
        && display.quality.is_some_and(|tier| tier != effective.tier)
        && super::quality_is_locked(&effective)
    {
        complete(
            &control,
            id,
            Err("manual quality is unavailable with a software renderer"),
        );
        return;
    }
    #[cfg(feature = "audio")]
    if update.sound.as_ref().and_then(|sound| sound.enabled) == Some(true)
        && soundscape.failure.is_some()
    {
        complete(
            &control,
            id,
            Err("the audio device failed; restart the renderer to retry"),
        );
        return;
    }
    if let Some(active) = update.fast_forward {
        // An update may first return from a review and then start the live field.
        let live = match update.page {
            Some(NativePage::World | NativePage::Observatory) => true,
            None => lab.world_controls_allowed(),
            _ => false,
        };
        if active && !live {
            complete(
                &control,
                id,
                Err("return to the live field before starting fast-forward"),
            );
            return;
        }
        if let Err(reason) = fast_forward.set_active(active) {
            complete(&control, id, Err(reason));
            return;
        }
    }
    #[cfg(feature = "audio")]
    if let Some(update) = &update.sound {
        if let Some(value) = update.enabled {
            sound.enabled = value;
        }
        if let Some(value) = update.master {
            sound.master_steps = value;
        }
        if let Some(value) = update.mute_on_background {
            sound.mute_on_background = value;
        }
        for (level, value) in sound.layer_steps.iter_mut().zip([
            update.drone,
            update.births,
            update.deaths,
            update.combat,
        ]) {
            if let Some(value) = value {
                *level = value;
            }
        }
    }
    if let Some(page) = update.page {
        let lab_page = match page {
            NativePage::World | NativePage::Observatory => LabPanel::Inactive,
            NativePage::Lab => LabPanel::Experiments,
            NativePage::Checkpoints => LabPanel::Checkpoints,
            NativePage::Timeline => LabPanel::Narrative,
        };
        if lab_page == LabPanel::Inactive && lab.reviewing() {
            lab.return_live(&mut world, &mut motion);
        }
        lab.change_panel(lab_page);
        lab.release_keyboard_capture();
    }
    dashboard.request(
        update
            .page
            .map(|page| matches!(page, NativePage::Observatory)),
        update.history_window,
    );
    if let Some(mode) = update.observatory_mode {
        dashboard.select_mode(mode);
    }
    if let Some(signal) = update.observatory_signal {
        dashboard.select_signal(signal);
    }
    if let Some(selection) = update.cohort_selection {
        dashboard.select_cohort(selection);
    }
    let follow = update.follow.map(|follow| match follow {
        ViewFollow::Off => FollowMode::Off,
        ViewFollow::Selected => FollowMode::Selected,
        ViewFollow::Oldest => FollowMode::Oldest,
    });
    if let Some(follow) = follow
        && rig.follow_mode != follow
    {
        rig.toggle_follow_mode(follow);
    }
    if let Some(preset) = update.preset {
        rig.pitch = match preset {
            ViewPreset::Overhead => CameraView::Overhead,
            ViewPreset::Isometric => CameraView::Isometric,
            ViewPreset::Low => CameraView::Low,
        }
        .pitch();
    }
    if let Some(yaw) = update.yaw {
        rig.yaw = yaw.rem_euclid(std::f32::consts::TAU);
    }
    if let Some(pitch) = update.pitch {
        rig.pitch = pitch;
    }
    if let Some(distance) = update.distance {
        rig.distance = distance;
        rig.pending_fit = None;
    }
    if let Some(focus) = update.focus {
        rig.focus_at(Vec2::from_array(focus));
    }
    if let Some(frame) = update.frame {
        rig.queue_fit(match frame {
            ViewFit::World => FitCommand::World,
            ViewFit::Selection => FitCommand::Selection,
        });
    }
    if let Some(enabled) = update.diagnostics {
        diagnostics.0 = enabled;
    }
    if let Some(enabled) = update.settings {
        settings.0 = enabled;
    }
    if let Some(display) = update.display {
        if let Some(tier) = display.quality
            && !super::quality_is_locked(&effective)
        {
            super::set_manual_quality(&mut effective, &mut adaptive, tier);
        }
        if let Some(palette) = display.palette {
            accessibility.palette = super::ColorPaletteMode::from_accessibility(palette);
        }
        if let Some(mode) = display.tonemap {
            tonemapping.mode = super::TonemappingMode::from_config(mode);
            tonemapping.dirty = true;
        }
        if let Some(exposure) = display.exposure {
            tonemapping.exposure_bias = exposure;
            tonemapping.dirty = true;
        }
        if let Some(enabled) = display.auto_exposure {
            tonemapping.auto_exposure_enabled = enabled;
            tonemapping.dirty = true;
        }
        if let Some(visible) = display.dashboard {
            for mut visibility in &mut hud {
                *visibility = if visible {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
        }
    }
    complete(&control, id, Ok(()));
}

fn complete(control: &NativeViewControl, id: u64, outcome: Result<(), &'static str>) {
    if let Ok(mut exchange) = control.0.lock() {
        match outcome {
            Ok(()) => exchange.applied = id,
            Err(reason) => {
                exchange.rejected = Some(NativeViewRejection {
                    request_id: id,
                    reason,
                })
            }
        }
    }
}

fn navigation(
    lab: &super::lab_workflows::LabPresentation,
    dashboard: &super::observatory::PanelState,
) -> Navigation {
    Navigation {
        page: match lab.panel() {
            LabPanel::Inactive if dashboard.open() => NativePage::Observatory,
            LabPanel::Inactive => NativePage::World,
            LabPanel::Checkpoints => NativePage::Checkpoints,
            LabPanel::Narrative => NativePage::Timeline,
            _ => NativePage::Lab,
        },
        history: lab.review_frame().cloned(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "The Bevy publication reads each independently managed view resource."
)]
fn publish(
    control: Res<NativeViewControl>,
    rig: Res<CameraRig>,
    world: Res<super::SnapshotState>,
    lab: Res<super::lab_workflows::LabPresentation>,
    dashboard: Res<super::observatory::PanelState>,
    diagnostics: Res<super::HudDiagnostics>,
    settings: Res<super::HudDisplaySettings>,
    fast_forward: Res<super::FastForwardMode>,
    effective: Res<super::EffectiveRenderSettings>,
    accessibility: Res<super::AccessibilityState>,
    tonemapping: Res<super::TonemappingState>,
    hud: Query<&Visibility, With<super::HudScenePanel>>,
    #[cfg(feature = "audio")] sound: Res<super::SoundscapePreferences>,
    #[cfg(feature = "audio")] soundscape: NonSend<super::BevySoundscape>,
) {
    let Ok(mut exchange) = control.0.try_lock() else {
        return;
    };
    let navigation = navigation(&lab, &dashboard);
    if exchange
        .navigation
        .as_ref()
        .is_none_or(|previous| previous.state != navigation)
    {
        let revision = exchange
            .navigation
            .as_ref()
            .map_or(0, |previous| previous.revision.saturating_add(1));
        exchange.navigation = Some(ReplayNavigation {
            revision,
            state: navigation.clone(),
        });
    }
    exchange.latest = Some(NativeViewState {
        page: navigation.page,
        reviewing_checkpoint: lab.reviewing(),
        tick: world.latest.as_ref().map(|world| world.tick),
        history_window: dashboard.window(),
        observatory_mode: dashboard.mode(),
        observatory_signal: dashboard.signal(),
        cohort_selection: dashboard.cohort_selection(),
        yaw: rig.yaw,
        pitch: rig.pitch,
        distance: rig.distance_smoothed,
        focus: rig.focus_smoothed.to_array(),
        follow: match rig.follow_mode {
            FollowMode::Off => ViewFollow::Off,
            FollowMode::Selected => ViewFollow::Selected,
            FollowMode::Oldest => ViewFollow::Oldest,
        },
        framing_pending: rig.pending_fit.is_some(),
        diagnostics: diagnostics.0,
        settings: settings.0,
        fast_forward: fast_forward.return_speed.is_some(),
        applied_request: exchange.applied,
        replay: lab.replay_summary().map(|summary| NativeReplayState {
            checkpoint_id: summary.checkpoint.checkpoint_id.clone(),
            target_tick: summary.target_tick.to_string(),
        }),
        rejected_request: exchange.rejected,
        #[cfg(feature = "audio")]
        sound: Some(NativeSoundState {
            enabled: sound.enabled,
            master: sound.master_steps,
            drone: sound.layer_steps[0],
            births: sound.layer_steps[1],
            deaths: sound.layer_steps[2],
            combat: sound.layer_steps[3],
            mute_on_background: sound.mute_on_background,
            device_open: soundscape.output.is_some(),
            status: soundscape.status,
            device_error: soundscape.failure.clone(),
        }),
        #[cfg(not(feature = "audio"))]
        sound: None,
        display: NativeDisplayState {
            quality: effective.tier,
            quality_locked: super::quality_is_locked(&effective),
            palette: accessibility.palette().accessibility(),
            tonemap: match tonemapping.mode {
                super::TonemappingMode::Aces => RenderTonemapMode::Aces,
                super::TonemappingMode::Agx => RenderTonemapMode::Agx,
                super::TonemappingMode::Tony => RenderTonemapMode::Tony,
            },
            exposure: tonemapping.exposure_bias,
            auto_exposure: tonemapping.auto_exposure_enabled,
            dashboard: hud
                .iter()
                .any(|visibility| *visibility != Visibility::Hidden),
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_rejects_empty_display_and_unsupported_quality_or_exposure() {
        for display in [
            serde_json::json!({}),
            serde_json::json!({"quality": "auto"}),
            serde_json::json!({"exposure": -5.1}),
        ] {
            let update = serde_json::from_value(serde_json::json!({"display": display})).unwrap();
            assert!(validate(&update).is_err());
        }
        let update = serde_json::from_value(serde_json::json!({
            "display": {"quality": "high", "exposure": 5.0, "dashboard": false}
        }))
        .unwrap();
        assert!(validate(&update).is_ok());
    }

    #[test]
    fn view_validates_mixer_values_and_reports_feature_availability() {
        for sound in [
            serde_json::json!({}),
            serde_json::json!({"master": 11}),
            serde_json::json!({"drone": 3}),
        ] {
            let update = serde_json::from_value(serde_json::json!({"sound": sound})).unwrap();
            assert!(validate(&update).is_err());
        }
        let update = serde_json::from_value(serde_json::json!({
            "sound": {"enabled": true, "master": 0, "combat": 2}
        }))
        .unwrap();
        assert_eq!(validate(&update).is_ok(), cfg!(feature = "audio"));
    }

    #[test]
    fn view_rejects_conflicting_camera_inputs_and_out_of_range_values() {
        assert!(validate(&NativeViewUpdate::default()).is_err());
        assert!(
            validate(&NativeViewUpdate {
                distance: Some(0.0),
                ..default()
            })
            .is_err()
        );
        assert!(
            validate(&NativeViewUpdate {
                preset: Some(ViewPreset::Low),
                pitch: Some(-0.75),
                ..default()
            })
            .is_err()
        );
        assert!(
            validate(&NativeViewUpdate {
                focus: Some([100.0, 200.0]),
                follow: Some(ViewFollow::Selected),
                ..default()
            })
            .is_err()
        );
        assert!(
            validate(&NativeViewUpdate {
                page: Some(NativePage::World),
                distance: Some(1200.0),
                focus: Some([100.0, 200.0]),
                ..default()
            })
            .is_ok()
        );
    }

    #[test]
    fn fast_forward_accepts_absolute_boolean_commands_without_other_view_updates() {
        for enabled in [true, false] {
            let update =
                serde_json::from_value(serde_json::json!({"fast_forward": enabled})).unwrap();
            assert!(validate(&update).is_ok());
        }
        assert!(
            serde_json::from_value::<NativeViewUpdate>(serde_json::json!({"fast_forward": "on"}))
                .is_err()
        );
    }
}
