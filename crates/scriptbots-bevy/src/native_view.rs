//! Typed, bounded commands for the live native view. No command enters the science owner.

use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use scriptbots_runtime::lab_workflows::LabPanel;
use serde::{Deserialize, Serialize};

use super::{CameraRig, CameraView, FitCommand, FollowMode};

/// Navigable pages in the native application.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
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
    /// Last admitted request actually consumed by the view.
    pub applied_request: u64,
}

/// A handle shared by the application and the native view.
#[derive(Clone, Default, Resource)]
pub struct NativeViewControl(Arc<Mutex<Exchange>>);

#[derive(Default)]
struct Exchange {
    next: u64,
    applied: u64,
    pending: Option<(u64, NativeViewUpdate)>,
    latest: Option<NativeViewState>,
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
        let mut exchange = self.0.lock().map_err(|_| "view control unavailable")?;
        if exchange.latest.is_none() {
            return Err("native view has not published state; call get_native_view");
        }
        if exchange.pending.is_some() {
            return Err("a view request is pending; poll get_native_view before retrying");
        }
        let id = exchange
            .next
            .checked_add(1)
            .ok_or("view request counter exhausted")?;
        exchange.next = id;
        exchange.pending = Some((id, update));
        Ok(id)
    }
}

fn validate(update: &NativeViewUpdate) -> Result<(), &'static str> {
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
        && update.preset.is_none()
        && update.yaw.is_none()
        && update.pitch.is_none()
        && update.distance.is_none()
        && update.focus.is_none()
        && update.follow.is_none()
        && update.frame.is_none()
        && update.diagnostics.is_none()
        && update.settings.is_none()
    {
        return Err("provide at least one view change");
    }
    Ok(())
}

pub(super) fn install(app: &mut App, control: NativeViewControl) {
    app.insert_resource(control).add_systems(
        Update,
        (
            apply
                .after(super::lab_workflows::update)
                .before(super::observatory::interact)
                .before(super::handle_display_settings)
                .before(super::handle_hud_diagnostics),
            publish.after(super::control_camera),
        ),
    );
}

fn apply(
    control: Res<NativeViewControl>,
    mut rig: ResMut<CameraRig>,
    mut world: ResMut<super::SnapshotState>,
    mut motion: ResMut<super::AgentMotionSettings>,
    mut lab: ResMut<super::lab_workflows::LabPresentation>,
    mut dashboard: ResMut<super::observatory::PanelState>,
    mut diagnostics: ResMut<super::HudDiagnostics>,
    mut settings: ResMut<super::HudDisplaySettings>,
) {
    let command = control
        .0
        .try_lock()
        .ok()
        .and_then(|mut exchange| exchange.pending.take());
    let Some((id, update)) = command else {
        return;
    };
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
        rig.toggle_follow_mode(FollowMode::Off);
        rig.pending_fit = None;
        rig.free_focus = Some(Vec2::from_array(focus));
        rig.free_edge_anchor = None;
        rig.free_height_bias = 0.0;
        rig.framing_offset = Vec2::ZERO;
        rig.pan = Vec2::ZERO;
        rig.pan_velocity = Vec2::ZERO;
        rig.recenter_now = false;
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
    if let Ok(mut exchange) = control.0.lock() {
        exchange.applied = id;
    }
}

fn publish(
    control: Res<NativeViewControl>,
    rig: Res<CameraRig>,
    world: Res<super::SnapshotState>,
    lab: Res<super::lab_workflows::LabPresentation>,
    dashboard: Res<super::observatory::PanelState>,
    diagnostics: Res<super::HudDiagnostics>,
    settings: Res<super::HudDisplaySettings>,
) {
    let Ok(mut exchange) = control.0.try_lock() else {
        return;
    };
    exchange.latest = Some(NativeViewState {
        page: match lab.panel() {
            LabPanel::Inactive if dashboard.open() => NativePage::Observatory,
            LabPanel::Inactive => NativePage::World,
            LabPanel::Checkpoints => NativePage::Checkpoints,
            LabPanel::Narrative => NativePage::Timeline,
            _ => NativePage::Lab,
        },
        reviewing_checkpoint: lab.reviewing(),
        tick: world.latest.as_ref().map(|world| world.tick),
        history_window: dashboard.window(),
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
        applied_request: exchange.applied,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
