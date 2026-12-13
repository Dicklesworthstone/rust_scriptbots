//! On-demand native render-buffer captures for frame and HUD diagnostics.

use std::{path::PathBuf, sync::mpsc};

use bevy::{
    diagnostic::{FrameCount, update_frame_count},
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    text::TextLayoutInfo,
    ui::{CalculatedClip, UiGlobalTransform},
};
use tracing::{info, warn};

use crate::SnapshotState;

const DEFAULT_BURST_FRAMES: u16 = 12;
const MAX_BURST_FRAMES: u16 = 240;

#[derive(Component)]
pub(super) struct ToolbarLabel;

#[derive(Resource)]
struct Probe {
    sender: mpsc::SyncSender<(u32, Image)>,
    burst_frames: u16,
    remaining: u16,
    wait_for_click: bool,
    capture_at_tick: Option<u64>,
}

pub(super) fn install(app: &mut App, directory: PathBuf) -> std::io::Result<()> {
    std::fs::create_dir_all(&directory)?;
    let directory = directory.join(format!("toolbar-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let (sender, receiver) = mpsc::sync_channel::<(u32, Image)>(usize::from(DEFAULT_BURST_FRAMES));
    let output = directory.clone();
    std::thread::Builder::new()
        .name("scriptbots-toolbar-capture".into())
        .spawn(move || {
            while let Ok((frame, image)) = receiver.recv() {
                let path = output.join(format!("{frame:08}.png"));
                match image.try_into_dynamic() {
                    Ok(image) => {
                        if let Err(error) = image.into_rgb8().save(&path) {
                            warn!(%error, path = %path.display(), "Could not write toolbar screenshot");
                        } else {
                            info!(path = %path.display(), "Toolbar screenshot saved");
                        }
                    }
                    Err(error) => warn!(%error, frame, "Could not decode toolbar screenshot"),
                }
            }
        })?;
    let capture_at_tick = std::env::var("SB_DIAGNOSTICS_CAPTURE_TICK")
        .ok()
        .and_then(|tick| tick.parse().ok());
    let burst_frames = std::env::var("SB_DIAGNOSTICS_CAPTURE_FRAMES")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(DEFAULT_BURST_FRAMES)
        .clamp(1, MAX_BURST_FRAMES);
    info!(path = %directory.display(), capture_at_tick, burst_frames, "Frame capture ready: F10 captures now, F11 starts on the next click");
    app.insert_resource(Probe {
        sender,
        burst_frames,
        remaining: 0,
        wait_for_click: false,
        capture_at_tick,
    })
    .add_systems(Last, capture.after(update_frame_count));
    Ok(())
}

type ToolbarLabels<'w, 's> = Query<
    'w,
    's,
    (
        &'static Text,
        &'static TextLayoutInfo,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        &'static InheritedVisibility,
        Option<&'static CalculatedClip>,
    ),
    With<ToolbarLabel>,
>;

fn capture(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    frame: Res<FrameCount>,
    snapshots: Res<SnapshotState>,
    mut probe: ResMut<Probe>,
    labels: ToolbarLabels<'_, '_>,
) {
    let tick = snapshots.latest.as_ref().map(|snapshot| snapshot.tick);
    if probe.remaining == 0 {
        if keys.just_pressed(KeyCode::F11) {
            probe.wait_for_click = true;
            info!("Frame capture armed for the next click");
        } else if keys.just_pressed(KeyCode::F10) {
            probe.wait_for_click = false;
            probe.remaining = probe.burst_frames;
        }
        if probe.wait_for_click
            && mouse.any_just_pressed([MouseButton::Left, MouseButton::Right, MouseButton::Middle])
        {
            probe.wait_for_click = false;
            probe.remaining = probe.burst_frames;
        }
        if probe
            .capture_at_tick
            .zip(tick)
            .is_some_and(|(target, current)| current >= target)
        {
            probe.capture_at_tick = None;
            probe.remaining = probe.burst_frames;
        }
        if probe.remaining == 0 {
            return;
        }
    }
    probe.remaining -= 1;
    let frame = frame.0;
    for (text, layout, node, transform, visibility, clip) in &labels {
        if visibility.get() && !node.is_empty() {
            let origin = transform.translation - node.size() * 0.5;
            let glyphs = layout
                .glyphs
                .iter()
                .map(|glyph| (glyph.byte_index, origin + glyph.position, glyph.size))
                .collect::<Vec<_>>();
            info!(frame, tick, label = %text.0, ?origin, size = ?node.size(), clip = ?clip.map(|clip| clip.clip), ?glyphs, "Toolbar glyph layout");
        }
    }
    let sender = probe.sender.clone();
    commands
        .spawn(Screenshot::primary_window())
        .observe(move |event: On<ScreenshotCaptured>| {
            if let Err(error) = sender.try_send((frame, event.image.clone())) {
                warn!(%error, frame, "Could not queue toolbar screenshot");
            }
        });
}
