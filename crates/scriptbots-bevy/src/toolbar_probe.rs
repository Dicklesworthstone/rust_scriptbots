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

const BURST_FRAMES: u8 = 12;

#[derive(Component)]
pub(super) struct ToolbarLabel;

#[derive(Resource)]
struct Probe {
    sender: mpsc::SyncSender<(u32, Image)>,
    remaining: u8,
    wait_for_click: bool,
    capture_at_tick: Option<u64>,
}

pub(super) fn install(app: &mut App, directory: PathBuf) -> std::io::Result<()> {
    let directory = directory.join(format!("toolbar-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let (sender, receiver) = mpsc::sync_channel::<(u32, Image)>(usize::from(BURST_FRAMES));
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
    info!(path = %directory.display(), capture_at_tick, "Frame capture ready: F10 captures 12 frames, F11 captures from the next click");
    app.insert_resource(Probe {
        sender,
        remaining: 0,
        wait_for_click: false,
        capture_at_tick,
    })
    .add_systems(Last, capture.after(update_frame_count));
    Ok(())
}

fn capture(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    frame: Res<FrameCount>,
    snapshots: Res<SnapshotState>,
    mut probe: ResMut<Probe>,
    labels: Query<
        (
            &Text,
            &TextLayoutInfo,
            &ComputedNode,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
        ),
        With<ToolbarLabel>,
    >,
) {
    let tick = snapshots.latest.as_ref().map(|snapshot| snapshot.tick);
    if probe.remaining == 0 {
        if keys.just_pressed(KeyCode::F11) {
            probe.wait_for_click = true;
            info!("Frame capture armed for the next click");
        } else if keys.just_pressed(KeyCode::F10) {
            probe.wait_for_click = false;
            probe.remaining = BURST_FRAMES;
        }
        if probe.wait_for_click && mouse.just_pressed(MouseButton::Left) {
            probe.wait_for_click = false;
            probe.remaining = BURST_FRAMES;
        }
        if probe
            .capture_at_tick
            .zip(tick)
            .is_some_and(|(target, current)| current >= target)
        {
            probe.capture_at_tick = None;
            probe.remaining = BURST_FRAMES;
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
