//! Opt-in CPU-side frame timing for the native renderer.

use super::*;
use bevy::render::{
    Render, RenderApp, RenderSystems, pipelined_rendering::RenderExtractApp,
    renderer::render_system, view::prepare_windows,
};

const SLOW_FRAME: Duration = Duration::from_millis(60);

#[derive(Clone, Copy, Default)]
struct Frame {
    sequence: u64,
    tick: Option<u64>,
    focused: bool,
}

#[derive(Default, Resource)]
struct MainTiming {
    frame: Frame,
    began: Option<Instant>,
    handoff: Option<Instant>,
    previous_handoff_end: Option<Instant>,
}

#[derive(Resource)]
struct RenderTiming {
    frame: Frame,
    extracted: Instant,
    began: Instant,
    span_start: Instant,
    drawable: Duration,
    graph_and_present: Duration,
}

pub(super) fn install(app: &mut App) {
    let pipelined = app.get_sub_app(RenderExtractApp).is_some();
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    // Keep Bevy's extraction and rendering systems in their original order.
    // Both modes tag those systems with the same frame identity.
    if let Some(mut extract) = render.take_extract() {
        render.set_extract(move |main, render| {
            let start = Instant::now();
            let timing = main.resource::<MainTiming>();
            let frame = observe_frame(main, timing.frame);
            if let Some(handoff) = timing.handoff {
                let duration = start.duration_since(handoff);
                if duration >= SLOW_FRAME {
                    info!(
                        frame = frame.sequence,
                        awaiting_frame = frame.sequence.saturating_sub(1),
                        tick = frame.tick,
                        focused = frame.focused,
                        wait_ms = millis(duration),
                        "Frame render exchange wait"
                    );
                }
            } else if let Some(began) = timing.began {
                log_stage(frame, "main_update", start.duration_since(began));
            }
            extract(main, render);
            let extracted = Instant::now();
            log_stage(frame, "extract", extracted.duration_since(start));
            render.insert_resource(RenderTiming {
                frame,
                extracted,
                began: extracted,
                span_start: extracted,
                drawable: Duration::ZERO,
                graph_and_present: Duration::ZERO,
            });
        });
    }
    render.add_systems(
        Render,
        (
            mark_render_start.before(RenderSystems::ExtractCommands),
            mark_span_start
                .before(prepare_windows)
                .in_set(RenderSystems::ManageViews),
            mark_drawable_end
                .after(prepare_windows)
                .in_set(RenderSystems::ManageViews),
            // This bracket includes the render graph, GPU submission,
            // scheduling presentation, and Bevy's immediate readback work.
            mark_span_start
                .before(render_system)
                .in_set(RenderSystems::Render),
            mark_graph_end
                .after(render_system)
                .in_set(RenderSystems::Render),
            report_render_frame.after(RenderSystems::PostCleanup),
        ),
    );
    if let Some(handoff) = app.get_sub_app_mut(RenderExtractApp)
        && let Some(mut exchange) = handoff.take_extract()
    {
        handoff.set_extract(move |main, render| {
            let start = Instant::now();
            let timing = main.resource::<MainTiming>();
            let frame = observe_frame(main, timing.frame);
            if let Some(began) = timing.began {
                log_stage(frame, "main_update", start.duration_since(began));
            }
            {
                let mut timing = main.resource_mut::<MainTiming>();
                timing.frame = frame;
                timing.handoff = Some(start);
            }
            exchange(main, render);
            main.resource_mut::<MainTiming>().previous_handoff_end = Some(Instant::now());
        });
    }
    app.init_resource::<MainTiming>()
        .add_systems(First, start_main_frame);
    info!(pipelined, "Native frame timing enabled");
}

fn start_main_frame(mut timing: ResMut<MainTiming>, windows: Query<&Window, With<PrimaryWindow>>) {
    let now = Instant::now();
    if let Some(end) = timing.previous_handoff_end.take() {
        log_stage(timing.frame, "between_updates", now.duration_since(end));
    }
    timing.frame.sequence += 1;
    timing.frame.focused = windows.single().is_ok_and(|window| window.focused);
    timing.began = Some(now);
    timing.handoff = None;
}

fn observe_frame(main: &World, mut frame: Frame) -> Frame {
    frame.tick = main
        .resource::<SnapshotState>()
        .latest
        .as_ref()
        .map(|snapshot| snapshot.tick);
    frame
}

fn mark_render_start(mut timing: ResMut<RenderTiming>) {
    timing.began = Instant::now();
}

fn mark_span_start(mut timing: ResMut<RenderTiming>) {
    timing.span_start = Instant::now();
}

fn mark_drawable_end(mut timing: ResMut<RenderTiming>) {
    timing.drawable = timing.span_start.elapsed();
}

fn mark_graph_end(mut timing: ResMut<RenderTiming>) {
    timing.graph_and_present = timing.span_start.elapsed();
}

fn report_render_frame(timing: Res<RenderTiming>) {
    let scheduled = timing.began.duration_since(timing.extracted);
    let rendering = timing.began.elapsed();
    if scheduled + rendering >= SLOW_FRAME {
        info!(
            frame = timing.frame.sequence,
            tick = timing.frame.tick,
            focused = timing.frame.focused,
            queued_ms = millis(scheduled),
            render_ms = millis(rendering),
            drawable_ms = millis(timing.drawable),
            graph_present_ms = millis(timing.graph_and_present),
            "Frame render stages"
        );
    }
}

fn log_stage(frame: Frame, stage: &str, duration: Duration) {
    if duration >= SLOW_FRAME {
        info!(
            frame = frame.sequence,
            tick = frame.tick,
            focused = frame.focused,
            stage,
            elapsed_ms = millis(duration),
            "Frame main stages"
        );
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}
