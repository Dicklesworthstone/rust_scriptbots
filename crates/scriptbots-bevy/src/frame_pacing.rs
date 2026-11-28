//! Opt-in CPU-side frame timing for the native renderer.

use std::{collections::BTreeMap, sync::OnceLock};

use super::*;
use bevy::render::{
    Render, RenderApp, RenderSystems,
    graph::CameraDriverLabel,
    pipelined_rendering::RenderExtractApp,
    render_graph::{Node, NodeRunError, RenderGraph, RenderGraphContext, RenderLabel},
    render_resource::{CachedPipelineState, PipelineCache, PipelineDescriptor},
    renderer::{RenderContext, render_system},
    view::prepare_windows,
};

const SLOW_FRAME: Duration = Duration::from_millis(60);

// Only boundaries on the existing Render::base_schedule dependency chain.
// In particular, Prepare is one envelope: its nested resource and bind-group
// sets do not order unrelated systems assigned directly to Prepare.
const PRE_CAMERA_BOUNDARIES: [(RenderSystems, RenderSystems); 6] = [
    (RenderSystems::ExtractCommands, RenderSystems::PrepareAssets),
    (RenderSystems::PrepareAssets, RenderSystems::PrepareMeshes),
    (RenderSystems::PrepareMeshes, RenderSystems::ManageViews),
    (RenderSystems::ManageViews, RenderSystems::Queue),
    (RenderSystems::PhaseSort, RenderSystems::Prepare),
    (RenderSystems::Prepare, RenderSystems::Render),
];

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
    drawable_start: Instant,
    drawable: Duration,
    cameras_began: OnceLock<Instant>,
    cameras_done: OnceLock<Instant>,
    render_system_end: Instant,
    render_set_marks: Option<[Option<Instant>; PRE_CAMERA_BOUNDARIES.len()]>,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq, RenderLabel)]
enum CameraTiming {
    Begin,
    End,
}

impl Node for CameraTiming {
    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        _render: &mut RenderContext<'w>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let timing = world.resource::<RenderTiming>();
        let mark = match self {
            Self::Begin => &timing.cameras_began,
            Self::End => &timing.cameras_done,
        };
        let _ = mark.set(Instant::now());
        Ok(())
    }
}

pub(super) fn install(app: &mut App) {
    let pipelined = app.get_sub_app(RenderExtractApp).is_some();
    let trace_render_sets = env::var("SB_DIAGNOSTICS_RENDER_SET_TRACE").as_deref() == Ok("1");
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    {
        let mut graph = render.world_mut().resource_mut::<RenderGraph>();
        // Both markers are inside the graph. A system ordered only before
        // render_system can run before Bevy processes its pipeline queue.
        graph.add_node(CameraTiming::Begin, CameraTiming::Begin);
        graph.add_node(CameraTiming::End, CameraTiming::End);
        graph.add_node_edge(CameraTiming::Begin, CameraDriverLabel);
        graph.add_node_edge(CameraDriverLabel, CameraTiming::End);
    }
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
                drawable_start: extracted,
                drawable: Duration::ZERO,
                cameras_began: OnceLock::new(),
                cameras_done: OnceLock::new(),
                render_system_end: extracted,
                render_set_marks: trace_render_sets.then_some([None; PRE_CAMERA_BOUNDARIES.len()]),
            });
        });
    }
    render.add_systems(
        Render,
        (
            mark_render_start.before(RenderSystems::ExtractCommands),
            mark_drawable_start
                .before(prepare_windows)
                .in_set(RenderSystems::ManageViews),
            mark_drawable_end
                .after(prepare_windows)
                .in_set(RenderSystems::ManageViews),
            mark_graph_end
                .after(render_system)
                .in_set(RenderSystems::Render),
            report_render_frame.after(RenderSystems::PostCleanup),
        ),
    );
    if trace_render_sets {
        for (index, (previous, next)) in PRE_CAMERA_BOUNDARIES.into_iter().enumerate() {
            let mark = move |mut timing: ResMut<RenderTiming>| {
                if let Some(marks) = &mut timing.render_set_marks {
                    marks[index] = Some(Instant::now());
                }
            };
            render.add_systems(
                Render,
                // Do not insert extra ApplyDeferred systems around a probe.
                mark.after_ignore_deferred(previous)
                    .before_ignore_deferred(next),
            );
        }
    }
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

fn mark_drawable_start(mut timing: ResMut<RenderTiming>) {
    timing.drawable_start = Instant::now();
}

fn mark_drawable_end(mut timing: ResMut<RenderTiming>) {
    timing.drawable = timing.drawable_start.elapsed();
}

fn mark_graph_end(mut timing: ResMut<RenderTiming>) {
    timing.render_system_end = Instant::now();
}

fn report_render_frame(
    timing: Res<RenderTiming>,
    pipelines: Res<PipelineCache>,
    mut ready: Local<Vec<bool>>,
) {
    let scheduled = timing.began.duration_since(timing.extracted);
    let finished = Instant::now();
    let rendering = finished.duration_since(timing.began);
    let slow = scheduled + rendering >= SLOW_FRAME;
    let mut newly_ready = BTreeMap::new();
    for (index, pipeline) in pipelines.pipelines().enumerate() {
        let is_ready = matches!(pipeline.state, CachedPipelineState::Ok(_));
        if slow && is_ready && !ready.get(index).copied().unwrap_or(false) {
            let label = match &pipeline.descriptor {
                PipelineDescriptor::RenderPipelineDescriptor(desc) => desc.label.as_deref(),
                PipelineDescriptor::ComputePipelineDescriptor(desc) => desc.label.as_deref(),
            };
            *newly_ready
                .entry(label.unwrap_or("(unlabeled)"))
                .or_insert(0) += 1;
        }
        if index == ready.len() {
            ready.push(is_ready);
        } else {
            ready[index] = is_ready;
        }
    }
    if slow {
        let cameras_began = timing.cameras_began.get().copied();
        let cameras_done = timing.cameras_done.get().copied();
        info!(
            frame = timing.frame.sequence,
            tick = timing.frame.tick,
            focused = timing.frame.focused,
            queued_ms = millis(scheduled),
            render_ms = millis(rendering),
            drawable_ms = millis(timing.drawable),
            before_camera_ms = cameras_began.map(|start| millis(start.duration_since(timing.began))),
            camera_graph_ms = cameras_began
                .zip(cameras_done)
                .map(|(start, end)| millis(end.duration_since(start))),
            // Includes remaining graph work, submission, presentation scheduling and readback.
            after_camera_ms =
                cameras_done.map(|end| millis(timing.render_system_end.duration_since(end))),
            post_graph_ms = millis(finished.duration_since(timing.render_system_end)),
            new_pipelines = ?newly_ready,
            waiting_pipelines = pipelines.waiting_pipelines().count(),
            "Frame render stages"
        );
        if let Some([assets, meshes, views, queue, prepare, render]) = timing.render_set_marks {
            // Wall-time envelopes include scheduling and existing flushes. A
            // long envelope directs further sampling, not attribution to a
            // particular system or a sum of its systems' CPU time.
            info!(
                frame = timing.frame.sequence,
                tick = timing.frame.tick,
                focused = timing.frame.focused,
                extract_commands_ms = elapsed_between(Some(timing.began), assets),
                prepare_assets_ms = elapsed_between(assets, meshes),
                prepare_meshes_ms = elapsed_between(meshes, views),
                manage_views_ms = elapsed_between(views, queue),
                queue_and_sort_ms = elapsed_between(queue, prepare),
                prepare_ms = elapsed_between(prepare, render),
                render_before_camera_ms = elapsed_between(render, cameras_began),
                "Frame render set envelopes"
            );
        }
    }
}

fn elapsed_between(start: Option<Instant>, end: Option<Instant>) -> Option<f64> {
    Some(millis(end?.checked_duration_since(start?)?))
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
