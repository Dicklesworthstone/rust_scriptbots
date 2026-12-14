//! Native whole-world monitoring over immutable owner publications.

use bevy::ecs::system::SystemChangeTick;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy::winit::RawWinitWindowEvent;
use scriptbots_runtime::{SnapshotHub, SnapshotRevision, observatory as telemetry};
use serde::{Deserialize, Serialize};
use winit::{
    event::WindowEvent,
    keyboard::{KeyCode as WindowKeyCode, ModifiersState, PhysicalKey},
};

mod cohorts;
mod condition;
mod ecology;
mod lineages;
pub use cohorts::CohortSelection;
pub(crate) use ecology::PreparedEcologySelection;
pub use ecology::{
    EcologySelection, EcologySelectionState, Layer as EcologyLayer, RegionSelection,
    TimelineSelection,
};
pub use lineages::WatchSignal;

const BACKDROP: Color = Color::srgb(0.035, 0.057, 0.070);
const SURFACE: Color = Color::srgb(0.062, 0.096, 0.110);
const TRACK: Color = Color::srgb(0.111, 0.171, 0.179);
const TEXT: Color = Color::srgb(0.88, 0.94, 0.92);
const MUTED: Color = Color::srgb(0.62, 0.73, 0.73);
const MINT: Color = Color::srgb(0.38, 0.79, 0.67);
const AMBER: Color = Color::srgb(0.99, 0.69, 0.38);
const BLUE: Color = Color::srgb(0.40, 0.68, 0.93);

#[derive(Component)]
pub(super) struct OpenButton;

#[derive(Resource)]
pub(super) struct InterfaceFont(pub(super) Handle<Font>);

#[derive(Component)]
struct ObservatoryText;

#[derive(Resource)]
pub(super) struct PanelState {
    hub: SnapshotHub,
    cohorts: cohorts::Dashboard,
    condition: condition::Dashboard,
    ecology: ecology::Dashboard,
    watch: Option<telemetry::PopulationWatch>,
    watch_notice: &'static str,
    signal: WatchSignal,
    open: bool,
    closed_this_frame: bool,
    window: usize,
    sampled: Option<SnapshotRevision>,
    refresh_after: f64,
    requested_open: Option<bool>,
    mode: PanelMode,
}

impl PanelState {
    pub(super) fn open(&self) -> bool {
        self.open
    }

    pub(super) fn window(&self) -> usize {
        self.window
    }

    pub(super) fn mode(&self) -> PanelMode {
        self.mode
    }

    pub(super) fn select_mode(&mut self, mode: PanelMode) {
        if self.mode != mode {
            self.mode = mode;
            self.sampled = None;
            self.watch_notice = "";
        }
    }

    pub(super) fn signal(&self) -> WatchSignal {
        self.signal
    }

    pub(super) fn select_signal(&mut self, signal: WatchSignal) {
        self.signal = signal;
        self.watch_notice = "";
    }

    pub(super) fn cohort_selection(&self) -> Option<CohortSelection> {
        self.cohorts.selection()
    }

    pub(super) fn select_cohort(&mut self, selection: CohortSelection) {
        self.cohorts.select(selection);
    }

    pub(super) fn ecology_selection(&self) -> EcologySelectionState {
        let current =
            self.sampled.is_some() && self.ecology.visit(self.hub.latest().session_id).is_some();
        self.ecology.selection_state(current)
    }

    pub(super) fn prepare_ecology_selection(
        &self,
        selection: &EcologySelection,
    ) -> Result<PreparedEcologySelection, &'static str> {
        if self.sampled.is_none() {
            return Err("open the Observatory and wait for its current sample before selecting");
        }
        self.ecology
            .prepare_selection(selection, self.hub.latest().session_id)
    }

    pub(super) fn apply_ecology_selection(
        &mut self,
        selection: PreparedEcologySelection,
        rig: &mut super::CameraRig,
    ) {
        if let Some(index) = selection.visit_region {
            let snapshot = self.hub.latest();
            let world = &snapshot.world.world;
            let columns = telemetry::ATLAS_COLUMNS;
            let rows = telemetry::ATLAS_ROWS;
            rig.focus_at(Vec2::new(
                ((index % columns) as f32 + 0.5) * world.width as f32 / columns as f32,
                ((index / columns) as f32 + 0.5) * world.height as f32 / rows as f32,
            ));
            rig.distance = rig.distance.min(900.0);
            self.requested_open = Some(false);
        }
        self.ecology.apply_selection(selection);
    }

    pub(super) fn request(&mut self, open: Option<bool>, window: Option<usize>) {
        self.requested_open = open;
        if let Some(window) = window {
            self.window = window;
            self.sampled = None;
        }
    }
}

#[derive(Component)]
pub(super) struct Panel;

#[derive(Component, Clone, Copy)]
pub(super) enum PanelAction {
    Back,
    Window(usize),
    Mode(PanelMode),
    Signal(WatchSignal),
    CohortPartition(telemetry::CohortPartition),
    FollowCohort,
    ConditionCohort(usize),
    FollowCondition,
    AtlasLayer(ecology::Layer),
    VisitAtlas,
    LatestTimeline,
    TimelineStep(i32),
}

/// Available views in the Observatory.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelMode {
    /// Living trait profiles with cohort-versus-rest comparisons.
    Cohorts,
    /// Current distribution and spatial analysis.
    Analysis,
    /// Retained lineage trends and anomalous population signals.
    Lineages,
    /// Retained time series and whole-field density.
    History,
    /// Calculations and assumptions for the published analysis.
    Evidence,
}

#[derive(Component)]
struct Page(PanelMode);

#[derive(Component)]
struct AnalysisColumns;

#[derive(Component)]
struct HistoryRanges;

#[derive(Component, Clone, Copy)]
enum Readout {
    Boundary,
    Population,
    Window,
    Density,
    Diet,
    Generations,
    Pulses,
    LowReserve,
    SpatialHeadline,
    ShiftWindow,
    ShiftRow(usize),
    ReserveRow(usize),
    ReserveDistance,
    District(usize),
    DistrictScale,
    SpatialReference,
    ShiftEvidence,
    ReserveEvidence,
    DistrictEvidence,
}

#[derive(Component, Clone, Copy)]
struct Bar {
    series: Series,
    index: usize,
}

#[derive(Clone, Copy)]
enum Series {
    Population,
    Births,
    Deaths,
    Health,
    Energy,
    Diet,
    Generation,
    Reserve(usize),
    Shift(usize, bool),
    SpatialRange,
    SpatialObserved,
}

#[derive(Component)]
pub(super) struct DensityCell(usize);

#[derive(Component)]
pub(super) struct DistrictCell(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OShortcut {
    Observatory,
    FollowOldest,
    Ignore,
}

#[derive(Default, Resource)]
pub(super) struct OShortcutInput {
    modifiers: ModifiersState,
    pressed: Option<OShortcut>,
}

impl OShortcutInput {
    pub(super) fn modifiers(&self) -> ModifiersState {
        self.modifiers
    }
}

fn route_o_shortcut(modifiers: ModifiersState) -> OShortcut {
    if modifiers.control_key() {
        OShortcut::FollowOldest
    } else if modifiers.is_empty() {
        OShortcut::Observatory
    } else {
        OShortcut::Ignore
    }
}

fn read_o_shortcut(
    mut events: MessageReader<RawWinitWindowEvent>,
    mut input: ResMut<OShortcutInput>,
) {
    input.pressed = None;
    for event in events.read() {
        match &event.event {
            WindowEvent::ModifiersChanged(modifiers) => input.modifiers = modifiers.state(),
            WindowEvent::Focused(false) => {
                input.modifiers = ModifiersState::empty();
                input.pressed = None;
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.physical_key == PhysicalKey::Code(WindowKeyCode::KeyO)
                && event.state.is_pressed()
                && !event.repeat =>
            {
                // Use the flags at key-down. macOS can report modifiers
                // without a separate physical modifier-key press.
                input.pressed = Some(route_o_shortcut(input.modifiers));
            }
            _ => {}
        }
    }
}

pub(super) fn o_shortcut(
    keys: &ButtonInput<KeyCode>,
    raw: Option<&OShortcutInput>,
) -> Option<OShortcut> {
    if let Some(raw) = raw {
        return raw.pressed;
    }
    keys.just_pressed(KeyCode::KeyO).then(|| {
        if keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight]) {
            OShortcut::FollowOldest
        } else if keys.any_pressed([
            KeyCode::AltLeft,
            KeyCode::AltRight,
            KeyCode::SuperLeft,
            KeyCode::SuperRight,
            KeyCode::ShiftLeft,
            KeyCode::ShiftRight,
        ]) {
            OShortcut::Ignore
        } else {
            OShortcut::Observatory
        }
    })
}

struct ProjectionJob {
    snapshot: std::sync::Arc<scriptbots_runtime::RenderSnapshot>,
    window: usize,
    lineages: bool,
}

struct Projection {
    window: usize,
    lineages: bool,
    data: telemetry::Observatory,
}

struct ProjectionWorker {
    submit: std::sync::mpsc::SyncSender<ProjectionJob>,
    results: std::sync::mpsc::Receiver<Projection>,
    busy: bool,
    disconnected: bool,
}

impl ProjectionWorker {
    fn start(events: scriptbots_runtime::EventHub) -> std::io::Result<Self> {
        use std::sync::mpsc::sync_channel;
        let (submit, pending) = sync_channel::<ProjectionJob>(1);
        let (complete, results) = sync_channel(1);
        std::thread::Builder::new()
            .name("scriptbots-observatory".into())
            .spawn(move || {
                while let Ok(job) = pending.recv() {
                    let data = if job.lineages {
                        telemetry::Observatory::read_with_events(&job.snapshot, job.window, &events)
                    } else {
                        telemetry::Observatory::read(&job.snapshot, job.window)
                    };
                    if complete
                        .send(Projection {
                            window: job.window,
                            lineages: job.lineages,
                            data,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })?;
        Ok(Self {
            submit,
            results,
            busy: false,
            disconnected: false,
        })
    }

    fn poll(&mut self) -> Option<Projection> {
        match self.results.try_recv() {
            Ok(result) => {
                self.busy = false;
                Some(result)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.busy = false;
                self.disconnected = true;
                None
            }
        }
    }
}

pub(super) fn install(
    app: &mut App,
    hub: SnapshotHub,
    events: scriptbots_runtime::EventHub,
) -> std::io::Result<()> {
    app.insert_non_send_resource(ProjectionWorker::start(events)?)
        .insert_resource(PanelState {
            hub,
            cohorts: cohorts::Dashboard::default(),
            condition: condition::Dashboard::default(),
            ecology: ecology::Dashboard::default(),
            watch: None,
            watch_notice: "",
            signal: WatchSignal::Health,
            open: false,
            closed_this_frame: false,
            window: 480,
            sampled: None,
            refresh_after: 0.0,
            requested_open: None,
            mode: PanelMode::Cohorts,
        })
        .init_resource::<OShortcutInput>()
        .add_systems(
            Startup,
            (setup, apply_font).chain().after(super::setup_scene),
        )
        .add_systems(
            Update,
            (
                read_o_shortcut.before(interact),
                interact
                    .after(super::lab_workflows::update)
                    .before(super::handle_selection_input)
                    .before(super::close_on_esc),
                refresh.after(interact),
                cohorts::update.after(refresh),
                condition::update.after(refresh),
                ecology::update.after(refresh),
                lineages::refresh.after(refresh),
                layout_pages.after(interact),
                condition::layout.after(layout_pages),
                reserve_dock_space.after(super::layout_hud_panels),
            ),
        );
    Ok(())
}

fn apply_font(
    font: Option<Res<InterfaceFont>>,
    mut labels: Query<&mut TextFont, With<ObservatoryText>>,
) {
    if let Some(font) = font {
        for mut label in &mut labels {
            label.font = font.0.clone();
        }
    }
}

fn reserve_dock_space(
    dock: Query<&ComputedNode, With<super::HudControlDock>>,
    mut panel: Single<&mut Node, With<Panel>>,
) {
    let Ok(dock) = dock.single() else {
        return;
    };
    let logical_height = dock.size().y * dock.inverse_scale_factor();
    let bottom = Val::Px(24.0 + logical_height);
    if panel.bottom != bottom {
        panel.bottom = bottom;
    }
}

pub(super) fn world_input_allowed(state: Option<Res<PanelState>>) -> bool {
    state.is_none_or(|state| !state.open && !state.closed_this_frame)
}

fn setup(mut commands: Commands) {
    commands
        .spawn((
            Panel,
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(12.0),
                bottom: Val::Px(82.0),
                left: Val::Px(12.0),
                right: Val::Px(12.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(12.0),
                padding: UiRect::all(Val::Px(14.0)),
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(BACKDROP),
            BorderRadius::all(Val::Px(10.0)),
            GlobalZIndex(30),
        ))
        .with_children(|panel| {
            panel
                .spawn(Node {
                    flex_wrap: FlexWrap::Wrap,
                    row_gap: Val::Px(6.0),
                    ..row(12.0)
                })
                .with_children(|header| {
                    header.spawn(column()).with_children(|title| {
                        title.spawn(label("Observatory", 24.0, TEXT));
                        title.spawn((
                            label("Waiting for world data", 12.0, MUTED),
                            Readout::Boundary,
                        ));
                    });
                    header.spawn(Node {
                        flex_grow: 1.0,
                        ..default()
                    });
                    for (name, mode) in [
                        ("Population", PanelMode::Cohorts),
                        ("Time & place", PanelMode::Analysis),
                        ("Lineages", PanelMode::Lineages),
                        ("History", PanelMode::History),
                        ("Methods", PanelMode::Evidence),
                    ] {
                        button(header, name, PanelAction::Mode(mode));
                    }
                    button(header, "Back to field", PanelAction::Back);
                });
            panel
                .spawn(Node {
                    flex_wrap: FlexWrap::Wrap,
                    row_gap: Val::Px(4.0),
                    padding: UiRect::vertical(Val::Px(3.0)),
                    ..row(20.0)
                })
                .with_children(|cards| {
                    for (label_text, readout, color) in [
                        ("Living", Readout::Population, MINT),
                        ("Low reserves", Readout::LowReserve, AMBER),
                        (
                            "Diet clustering vs. shuffle",
                            Readout::SpatialHeadline,
                            BLUE,
                        ),
                    ] {
                        cards.spawn(row(6.0)).with_children(|card| {
                            card.spawn(label(label_text, 12.0, MUTED));
                            card.spawn((label("—", 15.0, color), readout));
                        });
                    }
                    cards.spawn(Node {
                        flex_grow: 1.0,
                        ..default()
                    });
                    cards
                        .spawn((
                            HistoryRanges,
                            Node {
                                display: Display::None,
                                ..row(5.0)
                            },
                        ))
                        .with_children(|ranges| {
                            for (name, window) in [
                                ("120 ticks", 120),
                                ("480 ticks", 480),
                                ("Full window", telemetry::MAX_WINDOW),
                            ] {
                                button(ranges, name, PanelAction::Window(window));
                            }
                        });
                });
            cohorts::page(panel);
            analysis_page(panel);
            lineages::page(panel);
            evidence_page(panel);
            panel
                .spawn((
                    Page(PanelMode::History),
                    Node {
                        display: Display::None,
                        flex_grow: 1.0,
                        min_height: Val::Px(0.0),
                        column_gap: Val::Px(12.0),
                        ..default()
                    },
                ))
                .with_children(|dashboard| {
                    dashboard.spawn(card()).with_children(|trends| {
                        trends.spawn(label("Ecosystem over time", 17.0, TEXT));
                        trends.spawn((
                            label("No completed ticks yet", 12.0, MUTED),
                            Readout::Window,
                        ));
                        for (name, series, tint) in [
                            ("Population", Series::Population, MINT),
                            ("Births", Series::Births, BLUE),
                            ("Deaths", Series::Deaths, AMBER),
                            ("Mean health", Series::Health, MINT),
                            ("Mean energy", Series::Energy, BLUE),
                        ] {
                            plot(trends, name, series, tint);
                        }
                    });
                    dashboard.spawn(card()).with_children(|land| {
                        land.spawn(label("Where creatures gather", 17.0, TEXT));
                        land.spawn((label("Density by area", 12.0, MUTED), Readout::Density));
                        land.spawn(Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(2.0),
                            flex_grow: 1.0,
                            min_height: Val::Px(34.0),
                            ..default()
                        })
                        .with_children(|grid| {
                            for y in 0..telemetry::MAP_ROWS {
                                grid.spawn(Node {
                                    column_gap: Val::Px(2.0),
                                    flex_grow: 1.0,
                                    ..default()
                                })
                                .with_children(|row| {
                                    for x in 0..telemetry::MAP_COLUMNS {
                                        row.spawn((
                                            Button,
                                            Node {
                                                flex_basis: Val::Px(0.0),
                                                flex_grow: 1.0,
                                                ..default()
                                            },
                                            BackgroundColor(TRACK),
                                            BorderRadius::all(Val::Px(2.0)),
                                            DensityCell(y * telemetry::MAP_COLUMNS + x),
                                        ));
                                    }
                                });
                            }
                        });
                        distribution(land, Readout::Diet, Series::Diet, &[AMBER, BLUE, MINT]);
                        distribution(
                            land,
                            Readout::Generations,
                            Series::Generation,
                            &[
                                Color::srgb(0.31, 0.47, 0.65),
                                BLUE,
                                MINT,
                                Color::srgb(0.72, 0.81, 0.47),
                                AMBER,
                            ],
                        );
                        land.spawn(label("Recent signals", 15.0, TEXT));
                        land.spawn((
                            label("Collecting 32 consecutive ticks", 12.0, MUTED),
                            Readout::Pulses,
                        ));
                    });
                });
        });
}

fn analysis_page(panel: &mut ChildSpawnerCommands) {
    panel
        .spawn((
            Page(PanelMode::Analysis),
            ScrollPosition::default(),
            Node {
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                overflow: Overflow::scroll_y(),
                ..default()
            },
        ))
        .with_children(|page| {
            page.spawn(Node {
                width: Val::Percent(100.0),
                row_gap: Val::Px(10.0),
                ..column()
            })
            .with_children(|sections| {
                ecology::section(sections);
                sections.spawn(label("Health and reserve distributions", 15.0, MUTED));
                condition::section(sections);
                sections.spawn(label("Spatial analysis and recent shifts", 15.0, MUTED));
                analysis_comparisons(sections);
            });
        });
}

fn analysis_comparisons(sections: &mut ChildSpawnerCommands) {
    sections
        .spawn((
            AnalysisColumns,
            Node {
                width: Val::Percent(100.0),
                flex_shrink: 0.0,
                column_gap: Val::Px(10.0),
                row_gap: Val::Px(10.0),
                ..default()
            },
        ))
        .with_children(|columns| {
            columns.spawn(card()).with_children(|left| {
                left.spawn(label("What changed recently?", 17.0, TEXT));
                left.spawn((label("", 11.0, MUTED), Readout::ShiftWindow));
                for index in 0..5 {
                    left.spawn(Node {
                        min_height: Val::Px(22.0),
                        ..row(9.0)
                    })
                    .with_children(|metric| {
                        metric.spawn((
                            Node {
                                flex_grow: 1.0,
                                ..default()
                            },
                            label("", 12.0, TEXT),
                            Readout::ShiftRow(index),
                        ));
                        metric
                            .spawn(Node {
                                width: Val::Percent(26.0),
                                height: Val::Px(8.0),
                                column_gap: Val::Px(2.0),
                                ..default()
                            })
                            .with_children(|meter| {
                                for (right, tint) in [(false, AMBER), (true, MINT)] {
                                    meter
                                        .spawn((
                                            Node {
                                                flex_basis: Val::Px(0.0),
                                                flex_grow: 1.0,
                                                justify_content: if right {
                                                    JustifyContent::Start
                                                } else {
                                                    JustifyContent::End
                                                },
                                                ..default()
                                            },
                                            BackgroundColor(TRACK),
                                        ))
                                        .with_child((
                                            Node {
                                                width: Val::Px(0.0),
                                                height: Val::Percent(100.0),
                                                ..default()
                                            },
                                            BackgroundColor(tint),
                                            Bar {
                                                series: Series::Shift(index, right),
                                                index,
                                            },
                                        ));
                                }
                            });
                    });
                }
                left.spawn((
                    Node {
                        margin: UiRect::top(Val::Px(8.0)),
                        ..default()
                    },
                    label("Energy reserves by diet", 17.0, TEXT),
                ));
                left.spawn(label("Shared histogram scale · reserves 0–2", 11.0, MUTED));
                for (diet, tint) in [AMBER, BLUE, MINT].into_iter().enumerate() {
                    left.spawn((label("", 12.0, tint), Readout::ReserveRow(diet)));
                    histogram(left, diet, tint);
                }
                left.spawn((label("", 11.0, MUTED), Readout::ReserveDistance));
            });
            columns.spawn(card()).with_children(|right| {
                right.spawn(label("Where are reserves running low?", 17.0, TEXT));
                right.spawn(label(
                    "Low / measured in each district · click to visit",
                    11.0,
                    MUTED,
                ));
                right.spawn((label("", 11.0, MUTED), Readout::DistrictScale));
                right
                    .spawn(Node {
                        min_height: Val::Px(180.0),
                        flex_grow: 1.0,
                        ..column()
                    })
                    .with_children(|grid| {
                        for y in 0..telemetry::DISTRICT_ROWS {
                            grid.spawn(Node {
                                column_gap: Val::Px(4.0),
                                flex_grow: 1.0,
                                ..default()
                            })
                            .with_children(|row| {
                                for x in 0..telemetry::DISTRICT_COLUMNS {
                                    let index = y * telemetry::DISTRICT_COLUMNS + x;
                                    row.spawn((
                                        Button,
                                        Node {
                                            flex_basis: Val::Px(0.0),
                                            flex_grow: 1.0,
                                            justify_content: JustifyContent::Center,
                                            align_items: AlignItems::Center,
                                            min_height: Val::Px(44.0),
                                            ..default()
                                        },
                                        BackgroundColor(TRACK),
                                        BorderRadius::all(Val::Px(5.0)),
                                        DistrictCell(index),
                                    ))
                                    .with_child((label("", 16.0, TEXT), Readout::District(index)));
                                }
                            });
                        }
                    });
                right.spawn(label("Do diets gather in different places?", 15.0, TEXT));
                spatial_comparison(right);
                right.spawn((label("", 12.0, MUTED), Readout::SpatialReference));
            });
        });
}

fn spatial_comparison(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                height: Val::Px(12.0),
                flex_shrink: 0.0,
                ..default()
            },
            BackgroundColor(TRACK),
            BorderRadius::all(Val::Px(3.0)),
        ))
        .with_children(|track| {
            track.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(2.0),
                    bottom: Val::Px(2.0),
                    width: Val::Px(0.0),
                    ..default()
                },
                BackgroundColor(BLUE),
                BorderRadius::all(Val::Px(3.0)),
                Bar {
                    series: Series::SpatialRange,
                    index: 0,
                },
            ));
            track.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    top: Val::Px(0.0),
                    bottom: Val::Px(0.0),
                    width: Val::Px(3.0),
                    ..default()
                },
                BackgroundColor(AMBER),
                BorderRadius::all(Val::Px(1.0)),
                Bar {
                    series: Series::SpatialObserved,
                    index: 0,
                },
            ));
        });
    parent.spawn(label(
        "Blue middle 80% of shuffles · amber observed score",
        11.0,
        MUTED,
    ));
}

fn histogram(parent: &mut ChildSpawnerCommands, diet: usize, tint: Color) {
    parent
        .spawn((
            Node {
                height: Val::Px(25.0),
                flex_shrink: 0.0,
                align_items: AlignItems::End,
                column_gap: Val::Px(2.0),
                ..default()
            },
            BackgroundColor(TRACK),
        ))
        .with_children(|columns| {
            for index in 0..telemetry::ENERGY_BINS {
                columns.spawn((
                    Node {
                        flex_basis: Val::Px(0.0),
                        flex_grow: 1.0,
                        height: Val::Px(0.0),
                        ..default()
                    },
                    BackgroundColor(tint),
                    Bar {
                        series: Series::Reserve(diet),
                        index,
                    },
                ));
            }
        });
}

fn evidence_page(panel: &mut ChildSpawnerCommands) {
    panel
        .spawn((
            Page(PanelMode::Evidence),
            ScrollPosition::default(),
            Node {
                display: Display::None,
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                overflow: Overflow::scroll_y(),
                ..column()
            },
        ))
        .with_children(|page| {
            for (heading, readout) in [
                (
                    "How much did the recent window move?",
                    Readout::ShiftEvidence,
                ),
                (
                    "How different are the diets’ reserves?",
                    Readout::ReserveEvidence,
                ),
                (
                    "Do traits and low reserves cluster?",
                    Readout::DistrictEvidence,
                ),
            ] {
                let (mut node, color, radius) = card();
                node.flex_basis = Val::Auto;
                node.flex_shrink = 0.0;
                page.spawn((node, color, radius)).with_children(|card| {
                    card.spawn(label(heading, 16.0, TEXT));
                    card.spawn((label("", 13.0, MUTED), readout));
                });
            }
        });
}

type AnalysisPages<'w, 's> = Query<
    'w,
    's,
    (
        &'static Page,
        &'static mut Node,
        Option<&'static mut ScrollPosition>,
        &'static ComputedNode,
    ),
>;
type AnalysisViewport<'w, 's> = (
    Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    Option<Res<'w, UiScale>>,
);
type AnalysisColumnsQuery<'w, 's> =
    Query<'w, 's, (&'static Children, &'static mut Node), (With<AnalysisColumns>, Without<Page>)>;

fn layout_pages(
    state: Res<PanelState>,
    (windows, scale): AnalysisViewport<'_, '_>,
    mut columns: AnalysisColumnsQuery<'_, '_>,
    mut cards: Query<&mut Node, (Without<AnalysisColumns>, Without<Page>)>,
    mut pages: AnalysisPages<'_, '_>,
    history_ranges: Single<Entity, With<HistoryRanges>>,
    mut events: MessageReader<MouseWheel>,
) {
    let window = windows.single().ok();
    let scale = scale.map_or(1.0, |scale| scale.0).max(0.1);
    let narrow = window.is_some_and(|window| window.width() / scale < 920.0);
    let direction = if narrow {
        FlexDirection::Column
    } else {
        FlexDirection::Row
    };
    if let Ok(node) = cards.get_mut(*history_ranges) {
        node.map_unchanged(|style| &mut style.display).set_if_neq(
            if state.mode == PanelMode::Cohorts {
                Display::None
            } else {
                Display::Flex
            },
        );
    }
    for (children, mut node) in &mut columns {
        if node.flex_direction != direction {
            node.flex_direction = direction;
            // A zero basis equalizes card widths in a row. In the vertical
            // stack, each card needs its full content height for scrolling.
            for &child in children {
                if let Ok(mut card) = cards.get_mut(child) {
                    card.flex_basis = if narrow { Val::Auto } else { Val::Px(0.0) };
                    card.flex_grow = if narrow { 0.0 } else { 1.0 };
                    card.flex_shrink = if narrow { 0.0 } else { 1.0 };
                }
            }
        }
    }
    let scroll_delta: f32 = events
        .read()
        .filter(|event| event.y.is_finite())
        .map(|event| {
            -event.y
                * if event.unit == MouseScrollUnit::Line {
                    40.0
                } else {
                    1.0 / scale
                }
        })
        .sum();
    for (page, mut node, scroll, geometry) in &mut pages {
        let display = if page.0 == state.mode {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
        if state.open
            && display == Display::Flex
            && scroll_delta.is_finite()
            && scroll_delta != 0.0
            && let Some(mut scroll) = scroll
        {
            let max_scroll = (geometry.content_size.y - geometry.size.y).max(0.0)
                * geometry.inverse_scale_factor;
            scroll.0.y = (scroll.0.y + scroll_delta).clamp(0.0, max_scroll);
        }
    }
}

fn label(text: &str, size: f32, color: Color) -> (Text, TextFont, TextColor, ObservatoryText) {
    (
        Text::new(text),
        TextFont::from_font_size(size),
        TextColor(color),
        ObservatoryText,
    )
}

fn row(gap: f32) -> Node {
    Node {
        align_items: AlignItems::Center,
        column_gap: Val::Px(gap),
        ..default()
    }
}

fn column() -> Node {
    Node {
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(4.0),
        ..default()
    }
}

fn card() -> (Node, BackgroundColor, BorderRadius) {
    (
        Node {
            flex_basis: Val::Px(0.0),
            flex_grow: 1.0,
            min_width: Val::Px(0.0),
            min_height: Val::Px(0.0),
            row_gap: Val::Px(6.0),
            padding: UiRect::all(Val::Px(12.0)),
            ..column()
        },
        BackgroundColor(SURFACE),
        BorderRadius::all(Val::Px(8.0)),
    )
}

fn button(parent: &mut ChildSpawnerCommands, name: &str, action: PanelAction) {
    parent
        .spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(10.0), Val::Px(7.0)),
                ..default()
            },
            BackgroundColor(TRACK),
            BorderRadius::all(Val::Px(6.0)),
            action,
        ))
        .with_child(label(name, 12.0, TEXT));
}

fn plot(parent: &mut ChildSpawnerCommands, name: &str, series: Series, color: Color) {
    parent
        .spawn(Node {
            flex_grow: 1.0,
            ..column()
        })
        .with_children(|plot| {
            plot.spawn(label(name, 11.0, MUTED));
            plot.spawn((
                Node {
                    flex_basis: Val::Px(0.0),
                    flex_grow: 1.0,
                    min_height: Val::Px(5.0),
                    align_items: AlignItems::End,
                    column_gap: Val::Px(1.0),
                    ..default()
                },
                BackgroundColor(TRACK),
            ))
            .with_children(|columns| {
                for index in 0..telemetry::CHART_BUCKETS {
                    columns.spawn((
                        Node {
                            flex_basis: Val::Px(0.0),
                            flex_grow: 1.0,
                            height: Val::Px(0.0),
                            ..default()
                        },
                        BackgroundColor(color),
                        Bar { series, index },
                    ));
                }
            });
        });
}

fn distribution(
    parent: &mut ChildSpawnerCommands,
    readout: Readout,
    series: Series,
    colors: &[Color],
) {
    parent.spawn((label("", 11.0, MUTED), readout));
    parent
        .spawn((
            Node {
                height: Val::Px(8.0),
                ..default()
            },
            BackgroundColor(TRACK),
        ))
        .with_children(|groups| {
            for (index, &color) in colors.iter().enumerate() {
                groups.spawn((
                    Node {
                        width: Val::Px(0.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(color),
                    Bar { series, index },
                ));
            }
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy tracks the independent panel, historical views and drilldown queries."
)]
pub(super) fn interact(
    keys: Res<ButtonInput<KeyCode>>,
    shortcut: Option<Res<OShortcutInput>>,
    opens: Query<&Interaction, (Changed<Interaction>, With<OpenButton>)>,
    mut actions: Query<(Ref<Interaction>, &PanelAction, &mut BackgroundColor)>,
    mut panel: Single<&mut Node, With<Panel>>,
    lab: Option<Res<super::lab_workflows::LabPresentation>>,
    mut state: ResMut<PanelState>,
    cells: Query<(&DensityCell, &Interaction), Changed<Interaction>>,
    districts: Query<(&DistrictCell, &Interaction), Changed<Interaction>>,
    creatures: Query<(&lineages::CreatureButton, &Interaction), Changed<Interaction>>,
    condition_bins: Query<(&condition::CellButton, &Interaction), Changed<Interaction>>,
    drilldown: (
        Res<super::SnapshotState>,
        Option<Res<super::CommandSubmitter>>,
    ),
    mut rig: ResMut<super::CameraRig>,
) {
    state.closed_this_frame = false;
    let mut open = state.open;
    let mut follow_cohort = false;
    let mut follow_condition = false;
    let mut visit_atlas = false;
    let requested_open = state.requested_open.take();
    if !super::lab_workflows::world_controls_allowed(lab) {
        open = false;
    } else if let Some(requested) = requested_open {
        open = requested;
    } else if open && keys.just_pressed(KeyCode::Escape) {
        open = false;
    } else if o_shortcut(&keys, shortcut.as_deref()) == Some(OShortcut::Observatory)
        || opens.iter().any(|item| *item == Interaction::Pressed)
    {
        open = !open;
    }
    for (interaction, &action, mut background) in &mut actions {
        if open && *interaction == Interaction::Pressed {
            match action {
                PanelAction::Back => open = false,
                PanelAction::Window(window) if window != state.window => {
                    state.window = window;
                    state.sampled = None;
                }
                PanelAction::Window(_) => {}
                PanelAction::Mode(mode) => state.select_mode(mode),
                PanelAction::Signal(signal) if state.mode == PanelMode::Lineages => {
                    state.select_signal(signal)
                }
                PanelAction::Signal(_) => {}
                PanelAction::CohortPartition(partition) => state.cohorts.set_partition(partition),
                PanelAction::FollowCohort => follow_cohort = interaction.is_changed(),
                PanelAction::ConditionCohort(cohort) => state.condition.select_cohort(cohort),
                PanelAction::FollowCondition => follow_condition = true,
                PanelAction::AtlasLayer(layer) => state.ecology.select_layer(layer),
                PanelAction::VisitAtlas => visit_atlas = true,
                PanelAction::LatestTimeline => state.ecology.follow_latest(),
                PanelAction::TimelineStep(delta) if interaction.is_changed() => {
                    state.ecology.step(delta);
                }
                PanelAction::TimelineStep(_) => {}
            }
        }
        let selected = matches!(action, PanelAction::Window(window) if window == state.window)
            || matches!(action, PanelAction::Mode(mode) if mode == state.mode)
            || matches!(action, PanelAction::Signal(signal) if signal == state.signal)
            || matches!(action, PanelAction::CohortPartition(partition) if partition == state.cohorts.partition())
            || matches!(action, PanelAction::ConditionCohort(cohort) if cohort == state.condition.cohort())
            || matches!(action, PanelAction::AtlasLayer(layer) if layer == state.ecology.layer());
        let color = if selected || *interaction != Interaction::None {
            Color::srgb(0.17, 0.31, 0.33)
        } else {
            TRACK
        };
        if background.0 != color {
            background.0 = color;
        }
    }
    let target = match state.mode {
        PanelMode::Analysis if visit_atlas && state.sampled.is_some() => state
            .ecology
            .visit(state.hub.latest().session_id)
            .map(|index| (index, telemetry::ATLAS_COLUMNS, telemetry::ATLAS_ROWS)),
        PanelMode::Analysis => districts
            .iter()
            .find(|(_, interaction)| **interaction == Interaction::Pressed)
            .map(|(cell, _)| {
                (
                    cell.0,
                    telemetry::DISTRICT_COLUMNS,
                    telemetry::DISTRICT_ROWS,
                )
            }),
        PanelMode::History => cells
            .iter()
            .find(|(_, interaction)| **interaction == Interaction::Pressed)
            .map(|(cell, _)| (cell.0, telemetry::MAP_COLUMNS, telemetry::MAP_ROWS)),
        PanelMode::Cohorts | PanelMode::Lineages | PanelMode::Evidence => None,
    };
    if open && let Some((index, columns, rows)) = target {
        let snapshot = state.hub.latest();
        let world = &snapshot.world.world;
        let column = index % columns;
        let row = index / columns;
        let focus = Vec2::new(
            (column as f32 + 0.5) * world.width as f32 / columns as f32,
            (row as f32 + 0.5) * world.height as f32 / rows as f32,
        );
        rig.focus_at(focus);
        rig.distance = rig.distance.min(900.0);
        open = false;
    }
    let mut creature_target = None;
    if open && state.sampled.is_some() {
        if state.mode == PanelMode::Cohorts && follow_cohort {
            creature_target = state.cohorts.target(state.hub.latest().session_id);
        } else if state.mode == PanelMode::Analysis {
            if let Some((cell, _)) = condition_bins
                .iter()
                .find(|(_, interaction)| **interaction == Interaction::Pressed)
            {
                state.condition.select_bin(cell);
            }
            if follow_condition {
                let session = state.hub.latest().session_id;
                creature_target = state.condition.target(session);
            }
        } else if state.mode == PanelMode::Lineages {
            creature_target = creatures.iter().find_map(|(button, interaction)| {
                (*interaction == Interaction::Pressed)
                    .then_some(button.target)
                    .flatten()
            });
        }
    }
    if let Some(uid) = creature_target {
        let (world, submitter) = &drilldown;
        let submitted =
            world
                .latest
                .as_ref()
                .zip(submitter.as_deref())
                .is_some_and(|(snapshot, submitter)| {
                    snapshot
                        .agents
                        .iter()
                        .find(|agent| agent.uid == uid)
                        .is_some_and(|agent| {
                            super::submit_creature_selection(
                                submitter,
                                &mut rig,
                                snapshot,
                                agent,
                                super::SelectionMode::Replace,
                                "Observatory creature",
                                true,
                            )
                        })
                });
        if submitted {
            open = false;
        } else if state.mode == PanelMode::Cohorts {
            state.cohorts.unavailable();
        } else if state.mode == PanelMode::Analysis {
            state.condition.unavailable();
        } else {
            state.watch_notice = "This creature could not be followed. Choose a living row.";
        }
    }
    if state.open != open {
        state.closed_this_frame = !open;
        state.open = open;
        state.sampled = None;
        panel.display = if open { Display::Flex } else { Display::None };
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Each Observatory visual element declares its own Bevy query access."
)]
fn refresh(
    time: Res<Time<Real>>,
    change_tick: SystemChangeTick,
    mut state: ResMut<PanelState>,
    mut worker: NonSendMut<ProjectionWorker>,
    mut readouts: Query<(&Readout, &mut Text)>,
    mut bars: Query<(&Bar, &mut Node)>,
    mut cells: Query<(&DensityCell, &mut BackgroundColor), Without<DistrictCell>>,
    mut districts: Query<(&DistrictCell, &mut BackgroundColor)>,
    mut profile: Local<Option<bool>>,
    mut profile_force_style_refresh: Local<Option<bool>>,
) {
    let result = worker.poll();
    if !state.open {
        return;
    }
    if worker.disconnected {
        state.sampled = None;
        state.watch_notice = "Observatory history is unavailable.";
        return;
    }
    let is_lineages = state.mode == PanelMode::Lineages;
    let mut view = result
        .filter(|result| {
            result.window == state.window
                && result.lineages == is_lineages
                && result.data.source.session_id == state.hub.latest().session_id
        })
        .map(|result| result.data);
    if let Some(view) = &view {
        state.sampled = Some(view.source.snapshot);
    }
    if !worker.busy && (state.sampled.is_none() || time.elapsed_secs_f64() >= state.refresh_after) {
        let snapshot = state.hub.latest();
        if state.sampled != Some(snapshot.revision) {
            worker.busy = worker
                .submit
                .try_send(ProjectionJob {
                    snapshot,
                    window: state.window,
                    lineages: is_lineages,
                })
                .is_ok();
            state.refresh_after = time.elapsed_secs_f64() + 0.25;
        }
    }
    let Some(mut view) = view.take() else { return };
    let started = profile
        .get_or_insert_with(|| {
            std::env::var("SCRIPTBOTS_OBSERVATORY_PROFILE").as_deref() == Ok("1")
        })
        .then(std::time::Instant::now);
    if is_lineages {
        state.watch = Some(std::mem::take(&mut view.watch));
    }
    let max_population = view
        .trend
        .iter()
        .map(|point| point.peak_population)
        .max()
        .unwrap_or(0);
    let max_turnover = view
        .trend
        .iter()
        .map(|point| fraction(point.births.max(point.deaths), point.samples))
        .fold(0.0_f32, f32::max);
    let max_energy = view
        .trend
        .iter()
        .filter_map(|point| point.mean_energy)
        .fold(2.0_f32, f32::max);
    let max_density = view.density.iter().copied().max().unwrap_or(0);
    let reserve_scale = view
        .analysis
        .diet_reserves
        .iter()
        .map(|distribution| {
            fraction(
                distribution.bins.iter().copied().max().unwrap_or(0),
                distribution.count,
            )
        })
        .fold(0.0_f32, f32::max)
        .max(f32::EPSILON);
    for (&readout, mut text) in &mut readouts {
        let current = readout_text(
            readout,
            &view,
            max_population,
            max_turnover,
            max_energy,
            max_density,
        );
        if **text != current {
            **text = current;
        }
    }
    for (&Bar { series, index }, mut node) in &mut bars {
        if matches!(series, Series::SpatialRange | Series::SpatialObserved) {
            let reference = view.analysis.spatial_diet.as_ref();
            let display = if reference.is_some() {
                Display::Flex
            } else {
                Display::None
            };
            node.reborrow()
                .map_unchanged(|node| &mut node.display)
                .set_if_neq(display);
            if let Some(reference) = reference {
                let position =
                    |bits: f64| (100.0 * (bits / reference.scale_max_bits).clamp(0.0, 1.0)) as f32;
                if matches!(series, Series::SpatialRange) {
                    let low = position(reference.shuffled_p10_bits);
                    let high = position(reference.shuffled_p90_bits);
                    node.reborrow()
                        .map_unchanged(|node| &mut node.left)
                        .set_if_neq(Val::Percent(low));
                    node.map_unchanged(|node| &mut node.width)
                        .set_if_neq(Val::Percent((high - low).max(0.0)));
                } else {
                    node.map_unchanged(|node| &mut node.left)
                        .set_if_neq(Val::Percent(position(reference.observed_bits).min(99.0)));
                }
            }
            continue;
        }
        if let Series::Reserve(diet) = series {
            let distribution = &view.analysis.diet_reserves[diet];
            node.map_unchanged(|node| &mut node.height)
                .set_if_neq(Val::Percent(
                    100.0 * fraction(distribution.bins[index], distribution.count) / reserve_scale,
                ));
            continue;
        }
        if let Series::Shift(metric, right) = series {
            let movement =
                shift_metric(&view, metric).map_or(0.0, |row| 2.0 * row.recent_superiority - 1.0);
            let width = if right { movement } else { -movement };
            node.map_unchanged(|node| &mut node.width)
                .set_if_neq(Val::Percent(100.0 * width.max(0.0) as f32));
            continue;
        }
        if let Series::Diet | Series::Generation = series {
            let count = if matches!(series, Series::Diet) {
                view.diets[index]
            } else {
                view.generations[index]
            };
            node.map_unchanged(|node| &mut node.width)
                .set_if_neq(Val::Percent(100.0 * fraction(count, view.population)));
            continue;
        }
        // Right-align short histories. Buckets contain equal sample counts to
        // within one sample, and the caption reports omitted ticks separately.
        let offset = telemetry::CHART_BUCKETS - view.trend.len();
        let entry = index
            .checked_sub(offset)
            .and_then(|index| view.trend.get(index));
        let height = Val::Percent(entry.map_or(0.0, |point| {
            100.0
                * match series {
                    Series::Population => fraction(point.population, max_population),
                    Series::Births => {
                        fraction(point.births, point.samples) / max_turnover.max(f32::EPSILON)
                    }
                    Series::Deaths => {
                        fraction(point.deaths, point.samples) / max_turnover.max(f32::EPSILON)
                    }
                    Series::Health => point.mean_health.unwrap_or(0.0).clamp(0.0, 2.0) / 2.0,
                    Series::Energy => point.mean_energy.unwrap_or(0.0).max(0.0) / max_energy,
                    Series::Diet
                    | Series::Generation
                    | Series::Reserve(_)
                    | Series::Shift(_, _)
                    | Series::SpatialRange
                    | Series::SpatialObserved => 0.0,
                }
        }));
        node.map_unchanged(|node| &mut node.height)
            .set_if_neq(height);
    }
    for (cell, mut background) in &mut cells {
        let intensity = fraction(view.density[cell.0], max_density).sqrt();
        background.set_if_neq(BackgroundColor(Color::srgb(
            0.094 + intensity * 0.31,
            0.148 + intensity * 0.65,
            0.170 + intensity * 0.44,
        )));
    }
    for (cell, mut background) in &mut districts {
        let district = &view.analysis.districts[cell.0];
        let color = district
            .estimated_low_share
            .zip(view.analysis.positioned_low_share)
            .map_or(TRACK, |(score, reference)| {
                let delta = (score - reference) as f32;
                let strength = (2.0 * delta.abs().sqrt()).min(1.0);
                if delta > 0.0 {
                    Color::srgb(
                        0.105 + strength * 0.42,
                        0.154 + strength * 0.18,
                        0.171 - strength * 0.05,
                    )
                } else {
                    Color::srgb(
                        0.105 - strength * 0.049,
                        0.154 + strength * 0.24,
                        0.171 + strength * 0.16,
                    )
                }
            });
        if background.0 != color {
            background.0 = color;
        }
    }
    if let Some(started) = started {
        // Profiling can restore the old invalidation workload against the same executable.
        if *profile_force_style_refresh.get_or_insert_with(|| {
            std::env::var("SCRIPTBOTS_OBSERVATORY_FORCE_STYLE_REFRESH").as_deref() == Ok("1")
        }) {
            for (_, mut node) in &mut bars {
                node.set_changed();
            }
            for (_, mut color) in &mut cells {
                color.set_changed();
            }
        }
        let refresh_us = started.elapsed().as_micros() as u64;
        let tick = change_tick.this_run();
        tracing::info!(
            mode = ?state.mode,
            snapshot = ?view.source.snapshot,
            refresh_us,
            changed_bars = bars.iter_mut().filter(|(_, node)| node.last_changed() == tick).count(),
            changed_density_cells = cells
                .iter_mut()
                .filter(|(_, color)| color.last_changed() == tick)
                .count(),
            "Observatory chart refresh"
        );
    }
    if state.mode == PanelMode::Cohorts {
        state.cohorts.publish(view.source.session_id, view.cohorts);
    } else if state.mode == PanelMode::Analysis {
        let window = state.window;
        state.ecology.publish(&view, window);
        state.condition.replace(view);
    }
}

fn fraction(count: usize, maximum: usize) -> f32 {
    count as f32 / maximum.max(1) as f32
}

const DIET_NAMES: [&str; 3] = ["Meat-oriented", "Mixed", "Plant-oriented"];
const SHIFT_ROWS: [&str; 5] = [
    "energy",
    "health",
    "birth_rate",
    "death_rate",
    "spike_hit_rate",
];

fn shift_metric(view: &telemetry::Observatory, index: usize) -> Option<&telemetry::ShiftMetric> {
    let name = *SHIFT_ROWS.get(index)?;
    view.analysis
        .shift
        .as_ref()?
        .metrics
        .iter()
        .find(|metric| metric.metric == name)
}

fn shift_label(metric: &str) -> &'static str {
    match metric {
        "energy" => "Energy",
        "health" => "Health",
        "birth_rate" => "Births / 100",
        "death_rate" => "Deaths / 100",
        "spike_hit_rate" => "Spike hits / 100",
        _ => "Metric",
    }
}

fn widest_reserve_gap(view: &telemetry::Observatory) -> Option<&telemetry::ReserveDistance> {
    view.analysis
        .reserve_distances
        .iter()
        .max_by(|left, right| left.distance.total_cmp(&right.distance))
}

fn readout_text(
    readout: Readout,
    view: &telemetry::Observatory,
    peak: usize,
    turnover: f32,
    energy: f32,
    density: usize,
) -> String {
    let estimate = |value: Option<f64>| value.map_or_else(|| "—".into(), |v| format!("≈{v:.2}"));
    match readout {
        Readout::Boundary => format!("Live world  ·  tick {}", view.tick),
        Readout::Population => view.population.to_string(),
        Readout::LowReserve => {
            let reserve = &view.analysis.reserves;
            if reserve.count == 0 {
                "—".into()
            } else {
                format!("{} / {}  ·  {:.0}%", reserve.low, reserve.count,
                    100.0 * fraction(reserve.low, reserve.count))
            }
        }
        Readout::SpatialHeadline => view.analysis.spatial_diet.as_ref().map_or_else(
            || "—".into(),
            |space| {
                let difference = space.observed_bits - space.shuffled_median_bits;
                let rounded = if difference.abs() < 0.005 { 0.0 } else { difference };
                format!("{rounded:+.2} bits")
            },
        ),
        Readout::ShiftWindow => view.analysis.shift.as_ref().map_or_else(
            || format!("Needs two contiguous windows of at least {} ticks each.", telemetry::MIN_SHIFT_TICKS),
            |shift| format!(
                "Ticks {}–{} vs {}–{}  ·  {} per side  ·  medians, then rank direction",
                shift.first_tick, shift.split_tick, shift.split_tick + 1, shift.last_tick, shift.ticks_per_window,
            ),
        ),
        Readout::ShiftRow(index) => shift_metric(view, index).map_or_else(String::new, |metric| {
            let share = metric.recent_superiority;
            let movement = if share < 0.5 { "lower" } else { "higher" };
            let score = if (share - 0.5).abs() < 0.005 {
                "balanced".to_owned()
            } else {
                format!("{:.1}% ranks {movement}", 100.0 * share.max(1.0 - share))
            };
            format!("{}   {:.2} → {:.2}   ·   {score}", shift_label(metric.metric), metric.earlier_median, metric.recent_median)
        }),
        Readout::ReserveRow(diet) => {
            let reserve = &view.analysis.diet_reserves[diet];
            format!("{}   ·   n={}   ·   P10 {}   ·   median {}   ·   {} low",
                DIET_NAMES[diet], reserve.count, estimate(reserve.p10), estimate(reserve.median), reserve.low,
            )
        }
        Readout::ReserveDistance => widest_reserve_gap(view).map_or_else(
            || "Two measured diets are needed for a comparison.".into(),
            |gap| format!("Widest reserve gap  ·  {} / {}  ·  {:.2} energy units",
                DIET_NAMES[gap.diets[0]], DIET_NAMES[gap.diets[1]], gap.distance),
        ),
        Readout::District(index) => {
            let district = &view.analysis.districts[index];
            if district.count == 0 {
                "—".into()
            } else {
                format!("{}/{}", district.low, district.count)
            }
        }
        Readout::DistrictScale => view.analysis.positioned_low_share.map_or_else(
            || "No positioned reserve measurements yet.".into(),
            |share| format!("World {:.0}% at or below {:.2}  ·  Amber above world share  ·  Teal below",
                share * 100.0, view.analysis.low_reserve_threshold),
        ),
        Readout::SpatialReference => view.analysis.spatial_diet.as_ref().map_or_else(
            || format!("Reference needs {} measured creatures, multiple diets, and multiple districts.", telemetry::MIN_SPATIAL_SAMPLE),
            |space| format!("Observed {:.2} bits vs {:.2} shuffled median. {} of {} shuffles were as separated. n={} of {}.",
                space.observed_bits, space.shuffled_median_bits, space.as_high_or_higher,
                space.shuffles, space.sample, space.eligible),
        ),
        Readout::ShiftEvidence => view.analysis.shift.as_ref().and_then(|shift| {
            let metric = shift.metrics.first()?;
            let pairs = shift.ticks_per_window.pow(2);
            Some(format!(
                "{}  ·  A = (wins + ½ ties) / {pairs} = {:.3}.\nThe two windows contain {} ticks each. A = 0.5 when ranks balance. Birth, death, and spike counts use the population at the preceding boundary per 100. These are observed ranks from dependent ticks. Missing ticks suspend the comparison.",
                shift_label(metric.metric), metric.recent_superiority, shift.ticks_per_window,
            ))
        }).unwrap_or_else(|| format!("A = (wins + ½ ties) / pairs. At least {} contiguous ticks per side are needed, plus the preceding boundary.", telemetry::MIN_SHIFT_TICKS)),
        Readout::ReserveEvidence => widest_reserve_gap(view).map_or_else(
            || "W₁ = Σ |CDF₁ − CDF₂| × bin width. Two measured diets are needed.".into(),
            |gap| format!(
                "W₁ = Σ |CDF₁ − CDF₂| × {:.3} = {:.3} energy units for {} and {}.\nThis is the average distance to align the two binned distributions. Bin-center rounding changes W₁ by at most {:.3} and each quantile estimate by at most {:.4}, before display rounding. Full census of finite reserves from 0–2. Low means ≤ {:.2}.",
                telemetry::ENERGY_BIN_WIDTH, gap.distance, DIET_NAMES[gap.diets[0]], DIET_NAMES[gap.diets[1]],
                view.analysis.distance_error_bound, view.analysis.quantile_error_bound, view.analysis.low_reserve_threshold,
            ),
        ),
        Readout::DistrictEvidence => {
            let reference = view.analysis.positioned_low_share.map_or_else(|| "unavailable".into(), |p| format!("{p:.3}"));
            let spatial = view.analysis.spatial_diet.as_ref().map_or_else(
                || "A shuffled reference is unavailable for this cut.".to_owned(),
                |space| format!("I(diet; district) = Σ p(d,x) log₂[p(d,x)/(p(d)p(x))] = {:.3} bits. Shuffled median {:.3}. {} of {} references meet or exceed the observation.", space.observed_bits, space.shuffled_median_bits, space.as_high_or_higher, space.shuffles),
            );
            format!(
                "Local estimate = (low + {:.0} × {reference}) / (measured + {:.0}). Pooling keeps sparse districts near the world share.\n{spatial}\nShuffling preserves diet totals and positions in the bounded UID sample. It describes association at this cut. Geometry, placement and prior history can all contribute.",
                view.analysis.pooling_weight, view.analysis.pooling_weight,
            )
        }
        Readout::Window => match (view.trend.first(), view.trend.last()) {
            (Some(first), Some(last)) => format!(
                "Ticks {}–{}  ·  {} samples, {} missing ticks\nCompleted peak {}  ·  Turnover 0–{:.2}/tick  ·  Health 0–2  ·  Energy 0–{:.2}",
                first.first_tick,
                last.last_tick,
                view.history_samples,
                view.missing_ticks,
                peak,
                turnover,
                energy,
            ),
            _ => "Waiting for completed ticks".to_owned(),
        },
        Readout::Density => {
            let [width, height] = view.world_size;
            format!(
                "{width} × {height} units  ·  0–{density} creatures per cell  ·  Click a cell to visit"
            )
        }
        Readout::Diet => {
            let [meat, mixed, plants] = view.diets;
            format!("Diet  ·  {meat} meat-oriented  /  {mixed} mixed  /  {plants} plant-oriented")
        }
        Readout::Generations => {
            let [first, second, third, fourth, fifth] = view.generations;
            format!(
                "Generation  ·  0 ({first})  /  1 ({second})  /  2–3 ({third})  /  4–7 ({fourth})  /  8+ ({fifth})"
            )
        }
        Readout::Pulses if view.pulse_samples == 0 => "Collecting 32 consecutive ticks".to_owned(),
        Readout::Pulses if view.pulses.is_empty() => {
            "No population or death-rate threshold crossed in the last 32 ticks.".to_owned()
        }
        Readout::Pulses => view
            .pulses
            .iter()
            .map(|pulse| {
                if pulse.kind == "death_rate_increase" {
                    format!(
                        "Deaths accelerated from {:.2} to {:.2} per tick",
                        pulse.baseline, pulse.observed
                    )
                } else {
                    format!(
                        "Population changed from {:.0} to {:.0} over ticks {}–{}",
                        pulse.baseline, pulse.observed, pulse.from_tick, pulse.through_tick
                    )
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_observatory_and_follow_as_distinct_shortcuts() {
        assert_eq!(
            route_o_shortcut(ModifiersState::empty()),
            OShortcut::Observatory
        );
        assert_eq!(
            route_o_shortcut(ModifiersState::CONTROL),
            OShortcut::FollowOldest
        );
        assert_eq!(route_o_shortcut(ModifiersState::SUPER), OShortcut::Ignore);

        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyO);
        let input = OShortcutInput {
            modifiers: ModifiersState::empty(),
            pressed: Some(OShortcut::FollowOldest),
        };
        // The physical key state may have no held modifier by the time Update runs.
        assert_eq!(
            o_shortcut(&keys, Some(&input)),
            Some(OShortcut::FollowOldest)
        );
        assert_eq!(o_shortcut(&keys, None), Some(OShortcut::Observatory));
    }

    #[test]
    fn equal_chart_projection_keeps_layout_clean_and_changed_sample_updates_it() {
        use scriptbots_core::{ScriptBotsConfig, WorldState};
        use scriptbots_runtime::{HostCore, HostCoreOptions, HostSessionId};
        use std::sync::mpsc::sync_channel;

        let world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(3),
            ..default()
        })
        .unwrap();
        let host =
            HostCore::new(HostSessionId::new(81), world, HostCoreOptions::default()).unwrap();
        let hub = host.snapshot_hub();
        let (submit, _jobs) = sync_channel(1);
        let (result, results) = sync_channel(1);
        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_non_send_resource(ProjectionWorker {
                submit,
                results,
                busy: false,
                disconnected: false,
            })
            .insert_resource(PanelState {
                hub: hub.clone(),
                cohorts: cohorts::Dashboard::default(),
                condition: condition::Dashboard::default(),
                ecology: ecology::Dashboard::default(),
                watch: None,
                watch_notice: "",
                signal: WatchSignal::Health,
                open: true,
                closed_this_frame: false,
                window: 60,
                sampled: None,
                refresh_after: 1.0,
                requested_open: None,
                mode: PanelMode::History,
            })
            .add_systems(Update, refresh);
        let diet = app
            .world_mut()
            .spawn((
                Bar {
                    series: Series::Diet,
                    index: 0,
                },
                Node::default(),
            ))
            .id();
        let cell = app
            .world_mut()
            .spawn((DensityCell(0), BackgroundColor(Color::BLACK)))
            .id();
        let spatial_range = app
            .world_mut()
            .spawn((
                Bar {
                    series: Series::SpatialRange,
                    index: 0,
                },
                Node::default(),
            ))
            .id();
        let deliver = |count| {
            let mut data = telemetry::Observatory::read(&hub.latest(), 60);
            data.population = 2;
            data.diets = [count, 2 - count, 0];
            data.density.fill(0);
            data.density[0] = count;
            data.analysis.spatial_diet = None;
            result
                .send(Projection {
                    window: 60,
                    lineages: false,
                    data,
                })
                .unwrap();
        };
        let stamps = |world: &World| {
            (
                world.entity(diet).get_ref::<Node>().unwrap().last_changed(),
                world
                    .entity(cell)
                    .get_ref::<BackgroundColor>()
                    .unwrap()
                    .last_changed(),
                world
                    .entity(spatial_range)
                    .get_ref::<Node>()
                    .unwrap()
                    .last_changed(),
            )
        };

        deliver(1);
        app.update();
        let drawn = stamps(app.world());
        assert_eq!(
            app.world().get::<Node>(diet).unwrap().width,
            Val::Percent(50.0)
        );
        assert_eq!(
            app.world().get::<Node>(spatial_range).unwrap().display,
            Display::None
        );
        deliver(1);
        app.update();
        assert_eq!(stamps(app.world()), drawn);

        deliver(0);
        app.update();
        let changed = stamps(app.world());
        assert_ne!(changed.0, drawn.0);
        assert_ne!(changed.1, drawn.1);
        assert_eq!(changed.2, drawn.2);
        assert_eq!(
            app.world().get::<Node>(diet).unwrap().width,
            Val::Percent(0.0)
        );
        assert_eq!(
            *app.world().get::<BackgroundColor>(cell).unwrap(),
            BackgroundColor(Color::srgb(0.094, 0.148, 0.170))
        );
    }
}
