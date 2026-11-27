//! Native whole-world monitoring over immutable owner publications.

use bevy::prelude::*;
use bevy::winit::RawWinitWindowEvent;
use scriptbots_runtime::{SnapshotHub, SnapshotRevision, observatory as telemetry};
use winit::{
    event::WindowEvent,
    keyboard::{KeyCode as WindowKeyCode, ModifiersState, PhysicalKey},
};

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
    open: bool,
    closed_this_frame: bool,
    window: usize,
    sampled: Option<SnapshotRevision>,
    refresh_after: f64,
    requested_open: Option<bool>,
}

impl PanelState {
    pub(super) fn open(&self) -> bool {
        self.open
    }

    pub(super) fn window(&self) -> usize {
        self.window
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
}

#[derive(Component, Clone, Copy)]
enum Readout {
    Boundary,
    Population,
    Health,
    Energy,
    Window,
    Density,
    Diet,
    Generations,
    Pulses,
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
}

#[derive(Component)]
pub(super) struct DensityCell(usize);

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

pub(super) fn install(app: &mut App, hub: SnapshotHub) {
    app.insert_resource(PanelState {
        hub,
        open: false,
        closed_this_frame: false,
        window: 480,
        sampled: None,
        refresh_after: 0.0,
        requested_open: None,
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
            reserve_dock_space.after(super::layout_hud_panels),
        ),
    );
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
                    for (name, window) in [
                        ("120 ticks", 120),
                        ("480 ticks", 480),
                        ("Full window", telemetry::MAX_WINDOW),
                    ] {
                        button(header, name, PanelAction::Window(window));
                    }
                    button(header, "Back to field", PanelAction::Back);
                });
            panel.spawn(row(12.0)).with_children(|cards| {
                for (label_text, readout, color) in [
                    ("Living creatures", Readout::Population, MINT),
                    ("Mean health", Readout::Health, MINT),
                    ("Mean energy", Readout::Energy, BLUE),
                ] {
                    cards.spawn(card()).with_children(|card| {
                        card.spawn(label(label_text, 12.0, MUTED));
                        card.spawn((label("—", 23.0, color), readout));
                    });
                }
            });
            panel
                .spawn(Node {
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    column_gap: Val::Px(12.0),
                    ..default()
                })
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

pub(super) fn interact(
    keys: Res<ButtonInput<KeyCode>>,
    shortcut: Option<Res<OShortcutInput>>,
    opens: Query<&Interaction, (Changed<Interaction>, With<OpenButton>)>,
    mut actions: Query<(&Interaction, &PanelAction, &mut BackgroundColor)>,
    mut panel: Single<&mut Node, With<Panel>>,
    lab: Option<Res<super::lab_workflows::LabPresentation>>,
    mut state: ResMut<PanelState>,
    cells: Query<(&DensityCell, &Interaction), Changed<Interaction>>,
    mut rig: ResMut<super::CameraRig>,
) {
    state.closed_this_frame = false;
    let mut open = state.open;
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
    for (&interaction, &action, mut background) in &mut actions {
        if open && interaction == Interaction::Pressed {
            match action {
                PanelAction::Back => open = false,
                PanelAction::Window(window) if window != state.window => {
                    state.window = window;
                    state.sampled = None;
                }
                PanelAction::Window(_) => {}
            }
        }
        let selected = matches!(action, PanelAction::Window(window) if window == state.window);
        let color = if selected || interaction != Interaction::None {
            Color::srgb(0.17, 0.31, 0.33)
        } else {
            TRACK
        };
        if background.0 != color {
            background.0 = color;
        }
    }
    if open
        && let Some((cell, _)) = cells
            .iter()
            .find(|(_, interaction)| **interaction == Interaction::Pressed)
    {
        let snapshot = state.hub.latest();
        let world = &snapshot.world.world;
        let column = cell.0 % telemetry::MAP_COLUMNS;
        let row = cell.0 / telemetry::MAP_COLUMNS;
        let focus = Vec2::new(
            (column as f32 + 0.5) * world.width as f32 / telemetry::MAP_COLUMNS as f32,
            (row as f32 + 0.5) * world.height as f32 / telemetry::MAP_ROWS as f32,
        );
        rig.focus_at(focus);
        rig.distance = rig.distance.min(900.0);
        open = false;
    }
    if state.open != open {
        state.closed_this_frame = !open;
        state.open = open;
        state.sampled = None;
        panel.display = if open { Display::Flex } else { Display::None };
    }
}

fn refresh(
    time: Res<Time<Real>>,
    mut state: ResMut<PanelState>,
    mut readouts: Query<(&Readout, &mut Text)>,
    mut bars: Query<(&Bar, &mut Node)>,
    mut cells: Query<(&DensityCell, &mut BackgroundColor)>,
) {
    if !state.open || (state.sampled.is_some() && time.elapsed_secs_f64() < state.refresh_after) {
        return;
    }
    let snapshot = state.hub.latest();
    if state.sampled == Some(snapshot.revision) {
        return;
    }
    state.sampled = Some(snapshot.revision);
    state.refresh_after = time.elapsed_secs_f64() + 0.25;
    let view = telemetry::Observatory::read(&snapshot, state.window);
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
        if let Series::Diet | Series::Generation = series {
            let count = if matches!(series, Series::Diet) {
                view.diets[index]
            } else {
                view.generations[index]
            };
            node.width = Val::Percent(100.0 * fraction(count, view.population));
            continue;
        }
        // Right-align short histories. Buckets contain equal sample counts to
        // within one sample, and the caption reports omitted ticks separately.
        let offset = telemetry::CHART_BUCKETS - view.trend.len();
        let entry = index
            .checked_sub(offset)
            .and_then(|index| view.trend.get(index));
        node.height = Val::Percent(entry.map_or(0.0, |point| {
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
                    Series::Diet | Series::Generation => 0.0,
                }
        }));
    }
    for (cell, mut background) in &mut cells {
        let intensity = fraction(view.density[cell.0], max_density).sqrt();
        background.0 = Color::srgb(
            0.094 + intensity * 0.31,
            0.148 + intensity * 0.65,
            0.170 + intensity * 0.44,
        );
    }
}

fn fraction(count: usize, maximum: usize) -> f32 {
    count as f32 / maximum.max(1) as f32
}

fn readout_text(
    readout: Readout,
    view: &telemetry::Observatory,
    peak: usize,
    turnover: f32,
    energy: f32,
    density: usize,
) -> String {
    let mean = |value: Option<f32>| value.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
    match readout {
        Readout::Boundary => format!("Live world  ·  tick {}", view.tick),
        Readout::Population => view.population.to_string(),
        Readout::Health => mean(view.mean_health),
        Readout::Energy => mean(view.mean_energy),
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
