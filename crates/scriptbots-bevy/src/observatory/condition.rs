//! Interactive condition and turnover views for the Observatory landing page.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use scriptbots_core::AgentUid;
use scriptbots_runtime::{HostSessionId, observatory as telemetry};

use super::{
    AMBER, AnalysisColumns, MINT, MUTED, PanelAction, PanelMode, PanelState, TEXT, TRACK, button,
    card, column, label, row,
};

const BINS: usize = telemetry::CONDITION_BINS;
const COHORTS: [&str; 4] = ["All creatures", "Meat", "Mixed", "Plant"];
const GENERATIONS: [&str; 5] = ["0", "1", "2–3", "4–7", "8+"];
const SELECTED: Color = Color::srgb(0.77, 0.94, 0.92);
const STRESS_CELL: Color = Color::srgb(0.23, 0.17, 0.13);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bin {
    health: usize,
    energy: usize,
}

#[derive(Component)]
pub(crate) struct CellButton(Bin);

#[derive(Default)]
pub(super) struct Dashboard {
    report: Option<telemetry::PopulationCondition>,
    session: Option<HostSessionId>,
    turnover: Vec<telemetry::TrendBucket>,
    missing: u64,
    cohort: usize,
    active_bin: Option<Bin>,
    notice: bool,
    version: u64,
}

impl Dashboard {
    pub(super) fn replace(&mut self, report: telemetry::Observatory) {
        if self.session != Some(report.source.session_id) {
            self.active_bin = None;
            self.notice = false;
        }
        self.session = Some(report.source.session_id);
        self.report = Some(report.analysis.condition);
        self.turnover = report.trend;
        self.missing = report.missing_ticks;
        self.version = self.version.wrapping_add(1);
    }

    fn selected(&self) -> Option<&telemetry::ConditionCohort> {
        let report = self.report.as_ref()?;
        Some(match self.cohort {
            0 => &report.all,
            cohort => &report.by_diet[cohort - 1],
        })
    }

    pub(super) fn cohort(&self) -> usize {
        self.cohort
    }

    pub(super) fn select_cohort(&mut self, cohort: usize) {
        if cohort != self.cohort && cohort < COHORTS.len() {
            self.cohort = cohort;
            self.active_bin = None;
            self.notice = false;
            self.version = self.version.wrapping_add(1);
        }
    }

    pub(super) fn select_bin(&mut self, cell: &CellButton) {
        self.active_bin = Some(cell.0);
        self.notice = false;
        self.version = self.version.wrapping_add(1);
    }

    pub(super) fn target(&self, session: HostSessionId) -> Option<AgentUid> {
        if self.session != Some(session) {
            return None;
        }
        let bin = self.active_bin?;
        Some(self.selected()?.cells[bin.health][bin.energy].example?.uid)
    }

    pub(super) fn unavailable(&mut self) {
        if !self.notice {
            self.notice = true;
            self.version = self.version.wrapping_add(1);
        }
    }
}

#[derive(Component, Clone, Copy)]
enum Readout {
    Census,
    Overlap,
    Bin,
    Turnover,
    TurnoverRange,
    Cohort(usize),
    Generation(usize),
}

#[derive(Component)]
struct GridCount(Bin);

#[derive(Component)]
pub(super) struct FollowButton;

#[derive(Component)]
enum Fill {
    Stress(usize),
    Generation(usize),
    Turnover { index: usize, birth: bool },
}

pub(super) fn section(parent: &mut ChildSpawnerCommands) {
    parent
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
            columns.spawn(card()).with_children(distribution);
            columns.spawn(card()).with_children(population);
        });
}

fn distribution(card: &mut ChildSpawnerCommands) {
    card.spawn(label("Health × energy", 19.0, TEXT));
    card.spawn((Node {
        flex_wrap: FlexWrap::Wrap,
        row_gap: Val::Px(4.0),
        ..row(5.0)
    },))
        .with_children(|filters| {
            for (index, name) in COHORTS.into_iter().enumerate() {
                button(filters, name, PanelAction::ConditionCohort(index));
            }
        });
    card.spawn((label("Waiting for a census", 12.0, MUTED), Readout::Census));
    card.spawn(Node {
        row_gap: Val::Px(2.0),
        ..column()
    })
    .with_children(|grid| {
        for health in (0..BINS).rev() {
            grid.spawn(row(3.0)).with_children(|line| {
                line.spawn((
                    Node {
                        width: Val::Px(36.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    label(&format!("{:.2}", (health + 1) as f32 * 0.25), 11.0, MUTED),
                ));
                for energy in 0..BINS {
                    let bin = Bin { health, energy };
                    line.spawn((
                        Button,
                        CellButton(bin),
                        Node {
                            height: Val::Px(24.0),
                            min_width: Val::Px(0.0),
                            flex_basis: Val::Px(0.0),
                            flex_grow: 1.0,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(cell_base(bin)),
                        BorderColor::all(Color::NONE),
                        BorderRadius::all(Val::Px(4.0)),
                    ))
                    .with_child((label("", 12.0, TEXT), GridCount(bin)));
                }
            });
        }
    });
    card.spawn(Node {
        justify_content: JustifyContent::SpaceBetween,
        padding: UiRect::left(Val::Px(39.0)),
        ..row(5.0)
    })
    .with_children(|axis| {
        axis.spawn(label("0", 11.0, MUTED));
        axis.spawn(label("Energy reserves →", 11.0, MUTED));
        axis.spawn(label("2", 11.0, MUTED));
    });
    card.spawn((label("", 12.0, TEXT), Readout::Overlap));
    card.spawn((
        label("Select a bin to inspect its range and count.", 11.0, MUTED),
        Readout::Bin,
    ));
    card.spawn((
        Button,
        FollowButton,
        PanelAction::FollowCondition,
        Node {
            align_self: AlignSelf::Start,
            min_height: Val::Px(30.0),
            padding: UiRect::horizontal(Val::Px(10.0)),
            align_items: AlignItems::Center,
            ..default()
        },
        Visibility::Hidden,
        BackgroundColor(TRACK),
        BorderRadius::all(Val::Px(6.0)),
    ))
    .with_child(label("Follow lowest-health creature", 12.0, TEXT));
}

fn population(card: &mut ChildSpawnerCommands) {
    card.spawn(label("Population turnover", 19.0, TEXT));
    card.spawn((
        label("Waiting for completed ticks", 13.0, MUTED),
        Readout::Turnover,
    ));
    turnover_plot(card);
    card.spawn((label("", 11.0, MUTED), Readout::TurnoverRange));
    card.spawn(Node {
        min_height: Val::Px(8.0),
        ..default()
    });
    card.spawn(label("Low health and low reserves", 16.0, TEXT));
    card.spawn(label(
        "Health ≤ 0.50 · Energy ≤ 0.25 · Same creatures",
        11.0,
        MUTED,
    ));
    for index in 1..COHORTS.len() {
        card.spawn(row(8.0)).with_children(|lane| {
            lane.spawn((
                Node {
                    width: Val::Px(120.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                label("", 12.0, TEXT),
                Readout::Cohort(index),
            ));
            meter(lane, Fill::Stress(index), AMBER);
        });
    }
    card.spawn(label("By generation · low in both / measured", 12.0, MUTED));
    card.spawn(row(4.0)).with_children(|generations| {
        for (index, generation) in GENERATIONS.into_iter().enumerate() {
            generations
                .spawn((
                    Node {
                        padding: UiRect::all(Val::Px(5.0)),
                        min_width: Val::Px(0.0),
                        flex_basis: Val::Px(0.0),
                        flex_grow: 1.0,
                        ..column()
                    },
                    BackgroundColor(TRACK),
                    BorderRadius::all(Val::Px(4.0)),
                ))
                .with_children(|tile| {
                    tile.spawn(label(generation, 11.0, MUTED));
                    tile.spawn((label("—", 12.0, TEXT), Readout::Generation(index)));
                    meter(tile, Fill::Generation(index), AMBER);
                });
        }
    });
}

fn meter(parent: &mut ChildSpawnerCommands, fill: Fill, tint: Color) {
    parent
        .spawn((
            Node {
                min_height: Val::Px(5.0),
                flex_grow: 1.0,
                ..default()
            },
            BackgroundColor(TRACK),
            BorderRadius::MAX,
        ))
        .with_child((
            Node {
                width: Val::Percent(0.0),
                min_height: Val::Px(5.0),
                ..default()
            },
            BackgroundColor(tint),
            BorderRadius::MAX,
            fill,
        ));
}

fn turnover_plot(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(Node {
            row_gap: Val::Px(1.0),
            ..column()
        })
        .with_children(|graph| {
            for (birth, tint) in [(true, MINT), (false, AMBER)] {
                graph
                    .spawn(Node {
                        height: Val::Px(34.0),
                        column_gap: Val::Px(1.0),
                        ..default()
                    })
                    .with_children(|track| {
                        for index in 0..telemetry::CHART_BUCKETS {
                            track
                                .spawn((
                                    Node {
                                        min_width: Val::Px(0.0),
                                        flex_basis: Val::Px(0.0),
                                        flex_grow: 1.0,
                                        flex_direction: FlexDirection::Column,
                                        justify_content: if birth {
                                            JustifyContent::End
                                        } else {
                                            JustifyContent::Start
                                        },
                                        ..default()
                                    },
                                    BackgroundColor(TRACK),
                                ))
                                .with_child((
                                    Node {
                                        height: Val::Percent(0.0),
                                        ..default()
                                    },
                                    BackgroundColor(tint),
                                    Fill::Turnover { index, birth },
                                ));
                        }
                    });
            }
        });
}

fn cell_base(bin: Bin) -> Color {
    if bin.health < 2 && bin.energy == 0 {
        STRESS_CELL
    } else {
        TRACK
    }
}

fn cell_color(bin: Bin, count: usize, peak: usize) -> Color {
    if count == 0 {
        return cell_base(bin);
    }
    let alpha = (count as f32 / peak.max(1) as f32).sqrt();
    if bin.health < 2 && bin.energy == 0 {
        Color::srgb(
            0.26 + 0.36 * alpha,
            0.17 + 0.18 * alpha,
            0.12 + 0.04 * alpha,
        )
    } else {
        Color::srgb(
            0.11 + 0.13 * alpha,
            0.19 + 0.29 * alpha,
            0.22 + 0.30 * alpha,
        )
    }
}

fn paired_count(totals: &telemetry::ConditionTotals) -> String {
    if totals.measured == 0 {
        "—".into()
    } else {
        format!("{}/{}", totals.both_low, totals.measured)
    }
}

fn axis_range(bin: usize) -> String {
    let lo = bin as f32 * 0.25;
    let hi = lo + 0.25;
    if bin == 0 {
        format!("0–{hi:.2}")
    } else {
        format!(">{lo:.2}–{hi:.2}")
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct DashboardUi<'w, 's> {
    readouts: Query<'w, 's, (&'static Readout, &'static mut Text), Without<GridCount>>,
    counts: Query<'w, 's, (&'static GridCount, &'static mut Text)>,
    fills: Query<'w, 's, (&'static Fill, &'static mut Node)>,
    cells: Query<
        'w,
        's,
        (
            &'static CellButton,
            &'static Interaction,
            &'static mut BackgroundColor,
            &'static mut BorderColor,
        ),
    >,
    follow: Query<'w, 's, &'static mut Visibility, With<FollowButton>>,
}

pub(super) fn update(state: Res<PanelState>, mut ui: DashboardUi, mut shown: Local<Option<u64>>) {
    if !state.open() || state.mode() != PanelMode::Analysis {
        return;
    }
    let dashboard = &state.condition;
    let report = dashboard.report.as_ref();
    let cohort = dashboard.selected();
    // Interaction rims respond at UI rate. Census text and geometry change only
    // when a new report or user choice arrives.
    for (button, interaction, _, mut border) in &mut ui.cells {
        let color = if Some(button.0) == dashboard.active_bin {
            SELECTED
        } else if *interaction != Interaction::None {
            MUTED
        } else {
            Color::NONE
        };
        border.set_if_neq(BorderColor::all(color));
    }
    if *shown == Some(dashboard.version) {
        return;
    }
    *shown = Some(dashboard.version);
    let peak = cohort.map_or(0, |sample| {
        sample
            .cells
            .iter()
            .flatten()
            .map(|cell| cell.count)
            .max()
            .unwrap_or(0)
    });
    let count = |bin: Bin| cohort.map_or(0, |sample| sample.cells[bin.health][bin.energy].count);
    for (button, _, mut background, _) in &mut ui.cells {
        background.set_if_neq(BackgroundColor(cell_color(button.0, count(button.0), peak)));
    }
    for (bin, mut text) in &mut ui.counts {
        let count = count(bin.0);
        let value = if count != 0 {
            count.to_string()
        } else {
            String::new()
        };
        if **text != value {
            **text = value;
        }
    }
    let chosen = dashboard
        .active_bin
        .zip(cohort)
        .map(|(bin, sample)| (bin, &sample.cells[bin.health][bin.energy]));
    for mut visibility in &mut ui.follow {
        let show = chosen.is_some_and(|(_, cell)| cell.example.is_some());
        visibility.set_if_neq(if show {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    let turnover: (usize, usize) = dashboard
        .turnover
        .iter()
        .fold((0, 0), |(births, deaths), entry| {
            (births + entry.births, deaths + entry.deaths)
        });
    let scale = dashboard
        .turnover
        .iter()
        .map(|entry| entry.births.max(entry.deaths) as f64 / entry.samples as f64)
        .fold(0.0_f64, f64::max);
    for (&readout, mut text) in &mut ui.readouts {
        let value = match readout {
            Readout::Census => cohort.map_or_else(
                || "Waiting for a census".into(),
                |sample| {
                    let stats = &sample.totals;
                    let r = sample
                        .correlation
                        .map_or_else(|| "—".into(), |value| format!("{value:+.2}"));
                    format!(
                        "Health ↑   ·   {}/{} paired   ·   Correlation {r}",
                        stats.measured, stats.population
                    )
                },
            ),
            Readout::Overlap => cohort
                .and_then(|sample| {
                    sample.independent_count.map(|expected| {
                        let stats = &sample.totals;
                        let share = 100.0 * stats.both_low as f64 / stats.measured as f64;
                        format!(
                            "{} both low ({share:.0}%) · {expected:.1} expected if independent",
                            stats.both_low
                        )
                    })
                })
                .unwrap_or_else(|| "Overlap unavailable".into()),
            Readout::Bin if dashboard.notice => {
                "That creature is unavailable. Choose another occupied bin.".into()
            }
            Readout::Bin => chosen.map_or_else(
                || "Select a bin to inspect its range and count.".into(),
                |(bin, cell)| {
                    let mut value = format!(
                        "Health {} · energy {} · {} in bin",
                        axis_range(bin.health),
                        axis_range(bin.energy),
                        cell.count
                    );
                    if let Some(example) = cell.example {
                        use std::fmt::Write as _;
                        let _ = write!(
                            value,
                            " · Lowest health {:.2}, energy {:.2}",
                            example.health, example.energy
                        );
                    }
                    value
                },
            ),
            Readout::Turnover if dashboard.turnover.is_empty() => {
                "Waiting for completed ticks".into()
            }
            Readout::Turnover => {
                let (births, deaths) = turnover;
                let net = if births >= deaths {
                    format!("+{}", births - deaths)
                } else {
                    format!("−{}", deaths - births)
                };
                format!("{births} births ↑   {deaths} deaths ↓   {net} birth–death balance")
            }
            Readout::TurnoverRange => match (dashboard.turnover.first(), dashboard.turnover.last())
            {
                (Some(first), Some(last)) => format!(
                    "Ticks {}–{} · {:.2}/tick at chart edge · {} missing",
                    first.first_tick, last.last_tick, scale, dashboard.missing
                ),
                _ => "Shared scale · rates per recorded tick".into(),
            },
            Readout::Cohort(index) => report.map_or_else(
                || format!("{}  —", COHORTS[index]),
                |data| {
                    format!(
                        "{}  {}",
                        COHORTS[index],
                        paired_count(&data.by_diet[index - 1].totals)
                    )
                },
            ),
            Readout::Generation(index) => report.map_or_else(
                || "—".into(),
                |data| paired_count(&data.by_generation[index]),
            ),
        };
        if **text != value {
            **text = value;
        }
    }
    for (fill, mut node) in &mut ui.fills {
        match *fill {
            Fill::Stress(index) => set_share(
                &mut node,
                report.map(|data| &data.by_diet[index - 1].totals),
            ),
            Fill::Generation(index) => {
                set_share(&mut node, report.map(|data| &data.by_generation[index]))
            }
            Fill::Turnover { index, birth } => {
                let bucket = index
                    .checked_sub(telemetry::CHART_BUCKETS - dashboard.turnover.len())
                    .and_then(|index| dashboard.turnover.get(index));
                let rate = bucket.map_or(0.0, |entry| {
                    let count = if birth { entry.births } else { entry.deaths };
                    count as f64 / entry.samples as f64
                });
                let height = Val::Percent((100.0 * rate / scale.max(f64::EPSILON)) as f32);
                node.map_unchanged(|style| &mut style.height)
                    .set_if_neq(height);
            }
        }
    }
}

pub(super) fn layout(
    state: Res<PanelState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    scale: Res<UiScale>,
    mut targets: Query<(&mut Node, Has<FollowButton>), Or<(With<CellButton>, With<FollowButton>)>>,
    mut last_narrow: Local<Option<bool>>,
) {
    if !state.open() || state.mode() != PanelMode::Analysis {
        return;
    }
    let Ok(window) = windows.single() else { return };
    let narrow = window.width() / scale.0.max(0.1) < 720.0;
    if *last_narrow == Some(narrow) {
        return;
    }
    *last_narrow = Some(narrow);
    for (target, is_follow) in &mut targets {
        let minimum = Val::Px(if narrow {
            44.0
        } else if is_follow {
            30.0
        } else {
            24.0
        });
        target
            .map_unchanged(|node| &mut node.min_height)
            .set_if_neq(minimum);
    }
}

fn set_share(node: &mut Mut<Node>, totals: Option<&telemetry::ConditionTotals>) {
    let share = totals.map_or(0.0, |totals| {
        100.0 * totals.both_low as f32 / totals.measured.max(1) as f32
    });
    node.reborrow()
        .map_unchanged(|style| &mut style.width)
        .set_if_neq(Val::Percent(share));
}
