//! Linked time and regional views on the Observatory landing page.

use bevy::prelude::*;
use scriptbots_runtime::{HostSessionId, observatory as telemetry};

use super::{
    AMBER, AnalysisColumns, BLUE, MINT, MUTED, PanelAction, PanelMode, PanelState, TEXT, TRACK,
    button, card, column, label, row,
};

const BINS: usize = telemetry::CHART_BUCKETS;
const COLUMNS: usize = telemetry::ATLAS_COLUMNS;
const ROWS: usize = telemetry::ATLAS_ROWS;
const SELECTED: Color = Color::srgb(0.76, 0.92, 0.90);
const VIOLET: Color = Color::srgb(0.76, 0.64, 0.95);
const ROSE: Color = Color::srgb(0.99, 0.54, 0.53);
const TRACKS: [(Metric, &str, Color); 6] = [
    (Metric::Population, "Population", BLUE),
    (Metric::Health, "Mean health", MINT),
    (Metric::Energy, "Mean reserve", VIOLET),
    (Metric::Births, "Births", MINT),
    (Metric::Deaths, "Deaths", AMBER),
    (Metric::Hits, "Spike hits", ROSE),
];

#[derive(Clone, Copy)]
enum Metric {
    Population,
    Health,
    Energy,
    Births,
    Deaths,
    Hits,
}

impl Metric {
    fn value(self, bucket: &telemetry::TrendBucket) -> Option<f64> {
        let samples = bucket.samples.max(1) as f64;
        match self {
            Self::Population => Some(bucket.population as f64),
            Self::Health => bucket.mean_health.map(f64::from).filter(|v| v.is_finite()),
            Self::Energy => bucket.mean_energy.map(f64::from).filter(|v| v.is_finite()),
            Self::Births => Some(bucket.births as f64 / samples),
            Self::Deaths => Some(bucket.deaths as f64 / samples),
            Self::Hits => Some(bucket.spike_hits as f64 / samples),
        }
    }

    fn display(self, bucket: &telemetry::TrendBucket) -> String {
        match self {
            Self::Population => bucket.population.to_string(),
            Self::Births => bucket.births.to_string(),
            Self::Deaths => bucket.deaths.to_string(),
            Self::Hits => bucket.spike_hits.to_string(),
            _ => decimal(self.value(bucket)),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layer {
    #[default]
    Crowding,
    Forage,
    Stress,
    Movement,
}

impl Layer {
    fn value(self, cell: &telemetry::AtlasRegion) -> Option<f64> {
        match self {
            Self::Crowding => Some(cell.population as f64),
            Self::Forage => cell.food,
            Self::Stress => ratio(cell.both_low, cell.paired),
            Self::Movement => cell.speed,
        }
    }

    fn tint(self) -> (f32, f32, f32) {
        match self {
            Self::Crowding => (0.21, 0.53, 0.71),
            Self::Forage => (0.24, 0.63, 0.42),
            Self::Stress => (0.74, 0.38, 0.15),
            Self::Movement => (0.53, 0.39, 0.74),
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Self::Crowding => "Creatures per region",
            Self::Forage => "Mean food per sampled cell",
            Self::Stress => "Share low in both health and reserve",
            Self::Movement => "Mean speed in world units / tick",
        }
    }

    fn display(self, value: Option<f64>) -> String {
        match (self, value) {
            (Self::Crowding, Some(v)) => format!("{v:.0}"),
            (Self::Stress, Some(v)) => format!("{:.0}%", v * 100.0),
            (_, v) => decimal(v),
        }
    }
}

#[derive(Default)]
pub(super) struct Dashboard {
    atlas: Option<telemetry::EcosystemAtlas>,
    timeline: Vec<telemetry::TrendBucket>,
    missing: u64,
    window: usize,
    session: Option<HostSessionId>,
    layer: Layer,
    pinned: Option<u64>,
    region: Option<usize>,
    serial: u64,
}

impl Dashboard {
    pub(super) fn publish(&mut self, view: &telemetry::Observatory, window: usize) {
        if self.session != Some(view.source.session_id) || self.window != window {
            self.pinned = None;
        }
        if self.session != Some(view.source.session_id) {
            self.region = None;
        }
        self.session = Some(view.source.session_id);
        self.window = window;
        self.atlas = Some(view.atlas.clone());
        self.timeline.clone_from(&view.trend);
        self.missing = view.missing_ticks;
        if self.pinned_index().is_none() {
            self.pinned = None;
        }
        self.serial = self.serial.wrapping_add(1);
    }

    pub(super) fn layer(&self) -> Layer {
        self.layer
    }

    pub(super) fn select_layer(&mut self, layer: Layer) {
        if self.layer != layer {
            self.layer = layer;
            self.serial = self.serial.wrapping_add(1);
        }
    }

    pub(super) fn step(&mut self, delta: i32) {
        if self.timeline.is_empty() {
            return;
        }
        let first = BINS - self.timeline.len();
        let current = self.pinned_index().unwrap_or(BINS - 1);
        let next = (current as i32 + delta).clamp(first as i32, (BINS - 1) as i32);
        self.pinned = self.bucket(next as usize).map(|bucket| bucket.last_tick);
    }

    pub(super) fn follow_latest(&mut self) {
        self.pinned = None;
    }

    fn bucket(&self, index: usize) -> Option<&telemetry::TrendBucket> {
        let start = BINS - self.timeline.len();
        self.timeline.get(index.checked_sub(start)?)
    }

    fn pinned_index(&self) -> Option<usize> {
        let tick = self.pinned?;
        let index = self
            .timeline
            .iter()
            .position(|bucket| (bucket.first_tick..=bucket.last_tick).contains(&tick))?;
        Some(BINS - self.timeline.len() + index)
    }

    fn region_index(&self) -> Option<usize> {
        self.region.or_else(|| {
            self.atlas
                .as_ref()?
                .regions
                .iter()
                .enumerate()
                .max_by_key(|(index, cell)| (cell.population, std::cmp::Reverse(*index)))
                .map(|(index, _)| index)
        })
    }

    pub(super) fn visit(&self, session: HostSessionId) -> Option<usize> {
        if self.session != Some(session) {
            return None;
        }
        self.region_index()
    }
}

#[derive(Component)]
struct TimeCell(usize);
#[derive(Component)]
struct RegionCell(usize);
#[derive(Component)]
struct GraphBar(usize, Metric);
#[derive(Component, Clone, Copy)]
enum Readout {
    Window,
    Totals,
    Range,
    Value(Metric),
    Events,
    AtlasLegend,
    RegionName,
    RegionVitals,
    RegionResources,
    Tile(usize),
    DietCount(usize),
}
#[derive(Component)]
struct DietLength(usize);

pub(super) fn section(root: &mut ChildSpawnerCommands) {
    root.spawn((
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
        columns.spawn(card()).with_children(timeline);
        columns.spawn(card()).with_children(atlas);
    });
}

fn timeline(parent: &mut ChildSpawnerCommands) {
    parent.spawn(row(8.0)).with_children(|heading| {
        heading.spawn((
            Node {
                flex_grow: 1.0,
                ..default()
            },
            label("Ecosystem timeline", 19.0, TEXT),
        ));
        for (name, action) in [
            ("‹", PanelAction::TimelineStep(-1)),
            ("›", PanelAction::TimelineStep(1)),
            ("Latest", PanelAction::LatestTimeline),
        ] {
            button(heading, name, action);
        }
    });
    parent.spawn((
        label("Waiting for completed ticks", 11.0, MUTED),
        Readout::Window,
    ));
    parent.spawn((label("", 12.0, TEXT), Readout::Totals));
    parent
        .spawn(Node {
            align_items: AlignItems::Stretch,
            min_height: Val::Px(202.0),
            ..row(7.0)
        })
        .with_children(|chart| {
            chart
                .spawn(Node {
                    width: Val::Px(112.0),
                    flex_shrink: 0.0,
                    row_gap: Val::Px(3.0),
                    ..column()
                })
                .with_children(|keys| {
                    for (metric, name, tint) in TRACKS {
                        keys.spawn(Node {
                            flex_grow: 1.0,
                            ..row(5.0)
                        })
                        .with_children(|key| {
                            key.spawn((
                                Node {
                                    flex_grow: 1.0,
                                    ..default()
                                },
                                label(name, 11.0, MUTED),
                            ));
                            key.spawn((label("—", 12.0, tint), Readout::Value(metric)));
                        });
                    }
                });
            chart
                .spawn(Node {
                    flex_grow: 1.0,
                    column_gap: Val::Px(1.0),
                    ..default()
                })
                .with_children(|bars| {
                    for index in 0..BINS {
                        bars.spawn((
                            Button,
                            TimeCell(index),
                            Node {
                                flex_direction: FlexDirection::Column,
                                flex_basis: Val::Px(0.0),
                                flex_grow: 1.0,
                                min_width: Val::Px(0.0),
                                row_gap: Val::Px(3.0),
                                ..default()
                            },
                            BackgroundColor(Color::NONE),
                        ))
                        .with_children(|slice| {
                            for (metric, _, tint) in TRACKS {
                                slice
                                    .spawn((Node {
                                        flex_grow: 1.0,
                                        flex_basis: Val::Px(0.0),
                                        flex_direction: FlexDirection::Column,
                                        justify_content: JustifyContent::End,
                                        ..default()
                                    },))
                                    .with_child((
                                        Node {
                                            width: Val::Percent(100.0),
                                            height: Val::Px(0.0),
                                            ..default()
                                        },
                                        BackgroundColor(tint),
                                        GraphBar(index, metric),
                                    ));
                            }
                        });
                    }
                });
        });
    parent.spawn((
        label("Select a time column to pin the readings", 12.0, TEXT),
        Readout::Range,
    ));
    parent.spawn((label("", 11.0, MUTED), Readout::Events));
}

fn atlas(parent: &mut ChildSpawnerCommands) {
    parent.spawn(label("Habitat atlas", 19.0, TEXT));
    parent
        .spawn(Node {
            flex_wrap: FlexWrap::Wrap,
            row_gap: Val::Px(4.0),
            ..row(5.0)
        })
        .with_children(|filters| {
            for (name, layer) in [
                ("Crowding", Layer::Crowding),
                ("Forage", Layer::Forage),
                ("Stress", Layer::Stress),
                ("Movement", Layer::Movement),
            ] {
                button(filters, name, PanelAction::AtlasLayer(layer));
            }
        });
    parent.spawn((label("", 11.0, MUTED), Readout::AtlasLegend));
    parent
        .spawn(Node {
            row_gap: Val::Px(2.0),
            ..column()
        })
        .with_children(|map| {
            for y in 0..ROWS {
                map.spawn(row(2.0)).with_children(|line| {
                    line.spawn((
                        Node {
                            width: Val::Px(20.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        label(&format!("{}", (b'A' + y as u8) as char), 10.0, MUTED),
                    ));
                    for x in 0..COLUMNS {
                        let index = y * COLUMNS + x;
                        line.spawn((
                            Button,
                            RegionCell(index),
                            Node {
                                height: Val::Px(24.0),
                                min_width: Val::Px(0.0),
                                flex_basis: Val::Px(0.0),
                                flex_grow: 1.0,
                                align_items: AlignItems::Center,
                                justify_content: JustifyContent::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(TRACK),
                            BorderColor::all(Color::NONE),
                            BorderRadius::all(Val::Px(4.0)),
                        ))
                        .with_child((label("", 10.0, TEXT), Readout::Tile(index)));
                    }
                });
            }
        });
    parent
        .spawn(Node {
            padding: UiRect::left(Val::Px(22.0)),
            ..row(2.0)
        })
        .with_children(|axis| {
            for x in 0..COLUMNS {
                axis.spawn((
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                    label(&(x + 1).to_string(), 10.0, MUTED),
                ));
            }
        });
    parent
        .spawn(Node {
            flex_wrap: FlexWrap::Wrap,
            row_gap: Val::Px(4.0),
            ..row(6.0)
        })
        .with_children(|heading| {
            heading.spawn((
                Node {
                    flex_grow: 1.0,
                    ..default()
                },
                label("Select a region", 13.0, TEXT),
                Readout::RegionName,
            ));
            button(heading, "Visit region", PanelAction::VisitAtlas);
        });
    parent.spawn((label("", 11.0, TEXT), Readout::RegionVitals));
    parent.spawn((label("", 11.0, MUTED), Readout::RegionResources));
    parent
        .spawn(Node {
            min_height: Val::Px(5.0),
            column_gap: Val::Px(2.0),
            ..default()
        })
        .with_children(|meter| {
            for (index, tint) in [AMBER, BLUE, MINT].into_iter().enumerate() {
                meter.spawn((
                    Node {
                        width: Val::Percent(0.0),
                        ..default()
                    },
                    BackgroundColor(tint),
                    DietLength(index),
                ));
            }
        });
    parent.spawn(row(9.0)).with_children(|diet| {
        for (index, tint) in [AMBER, BLUE, MINT].into_iter().enumerate() {
            diet.spawn((label("", 10.0, tint), Readout::DietCount(index)));
        }
    });
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct EcologyUi<'w, 's> {
    time: Query<
        'w,
        's,
        (
            &'static TimeCell,
            &'static Interaction,
            &'static mut BackgroundColor,
        ),
        Without<RegionCell>,
    >,
    regions: Query<
        'w,
        's,
        (
            &'static RegionCell,
            &'static Interaction,
            &'static mut BackgroundColor,
            &'static mut BorderColor,
        ),
    >,
    readouts: Query<'w, 's, (&'static Readout, &'static mut Text)>,
    bars: Query<'w, 's, (&'static GraphBar, &'static mut Node), Without<DietLength>>,
    diet: Query<'w, 's, (&'static DietLength, &'static mut Node)>,
}

pub(super) fn update(
    mut state: ResMut<PanelState>,
    mut ui: EcologyUi,
    mut presented: Local<Option<(u64, Option<usize>, Option<usize>, bool, bool)>>,
) {
    if !state.open() || state.mode() != PanelMode::Analysis {
        return;
    }
    let model = &mut state.ecology;
    let pressed_time = ui
        .time
        .iter()
        .find(|(_, interaction, _)| **interaction == Interaction::Pressed)
        .map(|(cell, _, _)| cell.0);
    let pressed_region = ui
        .regions
        .iter()
        .find(|(_, interaction, _, _)| **interaction == Interaction::Pressed)
        .map(|(cell, _, _, _)| cell.0);
    if let Some(tick) = pressed_time
        .and_then(|index| model.bucket(index))
        .map(|bucket| bucket.last_tick)
        && model.pinned != Some(tick)
    {
        model.pinned = Some(tick);
    }
    if let Some(index) = pressed_region
        && model.atlas.is_some()
        && model.region != Some(index)
    {
        model.region = Some(index);
    }
    let hover_time = ui
        .time
        .iter()
        .find(|(_, interaction, _)| **interaction == Interaction::Hovered)
        .map(|(cell, _, _)| cell.0)
        .filter(|&index| model.bucket(index).is_some());
    let index = hover_time
        .or_else(|| model.pinned_index())
        .or_else(|| (!model.timeline.is_empty()).then_some(BINS - 1));
    let region_index = model.region_index();
    let pinned = model.pinned.is_some();
    let display = (
        model.serial,
        index,
        region_index,
        pinned,
        hover_time.is_some(),
    );
    let previous = presented.replace(display);
    if previous == Some(display) {
        return;
    }
    let new_data = previous.is_none_or(|value| value.0 != model.serial);
    let bucket = index.and_then(|i| model.bucket(i));
    let region = region_index.and_then(|i| model.atlas.as_ref()?.regions.get(i));
    let atlas_peak = if model.layer == Layer::Stress {
        1.0
    } else {
        model
            .atlas
            .iter()
            .flat_map(|v| &v.regions)
            .filter_map(|v| model.layer.value(v))
            .fold(0.0_f64, f64::max)
    };
    for (cell, _, mut background) in &mut ui.time {
        let color = if Some(cell.0) == index {
            Color::srgb(0.21, 0.31, 0.33)
        } else if model.bucket(cell.0).is_some() {
            TRACK
        } else {
            Color::NONE
        };
        background.set_if_neq(BackgroundColor(color));
    }
    for (cell, _, mut background, mut border) in &mut ui.regions {
        let value = model
            .atlas
            .as_ref()
            .and_then(|atlas| model.layer.value(&atlas.regions[cell.0]));
        background.set_if_neq(BackgroundColor(heat(model.layer, value, atlas_peak)));
        border.set_if_neq(BorderColor::all(if Some(cell.0) == region_index {
            SELECTED
        } else {
            Color::NONE
        }));
    }
    if new_data {
        let scales = TRACKS.map(|(metric, _, _)| match metric {
            Metric::Health | Metric::Energy => 2.0,
            Metric::Population => model
                .timeline
                .iter()
                .map(|point| point.peak_population as f64)
                .fold(1.0, f64::max),
            _ => model
                .timeline
                .iter()
                .filter_map(|point| metric.value(point))
                .fold(0.0_f64, f64::max)
                .max(f64::EPSILON),
        });
        for (bar, node) in &mut ui.bars {
            let value = model
                .bucket(bar.0)
                .and_then(|sample| bar.1.value(sample))
                .unwrap_or(0.0);
            let height = (100.0 * value / scales[bar.1 as usize]).clamp(0.0, 100.0) as f32;
            node.map_unchanged(|style| &mut style.height)
                .set_if_neq(Val::Percent(height));
        }
    }
    for (diet, node) in &mut ui.diet {
        let share = region
            .and_then(|local| ratio(local.diets[diet.0], local.diets.iter().sum()))
            .unwrap_or(0.0);
        node.map_unchanged(|style| &mut style.width)
            .set_if_neq(Val::Percent((share * 100.0) as f32));
    }
    for (&readout, mut text) in &mut ui.readouts {
        let value = match readout {
            Readout::Totals => {
                let (births, deaths, hits) =
                    model.timeline.iter().fold((0, 0, 0), |(b, d, h), tick| {
                        (b + tick.births, d + tick.deaths, h + tick.spike_hits)
                    });
                format!("Window totals  ·  Births {births}   Deaths {deaths}   Spike hits {hits}")
            }
            Readout::Window => model
                .timeline
                .first()
                .zip(model.timeline.last())
                .map_or_else(
                    || "Waiting for completed ticks".into(),
                    |(a, b)| {
                        format!(
                            "{}–{} · {} missing · Event heights show rates per tick",
                            a.first_tick, b.last_tick, model.missing
                        )
                    },
                ),
            Readout::Range => bucket.map_or_else(
                || "Select a time column to pin the readings".into(),
                |sample| {
                    let label = if hover_time.is_some() {
                        "Preview"
                    } else if pinned {
                        "Pinned"
                    } else {
                        "Latest"
                    };
                    format!(
                        "{label} · ticks {}–{} · {} observed",
                        sample.first_tick, sample.last_tick, sample.samples
                    )
                },
            ),
            Readout::Value(metric) => {
                bucket.map_or_else(|| "—".into(), |sample| metric.display(sample))
            }
            Readout::Events => {
                let balance = bucket
                    .and_then(|sample| sample.other_population_change)
                    .map_or_else(|| "—".into(), |net| format!("{net:+}"));
                format!("Other net population change {balance} · Click a column to pin")
            }
            Readout::AtlasLegend => model.atlas.as_ref().map_or_else(
                || "Waiting for habitat data".into(),
                |atlas| {
                    format!(
                        "{}  ·  {} of {} regions occupied  ·  {} effective",
                        model.layer.unit(),
                        atlas.occupied,
                        ROWS * COLUMNS,
                        decimal(atlas.effective_regions)
                    )
                },
            ),
            Readout::RegionName => region_index.zip(region).map_or_else(
                || "Select a region".into(),
                |(index, sample)| {
                    format!(
                        "{}{}  ·  {} living",
                        (b'A' + (index / COLUMNS) as u8) as char,
                        index % COLUMNS + 1,
                        sample.population
                    )
                },
            ),
            Readout::RegionVitals => region.map_or_else(String::new, |sample| {
                format!(
                    "Health {}  ·  Reserve {}  ·  Both low {}/{}",
                    decimal(sample.health),
                    decimal(sample.energy),
                    sample.both_low,
                    sample.paired
                )
            }),
            Readout::RegionResources => region.map_or_else(String::new, |sample| {
                format!(
                    "Food {} / cell  ·  {} samples  ·  Speed {} / tick",
                    decimal(sample.food),
                    sample.food_samples,
                    decimal(sample.speed)
                )
            }),
            Readout::Tile(index) => model.atlas.as_ref().map_or_else(String::new, |atlas| {
                let value = model.layer.value(&atlas.regions[index]);
                if model.layer == Layer::Crowding && value == Some(0.0) {
                    String::new()
                } else {
                    model.layer.display(value)
                }
            }),
            Readout::DietCount(index) => region.map_or_else(String::new, |sample| {
                format!(
                    "{} {}",
                    ["Meat", "Mixed", "Plant"][index],
                    sample.diets[index]
                )
            }),
        };
        if **text != value {
            **text = value;
        }
    }
}

fn ratio(count: usize, total: usize) -> Option<f64> {
    (total > 0).then(|| count as f64 / total as f64)
}

fn decimal(value: Option<f64>) -> String {
    value.map_or_else(|| "—".into(), |value| format!("{value:.2}"))
}

fn heat(layer: Layer, value: Option<f64>, peak: f64) -> Color {
    let Some(value) = value else {
        return Color::srgb(0.08, 0.11, 0.13);
    };
    let amount = if peak > 0.0 {
        (value / peak).clamp(0.0, 1.0).sqrt() as f32
    } else {
        0.0
    };
    let (r, g, b) = layer.tint();
    Color::srgb(
        0.10 + (r - 0.10) * amount,
        0.16 + (g - 0.16) * amount,
        0.18 + (b - 0.18) * amount,
    )
}
