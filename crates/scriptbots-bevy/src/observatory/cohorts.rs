//! Interactive full-census trait comparisons in the native Observatory.

use bevy::prelude::*;
use scriptbots_core::AgentUid;
use scriptbots_runtime::{
    HostSessionId,
    observatory::{
        CohortExplorer, CohortPartition as Partition, CohortTrait as Trait, TraitProfile,
        TraitScale,
    },
};
use serde::{Deserialize, Serialize};

use super::{
    AnalysisColumns, BLUE, MINT, MUTED, Page, PanelAction, PanelMode, PanelState, TEXT, TRACK,
    button, card, column, label, row,
};

const GROUPS: usize = 5;
const MATRIX_LABEL_WIDTH: f32 = 98.0;
const SELECTED: Color = Color::srgb(0.54, 0.86, 0.82);
const LOWER: Color = Color::srgb(0.70, 0.62, 0.91);
const ACTIVE: Color = Color::srgb(0.103, 0.258, 0.262);
const AXIS: Color = Color::srgb(0.29, 0.37, 0.39);

/// Absolute selection within the living cohort explorer.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CohortSelection {
    /// Group creatures by this attribute.
    pub partition: Partition,
    /// Zero-based group index in the partition's documented order.
    pub group: usize,
    /// Trait to compare against the measured creatures outside the group.
    pub trait_key: Trait,
    /// Optional zero-based distribution bin to inspect. Omit to clear it.
    pub bin: Option<usize>,
}

impl CohortSelection {
    pub(crate) const fn is_valid(self) -> bool {
        self.group < self.partition.group_count()
            && match self.bin {
                Some(bin) => bin < self.trait_key.scale().bins(),
                None => true,
            }
    }
}

#[derive(Default)]
pub(super) struct Dashboard {
    report: Option<CohortExplorer>,
    session: Option<HostSessionId>,
    partition: Partition,
    selection: Option<CohortSelection>,
    revision: u64,
    notice: bool,
}

impl Dashboard {
    pub(super) fn publish(&mut self, source: HostSessionId, report: CohortExplorer) {
        if self.session.is_some_and(|session| session != source) {
            self.selection = None;
        }
        self.session = Some(source);
        self.report = Some(report);
        if self.selection.is_none() {
            self.selection = self.initial_selection();
        }
        self.revision = self.revision.wrapping_add(1);
        self.notice = false;
    }

    pub(super) const fn partition(&self) -> Partition {
        self.partition
    }

    pub(super) const fn selection(&self) -> Option<CohortSelection> {
        self.selection
    }

    pub(super) fn select(&mut self, selection: CohortSelection) {
        self.partition = selection.partition;
        self.selection = Some(selection);
        self.notice = false;
    }

    pub(super) fn set_partition(&mut self, partition: Partition) {
        if self.partition != partition {
            self.partition = partition;
            self.selection = self.initial_selection();
            self.notice = false;
        }
    }

    fn initial_selection(&self) -> Option<CohortSelection> {
        let report = self.report.as_ref()?;
        if report.world.population == 0 {
            return None;
        }
        let groups = report.groups(self.partition);
        let make = |group, trait_key| CohortSelection {
            partition: self.partition,
            group,
            trait_key,
            bin: None,
        };
        let mut strongest = None;
        for (group, row) in groups.iter().enumerate() {
            for trait_key in Trait::ALL {
                // A partition mechanically separates its own grouping trait.
                if matches!(
                    (self.partition, trait_key),
                    (Partition::Diet, Trait::PlantBias) | (Partition::Age, Trait::Age)
                ) {
                    continue;
                }
                let profile = &row.profiles[trait_key.index()];
                let Some(comparison) = profile.contrast else {
                    continue;
                };
                if profile.measured < 6 || comparison.outside_measured < 6 {
                    continue;
                }
                if let Some(score) = comparison.binned_superiority.map(|p| (p - 0.5).abs())
                    && strongest.is_none_or(|(best, _)| score > best)
                {
                    strongest = Some((score, make(group, trait_key)));
                }
            }
        }
        strongest.map(|(_, selection)| selection).or_else(|| {
            let group = groups
                .iter()
                .enumerate()
                .max_by_key(|(position, group)| (group.population, std::cmp::Reverse(*position)))?
                .0;
            Some(make(group, Trait::Reserve))
        })
    }

    fn detail(&self) -> Option<Detail<'_>> {
        let selection = self.selection?;
        let report = self.report.as_ref()?;
        let group = report.groups(selection.partition).get(selection.group)?;
        let index = selection.trait_key.index();
        Some(Detail {
            selection,
            group: &group.profiles[index],
            world: &report.world.profiles[index],
        })
    }

    pub(super) fn target(&self, session: HostSessionId) -> Option<AgentUid> {
        if self.session != Some(session) {
            return None;
        }
        let detail = self.detail()?;
        detail.group.bins[detail.selection.bin?].representative_uid
    }

    pub(super) fn unavailable(&mut self) {
        self.notice = true;
    }
}

#[derive(Clone, Copy)]
struct Detail<'a> {
    selection: CohortSelection,
    group: &'a TraitProfile,
    world: &'a TraitProfile,
}

impl Detail<'_> {
    fn count(self, index: usize, outside: bool) -> usize {
        let local = self.group.bins[index].count;
        if outside {
            self.world.bins[index].count - local
        } else {
            local
        }
    }

    fn share(self, index: usize, outside: bool) -> f64 {
        let measured = if outside {
            self.world.measured - self.group.measured
        } else {
            self.group.measured
        };
        self.count(index, outside) as f64 / measured.max(1) as f64
    }
}

#[derive(Clone, Copy, Component, Eq, PartialEq)]
pub(super) enum Slot {
    Group(usize),
    Matrix(Trait, usize),
    Bin(usize),
    Axis { flags: bool },
    Follow,
}

#[derive(Clone, Copy, Component)]
enum Reading {
    Group(usize),
    World(Trait),
    Value(Trait, usize),
    Title,
    Coverage,
    FocusMean,
    RestMean,
    Peak,
    AxisStart,
    AxisEnd,
    Rank,
    Overlap,
    ComparisonNote,
    BinDetail,
    Follow,
}

#[derive(Clone, Copy, Component)]
enum Graphic {
    MatrixRank(Trait, usize),
    Histogram(usize, bool),
    Rank,
    Overlap,
}

pub(super) fn page(panel: &mut ChildSpawnerCommands) {
    panel
        .spawn((
            Page(PanelMode::Cohorts),
            ScrollPosition::default(),
            Node {
                flex_direction: FlexDirection::Column,
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                display: Display::None,
                overflow: Overflow::scroll_y(),
                ..default()
            },
        ))
        .with_children(|page| {
            page.spawn((
                AnalysisColumns,
                Node {
                    width: Val::Percent(100.0),
                    flex_shrink: 0.0,
                    column_gap: Val::Px(10.0),
                    row_gap: Val::Px(10.0),
                    ..default()
                },
            ))
            .with_children(|pair| {
                pair.spawn(card()).with_children(matrix);
                pair.spawn(card()).with_children(distribution);
            });
        });
}

fn matrix(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(Node {
            flex_wrap: FlexWrap::Wrap,
            row_gap: Val::Px(4.0),
            ..row(6.0)
        })
        .with_children(|header| {
            header.spawn((
                Node {
                    flex_grow: 1.0,
                    ..default()
                },
                label("Living cohorts", 19.0, TEXT),
            ));
            for partition in [Partition::Diet, Partition::Generation, Partition::Age] {
                let name = match partition {
                    Partition::Diet => "Diet",
                    Partition::Generation => "Generation",
                    Partition::Age => "Age",
                };
                button(header, name, PanelAction::CohortPartition(partition));
            }
        });
    parent.spawn(row(4.0)).with_children(|header| {
        header.spawn((matrix_label(), label("Trait means", 11.0, MUTED)));
        header
            .spawn(matrix_cell())
            .with_child(label("World", 11.0, MUTED));
        for index in 0..GROUPS {
            header
                .spawn((
                    matrix_cell(),
                    Slot::Group(index),
                    BorderRadius::all(Val::Px(4.0)),
                ))
                .with_child((
                    label("", 11.0, TEXT),
                    TextLayout::new_with_justify(Justify::Center),
                    Reading::Group(index),
                ));
        }
    });
    for trait_key in Trait::ALL {
        parent.spawn(row(4.0)).with_children(|lane| {
            lane.spawn((matrix_label(), label(trait_name(trait_key), 12.0, TEXT)));
            lane.spawn(matrix_cell())
                .with_child((label("—", 12.0, MUTED), Reading::World(trait_key)));
            for index in 0..GROUPS {
                lane.spawn((
                    Button,
                    Slot::Matrix(trait_key, index),
                    Node {
                        min_height: Val::Px(32.0),
                        justify_content: JustifyContent::SpaceBetween,
                        ..matrix_cell()
                    },
                    BackgroundColor(TRACK),
                    BorderColor::all(Color::NONE),
                    BorderRadius::all(Val::Px(4.0)),
                ))
                .with_children(|cell| {
                    cell.spawn((label("—", 12.0, TEXT), Reading::Value(trait_key, index)));
                    cell.spawn(Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(3.0),
                        ..default()
                    })
                    .with_children(|marker| {
                        marker.spawn((
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Percent(50.0),
                                width: Val::Px(1.0),
                                height: Val::Px(3.0),
                                ..default()
                            },
                            BackgroundColor(AXIS),
                        ));
                        marker.spawn((
                            Node {
                                position_type: PositionType::Absolute,
                                height: Val::Px(3.0),
                                ..default()
                            },
                            BackgroundColor(MINT),
                            Graphic::MatrixRank(trait_key, index),
                        ));
                    });
                });
            }
        });
    }
    parent.spawn(label(
        "Choose a cell · Violet ranks lower, mint ranks higher",
        11.0,
        MUTED,
    ));
}

fn matrix_label() -> Node {
    Node {
        width: Val::Px(MATRIX_LABEL_WIDTH),
        flex_shrink: 0.0,
        ..default()
    }
}

fn matrix_cell() -> Node {
    Node {
        min_width: Val::Px(0.0),
        flex_basis: Val::Px(0.0),
        flex_grow: 1.0,
        align_items: AlignItems::Center,
        padding: UiRect::all(Val::Px(4.0)),
        border: UiRect::all(Val::Px(1.0)),
        ..column()
    }
}

fn distribution(parent: &mut ChildSpawnerCommands) {
    parent.spawn((label("Distribution", 19.0, TEXT), Reading::Title));
    parent.spawn((
        label("Waiting for the published roster", 11.0, MUTED),
        Reading::Coverage,
    ));
    parent.spawn(row(15.0)).with_children(|legend| {
        legend.spawn((label("—", 14.0, MINT), Reading::FocusMean));
        legend.spawn((label("—", 14.0, BLUE), Reading::RestMean));
    });
    parent.spawn((label("", 10.0, MUTED), Reading::Peak));
    parent
        .spawn(Node {
            height: Val::Px(128.0),
            flex_shrink: 0.0,
            align_items: AlignItems::Stretch,
            column_gap: Val::Px(3.0),
            ..default()
        })
        .with_children(|chart| {
            for index in 0..scriptbots_runtime::observatory::TRAIT_BINS {
                chart
                    .spawn((
                        Button,
                        Slot::Bin(index),
                        Node {
                            flex_basis: Val::Px(0.0),
                            flex_grow: 1.0,
                            min_width: Val::Px(0.0),
                            align_items: AlignItems::End,
                            column_gap: Val::Px(1.0),
                            padding: UiRect::horizontal(Val::Px(1.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(TRACK),
                        BorderColor::all(Color::NONE),
                        BorderRadius::all(Val::Px(3.0)),
                    ))
                    .with_children(|bin| {
                        for (outside, tint) in [(false, MINT), (true, BLUE)] {
                            bin.spawn((
                                Node {
                                    flex_basis: Val::Px(0.0),
                                    flex_grow: 1.0,
                                    ..default()
                                },
                                BackgroundColor(tint),
                                Graphic::Histogram(index, outside),
                            ));
                        }
                    });
            }
        });
    parent
        .spawn((
            Slot::Axis { flags: false },
            Node {
                justify_content: JustifyContent::SpaceBetween,
                ..row(8.0)
            },
        ))
        .with_children(|axis| {
            axis.spawn((label("", 11.0, MUTED), Reading::AxisStart));
            axis.spawn((label("", 11.0, MUTED), Reading::AxisEnd));
        });
    parent
        .spawn((
            Slot::Axis { flags: true },
            Node {
                display: Display::None,
                ..row(3.0)
            },
        ))
        .with_children(|axis| {
            for name in ["No", "Yes"] {
                axis.spawn(Node {
                    flex_basis: Val::Px(0.0),
                    flex_grow: 1.0,
                    justify_content: JustifyContent::Center,
                    ..row(0.0)
                })
                .with_child(label(name, 11.0, MUTED));
            }
        });
    parent.spawn((label("", 12.0, TEXT), Reading::BinDetail));
    parent
        .spawn((
            Button,
            PanelAction::FollowCohort,
            Slot::Follow,
            Node {
                display: Display::None,
                min_height: Val::Px(36.0),
                flex_shrink: 0.0,
                align_self: AlignSelf::Start,
                align_items: AlignItems::Center,
                padding: UiRect::horizontal(Val::Px(12.0)),
                ..default()
            },
            BackgroundColor(TRACK),
            BorderRadius::all(Val::Px(5.0)),
        ))
        .with_child((label("", 12.0, TEXT), Reading::Follow));
    for (reading, graphic) in [
        (Reading::Rank, Graphic::Rank),
        (Reading::Overlap, Graphic::Overlap),
    ] {
        parent.spawn((label("—", 12.0, TEXT), reading));
        parent
            .spawn((
                Node {
                    height: Val::Px(6.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                BackgroundColor(TRACK),
                BorderRadius::MAX,
            ))
            .with_children(|meter| {
                if matches!(graphic, Graphic::Rank) {
                    meter.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Percent(50.0),
                            width: Val::Px(1.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(AXIS),
                    ));
                }
                meter.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(MINT),
                    BorderRadius::MAX,
                    graphic,
                ));
            });
    }
    parent.spawn((label("", 10.5, MUTED), Reading::ComparisonNote));
}

type CohortSlots<'w, 's> = Query<
    'w,
    's,
    (
        &'static Slot,
        Option<Ref<'static, Interaction>>,
        &'static mut Node,
        Option<&'static mut BackgroundColor>,
        Option<&'static mut BorderColor>,
    ),
>;
type CohortUiStamp = (u64, Partition, Option<CohortSelection>, Option<Slot>, bool);

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct ExplorerUi<'w, 's> {
    slots: CohortSlots<'w, 's>,
    readings: Query<'w, 's, (&'static Reading, &'static mut Text)>,
    graphics: Query<
        'w,
        's,
        (
            &'static Graphic,
            &'static mut Node,
            &'static mut BackgroundColor,
        ),
        Without<Slot>,
    >,
}

pub(super) fn update(
    mut state: ResMut<PanelState>,
    mut ui: ExplorerUi,
    mut previous: Local<Option<CohortUiStamp>>,
) {
    if !state.open() || state.mode() != PanelMode::Cohorts {
        return;
    }
    let model = &mut state.cohorts;
    let pressed = ui.slots.iter().find_map(|(&slot, interaction, ..)| {
        interaction
            .filter(|value| **value == Interaction::Pressed && value.is_changed())
            .map(|_| slot)
    });
    match pressed {
        Some(Slot::Matrix(trait_key, group)) if group < model.partition.group_count() => {
            model.select(CohortSelection {
                partition: model.partition,
                group,
                trait_key,
                bin: None,
            });
        }
        Some(Slot::Bin(bin)) => {
            if let Some(mut selection) = model.selection
                && bin < selection.trait_key.scale().bins()
            {
                selection.bin = (selection.bin != Some(bin)).then_some(bin);
                model.select(selection);
            }
        }
        _ => {}
    }
    let hovered = ui.slots.iter().find_map(|(&slot, interaction, ..)| {
        interaction
            .filter(|value| **value == Interaction::Hovered)
            .map(|_| slot)
    });
    let stamp = (
        model.revision,
        model.partition,
        model.selection,
        hovered,
        model.notice,
    );
    if *previous == Some(stamp) {
        return;
    }
    *previous = Some(stamp);
    let view = model.detail();
    let group_count = model.partition.group_count();
    let bin_count = view.map_or(scriptbots_runtime::observatory::TRAIT_BINS, |view| {
        view.selection.trait_key.scale().bins()
    });
    let pinned = view.and_then(|view| view.selection.bin);
    let shown_bin = pinned.or(match hovered {
        Some(Slot::Bin(bin)) if bin < bin_count => Some(bin),
        _ => None,
    });
    let target = view.and_then(|view| view.group.bins[view.selection.bin?].representative_uid);
    let peak = view.map_or(0.0, |view| {
        (0..bin_count)
            .map(|index| view.share(index, false).max(view.share(index, true)))
            .fold(0.0, f64::max)
    });

    for (&slot, _, node, tint, border) in &mut ui.slots {
        let (visible, active) = match slot {
            Slot::Group(group) => (group < group_count, false),
            Slot::Matrix(trait_key, group) => (
                group < group_count,
                model
                    .selection
                    .is_some_and(|value| (value.group, value.trait_key) == (group, trait_key)),
            ),
            Slot::Bin(bin) => (bin < bin_count, pinned == Some(bin)),
            Slot::Axis { flags } => (
                flags
                    == view.is_some_and(|view| {
                        matches!(view.selection.trait_key.scale(), TraitScale::Flag)
                    }),
                false,
            ),
            Slot::Follow => (target.is_some(), false),
        };
        node.map_unchanged(|style| &mut style.display)
            .set_if_neq(if visible {
                Display::Flex
            } else {
                Display::None
            });
        if let Some(mut border) = border {
            border.set_if_neq(BorderColor::all(if active {
                SELECTED
            } else if hovered == Some(slot) {
                AXIS
            } else {
                Color::NONE
            }));
        }
        if let Some(mut tint) = tint
            && matches!(slot, Slot::Group(_) | Slot::Matrix(..) | Slot::Bin(_))
        {
            tint.set_if_neq(BackgroundColor(if active { ACTIVE } else { TRACK }));
        }
    }
    let groups = model
        .report
        .as_ref()
        .map(|report| report.groups(model.partition));
    let profile =
        |trait_key: Trait, group: usize| Some(&groups?.get(group)?.profiles[trait_key.index()]);
    for (&mark, mut node, mut tint) in &mut ui.graphics {
        let compare = view.and_then(|view| view.group.contrast);
        let rank = match mark {
            Graphic::MatrixRank(trait_key, group) => profile(trait_key, group)
                .and_then(|profile| profile.contrast)
                .and_then(|c| c.binned_superiority),
            Graphic::Rank => compare.and_then(|c| c.binned_superiority),
            Graphic::Overlap => {
                node.map_unchanged(|style| &mut style.width)
                    .set_if_neq(Val::Percent(percent(
                        compare.and_then(|c| c.overlap).unwrap_or(0.0),
                    )));
                tint.set_if_neq(BackgroundColor(BLUE));
                continue;
            }
            Graphic::Histogram(index, outside) => {
                node.map_unchanged(|style| &mut style.height)
                    .set_if_neq(Val::Percent(percent(view.map_or(0.0, |view| {
                        view.share(index, outside) / peak.max(f64::EPSILON)
                    }))));
                continue;
            }
        };
        let rank = rank.unwrap_or(0.5);
        node.reborrow()
            .map_unchanged(|style| &mut style.left)
            .set_if_neq(Val::Percent(percent(rank.min(0.5))));
        node.map_unchanged(|style| &mut style.width)
            .set_if_neq(Val::Percent(percent((rank - 0.5).abs())));
        tint.set_if_neq(BackgroundColor(if rank < 0.5 { LOWER } else { MINT }));
    }
    for (&reading, mut text) in &mut ui.readings {
        let value = match reading {
            Reading::Group(group) => groups
                .and_then(|rows| rows.get(group))
                .map_or_else(String::new, |row| {
                    format!("{}\n{}", group_name(model.partition, group), row.population)
                }),
            Reading::World(trait_key) => value_text(
                trait_key,
                model
                    .report
                    .as_ref()
                    .and_then(|report| report.world.profiles[trait_key.index()].mean),
            ),
            Reading::Value(trait_key, group) => value_text(
                trait_key,
                profile(trait_key, group).and_then(|profile| profile.mean),
            ),
            Reading::Coverage if view.is_none() && model.report.is_some() => {
                "No living creatures at this boundary".into()
            }
            _ => detail_text(reading, view, shown_bin, target, peak, model.notice),
        };
        if **text != value {
            **text = value;
        }
    }
}

fn detail_text(
    reading: Reading,
    view: Option<Detail<'_>>,
    shown_bin: Option<usize>,
    target: Option<AgentUid>,
    peak: f64,
    notice: bool,
) -> String {
    let Some(view) = view else {
        return match reading {
            Reading::Title => "Distribution".into(),
            Reading::Coverage => "Waiting for the published roster".into(),
            _ => String::new(),
        };
    };
    let selection = view.selection;
    let key = selection.trait_key;
    let group = group_name(selection.partition, selection.group);
    let flags = matches!(key.scale(), TraitScale::Flag);
    let name = match selection.partition {
        Partition::Diet => group.to_owned(),
        Partition::Generation => format!("Generation {group}"),
        Partition::Age => format!("Age {group}"),
    };
    let Some(compare) = view.group.contrast else {
        return String::new();
    };
    match reading {
        Reading::Title => format!("{name} · {}", trait_name(key)),
        Reading::Coverage => format!(
            "{} measured in group · {} in rest · {}",
            view.group.measured,
            compare.outside_measured,
            units(key)
        ),
        Reading::FocusMean => format!("{name} {}", value_text(key, view.group.mean)),
        Reading::RestMean => format!("Rest {}", value_text(key, compare.outside_mean)),
        Reading::Peak => format!("Bin share (0–{:.0}%)", percent(peak)),
        Reading::AxisStart => "0".into(),
        Reading::AxisEnd => match key.scale() {
            TraitScale::Bounded { max } => max.to_string(),
            TraitScale::OpenTail { .. } | TraitScale::AgeCycles => "11+".into(),
            TraitScale::Flag => String::new(),
        },
        Reading::Rank if flags => view.group.mean.zip(compare.outside_mean).map_or_else(
            || "Yes share difference —".into(),
            |(group, rest)| {
                let difference = (group - rest) * 100.0;
                format!("Yes share {difference:+.1} percentage points vs. rest")
            },
        ),
        Reading::Rank => format!(
            "Higher-bin score {} · 50% is neutral",
            share_text(compare.binned_superiority)
        ),
        Reading::Overlap => format!("Distribution overlap {}", share_text(compare.overlap)),
        Reading::ComparisonNote if flags => {
            "Overlap is the share of both distributions in common.".into()
        }
        Reading::ComparisonNote => {
            "Rank counts same-bin pairs as half. Overlap is the share of both distributions in common.".into()
        }
        Reading::BinDetail if notice => {
            "Creature is no longer available. Pick a current bin.".into()
        }
        Reading::BinDetail => shown_bin.map_or_else(
            || "Select a bin to inspect its counts and a living creature".into(),
            |bin| {
                format!(
                    "{} · {} in group · {} in rest",
                    interval_text(key.scale(), bin),
                    view.count(bin, false),
                    view.count(bin, true)
                )
            },
        ),
        Reading::Follow => target.map_or_else(String::new, |uid| format!("Follow creature #{uid}")),
        Reading::Group(_) | Reading::World(_) | Reading::Value(..) => String::new(),
    }
}

fn group_name(partition: Partition, group: usize) -> &'static str {
    match partition {
        Partition::Diet => ["Meat", "Mixed", "Plant"][group],
        Partition::Generation | Partition::Age => ["0", "1", "2–3", "4–7", "8+"][group],
    }
}

fn trait_name(key: Trait) -> &'static str {
    match key {
        Trait::Health => "Health",
        Trait::Reserve => "Reserve",
        Trait::Speed => "Speed",
        Trait::Spike => "Spike reach",
        Trait::PlantBias => "Plant bias",
        Trait::Age => "Age",
        Trait::JointStress => "Both low",
        Trait::Boost => "Boosting",
    }
}

fn units(key: Trait) -> &'static str {
    match key {
        Trait::Health | Trait::Reserve => "0–2 units",
        Trait::Speed => "world units / tick",
        Trait::Spike => "spike length",
        Trait::PlantBias => "0–1 diet tendency",
        Trait::Age => "age cycles",
        Trait::JointStress => "health ≤ 0.50 and reserve ≤ 0.25",
        Trait::Boost => "boost active at this tick",
    }
}

fn value_text(key: Trait, value: Option<f64>) -> String {
    if matches!(key.scale(), TraitScale::Flag) {
        share_text(value)
    } else {
        value.map_or_else(|| "—".into(), |value| format!("{value:.2}"))
    }
}

fn share_text(value: Option<f64>) -> String {
    value.map_or_else(|| "—".into(), |value| format!("{:.0}%", percent(value)))
}

fn percent(value: f64) -> f32 {
    (100.0 * value) as f32
}

fn interval_text(scale: TraitScale, index: usize) -> String {
    match scale {
        TraitScale::Bounded { max } => {
            let step = max / scriptbots_runtime::observatory::TRAIT_BINS as f64;
            let bracket = if index + 1 == scale.bins() { ']' } else { ')' };
            format!(
                "[{:.3}, {:.3}{bracket}",
                index as f64 * step,
                (index + 1) as f64 * step
            )
        }
        TraitScale::OpenTail { width } if index + 1 < scale.bins() => {
            format!("[{}, {})", index as f64 * width, (index + 1) as f64 * width)
        }
        TraitScale::OpenTail { width } => format!("{} and above", index as f64 * width),
        TraitScale::AgeCycles if index + 1 < scale.bins() => format!("Age {index}"),
        TraitScale::AgeCycles => format!("Age {index}+"),
        TraitScale::Flag => {
            if index == 0 {
                "No".into()
            } else {
                "Yes".into()
            }
        }
    }
}
