//! Native charts and creature targets for the lineage and anomaly view.

use super::*;

const GENERATIONS: [Color; 5] = [
    Color::srgb(0.32, 0.49, 0.68),
    BLUE,
    MINT,
    Color::srgb(0.76, 0.83, 0.51),
    AMBER,
];
const POINTS: usize = 24;
const REFERENCE_BARS: usize = 25;
const ROWS: usize = 4;

/// Population signal shown beside the lineage trends.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchSignal {
    /// Mean health and the current contributors to its gap from reference.
    #[default]
    Health,
    /// Mean energy and the current contributors to its gap from reference.
    Energy,
}

impl WatchSignal {
    fn key(self) -> &'static str {
        match self {
            Self::Health => "health",
            Self::Energy => "energy",
        }
    }
}

#[derive(Component)]
enum WatchText {
    Coverage,
    Founders,
    Parents,
    Signal,
    Blocks,
    Contributors,
    Notice,
    Creature(Group, usize),
}

#[derive(Component)]
enum WatchBar {
    Generation(usize, usize),
    Reference(usize),
    Vital(Group, usize, bool),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Founder,
    Parent,
    Contributor,
}

#[derive(Component)]
pub(crate) struct CreatureButton {
    group: Group,
    index: usize,
    pub(super) target: Option<super::super::AgentUid>,
}

#[derive(Component)]
struct Swatch(Group, usize);

pub(super) fn page(panel: &mut ChildSpawnerCommands) {
    panel
        .spawn((
            Page(PanelMode::Lineages),
            ScrollPosition::default(),
            Node {
                display: Display::None,
                flex_direction: FlexDirection::Column,
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                overflow: Overflow::scroll_y(),
                ..default()
            },
        ))
        .with_children(|page| {
            page.spawn((
                AnalysisColumns,
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Percent(100.0),
                    flex_shrink: 0.0,
                    column_gap: Val::Px(10.0),
                    row_gap: Val::Px(10.0),
                    ..default()
                },
            ))
            .with_children(|columns| {
                columns.spawn(card()).with_children(|left| {
                    left.spawn(label("Generations through time", 17.0, TEXT));
                    left.spawn((label("", 11.5, MUTED), WatchText::Coverage));
                    left.spawn(Node {
                        min_height: Val::Px(88.0),
                        height: Val::Px(88.0),
                        flex_shrink: 0.0,
                        align_items: AlignItems::Stretch,
                        column_gap: Val::Px(2.0),
                        ..default()
                    })
                    .with_children(|chart| {
                        for point in 0..POINTS {
                            chart
                                .spawn(Node {
                                    flex_grow: 1.0,
                                    flex_basis: Val::Px(0.0),
                                    flex_direction: FlexDirection::ColumnReverse,
                                    ..default()
                                })
                                .with_children(|stack| {
                                    for (band, tint) in GENERATIONS.into_iter().enumerate() {
                                        stack.spawn((
                                            Node {
                                                width: Val::Percent(100.0),
                                                flex_shrink: 0.0,
                                                ..default()
                                            },
                                            BackgroundColor(tint),
                                            WatchBar::Generation(point, band),
                                        ));
                                    }
                                });
                        }
                    });
                    left.spawn(row(10.0)).with_children(|legend| {
                        for (text, tint) in ["Gen 0", "Gen 1", "Gen 2–3", "Gen 4–7", "Gen 8+"]
                            .into_iter()
                            .zip(GENERATIONS)
                        {
                            legend.spawn(label(text, 10.5, tint));
                        }
                    });
                    left.spawn(label("Founder lines", 16.0, TEXT));
                    left.spawn((label("", 11.5, MUTED), WatchText::Founders));
                    creature_rows(left, Group::Founder);
                    left.spawn(label("Recent reproduction", 16.0, TEXT));
                    left.spawn((label("", 11.5, MUTED), WatchText::Parents));
                    creature_rows(left, Group::Parent);
                });
                columns.spawn(card()).with_children(|right| {
                    right.spawn(row(7.0)).with_children(|heading| {
                        heading.spawn((
                            Node {
                                flex_grow: 1.0,
                                ..default()
                            },
                            label("Anomaly watch", 17.0, TEXT),
                        ));
                        button(heading, "Health", PanelAction::Signal(WatchSignal::Health));
                        button(heading, "Energy", PanelAction::Signal(WatchSignal::Energy));
                    });
                    right.spawn((label("", 15.0, TEXT), WatchText::Signal));
                    right.spawn((label("", 11.5, MUTED), WatchText::Blocks));
                    right
                        .spawn(Node {
                            height: Val::Px(78.0),
                            flex_shrink: 0.0,
                            align_items: AlignItems::End,
                            ..row(3.0)
                        })
                        .with_children(|chart| {
                            for index in 0..REFERENCE_BARS {
                                chart.spawn((
                                    Node {
                                        flex_grow: 1.0,
                                        flex_basis: Val::Px(0.0),
                                        ..default()
                                    },
                                    BackgroundColor(if index + 1 == REFERENCE_BARS {
                                        AMBER
                                    } else {
                                        BLUE
                                    }),
                                    WatchBar::Reference(index),
                                ));
                            }
                        });
                    right.spawn(label("Creatures shaping the current gap", 16.0, TEXT));
                    right.spawn((label("", 11.5, MUTED), WatchText::Contributors));
                    right.spawn((label("", 11.5, AMBER), WatchText::Notice));
                    creature_rows(right, Group::Contributor);
                });
            });
        });
}

fn creature_rows(parent: &mut ChildSpawnerCommands, group: Group) {
    for index in 0..ROWS {
        parent
            .spawn((
                Button,
                Node {
                    display: Display::None,
                    min_height: Val::Px(29.0),
                    flex_shrink: 0.0,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
                    ..row(7.0)
                },
                BackgroundColor(TRACK),
                BorderRadius::all(Val::Px(6.0)),
                CreatureButton {
                    group,
                    index,
                    target: None,
                },
            ))
            .with_children(|entry| {
                entry.spawn((
                    Node {
                        width: Val::Px(12.0),
                        height: Val::Px(12.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    BorderRadius::MAX,
                    BackgroundColor(MUTED),
                    Swatch(group, index),
                ));
                entry.spawn((
                    Node {
                        flex_grow: 1.0,
                        ..default()
                    },
                    label("", 11.5, TEXT),
                    WatchText::Creature(group, index),
                ));
                for (health, tint) in [(true, MINT), (false, BLUE)] {
                    entry
                        .spawn((
                            Node {
                                width: Val::Percent(12.0),
                                height: Val::Px(6.0),
                                flex_shrink: 0.0,
                                ..default()
                            },
                            BackgroundColor(SURFACE),
                            BorderRadius::MAX,
                        ))
                        .with_child((
                            Node {
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(tint),
                            BorderRadius::MAX,
                            WatchBar::Vital(group, index, health),
                        ));
                }
            });
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct WatchUi<'w, 's> {
    text: Query<'w, 's, (&'static WatchText, &'static mut Text)>,
    bars: Query<'w, 's, (&'static WatchBar, &'static mut Node), Without<CreatureButton>>,
    buttons: Query<
        'w,
        's,
        (
            &'static Interaction,
            &'static mut CreatureButton,
            &'static mut Node,
            &'static mut BackgroundColor,
        ),
    >,
    swatches:
        Query<'w, 's, (&'static Swatch, &'static mut BackgroundColor), Without<CreatureButton>>,
}

pub(super) fn refresh(
    state: Res<PanelState>,
    mut sampled: Local<Option<(Option<SnapshotRevision>, usize, WatchSignal)>>,
    mut ui: WatchUi,
) {
    if !state.open || state.mode != PanelMode::Lineages {
        return;
    }
    let empty = telemetry::PopulationWatch::default();
    let watch = state.sampled.and(state.watch.as_ref()).unwrap_or(&empty);
    let signal = watch
        .signals
        .iter()
        .find(|signal| signal.metric == state.signal.key());
    let creature = |group: Group, index: usize| match group {
        Group::Founder => watch.founders.get(index).map(|row| &row.example),
        Group::Parent => watch
            .parents
            .get(index)
            .and_then(|row| row.example.as_ref()),
        Group::Contributor => signal
            .and_then(|row| row.drivers.get(index))
            .map(|row| &row.creature),
    };
    let stamp = Some((state.sampled, state.window, state.signal));
    if *sampled != stamp {
        *sampled = stamp;
        for (id, mut readout) in &mut ui.text {
            let value = match *id {
                WatchText::Coverage => {
                    if state.sampled.is_none() {
                        **readout = if state.watch_notice.is_empty() {
                            "Loading the selected history range".into()
                        } else {
                            String::new()
                        };
                        continue;
                    }
                    let latest = watch.generation_history.last().map_or(0, |cut| cut.tick);
                    let first = watch
                        .generation_history
                        .first()
                        .map_or(latest, |cut| cut.tick);
                    if first == latest {
                        format!("Tick {latest} · live census · no earlier verified mix")
                    } else {
                        format!(
                            "Ticks {first}–{latest} · stacked living counts · {} verified intervals",
                            watch.lifecycle_ticks
                        )
                    }
                }
                WatchText::Founders => {
                    let census = watch
                        .generation_history
                        .last()
                        .map_or(0, |cut| cut.living.iter().sum());
                    if state.sampled.is_none() {
                        String::new()
                    } else if census == 0 {
                        "No living creatures".into()
                    } else if watch.traced == 0 {
                        format!("No verified first-parent paths · {census} living creatures")
                    } else {
                        format!(
                            "First-parent ancestry traced for {} of {census} · click a family member",
                            watch.traced
                        )
                    }
                }
                WatchText::Parents => match watch.first_lifecycle_tick {
                    Some(first) if !watch.parents.is_empty() => {
                        let last = watch
                            .generation_history
                            .last()
                            .map_or(first, |cut| cut.tick);
                        format!("Offspring edges · ticks {first}–{last} · click to follow")
                    }
                    Some(_) => "No reproductive births in the verified interval.".into(),
                    None if state.sampled.is_some() => "No verified lifecycle intervals.".into(),
                    None => String::new(),
                },
                WatchText::Signal => signal.map_or_else(
                    || "Collecting consecutive samples".into(),
                    |signal| match signal.status {
                        "below" => "Below the historical range".into(),
                        "above" => "Above the historical range".into(),
                        _ => "No anomaly flagged".into(),
                    },
                ),
                WatchText::Blocks => signal.map_or_else(
                    || "Needs 72 consecutive ticks with usable population means.".into(),
                    |signal| {
                        format!(
                            "Newest {:.3} · reference median {:.3} · {} earlier 8-tick means",
                            signal.recent,
                            signal.reference_median,
                            signal.reference.len()
                        )
                    },
                ),
                WatchText::Contributors => match signal {
                    Some(signal) => match signal.current_mean {
                        Some(mean) => format!(
                            "Current mean {mean:.3} · {:+.3} vs. reference · {} measured",
                            mean - signal.reference_median,
                            signal.measured
                        ),
                        None => "No usable current census values".into(),
                    },
                    None => String::new(),
                },
                WatchText::Notice => continue,
                WatchText::Creature(Group::Founder, index) => {
                    watch.founders.get(index).map_or_else(String::new, |row| {
                        format!(
                            "#{} · {} descendants · #{} ↗",
                            row.uid, row.descendants, row.example.uid
                        )
                    })
                }
                WatchText::Creature(Group::Parent, index) => {
                    watch.parents.get(index).map_or_else(String::new, |row| {
                        format!(
                            "#{} · {} offspring{}",
                            row.uid,
                            row.births,
                            row.example
                                .as_ref()
                                .map_or_else(String::new, |example| format!(
                                    " · #{} ↗",
                                    example.uid
                                ))
                        )
                    })
                }
                WatchText::Creature(Group::Contributor, index) => signal
                    .and_then(|signal| signal.drivers.get(index))
                    .map_or_else(String::new, |row| {
                        format!(
                            "#{} · gen {} · {:+.3} mean gap ↗",
                            row.creature.uid, row.creature.generation, row.mean_contribution
                        )
                    }),
            };
            if **readout != value {
                **readout = value;
            }
        }
        let peak = watch
            .generation_history
            .iter()
            .map(|cut| cut.living.iter().sum::<usize>())
            .max()
            .unwrap_or(1)
            .max(1) as f32;
        for (bar, mut node) in &mut ui.bars {
            match *bar {
                WatchBar::Generation(point, band) => {
                    let row = point
                        .checked_sub(POINTS - watch.generation_history.len())
                        .and_then(|index| watch.generation_history.get(index));
                    node.height =
                        Val::Percent(row.map_or(0.0, |row| 100.0 * row.living[band] as f32 / peak));
                }
                WatchBar::Reference(index) => {
                    let value = signal.and_then(|signal| {
                        if index + 1 == REFERENCE_BARS {
                            Some(signal.recent)
                        } else {
                            index
                                .checked_sub(REFERENCE_BARS - 1 - signal.reference.len())
                                .and_then(|index| signal.reference.get(index).copied())
                        }
                    });
                    node.height = Val::Percent(
                        value.map_or(0.0, |value| (value * 50.0).clamp(0.0, 100.0) as f32),
                    );
                }
                WatchBar::Vital(group, index, health) => {
                    let value = creature(group, index)
                        .and_then(|row| if health { row.health } else { row.energy });
                    node.width =
                        Val::Percent(value.map_or(0.0, |value| value.clamp(0.0, 2.0) * 50.0));
                }
            }
        }
        for (&Swatch(group, index), mut color) in &mut ui.swatches {
            if let Some(creature) = creature(group, index) {
                let [r, g, b] = creature.color;
                color.0 = Color::linear_rgb(r, g, b);
            }
        }
        for (_, mut button, mut node, _) in &mut ui.buttons {
            let example = creature(button.group, button.index);
            button.target = example
                .and_then(|example| example.uid.parse::<u64>().ok())
                .map(super::super::AgentUid);
            node.display = if example.is_some()
                || (button.group == Group::Parent && watch.parents.get(button.index).is_some())
            {
                Display::Flex
            } else {
                Display::None
            };
        }
    }
    for (readout, mut value) in &mut ui.text {
        if matches!(readout, WatchText::Notice) && **value != state.watch_notice {
            **value = state.watch_notice.into();
        }
    }
    for (interaction, button, _, mut background) in &mut ui.buttons {
        let tint = if button.target.is_some() && *interaction != Interaction::None {
            Color::srgb(0.17, 0.31, 0.33)
        } else {
            TRACK
        };
        if background.0 != tint {
            background.0 = tint;
        }
    }
}
