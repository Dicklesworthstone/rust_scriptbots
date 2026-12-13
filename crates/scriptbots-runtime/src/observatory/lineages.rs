//! Population history from typed lifecycle records and robust, descriptive
//! comparisons with disjoint historical blocks.

use std::{collections::BTreeMap, sync::Arc};

use scriptbots_core::{AgentUid, BirthOrigin, BirthRecord, DynamicAgentSnapshot, TickSummary};
use serde::Serialize;

use super::{count_f64, generation_band, uid_priority};
use crate::{
    EventCatchUp, EventCatchUpLocator, EventHub, EventSequence, EventSequenceRange, GenesisOrigins,
    RenderSnapshot, ScientificEvent,
};

const CHART_POINTS: usize = 24;
const LEADERS: usize = 4;
const BLOCK_TICKS: usize = 8;
const MIN_REFERENCE: usize = 8;
const MAX_REFERENCE: usize = 24;
const PRACTICAL_GAP: f64 = 0.02;

/// Retained lifecycle and serially blocked population evidence.
#[derive(Debug, Default, Serialize)]
pub struct PopulationWatch {
    /// Completed intervals with reversible typed lifecycle records.
    pub lifecycle_ticks: usize,
    /// Oldest completed interval whose births contribute to parent counts.
    pub first_lifecycle_tick: Option<u64>,
    /// Living generation mix at each sampled boundary, oldest first.
    pub generation_history: Vec<GenerationCut>,
    /// Living agents with a traceable first-parent root.
    pub traced: usize,
    /// Leading first-parent roots among the lineages supported by retained evidence.
    pub founders: Vec<Founder>,
    /// Parents with the most recorded reproductive offspring in the retained intervals.
    pub parents: Vec<Parent>,
    /// Health and energy changes compared with disjoint historical blocks.
    pub signals: Vec<Signal>,
}

/// Living generation mix at one completed boundary.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct GenerationCut {
    /// Completed tick.
    pub tick: u64,
    /// Living counts at generation 0, 1, 2–3, 4–7 and 8+.
    pub living: [usize; 5],
}

/// Current first-parent founder representation.
#[derive(Debug, Serialize)]
pub struct Founder {
    /// Stable UID as a decimal string.
    pub uid: String,
    /// Living first-parent descendants, excluding the founder.
    pub descendants: usize,
    /// Whether the founder also appears in the living census.
    pub founder_alive: bool,
    /// A living family member from its highest observed generation.
    pub example: CreatureEvidence,
}

/// Recorded reproduction during the retained intervals.
#[derive(Debug, Serialize)]
pub struct Parent {
    /// Parent UID as a decimal string.
    pub uid: String,
    /// Reproductive offspring edges. A two-parent child counts for each parent.
    pub births: usize,
    /// The living parent, or a living child when the parent is gone.
    pub example: Option<CreatureEvidence>,
}

/// Living creature at the exact observed boundary.
#[derive(Debug, Serialize)]
pub struct CreatureEvidence {
    /// Stable UID serialized without JavaScript integer truncation.
    pub uid: String,
    /// Actual genome generation.
    pub generation: u32,
    /// Current health.
    pub health: Option<f32>,
    /// Current energy reserve.
    pub energy: Option<f32>,
    /// Genome RGB accent as published with the agent.
    pub color: [f32; 3],
}

impl From<&DynamicAgentSnapshot> for CreatureEvidence {
    fn from(agent: &DynamicAgentSnapshot) -> Self {
        Self {
            uid: agent.uid.to_string(),
            generation: agent.generation.0,
            health: agent.health.is_finite().then_some(agent.health),
            energy: agent.energy.is_finite().then_some(agent.energy),
            color: agent.color.map(|value| {
                if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            }),
        }
    }
}

/// Robust comparison of a trailing block to a recent empirical reference.
#[derive(Debug, Serialize)]
pub struct Signal {
    /// Health or energy.
    pub metric: &'static str,
    /// Oldest tick in the reference blocks.
    pub reference_start: u64,
    /// First tick of the newest block.
    pub recent_start: u64,
    /// Reference block means, in time order. Each block spans eight ticks.
    pub reference: Vec<f64>,
    /// Median of the reference block means.
    pub reference_median: f64,
    /// Trailing eight-tick mean.
    pub recent: f64,
    /// Below or above the historical range with a 0.02-unit floor, or "within"
    /// when no alert meets both criteria.
    pub status: &'static str,
    /// Mean of the measured current census at the projection boundary.
    pub current_mean: Option<f64>,
    /// Number of current living values used in the mean-gap decomposition.
    pub measured: usize,
    /// Largest contributors in the direction of the current census mean gap.
    pub drivers: Vec<Driver>,
}

/// Current deviation from the reference median, expressed as a contribution to
/// the current census mean gap. This does not attribute a temporal change.
#[derive(Debug, Serialize)]
pub struct Driver {
    /// Creature available for visual drilldown.
    pub creature: CreatureEvidence,
    /// Signed contribution, (current value − reference median) / measured.
    pub mean_contribution: f64,
}

impl PopulationWatch {
    pub(super) fn read(
        snapshot: &RenderSnapshot,
        events: Option<&EventHub>,
        history: &[TickSummary],
        living: [usize; 5],
    ) -> Self {
        let tick = snapshot.world.tick;
        let mut watch = Self {
            generation_history: vec![GenerationCut { tick, living }],
            signals: signals(history, tick, &snapshot.world.agents),
            ..Self::default()
        };
        if let Some(events) = events.filter(|events| events.session_id == snapshot.session_id) {
            watch.read_lifecycle(snapshot, events, history.len(), living);
        }
        watch
    }

    fn read_lifecycle(
        &mut self,
        snapshot: &RenderSnapshot,
        events: &EventHub,
        window: usize,
        mut living: [usize; 5],
    ) {
        let tick = snapshot.world.tick;
        let retained = retained_events(events, tick, window);
        let mut expected_tick = tick;
        let mut expected_revision = snapshot.revisions.scientific.get();
        let mut generations = self.generation_history.clone();
        let census: BTreeMap<_, _> = snapshot
            .world
            .agents
            .iter()
            .map(|agent| (agent.uid, agent))
            .collect();
        let mut parents = BTreeMap::<AgentUid, (usize, Option<&DynamicAgentSnapshot>)>::new();
        for event in retained.iter().rev().take(window) {
            if event.tick.0 != expected_tick
                || event.revisions.scientific.get() != expected_revision
                || event.boundary.summary().agent_count != living.iter().sum::<usize>()
            {
                break;
            }
            let Some(previous) = reverse_cut(living, event) else {
                break;
            };
            self.lifecycle_ticks += 1;
            self.first_lifecycle_tick = Some(expected_tick);
            for birth in event
                .boundary
                .births()
                .iter()
                .filter(|b| b.origin == BirthOrigin::Born)
            {
                for uid in [
                    birth.parent_a,
                    birth.parent_b.filter(|p| Some(*p) != birth.parent_a),
                ]
                .into_iter()
                .flatten()
                {
                    let row = parents.entry(uid).or_default();
                    row.0 += 1;
                    row.1 = row.1.or_else(|| census.get(&birth.agent_uid).copied());
                }
            }
            if self.lifecycle_ticks > 1 {
                generations.push(GenerationCut {
                    tick: expected_tick,
                    living,
                });
            }
            // If the previous tick cannot be matched in the ring, the count
            // inferred from this delta alone may predate an out-of-band edit.
            let Some((prior_tick, prior_revision)) = expected_tick
                .checked_sub(1)
                .zip(expected_revision.checked_sub(1))
            else {
                break;
            };
            if prior_tick == 0
                && prior_revision == 0
                && let GenesisOrigins::Sealed { origins } = events.genesis_origins().as_ref()
                && origins.len() == previous.iter().sum::<usize>()
            {
                generations.push(GenerationCut {
                    tick: 0,
                    living: previous,
                });
                break;
            }
            expected_tick = prior_tick;
            expected_revision = prior_revision;
            living = previous;
        }
        generations.sort_unstable_by_key(|cut| cut.tick);
        let intervals = (generations.len() - 1).min(CHART_POINTS - 1);
        if intervals > 0 {
            self.generation_history = (0..=intervals)
                .map(|point| generations[point * (generations.len() - 1) / intervals])
                .collect();
        }
        let mut parents: Vec<_> = parents.into_iter().collect();
        parents.sort_unstable_by_key(|&(uid, (count, _))| (std::cmp::Reverse(count), uid));
        self.parents = parents
            .into_iter()
            .take(LEADERS)
            .map(|(uid, (births, child))| Parent {
                uid: uid.to_string(),
                births,
                example: census
                    .get(&uid)
                    .copied()
                    .or(child)
                    .map(CreatureEvidence::from),
            })
            .collect();

        self.read_founders(events, &retained, &census);
    }

    fn read_founders(
        &mut self,
        events: &EventHub,
        retained: &[Arc<ScientificEvent>],
        census: &BTreeMap<AgentUid, &DynamicAgentSnapshot>,
    ) {
        let genesis = events.genesis_origins();
        let mut roots = BTreeMap::new();
        // Missing intervals can leave a root unknown, but do not invalidate
        // an unbroken chain of recorded parent UIDs to a known origin.
        match genesis.as_ref() {
            GenesisOrigins::Open { origins } | GenesisOrigins::Sealed { origins } => {
                for record in origins.iter() {
                    register_root(&mut roots, record);
                }
            }
            GenesisOrigins::Unavailable { .. } => {}
        }
        for event in retained {
            for record in event.boundary.births() {
                register_root(&mut roots, record);
            }
        }
        let mut families = BTreeMap::<AgentUid, (usize, &DynamicAgentSnapshot)>::new();
        for (&uid, &agent) in census {
            let Some(&root) = roots.get(&uid) else {
                continue;
            };
            self.traced += 1;
            let (count, example) = families.entry(root).or_insert((0, agent));
            *count += usize::from(uid != root);
            if (agent.generation.0, agent.age) > (example.generation.0, example.age) {
                *example = agent;
            }
        }
        let mut families: Vec<_> = families.into_iter().collect();
        families.sort_unstable_by_key(|&(uid, (count, _))| (std::cmp::Reverse(count), uid));
        self.founders = families
            .into_iter()
            .take(LEADERS)
            .map(|(uid, (descendants, example))| Founder {
                uid: uid.to_string(),
                descendants,
                founder_alive: census.contains_key(&uid),
                example: CreatureEvidence::from(example),
            })
            .collect();
    }
}

/// Join a bounded, exact older journal range to the immutable hot tail.
fn retained_events(events: &EventHub, tick: u64, window: usize) -> Vec<Arc<ScientificEvent>> {
    let hot = events.hot.load_full();
    let cut = hot
        .entries
        .partition_point(|entry| entry.event.tick.0 <= tick);
    let Some(front) = hot.entries.front() else {
        return Vec::new();
    };
    // The owner publishes one scientific event per completed tick, including
    // manual steps. Anchor older queries to an actual hot event instead of
    // assuming the session started at tick zero.
    let sequence = if let Some(last) = cut.checked_sub(1).and_then(|index| hot.entries.get(index)) {
        last.event.sequence.get()
    } else if let Some(sequence) = front
        .event
        .sequence
        .get()
        .checked_sub(front.event.tick.0 - tick)
        .filter(|&sequence| sequence > 0)
    {
        sequence
    } else {
        return Vec::new();
    };
    // Retain the complete origin stream for early runs. Once that would
    // exceed the work bound, only query the requested recent suffix.
    let wanted = if tick <= super::MAX_WINDOW as u64 {
        1
    } else {
        sequence
            .saturating_sub(window.saturating_sub(1) as u64)
            .max(1)
    };
    let tail_start = front.event.sequence.get();
    let prefix = events.reader.as_ref().and_then(|reader| {
        if tail_start <= wanted {
            return None;
        }
        let available = reader.available_range()?;
        let first = EventSequence::new(wanted.max(available.first.get()));
        let last = EventSequence::new(sequence.min(tail_start.saturating_sub(1)));
        let range = EventSequenceRange { first, last };
        if first > last || !available.contains_range(range) {
            return None;
        }
        let length = last.get() - first.get() + 1;
        if length > super::MAX_WINDOW as u64 {
            return None;
        }
        let length = usize::try_from(length).ok()?;
        let locator = EventCatchUpLocator {
            session_id: events.session_id,
            range,
            guarantee: reader.guarantee(),
        };
        match events.catch_up(locator, length).ok()? {
            EventCatchUp::Contiguous(page)
                if page.events.len() == length
                    && page
                        .events
                        .last()
                        .is_some_and(|last| last.event.tick.0 <= tick) =>
            {
                Some(page.events)
            }
            _ => None,
        }
    });
    prefix
        .into_iter()
        .flatten()
        .map(|entry| entry.event)
        .chain(
            hot.entries
                .range(..cut)
                .filter(|entry| entry.event.sequence.get() >= wanted)
                .map(|entry| Arc::clone(&entry.event)),
        )
        .collect()
}

fn reverse_cut(mut living: [usize; 5], event: &ScientificEvent) -> Option<[usize; 5]> {
    for death in event.boundary.deaths() {
        living[generation_band(death.generation.0)] += 1;
    }
    for birth in event.boundary.births() {
        let count = &mut living[generation_band(birth.generation.0)];
        *count = count.checked_sub(1)?;
    }
    Some(living)
}

fn register_root(roots: &mut BTreeMap<AgentUid, AgentUid>, birth: &BirthRecord) {
    let root = match birth.parent_a.or(birth.parent_b) {
        Some(parent) => roots.get(&parent).copied(),
        None if birth.origin != BirthOrigin::Born => Some(birth.agent_uid),
        None => None,
    };
    if let Some(root) = root {
        roots.insert(birth.agent_uid, root);
    }
}

fn signals(history: &[TickSummary], tick: u64, agents: &[DynamicAgentSnapshot]) -> Vec<Signal> {
    [("health", true), ("energy", false)]
        .into_iter()
        .filter_map(|(metric, health)| {
            let summary_value = |entry: &TickSummary| {
                if health {
                    entry.average_health
                } else {
                    entry.average_energy
                }
            };
            let contiguous = history
                .iter()
                .rev()
                .zip((0..=tick).rev())
                .take((MAX_REFERENCE + 1) * BLOCK_TICKS)
                .take_while(|(sample, expected)| {
                    sample.tick.0 == *expected
                        && sample.agent_count > 0
                        && summary_value(sample).is_finite()
                })
                .count();
            let available = contiguous / BLOCK_TICKS;
            if available <= MIN_REFERENCE {
                return None;
            }
            let blocks = &history[history.len() - available * BLOCK_TICKS..];
            let mut reference: Vec<f64> = blocks
                .as_chunks::<BLOCK_TICKS>()
                .0
                .iter()
                .map(|block| {
                    block
                        .iter()
                        .map(|entry| f64::from(summary_value(entry)))
                        .sum::<f64>()
                        / count_f64(BLOCK_TICKS)
                })
                .collect();
            let recent = reference.pop()?;
            let mut sorted = reference.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            let median = sorted[(sorted.len() - 1) / 2].midpoint(sorted[sorted.len() / 2]);
            let status = if recent < sorted[0] && median - recent >= PRACTICAL_GAP {
                "below"
            } else if recent > *sorted.last()? && recent - median >= PRACTICAL_GAP {
                "above"
            } else {
                "within"
            };
            let values = agents.iter().filter_map(|agent| {
                let value = if health { agent.health } else { agent.energy };
                value.is_finite().then_some((agent, f64::from(value)))
            });
            let (total, measured) = values
                .clone()
                .fold((0.0, 0), |(sum, n), (_, value)| (sum + value, n + 1));
            let current_mean = (measured > 0).then(|| total / count_f64(measured));
            let direction = match current_mean.map(|mean| mean.total_cmp(&median)) {
                Some(std::cmp::Ordering::Greater) => 1.0,
                Some(std::cmp::Ordering::Less) => -1.0,
                _ => 0.0,
            };
            let mut candidates: Vec<(f64, &DynamicAgentSnapshot)> = Vec::with_capacity(LEADERS + 1);
            for (agent, value) in values {
                let delta = value - median;
                if direction * delta > 0.0 {
                    let score = (direction * delta, uid_priority(agent.uid.get()));
                    let rank = candidates.partition_point(|(prior, creature)| {
                        (direction * prior, uid_priority(creature.uid.get())) >= score
                    });
                    if rank < LEADERS {
                        candidates.insert(rank, (delta, agent));
                        candidates.truncate(LEADERS);
                    }
                }
            }
            let drivers = candidates
                .into_iter()
                .take(LEADERS)
                .map(|(delta, agent)| Driver {
                    creature: CreatureEvidence::from(agent),
                    mean_contribution: delta / count_f64(measured),
                })
                .collect();
            Some(Signal {
                metric,
                reference_start: blocks[0].tick.0,
                recent_start: tick - (BLOCK_TICKS - 1) as u64,
                reference,
                reference_median: median,
                recent,
                status,
                current_mean,
                measured,
                drivers,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CommandEnvelope, CommandId, HostCommand, HostCore, HostCoreOptions, HostPort,
        HostSessionId, ManualHostDriver, ManualInstant, PlaybackSnapshot,
    };
    use scriptbots_core::{AgentData, ScriptBotsConfig, Tick, WorldState};

    #[test]
    fn disjoint_reference_excludes_the_current_block_and_flags_only_a_material_break() {
        let mut history: Vec<_> = (1..=80)
            .map(|tick| TickSummary {
                tick: Tick(tick),
                agent_count: 10,
                births: 0,
                deaths: 0,
                total_energy: 5.0,
                average_energy: 0.5,
                average_health: if tick <= 72 { 1.0 } else { 0.7 },
                max_age: 0,
                spike_hits: 0,
            })
            .collect();
        let observed = signals(&history, 80, &[]);
        assert_eq!(observed[0].reference, vec![1.0; 9]);
        assert_eq!(observed[0].recent_start, 73);
        assert_eq!(observed[0].status, "below");
        assert_eq!(observed[1].status, "within");

        for entry in &mut history[72..] {
            entry.average_health = 0.99;
        }
        assert_eq!(signals(&history, 80, &[])[0].status, "within");
        history[51].tick = Tick(51);
        assert!(signals(&history, 80, &[]).is_empty());
    }

    #[test]
    fn older_bad_samples_allow_new_blocks_and_current_drivers_use_the_current_gap() {
        let history: Vec<_> = (1..=88)
            .map(|tick| TickSummary {
                tick: Tick(tick),
                agent_count: if tick == 8 { 0 } else { 2 },
                births: 0,
                deaths: 0,
                total_energy: 1.0,
                average_energy: 0.5,
                average_health: match tick {
                    12 => f32::NAN,
                    81..=88 => 0.8,
                    _ => 1.0,
                },
                max_age: 0,
                spike_hits: 0,
            })
            .collect();
        let make_agent = |uid, health| DynamicAgentSnapshot {
            id: uid,
            uid: AgentUid(uid),
            position: [0.0; 2],
            velocity: [0.0; 2],
            heading: 0.0,
            health,
            energy: 0.5,
            color: [0.0; 3],
            spike_length: 0.0,
            boost: false,
            age: 0,
            generation: scriptbots_core::Generation(0),
            herbivore_tendency: 0.5,
            brain_key: None,
        };
        let watch = signals(&history, 88, &[make_agent(1, 0.7), make_agent(2, 1.6)]);
        let [health, energy] = watch.as_slice() else {
            panic!("each metric has enough usable observations");
        };
        assert_eq!((health.reference_start, energy.reference_start), (17, 9));
        assert_eq!(health.status, "below");
        assert!((health.current_mean.unwrap() - 1.15).abs() < 1e-6);
        assert_eq!(health.drivers.len(), 1);
        assert_eq!(health.drivers[0].creature.uid, "2");
        assert!((health.drivers[0].mean_contribution - 0.30).abs() < 1e-6);
        assert!(energy.drivers.is_empty());
    }

    #[test]
    fn held_snapshot_reads_older_records_and_founders_survive_a_missing_prefix() {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            rng_seed: Some(7),
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("world");
        let founder = world
            .try_spawn_agent(AgentData::default())
            .expect("seed founder");
        let founder_uid = world.agent_uid(founder).expect("founder UID").to_string();
        let mut host = HostCore::new(
            HostSessionId::new(29),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    ..PlaybackSnapshot::default()
                },
                scientific_event_capacity: 2,
                volatile_event_history_capacity: 8,
                ..HostCoreOptions::default()
            },
        )
        .expect("host");
        let events = host.event_hub();
        let mut port = host.local_port();
        let step = |host: &mut HostCore, port: &mut crate::LocalHostPort, tick| {
            port.submit(CommandEnvelope::new(
                CommandId::new(u128::from(tick)),
                HostCommand::Step,
            ))
            .expect("step admission");
            host.drive(ManualInstant::from_nanos(tick))
                .expect("host step");
            assert_eq!(host.latest_snapshot().world.tick, tick);
        };
        for tick in 1..=3 {
            step(&mut host, &mut port, tick);
        }
        let held = host.latest_snapshot();
        for tick in 4..=7 {
            step(&mut host, &mut port, tick);
        }
        let old = super::super::Observatory::read_with_events(&held, 8, &events).watch;
        assert_eq!(old.lifecycle_ticks, 3);
        assert_eq!(old.generation_history[0].tick, 0);
        for tick in 8..=14 {
            step(&mut host, &mut port, tick);
        }
        let current =
            super::super::Observatory::read_with_events(&host.latest_snapshot(), 8, &events).watch;
        assert!(
            current.first_lifecycle_tick.unwrap() > 1,
            "journal prefix expired"
        );
        assert_eq!(current.traced, 1);
        assert_eq!(current.founders[0].uid, founder_uid);
    }
}
