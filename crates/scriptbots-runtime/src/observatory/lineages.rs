//! Population history from typed lifecycle records and robust, descriptive
//! comparisons with disjoint historical blocks.

use std::{collections::BTreeMap, sync::Arc};

use scriptbots_core::{AgentUid, BirthOrigin, BirthRecord, DynamicAgentSnapshot, TickSummary};
use serde::Serialize;

use super::{generation_band, uid_priority};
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
    /// Leading first-parent roots when the complete origin prefix is retained.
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
    /// A member of the oldest generation currently alive in this family.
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
    /// Below, within, or above the historical range, with a 0.02-unit floor.
    pub status: &'static str,
    /// Number of current living values used in the mean-gap decomposition.
    pub measured: usize,
    /// Largest signed current contributors in the observed direction.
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

        let genesis = events.genesis_origins();
        let starts_at_origin = tick == 0
            || (retained.first().is_some_and(|event| event.tick.0 == 1)
                && retained.last().is_some_and(|event| event.tick.0 == tick)
                && retained.len() as u64 == tick);
        let origins = match genesis.as_ref() {
            GenesisOrigins::Open { origins } if tick == 0 => origins,
            GenesisOrigins::Sealed { origins } if starts_at_origin => origins,
            _ => return,
        };
        let mut roots = BTreeMap::new();
        for record in origins.iter() {
            register_root(&mut roots, record);
        }
        for event in &retained {
            for record in event.boundary.births() {
                register_root(&mut roots, record);
            }
        }
        let mut families = BTreeMap::<AgentUid, (usize, &DynamicAgentSnapshot)>::new();
        for (&uid, &agent) in &census {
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
    let Some(last) = cut.checked_sub(1).and_then(|index| hot.entries.get(index)) else {
        return Vec::new();
    };
    let sequence = last.event.sequence.get();
    // Retain the complete origin stream for early runs. Once that would
    // exceed the work bound, only query the requested recent suffix.
    let wanted = if tick <= super::MAX_WINDOW as u64 {
        1
    } else {
        sequence
            .saturating_sub(window.saturating_sub(1) as u64)
            .max(1)
    };
    let tail_start = hot.entries[0].event.sequence.get();
    let prefix = events.reader.as_ref().and_then(|reader| {
        if tail_start <= wanted {
            return None;
        }
        let available = reader.available_range()?;
        let first = EventSequence::new(wanted.max(available.first.get()));
        let last = EventSequence::new(tail_start.saturating_sub(1));
        let range = EventSequenceRange { first, last };
        if first > last || !available.contains_range(range) {
            return None;
        }
        let length = last.get() - first.get() + 1;
        if length > super::MAX_WINDOW as u64 {
            return None;
        }
        let length = length as usize;
        let locator = EventCatchUpLocator {
            session_id: events.session_id,
            range,
            guarantee: reader.guarantee(),
        };
        match events.catch_up(locator, length).ok()? {
            EventCatchUp::Contiguous(page) if page.events.len() == length => Some(page.events),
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
    let contiguous = history
        .iter()
        .rev()
        .zip((0..=tick).rev())
        .take((MAX_REFERENCE + 1) * BLOCK_TICKS)
        .take_while(|(sample, expected)| sample.tick.0 == *expected)
        .count();
    let available = contiguous / BLOCK_TICKS;
    if available <= MIN_REFERENCE {
        return Vec::new();
    }
    let blocks = &history[history.len() - available * BLOCK_TICKS..];
    [("health", true), ("energy", false)]
        .into_iter()
        .filter_map(|(metric, health)| {
            let means: Option<Vec<f64>> = blocks
                .chunks_exact(BLOCK_TICKS)
                .map(|block| {
                    let mut total = 0.0;
                    for entry in block {
                        let value = if health {
                            entry.average_health
                        } else {
                            entry.average_energy
                        };
                        if entry.agent_count == 0 || !value.is_finite() {
                            return None;
                        }
                        total += f64::from(value);
                    }
                    Some(total / BLOCK_TICKS as f64)
                })
                .collect();
            let mut reference = means?;
            let recent = reference.pop()?;
            let mut sorted = reference.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            let median = (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) * 0.5;
            let status = if recent < sorted[0] && median - recent >= PRACTICAL_GAP {
                "below"
            } else if recent > *sorted.last()? && recent - median >= PRACTICAL_GAP {
                "above"
            } else {
                "within"
            };
            let direction = if recent < median { -1.0 } else { 1.0 };
            let mut measured = 0;
            let mut candidates: Vec<(f64, &DynamicAgentSnapshot)> = Vec::with_capacity(LEADERS + 1);
            for agent in agents {
                let value = if health { agent.health } else { agent.energy };
                if value.is_finite() {
                    measured += 1;
                    let delta = f64::from(value) - median;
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
            }
            let drivers = candidates
                .into_iter()
                .take(LEADERS)
                .map(|(delta, agent)| Driver {
                    creature: CreatureEvidence::from(agent),
                    mean_contribution: delta / measured as f64,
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
                measured,
                drivers,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::Tick;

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
}
