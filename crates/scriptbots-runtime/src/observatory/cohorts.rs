//! One-cut trait distributions for the Observatory's cohort comparisons.

use scriptbots_core::{AgentUid, DynamicAgentSnapshot};
use serde::{Deserialize, Serialize, Serializer};

use super::{LOW_HEALTH, LOW_RESERVE, bin_index, count_f64, generation_band};

/// Slots in every histogram. Flags use the first two.
pub const TRAIT_BINS: usize = 12;
/// Number of independently measured traits.
pub const TRAIT_COUNT: usize = 8;

/// The roster partition used for a comparison.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CohortPartition {
    /// Meat-oriented, mixed, and plant-oriented diets.
    #[default]
    Diet,
    /// Generations 0, 1, 2–3, 4–7, and 8+.
    Generation,
    /// Age cycles 0, 1, 2–3, 4–7, and 8+.
    Age,
}

impl CohortPartition {
    /// Number of displayed groups in this partition.
    #[must_use]
    pub const fn group_count(self) -> usize {
        match self {
            Self::Diet => 3,
            Self::Generation | Self::Age => 5,
        }
    }
}

/// Trait keys in the order used by the report's profile arrays.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CohortTrait {
    /// Finite health on the 0–2 scale.
    Health,
    /// Finite energy reserve on the 0–2 scale.
    #[default]
    Reserve,
    /// Magnitude of finite world velocity.
    Speed,
    /// Current spike extension.
    Spike,
    /// Continuous herbivore tendency from 0 to 1.
    PlantBias,
    /// Integer simulation age counter.
    Age,
    /// Whether both eligible health and reserve are below their inclusive cutoffs.
    JointStress,
    /// Whether boost is active.
    Boost,
}

/// How numeric readings map to the ordered histogram.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraitScale {
    /// Equal-width bins from zero through the inclusive maximum.
    Bounded {
        /// Inclusive maximum.
        max: f64,
    },
    /// Equal-width bins from zero, with the last bin extending upward indefinitely.
    OpenTail {
        /// Width of each closed-width bin.
        width: f64,
    },
    /// Integer categories 0, 1, …, 10, and 11+.
    AgeCycles,
    /// No and yes, in that order.
    Flag,
}

impl TraitScale {
    /// Number of occupied slots in the wire representation.
    #[must_use]
    pub const fn bins(self) -> usize {
        match self {
            Self::Flag => 2,
            _ => TRAIT_BINS,
        }
    }

    fn index(self, value: f64) -> usize {
        let ordinal = match self {
            Self::Bounded { max } => value / max * count_f64(TRAIT_BINS),
            Self::OpenTail { width } => value / width,
            Self::AgeCycles | Self::Flag => value,
        };
        bin_index(ordinal, self.bins())
    }
}

impl CohortTrait {
    /// All trait keys in profile-array order.
    pub const ALL: [Self; TRAIT_COUNT] = [
        Self::Health,
        Self::Reserve,
        Self::Speed,
        Self::Spike,
        Self::PlantBias,
        Self::Age,
        Self::JointStress,
        Self::Boost,
    ];

    /// Position in every cohort's profile array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Shared bin definition for native and protocol consumers.
    #[must_use]
    pub const fn scale(self) -> TraitScale {
        match self {
            Self::Health | Self::Reserve => TraitScale::Bounded { max: 2.0 },
            Self::PlantBias => TraitScale::Bounded { max: 1.0 },
            Self::Speed | Self::Spike => TraitScale::OpenTail { width: 1.0 },
            Self::Age => TraitScale::AgeCycles,
            Self::JointStress | Self::Boost => TraitScale::Flag,
        }
    }
}

/// Stable definition for one profile-array position.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct TraitDefinition {
    /// Trait represented in this position.
    pub trait_key: CohortTrait,
    /// Bin edges and missing-tail behavior.
    pub scale: TraitScale,
}

/// Count and stable living representative in one ordered interval.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct TraitBin {
    /// Number of measured creatures in the interval.
    pub count: usize,
    /// Lowest stable UID in this interval, serialized as a decimal string.
    #[serde(serialize_with = "serialize_uid")]
    pub representative_uid: Option<AgentUid>,
}

#[expect(
    clippy::ref_option,
    reason = "Serde passes a reference to the entire optional field"
)]
fn serialize_uid<S: Serializer>(uid: &Option<AgentUid>, serializer: S) -> Result<S::Ok, S::Error> {
    match uid {
        Some(uid) => serializer.serialize_some(&uid.to_string()),
        None => serializer.serialize_none(),
    }
}

/// A selected group's distribution relative to the measured creatures outside it.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct TraitContrast {
    /// Number of measured creatures outside the group.
    pub outside_measured: usize,
    /// Arithmetic mean outside the group, expressed as a share on flag traits.
    pub outside_mean: Option<f64>,
    /// Fraction of cross-group pairs ranked above the outside value by bin,
    /// counting same-bin pairs as half. Absent if either side is empty.
    pub binned_superiority: Option<f64>,
    /// Shared mass of the normalized histograms. Absent if either side is empty.
    pub overlap: Option<f64>,
}

/// One trait measured inside a roster group.
#[derive(Clone, Debug, Default, Serialize)]
pub struct TraitProfile {
    /// Coverage for this trait. Invalid values never become zero readings.
    pub measured: usize,
    /// Arithmetic mean of measured values, or the yes share for a flag.
    pub mean: Option<f64>,
    /// Counts in ascending bins. Unused flag slots are empty.
    pub bins: [TraitBin; TRAIT_BINS],
    /// Comparison with the rest of the roster. Absent on the world total.
    pub contrast: Option<TraitContrast>,
}

/// One full-census group and its per-trait distributions.
#[derive(Clone, Debug, Default, Serialize)]
pub struct TraitCohort {
    /// Number of living members, including unavailable trait values.
    pub population: usize,
    /// Trait profiles in the same order as `definitions`.
    pub profiles: [TraitProfile; TRAIT_COUNT],
}

/// Full-census trait comparison computed from the report's immutable publication.
#[derive(Debug, Serialize)]
pub struct CohortExplorer {
    /// Profile order and histogram definitions.
    pub definitions: [TraitDefinition; TRAIT_COUNT],
    /// Whole living world.
    pub world: TraitCohort,
    /// Three valid diet bands. Invalid memberships remain in the world total.
    pub diets: [TraitCohort; 3],
    /// Generation bands 0, 1, 2–3, 4–7, 8+.
    pub generations: [TraitCohort; 5],
    /// Age-counter bands 0, 1, 2–3, 4–7, 8+.
    pub ages: [TraitCohort; 5],
}

impl CohortExplorer {
    /// Groups in the selected partition.
    #[must_use]
    pub const fn groups(&self, partition: CohortPartition) -> &[TraitCohort] {
        match partition {
            CohortPartition::Diet => &self.diets,
            CohortPartition::Generation => &self.generations,
            CohortPartition::Age => &self.ages,
        }
    }
}

#[derive(Default)]
struct TraitTally {
    measured: usize,
    sum: f64,
    bins: [TraitBin; TRAIT_BINS],
}

impl TraitTally {
    fn observe(&mut self, uid: AgentUid, scale: TraitScale, value: f64) {
        self.measured += 1;
        self.sum += value;
        let bin = &mut self.bins[scale.index(value)];
        bin.count += 1;
        bin.representative_uid = Some(bin.representative_uid.map_or(uid, |old| old.min(uid)));
    }

    fn contrast(&self, whole: &Self) -> TraitContrast {
        let outside = whole.measured - self.measured;
        let local_total = count_f64(self.measured);
        let outside_total = count_f64(outside);
        let mut result = TraitContrast {
            outside_measured: outside,
            outside_mean: (outside > 0).then(|| (whole.sum - self.sum) / outside_total),
            ..TraitContrast::default()
        };
        if self.measured == 0 || outside == 0 {
            return result;
        }
        let (mut preceding, mut favored, mut overlap) = (0, 0.0, 0.0);
        for (local, all) in self.bins.iter().zip(&whole.bins) {
            let other = all.count - local.count;
            let local_count = count_f64(local.count);
            let outside_count = count_f64(other);
            let wins = 0.5_f64.mul_add(outside_count, count_f64(preceding));
            favored = local_count.mul_add(wins, favored);
            overlap += (local_count / local_total).min(outside_count / outside_total);
            preceding += other;
        }
        result.binned_superiority = Some(favored / (local_total * outside_total));
        result.overlap = Some(overlap.clamp(0.0, 1.0));
        result
    }
}

#[derive(Default)]
struct GroupTally {
    population: usize,
    traits: [TraitTally; TRAIT_COUNT],
}

impl GroupTally {
    fn observe(&mut self, uid: AgentUid, values: &[Option<f64>; TRAIT_COUNT]) {
        self.population += 1;
        for ((tally, measure), value) in self.traits.iter_mut().zip(CohortTrait::ALL).zip(values) {
            if let Some(value) = value {
                tally.observe(uid, measure.scale(), *value);
            }
        }
    }

    fn report(&self, whole: Option<&Self>) -> TraitCohort {
        TraitCohort {
            population: self.population,
            profiles: std::array::from_fn(|index| {
                let tally = &self.traits[index];
                TraitProfile {
                    measured: tally.measured,
                    mean: (tally.measured > 0).then(|| tally.sum / count_f64(tally.measured)),
                    bins: tally.bins,
                    contrast: whole.map(|world| tally.contrast(&world.traits[index])),
                }
            }),
        }
    }
}

#[derive(Default)]
pub(super) struct CohortBuilder {
    world: GroupTally,
    diets: [GroupTally; 3],
    generations: [GroupTally; 5],
    ages: [GroupTally; 5],
}

impl CohortBuilder {
    pub(super) fn observe(&mut self, agent: &DynamicAgentSnapshot, diet: usize, generation: usize) {
        let health = within(agent.health, 2.0);
        let reserve = within(agent.energy, 2.0);
        let [vx, vy] = agent.velocity;
        let speed = f64::from(vx).hypot(f64::from(vy));
        let plant = within(agent.herbivore_tendency, 1.0);
        let spike = agent.spike_length;
        let values = [
            health,
            reserve,
            speed.is_finite().then_some(speed),
            (spike.is_finite() && spike >= 0.0).then_some(f64::from(spike)),
            plant,
            Some(f64::from(agent.age)),
            health
                .zip(reserve)
                .map(|(h, e)| flag(h <= f64::from(LOW_HEALTH) && e <= f64::from(LOW_RESERVE))),
            Some(flag(agent.boost)),
        ];
        self.world.observe(agent.uid, &values);
        if plant.is_some() {
            self.diets[diet].observe(agent.uid, &values);
        }
        self.generations[generation].observe(agent.uid, &values);
        self.ages[generation_band(agent.age)].observe(agent.uid, &values);
    }

    pub(super) fn finish(&self) -> CohortExplorer {
        let compare = |group: &GroupTally| group.report(Some(&self.world));
        CohortExplorer {
            definitions: CohortTrait::ALL.map(|trait_key| TraitDefinition {
                trait_key,
                scale: trait_key.scale(),
            }),
            world: self.world.report(None),
            diets: std::array::from_fn(|index| compare(&self.diets[index])),
            generations: std::array::from_fn(|index| compare(&self.generations[index])),
            ages: std::array::from_fn(|index| compare(&self.ages[index])),
        }
    }
}

fn within(value: f32, max: f32) -> Option<f64> {
    (0.0..=max).contains(&value).then_some(f64::from(value))
}

fn flag(value: bool) -> f64 {
    f64::from(u8::from(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::Generation;

    fn bot(uid: u64, reserve: f32) -> DynamicAgentSnapshot {
        DynamicAgentSnapshot {
            id: uid,
            uid: AgentUid(uid),
            position: [5.0, 6.0],
            velocity: [3.0, 4.0],
            heading: 0.0,
            health: 0.5,
            energy: reserve,
            color: [0.0; 3],
            spike_length: 20.0,
            boost: false,
            age: 12,
            generation: Generation(1),
            herbivore_tendency: 0.9,
            brain_key: None,
        }
    }

    #[test]
    fn compare_uses_the_complement_and_half_credit_for_ties() {
        let mut builder = CohortBuilder::default();
        builder.observe(&bot(9, 1.0), 2, 1);
        builder.observe(&bot(3, 1.0), 2, 1);
        let mut meat = bot(1, 1.0);
        meat.herbivore_tendency = 0.1;
        builder.observe(&meat, 0, 1);
        meat.uid = AgentUid(2);
        meat.id = 2;
        meat.energy = 0.0;
        builder.observe(&meat, 0, 1);
        let report = builder.finish();
        let trait_ = CohortTrait::Reserve.index();
        let plant = &report.diets[2].profiles[trait_];
        let contrast = plant.contrast.unwrap();
        assert_eq!((plant.measured, contrast.outside_measured), (2, 2));
        assert_eq!(plant.mean, Some(1.0));
        assert_eq!(contrast.outside_mean, Some(0.5));
        assert_eq!(contrast.binned_superiority, Some(0.75));
        assert_eq!(contrast.overlap, Some(0.5));
        let bin = &plant.bins[6];
        assert_eq!(bin.count, 2);
        assert_eq!(bin.representative_uid, Some(AgentUid(3)));
    }

    #[test]
    fn missing_values_and_unassigned_diet_preserve_denominators() {
        let mut builder = CohortBuilder::default();
        let mut unknown = bot(9, f32::NAN);
        unknown.herbivore_tendency = f32::NAN;
        unknown.velocity = [f32::INFINITY, 1.0];
        builder.observe(&unknown, 0, 1);
        builder.observe(&bot(1, 0.25), 2, 1);
        let report = builder.finish();
        assert_eq!(report.world.population, 2);
        assert_eq!(
            report
                .diets
                .iter()
                .map(|group| group.population)
                .sum::<usize>(),
            1
        );
        assert_eq!(report.ages[4].population, 2);
        assert_eq!(report.generations[1].population, 2);
        for metric in [
            CohortTrait::Reserve,
            CohortTrait::Speed,
            CohortTrait::JointStress,
        ] {
            assert_eq!(report.world.profiles[metric.index()].measured, 1);
            let comparison = report.diets[2].profiles[metric.index()].contrast.unwrap();
            assert_eq!(comparison.outside_measured, 0);
            assert_eq!(comparison.binned_superiority, None);
            assert_eq!(comparison.overlap, None);
        }
        let stress = &report.world.profiles[CohortTrait::JointStress.index()];
        assert_eq!(stress.bins[1].count, 1);
        assert_eq!(stress.mean, Some(1.0));
        let aging = &report.world.profiles[CohortTrait::Age.index()];
        assert_eq!(aging.bins[11].count, 2);
        let spike = &report.world.profiles[CohortTrait::Spike.index()];
        assert_eq!(spike.bins[11].count, 2);
    }

    #[test]
    fn bounded_endpoint_and_empty_roster_keep_meaning() {
        let empty = CohortBuilder::default().finish();
        assert_eq!(empty.world.population, 0);
        assert_eq!(empty.world.profiles[CohortTrait::Health.index()].mean, None);
        let mut builder = CohortBuilder::default();
        let mut agent = bot(u64::MAX, 2.0);
        agent.herbivore_tendency = 1.0;
        agent.boost = true;
        builder.observe(&agent, 2, 1);
        let report = builder.finish();
        let profile = &report.diets[2].profiles[CohortTrait::Reserve.index()];
        assert_eq!(
            profile.bins[TRAIT_BINS - 1].representative_uid,
            Some(AgentUid(u64::MAX))
        );
        assert_eq!(
            report.world.profiles[CohortTrait::PlantBias.index()].bins[11].count,
            1
        );
        assert_eq!(
            report.world.profiles[CohortTrait::Boost.index()].bins[1].count,
            1
        );
    }
}
