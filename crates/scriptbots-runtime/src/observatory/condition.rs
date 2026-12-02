//! Paired health and energy measures for every eligible member of a census.

use serde::Serialize;

use super::{LOW_RESERVE, bin_index, count_f64};

/// Number of quarter-unit bins along each condition axis from 0 to 2.
pub const CONDITION_BINS: usize = 8;
/// Descriptive boundary for low health, in simulation health units.
pub const LOW_HEALTH: f32 = 0.5;

/// One observed creature that can be inspected in a distribution cell.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ConditionExample {
    /// Stable scientific identity, serialized as a lossless decimal string.
    #[serde(serialize_with = "serialize_uid")]
    pub uid: scriptbots_core::AgentUid,
    /// Health in the reported publication.
    pub health: f32,
    /// Energy reserves in the reported publication.
    pub energy: f32,
}

#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "Serde's field serializer receives a borrowed AgentUid."
    )
)]
fn serialize_uid<S: serde::Serializer>(
    uid: &scriptbots_core::AgentUid,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(uid)
}

/// An observed count in one health/energy bin.
#[derive(Debug, Default, Serialize)]
pub struct ConditionCell {
    /// Creatures with both readings in this bin.
    pub count: usize,
    /// Lowest health in the bin, then lowest energy and UID to break ties.
    pub example: Option<ConditionExample>,
}

/// Stress measures over the same eligible, paired observations.
#[derive(Debug, Default, Serialize)]
pub struct ConditionTotals {
    /// Number of creatures before excluding invalid readings.
    pub population: usize,
    /// Number with finite health and energy in the displayed 0–2 range.
    pub measured: usize,
    /// Number with health at or below the reported health cutoff.
    pub low_health: usize,
    /// Number with energy at or below the reported reserve cutoff.
    pub low_reserve: usize,
    /// Number below both inclusive cutoffs.
    pub both_low: usize,
}

impl ConditionTotals {
    fn observe(&mut self, readings: Option<ConditionExample>) {
        self.population += 1;
        if let Some(example) = readings {
            let low_health = example.health <= LOW_HEALTH;
            let low_reserve = example.energy <= LOW_RESERVE;
            self.measured += 1;
            self.low_health += usize::from(low_health);
            self.low_reserve += usize::from(low_reserve);
            self.both_low += usize::from(low_health && low_reserve);
        }
    }

    /// Expected joint count under within-cohort independence of the cutoffs.
    #[must_use]
    pub fn independent_count(&self) -> Option<f64> {
        (self.measured > 0).then(|| {
            count_f64(self.low_health) * count_f64(self.low_reserve) / count_f64(self.measured)
        })
    }
}

/// One cohort with a full joint distribution and its paired summary.
#[derive(Debug, Default, Serialize)]
pub struct ConditionCohort {
    /// Paired observation counts.
    pub totals: ConditionTotals,
    /// Health rows and energy columns, both ascending from 0 to 2.
    pub cells: [[ConditionCell; CONDITION_BINS]; CONDITION_BINS],
    /// Descriptive Pearson correlation, available with three varying pairs.
    pub correlation: Option<f64>,
    /// Expected joint count if the cutoff events were independent.
    pub independent_count: Option<f64>,
}

/// Full-census condition analysis from a single publication.
#[derive(Debug, Default, Serialize)]
pub struct PopulationCondition {
    /// Inclusive health cutoff in simulation units.
    pub low_health_threshold: f32,
    /// Inclusive reserve cutoff in simulation units.
    pub low_reserve_threshold: f32,
    /// Population including creatures whose diet reading is unavailable.
    pub all: ConditionCohort,
    /// Meat-oriented, mixed, and plant-oriented, in the same order as diet reserves.
    pub by_diet: [ConditionCohort; 3],
    /// Generation bands 0, 1, 2–3, 4–7, 8+.
    pub by_generation: [ConditionTotals; 5],
}

#[derive(Default)]
struct PairMoments {
    n: usize,
    mean_health: f64,
    mean_energy: f64,
    health_sum_squares: f64,
    energy_sum_squares: f64,
    covariance_sum: f64,
}

impl PairMoments {
    fn observe(&mut self, health: f32, energy: f32) {
        self.n += 1;
        let health = f64::from(health);
        let energy = f64::from(energy);
        let dh = health - self.mean_health;
        let de = energy - self.mean_energy;
        self.mean_health += dh / count_f64(self.n);
        self.mean_energy += de / count_f64(self.n);
        self.health_sum_squares = dh.mul_add(health - self.mean_health, self.health_sum_squares);
        self.energy_sum_squares = de.mul_add(energy - self.mean_energy, self.energy_sum_squares);
        self.covariance_sum = dh.mul_add(energy - self.mean_energy, self.covariance_sum);
    }

    fn correlation(&self) -> Option<f64> {
        let scale = (self.health_sum_squares * self.energy_sum_squares).sqrt();
        (self.n >= 3 && scale > 0.0).then(|| (self.covariance_sum / scale).clamp(-1.0, 1.0))
    }
}

#[derive(Default)]
pub(super) struct Accumulator {
    census: PopulationCondition,
    all_moments: PairMoments,
    diet_moments: [PairMoments; 3],
}

impl Accumulator {
    pub(super) fn observe(
        &mut self,
        example: ConditionExample,
        diet: Option<usize>,
        generation: usize,
    ) {
        let paired = bin(example.health).zip(bin(example.energy));
        let readings = paired.map(|_| example);
        self.census.by_generation[generation].observe(readings);
        for (cohort, moments) in std::iter::once((&mut self.census.all, &mut self.all_moments))
            .chain(diet.map(|diet| (&mut self.census.by_diet[diet], &mut self.diet_moments[diet])))
        {
            cohort.totals.observe(readings);
            if let Some((health, energy)) = paired {
                moments.observe(example.health, example.energy);
                let cell = &mut cohort.cells[health][energy];
                cell.count += 1;
                if cell.example.is_none_or(|previous| {
                    example
                        .health
                        .total_cmp(&previous.health)
                        .then_with(|| example.energy.total_cmp(&previous.energy))
                        .then_with(|| example.uid.cmp(&previous.uid))
                        .is_lt()
                }) {
                    cell.example = Some(example);
                }
            }
        }
    }

    pub(super) fn finish(mut self) -> PopulationCondition {
        self.census.low_health_threshold = LOW_HEALTH;
        self.census.low_reserve_threshold = LOW_RESERVE;
        for (cohort, moments) in std::iter::once((&mut self.census.all, self.all_moments))
            .chain(self.census.by_diet.iter_mut().zip(self.diet_moments))
        {
            cohort.correlation = moments.correlation();
            cohort.independent_count = cohort.totals.independent_count();
        }
        self.census
    }
}

fn bin(value: f32) -> Option<usize> {
    // Upper endpoints are inclusive, including exactly 0.25 and 0.50.
    (0.0..=2.0)
        .contains(&value)
        .then(|| bin_index((f64::from(value) * 4.0).ceil() - 1.0, CONDITION_BINS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::AgentUid;

    #[test]
    fn cutoff_cells_reconcile_and_example_is_deterministic() {
        let mut counts = Accumulator::default();
        for (uid, health, energy, diet, generation) in [
            (7, 0.50, 0.25, Some(0), 0),
            (4, 0.50, 0.25, Some(0), 0),
            (2, 0.75, 0.50, Some(1), 1),
            (8, 2.00, 2.00, Some(2), 4),
            (9, 0.00, 0.00, None, 4),
            (6, f32::NAN, 1.00, Some(0), 0),
        ] {
            counts.observe(
                ConditionExample {
                    uid: AgentUid(uid),
                    health,
                    energy,
                },
                diet,
                generation,
            );
        }
        let census = counts.finish();
        let all = &census.all;
        assert_eq!(all.totals.population, 6);
        assert_eq!(all.totals.measured, 5);
        assert_eq!(all.totals.both_low, 3);
        assert_eq!(all.independent_count, Some(1.8));
        assert_eq!(all.cells[1][0].count, 2);
        assert_eq!(all.cells[1][0].example.unwrap().uid, AgentUid(4));
        assert_eq!(all.cells[7][7].count, 1);
        assert_eq!(all.cells[0][0].count, 1);
        assert_eq!(
            all.cells
                .iter()
                .flatten()
                .map(|cell| cell.count)
                .sum::<usize>(),
            5
        );
        assert_eq!(census.by_diet[0].totals.population, 3);
        assert_eq!(census.by_diet[0].totals.measured, 2);
        assert_eq!(census.by_generation[4].both_low, 1);
        assert!(all.correlation.unwrap() > 0.95);
        assert_eq!(census.by_diet[0].correlation, None);
        assert_eq!(bin(-0.01), None);
        assert_eq!(bin(2.01), None);
        assert_eq!(bin(f32::from_bits(0.25_f32.to_bits() + 1)), Some(1));
    }

    #[test]
    fn absent_and_invariant_observations_have_no_correlation() {
        let empty = Accumulator::default().finish();
        assert_eq!(empty.all.independent_count, None);
        assert_eq!(empty.all.correlation, None);
        let mut moments = PairMoments::default();
        for energy in [0.0, 1.0, 2.0] {
            moments.observe(1.0, energy);
        }
        assert_eq!(moments.correlation(), None);
    }

    #[test]
    fn example_identity_can_round_trip_through_json_clients() {
        let example = ConditionExample {
            uid: AgentUid(u64::MAX),
            health: 0.25,
            energy: 0.50,
        };
        let value = serde_json::to_value(example).unwrap();
        assert_eq!(value["uid"].as_str(), Some("18446744073709551615"));
    }
}
