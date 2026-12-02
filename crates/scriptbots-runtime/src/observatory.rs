//! Bounded ecosystem views derived from a single immutable host publication.

use std::collections::BinaryHeap;

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;

use crate::{ProjectionSourceKey, RenderSnapshot, projection_source_key};

mod cohorts;
mod condition;
mod ecology;
mod lineages;
pub use cohorts::{
    CohortExplorer, CohortPartition, CohortTrait, TRAIT_BINS, TRAIT_COUNT, TraitBin, TraitCohort,
    TraitContrast, TraitDefinition, TraitProfile, TraitScale,
};
pub use condition::{
    CONDITION_BINS, ConditionCell, ConditionCohort, ConditionExample, ConditionTotals, LOW_HEALTH,
    PopulationCondition,
};
pub use ecology::{ATLAS_COLUMNS, ATLAS_ROWS, AtlasRegion, EcosystemAtlas};
pub use lineages::{
    CreatureEvidence, Driver, Founder, GenerationCut, Parent, PopulationWatch, Signal,
};

/// Width of the spatial population grid. Rows run from low to high world Y.
pub const MAP_COLUMNS: usize = 20;
/// Height of the spatial population grid.
pub const MAP_ROWS: usize = 12;
/// Maximum number of equally sampled chart buckets.
pub const CHART_BUCKETS: usize = 48;
/// Maximum number of completed tick summaries retained in one report.
pub const MAX_WINDOW: usize = 2048;
/// Number of bins over the published reserve scale from zero to two.
pub const ENERGY_BINS: usize = 16;
/// Distance in energy units between adjacent bin centers.
pub const ENERGY_BIN_WIDTH: f64 = 2.0 / count_f64(ENERGY_BINS);
/// Inclusive low-reserve threshold in simulation energy units.
pub const LOW_RESERVE: f32 = 0.25;
/// Columns in the coarse, equal-area analysis map.
pub const DISTRICT_COLUMNS: usize = 4;
/// Rows in the coarse, equal-area analysis map.
pub const DISTRICT_ROWS: usize = 3;
const DISTRICTS: usize = DISTRICT_COLUMNS * DISTRICT_ROWS;
/// Minimum number of valid records for a shuffled spatial comparison.
pub const MIN_SPATIAL_SAMPLE: usize = 12;
const SPATIAL_SAMPLE_LIMIT: usize = 512;
const SHUFFLES: usize = 127;
const PRIOR_WEIGHT: f64 = 4.0;
/// Minimum number of completed ticks on each side of a temporal comparison.
pub const MIN_SHIFT_TICKS: usize = 16;
const MAX_SHIFT_TICKS: usize = 48;

// Statistical summaries use floating-point arithmetic with the observed
// counts. The underlying census and identities retain their integer values.
#[expect(
    clippy::cast_precision_loss,
    reason = "intentional conversion to the representation of descriptive statistics"
)]
const fn count_f64(count: usize) -> f64 {
    count as f64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "nonnegative bin ordinals discard fractions and tails saturate"
)]
fn bin_index(ordinal: f64, bins: usize) -> usize {
    (ordinal as usize).min(bins - 1)
}

/// One full-census reserve distribution for valid observations.
#[derive(Debug, Default, Serialize)]
pub struct ReserveDistribution {
    /// Number of eligible creatures.
    pub count: usize,
    /// Number with reserves at or below the disclosed threshold.
    pub low: usize,
    /// Counts in ascending, equal-width energy bins.
    pub bins: [usize; ENERGY_BINS],
    /// Bin-center estimate of the lowest empirical decile.
    pub p10: Option<f64>,
    /// Bin-center estimate of the nearest-rank median.
    pub median: Option<f64>,
}

impl ReserveDistribution {
    fn observe(&mut self, energy: f32, bin: usize) {
        self.count += 1;
        self.low += usize::from(energy <= LOW_RESERVE);
        self.bins[bin] += 1;
    }

    fn finish(&mut self) {
        self.p10 = self.quantile(self.count.div_ceil(10));
        self.median = self.quantile(self.count.div_ceil(2));
    }

    fn quantile(&self, rank: usize) -> Option<f64> {
        if rank == 0 {
            return None;
        }
        let mut cumulative = 0;
        self.bins.iter().enumerate().find_map(|(bin, count)| {
            cumulative += count;
            (cumulative >= rank).then_some((count_f64(bin) + 0.5) * ENERGY_BIN_WIDTH)
        })
    }
}

/// Comparison of two energy distributions in simulation units.
#[derive(Debug, Serialize)]
pub struct ReserveDistance {
    /// Two diet indices, using the same order as `diet_reserves`.
    pub diets: [usize; 2],
    /// Empirical Wasserstein-1 distance after bin-center rounding.
    pub distance: f64,
}

/// One equal-area region, indexed from low world X and Y.
#[derive(Debug, Default, Serialize)]
pub struct DistrictReserve {
    /// Creatures with valid positions and eligible reserves.
    pub count: usize,
    /// Creatures at or below the low reserve threshold.
    pub low: usize,
    /// Low-reserve share pooled toward the positioned world's rate.
    pub estimated_low_share: Option<f64>,
}

/// A finite shuffled-label reference for diet and district association.
#[derive(Debug, Serialize)]
pub struct SpatialDietReference {
    /// Eligible census size before limiting the comparison.
    pub eligible: usize,
    /// Number of records used in the fixed UID sample.
    pub sample: usize,
    /// Empirical mutual information I(diet; district) in bits.
    pub observed_bits: f64,
    /// Median mutual information among shuffled labels.
    pub shuffled_median_bits: f64,
    /// Nearest-rank 10th percentile of the shuffled reference scores.
    pub shuffled_p10_bits: f64,
    /// Nearest-rank 90th percentile of the shuffled reference scores.
    pub shuffled_p90_bits: f64,
    /// Largest possible information on the three-diet scale.
    pub scale_max_bits: f64,
    /// Number of shuffles that matched or exceeded the observed score.
    pub as_high_or_higher: usize,
    /// Denominator for the descriptive shuffled reference.
    pub shuffles: usize,
}

/// A distribution comparison of a metric across adjoining tick windows.
#[derive(Debug, Serialize)]
pub struct ShiftMetric {
    /// Stable metric name.
    pub metric: &'static str,
    /// Earlier window median.
    pub earlier_median: f64,
    /// Recent window median.
    pub recent_median: f64,
    /// P(recent > earlier) + ½ P(tie) over all observed cross-window pairs.
    pub recent_superiority: f64,
}

/// Adjacent windows used to describe recent changes.
#[derive(Debug, Serialize)]
pub struct ShiftComparison {
    /// First included earlier tick.
    pub first_tick: u64,
    /// Last included earlier tick.
    pub split_tick: u64,
    /// Last included recent tick.
    pub last_tick: u64,
    /// Number of completed ticks per window.
    pub ticks_per_window: usize,
    /// Comparable metrics, ordered by absolute departure from 50% superiority.
    pub metrics: Vec<ShiftMetric>,
}

/// Source-bound statistics derived from the same immutable population and history.
#[derive(Debug, Serialize)]
pub struct EcosystemAnalysis {
    /// Paired health and reserve distributions and cohort-level exposure.
    pub condition: PopulationCondition,
    /// Inclusive low-reserve cutoff in simulation energy units.
    pub low_reserve_threshold: f32,
    /// Absolute error bound for a binned reserve quantile.
    pub quantile_error_bound: f64,
    /// Absolute error bound for a binned transport distance.
    pub distance_error_bound: f64,
    /// Overall full-census reserves.
    pub reserves: ReserveDistribution,
    /// Separate reserve distributions for meat-oriented, mixed and plant-oriented diets.
    pub diet_reserves: [ReserveDistribution; 3],
    /// All cohort pairs with observations on both sides.
    pub reserve_distances: Vec<ReserveDistance>,
    /// Analysis map width.
    pub district_columns: usize,
    /// Analysis map height.
    pub district_rows: usize,
    /// Row-major stress map.
    pub districts: [DistrictReserve; DISTRICTS],
    /// Global reference share for the stress map, among eligible positioned creatures.
    pub positioned_low_share: Option<f64>,
    /// Weight of the global rate in each local estimate, in creature equivalents.
    pub pooling_weight: f64,
    /// Diet segregation compared with randomized labels, when identifiable.
    pub spatial_diet: Option<SpatialDietReference>,
    /// Adjacent-window comparison, absent when contiguous evidence is too short.
    pub shift: Option<ShiftComparison>,
}

/// Aggregated completed samples. Births and deaths include every sampled tick in the bucket.
#[derive(Debug, Clone, Serialize)]
pub struct TrendBucket {
    /// First included tick.
    pub first_tick: u64,
    /// Most recent included tick.
    pub last_tick: u64,
    /// Number of retained samples, which may be less than the inclusive tick span.
    pub samples: usize,
    /// Live population at the end of the bucket.
    pub population: usize,
    /// Largest observed population in the bucket.
    pub peak_population: usize,
    /// Born offspring, excluding stock and injected arrivals.
    pub births: usize,
    /// Deaths recorded in the bucket.
    pub deaths: usize,
    /// Spike collisions with a registered hit during the sampled ticks.
    pub spike_hits: u64,
    /// Population change after accounting for reproductive births and deaths.
    /// Only available when the bucket and its preceding population boundary are contiguous.
    pub other_population_change: Option<i64>,
    /// Mean health at the end of the bucket. Missing for an empty population.
    pub mean_health: Option<f32>,
    /// Mean energy at the end of the bucket. Missing for an empty population.
    pub mean_energy: Option<f32>,
}

/// An observed threshold crossing within retained history.
#[derive(Debug, Serialize)]
pub struct Pulse {
    /// Stable name describing what moved.
    pub kind: &'static str,
    /// First tick in the comparison.
    pub from_tick: u64,
    /// Last tick in the comparison.
    pub through_tick: u64,
    /// Reference population or reference deaths per tick.
    pub baseline: f64,
    /// Current population or current deaths per tick.
    pub observed: f64,
}

/// Full-population telemetry. No owner command is submitted to build it.
#[derive(Debug, Serialize)]
pub struct Observatory {
    /// Exact publication identity, including host and layer revisions.
    pub source: ProjectionSourceKey,
    /// Completed simulation tick captured with the population.
    pub tick: u64,
    /// Population across the entire world.
    pub population: usize,
    /// Mean health across all living creatures.
    pub mean_health: Option<f32>,
    /// Mean energy across all living creatures.
    pub mean_energy: Option<f32>,
    /// Diet bins below one third, through two thirds, and above two thirds.
    pub diets: [usize; 3],
    /// Generation bins 0, 1, 2–3, 4–7, 8+.
    pub generations: [usize; 5],
    /// Width and height in simulation units.
    pub world_size: [u32; 2],
    /// Number of columns in the density grid.
    pub map_columns: usize,
    /// Number of rows in the density grid.
    pub map_rows: usize,
    /// Row-major counts spanning the whole world.
    pub density: Vec<usize>,
    /// Number of creatures without valid spatial coordinates.
    pub unplaced: usize,
    /// Number of retained completed summaries included in the trend.
    pub history_samples: usize,
    /// Number of absent ticks *between* the first and last retained samples.
    pub missing_ticks: u64,
    /// Bounded chart buckets ordered by time.
    pub trend: Vec<TrendBucket>,
    /// Number of ticks used for the pulse comparison. Zero when evidence is unavailable.
    pub pulse_samples: usize,
    /// Recent deviations measured against retained data.
    pub pulses: Vec<Pulse>,
    /// Distribution comparisons and spatial evidence from this same publication.
    pub analysis: EcosystemAnalysis,
    /// Living trait profiles by diet, generation, and age.
    pub cohorts: CohortExplorer,
    /// Regional population, resources and condition at the current publication.
    pub atlas: EcosystemAtlas,
    /// Retained lifecycle and empirical anomaly evidence.
    pub watch: PopulationWatch,
}

impl Observatory {
    /// Summarize all living creatures and up to `window` completed summaries. This
    /// never reads the owner directly or advances the simulation.
    #[must_use]
    pub fn read(snapshot: &RenderSnapshot, window: usize) -> Self {
        Self::read_publication(snapshot, window, None)
    }

    /// Include the same session's retained lifecycle records without contacting the world owner.
    /// This may read a bounded range from the journal. Call it off the presentation thread.
    #[must_use]
    pub fn read_with_events(
        snapshot: &RenderSnapshot,
        window: usize,
        events: &crate::EventHub,
    ) -> Self {
        Self::read_publication(snapshot, window, Some(events))
    }

    fn read_publication(
        snapshot: &RenderSnapshot,
        window: usize,
        events: Option<&crate::EventHub>,
    ) -> Self {
        let world = &snapshot.world;
        let population = world.agents.len();
        let [width, height] = [world.world.width, world.world.height];
        let mut diets = [0; 3];
        let mut generations = [0; 5];
        let mut density = vec![0; MAP_COLUMNS * MAP_ROWS];
        let mut unplaced = 0;
        let mut analysis = AnalysisAccumulator::default();
        let mut cohorts = cohorts::CohortBuilder::default();
        let mut atlas = ecology::AtlasBuilder::default();
        for agent in &world.agents {
            let diet = agent.herbivore_tendency;
            let diet_bin = diet_index(diet);
            diets[diet_bin] += 1;
            let generation_bin = generation_band(agent.generation.0);
            generations[generation_bin] += 1;
            let [x, y] = agent.position;
            match (
                map_index(x, width, MAP_COLUMNS),
                map_index(y, height, MAP_ROWS),
            ) {
                (Some(column), Some(row)) => density[row * MAP_COLUMNS + column] += 1,
                _ => unplaced += 1,
            }
            let district = map_index(x, width, DISTRICT_COLUMNS)
                .zip(map_index(y, height, DISTRICT_ROWS))
                .map(|(column, row)| row * DISTRICT_COLUMNS + column);
            analysis.observe(agent, diet_bin, generation_bin, district);
            cohorts.observe(agent, diet_bin, generation_bin);
            atlas.observe(agent, [width, height], diet_bin);
        }
        let history_count = snapshot.summary_history.len().min(window.min(MAX_WINDOW));
        let history_offset = snapshot.summary_history.len() - history_count;
        let history = &snapshot.summary_history[history_offset..];
        let missing_ticks = history
            .windows(2)
            .map(|pair| {
                pair[1]
                    .tick
                    .0
                    .saturating_sub(pair[0].tick.0)
                    .saturating_sub(1)
            })
            .sum();
        let (pulse_samples, pulses) = measure_pulses(history, world.tick);
        Self {
            source: projection_source_key(snapshot),
            tick: world.tick,
            population,
            mean_health: (population > 0).then_some(world.summary.average_health),
            mean_energy: (population > 0).then_some(world.summary.average_energy),
            diets,
            generations,
            world_size: [width, height],
            map_columns: MAP_COLUMNS,
            map_rows: MAP_ROWS,
            density,
            unplaced,
            history_samples: history_count,
            missing_ticks,
            trend: trend_buckets(&snapshot.summary_history, history_offset),
            pulse_samples,
            pulses,
            analysis: analysis.finish(history, world.tick),
            cohorts: cohorts.finish(),
            atlas: atlas.finish(
                [snapshot.layers.food.width, snapshot.layers.food.height],
                &snapshot.layers.food.cells,
            ),
            watch: PopulationWatch::read(snapshot, events, history, generations),
        }
    }
}

fn trend_buckets(history: &[scriptbots_core::TickSummary], offset: usize) -> Vec<TrendBucket> {
    let visible = &history[offset..];
    let buckets = visible.len().min(CHART_BUCKETS);
    (0..buckets)
        .map(|bucket| {
            let start = bucket * visible.len() / buckets;
            let entries = &visible[start..(bucket + 1) * visible.len() / buckets];
            let last = &entries[entries.len() - 1];
            let births = entries.iter().map(|entry| entry.births).sum();
            let deaths = entries.iter().map(|entry| entry.deaths).sum();
            let preceding = (offset + start)
                .checked_sub(1)
                .and_then(|index| history.get(index));
            TrendBucket {
                first_tick: entries[0].tick.0,
                last_tick: last.tick.0,
                samples: entries.len(),
                population: last.agent_count,
                peak_population: entries
                    .iter()
                    .map(|entry| entry.agent_count)
                    .max()
                    .unwrap_or(0),
                births,
                deaths,
                spike_hits: entries
                    .iter()
                    .map(|entry| u64::from(entry.spike_hits))
                    .sum(),
                other_population_change: ecology::other_population_change(
                    preceding, entries, births, deaths,
                ),
                mean_health: (last.agent_count > 0).then_some(last.average_health),
                mean_energy: (last.agent_count > 0).then_some(last.average_energy),
            }
        })
        .collect()
}

const fn generation_band(generation: u32) -> usize {
    match generation {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        _ => 4,
    }
}

fn diet_index(diet: f32) -> usize {
    usize::from(diet >= 1.0 / 3.0) + usize::from(diet > 2.0 / 3.0)
}

#[derive(Default)]
struct AnalysisAccumulator {
    condition: condition::Accumulator,
    reserves: ReserveDistribution,
    diet_reserves: [ReserveDistribution; 3],
    districts: [DistrictReserve; DISTRICTS],
    eligible: usize,
    // Maximum priority at the root. Inclusion uses only the stable UID.
    spatial: BinaryHeap<(u64, usize, usize)>,
}

impl AnalysisAccumulator {
    fn observe(
        &mut self,
        agent: &scriptbots_core::DynamicAgentSnapshot,
        diet: usize,
        generation: usize,
        district: Option<usize>,
    ) {
        let valid_diet = (0.0..=1.0).contains(&agent.herbivore_tendency);
        self.condition.observe(
            ConditionExample {
                uid: agent.uid,
                health: agent.health,
                energy: agent.energy,
            },
            valid_diet.then_some(diet),
            generation,
        );
        if let Some(bin) = map_index(agent.energy, 2, ENERGY_BINS) {
            self.reserves.observe(agent.energy, bin);
            if valid_diet {
                self.diet_reserves[diet].observe(agent.energy, bin);
            }
            if let Some(district) = district {
                self.districts[district].count += 1;
                self.districts[district].low += usize::from(agent.energy <= LOW_RESERVE);
            }
        }
        if let Some(district) = district
            && valid_diet
        {
            self.eligible += 1;
            let observation = (uid_priority(agent.uid.get()), district, diet);
            if self.spatial.len() < SPATIAL_SAMPLE_LIMIT {
                self.spatial.push(observation);
            } else if let Some(mut largest) = self.spatial.peek_mut()
                && observation < *largest
            {
                *largest = observation;
            }
        }
    }

    fn finish(mut self, history: &[scriptbots_core::TickSummary], tick: u64) -> EcosystemAnalysis {
        self.reserves.finish();
        self.diet_reserves
            .iter_mut()
            .for_each(ReserveDistribution::finish);
        let reserve_distances = [[0, 1], [0, 2], [1, 2]]
            .into_iter()
            .filter_map(|diets| {
                let [left, right] = diets.map(|index| &self.diet_reserves[index]);
                Some(ReserveDistance {
                    diets,
                    distance: reserve_distance(left, right)?,
                })
            })
            .collect();
        let total: usize = self.districts.iter().map(|district| district.count).sum();
        let low: usize = self.districts.iter().map(|district| district.low).sum();
        let positioned_low_share = (total > 0).then(|| count_f64(low) / count_f64(total));
        if let Some(reference) = positioned_low_share {
            for district in &mut self.districts {
                if district.count > 0 {
                    district.estimated_low_share = Some(
                        PRIOR_WEIGHT.mul_add(reference, count_f64(district.low))
                            / (count_f64(district.count) + PRIOR_WEIGHT),
                    );
                }
            }
        }
        EcosystemAnalysis {
            condition: self.condition.finish(),
            low_reserve_threshold: LOW_RESERVE,
            quantile_error_bound: ENERGY_BIN_WIDTH / 2.0,
            distance_error_bound: ENERGY_BIN_WIDTH,
            reserves: self.reserves,
            diet_reserves: self.diet_reserves,
            reserve_distances,
            district_columns: DISTRICT_COLUMNS,
            district_rows: DISTRICT_ROWS,
            districts: self.districts,
            positioned_low_share,
            pooling_weight: PRIOR_WEIGHT,
            spatial_diet: spatial_reference(self.eligible, self.spatial.into_sorted_vec()),
            shift: compare_windows(history, tick),
        }
    }
}

const fn uid_priority(uid: u64) -> u64 {
    // SplitMix64's bijective mixer gives each stable UID a repeatable ordering.
    let mut value = uid.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn reserve_distance(left: &ReserveDistribution, right: &ReserveDistribution) -> Option<f64> {
    if left.count == 0 || right.count == 0 {
        return None;
    }
    let (mut left_cdf, mut right_cdf) = (0_usize, 0_usize);
    let distance: f64 = left
        .bins
        .iter()
        .zip(&right.bins)
        .map(|(&a, &b)| {
            left_cdf += a;
            right_cdf += b;
            (count_f64(left_cdf) / count_f64(left.count)
                - count_f64(right_cdf) / count_f64(right.count))
            .abs()
        })
        .sum();
    Some(distance * ENERGY_BIN_WIDTH)
}

fn spatial_reference(
    eligible: usize,
    input: Vec<(u64, usize, usize)>,
) -> Option<SpatialDietReference> {
    let sample = input.len();
    if sample < MIN_SPATIAL_SAMPLE {
        return None;
    }
    let (places, mut diets): (Vec<_>, Vec<_>) = input
        .into_iter()
        .map(|(_, district, diet)| (district, diet))
        .unzip();
    let mut place_counts = [0; DISTRICTS];
    let mut diet_counts = [0; 3];
    for (&place, &diet) in places.iter().zip(&diets) {
        place_counts[place] += 1;
        diet_counts[diet] += 1;
    }
    if place_counts.contains(&sample) || diet_counts.contains(&sample) {
        return None;
    }
    let score = |labels: &[usize]| {
        let mut joint = [[0_usize; 3]; DISTRICTS];
        for (&place, &diet) in places.iter().zip(labels) {
            joint[place][diet] += 1;
        }
        mutual_information(&joint, &place_counts, &diet_counts, sample)
    };
    let observed_bits = score(&diets);
    let mut rng = StdRng::seed_from_u64(0x37a0_4e2c_f991_c084);
    let mut shuffled = [0.0; SHUFFLES];
    for value in &mut shuffled {
        diets.shuffle(&mut rng);
        *value = score(&diets);
    }
    shuffled.sort_unstable_by(f64::total_cmp);
    Some(SpatialDietReference {
        eligible,
        sample,
        observed_bits,
        shuffled_median_bits: shuffled[SHUFFLES / 2],
        shuffled_p10_bits: shuffled[SHUFFLES.div_ceil(10) - 1],
        shuffled_p90_bits: shuffled[(9 * SHUFFLES).div_ceil(10) - 1],
        scale_max_bits: count_f64(diet_counts.len()).log2(),
        as_high_or_higher: shuffled
            .iter()
            .filter(|&&bits| bits + 1e-12 >= observed_bits)
            .count(),
        shuffles: SHUFFLES,
    })
}

fn mutual_information(
    joint: &[[usize; 3]; DISTRICTS],
    places: &[usize; DISTRICTS],
    diets: &[usize; 3],
    total: usize,
) -> f64 {
    let mut bits = 0.0;
    let total = count_f64(total);
    for (place, row) in joint.iter().enumerate() {
        for (diet, &count) in row.iter().enumerate() {
            if count > 0 {
                let joint_fraction = count_f64(count) / total;
                let independent = count_f64(places[place]) * count_f64(diets[diet]) / total.powi(2);
                bits = joint_fraction.mul_add((joint_fraction / independent).log2(), bits);
            }
        }
    }
    bits.max(0.0)
}

fn compare_windows(history: &[scriptbots_core::TickSummary], tick: u64) -> Option<ShiftComparison> {
    let ticks_per_window = (history.len().saturating_sub(1) / 2).min(MAX_SHIFT_TICKS);
    if ticks_per_window < MIN_SHIFT_TICKS {
        return None;
    }
    let samples = &history[history.len() - 2 * ticks_per_window - 1..];
    if samples.last()?.tick.0 != tick
        || samples
            .windows(2)
            .any(|pair| pair[0].tick.0.checked_add(1) != Some(pair[1].tick.0))
    {
        return None;
    }
    let mut metrics = Vec::new();
    for (metric, index) in [
        ("energy", 0),
        ("health", 1),
        ("birth_rate", 2),
        ("death_rate", 3),
        ("spike_hit_rate", 4),
    ] {
        let values: Option<Vec<_>> = samples
            .windows(2)
            .map(|pair| {
                let (before, after) = (&pair[0], &pair[1]);
                let value = match index {
                    0 if after.agent_count > 0 => f64::from(after.average_energy),
                    1 if after.agent_count > 0 => f64::from(after.average_health),
                    2..=4 if before.agent_count > 0 => {
                        let count = match index {
                            2 => count_f64(after.births),
                            3 => count_f64(after.deaths),
                            _ => f64::from(after.spike_hits),
                        };
                        100.0 * count / count_f64(before.agent_count)
                    }
                    _ => return None,
                };
                value.is_finite().then_some(value)
            })
            .collect();
        if let Some(mut values) = values {
            let (earlier, recent) = values.split_at_mut(ticks_per_window);
            metrics.push(compare_metric(metric, earlier, recent));
        }
    }
    metrics.sort_by(|left, right| {
        (right.recent_superiority - 0.5)
            .abs()
            .total_cmp(&(left.recent_superiority - 0.5).abs())
    });
    Some(ShiftComparison {
        first_tick: samples[1].tick.0,
        split_tick: samples[ticks_per_window].tick.0,
        last_tick: tick,
        ticks_per_window,
        metrics,
    })
}

fn compare_metric(metric: &'static str, earlier: &mut [f64], recent: &mut [f64]) -> ShiftMetric {
    earlier.sort_unstable_by(f64::total_cmp);
    recent.sort_unstable_by(f64::total_cmp);
    let median = |values: &[f64]| values[(values.len() - 1) / 2].midpoint(values[values.len() / 2]);
    let wins_twice: usize = recent
        .iter()
        .map(|value| {
            earlier.partition_point(|past| past < value)
                + earlier.partition_point(|past| past <= value)
        })
        .sum();
    ShiftMetric {
        metric,
        earlier_median: median(earlier),
        recent_median: median(recent),
        recent_superiority: count_f64(wins_twice) / count_f64(2 * earlier.len() * recent.len()),
    }
}

fn map_index(position: f32, extent: u32, bins: usize) -> Option<usize> {
    let extent = f64::from(extent);
    let position = f64::from(position);
    if extent == 0.0 || !(0.0..=extent).contains(&position) {
        return None;
    }
    Some(bin_index(position * count_f64(bins) / extent, bins))
}

fn measure_pulses(
    history: &[scriptbots_core::TickSummary],
    current_tick: u64,
) -> (usize, Vec<Pulse>) {
    const WINDOW: usize = 32;
    const RECENT: usize = 8;
    let Some(samples) = history.last_chunk::<WINDOW>() else {
        return (0, Vec::new());
    };
    let (first, last) = (&samples[0], &samples[WINDOW - 1]);
    if last.tick.0 != current_tick
        || samples
            .windows(2)
            .any(|pair| pair[0].tick.0.checked_add(1) != Some(pair[1].tick.0))
    {
        return (0, Vec::new());
    }
    let mut pulses = Vec::new();
    let population_change = first.agent_count.abs_diff(last.agent_count);
    if population_change >= 3 && count_f64(population_change) >= count_f64(first.agent_count) * 0.25
    {
        pulses.push(Pulse {
            kind: if last.agent_count > first.agent_count {
                "population_growth"
            } else {
                "population_decline"
            },
            from_tick: first.tick.0,
            through_tick: last.tick.0,
            baseline: count_f64(first.agent_count),
            observed: count_f64(last.agent_count),
        });
    }
    let (baseline, recent) = samples.split_at(WINDOW - RECENT);
    let baseline_deaths = baseline.iter().map(|entry| entry.deaths).sum::<usize>();
    let recent_deaths = recent.iter().map(|entry| entry.deaths).sum::<usize>();
    let baseline_rate = count_f64(baseline_deaths) / count_f64(baseline.len());
    let recent_rate = count_f64(recent_deaths) / count_f64(recent.len());
    if recent_deaths >= 3 && recent_rate > 2.0 * baseline_rate {
        pulses.push(Pulse {
            kind: "death_rate_increase",
            from_tick: first.tick.0,
            through_tick: last.tick.0,
            baseline: baseline_rate,
            observed: recent_rate,
        });
    }
    (WINDOW, pulses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::{Tick, TickSummary};

    #[test]
    fn map_includes_both_edges_and_refuses_nonfinite_or_outside_positions() {
        assert_eq!(map_index(0.0, 100, MAP_COLUMNS), Some(0));
        assert_eq!(map_index(100.0, 100, MAP_COLUMNS), Some(MAP_COLUMNS - 1));
        assert_eq!(map_index(-1.0, 100, MAP_COLUMNS), None);
        assert_eq!(map_index(f32::NAN, 100, MAP_COLUMNS), None);
        assert_eq!(map_index(101.0, 100, MAP_COLUMNS), None);
    }

    #[test]
    fn pulse_compares_real_runs_of_ticks_and_refuses_gaps() {
        let mut history: Vec<_> = (1..=32)
            .map(|tick| TickSummary {
                tick: Tick(tick),
                agent_count: if tick <= 24 { 24 } else { 17 },
                births: 0,
                deaths: usize::from(tick > 24),
                total_energy: 0.0,
                average_energy: 0.0,
                average_health: 0.0,
                max_age: 0,
                spike_hits: 0,
            })
            .collect();
        let (samples, pulses) = measure_pulses(&history, 32);
        assert_eq!(samples, 32);
        assert_eq!(
            pulses.iter().map(|pulse| pulse.kind).collect::<Vec<_>>(),
            ["population_decline", "death_rate_increase"]
        );
        assert_eq!(pulses[1].observed, 1.0);
        history[12].tick = Tick(12);
        assert_eq!(measure_pulses(&history, 32).0, 0);
        assert_eq!(measure_pulses(&history[16..], 32).0, 0);
    }

    #[test]
    fn reserves_measure_tails_and_transport_with_a_rounding_bound() {
        let mut lower = ReserveDistribution::default();
        let mut upper = ReserveDistribution::default();
        lower.observe(0.0, 0);
        upper.observe(2.0, ENERGY_BINS - 1);
        upper.observe(2.0, ENERGY_BINS - 1);
        lower.finish();
        upper.finish();
        assert_eq!(lower.low, 1);
        assert_eq!(upper.low, 0);
        assert_eq!(lower.p10, Some(ENERGY_BIN_WIDTH / 2.0));
        assert_eq!(reserve_distance(&upper, &upper), Some(0.0));
        assert_eq!(
            reserve_distance(&lower, &upper),
            Some(2.0 - ENERGY_BIN_WIDTH)
        );
        assert_eq!(
            reserve_distance(&ReserveDistribution::default(), &upper),
            None
        );
        assert_eq!(map_index(2.0, 2, ENERGY_BINS), Some(ENERGY_BINS - 1));
        assert_eq!(map_index(f32::INFINITY, 2, ENERGY_BINS), None);

        // Both groups have mean energy 1. Only the first has a low-reserve tail.
        let mut wide = ReserveDistribution::default();
        wide.observe(0.0, 0);
        wide.observe(2.0, ENERGY_BINS - 1);
        let mut tight = ReserveDistribution::default();
        tight.observe(1.0, ENERGY_BINS / 2);
        tight.observe(1.0, ENERGY_BINS / 2);
        assert_eq!((wide.low, tight.low), (1, 0));
        assert_eq!(reserve_distance(&wide, &tight), Some(0.9375));
    }

    #[test]
    fn shuffled_reference_distinguishes_a_sort_from_mixed_districts() {
        let sorted: Vec<_> = (0..60).map(|uid| (uid as u64, uid % 2, uid % 2)).collect();
        let mixed: Vec<_> = (0..60)
            .map(|uid| (uid as u64, uid % 2, (uid / 2) % 2))
            .collect();
        let result = spatial_reference(60, sorted.clone()).unwrap();
        assert!((result.observed_bits - 1.0).abs() < 1e-12);
        assert!(result.shuffled_median_bits < 0.1);
        assert!(result.shuffled_p10_bits <= result.shuffled_median_bits);
        assert!(result.shuffled_median_bits <= result.shuffled_p90_bits);
        assert!(result.shuffled_p90_bits <= result.scale_max_bits);
        assert_eq!(result.as_high_or_higher, 0);
        assert_eq!(result.shuffles, SHUFFLES);
        assert_eq!(
            result.shuffled_median_bits.to_bits(),
            spatial_reference(60, sorted)
                .unwrap()
                .shuffled_median_bits
                .to_bits()
        );
        let mixed = spatial_reference(60, mixed).unwrap();
        assert!(mixed.observed_bits.abs() < 1e-12);
        assert_eq!(mixed.as_high_or_higher, mixed.shuffles);
        assert!(spatial_reference(11, vec![(0, 0, 0); 11]).is_none());
        assert!(spatial_reference(20, vec![(0, 0, 0); 20]).is_none());
    }

    #[test]
    fn spatial_sample_is_bounded_and_stable_across_census_order() {
        let observe = |order: &mut dyn Iterator<Item = usize>| {
            let mut state = AnalysisAccumulator::default();
            for index in order {
                let agent = scriptbots_core::DynamicAgentSnapshot {
                    id: index as u64,
                    uid: scriptbots_core::AgentUid(index as u64),
                    position: [0.0, 0.0],
                    velocity: [0.0, 0.0],
                    heading: 0.0,
                    health: 1.0,
                    energy: 0.25,
                    color: [0.0; 3],
                    spike_length: 0.0,
                    boost: false,
                    age: 0,
                    generation: scriptbots_core::Generation(0),
                    herbivore_tendency: if index % 2 == 0 { 0.1 } else { 0.9 },
                    brain_key: None,
                };
                state.observe(
                    &agent,
                    diet_index(agent.herbivore_tendency),
                    0,
                    Some(index % 2),
                );
            }
            (
                state.spatial.into_sorted_vec(),
                state.reserves.count,
                state.reserves.low,
            )
        };
        let forward = observe(&mut (0..2048));
        let backward = observe(&mut (0..2048).rev());
        assert_eq!(forward, backward);
        assert_eq!(forward.0.len(), SPATIAL_SAMPLE_LIMIT);
        assert_eq!((forward.1, forward.2), (2048, 2048));
    }

    #[test]
    fn sparse_districts_pull_toward_the_world_rate_and_empty_districts_stay_empty() {
        let mut census = AnalysisAccumulator::default();
        census.districts[0].count = 1;
        census.districts[0].low = 1;
        census.districts[1].count = 3;
        let result = census.finish(&[], 0);
        assert_eq!(result.positioned_low_share, Some(0.25));
        assert_eq!(result.districts[0].estimated_low_share, Some(0.4));
        assert_eq!(result.districts[2].estimated_low_share, None);
    }

    #[test]
    fn compares_entire_adjacent_windows_and_refuses_stale_or_gapped_ticks() {
        let mut samples = (0..=32)
            .map(|tick| TickSummary {
                tick: Tick(tick),
                agent_count: 100,
                births: 0,
                deaths: if tick > 16 { 4 } else { 0 },
                total_energy: 0.0,
                average_energy: if tick > 16 { 0.5 } else { 1.0 },
                average_health: 1.0,
                max_age: 0,
                spike_hits: 0,
            })
            .collect::<Vec<_>>();
        let report = compare_windows(&samples, 32).unwrap();
        assert_eq!(
            (report.first_tick, report.split_tick, report.last_tick),
            (1, 16, 32)
        );
        assert_eq!(report.ticks_per_window, 16);
        let metric = |name| {
            report
                .metrics
                .iter()
                .find(|entry| entry.metric == name)
                .unwrap()
        };
        assert_eq!(metric("death_rate").recent_median, 4.0);
        assert_eq!(metric("death_rate").recent_superiority, 1.0);
        assert_eq!(metric("energy").recent_superiority, 0.0);
        assert_eq!(metric("health").recent_superiority, 0.5);
        assert!(compare_windows(&samples[1..], 32).is_none());
        assert!(compare_windows(&samples, 33).is_none());
        samples[10].tick = Tick(9);
        assert!(compare_windows(&samples, 32).is_none());
    }
}
