//! Spatial ecosystem aggregates over one immutable publication.

use scriptbots_core::DynamicAgentSnapshot;
use serde::Serialize;

use super::{LOW_HEALTH, LOW_RESERVE, count_f64, map_index};

/// Columns in the ecosystem atlas, ordered by increasing world X.
pub const ATLAS_COLUMNS: usize = ATLAS_GRID[0] as usize;
/// Rows in the ecosystem atlas, ordered by increasing world Y.
pub const ATLAS_ROWS: usize = ATLAS_GRID[1] as usize;
const ATLAS_GRID: [u32; 2] = [10, 5];
const FOOD_SAMPLE_WIDTH: u32 = 120;
const FOOD_SAMPLE_HEIGHT: u32 = 60;

/// Live creatures and local resources in one equal-area region.
#[derive(Debug, Default, Clone, Serialize)]
pub struct AtlasRegion {
    /// Living creatures with valid coordinates inside the region.
    pub population: usize,
    /// Creatures with valid health and energy on the 0–2 scale.
    pub paired: usize,
    /// Paired creatures with health at most 0.50 and reserve at most 0.25.
    pub both_low: usize,
    /// Meat-facing, mixed and plant-facing counts among valid diet observations.
    pub diets: [usize; 3],
    /// Mean health among the paired observations.
    pub health: Option<f64>,
    /// Mean energy among the paired observations.
    pub energy: Option<f64>,
    /// Mean speed in world units per tick among finite velocity observations.
    pub speed: Option<f64>,
    /// Number of finite velocity observations.
    pub speed_samples: usize,
    /// Mean food per sampled grid cell.
    pub food: Option<f64>,
    /// Number of valid food samples.
    pub food_samples: usize,
}

/// A coarse spatial view of the current publication.
#[derive(Debug, Clone, Serialize)]
pub struct EcosystemAtlas {
    /// Grid columns.
    pub columns: usize,
    /// Grid rows.
    pub rows: usize,
    /// Row-major atlas regions.
    pub regions: Vec<AtlasRegion>,
    /// Number of regions with one or more creatures.
    pub occupied: usize,
    /// Sum of positioned creatures across regions.
    pub positioned: usize,
    /// Inverse sum of squared population shares. Equals occupied count if evenly spread.
    pub effective_regions: Option<f64>,
    /// Number of cells in the authoritative food grid.
    pub food_cells: usize,
}

#[derive(Default)]
struct RegionBuilder {
    report: AtlasRegion,
    health: f64,
    energy: f64,
    speed: f64,
    food: f64,
}

#[derive(Default)]
pub(super) struct AtlasBuilder {
    regions: [[RegionBuilder; ATLAS_COLUMNS]; ATLAS_ROWS],
}

impl AtlasBuilder {
    pub(super) fn observe(&mut self, agent: &DynamicAgentSnapshot, world: [u32; 2], diet: usize) {
        let [x, y] = agent.position;
        let Some((column, row)) =
            map_index(x, world[0], ATLAS_COLUMNS).zip(map_index(y, world[1], ATLAS_ROWS))
        else {
            return;
        };
        let region = &mut self.regions[row][column];
        let report = &mut region.report;
        report.population += 1;
        if (0.0..=1.0).contains(&agent.herbivore_tendency) {
            report.diets[diet] += 1;
        }
        if (0.0..=2.0).contains(&agent.health) && (0.0..=2.0).contains(&agent.energy) {
            report.paired += 1;
            report.both_low +=
                usize::from(agent.health <= LOW_HEALTH && agent.energy <= LOW_RESERVE);
            region.health += f64::from(agent.health);
            region.energy += f64::from(agent.energy);
        }
        let [vx, vy] = agent.velocity;
        if vx.is_finite() && vy.is_finite() {
            report.speed_samples += 1;
            region.speed += f64::from(vx).hypot(f64::from(vy));
        }
    }

    /// Reads every cell at default dimensions and a bounded midpoint sample on larger grids.
    pub(super) fn finish(mut self, [width, height]: [u32; 2], food: &[f32]) -> EcosystemAtlas {
        if let Some(count) = (width as usize).checked_mul(height as usize)
            && count == food.len()
            && width > 0
            && height > 0
        {
            let nx = width.min(FOOD_SAMPLE_WIDTH);
            let ny = height.min(FOOD_SAMPLE_HEIGHT);
            for y in 0..ny {
                let iy = midpoint(y, ny, height);
                let row = midpoint(iy, height, ATLAS_GRID[1]);
                for x in 0..nx {
                    let ix = midpoint(x, nx, width);
                    let column = midpoint(ix, width, ATLAS_GRID[0]);
                    let amount = food[iy as usize * width as usize + ix as usize];
                    if amount.is_finite() && amount >= 0.0 {
                        let region = &mut self.regions[row as usize][column as usize];
                        region.food += f64::from(amount);
                        region.report.food_samples += 1;
                    }
                }
            }
        }
        let mut positioned = 0;
        let mut occupied = 0;
        let mut sum_squares = 0.0;
        let regions = self
            .regions
            .into_iter()
            .flatten()
            .map(|region| {
                let mut report = region.report;
                let mean = |sum: f64, count: usize| (count > 0).then(|| sum / count_f64(count));
                report.health = mean(region.health, report.paired);
                report.energy = mean(region.energy, report.paired);
                report.speed = mean(region.speed, report.speed_samples);
                report.food = mean(region.food, report.food_samples);
                positioned += report.population;
                occupied += usize::from(report.population > 0);
                sum_squares += count_f64(report.population).powi(2);
                report
            })
            .collect();
        EcosystemAtlas {
            columns: ATLAS_COLUMNS,
            rows: ATLAS_ROWS,
            regions,
            occupied,
            positioned,
            effective_regions: (positioned > 0)
                .then(|| count_f64(positioned).powi(2) / sum_squares),
            food_cells: food.len(),
        }
    }
}

fn midpoint(index: u32, samples: u32, extent: u32) -> u32 {
    let scaled = (2 * u128::from(index) + 1) * u128::from(extent) / (2 * u128::from(samples));
    // Callers have index < samples, so this stays strictly inside the extent.
    u32::try_from(scaled).expect("midpoint lies within a u32 extent")
}

/// Balance term supported only over a contiguous series with an adjacent baseline.
pub(super) fn other_population_change(
    before: Option<&scriptbots_core::TickSummary>,
    entries: &[scriptbots_core::TickSummary],
    births: usize,
    deaths: usize,
) -> Option<i64> {
    let before = before?;
    let last = entries.last()?;
    if std::iter::once(before)
        .chain(entries)
        .zip(entries)
        .any(|(left, right)| left.tick.0.checked_add(1) != Some(right.tick.0))
    {
        return None;
    }
    let other =
        last.agent_count as i128 - before.agent_count as i128 - births as i128 + deaths as i128;
    i64::try_from(other).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::{AgentUid, Generation, Tick, TickSummary};

    fn agent(x: f32, y: f32) -> DynamicAgentSnapshot {
        DynamicAgentSnapshot {
            id: 1,
            uid: AgentUid(1),
            position: [x, y],
            velocity: [3.0, 4.0],
            heading: 0.0,
            health: 0.5,
            energy: 0.25,
            color: [0.0; 3],
            spike_length: 0.0,
            boost: false,
            age: 0,
            generation: Generation(0),
            herbivore_tendency: 0.6,
            brain_key: None,
        }
    }

    #[test]
    fn food_and_creatures_share_regions_and_missing_values_stay_missing() {
        let mut atlas = AtlasBuilder::default();
        for (x, y) in [(0.0, 0.0), (2.0, 2.0), (100.0, 50.0), (f32::NAN, 1.0)] {
            atlas.observe(&agent(x, y), [100, 50], 1);
        }
        let mut food = [0.0; ATLAS_COLUMNS * ATLAS_ROWS];
        food[0] = 0.5;
        food[1] = f32::NAN;
        let report = atlas.finish(ATLAS_GRID, &food);
        assert_eq!((report.positioned, report.occupied), (3, 2));
        assert_eq!(report.effective_regions, Some(1.8));
        assert_eq!(report.regions[0].diets, [0, 2, 0]);
        assert_eq!(report.regions[0].both_low, 2);
        assert_eq!(report.regions[0].food, Some(0.5));
        assert_eq!(report.regions[0].speed, Some(5.0));
        assert_eq!(report.regions[1].health, None);
        assert_eq!(report.regions[1].food, None);
        assert_eq!(report.regions[49].population, 1);
    }

    #[test]
    fn large_food_grids_keep_a_bounded_sample() {
        let width = 240;
        let height = 120;
        let food = vec![0.25; (width * height) as usize];
        let report = AtlasBuilder::default().finish([width, height], &food);
        assert_eq!(report.food_cells, food.len());
        assert_eq!(
            report
                .regions
                .iter()
                .map(|cell| cell.food_samples)
                .sum::<usize>(),
            7200
        );
        assert!(report.regions.iter().all(|cell| cell.food == Some(0.25)));
    }

    fn cutoff(tick: u64, count: usize) -> TickSummary {
        TickSummary {
            tick: Tick(tick),
            agent_count: count,
            births: 0,
            deaths: 0,
            total_energy: 0.0,
            average_energy: 0.0,
            average_health: 0.0,
            max_age: 0,
            spike_hits: 0,
        }
    }

    #[test]
    fn population_balance_refuses_to_bridge_missing_ticks() {
        let baseline = cutoff(9, 30);
        assert_eq!(
            other_population_change(Some(&baseline), &[cutoff(10, 32), cutoff(11, 36)], 3, 1),
            Some(4)
        );
        assert_eq!(
            other_population_change(Some(&baseline), &[cutoff(10, 32), cutoff(12, 36)], 3, 1),
            None
        );
        assert_eq!(other_population_change(None, &[cutoff(10, 32)], 0, 0), None);
    }
}
