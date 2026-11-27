//! Bounded ecosystem views derived from a single immutable host publication.

use serde::Serialize;

use crate::{ProjectionSourceKey, RenderSnapshot, projection_source_key};

/// Width of the spatial population grid. Rows run from low to high world Y.
pub const MAP_COLUMNS: usize = 20;
/// Height of the spatial population grid.
pub const MAP_ROWS: usize = 12;
/// Maximum number of equally sampled chart buckets.
pub const CHART_BUCKETS: usize = 48;
/// Maximum number of completed tick summaries retained in one report.
pub const MAX_WINDOW: usize = 2048;

/// Aggregated completed samples. Births and deaths include every sampled tick in the bucket.
#[derive(Debug, Serialize)]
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
}

impl Observatory {
    /// Summarize all living creatures and up to `window` completed summaries. This
    /// never reads the owner directly or advances the simulation.
    #[must_use]
    pub fn read(snapshot: &RenderSnapshot, window: usize) -> Self {
        let world = &snapshot.world;
        let population = world.agents.len();
        let [width, height] = [world.world.width, world.world.height];
        let mut diets = [0; 3];
        let mut generations = [0; 5];
        let mut density = vec![0; MAP_COLUMNS * MAP_ROWS];
        let mut unplaced = 0;
        for agent in &world.agents {
            let diet = agent.herbivore_tendency;
            let diet_bin = usize::from(diet >= 1.0 / 3.0) + usize::from(diet > 2.0 / 3.0);
            diets[diet_bin] += 1;
            let generation_bin = match agent.generation.0 {
                0 => 0,
                1 => 1,
                2..=3 => 2,
                4..=7 => 3,
                _ => 4,
            };
            generations[generation_bin] += 1;
            let [x, y] = agent.position;
            match (
                map_index(x, width, MAP_COLUMNS),
                map_index(y, height, MAP_ROWS),
            ) {
                (Some(column), Some(row)) => density[row * MAP_COLUMNS + column] += 1,
                _ => unplaced += 1,
            }
        }
        let history_count = snapshot.summary_history.len().min(window.min(MAX_WINDOW));
        let history = &snapshot.summary_history[snapshot.summary_history.len() - history_count..];
        let bucket_count = history.len().min(CHART_BUCKETS);
        let trend = (0..bucket_count)
            .map(|bucket| {
                let entries = &history[bucket * history.len() / bucket_count
                    ..(bucket + 1) * history.len() / bucket_count];
                let last = &entries[entries.len() - 1];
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
                    births: entries.iter().map(|entry| entry.births).sum(),
                    deaths: entries.iter().map(|entry| entry.deaths).sum(),
                    mean_health: (last.agent_count > 0).then_some(last.average_health),
                    mean_energy: (last.agent_count > 0).then_some(last.average_energy),
                }
            })
            .collect();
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
            trend,
            pulse_samples,
            pulses,
        }
    }
}

fn map_index(position: f32, extent: u32, bins: usize) -> Option<usize> {
    if !position.is_finite() || extent == 0 || !(0.0..=extent as f32).contains(&position) {
        return None;
    }
    Some(((position * bins as f32 / extent as f32) as usize).min(bins - 1))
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
    if population_change >= 3 && population_change as f64 >= first.agent_count as f64 * 0.25 {
        pulses.push(Pulse {
            kind: if last.agent_count > first.agent_count {
                "population_growth"
            } else {
                "population_decline"
            },
            from_tick: first.tick.0,
            through_tick: last.tick.0,
            baseline: first.agent_count as f64,
            observed: last.agent_count as f64,
        });
    }
    let (baseline, recent) = samples.split_at(WINDOW - RECENT);
    let baseline_deaths = baseline.iter().map(|entry| entry.deaths).sum::<usize>();
    let recent_deaths = recent.iter().map(|entry| entry.deaths).sum::<usize>();
    let baseline_rate = baseline_deaths as f64 / baseline.len() as f64;
    let recent_rate = recent_deaths as f64 / recent.len() as f64;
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
}
