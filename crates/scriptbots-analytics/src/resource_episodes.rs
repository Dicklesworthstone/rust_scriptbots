//! Detect observed drawdowns and recoveries in a single island's recorded food supply.
use std::fmt::Write as _;

use serde::Serialize;

use crate::{
    AnalyticsError, ReaderCtx, Report, ReportOutput, ReportParams, base_output,
    report_island_selection,
};

const METRIC: &str = "food.total";
const SAMPLE_LIMIT: usize = 4096;

pub(crate) struct ResourceEpisodes;

#[derive(Clone, Copy, Serialize)]
struct Sample {
    tick: u64,
    value: f64,
}

#[derive(Serialize)]
struct Episode {
    peak: Sample,
    last_before_low: Sample,
    first_low: Sample,
    confirmed_at: Sample,
    trough: Sample,
    recovered_at: Option<Sample>,
}

#[derive(Serialize)]
struct Policy {
    low_fraction: f64,
    recovery_fraction: f64,
    low_samples: usize,
}

impl Policy {
    fn from_params(params: &ReportParams) -> Result<Self, AnalyticsError> {
        let low_fraction = params.get_f64("low_fraction")?.unwrap_or(0.5);
        let recovery_fraction = params.get_f64("recovery_fraction")?.unwrap_or(0.8);
        let low_samples = params.get_usize("low_samples")?.unwrap_or(2);
        if !(0.0 < low_fraction && low_fraction < recovery_fraction && recovery_fraction <= 1.0) {
            return Err(AnalyticsError::BadParam {
                name: "low_fraction/recovery_fraction".to_owned(),
                reason: "expected 0 < low_fraction < recovery_fraction <= 1".to_owned(),
            });
        }
        if !(1..SAMPLE_LIMIT).contains(&low_samples) {
            return Err(AnalyticsError::BadParam {
                name: "low_samples".to_owned(),
                reason: format!("expected 1..{SAMPLE_LIMIT} consecutive observed low samples"),
            });
        }
        Ok(Self {
            low_fraction,
            recovery_fraction,
            low_samples,
        })
    }
}

/// An episode has a fixed pre-collapse peak. Recovery resets the running peak,
/// allowing a later drought to be detected in a world with a different food supply.
fn detect(samples: &[Sample], policy: &Policy) -> Vec<Episode> {
    let Some(mut peak) = samples.first().copied() else {
        return Vec::new();
    };
    let mut episodes = Vec::new();
    let mut active: Option<Episode> = None;
    let mut low_count = 0;
    for (i, &sample) in samples.iter().enumerate().skip(1) {
        if let Some(episode) = active.as_mut() {
            if sample.value < episode.trough.value {
                episode.trough = sample;
            }
            if sample.value >= peak.value * policy.recovery_fraction {
                episode.recovered_at = Some(sample);
                episodes.extend(active.take());
                peak = sample;
            }
            continue;
        }
        if peak.value > 0.0 && sample.value <= peak.value * policy.low_fraction {
            low_count += 1;
            if low_count == policy.low_samples {
                let first = i + 1 - low_count;
                let mut trough = samples[first];
                for &observation in &samples[first..=i] {
                    if observation.value < trough.value {
                        trough = observation;
                    }
                }
                active = Some(Episode {
                    peak,
                    last_before_low: samples[first - 1],
                    first_low: samples[first],
                    confirmed_at: sample,
                    trough,
                    recovered_at: None,
                });
                low_count = 0;
            }
        } else {
            low_count = 0;
            if sample.value >= peak.value {
                peak = sample;
            }
        }
    }
    episodes.extend(active);
    episodes
}

impl Report for ResourceEpisodes {
    fn name(&self) -> &'static str {
        "resource-episodes"
    }
    fn description(&self) -> &'static str {
        "Observed food-supply collapses, troughs and recoveries for one recorded population"
    }
    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&[
            "island_id",
            "low_fraction",
            "recovery_fraction",
            "low_samples",
        ])?;
        let policy = Policy::from_params(params)?;
        let island = report_island_selection(params, "island_id")?;
        let view = cx.reader.select_finished_run(Some(cx.reader.run_id()))?;
        let page = view.named_metric_history(METRIC, island, SAMPLE_LIMIT)?;
        let mut samples = Vec::with_capacity(page.readings.len());
        for row in &page.readings {
            if row.value < 0.0
                || samples
                    .last()
                    .is_some_and(|prev: &Sample| prev.tick >= row.tick)
            {
                return Err(scriptbots_storage::StorageError::InvalidData {
                    context: "resource_episodes.samples",
                    reason: format!(
                        "expected nonnegative food and strictly increasing sample ticks at {}",
                        row.tick
                    ),
                }
                .into());
            }
            samples.push(Sample {
                tick: row.tick,
                value: row.value,
            });
        }
        let episodes = detect(&samples, &policy);
        let status = if samples.len() <= policy.low_samples {
            "insufficient_samples"
        } else {
            match samples.iter().position(|sample| sample.value > 0.0) {
                None => "no_positive_baseline",
                Some(idx) if samples.len() - idx <= policy.low_samples => {
                    "insufficient_samples_after_baseline"
                }
                Some(_) => "assessed",
            }
        };
        let mut md = format!(
            "# Recorded food-supply episodes\n\nRun `{}`, island **{}**. The newest {} observations of `{}` yield {} confirmed episodes. Assessment: `{}`.\n\n",
            page.run_id,
            page.island_id.0,
            samples.len(),
            METRIC,
            episodes.len(),
            status
        );
        let _ = writeln!(
            md,
            "A collapse requires {} consecutive observations at or below {:.1}% of the observed peak. Recovery begins at the first observation reaching {:.1}% of that peak. Changes between observations are unmeasured.\n",
            policy.low_samples,
            100.0 * policy.low_fraction,
            100.0 * policy.recovery_fraction
        );
        if page.truncated {
            md.push_str("Earlier food observations fall outside this window.\n\n");
        }
        for episode in &episodes {
            let recovery = episode.recovered_at.map_or_else(
                || "recovery unobserved".to_owned(),
                |s| format!("recovered at tick {}", s.tick),
            );
            let _ = writeln!(
                md,
                "- Low at tick {} after a peak of {:.3} at tick {}, confirmed at tick {}. Trough {:.3} at tick {}, {}.",
                episode.first_low.tick,
                episode.peak.value,
                episode.peak.tick,
                episode.confirmed_at.tick,
                episode.trough.value,
                episode.trough.tick,
                recovery
            );
        }
        let machine = serde_json::json!({
            "run_id": page.run_id, "island_id": page.island_id.0,
            "manifest_digest": view.run_manifest()?.manifest_digest()?,
            "island_terminal_tick": view.max_tick_for_island(island)?,
            "metric": METRIC, "status": status, "policy": policy, "episodes": episodes,
            "sample_count": samples.len(), "sample_limit": page.row_limit, "older_samples_omitted": page.truncated,
            "first_sample_tick": samples.first().map(|s| s.tick), "last_sample_tick": samples.last().map(|s| s.tick),
            "max_observed_gap_ticks": samples.windows(2).map(|p| p[1].tick - p[0].tick).max(),
        });
        base_output(self.name(), cx, episodes.len(), machine, md)
    }
}
