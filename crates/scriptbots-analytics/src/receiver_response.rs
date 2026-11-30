//! Per-receiver communication analysis over a contiguous interval of recorded decisions.
//!
//! Capture with `communication_mi_interval > 0`, persistence enabled, and a
//! `replay_event_tick_cap` large enough to retain the selected receiver. Example:
//! `sb-analyze run.sqlite run receiver-hearing-response --params island_id=0
//! --params agent_uid=42 --params first_tick=1 --params last_tick=3000`.

use crate::{AnalyticsError, ReaderCtx, Report, ReportOutput, ReportParams, base_output};
use scriptbots_core::infotheory::{MiParams, compute_mi, compute_te};
use scriptbots_core::{AgentUid, ReplayEventKind, Tick};
use scriptbots_storage::PersistedReplayEvent;
use std::fmt::Write as _;

pub(crate) struct ReceiverHearingResponse;

// Bound both the number of stored pairs and the cost of resampling.
const MAX_TICKS: u64 = 4_096;

const TIMING: &str = "Pairs use the recorded action tick. Current simulation actions carry their decision tick. Older actions saved without an explicit tick carry the enclosing persistence tick and cannot be distinguished on readback.";

fn required(params: &ReportParams, key: &str) -> Result<u64, AnalyticsError> {
    params
        .get_u64(key)?
        .ok_or_else(|| AnalyticsError::BadParam {
            name: key.to_owned(),
            reason: "required for an explicitly scoped receiver time series".to_owned(),
        })
}

#[derive(Clone, Copy, Default)]
struct Sample {
    hearing: Option<f64>,
    steering: Option<f64>,
}

impl Sample {
    fn observe(&mut self, row: PersistedReplayEvent) -> Result<(), AnalyticsError> {
        let invalid = |detail: &str| {
            AnalyticsError::ReceiverResponse(format!(
                "tick {} sequence {}: {detail}",
                row.tick, row.seq
            ))
        };
        let (slot, value) = match row.event.kind {
            ReplayEventKind::RealizedHearing {
                hearing,
                source_tick,
                observation_tick,
            } => {
                if observation_tick != Tick(row.tick)
                    || source_tick.0.checked_add(1) != Some(row.tick)
                {
                    return Err(invalid(
                        "hearing source and observation ticks do not match the decision boundary",
                    ));
                }
                if !(0.0..=1.0).contains(&hearing) {
                    return Err(invalid("realized hearing outside [0, 1]"));
                }
                (&mut self.hearing, f64::from(hearing))
            }
            ReplayEventKind::Action {
                tick,
                left_wheel,
                right_wheel,
                ..
            } => {
                if tick != Some(Tick(row.tick))
                    || !(0.0..=1.0).contains(&left_wheel)
                    || !(0.0..=1.0).contains(&right_wheel)
                {
                    return Err(invalid(
                        "action tick or wheel output outside the recorded decision domain",
                    ));
                }
                // Signed differential effort in [-1,1], affinely transformed to the
                // estimator's [0,1] bin domain. Straight ahead maps to the midpoint.
                (
                    &mut self.steering,
                    (1.0 + f64::from(right_wheel) - f64::from(left_wheel)) * 0.5,
                )
            }
            _ => return Ok(()),
        };
        if slot.is_some() {
            return Err(invalid(
                "duplicate observation for this receiver and channel",
            ));
        }
        *slot = Some(value);
        Ok(())
    }
}

impl Report for ReceiverHearingResponse {
    fn name(&self) -> &'static str {
        "receiver-hearing-response"
    }

    fn description(&self) -> &'static str {
        "Realized hearing vs wheel steering for one receiver (params: island_id, agent_uid, first_tick, last_tick inclusive)"
    }

    fn run(&self, cx: &ReaderCtx, params: &ReportParams) -> Result<ReportOutput, AnalyticsError> {
        params.validate_keys(&["agent_uid", "island_id", "first_tick", "last_tick"])?;
        let uid = AgentUid(required(params, "agent_uid")?);
        if uid.get() == 0 {
            return Err(AnalyticsError::BadParam {
                name: "agent_uid".into(),
                reason: "must be nonzero".into(),
            });
        }
        let island = u32::try_from(required(params, "island_id")?).map_err(|_| {
            AnalyticsError::BadParam {
                name: "island_id".into(),
                reason: "must fit in u32".into(),
            }
        })?;
        let first = required(params, "first_tick")?;
        let last = required(params, "last_tick")?;
        if first == 0 || last < first || last - first >= MAX_TICKS {
            return Err(AnalyticsError::BadParam {
                name: "first_tick/last_tick".into(),
                reason: format!(
                    "select between 1 and {MAX_TICKS} consecutive decision ticks starting at tick 1 or later"
                ),
            });
        }
        let size = usize::try_from(last - first + 1).expect("window bounded to 4096 ticks");
        let mut samples = vec![Sample::default(); size];
        cx.reader
            .visit_finished_replay_event_range(first, last, 512, 4 * 1024 * 1024, |row| {
                if row.island_id.0 == island && row.event.agent_uid == Some(uid) {
                    let index =
                        usize::try_from(row.tick - first).expect("row lies in bounded query range");
                    samples[index].observe(row)?;
                }
                Ok::<_, AnalyticsError>(())
            })?;
        let hearing_count = samples.iter().filter(|s| s.hearing.is_some()).count();
        let action_count = samples.iter().filter(|s| s.steering.is_some()).count();
        let (hearing, steering): (Vec<_>, Vec<_>) = samples
            .iter()
            .filter_map(|s| s.hearing.zip(s.steering))
            .unzip();
        let paired = hearing.len();
        let estimator = MiParams::default();
        let min_mi = 2 * estimator.bins.pow(2);
        let min_te = 5 * estimator.bins.pow(3) + 1; // N observations yield N-1 triplets.
        let complete = paired == size;
        let mi = (complete && paired >= min_mi)
            .then(|| compute_mi(&hearing, &steering, &estimator))
            .transpose()?;
        let te = (complete && paired >= min_te)
            .then(|| compute_te(&hearing, &steering, &estimator))
            .transpose()?;
        let first_missing_tick = samples
            .iter()
            .position(|s| s.hearing.is_none() || s.steering.is_none())
            .map(|idx| first + u64::try_from(idx).expect("bounded index"));
        let run_id = cx.reader.run_id().to_string();
        let status = if !complete {
            "incomplete_recording"
        } else if mi.is_none() {
            "insufficient_samples"
        } else {
            "estimated"
        };
        let mut md = format!(
            "# Receiver hearing response\n\nRun `{run_id}`, island {island}, agent {uid}, decision ticks {first} through {last}.\n\nPaired {paired}/{size} decisions with realized hearing and wheel outputs. The steering variable is (1 + right wheel − left wheel) / 2.\n"
        );
        if let Some(tick) = first_missing_tick {
            let _ = writeln!(
                md,
                "\nThe first incomplete decision is tick {tick}. Estimates require both channels at every selected tick."
            );
        } else {
            if let Some(estimate) = &mi {
                let _ = writeln!(
                    md,
                    "\nSame-tick mutual information: {:.4} bits (circular-shift p = {:.4}).",
                    estimate.bits_corrected, estimate.p_value
                );
            } else {
                let _ = writeln!(md, "\nMutual information requires {min_mi} paired ticks.");
            }
            if let Some(estimate) = &te {
                let _ = writeln!(
                    md,
                    "\nOne-tick transfer entropy from hearing to subsequent steering, conditional on current steering: {:.4} bits (circular-shift p = {:.4}).",
                    estimate.te_bits, estimate.p_value
                );
            } else {
                let _ = writeln!(
                    md,
                    "\nOne-tick transfer entropy requires {min_te} paired ticks."
                );
            }
        }
        let machine = serde_json::json!({
            "run_id": run_id, "island_id": island, "agent_uid": uid.get().to_string(),
            "first_tick": first, "last_tick_inclusive": last,
            "timing_provenance": TIMING,
            "steering": "(1 + right_wheel - left_wheel) / 2",
            "status": status, "requested_ticks": size, "hearing_count": hearing_count,
            "action_count": action_count, "paired_ticks": paired, "first_missing_tick": first_missing_tick,
            "minimum_mi_ticks": min_mi, "minimum_te_ticks": min_te, "estimator_params": estimator,
            "same_tick_mutual_information": mi, "hearing_to_next_steering_transfer_entropy": te,
        });
        let _ = writeln!(md, "\n{TIMING}");
        base_output(self.name(), cx, paired, machine, md)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::ReplayEvent;
    use scriptbots_core::rng_domains::IslandId;

    fn hearing(source: u64, value: f32) -> PersistedReplayEvent {
        PersistedReplayEvent {
            tick: 2,
            island_id: IslandId(0),
            seq: 0,
            event: ReplayEvent {
                agent_uid: Some(AgentUid(4)),
                position: None,
                counterpart: None,
                counterpart_position: None,
                kind: ReplayEventKind::RealizedHearing {
                    source_tick: Tick(source),
                    observation_tick: Tick(2),
                    hearing: value,
                },
            },
        }
    }

    #[test]
    fn invalid_or_duplicate_hearing_cannot_overwrite_a_sample() {
        let mut sample = Sample::default();
        assert!(sample.observe(hearing(0, 0.5)).is_err());
        assert!(sample.observe(hearing(1, -0.5)).is_err());
        assert!(sample.observe(hearing(1, f32::NAN)).is_err());
        assert_eq!(sample.hearing, None);
        sample.observe(hearing(1, 0.5)).unwrap();
        assert!(sample.observe(hearing(1, 1.0)).is_err());
        assert_eq!(sample.hearing, Some(0.5));
    }
}
