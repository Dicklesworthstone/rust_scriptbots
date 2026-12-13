//! Pure output attribution (bd-16g.4.3): which named sensor drove which named
//! output, computed from a bounded [`BrainActivations`] snapshot.
//!
//! The inspector's contract is that an attribution must never claim more than
//! its method can support, so the method is carried in the result and every
//! unsupported topology is an explicit [`AttributionMethod::Unavailable`]
//! rather than a silently empty list that reads as "nothing drives this
//! output".
//!
//! INDEX-SPACE CONVENTION (documented, because every consumer depends on it):
//! connection endpoints index the brain's flat state vector, in which slots
//! `0..INPUT_SIZE` are the sensor inputs (named by
//! [`crate::channels::SENSOR_LAYOUT`]) and the remaining slots are internal
//! nodes. The final activation layer contains that flat state. Output `i`
//! maps to `output_slots[i]`, falling back to node `i` when no slot is supplied.

use crate::channels::{BOOST_THRESHOLD, OutputChannel, SENSOR_LAYOUT};
use crate::{BrainActivations, INPUT_SIZE};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Depth cap for the path-product method. Deep enough to cross the hidden
/// structure of any brain family currently registered, shallow enough that the
/// cost stays bounded per probed agent per frame.
pub const PATH_PRODUCT_DEPTH_CAP: usize = 4;

/// Fixed work ceiling, including nonmatching edges examined during path expansion.
pub const PATH_PRODUCT_EDGE_EXAMINATION_BUDGET: usize = 262_144;
/// Maximum pending path states, independently of the depth and work ceilings.
pub const PATH_PRODUCT_FRONTIER_BUDGET: usize = crate::ACTIVATION_EDGE_BUDGET;
/// Maximum retained unmerged path contributions before attribution is refused.
pub const PATH_PRODUCT_CONTRIBUTION_BUDGET: usize = crate::ACTIVATION_VALUE_BUDGET;

/// How the contributions in an [`OutputExplanation`] were computed — or the
/// honest reason they were not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionMethod {
    /// Signed `weight × activation` summed over direct sensor→output edges.
    OneHopWeightActivation,
    /// Product of edge weights along depth-bounded sensor→output paths.
    PathProduct {
        /// The depth bound actually used.
        depth: usize,
    },
    /// Attribution is impossible here; the reason is explicit.
    Unavailable(AttributionUnavailable),
}

/// Why attribution is unavailable for a snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionUnavailable {
    /// The brain reported no activation layers at all.
    NoActivations,
    /// The brain reported layers but no weighted edges — there is no graph to
    /// attribute over, and an empty top-k here would read as "nothing drives
    /// this output".
    NoConnections,
    /// The agent's brain binding has no runner: the actuator outputs are an
    /// identity copy of sensors `0..OUTPUT_SIZE`, so any "attribution" would be
    /// a fabricated explanation of a passthrough.
    IdentityPassthrough,
    /// The snapshot's topology matches no supported attribution method.
    UnsupportedTopology,
    /// The snapshot topology was truncated by inspection limits; attribution refused.
    TruncatedTopology,
    /// Dynamic self-modifying program; static edge attribution unavailable.
    DynamicSelfModifyingProgram,
    /// Placeholder brain with no model loaded.
    PlaceholderNoModel,
    /// Finite inputs overflowed while computing a contribution or merging paths.
    NumericalOverflow,
    /// Path expansion exceeded its independent fixed work or temporary-storage ceiling.
    WorkLimitExceeded,
}

impl AttributionUnavailable {
    /// Human-facing reason string, suitable for a panel's empty state.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::NoActivations => "brain reported no activation layers",
            Self::NoConnections => {
                "brain reported no weighted connections; there is no graph to attribute over"
            }
            Self::IdentityPassthrough => {
                "unbound brain: outputs are an identity copy of sensors 0..8"
            }
            Self::UnsupportedTopology => "topology not supported by any attribution method",
            Self::TruncatedTopology => {
                "topology truncated by inspection limits; attribution refused"
            }
            Self::DynamicSelfModifyingProgram => {
                "dynamic self-modifying program; static edge attribution unavailable"
            }
            Self::PlaceholderNoModel => "placeholder brain with no model loaded",
            Self::NumericalOverflow => {
                "finite weight/activation arithmetic overflowed; attribution refused"
            }
            Self::WorkLimitExceeded => {
                "path attribution exceeded its fixed work/storage bound; no partial estimate is reported"
            }
        }
    }
}

/// One sensor's contribution to one output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputAttribution {
    /// Sensor slot in the brain's input vector.
    pub input_index: usize,
    /// Canonical sensor name from [`crate::channels::SENSOR_LAYOUT`].
    pub sensor_name: &'static str,
    /// Signed contribution under the stated method.
    pub contribution: f32,
    /// Sum of the weight products over the direct edges or paths in this contribution.
    pub weight: f32,
    /// Sensor activation at capture time.
    pub activation: f32,
}

/// What the actuator actually does with an output, beyond the raw float.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectiveOutput {
    /// The raw value is used directly.
    Continuous(f32),
    /// The value is thresholded into a boolean; the panel must show both,
    /// because `raw 0.49 → OFF` is the whole story of a near-miss.
    Thresholded {
        /// The brain's raw output.
        raw: f32,
        /// The actuator-visible state.
        active: bool,
        /// The threshold applied.
        threshold: f32,
    },
    /// The value is clamped before use.
    Clamped {
        /// The brain's raw output.
        raw: f32,
        /// The value the actuator applies.
        applied: f32,
    },
}

/// The full explanation of one output: its name, its value, the method used,
/// and the top-k sensor contributions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputExplanation {
    /// Actuator slot in the output vector.
    pub output_index: usize,
    /// Canonical actuator name from [`crate::channels::OutputChannel`].
    pub output_name: &'static str,
    /// The brain's raw output value at capture time.
    pub raw_value: f32,
    /// What the actuator does with the raw value.
    pub effective: EffectiveOutput,
    /// How `inputs` was computed — or why it is empty.
    pub method: AttributionMethod,
    /// Top-k sensor contributions, sorted by (`|contribution|` desc,
    /// `input_index` asc) — an explicit total order, so the panel cannot
    /// flicker between frames on ties.
    pub inputs: Vec<InputAttribution>,
    /// Non-finite inputs skipped, or arithmetic overflow that refused the entire attribution.
    pub non_finite_skipped: u32,
}

impl OutputExplanation {
    /// Build the explanation for an unbound (identity-passthrough) agent: no
    /// attribution rows, and the reason stated.
    #[must_use]
    pub fn identity_passthrough(output_index: usize, raw_value: f32) -> Self {
        let channel = OutputChannel::ALL[output_index.min(OutputChannel::ALL.len() - 1)];
        Self {
            output_index,
            output_name: channel.name(),
            raw_value,
            effective: effective_for(channel, raw_value),
            method: AttributionMethod::Unavailable(AttributionUnavailable::IdentityPassthrough),
            inputs: Vec::new(),
            non_finite_skipped: 0,
        }
    }
}

/// Errors the pure function can return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AttributionError {
    /// The requested output index is outside the output vector.
    #[error("output index {output} is out of range for {outputs} outputs")]
    OutputOutOfRange {
        /// Requested index.
        output: usize,
        /// Output vector length.
        outputs: usize,
    },
}

fn effective_for(channel: OutputChannel, raw: f32) -> EffectiveOutput {
    if channel == OutputChannel::Boost {
        EffectiveOutput::Thresholded {
            raw,
            active: raw > BOOST_THRESHOLD,
            threshold: BOOST_THRESHOLD,
        }
    } else {
        EffectiveOutput::Clamped {
            raw,
            applied: raw.clamp(0.0, 1.0),
        }
    }
}

/// Explain every output of one agent: the single helper BOTH inspector panels
/// call (bd-16g.4.3), so the TUI and the GPU lab can never drift into
/// different stories about the same brain.
///
/// Unbound agents get [`AttributionUnavailable::IdentityPassthrough`] rows —
/// their outputs are an identity copy of sensors `0..OUTPUT_SIZE` and any
/// "attribution" would be fabricated. A bound agent without an activation
/// snapshot yields one `Unavailable(NoActivations)` table; with a snapshot,
/// each output goes through [`attribute_output`].
///
/// # Panics
///
/// Never in practice: the internal `expect` is guarded by the `OUTPUT_SIZE`
/// bound on the loop range, and `attribute_output` validates the same bound.
#[must_use]
pub fn explain_outputs(
    outputs: &[f32; crate::OUTPUT_SIZE],
    brain_bound: bool,
    activations: Option<&BrainActivations>,
    k: usize,
) -> Vec<OutputExplanation> {
    if !brain_bound {
        return outputs
            .iter()
            .enumerate()
            .map(|(index, raw)| OutputExplanation::identity_passthrough(index, *raw))
            .collect();
    }
    activations.map_or_else(
        || {
            (0..crate::OUTPUT_SIZE)
                .map(|output| OutputExplanation {
                    output_index: output,
                    output_name: OutputChannel::ALL[output].name(),
                    raw_value: outputs[output],
                    effective: effective_for(OutputChannel::ALL[output], outputs[output]),
                    method: AttributionMethod::Unavailable(AttributionUnavailable::NoActivations),
                    inputs: Vec::new(),
                    non_finite_skipped: 0,
                })
                .collect()
        },
        |act| {
            (0..crate::OUTPUT_SIZE)
                .map(|output| {
                    let mut exp = attribute_output(act, output, k)
                        .expect("output index bounded by OUTPUT_SIZE");
                    exp.raw_value = outputs[output];
                    exp.effective = effective_for(OutputChannel::ALL[output], outputs[output]);
                    exp
                })
                .collect()
        },
    )
}

fn collect_one_hop_attributions(
    act: &BrainActivations,
    target_node: usize,
) -> Result<(Vec<InputAttribution>, u32), u32> {
    let mut non_finite_skipped = 0_u32;
    let final_layer = act.layers.last().expect("non-empty layers checked above");
    let mut one_hop: Vec<InputAttribution> = Vec::new();
    for edge in &act.connections {
        if edge.to != target_node || edge.from >= INPUT_SIZE {
            continue;
        }
        if !edge.weight.is_finite() {
            non_finite_skipped += 1;
            continue;
        }
        let Some(&activation) = final_layer.values.get(edge.from) else {
            non_finite_skipped += 1;
            continue;
        };
        if !activation.is_finite() {
            non_finite_skipped += 1;
            continue;
        }
        let contribution = edge.weight * activation;
        if !contribution.is_finite() {
            return Err(non_finite_skipped.saturating_add(1));
        }
        one_hop.push(InputAttribution {
            input_index: edge.from,
            sensor_name: SENSOR_LAYOUT[edge.from].name,
            contribution,
            weight: edge.weight,
            activation,
        });
    }

    let merged = merge_sensor_paths(one_hop).ok_or_else(|| non_finite_skipped.saturating_add(1))?;
    Ok((merged, non_finite_skipped))
}

fn merge_sensor_paths(paths: Vec<InputAttribution>) -> Option<Vec<InputAttribution>> {
    let mut merged: Vec<InputAttribution> = Vec::new();
    for path in paths {
        if let Some(entry) = merged
            .iter_mut()
            .find(|e| e.input_index == path.input_index)
        {
            let contribution = entry.contribution + path.contribution;
            let weight = entry.weight + path.weight;
            if !contribution.is_finite() || !weight.is_finite() {
                return None;
            }
            entry.contribution = contribution;
            entry.weight = weight;
        } else {
            merged.push(path);
        }
    }
    Some(merged)
}

/// Attribute one output of a captured brain to its driving sensors.
///
/// Pure and deterministic. Runs on demand for the probed agent.
///
/// # Errors
///
/// Returns [`AttributionError::OutputOutOfRange`] when `output` is not a valid actuator slot.
///
/// # Panics
///
/// Never in practice: the internal `expect` fires only if the layers vector is
/// empty, a case this function handles before reaching it.
pub fn attribute_output(
    act: &BrainActivations,
    output: usize,
    k: usize,
) -> Result<OutputExplanation, AttributionError> {
    if output >= crate::OUTPUT_SIZE {
        return Err(AttributionError::OutputOutOfRange {
            output,
            outputs: crate::OUTPUT_SIZE,
        });
    }
    let channel = OutputChannel::ALL[output];
    let raw_value = raw_output_value(act, output);
    let effective = effective_for(channel, raw_value);
    let unavailable = |reason: AttributionUnavailable, non_finite_skipped| OutputExplanation {
        output_index: output,
        output_name: channel.name(),
        raw_value,
        effective,
        method: AttributionMethod::Unavailable(reason),
        inputs: Vec::new(),
        non_finite_skipped,
    };

    if act.truncated {
        return Ok(unavailable(AttributionUnavailable::TruncatedTopology, 0));
    }
    if act.layers.is_empty() {
        return Ok(unavailable(AttributionUnavailable::NoActivations, 0));
    }
    if act.connections.is_empty() {
        return Ok(unavailable(AttributionUnavailable::NoConnections, 0));
    }

    let target_node = act.output_slots.get(output).copied().unwrap_or(output);

    let has_internal_edges = act
        .connections
        .iter()
        .any(|edge| edge.to == target_node && edge.from >= INPUT_SIZE);
    let (method, result) = if has_internal_edges {
        (
            AttributionMethod::PathProduct {
                depth: PATH_PRODUCT_DEPTH_CAP,
            },
            path_product(act, target_node, PATH_PRODUCT_DEPTH_CAP),
        )
    } else {
        (
            AttributionMethod::OneHopWeightActivation,
            collect_one_hop_attributions(act, target_node)
                .map_err(PathProductFailure::NumericalOverflow),
        )
    };
    let (mut inputs, non_finite_skipped) = match result {
        Ok(collected) => collected,
        Err(PathProductFailure::NumericalOverflow(skipped)) => {
            return Ok(unavailable(
                AttributionUnavailable::NumericalOverflow,
                skipped,
            ));
        }
        Err(PathProductFailure::WorkLimitExceeded {
            edge_examinations,
            pending,
            contributions,
            skipped,
        }) => {
            debug_assert!(edge_examinations <= PATH_PRODUCT_EDGE_EXAMINATION_BUDGET);
            debug_assert!(pending <= PATH_PRODUCT_FRONTIER_BUDGET);
            debug_assert!(contributions <= PATH_PRODUCT_CONTRIBUTION_BUDGET);
            return Ok(unavailable(
                AttributionUnavailable::WorkLimitExceeded,
                skipped,
            ));
        }
    };
    if inputs.is_empty() {
        return Ok(unavailable(
            AttributionUnavailable::UnsupportedTopology,
            non_finite_skipped,
        ));
    }

    // Explicit total order: |contribution| descending, input_index ascending.
    // total_cmp keeps NaN out of the comparison path (NaN was filtered above).
    inputs.sort_by(|left, right| {
        right
            .contribution
            .abs()
            .total_cmp(&left.contribution.abs())
            .then(left.input_index.cmp(&right.input_index))
    });
    inputs.truncate(k);

    Ok(OutputExplanation {
        output_index: output,
        output_name: channel.name(),
        raw_value,
        effective,
        method,
        inputs,
        non_finite_skipped,
    })
}

/// The output's raw value: node `target_node` of the final layer, or 0.0 when the
/// snapshot carries no such slot (the Unavailable paths still owe the panel a
/// value to display; runtime.outputs is the authoritative source at the
/// surface).
fn raw_output_value(act: &BrainActivations, output: usize) -> f32 {
    let target_node = act.output_slots.get(output).copied().unwrap_or(output);
    act.layers
        .last()
        .and_then(|layer| layer.values.get(target_node))
        .copied()
        .unwrap_or(0.0)
}

/// Depth-bounded backwards expansion from the output node to sensor sources,
/// accumulating the product of edge weights along each path. Cycles are cut
/// by the depth bound; independent work and temporary-storage caps refuse the
/// entire explanation before a dense cyclic graph can hold the science owner.
#[derive(Debug, PartialEq, Eq)]
enum PathProductFailure {
    NumericalOverflow(u32),
    WorkLimitExceeded {
        edge_examinations: usize,
        pending: usize,
        contributions: usize,
        skipped: u32,
    },
}

fn path_product(
    act: &BrainActivations,
    output: usize,
    depth_cap: usize,
) -> Result<(Vec<InputAttribution>, u32), PathProductFailure> {
    let final_layer = act.layers.last().expect("non-empty layers checked above");
    let mut skipped = 0_u32;
    // Frontier of (node, accumulated weight product, depth).
    let mut frontier: Vec<(usize, f32, usize)> = vec![(output, 1.0, 0)];
    let mut out: Vec<InputAttribution> = Vec::new();
    let mut edge_examinations = 0;
    while let Some((node, product, depth)) = frontier.pop() {
        if depth >= depth_cap {
            continue;
        }
        for edge in &act.connections {
            if edge_examinations == PATH_PRODUCT_EDGE_EXAMINATION_BUDGET {
                return Err(PathProductFailure::WorkLimitExceeded {
                    edge_examinations,
                    pending: frontier.len(),
                    contributions: out.len(),
                    skipped,
                });
            }
            edge_examinations += 1;
            if edge.to != node {
                continue;
            }
            if !edge.weight.is_finite() {
                skipped += 1;
                continue;
            }
            let next_product = product * edge.weight;
            if !next_product.is_finite() {
                return Err(PathProductFailure::NumericalOverflow(
                    skipped.saturating_add(1),
                ));
            }
            if edge.from < INPUT_SIZE {
                let Some(activation) = final_layer.values.get(edge.from).copied() else {
                    skipped += 1;
                    continue;
                };
                if !activation.is_finite() {
                    skipped += 1;
                    continue;
                }
                let contribution = next_product * activation;
                if !contribution.is_finite() {
                    return Err(PathProductFailure::NumericalOverflow(
                        skipped.saturating_add(1),
                    ));
                }
                if out.len() == PATH_PRODUCT_CONTRIBUTION_BUDGET {
                    return Err(PathProductFailure::WorkLimitExceeded {
                        edge_examinations,
                        pending: frontier.len(),
                        contributions: out.len(),
                        skipped,
                    });
                }
                out.push(InputAttribution {
                    input_index: edge.from,
                    sensor_name: SENSOR_LAYOUT[edge.from].name,
                    contribution,
                    weight: next_product,
                    activation,
                });
            } else {
                if frontier.len() == PATH_PRODUCT_FRONTIER_BUDGET {
                    return Err(PathProductFailure::WorkLimitExceeded {
                        edge_examinations,
                        pending: frontier.len(),
                        contributions: out.len(),
                        skipped,
                    });
                }
                frontier.push((edge.from, next_product, depth + 1));
            }
        }
    }
    let merged = merge_sensor_paths(out)
        .ok_or_else(|| PathProductFailure::NumericalOverflow(skipped.saturating_add(1)))?;
    Ok((merged, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ActivationEdge, ActivationLayer};

    fn fixture_layer(values: &[f32]) -> ActivationLayer {
        ActivationLayer {
            name: "state".to_owned(),
            width: values.len(),
            height: 1,
            values: values.to_vec(),
        }
    }

    fn fixture(layers: Vec<ActivationLayer>, connections: Vec<ActivationEdge>) -> BrainActivations {
        BrainActivations {
            layers,
            connections,
            output_slots: Vec::new(),
            truncated: false,
        }
    }

    fn edge(from: usize, to: usize, weight: f32) -> ActivationEdge {
        ActivationEdge { from, to, weight }
    }

    #[test]
    fn dense_cyclic_attribution_stops_at_observed_work_and_storage_bounds() {
        let values = vec![0.5; INPUT_SIZE + 16];
        let mut dense = Vec::new();
        for target in INPUT_SIZE..INPUT_SIZE + 16 {
            dense.push(edge(target, 0, 1.0));
            dense.push(edge(4, target, 1.0));
            for source in INPUT_SIZE..INPUT_SIZE + 16 {
                dense.push(edge(source, target, 1.0));
            }
        }
        let mut pending = vec![edge(INPUT_SIZE, 0, 1.0)];
        pending
            .extend((1..crate::ACTIVATION_EDGE_BUDGET).map(|_| edge(INPUT_SIZE, INPUT_SIZE, 1.0)));
        let mut retained = vec![edge(INPUT_SIZE, 0, 1.0); 256];
        retained.extend((0..256).map(|_| edge(4, INPUT_SIZE, 1.0)));
        for (name, edges) in [
            ("edge work", dense),
            ("pending paths", pending),
            ("retained rows", retained),
        ] {
            assert!(
                edges.len() <= crate::ACTIVATION_EDGE_BUDGET,
                "{name}: the adversary fits the actual graph contract"
            );
            let activity = fixture(vec![fixture_layer(&values)], edges);
            let before = activity.clone();
            let Err(PathProductFailure::WorkLimitExceeded {
                edge_examinations,
                pending,
                contributions,
                ..
            }) = path_product(&activity, 0, PATH_PRODUCT_DEPTH_CAP)
            else {
                panic!("{name}: bounded refusal required");
            };
            assert!(edge_examinations <= PATH_PRODUCT_EDGE_EXAMINATION_BUDGET);
            assert!(pending <= PATH_PRODUCT_FRONTIER_BUDGET);
            assert!(contributions <= PATH_PRODUCT_CONTRIBUTION_BUDGET);
            match name {
                "edge work" => assert_eq!(edge_examinations, PATH_PRODUCT_EDGE_EXAMINATION_BUDGET),
                "pending paths" => assert_eq!(pending, PATH_PRODUCT_FRONTIER_BUDGET),
                "retained rows" => assert_eq!(contributions, PATH_PRODUCT_CONTRIBUTION_BUDGET),
                _ => unreachable!(),
            }
            let explanation = attribute_output(&activity, 0, 3).unwrap();
            assert_eq!(
                explanation.method,
                AttributionMethod::Unavailable(AttributionUnavailable::WorkLimitExceeded),
                "{name}"
            );
            assert_eq!(explanation.inputs, [] as [InputAttribution; 0]);
            assert_eq!(activity, before);
        }
    }

    #[test]
    fn finite_arithmetic_overflow_refuses_one_output_without_losing_activity_or_other_outputs() {
        let large = f32::MAX;
        let cases = [
            ("direct product", 2.0, vec![edge(4, 0, large)]),
            (
                "direct sum",
                1.0,
                vec![edge(4, 0, large * 0.6), edge(4, 0, large * 0.6)],
            ),
            (
                "merged weight",
                0.0,
                vec![edge(4, 0, large), edge(4, 0, large)],
            ),
            (
                "path product",
                0.25,
                vec![edge(4, 25, 2.0), edge(25, 0, large)],
            ),
            (
                "path contribution",
                2.0,
                vec![edge(4, 25, 1.0), edge(25, 0, large)],
            ),
            (
                "merged paths",
                1.0,
                vec![
                    edge(4, 25, large * 0.6),
                    edge(4, 26, large * 0.6),
                    edge(25, 0, 1.0),
                    edge(26, 0, 1.0),
                ],
            ),
        ];
        for (name, input, mut edges) in cases {
            let mut values = vec![0.0; INPUT_SIZE + 16];
            values[4] = input;
            values[5] = 0.25;
            edges.push(edge(5, 1, 2.0));
            let activity = fixture(vec![fixture_layer(&values)], edges);
            let before = activity.clone();
            let outputs = explain_outputs(&[0.25; crate::OUTPUT_SIZE], true, Some(&activity), 3);
            assert_eq!(
                outputs[0].method,
                AttributionMethod::Unavailable(AttributionUnavailable::NumericalOverflow),
                "{name}"
            );
            assert!(
                outputs[0].inputs.is_empty(),
                "{name}: no partial explanation may survive overflow"
            );
            assert!(outputs[0].non_finite_skipped > 0, "{name}");
            assert_eq!(outputs[0].raw_value, 0.25);
            assert_eq!(
                outputs[1].method,
                AttributionMethod::OneHopWeightActivation,
                "{name}"
            );
            assert_eq!(outputs[1].inputs[0].contribution, 0.5, "{name}");
            assert_eq!(
                activity, before,
                "{name}: activity remains available and unchanged"
            );
            let encoded = serde_json::to_value(&outputs).unwrap();
            assert_eq!(encoded[0]["method"]["unavailable"], "numerical_overflow");
            assert_eq!(encoded[0]["inputs"], serde_json::json!([]));
            assert!(
                outputs
                    .iter()
                    .flat_map(|output| &output.inputs)
                    .all(|input| input.contribution.is_finite() && input.weight.is_finite())
            );
        }
    }

    #[test]
    fn one_hop_top_k_is_exact_in_set_and_order_with_tie_break() {
        // Wheel-left (output 0) is driven by eye0_red (weight 2.0, act 0.5),
        // blood (weight -4.0, act 0.25), and food (weight 1.0, act 1.0):
        // contributions 1.0, -1.0, 1.0 — a deliberate three-way |contribution|
        // tie that the input_index tie-break must resolve deterministically.
        let mut values = vec![0.0_f32; INPUT_SIZE + 16];
        values[1] = 0.5; // eye0_red
        values[4] = 1.0; // food
        values[19] = 0.25; // blood
        let act = fixture(
            vec![fixture_layer(&values)],
            vec![edge(19, 0, -4.0), edge(4, 0, 1.0), edge(1, 0, 2.0)],
        );
        let explanation = attribute_output(&act, 0, 3).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::OneHopWeightActivation
        );
        let indices: Vec<usize> = explanation.inputs.iter().map(|i| i.input_index).collect();
        assert_eq!(
            indices,
            vec![1, 4, 19],
            "tied |contribution| must resolve by input_index ascending"
        );
        assert_eq!(explanation.inputs[0].sensor_name, "eye0_red");
        assert_eq!(explanation.inputs[2].sensor_name, "blood");
        // k truncates after the total order is fixed.
        let top1 = attribute_output(&act, 0, 1).expect("attribution");
        assert_eq!(top1.inputs.len(), 1);
        assert_eq!(top1.inputs[0].input_index, 1);
        assert_eq!(explanation.output_name, "wheel_left");
    }

    #[test]
    fn boost_explanation_shows_raw_and_thresholded_state() {
        let mut values = vec![0.0_f32; INPUT_SIZE + 16];
        values[OutputChannel::Boost.index()] = 0.49;
        let act = fixture(vec![fixture_layer(&values)], vec![edge(4, 6, 1.0)]);
        let explanation =
            attribute_output(&act, OutputChannel::Boost.index(), 1).expect("attribution");
        assert_eq!(explanation.output_name, "boost");
        assert_eq!(
            explanation.effective,
            EffectiveOutput::Thresholded {
                raw: 0.49,
                active: false,
                threshold: BOOST_THRESHOLD,
            },
            "raw 0.49 -> boost OFF is the whole story of a near-miss"
        );
        assert_eq!(explanation.output_index, 6);
    }

    #[test]
    fn no_activations_and_no_connections_are_distinct_honest_reasons() {
        let empty = fixture(Vec::new(), Vec::new());
        let no_act = attribute_output(&empty, 0, 3).expect("no-activations explanation");
        assert_eq!(
            no_act.method,
            AttributionMethod::Unavailable(AttributionUnavailable::NoActivations)
        );
        assert_eq!(no_act.inputs, Vec::<InputAttribution>::new());

        let layers_only = fixture(vec![fixture_layer(&[0.0; INPUT_SIZE + 16])], Vec::new());
        let no_conn = attribute_output(&layers_only, 0, 3).expect("no-connections explanation");
        assert_eq!(
            no_conn.method,
            AttributionMethod::Unavailable(AttributionUnavailable::NoConnections),
            "an empty top-k here would read as 'nothing drives this output'"
        );
        assert_eq!(no_conn.inputs, Vec::<InputAttribution>::new());
    }

    #[test]
    fn non_finite_weights_and_activations_are_excluded_and_counted() {
        let mut values = vec![0.0_f32; INPUT_SIZE + 16];
        values[1] = f32::NAN;
        values[4] = f32::INFINITY;
        values[9] = 0.5; // sound
        let act = fixture(
            vec![fixture_layer(&values)],
            vec![
                edge(1, 0, 1.0),
                edge(4, 0, 1.0),
                edge(9, 0, f32::NAN),
                edge(9, 0, 2.0),
            ],
        );
        let explanation = attribute_output(&act, 0, 4).expect("attribution");
        assert_eq!(
            explanation.non_finite_skipped, 3,
            "NaN activation, +inf activation, and NaN weight are all excluded"
        );
        let indices: Vec<usize> = explanation.inputs.iter().map(|i| i.input_index).collect();
        assert_eq!(indices, vec![9], "only the finite sensor survives");
        assert!(
            explanation
                .inputs
                .iter()
                .all(|i| i.contribution.is_finite()),
            "no NaN may poison a displayed contribution"
        );
    }

    #[test]
    fn path_product_crosses_one_internal_hop() {
        // Output 0 has no direct sensor edge; node N (index INPUT_SIZE+3) links
        // sensors eye0_density (w 2.0) and sound (w -1.0) to the output (w 0.5).
        let mut values = vec![0.0_f32; INPUT_SIZE + 16];
        values[0] = 0.25; // eye0_density
        values[9] = 0.5; // sound
        let internal = INPUT_SIZE + 3;
        let act = fixture(
            vec![fixture_layer(&values)],
            vec![
                edge(0, internal, 2.0),
                edge(9, internal, -1.0),
                edge(internal, 0, 0.5),
            ],
        );
        let explanation = attribute_output(&act, 0, 4).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::PathProduct {
                depth: PATH_PRODUCT_DEPTH_CAP
            }
        );
        let by_index: std::collections::HashMap<usize, f32> = explanation
            .inputs
            .iter()
            .map(|i| (i.input_index, i.contribution))
            .collect();
        assert_eq!(by_index.len(), 2);
        assert!(
            (by_index[&0] - 0.25).abs() < f32::EPSILON,
            "2.0*0.5*0.25 = 0.25"
        );
        assert!(
            (by_index[&9] + 0.25).abs() < f32::EPSILON,
            "-1.0*0.5*0.5 = -0.25"
        );
    }

    #[test]
    fn mixed_paths_sum_sensor_weights_and_count_skipped_edges_once() {
        let mut values = [0.0; INPUT_SIZE + 3];
        values[1] = 0.5;
        let output = INPUT_SIZE + 1;
        let internal = INPUT_SIZE + 2;
        let mut act = fixture(
            vec![fixture_layer(&values)],
            vec![
                edge(1, output, 2.0),
                edge(4, output, f32::NAN),
                edge(1, internal, -3.0),
                edge(internal, output, 0.5),
            ],
        );
        act.output_slots = vec![output];

        let explanation = attribute_output(&act, 0, 4).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::PathProduct {
                depth: PATH_PRODUCT_DEPTH_CAP
            }
        );
        assert_eq!(explanation.inputs.len(), 1);
        let input = &explanation.inputs[0];
        assert_eq!(input.input_index, 1);
        assert!((input.weight - 0.5).abs() < f32::EPSILON);
        assert!((input.contribution - 0.25).abs() < f32::EPSILON);
        assert_eq!(explanation.non_finite_skipped, 1);
    }

    #[test]
    fn attribution_reports_skipped_values_when_no_sensor_survives() {
        let act = fixture(
            vec![fixture_layer(&[0.5; INPUT_SIZE + 1])],
            vec![edge(1, 0, f32::NAN)],
        );
        let explanation = attribute_output(&act, 0, 4).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::Unavailable(AttributionUnavailable::UnsupportedTopology)
        );
        assert_eq!(explanation.non_finite_skipped, 1);
        assert_eq!(explanation.inputs, [] as [InputAttribution; 0]);
    }

    #[test]
    fn unsupported_topology_is_named_not_silent() {
        // Edges exist but none touch output 3: the panel must say the topology
        // is unsupported, not "nothing drives this output".
        let act = fixture(
            vec![fixture_layer(&[0.5; INPUT_SIZE + 16])],
            vec![edge(0, 1, 1.0)],
        );
        let explanation = attribute_output(&act, 3, 3).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::Unavailable(AttributionUnavailable::UnsupportedTopology)
        );
        assert_eq!(explanation.inputs, Vec::<InputAttribution>::new());
    }

    #[test]
    fn out_of_range_output_is_a_typed_error() {
        let act = fixture(
            vec![fixture_layer(&[0.0; INPUT_SIZE + 16])],
            vec![edge(0, 0, 1.0)],
        );
        assert_eq!(
            attribute_output(&act, crate::OUTPUT_SIZE, 3),
            Err(AttributionError::OutputOutOfRange {
                output: crate::OUTPUT_SIZE,
                outputs: crate::OUTPUT_SIZE,
            })
        );
    }

    #[test]
    // Test-only value synthesis: index-derived f32 fixtures, not simulation
    // math; the precision of the fixture values is irrelevant to the assertion.
    #[allow(clippy::cast_precision_loss)]
    fn attribution_is_deterministic_for_all_outputs() {
        let mut values = vec![0.0_f32; INPUT_SIZE + 16];
        for (index, value) in values.iter_mut().enumerate() {
            *value = ((index * 37 % 11) as f32) / 10.0;
        }
        let connections: Vec<ActivationEdge> = (0..INPUT_SIZE)
            .flat_map(|from| {
                (0..crate::OUTPUT_SIZE)
                    .map(move |to| edge(from, to, ((from * 13 + to * 7) % 9) as f32 / 4.0 - 1.0))
            })
            .collect();
        let act = fixture(vec![fixture_layer(&values)], connections);
        let first: Vec<OutputExplanation> = (0..crate::OUTPUT_SIZE)
            .map(|output| attribute_output(&act, output, 5).expect("attribution"))
            .collect();
        let second: Vec<OutputExplanation> = (0..crate::OUTPUT_SIZE)
            .map(|output| attribute_output(&act, output, 5).expect("attribution"))
            .collect();
        assert_eq!(first, second, "same fixture must explain identically");
    }

    #[test]
    fn identity_passthrough_carries_the_reason_and_no_rows() {
        let explanation = OutputExplanation::identity_passthrough(2, 0.75);
        assert_eq!(
            explanation.method,
            AttributionMethod::Unavailable(AttributionUnavailable::IdentityPassthrough)
        );
        assert_eq!(explanation.inputs, Vec::<InputAttribution>::new());
        assert_ne!(explanation.output_name, "");
        assert!(
            AttributionUnavailable::IdentityPassthrough
                .reason()
                .contains("identity copy")
        );
    }

    #[test]
    fn unbound_agent_outputs_are_an_identity_copy_of_sensors() {
        // THE UNBOUND-BRAIN TRAP (bd-16g.4.3): with no runner, stage_brains calls
        // default_outputs, which copies the first 9 sensors straight into the
        // outputs. Such an agent has perfect-looking "attribution" that means
        // absolutely nothing; the panel must refuse to explain it.
        let mut world = crate::WorldState::new(crate::ScriptBotsConfig {
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            rng_seed: Some(0x00A7_7E57),
            ..crate::ScriptBotsConfig::default()
        })
        .expect("world");
        let agent = world
            .try_spawn_agent(crate::AgentData::default())
            .expect("unbound agent spawn");
        assert!(
            !world
                .agent_runtime(agent)
                .expect("runtime")
                .brain
                .is_bound(),
            "fixture agent must be unbound"
        );
        world.step().expect("one tick");
        let runtime = world.agent_runtime(agent).expect("runtime");
        for index in 0..crate::OUTPUT_SIZE {
            // The identity copy is a BITWISE property, not an approximation.
            assert_eq!(
                runtime.outputs[index].to_bits(),
                runtime.sensors[index].to_bits(),
                "unbound output {index} must be an identity copy of sensor {index}"
            );
        }
        // The panel's response to this agent is the passthrough explanation, not
        // an attribution over the identity mapping.
        let explanation = OutputExplanation::identity_passthrough(0, runtime.outputs[0]);
        assert_eq!(explanation.inputs, Vec::<InputAttribution>::new());
        assert_eq!(
            explanation.method,
            AttributionMethod::Unavailable(AttributionUnavailable::IdentityPassthrough)
        );
    }

    #[test]
    fn channel_names_are_the_centralized_wire_map() {
        // Regression for the historical mislabeling (combat read outputs[3],
        // the GREEN COLOR channel, as if it were boost): the panel's names come
        // from bd-2z0.2.4's centralized map, never a hand-rolled table.
        assert_eq!(OutputChannel::ALL[6].name(), "boost");
        assert_eq!(OutputChannel::ALL[3].name(), "color_green");
        assert_eq!(OutputChannel::ALL[0].name(), "wheel_left");
        assert_eq!(OutputChannel::ALL[8].name(), "give_intent");
    }

    #[test]
    fn output_slots_maps_output_to_arbitrary_neuron() {
        // Test reverse output mapping: output 0 (wheel_left) maps to neuron 199.
        let mut values = vec![0.0_f32; 200];
        values[1] = 0.5; // eye0_red
        values[199] = 0.85; // activation of neuron 199
        let mut output_slots = vec![0; crate::OUTPUT_SIZE];
        output_slots[0] = 199;
        let act = BrainActivations {
            layers: vec![fixture_layer(&values)],
            connections: vec![edge(1, 199, 2.0)],
            output_slots,
            truncated: false,
        };

        let explanation = attribute_output(&act, 0, 3).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::OneHopWeightActivation
        );
        assert_eq!(explanation.raw_value, 0.85);
        assert_eq!(explanation.inputs.len(), 1);
        assert_eq!(explanation.inputs[0].input_index, 1);
        assert_eq!(explanation.inputs[0].contribution, 1.0);
    }

    #[test]
    fn truncated_topology_refuses_partial_attribution() {
        for (layers, connections) in [
            (vec![fixture_layer(&[0.5; 32])], vec![edge(1, 0, 1.0)]),
            (Vec::new(), Vec::new()),
        ] {
            let mut act = fixture(layers, connections);
            act.truncated = true;
            let explanation = attribute_output(&act, 0, 3).expect("attribution");
            assert_eq!(
                explanation.method,
                AttributionMethod::Unavailable(AttributionUnavailable::TruncatedTopology)
            );
            assert_eq!(explanation.inputs, [] as [InputAttribution; 0]);
        }
    }

    #[test]
    fn one_hop_coalesces_duplicate_edges_from_same_sensor() {
        let mut values = vec![0.0_f32; 32];
        values[1] = 0.5; // eye0_red
        let act = fixture(
            vec![fixture_layer(&values)],
            vec![edge(1, 0, 2.0), edge(1, 0, 1.5)],
        );
        let explanation = attribute_output(&act, 0, 3).expect("attribution");
        assert_eq!(
            explanation.method,
            AttributionMethod::OneHopWeightActivation
        );
        assert_eq!(explanation.inputs.len(), 1);
        assert_eq!(explanation.inputs[0].input_index, 1);
        assert_eq!(explanation.inputs[0].weight, 3.5);
        assert_eq!(explanation.inputs[0].contribution, 1.75);
    }
}
