//! Multi-layer perceptron brain mirroring the legacy `ScriptBots` baseline.

use rand::Rng;
use scriptbots_core::{
    BrainAdapterIdentityV1, BrainEnvelopeKind, BrainEvaluator, BrainEvaluatorStateEnvelope,
    BrainFamilyCodec, BrainFamilyId, BrainGenomeEnvelope, BrainGenomeMaterial,
    BrainHeredityCapabilityV1, BrainInspection, BrainInspectionError, BrainInspectionLimits,
    BrainInspectionSnapshot, BrainLocusSchemaIdentityV1, BrainMutationTrialGroupV1,
    BrainProtocolError, MutationRates, OffspringStatePolicy, RandomStream, WorldIoLayout,
    bound_brain_inspection,
};
use serde::{Deserialize, Serialize};
use std::any::Any;

#[cfg(test)]
use scriptbots_core::BrainProvenance;

use scriptbots_core::{
    ActivationEdge, ActivationLayer, BrainActivations, BrainRunner, INPUT_SIZE, OUTPUT_SIZE,
};

use crate::{Brain, BrainKind, into_runner};

const BRAIN_SIZE: usize = 200;
const CONNECTIONS: usize = 4;
const BRAIN_SIZE_WIRE: u16 = 200;
const CONNECTIONS_WIRE: u8 = 4;
const MLP_FAMILY_ID: &str = "mlp-baseline";
// Version 4 admits evolved primary thresholds above one, allowing reproduction to continue
// through the existing mutation kernel instead of rejecting an otherwise valid genome.
const ADAPTER_SEMANTIC_VERSION: u32 = 4;
const ADAPTER_SEMANTIC_DESCRIPTOR: &[u8] = b"scriptbots.mlp-baseline.adapter-semantics.v4";
const GENOME_SCHEMA_VERSION: u32 = 1;
const LOCUS_SCHEMA_SEMANTIC_DESCRIPTOR: &[u8] = b"scriptbots.mlp-baseline.locus-schema.node-ascending:[NodeBias,NodeDamping,NodeGain,connection-ascending:[NodeWeight,NodeKind,NodeTarget]]";
const GENOME_CODEC_VERSION: u16 = 1;
const STATE_SCHEMA_VERSION: u32 = 1;
const STATE_CODEC_VERSION: u16 = 1;
const GENOME_MAGIC: [u8; 4] = *b"MLPG";
const STATE_MAGIC: [u8; 4] = *b"MLPS";
const GENOME_HEADER_BYTES: usize = 12;
const GENOME_NODE_BYTES: usize = CONNECTIONS * 4 + CONNECTIONS * 2 + CONNECTIONS + 3 * 4;
const GENOME_PAYLOAD_BYTES: usize = GENOME_HEADER_BYTES + BRAIN_SIZE * GENOME_NODE_BYTES;
const GENOME_DIGEST_BYTES: usize = blake3::OUT_LEN;
const STATE_HEADER_BYTES: usize = STATE_MAGIC.len() + GENOME_DIGEST_BYTES + 2;
const STATE_NODE_BYTES: usize = 2 * 4;
const STATE_PAYLOAD_BYTES: usize = STATE_HEADER_BYTES + BRAIN_SIZE * STATE_NODE_BYTES;
const INITIAL_DAMPING_MIN: f32 = 0.9;
const INITIAL_DAMPING_MAX: f32 = 1.1;
const MUTATED_DAMPING_MIN: f32 = 0.01;
const MUTATED_DAMPING_MAX: f32 = 1.0;
const ACTIVATION_LAYER_NAME: &str = "mlp.state";
const ACTIVATION_LAYER_WIDTH: usize = 20;
const ACTIVATION_LAYER_HEIGHT: usize = 10;

/// Identifies how a synapse samples its source neuron.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
enum SynapseKind {
    Regular,
    ChangeSensitive,
}

impl SynapseKind {
    fn random(rng: &mut dyn RandomStream) -> Self {
        if rng.random::<f32>() < 0.05 {
            Self::ChangeSensitive
        } else {
            Self::Regular
        }
    }

    const fn flip(self) -> Self {
        match self {
            Self::Regular => Self::ChangeSensitive,
            Self::ChangeSensitive => Self::Regular,
        }
    }
}

/// Immutable parameters describing a node in the MLP network.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct NodeParams {
    weights: [f32; CONNECTIONS],
    targets: [usize; CONNECTIONS],
    kinds: [SynapseKind; CONNECTIONS],
    gain: f32,
    damping: f32,
    bias: f32,
}

impl NodeParams {
    fn random(rng: &mut dyn RandomStream, inputs: usize) -> Self {
        let mut weights = [0.0; CONNECTIONS];
        let mut targets = [0usize; CONNECTIONS];
        let mut kinds = [SynapseKind::Regular; CONNECTIONS];
        // The preserved constructor samples a complete connection before
        // advancing to the next one. Conditional sensor retargeting consumes
        // an extra draw, so field-wise passes would change every subsequent
        // deterministic gene even though the marginal distributions match.
        for connection in 0..CONNECTIONS {
            let value = rng.random_range(-3.0..3.0);
            weights[connection] = if rng.random::<f32>() < 0.5 {
                0.0
            } else {
                value
            };
            targets[connection] = rng.random_range(0..BRAIN_SIZE);
            if rng.random::<f32>() < 0.2 {
                targets[connection] = rng.random_range(0..inputs);
            }
            kinds[connection] = SynapseKind::random(rng);
        }

        // C++ samples kp, gw, bias in precisely this order.
        let damping = rng.random_range(INITIAL_DAMPING_MIN..INITIAL_DAMPING_MAX);
        let gain = rng.random_range(0.0..5.0);
        let bias = rng.random_range(-2.0..2.0);

        Self {
            weights,
            targets,
            kinds,
            gain,
            damping,
            bias,
        }
    }
}

/// Dynamic state for each node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct NodeState {
    output: f32,
    previous_output: f32,
    target: f32,
}

impl Default for NodeState {
    fn default() -> Self {
        Self {
            output: 0.0,
            previous_output: 0.0,
            target: 0.0,
        }
    }
}

/// Baseline `ScriptBots` MLP brain.
///
/// Persistence deliberately goes through [`MlpBrainFamily`]'s bounded, versioned protocol
/// envelopes. Raw serde would bypass topology validation and the binding between a checkpointed
/// evaluator state and the exact genome that produced it.
#[derive(Debug, Clone)]
pub struct MlpBrain {
    nodes: Vec<NodeParams>,
    state: Vec<NodeState>,
}

impl MlpBrain {
    /// Trait identifier for this brain family.
    pub const KIND: &BrainKind = &BrainKind::new("mlp.baseline");

    /// Construct a randomly initialized brain.
    #[must_use]
    pub fn random(rng: &mut dyn RandomStream) -> Self {
        Self::random_with_inputs(rng, INPUT_SIZE)
    }

    fn random_with_inputs(rng: &mut dyn RandomStream, inputs: usize) -> Self {
        let mut nodes = Vec::with_capacity(BRAIN_SIZE);
        for _ in 0..BRAIN_SIZE {
            nodes.push(NodeParams::random(rng, inputs));
        }
        let mut brain = Self {
            nodes,
            state: vec![NodeState::default(); BRAIN_SIZE],
        };
        brain.reset_state();
        brain
    }

    /// Return a boxed brain runner wrapping a randomly initialized MLP.
    #[must_use]
    pub fn runner(rng: &mut dyn RandomStream) -> Box<dyn BrainRunner> {
        into_runner(Self::random(rng))
    }

    fn reset_state(&mut self) {
        for node in &mut self.state {
            *node = NodeState::default();
        }
    }

    fn logistic(value: f32) -> f32 {
        // Keep recurrent activation on the same f32 kernel in native and WASM.
        1.0 / (1.0 + libm::expf(-value))
    }

    fn gaussian(rng: &mut dyn RandomStream) -> f32 {
        // The legacy helper cached a spare Marsaglia-polar deviate in mutable
        // process-global state. Reproducing that would make parallel agent
        // mutation depend on scheduling, so the protocol deliberately uses a
        // stream-local Box-Muller pair and freezes its continuation in tests. The shared sampler
        // uses libm so the pair is identical natively and in the browser
        // (bd-wasm-dwraon-mutation-zfki).
        scriptbots_core::standard_normal(rng)
    }

    // Separate multiply/add rounding is part of the checkpoint continuation contract.
    #[allow(clippy::suboptimal_flops)]
    fn apply_damping(output: f32, target: f32, damping: f32) -> f32 {
        output + (target - output) * damping
    }

    fn mutate_parameters(&mut self, rng: &mut dyn RandomStream, rate: f32, scale: f32) {
        // Preserve randn(0, MR2) exactly: a zero mutation scale consumes the
        // same random draws, while unconstrained fields skip arithmetic that
        // would canonicalize valid `-0.0` bits. Damping still takes the legacy
        // clamp path because initial values up to 1.1 mutate into [0.01, 1.0].
        let sigma = scale;
        let apply_continuous_step = sigma != 0.0;
        for params in &mut self.nodes {
            if rng.random::<f32>() < rate {
                let deviate = Self::gaussian(rng);
                if apply_continuous_step {
                    // Preserve the mutation kernel's separately rounded product and sum.
                    #[allow(clippy::suboptimal_flops)]
                    let bias = params.bias + deviate * sigma;
                    params.bias = bias;
                }
            }
            if rng.random::<f32>() < rate {
                // Clamp the existing separately rounded mutation, without introducing FMA.
                #[allow(clippy::suboptimal_flops)]
                let damping = (params.damping + Self::gaussian(rng) * sigma)
                    .clamp(MUTATED_DAMPING_MIN, MUTATED_DAMPING_MAX);
                params.damping = damping;
            }
            if rng.random::<f32>() < rate {
                let deviate = Self::gaussian(rng);
                if apply_continuous_step {
                    // Preserve genome bits produced by the established mutation kernel.
                    #[allow(clippy::suboptimal_flops)]
                    let gain = (params.gain + deviate * sigma).max(0.0);
                    params.gain = gain;
                }
            }
            if rng.random::<f32>() < rate {
                let idx = rng.random_range(0..CONNECTIONS);
                let deviate = Self::gaussian(rng);
                if apply_continuous_step {
                    // Preserve genome bits produced by the established mutation kernel.
                    #[allow(clippy::suboptimal_flops)]
                    let weight = params.weights[idx] + deviate * sigma;
                    params.weights[idx] = weight;
                }
            }
            if rng.random::<f32>() < rate {
                let idx = rng.random_range(0..CONNECTIONS);
                params.kinds[idx] = params.kinds[idx].flip();
            }
            if rng.random::<f32>() < rate {
                let idx = rng.random_range(0..CONNECTIONS);
                // Legacy retargets uniformly over the whole brain.
                params.targets[idx] = rng.random_range(0..BRAIN_SIZE);
            }
        }
    }

    fn inspect_activations(
        &self,
        limits: BrainInspectionLimits,
        layout: WorldIoLayout,
    ) -> Result<BrainInspectionSnapshot, BrainInspectionError> {
        let source_values = self.state.len();
        let source_edges = (BRAIN_SIZE - layout.inputs) * CONNECTIONS;
        let source_payload_bytes = std::mem::size_of::<ActivationLayer>()
            .saturating_add(ACTIVATION_LAYER_NAME.len())
            .saturating_add(source_values.saturating_mul(std::mem::size_of::<f32>()))
            .saturating_add(source_edges.saturating_mul(std::mem::size_of::<ActivationEdge>()))
            .saturating_add(layout.outputs.saturating_mul(std::mem::size_of::<usize>()));
        let retain_layer = limits.max_layers() >= 1
            && limits.max_name_bytes() >= ACTIVATION_LAYER_NAME.len()
            && limits.max_values() >= source_values
            && limits.max_source_scalars() >= source_values
            && limits.max_payload_bytes() >= source_payload_bytes;

        let activations = if retain_layer {
            let mut values = Vec::with_capacity(source_values);
            values.extend(self.state.iter().map(|node| node.output));
            let layers = vec![ActivationLayer {
                name: ACTIVATION_LAYER_NAME.to_owned(),
                width: ACTIVATION_LAYER_WIDTH,
                height: ACTIVATION_LAYER_HEIGHT,
                values,
            }];
            let mut connections = Vec::with_capacity(source_edges);
            for (idx, params) in self.nodes.iter().enumerate().skip(layout.inputs) {
                for conn in 0..CONNECTIONS {
                    let from = params.targets[conn];
                    let to = idx;
                    let weight = match params.kinds[conn] {
                        SynapseKind::Regular => params.weights[conn] * params.gain,
                        SynapseKind::ChangeSensitive => params.weights[conn] * params.gain * 10.0,
                    };
                    connections.push(ActivationEdge { from, to, weight });
                }
            }
            let output_slots = (0..layout.outputs).map(|o| BRAIN_SIZE - 1 - o).collect();
            BrainActivations {
                layers,
                connections,
                output_slots,
                truncated: false,
            }
        } else {
            BrainActivations {
                layers: Vec::new(),
                connections: Vec::new(),
                output_slots: Vec::new(),
                truncated: true,
            }
        };

        let mut snapshot =
            bound_brain_inspection(Self::KIND.as_str(), activations, source_values, limits)?;
        snapshot.build.source_layers = 1;
        snapshot.build.source_name_bytes = ACTIVATION_LAYER_NAME.len();
        snapshot.build.source_values = source_values;
        snapshot.build.source_edges = if retain_layer { source_edges } else { 0 };
        Ok(snapshot)
    }
}

#[derive(Debug)]
struct PayloadReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> PayloadReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let end = self.offset.checked_add(N)?;
        let bytes = self.bytes.get(self.offset..end)?;
        let value = bytes.try_into().ok()?;
        self.offset = end;
        Some(value)
    }
}

/// Versioned protocol adapter for the baseline recurrent MLP family.
///
/// Heritable node parameters and future-affecting node dynamics use separate bounded codecs.
/// Children always start from a reset dynamic state; recurrent activity is checkpointed for run
/// continuation but is deliberately not inherited by offspring.
#[derive(Debug, Clone)]
pub struct MlpBrainFamily {
    family_id: BrainFamilyId,
    layout: WorldIoLayout,
}

#[derive(Debug, Clone, PartialEq)]
struct DecodedMlpState {
    genome_digest: [u8; GENOME_DIGEST_BYTES],
    nodes: Vec<NodeState>,
}

impl MlpBrainFamily {
    /// Construct the canonical MLP family adapter.
    ///
    /// # Panics
    /// Panics if the built-in family name no longer passes family identifier validation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            family_id: BrainFamilyId::new(MLP_FAMILY_ID)
                .expect("the built-in MLP family identifier is canonical"),
            layout: WorldIoLayout::DEFAULT,
        }
    }

    /// Create a distinct protocol family per extended layout. This keeps genomes,
    /// evaluator state, and offspring from crossing incompatible channel boundaries.
    pub fn with_signal_bands(bands: u8) -> Result<Self, BrainProtocolError> {
        if bands == 1 {
            return Ok(Self::new());
        }
        let layout = WorldIoLayout::new(bands)?;
        Ok(Self {
            family_id: BrainFamilyId::new(format!("{MLP_FAMILY_ID}-v{}-b{bands}", layout.version))?,
            layout,
        })
    }

    fn invalid(&self, kind: BrainEnvelopeKind, detail: impl Into<String>) -> BrainProtocolError {
        BrainProtocolError::InvalidPayload {
            kind,
            family_id: self.family_id.clone(),
            detail: detail.into(),
        }
    }

    fn read<const N: usize>(
        &self,
        reader: &mut PayloadReader<'_>,
        kind: BrainEnvelopeKind,
        label: &str,
    ) -> Result<[u8; N], BrainProtocolError> {
        reader
            .take::<N>()
            .ok_or_else(|| self.invalid(kind, format!("truncated while reading {label}")))
    }

    fn validate_nodes(&self, nodes: &[NodeParams]) -> Result<(), BrainProtocolError> {
        if nodes.len() != BRAIN_SIZE {
            return Err(self.invalid(
                BrainEnvelopeKind::Genome,
                format!(
                    "MLP topology requires exactly {BRAIN_SIZE} nodes, found {}",
                    nodes.len()
                ),
            ));
        }
        for (node_index, node) in nodes.iter().enumerate() {
            for (connection, weight) in node.weights.iter().enumerate() {
                if !weight.is_finite() {
                    return Err(self.invalid(
                        BrainEnvelopeKind::Genome,
                        format!("node {node_index} weight {connection} is not finite"),
                    ));
                }
            }
            for (connection, target) in node.targets.iter().enumerate() {
                if *target >= BRAIN_SIZE {
                    return Err(self.invalid(
                        BrainEnvelopeKind::Genome,
                        format!(
                            "node {node_index} target {connection} is {target}, outside 0..{BRAIN_SIZE}"
                        ),
                    ));
                }
            }
            if !node.gain.is_finite() || node.gain < 0.0 {
                return Err(self.invalid(
                    BrainEnvelopeKind::Genome,
                    format!("node {node_index} gain must be finite and nonnegative"),
                ));
            }
            if !node.damping.is_finite()
                || !(MUTATED_DAMPING_MIN..=INITIAL_DAMPING_MAX).contains(&node.damping)
            {
                return Err(self.invalid(
                    BrainEnvelopeKind::Genome,
                    format!(
                        "node {node_index} damping must be within [{MUTATED_DAMPING_MIN}, {INITIAL_DAMPING_MAX}]"
                    ),
                ));
            }
            if !node.bias.is_finite() {
                return Err(self.invalid(
                    BrainEnvelopeKind::Genome,
                    format!("node {node_index} bias is not finite"),
                ));
            }
        }
        Ok(())
    }

    fn validate_state_values(&self, state: &[NodeState]) -> Result<(), BrainProtocolError> {
        if state.len() != BRAIN_SIZE {
            return Err(self.invalid(
                BrainEnvelopeKind::EvaluatorState,
                format!(
                    "MLP evaluator state requires exactly {BRAIN_SIZE} nodes, found {}",
                    state.len()
                ),
            ));
        }
        for (node_index, node) in state.iter().enumerate() {
            if !node.output.is_finite()
                || !node.previous_output.is_finite()
                || !node.target.is_finite()
            {
                return Err(self.invalid(
                    BrainEnvelopeKind::EvaluatorState,
                    format!("node {node_index} dynamic state contains a non-finite value"),
                ));
            }
        }
        Ok(())
    }

    fn encode_genome_payload(&self, nodes: &[NodeParams]) -> Result<Vec<u8>, BrainProtocolError> {
        self.validate_nodes(nodes)?;
        let input_size = u16::try_from(self.layout.inputs).map_err(|_| {
            self.invalid(
                BrainEnvelopeKind::Genome,
                "input topology exceeds the u16 MLP wire field",
            )
        })?;
        let output_size = u16::try_from(self.layout.outputs).map_err(|_| {
            self.invalid(
                BrainEnvelopeKind::Genome,
                "output topology exceeds the u16 MLP wire field",
            )
        })?;
        let mut payload = Vec::with_capacity(GENOME_PAYLOAD_BYTES);
        payload.extend_from_slice(&GENOME_MAGIC);
        payload.extend_from_slice(&BRAIN_SIZE_WIRE.to_le_bytes());
        payload.push(CONNECTIONS_WIRE);
        payload.extend_from_slice(&input_size.to_le_bytes());
        payload.extend_from_slice(&output_size.to_le_bytes());
        payload.push(0);
        for node in nodes {
            for weight in node.weights {
                payload.extend_from_slice(&weight.to_bits().to_le_bytes());
            }
            for target in node.targets {
                let target = u16::try_from(target).map_err(|_| {
                    self.invalid(
                        BrainEnvelopeKind::Genome,
                        "MLP connection target exceeds the u16 wire field",
                    )
                })?;
                payload.extend_from_slice(&target.to_le_bytes());
            }
            for kind in node.kinds {
                payload.push(match kind {
                    SynapseKind::Regular => 0,
                    SynapseKind::ChangeSensitive => 1,
                });
            }
            for value in [node.gain, node.damping, node.bias] {
                payload.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        debug_assert_eq!(payload.len(), GENOME_PAYLOAD_BYTES);
        Ok(payload)
    }

    fn decode_genome(
        &self,
        genome: &BrainGenomeEnvelope,
    ) -> Result<Vec<NodeParams>, BrainProtocolError> {
        genome.require_protocol(&self.family_id, GENOME_SCHEMA_VERSION, GENOME_CODEC_VERSION)?;
        let payload = genome.payload();
        if payload.len() != GENOME_PAYLOAD_BYTES {
            return Err(self.invalid(
                BrainEnvelopeKind::Genome,
                format!(
                    "MLP genome payload requires exactly {GENOME_PAYLOAD_BYTES} bytes, found {}",
                    payload.len()
                ),
            ));
        }
        let mut reader = PayloadReader::new(payload);
        let magic = self.read::<4>(&mut reader, BrainEnvelopeKind::Genome, "genome magic")?;
        let node_count = u16::from_le_bytes(self.read::<2>(
            &mut reader,
            BrainEnvelopeKind::Genome,
            "node count",
        )?);
        let connection_count =
            self.read::<1>(&mut reader, BrainEnvelopeKind::Genome, "connection count")?[0];
        let input_size = u16::from_le_bytes(self.read::<2>(
            &mut reader,
            BrainEnvelopeKind::Genome,
            "input count",
        )?);
        let output_size = u16::from_le_bytes(self.read::<2>(
            &mut reader,
            BrainEnvelopeKind::Genome,
            "output count",
        )?);
        let flags = self.read::<1>(&mut reader, BrainEnvelopeKind::Genome, "flags")?[0];
        if magic != GENOME_MAGIC
            || node_count != BRAIN_SIZE_WIRE
            || connection_count != CONNECTIONS_WIRE
            || usize::from(input_size) != self.layout.inputs
            || usize::from(output_size) != self.layout.outputs
            || flags != 0
        {
            return Err(self.invalid(
                BrainEnvelopeKind::Genome,
                format!(
                    "unsupported MLP topology header: magic={magic:?}, nodes={node_count}, connections={connection_count}, inputs={input_size}, outputs={output_size}, flags={flags}"
                ),
            ));
        }

        let mut nodes = Vec::with_capacity(BRAIN_SIZE);
        for node_index in 0..BRAIN_SIZE {
            nodes.push(self.decode_node(&mut reader, node_index)?);
        }
        self.validate_nodes(&nodes)?;
        Ok(nodes)
    }

    fn decode_node(
        &self,
        reader: &mut PayloadReader<'_>,
        node_index: usize,
    ) -> Result<NodeParams, BrainProtocolError> {
        let mut weights = [0.0; CONNECTIONS];
        for weight in &mut weights {
            *weight = f32::from_bits(u32::from_le_bytes(self.read::<4>(
                reader,
                BrainEnvelopeKind::Genome,
                "weight",
            )?));
        }
        let mut targets = [0; CONNECTIONS];
        for target in &mut targets {
            *target = usize::from(u16::from_le_bytes(self.read::<2>(
                reader,
                BrainEnvelopeKind::Genome,
                "target",
            )?));
        }
        let mut kinds = [SynapseKind::Regular; CONNECTIONS];
        for kind in &mut kinds {
            *kind = match self.read::<1>(reader, BrainEnvelopeKind::Genome, "synapse kind")?[0] {
                0 => SynapseKind::Regular,
                1 => SynapseKind::ChangeSensitive,
                value => {
                    return Err(self.invalid(
                        BrainEnvelopeKind::Genome,
                        format!("node {node_index} has unsupported synapse kind {value}"),
                    ));
                }
            };
        }
        let gain = f32::from_bits(u32::from_le_bytes(self.read::<4>(
            reader,
            BrainEnvelopeKind::Genome,
            "gain",
        )?));
        let damping = f32::from_bits(u32::from_le_bytes(self.read::<4>(
            reader,
            BrainEnvelopeKind::Genome,
            "damping",
        )?));
        let bias = f32::from_bits(u32::from_le_bytes(self.read::<4>(
            reader,
            BrainEnvelopeKind::Genome,
            "bias",
        )?));
        Ok(NodeParams {
            weights,
            targets,
            kinds,
            gain,
            damping,
            bias,
        })
    }

    fn encode_state_payload(
        &self,
        genome_digest: [u8; GENOME_DIGEST_BYTES],
        state: &[NodeState],
    ) -> Result<Vec<u8>, BrainProtocolError> {
        self.validate_state_values(state)?;
        let mut payload = Vec::with_capacity(STATE_PAYLOAD_BYTES);
        payload.extend_from_slice(&STATE_MAGIC);
        payload.extend_from_slice(&genome_digest);
        payload.extend_from_slice(&BRAIN_SIZE_WIRE.to_le_bytes());
        // `target` is scratch: every non-input target is overwritten before
        // it is read, while input-node targets are never read. Canonical
        // checkpoints therefore encode only future-affecting recurrent data.
        for node in state {
            for value in [node.output, node.previous_output] {
                payload.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        debug_assert_eq!(payload.len(), STATE_PAYLOAD_BYTES);
        Ok(payload)
    }

    fn decode_state(
        &self,
        state: &BrainEvaluatorStateEnvelope,
    ) -> Result<DecodedMlpState, BrainProtocolError> {
        state.require_protocol(&self.family_id, STATE_SCHEMA_VERSION, STATE_CODEC_VERSION)?;
        let payload = state.payload();
        if payload.len() != STATE_PAYLOAD_BYTES {
            return Err(self.invalid(
                BrainEnvelopeKind::EvaluatorState,
                format!(
                    "MLP evaluator-state payload requires exactly {STATE_PAYLOAD_BYTES} bytes, found {}",
                    payload.len()
                ),
            ));
        }
        let mut reader = PayloadReader::new(payload);
        let magic = self.read::<4>(
            &mut reader,
            BrainEnvelopeKind::EvaluatorState,
            "state magic",
        )?;
        let genome_digest = self.read::<GENOME_DIGEST_BYTES>(
            &mut reader,
            BrainEnvelopeKind::EvaluatorState,
            "genome digest",
        )?;
        let node_count = u16::from_le_bytes(self.read::<2>(
            &mut reader,
            BrainEnvelopeKind::EvaluatorState,
            "state node count",
        )?);
        if magic != STATE_MAGIC || node_count != BRAIN_SIZE_WIRE {
            return Err(self.invalid(
                BrainEnvelopeKind::EvaluatorState,
                format!("unsupported MLP state header: magic={magic:?}, nodes={node_count}"),
            ));
        }
        let mut decoded = Vec::with_capacity(BRAIN_SIZE);
        for _ in 0..BRAIN_SIZE {
            let output = f32::from_bits(u32::from_le_bytes(self.read::<4>(
                &mut reader,
                BrainEnvelopeKind::EvaluatorState,
                "node output",
            )?));
            let previous_output = f32::from_bits(u32::from_le_bytes(self.read::<4>(
                &mut reader,
                BrainEnvelopeKind::EvaluatorState,
                "node previous output",
            )?));
            decoded.push(NodeState {
                output,
                previous_output,
                target: 0.0,
            });
        }
        self.validate_state_values(&decoded)?;
        Ok(DecodedMlpState {
            genome_digest,
            nodes: decoded,
        })
    }

    #[cfg(test)]
    fn genome(
        &self,
        nodes: &[NodeParams],
        provenance: BrainProvenance,
    ) -> Result<BrainGenomeEnvelope, BrainProtocolError> {
        BrainGenomeEnvelope::new(
            self.family_id.clone(),
            GENOME_SCHEMA_VERSION,
            GENOME_CODEC_VERSION,
            self.encode_genome_payload(nodes)?,
            provenance,
        )
    }

    fn genome_material(
        &self,
        nodes: &[NodeParams],
    ) -> Result<BrainGenomeMaterial, BrainProtocolError> {
        BrainGenomeMaterial::new(
            GENOME_SCHEMA_VERSION,
            GENOME_CODEC_VERSION,
            self.encode_genome_payload(nodes)?,
        )
    }

    fn state(
        &self,
        genome: &BrainGenomeEnvelope,
        state: &[NodeState],
    ) -> Result<BrainEvaluatorStateEnvelope, BrainProtocolError> {
        genome.require_protocol(&self.family_id, GENOME_SCHEMA_VERSION, GENOME_CODEC_VERSION)?;
        BrainEvaluatorStateEnvelope::new(
            self.family_id.clone(),
            STATE_SCHEMA_VERSION,
            STATE_CODEC_VERSION,
            self.encode_state_payload(genome_digest(genome), state)?,
        )
    }

    fn validate_mutation_rates(&self, rates: MutationRates) -> Result<(), BrainProtocolError> {
        // Core's inherited meta-mutation has no upper bound. The legacy kernel compares
        // uniform draws against this raw threshold, so finite values above one are valid.
        if !rates.primary.is_finite() || rates.primary < 0.0 {
            return Err(self.invalid(
                BrainEnvelopeKind::Genome,
                "primary mutation threshold must be finite and nonnegative",
            ));
        }
        if !rates.secondary.is_finite() || rates.secondary < 0.0 {
            return Err(self.invalid(
                BrainEnvelopeKind::Genome,
                "secondary mutation scale must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

const fn genome_digest(genome: &BrainGenomeEnvelope) -> [u8; GENOME_DIGEST_BYTES] {
    *genome.material_hash().as_bytes()
}

fn state_digest_hex(digest: &[u8; GENOME_DIGEST_BYTES]) -> String {
    blake3::Hash::from_bytes(*digest).to_hex().to_string()
}

impl Default for MlpBrainFamily {
    fn default() -> Self {
        Self::new()
    }
}

struct MlpEvaluator {
    family: MlpBrainFamily,
    genome_digest: [u8; GENOME_DIGEST_BYTES],
    brain: MlpBrain,
}

impl BrainEvaluator for MlpEvaluator {
    fn family_id(&self) -> &BrainFamilyId {
        &self.family.family_id
    }

    fn evaluate(
        &mut self,
        sensors: &[f32; INPUT_SIZE],
    ) -> Result<[f32; OUTPUT_SIZE], BrainProtocolError> {
        let mut outputs = [0.0; OUTPUT_SIZE];
        self.evaluate_channels(sensors, &mut outputs)?;
        Ok(outputs)
    }

    fn evaluate_channels(
        &mut self,
        sensors: &[f32],
        outputs: &mut [f32],
    ) -> Result<usize, BrainProtocolError> {
        self.family.layout.validate_brain_io(
            self.family_id().as_str(),
            sensors.len(),
            outputs.len(),
        )?;
        if sensors.iter().any(|value| !value.is_finite()) {
            return Err(self.family.invalid(
                BrainEnvelopeKind::EvaluatorState,
                "MLP sensor input contains a non-finite value",
            ));
        }
        // Publish recurrent state atomically. A finite envelope can still
        // overflow during evaluation (for example inf * 0 -> NaN), and an
        // error must never poison the next science tick.
        let mut candidate = self.brain.clone();
        candidate.tick_channels(sensors, outputs);
        self.family.validate_state_values(&candidate.state)?;
        if outputs.iter().any(|value| !value.is_finite()) {
            return Err(self.family.invalid(
                BrainEnvelopeKind::EvaluatorState,
                "MLP evaluation produced a non-finite output",
            ));
        }
        self.brain = candidate;
        Ok(outputs.len())
    }

    fn inspect(
        &self,
        request: BrainInspection,
    ) -> Result<Option<BrainInspectionSnapshot>, BrainInspectionError> {
        match request {
            BrainInspection::Activations(limits) => self
                .brain
                .inspect_activations(limits, self.family.layout)
                .map(Some),
        }
    }

    fn checkpoint_state(&self) -> Result<BrainEvaluatorStateEnvelope, BrainProtocolError> {
        BrainEvaluatorStateEnvelope::new(
            self.family.family_id.clone(),
            STATE_SCHEMA_VERSION,
            STATE_CODEC_VERSION,
            self.family
                .encode_state_payload(self.genome_digest, &self.brain.state)?,
        )
    }
}

impl BrainFamilyCodec for MlpBrainFamily {
    fn io_layout(&self) -> WorldIoLayout {
        self.layout
    }

    fn family_id(&self) -> &BrainFamilyId {
        &self.family_id
    }

    fn adapter_identity(&self) -> BrainAdapterIdentityV1 {
        BrainAdapterIdentityV1::from_semantic_descriptor(
            self.family_id(),
            ADAPTER_SEMANTIC_VERSION,
            ADAPTER_SEMANTIC_DESCRIPTOR,
        )
    }

    fn heredity_capability(&self) -> BrainHeredityCapabilityV1 {
        let mutation_trials =
            u32::try_from(BRAIN_SIZE * 6).expect("MLP mutation gate count fits u32");
        BrainHeredityCapabilityV1::locus_capable(
            BrainLocusSchemaIdentityV1::from_semantic_descriptor(
                self.family_id(),
                GENOME_SCHEMA_VERSION,
                LOCUS_SCHEMA_SEMANTIC_DESCRIPTOR,
            ),
            vec![BrainMutationTrialGroupV1::new(mutation_trials, 1, 1)],
        )
    }

    fn random_genome_material(
        &self,
        rng: &mut dyn RandomStream,
    ) -> Result<BrainGenomeMaterial, BrainProtocolError> {
        let brain = MlpBrain::random_with_inputs(rng, self.layout.inputs);
        self.genome_material(&brain.nodes)
    }

    fn validate_genome(&self, genome: &BrainGenomeEnvelope) -> Result<(), BrainProtocolError> {
        self.decode_genome(genome).map(|_| ())
    }

    fn genome_loci(
        &self,
        genome: &BrainGenomeEnvelope,
    ) -> Result<
        Vec<(
            scriptbots_core::genome_diff::Locus,
            scriptbots_core::genome_diff::LocusValue,
        )>,
        BrainProtocolError,
    > {
        use scriptbots_core::genome_diff::{Locus, LocusValue};
        let nodes = self.decode_genome(genome)?;
        let mut loci = Vec::with_capacity(nodes.len() * (3 + CONNECTIONS * 3));
        for (node_index, node) in nodes.iter().enumerate() {
            let node_index = u32::try_from(node_index).expect("validated MLP node index fits u32");
            loci.push((Locus::NodeBias(node_index), LocusValue::Scalar(node.bias)));
            loci.push((
                Locus::NodeDamping(node_index),
                LocusValue::Scalar(node.damping),
            ));
            loci.push((Locus::NodeGain(node_index), LocusValue::Scalar(node.gain)));
            for conn in 0..CONNECTIONS {
                let conn_u8 = u8::try_from(conn).expect("MLP connection index fits u8");
                loci.push((
                    Locus::NodeWeight {
                        node: node_index,
                        conn: conn_u8,
                    },
                    LocusValue::Scalar(node.weights[conn]),
                ));
                loci.push((
                    Locus::NodeKind {
                        node: node_index,
                        conn: conn_u8,
                    },
                    LocusValue::Kind(node.kinds[conn] as u8),
                ));
                loci.push((
                    Locus::NodeTarget {
                        node: node_index,
                        conn: conn_u8,
                    },
                    LocusValue::Target(
                        u32::try_from(node.targets[conn])
                            .expect("validated MLP target index fits u32"),
                    ),
                ));
            }
        }
        Ok(loci)
    }

    fn genome_loci_upper_bound(&self) -> Option<usize> {
        Some(BRAIN_SIZE * (3 + CONNECTIONS * 3))
    }

    fn validate_evaluator_state(
        &self,
        state: &BrainEvaluatorStateEnvelope,
    ) -> Result<(), BrainProtocolError> {
        self.decode_state(state).map(|_| ())
    }

    fn mutate_genome_material(
        &self,
        genome: &BrainGenomeEnvelope,
        rates: MutationRates,
        rng: &mut dyn RandomStream,
    ) -> Result<BrainGenomeMaterial, BrainProtocolError> {
        self.validate_mutation_rates(rates)?;
        let mut brain = MlpBrain {
            nodes: self.decode_genome(genome)?,
            state: vec![NodeState::default(); BRAIN_SIZE],
        };
        brain.mutate_parameters(rng, rates.primary, rates.secondary);
        self.genome_material(&brain.nodes)
    }

    fn crossover_genomes_material(
        &self,
        left: &BrainGenomeEnvelope,
        right: &BrainGenomeEnvelope,
        rng: &mut dyn RandomStream,
    ) -> Result<BrainGenomeMaterial, BrainProtocolError> {
        let left_nodes = self.decode_genome(left)?;
        let right_nodes = self.decode_genome(right)?;
        let mut child_nodes = left_nodes;
        for (child, right) in child_nodes.iter_mut().zip(right_nodes) {
            if rng.random::<f32>() >= 0.5 {
                *child = right;
            }
        }
        self.genome_material(&child_nodes)
    }

    fn initial_state(
        &self,
        genome: &BrainGenomeEnvelope,
        _rng: &mut dyn RandomStream,
    ) -> Result<BrainEvaluatorStateEnvelope, BrainProtocolError> {
        self.validate_genome(genome)?;
        self.state(genome, &vec![NodeState::default(); BRAIN_SIZE])
    }

    fn offspring_state_policy(&self) -> OffspringStatePolicy {
        OffspringStatePolicy::Reset
    }

    fn offspring_state(
        &self,
        child: &BrainGenomeEnvelope,
        _parents: &[&BrainEvaluatorStateEnvelope],
        rng: &mut dyn RandomStream,
    ) -> Result<BrainEvaluatorStateEnvelope, BrainProtocolError> {
        self.initial_state(child, rng)
    }

    fn evaluator(
        &self,
        genome: &BrainGenomeEnvelope,
        state: &BrainEvaluatorStateEnvelope,
    ) -> Result<Box<dyn BrainEvaluator>, BrainProtocolError> {
        let nodes = self.decode_genome(genome)?;
        let state = self.decode_state(state)?;
        let expected_digest = genome_digest(genome);
        if state.genome_digest != expected_digest {
            return Err(self.invalid(
                BrainEnvelopeKind::EvaluatorState,
                format!(
                    "MLP state belongs to genome {}, but evaluator received {}",
                    state_digest_hex(&state.genome_digest),
                    state_digest_hex(&expected_digest)
                ),
            ));
        }
        Ok(Box::new(MlpEvaluator {
            family: self.clone(),
            genome_digest: expected_digest,
            brain: MlpBrain {
                nodes,
                state: state.nodes,
            },
        }))
    }
}

impl MlpBrain {
    fn tick_channels(&mut self, inputs: &[f32], result: &mut [f32]) {
        for (idx, input) in inputs.iter().enumerate() {
            if let Some(node) = self.state.get_mut(idx) {
                node.output = *input;
            }
        }

        for idx in inputs.len()..self.nodes.len() {
            let params = &self.nodes[idx];
            let mut acc = 0.0_f32;
            for conn in 0..CONNECTIONS {
                let target_idx = params.targets[conn];
                let source = self.state.get(target_idx).map_or(0.0, |node| node.output);
                let delta = match params.kinds[conn] {
                    SynapseKind::Regular => source,
                    SynapseKind::ChangeSensitive => {
                        let previous = self
                            .state
                            .get(target_idx)
                            .map_or(0.0, |node| node.previous_output);
                        (source - previous) * 10.0
                    }
                };
                // Checkpoint continuation depends on the existing per-synapse rounding.
                #[allow(clippy::suboptimal_flops)]
                let next_acc = acc + delta * params.weights[conn];
                acc = next_acc;
            }

            acc *= params.gain;
            acc += params.bias;
            let target = Self::logistic(acc);
            if let Some(node) = self.state.get_mut(idx) {
                node.target = target;
            }
        }

        for node in &mut self.state {
            node.previous_output = node.output;
        }

        for idx in inputs.len()..self.nodes.len() {
            let params = &self.nodes[idx];
            if let Some(node) = self.state.get_mut(idx) {
                // damping is applied raw: legacy kp ranges up to 1.1, and the
                // resulting overshoot is a real dynamical feature. Bounds are
                // enforced at init/mutation time instead.
                node.output = Self::apply_damping(node.output, node.target, params.damping);
            }
        }

        for (output, node) in result.iter_mut().zip(self.state.iter().rev()) {
            *output = node.output;
        }
    }
}

impl Brain for MlpBrain {
    fn kind(&self) -> BrainKind {
        Self::KIND.clone()
    }

    fn tick(&mut self, inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
        let mut result = [0.0; OUTPUT_SIZE];
        self.tick_channels(inputs, &mut result);
        result
    }

    fn mutate(
        &mut self,
        rng: &mut dyn RandomStream,
        rate: f32,
        scale: f32,
    ) -> Result<(), crate::BrainMutationError> {
        self.mutate_parameters(rng, rate, scale);
        Ok(())
    }

    fn crossover(&self, other: &dyn Brain, rng: &mut dyn RandomStream) -> Option<Box<dyn Brain>> {
        if &other.kind() != Self::KIND {
            return None;
        }
        let other = other.as_any().downcast_ref::<Self>()?;
        let mut child = self.clone();
        for (child_params, other_params) in child.nodes.iter_mut().zip(&other.nodes) {
            if rng.random::<f32>() < 0.5 {
                continue;
            }
            *child_params = other_params.clone();
        }
        child.reset_state();
        Some(Box::new(child))
    }

    fn clone_box(&self) -> Result<Box<dyn Brain>, crate::BrainCloneError> {
        Ok(Box::new(self.clone()))
    }

    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn as_any_mut(&mut self) -> &mut (dyn Any + Send + Sync) {
        self
    }

    fn inspect(
        &self,
        request: BrainInspection,
    ) -> Result<Option<BrainInspectionSnapshot>, BrainInspectionError> {
        match request {
            BrainInspection::Activations(limits) => self
                .inspect_activations(limits, WorldIoLayout::DEFAULT)
                .map(Some),
        }
    }

    /// Hash everything this brain carries: the GENOME (`nodes` — weights, targets, synapse kinds,
    /// gain, damping, bias) and the EVALUATOR STATE (`state` — the recurrent outputs that make
    /// this network's next tick depend on its last one).
    ///
    /// Both halves are required. Hashing only the genome would make two brains with identical
    /// weights but different recurrent state compare equal, and they are NOT equal: they will
    /// produce different outputs on the very next tick. A checkpoint restored without the
    /// recurrent state would pass a genome-only digest while silently resuming a different
    /// experiment.
    ///
    /// Floats are hashed through `to_bits`, not by value: `-0.0` and `+0.0` compare equal as
    /// numbers but are different genomes, and a NaN weight must not silently equal any other NaN
    /// weight. This is an IDENTITY digest, not a numeric comparison.
    fn state_digest(&self) -> Option<u64> {
        let mut bytes = Vec::with_capacity(self.nodes.len() * 64 + self.state.len() * 12);

        bytes.extend_from_slice(&(self.nodes.len() as u64).to_le_bytes());
        for node in &self.nodes {
            for weight in &node.weights {
                bytes.extend_from_slice(&weight.to_bits().to_le_bytes());
            }
            for target in &node.targets {
                bytes.extend_from_slice(&(*target as u64).to_le_bytes());
            }
            for kind in &node.kinds {
                bytes.push(match kind {
                    SynapseKind::Regular => 0,
                    SynapseKind::ChangeSensitive => 1,
                });
            }
            bytes.extend_from_slice(&node.gain.to_bits().to_le_bytes());
            bytes.extend_from_slice(&node.damping.to_bits().to_le_bytes());
            bytes.extend_from_slice(&node.bias.to_bits().to_le_bytes());
        }

        bytes.extend_from_slice(&(self.state.len() as u64).to_le_bytes());
        for state in &self.state {
            bytes.extend_from_slice(&state.output.to_bits().to_le_bytes());
            bytes.extend_from_slice(&state.previous_output.to_bits().to_le_bytes());
            bytes.extend_from_slice(&state.target.to_bits().to_le_bytes());
        }

        Some(fnv1a64(&bytes))
    }
}

/// FNV-1a: a SPECIFIED algorithm, pinned forever.
///
/// Deliberately not `std::hash::DefaultHasher`, whose algorithm std explicitly does not promise
/// across Rust releases — using it here would let a *compiler upgrade* silently change the
/// identity of every brain in the project (see bd-2z0.8.4, where exactly that bug was found
/// feeding the characterization digest).
fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

// The generic adapter in lib.rs forwards bounded inspection requests through [`Brain::inspect`].

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::{
        AgentUid, BrainFamilyAdapter, BrainGenomeDerivation, SmallRngStream, Tick,
    };

    #[test]
    fn adapter_semantic_identity_v4_is_pinned() {
        let identity = MlpBrainFamily::new().adapter_identity();
        assert_eq!(identity.semantic_version(), ADAPTER_SEMANTIC_VERSION);
        assert_eq!(
            identity.to_string(),
            "41eda1be19185208fad74c3c69d84a2e509ba5eeec8a0eec90bbe4278b0e91a9",
            "update only after reviewing an intentional MLP executable-semantics change"
        );
    }

    #[test]
    fn heredity_capability_matches_mlp_mutation_gates() {
        let family = MlpBrainFamily::new();
        let mut rng = SmallRngStream::seed_from_u64(791);
        let genome = family
            .random_genome(BrainProvenance::default(), &mut rng)
            .unwrap();
        assert_eq!(
            family.genome_loci_upper_bound(),
            Some(family.genome_loci(&genome).unwrap().len())
        );
        let BrainHeredityCapabilityV1::LocusCapable {
            locus_schema,
            mutation_trials,
        } = MlpBrainFamily::new().heredity_capability()
        else {
            panic!("MLP must remain locus-capable");
        };
        assert_eq!(locus_schema.semantic_version(), GENOME_SCHEMA_VERSION);
        assert_eq!(
            mutation_trials,
            vec![BrainMutationTrialGroupV1::new(1_200, 1, 1)]
        );
    }

    fn fixture_nodes() -> Vec<NodeParams> {
        (0..BRAIN_SIZE)
            .map(|index| {
                let index_wire = u16::try_from(index).expect("fixture index fits u16");
                let scalar = f32::from(index_wire);
                NodeParams {
                    weights: [scalar + 0.25, -scalar - 0.5, scalar * 0.125, -0.0],
                    targets: [
                        index,
                        (index + 1) % BRAIN_SIZE,
                        (index + 17) % BRAIN_SIZE,
                        (BRAIN_SIZE - 1) - index,
                    ],
                    kinds: [
                        SynapseKind::Regular,
                        SynapseKind::ChangeSensitive,
                        if index % 2 == 0 {
                            SynapseKind::Regular
                        } else {
                            SynapseKind::ChangeSensitive
                        },
                        SynapseKind::Regular,
                    ],
                    gain: scalar * 0.03125,
                    damping: if index % 3 == 0 { 1.1 } else { 0.75 },
                    // These separate-rounding fixture bits are pinned by the codec digest.
                    #[allow(clippy::suboptimal_flops)]
                    bias: scalar * -0.0625 + 1.25,
                }
            })
            .collect()
    }

    fn fixture_state() -> Vec<NodeState> {
        (0..BRAIN_SIZE)
            .map(|index| {
                let scalar = f32::from(u16::try_from(index).expect("fixture state index fits u16"));
                NodeState {
                    output: scalar * 0.01,
                    previous_output: scalar * -0.02,
                    // Preserve the fixture's historical state bits and digest.
                    #[allow(clippy::suboptimal_flops)]
                    target: scalar * 0.005 + 0.125,
                }
            })
            .collect()
    }

    fn fixture_provenance(tick: u64) -> BrainProvenance {
        BrainProvenance {
            created_at: Tick(tick),
            ..BrainProvenance::default()
        }
    }

    #[test]
    fn multiband_mlp_hears_separate_sources_and_resumes_the_same_world() {
        use scriptbots_core::{
            AgentData, BrainRegistry, IoLayoutError, Position, ScriptBotsConfig, WorldCheckpointV1,
            WorldState, WorldStateError,
        };

        let config = ScriptBotsConfig {
            rng_seed: Some(490),
            sense_radius: 100.0,
            bot_speed: 0.0,
            closed: true,
            population_minimum: 0,
            reproduction_attempt_chance: 0.0,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        };
        let mut world = WorldState::with_signal_bands(config, 3).unwrap();
        let family = MlpBrainFamily::with_signal_bands(3).unwrap();
        let kind = MlpBrain::KIND.as_str();
        let err = world
            .register_brain_family(kind, Box::new(MlpBrainFamily::new()))
            .unwrap_err();
        assert!(matches!(
            err,
            WorldStateError::BrainProtocol(BrainProtocolError::IoLayout(
                IoLayoutError::LayoutMismatch {
                    expected_inputs: 27,
                    expected_outputs: 11,
                    actual_inputs: 25,
                    actual_outputs: 9,
                    ..
                }
            ))
        ));
        assert_eq!(
            world
                .register_brain_family(kind, Box::new(family.clone()))
                .unwrap(),
            0
        );
        let layout = family.io_layout();
        let mut ids = Vec::new();
        for (x, band) in [(125.0, 0), (50.0, 1), (100.0, 2)] {
            let id = world
                .try_spawn_agent(AgentData {
                    position: Position::new(x, 100.0),
                    ..AgentData::default()
                })
                .unwrap();
            world
                .try_update_agent_runtime(id, |r| r.trait_modifiers.hearing = 1.0)
                .unwrap();
            let mut nodes = fixture_nodes();
            for node in &mut nodes {
                node.weights.fill(0.0);
                node.damping = 1.0;
                node.bias = -128.0;
            }
            let (_, output) = layout.signal_indices(band).unwrap();
            let emitter = &mut nodes[BRAIN_SIZE - 1 - output];
            if band == 2 {
                // The listener reports hearing band one through a real synapse.
                emitter.targets[0] = layout.signal_indices(1).unwrap().0;
                emitter.kinds[0] = SynapseKind::Regular;
                emitter.weights[0] = 4.0;
                emitter.gain = 1.0;
                emitter.bias = -2.0;
            } else {
                emitter.bias = 128.0;
            }
            let genome = family.genome(&nodes, fixture_provenance(0)).unwrap();
            assert!(world.bind_agent_brain_genome(id, &genome).unwrap());
            ids.push(id);
        }
        world.step().unwrap();
        world.step().unwrap();
        let listener = ids[2];
        assert_eq!(
            &world.work_signal_emitters()[..6],
            &[1., 0., 0., 0., 1., 0.]
        );
        assert_eq!(world.agent_signal(listener, 0), Some((0.75, 0.0)));
        assert_eq!(world.agent_signal(listener, 1), Some((0.5, 0.0)));
        assert_eq!(world.agent_signal(listener, 2), Some((0.0, 0.5)));
        assert_eq!(world.agent_signal(listener, 3), None);

        let bytes = world.checkpoint_v1().unwrap().encode().unwrap();
        let cut = WorldCheckpointV1::decode(&bytes).unwrap();
        assert_eq!(cut.io_layout(), layout);
        assert!(WorldState::restore_checkpoint_v1(&cut, BrainRegistry::new()).is_err());
        let mut registry = BrainRegistry::with_signal_bands(3).unwrap();
        registry.register_family(kind, Box::new(family)).unwrap();
        let mut resumed = WorldState::restore_checkpoint_v1(&cut, registry).unwrap();
        for _ in 0..8 {
            world.step().unwrap();
            resumed.step().unwrap();
            assert_eq!(
                world.world_digest_v1().unwrap(),
                resumed.world_digest_v1().unwrap()
            );
        }
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    #[test]
    fn random_brain_has_expected_structure() {
        let mut rng = SmallRngStream::seed_from_u64(0xDEAD_BEEF);
        let brain = MlpBrain::random(&mut rng);
        assert_eq!(brain.nodes.len(), BRAIN_SIZE);
        assert_eq!(brain.state.len(), BRAIN_SIZE);
    }

    #[test]
    fn legacy_random_constructor_freezes_interleaved_draw_order() {
        let mut rng = SmallRngStream::seed_from_u64(0xC0FF_EE11);
        let brain = MlpBrain::random(&mut rng);
        assert_eq!(
            (
                brain.nodes[0].clone(),
                brain.nodes[73].targets,
                brain.nodes[199].weights,
                rng.random::<u64>(),
            ),
            (
                NodeParams {
                    weights: [0.0, -1.160_481_7, 2.873_790_7, -0.205_322_03],
                    targets: [14, 161, 1, 126],
                    kinds: [SynapseKind::Regular; CONNECTIONS],
                    gain: 4.711_219,
                    damping: 0.933_311_7,
                    bias: 0.671_535_5,
                },
                [11, 94, 198, 3],
                [1.623_674_4, 2.362_800_6, 0.0, 1.791_975],
                14_877_408_283_798_974_444,
            )
        );
    }

    #[test]
    fn tick_produces_stable_outputs() {
        let mut rng = SmallRngStream::seed_from_u64(123);
        let mut brain = MlpBrain::random(&mut rng);
        let mut inputs = [0.0; INPUT_SIZE];
        inputs[0] = 1.0;
        let outputs = brain.tick(&inputs);
        assert!(outputs.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn damping_preserves_separate_product_and_sum_rounding() {
        let output = -1.0;
        let target = f32::from_bits(0x3400_0000); // 2^-23
        let damping = f32::from_bits(0x3f7f_fffe); // 1 - 2^-23
        // The exact product is 1 - 2^-46, which rounds to one before adding -1.
        assert_eq!(
            MlpBrain::apply_damping(output, target, damping).to_bits(),
            0
        );
        assert_eq!(
            (target - output).mul_add(damping, output).to_bits(),
            0xa880_0000, // -2^-46: FMA would change the recurrent state.
        );
    }

    #[test]
    fn mutate_changes_parameters() {
        let mut rng = SmallRngStream::seed_from_u64(456);
        let mut brain = MlpBrain::random(&mut rng);
        let original = brain.nodes[10].bias;
        brain
            .mutate(&mut rng, 1.0, 0.5)
            .expect("MLP mutation is infallible");
        assert_ne!(brain.nodes[10].bias, original);
    }

    #[test]
    fn crossover_combines_parents() {
        let mut rng = SmallRngStream::seed_from_u64(789);
        let brain_a = MlpBrain::random(&mut rng);
        let brain_b = MlpBrain::random(&mut rng);
        let mut rng = SmallRngStream::seed_from_u64(101_112);
        let child = brain_a
            .crossover(&brain_b, &mut rng)
            .expect("crossover should succeed");
        assert_eq!(&child.kind(), MlpBrain::KIND);
    }

    #[test]
    fn runner_bridge_executes() {
        let mut rng = SmallRngStream::seed_from_u64(42);
        let mut runner = MlpBrain::runner(&mut rng);
        let inputs = [0.0; INPUT_SIZE];
        let outputs = runner.tick(&inputs);
        assert!(outputs.iter().all(|v| v.is_finite()));
        assert_eq!(runner.kind(), MlpBrain::KIND.as_str());
    }

    #[test]
    fn protocol_codecs_freeze_exact_topology_parameters_and_dynamic_state() {
        let family = MlpBrainFamily::new();
        let nodes = fixture_nodes();
        let provenance = fixture_provenance(12);
        let genome = family
            .genome(&nodes, provenance.clone())
            .expect("fixture genome");
        assert_eq!(genome.family_id(), family.family_id());
        assert_eq!(genome.schema_version(), GENOME_SCHEMA_VERSION);
        assert_eq!(genome.codec_version(), GENOME_CODEC_VERSION);
        assert_eq!(genome.provenance(), &provenance);
        assert_eq!(genome.payload().len(), GENOME_PAYLOAD_BYTES);
        assert_eq!(
            &genome.payload()[..GENOME_HEADER_BYTES],
            &[b'M', b'L', b'P', b'G', 200, 0, 4, 25, 0, 9, 0, 0]
        );
        assert_eq!(fnv1a64(genome.payload()), 0xa790_cc98_8dd9_29c7);
        let decoded_nodes = family.decode_genome(&genome).expect("decode genome");
        assert_eq!(decoded_nodes, nodes);
        assert_eq!(
            family
                .genome(&decoded_nodes, provenance)
                .expect("re-encode genome")
                .payload(),
            genome.payload()
        );

        let dynamic_state = fixture_state();
        let state = family
            .state(&genome, &dynamic_state)
            .expect("fixture state");
        assert_eq!(state.family_id(), family.family_id());
        assert_eq!(state.schema_version(), STATE_SCHEMA_VERSION);
        assert_eq!(state.codec_version(), STATE_CODEC_VERSION);
        assert_eq!(state.payload().len(), STATE_PAYLOAD_BYTES);
        assert_eq!(&state.payload()[..STATE_MAGIC.len()], STATE_MAGIC);
        assert_eq!(
            &state.payload()[STATE_MAGIC.len()..STATE_MAGIC.len() + GENOME_DIGEST_BYTES],
            genome_digest(&genome)
        );
        assert_eq!(
            &state.payload()[STATE_HEADER_BYTES - 2..STATE_HEADER_BYTES],
            &BRAIN_SIZE_WIRE.to_le_bytes()
        );
        assert_eq!(
            fnv1a64(state.payload()),
            0x4b5d_bcda_e928_1d57,
            "update only after reviewing an intentional MLP state codec change"
        );
        let decoded_state = family.decode_state(&state).expect("decode state");
        assert_eq!(decoded_state.genome_digest, genome_digest(&genome));
        assert!(
            decoded_state
                .nodes
                .iter()
                .zip(&dynamic_state)
                .all(
                    |(decoded, original)| decoded.output.to_bits() == original.output.to_bits()
                        && decoded.previous_output.to_bits() == original.previous_output.to_bits()
                        && decoded.target.to_bits() == 0.0_f32.to_bits()
                )
        );
        assert_eq!(
            family
                .state(&genome, &decoded_state.nodes)
                .expect("re-encode state")
                .payload(),
            state.payload()
        );
    }

    #[test]
    fn protocol_state_omits_behaviorally_dead_targets() {
        let family = MlpBrainFamily::new();
        let first = fixture_state();
        let mut second = first.clone();
        for (index, node) in second.iter_mut().enumerate() {
            node.target = if index % 2 == 0 { -123.5 } else { 987.25 };
        }
        let genome = family
            .genome(&fixture_nodes(), BrainProvenance::default())
            .expect("fixture genome");
        let first_envelope = family
            .state(&genome, &first)
            .expect("first canonical state");
        let second_envelope = family
            .state(&genome, &second)
            .expect("second canonical state");
        assert_eq!(first_envelope, second_envelope);

        let mut first_evaluator = family
            .evaluator(&genome, &first_envelope)
            .expect("first evaluator");
        let mut second_evaluator = family
            .evaluator(&genome, &second_envelope)
            .expect("second evaluator");
        let sensors = [0.125; INPUT_SIZE];
        assert_eq!(
            first_evaluator.evaluate(&sensors).expect("first output"),
            second_evaluator.evaluate(&sensors).expect("second output")
        );
        assert_eq!(
            first_evaluator
                .checkpoint_state()
                .expect("first continuation state"),
            second_evaluator
                .checkpoint_state()
                .expect("second continuation state")
        );
    }

    #[test]
    fn evaluator_state_is_bound_to_exact_genome_material_not_provenance() {
        let family = MlpBrainFamily::new();
        let nodes = fixture_nodes();
        let genome = family
            .genome(&nodes, fixture_provenance(3))
            .expect("fixture genome");
        let same_material_new_lineage = family
            .genome(&nodes, fixture_provenance(93))
            .expect("same material with different provenance");
        let mut different_nodes = nodes;
        different_nodes[37].bias += 0.25;
        let different_genome = family
            .genome(&different_nodes, fixture_provenance(3))
            .expect("different genome material");

        assert_eq!(
            genome_digest(&genome),
            genome_digest(&same_material_new_lineage),
            "provenance is metadata and must not change evaluator-state compatibility"
        );
        assert_ne!(genome_digest(&genome), genome_digest(&different_genome));

        let mut rng = SmallRngStream::seed_from_u64(0xB1AD_5A7E);
        let initial = family
            .initial_state(&genome, &mut rng)
            .expect("bound initial state");
        assert_eq!(
            family
                .decode_state(&initial)
                .expect("decode initial state")
                .genome_digest,
            genome_digest(&genome)
        );

        let mut evaluator = family.evaluator(&genome, &initial).expect("evaluator");
        evaluator
            .evaluate(&[0.125; INPUT_SIZE])
            .expect("finite evaluation");
        let checkpoint = evaluator.checkpoint_state().expect("bound checkpoint");
        assert_eq!(
            family
                .decode_state(&checkpoint)
                .expect("decode checkpoint")
                .genome_digest,
            genome_digest(&genome)
        );
        assert!(
            family
                .evaluator(&same_material_new_lineage, &checkpoint)
                .is_ok(),
            "identical protocol material remains compatible across provenance changes"
        );
        assert!(matches!(
            family.evaluator(&different_genome, &checkpoint),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::EvaluatorState,
                ..
            })
        ));
    }

    #[test]
    fn protocol_rejects_malformed_topology_parameters_and_state() {
        let family = MlpBrainFamily::new();
        let genome = family
            .genome(&fixture_nodes(), BrainProvenance::default())
            .expect("valid genome");

        let make_genome = |payload| {
            BrainGenomeEnvelope::new(
                family.family_id.clone(),
                GENOME_SCHEMA_VERSION,
                GENOME_CODEC_VERSION,
                payload,
                BrainProvenance::default(),
            )
            .expect("bounded malformed genome")
        };
        assert!(matches!(
            family.validate_genome(&make_genome(genome.payload()[..40].to_vec())),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::Genome,
                ..
            })
        ));

        let mut invalid_target = genome.payload().to_vec();
        invalid_target[GENOME_HEADER_BYTES + CONNECTIONS * 4..][..2]
            .copy_from_slice(&BRAIN_SIZE_WIRE.to_le_bytes());
        assert!(matches!(
            family.validate_genome(&make_genome(invalid_target)),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::Genome,
                ..
            })
        ));

        let mut invalid_kind = genome.payload().to_vec();
        invalid_kind[GENOME_HEADER_BYTES + CONNECTIONS * 4 + CONNECTIONS * 2] = 2;
        assert!(matches!(
            family.validate_genome(&make_genome(invalid_kind)),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::Genome,
                ..
            })
        ));

        let mut non_finite_weight = genome.payload().to_vec();
        non_finite_weight[GENOME_HEADER_BYTES..][..4]
            .copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        assert!(matches!(
            family.validate_genome(&make_genome(non_finite_weight)),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::Genome,
                ..
            })
        ));

        let state = family
            .state(&genome, &fixture_state())
            .expect("valid state");
        let mut non_finite_state = state.payload().to_vec();
        non_finite_state[STATE_HEADER_BYTES..][..4]
            .copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
        let non_finite_state = BrainEvaluatorStateEnvelope::new(
            family.family_id.clone(),
            STATE_SCHEMA_VERSION,
            STATE_CODEC_VERSION,
            non_finite_state,
        )
        .expect("bounded malformed state");
        assert!(matches!(
            family.validate_evaluator_state(&non_finite_state),
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::EvaluatorState,
                ..
            })
        ));
    }

    #[test]
    fn protocol_rejects_sigmoid_nan_without_committing_working_state() {
        let family = MlpBrainFamily::new();
        let inert = NodeParams {
            weights: [0.0; CONNECTIONS],
            targets: [0; CONNECTIONS],
            kinds: [SynapseKind::Regular; CONNECTIONS],
            gain: 0.0,
            damping: 1.0,
            bias: 0.0,
        };
        let mut nodes = vec![inert; BRAIN_SIZE];
        nodes[INPUT_SIZE].weights[0] = f32::MAX;
        nodes[INPUT_SIZE].targets[0] = INPUT_SIZE;

        let mut dynamic = vec![NodeState::default(); BRAIN_SIZE];
        dynamic[INPUT_SIZE].output = f32::MAX;

        let weighted = dynamic[INPUT_SIZE].output * nodes[INPUT_SIZE].weights[0];
        assert!(
            weighted.is_infinite(),
            "finite recurrent state and weight must overflow before the gain is applied"
        );
        assert!(
            (weighted * nodes[INPUT_SIZE].gain).is_nan(),
            "the zero gain must generate Inf * 0 -> NaN before the sigmoid"
        );

        let mut arithmetic_probe = MlpBrain {
            nodes: nodes.clone(),
            state: dynamic.clone(),
        };
        arithmetic_probe.tick(&[0.0; INPUT_SIZE]);
        assert!(
            arithmetic_probe.state[INPUT_SIZE].target.is_nan(),
            "the sigmoid must preserve the generated NaN for protocol validation"
        );

        let genome = family
            .genome(&nodes, BrainProvenance::default())
            .expect("finite arithmetic-overflow genome");
        let state = family
            .state(&genome, &dynamic)
            .expect("finite arithmetic-overflow state");
        let mut evaluator = family.evaluator(&genome, &state).expect("evaluator");
        let checkpoint_before = evaluator.checkpoint_state().expect("checkpoint before");

        let error = evaluator
            .evaluate(&[0.0; INPUT_SIZE])
            .expect_err("sigmoid-generated NaN must reject the tick");
        match error {
            BrainProtocolError::InvalidPayload {
                kind,
                family_id,
                detail,
            } => {
                assert_eq!(kind, BrainEnvelopeKind::EvaluatorState);
                assert_eq!(&family_id, family.family_id());
                assert_eq!(
                    detail,
                    format!("node {INPUT_SIZE} dynamic state contains a non-finite value")
                );
            }
            other => panic!("unexpected MLP evaluation error: {other}"),
        }
        assert_eq!(
            evaluator.checkpoint_state().expect("checkpoint after"),
            checkpoint_before,
            "Inf * 0 must reject without committing any working-state byte"
        );
    }

    #[test]
    fn primary_thresholds_at_and_above_one_match_legacy_genome_bytes_and_rng() {
        let family = MlpBrainFamily::new();
        let parent = family
            .genome(&fixture_nodes(), fixture_provenance(4))
            .expect("parent genome");
        let provenance = BrainProvenance {
            parents: [Some(AgentUid(101)), None],
            parent_genome_hashes: [Some(parent.material_hash()), None],
            created_at: Tick(7),
            derivation: BrainGenomeDerivation::MutationOnly,
        };

        for primary in [1.0, 1.25, f32::MAX] {
            let mut legacy = MlpBrain {
                nodes: fixture_nodes(),
                state: vec![NodeState::default(); BRAIN_SIZE],
            };
            let mut legacy_rng = SmallRngStream::seed_from_u64(0xA11C_E5E5);
            let mut protocol_rng = legacy_rng.clone();
            let before_rng = protocol_rng.checkpoint();
            Brain::mutate(&mut legacy, &mut legacy_rng, primary, 0.25).expect("legacy mutation");
            let expected = family
                .genome(&legacy.nodes, provenance.clone())
                .expect("legacy genome");
            let actual = family
                .mutate_genome(
                    &parent,
                    MutationRates {
                        primary,
                        secondary: 0.25,
                    },
                    provenance.clone(),
                    &mut protocol_rng,
                )
                .expect("finite nonnegative threshold is admitted");
            let after_rng = protocol_rng.checkpoint();

            assert_eq!(actual.payload(), expected.payload(), "threshold {primary}");
            assert_eq!(actual.provenance(), &provenance, "threshold {primary}");
            assert_ne!(actual.payload(), parent.payload(), "threshold {primary}");
            assert_eq!(after_rng, legacy_rng.checkpoint(), "threshold {primary}");
            assert_ne!(after_rng, before_rng, "threshold {primary}");
        }
    }

    #[test]
    fn invalid_primary_thresholds_are_rejected_without_rng_consumption() {
        let family = MlpBrainFamily::new();
        let parent = family
            .genome(&fixture_nodes(), fixture_provenance(4))
            .expect("parent genome");

        for primary in [-f32::EPSILON, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut rng = SmallRngStream::seed_from_u64(0xA11C_E5E5);
            let before = rng.checkpoint();
            let error = family
                .mutate_genome(
                    &parent,
                    MutationRates {
                        primary,
                        secondary: 0.25,
                    },
                    fixture_provenance(7),
                    &mut rng,
                )
                .expect_err("invalid primary threshold must be refused");
            let after = rng.checkpoint();
            assert!(matches!(
                error,
                BrainProtocolError::InvalidPayload {
                    kind: BrainEnvelopeKind::Genome,
                    ref detail,
                    ..
                } if detail == "primary mutation threshold must be finite and nonnegative"
            ));
            assert_eq!(after, before, "invalid threshold {primary}");
        }
    }

    #[test]
    fn above_one_primary_threshold_retains_secondary_guards_without_rng_consumption() {
        let family = MlpBrainFamily::new();
        let parent = family
            .genome(&fixture_nodes(), fixture_provenance(4))
            .expect("parent genome");

        for secondary in [-f32::EPSILON, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut rng = SmallRngStream::seed_from_u64(0xA11C_E5E5);
            let before = rng.checkpoint();
            let error = family
                .mutate_genome(
                    &parent,
                    MutationRates {
                        primary: 1.25,
                        secondary,
                    },
                    fixture_provenance(7),
                    &mut rng,
                )
                .expect_err("invalid secondary scale must be refused");
            let after = rng.checkpoint();
            assert!(matches!(
                error,
                BrainProtocolError::InvalidPayload {
                    kind: BrainEnvelopeKind::Genome,
                    ref detail,
                    ..
                } if detail == "secondary mutation scale must be finite and nonnegative"
            ));
            assert_eq!(after, before, "invalid scale {secondary}");
        }
    }

    fn contrasting_nodes() -> (Vec<NodeParams>, Vec<NodeParams>) {
        let left_nodes = fixture_nodes();
        let mut right_nodes = fixture_nodes();
        for node in &mut right_nodes {
            for weight in &mut node.weights {
                *weight = -*weight + 3.0;
            }
            for target in &mut node.targets {
                *target = (*target + 53) % BRAIN_SIZE;
            }
            for kind in &mut node.kinds {
                *kind = kind.flip();
            }
            node.gain += 0.5;
            node.damping = 0.5;
            node.bias -= 2.0;
        }
        (left_nodes, right_nodes)
    }

    #[test]
    fn protocol_mutation_crossover_and_reset_touch_only_declared_fields() {
        let family = MlpBrainFamily::new();
        let (left_nodes, right_nodes) = contrasting_nodes();
        let left = family
            .genome(&left_nodes, fixture_provenance(4))
            .expect("left genome");
        let right = family
            .genome(&right_nodes, fixture_provenance(6))
            .expect("right genome");

        let mut mutation_rng = SmallRngStream::seed_from_u64(0xA11C_E5E5);
        let mutation_provenance = BrainProvenance {
            parents: [Some(AgentUid(101)), None],
            parent_genome_hashes: [Some(left.material_hash()), None],
            created_at: Tick(7),
            derivation: BrainGenomeDerivation::MutationOnly,
        };
        let mutated = family
            .mutate_genome(
                &left,
                MutationRates {
                    primary: 1.0,
                    secondary: 0.25,
                },
                mutation_provenance.clone(),
                &mut mutation_rng,
            )
            .expect("mutated genome");
        assert_eq!(mutated.provenance(), &mutation_provenance);
        let mutated_nodes = family.decode_genome(&mutated).expect("mutated nodes");
        assert_eq!(mutated_nodes.len(), BRAIN_SIZE);
        assert_ne!(mutated_nodes, left_nodes);
        for (before, after) in left_nodes.iter().zip(&mutated_nodes) {
            assert!(
                before
                    .weights
                    .iter()
                    .zip(after.weights)
                    .filter(|(left, right)| left.to_bits() != right.to_bits())
                    .count()
                    <= 1
            );
            assert!(
                before
                    .targets
                    .iter()
                    .zip(after.targets)
                    .filter(|(left, right)| left != &right)
                    .count()
                    <= 1
            );
            assert!(
                before
                    .kinds
                    .iter()
                    .zip(after.kinds)
                    .filter(|(left, right)| left != &right)
                    .count()
                    <= 1
            );
            assert!(after.targets.iter().all(|target| *target < BRAIN_SIZE));
            assert!((MUTATED_DAMPING_MIN..=MUTATED_DAMPING_MAX).contains(&after.damping));
        }

        let mut crossover_rng = SmallRngStream::seed_from_u64(0xC205_50FE);
        let child_provenance = BrainProvenance {
            parents: [Some(AgentUid(101)), Some(AgentUid(202))],
            parent_genome_hashes: [Some(left.material_hash()), Some(right.material_hash())],
            created_at: Tick(8),
            derivation: BrainGenomeDerivation::Crossover,
        };
        let child = family
            .crossover_genomes(&left, &right, child_provenance.clone(), &mut crossover_rng)
            .expect("child genome");
        let child_nodes = family.decode_genome(&child).expect("child nodes");
        let mut selected_left = false;
        let mut selected_right = false;
        for ((child, left), right) in child_nodes.iter().zip(&left_nodes).zip(&right_nodes) {
            assert!(child == left || child == right);
            selected_left |= child == left;
            selected_right |= child == right;
        }
        assert!(selected_left && selected_right);
        assert_eq!(child.provenance(), &child_provenance);

        let first_parent_state = family
            .state(&left, &fixture_state())
            .expect("first parent state");
        let mut second_dynamic = fixture_state();
        second_dynamic[0].output = 99.0;
        let second_parent_state = family
            .state(&right, &second_dynamic)
            .expect("second parent state");
        assert_eq!(family.offspring_state_policy(), OffspringStatePolicy::Reset);
        let reset = family
            .offspring_state(
                &child,
                &[&first_parent_state, &second_parent_state],
                &mut crossover_rng,
            )
            .expect("reset offspring state");
        let decoded_reset = family.decode_state(&reset).expect("decoded reset state");
        assert_eq!(decoded_reset.genome_digest, genome_digest(&child));
        assert_eq!(decoded_reset.nodes, vec![NodeState::default(); BRAIN_SIZE]);
    }

    #[test]
    fn checkpoint_reconstruction_preserves_the_exact_next_output() {
        let family = MlpBrainFamily::new();
        let mut rng = SmallRngStream::seed_from_u64(0x5EED_F00D);
        let genome = family
            .random_genome(BrainProvenance::default(), &mut rng)
            .expect("random genome");
        let state = family
            .initial_state(&genome, &mut rng)
            .expect("initial state");
        let mut evaluator = family.evaluator(&genome, &state).expect("evaluator");

        let mut primer = [0.0; INPUT_SIZE];
        for (index, value) in primer.iter_mut().enumerate() {
            *value = f32::from(u16::try_from(index).expect("input index fits u16")) * 0.03125;
        }
        evaluator.evaluate(&primer).expect("primer output");
        let checkpoint = family
            .checkpoint_evaluator(evaluator.as_ref())
            .expect("validated checkpoint");
        let mut restored = family
            .evaluator(&genome, &checkpoint)
            .expect("restored evaluator");

        let mut next_inputs = [0.0; INPUT_SIZE];
        for (index, value) in next_inputs.iter_mut().enumerate() {
            // Preserve the continuation fixture's original multiply-then-add input bits.
            #[allow(clippy::suboptimal_flops)]
            let sensor =
                f32::from(u16::try_from(index).expect("input index fits u16")) * -0.015_625 + 0.75;
            *value = sensor;
        }
        assert_eq!(
            evaluator.evaluate(&next_inputs).expect("continued output"),
            restored.evaluate(&next_inputs).expect("restored output")
        );
        assert_eq!(
            family
                .checkpoint_evaluator(evaluator.as_ref())
                .expect("continued checkpoint"),
            family
                .checkpoint_evaluator(restored.as_ref())
                .expect("restored checkpoint")
        );
        let inspection = restored
            .inspect(BrainInspection::Activations(BrainInspectionLimits::hard()))
            .expect("bounded inspection")
            .expect("MLP exposes activations");
        assert_eq!(inspection.build.source_scalars, BRAIN_SIZE);
        assert_eq!(inspection.build.source_layers, 1);
        assert_eq!(inspection.build.source_values, BRAIN_SIZE);
        assert_eq!(inspection.build.retained_values, BRAIN_SIZE);
        assert!(!inspection.build.truncated);
    }

    #[test]
    fn tight_inspection_is_bounded_and_preserves_checkpoint_and_continuation() {
        let family = MlpBrainFamily::new();
        let mut rng = SmallRngStream::seed_from_u64(0x01A5_CEC7);
        let genome = family
            .random_genome(BrainProvenance::default(), &mut rng)
            .expect("random genome");
        let state = family
            .initial_state(&genome, &mut rng)
            .expect("initial state");
        let mut evaluator = family.evaluator(&genome, &state).expect("evaluator");
        evaluator
            .evaluate(&[0.25; INPUT_SIZE])
            .expect("primer output");

        let checkpoint_before = family
            .checkpoint_evaluator(evaluator.as_ref())
            .expect("checkpoint before inspection");
        let mut control = family
            .evaluator(&genome, &checkpoint_before)
            .expect("control evaluator");
        let hard = BrainInspectionLimits::hard();
        let limits = BrainInspectionLimits::tightened(
            1,
            ACTIVATION_LAYER_NAME.len(),
            BRAIN_SIZE - 1,
            0,
            hard.max_payload_bytes(),
            BRAIN_SIZE,
        );
        let inspection = evaluator
            .inspect(BrainInspection::Activations(limits))
            .expect("tight inspection")
            .expect("MLP exposes activations");

        assert_eq!(inspection.build.source_scalars, BRAIN_SIZE);
        assert_eq!(inspection.build.source_layers, 1);
        assert_eq!(
            inspection.build.source_name_bytes,
            ACTIVATION_LAYER_NAME.len()
        );
        assert_eq!(inspection.build.source_values, BRAIN_SIZE);
        assert_eq!(inspection.build.source_edges, 0);
        assert_eq!(inspection.build.retained_layers, 0);
        assert_eq!(inspection.build.retained_values, 0);
        assert!(inspection.build.retained_values <= limits.max_values());
        assert!(inspection.build.retained_payload_bytes <= limits.max_payload_bytes());
        assert!(inspection.build.truncated);
        assert_eq!(inspection.activations.layers, [] as [ActivationLayer; 0]);
        assert!(inspection.activations.truncated);
        assert_eq!(
            family
                .checkpoint_evaluator(evaluator.as_ref())
                .expect("checkpoint after inspection"),
            checkpoint_before,
            "read-only inspection must not alter recurrent evaluator state"
        );

        let next = [0.75; INPUT_SIZE];
        assert_eq!(
            evaluator
                .evaluate(&next)
                .expect("inspected continuation")
                .map(f32::to_bits),
            control
                .evaluate(&next)
                .expect("control continuation")
                .map(f32::to_bits),
            "inspection must not alter the next output"
        );
        assert_eq!(
            family
                .checkpoint_evaluator(evaluator.as_ref())
                .expect("inspected continuation checkpoint"),
            family
                .checkpoint_evaluator(control.as_ref())
                .expect("control continuation checkpoint")
        );
    }

    #[test]
    fn legacy_inspection_preserves_state_digest_and_next_output() {
        let mut rng = SmallRngStream::seed_from_u64(0x00D1_6E57);
        let mut brain = MlpBrain::random(&mut rng);
        brain.tick(&[0.125; INPUT_SIZE]);
        let mut control = brain.clone();
        let digest_before = brain.state_digest();

        let inspection = brain
            .inspect(BrainInspection::Activations(BrainInspectionLimits::hard()))
            .expect("legacy bounded inspection")
            .expect("MLP exposes activations");
        assert_eq!(inspection.build.retained_values, BRAIN_SIZE);
        assert_eq!(brain.state_digest(), digest_before);
        assert_eq!(
            brain.tick(&[0.625; INPUT_SIZE]).map(f32::to_bits),
            control.tick(&[0.625; INPUT_SIZE]).map(f32::to_bits)
        );
    }

    #[test]
    fn rejected_arithmetic_overflow_preserves_checkpoint_exactly() {
        let family = MlpBrainFamily::new();
        let inert = NodeParams {
            weights: [0.0; CONNECTIONS],
            targets: [0; CONNECTIONS],
            kinds: [SynapseKind::Regular; CONNECTIONS],
            gain: 0.0,
            damping: 1.0,
            bias: 0.0,
        };
        let mut nodes = vec![inert; BRAIN_SIZE];
        nodes[INPUT_SIZE].damping = 1.1;
        let genome = family
            .genome(&nodes, BrainProvenance::default())
            .expect("finite hostile genome");
        let mut dynamic = vec![NodeState::default(); BRAIN_SIZE];
        dynamic[INPUT_SIZE].output = f32::MAX;
        dynamic[INPUT_SIZE].target = -f32::MAX;
        let state = family
            .state(&genome, &dynamic)
            .expect("finite hostile state");
        let mut evaluator = family.evaluator(&genome, &state).expect("evaluator");
        let before = evaluator.checkpoint_state().expect("checkpoint before");

        let res = evaluator.evaluate(&[0.0; INPUT_SIZE]);
        assert!(matches!(
            res,
            Err(BrainProtocolError::InvalidPayload {
                kind: BrainEnvelopeKind::EvaluatorState,
                ..
            })
        ));
        assert_eq!(
            evaluator.checkpoint_state().expect("checkpoint after"),
            before,
            "a rejected finite-but-overflowing tick must not poison recurrent state"
        );
    }

    #[test]
    fn zero_scale_preserves_signed_zero_and_legacy_damping_cap() {
        assert_eq!(INITIAL_DAMPING_MIN, 0.9);
        assert_eq!(INITIAL_DAMPING_MAX, 1.1);
        assert_eq!(MUTATED_DAMPING_MIN, 0.01);
        assert_eq!(MUTATED_DAMPING_MAX, 1.0);

        let family = MlpBrainFamily::new();
        let node = NodeParams {
            weights: [-0.0; CONNECTIONS],
            targets: [0; CONNECTIONS],
            kinds: [SynapseKind::Regular; CONNECTIONS],
            gain: -0.0,
            damping: INITIAL_DAMPING_MAX,
            bias: -0.0,
        };
        let genome = family
            .genome(&vec![node; BRAIN_SIZE], BrainProvenance::default())
            .expect("overshooting genome");
        let mut rng = SmallRngStream::seed_from_u64(77);
        let state = family.initial_state(&genome, &mut rng).expect("zero state");
        let mut evaluator = family.evaluator(&genome, &state).expect("evaluator");
        let output = evaluator
            .evaluate(&[0.0; INPUT_SIZE])
            .expect("legacy damping output")[0];
        let legacy_target = MlpBrain::logistic(0.0);
        let legacy_expected = MlpBrain::apply_damping(0.0, legacy_target, INITIAL_DAMPING_MAX);
        assert_eq!(output.to_bits(), legacy_expected.to_bits());
        assert!(output > legacy_target, "1.1 damping must overshoot target");

        let before = family.decode_genome(&genome).expect("original nodes");
        let mutated = family
            .mutate_genome(
                &genome,
                MutationRates {
                    primary: 1.0,
                    secondary: 0.0,
                },
                BrainProvenance::default(),
                &mut rng,
            )
            .expect("legacy-clamped mutation");
        let after = family.decode_genome(&mutated).expect("mutated nodes");
        assert!(
            after
                .iter()
                .all(|node| node.damping.to_bits() == MUTATED_DAMPING_MAX.to_bits()),
            "selected legacy damping 1.1 must clamp exactly to 1.0 even at zero scale"
        );
        for (before, after) in before.iter().zip(&after) {
            assert_eq!(
                after.bias.to_bits(),
                before.bias.to_bits(),
                "zero-scale bias mutation must preserve signed-zero bits"
            );
            assert_eq!(
                after.gain.to_bits(),
                before.gain.to_bits(),
                "zero-scale gain mutation must preserve signed-zero bits"
            );
            assert_eq!(
                after.weights.map(f32::to_bits),
                before.weights.map(f32::to_bits),
                "zero-scale weight mutation must preserve signed-zero bits"
            );
        }
        assert_eq!(rng.random::<u64>(), 0x0753_bb8e_add8_2f25);
    }
}
