//! `WorldDigestV1` must see what `CharacterizationDigestV0` could not.
//!
//! v0's limitations were DECLARED rather than hidden — `RunManifestV3` carries
//! `CharacterizationLimitationsV0 { evaluator_state_covered: false, ..., superseded_by:
//! "WorldDigestV1" }`. This file is where that promise is kept.
//!
//! The headline test is a MATCHED PAIR: it shows v0 failing to notice something and v1 noticing
//! it. The second half is what makes the first half mean anything — on its own, "v1 changed"
//! would prove only that v1 is sensitive to *something*.

use std::collections::BTreeSet;

use scriptbots_brain::mlp::MlpBrain;
use scriptbots_core::{
    AgentData, Intervention, Region, ScriptBotsConfig, SmallRngStream, WorldDigestV1,
    WorldDigestV1ContractError, WorldState, rng_domains::RngDomain,
};
use serde::Serialize;

/// Recorded from fe43ac9a before multiband dispatch, using the default features.
/// Probe each stream only after saving the world so the probe cannot alter the wire.
#[test]
fn single_band_preserves_legacy_trajectory_and_checkpoint_at_tick_10000() {
    let mut world = WorldState::new(ScriptBotsConfig {
        rng_seed: Some(4242),
        world_width: 240,
        world_height: 240,
        food_cell_size: 20,
        population_minimum: 4,
        reproduction_attempt_chance: 0.0,
        persistence_interval: 0,
        ..ScriptBotsConfig::default()
    })
    .expect("legacy world");
    assert_eq!(world.io_layout(), scriptbots_core::WorldIoLayout::DEFAULT);
    let key = world
        .register_brain_family(
            "mlp",
            Box::new(scriptbots_brain::mlp::MlpBrainFamily::new()),
        )
        .expect("scalar MLP family");
    for x in [30.0, 80.0, 130.0, 180.0] {
        let id = world
            .try_spawn_agent(AgentData {
                position: scriptbots_core::Position::new(x, 50.0),
                ..AgentData::default()
            })
            .expect("founder");
        assert!(world.bind_agent_brain(id, key).expect("bind MLP"));
    }
    for _ in 0..10_000 {
        world.step().expect("legacy advance");
    }
    assert_eq!(world.agent_count(), 11);
    assert_eq!(
        world
            .characterization_digest_v0()
            .expect("characterization"),
        scriptbots_core::CharacterizationDigestV0 {
            schema: "scriptbots.world.characterization.v0.1".to_owned(),
            algorithm: "fnv1a64-v0".to_owned(),
            tick: scriptbots_core::Tick(10_000),
            overall: "4b87a71f1f4b65b1".to_owned(),
            agents: "af7b1f47447e50ff".to_owned(),
            food: "b9a710cd261d755a".to_owned(),
            terrain: "e1b9df0dbf6e4f8e".to_owned(),
            hydrology: None,
            rng_probe: "ecc6024470621c2d".to_owned(),
            brain_registry: "cf688bb4897841ad".to_owned(),
        }
    );
    let bytes = world
        .checkpoint_v1()
        .expect("checkpoint")
        .encode()
        .expect("checkpoint bytes");
    assert_eq!(bytes.len(), 116_294);
    assert_eq!(
        blake3::hash(&bytes).to_hex().as_str(),
        "01a4c107cd4e4e9068d67b375aab44e8e9208b5dc4979a3c1d2861c72dc7750e"
    );
    assert_eq!(
        RngDomain::ALL.map(|domain| world.rng(domain).expect("domain").next_u64()),
        [
            3_125_719_390_791_269_502,
            10_294_957_039_481_082_660,
            7_603_960_980_067_823_258,
            2_623_043_392_320_968_845,
            15_220_036_137_000_095_464,
            10_810_417_113_540_555_111,
        ]
    );
}

/// A world whose agents all carry an MLP brain built from `brain_seed`.
///
/// The registered factory deliberately IGNORES the world's RNG and seeds from a fixed value, so
/// that two worlds built with different `brain_seed`s differ in their brain GENOMES and in
/// nothing else whatsoever: same config, same world seed, same bodies, same registry key, same
/// family label, and — because the factory never draws from them — the same domain-stream states.
///
/// That isolation is the whole experiment. Any digest difference between two such worlds is
/// attributable to the brains and to nothing else.
fn world_with_brain_seed(brain_seed: u64, agent_count: usize) -> WorldState {
    let mut world = WorldState::new(ScriptBotsConfig {
        rng_seed: Some(4242),
        ..ScriptBotsConfig::default()
    })
    .expect("world");

    let key = world
        .brain_registry_mut()
        .expect("digest registry mutation")
        .register_with_state_digest(MlpBrain::KIND.as_str(), brain_seed, move |_world_rng| {
            let mut fixed = SmallRngStream::seed_from_u64(brain_seed);
            Ok(MlpBrain::runner(&mut fixed))
        });

    for _ in 0..agent_count {
        let id = world
            .try_spawn_agent(AgentData::default())
            .expect("spawn agent");
        world.bind_agent_brain(id, key).expect("bind brain");
    }
    world
}

#[test]
fn v0_is_blind_to_the_genomes_and_v1_is_not() {
    // THE HEADLINE, and the defect bd-2z0.3.9 exists to close — demonstrated, not asserted.
    //
    // Two worlds, identical in every respect except that their agents carry DIFFERENT BRAINS.
    // In the only sense that matters to an evolutionary simulator these are different
    // populations. v0 cannot tell them apart: it encodes each brain's registry key, family name
    // and bound-ness, and all three are identical here.
    let left = world_with_brain_seed(1, 8);
    let right = world_with_brain_seed(2, 8);

    let v0_left = left.characterization_digest_v0().expect("v0");
    let v0_right = right.characterization_digest_v0().expect("v0");
    let v1_left = left.world_digest_v1().expect("v1");
    let v1_right = right.world_digest_v1().expect("v1");

    // First, prove the two worlds really are identical apart from their brains. Without this the
    // test below could pass for the wrong reason.
    assert_eq!(
        v0_left.agents, v0_right.agents,
        "the two worlds differ in their AGENT BODIES, so any digest difference could not be \
         attributed to the brains and this experiment would prove nothing"
    );
    assert_eq!(
        v0_left.brain_registry, v0_right.brain_registry,
        "the two worlds differ in their brain REGISTRY (key or family label), so v0 could \
         distinguish them for a reason that has nothing to do with genomes"
    );

    // v0: BLIND. This assertion documents a real defect; it does not endorse it.
    assert_eq!(
        v0_left.overall, v0_right.overall,
        "EXPECTED BLINDNESS NOT PRESENT. v0 distinguished two populations that differ ONLY in \
         their brain genomes. If v0 has been taught to cover evaluator state, delete this \
         assertion — but then CharacterizationLimitationsV0::evaluator_state_covered must stop \
         reporting `false`, and the two must change together."
    );

    // v1: SEES IT. Without this half the assertion above is merely a curiosity.
    assert_ne!(
        v1_left.overall, v1_right.overall,
        "v1 could NOT distinguish two populations carrying entirely different brains. It has \
         inherited exactly the blindness it exists to remove: an evolved population would be \
         indistinguishable from an untouched one, and every claim of run-identity would be \
         worthless."
    );

    // And it must be the BRAINS lane that differs — not some incidental byte. A digest that
    // moved for the wrong reason is a coincidence, not a detection.
    assert_ne!(
        v1_left.brains, v1_right.brains,
        "the overall v1 digest differs but its BRAINS lane does not, so it distinguished the \
         worlds for some other reason. The lanes exist precisely so a difference can be \
         attributed."
    );
    assert_eq!(
        v1_left.agents, v1_right.agents,
        "the AGENTS (body) lane differs between worlds whose bodies are identical. The lanes are \
        not separating what they claim to separate, so 'the brains changed' could not be \
         distinguished from 'the bodies changed'."
    );
    assert_eq!(v1_left.config, v1_right.config);
    assert_eq!(v1_left.effects, v1_right.effects);
    assert_eq!(v1_left.derived_transition, v1_right.derived_transition);
}

#[test]
fn v1_reports_honestly_how_much_of_the_world_it_can_see() {
    // The coverage flag is not decoration. A digest computed while blind to some brains must SAY
    // so — otherwise v1 repeats v0's sin while wearing a higher version number.
    let world = world_with_brain_seed(7, 4);
    let digest = world.world_digest_v1().expect("v1");

    assert!(
        digest.evaluator_state_covered,
        "the default MLP family exposes its state, so a world built only from MLP brains must \
         report FULL coverage. If this fails, either the family stopped exposing its state or the \
         coverage flag is computed wrongly — and either way every v1 digest in the project is \
         quietly weaker than it claims to be."
    );
    assert!(
        digest.uncovered_families.is_empty(),
        "a fully covered world named uncovered families: {:?}",
        digest.uncovered_families
    );
    assert_eq!(
        digest.agent_identity, "AgentUid",
        "the agent lane must be keyed on the STABLE uid, not the recycled slot key that v0 used"
    );
    assert_eq!(digest.schema, scriptbots_core::WORLD_DIGEST_V1_SCHEMA);
    assert_eq!(
        digest.codec_version,
        scriptbots_core::WORLD_DIGEST_V1_CODEC_VERSION
    );
    assert_eq!(digest.algorithm, scriptbots_core::WORLD_DIGEST_V1_ALGORITHM);
    assert!(digest.factory_state_covered);
    assert_eq!(digest.uncovered_factory_families.len(), 0);
}

#[test]
fn the_digest_is_deterministic() {
    // Everything above rests on this. If the digest varied between calls on an unchanged world,
    // every comparison in the project would be noise.
    let world = world_with_brain_seed(3, 6);
    let first = world.world_digest_v1().expect("first V1");
    let second = world.world_digest_v1().expect("second V1");
    first
        .validate_contract()
        .expect("fresh V1 must satisfy its semantic wire contract");
    assert_eq!(
        first, second,
        "two digests of the SAME unchanged world disagree — the oracle is not a function of the \
         world, and nothing built on it means anything"
    );
    let encoded = postcard::to_allocvec(&first).expect("encode V1");
    let decoded: WorldDigestV1 = postcard::from_bytes(&encoded).expect("decode V1");
    assert_eq!(decoded, first, "V1 postcard round-trip changed the oracle");
    decoded
        .validate_contract()
        .expect("Postcard round trip must retain a valid V1");
}

#[test]
fn a_food_draw_moves_only_the_food_rng_domain() {
    let config = ScriptBotsConfig {
        rng_seed: Some(0xD04A_1A5E),
        ..ScriptBotsConfig::default()
    };
    let control = WorldState::new(config.clone()).expect("control world");
    let mut food_advanced = WorldState::new(config).expect("food-advanced world");

    let before = control.world_digest_v1().expect("control V1.6 digest");
    let _ = food_advanced
        .rng(RngDomain::Food)
        .expect("Food-domain RNG access")
        .next_u64();
    let after = food_advanced
        .world_digest_v1()
        .expect("food-advanced V1.6 digest");

    assert_ne!(
        before.rng.domains.get(RngDomain::Food),
        after.rng.domains.get(RngDomain::Food),
        "advancing the Food stream did not move its domain digest"
    );
    assert_eq!(
        before.rng.domains.get(RngDomain::Mutation),
        after.rng.domains.get(RngDomain::Mutation),
        "a Food draw perturbed the Mutation-domain continuation"
    );
    for domain in RngDomain::ALL {
        if domain == RngDomain::Food {
            continue;
        }
        assert_eq!(
            before.rng.domains.get(domain),
            after.rng.domains.get(domain),
            "a Food draw perturbed the {} RNG domain",
            domain.tag()
        );
    }
    assert_ne!(
        before.rng.overall, after.rng.overall,
        "the RNG aggregate ignored the changed Food checkpoint"
    );
    assert_ne!(
        before.overall, after.overall,
        "the world aggregate ignored the changed RNG aggregate"
    );

    assert_eq!(before.schema, after.schema);
    assert_eq!(before.codec_version, after.codec_version);
    assert_eq!(before.algorithm, after.algorithm);
    assert_eq!(before.tick, after.tick);
    assert_eq!(before.agents, after.agents);
    assert_eq!(before.brains, after.brains);
    assert_eq!(before.food, after.food);
    assert_eq!(before.terrain, after.terrain);
    assert_eq!(before.hydrology, after.hydrology);
    assert_eq!(before.counters, after.counters);
    assert_eq!(before.brain_registry, after.brain_registry);
    assert_eq!(before.config, after.config);
    assert_eq!(before.effects, after.effects);
    assert_eq!(before.derived_transition, after.derived_transition);
    assert_eq!(before.origins, after.origins);
    assert_eq!(
        before.evaluator_state_covered,
        after.evaluator_state_covered
    );
    assert_eq!(before.uncovered_families, after.uncovered_families);
    assert_eq!(before.factory_state_covered, after.factory_state_covered);
    assert_eq!(
        before.uncovered_factory_families,
        after.uncovered_factory_families
    );
    assert_eq!(before.agent_identity, after.agent_identity);
}

// bd-tqpj: the monolithic wire test keeps every legacy-contract rejection case in one reviewed unit.
#[allow(clippy::too_many_lines)]
#[test]
fn v1_6_wire_is_exact_and_rejects_older_contracts() {
    #[derive(Serialize)]
    struct LegacyWorldDigestV1_2 {
        schema: String,
        codec_version: u16,
        algorithm: String,
        tick: scriptbots_core::Tick,
        overall: String,
        agents: String,
        brains: String,
        food: String,
        terrain: String,
        hydrology: Option<String>,
        rng: String,
        counters: String,
        brain_registry: String,
        config: String,
        effects: String,
        derived_transition: String,
        origins: String,
        evaluator_state_covered: bool,
        uncovered_families: Vec<String>,
        factory_state_covered: bool,
        uncovered_factory_families: Vec<String>,
        agent_identity: String,
    }

    let digest = world_with_brain_seed(17, 2)
        .world_digest_v1()
        .expect("V1.6 wire fixture");
    let json = serde_json::to_value(&digest).expect("encode V1.6 JSON");
    let json_round_trip: WorldDigestV1 =
        serde_json::from_value(json.clone()).expect("decode V1.6 JSON");
    assert_eq!(json_round_trip, digest);
    json_round_trip
        .validate_contract()
        .expect("JSON round trip must retain a valid V1");
    let keys: BTreeSet<String> = json
        .as_object()
        .expect("V1.6 JSON object")
        .keys()
        .cloned()
        .collect();
    let expected: BTreeSet<String> = [
        "schema",
        "codec_version",
        "algorithm",
        "tick",
        "overall",
        "agents",
        "brains",
        "food",
        "terrain",
        "hydrology",
        "rng",
        "counters",
        "brain_registry",
        "config",
        "effects",
        "derived_transition",
        "origins",
        "evaluator_state_covered",
        "uncovered_families",
        "factory_state_covered",
        "uncovered_factory_families",
        "agent_identity",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(keys, expected);
    let rng = json["rng"].as_object().expect("V1.6 RNG digest object");
    let rng_keys: BTreeSet<String> = rng.keys().cloned().collect();
    let expected_rng_keys: BTreeSet<String> = ["overall", "domains"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        rng_keys, expected_rng_keys,
        "V1.6 RNG diagnostics must carry exactly one aggregate and one domain map"
    );
    let domain_keys: BTreeSet<String> = rng
        .get("domains")
        .and_then(serde_json::Value::as_object)
        .expect("V1.6 RNG domain map")
        .keys()
        .cloned()
        .collect();
    let expected_domain_keys: BTreeSet<String> = RngDomain::ALL
        .into_iter()
        .map(|domain| domain.tag().to_owned())
        .collect();
    assert_eq!(domain_keys, expected_domain_keys);

    let mut missing_domain = json.clone();
    missing_domain["rng"]["domains"]
        .as_object_mut()
        .expect("mutable V1.6 RNG domains")
        .remove(RngDomain::Food.tag());
    assert!(
        serde_json::from_value::<WorldDigestV1>(missing_domain).is_err(),
        "an RNG digest missing the Food field decoded successfully"
    );
    let mut unknown_domain = json.clone();
    unknown_domain["rng"]["domains"]
        .as_object_mut()
        .expect("mutable V1.6 RNG domains")
        .insert(
            "future-domain".to_owned(),
            serde_json::Value::String("0000000000000000".to_owned()),
        );
    assert!(
        serde_json::from_value::<WorldDigestV1>(unknown_domain).is_err(),
        "an RNG digest with an unknown domain field decoded successfully"
    );

    for required in [
        "codec_version",
        "config",
        "effects",
        "derived_transition",
        "origins",
        "factory_state_covered",
        "uncovered_factory_families",
    ] {
        let mut missing = json.clone();
        missing
            .as_object_mut()
            .expect("mutable V1.6 JSON")
            .remove(required);
        assert!(
            serde_json::from_value::<WorldDigestV1>(missing).is_err(),
            "missing required field {required} decoded successfully"
        );
    }
    let mut unknown = json;
    unknown
        .as_object_mut()
        .expect("mutable V1.6 JSON")
        .insert("unknown".to_owned(), serde_json::Value::Bool(true));
    assert!(serde_json::from_value::<WorldDigestV1>(unknown).is_err());

    let mut wrong_schema = digest.clone();
    wrong_schema.schema = "scriptbots.world-digest.v1".to_owned();
    assert!(matches!(
        wrong_schema.validate_contract(),
        Err(WorldDigestV1ContractError::Schema { .. })
    ));
    let mut adapter_blind_v1_3 = digest.clone();
    adapter_blind_v1_3.schema = "scriptbots.world-digest.v1.3".to_owned();
    adapter_blind_v1_3.codec_version = 3;
    assert!(
        adapter_blind_v1_3.validate_contract().is_err(),
        "an adapter-blind V1.3 contract satisfied the V1.6 identity boundary"
    );
    let mut wrong_codec = digest.clone();
    wrong_codec.codec_version += 1;
    assert!(matches!(
        wrong_codec.validate_contract(),
        Err(WorldDigestV1ContractError::CodecVersion { .. })
    ));
    let mut wrong_algorithm = digest.clone();
    wrong_algorithm.algorithm = "other".to_owned();
    assert!(matches!(
        wrong_algorithm.validate_contract(),
        Err(WorldDigestV1ContractError::Algorithm { .. })
    ));
    let mut wrong_identity = digest.clone();
    wrong_identity.agent_identity = "AgentId".to_owned();
    assert!(matches!(
        wrong_identity.validate_contract(),
        Err(WorldDigestV1ContractError::AgentIdentity { .. })
    ));
    let mut changed_tick = digest.clone();
    changed_tick.tick = changed_tick.tick.next();
    assert!(matches!(
        changed_tick.validate_contract(),
        Err(WorldDigestV1ContractError::Overall)
    ));
    let mut invalid_digest = digest.clone();
    invalid_digest.config = "NOT-A-DIGEST".to_owned();
    assert!(matches!(
        invalid_digest.validate_contract(),
        Err(WorldDigestV1ContractError::DigestFormat { field: "config" })
    ));
    let mut inconsistent_coverage = digest.clone();
    inconsistent_coverage.factory_state_covered = false;
    assert!(matches!(
        inconsistent_coverage.validate_contract(),
        Err(WorldDigestV1ContractError::Coverage {
            coverage: "factory"
        })
    ));

    let legacy = LegacyWorldDigestV1_2 {
        schema: "scriptbots.world-digest.v1.2".to_owned(),
        codec_version: 2,
        algorithm: digest.algorithm.clone(),
        tick: digest.tick,
        overall: digest.overall.clone(),
        agents: digest.agents.clone(),
        brains: digest.brains.clone(),
        food: digest.food.clone(),
        terrain: digest.terrain.clone(),
        hydrology: digest.hydrology.clone(),
        rng: digest.rng.overall.clone(),
        counters: digest.counters.clone(),
        brain_registry: digest.brain_registry.clone(),
        config: digest.config.clone(),
        effects: digest.effects.clone(),
        derived_transition: digest.derived_transition.clone(),
        origins: digest.origins.clone(),
        evaluator_state_covered: digest.evaluator_state_covered,
        uncovered_families: digest.uncovered_families.clone(),
        factory_state_covered: digest.factory_state_covered,
        uncovered_factory_families: digest.uncovered_factory_families.clone(),
        agent_identity: digest.agent_identity,
    };
    let legacy_json = serde_json::to_value(&legacy).expect("encode legacy V1.2 JSON fixture");
    assert!(
        serde_json::from_value::<WorldDigestV1>(legacy_json).is_err(),
        "single-stream JSON V1.2 payload decoded as V1.6"
    );
    let legacy = postcard::to_allocvec(&legacy).expect("encode legacy V1.2 fixture");
    if let Ok(decoded) = postcard::from_bytes::<WorldDigestV1>(&legacy) {
        assert!(
            decoded.validate_contract().is_err(),
            "single-stream positional V1.2 payload satisfied the V1.6 contract"
        );
    }
}

#[test]
fn future_scientific_config_changes_only_the_config_lane() {
    let left = world_with_brain_seed(11, 4);
    let mut right = world_with_brain_seed(11, 4);
    let mut changed = right.config().clone();
    changed.bot_speed += 0.125;
    right
        .apply_config_update(changed)
        .expect("future-science config update");

    let before = left.world_digest_v1().expect("config control V1");
    let after = right.world_digest_v1().expect("config changed V1");
    assert_ne!(before.config, after.config);
    assert_ne!(before.overall, after.overall);
    assert_eq!(before.agents, after.agents);
    assert_eq!(before.brains, after.brains);
    assert_eq!(before.food, after.food);
    assert_eq!(before.terrain, after.terrain);
    assert_eq!(before.hydrology, after.hydrology);
    assert_eq!(before.rng, after.rng);
    assert_eq!(before.counters, after.counters);
    assert_eq!(before.brain_registry, after.brain_registry);
    assert_eq!(before.effects, after.effects);
    assert_eq!(before.derived_transition, after.derived_transition);
}

#[test]
fn an_active_effect_changes_only_the_effects_lane() {
    let mut control = world_with_brain_seed(13, 4);
    let mut drought = world_with_brain_seed(13, 4);
    drought
        .enqueue_intervention(Intervention::Drought {
            region: Region::All,
            ticks: 2,
            growth_scale: 1.0,
        })
        .expect("neutral drought");
    control.step().expect("control tick");
    drought.step().expect("drought tick");

    let before = control.world_digest_v1().expect("effect control V1");
    let after = drought.world_digest_v1().expect("effect changed V1");
    assert_ne!(before.effects, after.effects);
    assert_ne!(before.overall, after.overall);
    assert_eq!(before.config, after.config);
    assert_eq!(before.agents, after.agents);
    assert_eq!(before.brains, after.brains);
    assert_eq!(before.food, after.food);
    assert_eq!(before.terrain, after.terrain);
    assert_eq!(before.hydrology, after.hydrology);
    assert_eq!(before.rng, after.rng);
    assert_eq!(before.counters, after.counters);
    assert_eq!(before.brain_registry, after.brain_registry);
    assert_eq!(before.derived_transition, after.derived_transition);
}

#[test]
fn a_live_world_moves_and_the_lanes_say_where() {
    // The diagnostic value of keeping the lanes separate, on a real tick rather than a synthetic
    // poke. When two runs disagree, `overall` tells you only THAT they differ; the lanes tell you
    // WHERE — the difference between a bug you can find in an hour and one you cannot find at all.
    let mut world = world_with_brain_seed(5, 8);
    let before = world.world_digest_v1().expect("v1");

    for _ in 0..25 {
        world.step().expect("step");
    }
    let after = world.world_digest_v1().expect("v1");

    assert_ne!(
        before.overall, after.overall,
        "twenty-five ticks of a live world left the digest unchanged — the oracle is not \
         observing the simulation at all"
    );

    // The RNG lane must move: a stepped world has drawn from its domain streams, and two worlds
    // whose domain checkpoints stand at different points have different futures from the very
    // next stochastic decision onward. v1 encodes every RESTORABLE checkpoint (domain derivation
    // and generator identities included), not v0's four-draw probe.
    assert_ne!(
        before.rng, after.rng,
        "the RNG lane did not move across 25 ticks, so the digest cannot tell apart two worlds \
         whose streams are poised at different points"
    );

    // The counters lane must move: ticks and allocation counters are exactly what it encodes.
    assert_ne!(
        before.counters, after.counters,
        "the counters lane did not move across 25 ticks"
    );

    // Anti-vacuity: the digest must not be a hash of the tick number alone. The bodies must have
    // moved too, or the lanes are not measuring the world.
    assert_ne!(
        before.agents, after.agents,
        "no agent body changed across 25 ticks of a live simulation — the agents lane is not \
         observing the agents"
    );
}
