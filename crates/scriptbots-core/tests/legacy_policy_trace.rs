//! DSR differential cases against the compiled, preserved ScriptBots world.

use std::collections::BTreeMap;

use scriptbots_brain::mlp::{MlpBrain, MlpBrainFamily};
use scriptbots_core::{
    AgentData, AgentId, AgentRuntime, BrainBinding, BrainRunner, DynamicAgentVisuals, Generation,
    INPUT_SIZE, MutationRates, OUTPUT_SIZE, Position, ScriptBotsConfig, Tick, WorldState,
    channels::OutputChannel, legacy_temperature_health_drain,
};
use serde_json::{Value, json};

// Subtracting two observed f32 health/counter values amplifies roundoff.
// The larger tolerance is for a whole-unit budget, never a count or identity.
const RESOURCE_TOLERANCE: f32 = 2.0e-6;
const TOPOLOGY_TOLERANCE: f32 = 0.001;

struct Trace(BTreeMap<(String, String), Value>);

impl Trace {
    fn captured() -> Self {
        let path = std::env::var_os("SCRIPTBOTS_LEGACY_TRACE").expect("captured C++ trace path");
        let contents = std::fs::read_to_string(path).expect("read captured C++ ecology trace");
        let mut lines = contents.lines();
        let header: Value = serde_json::from_str(lines.next().expect("trace header"))
            .expect("valid capture header");
        assert_eq!(header["schema"], "scriptbots.legacy-mechanics.v1");
        assert_eq!(header["fixtures"], "ecology-v2");
        assert_eq!(header["seed"], 42);
        assert_eq!(header["rng"], "libc-rand-seed42-polar", "C++ RNG policy");
        assert_eq!(header["brain"], "MLP");
        assert_eq!(
            header["original_tree"],
            std::env::var("SCRIPTBOTS_LEGACY_ORIGINAL_TREE").expect("pinned original tree"),
            "original source tree"
        );
        assert_eq!(
            [header["width"].as_u64(), header["height"].as_u64()],
            [Some(6000), Some(3000)]
        );
        number(&header, "radius", 10.0);
        number(&header, "speed", 0.3);
        number(&header, "boost", 2.0);

        let mut rows = BTreeMap::new();
        for line in lines {
            let row: Value = serde_json::from_str(line).expect("valid capture row");
            let mechanic = row["mechanic"].as_str().expect("mechanic");
            let case = row["case"].as_str().unwrap_or("");
            assert!(
                rows.insert((mechanic.to_owned(), case.to_owned()), row)
                    .is_none(),
                "duplicate captured fixture"
            );
        }
        Self(rows)
    }

    fn take(&mut self, mechanic: &str, case: &str) -> Value {
        self.0
            .remove(&(mechanic.to_owned(), case.to_owned()))
            .unwrap_or_else(|| panic!("missing fixture {mechanic}/{case}"))
    }
}

fn resource(label: &str, actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= RESOURCE_TOLERANCE,
        "{label}: expected {expected:.9}, observed {actual:.9}"
    );
}

fn f32_value(value: &Value) -> f32 {
    serde_json::from_value(value.clone()).expect("captured f32 field")
}

fn number(row: &Value, field: &str, expected: f32) {
    resource(field, f32_value(&row[field]), expected);
}

fn record(cpp: Value, policy: &str, rust: Value) {
    println!(
        "legacy-policy {}",
        json!({
            "mechanic": cpp["mechanic"],
            "case": cpp["case"].as_str().unwrap_or(""),
            "policy": policy,
            "cpp": cpp,
            "rust": rust,
        })
    );
}

fn isolated() -> ScriptBotsConfig {
    ScriptBotsConfig {
        rng_seed: Some(42),
        closed: true,
        food_respawn_interval: 0,
        food_growth_rate: 0.0,
        food_decay_rate: 0.0,
        food_diffusion_rate: 0.0,
        food_intake_rate: 0.0,
        food_waste_rate: 0.0,
        food_transfer_rate: 0.0,
        metabolism_drain: 0.0,
        movement_drain: 0.0,
        reproduction_rate_herbivore: 0.0,
        reproduction_rate_carnivore: 0.0,
        reproduction_attempt_chance: 0.0,
        population_spawn_interval: 0,
        chart_flush_interval: 0,
        ..ScriptBotsConfig::default()
    }
}

/// Imposed actuator inputs isolate mechanics while the normal world still runs
/// sense, brain, actuation, ecology, and lifecycle stages in production order.
struct Controls([f32; OUTPUT_SIZE]);

impl BrainRunner for Controls {
    fn kind(&self) -> &str {
        "legacy-mechanics-controls"
    }

    fn tick(&mut self, _inputs: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
        self.0
    }
}

fn controls(wheel: f32, spike: bool, boost: bool, give: bool) -> BrainBinding {
    let mut values = [0.0; OUTPUT_SIZE];
    values[OutputChannel::WheelLeft.index()] = wheel;
    values[OutputChannel::WheelRight.index()] = wheel;
    values[OutputChannel::SpikeTarget.index()] = f32::from(spike);
    values[OutputChannel::Boost.index()] = f32::from(boost);
    values[OutputChannel::GiveIntent.index()] = f32::from(give);
    BrainBinding::with_runner(Box::new(Controls(values)))
}

fn body(x: f32, y: f32, health: f32) -> AgentData {
    AgentData {
        position: Position::new(x, y),
        health,
        ..AgentData::default()
    }
}

fn spawn(
    world: &mut WorldState,
    data: AgentData,
    configure: impl FnOnce(&mut AgentRuntime),
) -> AgentId {
    world
        .try_spawn_agent_with(data, |runtime| {
            runtime.energy = 1.0;
            runtime.herbivore_tendency = 1.0;
            runtime.reproduction_counter = 0.0;
            runtime.brain = controls(0.0, false, false, false);
            configure(runtime);
        })
        .expect("seed fixture before the first tick")
}

fn health(world: &WorldState, agent: AgentId) -> f32 {
    world.agents().snapshot(agent).expect("live agent").health
}

fn energy(world: &WorldState, agent: AgentId) -> f32 {
    world.agent_runtime(agent).expect("live reserve").energy
}

fn metabolism(trace: &mut Trace) {
    let cpp = trace.take("metabolism", "");
    assert_eq!(cpp["tick"], 1);
    let ordinary = f32_value(&cpp["ordinary_health"]);
    let boosted = f32_value(&cpp["boosted_health"]);
    assert!(boosted < ordinary - RESOURCE_TOLERANCE);
    let mut world = WorldState::new(ScriptBotsConfig {
        metabolism_drain: 0.0002,
        ..isolated()
    })
    .expect("metabolism world");
    let idle = spawn(&mut world, body(100.0, 100.0, 1.0), |_| {});
    let boost = spawn(&mut world, body(3000.0, 100.0, 1.0), |runtime| {
        runtime.brain = controls(0.0, false, true, false);
    });
    assert_eq!(world.step().expect("metabolism tick").tick, Tick(1));
    let healths = [health(&world, idle), health(&world, boost)];
    let reserves = [energy(&world, idle), energy(&world, boost)];
    for value in healths.into_iter().chain(reserves) {
        resource("Rust default basal debit", value, ordinary);
    }
    // AgentData::boost is the historical checkpoint field. Observe the live
    // actuator output here, through the same projection a renderer receives.
    let boost_outputs = [idle, boost].map(|id| {
        let runtime = world.agent_runtime(id).expect("live agent");
        DynamicAgentVisuals::capture(runtime).boost_output
    });
    resource("idle boost command", boost_outputs[0], 0.0);
    resource("active boost command", boost_outputs[1], 1.0);
    record(
        cpp,
        "boost-policy",
        json!({
            "health":healths,"energy":reserves,"boost_outputs":boost_outputs
        }),
    );
}

fn temperature(trace: &mut Trace) {
    let cpp = trace.take("temperature", "");
    assert_eq!(cpp["tick"], 1);
    number(&cpp, "x", 3000.0);
    number(&cpp, "rate", 0.005);
    let preferences = [0.25, 0.8];
    assert_eq!(
        serde_json::from_value::<[f32; 2]>(cpp["preferences"].clone()).expect("temperature inputs"),
        preferences
    );
    let mut world = WorldState::new(ScriptBotsConfig {
        metabolism_drain: 0.0002,
        temperature_discomfort_rate: 0.005,
        ..isolated()
    })
    .expect("temperature world");
    let agents = [
        spawn(&mut world, body(3000.0, 100.0, 1.0), |r| {
            r.temperature_preference = preferences[0]
        }),
        spawn(&mut world, body(3000.0, 300.0, 1.0), |r| {
            r.temperature_preference = preferences[1]
        }),
    ];
    assert_eq!(world.step().expect("temperature tick").tick, Tick(1));
    let observed = agents.map(|id| health(&world, id));
    let basal = 1.0 - 0.0002;
    for (index, preference) in preferences.into_iter().enumerate() {
        let legacy = basal - legacy_temperature_health_drain(0.5, preference, 0.005);
        resource(
            "C++ temperature formula",
            f32_value(&cpp["health"][index]),
            legacy,
        );
        let band = world.config().temperature_comfort_band;
        let excess = (preference - band).max(0.0);
        resource(
            "Rust continuous thermal dose",
            observed[index],
            basal - 0.005 * excess * excess,
        );
        resource(
            "separate reserve has the same thermal debit",
            energy(&world, agents[index]),
            observed[index],
        );
    }
    assert!(observed[1] < observed[0] && observed[1] > f32_value(&cpp["health"][1]));
    record(
        cpp,
        "temperature-ramp",
        json!({"health":observed, "energy":agents.map(|id| energy(&world, id))}),
    );
}

fn grazing(trace: &mut Trace) {
    for (case, wheel, starting_health) in [
        ("still", 0.0, 1.0),
        ("moving", 1.0, 1.0),
        ("full", 0.0, 2.0),
    ] {
        let cpp = trace.take("grazing", case);
        number(&cpp, "wheel", wheel);
        number(&cpp, "initial_health", starting_health);
        number(&cpp, "initial_food", 0.2);
        let mut world = WorldState::new(ScriptBotsConfig {
            food_intake_rate: 0.002,
            food_waste_rate: 0.001,
            reproduction_fertility_bonus: 0.0,
            ..isolated()
        })
        .expect("grazing world");
        let cell = 2 * world.food().width() as usize + 2;
        world
            .try_update_food(|cells| cells[cell] = 0.2)
            .expect("seed the matched cell");
        let nutrient = world
            .food_profile(2, 2)
            .expect("grazed cell profile")
            .nutrient_density;
        let id = spawn(&mut world, body(110.0, 110.0, starting_health), |r| {
            r.brain = controls(wheel, false, false, false);
        });
        assert_eq!(world.step().expect("grazing tick").tick, Tick(1));
        let intake = f32_value(&cpp["health"]) - starting_health;
        let progress = world
            .agent_runtime(id)
            .expect("grazer runtime")
            .reproduction_counter;
        let food = world.food().cells()[cell];
        resource("food removed from same cell", food, f32_value(&cpp["food"]));
        resource(
            "feeding preserves direction-adjusted reproduction gain",
            progress,
            7.0 - f32_value(&cpp["reproduction_counter"]),
        );
        resource(
            "Rust carries grazed nutrients in reserve",
            energy(&world, id) - 1.0,
            intake * (0.5 + 0.5 * nutrient),
        );
        resource("grazing Rust health", health(&world, id), starting_health);
        if case == "full" {
            resource("full agents leave food intact", food, 0.2);
            resource("full agents earn no reproduction progress", progress, 0.0);
        } else {
            assert!(intake > RESOURCE_TOLERANCE && food < 0.2);
        }
        record(
            cpp,
            "grazing-reserve",
            json!({"health":health(&world, id), "energy":energy(&world, id), "reproduction_progress":progress,"food":food}),
        );
    }
}

fn sharing(trace: &mut Trace) {
    for (case, input, cpp_transfer, rust_transfer) in [
        ("interior", [100.0, 125.0, 1.0], [0.001, 0.001], 0.001),
        ("saturated", [100.0, 125.0, 2.0], [0.001, 0.0], 0.0),
        ("across-seam", [2.0, 5998.0, 1.0], [0.0, 0.0], 0.001),
        ("radius-equality", [100.0, 150.0, 1.0], [0.0, 0.0], 0.001),
    ] {
        let cpp = trace.take("sharing", case);
        assert_eq!(
            serde_json::from_value::<[f32; 3]>(cpp["input"].clone()).expect("sharing inputs"),
            input
        );
        let [x, neighbor_x, neighbor_reserve] = input;
        resource(
            "C++ donor debit",
            1.0 - f32_value(&cpp["health"][0]),
            cpp_transfer[0],
        );
        resource(
            "C++ received health",
            f32_value(&cpp["health"][1]) - neighbor_reserve,
            cpp_transfer[1],
        );
        let mut world = WorldState::new(ScriptBotsConfig {
            food_transfer_rate: 0.001,
            ..isolated()
        })
        .expect("sharing world");
        let donor = spawn(&mut world, body(x, 100.0, 1.0), |r| {
            r.brain = controls(0.0, false, false, true)
        });
        let recipient = spawn(&mut world, body(neighbor_x, 100.0, neighbor_reserve), |r| {
            r.energy = neighbor_reserve
        });
        assert_eq!(world.step().expect("sharing tick").tick, Tick(1));
        let reserves = [energy(&world, donor), energy(&world, recipient)];
        let healths = [health(&world, donor), health(&world, recipient)];
        resource(
            "Rust conserved donor debit",
            1.0 - reserves[0],
            rust_transfer,
        );
        resource(
            "Rust conserved recipient credit",
            reserves[1] - neighbor_reserve,
            rust_transfer,
        );
        resource("Rust donor retains health", healths[0], 1.0);
        resource(
            "Rust recipient retains health",
            healths[1],
            neighbor_reserve,
        );
        record(
            cpp,
            "sharing-conservation-and-torus",
            json!({"health":healths, "energy":reserves}),
        );
    }
}

fn food_and_population(trace: &mut Trace) {
    let cpp = trace.take("closed-empty-food", "");
    assert_eq!(cpp["tick"], 15);
    assert_eq!(cpp["before_count"], 0);
    assert_eq!(cpp["after_count"], 1);
    let cell: [u32; 2] = serde_json::from_value(cpp["cell"].clone()).expect("refilled C++ cell");
    assert!(cell[0] < 120 && cell[1] < 60);
    number(&cpp, "amount", 0.5);
    let occupied = |world: &WorldState| world.food().cells().iter().filter(|&&v| v > 0.0).count();
    let mut periodic = WorldState::new(ScriptBotsConfig {
        food_respawn_interval: 15,
        food_capacity_base: 1.0,
        food_capacity_fertility: 0.0,
        ..isolated()
    })
    .expect("periodic-only world");
    for tick in 1..15 {
        let event = periodic.step().expect("pre-refill tick");
        assert_eq!(event.tick, Tick(tick));
        assert_eq!(event.food_respawned, None);
        assert_eq!(occupied(&periodic), 0);
    }
    let refill = periodic.step().expect("refill tick");
    let (x, y) = refill
        .food_respawned
        .expect("refills on the fifteenth tick");
    assert_eq!(occupied(&periodic), 1);
    let amount = periodic.food().get(x, y).expect("reported refill cell");
    resource("periodic refill amount", amount, f32_value(&cpp["amount"]));
    let mut continuous = WorldState::new(ScriptBotsConfig {
        food_growth_rate: ScriptBotsConfig::default().food_growth_rate,
        ..isolated()
    })
    .expect("continuous growth world");
    let growth = continuous
        .step()
        .expect("growth begins before refill")
        .food_respawned;
    assert_eq!(growth, None);
    assert!(occupied(&continuous) > 1);
    record(
        cpp,
        "food-refill-and-continuous-growth",
        json!({
            "periodic_tick":refill.tick.0,"periodic_cell":[x,y],
            "periodic_amount":amount,"periodic_occupied":occupied(&periodic),
            "continuous_tick1_occupied":occupied(&continuous),"rng":"independent-domain-seed42"
        }),
    );

    let cpp = trace.take("open-population-floor", "");
    assert_eq!(
        [
            cpp["tick"].as_u64(),
            cpp["before"].as_u64(),
            cpp["floor"].as_u64(),
            cpp["after"].as_u64()
        ],
        [Some(1), Some(1), Some(70), Some(2)]
    );
    let mut open = WorldState::new(ScriptBotsConfig {
        closed: false,
        ..isolated()
    })
    .expect("open world");
    spawn(&mut open, body(100.0, 100.0, 1.0), |_| {});
    assert_eq!(open.step().expect("open world tick").tick, Tick(1));
    assert_eq!(open.config().population_minimum, 0);
    assert_eq!(open.agents().len(), 1);
    record(
        cpp,
        "open-population-floor",
        json!({"after":open.agents().len(),"floor":open.config().population_minimum}),
    );
}

#[allow(
    clippy::too_many_lines,
    reason = "one matched fixture loop compares combat and the downstream rewards from that same tick"
)]
fn combat_and_carcass(trace: &mut Trace) {
    for (case, tick, age, prey_x, prey_health, cpp_living, rust_living) in [
        ("odd", 1, 5, 114.0, 0.3, 3, 2),
        ("young-kill", 2, 2, 114.0, 0.3, 2, 2),
        ("mature-kill", 2, 5, 114.0, 0.3, 2, 2),
        ("natural-death", 2, 5, 114.0, 0.0001, 2, 2),
        ("long-reach", 2, 5, 130.0, 0.3, 3, 2),
        ("damage", 2, 5, 114.0, 2.0, 3, 3),
    ] {
        let cpp = trace.take("combat-and-carcass", case);
        assert_eq!(cpp["tick"].as_u64(), Some(tick));
        assert_eq!(cpp["prey_age"].as_u64(), Some(u64::from(age)));
        assert_eq!(cpp["living"].as_u64(), Some(cpp_living));
        number(&cpp, "prey_x", prey_x);
        number(&cpp, "prey_initial_health", prey_health);
        let mut world = WorldState::new(ScriptBotsConfig {
            metabolism_drain: 0.0002,
            ..isolated()
        })
        .expect("combat world");
        let hunter = spawn(&mut world, body(100.0, 100.0, 0.5), |r| {
            r.herbivore_tendency = 0.0
        });
        let prey = spawn(&mut world, body(prey_x, 100.0, 1.0), |_| {});
        let watcher = spawn(&mut world, body(145.0, 100.0, 1.0), |r| {
            r.herbivore_tendency = 0.5
        });
        // C++ seeds the state immediately before the named boundary. For tick 2
        // let Rust advance one inert tick, then set that identical preimage.
        if tick == 2 {
            drop(world.step().expect("inert first tick"));
        }
        let natural = case == "natural-death";
        assert!(
            world
                .try_update_agent(hunter, |data, runtime| {
                    data.health = 0.5;
                    data.spike_length = if natural { 0.0 } else { 0.75 };
                    runtime.energy = 1.0;
                    runtime.brain = controls(f32::from(!natural), !natural, false, false);
                })
                .expect("arm the hunter at the compared boundary")
        );
        assert!(
            world
                .try_update_agent(prey, |data, runtime| {
                    data.health = prey_health;
                    data.age = age;
                    runtime.energy = 1.0;
                })
                .expect("match the prey's initial health and age")
        );
        assert!(
            world
                .try_update_agent(watcher, |data, runtime| {
                    data.health = 1.0;
                    runtime.energy = 1.0;
                })
                .expect("match the bystander's reserve")
        );
        assert_eq!(world.step().expect("compared combat tick").tick, Tick(tick));
        assert_eq!(world.agents().len(), rust_living);
        assert_eq!(world.last_spike_hits(), u32::from(!natural));
        let spike = world
            .agents()
            .snapshot(hunter)
            .expect("living hunter")
            .spike_length;
        let observed_prey = world.agents().snapshot(prey).map(|agent| agent.health);
        let policy = match case {
            "odd" | "long-reach" => {
                assert!(f32_value(&cpp["prey_health"]) > 0.0);
                assert!(observed_prey.is_none() && spike > 0.0 && spike < 0.2);
                if case == "long-reach" {
                    let hunter_x = world.agents().snapshot(hunter).expect("hunter").position.x;
                    assert!(prey_x - hunter_x > 20.0 + TOPOLOGY_TOLERANCE);
                }
                "combat-cadence-and-reach"
            }
            "damage" => {
                let rust_health = observed_prey.expect("Rust nonlethal prey");
                assert!(rust_health < 1.99 && rust_health > f32_value(&cpp["prey_health"]));
                number(&cpp, "spike", 0.0);
                resource("Rust retracts to one quarter", spike, 0.755 * 0.25);
                "damage-and-retraction"
            }
            _ => {
                assert!(observed_prey.is_none());
                number(&cpp, "spike", 0.0);
                let cpp_gain = f32_value(&cpp["bystander_health"]) - (1.0 - 0.0002);
                let cpp_progress = 7.0 - f32_value(&cpp["bystander_reproduction_counter"]);
                let progress = world
                    .agent_runtime(watcher)
                    .expect("bystander")
                    .reproduction_counter;
                resource(
                    "same age-scaled health share",
                    health(&world, watcher),
                    f32_value(&cpp["bystander_health"]),
                );
                resource("same age-scaled reproduction share", progress, cpp_progress);
                resource(
                    "separate Rust reserve reward",
                    energy(&world, watcher),
                    1.0 - 0.0002 + 0.5 * cpp_gain,
                );
                if natural {
                    resource(
                        "terminal health alone earns no carcass reward",
                        progress,
                        0.0,
                    );
                    resource("natural death leaves no extended spike", spike, 0.0);
                } else {
                    assert!(cpp_gain > 0.0 && cpp_progress > 0.0);
                    resource("Rust retracts to one quarter", spike, 0.755 * 0.25);
                }
                "carcass-eligibility-and-share"
            }
        };
        record(
            cpp,
            policy,
            json!({
                "living":world.agents().len(),"spike_hits":world.last_spike_hits(),
                "spike":spike,"prey_health":observed_prey,"bystander_health":health(&world, watcher),
                "bystander_energy":energy(&world, watcher),
                "bystander_reproduction_progress":world.agent_runtime(watcher).expect("bystander runtime").reproduction_counter
            }),
        );
    }
}

fn inheritance(trace: &mut Trace) {
    for (case, rate, with_partner) in [
        ("clone", 0.0, false),
        ("mutate", 0.08, false),
        ("neighbor-present", 0.0, true),
    ] {
        let cpp = trace.take("asexual-mlp-birth", case);
        number(&cpp, "mutation_rate", rate);
        assert_eq!(cpp["children"], 2);
        assert_eq!(cpp["founders"].as_u64(), Some(1 + u64::from(with_partner)));
        let offspring = cpp["offspring"].as_array().expect("two captured offspring");
        assert_eq!(offspring.len(), 2);
        for (index, child) in offspring.iter().enumerate() {
            assert_eq!(child["generation"], 5);
            assert_eq!(child["hybrid"], 0);
            assert_eq!(
                child["id"].as_u64(),
                Some(2 + u64::from(with_partner) + index as u64)
            );
            let changed = child["changed_nodes"]
                .as_u64()
                .expect("C++ genome change count");
            assert_eq!(changed > 0, rate > 0.0);
            assert!(changed <= 200);
        }

        let mut world = WorldState::new(ScriptBotsConfig {
            reproduction_cooldown: 1,
            reproduction_attempt_interval: 1,
            reproduction_attempt_chance: 1.0,
            reproduction_partner_chance: f32::from(with_partner),
            reproduction_meta_mutation_chance: 0.0,
            reproduction_spawn_jitter: 0.0,
            ..isolated()
        })
        .expect("reproduction world");
        let family = world
            .register_brain_family(MlpBrain::KIND.as_str(), Box::new(MlpBrainFamily::new()))
            .expect("production MLP adapter");
        let parent = world
            .try_spawn_agent_with(
                AgentData {
                    generation: Generation(4),
                    ..body(600.0, 300.0, 1.0)
                },
                |r| {
                    r.energy = 1.0;
                    r.reproduction_counter = 1.0;
                    r.mutation_rates = MutationRates {
                        primary: rate,
                        secondary: 0.1,
                    };
                },
            )
            .expect("MLP parent");
        assert!(
            world
                .bind_agent_brain(parent, family)
                .expect("bind parent MLP")
        );
        let partner = with_partner.then(|| {
            let id = world
                .try_spawn_agent_with(
                    AgentData {
                        age: 25,
                        ..body(625.0, 300.0, 1.0)
                    },
                    |r| r.reproduction_counter = 0.0,
                )
                .expect("oldest potential partner");
            assert!(
                world
                    .bind_agent_brain(id, family)
                    .expect("bind partner MLP")
            );
            id
        });
        assert_eq!(world.step().expect("reproduction tick").tick, Tick(1));
        assert_eq!(
            world
                .history()
                .next_back()
                .expect("reproduction summary")
                .births,
            1
        );
        let mut children = world
            .agents()
            .iter_handles()
            .filter(|&id| id != parent && Some(id) != partner);
        let child = children.next().expect("Rust created one child");
        assert!(children.next().is_none());
        let body = world.agents().snapshot(child).expect("offspring body");
        let runtime = world.agent_runtime(child).expect("offspring runtime");
        let parent_uid = world.agent_uid(parent).expect("parent UID");
        let partner_uid = partner.and_then(|id| world.agent_uid(id));
        assert_eq!(body.generation, Generation(5));
        assert_eq!(runtime.lineage, [Some(parent_uid), partner_uid]);
        assert_eq!(runtime.hybrid, with_partner);
        let parent_genome = world.agent_brain_genome(parent).expect("parent genome");
        let child_genome = world
            .agent_brain_genome(child)
            .expect("inherited MLP genome");
        assert_eq!(child_genome.family_id(), parent_genome.family_id());
        let genome_changed = child_genome.payload() != parent_genome.payload();
        if !with_partner {
            assert_eq!(genome_changed, rate > 0.0);
        }
        record(
            cpp,
            "single-offspring-and-optional-partner",
            json!({
                "children":1,"generation":body.generation.0,"hybrid":runtime.hybrid,
                "parents":runtime.lineage,"mutation_rate":rate,
                "genome_changed":genome_changed,"rng":"independent-agent-substreams-seed42"
            }),
        );
    }
}

#[test]
#[ignore = "DSR compiles the actual legacy engine and pins the reference trace"]
fn legacy_ecology_matches_captured_cpp_trace() {
    let mut trace = Trace::captured();
    // The existing lib tests cover these eight rows against the same artifact.
    for case in ["equal", "counter", "arc", "boost", "wrap"] {
        trace.take("locomotion", case);
    }
    for case in ["isolated", "in-range", "across-seam"] {
        trace.take("sensing", case);
    }
    metabolism(&mut trace);
    temperature(&mut trace);
    grazing(&mut trace);
    sharing(&mut trace);
    food_and_population(&mut trace);
    combat_and_carcass(&mut trace);
    inheritance(&mut trace);
    assert!(
        trace.0.is_empty(),
        "unqualified captured fixtures: {:?}",
        trace.0.keys()
    );
}
