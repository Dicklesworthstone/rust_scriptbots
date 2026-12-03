// Headless fixtures for the preserved simulator. Compile this translation unit
// with the original directory on the include path and link Agent.cpp and
// MLPBrain.cpp from there. World.cpp is included here so this is the only
// translation unit with a definition of World.
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>

#include "Agent.h"
#include "View.h"
#define private public
#include "World.h"
#undef private

// The original hard-codes this configuration value to zero. Route only that
// constant's lookup through a fixture setting so World::update can also be
// observed with the original formula enabled.
namespace conf {
float probe_temperature_rate = TEMPERATURE_DISCOMFORT;
}
#define TEMPERATURE_DISCOMFORT probe_temperature_rate
#include "World.cpp"
#undef TEMPERATURE_DISCOMFORT

#ifndef SCRIPTBOTS_LEGACY_SOURCE_TREE
#define SCRIPTBOTS_LEGACY_SOURCE_TREE "unbound"
#endif

// The original frontend keeps its World alive until process exit.
World::~World() = default;

namespace {

void reset(World& world, int tick = 0) {
    world.setClosed(true);
    world.agents.clear();
    world.modcounter = tick;
    world.idcounter = 1;
    for (auto& column : world.food) {
        std::fill(std::begin(column), std::end(column), 0.0f);
    }
}

Agent& add(World& world, float x, float y, float heading = 0) {
    world.agents.emplace_back();
    Agent& agent = world.agents.back();
    agent.id = world.idcounter++;
    agent.pos = Vector2f(x, y);
    agent.angle = heading;
    agent.health = 1.0f;
    agent.herbivore = 1.0f;
    agent.repcounter = 7.0f;
    agent.temperature_preference = 0.25f;
    return agent;
}

void locomotion(World& world, const char* name, float x, float y, float heading,
                float left, float right, bool boost) {
    reset(world, 1);
    Agent& agent = add(world, x, y, heading);
    agent.out[0] = left;
    agent.out[1] = right;
    agent.out[6] = boost ? 1.0f : 0.0f;
    world.processOutputs();
    std::cout << "{\"mechanic\":\"locomotion\",\"case\":\"" << name
              << "\",\"input\":[" << x << ',' << y << ',' << heading << ','
              << left << ',' << right << ',' << boost << "],\"result\":["
              << agent.pos.x << ',' << agent.pos.y << ',' << agent.angle << "]}\n";
}

void sensing(World& world, const char* name, float x, float neighbor_x) {
    reset(world, 7);
    add(world, x, 100);
    if (neighbor_x >= 0.0f) {
        Agent& neighbor = add(world, neighbor_x, 100);
        neighbor.health = 0.5f;
        neighbor.red = 0.75f;
        neighbor.gre = 0.5f;
        neighbor.blu = 0.25f;
        neighbor.w1 = 0.5f;
        neighbor.soundmul = 0.25f;
    }
    Agent& focal = world.agents.front();
    focal.smellmod = 1.0f;
    focal.soundmod = 1.0f;
    focal.hearmod = 1.0f;
    focal.eyesensmod = 1.0f;
    focal.bloodmod = 1.0f;
    focal.clockf1 = 10.0f;
    focal.clockf2 = 20.0f;
    focal.eyedir = {0.0f, 1.0f, 2.0f, 3.0f};
    focal.eyefov.assign(NUMEYES, 0.75f);
    world.food[static_cast<int>(x) / conf::CZ][2] = 0.25f;
    world.setInputs();
    std::cout << "{\"mechanic\":\"sensing\",\"case\":\"" << name
              << "\",\"focal_x\":" << x << ",\"neighbor_x\":" << neighbor_x
              << ",\"tick\":" << world.modcounter << ",\"inputs\":[";
    for (std::size_t i = 0; i < focal.in.size(); ++i) {
        std::cout << (i == 0 ? "" : ",") << focal.in[i];
    }
    std::cout << "]}\n";
}

void set_controls(Agent& agent, bool drive = false, bool spike = false, bool boost = false,
                  bool give = false) {
    for (MLPBox& node : agent.brain.boxes) {
        std::fill(node.w.begin(), node.w.end(), 0.0f);
        node.bias = -120.0f;
        node.kp = 1.0f;
        node.out = 0.0f;
        node.oldout = 0.0f;
    }
    agent.brain.boxes[BRAINSIZE - 1].bias = drive ? 120.0f : -120.0f;
    agent.brain.boxes[BRAINSIZE - 2].bias = drive ? 120.0f : -120.0f;
    agent.brain.boxes[BRAINSIZE - 6].bias = spike ? 120.0f : -120.0f;
    agent.brain.boxes[BRAINSIZE - 7].bias = boost ? 120.0f : -120.0f;
    agent.brain.boxes[BRAINSIZE - 9].bias = give ? 120.0f : -120.0f;
}

void metabolism(World& world) {
    reset(world);
    set_controls(add(world, 100, 100));
    set_controls(add(world, 3000, 100), false, false, true);
    world.update();
    std::cout << "{\"mechanic\":\"metabolism\",\"tick\":" << world.modcounter
              << ",\"ordinary_health\":" << world.agents[0].health
              << ",\"boosted_health\":" << world.agents[1].health << "}\n";
}

void temperature(World& world) {
    reset(world);
    constexpr float rate = 0.005f;
    conf::probe_temperature_rate = rate;
    set_controls(add(world, 3000, 100));
    Agent& cold = add(world, 3000, 300);
    cold.temperature_preference = 0.8f;
    set_controls(cold);
    world.update();
    conf::probe_temperature_rate = conf::TEMPERATURE_DISCOMFORT;
    std::cout << "{\"mechanic\":\"temperature\",\"tick\":" << world.modcounter
              << ",\"x\":3000,\"rate\":" << rate << ",\"preferences\":[0.25,0.8]"
              << ",\"health\":[" << world.agents[0].health << ',' << world.agents[1].health
              << "]}\n";
}

void grazing(World& world, const char* name, float wheel, float initial_health) {
    reset(world, 1);
    Agent& agent = add(world, 110, 110);
    agent.health = initial_health;
    agent.out[0] = agent.out[1] = wheel;
    world.food[2][2] = 0.2f;
    world.processOutputs();
    std::cout << "{\"mechanic\":\"grazing\",\"case\":\"" << name
              << "\",\"wheel\":" << wheel << ",\"initial_health\":" << initial_health
              << ",\"initial_food\":0.2,\"health\":" << agent.health
              << ",\"reproduction_counter\":" << agent.repcounter
              << ",\"food\":" << world.food[2][2] << "}\n";
}

void sharing(World& world, const char* name, float donor_x, float recipient_x,
             float recipient_health) {
    reset(world, 1);
    add(world, donor_x, 100).out[8] = 1.0f;
    add(world, recipient_x, 100).health = recipient_health;
    world.processOutputs();
    std::cout << "{\"mechanic\":\"sharing\",\"case\":\"" << name
              << "\",\"input\":[" << donor_x << ',' << recipient_x << ',' << recipient_health
              << "],\"health\":[" << world.agents[0].health << ',' << world.agents[1].health
              << "]}\n";
}

void open_world(World& world) {
    reset(world);
    world.setClosed(false);
    set_controls(add(world, 100, 100));
    world.update();
    std::cout << "{\"mechanic\":\"open-population-floor\",\"tick\":" << world.modcounter
              << ",\"before\":1,\"floor\":" << conf::NUMBOTS
              << ",\"after\":" << world.numAgents() << "}\n";
}

void combat(World& world, const char* name, int tick, int age, float prey_x = 114,
            float prey_health = 0.3f, bool natural_death = false) {
    reset(world, tick - 1);
    Agent& hunter = add(world, 100, 100);
    hunter.herbivore = 0.0f;
    hunter.spikeLength = natural_death ? 0.0f : 0.75f;
    hunter.health = 0.5f;
    set_controls(hunter, !natural_death, !natural_death);
    Agent& prey = add(world, prey_x, 100);
    prey.age = age;
    prey.health = prey_health;
    set_controls(prey);
    Agent& bystander = add(world, 145, 100);
    bystander.herbivore = 0.5f;
    set_controls(bystander);
    world.update();
    const Agent& survivor = world.agents.front();
    const Agent& witness = world.agents.back();
    std::cout << "{\"mechanic\":\"combat-and-carcass\",\"case\":\"" << name
              << "\",\"tick\":" << tick << ",\"prey_age\":" << age
              << ",\"prey_x\":" << prey_x << ",\"prey_initial_health\":" << prey_health
              << ",\"living\":" << world.numAgents() << ",\"spike\":" << survivor.spikeLength
              << ",\"prey_health\":" << (world.numAgents() == 3 ? world.agents[1].health : 0.0f)
              << ",\"hunter_health\":" << survivor.health
              << ",\"bystander_health\":" << witness.health
              << ",\"bystander_reproduction_counter\":" << witness.repcounter << "}\n";
}

void food(World& world) {
    reset(world, 13);
    const auto occupied = [&world] {
        int count = 0;
        for (const auto& column : world.food) {
            count += std::count_if(std::begin(column), std::end(column),
                                   [](float value) { return value > 0.0f; });
        }
        return count;
    };
    world.update();
    const int before = occupied();
    world.update();
    std::cout << "{\"mechanic\":\"closed-empty-food\",\"before_count\":" << before
              << ",\"after_count\":" << occupied() << ",\"tick\":" << world.modcounter
              << ",\"cell\":[" << world.fx << ',' << world.fy << "],\"amount\":"
              << world.food[world.fx][world.fy] << "}\n";
}

int changed_nodes(const MLPBrain& parent, const MLPBrain& child) {
    int changed = 0;
    for (std::size_t i = 0; i < parent.boxes.size(); ++i) {
        const MLPBox& a = parent.boxes[i];
        const MLPBox& b = child.boxes[i];
        changed += a.bias != b.bias || a.kp != b.kp || a.gw != b.gw ||
                   a.w != b.w || a.id != b.id || a.type != b.type;
    }
    return changed;
}

void birth(World& world, const char* name, float mutation_rate, bool with_neighbor = false) {
    reset(world, 15);
    Agent& parent = add(world, 600, 300);
    parent.gencount = 4;
    if (with_neighbor) {
        add(world, 625, 300).age = 25;
    }
    const std::size_t first_child = world.agents.size();
    world.reproduce(0, mutation_rate, 0.1f);
    std::cout << "{\"mechanic\":\"asexual-mlp-birth\",\"case\":\"" << name
              << "\",\"mutation_rate\":" << mutation_rate
              << ",\"founders\":" << first_child
              << ",\"children\":" << world.agents.size() - first_child << ",\"offspring\":[";
    for (std::size_t i = first_child; i < world.agents.size(); ++i) {
        const Agent& child = world.agents[i];
        std::cout << (i == first_child ? "" : ",") << "{\"id\":" << child.id
                  << ",\"generation\":" << child.gencount << ",\"hybrid\":" << child.hybrid
                  << ",\"changed_nodes\":"
                  << changed_nodes(world.agents.front().brain, child.brain) << '}';
    }
    std::cout << "]}\n";
}

} // namespace

int main() {
    constexpr unsigned seed = 42;
    std::srand(seed);
    World world;
    const float half_pi = static_cast<float>(M_PI / 2.0);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "{\"schema\":\"scriptbots.legacy-mechanics.v1\",\"seed\":" << seed
              << ",\"width\":" << conf::WIDTH << ",\"height\":" << conf::HEIGHT
              << ",\"radius\":" << conf::BOTRADIUS << ",\"speed\":" << conf::BOTSPEED
              << ",\"boost\":" << conf::BOOSTSIZEMULT << ",\"brain\":\"MLP\""
              << ",\"fixtures\":\"ecology-v2\",\"rng\":\"libc-rand-seed42-polar\",\"original_tree\":\""
              << SCRIPTBOTS_LEGACY_SOURCE_TREE << "\"}\n";
    locomotion(world, "equal", 100, 100, 0, 1, 1, false);
    locomotion(world, "counter", 100, 100, 0, 1, -1, false);
    locomotion(world, "arc", 500, 200, half_pi / 2, 0.5f, 1, false);
    locomotion(world, "boost", 5999, 100, half_pi, 0, 1, true);
    locomotion(world, "wrap", 5999.5f, 100, 0, 1, 1, false);
    sensing(world, "isolated", 100, -1);
    sensing(world, "in-range", 100, 170);
    sensing(world, "across-seam", 2, 5998);
    metabolism(world);
    combat(world, "odd", 1, 5);
    combat(world, "young-kill", 2, 2);
    combat(world, "mature-kill", 2, 5);
    combat(world, "natural-death", 2, 5, 114, 0.0001f, true);
    food(world);
    birth(world, "clone", 0.0f);
    birth(world, "mutate", 0.08f);
    birth(world, "neighbor-present", 0.0f, true);
    temperature(world);
    grazing(world, "still", 0.0f, 1.0f);
    grazing(world, "moving", 1.0f, 1.0f);
    grazing(world, "full", 0.0f, 2.0f);
    sharing(world, "interior", 100, 125, 1.0f);
    sharing(world, "saturated", 100, 125, 2.0f);
    sharing(world, "across-seam", 2, 5998, 1.0f);
    sharing(world, "radius-equality", 100, 150, 1.0f);
    open_world(world);
    combat(world, "long-reach", 2, 5, 130);
    combat(world, "damage", 2, 5, 114, 2.0f);
}
