// Share links and forks for the live workbench.
//
// A world link (sbb1.) is the browser build's launch recipe: the founders, seed and complete
// configuration at tick zero, with a 64-bit corruption checksum. The Wasm owner writes links
// (permalinkOf), derives forks with changed settings (fork) and rebuilds worlds from them
// (init_from_permalink), checking a link's size, checksum and canonical form before it builds
// anything. This module moves links between the Lab, the address bar and the worker, and words the
// limits a fork must respect. A link never carries the creatures alive now, interventions or
// history; a checkpoint file does that.

const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat();
const PREFIX = "#world=";

// The settings a fork may change: the simulation entries of KNOB_RANGES in scriptbots-core. The
// Wasm enforces these ranges itself; the copies here only bound the input and word the hint.
// [config key, label, minimum, maximum, whole numbers only]. Every browser scenario keeps the
// default 6,000 × 3,000 world with 50-unit food cells.
export const FORK_SETTINGS = [
  ["Food", [
    ["initial_food", "Food in every cell at tick 0", 0, 100],
    ["food_max", "Most food a cell can hold", 0.001, 100],
    ["food_growth_rate", "Regrowth rate", 0, 1],
    ["food_decay_rate", "Decay rate", 0, 1],
    ["food_diffusion_rate", "Spread to neighbors each tick", 0, 0.25],
    ["food_respawn_interval", "Ticks between random refills", 0, 1000000, true],
    ["food_intake_rate", "Most food eaten in a tick", 0, 1],
    ["food_waste_rate", "Food a grazer removes each tick", 0, 1],
    ["food_transfer_rate", "Most energy given to a neighbor", 0, 1],
  ]],
  ["Moving and paying", [
    ["metabolism_drain", "Basal drain each tick", 0, 1],
    ["movement_drain", "Drain per unit of wheel effort", 0, 1],
    ["metabolism_boost_penalty", "Extra drain on a boosted tick", 0, 1],
    ["metabolism_ramp_rate", "Extra drain per unit of reserve above 1", 0, 1],
    ["bot_speed", "Wheel speed at full output", 0, 100],
    ["boost_multiplier", "Speed multiplier while boosting", 1, 50],
    ["temperature_discomfort_rate", "Health drain from temperature discomfort", 0, 10],
  ]],
  ["Senses and spikes", [
    ["sense_radius", "Reach of smell, sound, hearing and blood", 1, 5000],
    ["spike_damage", "Base damage of a hit", 0, 10],
    ["spike_radius", "Hit reach beyond the spike’s length", 0, 1000],
    ["spike_energy_cost", "Energy cost of an extended spike", 0, 10],
  ]],
  ["Breeding and population", [
    ["reproduction_energy_threshold", "Reserve needed to breed", 0, 2],
    ["reproduction_energy_cost", "Reserve a parent pays per child", 0, 2],
    ["reproduction_attempt_chance", "Chance a breeding attempt succeeds", 0, 1],
    ["population_minimum", "Population floor kept by arrivals", 0, 100000, true],
    ["population_spawn_interval", "Ticks between scheduled arrivals", 0, 1000000, true],
  ]],
  ["World size (changes the terrain)", [
    ["world_width", "World width", 32, 20000, true],
    ["world_height", "World height", 32, 20000, true],
    ["food_cell_size", "Food cell size", 1, 500, true],
  ]],
];
const SETTINGS = new Map(FORK_SETTINGS.flatMap(([, rows]) => rows.map((row) => [row[0], row])));

// Rules the Wasm applies on top of KNOB_RANGES: cross-setting checks in ScriptBotsConfig::validate
// (scriptbots-core) and the browser link bounds in scriptbots-web's launch.rs. They are repeated
// here so the hint gives the limits that hold for the open world and a refusal names them in plain
// words; the Wasm still checks every one itself.
const MAX_FOUNDERS = 50_000; // launch.rs: population floors and arrivals a link may request
const MAX_GRID_CELLS = 262_144; // launch.rs: food cells in a browser world
// [the other setting, whether it is a floor ("at least") or a ceiling, what it is called]
const TIES = {
  food_max: [
    ["initial_food", "at least", "the food in each cell at tick 0"],
    ["food_respawn_amount", "at least", "the food a random refill adds"],
    ["food_waste_rate", "at least", "the food a grazer removes each tick"],
  ],
  initial_food: [["food_max", "at most", "the most food a cell can hold"]],
  food_waste_rate: [["food_max", "at most", "the most food a cell can hold"]],
  reproduction_energy_cost: [["reproduction_energy_threshold", "at most", "the reserve needed to breed"]],
  reproduction_energy_threshold: [["reproduction_energy_cost", "at least", "the reserve a parent pays per child"]],
};
const GEOMETRY = ["world_width", "world_height", "food_cell_size"];

/** The values a setting may take in a world with this configuration. */
function limits(key, config) {
  let [, , min, max, whole] = SETTINGS.get(key);
  let reason = "";
  for (const [other, side, name] of TIES[key] ?? []) {
    const bound = config[other];
    if (typeof bound !== "number") continue;
    if (side === "at least" ? bound > min : bound < max) {
      if (side === "at least") min = bound;
      else max = bound;
      reason = "no " + (side === "at least" ? "less" : "more") + " than " + name + " (" + setting(bound) + ")";
    }
  }
  if (key === "population_minimum" && max > MAX_FOUNDERS) max = MAX_FOUNDERS;
  // ScriptBotsConfig::validate requires a positive spike radius although KNOB_RANGES starts at 0.
  const above = key === "spike_radius";
  const { world_width: width, world_height: height, food_cell_size: cell } = config;
  if (key === "food_cell_size" && Number.isInteger(width) && Number.isInteger(height)) {
    reason = "it must divide the width (" + setting(width) + ") and height (" + setting(height) + ") evenly";
  } else if (GEOMETRY.includes(key) && Number.isInteger(cell)) {
    reason = "a multiple of the food cell size (" + setting(cell) + ")";
  }
  return { min, max, whole, above, reason };
}

/** "0 to 1", "more than 0, up to 1,000", with any rule that narrows the range. */
function allowed({ min, max, whole, above, reason }) {
  return (above ? "more than " + setting(min) + ", up to " : setting(min) + " to ") + setting(max)
    + (whole ? ", whole numbers" : "") + (reason ? "; " + reason : "");
}

/** Why a fork of a world with this configuration cannot take this value, or null. */
function refusal(key, value, config) {
  const range = limits(key, config);
  const label = SETTINGS.get(key)[1];
  // Cross-setting rules compare stored f32 values, so compare at that precision.
  const stored = range.whole ? value : Math.fround(value);
  const low = range.whole ? range.min : Math.fround(range.min);
  const high = range.whole ? range.max : Math.fround(range.max);
  if (!(range.above ? stored > low : stored >= low) || !(stored <= high) || (range.whole && !Number.isInteger(value))) {
    return label + ": allowed " + allowed(range) + ".";
  }
  if (!GEOMETRY.includes(key)) return null;
  const size = { ...config, [key]: value };
  const { world_width: width, world_height: height, food_cell_size: cell } = size;
  if (![width, height, cell].every(Number.isInteger)) return null;
  if (width % cell || height % cell) return label + ": allowed " + allowed(range) + ".";
  const cells = (width / cell) * (height / cell);
  if (cells > MAX_GRID_CELLS) {
    return "That makes " + count.format(cells) + " food cells; a browser world holds at most "
      + count.format(MAX_GRID_CELLS) + ". Use a smaller world or larger food cells.";
  }
  return null;
}

/** The shortest decimal naming the same f32, as a scenario file would write it. */
export function setting(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
  if (Number.isInteger(value)) return count.format(value);
  const target = Math.fround(value);
  for (let digits = 1; digits <= 9; digits++) {
    const text = value.toPrecision(digits);
    if (Math.fround(Number(text)) === target) return String(Number(text));
  }
  return String(value);
}

/** The link in a `#world=` address fragment, or null. */
export function linkFromHash(hash = location.hash) {
  if (!hash.startsWith(PREFIX)) return null;
  try {
    return decodeURIComponent(hash.slice(PREFIX.length)) || null;
  } catch {
    return null;
  }
}

/** Point the address bar at a link, or clear it, without reopening the world. */
export function showLinkInAddress(link) {
  const base = location.pathname + location.search;
  if ((link ? PREFIX + link : "") !== location.hash) history.replaceState(history.state, "", link ? base + PREFIX + link : base);
}

/** The configuration and change list a link records, for display only. The Wasm validates links. */
export function readLink(link) {
  try {
    const body = link.split(".")[1];
    const base64 = body.replaceAll("-", "+").replaceAll("_", "/") + "=".repeat((4 - body.length % 4) % 4);
    const doc = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))));
    return { config: doc.config ?? {}, changes: Array.isArray(doc.changes) ? doc.changes : [] };
  } catch {
    return null;
  }
}

export function shareCard({ request, labAction, indicate }) {
  const copy = byId("copy-world-link");
  const choice = byId("fork-setting");
  const input = byId("fork-value");
  const fork = byId("fork-world");
  const current = byId("fork-current");
  const lineage = byId("share-lineage");
  const fallback = byId("share-link-text");
  let worldId = null;
  let recipe = null;
  let blocked = true;
  // Whether the open world's recipe has been read (or found unshareable), and whether a read runs.
  let settled = false;
  let reading = false;

  for (const [group, rows] of FORK_SETTINGS) {
    const optgroup = document.createElement("optgroup");
    optgroup.label = group;
    for (const [key, label] of rows) optgroup.append(new Option(label, key));
    choice.append(optgroup);
  }
  choice.value = "food_growth_rate";

  function describe() {
    const key = choice.value;
    const config = recipe?.config ?? {};
    const range = limits(key, config);
    input.min = String(range.min);
    input.max = String(range.max);
    input.step = range.whole ? "1" : "any";
    const now = config[key];
    // A number field cannot take thousands separators, so the hint shows the bare value.
    input.placeholder = now === undefined ? "" : setting(now).replaceAll(",", "");
    current.textContent = (now === undefined ? "" : "Now " + setting(now) + ". ") + "Allowed " + allowed(range) + ".";
  }

  function describeLineage() {
    const changes = recipe?.changes ?? [];
    lineage.textContent = changes.length
      ? "Changed from its source: " + changes.map(({ knob, parent_value: before, this_value: after }) =>
        (SETTINGS.get(knob)?.[1] ?? knob) + " " + setting(before) + " → " + setting(after)).join("; ") + "."
      : "";
  }

  function update() {
    copy.disabled = blocked || !recipe;
    choice.disabled = input.disabled = blocked || !recipe;
    fork.disabled = blocked || !recipe || input.value.trim() === "";
  }

  // Read the open world's recipe once the workbench is idle: the worker only answers requests
  // after the first world is mounted, and a Lab action may be replacing the world right now.
  function readWhenIdle() {
    if (blocked || settled || reading || worldId === null) return;
    void readWorld(worldId);
  }

  async function readWorld(id) {
    reading = true;
    try {
      const { value } = await request("share", {}, [], id);
      if (worldId === id) {
        recipe = readLink(value.link) ?? { config: {}, changes: [] };
        current.dataset.state = "shareable";
        settled = true;
      }
    } catch (error) {
      if (worldId === id && !blocked) {
        recipe = null;
        current.dataset.state = "unshareable";
        current.textContent = error?.message || String(error);
        settled = true;
      }
    } finally {
      reading = false;
    }
    if (recipe) describe();
    describeLineage();
    update();
    readWhenIdle();
  }

  choice.addEventListener("change", () => {
    input.value = "";
    describe();
    update();
  });
  input.addEventListener("input", update);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !fork.disabled) fork.click();
  });

  copy.addEventListener("click", () => void labAction(async () => {
    const { value } = await request("share");
    const url = location.origin + location.pathname + PREFIX + value.link;
    let copied = false;
    try {
      await navigator.clipboard.writeText(url);
      copied = true;
    } catch {
      // Without clipboard access, offer the link to copy by hand.
    }
    fallback.value = url;
    fallback.hidden = copied;
    if (!copied) fallback.select();
    indicate((copied ? "Link copied (" + count.format(url.length) + " characters). " : "Copy the link below. ")
      + "It rebuilds this world at tick zero with the same seed, settings and founders. "
      + "The creatures alive now are not part of it; save a checkpoint for that.");
  }));

  fork.addEventListener("click", () => void labAction(async () => {
    const key = choice.value;
    const value = Number(input.value);
    if (input.value.trim() === "" || !Number.isFinite(value)) throw new Error("Enter a number for the new value.");
    const problem = refusal(key, value, recipe?.config ?? {});
    if (problem) throw new Error(problem);
    const { value: link } = await request("fork", { patch: { [key]: value } });
    await request("openLink", { link });
    showLinkInAddress(link);
    input.value = "";
    indicate(SETTINGS.get(key)[1] + " set to " + setting(value) + ". The fork starts at tick zero with the same seed "
      + "and founders, and its link is now in the address bar. Press Run when you are ready.");
  }));

  return {
    /** Reflect the current world: what it records and whether it can be shared. */
    frame(frame, addressLink = linkFromHash()) {
      if (frame.world.id === worldId) return;
      worldId = frame.world.id;
      recipe = null;
      settled = false;
      fallback.hidden = true;
      current.textContent = "";
      describeLineage();
      update();
      // The first frame only owns the link it launched with. A link added while
      // its scene was mounting belongs to the next world.
      if (!frame.world.linked && addressLink && linkFromHash() === addressLink) showLinkInAddress(null);
      readWhenIdle();
    },
    /** Disable the card while another Lab action runs or the world is unavailable. */
    update(disabled) {
      blocked = disabled;
      update();
      readWhenIdle();
    },
    /** Open a link from the address bar. Resolves to an error message, or null when it opened. */
    async open(link) {
      try {
        // Returning to the open world's own address, such as Back after following a page
        // anchor, keeps that world running instead of rebuilding it.
        await request("openLink", { link, keepIfOpen: true });
        return null;
      } catch (error) {
        if (linkFromHash() === link) showLinkInAddress(null);
        return error?.message || String(error);
      }
    },
  };
}
