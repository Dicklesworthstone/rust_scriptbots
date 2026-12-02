// Two independent runs of the shipped serial browser simulation from one seed must agree exactly.
// Usage: node determinism.mjs <assets dir> <ticks>
// <assets dir> holds meadow.mjs and wasm/scriptbots_web{.js,_bg.wasm} copied from a release.
// The runs use Timed Meadow (scenario id "meadow"). Also reports each of its declared seeds'
// population at tick 360, the horizon of the envelope in scenarios/meadow.scenario.toml (10 to
// 250 alive). The release's meadow.mjs carries only the scenario's config, not its envelope.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
const [assets, ticksArg] = process.argv.slice(2);
const ticks = Number(ticksArg);
const wasm = await import(assets + "/wasm/scriptbots_web.js");
const { scenarios } = await import(assets + "/meadow.mjs");
await wasm.default({ module_or_path: readFileSync(assets + "/wasm/scriptbots_web_bg.wasm") });
const meadow = scenarios.meadow;
const world = (seed) => wasm.init_sim({
  seed, population: 64,
  config: { ...wasm.default_config(), ...meadow.config, locomotion_model: "solid" },
  mixed_brains: true, preserve_population_config: true,
});
const digest = (seed) => {
  const sim = world(seed);
  sim.tick(ticks);
  const bytes = sim.worldCheckpoint();
  const result = { seed, tick: Number(sim.snapshot().tick), population: sim.snapshot().agents.length,
    bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
  sim.free();
  return result;
};
const first = digest(42), second = digest(42), other = digest(43);
const horizon = [42, 137, 20260717].map((seed) => {
  const sim = world(seed);
  sim.tick(360);
  const population = sim.snapshot().agents.length;
  sim.free();
  return { seed, tick: 360, population };
});
console.log(JSON.stringify({ first, second, other, identical: first.sha256 === second.sha256,
  otherSeedDiffers: first.sha256 !== other.sha256, horizon }, null, 1));
