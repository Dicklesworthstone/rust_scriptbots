// Measure trajectories of the exact serial browser simulation scriptbots.org serves, in Node.
// Usage: node measure.mjs <assets dir> <scenario> <seed> <ticks> <every> <out.json>
// <assets dir> holds meadow.mjs and wasm/scriptbots_web{.js,_bg.wasm} copied from a release.
// The world is configured exactly as web/simulation.worker.mjs scenarioOwner() does.
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { cpus } from "node:os";
const [assets, id, seedArg, ticksArg, everyArg, out] = process.argv.slice(2);
const wasmBytes = readFileSync(assets + "/wasm/scriptbots_web_bg.wasm");
const wasm = await import(assets + "/wasm/scriptbots_web.js");
const { scenarios } = await import(assets + "/meadow.mjs");
await wasm.default({ module_or_path: wasmBytes });
const scenario = scenarios[id];
if (!scenario) throw new Error("unknown scenario " + id);
const seed = Number(seedArg), ticks = Number(ticksArg), every = Number(everyArg);
const sim = wasm.init_sim({
  seed, population: 64,
  config: { ...wasm.default_config(), ...scenario.config, locomotion_model: "solid" },
  mixed_brains: true, preserve_population_config: true,
});
const families = sim.brainFamilies();
const rows = [];
let births = 0, deaths = 0;
function sample(ms) {
  const snap = sim.snapshot();
  const obs = sim.observatory(120);
  const fam = Object.fromEntries(families.map((f) => [f, 0]));
  let maxGen = 0, genSum = 0;
  for (const a of snap.agents) { fam[families[a.brainKey]]++; maxGen = Math.max(maxGen, a.generation); genSum += a.generation; }
  const n = snap.agents.length;
  rows.push({
    tick: Number(snap.tick), population: n, births, deaths,
    avgEnergy: +snap.summary.averageEnergy.toFixed(4), avgHealth: +snap.summary.averageHealth.toFixed(4),
    diets: obs.diets.map(Number), families: fam, maxGeneration: maxGen, meanGeneration: n ? +(genSum / n).toFixed(2) : 0,
    msPerTick: ms,
  });
}
sample(null);
let done = 0;
while (done < ticks) {
  const step = Math.min(every, ticks - done);
  let spent = 0;
  for (let i = 0; i < step; i++) {
    const t0 = performance.now();
    sim.tick(1);
    spent += performance.now() - t0;
    // summary.births and summary.deaths count the tick just completed.
    const { summary } = sim.snapshot();
    births += Number(summary.births);
    deaths += Number(summary.deaths);
  }
  done += step;
  sample(+(spent / step).toFixed(3));
  if (rows.at(-1).population === 0) break;
}
writeFileSync(out, JSON.stringify({
  scenario: id, seed, ticks: done, every, assets,
  wasmSha256: createHash("sha256").update(wasmBytes).digest("hex"),
  locomotion: "solid", node: process.version, cpu: cpus()[0].model, logicalCpus: cpus().length,
  families, rows,
}, null, 1));
const last = rows.at(-1);
console.log(id, seed, "tick", last.tick, "pop", last.population, "births", last.births, "deaths", last.deaths,
  "maxGen", last.maxGeneration, "fam", JSON.stringify(last.families), "diets", last.diets.join("/"), "ms/tick", last.msPerTick);
