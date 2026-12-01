import init, { default_config, init_sim } from "./assets/wasm/scriptbots_web.js";
import { meadow } from "./assets/meadow.mjs";

const FRAME_INTERVAL = 50;
const DRIVE_INTERVAL = 24;
let sim;
let started;
let speed = 0;
let timer;
let revision;
let terrainKey;
let awaitingAck = false;
let dirty = true;
let lastFrame = -Infinity;

function elapsed() {
  return performance.now() - started;
}

function publish(now) {
  if (!dirty || awaitingAck || now - lastFrame < FRAME_INTERVAL) return;
  const { snapshot, identity, playback, environment } = sim.frame();
  dirty = false;
  if (revision === identity.publicationRevision) return;
  const key = environment.terrainRevision;
  // Deliver the static terrain once. Food revisions never require a new mesh.
  const terrain = terrainKey === key ? null : {
    width: environment.width,
    height: environment.height,
    elevations: Float32Array.from(environment.cells, (cell) => cell.elevation),
  };
  postMessage({ type: "frame", snapshot, identity, playback, terrain }, terrain ? [terrain.elevations.buffer] : []);
  terrainKey = key;
  revision = identity.publicationRevision;
  awaitingAck = true;
  lastFrame = now;
}

function fail(error) {
  clearInterval(timer);
  postMessage({ type: "error", message: error instanceof Error ? error.message : String(error) });
}

function drive() {
  if (speed > 0) {
    const result = sim.drive(elapsed());
    dirty ||= result.snapshots_published > 0;
  }
  publish(performance.now());
}

function changeSpeed(value) {
  // Observe current time in the outgoing playback mode before switching.
  sim.drive(elapsed());
  sim.setSpeed(value);
  speed = value;
}

onmessage = ({ data }) => {
  try {
    if (data.type === "ack") {
      awaitingAck = false;
      publish(performance.now());
      return;
    }
    if (data.type === "speed") changeSpeed(data.value);
    if (data.type === "step") {
      changeSpeed(0);
      sim.tick(1);
    }
    if (data.type === "reset") {
      sim.reset(meadow.seed);
      started = performance.now();
      revision = undefined;
      // Reset preserves the scenario, including its deterministic terrain seed.
      sim.setSpeed(speed);
    }
    dirty = true;
    publish(performance.now());
  } catch (error) {
    fail(error);
  }
};

async function boot() {
  await init();
  sim = init_sim({
    seed: meadow.seed,
    population: 64,
    config: { ...default_config(), ...meadow.config },
    mixed_brains: true,
    preserve_population_config: true,
  });
  sim.setSpeed(0);
  started = performance.now();
  drive();
  timer = setInterval(() => {
    try { drive(); } catch (error) { fail(error); }
  }, DRIVE_INTERVAL);
}

boot().catch(fail);
