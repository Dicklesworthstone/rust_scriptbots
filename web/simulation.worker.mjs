import init, { default_config, init_sim } from "./assets/wasm/scriptbots_web.js";
import { meadow } from "./assets/meadow.mjs";

const FRAME_INTERVAL = 50;
const DRIVE_INTERVAL = 24;
let sim;
let started;
let speed = 0;
let timer;
let nextDrive = 0;
let revision;
let terrainPublished = false;
let awaitingAck = false;
let dirty = true;
let lastFrame = -Infinity;

function elapsed() {
  return performance.now() - started;
}

function publish(now) {
  if (!dirty || awaitingAck || now - lastFrame < FRAME_INTERVAL) return;
  const frame = terrainPublished ? sim.canvasFrame() : sim.frame();
  const { snapshot, identity, playback, environment } = frame;
  dirty = false;
  if (revision === identity.publicationRevision) return;
  const terrain = terrainPublished ? null : {
    width: environment.width,
    height: environment.height,
    elevations: Float32Array.from(environment.cells, (cell) => cell.elevation),
  };
  postMessage({ type: "frame", snapshot, identity, playback, terrain }, terrain ? [terrain.elevations.buffer] : []);
  terrainPublished = true;
  revision = identity.publicationRevision;
  awaitingAck = true;
  lastFrame = now;
}

function fail(error) {
  clearTimeout(timer);
  postMessage({ type: "error", message: error instanceof Error ? error.message : String(error) });
}

function pump() {
  clearTimeout(timer);
  const now = performance.now();
  try {
    if (speed > 0 && now >= nextDrive) {
      const result = sim.drive(now - started);
      nextDrive = now + DRIVE_INTERVAL;
      dirty ||= result.snapshots_published > 0;
    }
    publish(now);
    let wake = speed > 0 ? nextDrive : Infinity;
    if (dirty && !awaitingAck) wake = Math.min(wake, lastFrame + FRAME_INTERVAL);
    if (Number.isFinite(wake)) timer = setTimeout(pump, Math.max(0, wake - performance.now()));
  } catch (error) {
    fail(error);
  }
}

function changeSpeed(value) {
  // Observe current time in the outgoing playback mode before switching.
  sim.drive(elapsed());
  sim.setSpeed(value);
  speed = value;
  nextDrive = performance.now() + DRIVE_INTERVAL;
}

onmessage = ({ data }) => {
  try {
    if (data.type === "ack") {
      awaitingAck = false;
      pump();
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
      nextDrive = started + DRIVE_INTERVAL;
    }
    dirty = true;
    pump();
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
  pump();
}

boot().catch(fail);
