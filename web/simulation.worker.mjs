import * as serial from "./assets/wasm/scriptbots_web.js";
import { defaultScenario, scenarios } from "./assets/meadow.mjs";
import { startupPreset } from "./assets/presets/catalog.mjs";
import { captureLocalStudy } from "./lib/local-study.js";
import { validateStoredContinuation } from "./lib/continuation-store.js";

const PRESENTATION_INTERVAL = { fast: 1000 / 60, balanced: 1000 / 30, normal: 50, quiet: 250 };
const FAST_FORWARD_FRAME_INTERVAL = 250;
const FAST_FORWARD_SPEED = 32;
const DRIVE_INTERVAL = 24;
const PAUSED_MAINTENANCE_INTERVAL = 50;
const CONTINUATION_SOURCE_FIELDS = ["sessionId", "scientificRevision", "controlRevision", "configRevision", "tick"];
let sim;
let owner = serial;
let threads = 1;
let started;
let speed = 0;
let timer;
let timerWake = Infinity;
let nextDrive = Infinity;
let tickPeriodMs;
let maximumSteps;
let stepLimit = 1;
let estimatedStepMs = 0;
let revision;
let terrainPublished = false;
let awaitingAck = false;
let dirty = true;
let lastFrame = -Infinity;
let presentationInterval = PRESENTATION_INTERVAL.normal;
let fastForward = false;
let worldId = 0;
let world;
// The share link a world was opened from, so Reset rebuilds the same world. It stays out of
// `world`, which every frame carries, because a link is about 14 KB.
let worldLink = null;
// The link whose build notice the page may still show. The notice describes that link's world, so
// it goes when another world opens; Reset rebuilds the same link and keeps it.
let buildNoticeLink = null;
// Reset reopens the exact continuation or scientific cut that launched this world.
let checkpointSource = null;

function driveDelay() {
  // Leave room for timer jitter before the next turn would exceed its step limit.
  // Paint demand does not change how often a quiet owner can advance science.
  return Math.min(DRIVE_INTERVAL, presentationInterval, 0.8 * stepLimit * tickPeriodMs / speed);
}

function scheduleDrive(now) {
  if (speed > 0) {
    nextDrive = now + driveDelay();
    return;
  }
  const { driveInterest } = sim.ownerStatus();
  nextDrive = driveInterest === "draining" || driveInterest === "ready_now"
    ? now + PAUSED_MAINTENANCE_INTERVAL : Infinity;
}

function resetDriveClock() {
  tickPeriodMs = sim.automaticTickPeriodMs();
  maximumSteps = sim.maxAutomaticStepsPerDrive();
  estimatedStepMs = 0;
  stepLimit = 1;
  started = performance.now();
  scheduleDrive(started);
}

function publish(now, interval) {
  if (!dirty || awaitingAck || now - lastFrame < interval) return;
  const frame = terrainPublished ? sim.canvasFrame() : sim.frame();
  const { snapshot, identity, playback, environment, bodyRadius, spikeTipLimits, creatureCues } = frame;
  if (playback.paused && speed > 0) {
    speed = 0;
    scheduleDrive(now);
  }
  dirty = false;
  if (revision === identity.publicationRevision) return;
  const terrain = terrainPublished ? null : {
    width: environment.width,
    height: environment.height,
    elevations: Float32Array.from(environment.cells, (cell) => cell.elevation),
    desktopKey: sim.terrainSceneKey(),
  };
  const transfer = terrain ? [terrain.elevations.buffer] : [];
  if (creatureCues?.signals instanceof Uint8Array) transfer.push(creatureCues.signals.buffer);
  if (creatureCues?.paint instanceof Uint8Array) transfer.push(creatureCues.paint.buffer);
  postMessage({ type: "frame", snapshot, identity, playback, terrain, world, bodyRadius, spikeTipLimits,
    pauseRules: frame.pauseRules, autoPauseReason: frame.autoPauseReason,
    creatureCues, threads, fastForward }, transfer);
  terrainPublished = true;
  revision = identity.publicationRevision;
  awaitingAck = true;
  lastFrame = now;
}

function wakeAt(wake) {
  if (wake === timerWake) return;
  clearTimeout(timer);
  timerWake = wake;
  if (Number.isFinite(wake)) {
    timer = setTimeout(() => {
      timerWake = Infinity;
      pump(true);
    }, Math.max(0, wake - performance.now()));
  }
}

function fail(error) {
  wakeAt(Infinity);
  postMessage({ type: "error", message: error instanceof Error ? error.message : String(error) });
}

function pump(fromTimer = false) {
  // A request or control that replaces the world pumps right after it, so the notice goes before
  // the worker handles another message or posts the new world's first frame.
  if (buildNoticeLink !== null && worldLink !== buildNoticeLink) {
    buildNoticeLink = null;
    postMessage({ type: "notice", message: "" });
  }
  let now = performance.now();
  try {
    if (!speed && dirty && !Number.isFinite(nextDrive)) scheduleDrive(now);
    // A command or frame acknowledgment returns to the event loop before any automatic science.
    if (fromTimer && now >= nextDrive) {
      // Paused owners can still owe receipts or commands. Drive those without automatic ticks.
      const result = sim.driveBounded(now - started, speed > 0 ? stepLimit : 0);
      const finished = performance.now();
      const completedSteps = Number(result.scientific_steps);
      if (completedSteps > 0) {
        const measuredStepMs = (finished - now) / completedSteps;
        // Shrink immediately when steps get expensive and expand gradually as they get cheaper.
        estimatedStepMs = Math.max(measuredStepMs, estimatedStepMs * 0.75);
        stepLimit = Math.max(1, Math.min(maximumSteps, Math.floor(DRIVE_INTERVAL / estimatedStepMs)));
      }
      if (speed > 0 && result.blocker?.kind === "playback_paused") {
        speed = 0;
        lastFrame = -Infinity;
      }
      scheduleDrive(now);
      dirty ||= result.snapshots_published > 0;
      now = finished;
    }
    const publishInterval = fastForward ? FAST_FORWARD_FRAME_INTERVAL : presentationInterval;
    publish(now, publishInterval);
    let wake = nextDrive;
    if (dirty && !awaitingAck) wake = Math.min(wake, lastFrame + publishInterval);
    wakeAt(wake);
  } catch (error) {
    fail(error);
  }
}

function changeSpeed(value) {
  // Observe the outgoing clock without delaying this command with catch-up work.
  sim.driveBounded(performance.now() - started, 0);
  sim.setSpeed(value);
  speed = value;
}

function scenarioOwner(id) {
  if (!Object.hasOwn(scenarios, id)) throw new Error("Choose a supported scenario.");
  const scenario = scenarios[id];
  return owner.init_sim({
    seed: scenario.seed,
    population: 64,
    config: { ...owner.default_config(), ...scenario.config, locomotion_model: "solid" },
    mixed_brains: true,
    preserve_population_config: true,
  });
}

function replaceOwner(next, label, seed, playbackSpeed = 0, keepFastForward = false) {
  // Brain family names, indexed by each creature's brainKey.
  let families;
  try {
    // Opening an already-paused continuation must preserve its saved automatic stop reason.
    // A running continuation still receives Pause before it becomes the active world.
    if (playbackSpeed !== 0 || !next.ownerStatus().paused) next.setSpeed(playbackSpeed);
    next.setCreatureCuesEnabled?.(!(keepFastForward && fastForward));
    families = next.brainFamilies();
  } catch (error) {
    next.free();
    throw error;
  }
  sim?.free();
  sim = next;
  world = { id: ++worldId, label, seed, linked: false, families };
  worldLink = null;
  checkpointSource = null;
  speed = playbackSpeed;
  fastForward = keepFastForward && fastForward;
  resetDriveClock();
  revision = undefined;
  terrainPublished = false;
  dirty = true;
  lastFrame = -Infinity;
}

// Founder brain recipes a scenario can start with. "mixed" is the scenario as published: founders
// split among the three families.
const FOUNDER_BRAINS = { mixed: null, mlp: "MLP", dwraon: "DWRAON", assembly: "Assembly" };

function brainsLabel(label, brains) {
  return FOUNDER_BRAINS[brains] ? label + " (" + FOUNDER_BRAINS[brains] + " only)" : label;
}

function openScenario(id, brains = "mixed") {
  if (!Object.hasOwn(FOUNDER_BRAINS, brains)) throw new Error("Choose a supported founder brain.");
  const next = scenarioOwner(id);
  if (brains !== "mixed") {
    // registerBrain rebuilds the world at tick zero with the same seed and settings and every
    // founder on one brain family. Build it before replacing the open world.
    try {
      next.registerBrain(brains);
    } catch (error) {
      next.free();
      throw error;
    }
  }
  const { label, seed } = scenarios[id];
  replaceOwner(next, brainsLabel(label, brains), seed);
}

function startupSource(bytes) {
  return { bytes, scientific: true, label: startupPreset.name, seed: startupPreset.seed };
}

function openCheckpoint(source, playbackSpeed = 0, keepFastForward = false) {
  if (source.storedRecord !== undefined && source.scientific) {
    throw new Error("A saved browser continuation must contain full owner checkpoint bytes.");
  }
  const decode = source.scientific ? owner.import_world_checkpoint : owner.restore_checkpoint;
  const next = decode(new Uint8Array(source.bytes));
  try {
    // Verify the recorded cut before Pause can change its control revision,
    // and before a rejected candidate can replace the current owner.
    if (source.storedRecord !== undefined) validateStoredContinuation(next, source.storedRecord);
  } catch (error) {
    next.free();
    throw error;
  }
  replaceOwner(next, source.label, source.seed, playbackSpeed, keepFastForward);
  checkpointSource = source;
}

// A browser launch link (sbb1.) rebuilds a world's founders and settings at tick zero. The Wasm
// checks the link's size, checksum and canonical form before it builds a world, so a damaged or
// hostile link throws here and leaves the current world untouched.
function openLink(link, playbackSpeed = 0, keepFastForward = false) {
  // The Wasm's own bound is 87,406 characters; this one only keeps a huge address out of it.
  if (typeof link !== "string" || !link.startsWith("sbb1.") || link.length > 100_000) {
    throw new Error("This is not a ScriptBots world link.");
  }
  const next = owner.init_from_permalink(link);
  let info;
  try {
    info = next.launchInfo();
  } catch (error) {
    next.free();
    throw error;
  }
  const seed = Number(info.seed);
  replaceOwner(next, brainsLabel("Shared world", info.brain_preset), Number.isSafeInteger(seed) ? seed : null,
    playbackSpeed, keepFastForward);
  world.linked = true;
  worldLink = link;
  return info;
}

// A link records the build inputs of the Wasm that made it. Another build opens it with the same
// seed, settings and founders but may simulate them differently, and the Wasm only logs that to
// the console, so tell the reader. Call this only when a link opens a new world, not on Reset.
function noteLinkBuild(link) {
  let status;
  try {
    status = owner.check_build_match(link).status;
  } catch {
    // init_from_permalink accepted this link moments ago, so this decode does not fail in practice;
    // a failed check must not undo a world that opened.
    return;
  }
  if (status === "recorded_match") return;
  buildNoticeLink = link;
  // "unavailable" means the link or this build lacks a complete record of its build inputs.
  postMessage({ type: "notice", message: (status === "mismatch"
    ? "This world link was made by a different build of the simulation."
    : "This page cannot tell whether this world link was made by the same build of the simulation.")
    + " It starts from the same seed, settings and founders, but the run may not match the one its sender saw." });
}

function handleRequest(data) {
  switch (data.action) {
    case "pauseRules":
      sim.setPauseRules(data.rules);
      dirty = true;
      lastFrame = -Infinity;
      return null;
    case "diagnostics": return sim.ownerStatus();
    case "inspect": return sim.inspectAgent(data.uid);
    case "brain": return sim.inspectBrain(data.uid);
    // The Wasm reads the uid as a string; a number would reach it as an invalid pointer.
    case "genome": return sim.inspectGenome(String(data.uid), data.locusOffset, data.deltaOffset);
    case "observatory": return sim.observatory(data.window === 256 ? 256 : 120);
    case "timeline": return sim.narrativePage(data.after, data.session);
    case "intervene":
      dirty = true;
      return sim.intervene(data.intervention);
    case "interventionStatus":
      dirty = true;
      return sim.interventionStatus(data.commandId, data.session);
    case "interventionHistory":
      return sim.interventionHistory(data.sessionId, data.epoch, data.afterSeq, data.limit);
    case "captureStudy":
      if (speed !== 0) throw new Error("Pause the world before capturing a comparison.");
      return captureLocalStudy(sim, data.schedule, data.ticks, owner.checkpoint_byte_limit());
    case "checkpointLimit": return data.scientific ? owner.world_checkpoint_byte_limit() : owner.checkpoint_byte_limit();
    case "recoveryCapture": {
      // Requests run between owner jobs. Capture the running owner without a
      // playback command, and skip encoding an already committed observation.
      const identity = { ...sim.ownerStatus().identity };
      if (data.previousSource && CONTINUATION_SOURCE_FIELDS.every((field) => data.previousSource[field] === identity[field])) {
        return { unchanged: true, identity };
      }
      const bytes = sim.checkpoint();
      const after = sim.ownerStatus().identity;
      if (!CONTINUATION_SOURCE_FIELDS.every((field) => identity[field] === after[field])) {
        throw new Error("The local owner changed while capturing its recovery checkpoint.");
      }
      return { bytes, identity };
    }
    case "save": {
      if (speed !== 0) throw new Error("Pause the world before saving a checkpoint.");
      const bytes = data.scientific ? sim.worldCheckpoint() : sim.checkpoint();
      const identity = sim.ownerStatus().identity;
      return { bytes, tick: identity.tick, identity };
    }
    case "restore": {
      if (data.storedRecord !== undefined && data.scientific) {
        throw new Error("A saved browser continuation cannot be opened as a scientific cut.");
      }
      if (data.scientific && data.presetId === startupPreset.id) {
        openCheckpoint(startupSource(data.bytes));
      } else {
        openCheckpoint({ bytes: data.bytes, scientific: data.scientific, seed: null,
          label: data.label ?? (data.scientific ? "Imported world" : "Restored world"), storedRecord: data.storedRecord });
      }
      return { tick: sim.ownerStatus().identity.tick };
    }
    case "scenario":
      openScenario(data.scenario, data.brains ?? "mixed");
      return null;
    case "share": {
      const info = sim.launchInfo();
      if (!info.shareable) {
        throw new Error(info.kind === "scientific_checkpoint"
          ? "A world opened from a preset or a scientific cut cannot be shared as a link. Save it as a file instead, or start a scenario."
          : info.kind === "checkpoint_continuation"
            ? "A restored continuation cannot be shared as a link. Save it as a checkpoint file instead, or start a scenario."
            : info.reason || "This world cannot be shared as a link.");
      }
      return { link: sim.permalinkOf(), info };
    }
    case "fork": return sim.fork(data.patch);
    case "openLink": {
      const unchanged = data.keepIfOpen && world.linked && data.link === worldLink;
      const info = unchanged ? sim.launchInfo() : openLink(data.link);
      if (!unchanged) noteLinkBuild(data.link);
      return { info, tick: sim.ownerStatus().identity.tick, unchanged };
    }
    default: throw new Error("Unknown workbench request.");
  }
}

function handleMessage({ data }) {
  if (data.type === "request") {
    try {
      if (data.worldId !== world.id) throw new Error("This request belongs to a previous world.");
      const value = handleRequest(data);
      const transfer = value?.bytes instanceof Uint8Array ? [value.bytes.buffer] : [];
      postMessage({ type: "reply", id: data.id, value, worldId: world.id }, transfer);
    } catch (error) {
      postMessage({ type: "reply", id: data.id, error: error.message || String(error) });
    }
    pump();
    return;
  }
  try {
    if (data.type === "ack") {
      awaitingAck = false;
      pump();
      return;
    }
    if (data.type === "presentation") {
      const interval = PRESENTATION_INTERVAL[data.mode];
      if (interval < presentationInterval) lastFrame = -Infinity;
      presentationInterval = interval;
      pump();
      return;
    }
    // An owner can be replaced while the last frame from its predecessor still awaits an ACK.
    if (data.worldId !== world.id) {
      postMessage({ type: "notice", message: "This control belongs to a previous world. Wait for the current world and try again." });
      return;
    }
    if (data.type === "speed") {
      // A slider edit based on an older frame must not acknowledge an auto-pause.
      if (data.adjustOnly && sim.ownerStatus().paused) return;
      changeSpeed(fastForward && data.value > 0 ? FAST_FORWARD_SPEED : data.value);
    }
    if (data.type === "fast-forward") {
      changeSpeed(data.enabled ? FAST_FORWARD_SPEED : speed > 0 ? data.speed : 0);
      fastForward = data.enabled;
      sim.setCreatureCuesEnabled?.(!fastForward);
    }
    if (data.type === "step") {
      changeSpeed(0);
      sim.tick(1);
    }
    if (data.type === "reset") {
      if (worldLink) {
        openLink(worldLink, speed, true);
      } else if (checkpointSource) {
        openCheckpoint(checkpointSource, speed, true);
      } else {
        // The same seed and configuration can reuse the existing terrain.
        sim.reset(world.seed);
        sim.setSpeed(speed);
        sim.setCreatureCuesEnabled?.(!fastForward);
        world = { ...world, id: ++worldId };
        resetDriveClock();
        revision = undefined;
      }
    }
    dirty = true;
    lastFrame = -Infinity;
    scheduleDrive(performance.now());
    pump();
  } catch (error) {
    fail(error);
  }
}

async function boot({ module, mode = "normal", threads: poolSize, link, checkpoint } = {}) {
  onmessage = null;
  onmessageerror = null;
  if (poolSize) {
    owner = await import("./assets/wasm/threaded/scriptbots_web.js");
    const { memory } = await owner.default();
    if (!crossOriginIsolated || !(memory.buffer instanceof SharedArrayBuffer)) {
      throw new Error("Shared Wasm memory is unavailable.");
    }
    await owner.initThreadPool(poolSize);
    threads = poolSize;
  } else {
    await owner.default(module ? { module_or_path: module } : undefined);
  }
  presentationInterval = PRESENTATION_INTERVAL[mode];
  if (link) {
    try {
      openLink(link);
      noteLinkBuild(link);
    } catch (error) {
      postMessage({ type: "notice", message: "The world link in this address could not be opened ("
        + (error?.message || String(error)) + "). A link that was cut short, edited or made by an incompatible "
        + "release will not open. Showing " + scenarios[defaultScenario].label + " instead." });
    }
  } else if (checkpoint) {
    try {
      openCheckpoint(startupSource(checkpoint));
    } catch {
      // An incompatible scientific cut leaves the founder scenario available.
    }
  }
  if (!sim && !link) {
    postMessage({ type: "notice", retryDownload: true,
      message: "The evolved starting world could not be opened. Showing " + scenarios[defaultScenario].label + " instead." });
  }
  if (!sim) openScenario(defaultScenario);
  onmessage = handleMessage;
  pump();
}

onmessage = ({ data }) => {
  if (data.type === "init") boot(data).catch(fail);
};
onmessageerror = () => boot().catch(fail);
