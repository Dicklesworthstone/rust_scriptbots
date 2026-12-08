import init, {
  checkpoint_byte_limit, import_world_checkpoint, restore_checkpoint, world_checkpoint_byte_limit,
} from "./assets/wasm/scriptbots_web.js";
import { localStudyProgress, validateLocalStudyJob } from "./lib/local-study.js";

let prepared = false;
let compiled;
let instance;
let checkpoint;
let activeStudy;
const MAX_SEEK_TICKS = 256n;
const SEEK_BATCH_TICKS = 8;
const MAX_TICK = (1n << 64n) - 1n;

function initialize() {
  return instance ??= init(compiled ? { module_or_path: compiled } : undefined).catch((error) => {
    self.postMessage({ unavailable: String(error?.message ?? error).slice(0, 1024) });
    throw error;
  });
}

function prepare(module) {
  if (prepared) return;
  prepared = true;
  if (module instanceof WebAssembly.Module) {
    compiled = module;
    self.postMessage({ ready: true });
  } else {
    // If a compiled module cannot be transferred, prewarm via the local Wasm URL.
    void initialize().then(() => self.postMessage({ ready: true }), () => {});
  }
}

function closeCheckpoint(sourceId) {
  if (checkpoint?.id !== sourceId) return;
  checkpoint.owner?.free();
  checkpoint.owner = undefined;
  checkpoint = undefined;
}

async function restoreReview(review) {
  review.owner?.free();
  review.owner = undefined;
  const bytes = new Uint8Array(await review.file.arrayBuffer());
  if (review !== checkpoint) throw new Error("The checkpoint review was closed.");
  review.owner = review.scientific ? import_world_checkpoint(bytes) : restore_checkpoint(bytes);
  review.owner.setCreatureCuesEnabled?.(true);
}

function reviewFrame(review, withTerrain) {
  const { owner } = review;
  const source = withTerrain ? owner.frame() : owner.canvasFrame();
  const { identity, snapshot, bodyRadius, spikeTipLimits, creatureCues } = source;
  const frame = { identity, snapshot, bodyRadius, spikeTipLimits, creatureCues };
  if (withTerrain || review.terrainConfig !== identity.configRevision) {
    const { environment } = withTerrain ? source : owner.frame();
    frame.terrain = {
      width: environment.width,
      height: environment.height,
      elevations: Float32Array.from(environment.cells, (cell) => cell.elevation),
      desktopKey: owner.terrainSceneKey(),
    };
    review.terrainConfig = identity.configRevision;
  }
  return frame;
}

async function openCheckpoint({ sourceId: id, file, scientific }) {
  if (checkpoint) closeCheckpoint(checkpoint.id);
  const review = { id, file, scientific, busy: true };
  checkpoint = review;
  try {
    await initialize();
    if (checkpoint !== review) throw new Error("The checkpoint review was closed.");
    const limit = scientific ? world_checkpoint_byte_limit() : checkpoint_byte_limit();
    if (!(file instanceof Blob) || !file.size || file.size > limit) {
      throw new Error("Choose a checkpoint between 1 and " + limit.toLocaleString() + " bytes.");
    }
    await restoreReview(review);
    const frame = reviewFrame(review, true);
    review.start = BigInt(frame.identity.tick);
    review.end = review.start + MAX_SEEK_TICKS < MAX_TICK ? review.start + MAX_SEEK_TICKS : MAX_TICK;
    return { frame, start: String(review.start), end: String(review.end) };
  } catch (error) {
    closeCheckpoint(id);
    throw error;
  } finally { review.busy = false; }
}

async function seekCheckpoint({ sourceId, tick }) {
  const review = checkpoint;
  if (!review || review.id !== sourceId || review.busy) throw new Error("No checkpoint is ready for this seek.");
  if (typeof tick !== "string" || !/^(0|[1-9][0-9]{0,19})$/.test(tick)) throw new Error("Enter a whole tick number.");
  const target = BigInt(tick);
  if (target < review.start || target > review.end) throw new Error("Tick is outside this checkpoint’s review range.");
  review.busy = true;
  try {
    if (!review.owner || target < BigInt(review.owner.ownerStatus().identity.tick)) await restoreReview(review);
    let remaining = Number(target - BigInt(review.owner.ownerStatus().identity.tick));
    while (remaining > 0) {
      const count = Math.min(remaining, SEEK_BATCH_TICKS);
      review.owner.tick(count);
      remaining -= count;
      if (remaining > 0) {
        // Let a queued close or replacement reclaim this owner before more science runs.
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (checkpoint !== review) throw new Error("The checkpoint review was closed.");
      }
    }
    const frame = reviewFrame(review, false);
    if (frame.identity.tick !== tick) throw new Error("The independent simulation did not reach that tick.");
    return { frame };
  } catch (error) {
    review.owner?.free();
    review.owner = undefined;
    throw error;
  } finally { review.busy = false; }
}

async function runStudy(job, active) {
  const study = localStudyProgress(job, restore_checkpoint);
  try {
    while (!active.cancelled) {
      const step = study.next();
      if (step.done) return { result: step.value };
      self.postMessage({ id: active.id, progress: step.value });
      // Process cancellation and independent checkpoint messages between observed samples.
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    return { cancelled: true };
  } finally {
    study.return();
  }
}

self.onmessage = async ({ data }) => {
  if (data.type === "init") {
    prepare(data.module);
    return;
  }
  if (data.type === "study-limit") {
    const { id } = data;
    if (!Number.isSafeInteger(id) || id < 1) return;
    try {
      // Use the prepared module; this read creates no simulation or checkpoint owner.
      await initialize();
      self.postMessage({ id, checkpointLimit: checkpoint_byte_limit() });
    } catch (error) {
      self.postMessage({ id, error: String(error?.message ?? error).slice(0, 1024) });
    }
    return;
  }
  if (data.type === "close-checkpoint") {
    closeCheckpoint(data.sourceId);
    return;
  }
  if (data.type === "open-checkpoint" || data.type === "seek-checkpoint") {
    const { reviewId } = data;
    try {
      const result = await (data.type === "open-checkpoint" ? openCheckpoint(data) : seekCheckpoint(data));
      const { terrain, creatureCues } = result.frame;
      const transfer = terrain ? [terrain.elevations.buffer] : [];
      if (creatureCues?.signals instanceof Uint8Array) transfer.push(creatureCues.signals.buffer);
      self.postMessage({ reviewId, result }, transfer);
    } catch (error) {
      self.postMessage({ reviewId, error: String(error?.message ?? error).slice(0, 1024) });
    }
    return;
  }
  const { id } = data;
  if (!Number.isSafeInteger(id) || id < 1) return;
  if (data.type === "cancel-study") {
    if (activeStudy?.id === id) activeStudy.cancelled = true;
    return;
  }
  if (activeStudy) {
    if (activeStudy.id !== id) self.postMessage({ id, error: "Another comparison is running." });
    return;
  }
  const active = { id, cancelled: false };
  activeStudy = active;
  try {
    const job = validateLocalStudyJob(data.job);
    await initialize();
    const outcome = await runStudy(job, active);
    self.postMessage({ id, ...outcome });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error).slice(0, 1024) });
  } finally {
    activeStudy = undefined;
  }
};
self.onmessageerror = () => { prepare(); };
