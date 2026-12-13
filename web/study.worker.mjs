import init, {
  checkpoint_byte_limit, import_world_checkpoint, restore_checkpoint, world_checkpoint_byte_limit,
} from "./assets/wasm/scriptbots_web.js";
import { localStudyProgress, readLocalStudyFile, replayLocalStudyArm, validateLocalStudyJob } from "./lib/local-study.js";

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

function releaseReviewOwner(review) {
  const owner = review.owner;
  review.owner = undefined;
  owner?.free();
}

function requireCurrentReview(review) {
  if (review !== checkpoint) throw new Error("The checkpoint review was closed.");
}

function closeCheckpoint(sourceId) {
  const review = checkpoint;
  if (!review || review.id !== sourceId) return;
  checkpoint = undefined;
  releaseReviewOwner(review);
}

async function restoreReview(review) {
  requireCurrentReview(review);
  // Keep the terrain revision already sent to the view when rewinding this review.
  releaseReviewOwner(review);
  const bytes = new Uint8Array(await review.file.arrayBuffer());
  requireCurrentReview(review);
  review.owner = review.scientific ? import_world_checkpoint(bytes) : restore_checkpoint(bytes);
  // Full owner checkpoints retain playback. Review advances only explicit ticks;
  // pause a running import once, preserving an already-paused stop reason.
  if (!review.owner.ownerStatus().paused) review.owner.setSpeed(0);
  review.owner.setCreatureCuesEnabled?.(true);
}

function reviewFrame(review, withTerrain, owner = review.owner) {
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

async function reconstructStudyFrame(review, tick) {
  const { job, result, arm } = review.study;
  const replay = replayLocalStudyArm(job, result, arm, tick, restore_checkpoint, owner => {
    owner.setCreatureCuesEnabled?.(true);
    return reviewFrame(review, true, owner);
  });
  try {
    while (true) {
      requireCurrentReview(review);
      const step = replay.next();
      if (step.done) return step.value;
      await new Promise(resolve => setTimeout(resolve, 0));
    }
  } finally { replay.return(); }
}

async function openCheckpoint({ sourceId: id, file, scientific, study }) {
  if (checkpoint) closeCheckpoint(checkpoint.id);
  const review = { id, file, scientific, busy: true };
  checkpoint = review;
  try {
    await initialize();
    requireCurrentReview(review);
    if (study) {
      const loaded = await readLocalStudyFile(file, checkpoint_byte_limit());
      requireCurrentReview(review);
      if (loaded.checkpoint.sha256 !== study.checkpoint?.sha256 || loaded.checkpoint.bytes !== study.checkpoint.bytes) {
        throw new Error("The study results identify different checkpoint bytes.");
      }
      review.study = { job: loaded.job, arm: study.arm, result: study.result };
      review.start = BigInt(loaded.job.source.tick);
      review.end = review.start + BigInt(loaded.job.ticks);
      const frame = await reconstructStudyFrame(review, study.tick);
      requireCurrentReview(review);
      const digest = study.result[study.arm].terminalDigest;
      return { frame, start: String(review.start), end: String(review.end),
        evidence: `${study.arm === "control" ? "Control" : "Treatment"} arm · Samples and terminal digest ${digest.overall} verified through tick ${review.end}` };
    }
    const limit = scientific ? world_checkpoint_byte_limit() : checkpoint_byte_limit();
    if (!(file instanceof Blob) || !file.size || file.size > limit) {
      throw new Error("Choose a checkpoint between 1 and " + limit.toLocaleString() + " bytes.");
    }
    await restoreReview(review);
    requireCurrentReview(review);
    const frame = reviewFrame(review, true);
    review.start = BigInt(frame.identity.tick);
    review.end = review.start + MAX_SEEK_TICKS < MAX_TICK ? review.start + MAX_SEEK_TICKS : MAX_TICK;
    return { frame, start: String(review.start), end: String(review.end) };
  } catch (error) {
    // An obsolete open must not close a newer review, even if its source ID was reused.
    if (checkpoint === review) checkpoint = undefined;
    releaseReviewOwner(review);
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
    if (review.study) {
      const frame = await reconstructStudyFrame(review, tick);
      requireCurrentReview(review);
      return { frame };
    }
    if (!review.owner || target < BigInt(review.owner.ownerStatus().identity.tick)) await restoreReview(review);
    requireCurrentReview(review);
    let current = BigInt(review.owner.ownerStatus().identity.tick);
    while (current < target) {
      const count = Math.min(Number(target - current), SEEK_BATCH_TICKS);
      review.owner.tick(count);
      const next = BigInt(review.owner.ownerStatus().identity.tick);
      if (next !== current + BigInt(count)) throw new Error("The independent simulation did not complete its requested tick batch.");
      current = next;
      if (current < target) {
        // Yield a task between bounded batches so close/replacement messages can
        // reclaim this owner. A microtask-only yield would keep starving them.
        await new Promise((resolve) => setTimeout(resolve, 0));
        requireCurrentReview(review);
      }
    }
    requireCurrentReview(review);
    const frame = reviewFrame(review, false);
    if (frame.identity.tick !== tick) throw new Error("The independent simulation did not reach that tick.");
    return { frame };
  } catch (error) {
    releaseReviewOwner(review);
    review.terrainConfig = undefined;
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
