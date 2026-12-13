import { parseReplayTarget, validateCheckpointReplay, validateLabCheckpoint } from "./checkpoint-lab.js";
import { exactIdentity } from "./inspector.js";
import { MAX_REPLAY_PACKAGE_BYTES } from "./remote.js";

export const PORTABLE_REVIEW_TIMEOUT_MS = 120000;
const WORLD_DIGEST = /^[0-9a-f]{16}$/;
const cancelled = () => new DOMException("Recording reconstruction cancelled.", "AbortError");

/** Check the detached Rust result before it can replace a displayed historical state. */
export function validatePortableReplayReview(value, requestedTick = "") {
  if (value?.schema !== "scriptbots.portable-replay-review.v1") {
    throw new Error("The browser replay worker returned an unsupported review.");
  }
  validateLabCheckpoint(value.checkpoint);
  exactIdentity(value.sourceSessionId, 64);
  const targetTick = requestedTick === "" ? String(value.checkpoint.tick) : requestedTick;
  const target = parseReplayTarget(targetTick);
  const source = BigInt(value.checkpoint.tick);
  const end = BigInt(exactIdentity(value.verifiedThroughTick));
  const bound = BigInt(exactIdentity(value.maxVerificationTicks));
  if (value.targetTick !== targetTick || target < source || end < target || bound === 0n
      || end - source > bound || typeof value.capturedCurrentDigest !== "string"
      || !WORLD_DIGEST.test(value.capturedCurrentDigest)) {
    throw new Error("The browser replay result differs from its requested tick or verified interval.");
  }
  const computed = value.worldDigestStatus === "computed";
  if (computed ? typeof value.worldDigest !== "string" || !WORLD_DIGEST.test(value.worldDigest)
    : value.worldDigestStatus !== "pending_inputs" || value.worldDigest !== null) {
    throw new Error("The browser replay result has invalid target-digest evidence.");
  }
  if ((target === source && (!computed || value.worldDigest !== value.checkpoint.world_digest_v1))
      || (target > source && target === end && (!computed || value.worldDigest !== value.capturedCurrentDigest))) {
    throw new Error("The browser replay target digest disagrees with its verified boundary.");
  }
  const preview = {
    schema: "scriptbots.checkpoint-replay.v1",
    sourceSessionId: value.sourceSessionId,
    checkpoint: value.checkpoint,
    targetTick,
    maxVerificationTicks: value.maxVerificationTicks,
    // The existing saved-cut projection keeps its exact meaning. Full-interval
    // verification is retained separately, including when the target is this cut.
    verification: target === source ? { kind: "saved_cut" } : {
      kind: "captured_interval", verifiedThroughTick: value.verifiedThroughTick,
      capturedCurrentDigest: value.capturedCurrentDigest,
    },
    frame: value.frame,
  };
  validateCheckpointReplay(preview, { sessionId: value.sourceSessionId,
    checkpoint: value.checkpoint, targetTick });
  return { preview, verifiedThroughTick: value.verifiedThroughTick,
    capturedCurrentDigest: value.capturedCurrentDigest,
    targetDigest: value.worldDigest, targetDigestStatus: value.worldDigestStatus };
}

/** Reconstruct exact file bytes in a disposable worker, independent of every live owner. */
export async function reviewPortableReplay(file, { targetTick = "", signal,
  createWorker = () => new Worker(new URL("../replay.worker.mjs", import.meta.url), { type: "module" }),
} = {}) {
  if (!(file instanceof Blob) || !file.size || file.size > MAX_REPLAY_PACKAGE_BYTES) {
    throw new Error("Choose a replay package between 1 byte and 32 MiB.");
  }
  if (typeof targetTick !== "string") throw new Error("Choose a decimal target tick or leave it empty for the saved cut.");
  if (targetTick !== "") parseReplayTarget(targetTick);
  if (!globalThis.crypto?.subtle) throw new Error("Recording verification requires a secure browser context.");
  if (signal?.aborted) throw cancelled();
  // File reads and hashing keep their caller's pending slot until they settle.
  // Cancellation never permits a late preflight to start a scientific worker.
  const bytes = await file.arrayBuffer();
  if (signal?.aborted) throw cancelled();
  if (!(bytes instanceof ArrayBuffer) || bytes.byteLength !== file.size || bytes.byteLength > MAX_REPLAY_PACKAGE_BYTES) {
    throw new Error("The selected recording changed size while it was read.");
  }
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  if (signal?.aborted) throw cancelled();
  const packageSha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  return new Promise((resolve, reject) => {
    let worker, timer, settled = false;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      if (worker) {
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        try { worker.terminate(); }
        catch (failure) { error ??= failure; }
      }
      if (error) reject(error);
      else resolve(value);
    };
    const abort = () => finish(cancelled());
    try {
      worker = createWorker();
      signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) { abort(); return; }
      worker.onmessage = ({ data }) => {
        if (settled) return;
        try {
          if (data?.type === "error") {
            throw new Error(typeof data.message === "string" ? data.message.slice(0, 2048) : "Recording reconstruction failed.");
          }
          if (data?.type !== "review") throw new Error("The browser replay worker returned an invalid message.");
          finish(null, { ...validatePortableReplayReview(data.value, targetTick), packageSha256, reconstruction: "browser" });
        } catch (error) { finish(error); }
      };
      worker.onerror = (event) => {
        event.preventDefault?.();
        finish(new Error("The browser replay worker failed. The live world is unchanged."));
      };
      worker.onmessageerror = () => finish(new Error("The browser replay result could not be read."));
      timer = setTimeout(() => finish(new Error("Browser reconstruction exceeded its two-minute limit. Try a shorter recording or choose a native host.")),
        PORTABLE_REVIEW_TIMEOUT_MS);
      // Transfer original bytes without parsing or re-encoding scientific JSON.
      worker.postMessage({ type: "review", bytes, targetTick }, [bytes]);
    } catch (error) { finish(error); }
  });
}
