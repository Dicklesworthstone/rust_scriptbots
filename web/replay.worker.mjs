import init, { import_portable_replay, portable_replay_byte_limit } from "./assets/wasm/scriptbots_web.js";

// One request owns this worker. The page terminates it after success, refusal,
// timeout or cancellation; even synchronous Rust reconstruction is cancellable.
let started = false;
self.onmessage = async ({ data }) => {
  if (started) return;
  started = true;
  let replay;
  try {
    if (data?.type !== "review" || !(data.bytes instanceof ArrayBuffer) || typeof data.targetTick !== "string") {
      throw new Error("Invalid portable recording review request.");
    }
    await init();
    if (!data.bytes.byteLength || data.bytes.byteLength > portable_replay_byte_limit()) {
      throw new Error("The recording is outside the shared replay byte limit.");
    }
    replay = import_portable_replay(new Uint8Array(data.bytes));
    // The shared Rust implementation validates the checkpoint, registry and
    // ordered commands, then checks the complete captured endpoint before it
    // returns this tick. No JavaScript simulation or live owner is involved.
    const value = replay.seek(data.targetTick);
    const completed = replay;
    replay = undefined;
    completed.free();
    self.postMessage({ type: "review", value });
  } catch (error) {
    self.postMessage({ type: "error", message: String(error?.message ?? error).slice(0, 2048) });
  } finally {
    replay?.free();
  }
};
