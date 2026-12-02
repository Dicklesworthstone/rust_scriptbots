import init, { restore_checkpoint } from "./assets/wasm/scriptbots_web.js";
import { runLocalStudy, validateLocalStudyJob } from "./lib/local-study.js";

let ready;

function initialize(module) {
  if (ready) return ready;
  ready = init(module ? { module_or_path: module } : undefined);
  ready.then(() => self.postMessage({ ready: true }), (error) => {
    self.postMessage({ unavailable: String(error?.message ?? error).slice(0, 1024) });
  });
  return ready;
}

self.onmessage = async ({ data }) => {
  if (data.type === "init") {
    initialize(data.module);
    return;
  }
  const { id } = data;
  try {
    const job = validateLocalStudyJob(data.job);
    await initialize();
    const result = runLocalStudy(job, restore_checkpoint, (arm, done, total) => {
      self.postMessage({ id, progress: { arm, done, total } });
    });
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error).slice(0, 1024) });
  }
};
self.onmessageerror = () => { initialize(); };
