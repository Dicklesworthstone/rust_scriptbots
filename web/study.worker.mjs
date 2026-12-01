import init, { restore_checkpoint } from "./assets/wasm/scriptbots_web.js";
import { runLocalStudy, validateLocalStudyJob } from "./lib/local-study.js";

const ready = init();
ready.then(() => self.postMessage({ ready: true }), (error) => {
  self.postMessage({ unavailable: String(error?.message ?? error).slice(0, 1024) });
});

self.onmessage = async ({ data }) => {
  const { id } = data;
  try {
    const job = validateLocalStudyJob(data.job);
    await ready;
    const result = runLocalStudy(job, restore_checkpoint, (arm, done, total) => {
      self.postMessage({ id, progress: { arm, done, total } });
    });
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error).slice(0, 1024) });
  }
};
