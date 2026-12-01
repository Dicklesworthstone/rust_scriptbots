import { InterventionController, interventionReceiptText } from "./interventions.js";
import { validateLocalStudyResult } from "./local-study.js";

const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat();
const decimal = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const format = (value, integer = false) => value == null ? "—" : (integer ? count : decimal).format(value);
const text = (error) => error?.message || String(error);

export function labExperiments(request) {
  const action = byId("intervention-kind");
  const strength = byId("effect-strength");
  const duration = byId("effect-duration");
  const ticks = byId("study-ticks");
  const delay = byId("study-delay");
  const stage = byId("stage-intervention");
  const retry = byId("retry-intervention");
  const run = byId("run-study");
  const cursor = byId("study-cursor");
  const studyStatus = byId("study-status");
  let enabled = false;
  let frame;
  let pending;
  let result;
  let lateRead;
  let nextId = 0;
  let workerReady = false;
  // Open the separate owner while assets are available. It reuses its module
  // between studies, and the shared executor frees each arm before the next.
  const worker = new Worker(new URL("../study.worker.mjs", import.meta.url), { type: "module" });

  const controller = new InterventionController({
    send: async (intervention) => (await request("intervene", { intervention })).value,
    status: async (commandId, session) => (await request("interventionStatus", { commandId, session })).value,
    history: async ({ sessionId, epoch, afterSeq, limit }) =>
      (await request("interventionHistory", { sessionId, epoch, afterSeq, limit })).value,
    onChange: render,
  });

  function describeAction() {
    if (action.value === "open" || action.value === "close") {
      return { kind: "set_closed_world", closed: action.value === "close" };
    }
    if (!strength.reportValidity()) throw new Error("Enter a valid strength.");
    const region = { shape: "all" };
    if (action.value === "bloom") return { kind: "bloom", region, amount: strength.valueAsNumber };
    if (!duration.reportValidity()) throw new Error("Enter a valid drought duration.");
    return { kind: "drought", region, ticks: duration.valueAsNumber, growth_scale: strength.valueAsNumber };
  }

  function render() {
    stage.disabled = !controller.canStage || Boolean(pending);
    retry.hidden = !controller.commandError || !controller.retained;
    retry.disabled = !controller.enabled || Boolean(controller.commandPending || pending);
    run.disabled = !enabled || !workerReady || !frame?.playback.paused || Boolean(pending || controller.commandPending);
    const receipt = byId("intervention-receipt");
    receipt.textContent = controller.commandError || (controller.receipt ? interventionReceiptText(controller.receipt)
      : controller.commandPending ? "Waiting for the paused owner…" : frame?.playback.paused
        ? "Stage the action, then Step or Run to apply it." : "Pause the world to stage an action or capture a comparison.");
    const last = controller.historyPage?.records.at(-1);
    byId("intervention-effect").textContent = controller.historyError || (last
      ? "Observed effect at tick " + count.format(BigInt(last.tick)) + " · " + last.kind.replaceAll("_", " ")
        + " · " + count.format(BigInt(last.cellsAffected)) + " cells, " + count.format(BigInt(last.agentsAffected))
        + " creatures" + (controller.historyPage.hasMore ? " · More retained effects" : "")
      : "");
    schedulePausedRead();
  }

  function schedulePausedRead() {
    if (!enabled || !frame?.playback.paused || lateRead) return;
    const revision = frame.identity.publicationRevision;
    const canRead = controller.lastHistoryPublication !== revision && !controller.historyPending;
    const canSettle = controller.receipt?.journalState === "pending"
      && controller.lastStatusPublication !== revision && !controller.commandPending;
    if (!canRead && !canSettle) return;
    // A Step can arrive inside the sampling cooldown. With a paused owner there
    // is no later frame to trigger that read, so schedule one trailing observation.
    lateRead = setTimeout(() => {
      lateRead = undefined;
      if (!enabled || !frame?.playback.paused) return;
      const current = frame.identity.publicationRevision;
      if (controller.lastHistoryPublication !== current) void controller.refreshHistory(true);
      if (controller.receipt?.journalState === "pending" && controller.lastStatusPublication !== current) {
        void controller.refreshReceipt();
      }
    }, 260);
  }

  function showSample() {
    if (!result) return;
    const control = result.control.samples[Number(cursor.value)];
    const treatment = result.treatment.samples[Number(cursor.value)];
    const name = result.action.kind.replaceAll("_", " ");
    const note = "Comparison from tick " + count.format(BigInt(result.source.tick)) + " · "
      + name + " at delay " + result.delayTicks + " · viewing tick " + count.format(BigInt(control.tick));
    byId("study-source").textContent = note;
    cursor.setAttribute("aria-valuetext", note);
    const rows = [
      ["Living", "population", true],
      ["Mean reserve", "averageEnergy", false],
      ["Mean health", "averageHealth", false],
    ].map(([label, metric, integer]) => {
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = label;
      row.append(heading);
      const difference = control[metric] == null || treatment[metric] == null ? null : treatment[metric] - control[metric];
      for (const [index, value] of [control[metric], treatment[metric], difference].entries()) {
        const cell = document.createElement("td");
        const smallChange = index === 2 && !integer && value && Math.abs(value) < .01;
        cell.textContent = (index === 2 && value > 0 ? "+" : "") + (smallChange ? value.toPrecision(2) : format(value, integer));
        if (index === 2) cell.dataset.delta = value > 0 ? "higher" : value < 0 ? "lower" : "";
        row.append(cell);
      }
      return row;
    });
    byId("study-measures").replaceChildren(...rows);
  }

  function finish(job, status) {
    if (!job || pending !== job) return;
    pending = undefined;
    studyStatus.textContent = status;
    render();
  }

  async function compare() {
    if (run.disabled) return;
    const job = { id: ++nextId };
    pending = job;
    byId("study-result").hidden = true;
    result = undefined;
    studyStatus.textContent = "Capturing the paused world…";
    render();
    try {
      if (!ticks.reportValidity() || !delay.reportValidity()) throw new Error("Choose a comparison horizon and a delay inside it.");
      const { value } = await request("captureStudy", {
        intervention: describeAction(), ticks: ticks.valueAsNumber, delay: delay.valueAsNumber,
      });
      if (pending !== job) return;
      if (job.superseded) { finish(job, "The source world changed before capture completed."); return; }
      const { bytes, ...plan } = value;
      job.plan = plan;
      worker.postMessage({ id: job.id, job: value }, [bytes.buffer]);
    } catch (error) {
      finish(job, text(error));
    }
  }

  function unavailable(error) {
    workerReady = false;
    delete byId("field").dataset.studyReady;
    if (pending) finish(pending, error);
    else studyStatus.textContent = error;
    render();
  }

  worker.addEventListener("error", (event) => unavailable(event.message || "The comparison worker could not start."));
  worker.addEventListener("message", ({ data }) => {
    if (data.ready) {
      workerReady = true;
      byId("field").dataset.studyReady = "true";
      render();
      return;
    }
    if (data.unavailable) { unavailable(data.unavailable); return; }
    const job = pending;
    if (!job || data.id !== job.id) return;
    if (data.progress) {
      const { arm, done, total } = data.progress;
      if (!job.superseded) studyStatus.textContent = (arm === "control" ? "Control" : "Treatment") + " · " + done + " / " + total + " ticks";
      return;
    }
    if (job.superseded) { finish(job, "The comparison belonged to the previous world."); return; }
    if (data.error) { finish(job, data.error); return; }
    try {
      result = validateLocalStudyResult(data.result, job.plan);
      cursor.max = result.control.samples.length - 1;
      cursor.value = cursor.max;
      byId("study-result").hidden = false;
      showSample();
      finish(job, "Both arms reached the requested endpoint.");
    } catch (error) { finish(job, text(error)); }
  });

  function fields() {
    const scalar = action.value === "bloom" || action.value === "drought";
    byId("strength-field").hidden = !scalar;
    byId("strength-label").textContent = action.value === "bloom" ? "Food per cell" : "Growth multiplier";
    byId("duration-field").hidden = action.value !== "drought";
  }
  byId("experiment-form").addEventListener("submit", (event) => event.preventDefault());
  action.addEventListener("change", fields);
  ticks.addEventListener("input", () => { delay.max = Math.max(0, (ticks.valueAsNumber || 1) - 1); });
  stage.addEventListener("click", async () => {
    try { await controller.stage(describeAction()); }
    catch (error) { byId("intervention-receipt").textContent = text(error); }
  });
  retry.addEventListener("click", () => void controller.retry());
  run.addEventListener("click", () => void compare());
  cursor.addEventListener("input", showSample);
  fields();
  render();

  return {
    enable(value) {
      enabled = value;
      if (!value) {
        clearTimeout(lateRead);
        lateRead = undefined;
      }
      if (value && frame) controller.observe(frame, frame.world.id);
      controller.setEnabled(value);
      render();
    },
    frame(next) {
      if (frame && frame.world.id !== next.world.id) {
        if (pending) pending.superseded = true;
        else studyStatus.textContent = "";
        controller.reset();
        result = undefined;
        byId("study-result").hidden = true;
      }
      frame = next;
      if (enabled) controller.observe(frame, frame.world.id);
    },
  };
}
