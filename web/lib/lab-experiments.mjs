import { InterventionController, interventionReceiptText } from "./interventions.js";
import { validateLocalStudyResult } from "./local-study.js";

const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat();
const decimal = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const format = (value, integer = false) => value == null ? "—" : (integer ? count : decimal).format(value);
const text = (error) => error?.message || String(error);
// Counts arrive as exact integer strings.
const tally = (value, one, many) => count.format(BigInt(value)) + " " + (BigInt(value) === 1n ? one : many);

// The main number for each action that has one, remembered per action while the page is open.
// Health tops out at 2, so a meteor that removes 2 kills every creature it hits.
const STRENGTHS = {
  bloom: { label: "Food per cell", max: "1", step: "0.01", value: "0.2" },
  drought: { label: "Growth multiplier", max: "1", step: "0.01", value: "0.2" },
  meteor: { label: "Health removed, 0 to 2", max: "2", step: "0.1", value: "1" },
};
const LASTING = new Set(["drought", "embargo"]);
// What each action does, from scriptbots-core's intervention handlers.
const DESCRIPTIONS = {
  bloom: "Adds this much food to every cell in the region, up to the cell’s cap.",
  drought: "Multiplies food regrowth in the region by this number for the duration. 0 stops regrowth.",
  embargo: "Creatures in the region cannot graze for the duration. Meat from a kill still feeds them.",
  meteor: "Every creature in the region loses this much health, and this share of the region’s food burns. "
    + "Health tops out at 2, so 2 kills every creature hit.",
  close: "Stops arrivals. From the next tick only births add creatures.",
  open: "Restores arrivals: newcomers below the population floor and at the world’s interval.",
};
// Effect-history kinds that read badly as written; the rest read as their kind with spaces.
const EFFECT_NAMES = {
  "expiry:drought": "drought ended",
  "expiry:embargo": "embargo ended",
  set_closed_world: "closed-world setting",
};

export function labExperiments(request, worker, selection = () => null) {
  const action = byId("intervention-kind");
  const strength = byId("effect-strength");
  const scorch = byId("effect-scorch");
  const duration = byId("effect-duration");
  const where = byId("effect-region");
  const radius = byId("effect-radius");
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
    const region = describeRegion();
    if (LASTING.has(action.value) && !duration.reportValidity()) throw new Error("Enter a duration from 1 to 10,000 ticks.");
    if (action.value === "embargo") return { kind: "embargo", region, ticks: duration.valueAsNumber };
    if (!strength.reportValidity()) throw new Error("Enter a valid strength.");
    if (action.value === "bloom") return { kind: "bloom", region, amount: strength.valueAsNumber };
    if (action.value === "meteor") {
      if (!scorch.reportValidity()) throw new Error("Enter the share of food burned, from 0 to 1.");
      return { kind: "meteor", region, lethality: strength.valueAsNumber, scorch: scorch.valueAsNumber };
    }
    return { kind: "drought", region, ticks: duration.valueAsNumber, growth_scale: strength.valueAsNumber };
  }

  // The selected creature and its position in the newest frame; position is null once it has died.
  function target() {
    const uid = selection();
    if (uid == null) return null;
    const agent = frame?.snapshot.agents.find((candidate) => candidate.uid === uid);
    return { uid, position: agent?.position ?? null };
  }

  function missing(center) {
    return center ? "Creature " + center.uid + " is no longer in the world. Select another on the field"
      : "Select a creature on the field";
  }

  // A disc around the selected creature, which wraps across the map's edges like the creatures do.
  function describeRegion() {
    if (where.value === "all") return { shape: "all" };
    const center = target();
    if (!center?.position) throw new Error(missing(center) + ", or choose Whole map.");
    if (!radius.reportValidity()) throw new Error("Enter a radius from 1 to " + count.format(Number(radius.max)) + ".");
    const [x, y] = center.position;
    return { shape: "disc", x, y, radius: radius.valueAsNumber };
  }

  // Say what the action does and where it lands.
  function describe() {
    let note = DESCRIPTIONS[action.value];
    if (!byId("region-field").hidden && where.value === "selected") {
      const center = target();
      // The map's size gives the radius a scale.
      const { width, height } = frame?.snapshot.world ?? {};
      note += center?.position ? " Centered on creature " + center.uid + " at "
        + center.position.map((coordinate) => count.format(Math.round(coordinate))).join(", ")
        + (width ? " on the " + count.format(width) + " × " + count.format(height) + " map." : ".")
        : " " + missing(center) + " to center the region on it.";
    }
    const description = byId("action-description");
    if (description.textContent !== note) description.textContent = note;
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
      ? "Observed effect at tick " + count.format(BigInt(last.tick)) + " · " + (EFFECT_NAMES[last.kind] ?? last.kind.replaceAll("_", " "))
        // An expiry row records the end of an effect, not a new one, so its counts are always zero.
        + (last.kind.startsWith("expiry:") ? ""
          : " · " + tally(last.cellsAffected, "cell", "cells") + ", " + tally(last.agentsAffected, "creature", "creatures"))
        + (controller.historyPage.hasMore ? " · More retained effects" : "")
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
    const treatmentDescription = result.schedule.map(({ action, delayTicks }) =>
      action.kind.replaceAll("_", " ") + " at delay " + delayTicks).join("; ");
    const note = "Comparison from tick " + count.format(BigInt(result.source.tick)) + " · "
      + treatmentDescription + " · viewing tick " + count.format(BigInt(control.tick));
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
        schedule: [{ delayTicks: delay.valueAsNumber, action: describeAction() }], ticks: ticks.valueAsNumber,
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

  let shownStrength;
  function fields() {
    if (STRENGTHS[shownStrength]) STRENGTHS[shownStrength].value = strength.value;
    shownStrength = action.value;
    const setting = STRENGTHS[action.value];
    byId("strength-field").hidden = !setting;
    if (setting) {
      byId("strength-label").textContent = setting.label;
      Object.assign(strength, { max: setting.max, step: setting.step, value: setting.value });
    }
    byId("scorch-field").hidden = action.value !== "meteor";
    byId("duration-field").hidden = !LASTING.has(action.value);
    const regional = action.value !== "open" && action.value !== "close";
    byId("region-field").hidden = !regional;
    byId("radius-field").hidden = !regional || where.value !== "selected";
    describe();
  }
  byId("experiment-form").addEventListener("submit", (event) => event.preventDefault());
  action.addEventListener("change", fields);
  where.addEventListener("change", fields);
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
    /** The selection changed: a paused world sends no frame to say so. */
    selection: describe,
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
      // A disc may reach at most half the shorter side, so it never covers a point twice.
      const { width, height } = frame.snapshot.world;
      const reach = String(Math.max(1, Math.floor(Math.min(width, height) / 2)));
      if (radius.max !== reach) radius.max = reach;
      describe();
      if (enabled) controller.observe(frame, frame.world.id);
    },
  };
}
