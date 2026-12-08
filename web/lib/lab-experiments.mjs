import { InterventionController, interventionReceiptText } from "./interventions.js";
import {
  createLocalStudyFile, readLocalStudyFile, readLocalStudyReference,
  compareLocalStudySamples, compareTerminalDigest, describeTerminalDigest, validateLocalStudyJob,
  validateLocalStudyResult, validateLocalStudySchedule, MAX_LOCAL_STUDY_FILE_BYTES,
  MAX_STUDY_INTERVENTIONS,
} from "./local-study.js";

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

export function labExperiments(request, worker, selection = () => null, reviewArm) {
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
  const reviewButtons = [
    [byId("review-study-control"), "control", false], [byId("review-study-treatment"), "treatment", false],
    [byId("review-reference-control"), "control", true], [byId("review-reference-treatment"), "treatment", true],
  ];
  const saveStudy = byId("save-study");
  const saveResult = byId("save-study-result");
  const openStudy = byId("open-study");
  const studyFile = byId("study-file");
  const reproduce = byId("reproduce-study");
  const openReference = byId("open-study-reference");
  const referenceFile = byId("study-reference");
  const clearReferenceButton = byId("clear-study-reference");
  const cancelStudy = byId("cancel-study");
  const fileStatus = byId("study-file-status");
  const referenceStatus = byId("study-reference-status");
  const addStudyAction = byId("add-study-action");
  const clearStudyPlanButton = byId("clear-study-plan");
  const studyPlanList = byId("study-plan");
  const studyPlanStatus = byId("study-plan-status");
  let enabled = false;
  let ownerAvailable = true;
  let frame;
  let pending;
  let result;
  let resultOrigin;
  let resultFile;
  let resultCheckpoint;
  let imported;
  let reference;
  let referenceRefused = false;
  let codecLimit;
  let lateRead;
  let nextId = 0;
  let workerReady = false;
  let authoredPlan = Object.freeze([]);
  let planNotice = "";
  let renderedPlan;
  let renderedPlanEditable;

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

  function canEditPlan() {
    return enabled && ownerAvailable && Boolean(frame) && !pending && !controller.commandPending;
  }

  function planActionText(entry) {
    const { action: planned } = entry;
    if (planned.kind === "set_closed_world") return planned.closed ? "Stop arrivals" : "Restore arrivals";
    const area = planned.region.shape === "all" ? "whole map"
      : "disc centered at (" + planned.region.x + ", " + planned.region.y + "), radius " + planned.region.radius;
    if (planned.kind === "bloom") return "Food bloom · " + planned.amount + " food per cell · " + area;
    if (planned.kind === "drought") return "Drought · growth multiplier " + planned.growth_scale
      + " for " + planned.ticks + " ticks · " + area;
    if (planned.kind === "embargo") return "No grazing for " + planned.ticks + " ticks · " + area;
    return "Meteor · health removed " + planned.lethality + ", food burned " + planned.scorch + " · " + area;
  }

  function editPlan(index, operation, displayedPlan) {
    if (!canEditPlan() || authoredPlan !== displayedPlan || !authoredPlan[index]) return;
    const next = [...authoredPlan];
    if (operation === "remove") next.splice(index, 1);
    else {
      const other = operation === "up" ? index - 1 : index + 1;
      if (!next[other] || next[other].delayTicks !== next[index].delayTicks) return;
      [next[index], next[other]] = [next[other], next[index]];
    }
    // Existing entries are deeply frozen. Removal and tied-delay swaps preserve
    // their admitted values even when a shorter draft horizon needs repair.
    authoredPlan = Object.freeze(next);
    planNotice = "";
    render();
  }

  function renderPlan() {
    const editable = canEditPlan();
    let issue = "";
    if (authoredPlan.length) {
      try { validateLocalStudySchedule(authoredPlan, ticks.valueAsNumber); }
      catch (error) { issue = text(error); }
    }
    addStudyAction.disabled = !editable || authoredPlan.length >= MAX_STUDY_INTERVENTIONS;
    clearStudyPlanButton.disabled = !editable || !authoredPlan.length;
    if (renderedPlan !== authoredPlan || renderedPlanEditable !== editable) {
      const displayedPlan = authoredPlan;
      const rows = authoredPlan.map((entry, index) => {
        const row = document.createElement("li");
        row.setAttribute("aria-label", "Scheduled intervention " + (index + 1));
        const detail = document.createElement("span");
        detail.textContent = "Delay " + entry.delayTicks + " · " + planActionText(entry);
        const controls = document.createElement("div");
        controls.className = "study-plan-actions";
        for (const [operation, label] of [["up", "Up"], ["down", "Down"], ["remove", "Remove"]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          button.dataset.planAction = operation;
          button.dataset.planIndex = String(index);
          button.setAttribute("aria-label", operation === "remove" ? "Remove intervention " + (index + 1)
            : "Move intervention " + (index + 1) + " " + operation);
          const other = index + (operation === "up" ? -1 : 1);
          button.disabled = !editable || (operation !== "remove"
            && authoredPlan[other]?.delayTicks !== entry.delayTicks);
          button.addEventListener("click", () => editPlan(index, operation, displayedPlan));
          controls.append(button);
        }
        row.append(detail, controls);
        return row;
      });
      studyPlanList.replaceChildren(...rows);
      renderedPlan = authoredPlan;
      renderedPlanEditable = editable;
    }
    studyPlanStatus.textContent = issue ? "Cannot run this plan: " + issue
      : planNotice || (authoredPlan.length
        ? authoredPlan.length + " of " + MAX_STUDY_INTERVENTIONS
          + " interventions. Compare uses this plan; draft edits do not change it. Equal-delay actions run in listed order."
        : "No ordered plan. Compare uses the current draft action and delay.");
    return issue;
  }

  function addDraftToPlan() {
    if (addStudyAction.disabled) return;
    try {
      if (!ticks.reportValidity() || !delay.reportValidity()) {
        throw new Error("Choose a comparison horizon and a delay inside it.");
      }
      authoredPlan = validateLocalStudySchedule([...authoredPlan,
        { delayTicks: delay.valueAsNumber, action: describeAction() }], ticks.valueAsNumber);
      planNotice = "";
    } catch (error) { planNotice = "Plan unchanged: " + text(error); }
    render();
  }

  function render() {
    const planIssue = renderPlan();
    stage.disabled = !controller.canStage || Boolean(pending);
    retry.hidden = !controller.commandError || !controller.retained;
    retry.disabled = !controller.enabled || Boolean(controller.commandPending || pending);
    run.disabled = !enabled || !ownerAvailable || !workerReady || !frame?.playback.paused
      || Boolean(pending || controller.commandPending || planIssue);
    saveStudy.disabled = !enabled || Boolean(pending) || !resultFile;
    saveResult.disabled = !enabled || Boolean(pending) || !result;
    for (const [button, arm, saved] of reviewButtons) {
      const evidence = (saved ? reference : result)?.[arm].terminalDigest;
      button.disabled = !enabled || !workerReady || !reviewArm || Boolean(pending) || !(saved ? imported?.file : resultFile)
        || evidence?.status !== "observed" || !evidence.evaluatorStateCovered || !evidence.factoryStateCovered;
      button.title = evidence && (!evidence.evaluatorStateCovered || !evidence.factoryStateCovered)
        ? "This arm lacks a complete terminal scientific digest." : "";
    }
    openStudy.disabled = !enabled || !workerReady || Boolean(pending) || !globalThis.crypto?.subtle;
    studyFile.disabled = openStudy.disabled;
    reproduce.disabled = openStudy.disabled || !imported || referenceRefused;
    openReference.disabled = openStudy.disabled || !imported;
    referenceFile.disabled = openReference.disabled;
    clearReferenceButton.disabled = !enabled || Boolean(pending) || (!reference && !referenceRefused);
    cancelStudy.hidden = !pending;
    cancelStudy.disabled = !pending || pending.cancelled;
    cancelStudy.textContent = pending?.cancelled ? "Cancelling…" : "Cancel";
    const receipt = byId("intervention-receipt");
    receipt.textContent = !ownerAvailable ? "The live world is unavailable. Saved comparisons run independently."
      : controller.commandError || (controller.receipt ? interventionReceiptText(controller.receipt)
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
    if (!enabled || !ownerAvailable || !frame?.playback.paused || lateRead) return;
    const revision = frame.identity.publicationRevision;
    const canRead = controller.lastHistoryPublication !== revision && !controller.historyPending;
    const canSettle = controller.receipt?.journalState === "pending"
      && controller.lastStatusPublication !== revision && !controller.commandPending;
    if (!canRead && !canSettle) return;
    // A Step can arrive inside the sampling cooldown. With a paused owner there
    // is no later frame to trigger that read, so schedule one trailing observation.
    lateRead = setTimeout(() => {
      lateRead = undefined;
      if (!enabled || !ownerAvailable || !frame?.playback.paused) return;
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
    if (control.tick === result.control.finalTick && result.control.terminalDigest) {
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = "Terminal scientific digest";
      row.append(heading);
      const left = result.control.terminalDigest, right = result.treatment.terminalDigest;
      for (const value of [describeTerminalDigest(left), describeTerminalDigest(right), compareTerminalDigest(left, right)]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      rows.push(row);
    }
    byId("study-measures").replaceChildren(...rows);
  }

  function active(job) {
    return pending === job && !job.cancelled && !job.abort.signal.aborted;
  }

  function clearResult() {
    result = resultOrigin = resultFile = resultCheckpoint = undefined;
    byId("study-result").hidden = true;
  }

  function clearReference() {
    reference = undefined;
    referenceRefused = false;
    referenceStatus.textContent = imported
      ? "Choose previous results from this saved comparison to check a repeated run."
      : "Open a saved comparison before choosing its previous results.";
  }

  function begin(kind, origin, message) {
    const job = { id: ++nextId, kind, origin, abort: new AbortController(), dispatched: false, cancelled: false };
    pending = job;
    if (kind === "study") clearResult();
    if (message !== undefined) studyStatus.textContent = message;
    render();
    return job;
  }

  function finish(job, status) {
    if (!job || pending !== job) return;
    pending = undefined;
    job.abort.abort();
    if (status !== undefined) studyStatus.textContent = status;
    render();
  }

  function cancelPending(message = "Comparison cancelled.") {
    const job = pending;
    if (!job || job.cancelled) return;
    job.cancelled = true;
    job.cancelMessage = message;
    job.abort.abort();
    if (job.dispatched) {
      // The worker releases the restored owner before acknowledging cancellation.
      studyStatus.textContent = "Cancelling comparison…";
      worker.postMessage({ type: "cancel-study", id: job.id });
      render();
      return;
    }
    if (job.kind === "file") fileStatus.textContent = "Saved comparison check cancelled. Choose the file again to retry.";
    if (job.kind === "reference") {
      referenceRefused = true;
      referenceStatus.textContent = "Previous results check cancelled. Choose them again or clear the reference before repeating.";
    }
    finish(job, job.kind === "file" ? "Saved comparison check cancelled. No simulation was restored."
      : job.kind === "reference" ? "Previous results check cancelled; the reference has not been accepted."
        : message);
  }

  function checkpointLimit(job) {
    if (codecLimit !== undefined) return Promise.resolve(codecLimit);
    return new Promise((resolve, reject) => {
      const complete = (ok, value) => {
        if (job.limit !== waiting) return;
        job.limit = undefined;
        job.abort.signal.removeEventListener("abort", aborted);
        if (ok) resolve(value);
        else reject(value);
      };
      const aborted = () => complete(false, new Error("Study preparation cancelled."));
      const waiting = {
        resolve: (value) => complete(true, value),
        reject: (error) => complete(false, error),
      };
      job.limit = waiting;
      job.abort.signal.addEventListener("abort", aborted, { once: true });
      if (!active(job)) { aborted(); return; }
      try { worker.postMessage({ type: "study-limit", id: job.id }); }
      catch (error) { waiting.reject(error); }
    });
  }

  function sameInputs(left, right) {
    if (left === right) return true;
    if (!left || !right || typeof left !== "object" || typeof right !== "object"
        || Array.isArray(left) !== Array.isArray(right)) return false;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length
      && keys.every((key) => Object.hasOwn(right, key) && sameInputs(left[key], right[key]));
  }

  function dispatch(job, prepared) {
    if (!active(job)) return;
    const { bytes, ...plan } = prepared.job;
    job.plan = plan;
    job.checkpoint = prepared.checkpoint;
    job.file = prepared.file;
    studyStatus.textContent = "Restoring independent comparison copies at tick " + count.format(BigInt(plan.source.tick)) + "…";
    worker.postMessage({ id: job.id, job: prepared.job }, [bytes.buffer]);
    job.dispatched = true;
    render();
  }

  async function compare() {
    if (run.disabled) return;
    // A new live capture replaces the selected study source; an older file or
    // reference must not silently remain the next Reproduce target.
    imported = undefined;
    clearReference();
    fileStatus.textContent = "No completed comparison is available to save.";
    const job = begin("study", "current", "Capturing the paused world…");
    try {
      if (!ticks.reportValidity()) throw new Error("Choose a valid comparison horizon.");
      const horizon = ticks.valueAsNumber;
      let schedule;
      if (authoredPlan.length) schedule = validateLocalStudySchedule(authoredPlan, horizon);
      else {
        if (!delay.reportValidity()) throw new Error("Choose a comparison horizon and a delay inside it.");
        schedule = validateLocalStudySchedule(
          [{ delayTicks: delay.valueAsNumber, action: describeAction() }], horizon);
      }
      const limit = await checkpointLimit(job);
      if (!active(job)) return;
      const { value } = await request("captureStudy", { schedule, ticks: horizon });
      if (!active(job)) return;
      const captured = validateLocalStudyJob(value, limit);
      if (captured.ticks !== horizon || !sameInputs(captured.schedule, schedule)) {
        throw new Error("The captured comparison differs from the requested horizon or ordered interventions.");
      }
      const prepared = globalThis.crypto?.subtle
        ? await createLocalStudyFile(captured, limit, { signal: job.abort.signal })
        : { job: { ...captured, bytes: captured.bytes.slice() },
          checkpoint: { bytes: captured.bytes.byteLength, sha256: null }, file: null };
      dispatch(job, prepared);
    } catch (error) {
      if (pending !== job) return;
      fileStatus.textContent = "No completed comparison is available to save.";
      finish(job, text(error));
    }
  }

  async function openSaved(file) {
    if (openStudy.disabled || !file) return;
    imported = undefined;
    clearReference();
    clearResult();
    const job = begin("file", "file", "Checking the saved comparison. No simulation has been restored.");
    fileStatus.textContent = "Checking the saved comparison and its embedded checkpoint…";
    try {
      if (!(file instanceof Blob) || !file.size || file.size > MAX_LOCAL_STUDY_FILE_BYTES) {
        throw new Error("Choose a saved comparison within the supported file-size limit.");
      }
      const limit = await checkpointLimit(job);
      if (!active(job)) return;
      const loaded = await readLocalStudyFile(file, limit, { signal: job.abort.signal });
      if (!active(job)) return;
      const { source, ticks: horizon, schedule } = loaded.job;
      // Keep the immutable Blob, not a transferable buffer that a run will detach.
      imported = Object.freeze({ file, source, ticks: horizon, schedule, checkpoint: loaded.checkpoint });
      fileStatus.textContent = "Saved comparison from tick " + count.format(BigInt(source.tick))
        + " · " + horizon + " ticks per arm · checkpoint SHA-256 " + loaded.checkpoint.sha256
        + ". Ordered plan: " + JSON.stringify(schedule)
        + ". Ready to repeat; the live world has not been replaced.";
      clearReference();
      finish(job, "Saved comparison verified. Repeat to run independent copies; no simulation has been restored.");
    } catch (error) {
      if (pending !== job) return;
      fileStatus.textContent = "Saved comparison refused: " + text(error);
      finish(job, "The saved comparison was not opened. No simulation was restored.");
    }
  }

  async function openPrevious(file) {
    if (openReference.disabled || !file) return;
    const selected = imported;
    reference = undefined;
    referenceRefused = true;
    const job = begin("reference", "file");
    referenceStatus.textContent = "Checking previous results against this checkpoint and ordered plan…";
    try {
      const checked = await readLocalStudyReference(file, selected, { signal: job.abort.signal });
      if (!active(job) || imported !== selected) return;
      reference = checked;
      referenceRefused = false;
      referenceStatus.textContent = "Previous results identify this checkpoint and ordered plan. Repeat to compare the observed samples and terminal digests.";
      finish(job);
    } catch (error) {
      if (pending !== job) return;
      referenceStatus.textContent = "Previous results refused: " + text(error)
        + ". Choose matching results or clear the reference before repeating.";
      finish(job);
    }
  }

  async function repeatSaved() {
    if (reproduce.disabled) return;
    const selected = imported;
    const job = begin("study", "file", "Reading the saved source and exact study inputs…");
    job.prior = reference;
    try {
      const limit = await checkpointLimit(job);
      if (!active(job)) return;
      // Each run decodes a fresh buffer, so repeated transfers never detach
      // the selected source or borrow current live-owner/form inputs.
      const prepared = await readLocalStudyFile(selected.file, limit, { signal: job.abort.signal });
      if (!active(job) || imported !== selected) return;
      dispatch(job, prepared);
    } catch (error) { finish(job, text(error)); }
  }

  function download(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    try {
      link.href = url;
      link.download = filename;
      document.body.append(link);
      link.click();
    } finally {
      link.remove();
      // Let the browser consume the Blob after click() returns.
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    }
  }

  for (const [button, arm, saved] of reviewButtons) button.addEventListener("click", async () => {
    if (button.disabled) return;
    const observations = saved ? reference : result;
    const tick = saved ? observations.source.tick : observations[arm].samples[Number(cursor.value)].tick;
    const sourceFile = saved ? imported.file : resultFile;
    const proof = saved ? imported.checkpoint : resultCheckpoint;
    const job = begin("review", "file", `Reconstructing the ${arm} arm at tick ${tick} and checking its endpoint…`);
    try {
      await reviewArm(sourceFile, { result: observations, arm, tick, checkpoint: proof }, job.abort.signal);
      finish(job, "Study frame review finished.");
    } catch (error) { finish(job, text(error)); }
  });
  saveStudy.addEventListener("click", () => {
    if (saveStudy.disabled) return;
    try {
      download(resultFile, "scriptbots-comparison-" + result.source.tick + "-" + result.control.finalTick + ".sbstudy");
    } catch (error) { fileStatus.textContent = "Comparison download unavailable: " + text(error); }
  });
  saveResult.addEventListener("click", () => {
    if (saveResult.disabled) return;
    try {
      download(new Blob([JSON.stringify({ ...result, checkpoint: resultCheckpoint }, null, 2) + "\n"],
        { type: "application/json" }),
      "scriptbots-comparison-" + result.source.tick + "-" + result.control.finalTick + ".json");
    } catch (error) { studyStatus.textContent = "Results download unavailable: " + text(error); }
  });
  openStudy.addEventListener("click", () => { if (!openStudy.disabled) studyFile.click(); });
  studyFile.addEventListener("change", () => {
    const file = studyFile.files?.[0];
    studyFile.value = "";
    void openSaved(file);
  });
  openReference.addEventListener("click", () => { if (!openReference.disabled) referenceFile.click(); });
  referenceFile.addEventListener("change", () => {
    const file = referenceFile.files?.[0];
    referenceFile.value = "";
    void openPrevious(file);
  });
  clearReferenceButton.addEventListener("click", () => {
    if (clearReferenceButton.disabled) return;
    clearReference();
    render();
  });
  reproduce.addEventListener("click", () => void repeatSaved());
  cancelStudy.addEventListener("click", () => cancelPending());

  function unavailable(error) {
    workerReady = false;
    delete byId("field").dataset.studyReady;
    const job = pending;
    if (job?.kind === "file") {
      fileStatus.textContent = "Saved comparison check unavailable: " + error;
      finish(job, "The saved comparison could not be verified. No simulation was restored.");
    } else if (job?.kind === "reference") {
      referenceRefused = true;
      referenceStatus.textContent = "Previous results check unavailable: " + error
        + ". Choose them again or clear the reference before repeating.";
      finish(job, "Previous results were not accepted.");
    } else if (job) {
      if (job.origin === "current") fileStatus.textContent = "No completed comparison is available to save.";
      finish(job, error);
    } else studyStatus.textContent = error;
    render();
  }

  worker.addEventListener("error", (event) => unavailable(event.message || "The comparison worker could not start."));
  worker.addEventListener("messageerror", () => unavailable("The comparison worker returned an unreadable message."));
  worker.addEventListener("message", ({ data }) => {
    if (!data || typeof data !== "object" || Array.isArray(data)) return;
    if (data.ready === true) {
      workerReady = true;
      byId("field").dataset.studyReady = "true";
      if (!globalThis.crypto?.subtle) fileStatus.textContent = "Portable study files require Web Crypto on a secure connection. Current-world comparisons remain available.";
      render();
      return;
    }
    if (data.unavailable) { unavailable(String(data.unavailable).slice(0, 1024)); return; }
    const job = pending;
    if (!job || data.id !== job.id) return;
    if (job.limit) {
      if (Object.hasOwn(data, "error")) job.limit.reject(new Error(String(data.error).slice(0, 1024)));
      else if (Object.hasOwn(data, "checkpointLimit")) {
        if (!Number.isSafeInteger(data.checkpointLimit) || data.checkpointLimit < 1) {
          job.limit.reject(new Error("The browser package did not provide a valid checkpoint byte limit."));
        } else {
          codecLimit = data.checkpointLimit;
          job.limit.resolve(codecLimit);
        }
      }
      return;
    }
    if (job.kind !== "study" || !job.dispatched) return;
    if (data.progress) {
      const { arm, done, total } = data.progress;
      if (!job.cancelled && ["control", "treatment"].includes(arm) && total === job.plan.ticks
          && Number.isSafeInteger(done) && done >= 0 && done <= total) {
        studyStatus.textContent = (arm === "control" ? "Control" : "Treatment") + " · " + done + " / " + total + " ticks";
      }
      return;
    }
    // Review responses and malformed metadata cannot release a busy study slot.
    if (job.cancelled && data.cancelled === true) { finish(job, job.cancelMessage); return; }
    if (!Object.hasOwn(data, "result") && !Object.hasOwn(data, "error")) return;
    if (job.cancelled) { finish(job, job.cancelMessage); return; }
    if (Object.hasOwn(data, "error")) { finish(job, String(data.error).slice(0, 1024)); return; }
    try {
      const checked = validateLocalStudyResult(data.result, job.plan);
      result = checked;
      resultOrigin = job.origin;
      resultFile = job.file;
      resultCheckpoint = job.checkpoint;
      cursor.max = result.control.samples.length - 1;
      cursor.value = cursor.max;
      let status = "Both arms reached the requested endpoint.";
      if (job.prior) {
        const { measurements, differences, first } = compareLocalStudySamples(job.prior, result);
        if (first) {
          status += " " + differences + " of " + measurements + " sampled measurements differ from the saved result."
            + " First difference at tick " + first.tick + ", " + first.arm + " " + first.metric
            + ": saved " + (first.expected ?? "unavailable") + ", repeated " + (first.actual ?? "unavailable") + ".";
          cursor.value = String(result.control.samples.findIndex((sample) => sample.tick === first.tick));
        } else status += " All " + measurements + " sampled measurements match the saved result across both arms.";
        status += " Terminal scientific digest compared with each saved arm: control "
          + compareTerminalDigest(job.prior.control.terminalDigest, result.control.terminalDigest)
          + ", treatment " + compareTerminalDigest(job.prior.treatment.terminalDigest, result.treatment.terminalDigest) + ".";
      }
      byId("study-result").hidden = false;
      showSample();
      if (!job.file) fileStatus.textContent = "Portable-file export requires Web Crypto on a secure connection. Results remain available with no verified checkpoint checksum.";
      else if (job.origin === "current") fileStatus.textContent = "Save this comparison with its exact checkpoint and ordered plan."
        + " Checkpoint SHA-256 " + job.checkpoint.sha256 + ".";
      finish(job, status);
    } catch (error) {
      clearResult();
      finish(job, text(error));
    }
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
  ticks.addEventListener("input", () => {
    delay.max = Math.max(0, (ticks.valueAsNumber || 1) - 1);
    planNotice = "";
    render();
  });
  addStudyAction.addEventListener("click", addDraftToPlan);
  clearStudyPlanButton.addEventListener("click", () => {
    if (clearStudyPlanButton.disabled) return;
    authoredPlan = Object.freeze([]);
    planNotice = "";
    render();
  });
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
    enable(value, liveAvailable = true) {
      enabled = value;
      ownerAvailable = liveAvailable;
      if (!enabled && pending?.kind === "review") cancelPending("Study review closed.");
      if (!ownerAvailable && pending?.origin === "current") {
        cancelPending("The live world became unavailable; its comparison result was discarded.");
      }
      if (!value || !ownerAvailable) {
        clearTimeout(lateRead);
        lateRead = undefined;
      }
      if (value && ownerAvailable && frame) controller.observe(frame, frame.world.id);
      controller.setEnabled(value && ownerAvailable);
      render();
    },
    frame(next) {
      if (frame && frame.world.id !== next.world.id) {
        if (authoredPlan.length) {
          authoredPlan = Object.freeze([]);
          planNotice = "The source world changed. Its authored study plan was cleared.";
        }
        if (pending?.origin === "current") {
          cancelPending(pending.dispatched ? "The comparison belonged to the previous world."
            : "The source world changed before capture completed.");
        } else if (!pending && resultOrigin !== "file") studyStatus.textContent = "";
        controller.reset();
        if (resultOrigin !== "file") {
          clearResult();
          if (!imported && pending?.origin !== "file") {
            fileStatus.textContent = "Capture a new comparison or open a saved comparison to repeat it.";
          }
        }
      }
      frame = next;
      // A disc may reach at most half the shorter side, so it never covers a point twice.
      const { width, height } = frame.snapshot.world;
      const reach = String(Math.max(1, Math.floor(Math.min(width, height) / 2)));
      if (radius.max !== reach) radius.max = reach;
      describe();
      if (enabled && ownerAvailable) controller.observe(frame, frame.world.id);
    },
  };
}
