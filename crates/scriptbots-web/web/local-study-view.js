import { captureLocalStudy, createLocalStudyFile, readLocalStudyFile, readLocalStudyReference,
  compareLocalStudySamples, compareTerminalDigest, validateLocalStudyResult,
  validateLocalStudySchedule, MAX_STUDY_INTERVENTIONS } from "./local-study.js";

function describeAction(action) {
  if (action.kind === "set_closed_world") return action.closed ? "Close automatic population injection" : "Allow configured population injection";
  const region = action.region.shape === "all" ? "whole world"
    : action.region.shape === "disc" ? `disc at (${action.region.x}, ${action.region.y}), radius ${action.region.radius}`
    : `rectangle at (${action.region.x}, ${action.region.y}), ${action.region.w} × ${action.region.h}`;
  const effect = {
    drought: `Drought: ${action.growth_scale}× food growth for ${action.ticks} ticks`,
    embargo: `Food embargo for ${action.ticks} ticks`,
    bloom: `Food bloom: add ${action.amount} per cell`,
    meteor: `Meteor: remove ${action.lethality} health and ${action.scorch} of food`,
  }[action.kind];
  return `${effect} · ${region}`;
}

export function attachLocalStudy(panel, { getOwner, getAction, getLimit, createWorker }) {
  const field = name => panel.querySelector(`#local-study-${name}`);
  const run = field("run"), cancel = field("cancel"), status = field("status"), table = field("metrics");
  const horizon = field("ticks"), delay = field("delay");
  const add = field("add"), clear = field("clear"), scheduleList = field("schedule"), scheduleStatus = field("schedule-status");
  horizon.addEventListener("input", () => {
    delay.max = horizon.validity.valid && Number.isInteger(horizon.valueAsNumber)
      ? String(horizon.valueAsNumber - 1) : "0";
    showSchedule();
  });
  const exportLink = field("export");
  const fileExport = field("file-export"), fileInput = field("import"), replay = field("replay"), fileStatus = field("file-status");
  const referenceInput = field("reference"), referenceClear = field("reference-clear"), referenceStatus = field("reference-status");
  const samplePicker = field("sample"), sampleControls = field("samples"), sampleLabel = field("sample-label");
  let task = null, url = null, fileUrl = null, available = false, replayAvailable = false, report = null, imported = null;
  let schedule = [], scheduleButtons = [];
  let reference = null, referenceRefused = false;

  function controls() {
    run.disabled = !available || task !== null;
    cancel.disabled = task === null;
    fileInput.disabled = !replayAvailable || task !== null;
    replay.disabled = !replayAvailable || !imported || task !== null || referenceRefused;
    referenceInput.disabled = !replayAvailable || !imported || task !== null;
    referenceClear.disabled = task !== null || (!reference && !referenceRefused);
    add.disabled = !available || task !== null || schedule.length >= MAX_STUDY_INTERVENTIONS;
    clear.disabled = task !== null || schedule.length === 0;
    for (const { button, allowed } of scheduleButtons) button.disabled = task !== null || !allowed;
  }

  function showSchedule() {
    scheduleList.replaceChildren();
    scheduleButtons = [];
    schedule.forEach((entry, index) => {
      const item = panel.ownerDocument.createElement("li");
      const description = panel.ownerDocument.createElement("span");
      description.textContent = `${index + 1}. After ${entry.delayTicks} ticks: ${describeAction(entry.action)}. `;
      item.append(description);
      for (const [label, offset] of [["Earlier at this tick", -1], ["Later at this tick", 1], ["Remove", 0]]) {
        const button = panel.ownerDocument.createElement("button");
        button.type = "button";
        button.textContent = label;
        const allowed = offset === 0 || schedule[index + offset]?.delayTicks === entry.delayTicks;
        scheduleButtons.push({ button, allowed });
        button.addEventListener("click", () => {
          if (task || !allowed || schedule[index] !== entry) return;
          const next = [...schedule];
          if (offset === 0) next.splice(index, 1);
          else [next[index], next[index + offset]] = [next[index + offset], next[index]];
          schedule = next;
          showSchedule();
        });
        item.append(button);
      }
      scheduleList.append(item);
    });
    if (schedule.length === 0) {
      scheduleStatus.textContent = "No saved schedule entries. Run uses the selected intervention and delay above. Add entries to compare a sequence.";
    } else {
      try {
        validateLocalStudySchedule(schedule, horizon.valueAsNumber);
        scheduleStatus.textContent = `${schedule.length} of ${MAX_STUDY_INTERVENTIONS} interventions. Run uses only this saved schedule. Actions at the same tick run from top to bottom before the next scientific tick.`;
      } catch (error) { scheduleStatus.textContent = `Schedule needs correction: ${error.message}`; }
    }
    controls();
  }

  add.addEventListener("click", () => {
    if (!available || task || schedule.length >= MAX_STUDY_INTERVENTIONS) return;
    try {
      const owner = getOwner();
      schedule = validateLocalStudySchedule([...schedule,
        { delayTicks: delay.valueAsNumber, action: getAction(owner.frame()) }], horizon.valueAsNumber);
      showSchedule();
    } catch (error) { scheduleStatus.textContent = `Intervention not added: ${error.message}`; }
  });
  clear.addEventListener("click", () => {
    if (task) return;
    schedule = [];
    showSchedule();
  });

  function clearReport() {
    report = null;
    sampleControls.hidden = true;
    table.replaceChildren();
    exportLink.hidden = true;
    exportLink.removeAttribute("href");
    fileExport.hidden = true;
    fileExport.removeAttribute("href");
    if (url) URL.revokeObjectURL(url);
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    url = fileUrl = null;
  }
  function stop() {
    const previous = task;
    task = null;
    previous?.abort.abort();
    previous?.worker?.terminate();
    controls();
  }
  function reset() {
    stop();
    imported = null;
    clearReference();
    schedule = [];
    fileInput.value = "";
    fileStatus.textContent = "Choose a saved study to inspect its source and repeat it on independent copies.";
    clearReport();
    status.textContent = "";
    showSchedule();
  }
  function showSample() {
    if (!report) return;
    const index = Number(samplePicker.value);
    if (!Number.isSafeInteger(index) || index < 0 || index >= report.control.samples.length) return;
    const control = report.control.samples[index], treatment = report.treatment.samples[index];
    const tick = BigInt(control.tick);
    const queues = report.treatment.receipts.map(receipt => BigInt(receipt.applicationBoundary.tick));
    const atBoundary = queues.filter(queueTick => queueTick === tick).length;
    const earlier = queues.filter(queueTick => queueTick < tick).length;
    const phase = atBoundary ? `${atBoundary} treatment${atBoundary === 1 ? "" : "s"} queued here; observation precedes these actions`
      : earlier === 0 ? "before treatment" : `after ${earlier} of ${queues.length} scheduled treatments`;
    sampleLabel.textContent = `Scientific tick ${control.tick} · observation ${index + 1} of ${report.control.samples.length} · ${phase}`;
    table.replaceChildren();
    const row = (tag, values) => {
      const tr = table.insertRow();
      for (const value of values) {
        const cell = panel.ownerDocument.createElement(tag);
        cell.textContent = value;
        tr.append(cell);
      }
    };
    row("th", ["Measure", "Control", "Treatment", "Treatment − control"]);
    for (const [key, label] of [["population", "Population"], ["averageEnergy", "Mean energy"], ["averageHealth", "Mean health"]]) {
      const format = n => n === null ? "—" : key === "population" ? String(n) : String(Number(n.toPrecision(6)));
      const diff = control[key] === null || treatment[key] === null ? null : treatment[key] - control[key];
      row("td", [label, format(control[key]), format(treatment[key]), format(diff)]);
    }
    if (index === report.control.samples.length - 1 && report.control.terminalDigest) {
      const describe = digest => {
        if (digest.status === "unavailable") return "Unavailable: " + digest.reason;
        const omissions = [];
        if (!digest.evaluatorStateCovered) omissions.push("evaluator state");
        if (!digest.factoryStateCovered) omissions.push("factory state");
        return digest.overall + (omissions.length ? " (excludes some " + omissions.join(" and ") + ")" : "");
      };
      const left = report.control.terminalDigest, right = report.treatment.terminalDigest;
      row("td", ["Terminal scientific digest", describe(left), describe(right), compareTerminalDigest(left, right)]);
    }
  }
  samplePicker.addEventListener("input", showSample);
  function showResult(result, file) {
    report = result;
    const last = result.control.samples.length - 1;
    samplePicker.max = String(last);
    samplePicker.value = String(last);
    sampleControls.hidden = false;
    showSample();
    const summary = result.schedule.map((entry, index) => `${entry.action.kind} queued at tick ${result.treatment.receipts[index].applicationBoundary.tick}`).join("; ");
    status.textContent = `One saved world · ${summary} · tick ${result.source.tick} to ${result.control.finalTick}. Differences describe this pair of runs.`;
    url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    exportLink.href = url;
    exportLink.download = `scriptbots-local-study-${result.source.tick}-${result.control.finalTick}.json`;
    exportLink.hidden = false;
    if (file) {
      fileUrl = URL.createObjectURL(file);
      fileExport.href = fileUrl;
      fileExport.download = `scriptbots-local-study-${result.source.tick}-${result.control.finalTick}.sbstudy`;
      fileExport.hidden = false;
    } else {
      status.textContent += " Portable-file export requires Web Crypto on a secure connection.";
    }
  }

  async function launch(prepare) {
    if (task) return;
    clearReport();
    const current = { kind: "study", abort: new AbortController(), worker: null };
    task = current;
    controls();
    status.textContent = "Preparing the saved source and exact study inputs…";
    try {
      const { job, checkpoint, file, prior } = await prepare(current.abort.signal);
      if (task !== current) return;
      const { bytes: _, ...expected } = job;
      const worker = createWorker();
      current.worker = worker;
      status.textContent = `Restoring the control at tick ${job.source.tick}…`;
      worker.onmessage = ({ data }) => {
        if (task !== current) return;
        if (data?.progress) {
          const { arm, done, total } = data.progress;
          if (["control", "treatment"].includes(arm) && total === expected.ticks
              && Number.isSafeInteger(done) && done >= 0 && done <= total) {
            status.textContent = `${arm} · ${done} / ${total} ticks`;
          }
        } else {
          try {
            if (data.error) throw new Error(String(data.error).slice(0, 1024));
            const result = validateLocalStudyResult(data.result, expected);
            stop();
            showResult({ ...result, checkpoint }, file);
            if (prior) {
              const { measurements, differences, first } = compareLocalStudySamples(prior, result);
              if (first) {
                const labels = { population: "population", averageEnergy: "mean energy", averageHealth: "mean health" };
                status.textContent += ` ${differences} of ${measurements} sampled measurements differ from the saved result. First difference at tick ${first.tick}, ${first.arm} ${labels[first.metric]}: saved ${first.expected ?? "unavailable"}, repeated ${first.actual ?? "unavailable"}.`;
                samplePicker.value = String(result.control.samples.findIndex(sample => sample.tick === first.tick));
                showSample();
              } else {
                status.textContent += ` All ${measurements} sampled measurements match the saved result across both arms.`;
              }
              if (result.control.terminalDigest || prior.control.terminalDigest) {
                const outcome = arm => compareTerminalDigest(prior[arm].terminalDigest, result[arm].terminalDigest);
                status.textContent += ` Terminal scientific digest compared with the saved run: control ${outcome("control")}, treatment ${outcome("treatment")}.`;
              }
            }
          } catch (error) {
            stop();
            clearReport();
            status.textContent = `Study failed: ${String(error.message ?? error).slice(0, 1024)}`;
          }
        }
      };
      worker.onerror = worker.onmessageerror = () => {
        if (task !== current) return;
        stop();
        status.textContent = "The study worker failed. Check that the browser package is available.";
      };
      worker.postMessage(job, [job.bytes.buffer]);
    } catch (error) {
      if (task !== current) return;
      stop();
      status.textContent = `Study unavailable: ${String(error.message ?? error).slice(0, 1024)}`;
    }
  }

  run.addEventListener("click", () => {
    if (!available || task) return;
    return launch(signal => {
      const owner = getOwner();
      const selected = schedule.length ? schedule : [{ delayTicks: delay.valueAsNumber, action: getAction(owner.frame()) }];
      const job = captureLocalStudy(owner, selected, horizon.valueAsNumber, getLimit());
      return globalThis.crypto?.subtle ? createLocalStudyFile(job, getLimit(), { signal })
        : { job, checkpoint: { bytes: job.bytes.byteLength, sha256: null }, file: null };
    });
  });

  fileInput.addEventListener("change", async () => {
    if (!replayAvailable || task) return;
    const file = fileInput.files?.[0];
    // Permit choosing the same file after a refusal or cancelled read.
    fileInput.value = "";
    imported = null;
    clearReference();
    controls();
    if (!file) { fileStatus.textContent = "No saved study selected."; return; }
    const current = { kind: "import", abort: new AbortController(), worker: null };
    task = current;
    controls();
    fileStatus.textContent = "Checking the saved study and checkpoint…";
    try {
      const loaded = await readLocalStudyFile(file, getLimit(), { signal: current.abort.signal });
      if (task !== current) return;
      // Retain the immutable file, not a second long-lived copy of its checkpoint buffer.
      const { source, ticks, schedule } = loaded.job;
      imported = { file, source, ticks, schedule, checkpoint: loaded.checkpoint };
      const summary = loaded.job.schedule.map(entry => `${entry.action.kind} queued at tick ${BigInt(loaded.job.source.tick) + BigInt(entry.delayTicks)} after ${entry.delayTicks} ticks`).join("; ");
      fileStatus.textContent = `Saved comparison · source tick ${loaded.job.source.tick} · ${loaded.job.ticks} ticks per arm · ${summary} · checkpoint SHA-256 ${loaded.checkpoint.sha256}. Ready to repeat; no world has been restored.`;
      stop();
    } catch (error) {
      if (task !== current) return;
      stop();
      fileStatus.textContent = `Study file refused: ${String(error.message ?? error).slice(0, 1024)}`;
    }
  });

  function clearReference() {
    reference = null;
    referenceRefused = false;
    referenceInput.value = "";
    referenceStatus.textContent = "No reference result selected. Repeat will produce a fresh observation.";
    controls();
  }
  referenceClear.addEventListener("click", () => { if (!task) clearReference(); });
  referenceInput.addEventListener("change", async () => {
    if (!replayAvailable || !imported || task) return;
    const file = referenceInput.files?.[0];
    referenceInput.value = "";
    if (!file) return;
    reference = null;
    referenceRefused = true;
    const current = { kind: "reference", abort: new AbortController(), worker: null };
    task = current;
    controls();
    referenceStatus.textContent = "Checking the result against the saved checkpoint and schedule…";
    try {
      const loaded = await readLocalStudyReference(file, imported, { signal: current.abort.signal });
      if (task !== current) return;
      reference = loaded;
      referenceRefused = false;
      referenceStatus.textContent = `Reference loaded for ${loaded.control.samples.length} recorded ticks. Repeat to compare population, mean energy and mean health in both arms.`;
    } catch (error) {
      if (task !== current) return;
      referenceStatus.textContent = `Reference refused: ${String(error.message ?? error).slice(0, 1024)}. Choose another result or clear the reference.`;
    }
    stop();
  });

  replay.addEventListener("click", () => {
    if (!replayAvailable || !imported || task || referenceRefused) return;
    const selected = imported;
    const prior = reference;
    return launch(async signal => ({ ...await readLocalStudyFile(selected.file, getLimit(), { signal }), prior }));
  });
  cancel.addEventListener("click", () => {
    if (task?.kind === "import") fileStatus.textContent = "Study file check cancelled. Choose the file again to retry.";
    if (task?.kind === "reference") referenceStatus.textContent = "Reference check cancelled. Choose a result or clear the reference to repeat.";
    stop();
    status.textContent = "Study cancelled.";
  });
  showSchedule();
  return { reset, setAvailable(value, canReplay = value) {
    available = value;
    replayAvailable = canReplay;
    controls();
  } };
}
