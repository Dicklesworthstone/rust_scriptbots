import { observatory } from "./observatory.mjs";
import { labExperiments } from "./lab-experiments.mjs";
import { validateBrainInspection, validateInspection } from "./inspector.js";
import { NarrativeController } from "./narrative.js";
import { presets, startupPreset } from "../assets/presets/catalog.mjs";
import { shareCard } from "./share.mjs";
import { genomePanel } from "./genome-panel.mjs";
import { downloadAsset } from "./download.mjs";
import { nativeLab } from "./native-lab.mjs";

const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat();
const number = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const title = (value) => value.replaceAll("_", " ").replace(/^./, (first) => first.toUpperCase());
const message = (error) => error?.message || String(error);

function savedPreset(mode, operation) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open("scriptbots-world-presets", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("worlds", { keyPath: "name" });
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      try {
        const transaction = db.transaction("worlds", mode);
        const result = operation(transaction.objectStore("worlds"));
        transaction.oncomplete = () => { db.close(); resolve(result.result); };
        transaction.onabort = () => { db.close(); reject(result.error ?? transaction.error); };
      } catch (error) {
        db.close();
        reject(error);
      }
    };
  });
}

function signalRows(root, signals) {
  if (root.children.length !== signals.length) root.replaceChildren();
  signals.forEach(({ name, value }, index) => {
    let row = root.children[index];
    if (!row) {
      row = document.createElement("div");
      row.className = "signal";
      const meter = document.createElement("meter");
      meter.max = 1;
      row.append(document.createElement("span"), meter, document.createElement("output"));
      root.append(row);
    }
    const label = title(name);
    const [text, meter, valueLabel] = row.children;
    text.textContent = name === "temperature" ? "Temp." : label;
    meter.setAttribute("aria-label", label + " magnitude");
    meter.value = Math.min(1, Math.abs(value));
    valueLabel.textContent = number.format(value);
  });
}

function inheritedRows(inherited) {
  const root = byId("inherited-traits");
  const modifiers = inherited.traitModifiers;
  const rows = [
    ["Parents", inherited.lineage.filter(Boolean).join(", ") || "Founder"],
    ["Recorded lifetime balance", number.format(inherited.foodBalanceTotal)],
    ["Reproductive progress", number.format(inherited.reproductionCounter)],
    ["Temperature preference", number.format(inherited.temperaturePreference)],
    ["Clock divisors", inherited.clockScales.map((value) => number.format(value)).join(" / ")],
    ["Sound output", number.format(inherited.soundOutput)],
    ["Sharing intent", number.format(inherited.giveIntent)],
    ["Mutation rates", [inherited.mutationRates.primary, inherited.mutationRates.secondary]
      .map((value) => value.toPrecision(3)).join(" / ")],
    ...Object.entries(modifiers).map(([trait, value]) => [title(trait), number.format(value)]),
  ];
  if (!root.children.length) {
    for (const [label] of rows) {
      const row = document.createElement("div");
      const term = document.createElement("dt");
      term.textContent = label;
      row.append(term, document.createElement("dd"));
      root.append(row);
    }
  }
  rows.forEach(([, value], index) => { root.children[index].lastChild.textContent = value; });
}

function showBrain(data) {
  const root = byId("brain-activity");
  root.replaceChildren();
  const description = document.createElement("p");
  root.append(description);
  if (data.status !== "ready") {
    description.textContent = title(data.reason) + ".";
    return;
  }
  description.textContent = "Tick " + count.format(BigInt(data.source.tick)) + " · " + title(data.activitySource);
  for (const layer of data.activations.layers) {
    if (!layer.values.length) continue;
    const label = document.createElement("h5");
    const band = document.createElement("div");
    const values = layer.values;
    const visible = Math.min(48, values.length);
    label.textContent = layer.name + " · " + values.length + " values"
      + (visible < values.length ? " in " + visible + " groups" : "");
    band.className = "activations";
    band.setAttribute("role", "img");
    band.setAttribute("aria-label", label.textContent);
    for (let index = 0; index < visible; index++) {
      let value = 0;
      for (let at = Math.floor(index * values.length / visible);
        at < Math.floor((index + 1) * values.length / visible); at++) {
        if (Math.abs(values[at]) > Math.abs(value)) value = values[at];
      }
      const cell = document.createElement("span");
      cell.dataset.sign = value < 0 ? "negative" : "positive";
      cell.style.setProperty("--level", Math.min(50, Math.abs(value) * 25) + "%");
      cell.title = number.format(value);
      band.append(cell);
    }
    root.append(label, band);
  }
}

function download(bytes, name, type = "application/octet-stream") {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  // The browser reads the blob after click() returns, and revoking the URL first cancels the
  // download; on a loaded machine that read can come late (a test download was canceled with the
  // old one-second delay). FileSaver.js waits 40 seconds for the same reason.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function diagnosticsPanel(request, rendererStatus) {
  const panel = document.createElement("details");
  panel.className = "instrument runtime-diagnostics";
  panel.innerHTML = '<summary>Diagnostics</summary><p class="subtle" role="status"></p>'
    + '<dl class="diagnostics-metrics" hidden></dl>'
    + '<div class="inline-actions"><button type="button">Sample again</button>'
    + '<button type="button" disabled>Download diagnostics</button></div>';
  byId("lab-panel").querySelector(".lab-grid").before(panel);
  const [, status, metrics, actions] = panel.children;
  const [refresh, save] = actions.children;
  let read;
  let report;

  function clear() {
    read = undefined;
    report = undefined;
    status.textContent = "Sample the current world.";
    metrics.hidden = true;
    refresh.disabled = false;
    save.disabled = true;
  }

  async function sample() {
    const token = {};
    read = token;
    refresh.disabled = save.disabled = true;
    metrics.hidden = true;
    status.textContent = "Reading the live owner…";
    try {
      const { value: owner } = await request("diagnostics");
      if (read !== token) return;
      const renderer = rendererStatus();
      report = { schema: "scriptbots.browser-diagnostics.v1", owner, renderer };
      const rows = [
        ["Owner", title(owner.health)],
        ["Tick", count.format(BigInt(owner.identity.tick))],
        ["Renderer", renderer.route],
        ["Simulation threads", renderer.simulationThreads],
        ["Canvas", renderer.canvas.join(" × ")],
        ["Draw calls", count.format(renderer.nativeDrawCalls)],
      ];
      metrics.replaceChildren(...rows.map(([label, value]) => {
        const item = document.createElement("div");
        const name = document.createElement("dt");
        const reading = document.createElement("dd");
        name.textContent = label;
        reading.textContent = value;
        item.append(name, reading);
        return item;
      }));
      metrics.hidden = false;
      status.textContent = owner.fault?.message ?? owner.blocker ?? "";
      save.disabled = false;
    } catch (error) {
      if (read !== token) return;
      metrics.hidden = true;
      status.textContent = message(error);
    } finally {
      if (read === token) refresh.disabled = false;
    }
  }

  panel.addEventListener("toggle", () => { if (panel.open && !report && !read) void sample(); });
  refresh.addEventListener("click", sample);
  save.addEventListener("click", () => {
    if (report) download(JSON.stringify(report, null, 2) + "\n", "scriptbots-diagnostics.json", "application/json");
  });
  clear();
  return { clear };
}

export function workbench({ request, studyWorker, reviewCheckpoint, onNativeReview, onNativeLive, changeView, follow, visit, rendererStatus }) {
  const tabs = [...document.querySelectorAll("[role=tab][data-view]")];
  const windows = [...document.querySelectorAll("button[data-window]")];
  const start = byId("start-scenario");
  const save = byId("save-checkpoint");
  const load = byId("load-checkpoint");
  const file = byId("checkpoint-file");
  const reviewFile = byId("checkpoint-review-file");
  const review = byId("review-checkpoint");
  const scenario = byId("scenario");
  const format = byId("checkpoint-format");
  const preset = byId("world-preset");
  const presetName = byId("preset-name");
  const openPreset = byId("open-preset");
  const reviewPreset = byId("review-preset");
  const savePreset = byId("save-preset");
  const shippedPresets = new Map(presets.map((item) => ["shipped:" + item.id, item]));
  const shippedBuffers = new Map();
  let readSavedPresets = false;
  const receipt = byId("lab-receipt");
  const timelineList = byId("timeline");
  const timelineRefresh = byId("timeline-refresh");
  const dashboard = observatory({ follow, visit });
  // Declared before the Lab reads it: a browser that restores the form can ask at once.
  let selected = null;
  const experiments = labExperiments(request, studyWorker, () => selected);
  const native = nativeLab({ onReview: onNativeReview, onLive: onNativeLive });
  const share = shareCard({ request, labAction, indicate });
  const genome = genomePanel({ request });
  const diagnostics = diagnosticsPanel(request, rendererStatus);
  let active = "world";
  let enabled = false;
  let busy = false;
  let reviewReady = false;
  let latest;
  let inspectionUid = null;
  let inspectionRevision = 0;
  let windowSize = 120;
  let pending = false;
  let sampled = "";
  let nextRead = 0;
  let nextBrainRead = 0;
  let sampleTimer;
  let timelineDisplay = "";
  let timelineTimer;

  const timeline = new NarrativeController({
    read: async (after, session) => (await request("timeline", { after, session })).value,
    onChange: renderTimeline,
  });

  function renderTimeline(controller) {
    const page = controller.pageIdentity;
    const note = controller.error ? "History unavailable. " + controller.error
      : page ? "Observed at tick " + count.format(BigInt(page.tick)) + " · "
        + (controller.rows.length ? controller.rows.length + " recent events" : "No events observed yet")
        + (controller.hasMore ? " · More retained events available" : "")
        + (controller.missingEvents > 0n ? " · " + count.format(controller.missingEvents) + " missing from retention" : "")
      : "Reading retained events…";
    byId("timeline-source").textContent = note;
    timelineRefresh.disabled = !enabled || !controller.frameIdentity || Boolean(controller.pending);
    const key = [controller.token, controller.rows.at(-1)?.sequence].join("/");
    if (key === timelineDisplay) return;
    timelineDisplay = key;
    timelineList.replaceChildren();
    for (const event of controller.rows.toReversed()) {
      const item = document.createElement("li");
      const when = document.createElement("time");
      when.textContent = count.format(BigInt(event.record.tick));
      when.title = "Tick " + when.textContent;
      const text = document.createElement("span");
      text.textContent = event.record.humanText;
      item.append(when, text);
      timelineList.append(item);
    }
  }

  function observeTimeline(frame) {
    if (!enabled || active !== "lab" || document.hidden) return;
    timeline.observe(frame, frame.world.id);
    if (!frame.playback.paused || timelineTimer || timeline.lastReadRevision === frame.identity.publicationRevision) return;
    timelineTimer = setTimeout(() => {
      timelineTimer = undefined;
      if (enabled && active === "lab" && !document.hidden) void timeline.refresh();
    }, 260);
  }

  function clearInspection() {
    nextBrainRead = 0;
    delete byId("specimen-sample").dataset.tick;
    byId("specimen-sample").textContent = "Reading owner sample…";
    byId("brain-model").textContent = "";
    for (const id of ["food-balance", "reproduction", "known-parents"]) byId(id).textContent = "—";
    for (const id of ["actuators", "sensors", "inherited-traits", "brain-activity", "actions", "wheel-requests", "eye-grid"]) {
      byId(id).replaceChildren();
    }
    byId("diet-reading").textContent = "Diet";
    byId("temperature-reading").textContent = "Temperature preference";
    for (const id of ["diet-spectrum", "temperature-spectrum"]) byId(id).removeAttribute("data-sampled");
  }

  function inspectionRequest(frame, uid) {
    return { uid, sessionId: frame.identity.sessionId, epoch: frame.snapshot.epoch, identity: frame.identity };
  }

  function showInspection(detail) {
    if (!detail) {
      byId("specimen-sample").textContent = "Creature unavailable";
      return;
    }
    const sample = byId("specimen-sample");
    sample.textContent = "Owner sample · Tick " + count.format(BigInt(detail.source.tick));
    sample.dataset.tick = detail.source.tick;
    const model = byId("brain-model");
    // The frame's brainKey names the family; the inspection only says the brain is heritable.
    const agent = latest?.snapshot.agents.find(({ uid }) => uid === detail.uid);
    const family = { mlp: "MLP", dwraon: "DWRAON", assembly: "Assembly" }[latest?.world.families?.[agent?.brainKey]];
    model.textContent = detail.brain.startsWith("registry:") ? (family ? family + " brain" : "Heritable controller") : detail.brain;
    model.title = detail.brain;
    signalRows(byId("actuators"), detail.outputs.filter(({ name }) => !name.startsWith("wheel_")));
    signalRows(byId("actions"), detail.outputs.filter(({ name }) => ["spike_target", "boost", "give_intent"].includes(name)));
    signalRows(byId("wheel-requests"), detail.outputs.filter(({ name }) => name.startsWith("wheel_")));
    byId("food-balance").textContent = Number.isFinite(detail.foodDelta)
      ? number.format(detail.foodDelta) : "—";
    byId("reproduction").textContent = number.format(detail.reproductionCounter);
    byId("known-parents").textContent = detail.lineage.filter((id) => id !== null).length + "/2";
    renderEyes(detail);
    signalRows(byId("sensors"), detail.sensors.filter(({ name }) => !name.startsWith("eye")));
    inheritedRows(detail);
    byId("diet-reading").textContent = "Diet " + number.format(detail.herbivoreTendency) + " · Meat → plants";
    byId("temperature-reading").textContent = "Temperature " + number.format(detail.temperaturePreference) + " · Cool → warm";
    for (const [id, value] of [["diet-spectrum", detail.herbivoreTendency], ["temperature-spectrum", detail.temperaturePreference]]) {
      byId(id).style.setProperty("--sample", Math.min(100, Math.max(0, value * 100)) + "%");
      byId(id).dataset.sampled = "";
    }
  }

  function renderEyes({ sensors, eyeDirection, eyeFov }) {
    const values = new Map(sensors.map(({ name, value }) => [name, value]));
    const grid = byId("eye-grid");
    for (let index = 0; index < 4; index++) {
      let eye = grid.children[index];
      if (!eye) {
        eye = document.createElement("div");
        const label = document.createElement("span");
        label.textContent = "E" + (index + 1);
        const density = document.createElement("meter");
        density.max = 1;
        density.setAttribute("aria-label", "Eye " + (index + 1) + " density");
        const dial = document.createElement("canvas");
        dial.width = dial.height = 64;
        dial.setAttribute("aria-hidden", "true");
        eye.append(label, dial, density);
        grid.append(eye);
      }
      const prefix = "eye" + index + "_";
      const rgb = ["red", "green", "blue"].map((color) =>
        Math.round(Math.max(0, Math.min(1, values.get(prefix + color))) * 255));
      const density = values.get(prefix + "density");
      const aim = eyeDirection[index];
      const halfArc = Math.min(Math.PI, eyeFov[index]);
      const heading = aim - Math.PI / 2;
      const dial = eye.children[1];
      const ctx = dial.getContext("2d");
      const center = dial.width / 2;
      function dot(angle, distance, radius, color) {
        ctx.beginPath();
        ctx.arc(center + Math.cos(angle) * distance, center + Math.sin(angle) * distance, radius, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
      }
      ctx.clearRect(0, 0, dial.width, dial.height);
      dot(0, 0, 28, "#142827");
      ctx.beginPath();
      ctx.arc(center, center, 28, 0, 2 * Math.PI);
      ctx.strokeStyle = "#668c83";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(center, center);
      ctx.arc(center, center, 25, heading - halfArc, heading + halfArc);
      ctx.closePath();
      ctx.fillStyle = "#3b8376";
      ctx.fill();
      dot(-Math.PI / 2, 27, 2.2, "#a8c9be");
      dot(heading - halfArc, 19, 3.4, "#ffc066");
      dot(heading + halfArc, 19, 3.4, "#ffc066");
      dot(heading, 16, 4.2, "#8aeacc");
      dot(0, 0, 5.5, "rgb(" + rgb.join(", ") + ")");
      eye.lastChild.value = Math.min(1, Math.max(0, density));
      eye.title = "Eye " + (index + 1) + " · Aim " + number.format(aim * 180 / Math.PI) + "° · View ±"
        + number.format(eyeFov[index] * 180 / Math.PI) + "° · Density " + number.format(density) + " · RGB " + rgb.join(" / ");
    }
  }

  function observation() {
    if (!enabled || !latest || document.hidden) return null;
    if (active === "observatory") return { action: "observatory", params: { window: windowSize }, scope: active + "/" + latest.world.id + "/" + windowSize };
    if (active === "world" && inspectionUid !== null) {
      return { action: "inspect", params: { uid: inspectionUid }, scope: active + "/" + latest.world.id + "/" + inspectionRevision };
    }
    return null;
  }

  async function refresh(force = false) {
    const read = observation();
    if (!read || pending) return;
    const frame = latest;
    const key = read.scope + "/" + frame.identity.publicationRevision;
    if (sampled === key) return;
    const delay = nextRead - performance.now();
    if (!force && delay > 0) {
      if (!sampleTimer) sampleTimer = setTimeout(() => {
        sampleTimer = undefined;
        void refresh();
      }, Math.ceil(delay));
      return;
    }
    clearTimeout(sampleTimer);
    sampleTimer = undefined;
    sampled = key;
    nextRead = performance.now() + (read.action === "observatory" ? 450 : 250);
    pending = true;
    try {
      const { value, worldId } = await request(read.action, read.params);
      if (worldId !== frame.world.id || observation()?.scope !== read.scope) return;
      if (read.action === "observatory") {
        const deepest = latest.snapshot.agents.reduce((best, agent) =>
          agent.generation > (best?.generation ?? 0) ? agent : best, null);
        dashboard.render(value, deepest);
        byId("observatory-source").dataset.tick = String(value.tick);
        byId("observatory-source").dataset.window = String(read.params.window);
      } else {
        const source = inspectionRequest(frame, read.params.uid);
        const detail = validateInspection(value, source);
        showInspection(detail);
        if (detail && (frame.playback.paused || performance.now() >= nextBrainRead)) {
          nextBrainRead = performance.now() + 720;
          try {
            const activity = await request("brain", read.params);
            if (activity.worldId === frame.world.id && observation()?.scope === read.scope) {
              showBrain(validateBrainInspection(activity.value, source));
            }
          } catch (error) {
            if (observation()?.scope === read.scope) byId("brain-activity").textContent = message(error);
          }
        }
      }
    } catch (error) {
      if (observation()?.scope !== read.scope) return;
      byId(read.action === "observatory" ? "observatory-source" : "specimen-sample").textContent = "Read failed. " + message(error);
    } finally {
      pending = false;
      void refresh(observation()?.scope !== read.scope);
    }
  }

  function indicate(text, tone = "success") {
    receipt.textContent = text;
    receipt.dataset.tone = tone;
    receipt.hidden = !text;
  }

  function canShow(view) {
    return view === "world" || view === "lab" || enabled;
  }

  function updateLab() {
    for (const tab of tabs) tab.disabled = !canShow(tab.dataset.view);
    start.disabled = load.disabled = busy || !enabled;
    save.disabled = busy || !enabled || !latest?.playback.paused;
    scenario.disabled = format.disabled = busy;
    preset.disabled = openPreset.disabled = busy || !enabled;
    review.disabled = reviewPreset.disabled = busy || !enabled || !reviewReady;
    presetName.disabled = busy || !enabled || !latest?.playback.paused;
    savePreset.disabled = presetName.disabled || !presetName.value.trim();
    share.update(busy || !enabled);
    byId("checkpoint-hint").textContent = latest?.playback.paused
      ? "Files are stored on your device." : "Pause the world to save its current tick.";
  }

  studyWorker.addEventListener("message", ({ data }) => {
    if (!data.ready && !data.unavailable) return;
    reviewReady = Boolean(data.ready);
    updateLab();
  });
  studyWorker.addEventListener("error", () => {
    reviewReady = false;
    updateLab();
  });

  async function labAction(action) {
    if (busy || !enabled) return;
    busy = true;
    updateLab();
    indicate("");
    try { await action(); }
    catch (error) { indicate(message(error), "error"); }
    finally {
      busy = false;
      updateLab();
    }
  }

  function show(view, focusTab = false) {
    if (!canShow(view) || view === active) return;
    active = view;
    for (const tab of tabs) {
      const current = tab.dataset.view === active;
      tab.setAttribute("aria-selected", String(current));
      tab.tabIndex = current ? 0 : -1;
      byId(tab.getAttribute("aria-controls")).hidden = !current;
      if (current && focusTab) tab.focus({ preventScroll: true });
    }
    changeView(view);
    if (view === "lab" && enabled && latest) {
      if (!readSavedPresets) {
        readSavedPresets = true;
        savedPreset("readonly", (store) => store.getAllKeys()).then((names) => {
          for (const name of names) addPresetOption("saved:" + name, name);
        }).catch(() => { readSavedPresets = false; });
      }
      timeline.setEnabled(!document.hidden);
      observeTimeline(latest);
    } else timeline.setEnabled(false);
    experiments.enable(view === "lab" && !document.hidden, enabled);
    native.enable(view === "lab" && !document.hidden);
    void refresh(true);
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => show(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      const available = tabs.filter((item) => !item.disabled);
      const current = available.indexOf(tab);
      if (current < 0) return;
      const next = { ArrowLeft: (current + available.length - 1) % available.length, ArrowRight: (current + 1) % available.length, Home: 0, End: available.length - 1 }[event.key];
      if (next == null) return;
      event.preventDefault();
      show(available[next].dataset.view, true);
    });
  }
  document.querySelector("[data-back-to-world]").addEventListener("click", () => show("world", true));
  byId("field").addEventListener("keydown", (event) => {
    if (!enabled || event.repeat || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey
      || event.target.closest("input, select, textarea, button, a, summary")) return;
    switch (event.key.toLowerCase()) {
      case " ": byId("run").click(); break;
      case "o": show(active === "observatory" ? "world" : "observatory", true); break;
      case "l": show(active === "lab" ? "world" : "lab", true); break;
      case "f": if (selected && active === "world") byId("follow").click(); break;
      default: return;
    }
    event.preventDefault();
  });
  for (const button of windows) button.addEventListener("click", () => {
    windowSize = Number(button.dataset.window);
    windows.forEach((item) => item.setAttribute("aria-pressed", String(button === item)));
    void refresh(true);
  });
  document.addEventListener("visibilitychange", () => {
    timeline.setEnabled(enabled && active === "lab" && !document.hidden);
    if (enabled && active === "lab" && latest && !document.hidden) observeTimeline(latest);
    experiments.enable(active === "lab" && !document.hidden, enabled);
    native.enable(active === "lab" && !document.hidden);
    void refresh(true);
  });
  const brains = byId("founder-brains");
  function describeNewWorld() {
    const descriptions = {
      evolution_meadow_v1: "An open world where grazing and hunting pay for offspring.",
      food_funded_meadow_v1: "A closed world. Creatures earn reproductive progress through food and pay for each offspring.",
      meadow: "An open world where time also earns reproductive progress. Crowding can grow quickly.",
    };
    byId("scenario-description").textContent = descriptions[scenario.value];
    byId("founder-brains-description").textContent = brains.value === "mixed"
      ? "Founders split among the three brain families, which then compete."
      : "Every founder and every later arrival runs " + brains.selectedOptions[0].textContent.replace(" only", "")
        + ". The world’s settings and seed are unchanged, and its link keeps the choice.";
  }
  scenario.addEventListener("change", describeNewWorld);
  brains.addEventListener("change", describeNewWorld);
  // A browser may restore the choices on reload; describe what is selected.
  describeNewWorld();
  start.addEventListener("click", () => void labAction(async () => {
    const label = scenario.selectedOptions[0].textContent;
    await request("scenario", { scenario: scenario.value, brains: brains.value });
    indicate(label + (brains.value === "mixed" ? "" : " with " + brains.selectedOptions[0].textContent.replace(" only", "")
      + " founders only") + " opened at tick zero. Press Run when you are ready.");
  }));
  function addPresetOption(value, label) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    preset.append(option);
  }
  function describePreset() {
    byId("preset-description").textContent = shippedPresets.get(preset.value)?.description
      ?? "A world saved in this browser.";
  }
  function fetchPreset({ id, sha256 }, onProgress) {
    if (!shippedBuffers.has(id)) {
      const pending = downloadAsset(new URL("../assets/presets/" + id + ".sbworld", import.meta.url),
        "arrayBuffer", { onProgress })
        .then(async (bytes) => {
          const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
          const actual = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
          if (actual !== sha256) throw new Error("The evolved preset download is damaged. Open it again to retry.");
          return bytes;
        })
        .catch((error) => {
          shippedBuffers.delete(id);
          throw error;
        });
      shippedBuffers.set(id, pending);
    }
    return shippedBuffers.get(id);
  }
  for (const [value, {name}] of shippedPresets) addPresetOption(value, name);
  describePreset();
  preset.addEventListener("change", describePreset);
  presetName.addEventListener("input", updateLab);
  async function selectedPreset(value) {
    const shipped = shippedPresets.get(value);
    const local = shipped ? undefined : await savedPreset("readonly", (store) => store.get(value.slice(6)));
    if (!shipped && !local) throw new Error("The saved world is unavailable.");
    return { shipped, label: shipped?.name ?? local.name, bytes: shipped ? await fetchPreset(shipped) : local.bytes };
  }
  openPreset.addEventListener("click", () => void labAction(async () => {
    const worldId = latest.world.id;
    const { shipped, label, bytes: presetBytes } = await selectedPreset(preset.value);
    // A built-in buffer stays ready for repeated opens. Transfer its copy.
    const bytes = shipped ? presetBytes.slice(0) : presetBytes.buffer;
    const restored = await request("restore", { scientific: true, bytes, label, presetId: shipped?.id }, [bytes], worldId);
    indicate(label + " opened at tick " + count.format(BigInt(restored.value.tick)) + ".");
    show("world", true);
    if (shipped?.focusUid && latest.world.id === restored.worldId) follow(shipped.focusUid);
  }));
  reviewPreset.addEventListener("click", () => void labAction(async () => {
    const worldId = latest.world.id;
    const { bytes, label } = await selectedPreset(preset.value);
    await reviewCheckpoint(new Blob([bytes]), true, label, worldId);
  }));
  savePreset.addEventListener("click", () => void labAction(async () => {
    const name = presetName.value.trim();
    if (!name) return;
    const { value: { bytes, tick } } = await request("save", { scientific: true });
    try {
      await savedPreset("readwrite", (store) => store.add({ name, bytes, tick }));
    } catch (error) {
      if (error?.name === "ConstraintError") throw new Error("Choose a name you have not used.");
      throw error;
    }
    const key = "saved:" + name;
    if (![...preset.options].some(({ value }) => value === key)) addPresetOption(key, name);
    preset.value = key;
    presetName.value = "";
    describePreset();
    indicate(name + " saved at tick " + count.format(BigInt(tick)) + ".");
  }));
  save.addEventListener("click", () => void labAction(async () => {
    const scientific = format.value === "science";
    const { value } = await request("save", { scientific });
    download(value.bytes, (scientific ? "scriptbots-scientific-tick-" : "scriptbots-tick-")
      + value.tick + (scientific ? ".sbworld" : ".sbcheckpoint"));
    indicate("Checkpoint saved at tick " + count.format(BigInt(value.tick)) + ".");
  }));
  function isScientificFile(file) {
    const name = file.name.toLowerCase();
    if (name.endsWith(".sbworld")) return true;
    if (name.endsWith(".sbcheckpoint")) return false;
    return format.value === "science";
  }
  load.addEventListener("click", () => file.click());
  review.addEventListener("click", () => reviewFile.click());
  reviewFile.addEventListener("change", () => {
    const choice = reviewFile.files[0];
    reviewFile.value = "";
    if (!choice) return;
    void labAction(() => reviewCheckpoint(choice, isScientificFile(choice), choice.name, latest.world.id));
  });
  file.addEventListener("change", () => {
    const choice = file.files[0];
    file.value = "";
    if (!choice) return;
    void labAction(async () => {
      const scientific = isScientificFile(choice);
      const worldId = latest.world.id;
      const { value: limit } = await request("checkpointLimit", { scientific });
      if (!choice.size || choice.size > limit) throw new Error("Choose a checkpoint between 1 and " + count.format(limit) + " bytes.");
      const bytes = await choice.arrayBuffer();
      const { value } = await request("restore", { scientific, bytes }, [bytes], worldId);
      indicate("Checkpoint opened at tick " + count.format(BigInt(value.tick)) + ".");
    });
  });
  timelineRefresh.addEventListener("click", () => void timeline.refresh(true));
  updateLab();

  return {
    loadStartupPreset(onProgress) {
      return fetchPreset(startupPreset, onProgress);
    },
    async prewarmPresets() {
      const results = await Promise.allSettled(presets.filter(({ prewarm }) => prewarm !== false).map((item) => fetchPreset(item)));
      return results.every(({ status }) => status === "fulfilled");
    },
    enable(value) {
      enabled = value;
      timeline.setEnabled(enabled && active === "lab" && !document.hidden);
      if (latest) observeTimeline(latest);
      experiments.enable(active === "lab" && !document.hidden, enabled);
      native.enable(active === "lab" && !document.hidden);
      updateLab();
    },
    show,
    returnNativeToLive: () => native.returnToLive(),
    closeNativeReview: () => native.closeReview(),
    stopNativeLive: (sourceId) => native.stopLive(sourceId),
    openNativeLive: () => native.openLive(),
    openLink: (link) => share.open(link),
    frame(frame, initialLink) {
      if (latest && latest.world.id !== frame.world.id) {
        sampled = "";
        dashboard.clear();
        timeline.reset();
        diagnostics.clear();
      }
      latest = frame;
      experiments.frame(frame);
      share.frame(frame, initialLink);
      genome.frame(frame);
      if (active === "lab") observeTimeline(frame);
      updateLab();
      void refresh();
    },
    setSpecimen(uid, detailsVisible) {
      selected = uid;
      experiments.selection();
      const nextInspectionUid = detailsVisible ? uid : null;
      genome.select(nextInspectionUid);
      if (nextInspectionUid === inspectionUid) return;
      inspectionUid = nextInspectionUid;
      // Reopening the same selection needs a fresh read even at the same publication.
      inspectionRevision++;
      if (inspectionUid !== null) clearInspection();
      if (active !== "world") return;
      if (inspectionUid === null) {
        clearTimeout(sampleTimer);
        sampleTimer = undefined;
        return;
      }
      void refresh(true);
    },
  };
}
