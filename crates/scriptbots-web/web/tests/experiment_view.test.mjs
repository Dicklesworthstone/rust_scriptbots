import assert from "node:assert/strict";
import test from "node:test";
import { readExperimentForm, renderExperimentLab, experimentObservationExport, initializeExperimentArmEditor,
  initializeExperimentSweepEditor, initializeExperimentPlanEditor, initializeExperimentRecoveryControls,
  replaceExperimentForm, experimentFamilyMetrics } from "../experiment-view.js";
import { EXPERIMENT_LIMITS, EXPERIMENT_SWEEP_PARAMETERS, prepareExperimentRequest,
  createExperimentSweep, serializeExperimentPlan, parseExperimentPlan } from "../experiment-protocol.js";
import { ExperimentController } from "../experiments.js";

class Element {
  constructor(ownerDocument, tag = "div") {
    this.ownerDocument = ownerDocument;
    this.tagName = tag;
    this.dataset = {};
    this.children = [];
    this.value = "";
    this.disabled = false;
    this.hidden = false;
    this._text = "";
    this.parentNode = null;
    this.listeners = new Map();
  }
  // Model the browser textarea value algorithm relevant to imported CRLF JSON.
  // This harness still exercises controller/DOM contracts, not a live browser.
  set value(value) {
    const text = String(value);
    this._value = this.tagName === "textarea" ? text.replace(/\r\n?/g, "\n") : text;
  }
  get value() { return this._value ?? ""; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(" "); }
  set innerHTML(_) { throw new Error("Untrusted experiment data must use textContent."); }
  append(...children) {
    for (const child of children) {
      if (child.parentNode) child.parentNode.children = child.parentNode.children.filter((entry) => entry !== child);
      child.parentNode = this;
      this.children.push(child);
    }
  }
  replaceChildren(...children) {
    this._text = "";
    for (const child of this.children) child.parentNode = null;
    this.children = [];
    this.append(...children);
  }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }
  setAttribute(name, value) { this[name] = String(value); }
  key(key) {
    let prevented = false;
    const event = { key, target: this, preventDefault: () => { prevented = true; } };
    for (const listener of this.listeners.get("keydown") ?? []) listener(event);
    return prevented;
  }
  fire(type) {
    for (const listener of this.listeners.get(type) ?? []) listener({ type, target: this });
    this.parentNode?.fire(type);
  }
  click() { if (!this.disabled) this.fire("click"); }
  focus() { this.ownerDocument.activeElement = this; }
  querySelectorAll(selector) {
    const attribute = selector.match(/^\[data-([a-z-]+)(?:="([^"]*)")?\]$/);
    const property = attribute?.[1].replace(/-([a-z])/g, (_, char) => char.toUpperCase());
    const matches = (node) => selector.startsWith("#") ? node.id === selector.slice(1)
      : attribute && Object.hasOwn(node.dataset, property) && (attribute[2] === undefined || node.dataset[property] === attribute[2]);
    return this.children.flatMap((child) => [...(matches(child) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}

function panel() {
  const document = { createElement: (tag) => new Element(document, tag) };
  const root = new Element(document);
  const nodes = new Map();
  root.querySelector = (selector) => {
    if (!nodes.has(selector)) nodes.set(selector, new Element(document));
    return nodes.get(selector);
  };
  root.at = (name) => root.querySelector("#experiment-" + name);
  return root;
}

function form(changes = {}, options = {}) {
  const values = {
    id: "", description: "",
    seeds: "11, 42, 137", ticks: "200", concurrency: "1",
  };
  const document = { createElement: (tag) => new Element(document, tag) };
  const root = new Element(document, "form");
  for (const [name, value] of Object.entries(values)) {
    const input = new Element(document, "input");
    input.id = "experiment-" + name;
    input.value = value;
    root.append(input);
  }
  for (const name of ["arms", "arm-add", "arm-summary", "plan-tools"]) {
    const element = new Element(document);
    element.id = "experiment-" + name;
    root.append(element);
  }
  root.editor = initializeExperimentArmEditor(root, options);
  for (const [name, value] of Object.entries(changes)) root.querySelector("#experiment-" + name).value = value;
  return root;
}

function cards(form) { return form.querySelectorAll("[data-experiment-arm]"); }
function armField(card, name) { return card.querySelector('[data-experiment-field="' + name + '"]'); }
function action(card, name) { return card.querySelector('[data-experiment-arm-action="' + name + '"]'); }

function sweepForm(changes = {}) {
  const root = form(changes);
  root.sweep = initializeExperimentSweepEditor(root);
  root.at = (name) => root.querySelector("#experiment-sweep-" + name);
  root.at("parameter").value = "food_growth_rate";
  root.at("values").value = "0.001, 0.003, 0.01";
  return root;
}

function planTimers() {
  let serial = 0;
  const pending = new Map();
  return {
    setTimer(callback, milliseconds) {
      const id = ++serial;
      pending.set(id, { callback, milliseconds });
      return id;
    },
    clearTimer(id) { pending.delete(id); },
    get size() { return pending.size; },
    expire() {
      assert.equal(pending.size, 1, "exactly one selected file has a deadline");
      const [id, timer] = pending.entries().next().value;
      assert.equal(timer.milliseconds, 10_000);
      pending.delete(id);
      timer.callback();
    },
  };
}

function planDeferred() {
  let resolve, reject;
  const promise = new Promise((accept, refuse) => { resolve = accept; reject = refuse; });
  return { promise, resolve, reject };
}

function planForm(changes = {}, options = {}) {
  const root = form(changes);
  root.downloads = [];
  root.timers = planTimers();
  root.plan = initializeExperimentPlanEditor(root, {
    saveDownload: async (output) => { root.downloads.push(output); },
    setTimer: root.timers.setTimer, clearTimer: root.timers.clearTimer, ...options,
  });
  root.at = (name) => root.querySelector("#experiment-plan-" + name);
  return root;
}

function rawPlanDraft(root) {
  return {
    fields: Object.fromEntries(["id", "description", "seeds", "ticks", "concurrency"]
      .map((name) => [name, root.querySelector("#experiment-" + name).value])),
    arms: cards(root).map((card) => Object.fromEntries(["id", "family", "config", "schedule"]
      .map((name) => [name, armField(card, name).value]))),
  };
}

function portablePlanFixture(description = "  Shared Δ climate study 🌿  ") {
  return {
    experiment_id: "imported-lab", description,
    seeds: ["9007199254740993", "18446744073709551615"], ticks_per_run: 500, max_concurrency: 2,
    variants: [
      { variant_id: "control", brain_family: "mlp.baseline",
        config_overrides: { population_minimum: 20, food_growth_rate: 0.02 },
        interventions: [
          { tick: 25, set: { food_growth_rate: 0.03 } },
          { tick: 25, set: { food_growth_rate: 0.01 } },
        ] },
      { variant_id: "challenger", brain_family: "dwraon.baseline",
        config_overrides: { population_minimum: 20, food_growth_rate: 0.04 }, interventions: [] },
    ],
  };
}

function planBuffer(source) { return new TextEncoder().encode(source).buffer; }

test("portable download retains the exact-seed expanded matrix without submitting a request", async () => {
  const root = planForm({ seeds: "9007199254740993, 18446744073709551615", description: "  Climate controls  " });
  const expanded = createExperimentSweep(readExperimentForm(root), {
    variantId: "baseline", parameter: "food_growth_rate", values: [0, 0.01, 0.04],
  });
  replaceExperimentForm(root, expanded);
  const before = rawPlanDraft(root);
  let submissions = 0;
  root.addEventListener("submit", () => { submissions += 1; });
  assert.equal(initializeExperimentPlanEditor(root), root.plan);
  for (const name of ["save", "preview", "apply", "cancel"]) assert.equal(root.at(name).type, "button");
  assert.equal(await root.plan.exportDraft(), true);
  assert.equal(root.downloads.length, 1);
  assert.equal(root.downloads[0].filename, "scriptbots-experiment-plan.json");
  assert.equal(root.downloads[0].blob.type, "application/json;charset=utf-8");
  const source = await root.downloads[0].blob.text();
  assert.match(source, /"seeds":\[9007199254740993,18446744073709551615\]/);
  assert.deepEqual(parseExperimentPlan(source), expanded);
  assert.doesNotMatch(source, /"idempotency_key"|"session_id"|"endpoint"|"status"/);
  assert.deepEqual(rawPlanDraft(root), before);
  assert.equal(root.at("save").disabled, false);
  assert.equal(submissions, 0);
  assert.match(root.at("status").textContent, /does not submit runs/);
});

test("portable review shows complete inputs and only explicit apply replaces an unfinished draft", () => {
  const root = planForm({ description: "Unfinished original" });
  armField(cards(root)[0], "config").value = '{"unfinished":';
  const before = rawPlanDraft(root), originalCards = [...cards(root)];
  const plan = portablePlanFixture('<img src=x onerror="never executed">');
  const source = serializeExperimentPlan(plan);
  root.at("json").value = source;
  let submissions = 0;
  root.addEventListener("submit", () => { submissions += 1; });
  root.at("preview").click();
  assert.deepEqual(rawPlanDraft(root), before);
  assert.deepEqual(cards(root), originalCards);
  assert.equal(root.at("review").hidden, false);
  assert.equal(root.at("apply").disabled, false);
  const preview = root.at("review").textContent;
  assert.match(preview, /2 arms × 2 seeds = 4 planned runs.*500 ticks.*concurrency 2/);
  assert.match(preview, /9007199254740993, 18446744073709551615/);
  assert.match(preview, /Proposed experiment ID: imported-lab/);
  assert.match(preview, /mlp\.baseline[\s\S]*"food_growth_rate": 0\.02[\s\S]*"population_minimum": 20/);
  assert.ok(preview.indexOf("0.03") >= 0 && preview.indexOf("0.01") > preview.indexOf("0.03"),
    "simultaneous changes retain their authored order");
  assert.match(preview, /<img src=x onerror="never executed">/);
  root.at("apply").click();
  const restored = readExperimentForm(root);
  assert.equal(restored.description, plan.description);
  assert.equal(restored.experiment_id, plan.experiment_id);
  assert.deepEqual(restored.seeds, plan.seeds);
  assert.equal(restored.ticks_per_run, 500);
  assert.deepEqual(restored.variants[0].config_overrides, plan.variants[0].config_overrides);
  assert.deepEqual(restored.variants[0].interventions, plan.variants[0].interventions);
  assert.equal(root.at("review").hidden, true);
  assert.equal(root.at("apply").disabled, true);
  assert.match(root.at("status").textContent, /Plan loaded.*Existing requests and runs are unchanged/);
  assert.equal(submissions, 0);
});

test("portable apply refuses raw edits, structural changes and changed source text after review", () => {
  const edits = [
    (root) => { root.querySelector("#experiment-ticks").value = "0200"; },
    (root) => { armField(cards(root)[0], "config").value += " "; },
    (root) => { root.editor.moveArm(0, 1); },
    (root) => { root.editor.addArm(); },
    (root) => { root.at("json").value += " "; },
    (root) => { root.at("json").value += "\n"; root.at("json").fire("input"); },
  ];
  for (const edit of edits) {
    const root = planForm();
    root.at("json").value = serializeExperimentPlan(portablePlanFixture());
    assert.equal(root.plan.previewText(), true);
    edit(root);
    const edited = rawPlanDraft(root);
    assert.equal(root.plan.apply(), false);
    assert.deepEqual(rawPlanDraft(root), edited);
    assert.equal(root.at("apply").disabled, true);
    assert.equal(root.at("review").hidden, true);
  }
  const root = planForm();
  root.at("json").value = serializeExperimentPlan(portablePlanFixture());
  assert.equal(root.plan.previewText(), true);
  root.querySelector("#experiment-description").value = "changed through an input event";
  root.querySelector("#experiment-description").fire("input");
  assert.equal(root.at("apply").disabled, true);
  assert.match(root.at("status").textContent, /draft or plan text changed/);
});

test("portable file admission refuses byte bounds, invalid UTF-8 and changed sizes before draft mutation", async () => {
  const root = planForm();
  const before = rawPlanDraft(root);
  let readCalls = 0;
  for (const size of [0, -1, 1.5, NaN, EXPERIMENT_LIMITS.maxPlanBytes + 1]) {
    assert.equal(await root.plan.loadFile({ size, arrayBuffer: async () => { readCalls += 1; return new ArrayBuffer(0); } }), false);
    assert.deepEqual(rawPlanDraft(root), before);
    assert.equal(root.timers.size, 0);
  }
  assert.equal(readCalls, 0, "invalid metadata is refused before file reading");
  const source = serializeExperimentPlan(portablePlanFixture());
  const bytes = planBuffer(source);
  const invalid = [
    [{ size: bytes.byteLength + 1, arrayBuffer: async () => bytes }, /size changed/],
    [{ size: bytes.byteLength, arrayBuffer: async () => new Uint8Array(bytes) }, /size changed/],
    [{ size: 2, arrayBuffer: async () => Uint8Array.of(0xc3, 0x28).buffer }, /valid UTF-8/],
    [{ size: 4, arrayBuffer: async () => Uint8Array.of(0xf0, 0x28, 0x8c, 0xbc).buffer }, /valid UTF-8/],
  ];
  for (const [file, error] of invalid) {
    assert.equal(await root.plan.loadFile(file), false);
    assert.match(root.at("status").textContent, error);
    assert.deepEqual(rawPlanDraft(root), before);
    assert.equal(root.at("apply").disabled, true);
    assert.equal(root.at("cancel").disabled, true);
    assert.equal(root.timers.size, 0);
  }
  assert.equal(await root.plan.loadFile(new Blob([source])), true);
  assert.equal(root.at("apply").disabled, false);
  assert.deepEqual(rawPlanDraft(root), before);
});

test("the newest portable file read wins and stale success or failure cannot erase its review", async () => {
  for (const lateOutcome of ["success", "failure"]) {
    const root = planForm();
    const oldSource = serializeExperimentPlan(portablePlanFixture("Old file"));
    const newSource = serializeExperimentPlan(portablePlanFixture("Newest file"));
    const old = planDeferred(), fresh = planDeferred();
    const olderRead = root.plan.loadFile({ size: planBuffer(oldSource).byteLength, arrayBuffer: () => old.promise });
    await Promise.resolve();
    const newerRead = root.plan.loadFile({ size: planBuffer(newSource).byteLength, arrayBuffer: () => fresh.promise });
    await Promise.resolve();
    fresh.resolve(planBuffer(newSource));
    assert.equal(await newerRead, true);
    assert.equal(await olderRead, false);
    const reviewed = root.at("review").textContent, message = root.at("status").textContent;
    if (lateOutcome === "success") old.resolve(planBuffer(oldSource));
    else old.reject(new Error("late old-file failure"));
    await Promise.resolve();
    await Promise.resolve();
    assert.equal(root.at("review").textContent, reviewed);
    assert.equal(root.at("status").textContent, message);
    assert.match(reviewed, /Newest file/);
    assert.equal(root.at("apply").disabled, false);
    assert.equal(root.timers.size, 0);
    assert.equal(root.plan.apply(), true);
    assert.equal(readExperimentForm(root).description, "Newest file");
  }
});

test("portable file reads cannot overwrite edits made during reading and a later read can recover", async () => {
  for (const edit of [
    (root) => { armField(cards(root)[0], "config").value = '{"unfinished":'; },
    (root) => { root.querySelector("#experiment-description").value = "Manual edit"; root.fire("input"); },
    (root) => { root.at("json").value = "unfinished replacement text"; root.at("json").fire("input"); },
  ]) {
    const root = planForm();
    const source = serializeExperimentPlan(portablePlanFixture());
    const delayed = planDeferred();
    const reading = root.plan.loadFile({ size: planBuffer(source).byteLength, arrayBuffer: () => delayed.promise });
    await Promise.resolve();
    edit(root);
    const edited = rawPlanDraft(root);
    delayed.resolve(planBuffer(source));
    assert.equal(await reading, false);
    assert.deepEqual(rawPlanDraft(root), edited);
    assert.equal(root.at("apply").disabled, true);
    assert.equal(root.at("cancel").disabled, true);
    assert.equal(root.timers.size, 0);
    assert.match(root.at("status").textContent, /editor changed/);
    assert.equal(await root.plan.loadFile(new Blob([source])), true);
    assert.deepEqual(rawPlanDraft(root), edited, "a new review still does not replace the edited draft");
    assert.equal(root.plan.apply(), true);
    assert.deepEqual(readExperimentForm(root).seeds, portablePlanFixture().seeds);
  }
});

test("portable file deadlines and explicit cancellation fence late reads and allow recovery", async () => {
  for (const stop of ["timeout", "cancel", "pasted-preview"]) {
    const root = planForm();
    const source = serializeExperimentPlan(portablePlanFixture());
    const delayed = planDeferred();
    const before = rawPlanDraft(root);
    const reading = root.plan.loadFile({ size: planBuffer(source).byteLength, arrayBuffer: () => delayed.promise });
    await Promise.resolve();
    assert.equal(root.timers.size, 1);
    assert.equal(root.at("cancel").disabled, false);
    if (stop === "timeout") root.timers.expire();
    else if (stop === "cancel") root.at("cancel").click();
    else {
      root.at("json").value = source;
      assert.equal(root.plan.previewText(), true);
    }
    assert.equal(await reading, false);
    const message = root.at("status").textContent;
    if (stop === "timeout") assert.match(message, /exceeded ten seconds/);
    if (stop === "cancel") assert.match(message, /cancelled/);
    delayed.resolve(planBuffer(serializeExperimentPlan(portablePlanFixture("Stale file"))));
    await Promise.resolve();
    await Promise.resolve();
    assert.equal(root.at("status").textContent, message);
    assert.deepEqual(rawPlanDraft(root), before);
    assert.equal(root.at("cancel").disabled, true);
    assert.equal(root.timers.size, 0);
    if (stop === "pasted-preview") assert.equal(root.at("apply").disabled, false);
    else {
      assert.equal(root.at("apply").disabled, true);
      assert.equal(await root.plan.loadFile(new Blob([source])), true);
    }
    assert.equal(root.plan.apply(), true);
    assert.equal(readExperimentForm(root).description, portablePlanFixture().description);
  }
});

test("portable export guards concurrent downloads, reports failure and recovers without changing edits", async () => {
  const first = planDeferred(), outputs = [];
  let calls = 0;
  const root = planForm({}, { saveDownload: (output) => {
    outputs.push(output);
    calls += 1;
    return calls === 1 ? first.promise : Promise.resolve();
  } });
  const before = rawPlanDraft(root);
  const exporting = root.plan.exportDraft();
  assert.equal(root.at("save").disabled, true);
  assert.equal(await root.plan.exportDraft(), false);
  assert.equal(calls, 1);
  root.querySelector("#experiment-description").value = "Edited during download";
  const edited = rawPlanDraft(root);
  first.reject(new Error("download destination unavailable"));
  assert.equal(await exporting, false);
  assert.match(root.at("status").textContent, /Plan export unavailable.*download destination unavailable/);
  assert.equal(root.at("save").disabled, false);
  assert.deepEqual(rawPlanDraft(root), edited);
  assert.equal(parseExperimentPlan(await outputs[0].blob.text()).description, before.fields.description || null);
  assert.equal(await root.plan.exportDraft(), true);
  assert.equal(calls, 2);
  assert.equal(parseExperimentPlan(await outputs[1].blob.text()).description, "Edited during download");
  armField(cards(root)[0], "config").value = '{"unfinished":';
  assert.equal(await root.plan.exportDraft(), false);
  assert.equal(calls, 2, "invalid drafts never call the download boundary");
  assert.equal(root.at("save").disabled, false);
});

test("Windows-formatted portable files review and apply against normalized textarea text", async () => {
  const root = planForm();
  const plan = portablePlanFixture();
  const source = serializeExperimentPlan(plan).replace(',"draft":', ',\r\n"draft":').replace(/\n$/, "\r\n");
  assert.match(source, /\r\n/);
  assert.equal(await root.plan.loadFile(new Blob([source], { type: "application/json" })), true);
  assert.doesNotMatch(root.at("json").value, /\r/);
  assert.equal(root.at("apply").disabled, false);
  assert.equal(root.plan.apply(), true);
  const restored = readExperimentForm(root);
  assert.equal(restored.description, plan.description);
  assert.deepEqual(restored.seeds, plan.seeds);
  assert.deepEqual(restored.variants[0].interventions, plan.variants[0].interventions);
  assert.equal(root.timers.size, 0);
});

test("pasted portable schema, authority and byte errors invalidate old review and preserve unfinished inputs", () => {
  const source = serializeExperimentPlan(portablePlanFixture());
  for (const invalid of [
    "{",
    source.replace("scriptbots.browser-experiment-plan.v1", "scriptbots.browser-experiment-plan.v2"),
    source.replace('"draft":{', '"draft":{"idempotency_key":"old-admission",'),
    " ".repeat(EXPERIMENT_LIMITS.maxPlanBytes + 1),
    "€".repeat(Math.floor(EXPERIMENT_LIMITS.maxPlanBytes / 3) + 1),
  ]) {
    const root = planForm();
    armField(cards(root)[0], "schedule").value = "[";
    const before = rawPlanDraft(root);
    root.at("json").value = source;
    assert.equal(root.plan.previewText(), true);
    root.at("json").value = invalid;
    assert.equal(root.plan.previewText(), false);
    assert.equal(root.at("apply").disabled, true);
    assert.equal(root.at("review").hidden, true);
    assert.deepEqual(rawPlanDraft(root), before);
    assert.ok(root.at("status").textContent.length > 0);
    root.at("json").value = source;
    assert.equal(root.plan.previewText(), true);
    assert.equal(root.plan.apply(), true);
    assert.deepEqual(readExperimentForm(root).seeds, portablePlanFixture().seeds);
  }
});

test("sweep authoring previews the matched matrix without editing or submitting a request", () => {
  const root = sweepForm({ seeds: "11, 18446744073709551615" });
  const before = readExperimentForm(root);
  let submissions = 0;
  root.addEventListener("submit", () => { submissions += 1; });
  assert.equal(initializeExperimentSweepEditor(root), root.sweep);
  assert.equal(root.at("parameter").children.length, EXPERIMENT_SWEEP_PARAMETERS.length);
  for (const name of ["preview", "apply", "undo"]) assert.equal(root.at(name).type, "button");
  assert.equal(root.at("status").role, "status");
  assert.equal(root.at("apply").disabled, true);
  root.at("preview").click();
  assert.deepEqual(readExperimentForm(root), before);
  assert.equal(root.at("arms").children.length, 3);
  assert.match(root.at("arms").textContent, /food_growth_rate = 0.003/);
  assert.match(root.at("status").textContent, /3 arms × 2 seeds = 6 planned runs/);
  assert.equal(root.at("apply").disabled, false);
  assert.equal(submissions, 0);
  assert.equal(root.at("values").key("Enter"), true, "Enter previews instead of implicitly submitting the form");
  assert.equal(root.at("values").key("ArrowRight"), false);
  assert.equal(submissions, 0);
});

test("sweep replacement preserves exact seeds and the selected arm's family and schedule", () => {
  const root = sweepForm({ seeds: "9007199254740993, 18446744073709551615", description: "Matched drought response" });
  const template = cards(root)[1];
  armField(template, "config").value = '{"population_minimum":20,"food_growth_rate":0.002}';
  armField(template, "schedule").value = '[{"tick":50,"set":{"food_growth_rate":0.02}}]';
  root.at("template").value = "challenger";
  const previous = readExperimentForm(root);
  root.at("preview").click();
  root.at("apply").click();
  const swept = readExperimentForm(root);
  assert.deepEqual(swept.seeds, previous.seeds);
  assert.deepEqual(swept.variants.map((variant) => variant.config_overrides.food_growth_rate), [0.001, 0.003, 0.01]);
  assert.ok(swept.variants.every((variant) => variant.brain_family === "dwraon"));
  assert.ok(swept.variants.every((variant) => variant.config_overrides.population_minimum === 20));
  assert.ok(swept.variants.every((variant) => JSON.stringify(variant.interventions) === JSON.stringify(previous.variants[1].interventions)));
  assert.equal(swept.description, previous.description);
  assert.equal(Object.hasOwn(swept, "idempotency_key"), false);
  assert.equal(root.at("template").children.length, 3);
  assert.equal(root.at("apply").disabled, true);
  assert.equal(root.at("undo").disabled, false);
  root.at("undo").click();
  assert.deepEqual(readExperimentForm(root), previous);
  assert.equal(root.at("undo").disabled, true);
});

test("sweep preview cannot replace edits made after review, even without input events", () => {
  for (const edit of [
    (root) => { root.querySelector("#experiment-seeds").value = "7, 42"; },
    (root) => { root.at("values").value = "0.002, 0.004"; },
    (root) => { armField(cards(root)[0], "config").value = '{"population_minimum":21}'; },
  ]) {
    const root = sweepForm();
    root.at("preview").click();
    edit(root);
    const edited = readExperimentForm(root);
    root.at("apply").click();
    assert.deepEqual(readExperimentForm(root), edited);
    assert.match(root.at("status").textContent, /changed.*Preview again/);
    assert.equal(root.at("apply").disabled, true);
  }
  const root = sweepForm();
  root.at("preview").click();
  root.querySelector("#experiment-ticks").value = "300";
  root.fire("input");
  assert.equal(root.at("apply").disabled, true);
  assert.equal(root.at("arms").children.length, 0);
});

test("arm editor mutations refresh sweep choices and invalidate a reviewed sweep", () => {
  const root = sweepForm();
  root.at("template").value = "challenger";
  root.at("preview").click();
  root.editor.moveArm(1, -1);
  assert.equal(root.at("template").children[0].value, "challenger");
  assert.equal(root.at("template").value, "challenger");
  assert.equal(root.at("apply").disabled, true);
  root.editor.addArm();
  assert.equal(root.at("template").children.length, 3);
  root.editor.removeArm(0);
  assert.equal(root.at("template").children.length, 2);
  assert.notEqual(root.at("template").value, "challenger");
  armField(cards(root)[0], "id").value = "renamed";
  root.fire("change");
  assert.equal(root.at("template").children[0].value, "renamed");
});

test("invalid or ineffective sweep values never modify the current draft", () => {
  for (const values of ["", "1", "NaN, 0.1", "0x10, 0.1", "01, 0.1", "1e400, 0.1",
    "0.1, 0.10000000001", "-1, 0.1", "0,1,2,3,4,5,6,7,8", "1".repeat(513)]) {
    const root = sweepForm();
    const before = readExperimentForm(root);
    root.at("values").value = values;
    root.at("preview").click();
    assert.equal(root.at("apply").disabled, true, values);
    assert.ok(root.at("status").textContent.length > 0, values);
    assert.deepEqual(readExperimentForm(root), before, values);
  }
  const root = sweepForm();
  armField(cards(root)[0], "schedule").value = '[{"tick":0,"set":{"food_growth_rate":0.1}}]';
  const before = readExperimentForm(root);
  root.at("preview").click();
  assert.equal(root.at("apply").disabled, true);
  assert.match(root.at("status").textContent, /tick.?0|tick.?zero|first tick/i);
  assert.deepEqual(readExperimentForm(root), before);
});

test("undo refuses to overwrite subsequent edits or a separately loaded plan", () => {
  const root = sweepForm();
  root.at("preview").click();
  root.at("apply").click();
  const installed = readExperimentForm(root);
  replaceExperimentForm(root, { ...installed, description: "Keep this later work" });
  const edited = readExperimentForm(root);
  root.at("undo").click();
  assert.deepEqual(readExperimentForm(root), edited);
  assert.match(root.at("status").textContent, /edits remain intact/);
});

function run(variant = "baseline", seed = "11", changes = {}) {
  return {
    run_id: variant + "-" + seed,
    variant_id: variant,
    brain_family: "mlp.baseline",
    seed, state: "completed", total_ticks: 200, target_ticks: 200,
    checkpoint_progress: { state: "unavailable", reason: "No saved checkpoint." },
    final_digest: "final-" + variant + "-" + seed, bundle_path: "/server/experiment/run", error_reason: null,
    ...changes,
  };
}

function status(runs = [run(), run("challenger")]) {
  return {
    schema_version: 2, generation: 3, plan_digest: "plan-abc", experiment_id: "experiment-a",
    status: "completed", total_runs: runs.length,
    completed_runs: runs.filter((entry) => entry.state === "completed").length,
    failed_runs: runs.filter((entry) => entry.state === "failed").length,
    runs, error_reason: null, created_at_utc: "1700000000", updated_at_utc: "1700000001",
  };
}

function model(changes = {}) {
  const selected = status();
  return {
    enabled: true, source: { sessionId: "session-a", token: "https://private.invalid/token" },
    busy: false, canOperate: true, canLaunch: true, canSelect: true,
    canCancel: false, canResume: false, canCompare: true, canCompareFamily: true, canRetry: false,
    page: null, cursor: null, selected, creation: null, comparison: null, comparisonFamily: null, notice: "",
    runPageIndex: 0, totalRunPages: 1, visibleRuns: selected.runs,
    completedRuns: selected.runs.filter((run) => run.state === "completed"), artifactRunId: null,
    runArtifacts: null, selectedArtifact: null,
    canReadArtifacts: false, canDownloadBundle: false, canDownloadArtifact: false,
    recoveryReferences: [], recoverySelection: null, canRefreshRecovery: true, canForgetRecovery: false,
    ...changes,
  };
}

function recoveryReference(request, changes = {}) {
  return Object.freeze({ referenceId: "original-reference", endpoint: "wss://lab.example/prefix/ws",
    sessionId: "340282366920938463463374607431768211455", request, valid: true, possiblySaved: true,
    ...changes });
}

test("recovery inspection keeps the complete original matrix and exact identities as inert text", () => {
  const root = panel();
  const draft = portablePlanFixture("<img src=x onerror=alert(1)> original study");
  draft.experiment_id = null;
  draft.seeds = Array.from({ length: EXPERIMENT_LIMITS.maxSeeds - 1 }, (_, index) => String(index));
  draft.seeds.push("18446744073709551615");
  draft.variants = Array.from({ length: EXPERIMENT_LIMITS.maxVariants }, (_, index) => ({
    variant_id: "arm_" + index, brain_family: "mlp",
    config_overrides: { food_growth_rate: 0.001 * (index + 1), retained_fixture: "x".repeat(4096) },
    interventions: [
      { tick: 25, set: { food_growth_rate: 0.003 + index * 0.001 } },
      { tick: 25, set: { food_growth_rate: 0.002 + index * 0.001 } },
    ],
  }));
  const request = prepareExperimentRequest({ ...draft, idempotency_key: "original-key-exact" }).request;
  const reference = recoveryReference(request);
  const ready = model({ recoveryReferences: [reference] });
  renderExperimentLab(root, ready);
  assert.equal(root.at("recovery-select").value, "", "the first retained original is not selected implicitly");
  assert.equal(root.at("recovery-request").hidden, true);
  assert.equal(root.at("recovery-forget").disabled, true);
  renderExperimentLab(root, { ...ready, recoverySelection: reference, canForgetRecovery: true });
  assert.equal(root.at("recovery-select").value, reference.referenceId);
  const text = root.at("recovery-request").textContent;
  assert.equal(root.at("recovery-request").hidden, false);
  assert.match(text, /Request key: original-key-exact/);
  assert.match(text, /Experiment ID: Assigned by the host if admitted/);
  assert.ok(text.includes(JSON.stringify(draft.description)), "markup remains literal source text");
  assert.ok(text.includes("Exact seeds: " + request.seeds.join(", ")));
  assert.match(text, /Horizon: 500 ticks per run/);
  assert.match(text, /Maximum simultaneous runs: 2/);
  for (const [index, arm] of request.variants.entries()) {
    assert.ok(text.includes("Arm " + (index + 1) + ": " + arm.variant_id + " · " + arm.brain_family));
    assert.ok(text.includes(JSON.stringify(arm.config_overrides)), "every original override remains inspectable");
    assert.ok(text.includes(JSON.stringify(arm.interventions)), "ordered same-tick changes remain complete");
  }
  assert.ok(new TextEncoder().encode(text).length < EXPERIMENT_LIMITS.maxRequestBytes + 4096);
  assert.match(root.at("recovery-detail").textContent, /340282366920938463463374607431768211455/);
  assert.match(root.at("recovery-detail").textContent, /different endpoint or owner session/);
  assert.match(root.at("recovery-detail").textContent, /does not establish whether the host admitted it/);
  renderExperimentLab(root, { ...ready, recoverySelection: reference, canRefreshRecovery: false });
  for (const id of ["recovery-refresh", "recovery-select", "recovery-forget"]) assert.equal(root.at(id).disabled, true);
  assert.equal(root.at("recovery-request").textContent, text, "inspection remains visible while operations are unavailable");
});

test("invalid recovery records clear prior inputs and cannot present unvalidated request details", () => {
  const root = panel();
  const request = prepareExperimentRequest({ ...portablePlanFixture(), idempotency_key: "original-key" }).request;
  const reference = recoveryReference(request);
  const ready = model({ source: { token: reference.endpoint, sessionId: reference.sessionId },
    recoveryReferences: [reference], recoverySelection: reference, canForgetRecovery: true });
  renderExperimentLab(root, ready);
  assert.match(root.at("recovery-detail").textContent, /belongs to the connected owner/);
  assert.equal(root.at("recovery-request").hidden, false);
  for (const damaged of [
    recoveryReference(request, { valid: false }),
    recoveryReference({ ...request, description: "x".repeat(EXPERIMENT_LIMITS.maxRequestBytes) }),
    recoveryReference({ ...request, extra: "untrusted authority" }),
  ]) {
    renderExperimentLab(root, { ...ready, recoveryReferences: [damaged], recoverySelection: damaged });
    assert.match(root.at("recovery-detail").textContent, /invalid and cannot be retried/);
    assert.equal(root.at("recovery-request").hidden, true);
    assert.equal(root.at("recovery-request").textContent, "");
    assert.equal(root.at("recovery-forget").disabled, false, "explicit removal is available without treating data as a request");
  }
  renderExperimentLab(root, model());
  assert.equal(root.at("recovery-select").value, "");
  assert.equal(root.at("recovery-select").disabled, true);
  assert.match(root.at("recovery-detail").textContent, /0 retained reference/);
});

test("selected recovery inputs cannot masquerade as a different current-owner retry", () => {
  const root = panel();
  const original = prepareExperimentRequest({ ...portablePlanFixture(), idempotency_key: "memory-original" });
  const conflicting = prepareExperimentRequest({ ...portablePlanFixture("Different stored study"), idempotency_key: "stored-original" });
  const reference = recoveryReference(conflicting.request);
  const ready = model({ source: { token: reference.endpoint, sessionId: reference.sessionId },
    creation: { state: "unconfirmed", prepared: original },
    recoveryReferences: [reference], recoverySelection: reference, canForgetRecovery: true });
  renderExperimentLab(root, ready);
  assert.match(root.at("recovery-request").textContent, /Request key: stored-original/);
  assert.match(root.at("recovery-detail").textContent, /not the original currently offered for retry/);
  assert.doesNotMatch(root.at("recovery-detail").textContent, /Use Retry exact request above/);
  const matching = recoveryReference(original.request);
  renderExperimentLab(root, { ...ready, recoveryReferences: [matching], recoverySelection: matching });
  assert.match(root.at("recovery-detail").textContent, /Use Retry exact request above/);
  assert.match(root.at("recovery-request").textContent, /Request key: memory-original/);
});

test("production recovery controls inspect and forget an old owner's original without repeating host work", async () => {
  const root = panel();
  const data = new Map();
  const storage = {
    get length() { return data.size; }, key: (index) => [...data.keys()][index] ?? null,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value), removeItem: (key) => data.delete(key),
  };
  const calls = { create: [], cancel: 0, resume: 0, status: 0 };
  const controller = new ExperimentController({
    tabStorage: () => storage, now: () => 0, id: () => "original-ui-request",
    list: async () => ({ items: [], total: 0, limit: 12, offset: 0, next_cursor: null, has_more: false,
      execution_capacity: { max_run_slots: 64, reserved_run_slots: 0,
        max_grid_cells: 1048576, reserved_grid_cells: 0, reserved_batches: 0 } }),
    create: async (request) => { calls.create.push(request); throw new Error("admission response lost"); },
    cancel: async () => { calls.cancel += 1; }, resume: async () => { calls.resume += 1; },
    status: async () => { calls.status += 1; },
    onChange: (value) => renderExperimentLab(root, value),
  });
  const events = initializeExperimentRecoveryControls(root, controller);
  assert.equal(initializeExperimentRecoveryControls(root, controller), events);
  for (const [name, event] of [["refresh", "click"], ["select", "change"], ["forget", "click"]]) {
    assert.equal(root.at("recovery-" + name).listeners.get(event).length, 1);
  }
  const endpoint = "wss://lab.example/prefix/ws";
  const sessionId = "340282366920938463463374607431768211455";
  const settle = async () => { for (let index = 0; index < 8; index += 1) await Promise.resolve(); };
  controller.observe({ identity: { sessionId } }, endpoint);
  controller.setEnabled(true);
  await settle();
  await controller.launch(portablePlanFixture());
  assert.equal(calls.create.length, 1);
  assert.equal(data.size, 1);
  controller.observe({ identity: { sessionId: "42" } }, endpoint);
  await settle();
  assert.equal(controller.creation, null, "the replacement owner does not inherit an unresolved mutation");
  root.at("recovery-refresh").click();
  const reference = controller.recoveryReferences.find((row) => row.sessionId === sessionId);
  assert.ok(reference);
  root.at("recovery-select").value = reference.referenceId;
  root.at("recovery-select").fire("change");
  assert.equal(controller.recoverySelection?.referenceId, reference.referenceId);
  assert.equal(controller.source.sessionId, "42");
  assert.match(root.at("recovery-request").textContent, /Request key: original-ui-request/);
  assert.match(root.at("recovery-request").textContent, /9007199254740993, 18446744073709551615/);
  assert.match(root.at("recovery-detail").textContent, /replacement owner cannot receive/);
  assert.equal(root.at("retry").disabled, true);
  root.at("recovery-refresh").click();
  assert.equal(controller.recoverySelection, null, "refresh requires a new deliberate selection before forgetting");
  assert.equal(root.at("recovery-forget").disabled, true);
  assert.equal(data.size, 1);
  root.at("recovery-select").value = reference.referenceId;
  root.at("recovery-select").fire("change");
  root.at("recovery-forget").click();
  assert.equal(data.size, 0);
  assert.equal(controller.recoverySelection, null);
  assert.equal(controller.source.sessionId, "42");
  assert.equal(controller.creation, null);
  assert.deepEqual({ create: calls.create.length, cancel: calls.cancel, resume: calls.resume, status: calls.status },
    { create: 1, cancel: 0, resume: 0, status: 0 });
});

function comparison(changes = {}) {
  return {
    experiment_id: "experiment-a", baseline_variant: "baseline", challenger_variant: "challenger",
    metric: "alive_agents", endpoint_tick: 200, matched_seeds: ["11", "18446744073709551615"],
    mean_difference: 2, ci_95: [-1, 5], standardized_effect: null,
    p_value: 0.25, adjusted_p_value: 0.25, significant: false, descriptive_only: false,
    underpowered_reason: "Few independent seed pairs.", undefined_effect_reason: "Paired effect denominator is zero.",
    plan_digest: "plan-abc", status_generation: 3, ...changes,
  };
}

function comparisonFamily() {
  return { schema_version: 1, experiment_id: "experiment-a", baseline_variant: "baseline",
    challenger_variants: ["challenger", "third"], metrics: ["alive_agents", "total_food"],
    endpoint_tick: 200, matched_seeds: ["11", "18446744073709551615"], plan_digest: "plan-abc", status_generation: 3,
    params: { alpha: 0.05, correction: "benjamini_hochberg", alternative: "two_sided", bootstrap_iterations: 2000,
      permutation_iterations: 4000, resampling_seed: "29779", recommended_pairs: 10 },
    inference: { p_value_procedure: "paired_sign_flip_exact", sign_assignments_evaluated: 4,
      confidence_interval_procedure: "percentile_bootstrap" },
    comparisons: ["challenger", "third"].flatMap((arm, index) => ["alive_agents", "total_food"].map((metric, column) =>
      comparison({ challenger_variant: arm, metric, mean_difference: 20 * index + column }))),
  };
}

test("completed run files expose endpoint provenance, original paths and deliberate download controls", () => {
  const root = panel();
  const selected = status();
  const run = selected.runs[0];
  const artifact = { artifact_id: "experiment-" + "a".repeat(64), filename: "final.checkpoint",
    relative_path: `experiments/${selected.experiment_id}/${run.run_id}/checkpoints/final.checkpoint`,
    byte_size: 123, checksum_sha256: "b".repeat(64), checksum_blake3: "c".repeat(64) };
  const inventory = { experiment_id: selected.experiment_id, plan_digest: selected.plan_digest,
    status_generation: selected.generation, run, artifacts: [artifact], total_bytes: 123 };
  const ready = model({ selected, artifactRunId: run.run_id, runArtifacts: inventory, selectedArtifact: artifact,
    canReadArtifacts: true, canDownloadBundle: true, canDownloadArtifact: true });
  renderExperimentLab(root, ready);
  assert.equal(root.at("artifact-run").value, run.run_id);
  assert.match(root.at("artifact-select").textContent, /checkpoints\/final.checkpoint · 123 bytes/);
  assert.match(root.at("artifact-summary").textContent, /plan plan-abc · endpoint digest final-baseline-11/);
  assert.match(root.at("artifact-detail").textContent, /SHA-256 b{64} · BLAKE3 c{64}/);
  assert.equal(root.at("bundle-download").disabled, false);
  assert.equal(root.at("artifact-download").disabled, false);
  renderExperimentLab(root, { ...ready, canOperate: false, canReadArtifacts: false,
    canDownloadBundle: false, canDownloadArtifact: false });
  for (const id of ["artifact-run", "artifacts-load", "artifact-select", "artifact-download", "bundle-download"]) {
    assert.equal(root.at(id).disabled, true, id + " must not switch sources during a download");
  }
  assert.equal(root.at("artifact-select").value, artifact.artifact_id);
  renderExperimentLab(root, model());
  assert.equal(root.at("bundle-download").disabled, true);
  assert.equal(root.at("artifact-detail").textContent, "");
});

test("form retains exact u64 seeds, per-arm overrides, and ordered same-tick interventions", () => {
  const request = readExperimentForm(form({
    id: "two_arm_study",
    seeds: "0, 9007199254740993\n18446744073709551615",
    "baseline-config": '{"population_minimum":20,"food.maximum":0.5}',
    "challenger-family": "assembly",
    "challenger-schedule": '[{"tick":100,"set":{"food_growth_rate":0.001}},{"tick":100,"set":{"food_growth_rate":0.002}}]',
  }));
  assert.deepEqual(request.seeds, ["0", "9007199254740993", "18446744073709551615"]);
  assert.equal(request.experiment_id, "two_arm_study");
  assert.equal(request.variants[0].config_overrides["food.maximum"], 0.5);
  assert.equal(request.variants[1].brain_family, "assembly");
  assert.deepEqual(request.variants[1].interventions.map((entry) => entry.set.food_growth_rate), [0.001, 0.002]);
  assert.equal(Object.hasOwn(request, "idempotency_key"), false);
});

test("remote experiment form admits NeuroFlow and preserves the native canonical family", () => {
  for (const arm of ["baseline", "challenger"]) {
    const request = readExperimentForm(form({ [arm + "-family"]: "neuroflow" }));
    const index = arm === "baseline" ? 0 : 1;
    assert.equal(request.variants[index].brain_family, "neuroflow");
    const prepared = prepareExperimentRequest({
      ...request,
      idempotency_key: "neuroflow-form-request",
    });
    assert.equal(prepared.request.variants[index].brain_family, "ml.neuroflow");
    assert.deepEqual(prepared.request.seeds, ["11", "42", "137"]);
    assert.equal(prepared.request.ticks_per_run, 200);
    assert.deepEqual(prepared.request.variants[index].config_overrides, { population_minimum: 20 });
  }
});

test("form refuses malformed seed identities, limits, duplicate arms, and invalid editors", () => {
  for (const value of ["", "1,1", "01", "-1", "1.5", "1e3", "18446744073709551616", Array.from({ length: 33 }, (_, i) => String(i)).join(",")]) {
    assert.throws(() => readExperimentForm(form({ seeds: value })), /seed/i);
  }
  for (const value of ["0", "-1", "1e3", "10000001", "1.5"]) {
    assert.throws(() => readExperimentForm(form({ ticks: value })), /Horizon/);
  }
  assert.throws(() => readExperimentForm(form({ concurrency: "9" })), /Concurrency/);
  assert.throws(() => readExperimentForm(form({ "challenger-id": "baseline" })), /IDs must differ/);
  assert.throws(() => readExperimentForm(form({ "baseline-config": "[]" })), /object/);
  assert.throws(() => readExperimentForm(form({ "baseline-config": "{" })), /valid JSON/);
  assert.throws(() => readExperimentForm(form({ "challenger-schedule": "{}" })), /array/);
  assert.throws(() => readExperimentForm(form({ "baseline-config": " ".repeat(16384) + "{}" })), /16 KiB/);
  assert.throws(() => readExperimentForm(form({ id: "bad/id" })), /Experiment ID/);
  assert.throws(() => readExperimentForm(form({ "baseline-family": "invented" })), /brain family/);
});

test("optional request metadata and blank editors produce explicit empty values", () => {
  const request = readExperimentForm(form({
    seeds: "42", "baseline-config": "", "baseline-schedule": "",
    "challenger-config": "", "challenger-schedule": "", "challenger-family": "ft",
  }));
  assert.equal(request.experiment_id, null);
  assert.equal(request.description, null);
  assert.deepEqual(request.variants[0].config_overrides, {});
  assert.deepEqual(request.variants[0].interventions, []);
  assert.equal(request.variants[1].brain_family, "ft");
  assert.deepEqual(request.seeds, ["42"]);
});

test("arm editor preserves defaults and binds each action once with two-to-eight bounds", () => {
  let changes = 0;
  const root = form({}, { onChange: () => { changes += 1; } });
  const editor = root.editor;
  assert.equal(initializeExperimentArmEditor(root), editor);
  assert.deepEqual(cards(root).map((card) => armField(card, "id").value), ["baseline", "challenger"]);
  assert.equal(root.querySelector("#experiment-baseline-id"), armField(cards(root)[0], "id"));
  assert.equal(editor.removeArm(0), false);
  assert.equal(action(cards(root)[0], "remove").disabled, true);
  assert.equal(editor.moveArm(0, -1), false);
  root.querySelector("#experiment-arm-add").click();
  assert.equal(editor.count, 3);
  assert.equal(changes, 1);
  for (let index = 3; index < 8; index += 1) assert.equal(editor.addArm(), true);
  assert.equal(editor.count, 8);
  assert.equal(editor.addArm(), false);
  assert.equal(editor.duplicateArm(0), false);
  assert.equal(root.querySelector("#experiment-arm-add").disabled, true);
  assert.ok(cards(root).every((card) => action(card, "duplicate").disabled));
  assert.match(root.querySelector("#experiment-arm-summary").textContent, /8 of 8 arms · 24 planned runs/);
  assert.equal(new Set(cards(root).map((card) => armField(card, "id").value)).size, 8);
  assert.equal(editor.removeArm(7), true);
  assert.equal(root.querySelector("#experiment-arm-add").disabled, false);
  assert.equal(editor.moveArm(0, 2), false);
  assert.equal(editor.removeArm(-1), false);
  assert.equal(editor.duplicateArm(99), false);
});

test("duplicate and reordered card actions retain their own independent draft values", () => {
  let changes = 0;
  const root = form({}, { onChange: () => { changes += 1; } });
  const original = cards(root)[0];
  armField(original, "id").value = "x".repeat(64);
  armField(original, "config").value = '{"unfinished":';
  armField(original, "schedule").value = '[{"tick":10,"set":{"food_growth_rate":0.001}}]';
  action(original, "duplicate").click();
  const copy = cards(root)[1];
  assert.equal(armField(copy, "config").value, '{"unfinished":');
  assert.notEqual(armField(copy, "id").value, armField(original, "id").value);
  assert.match(armField(copy, "id").value, /^[A-Za-z0-9_-]{1,64}$/);
  armField(copy, "config").value = '{"population_minimum":30}';
  armField(copy, "config").fire("input");
  assert.equal(armField(original, "config").value, '{"unfinished":');
  assert.equal(changes, 2);
  action(copy, "down").click();
  assert.equal(cards(root)[2], copy);
  action(copy, "up").click();
  assert.equal(cards(root)[1], copy);
  action(original, "down").click();
  assert.equal(cards(root)[0], copy);
  action(original, "remove").click();
  assert.deepEqual(cards(root), [copy, cards(root)[1]]);
  assert.ok(!cards(root).includes(original));
  assert.equal(action(copy, "up").disabled, true);
  assert.equal(action(copy, "remove").disabled, true);
  assert.equal(changes, 6);
});

test("eight-arm plans preserve exact seeds, independent settings, and intervention order", () => {
  const root = form();
  const base = readExperimentForm(root);
  const plan = {
    ...base, seeds: Array.from({ length: 31 }, (_, index) => String(index)).concat("18446744073709551615"),
    variants: Array.from({ length: 8 }, (_, index) => ({
      variant_id: "treatment_" + index, brain_family: "mlp.baseline",
      config_overrides: { population_minimum: 20, food_growth_rate: 0.001 * (index + 1) },
      interventions: [
        { tick: 100, set: { food_growth_rate: 0.002 } },
        { tick: 100, set: { food_growth_rate: 0.003 } },
      ],
    })),
  };
  const restored = replaceExperimentForm(root, plan);
  const prepared = prepareExperimentRequest({ ...restored, idempotency_key: "real-captured-request" });
  assert.equal(restored.variants.length * restored.seeds.length, 256);
  assert.deepEqual(restored.seeds, plan.seeds);
  assert.deepEqual(restored.variants.map((entry) => entry.variant_id), plan.variants.map((entry) => entry.variant_id));
  assert.deepEqual(restored.variants[7].interventions.map((entry) => entry.set.food_growth_rate), [0.002, 0.003]);
  assert.match(prepared.body, /18446744073709551615/);
  const capturedBody = prepared.body;
  plan.variants[0].config_overrides.food_growth_rate = 999;
  assert.equal(readExperimentForm(root).variants[0].config_overrides.food_growth_rate, 0.001);
  armField(cards(root)[0], "config").value = '{"food_growth_rate":0.04}';
  root.editor.moveArm(0, 1);
  root.editor.removeArm(0);
  assert.equal(prepared.body, capturedBody);
  assert.equal(prepared.request.variants[0].config_overrides.food_growth_rate, 0.001);
  assert.equal(restored.variants[0].config_overrides.food_growth_rate, 0.001);
  assert.ok(Object.isFrozen(restored) && Object.isFrozen(restored.variants) && Object.isFrozen(restored.variants[0].interventions[0].set));
  assert.throws(() => { restored.variants[0].config_overrides.food_growth_rate = 5; }, TypeError);
});

test("validated form replacement maps every canonical family and clears stale metadata and arms", () => {
  const root = form({ id: "previous", description: "old question" });
  const original = readExperimentForm(root);
  const families = ["mlp.baseline", "dwraon.baseline", "assembly.experimental", "ml.neuroflow", "ft"];
  replaceExperimentForm(root, {
    ...original, variants: families.map((brain_family, index) => ({
      variant_id: "family_" + index, brain_family, config_overrides: {}, interventions: [],
    })),
  });
  assert.deepEqual(cards(root).map((card) => armField(card, "family").value), ["mlp", "dwraon", "assembly", "neuroflow", "ft"]);
  const next = { ...original, experiment_id: null, description: null, seeds: ["9007199254740993"], ticks_per_run: 12, max_concurrency: 2 };
  const restored = replaceExperimentForm(root, next);
  assert.equal(root.editor.count, 2);
  assert.equal(root.querySelector("#experiment-id").value, "");
  assert.equal(root.querySelector("#experiment-description").value, "");
  assert.deepEqual(restored, next);
  assert.equal(restored.ticks_per_run, 12);
});

test("invalid replacement leaves every existing form control and edit callback untouched", () => {
  let changes = 0;
  const root = form({}, { onChange: () => { changes += 1; } });
  const original = readExperimentForm(root);
  const originalCards = [...cards(root)];
  const invalid = [
    { ...original, seeds: ["18446744073709551616"] },
    { ...original, description: "x".repeat(1025) },
    { ...original, variants: [original.variants[0]] },
    { ...original, variants: Array.from({ length: 9 }, (_, index) => ({ ...original.variants[0], variant_id: "arm_" + index })) },
    { ...original, variants: [original.variants[0], { ...original.variants[1], variant_id: "baseline" }] },
    { ...original, variants: [original.variants[0], { ...original.variants[0], variant_id: "same_science" }] },
    { ...original, variants: [original.variants[0], { ...original.variants[1], brain_family: "unknown" }] },
  ];
  for (const input of invalid) {
    assert.throws(() => replaceExperimentForm(root, input));
    assert.deepEqual(readExperimentForm(root), original);
    assert.deepEqual(cards(root), originalCards);
    assert.equal(changes, 0);
  }
  replaceExperimentForm(root, original);
  assert.equal(changes, 1);
});

test("duplicated science is refused until the user changes a setting; IDs and total bounds remain enforced", () => {
  const root = form();
  root.editor.duplicateArm(0);
  assert.throws(() => readExperimentForm(root), /identical declared arms/);
  const copy = cards(root)[1];
  armField(copy, "config").value = '{"population_minimum":21}';
  assert.equal(readExperimentForm(root).variants.length, 3);
  armField(copy, "id").value = "challenger";
  assert.throws(() => readExperimentForm(root), /IDs must differ/);
  armField(copy, "id").value = "valid_copy";
  armField(copy, "schedule").value = '[{"tick":200,"set":{"food_growth_rate":0.01}}]';
  assert.throws(() => readExperimentForm(root), /intervention tick/);
  armField(copy, "schedule").value = "[]";
  root.querySelector("#experiment-id").value = "x".repeat(128);
  assert.throws(() => readExperimentForm(root), /derived run identity/);
});

test("imported metadata and JSON content stay literal, and callbacks observe the complete replacement", () => {
  let observed = null;
  const root = form({}, { onChange: () => { observed = readExperimentForm(root); } });
  const plan = {
    ...readExperimentForm(root), description: '<img src=x onerror="not executed">', seeds: ["18446744073709551615"],
    variants: [
      { variant_id: "literal", brain_family: "mlp", config_overrides: { label: "<script>text only</script>" }, interventions: [] },
      { variant_id: "other", brain_family: "dwraon", config_overrides: {}, interventions: [] },
    ],
  };
  const result = replaceExperimentForm(root, plan);
  assert.deepEqual(observed, result);
  assert.equal(root.querySelector("#experiment-description").value, plan.description);
  assert.match(armField(cards(root)[0], "config").value, /<script>text only<\/script>/);
  assert.equal(result.variants[0].config_overrides.label, "<script>text only</script>");
});

test("running progress is a saved observation rather than the zero terminal tick field", () => {
  const root = panel();
  const running = run("baseline", "18446744073709551615", {
    state: "running", total_ticks: 0, final_digest: null, bundle_path: null,
    checkpoint_progress: { state: "observed", tick: 73, checkpoint_digest: "checkpoint-73", source: "recovered" },
  });
  renderExperimentLab(root, model({ selected: status([running]), visibleRuns: [running], canCompare: false }));
  const text = root.at("runs").textContent;
  assert.match(text, /seed 18446744073709551615/);
  assert.match(text, /tick 73 \(recovered\)/);
  assert.match(text, /checkpoint-73/);
  assert.doesNotMatch(text, /terminal endpoint: 0/);
});

test("failed checkpoint and run reasons render as literal text", () => {
  const root = panel();
  const failed = run("challenger", "42", {
    state: "failed", total_ticks: 0,
    error_reason: "<script>alert('run')</script>",
    checkpoint_progress: { state: "refused", reason: "<img src=x onerror=bad()> conflicting digests" },
  });
  renderExperimentLab(root, model({ selected: status([failed]), visibleRuns: [failed], canCompare: false }));
  assert.match(root.at("runs").textContent, /<script>alert\('run'\)<\/script>/);
  assert.match(root.at("runs").textContent, /Saved progress refused/);
  assert.match(root.at("runs").textContent, /conflicting digests/);
});

test("catalog retains an out-of-page selected identity and run rendering stays paged", () => {
  const root = panel();
  const runs = Array.from({ length: 40 }, (_, i) => run(i < 20 ? "baseline" : "challenger", String(i % 20)));
  const controller = model({
    selected: status(runs), visibleRuns: runs.slice(16, 32), runPageIndex: 1, totalRunPages: 3,
    page: {
      items: [{ experiment_id: "another", status: "running", completed_runs: 0, total_runs: 6 }],
      total: 30, offset: 12, limit: 12, has_more: true, next_cursor: "opaque",
      execution_capacity: { max_run_slots: 8, reserved_run_slots: 2, max_grid_cells: 1000, reserved_grid_cells: 400, reserved_batches: 2 },
    },
  });
  renderExperimentLab(root, controller);
  assert.equal(root.at("select").value, "experiment-a");
  assert.match(root.at("select").textContent, /outside this catalog page/);
  assert.equal(root.at("runs").children.length, 16);
  assert.match(root.at("run-page").textContent, /Run page 2 of 3/);
  assert.equal(root.at("run-previous").disabled, false);
  assert.equal(root.at("run-next").disabled, false);
  assert.equal(root.at("catalog-first").disabled, false);
  assert.equal(root.at("catalog-next").disabled, false);
  assert.match(root.at("capacity").textContent, /2\/8 run slots/);
});

test("inactive source keeps observations but disables network actions; exact retry is explicit", () => {
  const root = panel();
  const controller = model({
    enabled: false, canOperate: false, canLaunch: false, canSelect: false, canCompare: false,
    canRetry: false, canCancel: false, canResume: false,
    creation: { state: "unconfirmed", prepared: { body: "{}" } },
  });
  renderExperimentLab(root, controller);
  assert.match(root.at("source").textContent, /inactive/);
  assert.match(root.at("status").textContent, /experiment-a/);
  assert.match(root.at("admission").textContent, /Retry exact request/);
  for (const id of ["launch", "retry", "refresh", "cancel", "resume", "compare", "catalog-refresh"]) {
    assert.equal(root.at(id).disabled, true, id);
  }
  assert.equal(root.at("export").disabled, false);
});

test("only complete cohorts appear in comparison controls and chosen arms survive refresh", () => {
  const root = panel();
  const runs = [run("a"), run("b"), run("c"), run("pending", "11", { state: "running", total_ticks: 0 })];
  const controller = model({ selected: status(runs), visibleRuns: runs });
  renderExperimentLab(root, controller);
  assert.equal(root.at("compare-baseline").value, "a");
  assert.equal(root.at("compare-challenger").value, "b");
  assert.doesNotMatch(root.at("compare-baseline").textContent, /pending/);
  root.at("compare-baseline").value = "c";
  root.at("compare-challenger").value = "a";
  renderExperimentLab(root, controller);
  assert.equal(root.at("compare-baseline").value, "c");
  assert.equal(root.at("compare-challenger").value, "a");
});

test("paired comparison shows direction, uncertainty, provenance, and seed replication scope", () => {
  const root = panel();
  renderExperimentLab(root, model({ comparison: comparison() }));
  const text = root.at("comparison").textContent;
  assert.equal(root.at("comparison").hidden, false);
  assert.match(text, /challenger minus baseline/);
  assert.match(text, /2 matched seed pairs/);
  assert.match(text, /95% interval: \[-1, 5\]/);
  assert.match(text, /Standardized paired effect: unavailable/);
  assert.match(text, /not a fitness verdict/);
  assert.match(text, /ticks are not independent replicates/);
  assert.match(text, /not constitute one jointly corrected analysis/);
  assert.match(text, /denominator is zero/);
  assert.match(text, /18446744073709551615/);
  assert.match(text, /plan-abc.*generation 3/);
});

test("large endpoint differences retain trailing integer zeroes", () => {
  const root = panel();
  renderExperimentLab(root, model({ comparison: comparison({ mean_difference: 100000, ci_95: [10000, 200000] }) }));
  assert.match(root.at("comparison").textContent, /Mean paired difference: 100000/);
  assert.match(root.at("comparison").textContent, /\[10000, 200000\]/);
});

test("whole-experiment controls preserve explicit metric choices and freeze during host reads", () => {
  const root = panel();
  const selected = status([run(), run("challenger"), run("third")]);
  const ready = model({ selected });
  renderExperimentLab(root, ready);
  assert.deepEqual(experimentFamilyMetrics(root), ["alive_agents", "total_food"]);
  assert.equal(root.at("compare-family").disabled, false);
  assert.match(root.at("family-scope").textContent, /challenger, third versus baseline/);
  assert.match(root.at("family-scope").textContent, /4 comparisons in one family/);
  const inputs = root.at("family-metrics").querySelectorAll("[data-experiment-family-metric]");
  assert.equal(inputs.length, 8);
  inputs.find((input) => input.value === "total_food").checked = false;
  inputs.find((input) => input.value === "total_energy").checked = true;
  root.at("family-baseline").value = "third";
  renderExperimentLab(root, ready);
  assert.deepEqual(experimentFamilyMetrics(root), ["alive_agents", "total_energy"]);
  assert.equal(root.at("family-baseline").value, "third");
  assert.match(root.at("family-scope").textContent, /baseline, challenger versus third/);
  renderExperimentLab(root, { ...ready, busy: true, canCompare: false, canCompareFamily: false });
  assert.equal(root.at("family-baseline").disabled, true);
  assert.equal(root.at("compare-family").disabled, true);
  assert.ok(inputs.every((input) => input.disabled));
  assert.deepEqual(experimentFamilyMetrics(root), ["alive_agents", "total_energy"]);
  for (const input of inputs) input.checked = false;
  renderExperimentLab(root, ready);
  assert.equal(root.at("compare-family").disabled, true, "an empty endpoint family cannot be submitted");
});

test("whole-experiment report renders the complete varied matrix and its joint inference scope", async () => {
  const root = panel();
  const report = comparisonFamily();
  const controller = model({ comparisonFamily: report });
  renderExperimentLab(root, controller);
  const target = root.at("comparison-family");
  assert.equal(target.hidden, false);
  const text = target.textContent;
  assert.match(text, /Last observed experiment report · baseline baseline/);
  assert.match(text, /2 challenger\(s\) × 2 endpoint\(s\) · 4 comparisons/);
  assert.match(text, /Benjamini–Hochberg correction across all 4 comparisons/);
  assert.match(text, /nominal false-discovery threshold 0.05/);
  assert.match(text, /intervals are individual, not simultaneous/);
  assert.match(text, /independent seed differences symmetric/);
  assert.match(text, /18446744073709551615/);
  assert.match(text, /plan-abc · status generation 3/);
  const table = target.children.find((node) => node.className === "experiment-family-table").children[0];
  const rows = table.children[1].children;
  assert.equal(rows.length, 4);
  assert.deepEqual(rows.map((row) => row.children.slice(0, 3).map((cell) => cell.textContent)), [
    ["challenger", "alive_agents", "0"], ["challenger", "total_food", "1"],
    ["third", "alive_agents", "20"], ["third", "total_food", "21"],
  ]);
  assert.match(text, /Paired effect denominator is zero/);
  const download = experimentObservationExport(controller);
  const exported = JSON.parse(await download.blob.text());
  assert.deepEqual(exported.comparison_family, report);
  assert.equal(exported.comparison_family.params.resampling_seed, "29779");
  assert.doesNotMatch(await download.blob.text(), /private.invalid/);
  renderExperimentLab(root, model());
  assert.equal(target.hidden, true);
  assert.equal(target.textContent, "");
});

test("one-seed family displays only descriptive cells and retained results survive control edits", () => {
  const root = panel();
  const report = comparisonFamily();
  report.matched_seeds = ["11"];
  report.inference = null;
  for (const cell of report.comparisons) Object.assign(cell, { matched_seeds: ["11"], descriptive_only: true,
    ci_95: null, standardized_effect: null, p_value: null, adjusted_p_value: null, significant: null });
  const controller = model({ comparisonFamily: report });
  renderExperimentLab(root, controller);
  root.at("family-baseline").value = "challenger";
  renderExperimentLab(root, controller);
  const text = root.at("comparison-family").textContent;
  assert.match(text, /Last observed experiment report · baseline baseline/);
  assert.match(text, /Descriptive only/);
  assert.doesNotMatch(text, /Raw p|Adjusted p|Server decision|Benjamini–Hochberg correction/);
});

test("single-pair comparison is descriptive and clearing it removes stale inference", () => {
  const root = panel();
  const one = comparison({
    matched_seeds: ["42"], descriptive_only: true, ci_95: null, p_value: null,
    adjusted_p_value: null, significant: null, standardized_effect: null,
    underpowered_reason: "Only one paired seed.", undefined_effect_reason: null,
  });
  renderExperimentLab(root, model({ comparison: one }));
  assert.match(root.at("comparison").textContent, /Descriptive only/);
  assert.doesNotMatch(root.at("comparison").textContent, /95% interval|p-value/);
  renderExperimentLab(root, model({ comparison: null }));
  assert.equal(root.at("comparison").hidden, true);
  assert.equal(root.at("comparison").textContent, "");
});

test("observation export retains exact admitted request bytes and excludes connection token", async () => {
  const body = '{"seeds":[9007199254740993,18446744073709551615],"idempotency_key":"request-a"}';
  const controller = model({
    creation: { state: "observed", experimentId: "experiment-a", prepared: { body } },
    comparison: comparison(),
  });
  const output = experimentObservationExport(controller);
  const text = await output.blob.text();
  const data = JSON.parse(text);
  assert.equal(output.filename, "scriptbots-experiment-observation.json");
  assert.equal(data.request_json, body);
  assert.equal(data.comparison.matched_seeds[1], "18446744073709551615");
  assert.match(data.scope, /not a server run bundle/);
  assert.equal(data.source_session_id, "session-a");
  assert.doesNotMatch(text, /private\.invalid|source_token/);
  assert.equal(Object.hasOwn(data, "token"), false);
});

test("historical selection cannot acquire an unrelated or unconfirmed creation request", async () => {
  for (const creation of [
    null,
    { state: "observed", experimentId: "another", prepared: { body: '{"unrelated":true}' } },
    { state: "unconfirmed", experimentId: "experiment-a", prepared: { body: '{"unconfirmed":true}' } },
  ]) {
    const output = experimentObservationExport(model({ creation }));
    const data = JSON.parse(await output.blob.text());
    assert.equal(data.request_json, null);
    assert.equal(data.admission_state, null);
    assert.match(data.request_context, /cannot be reconstructed/);
  }
  assert.throws(() => experimentObservationExport(model({ selected: null, comparison: null })), /Observe/);
});

test("a newly observed catalog keeps an explicit choice so its first experiment can be opened", () => {
  const root = panel();
  renderExperimentLab(root, model({
    selected: null, visibleRuns: [], canCompare: false,
    page: {
      items: [{ experiment_id: "first-study", status: "completed", completed_runs: 2, total_runs: 2 }],
      total: 1, offset: 0, limit: 12, has_more: false, next_cursor: null,
      execution_capacity: { max_run_slots: 8, reserved_run_slots: 0, max_grid_cells: 1000, reserved_grid_cells: 0, reserved_batches: 0 },
    },
  }));
  assert.equal(root.at("select").value, "");
  assert.equal(root.at("select").children[1].value, "first-study");
  assert.match(root.at("select").children[0].textContent, /Choose a retained experiment/);
});

test("an in-flight comparison locks its pair and metric controls until the observation settles", () => {
  const root = panel();
  const ready = model();
  renderExperimentLab(root, ready);
  assert.equal(root.at("compare-baseline").disabled, false);
  assert.equal(root.at("compare-challenger").disabled, false);
  assert.equal(root.at("metric").disabled, false);
  renderExperimentLab(root, model({
    busy: true, canOperate: false, canSelect: false, canLaunch: false, canCompare: false,
  }));
  assert.equal(root.at("compare-baseline").disabled, true);
  assert.equal(root.at("compare-challenger").disabled, true);
  assert.equal(root.at("metric").disabled, true);
  assert.equal(root.at("compare-baseline").value, "baseline");
  assert.equal(root.at("compare-challenger").value, "challenger");
  renderExperimentLab(root, ready);
  assert.equal(root.at("metric").disabled, false);
});
