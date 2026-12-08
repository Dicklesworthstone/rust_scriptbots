// Run inside DSR: node --experimental-vm-modules --test web/playground.test.mjs
// These module integration checks execute the public controllers and workers with
// the canonical shared protocols. Owner and DOM fixtures do not qualify packaged
// WASM, browser rendering, performance, or scientific behavior.
import assert from "node:assert/strict";
import { Blob } from "node:buffer";
import { createHash, webcrypto } from "node:crypto";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import test from "node:test";
import { createContext, SourceTextModule, SyntheticModule } from "node:vm";
import { downloadAsset } from "./lib/download.mjs";

const root = new URL("../", import.meta.url);
const shared = new URL("crates/scriptbots-web/web/", root);
const flush = () => new Promise((resolve) => setImmediate(resolve));

async function waitFor(predicate, message) {
  const deadline = Date.now() + 5000;
  while (!predicate() && Date.now() < deadline) await flush();
  assert.ok(predicate(), message);
}

async function downloadServer(t, serve) {
  const server = createServer(serve).listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => {
    server.closeAllConnections();
    return new Promise((resolve) => server.close(resolve));
  });
  return new URL(`http://127.0.0.1:${server.address().port}/asset`);
}

test("startup asset can outlast the idle limit while bytes arrive", async (t) => {
  const url = await downloadServer(t, (_request, response) => {
    response.setHeader("Content-Type", "application/octet-stream");
    let count = 0;
    response.write("a");
    const timer = setInterval(() => {
      response.write("b");
      if (++count === 7) response.end();
    }, 65);
    response.on("close", () => clearInterval(timer));
  });
  const progress = [];
  const blob = await downloadAsset(url, "blob", { idleMs: 325, maxMs: 2500,
    onProgress: (bytes) => progress.push(bytes) });
  assert.equal(blob.type, "application/octet-stream");
  assert.equal(await blob.text(), "abbbbbbb");
  assert.ok(progress[0] < blob.size);
  assert.equal(progress.at(-1), blob.size);
});

test("startup asset aborts with no headers or no more body bytes", async (t) => {
  const url = await downloadServer(t, (request, response) => {
    if (request.url.endsWith("/partial")) response.write("part");
  });
  for (const path of ["silent", "partial"]) {
    await assert.rejects(downloadAsset(new URL(path, url), "arrayBuffer", { idleMs: 150, maxMs: 1500 }),
      /stopped responding/);
  }
});

test("startup asset has a hard limit even while receiving a trickle", async (t) => {
  const url = await downloadServer(t, (_request, response) => {
    response.write("part");
    const timer = setInterval(() => response.write("part"), 55);
    response.on("close", () => clearInterval(timer));
  });
  let received = 0;
  await assert.rejects(downloadAsset(url, "arrayBuffer", { idleMs: 235, maxMs: 460,
    onProgress: (bytes) => { received = bytes; } }), /took too long/);
  assert.ok(received > 4, "The deadline should expire despite continuing progress");
});

function environment(values = {}) {
  let timerId = 0;
  const timers = new Map();
  const context = createContext({
    console, Uint8Array, Float32Array, ArrayBuffer, Blob, TextEncoder, TextDecoder,
    structuredClone, AbortController, crypto: webcrypto,
    performance: { now: () => 1000 },
    setTimeout: (callback, delay) => {
      const id = ++timerId;
      timers.set(id, { callback, delay });
      return id;
    },
    clearTimeout: (id) => timers.delete(id),
    onmessage: null, onmessageerror: null,
    ...values,
  });
  context.self = context;
  return context;
}

async function loadModule(path, context, replacements = {}) {
  const modules = new Map();
  async function load(url) {
    if (!modules.has(url.href)) {
      const value = replacements[url.href];
      modules.set(url.href, value
        ? Promise.resolve(new SyntheticModule(Object.keys(value), function () {
          for (const [name, item] of Object.entries(value)) this.setExport(name, item);
        }, { context, identifier: url.href }))
        : readFile(url, "utf8").then((source) => new SourceTextModule(source, {
          context, identifier: url.href,
          initializeImportMeta: (meta) => { meta.url = url.href; },
        })));
    }
    return modules.get(url.href);
  }
  const entry = await load(new URL(path, root));
  await entry.link((specifier, source) => {
    let url = new URL(specifier, source.identifier);
    // build-site.sh copies these exact shared modules into the public release.
    if (url.href.startsWith(new URL("web/lib/", root).href) && url.pathname.endsWith(".js")) {
      url = new URL(url.pathname.split("/").at(-1), shared);
    }
    return load(url);
  });
  await entry.evaluate();
  return entry.namespace;
}

class OwnerFixture {
  constructor(state = {}) {
    this.state = {
      sessionId: "18446744073709551617",
      tick: 7, scientificRevision: 7, controlRevision: 0, publicationRevision: 7,
      energy: 1, health: 1, speed: 0, ...structuredClone(state),
    };
    this.calls = { tick: 0, reset: 0, setSpeed: 0, checkpoint: 0 };
    this.actions = [];
    this.sequence = 0;
    this.freed = false;
  }
  identity() {
    const state = this.state;
    return { sessionId: state.sessionId, tick: String(state.tick),
      scientificRevision: String(state.scientificRevision), configRevision: "0",
      controlRevision: String(state.controlRevision), publicationRevision: String(state.publicationRevision) };
  }
  frame() {
    return {
      identity: this.identity(),
      snapshot: { tick: this.state.tick, epoch: String(Math.floor(this.state.tick / 10000)),
        world: { width: 100, height: 100 }, agents: [],
        summary: { agentCount: 2, averageEnergy: this.state.energy, averageHealth: this.state.health } },
      playback: { paused: this.state.speed === 0 },
      pauseRules: this.state.rules,
      autoPauseReason: this.state.pauseReason,
      environment: { width: 1, height: 1, cells: [{ elevation: 0 }] },
      creatureCues: this.cuesEnabled
        ? {
          signals: Uint8Array.of(15, 31, 0, 0, 12, 35, 64, 128, 191, 255, 91),
          paint: Uint8Array.of(122, 151, 163, 159, 208, 232),
          daylight: .75, ambient: .8875, events: [],
        }
        : undefined,
    };
  }
  canvasFrame() { return this.frame(); }
  ownerStatus() {
    return { identity: this.identity(), paused: this.state.speed === 0, health: "healthy", lifecycle: "running" };
  }
  brainFamilies() { return ["MLP"]; }
  terrainSceneKey() { return "fixture"; }
  setCreatureCuesEnabled(enabled) { this.cuesEnabled = enabled; }
  automaticTickPeriodMs() { return 100; }
  maxAutomaticStepsPerDrive() { return 1; }
  setSpeed(value) {
    this.calls.setSpeed++;
    if (value > 0) this.state.pauseReason = null;
    this.state.speed = value;
    this.state.controlRevision++;
    this.state.publicationRevision++;
  }
  setPauseRules(rules) {
    this.state.rules = structuredClone(rules);
    this.state.controlRevision++;
    this.state.publicationRevision++;
  }
  driveBounded() { return { scientific_steps: 0, snapshots_published: 0 }; }
  checkpoint() {
    this.calls.checkpoint++;
    return new TextEncoder().encode(JSON.stringify(this.state));
  }
  tick(steps) {
    this.calls.tick++;
    // Deliberately simple fixture effects. Science belongs to the WASM tests.
    for (const action of this.actions) {
      if (action.kind === "bloom") this.state.energy += action.amount;
    }
    this.actions = [];
    this.state.tick += steps;
    this.state.scientificRevision += steps;
    this.state.publicationRevision += steps;
  }
  reset() {
    this.calls.reset++;
    this.state.tick = 0;
    this.state.scientificRevision++;
    this.state.publicationRevision++;
  }
  intervene(request) {
    this.actions.push(structuredClone(request.intervention));
    this.state.controlRevision++;
    this.state.publicationRevision++;
    const identity = this.identity();
    const sequence = ++this.sequence;
    return { schema: "scriptbots.browser-intervention-receipt.v1",
      commandId: sequence.toString(16).padStart(32, "0"), admissionSequence: String(sequence),
      applicationState: "applied", journalState: "committed_volatile",
      applicationBoundary: { tick: identity.tick, controlRevision: identity.controlRevision,
        scientificRevision: identity.scientificRevision, configRevision: identity.configRevision },
      source: { ...identity, epoch: this.frame().snapshot.epoch, paused: true },
      message: null, messageTruncated: false, ownerError: null };
  }
  interventionHistory(_session, _epoch, afterSeq) {
    return { schema: "scriptbots.browser-intervention-history.v1",
      source: { ...this.identity(), epoch: this.frame().snapshot.epoch, paused: this.state.speed === 0 },
      closed: false, hasMore: false, afterSeq, earliestRetained: "1", latestSeq: "0",
      nextAfterSeq: "0", gap: null, records: [] };
  }
  free() { this.freed = true; }
}

async function createSimulationHarness() {
  const owners = [];
  const messages = [];
  const context = environment({
    postMessage: (data, transfer = []) => messages.push(structuredClone(data, { transfer })),
  });
  await loadModule("web/simulation.worker.mjs", context, {
    [new URL("web/assets/wasm/scriptbots_web.js", root).href]: {
      default: async () => {},
      default_config: () => ({}),
      checkpoint_byte_limit: () => 1024 * 1024,
      restore_checkpoint: (bytes) => {
        const owner = new OwnerFixture(JSON.parse(new TextDecoder().decode(bytes)));
        owners.push(owner);
        return owner;
      },
      init_sim: () => {
        const owner = new OwnerFixture({ sessionId: String(18446744073709551617n + BigInt(owners.length)) });
        owners.push(owner);
        return owner;
      },
    },
    [new URL("web/assets/meadow.mjs", root).href]: {
      defaultScenario: "meadow", scenarios: { meadow: { label: "Meadow", seed: 42, config: {} } },
    },
    // The site builder generates the catalog. This harness starts from a fresh scenario.
    [new URL("web/assets/presets/catalog.mjs", root).href]: {
      startupPreset: { id: "fixture-startup", name: "Fixture startup", seed: 42 },
    },
  });
  const send = (data) => context.onmessage({ data: structuredClone(data) });
  send({ type: "init" });
  await flush();
  const frame = messages.find((message) => message.type === "frame");
  assert.ok(frame, "The real worker must finish booting and publish a frame");
  let nextRequest = 0;
  return {
    context, messages, owners, frame, send,
    async request(action, data = {}, worldId = 1) {
      const id = ++nextRequest;
      send({ type: "request", id, worldId, action, ...data });
      const reply = messages.findLast((message) => message.type === "reply" && message.id === id);
      assert.ok(reply, "The real worker must reply to the request");
      if (reply.error) throw new Error(reply.error);
      return reply;
    },
  };
}

class ElementFixture {
  constructor(value = "") {
    this.value = value;
    this.hidden = false;
    this.disabled = false;
    this.dataset = {};
    this.children = [];
    this.textContent = "";
    this.attributes = {};
    this.events = new Map();
    this.files = [];
    this.clicks = 0;
  }
  get valueAsNumber() { return this.value === "" ? NaN : Number(this.value); }
  reportValidity() {
    const value = this.valueAsNumber;
    return Number.isFinite(value) && (this.min == null || value >= Number(this.min))
      && (this.max == null || value <= Number(this.max));
  }
  addEventListener(type, callback) {
    if (!this.events.has(type)) this.events.set(type, []);
    this.events.get(type).push(callback);
  }
  emit(type) {
    for (const callback of this.events.get(type) ?? []) callback({ preventDefault() {} });
  }
  click() { this.clicks++; this.emit("click"); }
  remove() {}
  setAttribute(name, value) { this.attributes[name] = String(value); }
  setCustomValidity(message) { this.validationMessage = message; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

async function createLabHarness(delayTicks = 0, selection = () => null) {
  const simulation = await createSimulationHarness();
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, new ElementFixture());
    return elements.get(id);
  };
  const defaults = { "intervention-kind": "bloom", "effect-region": "all", "effect-strength": "0.2",
    "effect-scorch": "0.5", "effect-duration": "10", "effect-radius": "20", "study-ticks": "6",
    "study-delay": String(delayTicks), "study-cursor": "0" };
  for (const [id, value] of Object.entries(defaults)) element(id).value = value;
  element("study-ticks").min = "1";
  element("study-ticks").max = "512";
  element("study-delay").min = "0";
  element("study-delay").max = "5";
  element("study-result").hidden = true;
  const listeners = new Map();
  const posted = [];
  const metadata = [];
  const emitted = [];
  const restored = [];
  const emit = (data) => {
    emitted.push(structuredClone(data));
    for (const callback of listeners.get("message") ?? []) callback({ data: structuredClone(data) });
  };
  const studyContext = environment({ postMessage: emit });
  await loadModule("web/study.worker.mjs", studyContext, {
    [new URL("web/assets/wasm/scriptbots_web.js", root).href]: {
      default: async () => {},
      checkpoint_byte_limit: () => 1024 * 1024,
      world_checkpoint_byte_limit: () => 1024 * 1024,
      import_world_checkpoint: () => assert.fail("Lab comparisons restore a browser continuation"),
      restore_checkpoint: (bytes) => {
        const owner = new OwnerFixture(JSON.parse(new TextDecoder().decode(bytes)));
        restored.push(owner);
        return owner;
      },
    },
  });
  const worker = {
    addEventListener(type, callback) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(callback);
    },
    postMessage(data, transfer = []) {
      const message = structuredClone(data, { transfer });
      if (message.type === "study-limit") {
        metadata.push(message);
        void studyContext.onmessage({ data: message });
      } else posted.push(message);
    },
  };
  const downloads = [];
  const objectUrls = new Map();
  let nextUrl = 0;
  simulation.context.URL = class extends URL {
    static createObjectURL(blob) {
      assert.ok(blob instanceof Blob);
      const url = "blob:study-fixture-" + ++nextUrl;
      objectUrls.set(url, blob);
      return url;
    }
    static revokeObjectURL(url) { objectUrls.delete(url); }
  };
  simulation.context.document = {
    getElementById: element,
    body: new ElementFixture(),
    createElement: (tag) => {
      const node = new ElementFixture();
      if (tag === "a") node.click = () => {
        const file = objectUrls.get(node.href);
        assert.ok(file, "A download must refer to the controller's actual Blob");
        downloads.push({ name: node.download, file });
      };
      return node;
    },
  };
  const { labExperiments } = await loadModule("web/lib/lab-experiments.mjs", simulation.context);
  const protocol = await loadModule("crates/scriptbots-web/web/local-study.js", simulation.context);
  const requests = [];
  let liveAvailable = true;
  let worldId = simulation.frame.world.id;
  const api = labExperiments(async (action, data) => {
    requests.push({ action, data: structuredClone(data) });
    if (!liveAvailable) throw new Error("The live owner is unavailable in this test");
    return simulation.request(action, data, worldId);
  }, worker, selection);
  api.frame(simulation.frame);
  api.enable(true);
  await studyContext.onmessage({ data: { type: "init" } });
  await flush();
  assert.equal(element("run-study").disabled, false);
  return {
    simulation, api, element, requests, posted, restored, metadata, emitted, downloads, protocol,
    emitStudy: emit,
    failLiveRequests() { liveAvailable = false; },
    observeFrame(next) { worldId = next.world.id; api.frame(next); },
    chooseFile(id, file) { element(id).files = [file]; element(id).emit("change"); },
    async runStudy(index = 0) {
      assert.ok(posted[index], "The public Lab must dispatch the captured job");
      await studyContext.onmessage({ data: posted[index] });
      await flush();
    },
  };
}

for (const delayTicks of [0, 3]) {
  test("public Lab captures, runs and displays a comparison at delay " + delayTicks, async () => {
    const harness = await createLabHarness(delayTicks);
    const { element, simulation, api } = harness;
    const live = simulation.owners[0];
    const before = structuredClone(live.state);
    element("run-study").emit("click");
    await waitFor(() => harness.posted.length === 1, "Capture and checksum must finish before dispatch");
    const capture = harness.requests.find((request) => request.action === "captureStudy");
    assert.deepEqual(capture.data, { ticks: 6,
      schedule: [{ delayTicks, action: { kind: "bloom", region: { shape: "all" }, amount: 0.2 } }] });
    assert.equal(harness.posted.length, 1);
    const job = harness.posted[0].job;
    assert.deepEqual(job.schedule, capture.data.schedule);
    assert.equal(job.source.sessionId, before.sessionId);
    assert.equal(job.source.tick, "7");
    assert.ok(job.bytes instanceof Uint8Array && job.bytes.byteLength > 0);
    // Editing the draft while the captured job runs must not relabel its result.
    element("intervention-kind").value = "meteor";
    element("study-delay").value = "5";
    await harness.runStudy();
    assert.equal(element("study-status").textContent, "Both arms reached the requested endpoint.");
    assert.equal(element("study-result").hidden, false);
    assert.match(element("study-source").textContent, new RegExp("bloom at delay " + delayTicks));
    assert.match(element("study-source").textContent, /viewing tick 13/);
    assert.equal(element("study-measures").children.length, 3);
    assert.equal(element("study-measures").children[1].children[3].dataset.delta, "higher");
    element("study-cursor").value = "0";
    element("study-cursor").emit("input");
    assert.match(element("study-source").textContent, /viewing tick 7/);
    assert.equal(element("study-measures").children[1].children[3].dataset.delta, "");
    assert.equal(element("study-cursor").attributes["aria-valuetext"], element("study-source").textContent);
    assert.deepEqual(live.state, before, "A comparison must not advance or intervene in the live owner");
    assert.equal(live.calls.checkpoint, 1);
    assert.equal(live.calls.tick, 0);
    assert.equal(live.freed, false);
    assert.equal(harness.restored.length, 2);
    assert.ok(harness.restored.every((owner) => owner.freed));
    assert.equal(element("run-study").disabled, false);
    api.enable(false);
  });
}


test("the public Lab shows endpoint hashes and explains missing coverage only at the observed tick", async () => {
  const h = await createLabHarness();
  h.element("run-study").emit("click");
  await waitFor(() => h.posted.length === 1, "The live study must reach its worker slot");
  const { id, job } = h.posted[0];
  let restores = 0;
  const result = h.protocol.runLocalStudy(job, bytes => {
    const owner = new OwnerFixture(JSON.parse(new TextDecoder().decode(bytes)));
    const control = restores++ === 0;
    owner.scientificDigest = () => {
      if (!control) throw new Error("Unsettled observation");
      return { schema: "scriptbots.world-digest.v1.6", algorithm: "fnv1a64-v0", tick: owner.state.tick,
        overall: "1234567890abcdef", evaluator_state_covered: false, factory_state_covered: true };
    };
    return owner;
  });
  h.emitStudy({ id, result });
  const table = h.element("study-measures");
  assert.deepEqual(table.children.at(-1).children.map(cell => cell.textContent), [
    "Terminal scientific digest", "1234567890abcdef (excludes some evaluator state)", "Unavailable: Unsettled observation", "unavailable",
  ]);
  h.element("study-cursor").value = "0";
  h.element("study-cursor").emit("input");
  assert.equal(table.children.length, 3);
});

async function prepareStudyFixture(harness, { state = {}, ticks = 6, schedule = [
  { delayTicks: 3, action: { kind: "bloom", region: { shape: "all" }, amount: 0.2 } },
] } = {}) {
  const owner = new OwnerFixture(state);
  return harness.protocol.createLocalStudyFile({
    bytes: owner.checkpoint(), source: { ...owner.identity(), epoch: owner.frame().snapshot.epoch },
    ticks, schedule,
  }, 1024 * 1024);
}

async function openStudyFile(harness, file) {
  harness.chooseFile("study-file", file);
  await waitFor(() => !harness.element("reproduce-study").disabled, "The verified source must become repeatable");
}


function studyPlanControl(harness, index, action) {
  const row = harness.element("study-plan").children[index];
  assert.ok(row, "The scheduled intervention row must exist");
  const control = row.children[1].children.find((button) => button.dataset.planAction === action);
  assert.ok(control, "The plan must expose its " + action + " control");
  return control;
}

test("an authored plan freezes selected regions and preserves tied order despite an invalid later draft", async () => {
  let selected = "17";
  const harness = await createLabHarness(1, () => selected);
  const { element } = harness;
  const frame = harness.simulation.frame;
  harness.observeFrame({ ...frame, snapshot: { ...frame.snapshot, agents: [
    { uid: "17", position: [12, 34] }, { uid: "23", position: [80, 20] },
  ] } });
  element("effect-region").value = "selected";
  element("effect-region").emit("change");
  element("effect-radius").value = "8";
  element("add-study-action").emit("click");
  const first = { delayTicks: 1, action: {
    kind: "bloom", region: { shape: "disc", x: 12, y: 34, radius: 8 }, amount: 0.2,
  } };
  selected = "23";
  harness.api.selection();
  element("effect-radius").value = "9";
  element("effect-strength").value = "0.4";
  element("add-study-action").emit("click");
  const second = { delayTicks: 1, action: {
    kind: "bloom", region: { shape: "disc", x: 80, y: 20, radius: 9 }, amount: 0.4,
  } };
  element("effect-region").value = "all";
  element("effect-region").emit("change");
  element("study-delay").value = "4";
  element("study-delay").emit("input");
  element("add-study-action").emit("click");
  assert.equal(element("study-plan").children.length, 3);
  assert.equal(studyPlanControl(harness, 1, "down").disabled, true,
    "An action cannot move across a different scientific delay");
  assert.equal(studyPlanControl(harness, 2, "up").disabled, true);
  studyPlanControl(harness, 0, "down").emit("click");
  studyPlanControl(harness, 1, "up").emit("click");
  studyPlanControl(harness, 1, "up").emit("click");
  studyPlanControl(harness, 2, "remove").emit("click");
  assert.equal(element("study-plan").children.length, 2);

  // Every draft-only value is now unusable; Run must consult only the frozen plan.
  selected = "missing";
  element("effect-region").value = "selected";
  element("effect-region").emit("change");
  element("effect-strength").value = "not a number";
  element("effect-strength").emit("input");
  element("study-delay").value = "99";
  element("study-delay").emit("input");
  harness.api.selection();
  assert.equal(element("run-study").disabled, false);
  element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "A valid frozen plan must ignore the invalid current draft");
  const expected = [second, first];
  const capture = harness.requests.find(({ action }) => action === "captureStudy");
  assert.deepEqual(capture.data, { ticks: 6, schedule: expected });
  assert.deepEqual(harness.posted[0].job.schedule, expected);
  assert.equal(element("add-study-action").disabled, true);
  assert.equal(element("clear-study-plan").disabled, true);
  assert.equal(studyPlanControl(harness, 0, "remove").disabled, true);
  await harness.runStudy();
  assert.equal(element("study-status").textContent, "Both arms reached the requested endpoint.");
  element("save-study").emit("click");
  const decoded = await harness.protocol.readLocalStudyFile(harness.downloads[0].file, 1024 * 1024);
  assert.deepEqual(structuredClone(decoded.job.schedule), expected);
  assert.equal(harness.simulation.owners[0].calls.tick, 0);
  assert.equal(harness.restored.length, 2);
  assert.ok(harness.restored.every((owner) => owner.freed));
  harness.api.enable(false);
});

test("plan authoring refuses reversed delays and over-capacity additions and validates the horizon before capture", async () => {
  const harness = await createLabHarness(3);
  const { element } = harness;
  element("add-study-action").emit("click");
  element("study-delay").value = "2";
  element("study-delay").emit("input");
  element("add-study-action").emit("click");
  assert.equal(element("study-plan").children.length, 1);
  assert.match(element("study-plan-status").textContent, /^Plan unchanged: .*nondecreasing delay order/);
  element("study-delay").value = "3";
  element("study-delay").emit("input");
  for (let index = 1; index < 16; index++) element("add-study-action").emit("click");
  assert.equal(element("study-plan").children.length, 16);
  assert.equal(element("add-study-action").disabled, true);
  assert.match(element("study-plan-status").textContent, /^16 of 16 interventions\./);
  element("add-study-action").emit("click");
  assert.equal(element("study-plan").children.length, 16);

  element("study-ticks").value = "3";
  element("study-ticks").emit("input");
  assert.equal(element("run-study").disabled, true);
  assert.match(element("study-plan-status").textContent, /^Cannot run this plan:/);
  assert.equal(element("clear-study-plan").disabled, false);
  assert.equal(studyPlanControl(harness, 15, "remove").disabled, false);
  element("run-study").emit("click");
  await flush();
  assert.equal(harness.requests.some(({ action }) => action === "captureStudy"), false);
  assert.equal(harness.posted.length, 0);
  assert.equal(harness.simulation.owners[0].calls.checkpoint, 0);
  studyPlanControl(harness, 15, "remove").emit("click");
  assert.equal(element("study-plan").children.length, 15);
  element("clear-study-plan").emit("click");
  assert.equal(element("study-plan").children.length, 0);
  assert.equal(element("study-plan-status").textContent,
    "No ordered plan. Compare uses the current draft action and delay.");
  element("study-delay").value = "99";
  element("study-delay").emit("input");
  element("run-study").emit("click");
  await flush();
  assert.equal(harness.requests.some(({ action }) => action === "captureStudy"), false,
    "With no authored plan, the current draft still requires a valid delay");
  element("study-ticks").value = "4";
  element("study-ticks").emit("input");
  element("study-delay").value = "3";
  element("study-delay").emit("input");
  element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "Clearing the plan must restore the single-draft comparison");
  const capture = harness.requests.find(({ action }) => action === "captureStudy");
  assert.deepEqual(capture.data, { ticks: 4, schedule: [
    { delayTicks: 3, action: { kind: "bloom", region: { shape: "all" }, amount: 0.2 } },
  ] });
  await harness.runStudy();
  assert.equal(element("study-status").textContent, "Both arms reached the requested endpoint.");
  harness.api.enable(false);
});

test("replacing the live world clears its authored plan without changing an imported comparison", async () => {
  const harness = await createLabHarness(1);
  harness.element("add-study-action").emit("click");
  assert.equal(harness.element("study-plan").children.length, 1);
  const saved = await prepareStudyFixture(harness, {
    state: { sessionId: "42", tick: 23, scientificRevision: 23, publicationRevision: 23 },
    ticks: 4,
    schedule: [
      { delayTicks: 2, action: { kind: "bloom", region: { shape: "all" }, amount: 0.1 } },
      { delayTicks: 2, action: { kind: "bloom", region: { shape: "all" }, amount: 0.4 } },
    ],
  });
  await openStudyFile(harness, saved.file);
  await harness.simulation.request("scenario", { scenario: "meadow" }, 1);
  harness.simulation.send({ type: "ack" });
  harness.observeFrame(harness.simulation.messages.findLast((message) => message.type === "frame"));
  await flush();
  assert.equal(harness.element("study-plan").children.length, 0);
  assert.equal(harness.element("reproduce-study").disabled, false);
  harness.api.enable(true, false);
  harness.failLiveRequests();
  const requests = harness.requests.length;
  const owner = harness.simulation.owners[1];
  const state = structuredClone(owner.state);
  const calls = { ...owner.calls };
  harness.element("study-ticks").value = "999";
  harness.element("study-ticks").emit("input");
  harness.element("reproduce-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "Saved-source reproduction must ignore the live draft and plan");
  assert.deepEqual(harness.posted[0].job, structuredClone(saved.job));
  await harness.runStudy();
  assert.match(harness.element("study-source").textContent, /viewing tick 27/);
  assert.equal(harness.element("study-status").textContent, "Both arms reached the requested endpoint.");
  assert.equal(harness.requests.length, requests);
  assert.deepEqual(owner.state, state);
  assert.deepEqual(owner.calls, calls);
  assert.equal(harness.element("study-plan").children.length, 0);
  harness.api.enable(false);
});

test("public Lab saves the exact source and repeats it independently of an unavailable or replaced live owner", async () => {
  const captured = await createLabHarness(3);
  const live = captured.simulation.owners[0];
  const before = structuredClone(live.state);
  captured.element("run-study").emit("click");
  await waitFor(() => captured.posted.length === 1, "The captured comparison must reach the worker");
  const original = structuredClone(captured.posted[0].job);
  await captured.runStudy();
  for (const id of ["save-study", "save-study-result"]) {
    assert.equal(captured.element(id).disabled, false);
    captured.element(id).emit("click");
  }
  assert.equal(captured.downloads.length, 2);
  const [source, previous] = captured.downloads;
  assert.match(source.name, /\.sbstudy$/);
  assert.match(previous.name, /\.json$/);
  const decoded = await captured.protocol.readLocalStudyFile(source.file, 1024 * 1024);
  assert.deepEqual(structuredClone(decoded.job), original);
  const reference = await captured.protocol.readLocalStudyReference(previous.file,
    { ...decoded.job, checkpoint: decoded.checkpoint });
  assert.equal(reference.control.finalTick, "13");
  assert.equal(reference.schema, "scriptbots.local-paired-study.v2",
    "The named owner fixture supplies samples, not native scientific digests");
  assert.deepEqual(live.state, before);
  assert.equal(live.calls.checkpoint, 1);
  assert.equal(live.calls.tick, 0);
  captured.api.enable(false);

  const opened = await createLabHarness();
  opened.api.enable(true, false);
  opened.failLiveRequests();
  const requestCount = opened.requests.length;
  const untouched = structuredClone(opened.simulation.owners[0].state);
  assert.equal(opened.element("run-study").disabled, true);
  assert.equal(opened.element("stage-intervention").disabled, true);
  assert.equal(opened.element("open-study").disabled, false);
  opened.element("open-study").emit("click");
  assert.equal(opened.element("study-file").clicks, 1);
  await openStudyFile(opened, source.file);
  assert.equal(opened.metadata.length, 1, "The independent worker must supply the actual codec bound");
  assert.equal(opened.posted.length, 0, "Opening verifies a file without dispatching a simulation");
  assert.equal(opened.restored.length, 0, "The codec-bound request and file check must not restore an owner");
  opened.chooseFile("study-reference", previous.file);
  await waitFor(() => !opened.element("reproduce-study").disabled, "Matching previous results must be accepted");
  assert.match(opened.element("study-reference-status").textContent, /identify this checkpoint and ordered plan/);
  opened.element("intervention-kind").value = "meteor";
  opened.element("study-ticks").value = "99";
  opened.element("study-delay").value = "5";
  opened.element("reproduce-study").emit("click");
  await waitFor(() => opened.posted.length === 1, "The imported comparison must reach the independent worker");
  assert.deepEqual(opened.posted[0].job, original, "Repeat must preserve every source byte and ordered input");
  assert.deepEqual(opened.simulation.owners[0].state, untouched);
  assert.equal(opened.simulation.owners[0].calls.checkpoint, 0);

  // Replace the live world while the saved-source comparison is in flight.
  await opened.simulation.request("scenario", { scenario: "meadow" }, 1);
  opened.simulation.send({ type: "ack" });
  const frame = opened.simulation.messages.findLast((message) => message.type === "frame");
  assert.equal(frame.world.id, 2);
  opened.observeFrame(frame);
  const replacement = opened.simulation.owners[1];
  const replacementState = structuredClone(replacement.state);
  const replacementCalls = { ...replacement.calls };
  await opened.runStudy();
  assert.equal(opened.element("study-result").hidden, false);
  assert.match(opened.element("study-source").textContent, /bloom at delay 3.*viewing tick 13/);
  assert.match(opened.element("study-status").textContent, /All \d+ sampled measurements match.*both arms/);
  assert.match(opened.element("study-status").textContent, /control unavailable, treatment unavailable/);
  assert.deepEqual(replacement.state, replacementState);
  assert.deepEqual(replacement.calls, replacementCalls);
  assert.equal(opened.requests.length, requestCount, "Import, reference and repeat must never request the live owner");
  assert.equal(opened.restored.length, 2);
  assert.ok(opened.restored.every((owner) => owner.freed));
  assert.equal(opened.element("run-study").disabled, true);
  assert.equal(opened.element("stage-intervention").disabled, true);
  opened.element("save-study").emit("click");
  assert.deepEqual(new Uint8Array(await opened.downloads[0].file.arrayBuffer()),
    new Uint8Array(await source.file.arrayBuffer()), "Re-export must retain the original canonical source");
  opened.api.enable(false);
});

test("public Lab refuses corrupt and over-bound files before restoration and clears an older repeat source", async () => {
  const harness = await createLabHarness();
  harness.api.enable(true, false);
  harness.failLiveRequests();
  const requestCount = harness.requests.length;
  const live = harness.simulation.owners[0];
  const before = structuredClone(live.state);
  const prepared = await prepareStudyFixture(harness);
  await openStudyFile(harness, prepared.file);
  const bytes = new Uint8Array(await prepared.file.arrayBuffer());
  const corrupted = (offset) => {
    const copy = bytes.slice();
    copy[offset] ^= 1;
    return new Blob([copy]);
  };
  class UnreadableOversizedBlob extends Blob {
    slice() { throw new Error("An over-bound file must be refused before its first read"); }
  }
  for (const [file, expected] of [
    [corrupted(0), /Unsupported study file version/],
    [corrupted(12), /Study metadata checksum does not match/],
    [corrupted(bytes.length - 1), /Study checkpoint checksum does not match/],
    [new UnreadableOversizedBlob([new Uint8Array(2 * 1024 * 1024)]), /exceeds the bounded continuation size/],
  ]) {
    harness.chooseFile("study-file", file);
    await waitFor(() => harness.element("study-file-status").textContent.startsWith("Saved comparison refused:"),
      "A refused file must finish verification and show its reason");
    assert.match(harness.element("study-file-status").textContent, expected);
    assert.equal(harness.element("reproduce-study").disabled, true);
    harness.element("reproduce-study").emit("click");
    await flush();
    assert.equal(harness.posted.length, 0, "Refusal must not leave the previously selected source repeatable");
  }
  assert.equal(harness.metadata.length, 1, "The checked codec bound should be cached");
  assert.equal(harness.restored.length, 0);
  assert.equal(harness.requests.length, requestCount);
  assert.deepEqual(live.state, before);
  assert.equal(live.calls.checkpoint, 0);
  assert.equal(live.calls.tick, 0);
  harness.api.enable(false);
});

test("public Lab blocks a result from another checkpoint until its reference is explicitly cleared", async () => {
  const harness = await createLabHarness();
  harness.api.enable(true, false);
  harness.failLiveRequests();
  const prepared = await prepareStudyFixture(harness);
  await openStudyFile(harness, prepared.file);
  harness.element("reproduce-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "The saved source must dispatch before collecting its result");
  await harness.runStudy();
  harness.element("save-study-result").emit("click");
  assert.equal(harness.downloads.length, 1);
  const wrong = JSON.parse(await harness.downloads[0].file.text());
  wrong.checkpoint.sha256 = (wrong.checkpoint.sha256[0] === "0" ? "1" : "0") + wrong.checkpoint.sha256.slice(1);
  harness.chooseFile("study-reference", new Blob([JSON.stringify(wrong)], { type: "application/json" }));
  await waitFor(() => harness.element("study-reference-status").textContent.startsWith("Previous results refused:"),
    "A mismatched checkpoint reference must be visibly refused");
  assert.match(harness.element("study-reference-status").textContent, /does not identify the selected checkpoint bytes/);
  assert.equal(harness.element("reproduce-study").disabled, true);
  harness.element("reproduce-study").emit("click");
  await flush();
  assert.equal(harness.posted.length, 1);
  assert.equal(harness.restored.length, 2);
  assert.equal(harness.element("clear-study-reference").disabled, false);
  harness.element("clear-study-reference").emit("click");
  assert.equal(harness.element("reproduce-study").disabled, false);
  harness.element("reproduce-study").emit("click");
  await waitFor(() => harness.posted.length === 2, "Clearing the refused reference must permit a fresh comparison");
  assert.deepEqual(harness.posted[1].job, structuredClone(prepared.job));
  await harness.runStudy(1);
  assert.equal(harness.element("study-status").textContent, "Both arms reached the requested endpoint.");
  assert.ok(harness.restored.every((owner) => owner.freed));
  assert.equal(harness.requests.some(({ action }) => action === "captureStudy"), false);
  harness.api.enable(false);
});

test("public Lab drains a cancelled worker slot and ignores stale or unrelated replies", async () => {
  const harness = await createLabHarness(3);
  const live = harness.simulation.owners[0];
  const before = structuredClone(live.state);
  harness.element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "The comparison must dispatch before cancellation");
  const originalId = harness.posted[0].id;
  harness.element("cancel-study").emit("click");
  const cancelling = "Cancelling… waiting for the comparison worker to finish.";
  assert.equal(harness.element("study-status").textContent, cancelling);
  assert.equal(harness.element("run-study").disabled, true);
  assert.equal(harness.element("open-study").disabled, true);
  harness.element("run-study").emit("click");
  for (const reply of [
    { id: originalId + 100, error: "An unrelated job failed" },
    { id: originalId, checkpointLimit: 1024 * 1024 },
    { reviewId: originalId, result: {} },
    { id: originalId, progress: { arm: "control", done: 1, total: 6 } },
  ]) harness.emitStudy(reply);
  assert.equal(harness.element("study-status").textContent, cancelling);
  assert.equal(harness.posted.length, 1);
  assert.equal(live.calls.checkpoint, 1, "A cancelled but occupied worker must not accept another capture");
  await harness.runStudy();
  const oldTerminal = harness.emitted.findLast((reply) => reply.id === originalId && reply.result);
  assert.ok(oldTerminal);
  assert.equal(harness.element("study-result").hidden, true);
  assert.equal(harness.element("study-status").textContent, "Comparison cancelled.");
  assert.equal(harness.element("run-study").disabled, false);

  harness.element("study-ticks").value = "4";
  harness.element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 2, "The worker slot should reopen only after the old terminal reply");
  const running = harness.element("study-status").textContent;
  harness.emitStudy(oldTerminal);
  harness.emitStudy({ id: originalId, error: "A late failure must not cancel the next study" });
  harness.emitStudy({ id: harness.posted[1].id, checkpointLimit: 1024 * 1024 });
  assert.equal(harness.element("study-status").textContent, running);
  assert.equal(harness.element("study-result").hidden, true);
  assert.equal(harness.element("run-study").disabled, true);
  await harness.runStudy(1);
  assert.match(harness.element("study-source").textContent, /viewing tick 11/);
  assert.equal(harness.element("study-status").textContent, "Both arms reached the requested endpoint.");
  assert.deepEqual(live.state, before);
  assert.equal(live.calls.tick, 0);
  assert.equal(harness.restored.length, 4);
  assert.ok(harness.restored.every((owner) => owner.freed));
  harness.api.enable(false);
});

test("a cancelled file read cannot replace a newer saved source or reorder tied interventions", async () => {
  const harness = await createLabHarness();
  harness.api.enable(true, false);
  harness.failLiveRequests();
  const requestCount = harness.requests.length;
  const first = await prepareStudyFixture(harness);
  const second = await prepareStudyFixture(harness, {
    state: { sessionId: "42", tick: 23, scientificRevision: 23, publicationRevision: 23 },
    ticks: 4,
    schedule: [
      { delayTicks: 2, action: { kind: "bloom", region: { shape: "all" }, amount: 0.1 } },
      { delayTicks: 2, action: { kind: "bloom", region: { shape: "all" }, amount: 0.4 } },
    ],
  });
  let releaseRead;
  let finishRead;
  let reading = false;
  const released = new Promise((resolve) => { releaseRead = resolve; });
  const finished = new Promise((resolve) => { finishRead = resolve; });
  class DelayedHeaderBlob extends Blob {
    slice(start, end, type) {
      const part = super.slice(start, end, type);
      if (start !== 0) return part;
      return new class extends Blob {
        async arrayBuffer() {
          reading = true;
          await released;
          try { return await super.arrayBuffer(); }
          finally { finishRead(); }
        }
      }([part]);
    }
  }
  harness.chooseFile("study-file", new DelayedHeaderBlob([first.file]));
  await waitFor(() => reading, "The first file must be waiting inside the real codec's header read");
  harness.element("cancel-study").emit("click");
  assert.equal(harness.element("open-study").disabled, false, "Cancellation before dispatch releases the slot immediately");
  assert.equal(harness.element("reproduce-study").disabled, true);
  await openStudyFile(harness, second.file);
  const selected = harness.element("study-file-status").textContent;
  releaseRead();
  await finished;
  await flush();
  assert.equal(harness.element("study-file-status").textContent, selected);
  assert.equal(harness.element("reproduce-study").disabled, false);
  assert.equal(harness.restored.length, 0);
  harness.element("reproduce-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "Only the newer verified source may dispatch");
  assert.deepEqual(harness.posted[0].job, structuredClone(second.job));
  await harness.runStudy();
  assert.match(harness.element("study-source").textContent, /viewing tick 27/);
  assert.equal(harness.element("study-status").textContent, "Both arms reached the requested endpoint.");
  assert.equal(harness.requests.length, requestCount);
  assert.equal(harness.restored.length, 2);
  assert.ok(harness.restored.every((owner) => owner.freed));
  harness.api.enable(false);
});

test("public capture rejects malformed, obsolete and out-of-horizon schedules before checkpointing", async () => {
  const harness = await createSimulationHarness();
  const action = { kind: "bloom", region: { shape: "all" }, amount: 0.2 };
  const owner = harness.owners[0];
  const before = structuredClone(owner.state);
  for (const request of [
    { ticks: 6, schedule: [] },
    { ticks: 6, schedule: [{ delayTicks: 6, action }] },
    { ticks: 6, schedule: [{ delayTicks: 0.5, action }] },
    { ticks: 513, schedule: [{ delayTicks: 0, action }] },
    { ticks: 6, intervention: action, delay: 0 },
  ]) {
    await assert.rejects(harness.request("captureStudy", request), /scheduled interventions|delay|horizon/i);
  }
  assert.equal(owner.calls.checkpoint, 0);
  assert.deepEqual(owner.state, before);
  harness.send({ type: "speed", value: 1, worldId: 1 });
  await assert.rejects(harness.request("captureStudy", { ticks: 6, schedule: [{ delayTicks: 0, action }] }), /Pause/);
  assert.equal(owner.calls.checkpoint, 0);
});

test("a completed comparison from a previous world cannot replace the current Lab", async () => {
  const harness = await createLabHarness(3);
  harness.element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "The comparison must be dispatched before replacing its world");
  assert.equal(harness.posted.length, 1);
  harness.api.frame({ ...harness.simulation.frame, world: { ...harness.simulation.frame.world, id: 2 } });
  await harness.runStudy();
  assert.equal(harness.element("study-result").hidden, true);
  assert.equal(harness.element("study-status").textContent, "The comparison belonged to the previous world.");
  assert.equal(harness.element("run-study").disabled, false);
  harness.api.enable(false);
});

test("field controls reject previous and missing world identities without stopping the replacement", async () => {
  const harness = await createSimulationHarness();
  const opened = await harness.request("scenario", { scenario: "meadow" }, 1);
  assert.equal(opened.worldId, 2);
  assert.equal(harness.owners.length, 2);
  const owner = harness.owners[1];
  const before = structuredClone(owner.state);
  const calls = { ...owner.calls };
  const commands = [
    { type: "speed", value: 4 },
    { type: "step" },
    { type: "reset" },
    { type: "fast-forward", enabled: true, speed: 1 },
  ];
  for (const worldId of [1, undefined]) {
    for (const command of commands) {
      harness.send({ ...command, worldId });
      assert.deepEqual(owner.state, before, command.type + " changed an unseen owner");
      assert.deepEqual(owner.calls, calls, command.type + " reached the replacement owner");
      assert.equal(harness.messages.at(-1).type, "notice");
      assert.match(harness.messages.at(-1).message, /world/i);
    }
  }
  assert.deepEqual(harness.messages.filter(({ type }) => type === "frame").map(({ world }) => world.id), [1]);
  assert.equal(harness.messages.some(({ type }) => type === "error"), false);
  harness.send({ type: "ack" });
  harness.send({ type: "speed", value: 1, worldId: 2 });
  assert.equal(owner.state.speed, 1);
  assert.equal(owner.calls.setSpeed, calls.setSpeed + 1);
  assert.equal(harness.messages.filter(({ type }) => type === "frame").at(-1).world.id, 2);
  harness.send({ type: "step", worldId: 2 });
  assert.equal(owner.state.tick, before.tick + 1);
  assert.equal(owner.calls.tick, calls.tick + 1);
  harness.send({ type: "fast-forward", enabled: true, speed: 1, worldId: 2 });
  assert.equal(owner.state.speed, 32);
  harness.send({ type: "reset", worldId: 2 });
  assert.equal(owner.calls.reset, calls.reset + 1);
  assert.equal(owner.state.tick, 0);
  assert.equal(harness.messages.some(({ type }) => type === "error"), false);
});

test("pause-rule edits and the observed reason travel through the owning world", async () => {
  const { request, owners, messages, send } = await createSimulationHarness();
  const rules = { auto_pause_on_spike_hit: true, auto_pause_age_above: null, auto_pause_population_below: 0 };
  const owner = owners[0];
  owner.state.pauseReason = "Tick 7: 2 spike hits";
  send({ type: "ack" });
  await assert.rejects(request("pauseRules", { rules }, 2), /previous world/);
  assert.equal(owner.state.rules, undefined);
  await request("pauseRules", { rules });
  const frame = messages.findLast(({ type }) => type === "frame");
  assert.deepEqual(frame.pauseRules, rules);
  assert.equal(frame.autoPauseReason, owner.state.pauseReason);
  assert.equal(owner.state.tick, 7);
  send({ type: "speed", value: 4, adjustOnly: true, worldId: 1 });
  assert.equal(owner.state.speed, 0);
  send({ type: "speed", value: 4, worldId: 1 });
  assert.equal(owner.state.speed, 4);
});

test("restoring a paused continuation preserves its stop reason until an explicit playback command", async () => {
  const harness = await createSimulationHarness();
  const original = harness.owners[0];
  original.state.rules = { auto_pause_on_spike_hit: false, auto_pause_age_above: null,
    auto_pause_population_below: 3 };
  original.state.pauseReason = "Tick 7: population 2 at or below 3";
  const saved = original.checkpoint();
  const restored = await harness.request("restore", { bytes: saved.buffer, scientific: false });
  const owner = harness.owners.at(-1);
  assert.equal(owner.calls.setSpeed, 0, "opening a paused file must not acknowledge its stop");
  assert.equal(owner.calls.tick, 0);
  assert.equal(owner.state.speed, 0);
  assert.equal(owner.state.controlRevision, original.state.controlRevision);
  assert.equal(owner.state.publicationRevision, original.state.publicationRevision);
  assert.deepEqual(owner.state.rules, original.state.rules);
  harness.send({ type: "ack" });
  assert.equal(harness.messages.findLast(({ type }) => type === "frame").autoPauseReason,
    original.state.pauseReason);
  harness.send({ type: "speed", value: 1, worldId: restored.worldId });
  assert.equal(owner.state.pauseReason, null);
  assert.equal(owner.state.speed, 1);
  assert.equal(owner.calls.tick, 0, "Run must not impersonate Step");
  harness.send({ type: "step", worldId: restored.worldId });
  assert.equal(owner.state.speed, 0);
  assert.equal(owner.state.tick, 8);
  assert.equal(owner.calls.tick, 1);
  assert.equal(harness.messages.some(({ type }) => type === "error"), false);
});

test("restoring a running continuation pauses it before publishing without advancing science", async () => {
  const harness = await createSimulationHarness();
  const original = harness.owners[0];
  original.state.speed = 4;
  const saved = original.checkpoint();
  await harness.request("restore", { bytes: saved.buffer, scientific: false });
  const owner = harness.owners.at(-1);
  assert.equal(owner.calls.setSpeed, 1, "a running continuation must still be paused");
  assert.equal(owner.state.speed, 0);
  assert.equal(owner.state.tick, 7);
  assert.equal(owner.calls.tick, 0);
  harness.send({ type: "ack" });
  assert.equal(harness.messages.findLast(({ type }) => type === "frame").playback.paused, true);
  assert.equal(harness.messages.some(({ type }) => type === "error"), false);
});

test("field frames transfer creature signals and paint and restore them after fast-forward", async () => {
  const { frame, messages, owners, send } = await createSimulationHarness();
  assert.deepEqual(frame.creatureCues.signals, Uint8Array.of(15, 31, 0, 0, 12, 35, 64, 128, 191, 255, 91));
  assert.deepEqual(frame.creatureCues.paint, Uint8Array.of(122, 151, 163, 159, 208, 232));
  send({ type: "ack" });
  send({ type: "fast-forward", enabled: true, speed: 1, worldId: 1 });
  assert.equal(owners[0].cuesEnabled, false);
  assert.equal(messages.findLast(({ type }) => type === "frame").creatureCues, undefined);
  send({ type: "ack" });
  send({ type: "reset", worldId: 1 });
  assert.equal(owners[0].cuesEnabled, false);
  send({ type: "ack" });
  send({ type: "fast-forward", enabled: false, speed: 1, worldId: 2 });
  assert.equal(owners[0].cuesEnabled, true);
  assert.deepEqual(messages.findLast(({ type }) => type === "frame").creatureCues, frame.creatureCues);
  assert.equal(messages.some(({ type }) => type === "error"), false);
});

// HostSessionId and the native REST session header are u64, independently of
// the wider identity slot accepted by the generic presentation frame tracker.
const NATIVE_SESSION = "18446744073709551615";
const NATIVE_ENDPOINT = "wss://native.example/lab/api/ws/stream";
const nativeHash = (value) => createHash("sha256").update(value).digest("hex");

// Explicit protocol observations, not native simulation output. The real public
// adapter, RemoteStreamClient, catalog validators, checksums and report/CSV
// parsers all execute; only network transport and the WASM decoder are fixtures.
function nativeStudyFixture() {
  const worldDigest = (letter) => letter.repeat(16);
  const sourceBytes = new Uint8Array(128).fill(7);
  const checkpoint = { checkpoint_id: "ckpt-browser-source", tick: 10, agent_count: 3,
    byte_size: sourceBytes.byteLength, world_digest_v1: worldDigest("b"),
    checksum_blake3: "a".repeat(64), checksum_sha256: nativeHash(sourceBytes),
    schema: "scriptbots.world-checkpoint.v1.3", created_at_utc: "1794000000" };
  const status = { branch_id: "branch-browser-study", checkpoint_id: checkpoint.checkpoint_id,
    branch_name: "browser-study", status: "completed", source_tick: 10, target_tick: 12,
    world_digest_v1: checkpoint.world_digest_v1, artifact_id: "checkpoint-branch-report" };
  const sample = { tick: 12, population: 3, food_total: 10, births: 0, deaths: 0,
    total_energy: 3, average_health: 1, spike_hits: 0, digest_overall: worldDigest("c") };
  const recovery = { baseline_tick: 10, pre_intervention_population: 3, trough_population: 3,
    trough_tick: 10, final_population: 3, recovered: true, recovery_ratio: 1, recovery_ticks: 1 };
  const control = { branch_id: "control", description: "unchanged scientific future",
    command_applied_tick: null, first_divergence: null,
    extinction: { extinct: false, extinction_tick: null, min_population: 3, final_population: 3 },
    recovery, hysteresis: { integrated_trajectory_deficit: 0, normalized_trajectory_difference: 0,
      terminal_trajectory_gap: 0, hysteresis_index: 0, path_dependence_detected: false },
    effect_sizes: {}, final_digest: worldDigest("c"), terminal_sample: sample,
    bundle_path: "/retained/branches/branch-browser-study/study/bundle_control", bundle_verified: true };
  const effect = (metric, mean, sd) => ({ metric,
    analysis_basis: { kind: "single_seed_trajectory", seed: 42 }, n_samples: 3, mean_diff: mean, sd_diff: sd });
  const treatment = { branch_id: "treatment", description: "requested intervention", command_applied_tick: 10,
    first_divergence: { branch_id: "treatment", tick: 11, stage: "food", control_digest: worldDigest("e"),
      branch_digest: worldDigest("f"), command_applied_tick: 10, details: "first differing food lane" },
    extinction: { extinct: false, extinction_tick: null, min_population: 2, final_population: 2 },
    recovery: { ...recovery, trough_population: 2, trough_tick: 11, final_population: 2,
      recovered: false, recovery_ratio: 2 / 3, recovery_ticks: null },
    hysteresis: { integrated_trajectory_deficit: 2, normalized_trajectory_difference: 2 / 9,
      terminal_trajectory_gap: 1 / 3, hysteresis_index: 1, path_dependence_detected: true },
    effect_sizes: { population: effect("population", -2 / 3, Math.sqrt(1 / 3)),
      food_total: effect("food_total", -8 / 3, Math.sqrt(16 / 3)),
      total_energy: effect("total_energy", -5 / 6, Math.sqrt(7 / 12)) },
    final_digest: worldDigest("d"), terminal_sample: { ...sample, population: 2, food_total: 6,
      total_energy: 1.5, average_health: 0.75, deaths: 1, spike_hits: 1, digest_overall: worldDigest("d") },
    bundle_path: "/retained/branches/branch-browser-study/study/bundle_treatment", bundle_verified: true };
  const report = { study_id: status.branch_id, schema_version: 4, base_seed: 42,
    source: { kind: "saved_checkpoint", artifact_path: "source_checkpoint.bin",
      byte_size: checkpoint.byte_size, checksum_blake3: checkpoint.checksum_blake3 },
    checkpoint_tick: 10, horizon_ticks: 2, pre_intervention_digest: checkpoint.world_digest_v1,
    pre_intervention_digest_verified_for_all_branches: true, control_branch_id: "control",
    branch_reports: [control, treatment], summary_markdown: "# Contract fixture\nDescriptive comparison." };
  const header = "tick,population,food_total,births,deaths,total_energy,average_health,spike_hits,digest\n";
  const csv = (rows) => header + rows.map((row) => row.join(",")).join("\n") + "\n";
  const initial = [10, 3, "10.0000", 0, 0, "3.0000", "1.0000", 0, worldDigest("b")];
  const contents = new Map(), artifacts = new Map();
  const add = (artifactId, path, value, contentType) => {
    const bytes = typeof value === "string" ? new TextEncoder().encode(value) : value;
    const metadata = { artifact_id: artifactId, filename: path.split("/").at(-1), relative_path: path,
      content_type: contentType, byte_size: bytes.byteLength, checksum_blake3: "a".repeat(64),
      checksum_sha256: nativeHash(bytes), created_at_utc: "1794000000" };
    contents.set(artifactId, bytes);
    artifacts.set(artifactId, metadata);
  };
  add(checkpoint.checkpoint_id, "checkpoints/source.bin", sourceBytes, "application/octet-stream");
  add(status.artifact_id, "branches/branch-browser-study/study/study_report.json", JSON.stringify(report), "application/json");
  add("summary-control", "branches/branch-browser-study/study/bundle_control/exports/summary.csv", csv([
    initial, [11, 3, "10.0000", 0, 0, "3.0000", "1.0000", 0, worldDigest("e")],
    [12, 3, "10.0000", 0, 0, "3.0000", "1.0000", 0, worldDigest("c")],
  ]), "text/csv");
  add("summary-treatment", "branches/branch-browser-study/study/bundle_treatment/exports/summary.csv", csv([
    initial, [11, 2, "6.0000", 0, 1, "2.0000", "0.9000", 1, worldDigest("f")],
    [12, 2, "6.0000", 0, 1, "1.5000", "0.7500", 1, worldDigest("d")],
  ]), "text/csv");
  return { checkpoint, status, report, contents, artifacts };
}

const nativeText = (element) => [element.textContent,
  ...element.children.map((child) => nativeText(child))].join(" ");

function nativeTabStorage() {
  const values = new Map();
  return {
    get length() { return values.size; },
    key(index) { return [...values.keys()][index] ?? null; },
    getItem(key) { return values.get(key) ?? null; },
    setItem(key, value) { values.set(key, String(value)); },
    removeItem(key) { values.delete(key); },
  };
}

async function createNativeLabHarness({ wasmReady, tabStorage = nativeTabStorage() } = {}) {
  const simulation = await createSimulationHarness();
  const context = simulation.context;
  const fixture = nativeStudyFixture();
  const elements = new Map(), downloads = [], objectUrls = new Map(), sockets = [], requests = [];
  const html = await readFile(new URL("web/play/index.html", root), "utf8");
  const listeners = new Map();
  const document = {
    hidden: false, body: new ElementFixture(),
    getElementById: (id) => elements.get(id) ?? null,
    querySelector: (selector) => selector.startsWith("#") ? elements.get(selector.slice(1)) ?? null : null,
    addEventListener(type, callback) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(callback);
    },
    createElement(tag) {
      const node = new ElementFixture();
      node.tagName = tag.toUpperCase();
      node.ownerDocument = document;
      if (tag === "a") node.click = () => {
        const file = objectUrls.get(node.href);
        assert.ok(file instanceof Blob, "Native downloads must contain the actual verified Blob");
        downloads.push({ name: node.download, file });
      };
      return node;
    },
    createElementNS(_namespace, tag) { return document.createElement(tag); },
  };
  for (const match of html.matchAll(/<([a-z][a-z0-9-]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
    const node = document.createElement(match[1]);
    node.id = match[3];
    for (const name of ["value", "min", "max", "type", "pattern"]) {
      const value = match[2].match(new RegExp("\\b" + name + '=\"([^\"]*)\"'));
      if (value) node[name] = value[1];
    }
    elements.set(node.id, node);
  }
  const element = (id) => {
    assert.ok(elements.has(id), "Public markup must actually include " + id);
    return elements.get(id);
  };
  const panel = element("native-lab");
  panel.querySelector = document.querySelector;
  panel.open = false;
  element("native-host-url").value = NATIVE_ENDPOINT;
  const form = elements.get("lab-branch-form");
  if (form) {
    const fields = [...html.matchAll(/<fieldset\b[^>]*data-lab-kinds="([^"]+)"[^>]*>/g)].map((match) => {
      const field = document.createElement("fieldset");
      field.dataset.labKinds = match[1];
      return field;
    });
    form.querySelectorAll = (selector) => {
      assert.equal(selector, "[data-lab-kinds]");
      return fields;
    };
    // Browser constraint validation is a DOM fixture. Production JavaScript
    // still has to reject invalid scientific input even if the DOM approves it.
    form.reportValidity = () => true;
    element("lab-branch-kind").value = "unchanged";
    element("lab-closed").value = "true";
  }
  class SocketFixture {
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.bufferedAmount = 0;
      this.sent = [];
      this.closes = [];
      this.events = new Map();
      sockets.push(this);
    }
    addEventListener(type, callback) {
      if (!this.events.has(type)) this.events.set(type, []);
      this.events.get(type).push(callback);
    }
    emit(type, value = {}) {
      for (const callback of this.events.get(type) ?? []) callback(value);
    }
    open() { this.readyState = 1; this.emit("open"); }
    send(value) { this.sent.push(JSON.parse(value)); }
    close(code, reason) { this.readyState = 3; this.closes.push({ code, reason }); this.emit("close", { code }); }
    message(value) { this.emit("message", { data: typeof value === "string" ? value : JSON.stringify(value) }); }
    frame(value) { this.emit("message", { data: new TextEncoder().encode(JSON.stringify(value)).buffer }); }
  }
  const json = (value, status = 200) => new Response(JSON.stringify(value),
    { status, headers: { "Content-Type": "application/json" } });
  const page = (items) => ({ items, total: items.length, limit: 12, offset: 0, has_more: false });
  const checkpointPage = () => ({ ...page([fixture.checkpoint]), retention: {
    max_count: 128, max_bytes: 64 * 1024 * 1024, file_count: 1, file_bytes: fixture.checkpoint.byte_size } });
  function defaultResponse({ url, options }) {
    assert.equal(url.origin, "https://native.example");
    const path = url.pathname;
    if (path === "/lab/api/v1/owner/status") return json({ schema: "scriptbots.remote-owner-status.v1",
      identity: { sessionId: options.headers["X-ScriptBots-Session"], publicationRevision: "12",
        scientificRevision: "12", controlRevision: "0", configRevision: "0", tick: "12" },
      lifecycle: "running", health: "healthy", blocker: null, fault: null,
      playback: { paused: true, speedMultiplier: 1 } });
    if (path === "/lab/api/v1/checkpoints") return json(checkpointPage());
    if (path === "/lab/api/v1/checkpoints/branches") return json(page([fixture.status]));
    if (path === "/lab/api/v1/checkpoints/branches/" + fixture.status.branch_id) return json(fixture.status);
    if (path === "/lab/api/v1/checkpoints/branches/" + fixture.status.branch_id + "/artifacts") {
      return json(page([...fixture.artifacts.values()].filter((row) => row.relative_path.startsWith("branches/"))));
    }
    const artifact = path.match(/^\/lab\/api\/v1\/artifacts\/([^/]+)(\/download)?$/);
    if (artifact && fixture.artifacts.has(artifact[1])) {
      const metadata = fixture.artifacts.get(artifact[1]);
      return artifact[2] ? new Response(fixture.contents.get(artifact[1]), { headers: {
        "Content-Type": metadata.content_type, "Content-Length": String(metadata.byte_size),
      } }) : json(metadata);
    }
    assert.fail("Unexpected native service request: " + url.href);
  }
  let route = null, wasmLoads = 0;
  Object.assign(context, {
    document, window: { addEventListener: document.addEventListener, sessionStorage: tabStorage, confirm: () => true },
    sessionStorage: tabStorage,
    location: new URL("https://scriptbots.org/play/"), URLSearchParams,
    URL: class extends URL {
      static createObjectURL(blob) {
        const url = "blob:native-fixture-" + objectUrls.size;
        objectUrls.set(url, blob);
        return url;
      }
      static revokeObjectURL(url) { objectUrls.delete(url); }
    },
    WebSocket: SocketFixture,
    Worker: class { constructor() { assert.fail("Native Lab must not create or command a local scientific worker"); } },
    fetch: async (value, options = {}) => {
      const request = { url: new URL(String(value)), options };
      requests.push(request);
      const response = await route?.(request);
      return response ?? defaultResponse(request);
    },
  });
  const { nativeLab } = await loadModule("web/lib/native-lab.mjs", context);
  const api = nativeLab({ loadWasm: async () => {
    wasmLoads++;
    if (wasmReady) await wasmReady;
    return { decode_remote_frame_binary: (bytes) => JSON.parse(new TextDecoder().decode(bytes)) };
  } });
  api.enable(true);
  const observe = (socket, sessionId = NATIVE_SESSION, tick = 12, changes = {}) => {
    socket.frame({ schema: "scriptbots.remote-frame.v2", kind: "telemetry", coalescedPublications: "0",
      identity: { sessionId, tick: String(tick), publicationRevision: String(tick),
        scientificRevision: String(tick), controlRevision: "0", configRevision: "0" },
      playback: { paused: true, speedMultiplier: 1 }, payload: { tick, epoch: "0", agentCount: 3 }, ...changes });
  };
  const acknowledge = (socket, sessionId = NATIVE_SESSION) => {
    const subscription = socket.sent.findLast((row) => row.command === "subscribe");
    assert.ok(subscription, "The real stream client must negotiate its subscription");
    socket.message({ protocol_version: 1, type: "subscribed", request_id: subscription.request_id,
      stream_protocol_version: 2, session_id: sessionId, channels: subscription.channels, max_fps: subscription.max_fps });
  };
  return { api, context, document, element, panel, sockets, requests, downloads, fixture, simulation, tabStorage,
    json, page, checkpointPage, defaultResponse, observe, acknowledge,
    wasmLoads: () => wasmLoads,
    route(handler) { route = handler; },
    visibility(hidden) {
      document.hidden = hidden;
      for (const callback of listeners.get("visibilitychange") ?? []) callback();
    },
    openPanel() { panel.open = true; panel.emit("toggle"); },
    async connect(sessionId = NATIVE_SESSION, waitForCatalog = true) {
      panel.open = true; panel.emit("toggle");
      const count = sockets.length;
      element("native-connect").emit("click");
      await waitFor(() => sockets.length === count + 1, "Explicit connect must load the decoder and create one socket");
      const socket = sockets.at(-1);
      socket.open();
      acknowledge(socket, sessionId);
      observe(socket, sessionId);
      if (waitForCatalog) await waitFor(() => element("lab-checkpoint-refresh").disabled === false,
        "Only a consumed source-bound publication can enable native catalog actions");
      return socket;
    },
    select(id, value) { element(id).value = value; element(id).emit("change"); },
    assertLocalUnchanged() {
      assert.equal(simulation.owners.length, 1);
      assert.equal(simulation.owners[0].state.tick, 7);
      assert.deepEqual(simulation.owners[0].calls, { tick: 0, reset: 0, setSpeed: 0, checkpoint: 0 });
      assert.deepEqual(simulation.owners[0].actions, []);
      assert.equal(simulation.messages.filter((row) => row.type === "reply").length, 0);
    },
  };
}

test("public native Lab negotiates read-only telemetry and displays verified study reports and recorded curves", async () => {
  const h = await createNativeLabHarness();
  assert.equal(h.wasmLoads(), 0);
  assert.equal(h.sockets.length, 0);
  assert.equal(h.requests.length, 0);
  h.openPanel();
  assert.equal(h.wasmLoads(), 0, "Opening the panel must not initialize WASM or contact a host");
  const socket = await h.connect();
  assert.equal(h.wasmLoads(), 1);
  assert.equal(socket.url, NATIVE_ENDPOINT);
  assert.deepEqual(socket.sent[0].channels, ["telemetry"]);
  assert.equal(socket.sent[0].max_fps, 1);
  assert.match(h.element("lab-source").textContent, new RegExp(NATIVE_SESSION));
  assert.ok(h.element("lab-checkpoint-select").children.some((row) => row.value === h.fixture.checkpoint.checkpoint_id));
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  assert.match(h.element("lab-checkpoint-detail").textContent, /Saved tick 10; 3 agents/);
  h.element("lab-checkpoint-download").emit("click");
  await waitFor(() => h.downloads.length === 1, "The actual HTTP client must verify a saved source before download");
  assert.equal(nativeHash(new Uint8Array(await h.downloads[0].file.arrayBuffer())), h.fixture.checkpoint.checksum_sha256);
  h.element("lab-history-refresh").emit("click");
  await waitFor(() => h.element("lab-history-select").children.some((row) => row.value === h.fixture.status.branch_id),
    "Retained studies must come from the host's bounded history response");
  h.select("lab-history-select", h.fixture.status.branch_id);
  await waitFor(() => !h.element("lab-report-preview").disabled, "Selecting a study must observe its current completed status");
  assert.match(h.element("lab-branch-detail").textContent, /Selected from retained history/);
  assert.match(h.element("lab-branch-detail").textContent, /original treatment is unknown/);
  h.element("lab-report-preview").emit("click");
  await waitFor(() => !h.element("lab-study-report").hidden, "Verified JSON must pass the canonical report parser");
  const reportText = nativeText(h.element("lab-study-report"));
  assert.match(reportText, /Saved tick 10 → observed terminal tick 12/);
  assert.match(reportText, /independent-seed confidence intervals and significance tests are unavailable/);
  const endpointTable = h.element("lab-study-report").children.find((node) => node.tagName === "TABLE");
  const population = endpointTable.children[2].children.find((row) => row.children[0].textContent === "Population");
  assert.deepEqual(population.children.map((node) => node.textContent), ["Population", "3", "2", "-1"]);
  h.element("lab-trajectories-preview").emit("click");
  await waitFor(() => !h.element("lab-study-trajectories").hidden, "Verified CSV must pass the canonical trajectory parser");
  const trajectories = h.element("lab-study-trajectories");
  assert.match(nativeText(trajectories), /Recorded tick 12/);
  assert.match(nativeText(trajectories), /Every completed tick is shown/);
  const controls = trajectories.children.find((node) => node.children.some((child) => child.type === "range"));
  const slider = controls.children.find((node) => node.type === "range");
  slider.value = "0";
  slider.emit("input");
  assert.match(nativeText(trajectories), /Recorded tick 10.*intervention boundary/);
  const requestsBeforeInspection = h.requests.length;
  slider.value = "1";
  slider.emit("input");
  assert.match(nativeText(trajectories), /Recorded tick 11/);
  assert.equal(h.requests.length, requestsBeforeInspection, "Inspecting recorded ticks must not send simulation commands");
  h.element("lab-artifact-refresh").emit("click");
  await waitFor(() => h.element("lab-artifact-select").children.some((row) => row.value === "summary-treatment"),
    "The actual study catalog must expose complete retained files");
  h.select("lab-artifact-select", "summary-treatment");
  h.element("lab-artifact-download").emit("click");
  await waitFor(() => h.downloads.length === 2, "The selected catalog artifact must download");
  assert.equal(h.downloads[1].name, "summary.csv");
  assert.equal(await h.downloads[1].file.text(), new TextDecoder().decode(h.fixture.contents.get("summary-treatment")));
  assert.ok(h.requests.every(({ options }) => (options.method ?? "GET") === "GET" && options.body === undefined));
  assert.ok(h.requests.every(({ options }) => options.credentials === "omit"
    && options.headers["X-ScriptBots-Session"] === NATIVE_SESSION));
  assert.ok(h.requests.filter(({ url }) => url.pathname.endsWith("/checkpoints")
    || url.pathname.endsWith("/branches") || url.pathname.endsWith("/artifacts"))
    .every(({ url }) => url.searchParams.get("limit") === "12"));
  assert.ok(socket.sent.every((row) => ["subscribe", "stream_ack"].includes(row.command)),
    "Reading native studies must send only subscription and consumed-frame credit messages");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public native Lab rejects invalid negotiation before any host data becomes available", async () => {
  const h = await createNativeLabHarness();
  h.openPanel();
  for (const value of ["https://native.example/api/ws/stream", "wss://user:secret@native.example/api/ws/stream"]) {
    h.element("native-host-url").value = value;
    h.element("native-connect").emit("click");
    await flush();
    assert.equal(h.sockets.length, 0);
    assert.equal(h.requests.length, 0);
    assert.equal(h.element("lab-checkpoint-refresh").disabled, true);
  }
  h.element("native-host-url").value = NATIVE_ENDPOINT;
  h.element("native-connect").emit("click");
  await waitFor(() => h.sockets.length === 1, "A valid explicit endpoint must reach socket negotiation");
  const socket = h.sockets[0];
  socket.open();
  const request = socket.sent[0];
  socket.message({ protocol_version: 1, type: "subscribed", request_id: request.request_id,
    stream_protocol_version: 2, session_id: NATIVE_SESSION, channels: ["canvas"], max_fps: 1 });
  assert.equal(socket.closes.length, 1);
  assert.match(h.element("native-connection-status").textContent, /acknowledgement|subscription|match/i);
  h.observe(socket);
  assert.equal(h.requests.length, 0, "Frames from a refused connection cannot activate a catalog");
  assert.equal(h.element("lab-checkpoint-refresh").disabled, true);
  h.assertLocalUnchanged();
});

test("disconnecting while the native decoder loads cannot open a stale socket", async () => {
  let release;
  const wasmReady = new Promise((resolve) => { release = resolve; });
  const h = await createNativeLabHarness({ wasmReady });
  h.openPanel();
  h.element("native-connect").emit("click");
  await waitFor(() => h.wasmLoads() === 1, "The explicit connection must begin its lazy decoder load");
  h.element("native-disconnect").emit("click");
  const disconnected = h.element("native-connection-status").textContent;
  release();
  await flush();
  await flush();
  assert.equal(h.sockets.length, 0);
  assert.equal(h.requests.length, 0);
  assert.equal(h.element("native-connection-status").textContent, disconnected);
  const socket = await h.connect();
  assert.equal(h.sockets.length, 1, "A later explicit connection must remain usable");
  assert.equal(socket.closes.length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("a disconnected native catalog cannot overwrite the replacement host session", async () => {
  const h = await createNativeLabHarness();
  let finish, staleRequest;
  h.route((request) => {
    if (request.url.pathname.endsWith("/checkpoints") && !staleRequest) {
      staleRequest = request;
      return new Promise((resolve) => { finish = resolve; });
    }
  });
  const old = await h.connect(NATIVE_SESSION, false);
  await waitFor(() => !!staleRequest, "The old session must own an in-flight catalog read");
  h.element("native-disconnect").emit("click");
  assert.equal(staleRequest.options.signal.aborted, true);
  assert.equal(old.closes.length, 1);
  const replacement = await h.connect("17", false);
  const maliciouslyLate = h.checkpointPage();
  maliciouslyLate.items = [{ ...h.fixture.checkpoint, checkpoint_id: "obsolete-source" }];
  finish(h.json(maliciouslyLate));
  await flush();
  await flush();
  h.observe(replacement, "17", 13);
  await waitFor(() => !h.element("lab-checkpoint-refresh").disabled,
    "The replacement session must recover after the old response drains");
  h.element("lab-checkpoint-refresh").emit("click");
  await waitFor(() => h.element("lab-checkpoint-select").children.some((row) => row.value === h.fixture.checkpoint.checkpoint_id),
    "Only replacement-session checkpoint metadata may populate the selector");
  assert.equal(h.element("lab-checkpoint-select").children.some((row) => row.value === "obsolete-source"), false);
  assert.match(h.element("lab-source").textContent, /session 17\b/);
  h.observe(old, NATIVE_SESSION, 99);
  assert.match(h.element("lab-source").textContent, /session 17\b/);
  assert.ok(h.requests.some(({ options }) => options.headers["X-ScriptBots-Session"] === "17"));
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native catalog metadata and artifact bytes must pass their independent validation", async () => {
  const h = await createNativeLabHarness();
  h.route(({ url }) => {
    if (!url.pathname.endsWith("/checkpoints")) return;
    const invalid = h.checkpointPage();
    invalid.items = [{ ...h.fixture.checkpoint, agent_count: h.fixture.checkpoint.byte_size + 1 }];
    return h.json(invalid);
  });
  await h.connect();
  assert.match(h.element("lab-notice").textContent, /invalid or inexact checkpoint metadata/);
  assert.equal(h.element("lab-checkpoint-select").children.some((row) => row.value === h.fixture.checkpoint.checkpoint_id), false);
  h.route(null);
  h.element("lab-checkpoint-refresh").emit("click");
  await waitFor(() => h.element("lab-checkpoint-select").children.some((row) => row.value === h.fixture.checkpoint.checkpoint_id),
    "A fresh valid catalog must recover after a rejected response");
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  h.route(({ url }) => url.pathname.endsWith("/download")
    ? new Response(new Uint8Array(h.fixture.checkpoint.byte_size).fill(8)) : undefined);
  h.element("lab-checkpoint-download").emit("click");
  await waitFor(() => /SHA-256 differs/.test(h.element("lab-notice").textContent),
    "Equal-length tampering must fail checksum validation");
  assert.equal(h.downloads.length, 0);
  h.route(null);
  h.element("lab-checkpoint-download").emit("click");
  await waitFor(() => h.downloads.length === 1, "A verified download remains possible after refusal");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("a verified native download finishing after disconnect cannot trigger a browser save", async () => {
  const h = await createNativeLabHarness();
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  let finish, read;
  h.route((request) => {
    if (request.url.pathname.endsWith("/download")) {
      read = request;
      return new Promise((resolve) => { finish = resolve; });
    }
  });
  h.element("lab-checkpoint-download").emit("click");
  await waitFor(() => !!read, "The download must first reach actual byte retrieval");
  h.api.disconnect();
  assert.equal(read.options.signal.aborted, true);
  finish(h.defaultResponse(read));
  await flush();
  await flush();
  assert.equal(h.downloads.length, 0);
  assert.equal(h.element("lab-checkpoint-download").disabled, true);
  h.assertLocalUnchanged();
});

test("native Lab refuses checksum-valid report and trajectory substitutions", async () => {
  const h = await createNativeLabHarness();
  await h.connect();
  h.element("lab-history-refresh").emit("click");
  await waitFor(() => h.element("lab-history-select").children.some((row) => row.value === h.fixture.status.branch_id),
    "The retained study must be available for source-bound inspection");
  h.select("lab-history-select", h.fixture.status.branch_id);
  await waitFor(() => !h.element("lab-report-preview").disabled, "The selected study must be completed");
  const reportId = h.fixture.status.artifact_id;
  const correctReport = h.fixture.contents.get(reportId);
  const wrongReport = new TextEncoder().encode(JSON.stringify({ ...h.fixture.report, study_id: "other-study" }));
  const replace = (id, bytes) => {
    h.fixture.contents.set(id, bytes);
    Object.assign(h.fixture.artifacts.get(id), { byte_size: bytes.byteLength, checksum_sha256: nativeHash(bytes) });
  };
  replace(reportId, wrongReport);
  h.element("lab-report-preview").emit("click");
  await waitFor(() => /Study report unavailable/.test(h.element("lab-notice").textContent),
    "Matching download checksums cannot authorize another study's report");
  assert.equal(h.element("lab-study-report").hidden, true);
  assert.equal(h.element("lab-trajectories-preview").disabled, true);
  replace(reportId, correctReport);
  h.element("lab-report-preview").emit("click");
  await waitFor(() => !h.element("lab-study-report").hidden, "The exact retained report must still be accepted");
  const summaryId = "summary-treatment";
  const correctCsv = h.fixture.contents.get(summaryId);
  const wrongCsv = new TextEncoder().encode(new TextDecoder().decode(correctCsv).replace("d".repeat(16), "f".repeat(16)));
  replace(summaryId, wrongCsv);
  h.element("lab-trajectories-preview").emit("click");
  await waitFor(() => /Study trajectories unavailable/.test(h.element("lab-notice").textContent),
    "Checksum-valid CSV must still match the report's observed terminal digest");
  assert.equal(h.element("lab-study-trajectories").hidden, true);
  assert.equal(h.element("lab-study-report").hidden, false, "A rejected curve must preserve the independently verified report");
  replace(summaryId, correctCsv);
  h.element("lab-trajectories-preview").emit("click");
  await waitFor(() => !h.element("lab-study-trajectories").hidden, "The bound original curve must recover after refusal");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

const nativePosts = (h, suffix) => h.requests.filter(({ url, options }) => options.method === "POST"
  && (!suffix || url.pathname.endsWith(suffix)));

function nativeBranchReceipt(h, request, changes = {}) {
  const body = JSON.parse(request.options.body);
  return { branch_id: "branch-authored", checkpoint_id: body.checkpoint_id,
    branch_name: body.branch_name, status: "running", source_tick: h.fixture.checkpoint.tick,
    target_tick: h.fixture.checkpoint.tick + body.ticks, world_digest_v1: h.fixture.checkpoint.world_digest_v1,
    ...changes };
}

function nativeDraft(h, kind, fields = {}) {
  h.select("lab-branch-kind", kind);
  for (const [id, value] of Object.entries(fields)) h.element(id).value = String(value);
}

test("native checkpoint capture waits for owner health and recovers the exact uncertain save after reconnect", async () => {
  const h = await createNativeLabHarness();
  let healthRead, finishHealth, saves = 0;
  const saved = { ...h.fixture.checkpoint, checkpoint_id: "checkpoint-captured", tick: 12 };
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status") && !healthRead) {
      healthRead = request;
      return new Promise((resolve) => { finishHealth = resolve; });
    }
    if (request.options.method === "POST" && request.url.pathname.endsWith("/checkpoints")) {
      return ++saves === 1 ? h.json({ message: "Save reply lost after admission" }, 503) : h.json(saved);
    }
  });
  await h.connect();
  assert.ok(healthRead, "A live checkpoint needs a separate actual owner-health observation");
  assert.equal(h.element("lab-checkpoint-save").disabled, true);
  h.element("lab-checkpoint-save").emit("click");
  assert.equal(nativePosts(h).length, 0);
  finishHealth(h.defaultResponse(healthRead));
  await waitFor(() => !h.element("lab-checkpoint-save").disabled,
    "Healthy status for the negotiated full-width u64 owner must enable capture");
  assert.equal(h.element("native-owner-status").dataset.state, "healthy");
  h.element("lab-checkpoint-save").emit("click");
  await waitFor(() => !h.element("lab-checkpoint-retry").disabled, "An uncertain save must retain an explicit retry");
  const original = nativePosts(h, "/checkpoints")[0];
  const payload = JSON.parse(original.options.body);
  assert.equal(payload.description, "Saved from the browser Evolution Lab");
  assert.ok(payload.idempotency_key.length > 0);
  assert.match(h.element("lab-save-recovery").textContent, new RegExp(payload.idempotency_key));
  assert.ok(h.tabStorage.length > 0, "The exact original request must survive a page reload");
  h.api.disconnect();
  await h.connect();
  await waitFor(() => !h.element("lab-checkpoint-retry").disabled,
    "Same-owner reconnect must recover the original save without resubmitting it");
  assert.equal(nativePosts(h).length, 1);
  h.element("lab-checkpoint-retry").emit("click");
  await waitFor(() => /Saved checkpoint at tick 12/.test(h.element("lab-notice").textContent),
    "The verified receipt must determine the saved tick");
  assert.equal(nativePosts(h).length, 2);
  assert.equal(nativePosts(h)[1].options.body, original.options.body);
  assert.equal(nativePosts(h)[1].options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
  assert.equal(h.element("lab-checkpoint-select").value, saved.checkpoint_id);
  assert.equal(h.tabStorage.length, 0, "A verified save receipt must release its uncertain-admission reference");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native study reload recovery preserves source treatment timing and identity before observed cancellation", async () => {
  const storage = nativeTabStorage();
  const first = await createNativeLabHarness({ tabStorage: storage });
  first.route((request) => request.options.method === "POST" && request.url.pathname.endsWith("/branches")
    ? first.json({ message: "Study admission response unavailable" }, 503) : undefined);
  await first.connect();
  first.select("lab-checkpoint-select", first.fixture.checkpoint.checkpoint_id);
  nativeDraft(first, "drought", { "lab-branch-name": "original_future", "lab-branch-ticks": 6,
    "lab-treatment-delay": 2, "lab-drought-ticks": 3, "lab-growth-scale": 0.25 });
  first.element("lab-branch-form").emit("submit");
  await waitFor(() => !first.element("lab-branch-retry").disabled,
    "A lost study admission must retain an immutable retryable request");
  const original = nativePosts(first, "/branches")[0];
  assert.deepEqual(JSON.parse(original.options.body).intervention,
    { type: "Drought", params: { region: null, duration_ticks: 3, growth_scale: 0.25 } });
  assert.equal(JSON.parse(original.options.body).intervention_delay_ticks, 2);
  first.api.disconnect();
  const reloaded = await createNativeLabHarness({ tabStorage: storage });
  let observed, cancellation, finishCancellation;
  reloaded.route((request) => {
    if (request.options.method === "POST" && request.url.pathname.endsWith("/branches")) {
      observed = nativeBranchReceipt(reloaded, request);
      return reloaded.json(observed);
    }
    if (request.url.pathname.endsWith("/branch-authored/cancel")) {
      cancellation = request;
      return new Promise((resolve) => { finishCancellation = resolve; });
    }
    if (request.url.pathname.endsWith("/branch-authored")) return reloaded.json(observed);
  });
  await reloaded.connect();
  await waitFor(() => !reloaded.element("lab-branch-retry").disabled,
    "Same-endpoint same-session reload must reopen the original request reference");
  assert.equal(nativePosts(reloaded).length, 0, "Restoring a reference must never automatically admit work");
  nativeDraft(reloaded, "temperature", { "lab-branch-name": "edited", "lab-branch-ticks": "",
    "lab-treatment-delay": "", "lab-discomfort": "", "lab-comfort-band": "" });
  reloaded.element("lab-branch-retry").emit("click");
  await waitFor(() => !reloaded.element("lab-branch-cancel").disabled, "The original admission must obtain a current running status");
  assert.equal(nativePosts(reloaded, "/branches")[0].options.body, original.options.body,
    "An invalid edited draft cannot replace the original source, treatment, delay or idempotency key");
  assert.equal(storage.length, 0);
  reloaded.element("lab-branch-cancel").emit("click");
  await waitFor(() => !!cancellation, "Cancellation must be sent to the observed branch identity");
  assert.match(reloaded.element("lab-branch-detail").textContent, /: running/);
  assert.doesNotMatch(reloaded.element("lab-branch-detail").textContent, /: cancelled/);
  observed = { ...observed, status: "cancelling" };
  finishCancellation(reloaded.json(observed));
  await waitFor(() => /: cancelling/.test(reloaded.element("lab-branch-detail").textContent),
    "The first cancellation receipt must remain a pending cancellation outcome");
  observed = { ...observed, status: "cancelled" };
  reloaded.element("lab-branch-refresh").emit("click");
  await waitFor(() => /: cancelled/.test(reloaded.element("lab-branch-detail").textContent),
    "Only the host's later status may establish that the study stopped");
  assert.equal(reloaded.element("lab-branch-cancel").disabled, true);
  assert.equal(nativePosts(reloaded, "/branches").length, 1);
  assert.equal(nativePosts(reloaded, "/cancel").length, 1);
  first.assertLocalUnchanged();
  reloaded.assertLocalUnchanged();
  reloaded.api.disconnect();
});

test("native study recovery never rebinds an old request to a replacement owner", async () => {
  const storage = nativeTabStorage();
  const original = await createNativeLabHarness({ tabStorage: storage });
  original.route((request) => request.options.method === "POST" ? original.json({ message: "Reply lost" }, 503) : undefined);
  await original.connect();
  original.select("lab-checkpoint-select", original.fixture.checkpoint.checkpoint_id);
  original.element("lab-branch-form").emit("submit");
  await waitFor(() => !original.element("lab-branch-retry").disabled, "The original owner must retain its uncertain request");
  const originalBody = nativePosts(original)[0].options.body;
  original.api.disconnect();
  const replacement = await createNativeLabHarness({ tabStorage: storage });
  await replacement.connect("19");
  assert.equal(nativePosts(replacement).length, 0);
  assert.equal(replacement.element("lab-branch-retry").disabled, true);
  replacement.element("lab-branch-retry").emit("click");
  assert.equal(nativePosts(replacement).length, 0);
  const saved = replacement.element("lab-recovery-select").children.find((row) => row.textContent.includes(NATIVE_SESSION));
  assert.ok(saved, "The earlier owner's reference must remain inspectable instead of disappearing");
  replacement.select("lab-recovery-select", saved.value);
  assert.match(replacement.element("lab-recovery-detail").textContent, new RegExp(NATIVE_SESSION));
  assert.ok(replacement.element("lab-recovery-detail").textContent.includes(JSON.parse(originalBody).idempotency_key));
  assert.equal(storage.length, 1, "Inspecting an older original request cannot remove it or submit it to the new owner");
  replacement.assertLocalUnchanged();
  replacement.api.disconnect();
});

test("native live-owner faults block checkpoint capture while saved-source studies remain usable", async () => {
  const h = await createNativeLabHarness();
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status")) return h.json({ schema: "scriptbots.remote-owner-status.v1",
      identity: { sessionId: NATIVE_SESSION, publicationRevision: "12", scientificRevision: "12",
        controlRevision: "0", configRevision: "0", tick: "12" }, lifecycle: "running", health: "faulted",
      blocker: null, fault: { kind: "scientific", code: "step_failed", message: "Observed scientific fault",
        diagnostic_truncated: false, tick: "13" }, playback: { paused: true, speedMultiplier: 1 } });
    if (request.options.method === "POST" && request.url.pathname.endsWith("/branches")) {
      return h.json(nativeBranchReceipt(h, request));
    }
  });
  await h.connect();
  await waitFor(() => h.element("native-owner-status").dataset.state === "faulted", "The fault must come from actual owner status");
  assert.match(h.element("native-owner-status").textContent, /owner boundary tick 13/);
  assert.match(h.element("native-owner-status").textContent, /Published world tick 12/);
  assert.equal(h.element("lab-checkpoint-save").disabled, true);
  h.element("lab-checkpoint-save").emit("click");
  assert.equal(nativePosts(h).length, 0);
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  assert.equal(h.element("lab-branch-launch").disabled, false);
  nativeDraft(h, "unchanged", { "lab-branch-name": "independent", "lab-branch-ticks": 8 });
  h.element("lab-branch-form").emit("submit");
  await waitFor(() => /: running/.test(h.element("lab-branch-detail").textContent),
    "An independent saved-source study must still receive its own admission");
  assert.equal(nativePosts(h).length, 1);
  assert.equal(JSON.parse(nativePosts(h)[0].options.body).checkpoint_id, h.fixture.checkpoint.checkpoint_id);
  assert.equal(JSON.parse(nativePosts(h)[0].options.body).intervention, null);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("invalid native owner-health session identities cannot authorize checkpoint capture", async () => {
  const h = await createNativeLabHarness();
  h.route((request) => request.url.pathname.endsWith("/owner/status") ? h.json({
    schema: "scriptbots.remote-owner-status.v1",
    identity: { sessionId: "18446744073709551616", publicationRevision: "12", scientificRevision: "12",
      controlRevision: "0", configRevision: "0", tick: "12" },
    lifecycle: "running", health: "healthy", blocker: null, fault: null,
    playback: { paused: true, speedMultiplier: 1 },
  }) : undefined);
  await h.connect();
  await waitFor(() => /Status read failed/.test(h.element("native-owner-status").textContent),
    "An out-of-range untrusted owner response must be shown as unavailable");
  assert.equal(h.element("native-owner-status").dataset.state, "unavailable");
  assert.equal(h.element("lab-checkpoint-save").disabled, true);
  h.element("lab-checkpoint-save").emit("click");
  assert.equal(nativePosts(h).length, 0);
  assert.equal(h.tabStorage.length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native study forms submit all canonical treatments including blank and zero cooperation overrides", async () => {
  const h = await createNativeLabHarness();
  h.fixture.checkpoint.schema = "scriptbots.host-checkpoint.v1";
  h.route((request) => request.options.method === "POST" && request.url.pathname.endsWith("/branches")
    ? h.json(nativeBranchReceipt(h, request, { status: "completed", artifact_id: "authored-report" })) : undefined);
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  const cases = [
    ["unchanged", { "lab-treatment-delay": "" }, null],
    ["drought", { "lab-drought-ticks": 3, "lab-growth-scale": 0.25 },
      { type: "Drought", params: { region: null, duration_ticks: 3, growth_scale: 0.25 } }],
    ["resource_shock", { "lab-bloom": 0.2, "lab-scorch": 0.5 },
      { type: "ResourceShock", params: { region: null, bloom_amount: 0.2, scorch: 0.5 } }],
    ["temperature", { "lab-discomfort": 0.01, "lab-comfort-band": 0.2 },
      { type: "TemperatureShift", params: { discomfort_rate: 0.01, comfort_band: 0.2 } }],
    ["cooperation", { "lab-sharing-rate": 0.9, "lab-transfer-rate": 0.5, "lab-sharing-distance": 40, "lab-partner-chance": "" },
      { type: "Cooperation", params: { food_sharing_rate: 0.9, food_transfer_rate: 0.5,
        food_sharing_distance: 40, reproduction_partner_chance: null } }],
    ["cooperation", { "lab-partner-chance": "0" },
      { type: "Cooperation", params: { food_sharing_rate: 0.9, food_transfer_rate: 0.5,
        food_sharing_distance: 40, reproduction_partner_chance: 0 } }],
    ["closed_world", { "lab-closed": "false" }, { type: "ClosedWorld", params: { closed: false } }],
    ["archive", { "lab-archive-count": 2, "lab-archive-seed": 4294967295 },
      { type: "Core", params: { kind: "spawn_from_archive", selector: { TopKByQuality: 2 },
        placement: { placement: "seeded", region: { shape: "all" }, seed: 4294967295 },
        headroom: 2, herbivore_tendency: null } }],
  ];
  for (const [index, [kind, fields, expected]] of cases.entries()) {
    nativeDraft(h, kind, { "lab-branch-name": "treatment_" + index, "lab-branch-ticks": 8,
      "lab-treatment-delay": 2, ...fields });
    h.element("lab-branch-form").emit("submit");
    await waitFor(() => nativePosts(h, "/branches").length === index + 1 && !h.element("lab-branch-launch").disabled,
      "The canonical " + kind + " treatment must obtain a completed receipt");
    const body = JSON.parse(nativePosts(h, "/branches")[index].options.body);
    assert.equal(body.checkpoint_id, h.fixture.checkpoint.checkpoint_id);
    assert.equal(body.branch_name, "treatment_" + index);
    assert.equal(body.ticks, 8);
    assert.deepEqual(body.intervention, expected);
    assert.equal(body.intervention_delay_ticks, expected === null ? undefined : 2);
    assert.equal(nativePosts(h, "/branches")[index].options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
  }
  const keys = nativePosts(h, "/branches").map((request) => JSON.parse(request.options.body).idempotency_key);
  assert.equal(new Set(keys).size, cases.length, "Separate explicit scientific studies require distinct admission identities");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native study validation refuses blank overflowing malformed and unsupported source inputs before admission", async () => {
  const h = await createNativeLabHarness();
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  const cases = [
    ["drought", { "lab-growth-scale": "" }],
    ["resource_shock", { "lab-bloom": "1e100", "lab-scorch": "0" }],
    ["cooperation", { "lab-sharing-distance": "1e-100" }],
    ["closed_world", { "lab-closed": "neither" }],
    ["archive", { "lab-archive-count": "1", "lab-archive-seed": "42" }],
    ["drought", { "lab-growth-scale": "0.25", "lab-treatment-delay": "8" }],
    ["drought", { "lab-growth-scale": "0x1" }],
    ["unchanged", { "lab-branch-ticks": "" }],
  ];
  for (const [kind, fields] of cases) {
    nativeDraft(h, kind, { "lab-branch-name": "invalid", "lab-branch-ticks": "8",
      "lab-treatment-delay": "0", ...fields });
    h.element("lab-branch-form").emit("submit");
    await flush();
    assert.equal(nativePosts(h).length, 0, kind + " must fail before native admission");
    assert.ok(h.element("lab-form-error").textContent || /requires|Choose|delay/i.test(h.element("lab-notice").textContent),
      "The refused scientific request must have a visible explanation");
    assert.equal(h.tabStorage.length, 0, "Invalid drafts cannot allocate retained admission identities");
  }
  h.assertLocalUnchanged();
  h.api.disconnect();
});
