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
import { createContext, runInContext, SourceTextModule, SyntheticModule } from "node:vm";
import { downloadAsset } from "./lib/download.mjs";
import { GENOME_LIMITS } from "../crates/scriptbots-web/web/genome.js";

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
    structuredClone, AbortController, DOMException, crypto: webcrypto,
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
      url = new URL(url.href.slice(new URL("web/lib/", root).href.length), shared);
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
      scientificRevision: String(state.scientificRevision), configRevision: String(state.configRevision ?? 0),
      controlRevision: String(state.controlRevision), publicationRevision: String(state.publicationRevision) };
  }
  frame() {
    return {
      schema: "scriptbots.browser-frame.v1",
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
      import_world_checkpoint: (bytes) => {
        const { scientific } = JSON.parse(new TextDecoder().decode(bytes));
        assert.ok(scientific, "scientific cuts must use their own decoder");
        const owner = new OwnerFixture(scientific);
        owners.push(owner);
        return owner;
      },
      restore_checkpoint: (bytes) => {
        const state = JSON.parse(new TextDecoder().decode(bytes));
        assert.equal(state.scientific, undefined, "continuations must use their own decoder");
        const owner = new OwnerFixture(state);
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

async function createLabHarness(delayTicks = 0, selection = () => null, { reviewArm, withDigest } = {}) {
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
  const studyContext = environment({ postMessage: emit, setTimeout: setImmediate });
  await loadModule("web/study.worker.mjs", studyContext, {
    [new URL("web/assets/wasm/scriptbots_web.js", root).href]: {
      default: async () => {},
      checkpoint_byte_limit: () => 1024 * 1024,
      world_checkpoint_byte_limit: () => 1024 * 1024,
      import_world_checkpoint: () => assert.fail("Lab comparisons restore a browser continuation"),
      restore_checkpoint: (bytes) => {
        const owner = new OwnerFixture(JSON.parse(new TextDecoder().decode(bytes)));
        if (withDigest) owner.scientificDigest = () => ({
          schema: "scriptbots.world-digest.v1.6", algorithm: "fnv1a64-v0", tick: owner.state.tick,
          overall: Math.round(owner.state.energy * 10000).toString(16).padStart(16, "0"),
          evaluator_state_covered: true, factory_state_covered: true,
        });
        restored.push(owner);
        return owner;
      },
    },
  });
  const queuedCancellations = new Set();
  let runningId;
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
      } else if (message.type === "cancel-study") {
        if (runningId === message.id) void studyContext.onmessage({ data: message });
        else queuedCancellations.add(message.id);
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
  }, worker, selection, reviewArm);
  api.frame(simulation.frame);
  api.enable(true);
  await studyContext.onmessage({ data: { type: "init" } });
  await flush();
  assert.equal(element("run-study").disabled, false);
  return {
    simulation, api, element, requests, posted, restored, metadata, emitted, downloads, protocol,
    emitStudy: emit,
    sendWorker(data) { return studyContext.onmessage({ data }); },
    yieldWorkerWith(schedule) { studyContext.setTimeout = schedule; },
    failLiveRequests() { liveAvailable = false; },
    observeFrame(next) { worldId = next.world.id; api.frame(next); },
    chooseFile(id, file) { element(id).files = [file]; element(id).emit("change"); },
    async runStudy(index = 0) {
      assert.ok(posted[index], "The public Lab must dispatch the captured job");
      runningId = posted[index].id;
      const execution = studyContext.onmessage({ data: posted[index] });
      if (queuedCancellations.delete(runningId)) {
        await studyContext.onmessage({ data: { type: "cancel-study", id: runningId } });
      }
      await execution;
      runningId = undefined;
      await flush();
    },
  };
}

test("a replaced checkpoint seek stops between batches without advancing the new or live owner", async () => {
  const h = await createLabHarness();
  const live = h.simulation.owners[0];
  const liveBefore = structuredClone(live.state);
  const file = new Blob([JSON.stringify({ tick: 43 })]);
  let continueSeek;
  h.yieldWorkerWith((resume) => { continueSeek = resume; });
  await h.sendWorker({ type: "open-checkpoint", sourceId: 1, reviewId: 1, file });
  const old = h.restored.at(-1);
  const seek = h.sendWorker({ type: "seek-checkpoint", sourceId: 1, reviewId: 2, tick: "299" });
  const stoppedAt = old.state.tick;
  assert.ok(stoppedAt > 43 && stoppedAt < 299);
  await h.sendWorker({ type: "open-checkpoint", sourceId: 2, reviewId: 3, file });
  const next = h.restored.at(-1);
  assert.notEqual(next, old);
  assert.ok(old.freed);
  continueSeek();
  await seek;
  assert.equal(old.state.tick, stoppedAt);
  assert.match(h.emitted.find((reply) => reply.reviewId === 2).error, /closed/);
  assert.equal(next.state.tick, 43);
  assert.equal(next.freed, false);
  h.yieldWorkerWith(setImmediate);
  await h.sendWorker({ type: "seek-checkpoint", sourceId: 2, reviewId: 4, tick: "61" });
  assert.equal(h.emitted.find((reply) => reply.reviewId === 4).result.frame.identity.tick, "61");
  await h.sendWorker({ type: "close-checkpoint", sourceId: 2 });
  assert.ok(next.freed);
  assert.deepEqual(live.state, liveBefore);
  h.api.enable(false);
});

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


test("World review replays completed and offline reference arms, checks the endpoint, and supports exact rewind", async () => {
  const opens = [];
  const h = await createLabHarness(2, undefined, { withDigest: true, reviewArm: async (file, study) => {
    opens.push({ file, study });
    await h.sendWorker({ type: "open-checkpoint", sourceId: 9, reviewId: 50, file, study });
  } });
  h.element("run-study").emit("click");
  await waitFor(() => h.posted.length === 1, "Study capture must finish");
  await h.runStudy();
  const original = structuredClone(h.simulation.owners[0].state);
  h.element("study-cursor").value = "3";
  h.element("review-study-treatment").emit("click");
  await waitFor(() => h.emitted.some(m => m.reviewId === 50), "Treatment World review must complete");
  const initial = h.emitted.findLast(m => m.reviewId === 50).result;
  assert.equal(initial.frame.identity.tick, "10");
  assert.equal(initial.frame.snapshot.summary.averageEnergy, 1.2);
  assert.match(initial.evidence, /Treatment arm.*verified through tick 13/);
  await h.sendWorker({ type: "seek-checkpoint", sourceId: 9, reviewId: 51, tick: "9" });
  assert.equal(h.emitted.at(-1).result.frame.snapshot.summary.averageEnergy, 1);
  await h.sendWorker({ type: "seek-checkpoint", sourceId: 9, reviewId: 52, tick: "12" });
  assert.equal(h.emitted.at(-1).result.frame.snapshot.summary.averageEnergy, 1.2);
  const { file, study } = opens[0];
  h.element("save-study-result").emit("click");
  const resultsFile = h.downloads.at(-1).file;
  const altered = structuredClone(study);
  altered.result.treatment.terminalDigest.overall = "ffffffffffffffff";
  await h.sendWorker({ type: "open-checkpoint", sourceId: 10, reviewId: 53, file, study: altered });
  assert.match(h.emitted.at(-1).error, /terminal scientific digest differs/);
  assert.equal(h.emitted.at(-1).result, undefined);
  assert.deepEqual(h.simulation.owners[0].state, original);
  assert.ok(h.restored.every(owner => owner.freed));
  h.api.enable(false);

  const offline = await createLabHarness(0, undefined, { withDigest: true, reviewArm: async (file, study) => {
    await offline.sendWorker({ type: "open-checkpoint", sourceId: 1, reviewId: 60, file, study });
  } });
  offline.api.enable(true, false);
  offline.failLiveRequests();
  const requestsBefore = offline.requests.length;
  await openStudyFile(offline, file);
  offline.chooseFile("study-reference", resultsFile);
  await waitFor(() => !offline.element("review-reference-control").disabled, "Verified reference must open without repeating the comparison");
  offline.element("review-reference-control").emit("click");
  await waitFor(() => offline.emitted.some(m => m.reviewId === 60), "Offline World review must finish");
  assert.equal(offline.emitted.at(-1).result.frame.identity.tick, "7");
  await offline.sendWorker({ type: "seek-checkpoint", sourceId: 1, reviewId: 61, tick: "13" });
  assert.equal(offline.emitted.at(-1).result.frame.snapshot.summary.averageEnergy, 1);
  assert.equal(offline.requests.length, requestsBefore);
  assert.ok(offline.restored.every(owner => owner.freed));
  offline.api.enable(false);
});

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

test("public Lab cancels the running arm, preserves checkpoint review and ignores stale replies", async () => {
  const harness = await createLabHarness(3);
  const live = harness.simulation.owners[0];
  const before = structuredClone(live.state);
  const file = new Blob([JSON.stringify({ tick: 43 })]);
  await harness.sendWorker({ type: "open-checkpoint", sourceId: 1, reviewId: 1, file });
  const review = harness.restored[0];
  harness.element("run-study").emit("click");
  await waitFor(() => harness.posted.length === 1, "The comparison must dispatch before cancellation");
  const originalId = harness.posted[0].id;
  let resume;
  harness.yieldWorkerWith((callback) => { resume = callback; });
  const execution = harness.runStudy();
  await waitFor(() => resume, "The control arm must reach its first observation before cancellation");
  const control = harness.restored[1];
  const stoppedAt = control.state.tick;
  assert.ok(stoppedAt > before.tick && stoppedAt < before.tick + 6);
  harness.element("cancel-study").emit("click");
  const cancelling = "Cancelling comparison…";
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
  // Review the independent saved owner while the comparison is awaiting its next turn.
  await harness.sendWorker({ type: "seek-checkpoint", sourceId: 1, reviewId: 2, tick: "44" });
  assert.equal(review.state.tick, 44);
  assert.equal(review.freed, false);
  resume();
  await execution;
  assert.equal(control.state.tick, stoppedAt);
  assert.ok(control.freed);
  assert.equal(harness.restored.length, 2, "Cancelling the control arm must skip restoring the treatment");
  assert.equal(harness.emitted.some(reply => reply.id === originalId && reply.result), false);
  const oldTerminal = harness.emitted.findLast((reply) => reply.id === originalId && reply.cancelled);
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
  harness.yieldWorkerWith(setImmediate);
  await harness.runStudy(1);
  assert.match(harness.element("study-source").textContent, /viewing tick 11/);
  assert.equal(harness.element("study-status").textContent, "Both arms reached the requested endpoint.");
  assert.deepEqual(live.state, before);
  assert.equal(live.calls.tick, 0);
  assert.equal(harness.restored.length, 4);
  assert.equal(review.freed, false);
  await harness.sendWorker({ type: "close-checkpoint", sourceId: 1 });
  assert.ok(harness.restored.every((owner) => owner.freed));
  harness.api.enable(false);
});

test("cancelling during treatment releases the altered owner and retains the live source", async () => {
  const h = await createLabHarness(0);
  const live = h.simulation.owners[0];
  const before = structuredClone(live.state);
  h.element("run-study").emit("click");
  await waitFor(() => h.posted.length === 1, "The comparison must dispatch");
  const { id } = h.posted[0];
  let resume;
  h.yieldWorkerWith((callback) => {
    if (h.emitted.at(-1)?.progress?.arm === "treatment") resume = callback;
    else setImmediate(callback);
  });
  const execution = h.runStudy();
  await h.sendWorker({ type: "cancel-study", id: id + 1 });
  await waitFor(() => resume, "The requested intervention must already have run");
  const [control, treatment] = h.restored;
  assert.ok(control.freed);
  assert.equal(control.state.tick, before.tick + 6);
  assert.equal(treatment.state.tick, before.tick + 1);
  assert.ok(treatment.state.energy > before.energy);
  h.element("cancel-study").emit("click");
  resume();
  await execution;
  assert.equal(treatment.state.tick, before.tick + 1);
  assert.ok(treatment.freed);
  assert.equal(h.emitted.filter(reply => reply.id === id && reply.cancelled).length, 1);
  assert.equal(h.emitted.some(reply => reply.id === id && reply.result), false);
  assert.deepEqual(live.state, before);
  h.api.enable(false);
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

async function createCheckpointReviewHarness({ initialize = async () => {} } = {}) {
  const tasks = [], messages = [], owners = [];
  const restore = (bytes) => {
    const owner = new OwnerFixture(JSON.parse(new TextDecoder().decode(bytes)));
    owner.freeCount = 0;
    owner.tickSizes = [];
    const tick = owner.tick.bind(owner);
    owner.tick = (steps) => {
      assert.equal(owner.freed, false, "A released review cannot execute more science");
      owner.tickSizes.push(steps);
      tick(steps);
    };
    owner.free = () => {
      assert.equal(++owner.freeCount, 1, "Each independently owned simulation must be freed exactly once");
      owner.freed = true;
    };
    owners.push(owner);
    return owner;
  };
  const context = environment({
    postMessage: (data, transfer = []) => messages.push(structuredClone(data, { transfer })),
    setTimeout: (callback, delay) => { tasks.push({ callback, delay }); return tasks.length; },
  });
  await loadModule("web/study.worker.mjs", context, {
    [new URL("web/assets/wasm/scriptbots_web.js", root).href]: {
      default: initialize, checkpoint_byte_limit: () => 1024 * 1024,
      world_checkpoint_byte_limit: () => 1024 * 1024,
      restore_checkpoint: restore, import_world_checkpoint: restore,
    },
  });
  const send = (data) => context.onmessage({ data });
  const file = (state = {}) => new Blob([new OwnerFixture(state).checkpoint()]);
  return { tasks, messages, owners, send, file,
    reply: (id) => messages.findLast((row) => row.reviewId === id),
    async open(sourceId = 1, state = {}) {
      await send({ type: "open-checkpoint", sourceId, reviewId: sourceId, file: file(state), scientific: false });
      const reply = messages.findLast((row) => row.reviewId === sourceId);
      assert.ok(reply?.result, "A real checkpoint worker must open the fixture: " + reply?.error);
      return reply.result;
    },
    async advanceTask() {
      await waitFor(() => tasks.length, "A cancellable seek must yield a worker task before further science");
      const task = tasks.shift();
      assert.equal(task.delay, 0);
      task.callback();
      await flush();
    },
  };
}

test("checkpoint review yields between bounded batches and closing stops the remaining seek without harming a replacement", async () => {
  for (const replace of [false, true]) {
    const h = await createCheckpointReviewHarness();
    const opened = await h.open();
    assert.equal(opened.start, "7");
    assert.equal(opened.end, "263");
    const original = h.owners[0];
    const seeking = h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 20, tick: "263" });
    assert.deepEqual(original.tickSizes, [8], "The first batch must stay within the cancellation boundary");
    await h.advanceTask();
    assert.deepEqual(original.tickSizes, [8, 8]);
    assert.equal(original.state.tick, 23);
    await h.send({ type: "close-checkpoint", sourceId: 1 });
    assert.equal(original.freeCount, 1);
    if (replace) await h.open(1, { tick: 42 });
    await h.advanceTask();
    await seeking;
    assert.match(h.reply(20).error, /closed/);
    assert.equal(h.reply(20).result, undefined);
    assert.deepEqual(original.tickSizes, [8, 8], "Cancellation must prevent all 240 remaining ticks");
    assert.equal(original.freeCount, 1);
    if (replace) {
      const replacement = h.owners[1];
      assert.equal(replacement.freed, false, "An obsolete seek cannot release a reused source ID's new owner");
      await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 21, tick: "43" });
      assert.equal(h.reply(21).result.frame.identity.tick, "43");
      await h.send({ type: "close-checkpoint", sourceId: 1 });
      assert.equal(replacement.freeCount, 1);
    }
  }
});

test("checkpoint review pauses running imports once and preserves an already-paused stop reason", async () => {
  for (const speed of [0, 2]) {
    const h = await createCheckpointReviewHarness();
    await h.open(1, { speed, pauseReason: "Tick 7: population 2 at or below 3" });
    const owner = h.owners[0];
    assert.equal(owner.state.speed, 0);
    assert.equal(owner.state.tick, 7);
    assert.equal(owner.calls.setSpeed, speed === 0 ? 0 : 1);
    if (speed === 0) assert.equal(owner.state.pauseReason, "Tick 7: population 2 at or below 3");
    await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 2, tick: "9" });
    assert.equal(h.reply(2).result.frame.identity.tick, "9");
    assert.equal(owner.calls.setSpeed, speed === 0 ? 0 : 1, "Seeking cannot repeatedly change playback");
    await h.send({ type: "close-checkpoint", sourceId: 1 });
  }
});

test("an obsolete asynchronous checkpoint open cannot close a replacement with the same source ID", async () => {
  const h = await createCheckpointReviewHarness();
  let release, reading = false;
  const gate = new Promise((resolve) => { release = resolve; });
  class DeferredCheckpoint extends Blob {
    async arrayBuffer() { reading = true; await gate; return super.arrayBuffer(); }
  }
  const opening = h.send({ type: "open-checkpoint", sourceId: 1, reviewId: 10,
    file: new DeferredCheckpoint([h.file()]), scientific: false });
  await waitFor(() => reading, "The original checkpoint must still be reading its bytes");
  await h.open(1, { tick: 42 });
  const replacement = h.owners[0];
  release();
  await opening;
  assert.match(h.reply(10).error, /closed/);
  assert.equal(h.owners.length, 1, "Cancelled bytes cannot create an unobserved simulation");
  assert.equal(replacement.freed, false);
  await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 11, tick: "43" });
  assert.equal(h.reply(11).result.frame.identity.tick, "43");
  await h.send({ type: "close-checkpoint", sourceId: 1 });
  assert.equal(replacement.freeCount, 1);
});

test("failed checkpoint seeks restore a clean owner and terrain while invalid ticks cannot start work", async () => {
  const h = await createCheckpointReviewHarness();
  await h.open();
  for (const tick of ["6", "264", "-1", "0008", "7.5", "1e2"]) {
    await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 10, tick });
    assert.ok(h.reply(10).error, tick + " must refuse before executing science");
  }
  assert.equal(h.tasks.length, 0);
  assert.equal(h.owners[0].calls.tick, 0);
  h.owners[0].tick = () => {};
  await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 11, tick: "9" });
  assert.match(h.reply(11).error, /requested tick batch/);
  assert.equal(h.owners[0].freeCount, 1);
  const retry = h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 12, tick: "17" });
  await h.advanceTask();
  await retry;
  assert.equal(h.owners.length, 2);
  assert.deepEqual(h.owners[1].tickSizes, [8, 2]);
  assert.equal(h.reply(12).result.frame.identity.tick, "17");
  assert.ok(h.reply(12).result.frame.terrain?.elevations instanceof Float32Array,
    "Restoring after a failure must republish terrain, even if configRevision is unchanged");
  const rewind = h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 13, tick: "7" });
  await rewind;
  assert.equal(h.reply(13).result.frame.identity.tick, "7");
  assert.equal(h.reply(13).result.frame.terrain, undefined,
    "Rewinding over unchanged terrain must preserve the mounted scene and camera");
  assert.equal(h.owners[1].freeCount, 1);
  assert.equal(h.owners[2].calls.tick, 0);
  await h.send({ type: "close-checkpoint", sourceId: 1 });
  assert.ok(h.owners.every((owner) => owner.freeCount === 1));
});

test("checkpoint reviews remain independent of comparison cancellation across asynchronous Wasm initialization", async () => {
  const lab = await createLabHarness();
  lab.element("run-study").emit("click");
  await waitFor(() => lab.posted.length === 1, "Use the public Lab's actual validated comparison job");
  const job = lab.posted[0].job;
  lab.api.enable(false);
  for (const first of ["study", "review"]) {
    let initialize;
    const initialized = new Promise((resolve) => { initialize = resolve; });
    const h = await createCheckpointReviewHarness({ initialize: () => initialized });
    const opening = { type: "open-checkpoint", sourceId: 1, reviewId: 1, file: h.file(), scientific: false };
    const work = h.send(first === "study" ? { id: 20, job } : opening);
    const independent = h.send(first === "study" ? opening : { id: 20, job });
    await h.send({ id: 21, job });
    assert.match(h.messages.find((row) => row.id === 21).error, /comparison/);
    assert.equal(h.owners.length, 0, "No simulation may exist before initialization completes");
    await h.send({ type: "cancel-study", id: 20 });
    initialize();
    await Promise.all([work, independent]);
    assert.equal(h.messages.findLast((row) => row.id === 20).cancelled, true);
    assert.equal(h.owners.length, 1, "A cancelled comparison must not restore either arm");
    const review = h.owners[0];
    assert.equal(h.reply(1).result.frame.identity.tick, "7");
    assert.equal(review.freed, false);
    await h.send({ type: "seek-checkpoint", sourceId: 1, reviewId: 2, tick: "9" });
    assert.equal(h.reply(2).result.frame.identity.tick, "9");
    const comparison = h.send({ id: 22, job });
    await waitFor(() => h.tasks.length, "The new comparison must reach its first observed sample");
    const control = h.owners[1];
    assert.equal(control.freed, false);
    await h.send({ type: "close-checkpoint", sourceId: 1 });
    assert.equal(review.freeCount, 1);
    assert.equal(control.freed, false, "Closing a review cannot release an independent comparison arm");
    await h.send({ type: "cancel-study", id: 22 });
    await h.advanceTask();
    await comparison;
    const completed = h.messages.findLast((row) => row.id === 22);
    assert.equal(completed.cancelled, true);
    assert.ok(h.owners.every((owner) => owner.freeCount === 1));
  }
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

const continuationSource = (identity) => Object.fromEntries(
  ["sessionId", "scientificRevision", "controlRevision", "configRevision", "tick"]
    .map((field) => [field, identity[field]]));

class ContinuationClock {
  time = 1000;
  next = 0;
  timers = new Map();
  setTimeout = (callback, delay = 0) => {
    const id = ++this.next;
    this.timers.set(id, { callback, at: this.time + Math.max(0, Number(delay)) });
    return id;
  };
  clearTimeout = (id) => this.timers.delete(id);
  async advance(milliseconds, dispatch = true) {
    const end = this.time + milliseconds;
    if (dispatch) {
      for (let callbacks = 0; callbacks < 100; callbacks++) {
        const next = [...this.timers].filter(([, timer]) => timer.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
        if (!next) break;
        const [id, timer] = next;
        this.timers.delete(id);
        this.time = timer.at;
        timer.callback();
        await flush();
        assert.ok(callbacks < 99, "a bounded continuation timer cannot form an immediate callback loop");
      }
    }
    this.time = end;
    await flush();
  }
}

function trackedAbortController() {
  const controller = new AbortController(), signal = controller.signal, listeners = new Set();
  const add = signal.addEventListener.bind(signal), remove = signal.removeEventListener.bind(signal);
  signal.addEventListener = (type, callback, options) => {
    if (type === "abort") listeners.add(callback);
    add(type, callback, options);
  };
  signal.removeEventListener = (type, callback, options) => {
    if (type === "abort") listeners.delete(callback);
    remove(type, callback, options);
  };
  return { controller, signal, listeners };
}

async function createOwnerRequestHarness() {
  // Execute the production transport function without starting its unrelated
  // WebGL application. No transport implementation is copied into this fixture.
  const app = await readFile(new URL("web/app.mjs", root), "utf8");
  const begin = app.indexOf("function request("), end = app.indexOf("function reviewRequest(", begin);
  assert.ok(begin >= 0 && end > begin);
  const clock = new ContinuationClock(), requests = new Map(), posted = [];
  const worker = { postMessage(data, transfer) {
    if (this.error) throw this.error;
    posted.push({ data: structuredClone(data), transfer });
  } };
  const context = environment({ clock, requests, worker, nextRequest: 0,
    failed: false, ready: true, latest: { world: { id: 7 } }, replay: { native: null },
    performance: { now: () => clock.time }, setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout });
  runInContext(app.slice(begin, end), context, { filename: "web/app.mjs:request" });
  return { context, clock, requests, posted, worker, request: (...args) => context.request(...args) };
}

test("owner request deadlines and cancellation retire map entries, timers and abort listeners", async () => {
  for (const reason of ["abort", "deadline", "late-success"]) {
    const h = await createOwnerRequestHarness(), abort = trackedAbortController();
    const pending = h.request("recoveryCapture", { previousSource: null }, [], 7,
      { signal: abort.signal, timeoutMs: 15_000 });
    const rejected = assert.rejects(pending, (error) => error.name === (reason === "abort" ? "AbortError" : "TimeoutError"));
    assert.equal(h.posted.length, 1);
    const id = h.posted[0].data.id, entry = h.requests.get(id);
    assert.equal(h.requests.size, 1);
    assert.equal(h.clock.timers.size, 1);
    assert.equal(abort.listeners.size, 1);
    if (reason === "abort") abort.controller.abort();
    else if (reason === "deadline") {
      await h.clock.advance(14_999);
      assert.equal(h.requests.size, 1);
      await h.clock.advance(1);
    } else {
      await h.clock.advance(15_000, false);
      assert.equal(h.requests.size, 1, "the deadline timer has deliberately not been dispatched");
      entry.resolve({ worldId: 7, value: { bytes: new Uint8Array([1]) } });
    }
    await rejected;
    assert.equal(h.requests.size, 0);
    assert.equal(h.clock.timers.size, 0);
    assert.equal(abort.listeners.size, 0);
    entry.resolve({ worldId: 7, value: { late: true } });
    entry.reject(new Error("late failure"));
    assert.equal(h.requests.has(id), false, "the actual reply listener has no waiter for an obsolete result");
    const next = h.request("diagnostics", {}, [], 7);
    const nextId = h.posted.at(-1).data.id;
    assert.ok(nextId > id);
    h.requests.get(nextId).resolve({ worldId: 7, value: "current" });
    assert.equal((await next).value, "current");
  }
});

test("owner request completion and delivery errors share cleanup without changing transferred data", async () => {
  for (const outcome of ["success", "worker-error", "post-error"]) {
    const h = await createOwnerRequestHarness(), abort = trackedAbortController();
    const bytes = new Uint8Array([1, 2]).buffer;
    if (outcome === "post-error") h.worker.error = new Error("postMessage refused");
    const pending = h.request("restore", { bytes, scientific: false }, [bytes], 7,
      { signal: abort.signal, timeoutMs: 15_000 });
    if (outcome === "post-error") await assert.rejects(pending, /postMessage refused/);
    else {
      const posted = h.posted[0], entry = h.requests.get(posted.data.id);
      assert.equal(posted.transfer[0], bytes);
      assert.equal(posted.data.worldId, 7);
      assert.equal(posted.data.action, "restore");
      if (outcome === "success") {
        // Replacement replies can remain retained until their actual frame
        // arrives; resolving that same entry must still release every resource.
        entry.replacement = { worldId: 8, value: { tick: "37" } };
        entry.resolve(entry.replacement);
        assert.equal((await pending).worldId, 8);
      } else {
        entry.reject(new Error("worker refused"));
        await assert.rejects(pending, /worker refused/);
      }
    }
    assert.equal(h.requests.size, 0);
    assert.equal(h.clock.timers.size, 0);
    assert.equal(abort.listeners.size, 0);
    abort.controller.abort();
    assert.equal(h.requests.size, 0);
  }
});

test("owner request rejects cancelled and invalid bounded admissions before sending", async () => {
  const h = await createOwnerRequestHarness(), abort = trackedAbortController();
  abort.controller.abort();
  await assert.rejects(h.request("recoveryCapture", {}, [], 7,
    { signal: abort.signal, timeoutMs: 15_000 }), (error) => error.name === "AbortError");
  for (const timeoutMs of [0, -1, 0.1, NaN, Infinity, 2_147_483_648]) {
    await assert.rejects(h.request("recoveryCapture", {}, [], 7, { timeoutMs }), /deadline/);
  }
  h.context.performance.now = () => Infinity;
  await assert.rejects(h.request("recoveryCapture", {}, [], 7, { timeoutMs: 15_000 }), /clock/);
  assert.equal(h.posted.length, 0);
  assert.equal(h.requests.size, 0);
  assert.equal(h.clock.timers.size, 0);
  assert.equal(abort.listeners.size, 0);
});

test("the public workbench transport forwards cancellation and deadlines through ordinary and scenario requests", async () => {
  const app = await readFile(new URL("web/app.mjs", root), "utf8");
  const begin = app.indexOf("const desk = workbench({") + "const desk = workbench({".length;
  const end = app.indexOf("  rendererStatus()", begin);
  assert.ok(begin >= "const desk = workbench({".length && end > begin);
  for (const action of ["recoveryCapture", "scenario"]) {
    const h = await createOwnerRequestHarness(), abort = trackedAbortController(), assets = [];
    h.context.visualAssets = { async loadScenario(id) { assets.push(id); } };
    runInContext("globalThis.workbenchTransport = ({" + app.slice(begin, end) + "});", h.context,
      { filename: "web/app.mjs:workbench-request" });
    const pending = h.context.workbenchTransport.request(action, { scenario: "meadow" }, [], 7,
      { signal: abort.signal, timeoutMs: 15_000 });
    const rejected = assert.rejects(pending, (error) => error.name === "AbortError");
    await flush();
    assert.equal(h.posted.length, 1);
    assert.equal(h.posted[0].data.action, action);
    assert.equal(h.clock.timers.size, 1);
    assert.equal(abort.listeners.size, 1);
    assert.deepEqual(assets, action === "scenario" ? ["meadow"] : []);
    abort.controller.abort();
    await rejected;
    assert.equal(h.requests.size, 0);
    assert.equal(h.clock.timers.size, 0);
    assert.equal(abort.listeners.size, 0);
  }
});

// A controlled transactional backend for the real shared storage adapter. A
// request can succeed before its transaction commits or aborts; these fixtures
// do not qualify a browser's actual IndexedDB implementation or WASM codec.
class ManualIndexedDbFixture {
  constructor(stored, recovery) {
    this.stored = stored;
    this.recovery = recovery;
    this.opens = 0;
    this.closes = 0;
    this.storeExists = stored !== undefined || recovery !== undefined;
    this.transactions = [];
    this.queued = [];
    this.ready = [];
    this.active = null;
  }
  open(name, version) {
    assert.equal(name, "scriptbots-continuations");
    assert.equal(version, 2);
    this.opens++;
    if (this.openError) throw this.openError;
    const factory = this;
    const database = {
      objectStoreNames: { contains: (name) => {
        assert.equal(name, "continuations");
        return factory.storeExists;
      } },
      createObjectStore(name) {
        assert.equal(name, "continuations");
        factory.storeExists = true;
      },
      close() { factory.closes++; },
      transaction(name, mode) {
        assert.equal(name, "continuations");
        const transaction = {
          mode, requests: [], operations: [], candidates: new Map(), finished: false, error: null,
          objectStore() {
            function issue(operation) {
              const request = { operation, result: undefined, error: null };
              transaction.requests.push(request);
              transaction.lastRequest = request;
              factory.admit();
              return request;
            }
            return {
              get(key) {
                assert.ok(["latest", "recovery"].includes(key), "browser continuations cannot access native command recovery");
                transaction.operations.push({ type: "get", key });
                return issue(() => transaction.candidates.has(key) ? transaction.candidates.get(key)
                  : key === "latest" ? factory.stored : factory.recovery);
              },
              put(value, key) {
                assert.ok(["latest", "recovery"].includes(key));
                assert.equal(mode, "readwrite");
                if (factory.writeError) throw factory.writeError;
                transaction.operations.push({ type: "put", key });
                const copy = structuredClone(value);
                return issue(() => { transaction.candidates.set(key, copy); return key; });
              },
            };
          },
          succeed() {
            assert.equal(factory.active, transaction);
            assert.equal(transaction.finished, false);
            while (transaction.requests.length && !transaction.finished) {
              const request = transaction.requests.shift();
              request.result = request.operation();
              request.onsuccess();
            }
          },
          complete() {
            assert.equal(factory.active, transaction);
            assert.equal(transaction.finished, false);
            assert.equal(transaction.requests.length, 0);
            if (transaction.candidates.has("latest")) factory.stored = transaction.candidates.get("latest");
            if (transaction.candidates.has("recovery")) factory.recovery = transaction.candidates.get("recovery");
            transaction.finished = true;
            transaction.oncomplete();
            factory.active = null;
            factory.admit();
          },
          abort(error = new DOMException("Controlled abort", "AbortError")) {
            if (transaction.finished) throw new DOMException("Transaction finished", "InvalidStateError");
            transaction.finished = true;
            transaction.error = error;
            transaction.deliverAbort = () => {
              transaction.onerror?.();
              transaction.onabort();
              if (factory.active === transaction) factory.active = null;
              factory.queued = factory.queued.filter((row) => row !== transaction);
              factory.admit();
            };
            if (!factory.stallAbort) queueMicrotask(transaction.deliverAbort);
          },
        };
        factory.transactions.push(transaction);
        factory.queued.push(transaction);
        return transaction;
      },
    };
    const request = { result: database, error: null,
      transaction: { abort() { factory.upgradeAborted = true; } } };
    this.lastOpen = request;
    queueMicrotask(() => {
      if (factory.stallOpen) return;
      request.onupgradeneeded();
      request.onsuccess();
    });
    return request;
  }
  admit() {
    this.active ??= this.queued.shift() ?? null;
    if (!this.active || this.active.notified || !this.active.requests.length) return;
    this.active.notified = true;
    this.ready.push(this.active);
  }
  async nextTransaction() {
    await waitFor(() => this.ready.length > 0, "The public adapter must reach the real canonical storage transaction");
    return this.ready.shift();
  }
  async commitNext() {
    const transaction = await this.nextTransaction();
    transaction.succeed();
    if (!transaction.finished) transaction.complete();
    await flush();
    return transaction;
  }
}

function manualContinuationRecord(state = {}, extra = {}) {
  const owner = new OwnerFixture(state), identity = owner.identity();
  return { schema: "scriptbots.browser-continuation.v1", tick: identity.tick,
    source: continuationSource(identity), savedAt: "2026-12-08T00:00:00.000Z",
    blob: new Blob([owner.checkpoint()]), ...extra };
}

function browserRecoveryRecord(state = {}, extra = {}) {
  return { ...manualContinuationRecord(state), schema: "scriptbots.browser-recovery.v1",
    writeToken: "a".repeat(32), ...extra };
}

async function createBrowserContinuationHarness({ stored, recovery, settings = {}, intercept } = {}) {
  const simulation = await createSimulationHarness();
  const elements = new Map(["save", "refresh", "restore", "status", "detail"]
    .map((suffix) => ["browser-continuation-" + suffix, new ElementFixture()]));
  for (const suffix of ["enabled", "refresh", "restore", "retry", "status", "detail"]) {
    elements.set("browser-recovery-" + suffix, new ElementFixture());
  }
  const element = (suffix) => elements.get("browser-continuation-" + suffix);
  const recoveryElement = (suffix) => elements.get("browser-recovery-" + suffix);
  const factory = new ManualIndexedDbFixture(stored, recovery), requests = [], failures = [], busyChanges = [];
  const clock = new ContinuationClock();
  const state = { enabled: true, visible: true, documentVisible: true, readOnly: false, busy: false, native: null,
    frame: simulation.frame, ...settings };
  // The adapter's scheduling clock is independent of the owner's drive loop.
  // Advancing recovery cadence must never simulate RAF or scientific ticks.
  const context = environment({ indexedDB: factory,
    document: { hidden: !state.documentVisible, getElementById: (id) => elements.get(id) },
    performance: { now: () => clock.time }, setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout });
  const { browserContinuation } = await loadModule("web/lib/browser-continuation.mjs", context);
  let api;
  const request = async (action, data = {}, transfer = [], worldId, options) => {
    const issued = { action, data: structuredClone(data), worldId, transferCount: transfer.length, options };
    if (action === "restore") assert.equal(transfer[0], data.bytes, "restore transfers the exact retained bytes");
    requests.push(issued);
    const proceed = async () => {
      const response = await simulation.request(action, data, worldId);
      if (action === "restore") {
        simulation.send({ type: "ack" });
        state.frame = simulation.messages.findLast(({ type }) => type === "frame");
        api?.sync();
      }
      return response;
    };
    return intercept ? intercept(issued, proceed) : proceed();
  };
  const runAction = async (action) => {
    if (state.busy || !state.enabled) return;
    state.busy = true;
    api?.sync();
    try { await action(); }
    catch (error) { failures.push(error); }
    finally { state.busy = false; api?.sync(); }
  };
  api = browserContinuation({ request, runAction, getContext: () => state,
    onBusyChange: (busy) => busyChanges.push(busy) });
  api.sync();
  return { simulation, factory, state, requests, failures, api, element, recoveryElement, context, clock, busyChanges,
    status: () => element("status").dataset.state,
    recoveryStatus: () => recoveryElement("status").dataset.state,
    change(values) {
      Object.assign(state, values);
      context.document.hidden = !state.documentVisible;
      api.sync();
    },
    async settled(expected) {
      await waitFor(() => element("status").dataset.state === expected && !state.busy,
        "The browser continuation operation must settle as " + expected);
      assert.deepEqual(failures, [], "the public adapter must report storage errors in its own panel");
    },
    async discover() {
      element("refresh").emit("click");
      await factory.commitNext();
      await this.settled(factory.stored ? "saved" : "empty");
    },
    async recoverySettled(expected) {
      await waitFor(() => recoveryElement("status").dataset.state === expected && !state.busy && !api.pending,
        "The browser recovery operation must settle as " + expected);
      assert.deepEqual(failures, []);
    },
    async enableRecovery() {
      recoveryElement("enabled").checked = true;
      recoveryElement("enabled").emit("change");
      await factory.commitNext();
      await clock.advance(0);
      await factory.commitNext();
      await this.recoverySettled("enabled");
    },
  };
}

test("public browser discovery and full-owner save/restore use the canonical committed slot", async () => {
  const previous = manualContinuationRecord({ tick: 37 });
  const h = await createBrowserContinuationHarness({ stored: previous });
  const original = h.simulation.owners[0];
  assert.equal(h.factory.opens, 0, "opening the Lab cannot silently read or write browser storage");
  assert.deepEqual(h.requests, []);
  await h.discover();
  assert.deepEqual(h.requests.map(({ action }) => action), ["checkpointLimit"]);
  assert.equal(h.simulation.owners.length, 1, "discovering a stored cut cannot replace the current owner");
  assert.equal(h.element("detail").dataset.tick, "37");
  assert.equal(h.element("detail").dataset.sessionId, previous.source.sessionId);
  assert.equal(h.element("restore").disabled, false);
  original.state.scientificRevision = "9007199254740993";
  original.state.pauseReason = "Tick 7: population 2 at or below 3";
  original.state.rules = { auto_pause_population_below: 3 };
  h.change({ frame: { ...original.frame(), world: h.state.frame.world } });
  const savedState = structuredClone(original.state), savedIdentity = original.identity();
  h.element("save").emit("click");
  const transaction = await h.factory.nextTransaction();
  assert.equal(transaction.mode, "readwrite");
  transaction.succeed();
  await flush();
  assert.equal(h.status(), "saving", "request success cannot claim a browser save");
  assert.equal(h.factory.stored, previous);
  assert.equal(h.element("save").disabled, true);
  transaction.complete();
  await h.settled("saved");
  const saved = h.factory.stored;
  assert.equal(saved.schema, "scriptbots.browser-continuation.v1");
  assert.equal(saved.tick, "7");
  assert.deepEqual(saved.source, continuationSource(savedIdentity));
  assert.deepEqual(JSON.parse(await saved.blob.text()), savedState);
  assert.deepEqual(original.state, savedState);
  assert.equal(original.calls.tick, 0);
  assert.equal(original.calls.setSpeed, 0);
  assert.equal(h.requests.find(({ action }) => action === "save").worldId, 1);

  // The observed immutable Blob remains the user's restore choice even if a
  // second tab subsequently replaces the shared slot.
  h.factory.stored = manualContinuationRecord({ tick: 91, sessionId: "91" });
  const replacement = await h.simulation.request("scenario", { scenario: "meadow" });
  h.simulation.send({ type: "ack" });
  h.change({ frame: h.simulation.messages.findLast(({ type }) => type === "frame") });
  assert.equal(replacement.worldId, 2);
  const liveReplacement = h.simulation.owners.at(-1);
  h.element("restore").emit("click");
  await waitFor(() => h.requests.some(({ action }) => action === "restore"), "Explicit restore must reach the worker");
  await h.settled("saved");
  const restored = h.simulation.owners.at(-1), restore = h.requests.find(({ action }) => action === "restore");
  assert.equal(restore.worldId, 2, "restoring targets the originally observed current local owner");
  assert.equal(restore.data.scientific, false);
  assert.equal(restore.transferCount, 1);
  assert.deepEqual(restore.data.storedRecord, { schema: saved.schema, tick: saved.tick, source: saved.source });
  assert.equal(restore.data.label, "Browser continuation");
  assert.equal(liveReplacement.freed, true);
  assert.deepEqual(restored.state, savedState);
  assert.deepEqual(restored.identity(), savedIdentity);
  assert.equal(restored.calls.tick, 0);
  assert.equal(restored.calls.setSpeed, 0);
  assert.equal(h.state.frame.playback.paused, true);
  assert.equal(h.state.frame.autoPauseReason, savedState.pauseReason);
  assert.equal(h.factory.stored.tick, "91", "restore cannot overwrite another tab's newer slot");
  assert.match(h.element("status").textContent, /Restored.*paused/);
});

test("public browser discovery bounds and validates metadata before allocating or decoding bytes", async () => {
  let materialized = 0;
  class UnreadableBlob extends Blob {
    async arrayBuffer() { materialized++; throw new Error("Invalid metadata reached checkpoint bytes"); }
  }
  for (const stored of [
    manualContinuationRecord({}, { schema: "scriptbots.browser-continuation.v2" }),
    manualContinuationRecord({}, { tick: "8" }),
    manualContinuationRecord({}, { blob: new UnreadableBlob([new Uint8Array(1024 * 1024 + 1)]) }),
    manualContinuationRecord({}, { blob: new UnreadableBlob([]) }),
  ]) {
    const h = await createBrowserContinuationHarness({ stored });
    h.element("refresh").emit("click");
    await h.factory.commitNext();
    await h.settled("error");
    assert.equal(h.element("restore").disabled, true);
    h.element("restore").emit("click");
    await flush();
    assert.equal(h.simulation.owners.length, 1);
    assert.equal(h.requests.some(({ action }) => action === "restore"), false);
    assert.equal(h.factory.stored, stored);
  }
  assert.equal(materialized, 0);
});

test("public browser saves report quota and storage refusal without losing the previous slot", async () => {
  for (const failure of ["quota", "permission"]) {
    const previous = manualContinuationRecord({ tick: 37 });
    const h = await createBrowserContinuationHarness({ stored: previous });
    await h.discover();
    const owner = h.simulation.owners[0], before = structuredClone(owner.state);
    if (failure === "permission") h.factory.openError = new DOMException("Permission refused", "SecurityError");
    h.element("save").emit("click");
    if (failure === "quota") {
      const transaction = await h.factory.nextTransaction();
      transaction.succeed();
      assert.equal(h.status(), "saving");
      transaction.abort(new DOMException("Quota refused at commit", "QuotaExceededError"));
    }
    await h.settled("error");
    assert.match(h.element("status").textContent, failure === "quota" ? /quota/i : /permission|unavailable/i);
    assert.equal(h.factory.stored, previous);
    assert.equal(h.element("detail").dataset.tick, "37");
    assert.equal(h.element("restore").disabled, false, "an earlier observed copy remains available after a failed replacement");
    assert.deepEqual(owner.state, before);
    assert.equal(owner.freed, false);
    assert.equal(owner.calls.tick, 0);
    assert.equal(owner.calls.setSpeed, 0);
  }
});

test("hiding a public browser save aborts its uncommitted write and retains the previous slot", async () => {
  const previous = manualContinuationRecord({ tick: 37 });
  const h = await createBrowserContinuationHarness({ stored: previous });
  await h.discover();
  h.factory.stallAbort = true;
  h.element("save").emit("click");
  const transaction = await h.factory.nextTransaction();
  transaction.succeed();
  h.change({ visible: false });
  assert.equal(transaction.finished, true, "source/view cancellation must reach the real storage transaction");
  assert.equal(h.status(), "cancelled");
  assert.equal(h.state.busy, true, "an unsettled abort retains its in-flight admission");
  assert.equal(h.factory.stored, previous);
  transaction.lastRequest.onsuccess();
  transaction.deliverAbort();
  await h.settled("cancelled");
  assert.equal(h.factory.stored, previous);
  assert.equal(h.simulation.owners.length, 1);
  assert.equal(h.simulation.owners[0].freed, false);
  h.change({ visible: true });
  assert.equal(h.factory.transactions.length, 2, "returning to the Lab cannot retry a cancelled save implicitly");
  assert.equal(h.element("save").disabled, false);
});

test("a public save reply arriving after owner replacement cannot write the earlier owner's slot", async () => {
  let captured = false, release;
  const waiting = new Promise((resolve) => { release = resolve; });
  const previous = manualContinuationRecord({ tick: 37 });
  const h = await createBrowserContinuationHarness({ stored: previous, intercept: async (issued, proceed) => {
    const response = await proceed();
    if (issued.action === "save") { captured = true; await waiting; }
    return response;
  } });
  await h.discover();
  h.element("save").emit("click");
  await waitFor(() => captured, "Save must capture the owner before its delayed reply");
  await h.simulation.request("scenario", { scenario: "meadow" });
  h.simulation.send({ type: "ack" });
  h.change({ frame: h.simulation.messages.findLast(({ type }) => type === "frame") });
  release();
  await h.settled("cancelled");
  assert.equal(h.factory.stored, previous);
  assert.equal(h.factory.transactions.length, 1, "the obsolete save cannot reach a write transaction");
  assert.equal(h.simulation.owners.length, 2);
  assert.equal(h.simulation.owners.at(-1).freed, false);
  assert.equal(h.simulation.owners.at(-1).calls.setSpeed, 0);
});

test("hidden discovery ignores late IndexedDB reads without installing a checkpoint", async () => {
  const previous = manualContinuationRecord({ tick: 37 });
  const h = await createBrowserContinuationHarness({ stored: previous });
  h.element("refresh").emit("click");
  const transaction = await h.factory.nextTransaction(), lateRead = transaction.lastRequest;
  h.change({ visible: false });
  lateRead.result = previous;
  lateRead.onsuccess();
  await h.settled("cancelled");
  assert.equal(h.element("detail").dataset.tick, "");
  assert.equal(h.element("restore").disabled, true);
  assert.equal(h.requests.some(({ action }) => ["save", "restore"].includes(action)), false);
  assert.equal(h.simulation.owners.length, 1);
  assert.equal(h.factory.stored, previous);
  h.change({ visible: true });
  assert.equal(h.factory.transactions.length, 1);
  await h.discover();
  assert.equal(h.element("detail").dataset.tick, "37");
});

test("delayed browser checkpoint bytes cannot restore into a replacement owner or hidden view", async () => {
  for (const change of ["owner", "hidden"]) {
    let reading = false, release;
    const waiting = new Promise((resolve) => { release = resolve; });
    class DelayedBlob extends Blob {
      async arrayBuffer() { reading = true; await waiting; return super.arrayBuffer(); }
    }
    const original = manualContinuationRecord({ tick: 37 });
    const stored = { ...original, blob: new DelayedBlob([original.blob]) };
    const h = await createBrowserContinuationHarness({ stored });
    await h.discover();
    assert.equal(reading, false, "metadata discovery does not allocate checkpoint bytes");
    h.element("restore").emit("click");
    await waitFor(() => reading, "Restore must wait for the retained checkpoint bytes");
    if (change === "owner") {
      await h.simulation.request("scenario", { scenario: "meadow" });
      h.simulation.send({ type: "ack" });
      h.change({ frame: h.simulation.messages.findLast(({ type }) => type === "frame") });
    } else h.change({ visible: false });
    const owner = h.simulation.owners.at(-1), before = structuredClone(owner.state);
    release();
    await h.settled("cancelled");
    assert.equal(h.requests.some(({ action }) => action === "restore"), false);
    assert.deepEqual(owner.state, before);
    assert.equal(owner.freed, false);
    assert.equal(owner.calls.tick, 0);
    assert.equal(owner.calls.setSpeed, 0);
    assert.equal(h.factory.stored, stored);
  }
});

test("an admitted browser restore may complete after hiding and is never reported as undone", async () => {
  let admitted = false, release;
  const waiting = new Promise((resolve) => { release = resolve; });
  const stored = manualContinuationRecord({ tick: 37, pauseReason: "Tick 37: population 2 at or below 3" });
  const h = await createBrowserContinuationHarness({ stored, intercept: async (issued, proceed) => {
    const response = await proceed();
    if (issued.action === "restore") { admitted = true; await waiting; }
    return response;
  } });
  await h.discover();
  h.element("restore").emit("click");
  await waitFor(() => admitted, "The actual worker must install the candidate before its delayed reply");
  h.change({ visible: false });
  assert.equal(h.status(), "cancelled");
  assert.match(h.element("status").textContent, /already requested.*may still complete/i);
  release();
  await h.settled("cancelled");
  const owner = h.simulation.owners.at(-1);
  assert.equal(h.simulation.owners[0].freed, true);
  assert.equal(owner.state.tick, 37);
  assert.equal(owner.state.speed, 0);
  assert.equal(owner.state.pauseReason, "Tick 37: population 2 at or below 3");
  assert.equal(owner.calls.setSpeed, 0);
  assert.equal(h.requests.filter(({ action }) => action === "restore").length, 1);
  assert.equal(h.factory.stored, stored);
});

test("public browser storage controls remain isolated from native, historical, hidden and busy contexts", async () => {
  for (const settings of [{ native: { mode: "live", sourceId: "native-owner" } },
    { native: { mode: "checkpoint", sourceId: "native-cut" } },
    { enabled: false }, { visible: false }, { busy: true }]) {
    const h = await createBrowserContinuationHarness({ stored: manualContinuationRecord(), settings });
    const owner = h.simulation.owners[0], before = structuredClone(owner.state);
    for (const action of ["save", "refresh", "restore"]) {
      assert.equal(h.element(action).disabled, true);
      h.element(action).emit("click");
    }
    await flush();
    assert.deepEqual(h.requests, []);
    assert.equal(h.factory.opens, 0);
    assert.deepEqual(owner.state, before);
    assert.equal(owner.freed, false);
  }
  const h = await createBrowserContinuationHarness({ stored: manualContinuationRecord({ tick: 37 }) });
  h.simulation.send({ type: "ack" });
  h.simulation.send({ type: "speed", value: 4, worldId: 1 });
  h.change({ frame: h.simulation.messages.findLast(({ type }) => type === "frame") });
  assert.equal(h.element("save").disabled, true);
  h.element("save").emit("click");
  await h.discover();
  assert.equal(h.requests.some(({ action }) => action === "save"), false);
  assert.equal(h.element("restore").disabled, false, "an explicit stored restore can replace a running local owner");
  h.element("restore").emit("click");
  await waitFor(() => h.requests.some(({ action }) => action === "restore"), "Explicit restore must be dispatched");
  await h.settled("saved");
  assert.equal(h.state.frame.playback.paused, true);
  assert.equal(h.simulation.owners.at(-1).state.tick, 37);
});

test("public automatic recovery captures running owner state ahead of display on one thirty-second timer", async () => {
  const manual = manualContinuationRecord({ tick: 91 });
  const h = await createBrowserContinuationHarness({ stored: manual });
  const owner = h.simulation.owners[0];
  h.simulation.send({ type: "ack" });
  h.simulation.send({ type: "speed", value: 4, worldId: 1 });
  h.change({ frame: h.simulation.messages.findLast(({ type }) => type === "frame") });
  owner.state.tick = 19;
  owner.state.scientificRevision = 23;
  const before = structuredClone(owner.state), calls = { ...owner.calls };
  assert.equal(h.recoveryStatus(), "off");
  assert.equal(h.factory.opens, 0);
  assert.equal(h.clock.timers.size, 0, "recovery does not schedule until explicitly enabled");
  assert.deepEqual(h.busyChanges, []);
  await h.enableRecovery();
  const captured = h.requests.find(({ action }) => action === "recoveryCapture");
  assert.equal(captured.worldId, 1);
  assert.equal(captured.options.timeoutMs, 15_000);
  assert.ok(captured.options.signal instanceof AbortSignal);
  assert.equal(captured.data.previousSource, null);
  assert.equal(h.state.frame.identity.tick, "7", "the displayed observation intentionally trails the actual owner");
  assert.equal(h.factory.recovery.tick, "19");
  assert.deepEqual(h.factory.recovery.source, continuationSource(owner.identity()));
  assert.deepEqual(JSON.parse(await h.factory.recovery.blob.text()), before);
  assert.equal(h.factory.recovery.schema, "scriptbots.browser-recovery.v1");
  assert.equal(h.factory.stored, manual);
  assert.equal(h.recoveryElement("detail").dataset.tick, "19");
  assert.equal(h.recoveryElement("enabled").checked, true);
  assert.deepEqual(owner.state, before);
  assert.equal(owner.calls.setSpeed, calls.setSpeed);
  assert.equal(owner.calls.tick, calls.tick);
  assert.equal(h.clock.timers.size, 1);
  const saved = h.factory.recovery;
  for (let publication = 0; publication < 10; publication++) {
    h.change({ frame: { ...structuredClone(h.state.frame), identity: { ...h.state.frame.identity,
      publicationRevision: String(publication + 100) } } });
  }
  assert.equal(h.recoveryElement("enabled").checked, true, "new frame objects retain the same owner's opt-in");
  assert.equal(h.clock.timers.size, 1, "frame publication cannot accumulate automatic timers");
  await h.clock.advance(29_999);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, 1);
  await h.clock.advance(1);
  await h.recoverySettled("enabled");
  const unchanged = h.requests.filter(({ action }) => action === "recoveryCapture").at(-1);
  assert.deepEqual(unchanged.data.previousSource, saved.source, "cadence compares with committed storage, not stale UI counters");
  assert.equal(owner.calls.checkpoint, calls.checkpoint + 1);
  assert.equal(h.factory.recovery, saved);
  assert.equal(h.factory.transactions.length, 2);
  owner.state.configRevision = "9007199254740993";
  owner.state.controlRevision++;
  await h.clock.advance(30_000);
  await h.factory.commitNext();
  await h.recoverySettled("enabled");
  assert.equal(h.factory.recovery.tick, "19");
  assert.equal(h.factory.recovery.source.configRevision, "9007199254740993");
  assert.equal(owner.calls.checkpoint, calls.checkpoint + 2);
  assert.equal(owner.calls.setSpeed, calls.setSpeed);
  assert.equal(owner.calls.tick, calls.tick);
  assert.equal(h.factory.stored, manual);
  h.change({ enabled: false });
  assert.equal(h.clock.timers.size, 0);
});

test("public recovery discovery is read-only and restores its exact observed owner paused without opting in", async () => {
  const manual = manualContinuationRecord({ tick: 91 });
  const { writeToken: _token, ...legacy } = browserRecoveryRecord({ tick: 37, speed: 4, controlRevision: 21 });
  const h = await createBrowserContinuationHarness({ stored: manual, recovery: legacy });
  h.recoveryElement("refresh").emit("click");
  const read = await h.factory.nextTransaction();
  assert.equal(read.mode, "readonly");
  read.succeed();
  read.complete();
  await h.recoverySettled("off");
  assert.deepEqual(read.operations, [{ type: "get", key: "recovery" }]);
  assert.equal(h.factory.recovery, legacy);
  assert.equal(Object.hasOwn(legacy, "writeToken"), false, "discovery cannot adopt another tab's replacement authority");
  assert.equal(h.recoveryElement("detail").dataset.tick, "37");
  assert.equal(h.recoveryElement("restore").disabled, false);
  assert.equal(h.requests.some(({ action }) => action === "recoveryCapture"), false);
  const foreign = browserRecoveryRecord({ tick: 91, sessionId: "91" }, { writeToken: "b".repeat(32) });
  h.factory.recovery = foreign;
  h.recoveryElement("restore").emit("click");
  await waitFor(() => h.requests.some(({ action }) => action === "restore"), "Explicit recovery restore must reach the worker");
  await h.recoverySettled("off");
  const restored = h.simulation.owners.at(-1), request = h.requests.find(({ action }) => action === "restore");
  assert.equal(request.worldId, 1);
  assert.equal(request.data.label, "Browser recovery");
  assert.deepEqual(request.data.storedRecord, { schema: legacy.schema, tick: "37", source: legacy.source });
  assert.equal(restored.state.tick, 37);
  assert.equal(restored.state.speed, 0);
  assert.equal(restored.state.controlRevision, 22, "a running saved owner is paused after validating its original cut");
  assert.equal(restored.calls.tick, 0);
  assert.equal(h.recoveryElement("enabled").checked, false);
  assert.equal(h.clock.timers.size, 0);
  assert.equal(h.factory.recovery, foreign);
  assert.equal(h.factory.stored, manual);
  assert.match(h.recoveryElement("status").textContent, /Restored recovery.*paused/);
});

test("public automatic recovery suspends across hidden, historical and manual-busy views without frame-driven work", async () => {
  const h = await createBrowserContinuationHarness();
  await h.enableRecovery();
  const owner = h.simulation.owners[0];
  let tick = 7;
  for (const suspension of [{ documentVisible: false }, { readOnly: true }, { busy: true }]) {
    const captures = h.requests.filter(({ action }) => action === "recoveryCapture").length;
    h.change(suspension);
    assert.equal(h.recoveryStatus(), "suspended");
    assert.equal(h.recoveryElement("enabled").checked, true);
    owner.state.tick = ++tick;
    owner.state.scientificRevision++;
    await h.clock.advance(90_000);
    assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, captures);
    assert.equal(h.clock.timers.size, 0);
    h.change({ documentVisible: true, readOnly: false, busy: false, visible: false });
    assert.equal(h.recoveryStatus(), "enabled", "a visible local World keeps recovery active when Lab is closed");
    assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, captures,
      "sync schedules recovery but does not run it in the frame callback");
    await h.clock.advance(0);
    await h.factory.commitNext();
    await h.recoverySettled("enabled");
    assert.equal(h.factory.recovery.tick, String(tick));
  }
  h.change({ visible: true, native: { mode: "live", sourceId: "native-owner" } });
  assert.equal(h.recoveryElement("enabled").checked, false);
  assert.equal(h.recoveryStatus(), "off");
  const captures = h.requests.filter(({ action }) => action === "recoveryCapture").length;
  h.change({ native: null });
  await h.clock.advance(90_000);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, captures);
  assert.equal(h.recoveryElement("enabled").checked, false, "returning from native observation requires fresh opt-in");
});

test("public async recovery keeps one admission and cancels hidden late capture before IndexedDB", async () => {
  let captured = false, release, captureSignal;
  const waiting = new Promise((resolve) => { release = resolve; });
  const manual = manualContinuationRecord({ tick: 91 });
  const h = await createBrowserContinuationHarness({ stored: manual, intercept: async (issued, proceed) => {
    const response = await proceed();
    if (issued.action === "recoveryCapture") {
      captured = true;
      captureSignal = issued.options.signal;
      await waiting;
    }
    return response;
  } });
  h.recoveryElement("enabled").checked = true;
  h.recoveryElement("enabled").emit("change");
  await h.factory.commitNext();
  await h.clock.advance(0);
  await waitFor(() => captured, "The recovery worker response must be pending");
  assert.equal(h.api.pending, true);
  assert.equal(h.recoveryStatus(), "saving");
  for (const action of ["save", "refresh", "restore"]) {
    assert.equal(h.element(action).disabled, true);
    h.element(action).emit("click");
  }
  for (let index = 0; index < 20; index++) h.change({ frame: structuredClone(h.state.frame) });
  await h.clock.advance(60_000);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, 1);
  assert.equal(h.factory.transactions.length, 1, "no storage write exists until the asynchronous capture is admitted");
  h.change({ documentVisible: false });
  h.change({ documentVisible: true });
  assert.equal(captureSignal.aborted, true);
  release();
  await h.recoverySettled("enabled");
  assert.equal(h.factory.transactions.length, 1);
  assert.equal(h.factory.recovery, undefined);
  assert.equal(h.factory.stored, manual);
  assert.equal(h.simulation.owners[0].calls.tick, 0);
  assert.equal(h.simulation.owners[0].calls.setSpeed, 0);
  assert.ok(h.busyChanges.includes(true) && h.busyChanges.at(-1) === false);
  h.change({ enabled: false });
});

test("public recovery quota faults retain the prior source and retry without silently adopting another tab", async () => {
  const h = await createBrowserContinuationHarness({ stored: manualContinuationRecord({ tick: 91 }) });
  await h.enableRecovery();
  const saved = h.factory.recovery, owner = h.simulation.owners[0];
  owner.state.tick = 8;
  owner.state.scientificRevision++;
  await h.clock.advance(30_000);
  const transaction = await h.factory.nextTransaction();
  transaction.succeed();
  transaction.abort(new DOMException("Quota refused", "QuotaExceededError"));
  await h.recoverySettled("error");
  assert.equal(h.factory.recovery, saved);
  assert.match(h.recoveryElement("status").textContent, /quota/i);
  assert.equal(h.recoveryElement("retry").textContent, "Retry recovery");
  const captures = h.requests.filter(({ action }) => action === "recoveryCapture").length;
  await h.clock.advance(120_000);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, captures);
  const foreign = browserRecoveryRecord({ tick: 77, sessionId: "77" }, { writeToken: "b".repeat(32) });
  h.factory.recovery = foreign;
  const count = h.factory.transactions.length;
  h.recoveryElement("retry").emit("click");
  await flush();
  assert.equal(h.factory.transactions.length, count, "quota retry keeps the original CAS observation");
  await h.clock.advance(0);
  const refused = await h.factory.commitNext();
  assert.equal(refused.finished, true);
  await h.recoverySettled("error");
  assert.deepEqual(refused.operations, [{ type: "get", key: "recovery" }]);
  assert.equal(h.factory.recovery, foreign);
  assert.match(h.recoveryElement("retry").textContent, /Use this world/);
  const lastCapture = h.requests.filter(({ action }) => action === "recoveryCapture").at(-1);
  assert.deepEqual(lastCapture.data.previousSource, saved.source, "a refused capture never advances the last committed source");
  h.recoveryElement("retry").emit("click");
  const observe = await h.factory.commitNext();
  assert.equal(observe.mode, "readwrite");
  assert.deepEqual(observe.operations, [{ type: "get", key: "recovery" }]);
  await h.clock.advance(0);
  await h.factory.commitNext();
  await h.recoverySettled("enabled");
  assert.equal(h.factory.recovery.tick, "8");
  assert.equal(h.factory.recovery.source.sessionId, owner.identity().sessionId);
  assert.equal(h.factory.stored.tick, "91");
  h.change({ enabled: false });
});

test("public recovery capture failures latch until retry and never enqueue a hidden restart", async () => {
  let failCapture = true;
  const h = await createBrowserContinuationHarness({ intercept: async (issued, proceed) => {
    if (issued.action === "recoveryCapture" && failCapture) throw new DOMException("Owner request deadline", "TimeoutError");
    return proceed();
  } });
  h.recoveryElement("enabled").checked = true;
  h.recoveryElement("enabled").emit("change");
  await h.factory.commitNext();
  await h.clock.advance(0);
  await h.recoverySettled("error");
  const attempts = h.requests.filter(({ action }) => action === "recoveryCapture").length;
  assert.equal(h.factory.transactions.length, 1);
  h.change({ documentVisible: false });
  await h.clock.advance(90_000);
  h.change({ documentVisible: true });
  await h.clock.advance(90_000);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, attempts);
  assert.equal(h.factory.recovery, undefined);
  failCapture = false;
  h.recoveryElement("retry").emit("click");
  await flush();
  await h.clock.advance(0);
  await h.factory.commitNext();
  await h.recoverySettled("enabled");
  assert.equal(h.factory.recovery.tick, "7");
  h.change({ enabled: false });
});

test("turning recovery off aborts initial observation and an admitted write without claiming a save", async () => {
  for (const stage of ["observe", "write"]) {
    const previous = browserRecoveryRecord({ tick: 37 });
    const h = await createBrowserContinuationHarness({ recovery: previous });
    h.recoveryElement("enabled").checked = true;
    h.recoveryElement("enabled").emit("change");
    let transaction = await h.factory.nextTransaction();
    if (stage === "write") {
      transaction.succeed();
      transaction.complete();
      await flush();
      await h.clock.advance(0);
      transaction = await h.factory.nextTransaction();
      transaction.succeed();
    }
    assert.equal(h.recoveryElement("enabled").disabled, false, "the user can stop their own pending automatic work");
    h.recoveryElement("enabled").checked = false;
    h.recoveryElement("enabled").emit("change");
    await waitFor(() => !h.api.pending && !h.state.busy, "the disabled operation must finish cancellation");
    assert.equal(h.factory.recovery, previous);
    assert.equal(h.recoveryElement("enabled").checked, false);
    assert.equal(h.clock.timers.size, 0);
    assert.equal(transaction.finished, true);
    assert.equal(h.simulation.owners.length, 1);
    assert.equal(h.simulation.owners[0].calls.tick, 0);
    assert.equal(h.simulation.owners[0].calls.setSpeed, 0);
  }
});

test("explicitly enabling recovery again can replace a foreign slot with the same unchanged local cut", async () => {
  const manual = manualContinuationRecord({ tick: 91 });
  const h = await createBrowserContinuationHarness({ stored: manual });
  await h.enableRecovery();
  const local = h.factory.recovery, owner = h.simulation.owners[0], captures = owner.calls.checkpoint;
  h.recoveryElement("enabled").checked = false;
  h.recoveryElement("enabled").emit("change");
  await h.recoverySettled("off");
  const foreign = browserRecoveryRecord({ tick: 77, sessionId: "77" }, { writeToken: "b".repeat(32) });
  h.factory.recovery = foreign;
  await h.enableRecovery();
  const capture = h.requests.filter(({ action }) => action === "recoveryCapture").at(-1);
  assert.equal(capture.data.previousSource, null, "explicitly authorized replacement invalidates only the capture deduplication baseline");
  assert.equal(owner.calls.checkpoint, captures + 1);
  assert.deepEqual(h.factory.recovery.source, local.source);
  assert.deepEqual(JSON.parse(await h.factory.recovery.blob.text()), JSON.parse(await local.blob.text()));
  assert.notEqual(h.factory.recovery.writeToken, foreign.writeToken);
  assert.equal(h.factory.stored, manual);
  assert.equal(owner.calls.tick, 0);
  assert.equal(owner.calls.setSpeed, 0);
  h.change({ enabled: false });
});

test("recovery restore turns off automatic saving before awaiting retained checkpoint bytes", async () => {
  let reading = false, release;
  const waiting = new Promise((resolve) => { release = resolve; });
  class DelayedRecovery extends Blob {
    async arrayBuffer() { reading = true; await waiting; return super.arrayBuffer(); }
  }
  const h = await createBrowserContinuationHarness();
  await h.enableRecovery();
  const retained = browserRecoveryRecord({ tick: 37, pauseReason: "Tick 37: population 2 at or below 3" },
    { writeToken: "c".repeat(32) });
  retained.blob = new DelayedRecovery([retained.blob]);
  h.factory.recovery = retained;
  h.recoveryElement("refresh").emit("click");
  await h.factory.commitNext();
  await h.recoverySettled("enabled");
  assert.equal(reading, false);
  h.recoveryElement("restore").emit("click");
  await waitFor(() => reading, "Restore must wait for the retained immutable recovery bytes");
  assert.equal(h.recoveryElement("enabled").checked, false);
  assert.equal(h.clock.timers.size, 0);
  const captures = h.requests.filter(({ action }) => action === "recoveryCapture").length;
  await h.clock.advance(90_000);
  assert.equal(h.requests.filter(({ action }) => action === "recoveryCapture").length, captures);
  assert.equal(h.requests.some(({ action }) => action === "restore"), false);
  release();
  await waitFor(() => h.requests.some(({ action }) => action === "restore"), "Only returned bytes allow restore dispatch");
  await h.recoverySettled("off");
  const owner = h.simulation.owners.at(-1);
  assert.equal(owner.state.tick, 37);
  assert.equal(owner.state.pauseReason, "Tick 37: population 2 at or below 3");
  assert.equal(owner.calls.setSpeed, 0);
  assert.equal(owner.calls.tick, 0);
  assert.equal(h.factory.recovery, retained);
});

test("the worker captures full continuation bytes and their exact identity in one owner request", async () => {
  const h = await createSimulationHarness(), original = h.owners[0];
  original.state.sessionId = "340282366920938463463374607431768211455";
  original.state.scientificRevision = "9007199254740993";
  original.state.controlRevision = "9007199254740995";
  original.state.publicationRevision = "9007199254740997";
  original.state.pauseReason = "Tick 7: population 2 at or below 3";
  original.state.rules = { auto_pause_on_spike_hit: false, auto_pause_age_above: null,
    auto_pause_population_below: 3 };
  const before = structuredClone(original.state), identity = original.identity();
  const saved = await h.request("save", { scientific: false });
  assert.equal(saved.worldId, 1);
  assert.equal(saved.value.tick, identity.tick);
  assert.deepEqual(saved.value.identity, identity);
  assert.deepEqual(JSON.parse(new TextDecoder().decode(saved.value.bytes)), before);
  assert.deepEqual(original.state, before, "capture cannot acknowledge an automatic pause or advance science");
  const restored = await h.request("restore", { scientific: false, bytes: saved.value.bytes.buffer,
    storedRecord: { schema: "scriptbots.browser-continuation.v1", tick: saved.value.tick,
      source: continuationSource(saved.value.identity) }, label: "Browser continuation" });
  const candidate = h.owners.at(-1);
  assert.equal(restored.worldId, 2);
  assert.equal(original.freed, true);
  assert.deepEqual(candidate.state, before);
  assert.deepEqual(candidate.identity(), identity);
  assert.equal(candidate.calls.setSpeed, 0, "a saved paused cut retains its exact revisions and latch");
  assert.equal(candidate.calls.tick, 0);
  h.send({ type: "ack" });
  const frame = h.messages.findLast(({ type }) => type === "frame");
  assert.equal(frame.world.label, "Browser continuation");
  assert.equal(frame.playback.paused, true);
  assert.equal(frame.autoPauseReason, before.pauseReason);
});

test("worker recovery captures a running owner atomically and skips only the exact previous source", async () => {
  const h = await createSimulationHarness(), owner = h.owners[0];
  h.send({ type: "speed", value: 4, worldId: 1 });
  owner.state.sessionId = "340282366920938463463374607431768211455";
  owner.state.scientificRevision = "9007199254740993";
  owner.state.controlRevision = "9007199254740995";
  const before = structuredClone(owner.state), calls = { ...owner.calls };
  await assert.rejects(h.request("save", { scientific: false }), /Pause/);
  assert.equal(owner.calls.checkpoint, calls.checkpoint);
  const captured = await h.request("recoveryCapture", { previousSource: null });
  assert.equal(captured.worldId, 1);
  assert.deepEqual(captured.value.identity, owner.identity());
  assert.deepEqual(JSON.parse(new TextDecoder().decode(captured.value.bytes)), before);
  assert.equal(owner.calls.checkpoint, calls.checkpoint + 1);
  const previousSource = continuationSource(captured.value.identity);
  const skipped = await h.request("recoveryCapture", { previousSource: { ...previousSource,
    publicationRevision: "0" } });
  assert.equal(skipped.value.unchanged, true);
  assert.equal(Object.hasOwn(skipped.value, "bytes"), false);
  assert.deepEqual(skipped.value.identity, owner.identity());
  assert.equal(owner.calls.checkpoint, calls.checkpoint + 1, "unchanged recovery does not encode another world");
  for (const field of Object.keys(previousSource)) {
    const changed = { ...previousSource, [field]: String(BigInt(previousSource[field]) === 0n
      ? 1n : BigInt(previousSource[field]) - 1n) };
    const result = await h.request("recoveryCapture", { previousSource: changed });
    assert.ok(result.value.bytes instanceof Uint8Array, field + " is part of the recoverable source");
    assert.equal(result.value.unchanged, undefined);
    assert.deepEqual(result.value.identity, owner.identity());
  }
  const encoded = owner.calls.checkpoint;
  await assert.rejects(h.request("recoveryCapture", { previousSource }, 2), /previous world/);
  assert.equal(owner.calls.checkpoint, encoded);
  assert.deepEqual(owner.state, before);
  assert.equal(owner.calls.setSpeed, calls.setSpeed);
  assert.equal(owner.calls.tick, calls.tick);
  assert.equal(owner.state.speed, 4);
});

test("worker recovery follows the current cut ahead of painted frames and retains same-tick configuration edits", async () => {
  const h = await createSimulationHarness(), owner = h.owners[0];
  const displayed = structuredClone(h.frame.identity);
  owner.state.tick = 19;
  owner.state.scientificRevision = 23;
  const ahead = await h.request("recoveryCapture", { previousSource: continuationSource(displayed) });
  assert.equal(ahead.value.identity.tick, "19");
  assert.equal(JSON.parse(new TextDecoder().decode(ahead.value.bytes)).tick, 19);
  assert.equal(displayed.tick, "7", "a delayed display observation cannot relabel the captured bytes");
  const previousSource = continuationSource(ahead.value.identity);
  owner.state.configRevision = "9007199254740993";
  owner.state.controlRevision = 1;
  owner.state.pauseReason = "Tick 19: population 2 at or below 3";
  const changed = await h.request("recoveryCapture", { previousSource });
  assert.equal(changed.value.identity.tick, "19");
  assert.equal(changed.value.identity.configRevision, "9007199254740993");
  assert.equal(changed.value.identity.controlRevision, "1");
  assert.equal(JSON.parse(new TextDecoder().decode(changed.value.bytes)).pauseReason, owner.state.pauseReason);
  assert.equal(owner.calls.tick, 0);
  assert.equal(owner.calls.setSpeed, 0, "recovery cannot acknowledge a latched automatic stop");
});

test("stored metadata and corrupt checkpoint bytes cannot replace or pause the current owner", async () => {
  const h = await createSimulationHarness(), original = h.owners[0];
  original.state.pauseReason = "Tick 7: population 2 at or below 3";
  const candidateState = { ...original.state, tick: 37, speed: 4, scientificRevision: 41,
    controlRevision: 21, publicationRevision: 42 };
  const candidateIdentity = new OwnerFixture(candidateState).identity();
  const metadata = { schema: "scriptbots.browser-continuation.v1", tick: "37",
    source: continuationSource(candidateIdentity) };
  const bytes = new TextEncoder().encode(JSON.stringify(candidateState)).buffer;
  const before = structuredClone(original.state), calls = { ...original.calls };
  const invalid = [null, {}, { tick: "37", source: metadata.source },
    { ...metadata, schema: "scriptbots.browser-continuation.v2" },
    { ...metadata, tick: "38" }, { ...metadata, source: null },
    ...["sessionId", "scientificRevision", "controlRevision", "configRevision", "tick"]
      .map((field) => ({ ...metadata, source: { ...metadata.source,
        [field]: String(BigInt(metadata.source[field]) + 1n) } }))];
  for (const storedRecord of invalid) {
    const count = h.owners.length;
    await assert.rejects(h.request("restore", { bytes, scientific: false, storedRecord }));
    assert.equal(h.owners.length, count + 1, "the rejected owner was decoded for metadata validation");
    const candidate = h.owners.at(-1);
    assert.equal(candidate.freed, true, "a decoded but rejected owner must release its WASM resources");
    assert.equal(candidate.calls.setSpeed, 0, "source validation must precede any pause command");
    assert.equal(candidate.calls.tick, 0);
    assert.deepEqual(original.state, before);
    assert.deepEqual(original.calls, calls);
    assert.equal(original.freed, false);
  }
  const count = h.owners.length;
  for (const corrupt of [new ArrayBuffer(0), new TextEncoder().encode("not a checkpoint").buffer]) {
    await assert.rejects(h.request("restore", { bytes: corrupt, scientific: false, storedRecord: metadata }));
  }
  await assert.rejects(h.request("restore", { bytes, scientific: true, storedRecord: metadata }), /continuation/);
  await assert.rejects(h.request("restore", { bytes, scientific: false, storedRecord: metadata }, 2), /previous world/);
  assert.equal(h.owners.length, count, "invalid bytes, format and world identity cannot install a candidate");
  assert.deepEqual(original.state, before);
  assert.deepEqual(original.calls, calls);
  assert.equal(original.freed, false);
  assert.equal((await h.request("diagnostics")).value.identity.sessionId, original.identity().sessionId);
});

test("a validated running browser record pauses only after its original cut is checked", async () => {
  for (const includeSource of [false, true]) {
    const h = await createSimulationHarness();
    const state = { tick: 37, speed: 4, scientificRevision: 41, controlRevision: 21, publicationRevision: 42 };
    const source = continuationSource(new OwnerFixture(state).identity());
    const storedRecord = { schema: "scriptbots.browser-continuation.v1", tick: source.tick,
      ...(includeSource ? { source } : {}) };
    const bytes = new TextEncoder().encode(JSON.stringify(state)).buffer;
    const result = await h.request("restore", { bytes, scientific: false, storedRecord });
    const candidate = h.owners.at(-1);
    assert.equal(result.worldId, 2);
    assert.equal(candidate.calls.setSpeed, 1);
    assert.equal(candidate.state.speed, 0);
    assert.equal(candidate.state.controlRevision, 22);
    assert.equal(candidate.state.scientificRevision, 41);
    assert.equal(candidate.state.tick, 37);
    assert.equal(candidate.calls.tick, 0);
    h.send({ type: "ack" });
    assert.equal(h.messages.findLast(({ type }) => type === "frame").playback.paused, true);
  }
});

test("Reset reopens the imported cut with its original state and current playback mode", async () => {
  for (const scientific of [false, true]) {
    const harness = await createSimulationHarness();
    const state = { tick: 983, energy: 0.42, pauseReason: "Tick 983: 2 spike hits" };
    const bytes = new TextEncoder().encode(JSON.stringify(scientific ? { scientific: state } : state)).buffer;
    const { worldId } = await harness.request("restore", { bytes, scientific, label: "Recorded Meadow" });
    harness.send({ type: "step", worldId });
    assert.equal(harness.owners.at(-1).state.tick, 984);
    // A failed import must leave both the live owner and its Reset source intact.
    await assert.rejects(harness.request("restore", { bytes: new ArrayBuffer(0), scientific }, worldId));
    harness.send({ type: "reset", worldId });
    harness.send({ type: "ack" });
    const saved = harness.owners.at(-1);
    const frame = harness.messages.findLast(({ type }) => type === "frame");
    assert.equal(frame.world.label, "Recorded Meadow");
    assert.equal(saved.state.tick, state.tick);
    assert.equal(saved.state.energy, state.energy);
    assert.equal(frame.autoPauseReason, state.pauseReason);
    assert.equal(frame.playback.paused, true);
    harness.send({ type: "fast-forward", enabled: true, worldId: frame.world.id });
    harness.send({ type: "reset", worldId: frame.world.id });
    harness.send({ type: "ack" });
    const running = harness.owners.at(-1);
    assert.equal(running.state.tick, state.tick);
    assert.equal(running.state.speed, 32);
    assert.equal(running.cuesEnabled, false);
    assert.equal(saved.freed, true);
    assert.equal(harness.messages.findLast(({ type }) => type === "frame").fastForward, true);

    const current = harness.messages.findLast(({ type }) => type === "frame").world.id;
    const scenario = await harness.request("scenario", { scenario: "meadow" }, current);
    harness.send({ type: "reset", worldId: scenario.worldId });
    assert.equal(harness.owners.at(-1).state.tick, 0, "a new scenario must release the old file");
    assert.equal(harness.messages.some(({ type }) => type === "error"), false);
  }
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

// Exercise the shared arm, sweep and plan editors with their real generated
// controls. This supplies DOM mechanics only, never controller decisions.
class NativeElementFixture extends ElementFixture {
  emit(type, event = { type, target: this, preventDefault() {} }) {
    for (const callback of this.events.get(type) ?? []) callback(event);
    this.parentNode?.emit(type, event);
  }
  append(...children) {
    for (const child of children) {
      child.remove();
      child.parentNode = this;
      this.children.push(child);
    }
  }
  replaceChildren(...children) {
    for (const child of this.children) child.parentNode = null;
    this.children = [];
    this.append(...children);
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((child) => child !== this);
      this.parentNode = null;
    }
  }
  focus() { this.ownerDocument.activeElement = this; }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  querySelectorAll(selector) {
    const attribute = selector.match(/^\[data-([a-z-]+)(?:="([^"]*)")?\]$/);
    const property = attribute?.[1].replace(/-([a-z])/g, (_match, letter) => letter.toUpperCase());
    assert.ok(selector.startsWith("#") || attribute, "DOM fixture must implement the actual selector " + selector);
    const matches = (node) => selector.startsWith("#") ? node.id === selector.slice(1)
      : Object.hasOwn(node.dataset, property) && (attribute[2] === undefined || node.dataset[property] === attribute[2]);
    return this.children.flatMap((child) => [...(matches(child) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
}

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

async function createNativeLabHarness({ wasmReady, tabStorage = nativeTabStorage(), onReview, onLive,
  createReplayWorker, withCanvas = false } = {}) {
  const simulation = await createSimulationHarness();
  const context = simulation.context;
  // Node's injected structuredClone creates outer-realm plain objects. Browser
  // modules clone into their own realm, which the real protocol's strict plain-
  // object guard correctly requires. Preserve clone semantics and byte objects;
  // adopt only cloned DTO/array prototypes instead of weakening that guard.
  const prototypes = runInContext("({ object: Object.prototype, array: Array.prototype })", context);
  context.structuredClone = (value, options) => {
    const result = structuredClone(value, options), seen = new Set();
    const adopt = (node) => {
      if (node === null || typeof node !== "object" || seen.has(node)) return;
      seen.add(node);
      if (Array.isArray(node)) Object.setPrototypeOf(node, prototypes.array);
      else if (Object.getPrototypeOf(node) === Object.prototype) Object.setPrototypeOf(node, prototypes.object);
      else return;
      for (const child of Object.values(node)) adopt(child);
    };
    adopt(result);
    return result;
  };
  assert.equal(runInContext("Object.getPrototypeOf(structuredClone({ nested: {} }).nested) === Object.prototype", context), true,
    "Native module DTO clones must use the same realm as the actual protocol validators");
  const fixture = nativeStudyFixture();
  fixture.experiment = nativeExperimentStatus();
  const elements = new Map(), downloads = [], objectUrls = new Map(), sockets = [], requests = [], reviews = [], liveFrames = [];
  const html = await readFile(new URL("web/play/index.html", root), "utf8");
  const listeners = new Map();
  const generatedElement = (id) => {
    const descend = (node) => node.id === id ? node : node.children.map(descend).find(Boolean);
    return [...elements.values()].map(descend).find(Boolean) ?? null;
  };
  const document = {
    hidden: false, body: new NativeElementFixture(),
    getElementById: (id) => elements.get(id) ?? generatedElement(id),
    querySelector: (selector) => selector.startsWith("#") ? document.getElementById(selector.slice(1)) : null,
    addEventListener(type, callback) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(callback);
    },
    createElement(tag) {
      const node = new NativeElementFixture();
      node.tagName = tag.toUpperCase();
      node.ownerDocument = document;
      if (tag === "canvas" && withCanvas) {
        node.width = 300;
        node.height = 150;
        node.draws = [];
        const drawing = Object.fromEntries(["fillRect", "strokeRect", "beginPath", "fill", "drawImage",
          "putImageData", "moveTo", "lineTo", "stroke", "arc", "ellipse"].map((name) =>
          [name, (...args) => node.draws.push({ name, args })]));
        node.getContext = (kind) => { assert.equal(kind, "2d"); return drawing; };
        node.getBoundingClientRect = () => ({ left: 10, top: 20, width: node.width / 2, height: node.height / 2 });
      }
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
    for (const name of ["hidden", "disabled", "open"]) {
      node[name] = new RegExp("(?:^|\\s)" + name + "(?:\\s|$)").test(match[2]);
    }
    for (const name of ["value", "min", "max", "type", "pattern"]) {
      const value = match[2].match(new RegExp("\\b" + name + '=\"([^\"]*)\"'));
      if (value) node[name] = value[1];
    }
    elements.set(node.id, node);
  }
  const element = (id) => {
    const node = document.getElementById(id);
    assert.ok(node, "Public markup or its actual editor must include " + id);
    return node;
  };
  const panel = element("native-lab");
  panel.querySelector = document.querySelector;
  panel.open = false;
  element("native-host-url").value = NATIVE_ENDPOINT;
  const replayEngine = html.match(/<select\b[^>]*\bid="portable-review-engine"[^>]*>([\s\S]*?)<\/select>/)?.[1];
  const selectedEngine = replayEngine?.match(/<option\b[^>]*\bvalue="([^"]+)"[^>]*\bselected\b/);
  assert.ok(selectedEngine, "The recording engine fixture must use the public selector's actual default");
  element("portable-review-engine").value = selectedEngine[1];
  for (const id of ["native-creature-inspector", "native-agent-inspector", "native-brain-inspector", "native-genome-inspector"]) {
    if (elements.has(id)) element(id).querySelector = document.querySelector;
  }
  const nativeInterventions = elements.get("native-intervention-toolbox");
  if (nativeInterventions) {
    nativeInterventions.querySelector = document.querySelector;
    const fields = [...html.matchAll(/<fieldset\b[^>]*data-native-intervention-kinds="([^"]+)"[^>]*>([\s\S]*?)<\/fieldset>/g)].map((match) => {
      const field = document.createElement("fieldset");
      field.dataset.nativeInterventionKinds = match[1];
      for (const input of match[2].matchAll(/<(?:input|select)\b[^>]*\bid="([^"]+)"/g)) field.append(element(input[1]));
      field.querySelectorAll = (selector) => {
        assert.equal(selector, "input, select");
        return field.children;
      };
      element("native-intervention-form").append(field);
      return field;
    });
    const region = element("native-intervention-region");
    const regionFields = [...html.matchAll(/<div\b[^>]*data-native-intervention-shapes="([^"]+)"[^>]*>([\s\S]*?)<\/div>/g)].map((match) => {
      const group = document.createElement("div");
      group.dataset.nativeInterventionShapes = match[1];
      for (const control of match[2].matchAll(/<(?:input|select|button)\b[^>]*\bid="([^"]+)"/g)) group.append(element(control[1]));
      group.querySelectorAll = (selector) => {
        assert.equal(selector, "input, select");
        return group.children.filter((node) => ["INPUT", "SELECT"].includes(node.tagName));
      };
      region.append(group);
      return group;
    });
    const shape = element("native-intervention-region-shape");
    const defaultShape = html.match(/<select\b[^>]*\bid="native-intervention-region-shape"[^>]*>\s*<option\b[^>]*\bvalue="([^"]+)"/);
    assert.ok(defaultShape, "The real region selector must provide its initial option");
    shape.value = defaultShape[1];
    region.append(shape);
    element("native-intervention-form").append(region);
    nativeInterventions.querySelectorAll = (selector) => {
      if (selector === "[data-native-intervention-kinds]") return fields;
      assert.equal(selector, "[data-native-intervention-shapes]");
      return regionFields;
    };
    element("native-intervention-form").reportValidity = () => true;
  }
  const investigation = element("narrative-investigation");
  investigation.querySelector = document.querySelector;
  for (const kind of ["search", "context"]) {
    const id = "narrative-" + kind + "-form";
    const source = html.match(new RegExp('<form id="' + id + '"[^>]*>([\\s\\S]*?)<\\/form>'))?.[1];
    assert.ok(source && /<button\b[^>]*type="submit"/.test(source), "History form must provide a real submit button");
    const submit = document.createElement("button");
    submit.type = "submit";
    submit.disabled = true;
    element(id).append(submit);
    element(id).querySelector = (selector) => {
      assert.equal(selector, 'button[type="submit"]');
      return submit;
    };
  }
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
  const experimentForm = elements.get("native-experiment-form");
  if (experimentForm) {
    const source = html.match(/<form id="native-experiment-form">([\s\S]*?)<\/form>/)?.[1];
    assert.ok(source, "The native experiment form must exist in the public markup");
    for (const match of source.matchAll(/\bid="([^"]+)"/g)) experimentForm.append(element(match[1]));
    experimentForm.reportValidity = () => true;
    const experiments = element("experiment-lab");
    experiments.querySelector = document.querySelector;
    experiments.open = false;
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
    if (path === "/lab/api/v1/experiments") return nativeExperimentJson(nativeExperimentCatalog([fixture.experiment]));
    if (path === "/lab/api/v1/experiments/" + fixture.experiment.experiment_id) return nativeExperimentJson(fixture.experiment);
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
    location: new URL("https://scriptbots.org/play/"), URLSearchParams, atob, btoa,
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
  if (withCanvas) context.ImageData = class {
    constructor(data, width, height) { Object.assign(this, { data, width, height }); }
  };
  const { nativeLab } = await loadModule("web/lib/native-lab.mjs", context);
  const api = nativeLab({ createReplayWorker, onReview(preview, source) {
    reviews.push({ preview, source });
    onReview?.(preview, source);
  }, onLive(frame, source) {
    liveFrames.push({ frame, source });
    return onLive?.(frame, source);
  }, loadWasm: async () => {
    wasmLoads++;
    if (wasmReady) await wasmReady;
    return { decode_remote_frame_binary: (bytes) => JSON.parse(new TextDecoder().decode(bytes)) };
  } });
  api.enable(true);
  const observe = (socket, sessionId = NATIVE_SESSION, tick = 12, changes = {}) => {
    socket.frame({ schema: "scriptbots.remote-frame.v2", kind: "telemetry", coalescedPublications: "0",
      identity: { sessionId, tick: String(tick), publicationRevision: String(tick),
        scientificRevision: String(tick), controlRevision: "0", configRevision: "0" },
      playback: { paused: true, speedMultiplier: 1 }, payload: { tick, agent_count: 3, births: 0, deaths: 0,
        total_energy: 3, average_energy: 1, average_health: 1, max_age: tick, spike_hits: 0 }, ...changes });
  };
  const acknowledge = (socket, sessionId = NATIVE_SESSION) => {
    const subscription = socket.sent.findLast((row) => row.command === "subscribe");
    assert.ok(subscription, "The real stream client must negotiate its subscription");
    socket.message({ protocol_version: 1, type: "subscribed", request_id: subscription.request_id,
      stream_protocol_version: 2, session_id: sessionId, channels: subscription.channels, max_fps: subscription.max_fps });
  };
  return { api, context, document, element, panel, sockets, requests, downloads, reviews, liveFrames, fixture, simulation, tabStorage,
    json, page, checkpointPage, defaultResponse, observe, acknowledge,
    wasmLoads: () => wasmLoads,
    route(handler) { route = handler; },
    visibility(hidden) {
      document.hidden = hidden;
      for (const callback of listeners.get("visibilitychange") ?? []) callback();
    },
    openPanel() { panel.open = true; panel.emit("toggle"); },
    openControls() {
      const controls = element("native-owner-controls");
      controls.open = true;
      controls.emit("toggle");
    },
    openBatches() {
      for (const id of ["native-owner-controls", "native-batch-controls"]) {
        const controls = element(id);
        controls.open = true;
        controls.emit("toggle");
      }
    },
    openInterventions() {
      for (const id of ["native-owner-controls", "native-intervention-toolbox"]) {
        const controls = element(id);
        controls.open = true;
        controls.emit("toggle");
      }
    },
    openInspector(...sections) {
      for (const id of ["native-creature-inspector", ...sections.map((name) => "native-" + name + "-inspector")]) {
        const details = element(id);
        details.open = true;
        details.emit("toggle");
      }
    },
    inspectUid(uid) {
      element("native-inspector-uid").value = uid;
      element("native-inspector-form").emit("submit");
    },
    openInvestigation() { investigation.open = true; investigation.emit("toggle"); },
    openExperiments() {
      const experiments = element("experiment-lab");
      experiments.open = true;
      experiments.emit("toggle");
    },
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

function nativePreview(checkpoint = nativeStudyFixture().checkpoint, { targetTick, sessionId = NATIVE_SESSION } = {}) {
  const tick = targetTick ?? String(checkpoint.tick);
  const replayed = tick !== String(checkpoint.tick);
  const agents = Array.from({ length: checkpoint.agent_count - Number(replayed) }, (_, index) => ({
    uid: String(index + 1), position: [20 + index * 30, 30], color: [.4, .6, .5], heading: 0, energy: 1, health: 1,
  }));
  const value = { schema: "scriptbots.checkpoint-canvas.v1", sourceSessionId: sessionId, checkpoint,
    frame: { schema: "scriptbots.browser-frame.v1",
      identity: { sessionId, tick, publicationRevision: "1", scientificRevision: "0", controlRevision: "0", configRevision: "0" },
      snapshot: { tick: Number(tick), epoch: "0", world: { width: 400, height: 200 }, agents,
        summary: { agentCount: agents.length, averageEnergy: 1, averageHealth: 1, births: 0, deaths: Number(replayed) } },
      playback: { paused: true, speedMultiplier: 1 },
      environment: { width: 2, height: 2, sourceWidth: 4, sourceHeight: 2, cellSize: 100,
        terrainRevision: "1", foodRevision: "1", hydrologyRevision: "0", foodMax: 1, hydrologyEnabled: false,
        cells: [0, .125, .25, .75].map((elevation) => ({ terrain: "Grass", elevation, food: 1, waterDepth: 0 })) } } };
  if (targetTick !== undefined) Object.assign(value, { schema: "scriptbots.checkpoint-replay.v1", targetTick,
    maxVerificationTicks: "1024", verification: replayed
      ? { kind: "captured_interval", verifiedThroughTick: "50", capturedCurrentDigest: "e".repeat(16) }
      : { kind: "saved_cut" } });
  return value;
}

// Protocol observations only: scientific reconstruction belongs to the real
// shared Rust/WASM regressions. The controller must carry these exact file bytes
// without parsing their integers or regenerating their whitespace.
const portablePackageBytes = () => new TextEncoder().encode(
  '{\n "source_session_id":"18446744073709551615", "recorded_command":18446744073709551615\n}\n');

function portableReview(targetTick = "10", { pending = false, checkpoint = nativeStudyFixture().checkpoint } = {}) {
  assert.ok(!pending || (BigInt(targetTick) > BigInt(checkpoint.tick) && BigInt(targetTick) < 50n));
  const preview = nativePreview(checkpoint, { targetTick });
  preview.frame.snapshot.agents[0].uid = NATIVE_SESSION;
  return { schema: "scriptbots.portable-replay-review.v1", sourceSessionId: NATIVE_SESSION,
    checkpoint, targetTick, verifiedThroughTick: "50", capturedCurrentDigest: "e".repeat(16),
    maxVerificationTicks: "1024", worldDigestStatus: pending ? "pending_inputs" : "computed",
    worldDigest: pending ? null : targetTick === String(checkpoint.tick) ? checkpoint.world_digest_v1
      : (targetTick === "50" ? "e" : "c").repeat(16), frame: preview.frame };
}

function portableReplayWorkers() {
  const workers = [];
  return { workers, createWorker() {
    const worker = {
      terminationCount: 0, message: null, onmessage: null, onerror: null, onmessageerror: null,
      postMessage(message, transfer) {
        assert.equal(this.message, null, "Each disposable worker receives exactly one scientific request");
        assert.equal(transfer.length, 1);
        assert.equal(transfer[0], message.bytes, "Transfer the original package buffer");
        this.message = structuredClone(message, { transfer });
        assert.equal(message.bytes.byteLength, 0, "Successful worker transfer must detach the page's buffer");
        // Retain callbacks so tests can deliver a stale event after termination.
        this.deliver = this.onmessage;
        this.fail = this.onerror;
        this.unreadable = this.onmessageerror;
      },
      terminate() { this.terminationCount++; },
      reply(value) { this.deliver({ data: { type: "review", value: structuredClone(value) } }); },
      refuse(message) { this.deliver({ data: { type: "error", message } }); },
    };
    workers.push(worker);
    return worker;
  } };
}

async function createPortableReplayWorkerHarness({ initialize = async () => {}, failure, byteLimit = 1024 } = {}) {
  const messages = [], calls = { init: 0, imports: [], seeks: [], free: 0 };
  const context = environment({ postMessage: (message) => messages.push(structuredClone(message)) });
  await loadModule("web/replay.worker.mjs", context, {
    [new URL("web/assets/wasm/scriptbots_web.js", root).href]: {
      default: async () => { calls.init++; await initialize(); },
      portable_replay_byte_limit: () => byteLimit,
      import_portable_replay(bytes) {
        calls.imports.push([...bytes]);
        if (failure === "import") throw new Error("unsupported recorded registry");
        return {
          seek(targetTick) {
            calls.seeks.push(targetTick);
            if (failure === "seek") throw new Error("endpoint mismatch " + "x".repeat(3000));
            return portableReview(targetTick || "10");
          },
          free() {
            calls.free++;
            if (failure === "free") throw new Error("replay release failed");
          },
        };
      },
    },
  });
  return { messages, calls, send: (data) => context.onmessage({ data }) };
}

function nativePreviewResponse(h, preview) {
  const { frame, ...envelope } = preview;
  const encoded = { schema: "scriptbots.remote-frame.v2", kind: "canvas", coalescedPublications: "0",
    identity: frame.identity, payload: frame.snapshot, playback: frame.playback, environment: frame.environment };
  return h.json({ ...envelope, frameBase64: Buffer.from(JSON.stringify(encoded)).toString("base64") });
}

const nativeReviewRequests = (h) => h.requests.filter(({ url }) => /\/checkpoints\/[^/]+\/(canvas|replay)$/.test(url.pathname));
function nativeReviewRoute(h, request) {
  if (!/\/checkpoints\/[^/]+\/(canvas|replay)$/.test(request.url.pathname)) return;
  return nativePreviewResponse(h, nativePreview(h.fixture.checkpoint, {
    sessionId: request.options.headers["X-ScriptBots-Session"],
    targetTick: request.url.searchParams.get("target_tick") ?? undefined,
  }));
}

function editNativeTarget(h, tick) {
  h.element("lab-replay-tick").value = tick;
  h.element("lab-replay-tick").emit("input");
}

test("public native saved and historical review preserve exact proof and leave local playback running", async () => {
  let h;
  h = await createNativeLabHarness({ onReview(preview) {
    if (preview) h.api.enable(false); // The real World switch synchronously hides Lab.
  } });
  h.route((request) => nativeReviewRoute(h, request));
  h.simulation.send({ type: "speed", value: 4, worldId: 1 });
  const local = structuredClone({ state: h.simulation.owners[0].state, calls: h.simulation.owners[0].calls });
  assert.equal(local.state.speed, 4);
  await h.connect();
  assert.equal(h.reviews.length, 0, "Connection alone must not install or clear a display source");
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  h.element("lab-checkpoint-review").emit("click");
  await waitFor(() => h.reviews.length === 1, "The real remote client must decode the saved canvas before installing it");
  const accepted = h.reviews[0];
  assert.equal(accepted.preview.frame.identity.tick, "10");
  assert.equal(accepted.preview.sourceSessionId, NATIVE_SESSION);
  assert.equal(accepted.source.endpoint, NATIVE_ENDPOINT);
  assert.equal(h.element("native-review-live").disabled, false, "Hiding Lab must retain the accepted World source");
  h.visibility(true);
  h.visibility(false);
  assert.equal(h.reviews.length, 1, "Visibility changes cannot redeliver an accepted source");
  h.api.enable(true);
  await waitFor(() => !h.element("lab-replay-forward-one").disabled,
    "Reopening Lab must finish its normal catalog polling before accepting target edits");
  h.element("lab-replay-forward-one").emit("click");
  assert.equal(h.element("lab-replay-tick").value, "11");
  h.element("lab-replay-forward-ten").emit("click");
  assert.equal(h.element("lab-replay-tick").value, "21");
  editNativeTarget(h, "42");
  assert.equal(nativeReviewRequests(h).length, 1, "Editing and stepping prepare an explicit seek without fetching a world");
  h.element("lab-replay-tick").emit("keydown", { key: "Enter", target: h.element("lab-replay-tick"), preventDefault() {} });
  await waitFor(() => h.reviews.length === 2, "An explicit exact target must install one verified historical result");
  const historical = h.reviews[1].preview;
  assert.equal(historical.targetTick, "42");
  assert.equal(historical.frame.snapshot.tick, 42);
  assert.equal(historical.frame.snapshot.agents.length, 2, "A later population may differ from the saved cut's population");
  assert.equal(historical.verification.verifiedThroughTick, "50");
  assert.equal(historical.verification.capturedCurrentDigest, "e".repeat(16));
  assert.equal(historical.checkpoint.world_digest_v1, "b".repeat(16));
  const requests = nativeReviewRequests(h);
  assert.deepEqual(requests.map(({ url }) => url.pathname), ["canvas", "replay"].map((kind) =>
    "/lab/api/v1/checkpoints/" + h.fixture.checkpoint.checkpoint_id + "/" + kind));
  for (const request of requests) {
    assert.equal(request.url.searchParams.get("session_id"), NATIVE_SESSION);
    assert.equal(request.options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
    assert.equal(request.options.method ?? "GET", "GET");
    assert.equal(request.options.credentials, "omit");
  }
  assert.equal(requests[1].url.searchParams.get("target_tick"), "42");
  h.api.returnToLive();
  h.api.returnToLive();
  assert.equal(h.reviews.length, 3);
  assert.equal(h.reviews.at(-1).preview, null);
  assert.equal(h.simulation.owners.length, 1);
  assert.deepEqual({ state: h.simulation.owners[0].state, calls: h.simulation.owners[0].calls }, local);
  assert.deepEqual(h.simulation.owners[0].actions, []);
  assert.equal(h.requests.some(({ options }) => options.method === "POST"), false);
  h.api.disconnect();
});

test("native review hiding cancellation edits and replacement discard late HTTP results", async () => {
  for (const action of ["Lab hidden", "panel closed", "page hidden", "target edited", "Live", "new session"]) {
    const h = await createNativeLabHarness();
    h.route((request) => nativeReviewRoute(h, request));
    await h.connect();
    h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
    h.element("lab-checkpoint-review").emit("click");
    await waitFor(() => h.reviews.length === 1, action + ": establish an accepted saved source");
    const accepted = h.reviews[0].preview;
    let pending, release;
    h.route((request) => {
      if (request.url.pathname.endsWith("/replay")) {
        pending = request;
        return new Promise((resolve) => { release = () => resolve(nativeReviewRoute(h, request)); });
      }
      return nativeReviewRoute(h, request);
    });
    editNativeTarget(h, "12");
    h.element("lab-replay-seek").emit("click");
    await waitFor(() => !!pending, action + ": the actual HTTP read must occupy the bounded request slot");
    assert.equal(h.element("native-review-live").textContent, "Cancel review");
    let replacement;
    if (action === "Lab hidden") h.api.enable(false);
    else if (action === "panel closed") { h.panel.open = false; h.panel.emit("toggle"); }
    else if (action === "page hidden") h.visibility(true);
    else if (action === "target edited") h.element("lab-replay-forward-one").emit("click");
    else if (action === "Live") h.element("native-review-live").emit("click");
    else { h.api.disconnect(); replacement = await h.connect("88", false); }
    assert.equal(pending.options.signal.aborted, true, action + ": the source read must be aborted");
    const clear = action === "Live" || action === "new session";
    assert.equal(h.reviews.at(-1).preview, clear ? null : accepted,
      action + ": only leaving review or replacing its host clears the accepted source");
    const count = h.reviews.length;
    h.api.enable(true);
    h.openPanel();
    h.visibility(false);
    h.element("lab-replay-seek").emit("click");
    assert.equal(nativeReviewRequests(h).length, 2, action + ": an aborted but unsettled read still occupies its slot");
    release();
    await flush();
    await flush();
    if (replacement) h.observe(replacement, "88", 13);
    await waitFor(() => !h.element("lab-checkpoint-refresh").disabled, action + ": cancelled work must drain");
    assert.equal(h.reviews.length, count, action + ": a delivered obsolete body must never install another World source");
    h.route((request) => nativeReviewRoute(h, request));
    if (replacement) {
      h.element("lab-checkpoint-refresh").emit("click");
      await waitFor(() => !h.element("lab-checkpoint-select").disabled
        && h.element("lab-checkpoint-select").children.some((row) => row.value === h.fixture.checkpoint.checkpoint_id),
        "The replacement host needs its own observed catalog");
      h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
    }
    editNativeTarget(h, "13");
    h.element("lab-replay-seek").emit("click");
    await waitFor(() => h.reviews.length === count + 1, action + ": one explicit new request must recover");
    assert.equal(h.reviews.at(-1).preview.targetTick, "13");
    assert.equal(h.reviews.at(-1).preview.sourceSessionId, replacement ? "88" : NATIVE_SESSION);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

test("public native review refuses inexact targets and substituted proof without replacing the accepted World", async () => {
  const h = await createNativeLabHarness();
  h.route((request) => nativeReviewRoute(h, request));
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  h.element("lab-checkpoint-review").emit("click");
  await waitFor(() => h.reviews.length === 1, "A valid saved source must first become visible");
  const accepted = h.reviews[0].preview;
  for (const tick of ["-1", "0012", "12.5", "1e2", "9007199254740992", "9"]) {
    editNativeTarget(h, tick);
    assert.equal(h.element("lab-replay-seek").disabled, true, tick + " must not become an admissible target");
    h.element("lab-replay-seek").emit("click");
    h.element("lab-replay-tick").emit("keydown", { key: "Enter", preventDefault() {} });
  }
  assert.equal(nativeReviewRequests(h).length, 1, "Invalid controls must never reach the network");
  for (const mutate of [
    (preview) => { preview.checkpoint = { ...preview.checkpoint, checksum_sha256: "d".repeat(64) }; },
    (preview) => { preview.verification.verifiedThroughTick = "11"; },
    (preview) => { preview.frame.identity.sessionId = "17"; },
  ]) {
    h.route((request) => {
      if (!request.url.pathname.endsWith("/replay")) return nativeReviewRoute(h, request);
      const preview = nativePreview(h.fixture.checkpoint, { targetTick: "12" });
      mutate(preview);
      return nativePreviewResponse(h, preview);
    });
    editNativeTarget(h, "12");
    h.element("lab-replay-seek").emit("click");
    await waitFor(() => !h.element("lab-replay-seek").disabled && /Historical replay unavailable/.test(h.element("lab-notice").textContent),
      "The canonical source and interval validators must refuse the substituted response");
    assert.equal(h.reviews.length, 1);
    assert.equal(h.reviews[0].preview, accepted);
  }
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native World display refusal preserves the inline canvas and retries its accepted source without another read", async () => {
  let worldAvailable = false;
  const h = await createNativeLabHarness({ onReview(preview) {
    if (preview && !worldAvailable) throw new Error("The World renderer is unavailable");
  } });
  const create = h.document.createElement;
  const arcs = [];
  h.document.createElement = (tag) => {
    const node = create(tag);
    if (tag === "canvas") node.getContext = () => ({
      fillRect() {}, beginPath() {}, fill() {}, drawImage() {}, putImageData() {},
      moveTo() {}, lineTo() {}, stroke() {}, arc(x, y) { arcs.push([x, y]); },
    });
    return node;
  };
  h.context.ImageData = class {
    constructor(data, width, height) { Object.assign(this, { data, width, height }); }
  };
  h.route(({ url }) => {
    if (!url.pathname.endsWith("/canvas")) return;
    const preview = nativePreview(h.fixture.checkpoint);
    // The shared raster uses exact cells below its sampling limit. Supply the
    // complete native grid rather than the smaller projection-only fixture.
    preview.frame.environment.width = 4;
    preview.frame.environment.cells.push(...preview.frame.environment.cells.map((cell) => ({ ...cell })));
    return nativePreviewResponse(h, preview);
  });
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  h.element("lab-checkpoint-review").emit("click");
  await waitFor(() => /Could not display native review: The World renderer is unavailable/.test(h.element("lab-notice").textContent),
    "A failed World handoff must expose the actual failure without discarding an accepted inline review");
  assert.equal(h.reviews.length, 2);
  assert.equal(h.reviews[0].preview.frame.identity.tick, "10");
  assert.equal(h.reviews[1].preview, null, "Any obsolete World presentation must be retired after the failed replacement");
  assert.equal(h.element("native-review-live").disabled, false, "The accepted native review remains independently closeable");
  const field = h.element("lab-replay-field"), caption = h.element("lab-replay-caption");
  assert.equal(field.children.length, 1, "The accepted inline canvas must remain available: " + caption.textContent);
  const acceptedCanvas = field.children[0];
  assert.equal(arcs.length, 3, "The real inline CanvasRenderer must still draw the accepted saved population");
  assert.match(caption.textContent, /Viewing tick 10 · 3 creatures.*Host verified the saved cut/);
  assert.equal(h.element("lab-replay-world").disabled, false);
  worldAvailable = true;
  h.element("lab-replay-world").emit("click");
  assert.equal(h.reviews.length, 3);
  assert.equal(h.reviews[2].preview, h.reviews[0].preview, "Retry must reuse the exact already accepted scientific DTO");
  assert.equal(h.reviews[2].source.endpoint, NATIVE_ENDPOINT);
  assert.equal(nativeReviewRequests(h).length, 1, "Retrying the display cannot fetch or reconstruct the source again");
  assert.equal(field.children[0], acceptedCanvas);
  assert.match(h.element("lab-notice").textContent, /No reconstruction request was sent/);
  h.element("native-review-live").emit("click");
  assert.equal(h.reviews.length, 4);
  assert.equal(h.reviews.at(-1).preview, null);
  assert.equal(field.children.length, 0);
  assert.equal(caption.textContent, "");
  assert.equal(h.element("lab-replay-world").disabled, true);
  assert.equal(h.requests.some(({ options }) => options.method === "POST"), false);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

// Parse the module's actual static markup. This fixture supplies DOM mechanics;
// source ownership, validation, request ordering and presentation stay in replay.mjs.
class ReplayElementFixture extends NativeElementFixture {
  style = {};
  get firstChild() { return this._leadingText ?? this.children[0] ?? null; }
  set innerHTML(markup) {
    this.replaceChildren();
    this._leadingText = null;
    const stack = [this];
    for (const token of markup.matchAll(/<\/?[^>]+>|[^<]+/g)) {
      const value = token[0];
      if (value.startsWith("</")) { stack.pop(); continue; }
      if (!value.startsWith("<")) {
        const parent = stack.at(-1);
        if (!parent.children.length && !parent._leadingText) {
          parent._leadingText = { nodeType: 3,
            get textContent() { return parent.textContent; },
            set textContent(text) { parent.textContent = String(text); } };
        }
        parent.textContent += value;
        continue;
      }
      const [, tag, attributes] = value.match(/^<([a-z][a-z0-9-]*)([^>]*)>$/);
      const node = this.ownerDocument.createElement(tag);
      for (const attribute of attributes.matchAll(/([a-z][a-z0-9-]*)(?:="([^"]*)")?/g)) {
        const [, name, text = ""] = attribute;
        node.setAttribute(name, text);
        if (name === "class") node.className = text;
        else if (["id", "type", "value", "min", "max"].includes(name)) node[name] = text;
      }
      stack.at(-1).append(node);
      if (!["input", "br", "hr", "img"].includes(tag)) stack.push(node);
    }
    assert.equal(stack.length, 1, "The actual replay markup must have balanced elements");
  }
  querySelectorAll(selector) {
    const attribute = selector.match(/^\[([a-z-]+)="([^"]*)"\]$/);
    const matches = (node) => selector.startsWith("#") ? node.id === selector.slice(1)
      : selector.startsWith(".") ? (node.className ?? "").split(/\s+/).includes(selector.slice(1))
      : attribute ? node.attributes[attribute[1]] === attribute[2] : node.tagName === selector.toUpperCase();
    return this.children.flatMap((child) => [...(matches(child) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
  prepend(...children) {
    for (const child of [...children].reverse()) {
      child.remove();
      child.parentNode = this;
      this.children.unshift(child);
    }
  }
  before(child) {
    assert.ok(this.parentNode, "Inserting a replay control needs an attached sibling");
    child.remove();
    child.parentNode = this.parentNode;
    this.parentNode.children.splice(this.parentNode.children.indexOf(this), 0, child);
  }
  contains(node) { return node === this || this.children.some((child) => child.contains(node)); }
}

test("replay groups distinct observed events by exact tick, bracketing delayed cues and retaining one event per ordinal", async () => {
  const { replayHighlights } = await loadModule("web/lib/replay.mjs", environment());
  const origin = 9007199254740992n;
  const cue = (n, ordinal, kind) => ({ tick: String(origin + BigInt(n)), ordinal, kind,
    uid: "9007199254740995", position: [13, 27] });
  const frame = (n, living, ...events) => ({ identity: { tick: String(origin + BigInt(n)) },
    snapshot: { agents: Array(living) }, creatureCues: { events } });
  const hit = cue(1, 4, "hit");
  const report = replayHighlights([
    frame(0, 8, cue(-1, 0, "hit"), cue(0, 1, "graze")),
    frame(4, 11, cue(4, 4, "hit"), hit, cue(1, 1, "hit"), cue(9, 1, "kill")),
    frame(8, 8, { ...hit }, cue(3, 2, "carcass"), cue(7, 1, "kill"), null,
      cue(4, -1, "hit"), { ...hit, tick: "broken" }, cue(7, 3, "unknown"),
      { ...cue(8, 7, "graze"), position: [Infinity, 5] },
      { ...cue(8, 8, "kill"), uid: "18446744073709551616" }, cue(8, 4294967296, "kill")),
  ]);
  assert.deepEqual(Array.from(report.groups.get("hit"), ({ tick, event }) => [tick - origin, event.ordinal]),
    [[1n, 1], [1n, 4], [4n, 4]]);
  assert.equal(report.groups.get("carcass")[0].after, 1);
  assert.equal(report.groups.get("kill")[0].after, 2);
  assert.equal(report.groups.get("kill").length, 1);
  assert.equal(report.groups.get("graze")[0].after, 0);
  assert.deepEqual(Array.from(report.samples, (s) => [s.living, s.change, s.activity]),
    [[8, null, 1], [11, 3, 4], [8, -3, 1]]);
  assert.equal(report.swing, 2, "A tie for largest change should lead to the more recent pair");
  assert.equal(replayHighlights([]).swing, null);
  assert.equal(replayHighlights([frame(1, 0), frame(2, 0)]).swing, null);
  assert.equal(replayHighlights([frame(1, 10), frame(2, 1), frame(3, 2)]).swing, 1);
});

async function createReplayHarness({ seekCheckpoint } = {}) {
  const document = { activeElement: null, createElement(tag) {
    const node = new ReplayElementFixture();
    node.tagName = tag.toUpperCase();
    node.ownerDocument = document;
    return node;
  } };
  const dock = document.createElement("nav");
  const world = document.createElement("button"), back = document.createElement("a");
  world.id = "world-tab";
  back.className = "site-back";
  dock.append(world, back);
  const { recentReplay, nativeReviewFrame, nativeLiveFrame } = await loadModule("web/lib/replay.mjs", environment({ document }));
  const changes = [], localCloses = [], localSeeks = [], liveCloses = [], locations = [];
  let nativeCloses = 0, labOpens = 0;
  const api = recentReplay(dock, {
    onLocate: (...args) => locations.push(args),
    onChange: (sourceChanged) => changes.push(sourceChanged),
    seekCheckpoint: (...args) => { localSeeks.push(args); return seekCheckpoint?.(...args); },
    closeCheckpoint: (id) => localCloses.push(id),
    closeNativeReview: () => { nativeCloses++; api.closeNativeReview(); },
    closeNativeLive: (sourceId) => { liveCloses.push(sourceId); api.closeNativeLive(sourceId); },
    openNativeLab: () => { labOpens++; },
  });
  return { api, dock, document, nativeReviewFrame, nativeLiveFrame, changes, localCloses, localSeeks, liveCloses, locations,
    nativeCloses: () => nativeCloses, labOpens: () => labOpens,
    nativeStrip: dock.querySelector(".native-review"),
    savedStrip: dock.querySelector('[aria-label="Checkpoint review"]') };
}

test("field highlights locate exact subjects, survive same-frame jumps and expire across replay windows", async () => {
  const { api, dock, locations } = await createReplayHarness();
  const get = (id) => dock.querySelector("#" + id);
  const capture = (tick, agents, ...events) => api.capture({
    identity: { tick: String(tick) }, snapshot: { agents }, creatureCues: { events },
  }, tick * 500);
  const target = { uid: "9007199254740993", generation: 84, health: 1.25 };
  const other = { ...target, uid: "9007199254740992" };
  const hit = { uid: target.uid, tick: "13", kind: "hit", position: [4, 8], ordinal: 1 };
  capture(10, [target, other], { ...hit, tick: "10", kind: "graze" });
  capture(20, [{ ...target, health: 0.75 }, other], hit, { ...hit, ordinal: 2, position: [8, 5] });
  capture(30, [other], { ...hit, tick: "22", kind: "kill" });
  get("recent-replay").click();
  const [category, counter, prev, next] = dock.querySelector(".replay-filter").children;
  const [before, after, inspect] = dock.querySelector(".replay-jumps").children;
  const text = () => get("replay-moments").querySelector("p").textContent;
  assert.equal(locations.length, 0);
  get("replay-highlights").click();
  assert.equal(api.current.identity.tick, "30");
  assert.match(text(), /Victim #9007199254740993.*Event 22.*Captured 30.*Only visible before/);
  assert.equal(inspect.disabled, true);
  before.click();
  inspect.click();
  assert.deepEqual(locations.at(-1), [[4, 8], target.uid]);
  assert.equal(api.current.identity.tick, "20");
  category.value = "hit";
  category.emit("change");
  assert.equal(counter.attributes["aria-valuetext"], "2 of 2");
  assert.match(text(), /Gen 84.*Health 1.25 → 0.75/);
  assert.deepEqual(locations.at(-1), [[8, 5]]);
  prev.click();
  assert.deepEqual(locations.at(-1), [[4, 8]]);
  assert.equal(prev.disabled, true);
  next.click();
  assert.deepEqual(locations.at(-1), [[8, 5]]);
  counter.value = "1";
  counter.emit("input");
  assert.deepEqual(locations.at(-1), [[4, 8]]);
  assert.match(text(), /^1\/2 /);
  const slider = get("replay-strip").querySelector("input");
  slider.value = "2";
  slider.emit("input");
  assert.equal(inspect.disabled, true);
  assert.equal(get("replay-trace").children[2].dataset.current, "true");
  assert.match(get("replay-census").textContent, /1 living \(-1\)/);
  category.value = "graze";
  category.emit("change");
  assert.equal(before.disabled, true);
  assert.match(text(), /Eater.*No earlier capture/);
  category.value = "swing";
  category.emit("change");
  assert.match(text(), /Living 2 → 1/);
  assert.equal(inspect.hidden, true);
  api.exit();
  const visits = locations.length;
  after.click();
  slider.emit("input");
  assert.equal(api.current, undefined);
  assert.equal(locations.length, visits);
  for (let n = 31; n <= 127; n++) capture(n, [other]);
  get("recent-replay").click();
  assert.equal(get("replay-highlights").disabled, true);
  assert.equal(get("replay-trace").children.length, 96);
  api.clear();
  assert.equal(api.current, undefined);
  assert.equal(get("recent-replay").disabled, true);
});

test("native drawing projection preserves source identity and validates sampled terrain before allocation", async () => {
  const { nativeReviewFrame } = await loadModule("web/lib/replay.mjs", environment());
  for (const targetTick of [undefined, "10", "42"]) {
    const preview = nativePreview(undefined, { targetTick });
    const frame = nativeReviewFrame(preview);
    assert.equal(frame.identity, preview.frame.identity);
    assert.equal(frame.snapshot, preview.frame.snapshot);
    assert.equal(frame.environment, preview.frame.environment);
    assert.equal(frame.identity.sessionId, NATIVE_SESSION);
    assert.equal(frame.identity.tick, targetTick ?? "10");
    assert.equal(frame.terrain.width, 2);
    assert.equal(frame.terrain.height, 2);
    assert.ok(frame.terrain.elevations instanceof Float32Array);
    assert.deepEqual([...frame.terrain.elevations], [0, .125, .25, .75]);
    assert.equal(frame.bodyRadius, 10, "The disclosed fixed glyph radius must not masquerade as a recovered native parameter");
    assert.equal(frame.desktopKey, undefined);
    assert.equal(frame.creatureCues, undefined);
  }
  for (const mutate of [
    (preview) => { preview.frame.environment.cells.pop(); },
    (preview) => { preview.frame.environment.sourceWidth = 3; },
    (preview) => { preview.frame.environment.width = 0; },
    (preview) => { preview.frame.environment.height = 1.5; },
    (preview) => { preview.frame.environment.cells[0].elevation = NaN; },
    (preview) => { preview.frame.environment.cells[0].elevation = 1e100; },
    (preview) => { preview.frame.identity.sessionId = "17"; },
    (preview) => { preview.verification.verifiedThroughTick = "41"; },
  ]) {
    const preview = nativePreview(undefined, { targetTick: "42" });
    mutate(preview);
    assert.throws(() => nativeReviewFrame(preview), "An inconsistent source or geometry must be refused before display");
  }
});

test("native replay strip acknowledges only its exact frame and preserves source and verification provenance", async () => {
  const h = await createReplayHarness();
  const preview = nativePreview(undefined, { targetTick: "42" });
  h.api.openNativeReview(preview, { endpoint: NATIVE_ENDPOINT });
  const frame = h.api.current;
  assert.equal(h.api.native.preview, preview);
  assert.equal(h.api.checkpoint, frame);
  assert.equal(h.nativeStrip.hidden, false);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "true");
  const provenance = nativeText(h.nativeStrip);
  for (const text of [NATIVE_ENDPOINT, NATIVE_SESSION, "ckpt-browser-source", "at tick 10", "Target tick 42",
    "b".repeat(16), "captured tick 50", "e".repeat(16), "does not provide a separate digest", "2 × 2 from 4 × 2", "fixed display radius"]) {
    assert.ok(provenance.includes(text), "Review provenance must disclose " + text);
  }
  h.api.presented({ ...frame });
  assert.equal(h.nativeStrip.attributes["aria-busy"], "true", "A different frame with identical identity is not this source's paint acknowledgement");
  h.api.presented(frame);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "false");
  assert.match(nativeText(h.nativeStrip), /Viewing native tick 42/);
  const invalid = nativePreview(undefined, { targetTick: "43" });
  invalid.frame.environment.cells.pop();
  assert.throws(() => h.api.openNativeReview(invalid));
  assert.equal(h.api.current, frame, "A refused replacement must preserve the last valid displayed source");
  h.api.clear({ keepNative: true });
  assert.equal(h.api.current, frame, "Replacing a local world must not invalidate an independent native cut");
  const [lab, live] = h.nativeStrip.querySelector(".native-review-actions").children;
  lab.emit("click");
  assert.equal(h.labOpens(), 1);
  live.focus();
  live.emit("click");
  assert.equal(h.api.current, undefined);
  assert.equal(h.nativeCloses(), 1, "A synchronous controller callback must not recursively close the same native review");
  assert.equal(h.document.activeElement.id, "world-tab");
  assert.deepEqual(h.localCloses, []);
  assert.deepEqual(h.localSeeks, []);
  assert.equal(h.nativeStrip.hidden, true);
  h.api.presented(frame);
  assert.equal(h.nativeStrip.hidden, true, "A paint completing after Live cannot restore an obsolete source");
  h.api.openNativeReview(preview);
  h.api.closeNativeReview();
  assert.equal(h.nativeCloses(), 1, "Host invalidation is not another user return-to-live command");
});

test("native source replacement fences pending local checkpoint seeks and obsolete native paints", async () => {
  let resolveSeek;
  const h = await createReplayHarness({ seekCheckpoint: () => new Promise((resolve) => { resolveSeek = resolve; }) });
  const localFrame = new OwnerFixture().frame();
  h.api.openCheckpoint({ id: 7, start: "7", end: "263", frame: localFrame }, "Local saved owner");
  const form = h.savedStrip.querySelector("form");
  form.children[1].value = "23";
  form.emit("submit");
  assert.deepEqual(h.localSeeks, [[7, "23"]]);
  h.api.openNativeReview(nativePreview());
  const first = h.api.current;
  assert.deepEqual(h.localCloses, [7], "Replacing an actual local saved review must release only its existing independent owner");
  const notifications = h.changes.length;
  resolveSeek({ frame: new OwnerFixture({ tick: 23 }).frame() });
  await flush();
  assert.equal(h.api.current, first);
  assert.equal(h.changes.length, notifications, "The obsolete local completion must neither repaint nor replace the native source");
  h.api.openNativeReview(nativePreview(undefined, { targetTick: "42" }));
  const second = h.api.current;
  h.api.presented(first);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "true");
  h.api.presented(second);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "false");
  h.api.exit();
  assert.equal(h.nativeCloses(), 1);
  assert.deepEqual(h.localCloses, [7]);
  assert.deepEqual(h.localSeeks, [[7, "23"]]);
});

function nativeLivePublication({ sessionId = NATIVE_SESSION, tick = 12, revision = tick,
  epoch = String(Math.floor(tick / 10000)), controlRevision = "0",
  count = 3, x = 20, terrainRevision = "1", paused = false, speed = 2 } = {}) {
  const { frame } = nativePreview();
  const agents = Array.from({ length: count }, (_, index) => ({
    uid: String(index + 1), id: String(index + 1), position: [x + index * 20, 30],
    velocity: [0, 0], color: [.4, .6, .5], heading: 0, energy: 1, health: 1,
    spikeLength: 0, boost: false, age: tick, generation: 0, herbivoreTendency: .5, brainKey: null,
  }));
  frame.environment.width = 4;
  frame.environment.cells.push(...frame.environment.cells.map((cell) => ({ ...cell })));
  frame.environment.terrainRevision = terrainRevision;
  frame.environment.foodRevision = String(tick);
  return { schema: "scriptbots.remote-frame.v2", kind: "canvas", coalescedPublications: "0",
    identity: { sessionId, tick: String(tick), publicationRevision: String(revision),
      scientificRevision: String(tick), controlRevision, configRevision: "0" },
    playback: { paused, speedMultiplier: speed },
    payload: { ...frame.snapshot, tick, epoch, world: { ...frame.snapshot.world, closed: true }, agents,
      summary: { ...frame.snapshot.summary, agentCount: count, totalEnergy: count } },
    environment: frame.environment };
}

function installNativeCanvasFixture(h) {
  const create = h.document.createElement, arcs = [], rasters = [];
  h.document.createElement = (tag) => {
    const node = create(tag);
    if (tag === "canvas") node.getContext = () => ({
      fillRect() {}, beginPath() {}, fill() {}, drawImage() {}, moveTo() {}, lineTo() {}, stroke() {},
      arc(x, y) { arcs.push([x, y]); }, putImageData(image) { rasters.push(image); },
    });
    return node;
  };
  h.context.ImageData = class {
    constructor(data, width, height) { Object.assign(this, { data, width, height }); }
  };
  return { arcs, rasters };
}

const nativeCanvasAcks = (socket) => socket.sent.filter((row) => row.command === "stream_ack" && row.channel === "canvas");
function assertNativeCanvasAck(socket, frame) {
  assert.deepEqual(nativeCanvasAcks(socket).at(-1), { protocol_version: 1, command: "stream_ack",
    session_id: frame.identity.sessionId, channel: "canvas", publication_revision: frame.identity.publicationRevision });
}

async function openNativeWatch(h, sessionId = NATIVE_SESSION) {
  await waitFor(() => !h.element("native-live-watch").disabled,
    "Watching needs the explicitly connected and observed owner");
  const count = h.sockets.length;
  h.element("native-live-watch").emit("click");
  await waitFor(() => h.sockets.length === count + 1, "Watch must create one separate read-only canvas connection");
  const socket = h.sockets.at(-1);
  socket.open();
  h.acknowledge(socket, sessionId);
  return socket;
}

test("native live canvas consumption advances the latest World independently of transport and paint acknowledgements", async () => {
  const view = await createReplayHarness();
  const beforeAck = [];
  let h, observer;
  h = await createNativeLabHarness({ onLive(frame, source) {
    if (!frame) { view.api.closeNativeLive(source.sourceId); return; }
    beforeAck.push(nativeCanvasAcks(observer).length);
    assert.equal(view.api.openNativeLive(frame, source), true);
    if (source.activate) h.api.enable(false);
  } });
  const drawing = installNativeCanvasFixture(h);
  h.simulation.send({ type: "speed", value: 4, worldId: 1 });
  const local = structuredClone({ state: h.simulation.owners[0].state, calls: h.simulation.owners[0].calls });
  const control = await h.connect();
  const mainCanvas = nativeLivePublication({ paused: true, speed: 1 });
  control.frame(mainCanvas);
  assertNativeCanvasAck(control, mainCanvas);
  assert.equal(h.liveFrames.length, 0, "The existing intervention canvas must not activate a World watch");
  observer = await openNativeWatch(h);
  assert.equal(h.wasmLoads(), 1, "The two streams share the existing decoder rather than constructing a local owner");
  assert.deepEqual(control.sent[0].channels, ["telemetry", "canvas"]);
  assert.equal(control.sent[0].max_fps, 1);
  assert.deepEqual(observer.sent[0].channels, ["canvas"]);
  assert.equal(observer.sent[0].max_fps, 20);
  const first = nativeLivePublication();
  observer.frame(first);
  assert.equal(h.liveFrames.length, 1);
  assert.equal(h.liveFrames[0].source.activate, true);
  assert.equal(h.liveFrames[0].source.endpoint, NATIVE_ENDPOINT);
  assert.equal(h.liveFrames[0].source.sessionId, NATIVE_SESSION);
  assert.equal(typeof h.liveFrames[0].source.sourceId, "string");
  assert.deepEqual(beforeAck, [0], "Credit cannot return before the consumer commits the frame");
  assert.equal(nativeCanvasAcks(observer).length, 1);
  assertNativeCanvasAck(observer, first);
  assert.equal(observer.closes.length, 0, "Hiding Lab reentrantly after acceptance must preserve this watch");
  assert.equal(drawing.arcs.length, 0, "The synchronous World switch hides Lab before inline painting");
  assert.equal(h.element("native-live-field").children.length, 0);
  const painted = view.api.current;
  assert.equal(view.nativeStrip.attributes["aria-busy"], "true",
    "A returned stream credit does not claim the World frame was painted");
  view.api.presented(painted);
  assert.equal(view.nativeStrip.attributes["aria-busy"], "false");
  const changed = nativeLivePublication({ tick: 13, count: 2, x: 90 });
  observer.frame(changed);
  assert.equal(h.liveFrames.at(-1).source.activate, false);
  assert.equal(h.liveFrames.at(-1).source.sourceId, h.liveFrames[0].source.sourceId);
  assert.equal(view.api.current.snapshot.tick, 13);
  assert.equal(view.api.current.snapshot.agents.length, 2);
  assert.deepEqual([...view.api.current.snapshot.agents[0].position], [90, 30]);
  assert.equal(view.api.current.terrain, painted.terrain, "New food/population observations do not rebuild unchanged terrain");
  view.api.presented(painted);
  assert.equal(view.nativeStrip.attributes["aria-busy"], "true", "An older completed paint cannot acknowledge a newer publication");
  view.api.presented(view.api.current);
  assert.equal(view.nativeStrip.attributes["aria-busy"], "false");
  observer.frame(changed);
  assert.equal(h.liveFrames.length, 2, "A duplicate publication returns credit without another delivery");
  assert.equal(nativeCanvasAcks(observer).length, 3);
  assertNativeCanvasAck(observer, changed);
  for (let tick = 14; tick <= 29; tick++) observer.frame(nativeLivePublication({ tick, count: tick % 4, x: 40 + tick }));
  assert.equal(view.api.current.identity.tick, "29");
  assert.equal(view.api.native.frame, view.api.current);
  assert.equal(drawing.arcs.length, 0, "Hidden Lab publications update the retained source without painting");
  assert.equal(h.element("native-live-field").children.length, 0);
  h.api.enable(true);
  assert.equal(h.element("native-live-field").children.length, 1, "Reopening creates one canvas for the latest accepted observation");
  assert.match(h.element("native-live-caption").textContent, /29/);
  assert.equal(drawing.arcs.length, 1, "Only the one-agent latest observation is painted on reopening");
  observer.frame(nativeLivePublication({ tick: 30, count: 2 }));
  observer.frame(nativeLivePublication({ tick: 31, count: 3 }));
  assert.equal(view.api.current.identity.tick, "31");
  assert.equal(h.element("native-live-field").children.length, 1);
  assert.equal(drawing.arcs.length, 6, "The actual CanvasRenderer draws each visible changing population");
  assert.equal(view.changes.filter(Boolean).length, 1, "Same-watch updates preserve selection/follow ownership");
  const deliveries = h.liveFrames.length;
  const nextMainCanvas = nativeLivePublication({ tick: 32, paused: true, speed: 1 });
  control.frame(nextMainCanvas);
  assertNativeCanvasAck(control, nextMainCanvas);
  assert.equal(h.liveFrames.length, deliveries, "Intervention canvas updates stay on their original independent consumer");
  assert.equal(control.sent.filter((row) => row.command === "subscribe").length, 1);
  assert.equal(control.closes.length, 0);
  assert.equal(nativeControlMutations(control).length, 0);
  assert.deepEqual({ state: h.simulation.owners[0].state, calls: h.simulation.owners[0].calls }, local);
  h.api.returnToLive();
  assert.equal(view.api.current, undefined);
  assert.equal(observer.closes.length, 1);
  assert.equal(control.closes.length, 0);
  h.api.disconnect();
});

test("Watch and Stop preserve original command lookups and an in-flight retained batch on the control connection", async () => {
  const h = await createNativeLabHarness();
  installNativeCanvasFixture(h);
  const control = await h.connect();
  const originalCanvas = nativeLivePublication({ paused: true, speed: 1 });
  control.frame(originalCanvas);
  assertNativeCanvasAck(control, originalCanvas);
  h.openControls();
  await waitFor(() => !h.element("native-owner-step").disabled, "Current health must authorize the original command");
  h.element("native-owner-step").emit("click");
  const original = nativeControlMutations(control)[0];
  h.element("native-owner-recover").emit("click");
  const lookup = nativeControlLookups(control)[0];
  assert.equal(lookup.idempotency_key, original.request_id);
  const commandReference = h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY);
  let advance, finish;
  h.route((request) => {
    if (request.url.pathname === "/lab/api/control/step-batches") return h.json(nativeBatchPage());
    if (request.url.pathname.endsWith("/retained-public-batch/advance")) {
      advance = request;
      return new Promise((resolve) => { finish = () => resolve(h.json(nativeCompletedBatch(2))); });
    }
  });
  h.openBatches();
  await waitFor(() => !h.element("native-batch-run").disabled, "The same healthy owner permits an explicit retained batch");
  h.element("native-batch-count").value = "2";
  h.element("native-batch-count").emit("input");
  h.element("native-batch-run").emit("click");
  await waitFor(() => !!advance, "The actual HTTP advance must be pending before toggling the watch");
  const batchReference = h.tabStorage.getItem(NATIVE_BATCH_REFERENCE);
  const observer = await openNativeWatch(h);
  const observed = nativeLivePublication({ tick: 13, revision: 14, controlRevision: "1", paused: true, speed: 1 });
  observer.frame(observed);
  assertNativeCanvasAck(observer, observed);
  h.element("native-live-stop").emit("click");
  assert.equal(observer.closes.length, 1);
  control.frame(observed);
  assertNativeCanvasAck(control, observed);
  assert.equal(control.closes.length, 0);
  assert.deepEqual(control.sent[0].channels, ["telemetry", "canvas"]);
  assert.equal(control.sent[0].max_fps, 1);
  assert.equal(control.sent.filter((row) => row.command === "subscribe").length, 1);
  assert.equal(nativeControlMutations(control).length, 1);
  assert.equal(nativeControlLookups(control).length, 1);
  assert.equal(nativeControlMutations(control)[0], original);
  assert.equal(nativeControlLookups(control)[0], lookup);
  assert.equal(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY), commandReference);
  assert.equal(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE), batchReference);
  assert.equal(advance.options.signal.aborted, false, "Stopping read-only video cannot cancel the independent batch");
  assert.equal(nativeBatchRequests(h).length, 2);
  assert.equal(observer.sent.some((row) => !["subscribe", "stream_ack"].includes(row.command)), false);
  nativeControlReceipt(control, lookup.request_id, { journal_state: "durable", settled: true });
  assert.equal(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY), null);
  finish();
  await waitFor(() => h.element("native-batch-status").dataset.state === "complete"
    && h.element("native-batch-status").dataset.pending === "false", "The original retained request must still settle");
  assert.equal(JSON.parse(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE)).creation.idempotency_key,
    JSON.parse(batchReference).creation.idempotency_key);
  assert.equal(nativeBatchRequests(h).length, 2, "Watch/Stop may not reserve or advance replacement work");
  assert.equal(nativeControlMutations(control).length, 1);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native World playback uses the matching owner and waits for an observed result", async () => {
  let h, playbackSource, health, finishHealth;
  h = await createNativeLabHarness({ onLive(frame, source) {
    if (frame && source.activate) {
      playbackSource = source.sourceId;
      h.api.enable(false, playbackSource);
    }
  } });
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status")) {
      health = request;
      return new Promise((resolve) => { finishHealth = resolve; });
    }
  });
  const schedule = h.context.setTimeout;
  let runPoll, clock = 1000;
  h.context.performance.now = () => clock;
  h.context.setTimeout = (callback, delay) => {
    if (delay === 1000) runPoll = callback;
    return schedule(callback, delay);
  };
  const owner = await h.connect();
  const observer = await openNativeWatch(h);
  observer.frame(nativeLivePublication({ paused: false, speed: 0 }));
  assert.equal(h.api.livePlayback().stopped, true, "An unpaused owner at zero speed needs Run");
  assert.equal(h.api.livePlayback().enabled, false);
  h.api.controlLivePlayback("toggle");
  assert.equal(nativeControlMutations(owner).length, 0, "A frame alone is not owner health");
  finishHealth(h.defaultResponse(health));
  await waitFor(() => h.api.livePlayback()?.enabled, "The matching healthy owner enables the dock");
  h.api.controlLivePlayback("toggle");
  h.api.controlLivePlayback("toggle");
  assert.deepEqual(nativeControlMutations(owner).map((request) => request.command), ["resume"]);
  assert.equal(h.api.livePlayback().stopped, true, "Clicking Run must not change observed playback");
  assert.equal(h.api.livePlayback().enabled, false);
  assert.equal(JSON.parse(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY)).commands[0].command, "resume");
  const resume = nativeControlMutations(owner)[0];
  nativeControlReceipt(owner, resume.request_id, {
    application_state: "admitted", journal_state: "pending", applied_tick: undefined, control_revision: 1,
  });
  clock += 1000;
  runPoll();
  const lookups = nativeControlLookups(owner);
  assert.deepEqual(lookups.map((request) => [request.command, request.command_id]), [
    ["status", "1234567890abcdef1234567890abcdef"],
  ], "Admission must trigger a bounded read of the exact command, without sending another mutation");
  clock += 1000;
  runPoll();
  assert.equal(nativeControlLookups(owner).length, 1, "Only one lookup may be in flight");
  assert.equal(nativeControlMutations(owner).length, 1);
  assert.equal(nativeControlLookups(observer).length, 0);
  nativeControlReceipt(owner, lookups[0].request_id, { journal_state: "pending", control_revision: 2 });
  observer.frame(nativeLivePublication({ tick: 13, controlRevision: "1", speed: 1 }));
  assert.equal(h.api.livePlayback().enabled, false, "An older frame cannot settle the applied command");
  observer.frame(nativeLivePublication({ tick: 14, controlRevision: "2", speed: 1 }));
  assert.equal(h.api.livePlayback().stopped, false);
  assert.equal(h.api.livePlayback().enabled, true);
  h.api.controlLivePlayback("step");
  assert.equal(nativeControlMutations(owner).length, 1, "Step requires a stopped owner");
  h.api.controlLivePlayback("toggle");
  assert.equal(nativeControlMutations(owner)[1].command, "pause");
  nativeControlReceipt(owner, nativeControlMutations(owner)[1].request_id, {
    command_id: "2234567890abcdef1234567890abcdef", control_revision: 3,
  });
  observer.frame(nativeLivePublication({ tick: 15, controlRevision: "3", paused: true, speed: 1 }));
  h.api.controlLivePlayback("step");
  const step = nativeControlMutations(owner)[2];
  assert.equal(step.command, "step");
  owner.message({ protocol_version: 1, request_id: step.request_id, type: "error", status: 503, message: "Outcome unavailable" });
  clock += 1000;
  runPoll();
  assert.equal(nativeControlLookups(owner).length, 1, "Uncertain admission remains an explicit recovery");
  h.api.controlLivePlayback("step");
  assert.equal(nativeControlMutations(owner).length, 3, "Only recovery may resolve the uncertain step");
  assert.match(h.api.livePlayback().message, /Open Lab to recover/);
  assert.ok(JSON.parse(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY)).commands.some((entry) => entry.requestId === step.request_id));
  assert.equal(nativeControlMutations(observer).length, 0);
  h.api.enable(false, "different-view");
  assert.equal(h.api.livePlayback(), null);
  h.api.controlLivePlayback("toggle");
  assert.equal(nativeControlMutations(owner).length, 3);
  h.api.enable(false, playbackSource);
  h.visibility(true);
  assert.equal(h.api.livePlayback(), null);
  assert.equal(observer.closes.length, 1);
  assert.equal(owner.closes.length, 0, "Hiding World does not disconnect its original control connection");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("the public pause editor preserves a native draft until the operator reloads changed rules", async () => {
  const app = await readFile(new URL("web/app.mjs", root), "utf8");
  const from = app.indexOf("let pauseRulesRevision;"), to = app.indexOf("function reportChanges(", from);
  const handlers = app.indexOf('  byId("pause-rules").addEventListener("input"');
  const end = app.indexOf('  speed.addEventListener("change"', handlers);
  assert.ok(from >= 0 && to > from && handlers > to && end > handlers);
  const fields = new Map();
  function byId(id) {
    if (!fields.has(id)) fields.set(id, { value: "", textContent: "", checked: false,
      addEventListener(event, handler) { this[event] = handler; }, get valueAsNumber() { return Number(this.value); } });
    return fields.get(id);
  }
  const calls = [];
  const rules = { auto_pause_on_spike_hit: true, auto_pause_age_above: 31, auto_pause_population_below: null };
  const state = { enabled: true, message: "", pauseReason: "Paused at tick 12",
    ruleSource: { sourceId: "watch", sessionId: "8", configRevision: "1", rules } };
  const replay = { native: { mode: "live", sourceId: "watch", frame: { playback: { paused: true, speedMultiplier: 1 } } } };
  const context = environment({ replay, byId, run: byId("run"), speed: byId("speed"), fastForwardButton: byId("ff"),
    fastForward: false, requestedFastForward: null, ready: true, failed: false, latest: { world: { id: 3 } },
    desk: { livePlayback: () => state, applyLivePauseRules: (draft, replacement) => {
      calls.push([draft, replacement]); return true;
    } } });
  runInContext(app.slice(from, to) + app.slice(handlers, end), context);
  context.syncPlaybackControls();
  const form = byId("pause-rules"), age = byId("pause-age");
  assert.equal(byId("pause-reason").textContent, state.pauseReason);
  age.value = "70";
  form.input();
  state.ruleSource = { ...state.ruleSource, configRevision: "2", rules: { ...rules, auto_pause_age_above: 52 } };
  context.syncPlaybackControls();
  assert.equal(age.value, "70");
  assert.equal(byId("reload-native-pause-rules").hidden, false);
  await form.submit({ preventDefault() {} });
  assert.equal(calls.length, 0);
  byId("reload-native-pause-rules").click();
  assert.equal(Number(age.value), 52);
  assert.equal(byId("reload-native-pause-rules").hidden, true);
  age.value = "";
  byId("pause-population").value = "0";
  form.input();
  await form.submit({ preventDefault() {} });
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0].configRevision, "2");
  assert.deepEqual({ ...calls[0][1] }, { ...rules, auto_pause_age_above: null, auto_pause_population_below: 0 });

  // Switch to the local owner. Its matching frame may arrive on either side
  // of the reply, and the following edit must clear the acknowledgement.
  replay.native = undefined;
  Object.assign(context.latest, { identity: { configRevision: "1" }, pauseRules: rules,
    playback: { paused: true } });
  context.syncPlaybackControls();
  const receipt = byId("pause-rules-result");
  for (const frameFirst of [false, true]) {
    age.value = frameFirst ? "28" : "14";
    form.input();
    assert.equal(receipt.textContent, "");
    let publish;
    context.request = async (action, data) => {
      assert.equal(action, "pauseRules");
      assert.equal(age.disabled, true);
      publish = () => {
        context.latest.identity.configRevision = frameFirst ? "3" : "2";
        context.latest.pauseRules = data.rules;
        context.syncPlaybackControls();
      };
      if (frameFirst) publish();
    };
    await form.submit({ preventDefault() {} });
    if (!frameFirst) publish();
    assert.equal(receipt.textContent, "Pause rules applied.");
    assert.equal(age.disabled, false);
  }
  context.latest.world.id++;
  context.syncPlaybackControls();
  assert.equal(receipt.textContent, "");
});

test("World fences Lab commands and an earlier Watch until the original application is visible", async () => {
  let h;
  h = await createNativeLabHarness({ onLive(frame, source) {
    if (frame && source.activate) h.api.enable(false, source.sourceId);
  } });
  installNativeCanvasFixture(h);
  const rules = { auto_pause_on_spike_hit: false, auto_pause_age_above: null, auto_pause_population_below: 4 };
  h.route(async (request) => {
    if (!request.url.pathname.endsWith("/owner/status")) return;
    const status = await h.defaultResponse(request).json();
    return h.json({ ...status, pauseRules: rules, autoPauseReason: null });
  });
  const owner = await h.connect();
  const initial = nativeLivePublication({ paused: true, speed: 1 });
  owner.frame(initial);
  h.openControls();
  await waitFor(() => !h.element("native-owner-step").disabled, "Lab must see writable native playback");
  h.element("native-owner-step").emit("click");
  const [step] = nativeControlMutations(owner);
  assert.equal(step.command, "step");

  const observer = await openNativeWatch(h);
  observer.frame(initial);
  await waitFor(() => h.api.livePlayback()?.ruleSource, "World must see the same owner's rules");
  const first = h.api.livePlayback();
  assert.equal(first.enabled, false, "Lab's unresolved Step blocks World even before World has sent a command");
  assert.match(first.message, /Open Lab to recover/);
  h.api.controlLivePlayback("step");
  assert.throws(() => h.api.applyLivePauseRules(first.ruleSource, rules), /changed or the owner/);
  assert.equal(nativeControlMutations(owner).length, 1);

  nativeControlReceipt(owner, step.request_id, { journal_state: "pending", control_revision: 1 });
  assert.equal(h.api.livePlayback().enabled, false, "The displayed frame still predates application");
  const afterStep = nativeLivePublication({ tick: 13, controlRevision: "1", paused: true, speed: 1 });
  observer.frame(afterStep);
  assert.equal(h.api.livePlayback().enabled, true, "A pending journal does not hold an observed application");
  const changedRules = { ...rules, auto_pause_population_below: 0 };
  h.api.applyLivePauseRules(h.api.livePlayback().ruleSource, changedRules);
  const config = nativeControlMutations(owner)[1];
  assert.equal(config.command, "pause_rules");
  h.api.enable(true);
  assert.equal(h.api.stopLive(first.ruleSource.sourceId), true);

  const reopened = await openNativeWatch(h);
  reopened.frame(afterStep);
  await waitFor(() => h.api.livePlayback()?.ruleSource, "The replacement Watch acquired a current source");
  const again = h.api.livePlayback();
  assert.notEqual(again.ruleSource.sourceId, first.ruleSource.sourceId);
  assert.equal(again.enabled, false, "Replacing Watch cannot discard its unconfirmed rule replacement");
  h.api.controlLivePlayback("toggle");
  assert.throws(() => h.api.applyLivePauseRules(again.ruleSource, changedRules), /changed or the owner/);
  assert.equal(nativeControlMutations(owner).length, 2);
  assert.equal(nativeControlMutations(observer).length + nativeControlMutations(reopened).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native World pause rules bind edits and latched reasons to the displayed owner", async () => {
  let h;
  h = await createNativeLabHarness({ onLive(frame, source) {
    if (frame && source.activate) h.api.enable(false, source.sourceId);
  } });
  const original = { auto_pause_on_spike_hit: false, auto_pause_age_above: 64, auto_pause_population_below: 0 };
  const replacement = { auto_pause_on_spike_hit: true, auto_pause_age_above: null, auto_pause_population_below: 0 };
  h.route(async (request) => {
    if (!request.url.pathname.endsWith("/owner/status")) return;
    const status = await h.defaultResponse(request).json();
    return h.json({ ...status, pauseRules: original, autoPauseReason: "Maximum age reached at tick 12" });
  });
  const owner = await h.connect();
  const observer = await openNativeWatch(h);
  observer.frame(nativeLivePublication({ paused: true, speed: 1 }));
  await waitFor(() => h.api.livePlayback()?.ruleSource, "Current pause rules must come from native owner status");
  const { ruleSource, pauseReason } = h.api.livePlayback();
  assert.deepEqual({ ...ruleSource.rules }, original);
  assert.equal(pauseReason, "Maximum age reached at tick 12");
  for (const stale of [{ sourceId: "previous-watch" }, { sessionId: "42" }, { configRevision: "1" }]) {
    assert.throws(() => h.api.applyLivePauseRules({ ...ruleSource, ...stale }, replacement), /changed or the owner/);
  }
  assert.equal(nativeControlMutations(owner).length, 0);
  h.api.applyLivePauseRules(ruleSource, replacement);
  const [command] = nativeControlMutations(owner);
  assert.equal(command.command, "pause_rules");
  assert.equal(command.session_id, NATIVE_SESSION);
  assert.equal(command.expected_config_revision, "0");
  assert.deepEqual(command.rules, replacement);
  assert.throws(() => h.api.applyLivePauseRules(ruleSource, replacement), /changed or the owner/);
  assert.equal(nativeControlMutations(owner).length, 1);
  const saved = JSON.parse(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY)).commands[0];
  assert.deepEqual(saved.rules, replacement);
  assert.equal(saved.requestId, command.request_id);
  nativeControlReceipt(owner, command.request_id, { control_revision: 1, config_revision: 1 });
  const next = nativeLivePublication({ tick: 13, controlRevision: "1", paused: true, speed: 1 });
  next.identity.configRevision = "1";
  observer.frame(next);
  assert.equal(h.api.livePlayback().pauseReason, null, "A previous tick's latch cannot describe the displayed frame");
  assert.equal(h.api.livePlayback().ruleSource, null, "Obsolete settings cannot start another edit");
  assert.equal(nativeControlMutations(observer).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("entering native World pauses a pending batch and returning to Lab resumes only its retained original", async () => {
  const view = await createReplayHarness();
  let h;
  h = await createNativeLabHarness({ onLive(frame, source) {
    if (!frame) { view.api.closeNativeLive(source.sourceId); return; }
    assert.equal(view.api.openNativeLive(frame, source), true);
    if (source.activate) h.api.enable(false);
  } });
  installNativeCanvasFixture(h);
  const control = await h.connect();
  h.openBatches();
  let pendingAdvance, finishLate, advances = 0;
  const observedFirst = nativeBatchPage({ phase: "ready", attempted_count: 1, admitted_count: 1,
    applied_count: 1, settled_count: 1, entries: [nativeBatchEntry(0)] });
  h.route((request) => {
    const path = request.url.pathname;
    if (path === "/lab/api/control/step-batches") return h.json(nativeBatchPage());
    if (path === "/lab/api/control/step-batches/retained-public-batch/advance") {
      if (++advances > 1) return h.json(nativeCompletedBatch(2));
      pendingAdvance = request;
      // Deliberately deliver after abort: losing the response cannot cancel a
      // step that the owner may already have admitted or applied.
      return new Promise((resolve) => { finishLate = () => resolve(h.json(observedFirst)); });
    }
    if (path === "/lab/api/control/step-batches/retained-public-batch") return h.json(observedFirst);
  });
  await waitFor(() => !h.element("native-batch-run").disabled, "The visible healthy owner must permit the original batch");
  h.element("native-batch-count").value = "2";
  h.element("native-batch-count").emit("input");
  h.element("native-batch-run").emit("click");
  await waitFor(() => pendingAdvance, "The original retained advance must be pending before World activation");
  const reference = h.tabStorage.getItem(NATIVE_BATCH_REFERENCE);
  const original = JSON.parse(reference);
  const observer = await openNativeWatch(h);
  const frame = nativeLivePublication({ paused: true, speed: 1 });
  observer.frame(frame);
  assertNativeCanvasAck(observer, frame);
  assert.equal(view.api.native.mode, "live");
  assert.equal(pendingAdvance.options.signal.aborted, true,
    "Actual first-frame activation hides Lab and pauses its client-side batch continuation");
  assert.equal(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE), reference);
  assert.equal(control.closes.length, 0);
  assert.equal(observer.closes.length, 0, "The accepted World stream survives the reentrant Lab hide");
  assert.match(h.element("native-batch-status").textContent, /paused/);
  finishLate();
  await waitFor(() => h.element("native-batch-status").dataset.pending === "false",
    "The late original response must release the transport slot without starting another continuation");
  assert.equal(advances, 1);
  assert.equal(nativeBatchRequests(h).length, 2);
  assert.equal(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE), reference);
  h.api.enable(true);
  await waitFor(() => !h.element("native-batch-resume").disabled,
    "Returning to Lab must recover current health before permitting explicit continuation");
  assert.equal(nativeBatchRequests(h).length, 2, "Returning to Lab cannot resume the paused batch automatically");
  assert.equal(view.api.native.mode, "live", "Returning to Lab retains the selected native watch");
  h.element("native-batch-resume").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "complete"
    && h.element("native-batch-status").dataset.pending === "false",
  "Explicit Resume must read and finish the same retained batch");
  const requests = nativeBatchRequests(h);
  assert.equal(requests.length, 4);
  assert.equal(requests.filter(({ url }) => url.pathname === "/lab/api/control/step-batches").length, 1);
  assert.deepEqual(JSON.parse(requests[0].options.body), original.creation);
  assert.equal(requests[2].url.pathname, "/lab/api/control/step-batches/" + original.batchId);
  assert.equal(requests[2].options.method ?? "GET", "GET");
  assert.equal(requests[3].url.pathname, pendingAdvance.url.pathname);
  assert.equal(requests[3].options.method, "POST");
  assert.equal(requests[3].options.body, undefined);
  assert.equal(advances, 2);
  assert.equal(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE), reference);
  assert.ok(requests.every(({ options }) => options.headers["X-ScriptBots-Session"] === original.sessionId));
  assert.equal(control.sent.filter((row) => row.command === "subscribe").length, 1);
  assert.equal(nativeControlMutations(control).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native live Watch fences pending activation, obsolete frames, foreign owners and checkpoint replacement", async () => {
  for (const action of ["stop", "hidden before first frame", "hidden page", "disconnect", "replacement",
    "foreign handshake", "foreign frame", "checkpoint"]) {
    const h = await createNativeLabHarness();
    installNativeCanvasFixture(h);
    const control = await h.connect();
    const observer = await openNativeWatch(h, action === "foreign handshake" ? "17" : NATIVE_SESSION);
    const pending = action === "hidden before first frame" || action === "foreign handshake";
    if (!pending) {
      observer.frame(nativeLivePublication());
      assert.equal(h.liveFrames.filter((row) => row.frame).length, 1, action + ": establish the actual source");
    }
    let replacement;
    if (action === "stop") h.element("native-live-stop").emit("click");
    else if (action === "hidden before first frame") h.api.enable(false);
    else if (action === "hidden page") h.visibility(true);
    else if (action === "disconnect") h.api.disconnect();
    else if (action === "replacement") {
      h.api.disconnect();
      replacement = await h.connect("19");
      const next = await openNativeWatch(h, "19");
      next.frame(nativeLivePublication({ sessionId: "19", tick: 13 }));
      assert.equal(h.liveFrames.at(-1).source.sessionId, "19");
      assert.notEqual(h.liveFrames.at(-1).source.sourceId, h.liveFrames[0].source.sourceId);
    } else if (action === "foreign frame") {
      observer.frame(nativeLivePublication({ sessionId: "17", tick: 13 }));
    } else if (action === "checkpoint") {
      h.route((request) => nativeReviewRoute(h, request));
      h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
      h.element("lab-checkpoint-review").emit("click");
      await waitFor(() => h.reviews.some((row) => row.preview), "An explicitly accepted checkpoint replaces the live source");
    }
    assert.equal(observer.closes.length, 1, action + ": retire the old canvas connection exactly once");
    const deliveries = h.liveFrames.length, credits = nativeCanvasAcks(observer).length;
    const current = h.liveFrames.at(-1);
    observer.frame(nativeLivePublication({ tick: 99, x: 190 }));
    assert.equal(h.liveFrames.length, deliveries, action + ": a late publication cannot reactivate its retired source");
    assert.equal(nativeCanvasAcks(observer).length, credits, action + ": no new credit belongs to the retired connection");
    assert.equal(h.liveFrames.at(-1), current);
    if (action !== "replacement") assert.equal(h.element("native-live-field").children.length, 0);
    if (!["replacement", "disconnect"].includes(action)) {
      assert.equal(control.closes.length, 0, action + ": the independent control connection must survive");
    }
    if (pending) assert.equal(h.liveFrames.some((row) => row.frame), false);
    if (action === "foreign handshake") assert.match(h.element("native-live-status").textContent, /different native owner session/i);
    if (action === "foreign frame") assert.equal(credits, 1, "A foreign publication must never receive accepted-frame credit");
    const sockets = h.sockets.length;
    h.api.enable(true);
    h.visibility(false);
    assert.equal(h.sockets.length, sockets, "Visibility restoration never starts another watch automatically");
    assert.equal(nativeControlMutations(replacement ?? control).length, 0);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

test("native live renderer refusal retains inline animation and explicitly retries the newest cached frame", async () => {
  let available = false;
  const h = await createNativeLabHarness({ onLive(frame) {
    if (frame && !available) throw new Error("World renderer unavailable");
  } });
  const drawing = installNativeCanvasFixture(h);
  const control = await h.connect();
  const observer = await openNativeWatch(h);
  observer.frame(nativeLivePublication());
  assert.equal(h.liveFrames.length, 2);
  assert.equal(h.liveFrames[0].frame.payload.tick, 12);
  assert.equal(h.liveFrames[1].frame, null);
  assert.match(h.element("native-live-status").textContent, /World renderer unavailable/);
  assert.equal(h.element("native-live-field").children.length, 1);
  assert.equal(drawing.arcs.length, 3);
  assert.equal(nativeCanvasAcks(observer).length, 1, "A committed inline observation still returns stream credit");
  observer.frame(nativeLivePublication({ tick: 13, count: 2, x: 80 }));
  assert.equal(h.liveFrames.length, 2, "A failed World renderer is not retried automatically every publication");
  assert.match(h.element("native-live-caption").textContent, /13/);
  assert.equal(h.element("native-live-field").children.length, 1);
  assert.equal(drawing.arcs.length, 5, "The real inline renderer continues consuming later native populations");
  assert.equal(nativeCanvasAcks(observer).length, 2);
  const requests = h.requests.length;
  available = true;
  h.element("native-live-open").emit("click");
  assert.equal(h.liveFrames.length, 3);
  assert.equal(h.liveFrames[2].frame.payload.tick, 13, "Cached reopening must use the newest accepted publication");
  assert.equal(h.liveFrames[2].source.activate, true);
  assert.equal(h.liveFrames[2].source.sourceId, h.liveFrames[0].source.sourceId);
  assert.equal(h.requests.length, requests);
  assert.equal(h.sockets.length, 2);
  assert.equal(observer.sent.filter((row) => row.command === "subscribe").length, 1);
  observer.frame(nativeLivePublication({ tick: 14, count: 1 }));
  assert.equal(h.liveFrames.at(-1).frame.payload.tick, 14);
  assert.equal(h.liveFrames.at(-1).source.activate, false, "An explicit successful reopening restores later display updates");
  h.element("native-live-stop").emit("click");
  assert.equal(h.liveFrames.at(-1).frame, null);
  assert.equal(h.element("native-live-field").children.length, 0);
  assert.equal(control.closes.length, 0);
  assert.equal(nativeControlMutations(control).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native live projection validates source continuity and reuses terrain only across the same geometry and terrain revision", async () => {
  const { nativeLiveFrame } = await loadModule("web/lib/replay.mjs", environment());
  const source = { endpoint: NATIVE_ENDPOINT, sessionId: NATIVE_SESSION, sourceId: "watch-a" };
  const first = nativeLivePublication();
  const frame = nativeLiveFrame(first, source);
  assert.equal(frame.identity, first.identity);
  assert.equal(frame.snapshot, first.payload);
  assert.equal(frame.nativeSource.endpoint, NATIVE_ENDPOINT);
  assert.equal(frame.nativeSource.sessionId, NATIVE_SESSION);
  assert.equal(frame.nativeSource.sourceId, "watch-a");
  assert.ok(Object.isFrozen(frame.nativeSource));
  assert.deepEqual([...frame.terrain.elevations], [0, .125, .25, .75, 0, .125, .25, .75]);
  assert.equal(frame.bodyRadius, 10);
  assert.equal(frame.desktopKey, undefined);
  const next = nativeLivePublication({ tick: 13, count: 1, x: 90 });
  next.environment.foodRevision = "7";
  next.environment.hydrologyRevision = "9";
  const moved = nativeLiveFrame(next, source, frame);
  assert.equal(moved.terrain, frame.terrain);
  assert.equal(moved.snapshot.agents.length, 1);
  assert.equal(moved.snapshot.agents[0].position[0], 90);
  const terrain = nativeLivePublication({ tick: 14, terrainRevision: "2" });
  terrain.environment.cells[0].elevation = .875;
  const changed = nativeLiveFrame(terrain, source, moved);
  assert.notEqual(changed.terrain, moved.terrain);
  assert.equal(changed.terrain.elevations[0], .875);
  const resized = nativeLivePublication({ tick: 15, terrainRevision: "2" });
  resized.payload.world.width = 800;
  resized.environment.width = resized.environment.sourceWidth = 8;
  resized.environment.cells.push(...resized.environment.cells.map((cell) => ({ ...cell })));
  assert.notEqual(nativeLiveFrame(resized, source, changed).terrain, changed.terrain);
  assert.throws(() => nativeLiveFrame(first, source, moved), "A source cannot regress its observed identity");
  const replacement = nativeLiveFrame(next, { ...source, sourceId: "watch-b" }, frame);
  assert.notEqual(replacement.terrain, frame.terrain, "A different explicit watch builds its own terrain projection");
  assert.equal(replacement.nativeSource.sourceId, "watch-b");
  assert.throws(() => nativeLiveFrame(next, { ...source, endpoint: "wss://other.example/api/ws/stream" }, frame),
    "An existing watch cannot silently change endpoint");
  assert.throws(() => nativeLiveFrame(nativeLivePublication({ sessionId: "17", tick: 13 }),
    { ...source, sessionId: "17" }, frame), "An existing watch cannot silently change native owner");
  const beforeEpoch = nativeLiveFrame(nativeLivePublication({ tick: 9999 }), source, moved);
  const afterEpoch = nativeLiveFrame(nativeLivePublication({ tick: 10000 }), source, beforeEpoch);
  assert.equal(afterEpoch.snapshot.epoch, "1");
  assert.equal(afterEpoch.terrain, beforeEpoch.terrain, "A normal evolution epoch boundary does not replace unchanged terrain");
  assert.throws(() => nativeLiveFrame(nativeLivePublication({ tick: 10001, epoch: "0" }), source, afterEpoch),
    "Monotonic ticks cannot disguise a decreasing evolution epoch");
  for (const mutate of [
    (value) => { value.schema = "scriptbots.remote-frame.v1"; },
    (value) => { value.kind = "telemetry"; },
    (value) => { value.identity.sessionId = "17"; },
    (value) => { value.identity.tick = 12; },
    (value) => { value.payload.tick = 13; },
    (value) => { value.payload.epoch = "01"; },
    (value) => { value.payload.summary.agentCount++; },
    (value) => { value.playback.speedMultiplier = Infinity; },
    (value) => { value.environment.cells.pop(); },
    (value) => { value.environment.terrainRevision = "01"; },
  ]) {
    const invalid = nativeLivePublication();
    mutate(invalid);
    assert.throws(() => nativeLiveFrame(invalid, source), "Malformed or foreign native observations cannot become a World source");
  }
});

test("native live updates preserve same-source selection identity and cannot replace later checkpoints or local owners", async () => {
  const h = await createReplayHarness();
  const source = { endpoint: NATIVE_ENDPOINT, sessionId: NATIVE_SESSION, sourceId: "watch-a", activate: true };
  const first = nativeLivePublication();
  assert.equal(h.api.openNativeLive(first, { ...source, activate: false }), false,
    "An unsolicited update cannot open a new World source");
  assert.equal(h.api.current, undefined);
  assert.equal(h.api.openNativeLive(first, source), true);
  const oldFrame = h.api.current;
  assert.equal(h.api.native.mode, "live");
  assert.equal(h.api.native.sourceId, "watch-a");
  assert.equal(h.nativeStrip.attributes["aria-label"], "Native live World");
  assert.equal(h.nativeStrip.querySelector(".checkpoint-heading").firstChild.textContent, "Native live World");
  assert.equal(h.nativeStrip.querySelector("summary").textContent, "Source and presentation");
  const provenance = h.nativeStrip.querySelector(".native-review-source").textContent;
  assert.ok(provenance.includes(NATIVE_ENDPOINT));
  assert.ok(provenance.includes(NATIVE_SESSION));
  assert.doesNotMatch(provenance, /checkpoint|digest/i, "A live observation has no saved-cut or reconstructed endpoint proof");
  assert.deepEqual(h.changes, [true]);
  const second = nativeLivePublication({ tick: 13, count: 1, x: 90 });
  assert.equal(h.api.openNativeLive(second, { ...source, activate: false }), true);
  assert.deepEqual(h.changes, [true, false], "A publication update preserves the existing source's selection/follow context");
  assert.equal(h.api.current.snapshot.agents[0].uid, oldFrame.snapshot.agents[0].uid);
  assert.equal(h.api.current.snapshot.agents[0].position[0], 90);
  h.api.presented(oldFrame);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "true");
  h.api.presented(h.api.current);
  assert.equal(h.nativeStrip.attributes["aria-busy"], "false");
  const terrain = h.api.current.terrain;
  h.api.openNativeLive(nativeLivePublication({ tick: 9999 }), { ...source, activate: false });
  h.api.openNativeLive(nativeLivePublication({ tick: 10000 }), { ...source, activate: false });
  assert.equal(h.api.current.snapshot.epoch, "1");
  assert.equal(h.api.current.terrain, terrain);
  assert.deepEqual(h.changes, [true, false, false, false], "The scientific epoch boundary preserves the watch's selection identity");
  const epochFrame = h.api.current;
  assert.throws(() => h.api.openNativeLive(nativeLivePublication({ tick: 10001, epoch: "0" }), { ...source, activate: false }));
  assert.equal(h.api.current, epochFrame, "A refused publication preserves the last accepted World state");
  h.api.closeNativeLive("watch-foreign");
  assert.equal(h.api.native.sourceId, "watch-a");
  h.api.openNativeReview(nativePreview());
  const checkpoint = h.api.current;
  assert.equal(h.api.native.mode, "checkpoint");
  assert.deepEqual(h.liveCloses, ["watch-a"]);
  assert.equal(h.api.openNativeLive(nativeLivePublication({ tick: 10001 }), { ...source, activate: false }), false);
  assert.equal(h.api.current, checkpoint);
  h.api.closeNativeLive("watch-a");
  assert.equal(h.api.current, checkpoint, "An obsolete watch close cannot clear a checkpoint review");
  h.api.openNativeLive(first, { ...source, sourceId: "watch-b" });
  const local = new OwnerFixture().frame();
  local.snapshot.agents = [{ uid: "1", position: [3, 4], color: [.1, .2, .3], health: 1 }];
  local.snapshot.summary.agentCount = 1;
  h.api.openCheckpoint({ id: 7, start: "7", end: "263", frame: local }, "Local owner with the same UID");
  assert.equal(h.api.current, local);
  assert.equal(h.api.current.snapshot.agents[0].uid, "1");
  assert.notEqual(h.api.current.identity.sessionId, NATIVE_SESSION);
  assert.deepEqual(h.liveCloses, ["watch-a", "watch-b"]);
  assert.equal(h.api.openNativeLive(second, { ...source, sourceId: "watch-b", activate: false }), false);
  assert.equal(h.api.current, local);
  assert.deepEqual(h.localSeeks, []);
  assert.deepEqual(h.localCloses, [], "Watching and stopping native frames cannot release the current local review owner");
  h.api.exit();
  assert.deepEqual(h.localCloses, [7], "The local owner is released only when its own review is explicitly closed");
});

function inspectionFixture(frame, uid = "1", observedTick = frame.identity.tick) {
  const tick = String(observedTick);
  const revisions = { scientific: tick, control: frame.identity.controlRevision, config: frame.identity.configRevision };
  const sensors = Array.from({ length: 4 }, (_, eye) =>
    ["red", "green", "blue", "density"].map((name) => "eye" + eye + "_" + name)).flat()
    .concat(["food", "energy", "health", "age", "temperature", "blood", "sound", "smell", "clock0"]);
  const outputs = ["wheel_left_fwd", "wheel_left_back", "wheel_right_fwd", "wheel_right_back",
    "spike_target", "boost", "sound_output", "give_intent", "reproduce"];
  return { schema: "scriptbots.agent-inspection.v1", uid,
    source: { sessionId: frame.identity.sessionId, epoch: (frame.snapshot ?? frame.payload).epoch,
      tick, publicationRevision: String(BigInt(frame.identity.publicationRevision)
        + BigInt(tick) - BigInt(frame.identity.tick)), published: revisions, inspected: { ...revisions } },
    brain: "registry:native-controller", brainBound: true, health: 1, age: 9, generation: 3,
    energy: 1.25, foodBalanceTotal: 2.5, foodDelta: .125, herbivoreTendency: .8,
    temperaturePreference: .5, soundOutput: .2, giveIntent: .1, reproductionCounter: .4,
    clockScales: [50, 60], hybrid: false, lineage: ["9007199254740993", null],
    mutationRates: { primary: .003, secondary: .05 },
    traitModifiers: { smell: .3, sound: .4, hearing: 1, eye: 1.5, blood: 1.5 },
    eyeDirection: [0, .6, 1.5, 3.2], eyeFov: [.5, .3, .8, .6],
    sensors: sensors.map((name, index) => ({ name, value: index / sensors.length })),
    outputs: outputs.map((name, index) => ({ name, value: index / outputs.length })) };
}

function brainInspectionFixture(frame, uid = "1", observedTick = frame.identity.tick) {
  const detail = inspectionFixture(frame, uid, observedTick);
  const values = Array.from({ length: 34 }, (_, index) => (index - 17) / 17);
  const connections = Array.from({ length: detail.outputs.length }, (_, index) => ({ from: 4, to: index + 25, weight: -.25 }));
  return { schema: "scriptbots.brain-activity.v1", source: detail.source, uid,
    limits: { max_layers: 64, max_name_bytes: 1024, max_values: 4096, max_edges: 1024,
      max_payload_bytes: 65536, max_source_scalars: 65536 }, status: "ready", activitySource: "evaluator_state",
    activations: { layers: [{ name: "state", width: values.length, height: 1, values }], connections,
      output_slots: detail.outputs.map((_, index) => index + 25), truncated: false },
    build: { source_scalars: values.length, source_layers: 1, source_name_bytes: 5, source_values: values.length,
      source_edges: connections.length, retained_layers: 1, retained_name_bytes: 5, retained_values: values.length,
      retained_edges: connections.length, retained_payload_bytes: 1024, truncated: false },
    outputs: detail.outputs.map(({ name }, index) => ({ output_index: index, output_name: name,
      raw_value: .5, effective: { clamped: { raw: .5, applied: .5 } }, method: "one_hop_weight_activation",
      non_finite_skipped: 0, inputs: [{ input_index: 4, sensor_name: detail.sensors[4].name,
        contribution: -.125, weight: -.25, activation: .5 }] })) };
}

function genomeInspectionFixture(frame, uid = "1", { locusOffset = 0, deltaOffset = 0,
  digest = "1".repeat(64), observedTick = frame.identity.tick } = {}) {
  const total = GENOME_LIMITS.locusPageSize * 2 + 2, changed = GENOME_LIMITS.deltaPageSize + 3;
  const loci = Array.from({ length: Math.min(GENOME_LIMITS.locusPageSize, total - locusOffset) }, (_, at) => {
    const index = locusOffset + at;
    return { index, label: "cell " + index, locus: { Cell: index }, value: { Scalar: index / 2 } };
  });
  const deltas = Array.from({ length: Math.min(GENOME_LIMITS.deltaPageSize, changed - deltaOffset) }, (_, at) =>
    ({ Scalar: { locus: { Cell: deltaOffset + at }, before: 0, after: .5 } }));
  const parentUid = "9007199254740993", parentDigest = "2".repeat(64);
  return { schema: "scriptbots.genome-inspection.v2", uid, source: inspectionFixture(frame, uid, observedTick).source,
    limits: { ...GENOME_LIMITS }, status: "ready", familyId: "assembly", schemaVersion: 1,
    genomeDigest: digest, generation: 3, provenance: { createdAt: "0", parentUids: [parentUid, null],
      parentGenomeDigests: [parentDigest, null], derivation: "MutationOnly" },
    paging: { offset: locusOffset, limit: GENOME_LIMITS.locusPageSize, total,
      hasMore: locusOffset + loci.length < total }, loci,
    parentDiff: { status: "ready", parentUid, parentGenomeDigest: parentDigest, primaryOnly: false,
      summary: { changed_loci: changed, total_loci: total, l1: changed / 2, linf: .5, by_kind: { Scalar: changed } },
      paging: { offset: deltaOffset, limit: GENOME_LIMITS.deltaPageSize, total: changed,
        hasMore: deltaOffset + deltas.length < changed }, deltas } };
}

const nativeInspectionRequests = (h) => h.requests.filter(({ url }) => url.pathname.startsWith("/lab/api/agents/"));
const liveInspectionSource = (h) => {
  const { frame, source } = h.liveFrames.findLast((row) => row.frame);
  return { sourceId: source.sourceId, sessionId: source.sessionId, epoch: frame.payload.epoch };
};

async function createInspectionWorkbenchHarness() {
  let desk, project, nativeState = null;
  const h = await createNativeLabHarness({ onLive(frame, source) {
    nativeState = frame ? { mode: "live", frame: project(frame, source),
      sourceId: source.sourceId, endpoint: source.endpoint } : null;
    desk.inspectionSource(nativeState);
    if (frame && source.activate) { desk.enable(false); desk.show("world", true); }
  } });
  const html = await readFile(new URL("web/play/index.html", root), "utf8");
  const attributes = {
    getAttribute(name) { return this.attributes[name] ?? null; },
    removeAttribute(name) { delete this.attributes[name]; },
  };
  function decorate(node) {
    Object.assign(node, attributes);
    node.style = { setProperty(name, value) { this[name] = value; } };
    Object.defineProperty(node, "lastChild", { get() { return this.children.at(-1) ?? null; } });
    return node;
  }
  for (const match of html.matchAll(/\bid="([^"]+)"/g)) decorate(h.element(match[1]));
  h.document.createElement = (tag) => {
    const node = decorate(new ReplayElementFixture());
    node.ownerDocument = h.document;
    node.tagName = tag.toUpperCase();
    if (tag === "canvas") node.getContext = () => ({
      fillRect() {}, clearRect() {}, beginPath() {}, closePath() {}, fill() {}, drawImage() {},
      arc() {}, putImageData() {}, moveTo() {}, lineTo() {}, stroke() {},
    });
    return node;
  };
  const tabs = ["world", "observatory", "lab"].map((name) => {
    const node = h.element(name + "-tab");
    node.dataset.view = name;
    node.setAttribute("aria-controls", name + "-panel");
    return node;
  });
  h.document.querySelectorAll = (selector) => {
    if (selector === "[role=tab][data-view]") return tabs;
    if (selector === "button[data-window]") return [];
    assert.fail("Workbench fixture must implement selector " + selector);
  };
  const back = h.document.createElement("button"), query = h.document.querySelector;
  h.document.querySelector = (selector) => selector === "[data-back-to-world]" ? back : query(selector);
  const grid = h.document.createElement("div");
  grid.className = "lab-grid";
  h.element("lab-panel").append(grid);
  h.element("lab-panel").querySelector = (selector) => selector === ".lab-grid" ? grid : h.document.querySelector(selector);
  h.element("founder-brains").value = "mixed";
  h.element("scenario").value = "evolution_meadow_v1";
  h.element("checkpoint-format").value = "science";
  let clock = 1000, timerId = 100000;
  const timers = new Map(), clear = h.context.clearTimeout;
  h.context.performance.now = () => clock;
  h.context.setTimeout = (callback, delay = 0) => {
    const id = ++timerId;
    timers.set(id, { callback, at: clock + Math.max(0, Number(delay)) });
    return id;
  };
  h.context.clearTimeout = (id) => { timers.delete(id); clear(id); };
  h.advance = async (ms) => {
    const end = clock + ms;
    for (let callbacks = 0; callbacks < 100; callbacks++) {
      const due = [...timers].filter(([, timer]) => timer.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
      if (!due) { clock = end; await flush(); return; }
      const [id, timer] = due;
      timers.delete(id);
      clock = timer.at;
      timer.callback();
      await flush();
    }
    assert.fail("A bounded inspection interval cannot create an immediate timer loop");
  };
  ({ nativeLiveFrame: project } = await loadModule("web/lib/replay.mjs", h.context));
  const noop = () => {}, localReads = [];
  let localFrame = new OwnerFixture().frame();
  localFrame.world = { id: 1, label: "Local world", families: ["mlp"] };
  localFrame.snapshot.agents = nativeLivePublication().payload.agents.map((agent) => ({ ...agent, brainKey: 0 }));
  localFrame.fastForward = false;
  const { workbench } = await loadModule("web/lib/workbench.mjs", h.context, {
    // Preset assets are generated during the site build; these reads use the connected native owner.
    [new URL("web/assets/presets/catalog.mjs", root).href]: {
      presets: [], startupPreset: { id: "fixture-startup", name: "Fixture startup", seed: 42 },
    },
    [new URL("web/lib/observatory.mjs", root).href]: { observatory: () => ({ clear: noop, render: noop }) },
    [new URL("web/lib/lab-experiments.mjs", root).href]: { labExperiments: () => ({ enable: noop, frame: noop, selection: noop }) },
    [new URL("web/lib/share.mjs", root).href]: { shareCard: () => ({ update: noop, frame: noop, open: noop }) },
    [new URL("web/lib/native-lab.mjs", root).href]: { nativeLab: () => h.api },
  });
  const request = async (action, params, transfer, worldId) => {
    localReads.push({ action, params, transfer, worldId });
    assert.ok(["inspect", "brain", "genome"].includes(action), "Inspection must not send a local mutation or unrelated worker action");
    const value = action === "inspect" ? inspectionFixture(localFrame, params.uid)
      : action === "brain" ? brainInspectionFixture(localFrame, params.uid)
        : genomeInspectionFixture(localFrame, params.uid, params);
    return { value, worldId: localFrame.world.id };
  };
  desk = workbench({ request, studyWorker: { addEventListener: noop }, reviewCheckpoint: noop,
    changeView: noop, follow: noop, visit: noop, rendererStatus: noop });
  desk.frame(localFrame);
  desk.enable(false);
  h.inspectionReply = ({ url }) => {
    if (!url.pathname.startsWith("/lab/api/agents/")) return;
    const frame = h.liveFrames.findLast((row) => row.frame).frame, uid = url.searchParams.get("uid");
    const tick = String(BigInt(frame.identity.tick) + BigInt(h.observedAhead ?? 0));
    return h.json(url.pathname.endsWith("/inspect") ? inspectionFixture(frame, uid, tick)
      : url.pathname.endsWith("/brain") ? brainInspectionFixture(frame, uid, tick)
        : genomeInspectionFixture(frame, uid, { observedTick: tick, digest: h.genomeDigest,
          locusOffset: Number(url.searchParams.get("locus_offset")), deltaOffset: Number(url.searchParams.get("delta_offset")) }));
  };
  h.route(h.inspectionReply);
  h.desk = desk;
  h.localReads = localReads;
  h.nativeState = () => nativeState;
  h.localFrame = () => localFrame;
  h.localPublication = (frame) => { localFrame = frame; desk.frame(frame); };
  h.watch = async (frame = nativeLivePublication({ paused: true, speed: 1 })) => {
    desk.show("lab");
    const control = await h.connect();
    const observer = await openNativeWatch(h);
    observer.frame(frame);
    assert.equal(nativeState.mode, "live");
    return { control, observer };
  };
  h.openGenome = () => { h.element("genome-details").open = true; h.element("genome-details").emit("toggle"); };
  return h;
}

test("public live inspection reads the native creature brain and genome through canonical bounded endpoints while Lab is hidden", async () => {
  const h = await createNativeLabHarness();
  const control = await h.connect();
  const observer = await openNativeWatch(h);
  await assert.rejects(h.api.inspectLive("inspect", "1", {}), /observed native source/);
  assert.equal(nativeInspectionRequests(h).length, 0);
  const frame = nativeLivePublication({ paused: true, speed: 1 });
  observer.frame(frame);
  const source = liveInspectionSource(h);
  h.route(({ url }) => {
    if (url.pathname.endsWith("/agents/inspect")) return h.json(inspectionFixture(frame));
    if (url.pathname.endsWith("/agents/brain")) return h.json(brainInspectionFixture(frame));
    if (url.pathname.endsWith("/agents/genome")) return h.json(genomeInspectionFixture(frame, "1",
      { locusOffset: Number(url.searchParams.get("locus_offset")), deltaOffset: Number(url.searchParams.get("delta_offset")) }));
  });
  h.api.enable(false);
  const [detail, activity, genome] = await Promise.all([
    h.api.inspectLive("inspect", "1", source),
    h.api.inspectLive("brain", "1", source),
    h.api.inspectLive("genome", "1", { ...source,
      locusOffset: GENOME_LIMITS.locusPageSize, deltaOffset: GENOME_LIMITS.deltaPageSize }),
  ]);
  assert.equal(detail.energy, 1.25);
  assert.equal(activity.activations.layers[0].values.length, 34);
  assert.equal(genome.loci[0].index, GENOME_LIMITS.locusPageSize);
  assert.equal(genome.parentDiff.deltas.length, 3);
  const reads = nativeInspectionRequests(h);
  assert.deepEqual(reads.map(({ url }) => url.pathname),
    ["/lab/api/agents/inspect", "/lab/api/agents/brain", "/lab/api/agents/genome"]);
  for (const { url, options } of reads) {
    assert.equal(url.origin, "https://native.example");
    assert.equal(url.searchParams.get("uid"), "1");
    assert.equal(url.searchParams.get("session_id"), NATIVE_SESSION);
    assert.equal(url.searchParams.get("epoch"), "0");
    assert.equal(options.method ?? "GET", "GET");
    assert.equal(options.body, undefined);
    assert.equal(options.credentials, "omit");
  }
  assert.equal(reads[2].url.searchParams.get("locus_offset"), String(GENOME_LIMITS.locusPageSize));
  assert.equal(reads[2].url.searchParams.get("delta_offset"), String(GENOME_LIMITS.deltaPageSize));
  for (const [action, uid, options] of [
    ["intervene", "1", source], ["inspect", "9", source], ["inspect", "1", { ...source, sourceId: "obsolete" }],
    ["brain", "1", { ...source, sessionId: "19" }], ["genome", "1", { ...source, epoch: "1" }],
    ["genome", "1", { ...source, locusOffset: 1 }],
  ]) await assert.rejects(async () => h.api.inspectLive(action, uid, options));
  assert.equal(nativeInspectionRequests(h).length, 3, "Invalid selections and mutation actions cannot reach HTTP");
  h.route(({ url }) => url.pathname.endsWith("/agents/inspect")
    ? h.json({ message: "creature is no longer present in this host" }, 404) : undefined);
  assert.equal(await h.api.inspectLive("inspect", "1", source), null, "An observed death between frame and read remains unavailable");
  h.route(({ url }) => url.pathname.endsWith("/agents/genome")
    ? h.json({ bytes: "x".repeat(GENOME_LIMITS.maxJsonBytes + 1) }) : undefined);
  await assert.rejects(h.api.inspectLive("genome", "1", source), /bound/);
  assert.equal(nativeControlMutations(control).length, 0);
  assert.ok(observer.sent.every(({ command }) => ["subscribe", "stream_ack"].includes(command)));
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public workbench renders native physiology and activity without borrowing local owners or family labels", async () => {
  const h = await createInspectionWorkbenchHarness();
  h.observedAhead = 1;
  const { control, observer } = await h.watch();
  assert.equal(nativeInspectionRequests(h).length, 0, "Opening native World cannot choose a specimen automatically");
  h.desk.setSpecimen("1", true);
  await waitFor(() => h.element("specimen-sample").dataset.tick === "13"
    && h.element("brain-source").dataset.tick === "13", "Both independent native observations must render");
  const sample = h.element("specimen-sample"), brain = h.element("brain-source");
  for (const source of [sample, brain]) {
    assert.equal(source.dataset.source, "native");
    assert.equal(source.dataset.session, NATIVE_SESSION);
    assert.equal(source.dataset.epoch, "0");
    assert.equal(source.dataset.displayTick, "12");
    assert.match(source.textContent, /Native owner sample.*Observed tick 13.*displayed tick 12/);
    assert.ok(source.title.includes(NATIVE_ENDPOINT));
  }
  assert.equal(h.element("brain-model").textContent, "Heritable controller",
    "A native registry key cannot be labelled from the local world's MLP family table");
  assert.equal(h.element("known-parents").textContent, "1/2");
  assert.equal(h.element("eye-grid").children.length, 4);
  assert.equal(h.element("sensors").children.length, 9);
  assert.equal(h.element("wheel-requests").children.length, 4);
  assert.ok(nativeText(h.element("brain-activity")).includes("state"));
  assert.equal(h.element("start-scenario").disabled, true);
  assert.equal(h.element("save-checkpoint").disabled, true);
  for (const operation of ["save", "refresh", "restore"]) {
    assert.equal(h.element("browser-continuation-" + operation).disabled, true,
      "native World cannot operate the local browser continuation slot");
    h.element("browser-continuation-" + operation).emit("click");
  }
  assert.equal(h.localReads.length, 0);
  const sampledReads = nativeInspectionRequests(h).length;
  const replacement = structuredClone(h.localFrame());
  replacement.world.id = 2;
  replacement.identity.sessionId = "19";
  replacement.fastForward = true;
  replacement.snapshot.agents[0].health = .1;
  h.localPublication(replacement);
  assert.equal(h.element("specimen-sample").dataset.source, "native");
  assert.equal(h.element("specimen-sample").dataset.session, NATIVE_SESSION);
  assert.equal(h.localReads.length, 0, "A delayed local replacement/fast-forward frame cannot route native selection into the worker");
  assert.equal(nativeInspectionRequests(h).length, sampledReads);
  observer.frame(nativeLivePublication({ tick: 13, paused: true, speed: 1 }));
  assert.match(sample.textContent, /Observed tick 13.*matches displayed frame/);
  assert.equal(nativeInspectionRequests(h).length, sampledReads,
    "Painting a newer native frame updates provenance before the bounded next inspection");
  h.desk.inspectionSource({ ...h.nativeState(), mode: "checkpoint" });
  h.desk.setSpecimen("1", true);
  for (const operation of ["save", "refresh", "restore"]) {
    assert.equal(h.element("browser-continuation-" + operation).disabled, true,
      "a historical native cut has no local browser continuation authority");
    h.element("browser-continuation-" + operation).emit("click");
  }
  await flush();
  assert.equal(nativeInspectionRequests(h).length, sampledReads, "Historical sources cannot inspect the current live owner");
  assert.equal(h.localReads.length, 0);
  assert.equal(sample.dataset.source, undefined);
  h.desk.inspectionSource(null);
  h.desk.enable(true);
  assert.equal(h.localReads.length, 0, "Returning to a different local owner cannot inherit a same-numbered selection");
  h.desk.setSpecimen("1", true);
  await waitFor(() => sample.dataset.source === "local", "Explicitly selecting the local creature must read only that worker owner");
  assert.equal(sample.dataset.session, "19");
  assert.equal(h.element("brain-model").textContent, "MLP brain");
  assert.ok(h.localReads.every(({ worldId, action }) => worldId === 2 && ["inspect", "brain"].includes(action)));
  assert.equal(nativeInspectionRequests(h).length, sampledReads);
  assert.equal(nativeControlMutations(control).length, 0);
  h.desk.setSpecimen(null, false);
  h.api.disconnect();
});

test("paused native inspection schedules the newest publication once within its read budgets without polling unchanged frames", async () => {
  const h = await createInspectionWorkbenchHarness();
  const { observer } = await h.watch();
  h.desk.setSpecimen("1", true);
  h.openGenome();
  await waitFor(() => h.element("specimen-sample").dataset.tick === "12"
    && h.element("brain-source").dataset.tick === "12" && h.element("genome-source").dataset.tick === "12",
  "Initial paused selection must expose all three owner observations");
  const countReads = (action) => nativeInspectionRequests(h).filter(({ url }) => url.pathname.endsWith("/" + action)).length;
  await h.advance(10);
  observer.frame(nativeLivePublication({ tick: 13, paused: true, speed: 1 }));
  assert.equal(countReads("inspect"), 1);
  assert.equal(countReads("brain"), 1);
  assert.equal(countReads("genome"), 1);
  await h.advance(239);
  assert.equal(countReads("inspect"), 1, "Creature reads must respect the 250 ms minimum budget");
  await h.advance(1);
  await waitFor(() => h.element("specimen-sample").dataset.tick === "13",
    "A paused owner's last publication must get a trailing read even without another frame");
  assert.equal(countReads("inspect"), 2);
  assert.equal(countReads("brain"), 1);
  await h.advance(470);
  await waitFor(() => h.element("brain-source").dataset.tick === "13", "Brain activity has its own slower trailing-read budget");
  assert.equal(countReads("brain"), 2);
  assert.equal(countReads("genome"), 1, "Immutable genome material cannot be polled with activity");
  await h.advance(1000);
  assert.deepEqual(["inspect", "brain", "genome"].map(countReads), [2, 2, 1],
    "An unchanged paused publication cannot generate a continuing polling loop");
  h.desk.setSpecimen(null, false);
  h.api.disconnect();
});

test("native genome inspection renders complete independent pages and requires explicit refresh after material changes", async () => {
  const h = await createInspectionWorkbenchHarness();
  const { control } = await h.watch();
  h.desk.setSpecimen("1", true);
  await waitFor(() => h.element("specimen-sample").dataset.tick === "12", "The native specimen must be selected first");
  assert.equal(nativeInspectionRequests(h).filter(({ url }) => url.pathname.endsWith("/genome")).length, 0);
  h.openGenome();
  await waitFor(() => !h.element("genome-content").hidden, "Opening the actual genome details must read its first bounded page");
  assert.equal(h.element("genome-loci").children.length, GENOME_LIMITS.locusPageSize);
  assert.equal(h.element("genome-deltas").children.length, GENOME_LIMITS.deltaPageSize);
  assert.match(h.element("genome-status").textContent, /Assembly/);
  assert.equal(h.element("genome-source").dataset.source, "native");
  assert.equal(h.element("genome-source").dataset.session, NATIVE_SESSION);
  h.element("genome-locus-next").emit("click");
  await waitFor(() => h.element("genome-loci").children[0]?.children[0]?.textContent === String(GENOME_LIMITS.locusPageSize),
    "The next locus page must replace the displayed genes");
  h.element("genome-delta-next").emit("click");
  await waitFor(() => h.element("genome-deltas").children.length === 3,
    "Difference paging must advance independently of the locus page");
  const pages = () => nativeInspectionRequests(h).filter(({ url }) => url.pathname.endsWith("/genome"));
  assert.deepEqual(pages().map(({ url }) => [url.searchParams.get("locus_offset"), url.searchParams.get("delta_offset")]),
    [["0", "0"], [String(GENOME_LIMITS.locusPageSize), "0"],
      [String(GENOME_LIMITS.locusPageSize), String(GENOME_LIMITS.deltaPageSize)]]);
  h.genomeDigest = "3".repeat(64);
  h.element("genome-locus-next").emit("click");
  await waitFor(() => /material changed/.test(h.element("genome-status").textContent),
    "A changed genome digest must refuse the later page instead of combining different materials");
  assert.equal(h.element("genome-content").hidden, true);
  assert.equal(h.element("genome-locus-next").disabled, true);
  assert.equal(h.element("genome-refresh").disabled, false);
  const failedCount = pages().length;
  await h.advance(1000);
  assert.equal(pages().length, failedCount, "A refused immutable page is recovered explicitly");
  h.element("genome-refresh").emit("click");
  await waitFor(() => !h.element("genome-content").hidden
    && h.element("genome-status").title.includes(h.genomeDigest), "Explicit refresh restarts from the first material page");
  assert.equal(pages().at(-1).url.searchParams.get("locus_offset"), "0");
  assert.equal(pages().at(-1).url.searchParams.get("delta_offset"), "0");
  assert.equal(h.element("genome-loci").children[0].children[0].textContent, "0");
  assert.equal(h.localReads.length, 0);
  assert.equal(nativeControlMutations(control).length, 0);
  h.desk.setSpecimen(null, false);
  h.api.disconnect();
});

test("native workbench rejects foreign samples and discards late reads after selection epoch and review transitions", async () => {
  for (const change of ["selection", "epoch", "historical", "details hidden", "foreign response"]) {
    const h = await createInspectionWorkbenchHarness();
    const { observer } = await h.watch();
    const oldFrame = h.liveFrames.at(-1).frame;
    let pending, release;
    h.route((request) => {
      if (request.url.pathname !== "/lab/api/agents/inspect") return h.inspectionReply(request);
      if (!pending) {
        pending = request;
        return new Promise((resolve) => { release = () => {
          const detail = inspectionFixture(oldFrame);
          detail.brain = "registry:obsolete-sample";
          if (change === "foreign response") detail.source.sessionId = "19";
          resolve(h.json(detail));
        }; });
      }
      const frame = h.liveFrames.findLast((row) => row.frame).frame;
      const detail = inspectionFixture(frame, request.url.searchParams.get("uid"));
      detail.brain = "registry:current-subject-" + detail.uid;
      return h.json(detail);
    });
    h.desk.setSpecimen("1", true);
    await waitFor(() => pending, change + ": establish the actual native specimen read");
    if (change === "selection") h.desk.setSpecimen("2", true);
    else if (change === "epoch") observer.frame(nativeLivePublication({ tick: 10000, paused: true, speed: 1 }));
    else if (change === "historical") h.desk.inspectionSource({ ...h.nativeState(), mode: "checkpoint" });
    else if (change === "details hidden") h.desk.setSpecimen("1", false);
    if (change !== "foreign response") assert.equal(pending.options.signal.aborted, true);
    if (["selection", "epoch"].includes(change)) {
      await waitFor(() => h.element("brain-model").title === "registry:current-subject-" + (change === "selection" ? "2" : "1"),
        change + ": the replacement observation must become visible before the obsolete response arrives");
    }
    const current = h.element("specimen-sample").textContent;
    release();
    await flush();
    await flush();
    if (change === "foreign response") {
      await waitFor(() => /another host session or epoch/.test(h.element("specimen-sample").textContent),
        "A foreign JSON body must fail the shared source validator before rendering physiology");
      assert.equal(h.element("specimen-sample").dataset.source, undefined);
      assert.equal(h.element("inherited-traits").children.length, 0);
    } else assert.equal(h.element("specimen-sample").textContent, current,
      change + ": a late old response cannot repaint the current source");
    assert.notEqual(h.element("brain-model").title, "registry:obsolete-sample");
    if (change === "epoch") {
      assert.equal(h.element("specimen-sample").dataset.epoch, "1");
      assert.equal(h.element("specimen-sample").dataset.tick, "10000");
      assert.equal(nativeInspectionRequests(h).filter(({ url }) => url.pathname.endsWith("/inspect")).at(-1).url.searchParams.get("epoch"), "1");
    }
    assert.equal(h.localReads.length, 0);
    h.desk.setSpecimen(null, false);
    h.api.disconnect();
  }
});

test("closing native genome details aborts a pending page and reopening cannot accept its late material", async () => {
  const h = await createInspectionWorkbenchHarness();
  await h.watch();
  let pending, release;
  h.route((request) => {
    if (!request.url.pathname.endsWith("/agents/genome") || pending) return h.inspectionReply(request);
    pending = request;
    const frame = h.liveFrames.at(-1).frame;
    return new Promise((resolve) => { release = () => resolve(h.json(genomeInspectionFixture(frame))); });
  });
  h.desk.setSpecimen("1", true);
  h.openGenome();
  await waitFor(() => pending, "Opening genome details must create a real bounded page request");
  h.element("genome-details").open = false;
  h.element("genome-details").emit("toggle");
  assert.equal(pending.options.signal.aborted, true);
  release();
  await flush();
  await flush();
  assert.equal(h.element("genome-content").hidden, true);
  assert.equal(h.element("genome-source").dataset.source, undefined);
  h.openGenome();
  await waitFor(() => !h.element("genome-content").hidden, "Explicit reopening must read a fresh page under the current selection");
  assert.equal(nativeInspectionRequests(h).filter(({ url }) => url.pathname.endsWith("/genome")).length, 2);
  assert.equal(h.element("genome-source").dataset.session, NATIVE_SESSION);
  h.desk.setSpecimen(null, false);
  h.api.disconnect();
});

test("public native inspection cancels obsolete requests and rejects late responses without disturbing replacement reads", async () => {
  for (const change of ["selection", "external abort", "stop", "disconnect", "owner replacement", "epoch", "death", "page hidden"]) {
    const h = await createNativeLabHarness();
    const control = await h.connect();
    const observer = await openNativeWatch(h);
    const frame = nativeLivePublication({ paused: true, speed: 1 });
    observer.frame(frame);
    const source = liveInspectionSource(h), cancellation = new AbortController();
    let pending, release;
    h.route((request) => {
      if (request.url.pathname !== "/lab/api/agents/inspect") return;
      if (pending) return h.json(inspectionFixture(frame, request.url.searchParams.get("uid")));
      pending = request;
      return new Promise((resolve) => { release = () => resolve(h.json(inspectionFixture(frame))); });
    });
    const old = h.api.inspectLive("inspect", "1", { ...source, signal: cancellation.signal })
      .then((value) => ({ value }), (error) => ({ error }));
    await waitFor(() => pending, change + ": establish an actual pending owner read");
    let replacement;
    if (change === "selection") replacement = h.api.inspectLive("inspect", "2", source);
    else if (change === "external abort") cancellation.abort();
    else if (change === "stop") h.api.stopLive(source.sourceId);
    else if (change === "disconnect") h.api.disconnect();
    else if (change === "owner replacement") { h.api.disconnect(); await h.connect("19"); }
    else if (change === "epoch") observer.frame(nativeLivePublication({ tick: 10000, paused: true, speed: 1 }));
    else if (change === "death") observer.frame(nativeLivePublication({ tick: 13, count: 0, paused: true, speed: 1 }));
    else h.visibility(true);
    assert.equal(pending.options.signal.aborted, true, change + ": cancel the obsolete HTTP read");
    release();
    assert.ok((await old).error, change + ": an ignored abort cannot deliver obsolete detail");
    if (replacement) assert.equal((await replacement).uid, "2");
    assert.equal(nativeInspectionRequests(h).length, replacement ? 2 : 1);
    assert.equal(nativeControlMutations(control).length, 0);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

const HISTORY_RUN = "a".repeat(32);
const HISTORY_TICK = "9007199254740993";
const historyRequests = (h, suffix = "") => h.requests.filter(({ url }) =>
  url.pathname.startsWith("/lab/api/narrative/") && url.pathname.endsWith(suffix));

function historyRunPage() {
  return { schema: "scriptbots.narrative-run-catalog.v1", next_cursor: null, runs: [{
    run_id: HISTORY_RUN, manifest_schema_version: 0, scenario_id: "<b>Retained meadow</b>", scenario_version: 1,
    experiment_id: null, variant_id: null, started_at_unix_ms: "18446744073709551615", reproducible_declared: false,
  }] };
}

function historyIslandPage() {
  return { schema: "scriptbots.narrative-island-catalog.v1", run_id: HISTORY_RUN,
    next_after_island_id: null, truncated: false, islands: [{ island_id: 7, label: "<b>North island</b>",
      configured: true, tick_count: "9007199254740993", metric_count: "18446744073709551615",
      narrative_count: "1", first_tick: "0", last_tick: "18446744073709551615" }] };
}

function historyPopulation(through = null) {
  const first = BigInt(HISTORY_TICK);
  const ticks = through === null ? Array.from({ length: 64 }, (_, i) => String(first + BigInt(i) * 10n))
    : [String(BigInt(through) > 5n ? BigInt(through) - 5n : 0n), through];
  return { schema: "scriptbots.narrative-population.v2", run_id: HISTORY_RUN, island_id: 7,
    row_limit: 64, through_tick: through, next_through_tick: through === null ? String(first - 1n) : null,
    truncated: through === null, ticks: ticks.map((tick) => ({ tick, epoch: "18446744073709551615",
      closed: true, agent_count: "9007199254740993", births: "2", deaths: "3",
      total_energy: 125.5, average_energy: 1.25, average_health: 0.75 })) };
}

function historyResponse(h, { url }) {
  if (url.pathname === "/lab/api/narrative/runs") return h.json(historyRunPage());
  if (url.pathname === "/lab/api/narrative/islands") return h.json(historyIslandPage());
  if (url.pathname === "/lab/api/narrative/population") return h.json(historyPopulation(url.searchParams.get("through_tick")));
  const around = url.pathname.match(/^\/lab\/api\/narrative\/around\/(\d+)$/);
  if (around || url.pathname === "/lab/api/narrative/search") {
    const tick = around?.[1] ?? HISTORY_TICK;
    assert.match(tick, /^(0|[1-9][0-9]*)$/);
    // The native event API emits a JSON u64 number token. Exercise the real
    // lossless parser, including values beyond JavaScript's safe integer range.
    return new Response('[{"tick":' + tick + ',"island_id":7,"kind":"population_shift",'
      + '"metric":"population","severity":0.5,"human_text":"<b>Recorded population change</b>"}]',
    { headers: { "Content-Type": "application/json" } });
  }
  return undefined;
}

function chooseHistoryScope(h) {
  for (const [id, value] of [["narrative-run", HISTORY_RUN], ["narrative-island", "7"]]) {
    h.element(id).value = value;
    h.element(id).emit("input");
  }
}

test("public native history discovers exact runs and islands and connects bounded population pages to recorded events", async () => {
  const h = await createNativeLabHarness();
  h.route((request) => historyResponse(h, request));
  assert.equal(h.element("narrative-investigation").hidden, true);
  await h.connect();
  assert.equal(h.element("narrative-investigation").hidden, false);
  assert.equal(historyRequests(h).length, 0, "Connecting must not select or query a retained source");
  h.openInvestigation();
  assert.equal(historyRequests(h).length, 0);
  h.element("narrative-runs-refresh").emit("click");
  await waitFor(() => h.element("narrative-runs-select").children.length === 2, "The retained run catalog must render");
  h.select("narrative-runs-select", HISTORY_RUN);
  assert.equal(h.element("narrative-run").value, "", "Browsing a candidate cannot change the investigation scope");
  assert.match(h.element("narrative-runs-detail").textContent, /18446744073709551615/);
  h.element("narrative-runs-use").emit("click");
  assert.equal(h.element("narrative-run").value, HISTORY_RUN);
  assert.equal(h.element("narrative-population-load").disabled, true, "An explicit island is required for population history");
  h.element("narrative-islands-refresh").emit("click");
  await waitFor(() => h.element("narrative-islands-select").children.length === 2, "The selected run's islands must render");
  h.select("narrative-islands-select", "7");
  assert.equal(h.element("narrative-island").value, "");
  assert.match(h.element("narrative-islands-detail").textContent, /metric rows 18446744073709551615/);
  h.element("narrative-islands-use").emit("click");
  assert.equal(h.element("narrative-island").value, "7");
  h.element("narrative-population-load").emit("click");
  await waitFor(() => h.element("narrative-population-results").children.length === 1, "Recorded population must render");
  const rows = () => h.element("narrative-population-results").children[0].children[2].children;
  assert.equal(rows().length, 64);
  assert.equal(rows()[0].children[0].textContent, HISTORY_TICK);
  assert.equal(rows()[0].children[1].textContent, "9007199254740993");
  assert.equal(rows()[0].children[7].textContent, "18446744073709551615");
  assert.match(h.element("narrative-population-status").textContent, /Older summaries were omitted/);
  h.element("narrative-population-older").emit("click");
  await waitFor(() => rows().length === 2, "Older must replace the current bounded page");
  assert.equal(historyRequests(h, "/population").at(-1).url.searchParams.get("through_tick"), "9007199254740992");
  h.element("narrative-population-back").emit("click");
  await waitFor(() => rows().length === 64, "Back must reread the previous page without a growing row cache");
  assert.equal(historyRequests(h, "/population").at(-1).url.searchParams.has("through_tick"), false);
  rows()[0].children[9].children[0].emit("click");
  await waitFor(() => h.element("narrative-context-results").children.length === 1, "Events at tick must read the selected scope");
  assert.match(nativeText(h.element("narrative-context-results")), /9007199254740993.*<b>Recorded population change<\/b>/);
  const contextRead = historyRequests(h).at(-1);
  assert.equal(contextRead.url.pathname, "/lab/api/narrative/around/" + HISTORY_TICK);
  assert.equal(contextRead.url.searchParams.get("run_id"), HISTORY_RUN);
  assert.equal(contextRead.url.searchParams.get("island_id"), "7");
  assert.ok(historyRequests(h).every(({ options }) => options.method !== "POST"
    && options.headers["X-ScriptBots-Session"] === NATIVE_SESSION));
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public history search preserves exact native ticks and opens population at the selected event", async () => {
  const h = await createNativeLabHarness();
  h.route((request) => historyResponse(h, request));
  await h.connect();
  h.openInvestigation();
  chooseHistoryScope(h);
  h.element("narrative-query").value = "population";
  h.element("narrative-from").value = HISTORY_TICK;
  h.element("narrative-to").value = "18446744073709551615";
  h.element("narrative-search-form").emit("submit");
  await waitFor(() => h.element("narrative-search-results").children.length === 1, "Search must display the real native event DTO");
  const request = historyRequests(h, "/search")[0];
  assert.equal(request.url.searchParams.get("from"), HISTORY_TICK);
  assert.equal(request.url.searchParams.get("to"), "18446744073709551615");
  const event = h.element("narrative-search-results").children[0];
  assert.match(event.textContent, /9007199254740993.*<b>Recorded population change<\/b>/);
  assert.equal(event.children.length, 2, "Detector prose is inert text; only the two navigation buttons become elements");
  event.children.find((child) => child.textContent === "Population at tick").emit("click");
  await waitFor(() => h.element("narrative-population-results").children.length === 1, "The event must open its exact population window");
  assert.equal(historyRequests(h, "/population").at(-1).url.searchParams.get("through_tick"), HISTORY_TICK);
  assert.equal(h.element("narrative-population-through").value, HISTORY_TICK);
  assert.equal(h.element("narrative-run").value, HISTORY_RUN);
  assert.equal(h.element("narrative-island").value, "7");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public history fences pending reads when its parent panel page or Lab becomes hidden", async () => {
  for (const hidden of ["panel", "page", "lab"]) {
    const h = await createNativeLabHarness();
    let release, pending;
    h.route((request) => {
      if (request.url.pathname !== "/lab/api/narrative/population") return historyResponse(h, request);
      if (pending) return historyResponse(h, request);
      pending = request;
      return new Promise((resolve) => { release = resolve; });
    });
    await h.connect();
    h.openInvestigation();
    chooseHistoryScope(h);
    h.element("narrative-population-load").emit("click");
    await waitFor(() => pending, "A population read must be outstanding before hiding " + hidden);
    if (hidden === "panel") { h.panel.open = false; h.panel.emit("toggle"); }
    else if (hidden === "page") h.visibility(true);
    else h.api.enable(false);
    assert.equal(h.element("narrative-investigation").hidden, true);
    assert.equal(pending.options.signal.aborted, true);
    if (hidden === "panel") h.openPanel();
    else if (hidden === "page") h.visibility(false);
    else h.api.enable(true);
    assert.equal(h.element("narrative-investigation").hidden, false);
    h.element("narrative-population-load").emit("click");
    assert.equal(historyRequests(h, "/population").length, 1, "Reopening cannot release an unsettled read's slot");
    release(h.json(historyPopulation()));
    await waitFor(() => !h.element("narrative-population-load").disabled, "The cancelled read must settle before retry");
    assert.equal(h.element("narrative-population-results").children.length, 0, "A hidden source's late rows must stay discarded");
    h.element("narrative-population-load").emit("click");
    await waitFor(() => h.element("narrative-population-results").children.length === 1, "Explicit retry must remain usable");
    assert.equal(historyRequests(h, "/population").length, 2);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

test("public history refuses foreign rows retains valid observations and isolates replacement native sessions", async () => {
  const h = await createNativeLabHarness();
  let mode = "good", release, pending;
  h.route((request) => {
    if (request.url.pathname !== "/lab/api/narrative/population") return historyResponse(h, request);
    if (mode === "foreign") return h.json({ ...historyPopulation(), run_id: "b".repeat(32) });
    if (mode === "pending") {
      pending = request;
      return new Promise((resolve) => { release = resolve; });
    }
    return historyResponse(h, request);
  });
  await h.connect();
  h.openInvestigation();
  chooseHistoryScope(h);
  h.element("narrative-population-load").emit("click");
  await waitFor(() => h.element("narrative-population-results").children.length === 1, "A valid observation must be retained");
  const table = h.element("narrative-population-results").children[0];
  mode = "foreign";
  h.element("narrative-population-load").emit("click");
  await waitFor(() => /unavailable/.test(h.element("narrative-population-status").textContent), "Foreign scope must refuse");
  assert.equal(h.element("narrative-population-results").children[0], table);
  mode = "pending";
  h.element("narrative-population-load").emit("click");
  await waitFor(() => pending, "An old-owner read must still be pending before replacement");
  h.api.disconnect();
  assert.equal(pending.options.signal.aborted, true);
  assert.equal(h.element("narrative-population-results").children.length, 0);
  await h.connect("88");
  release(h.json(historyPopulation()));
  await waitFor(() => !h.element("narrative-population-load").disabled, "An old-owner read must release only its transport slot");
  assert.equal(h.element("narrative-population-results").children.length, 0);
  mode = "good";
  h.element("narrative-population-load").emit("click");
  await waitFor(() => h.element("narrative-population-results").children.length === 1, "The replacement owner must serve fresh observations");
  assert.equal(historyRequests(h, "/population").at(-1).options.headers["X-ScriptBots-Session"], "88");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("recorded native review renders the requested tick and keeps its endpoint proof separate", async () => {
  const h = await createNativeLabHarness();
  await h.connect();
  const { checkpoint } = h.fixture;
  h.select("lab-checkpoint-select", checkpoint.checkpoint_id);
  const input = h.element("lab-replay-tick"), seek = h.element("lab-replay-seek");
  const field = h.element("lab-replay-field"), caption = h.element("lab-replay-caption");
  const arcs = [], rasters = [], queries = [];
  const create = h.document.createElement;
  h.document.createElement = (tag) => {
    const node = create(tag);
    if (tag === "canvas") node.getContext = () => ({
      fillRect() {}, beginPath() {}, fill() {}, drawImage() {},
      arc(x, y) { arcs.push([x, y]); },
      putImageData(image) { rasters.push(image); },
    });
    return node;
  };
  Object.assign(h.context, { atob, btoa, ImageData: class {
    constructor(data, width, height) { Object.assign(this, { data, width, height }); }
  } });
  function reply(tick, endpoint = "14") {
    const agents = Array.from({ length: tick === 10 ? 3 : 1 }, (_, i) => ({
      uid: String(i + 1), position: [12 + i, 6], color: [0.4, 0.6, 0.5], health: 1,
    }));
    const frame = { schema: "scriptbots.remote-frame.v2", kind: "canvas", coalescedPublications: "0",
      identity: { sessionId: NATIVE_SESSION, tick: String(tick), publicationRevision: "7",
        scientificRevision: "6", controlRevision: "0", configRevision: "1" },
      playback: { paused: true, speedMultiplier: 1 },
      payload: { tick, epoch: "1", summary: { agentCount: agents.length }, world: { width: 24, height: 12 }, agents },
      environment: { width: 2, height: 1, sourceWidth: 2, sourceHeight: 1, cellSize: 12,
        terrainRevision: "1", foodRevision: "1", hydrologyRevision: "0", foodMax: 1, hydrologyEnabled: false,
        cells: Array.from({ length: 2 }, () => ({ terrain: "Grass", elevation: 0.5, food: 0.3, waterDepth: 0 })) } };
    return h.json({ schema: "scriptbots.checkpoint-replay.v1", sourceSessionId: NATIVE_SESSION,
      checkpoint, targetTick: String(tick), maxVerificationTicks: "16", frameBase64: Buffer.from(JSON.stringify(frame)).toString("base64"),
      verification: tick === 10 ? { kind: "saved_cut" } : { kind: "captured_interval",
        verifiedThroughTick: endpoint, capturedCurrentDigest: "c".repeat(16) } });
  }
  let complete, delay = false, badEndpoint = false, pendingSignal;
  h.route(({ url, options }) => {
    if (url.pathname.endsWith("/canvas")) return reply(10).json().then((cut) => h.json({
      schema: "scriptbots.checkpoint-canvas.v1", sourceSessionId: NATIVE_SESSION, checkpoint, frameBase64: cut.frameBase64,
    }));
    if (!url.pathname.endsWith("/replay")) return;
    assert.equal(url.pathname, "/lab/api/v1/checkpoints/" + checkpoint.checkpoint_id + "/replay");
    assert.equal(url.searchParams.get("session_id"), NATIVE_SESSION);
    const tick = Number(url.searchParams.get("target_tick"));
    queries.push(tick);
    if (delay) {
      pendingSignal = options.signal;
      return new Promise((resolve) => { complete = () => resolve(reply(tick)); });
    }
    return reply(tick, badEndpoint ? "10" : "14");
  });
  h.element("lab-checkpoint-review").emit("click");
  await waitFor(() => !h.element("lab-replay-save").disabled, "Direct checkpoint review must be exportable");
  h.element("lab-replay-save").emit("click");
  const direct = h.downloads.at(-1);
  assert.equal(JSON.parse(await direct.file.text()).schema, "scriptbots.checkpoint-canvas.v1");
  h.element("lab-replay-close").emit("click");
  arcs.length = 0;
  assert.equal(input.value, "10");
  seek.emit("click");
  await waitFor(() => field.children.length === 1, "A verified source should draw its saved population");
  assert.match(caption.textContent, /Viewing tick 10 · 3 creatures.*Host verified the saved cut/);
  assert.equal(arcs.length, 3);
  assert.equal(rasters[0].width, 2);
  function edit(tick) { input.value = tick; input.emit("input"); }
  edit("9");
  assert.equal(seek.disabled, true);
  edit("12");
  seek.emit("click");
  await waitFor(() => caption.textContent.includes("Viewing tick 12"), "A historical target must replace the saved cut");
  assert.match(caption.textContent, /1 creatures?.*Checkpoint ckpt-browser-source at tick 10.*through tick 14, endpoint digest c{16}/);
  assert.deepEqual(arcs.at(-1), [360, 180]);
  h.element("lab-replay-save").emit("click");
  const saved = h.downloads.at(-1);
  assert.equal(saved.name, "scriptbots-replay-" + NATIVE_SESSION + "-tick-12.json");
  const wireText = await saved.file.text(), wire = JSON.parse(wireText);
  assert.equal(wireText, await reply(12).text(), "Saving preserves the original accepted HTTP JSON");
  const accepted = field.children[0];
  badEndpoint = true;
  edit("13"); seek.emit("click");
  await waitFor(() => h.element("lab-notice").textContent.includes("outside its observed bounds"), "Incomplete evidence must be refused");
  assert.equal(field.children[0], accepted);
  badEndpoint = false;
  delay = true;
  edit("14"); seek.emit("click");
  await waitFor(() => complete, "A pending historical read must be cancellable");
  h.element("lab-replay-close").emit("click");
  assert.equal(pendingSignal.aborted, true);
  complete();
  await waitFor(() => !seek.disabled, "The cancelled slot must release when transport settles");
  assert.equal(field.children.length, 0);
  assert.equal(caption.textContent, "");
  assert.deepEqual(queries, [10, 12, 13, 14]);
  h.assertLocalUnchanged();
  h.api.disconnect();

  const offline = await createNativeLabHarness();
  offline.openPanel();
  const picker = offline.element("lab-replay-file"), fileStatus = offline.element("lab-replay-file-status");
  const fileField = offline.element("lab-replay-file-field"), fileCaption = offline.element("lab-replay-file-caption");
  const clear = offline.element("lab-replay-file-close");
  const createOffline = offline.document.createElement;
  offline.document.createElement = (tag) => tag === "canvas" ? h.document.createElement(tag) : createOffline(tag);
  Object.assign(offline.context, { atob, btoa, ImageData: h.context.ImageData });
  const choose = (file) => { picker.files = [file]; picker.emit("change"); };
  let materialized = false;
  choose(new class extends Blob {
    get size() { return 12 * 1024 * 1024 + 1; }
    async arrayBuffer() { materialized = true; }
  }());
  assert.equal(materialized, false);
  assert.equal(offline.wasmLoads(), 0);
  assert.match(fileStatus.textContent, /12 MiB/);
  choose(saved.file);
  await waitFor(() => fileField.children.length === 1, "A new disconnected Lab must draw the exported scene");
  const imported = fileField.children[0];
  assert.match(fileCaption.textContent, /Local observation.*Viewing tick 12 · 1 creature.*Host session/);
  assert.match(fileCaption.textContent, /Checkpoint ckpt-browser-source at tick 10.*File reports host verification through tick 14, endpoint digest c{16}/);
  assert.deepEqual(arcs.at(-1), [360, 180]);
  for (const invalid of [
    new Blob([Uint8Array.of(255)]),
    new Blob([JSON.stringify({ ...wire, sourceSessionId: "999" })]),
    new Blob([JSON.stringify({ ...wire, verification: { ...wire.verification, verifiedThroughTick: "11" } })]),
  ]) {
    choose(invalid);
    await waitFor(() => !picker.disabled, "An invalid file should release the reader");
    assert.match(fileStatus.textContent, /Observation unavailable/);
    assert.equal(fileField.children[0], imported);
  }
  choose(direct.file);
  await waitFor(() => fileCaption.textContent.includes("Viewing tick 10"), "The original canvas format opens a direct saved cut");
  assert.match(fileCaption.textContent, /3 creatures.*File reports host verification of the saved cut/);
  let release;
  choose(new class extends Blob {
    arrayBuffer() { return new Promise((resolve) => { release = resolve; }); }
  }(["pending"]));
  await waitFor(() => release, "Clearing a pending file must fence its result");
  clear.emit("click");
  release(await saved.file.arrayBuffer());
  await waitFor(() => !picker.disabled, "A cancelled read must release its slot");
  assert.equal(fileField.children.length, 0);
  assert.equal(fileCaption.textContent, "");
  assert.equal(clear.disabled, true);
  assert.equal(offline.wasmLoads(), 1);
  assert.equal(offline.requests.length, 0);
  assert.equal(offline.sockets.length, 0);
  assert.equal(offline.reviews.length, 0, "An imported file cannot replace the World view");
  offline.assertLocalUnchanged();
});

test("public history cancels searches on abrupt transport loss before reconnecting to a new native owner", async () => {
  const h = await createNativeLabHarness();
  let pending, release;
  h.route((request) => {
    if (request.url.pathname !== "/lab/api/narrative/search" || pending) return historyResponse(h, request);
    pending = request;
    return new Promise((resolve) => { release = resolve; });
  });
  const socket = await h.connect();
  h.openInvestigation();
  chooseHistoryScope(h);
  h.element("narrative-query").value = "population";
  h.element("narrative-search-form").emit("submit");
  await waitFor(() => pending, "A search must be outstanding before transport loss");
  socket.close(1006, "connection lost");
  assert.equal(h.element("narrative-investigation").hidden, true);
  assert.equal(pending.options.signal.aborted, true);
  await h.connect("88");
  h.element("narrative-search-form").emit("submit");
  assert.equal(historyRequests(h, "/search").length, 1, "Reconnection cannot release the old transport operation");
  release(historyResponse(h, pending));
  const submit = h.element("narrative-search-form").querySelector('button[type="submit"]');
  await waitFor(() => !submit.disabled, "The obsolete search must settle before a new search");
  assert.equal(h.element("narrative-search-results").children.length, 0);
  h.element("narrative-search-form").emit("submit");
  await waitFor(() => h.element("narrative-search-results").children.length === 1, "Explicit new-owner search must succeed");
  assert.equal(historyRequests(h, "/search").at(-1).options.headers["X-ScriptBots-Session"], "88");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

const NATIVE_CONTROL_RECOVERY = "scriptbots.remote-command-recovery.v1";
const nativeControlMutations = (socket) => socket.sent.filter((row) =>
  ["pause", "resume", "step", "speed", "pause_rules"].includes(row.command));
const nativeControlLookups = (socket) => socket.sent.filter((row) =>
  ["status", "status_by_key"].includes(row.command));

function nativeControlReceipt(socket, requestId, changes = {}) {
  socket.message({ protocol_version: 1, request_id: requestId, type: "receipt", receipt: {
    command_id: "1234567890abcdef1234567890abcdef", application_state: "applied",
    journal_state: "committed_volatile", settled: false, applied_tick: 12,
    control_revision: 1, scientific_revision: 12, config_revision: 0, ...changes,
  } });
}

test("native owner controls require current health, save original keys before send, and display observed playback", async () => {
  const h = await createNativeLabHarness();
  let healthRead, finishHealth, running = false;
  h.route(async (request) => {
    if (!request.url.pathname.endsWith("/owner/status")) return;
    if (!healthRead) {
      healthRead = request;
      return new Promise((resolve) => { finishHealth = resolve; });
    }
    const status = await h.defaultResponse(request).json();
    if (running) {
      status.identity = { ...status.identity, publicationRevision: "13", scientificRevision: "13",
        controlRevision: "1", tick: "13" };
      status.playback.paused = false;
    }
    return h.json(status);
  });
  const socket = await h.connect();
  h.openControls();
  assert.ok(healthRead, "A consumed telemetry frame cannot substitute for current owner health");
  for (const id of ["pause", "run", "step", "speed-apply"]) {
    assert.equal(h.element("native-owner-" + id).disabled, true);
    h.element("native-owner-" + id).emit("click");
  }
  h.element("native-owner-speed-form").emit("submit");
  assert.equal(nativeControlMutations(socket).length, 0);
  finishHealth(h.defaultResponse(healthRead));
  await waitFor(() => !h.element("native-owner-run").disabled,
    "Only a current healthy observation for the negotiated native owner enables commands");
  const observedPaused = h.element("native-owner-playback").textContent;
  assert.match(observedPaused, /paused/i);
  const wireSend = socket.send.bind(socket);
  socket.send = (value) => {
    const request = JSON.parse(value);
    if (["pause", "resume", "step", "speed"].includes(request.command)) {
      const record = JSON.parse(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY));
      const original = record.commands.find((row) => row.requestId === request.request_id);
      assert.equal(record.url, NATIVE_ENDPOINT);
      assert.ok(original, "The original recovery key must already be saved when socket.send begins");
      assert.equal(original.sessionId, NATIVE_SESSION);
      assert.equal(original.command, request.command);
      assert.equal(original.commandId, null);
      assert.equal(original.speed, request.command === "speed" ? request.speed : null);
    }
    wireSend(value);
  };
  h.element("native-owner-run").emit("click");
  const resume = nativeControlMutations(socket)[0];
  assert.equal(resume.command, "resume");
  assert.equal(h.element("native-owner-playback").textContent, observedPaused,
    "Sending Run must not claim that the owner has resumed");
  nativeControlReceipt(socket, resume.request_id);
  assert.match(h.element("native-owner-receipt").textContent, /application applied; journal committed_volatile/);
  assert.match(h.element("native-owner-receipt").textContent, /Owner completion remains pending/);
  assert.equal(h.element("native-owner-playback").textContent, observedPaused,
    "An application receipt is independent from the most recent playback observation");
  nativeControlReceipt(socket, resume.request_id, { journal_state: "durable", settled: true });
  assert.equal(h.tabStorage.getItem(NATIVE_CONTROL_RECOVERY), null);
  assert.equal(h.element("native-owner-playback").textContent, observedPaused);

  running = true;
  h.visibility(true);
  assert.equal(h.element("native-owner-step").disabled, true);
  h.visibility(false);
  await waitFor(() => /running/.test(h.element("native-owner-playback").textContent),
    "A new actual owner-status observation must update playback independently of the command receipt");
  await waitFor(() => !h.element("native-owner-speed-apply").disabled,
    "Reopening the page requires a fresh healthy status before another mutation");
  const beforeInvalid = nativeControlMutations(socket).length;
  for (const value of ["", " ", "-1", "33", "Infinity", "0x10", "1e-100"]) {
    h.element("native-owner-speed").value = value;
    h.element("native-owner-speed").emit("input");
    h.element("native-owner-speed-form").emit("submit");
    assert.equal(nativeControlMutations(socket).length, beforeInvalid,
      "Invalid or non-representable native speed must never reach the owner: " + JSON.stringify(value));
  }
  for (const value of ["0", "1.25", "32"]) {
    h.element("native-owner-speed").value = value;
    h.element("native-owner-speed").emit("input");
    h.element("native-owner-speed-form").emit("submit");
    assert.equal(nativeControlMutations(socket).at(-1).command, "speed");
    assert.equal(nativeControlMutations(socket).at(-1).speed, Number(value));
  }
  assert.equal(nativeControlMutations(socket).length, beforeInvalid + 3);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native command recovery survives a lost first receipt and reload using read-only outcome lookups", async () => {
  const storage = nativeTabStorage();
  const first = await createNativeLabHarness({ tabStorage: storage });
  const originalSocket = await first.connect();
  first.openControls();
  await waitFor(() => !first.element("native-owner-step").disabled, "Current health must enable a native single step");
  first.element("native-owner-step").emit("click");
  const original = nativeControlMutations(originalSocket)[0];
  assert.equal(original.command, "step");
  const saved = JSON.parse(storage.getItem(NATIVE_CONTROL_RECOVERY));
  assert.deepEqual(saved.commands, [{ requestId: original.request_id, sessionId: NATIVE_SESSION,
    command: "step", speed: null, commandId: null }]);
  first.api.disconnect();
  first.assertLocalUnchanged();

  const reloaded = await createNativeLabHarness({ tabStorage: storage });
  reloaded.openPanel();
  reloaded.openControls();
  assert.equal(reloaded.sockets.length, 0, "Reading the saved reference never reconnects automatically");
  const socket = await reloaded.connect();
  await waitFor(() => !reloaded.element("native-owner-recover").disabled,
    "The same observed native session must make its saved original available for explicit lookup");
  assert.equal(nativeControlMutations(socket).length, 0, "Reconnect must never replay an attempted mutation");
  assert.equal(nativeControlLookups(socket).length, 0, "Outcome reads remain explicit after reload");
  reloaded.element("native-owner-recover").emit("click");
  const missing = nativeControlLookups(socket)[0];
  assert.equal(missing.command, "status_by_key");
  assert.equal(missing.idempotency_key, original.request_id);
  assert.equal(missing.session_id, NATIVE_SESSION);
  assert.notEqual(missing.request_id, original.request_id);
  assert.equal(reloaded.element("native-owner-recover").disabled, true,
    "A pending outcome lookup has one independent correlation slot");
  socket.message({ protocol_version: 1, request_id: missing.request_id, type: "error",
    status: 404, message: "No retained command receipt" });
  await waitFor(() => !reloaded.element("native-owner-recover").disabled,
    "A missing retained receipt permits another read without resending the original command");
  assert.equal(JSON.parse(storage.getItem(NATIVE_CONTROL_RECOVERY)).commands[0].requestId, original.request_id);
  reloaded.element("native-owner-recover").emit("click");
  const recovered = nativeControlLookups(socket)[1];
  assert.equal(recovered.command, "status_by_key");
  assert.equal(recovered.idempotency_key, original.request_id);
  assert.notEqual(recovered.request_id, missing.request_id);
  nativeControlReceipt(socket, recovered.request_id);
  assert.match(reloaded.element("native-owner-receipt").textContent, /application applied; journal committed_volatile/);
  assert.match(reloaded.element("native-owner-receipt").textContent, /Owner completion remains pending/);
  const admitted = JSON.parse(storage.getItem(NATIVE_CONTROL_RECOVERY)).commands[0];
  assert.equal(admitted.requestId, original.request_id);
  assert.equal(admitted.commandId, "1234567890abcdef1234567890abcdef");
  assert.equal(reloaded.element("native-owner-refresh").disabled, false);
  reloaded.element("native-owner-refresh").emit("click");
  const completion = nativeControlLookups(socket)[2];
  assert.equal(completion.command, "status");
  assert.equal(completion.command_id, admitted.commandId);
  nativeControlReceipt(socket, completion.request_id, { journal_state: "durable", settled: true });
  assert.match(reloaded.element("native-owner-receipt").textContent, /application applied; journal durable/);
  assert.equal(storage.getItem(NATIVE_CONTROL_RECOVERY), null,
    "The recovery reference can disappear only after actual owner settlement is observed");
  assert.equal(nativeControlMutations(originalSocket).length, 1);
  assert.equal(nativeControlMutations(socket).length, 0);
  reloaded.assertLocalUnchanged();
  reloaded.api.disconnect();
});

test("native command recovery preserves memory-only originals after an attempted send fails", async () => {
  const storage = nativeTabStorage();
  storage.setItem = () => { throw new Error("This tab cannot save storage"); };
  const h = await createNativeLabHarness({ tabStorage: storage });
  const socket = await h.connect();
  h.openControls();
  await waitFor(() => !h.element("native-owner-pause").disabled, "Current health must authorize a native pause");
  const send = socket.send.bind(socket);
  socket.send = (value) => {
    send(value);
    if (JSON.parse(value).command === "pause") throw new Error("Connection failed after this send was attempted");
  };
  h.element("native-owner-pause").emit("click");
  const original = nativeControlMutations(socket)[0];
  assert.equal(original.command, "pause");
  assert.equal(storage.getItem(NATIVE_CONTROL_RECOVERY), null);
  assert.equal(h.element("native-owner-history-summary").dataset.unresolvedCount, "1");
  assert.equal(h.element("native-owner-receipt").dataset.requestId, original.request_id);
  assert.equal(h.element("native-owner-recovery-status").dataset.state, "unavailable");
  assert.match(h.element("native-owner-notice").textContent, /Command delivery is unconfirmed/);

  h.element("native-host-url").value = "wss://another-native.example/api/ws/stream";
  h.element("native-connect").emit("click");
  await flush();
  assert.equal(h.sockets.length, 1, "Switching endpoints must not discard a memory-only original");
  assert.match(h.element("native-connection-status").textContent, /Unresolved native commands belong to another endpoint/);
  h.element("native-owner-recovery-connect").emit("click");
  await waitFor(() => h.sockets.length === 2, "Explicit recovery must reconnect to the original endpoint");
  const replacement = h.sockets[1];
  assert.equal(replacement.url, NATIVE_ENDPOINT);
  replacement.open();
  h.acknowledge(replacement);
  h.observe(replacement);
  await waitFor(() => !h.element("native-owner-recover").disabled,
    "Same-endpoint replacement must inherit originals even when browser storage failed");
  assert.equal(h.element("native-owner-receipt").dataset.requestId, original.request_id);
  assert.equal(h.element("native-owner-receipt").dataset.commandId, "");
  nativeControlReceipt(socket, original.request_id, { journal_state: "durable", settled: true });
  assert.equal(h.element("native-owner-receipt").dataset.commandId, "",
    "A late reply from the abandoned connection cannot settle the replacement's history");
  assert.equal(h.element("native-owner-history-summary").dataset.unresolvedCount, "1");
  h.element("native-owner-recover").emit("click");
  const lookup = nativeControlLookups(replacement)[0];
  assert.equal(lookup.command, "status_by_key");
  assert.equal(lookup.idempotency_key, original.request_id);
  assert.equal(lookup.session_id, NATIVE_SESSION);
  nativeControlReceipt(replacement, lookup.request_id, { journal_state: "durable", settled: true });
  assert.equal(h.element("native-owner-history-summary").dataset.unresolvedCount, "0");
  assert.match(h.element("native-owner-receipt").textContent, /application applied; journal durable/);
  assert.equal(nativeControlMutations(socket).length, 1);
  assert.equal(nativeControlMutations(replacement).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native owner faults and hidden panels block mutations without granting recovery to replacement sessions", async () => {
  const storage = nativeTabStorage();
  const h = await createNativeLabHarness({ tabStorage: storage });
  const socket = await h.connect();
  h.openControls();
  await waitFor(() => !h.element("native-owner-step").disabled, "Current health must authorize an original step");
  h.element("native-owner-step").emit("click");
  const original = nativeControlMutations(socket)[0];
  h.visibility(true);
  for (const name of ["pause", "run", "step", "recover", "refresh"]) {
    assert.equal(h.element("native-owner-" + name).disabled, true);
    h.element("native-owner-" + name).emit("click");
  }
  h.element("native-owner-speed-form").emit("submit");
  assert.equal(nativeControlMutations(socket).length, 1);
  assert.equal(nativeControlLookups(socket).length, 0);
  h.route(async (request) => {
    if (!request.url.pathname.endsWith("/owner/status")) return;
    const status = await h.defaultResponse(request).json();
    // The new fault is a new publication; its coherent scientific world can
    // remain at tick 12 even though the owner fault boundary is tick 13.
    return h.json({ ...status, identity: { ...status.identity, publicationRevision: "13" },
      health: "faulted", fault: { kind: "scientific", code: "step_failed",
      message: "Observed native scientific fault", diagnostic_truncated: false, tick: "13" } });
  });
  h.visibility(false);
  await waitFor(() => h.element("native-owner-status").dataset.state === "faulted",
    "A fault must come from the separate native owner's actual status response");
  for (const name of ["pause", "run", "step", "speed-apply"]) {
    assert.equal(h.element("native-owner-" + name).disabled, true);
    h.element("native-owner-" + name).emit("click");
  }
  h.element("native-owner-speed-form").emit("submit");
  assert.equal(nativeControlMutations(socket).length, 1);
  assert.equal(h.element("native-owner-recover").disabled, false,
    "Faulted-owner mutation authority must not block read-only inspection of an earlier original");
  h.element("native-owner-recover").emit("click");
  const lookup = nativeControlLookups(socket)[0];
  assert.equal(lookup.command, "status_by_key");
  assert.equal(lookup.idempotency_key, original.request_id);
  socket.message({ protocol_version: 1, request_id: lookup.request_id, type: "error",
    status: 503, message: "Owner command status temporarily unavailable" });
  assert.equal(h.element("native-owner-history-summary").dataset.unresolvedCount, "1");
  h.api.disconnect();
  h.assertLocalUnchanged();

  const replacement = await createNativeLabHarness({ tabStorage: storage });
  const newSocket = await replacement.connect("19");
  replacement.openControls();
  assert.equal(replacement.element("native-owner-receipt").dataset.requestId, original.request_id);
  assert.match(replacement.element("native-owner-receipt").textContent, new RegExp(NATIVE_SESSION));
  assert.equal(replacement.element("native-owner-recover").disabled, true);
  assert.equal(replacement.element("native-owner-refresh").disabled, true);
  replacement.element("native-owner-recover").emit("click");
  replacement.element("native-owner-refresh").emit("click");
  replacement.select("native-owner-command-history", original.request_id);
  assert.equal(nativeControlLookups(newSocket).length, 0,
    "A replacement native owner cannot look up the original owner's idempotency key");
  assert.equal(nativeControlMutations(newSocket).length, 0);
  assert.equal(JSON.parse(storage.getItem(NATIVE_CONTROL_RECOVERY)).commands[0].sessionId, NATIVE_SESSION);
  replacement.assertLocalUnchanged();
  replacement.api.disconnect();
});

const NATIVE_BATCH_REFERENCE = "scriptbots.remote-step-batch.v1";
const nativeBatchRequests = (h, suffix = "") => h.requests.filter(({ url }) =>
  url.pathname.startsWith("/lab/api/control/step-batches") && url.pathname.endsWith(suffix));

// Explicit retained-service observations. These fixtures do not simulate steps;
// the real public adapter, batch controller and HTTP validators consume them.
function nativeBatchPage(changes = {}) {
  return { batch_id: "retained-public-batch", session_id: NATIVE_SESSION, requested_count: 2,
    attempted_count: 0, admitted_count: 0, applied_count: 0, settled_count: 0,
    phase: "reserved", advancing: false, offset: 0, next_offset: null, blocking_index: null,
    entries: [], ...changes };
}

function nativeBatchEntry(index, changes = {}) {
  const command_id = (index + 1).toString(16).padStart(32, "0");
  return { index, command_id, submission_state: "observed", observation_error: null, receipt: {
    command_id, application_state: "applied", journal_state: "durable", settled: true,
    applied_tick: 13 + index, scientific_revision: 13 + index, control_revision: index + 1,
    config_revision: 0, ...changes,
  } };
}

function nativeCompletedBatch(count, offset = 0) {
  const end = Math.min(count, offset + 16);
  return nativeBatchPage({ requested_count: count, attempted_count: count, admitted_count: count,
    applied_count: count, settled_count: count, phase: "complete", offset,
    next_offset: end < count ? end : null,
    entries: Array.from({ length: end - offset }, (_, index) => nativeBatchEntry(offset + index,
      offset + index === 0 ? { journal_state: "committed_volatile" } : {})) });
}

test("native retained batches persist reservation and batch identity before advancing and page exact step outcomes", async () => {
  const h = await createNativeLabHarness();
  const socket = await h.connect();
  h.openBatches();
  await waitFor(() => !h.element("native-batch-run").disabled,
    "A native batch requires a visible panel and current healthy owner");
  let beforeReservation, beforeAdvance;
  h.route((request) => {
    const path = request.url.pathname;
    if (path === "/lab/api/control/step-batches") {
      beforeReservation = JSON.parse(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE));
      return h.json(nativeBatchPage({ requested_count: 17 }));
    }
    if (path === "/lab/api/control/step-batches/retained-public-batch/advance") {
      beforeAdvance = JSON.parse(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE));
      return h.json(nativeCompletedBatch(17));
    }
    if (path === "/lab/api/control/step-batches/retained-public-batch") {
      return h.json(nativeCompletedBatch(17, Number(request.url.searchParams.get("offset"))));
    }
  });
  for (const value of ["", "0", "1.5", "100001", "Infinity"]) {
    h.element("native-batch-count").value = value;
    h.element("native-batch-count").emit("input");
    h.element("native-batch-run").emit("click");
    assert.equal(nativeBatchRequests(h).length, 0, "Invalid batch count cannot reserve or advance: " + value);
  }
  h.element("native-batch-count").value = "17";
  h.element("native-batch-count").emit("input");
  h.element("native-batch-run").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "complete"
    && h.element("native-batch-status").dataset.pending === "false",
  "The actual batch controller must consume the retained completed response");
  const [reservation, advance] = nativeBatchRequests(h);
  const creation = JSON.parse(reservation.options.body);
  assert.equal(creation.count, 17);
  assert.match(creation.idempotency_key, /^web-step-batch-[0-9a-f]{32}$/);
  assert.equal(reservation.options.method, "POST");
  assert.deepEqual(beforeReservation, { url: NATIVE_ENDPOINT, sessionId: NATIVE_SESSION,
    creation, batchId: null });
  assert.deepEqual(beforeAdvance, { ...beforeReservation, batchId: "retained-public-batch" });
  assert.equal(advance.options.method, "POST");
  assert.equal(advance.options.body, undefined, "Advancing uses the retained server batch, never a replacement count/key");
  assert.ok(nativeBatchRequests(h).every(({ options }) => options.headers["X-ScriptBots-Session"] === NATIVE_SESSION));
  assert.equal(h.element("native-batch-progress").dataset.requestedCount, "17");
  assert.equal(h.element("native-batch-progress").dataset.appliedCount, "17");
  assert.equal(h.element("native-batch-progress").dataset.settledCount, "17");
  assert.equal(h.element("native-batch-receipts").children.length, 16);
  assert.match(nativeText(h.element("native-batch-receipts")), /application applied; journal committed_volatile/);
  assert.match(nativeText(h.element("native-batch-receipts")), /application applied; journal durable/);
  assert.equal(h.element("native-batch-next").disabled, false);
  h.element("native-batch-next").emit("click");
  await waitFor(() => h.element("native-batch-receipts").children[0]?.dataset.index === "16"
    && h.element("native-batch-status").dataset.pending === "false",
  "Receipt paging must use the host's exact next offset");
  const page = nativeBatchRequests(h).at(-1);
  assert.equal(page.options.method ?? "GET", "GET");
  assert.equal(page.url.searchParams.get("offset"), "16");
  assert.equal(page.url.searchParams.get("limit"), "16");
  assert.equal(h.element("native-batch-receipts").children.length, 1);
  assert.match(nativeText(h.element("native-batch-receipts")), /Applied at tick 29/);
  assert.equal(h.element("native-batch-next").disabled, true);
  h.element("native-batch-first").emit("click");
  await waitFor(() => h.element("native-batch-receipts").children[0]?.dataset.index === "0"
    && h.element("native-batch-status").dataset.pending === "false",
  "Returning to earlier receipts is another bounded read");
  assert.equal(nativeBatchRequests(h).filter(({ options }) => options.method === "POST").length, 2);
  assert.equal(nativeControlMutations(socket).length, 0, "A retained batch never becomes a browser-side loop of Step commands");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native batch reload retries the exact lost reservation and resumes only through explicit retained requests", async () => {
  const storage = nativeTabStorage();
  const first = await createNativeLabHarness({ tabStorage: storage });
  await first.connect();
  first.openBatches();
  first.route(({ url }) => url.pathname === "/lab/api/control/step-batches"
    ? first.json({ message: "Reservation response was lost after admission" }, 503) : undefined);
  await waitFor(() => !first.element("native-batch-run").disabled, "Current health must permit the initial reservation");
  first.element("native-batch-count").value = "3";
  first.element("native-batch-count").emit("input");
  first.element("native-batch-run").emit("click");
  await waitFor(() => first.element("native-batch-status").dataset.state === "unconfirmed"
    && first.element("native-batch-status").dataset.pending === "false",
  "A lost reservation response must retain the original without inventing a batch ID");
  const original = nativeBatchRequests(first)[0].options.body;
  const saved = JSON.parse(storage.getItem(NATIVE_BATCH_REFERENCE));
  assert.deepEqual(saved.creation, JSON.parse(original));
  assert.equal(saved.batchId, null);
  assert.equal(nativeBatchRequests(first, "/advance").length, 0);
  first.api.disconnect();
  first.assertLocalUnchanged();

  const h = await createNativeLabHarness({ tabStorage: storage });
  h.openPanel();
  h.openBatches();
  assert.equal(h.sockets.length, 0);
  assert.equal(nativeBatchRequests(h).length, 0, "Restoring a reference must not contact the owner");
  let advances = 0;
  const observedFirst = (settled) => nativeBatchPage({ requested_count: 3, phase: settled ? "ready" : "indeterminate",
    attempted_count: 1, admitted_count: 1, applied_count: 1, settled_count: settled ? 1 : 0,
    blocking_index: settled ? null : 0,
    entries: [nativeBatchEntry(0, { journal_state: settled ? "durable" : "pending", settled })] });
  h.route(({ url }) => {
    if (url.pathname === "/lab/api/control/step-batches") return h.json(nativeBatchPage({ requested_count: 3 }));
    if (url.pathname === "/lab/api/control/step-batches/retained-public-batch/advance") {
      if (++advances === 1) return h.json(observedFirst(false));
      const completed = nativeCompletedBatch(3);
      completed.entries[0] = nativeBatchEntry(0);
      return h.json(completed);
    }
    if (url.pathname === "/lab/api/control/step-batches/retained-public-batch") return h.json(observedFirst(true));
  });
  const socket = await h.connect();
  await waitFor(() => !h.element("native-batch-resume").disabled,
    "The same observed healthy owner must permit explicit recovery of the original reservation");
  assert.equal(nativeBatchRequests(h).length, 0, "Connecting cannot reserve or resume a saved batch automatically");
  h.element("native-batch-resume").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "indeterminate"
    && h.element("native-batch-status").dataset.pending === "false",
  "An unknown attempted-step outcome must stop continuation before another advance");
  const recovered = nativeBatchRequests(h)[0];
  assert.equal(recovered.options.body, original, "Reservation recovery preserves the byte-for-byte count and idempotency key");
  assert.equal(JSON.parse(storage.getItem(NATIVE_BATCH_REFERENCE)).batchId, "retained-public-batch");
  assert.equal(advances, 1);
  assert.match(nativeText(h.element("native-batch-receipts")), /application applied; journal pending/);
  assert.match(nativeText(h.element("native-batch-receipts")), /Owner completion remains pending/);
  h.element("native-batch-refresh").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "ready"
    && h.element("native-batch-status").dataset.pending === "false",
  "Explicit refresh can observe the first step's settlement without requesting later steps");
  assert.equal(advances, 1);
  assert.equal(nativeBatchRequests(h).at(-1).options.method ?? "GET", "GET");
  h.element("native-batch-resume").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "complete"
    && h.element("native-batch-status").dataset.pending === "false",
  "A second explicit continuation must finish the same retained batch");
  assert.equal(advances, 2);
  assert.equal(nativeBatchRequests(h).filter(({ url }) => url.pathname === "/lab/api/control/step-batches").length, 1);
  const beforeForget = nativeBatchRequests(h).length;
  h.element("native-batch-reference-clear").emit("click");
  assert.equal(storage.getItem(NATIVE_BATCH_REFERENCE), null);
  assert.equal(nativeBatchRequests(h).length, beforeForget, "Forgetting a local reference sends no cancellation or replacement work");
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native batch continuation aborts when hidden while faulted-owner receipts remain readable and source-bound", async () => {
  const h = await createNativeLabHarness();
  const socket = await h.connect();
  h.openBatches();
  let pendingAdvance, faulted = false;
  const stopped = nativeBatchPage({ phase: "stopped", attempted_count: 1, admitted_count: 1,
    applied_count: 1, settled_count: 1, blocking_index: 0, entries: [nativeBatchEntry(0, {
      journal_state: "failed", journal_failure: { code: "disk_full", message: "Retained journal write failed",
        diagnostic_truncated: false },
    })] });
  h.route(async (request) => {
    const path = request.url.pathname;
    if (path.endsWith("/owner/status") && faulted) {
      const status = await h.defaultResponse(request).json();
      return h.json({ ...status, identity: { ...status.identity, publicationRevision: "13", scientificRevision: "13",
        controlRevision: "1", tick: "13" },
        health: "faulted", fault: { kind: "journal", code: "disk_full", message: "Observed journal failure",
          diagnostic_truncated: false, session_id: NATIVE_SESSION, batch_sequence: "3" } });
    }
    if (path === "/lab/api/control/step-batches") return h.json(nativeBatchPage());
    if (path === "/lab/api/control/step-batches/retained-public-batch/advance") {
      pendingAdvance = request;
      return new Promise((_resolve, reject) => {
        request.options.signal.addEventListener("abort", () => reject(new Error("The fixture transport was aborted")), { once: true });
      });
    }
    if (path === "/lab/api/control/step-batches/retained-public-batch") return h.json(stopped);
  });
  await waitFor(() => !h.element("native-batch-run").disabled, "Current health must authorize a bounded native batch");
  h.element("native-batch-count").value = "2";
  h.element("native-batch-count").emit("input");
  h.element("native-batch-run").emit("click");
  await waitFor(() => pendingAdvance, "The retained batch must reach its first actual HTTP advance request");
  const reference = h.tabStorage.getItem(NATIVE_BATCH_REFERENCE);
  h.element("native-batch-controls").open = false;
  h.element("native-batch-controls").emit("toggle");
  assert.equal(pendingAdvance.options.signal.aborted, true);
  await waitFor(() => h.element("native-batch-status").dataset.pending === "false",
    "Closing the batch panel must release its aborted continuation without losing the retained original");
  assert.equal(h.tabStorage.getItem(NATIVE_BATCH_REFERENCE), reference);
  assert.equal(nativeBatchRequests(h, "/advance").length, 1);
  faulted = true;
  h.visibility(true);
  h.openBatches();
  h.visibility(false);
  await waitFor(() => h.element("native-owner-status").dataset.state === "faulted",
    "The actual later owner publication must gate continuation after a journal fault");
  assert.equal(h.element("native-batch-run").disabled, true);
  assert.equal(h.element("native-batch-resume").disabled, true);
  h.element("native-batch-resume").emit("click");
  assert.equal(nativeBatchRequests(h, "/advance").length, 1);
  assert.equal(h.element("native-batch-refresh").disabled, false,
    "A faulted owner still permits read-only inspection of an already attempted step");
  h.element("native-batch-refresh").emit("click");
  await waitFor(() => h.element("native-batch-status").dataset.state === "stopped"
    && h.element("native-batch-status").dataset.pending === "false",
  "Refreshing must show the actual applied step and its independent journal failure");
  assert.match(nativeText(h.element("native-batch-receipts")), /application applied; journal failed/);
  assert.match(nativeText(h.element("native-batch-receipts")), /Journal failure \(disk_full\): Retained journal write failed/);
  assert.equal(h.element("native-batch-progress").dataset.appliedCount, "1");
  assert.equal(nativeBatchRequests(h, "/advance").length, 1);
  const beforeReplacement = nativeBatchRequests(h).length;
  h.api.disconnect();
  faulted = false;
  const replacement = await h.connect("19");
  assert.equal(h.element("native-batch-status").dataset.sessionId, NATIVE_SESSION);
  assert.equal(h.element("native-batch-refresh").disabled, true);
  assert.equal(h.element("native-batch-resume").disabled, true);
  h.element("native-batch-refresh").emit("click");
  h.element("native-batch-resume").emit("click");
  assert.equal(nativeBatchRequests(h).length, beforeReplacement,
    "A replacement owner must not inspect or advance another session's batch");
  assert.equal(nativeControlMutations(socket).length, 0);
  assert.equal(nativeControlMutations(replacement).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

const nativeInterventionPosts = (h) => h.requests.filter(({ url, options }) =>
  url.pathname === "/lab/api/control/browser-intervention" && options.method === "POST");
const nativeInterventionHistories = (h) => h.requests.filter(({ url }) =>
  url.pathname === "/lab/api/interventions/browser");

function nativeInterventionSource(changes = {}) {
  return { sessionId: NATIVE_SESSION, epoch: "0", publicationRevision: "12", scientificRevision: "12",
    controlRevision: "0", configRevision: "0", tick: "12", paused: true, ...changes };
}

function nativeInterventionCanvas(h, socket, source, uids = null, geometry = {}) {
  const { epoch, paused, ...identity } = source;
  const { snapshot, environment } = nativePreview(h.fixture.checkpoint).frame;
  const agents = (uids ?? snapshot.agents.map((agent) => agent.uid)).map((uid, index) => ({
    ...snapshot.agents[index % snapshot.agents.length], uid, id: String(index + 1), velocity: [0, 0],
    spikeLength: 0, boost: false, age: 1, generation: uids ? 3 : 0, herbivoreTendency: .5,
    brainKey: uids && uid === NATIVE_CREATURE_UID ? "1" : null }));
  const frame = { schema: "scriptbots.remote-frame.v2", kind: "canvas", coalescedPublications: "0",
    identity, playback: { paused, speedMultiplier: 1 },
    environment: { ...environment, width: 4, cells: [...environment.cells, ...environment.cells.map((cell) => ({ ...cell }))],
      ...geometry.environment },
    payload: { ...snapshot, tick: Number(source.tick), epoch, world: { ...snapshot.world, ...geometry.world, closed: true },
      summary: { ...snapshot.summary, agentCount: agents.length, totalEnergy: agents.length }, agents } };
  socket.frame(frame);
  return frame;
}

function nativeInterventionOwnerStatus(source, changes = {}) {
  const { epoch: _epoch, paused, ...identity } = source;
  return { schema: "scriptbots.remote-owner-status.v1", identity, lifecycle: "running", health: "healthy",
    blocker: null, fault: null, playback: { paused, speedMultiplier: 1 }, ...changes };
}

function nativeInterventionReceipt(request, { source = nativeInterventionSource({ sessionId: request.sessionId,
  epoch: request.epoch, controlRevision: request.expectedControlRevision }), state = "applied", journal = "durable", changes = {} } = {}) {
  const applied = state === "applied";
  const add = (value, amount) => (BigInt(value) + BigInt(amount)).toString();
  const observed = { ...source, publicationRevision: add(source.publicationRevision, applied ? 2 : 1),
    controlRevision: add(source.controlRevision, applied ? 1 : 0),
    scientificRevision: add(source.scientificRevision, applied ? 1 : 0) };
  return { schema: "scriptbots.browser-intervention-receipt.v1", commandId: "d78bce3980d94a5bb851b15b0f7b0471",
    admissionSequence: "9007199254740994", applicationState: state, journalState: journal,
    applicationBoundary: applied ? { tick: source.tick, controlRevision: observed.controlRevision,
      scientificRevision: observed.scientificRevision, configRevision: observed.configRevision } : null,
    message: null, messageTruncated: false, ownerError: null, source: observed, ...changes };
}

function nativeInterventionHistory(request, source, changes = {}) {
  const after = request.url.searchParams.get("after_seq");
  return { schema: "scriptbots.browser-intervention-history.v1", source, closed: true,
    afterSeq: after, earliestRetained: "1", latestSeq: after, nextAfterSeq: after,
    hasMore: false, gap: null, records: [], ...changes };
}

function nativeInterventionRecord(seq, tick, changes = {}) {
  return { seq: String(seq), tick, kind: "bloom", region: { shape: "all" },
    agentsAffected: "0", cellsAffected: "8", expiresAt: null, expired: false, ...changes };
}

function nativeInterventionDraft(h, kind, fields = {}) {
  h.select("native-intervention-kind", kind);
  for (const [name, value] of Object.entries(fields)) h.element("native-intervention-" + name).value = String(value);
}

function nativeInterventionRegionDraft(h, shape, fields = {}) {
  h.select("native-intervention-region-shape", shape);
  for (const [name, value] of Object.entries(fields)) {
    const input = h.element("native-intervention-region-" + name);
    input.value = String(value);
    input.emit("input");
  }
}

test("native interventions require a real paused canvas and owner health before submitting five canonical actions", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource(), healthSource = source, healthRead, finishHealth;
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status")) {
      if (!healthRead) {
        healthRead = request;
        return new Promise((resolve) => { finishHealth = resolve; });
      }
      return h.json(nativeInterventionOwnerStatus(healthSource));
    }
    if (request.url.pathname === "/lab/api/interventions/browser") return h.json(nativeInterventionHistory(request, source));
    if (request.url.pathname === "/lab/api/control/browser-intervention") {
      return h.json(nativeInterventionReceipt(JSON.parse(request.options.body), { source,
        changes: { commandId: "8" + nativeInterventionPosts(h).length.toString(16).padStart(31, "0") } }));
    }
  });
  const socket = await h.connect();
  h.openInterventions();
  assert.ok(healthRead);
  assert.equal(h.element("native-intervention-stage").disabled, true);
  h.element("native-intervention-form").emit("submit");
  assert.equal(nativeInterventionPosts(h).length, 0);
  finishHealth(h.json(nativeInterventionOwnerStatus(healthSource)));
  await waitFor(() => h.element("native-owner-status").dataset.state === "healthy", "Current owner health must be observed separately");
  assert.equal(h.element("native-intervention-stage").disabled, true,
    "Real native telemetry has no epoch and cannot authorize an intervention");
  source = { ...source, publicationRevision: "13" };
  h.observe(socket, NATIVE_SESSION, 12, { identity: { sessionId: source.sessionId, publicationRevision: "13",
    scientificRevision: "12", controlRevision: "0", configRevision: "0", tick: "12" },
    payload: { tick: 12, epoch: "999", agent_count: 3 } });
  assert.equal(h.element("native-intervention-stage").disabled, true,
    "An injected telemetry epoch must not bypass the required verified canvas channel");
  nativeInterventionCanvas(h, socket, source);
  await waitFor(() => !h.element("native-intervention-stage").disabled, "The actual paused canvas supplies the owner epoch");
  source = { ...source, publicationRevision: "14", controlRevision: "1", paused: false };
  nativeInterventionCanvas(h, socket, source);
  assert.equal(h.element("native-intervention-stage").disabled, true,
    "A running canvas cannot borrow an earlier paused health observation");
  healthSource = source;
  h.visibility(true); h.visibility(false);
  await waitFor(() => /Observed native owner: running/.test(h.element("native-owner-playback").textContent),
    "The owner status must independently observe running playback");
  source = { ...source, publicationRevision: "15", controlRevision: "2", paused: true };
  nativeInterventionCanvas(h, socket, source);
  assert.equal(h.element("native-intervention-stage").disabled, true,
    "A paused canvas cannot override current running owner health");
  healthSource = source;
  h.visibility(true); h.visibility(false);
  await waitFor(() => !h.element("native-intervention-stage").disabled,
    "Both observed paused sources are required before an ecological action can be staged");
  for (const [kind, fields] of [
    ["drought", { ticks: "", "growth-scale": ".5" }],
    ["drought", { ticks: "4294967296", "growth-scale": ".5" }],
    ["drought", { ticks: "1.5", "growth-scale": ".5" }],
    ["drought", { ticks: "5", "growth-scale": "1.1" }],
    ["bloom", { amount: "1e100" }], ["bloom", { amount: "-1" }],
    ["meteor", { lethality: "2", scorch: "1.1" }],
    ["set_closed_world", { closed: "unknown" }],
  ]) {
    nativeInterventionDraft(h, kind, fields);
    h.element("native-intervention-form").emit("submit");
    assert.equal(nativeInterventionPosts(h).length, 0, "Invalid ecological values cannot reach the native owner");
  }
  const cases = [
    ["drought", { ticks: "5", "growth-scale": ".25" }, { kind: "drought", region: { shape: "all" }, ticks: 5, growth_scale: .25 }],
    ["embargo", { ticks: "4294967295" }, { kind: "embargo", region: { shape: "all" }, ticks: 4294967295 }],
    ["bloom", { amount: ".5" }, { kind: "bloom", region: { shape: "all" }, amount: .5 }],
    ["meteor", { lethality: "2", scorch: ".5" }, { kind: "meteor", region: { shape: "all" }, lethality: 2, scorch: .5 }],
    ["set_closed_world", { closed: "false" }, { kind: "set_closed_world", closed: false }],
  ];
  for (const [kind, fields, action] of cases) {
    nativeInterventionDraft(h, kind, fields);
    h.element("native-intervention-form").emit("submit");
    await waitFor(() => h.element("native-intervention-receipt").dataset.applicationState === "applied"
      && h.element("native-intervention-request").textContent.includes(kind.replaceAll("_", " ")),
    "The native owner must return the actual receipt for " + kind);
    const posted = nativeInterventionPosts(h).at(-1), request = JSON.parse(posted.options.body);
    assert.deepEqual(request.intervention, action);
    assert.equal(request.sessionId, NATIVE_SESSION);
    assert.equal(request.epoch, source.epoch);
    assert.equal(request.expectedControlRevision, source.controlRevision);
    assert.match(request.requestId, /^web-intervention-[0-9a-f]{32}$/);
    assert.equal(posted.options.credentials, "omit");
    assert.equal(h.element("native-intervention-stage").disabled, true,
      "Queue application alone does not permit a second ecological experiment at the same science tick");
    source = { ...source, tick: String(Number(source.tick) + 1), publicationRevision: String(Number(source.publicationRevision) + 3),
      scientificRevision: String(Number(source.scientificRevision) + 2), controlRevision: String(Number(source.controlRevision) + 1) };
    nativeInterventionCanvas(h, socket, source);
    await waitFor(() => !h.element("native-intervention-stage").disabled, "Only the next observed science tick releases the action slot");
  }
  assert.equal(nativeInterventionPosts(h).length, 5);
  assert.equal(new Set(nativeInterventionPosts(h).map(({ options }) => JSON.parse(options.body).requestId)).size, 5);
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native ecological regions preserve wrapped coordinates and enforce native f32 world bounds before submission", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource();
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status")) return h.json(nativeInterventionOwnerStatus(source));
    if (request.url.pathname === "/lab/api/interventions/browser") return h.json(nativeInterventionHistory(request, source));
    if (request.url.pathname === "/lab/api/control/browser-intervention") {
      const count = nativeInterventionPosts(h).length;
      return h.json(nativeInterventionReceipt(JSON.parse(request.options.body), { source,
        changes: { commandId: "9" + count.toString(16).padStart(31, "0"),
          admissionSequence: (9007199254740994n + BigInt(count)).toString() } }));
    }
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source);
  h.openInterventions();
  await waitFor(() => !h.element("native-intervention-stage").disabled,
    "Numeric region entry requires the same verified paused native source as whole-world actions");
  nativeInterventionDraft(h, "bloom", { amount: ".5" });
  for (const [shape, fields] of [
    ["disc", { x: "", y: "0", radius: "10" }],
    ["disc", { x: "1e100", y: "0", radius: "10" }],
    ["disc", { x: "0", y: "0", radius: "0" }],
    ["disc", { x: "0", y: "0", radius: "1e-50" }],
    ["disc", { x: "0", y: "0", radius: "100.00001" }],
    ["rect", { x: "0", y: "0", w: "0", h: "20" }],
    ["rect", { x: "0", y: "0", w: "400.0001", h: "20" }],
    ["rect", { x: "0", y: "0", w: "20", h: "200.0001" }],
    ["rect", { x: "0", y: "NaN", w: "20", h: "20" }],
    ["unknown", {}],
  ]) {
    nativeInterventionRegionDraft(h, shape, fields);
    h.element("native-intervention-form").emit("submit");
    assert.equal(nativeInterventionPosts(h).length, 0, "Invalid spatial input cannot be submitted: " + JSON.stringify(fields));
    assert.match(h.element("native-intervention-form-error").textContent, /Action was not submitted/);
  }
  const cases = [
    { kind: "bloom", fields: { amount: ".5" }, shape: "all", regionFields: {},
      action: { kind: "bloom", region: { shape: "all" }, amount: .5 } },
    { kind: "drought", fields: { ticks: "5", "growth-scale": ".25" }, shape: "disc",
      regionFields: { x: "-15", y: "205", radius: "100.0000001" },
      action: { kind: "drought", region: { shape: "disc", x: -15, y: 205, radius: 100.0000001 }, ticks: 5, growth_scale: .25 } },
    { kind: "meteor", fields: { lethality: "2", scorch: ".5" }, shape: "rect",
      regionFields: { x: "-15", y: "205", w: "400.000001", h: "200.000001" },
      action: { kind: "meteor", region: { shape: "rect", x: -15, y: 205, w: 400.000001, h: 200.000001 }, lethality: 2, scorch: .5 } },
    { kind: "set_closed_world", fields: { closed: "false" }, shape: "disc",
      regionFields: { x: "invalid", y: "invalid", radius: "0" }, action: { kind: "set_closed_world", closed: false } },
  ];
  for (const [index, entry] of cases.entries()) {
    nativeInterventionDraft(h, entry.kind, entry.fields);
    nativeInterventionRegionDraft(h, entry.shape, entry.regionFields);
    if (entry.kind === "set_closed_world") {
      assert.equal(h.element("native-intervention-region").hidden, true);
      assert.equal(h.element("native-intervention-region-summary").dataset.state, "global");
    } else if (entry.shape !== "all") {
      assert.equal(h.element("native-intervention-frame").dataset.preview, "unavailable");
      assert.equal(h.element("native-intervention-region-place").disabled, true,
        "Numeric entry remains available without pretending a failed canvas was painted");
      assert.match(h.element("native-intervention-region-summary").textContent, /Coordinates wrap/);
    }
    h.element("native-intervention-form").emit("submit");
    await waitFor(() => nativeInterventionPosts(h).length === index + 1
      && h.element("native-intervention-receipt").dataset.applicationState === "applied",
    "The actual owner receipt must acknowledge the submitted " + entry.shape + " action");
    const request = JSON.parse(nativeInterventionPosts(h).at(-1).options.body);
    assert.deepEqual(request.intervention, entry.action,
      "Preserve entered decimals and wrapped coordinates; only the native owner converts them to f32");
    assert.equal(request.expectedControlRevision, source.controlRevision);
    assert.equal(request.epoch, source.epoch);
    source = { ...source, tick: String(Number(source.tick) + 1), publicationRevision: String(Number(source.publicationRevision) + 3),
      scientificRevision: String(Number(source.scientificRevision) + 2), controlRevision: String(Number(source.controlRevision) + 1) };
    nativeInterventionCanvas(h, socket, source);
    await waitFor(() => !h.element("native-intervention-stage").disabled, "Observe the next scientific tick before staging another region");
  }
  assert.equal(nativeInterventionPosts(h).length, 4);
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native region placement uses the CSS-scaled painted boundary and cancels when that publication or draft changes", async () => {
  assert.match(await readFile(new URL("web/build-site.sh", root), "utf8"), /for module in [^\n]*\bworld-view\b/,
    "The release must ship the world projection imported directly by native region controls");
  const h = await createNativeLabHarness({ withCanvas: true });
  let source = nativeInterventionSource();
  h.route((request) => {
    if (request.url.pathname.endsWith("/owner/status")) return h.json(nativeInterventionOwnerStatus(source));
    if (request.url.pathname === "/lab/api/interventions/browser") return h.json(nativeInterventionHistory(request, source));
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source);
  h.openInterventions();
  await waitFor(() => !h.element("native-intervention-stage").disabled, "Region placement requires current native authority");
  nativeInterventionDraft(h, "bloom", { amount: ".5" });
  nativeInterventionRegionDraft(h, "disc", { x: "-15", y: "205", radius: "30" });
  assert.equal(h.element("native-intervention-frame").dataset.preview, "rendered");
  const canvas = h.element("native-intervention-world").children[0];
  const ellipses = canvas.draws.filter((draw) => draw.name === "ellipse");
  assert.ok(ellipses.some(({ args }) => args[0] < 0)
    && ellipses.some(({ args }) => args[0] > canvas.width * .9),
  "A seam-crossing disc has illustrative copies at both horizontal edges, rather than a clamped center");
  const summary = h.element("native-intervention-region-summary");
  assert.match(summary.textContent, /illustrative/);
  assert.match(summary.textContent, /Effect counts come only from native history/);
  assert.doesNotMatch(summary.textContent, /\b\d+\s+(?:affected|agents|creatures|cells)\b/i,
    "A draft overlay must not invent exact effect membership");
  const click = (x, y) => {
    const rect = canvas.getBoundingClientRect();
    canvas.emit("click", { type: "click", target: canvas, currentTarget: canvas,
      clientX: rect.left + rect.width * x, clientY: rect.top + rect.height * y });
  };
  h.element("native-intervention-region-place").emit("click");
  assert.equal(summary.dataset.selection, "armed");
  click(.75, .25);
  assert.equal(h.element("native-intervention-region-x").value, "300");
  assert.equal(h.element("native-intervention-region-y").value, "50");
  assert.equal(summary.dataset.selection, "inactive");
  assert.match(summary.textContent, /Nothing was submitted/);
  nativeInterventionRegionDraft(h, "rect", { w: "20", h: "30" });
  h.element("native-intervention-region-place").emit("click");
  click(.1, .9);
  assert.equal(h.element("native-intervention-region-x").value, "40");
  assert.equal(h.element("native-intervention-region-y").value, "180");
  h.element("native-intervention-region-place").emit("click");
  assert.equal(summary.dataset.selection, "armed");
  source = { ...source, publicationRevision: "13" };
  nativeInterventionCanvas(h, socket, source);
  assert.equal(summary.dataset.selection, "inactive", "Even an unchanged science tick requires a new painted-boundary choice");
  click(.9, .1);
  assert.equal(h.element("native-intervention-region-x").value, "40");
  assert.equal(h.element("native-intervention-region-y").value, "180");
  h.element("native-intervention-region-place").emit("click");
  h.select("native-intervention-region-shape", "disc");
  assert.equal(summary.dataset.selection, "inactive", "Changing region shape invalidates an armed placement");
  h.element("native-intervention-region-place").emit("click");
  click(1.1, .5);
  assert.equal(summary.dataset.selection, "inactive");
  assert.match(summary.textContent, /outside the displayed world/);
  assert.equal(h.element("native-intervention-region-x").value, "40");
  assert.equal(h.element("native-intervention-region-y").value, "180");
  nativeInterventionDraft(h, "set_closed_world", { closed: "true" });
  assert.equal(h.element("native-intervention-region-place").disabled, true);
  assert.equal(summary.dataset.state, "global");
  assert.equal(nativeInterventionPosts(h).length, 0, "Placing or editing a region never submits an ecological action");
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native region drafts survive hidden presentation but reset across evolution, geometry and owner connections", async () => {
  for (const boundary of ["epoch", "world size", "connection", "session", "endpoint"]) {
    const h = await createNativeLabHarness({ withCanvas: true });
    let source = nativeInterventionSource();
    h.route((request) => {
      if (request.url.pathname.endsWith("/owner/status")) return h.json(nativeInterventionOwnerStatus(source));
      if (request.url.pathname === "/lab/api/interventions/browser") return h.json(nativeInterventionHistory(request, source));
    });
    const socket = await h.connect();
    nativeInterventionCanvas(h, socket, source);
    h.openInterventions();
    await waitFor(() => !h.element("native-intervention-stage").disabled, boundary + ": observe the native owner");
    nativeInterventionDraft(h, "embargo", { ticks: "5" });
    nativeInterventionRegionDraft(h, "disc", { x: "42", y: "15", radius: "10" });
    h.element("native-intervention-region-place").emit("click");
    assert.equal(h.element("native-intervention-region-summary").dataset.selection, "armed");
    h.visibility(true);
    assert.equal(h.element("native-intervention-region-summary").dataset.selection, "inactive");
    assert.equal(h.element("native-intervention-region-shape").value, "disc");
    assert.equal(h.element("native-intervention-region-x").value, "42");
    h.visibility(false);
    await waitFor(() => !h.element("native-intervention-region-place").disabled, boundary + ": reopen the same observed source");
    assert.equal(h.element("native-intervention-region-summary").dataset.selection, "inactive",
      "Reopening the tab cannot silently re-arm a canvas click");
    h.element("native-intervention-region-place").emit("click");
    if (boundary === "epoch") {
      source = { ...source, epoch: "1", tick: "13", publicationRevision: "13", scientificRevision: "13" };
      nativeInterventionCanvas(h, socket, source);
    } else if (boundary === "world size") {
      source = { ...source, publicationRevision: "13", scientificRevision: "13", controlRevision: "1", configRevision: "1" };
      nativeInterventionCanvas(h, socket, source, null, { world: { width: 800, height: 400 }, environment: { cellSize: 200 } });
    } else if (boundary === "endpoint") {
      h.element("native-host-url").value = "wss://other-native.example/lab/api/ws/stream";
      h.element("native-connect").emit("click");
      await waitFor(() => h.sockets.length === 2, "Replacing an endpoint creates a distinct unobserved connection");
    } else {
      h.api.disconnect();
      if (boundary === "session") source = { ...source, sessionId: "19" };
      const next = await h.connect(source.sessionId);
      nativeInterventionCanvas(h, next, source);
    }
    assert.equal(h.element("native-intervention-region-shape").value, "all", boundary + ": discard the prior spatial draft");
    assert.equal(h.element("native-intervention-region-summary").dataset.selection, "inactive");
    assert.equal(nativeInterventionPosts(h).length, 0, boundary + ": changing source never stages an action");
    assert.equal(nativeControlMutations(socket).length, 0);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

test("native intervention recovery preserves the exact original canvas guard across form edits and reconnects", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource({ publicationRevision: "9007199254740996",
    controlRevision: "9007199254740993", epoch: "9007199254740995" });
  let originalReceipt;
  h.route((request) => {
    const path = request.url.pathname;
    if (path.endsWith("/owner/status")) return h.json(nativeInterventionOwnerStatus({ ...source,
      sessionId: request.options.headers["X-ScriptBots-Session"] }));
    if (path === "/lab/api/interventions/browser") return h.json(nativeInterventionHistory(request, source));
    if (path === "/lab/api/control/browser-intervention") {
      const submitted = JSON.parse(request.options.body);
      if (!originalReceipt) {
        originalReceipt = nativeInterventionReceipt(submitted, { source, journal: "committed_volatile" });
        return h.json({ message: "The reply was lost after admission may have occurred" }, 503);
      }
      return h.json({ ...originalReceipt, source: { ...source, publicationRevision: (BigInt(source.publicationRevision) + 1n).toString() } });
    }
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source);
  h.openInterventions();
  await waitFor(() => !h.element("native-intervention-stage").disabled, "The exact wide canvas source must authorize the first action");
  const { epoch: _epoch, paused: _paused, ...identity } = source;
  h.observe(socket, NATIVE_SESSION, 12, { identity });
  nativeInterventionDraft(h, "drought", { ticks: "5", "growth-scale": ".25" });
  nativeInterventionRegionDraft(h, "disc", { x: "-15", y: "205", radius: "25" });
  h.element("native-intervention-form").emit("submit");
  await waitFor(() => /Delivery outcome unconfirmed/.test(h.element("native-intervention-receipt").textContent),
    "A lost first response must retain the original rather than claim non-admission");
  const originalBody = nativeInterventionPosts(h)[0].options.body;
  const original = JSON.parse(originalBody);
  assert.equal(original.epoch, "9007199254740995");
  assert.equal(original.expectedControlRevision, "9007199254740993");
  assert.deepEqual(original.intervention.region, { shape: "disc", x: -15, y: 205, radius: 25 });
  assert.deepEqual(JSON.parse(h.element("native-intervention-original").textContent), original);
  assert.equal(h.element("native-intervention-stage").disabled, true);
  nativeInterventionDraft(h, "meteor", { lethality: "99", scorch: "1" });
  nativeInterventionRegionDraft(h, "rect", { x: "30", y: "40", w: "60", h: "70" });
  h.element("native-intervention-form").emit("submit");
  assert.equal(nativeInterventionPosts(h).length, 1);
  h.api.disconnect();
  source = { ...source, publicationRevision: "9007199254741000", controlRevision: "9007199254740994", scientificRevision: "13" };
  const reconnected = await h.connect();
  assert.equal(nativeInterventionPosts(h).length, 1, "Reconnect must not replay the retained original");
  assert.equal(h.element("native-intervention-retry").disabled, true,
    "Negotiated telemetry cannot restore the missing intervention canvas after reconnect");
  nativeInterventionCanvas(h, reconnected, nativeInterventionSource());
  assert.equal(h.element("native-intervention-retry").disabled, true,
    "An older same-owner canvas cannot overwrite the retained exact epoch or revisions");
  assert.deepEqual(JSON.parse(h.element("native-intervention-original").textContent), original);
  nativeInterventionCanvas(h, reconnected, source);
  assert.equal(h.element("native-intervention-region-shape").value, "all",
    "Reconnecting clears the next draft without changing the retained regional original");
  nativeInterventionRegionDraft(h, "rect", { x: "invalid", y: "0", w: "0", h: "20" });
  await waitFor(() => !h.element("native-intervention-retry").disabled,
    "A coherent canvas from the same observed owner must permit explicit retry of the original");
  h.element("native-intervention-retry").emit("click");
  await waitFor(() => h.element("native-intervention-receipt").dataset.applicationState === "applied",
    "The original command's authoritative queue receipt must be recovered");
  assert.equal(nativeInterventionPosts(h).length, 2);
  assert.equal(nativeInterventionPosts(h)[1].options.body, originalBody,
    "Retry preserves the entire original action, identity, epoch and control guard despite edited fields");
  assert.match(h.element("native-intervention-region-summary").textContent, /Retained original request: disc centered at \(-15, 205\), radius 25/);
  assert.equal(h.element("native-intervention-request").dataset.requestId, original.requestId);
  assert.match(h.element("native-intervention-receipt").textContent, /Queued at completed tick 12/);
  assert.match(h.element("native-intervention-receipt").textContent, /committed volatile/);
  assert.equal(h.element("native-intervention-stage").disabled, true,
    "A recovered queued action still waits for the next scientific tick");
  const priorPosts = nativeInterventionPosts(h).length, priorHistory = nativeInterventionHistories(h).length;
  h.api.disconnect();
  const replacement = await h.connect("19");
  nativeInterventionCanvas(h, replacement, { ...source, sessionId: "19" });
  assert.equal(h.element("native-intervention-recovery-status").dataset.state, "source-mismatch");
  for (const name of ["stage", "retry", "status-refresh", "history-refresh"]) {
    assert.equal(h.element("native-intervention-" + name).disabled, true);
    h.element("native-intervention-" + name).emit("click");
  }
  assert.equal(nativeInterventionPosts(h).length, priorPosts);
  assert.equal(nativeInterventionHistories(h).length, priorHistory,
    "The replacement session cannot query or resubmit the retained original owner's intervention");
  assert.deepEqual(JSON.parse(h.element("native-intervention-original").textContent), original);
  assert.equal(nativeControlMutations(socket).length, 0);
  assert.equal(nativeControlMutations(reconnected).length, 0);
  assert.equal(nativeControlMutations(replacement).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native intervention receipts stay separate from bounded effect history through faults and hidden reads", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource(), applied, effects = false, faulted = false;
  let delayedHistory = false, foreignHistory = false, pendingHistory, releaseHistory;
  h.route((request) => {
    const path = request.url.pathname;
    if (path.endsWith("/owner/status")) return h.json(nativeInterventionOwnerStatus(faulted
      ? { ...source, publicationRevision: "16" } : source, faulted ? { health: "faulted",
        fault: { kind: "scientific", code: "step_failed", message: "Observed later scientific fault",
          diagnostic_truncated: false, tick: "14" } } : {}));
    if (path === "/lab/api/control/browser-intervention") {
      const original = JSON.parse(request.options.body);
      applied = nativeInterventionReceipt(original, { source, journal: "committed_volatile" });
      return h.json(nativeInterventionReceipt(original, { source, state: "admitted", journal: "pending" }));
    }
    if (path.startsWith("/lab/api/control/browser-intervention/")) return h.json(faulted
      ? { ...applied, journalState: "durable", source: { ...source, publicationRevision: "16" } } : applied);
    if (path === "/lab/api/interventions/browser") {
      const after = request.url.searchParams.get("after_seq");
      const page = nativeInterventionHistory(request, faulted ? { ...source, publicationRevision: "16" } : source,
        !effects ? {} : after === "0"
        ? { earliestRetained: "4", latestSeq: "36", nextAfterSeq: "35", hasMore: true,
          gap: { firstMissing: "1", lastMissing: "3" },
          records: Array.from({ length: 32 }, (_, index) => nativeInterventionRecord(index + 4, "13",
            index === 1 ? { kind: "expiry:drought", expired: true, cellsAffected: "0" } : {})) }
        : { earliestRetained: "4", latestSeq: "36", nextAfterSeq: "36",
          records: [nativeInterventionRecord(36, "13", { kind: "embargo", agentsAffected: "3", expiresAt: "18" })] });
      if (foreignHistory) page.source = { ...page.source, sessionId: "19" };
      if (delayedHistory) {
        pendingHistory = request;
        return new Promise((resolve) => {
          releaseHistory = () => resolve(h.json({ ...page,
            records: [nativeInterventionRecord(36, "13", { kind: "meteor", agentsAffected: "3" })] }));
        });
      }
      return h.json(page);
    }
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source);
  h.openInterventions();
  await waitFor(() => !h.element("native-intervention-stage").disabled, "A real paused native canvas must enable the toolbox");
  nativeInterventionDraft(h, "bloom", { amount: ".5" });
  h.element("native-intervention-form").emit("submit");
  await waitFor(() => h.element("native-intervention-receipt").dataset.applicationState === "admitted",
    "Admission is an owner observation, not queue application or an ecological effect");
  assert.match(h.element("native-intervention-receipt").textContent, /queue application has not yet been observed/);
  assert.equal(h.element("native-intervention-stage").disabled, true);
  assert.equal(h.element("native-intervention-history").children.length, 0);
  h.element("native-intervention-status-refresh").emit("click");
  await waitFor(() => h.element("native-intervention-receipt").dataset.applicationState === "applied",
    "A read-only command status must identify the actual queue boundary");
  assert.match(h.element("native-intervention-receipt").textContent, /Queued at completed tick 12/);
  assert.match(h.element("native-intervention-receipt").textContent, /next scientific tick/);
  assert.match(h.element("native-intervention-receipt").textContent, /does not identify an effect-history row/);
  assert.match(h.element("native-intervention-receipt").textContent, /committed volatile/);
  assert.equal(h.element("native-intervention-stage").disabled, true);
  assert.equal(h.element("native-intervention-history").children.length, 0,
    "A queue receipt cannot manufacture an ecological result");
  source = { ...source, tick: "13", publicationRevision: "15", scientificRevision: "14", controlRevision: "1" };
  effects = true;
  nativeInterventionCanvas(h, socket, source);
  assert.equal(h.element("native-intervention-stage").disabled, false);
  h.element("native-intervention-history-refresh").emit("click");
  await waitFor(() => h.element("native-intervention-history").children.length === 32,
    "The actual bounded history page must disclose its exact retained prefix and cursor");
  assert.match(h.element("native-intervention-history-gap").textContent, /effects #1–#3/);
  assert.match(h.element("native-intervention-history-source").textContent, /not correlated to the command above/);
  assert.match(nativeText(h.element("native-intervention-history")), /#4 · tick 13 · bloom/);
  assert.match(nativeText(h.element("native-intervention-history")), /#5 · tick 13 · expiry:drought expired/);
  h.element("native-intervention-history-next").emit("click");
  await waitFor(() => h.element("native-intervention-history").children.length === 1
    && nativeText(h.element("native-intervention-history")).includes("#36"),
  "The next page must use the canonical exact history cursor");
  assert.equal(nativeInterventionHistories(h).at(-1).url.searchParams.get("after_seq"), "35");
  assert.equal(h.element("native-intervention-history-next").disabled, true);
  assert.equal(h.element("native-intervention-history-gap").textContent, "");
  assert.match(nativeText(h.element("native-intervention-history")), /embargo.*expiry tick 18/);

  faulted = true;
  h.visibility(true); h.visibility(false);
  await waitFor(() => h.element("native-owner-status").dataset.state === "faulted",
    "A later fault publication must disable native ecological mutations");
  assert.equal(h.element("native-intervention-stage").disabled, true);
  assert.equal(h.element("native-intervention-retry").disabled, true);
  assert.equal(h.element("native-intervention-status-refresh").disabled, false);
  h.element("native-intervention-status-refresh").emit("click");
  await waitFor(() => h.element("native-intervention-receipt").dataset.journalState === "durable",
    "Faulted-owner inspection must still reveal the existing command's later journal outcome");
  const outcomeRead = h.requests.findLast(({ url }) => url.pathname.startsWith("/lab/api/control/browser-intervention/"));
  assert.equal(outcomeRead.url.pathname, "/lab/api/control/browser-intervention/" + applied.commandId);
  assert.equal(outcomeRead.url.searchParams.get("session_id"), NATIVE_SESSION);
  assert.equal(outcomeRead.options.method ?? "GET", "GET");
  const acceptedHistory = nativeText(h.element("native-intervention-history"));
  delayedHistory = true;
  h.element("native-intervention-history-refresh").emit("click");
  await waitFor(() => pendingHistory, "An explicit history read must occupy the actual HTTP request slot");
  h.element("native-intervention-toolbox").open = false;
  h.element("native-intervention-toolbox").emit("toggle");
  assert.equal(pendingHistory.options.signal.aborted, true);
  releaseHistory();
  await flush();
  await flush();
  assert.equal(nativeText(h.element("native-intervention-history")), acceptedHistory,
    "A hidden read's late response must not replace the accepted global effects");
  delayedHistory = false;
  foreignHistory = true;
  h.openInterventions();
  await waitFor(() => /belongs to another owner/.test(h.element("native-intervention-history-source").textContent),
    "A substituted history source must be refused by the shared validator");
  assert.equal(nativeText(h.element("native-intervention-history")), acceptedHistory);
  for (const { url, options } of nativeInterventionHistories(h)) {
    assert.equal(url.searchParams.get("session_id"), NATIVE_SESSION);
    assert.equal(url.searchParams.get("epoch"), "0");
    assert.equal(url.searchParams.get("limit"), "32");
    assert.equal(options.method ?? "GET", "GET");
    assert.equal(options.body, undefined);
  }
  assert.equal(nativeInterventionPosts(h).length, 1);
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

const NATIVE_CREATURE_UID = "9007199254740993";
const NATIVE_OTHER_UID = "18446744073709551615";
const NATIVE_GENOME_DIGEST = "1".repeat(64);
const NATIVE_PARENT_DIGEST = "2".repeat(64);
const NATIVE_OUTPUT_NAMES = ["wheel_left", "wheel_right", "color_red", "color_green", "color_blue",
  "spike_target", "boost", "sound_level", "give_intent"];
const NATIVE_SENSOR_NAMES = ["eye0_density", "eye0_red", "eye0_green", "eye0_blue", "food",
  "eye1_density", "eye1_red", "eye1_green", "eye1_blue", "sound", "smell", "health",
  "eye2_density", "eye2_red", "eye2_green", "eye2_blue", "clock1", "clock2", "hearing", "blood",
  "temperature", "eye3_density", "eye3_red", "eye3_green", "eye3_blue"];
const nativeInspectionReads = (h, kind) => h.requests.filter(({ url }) =>
  url.pathname.startsWith("/lab/api/agents/") && (!kind || url.pathname.endsWith("/" + kind)));

// These are native runtime/src/inspector.rs DTO fixtures. In particular their
// published and inspected revisions differ from the flat canvas identity.
function nativeInspectionSource(source) {
  const revisions = { scientific: source.scientificRevision, control: source.controlRevision, config: source.configRevision };
  return { sessionId: source.sessionId, epoch: source.epoch, tick: source.tick,
    publicationRevision: source.publicationRevision, published: revisions, inspected: { ...revisions } };
}

function nativeAgentDetail(source, uid, changes = {}) {
  return { schema: "scriptbots.agent-inspection.v1", source: nativeInspectionSource(source), uid,
    brain: "MLP", brainBound: uid === NATIVE_CREATURE_UID, health: 1, age: 1, generation: 3,
    energy: 1, foodDelta: .25, foodBalanceTotal: 2.5, herbivoreTendency: .5, temperaturePreference: .5,
    soundOutput: .5, giveIntent: .5, reproductionCounter: .25, clockScales: [50, 60],
    hybrid: false, lineage: ["9007199254740992", null], mutationRates: { primary: .125, secondary: .25 },
    traitModifiers: { smell: .5, sound: .5, hearing: 1, eye: 1.5, blood: 1.5 },
    eyeDirection: [0, .5, 1.5, 3.25], eyeFov: [.5, .25, .75, .5],
    sensors: NATIVE_SENSOR_NAMES.map((name, index) => ({ name, value: index === 4 ? .5 : index / 32 })),
    outputs: NATIVE_OUTPUT_NAMES.map((name) => ({ name, value: .5 })), ...changes };
}

function nativeBrainDetail(source, uid, { reason } = {}) {
  const base = { schema: "scriptbots.brain-activity.v1", source: nativeInspectionSource(source), uid,
    limits: { max_layers: 64, max_name_bytes: 1024, max_values: 4096, max_edges: 1024,
      max_payload_bytes: 65536, max_source_scalars: 65536 } };
  if (reason) return { ...base, status: "unavailable", reason };
  return { ...base, status: "ready", activitySource: "reconstructed_feed_forward",
    activations: { layers: [{ name: "state", width: 34, height: 1,
      values: Array.from({ length: 34 }, (_, index) => index === 1 ? -.25 : .5) }],
    connections: Array.from({ length: 9 }, (_, index) => ({ from: 4, to: index + 25, weight: -.25 })),
    output_slots: Array.from({ length: 9 }, (_, index) => index + 25), truncated: false },
    build: { source_scalars: 34, source_layers: 1, source_name_bytes: 5, source_values: 34, source_edges: 9,
      retained_layers: 1, retained_name_bytes: 5, retained_values: 34, retained_edges: 9,
      retained_payload_bytes: 493, truncated: false },
    outputs: NATIVE_OUTPUT_NAMES.map((name, index) => ({ output_index: index, output_name: name,
      raw_value: .5, effective: index === 6 ? { thresholded: { raw: .5, threshold: .5, active: false } }
        : { clamped: { raw: .5, applied: .5 } }, method: "one_hop_weight_activation", non_finite_skipped: 0,
      inputs: [{ input_index: 4, sensor_name: "food", contribution: -.125, weight: -.25, activation: .5 }] })) };
}

function nativeGenomeDetail(request, source, { digest = NATIVE_GENOME_DIGEST, parentUnavailable = false } = {}) {
  const locusOffset = Number(request.url.searchParams.get("locus_offset"));
  const deltaOffset = Number(request.url.searchParams.get("delta_offset"));
  const total = 130, changed = 35;
  const loci = Array.from({ length: Math.min(64, total - locusOffset) }, (_, offset) => {
    const index = locusOffset + offset;
    return { index, label: "cell " + index, locus: { Cell: index }, value: { Scalar: .5 } };
  });
  const deltas = Array.from({ length: Math.min(32, changed - deltaOffset) }, (_, offset) =>
    ({ Scalar: { locus: { Cell: deltaOffset + offset }, before: 0, after: .5 } }));
  return { schema: "scriptbots.genome-inspection.v2", source: nativeInspectionSource(source),
    uid: request.url.searchParams.get("uid"), status: "ready", familyId: "assembly", schemaVersion: 1,
    genomeDigest: digest, generation: 3, limits: { maxSourceLoci: 65536, locusPageSize: 64, deltaPageSize: 32, maxJsonBytes: 65536 },
    provenance: { createdAt: "0", parentUids: ["9007199254740992", "9007199254740991"],
      parentGenomeDigests: [NATIVE_PARENT_DIGEST, "3".repeat(64)], derivation: "CrossoverThenMutation" },
    paging: { offset: locusOffset, limit: 64, total, hasMore: locusOffset + loci.length < total }, loci,
    parentDiff: parentUnavailable ? { status: "unavailable", reason: "parent_unavailable" } : {
      status: "ready", parentUid: "9007199254740992", parentGenomeDigest: NATIVE_PARENT_DIGEST,
      primaryOnly: true, summary: { changed_loci: changed, total_loci: total, l1: 17.5, linf: .5, by_kind: { Scalar: changed } },
      paging: { offset: deltaOffset, limit: 32, total: changed, hasMore: deltaOffset + deltas.length < changed }, deltas } };
}

test("native creature inspection requires a live canvas and preserves exact selection, physiology and opt-in brain activity", async () => {
  const h = await createNativeLabHarness({ withCanvas: true });
  const source = nativeInterventionSource({ epoch: "9007199254740995", publicationRevision: "9007199254740996",
    scientificRevision: "9007199254740994", controlRevision: "9007199254740993", paused: false });
  h.route((request) => {
    const uid = request.url.searchParams.get("uid");
    if (request.url.pathname === "/lab/api/agents/inspect") return h.json(nativeAgentDetail(source, uid));
    if (request.url.pathname === "/lab/api/agents/brain") return h.json(nativeBrainDetail(source, uid,
      uid === NATIVE_OTHER_UID ? { reason: "unbound_brain" } : {}));
  });
  const socket = await h.connect();
  h.openInspector();
  assert.equal(h.element("native-inspector-select").disabled, true);
  h.inspectUid(NATIVE_CREATURE_UID);
  const { epoch: _epoch, paused: _paused, ...identity } = source;
  h.observe(socket, source.sessionId, 12, { identity, playback: { paused: source.paused, speedMultiplier: 1 },
    payload: { tick: 12, agent_count: 3, epoch: source.epoch } });
  h.inspectUid(NATIVE_CREATURE_UID);
  assert.equal(nativeInspectionReads(h).length, 0, "Telemetry cannot invent the epoch needed for a creature read");
  const observed = nativeInterventionCanvas(h, socket, source, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID, "3"]);
  assert.equal(h.element("native-inspector-select").disabled, false);
  assert.equal(h.element("native-inspector-frame").dataset.preview, "rendered");
  h.inspectUid("09007199254740993");
  assert.match(h.element("native-inspector-input-error").textContent, /exact canonical decimal/);
  assert.equal(nativeInspectionReads(h).length, 0);
  h.inspectUid(NATIVE_CREATURE_UID);
  await waitFor(() => h.element("native-agent-inspector").dataset.state === "ready",
    "Exact stable UID selection must read real native physiology");
  assert.equal(h.element("native-agent-inspector").dataset.uid, NATIVE_CREATURE_UID);
  assert.equal(h.element("native-agent-inspector").dataset.epoch, source.epoch);
  assert.match(nativeText(h.element("native-inspector-summary")), /Lifetime food balance 2.5/);
  assert.match(nativeText(h.element("native-inspector-signals")), /eye0 density/);
  assert.match(nativeText(h.element("native-inspector-signals")), /color green/);
  assert.equal(nativeInspectionReads(h, "brain").length, 0, "Selection alone cannot install a hidden brain probe");
  assert.equal(nativeInspectionReads(h, "genome").length, 0);
  h.openInspector("brain");
  await waitFor(() => h.element("native-brain-inspector").dataset.state === "ready",
    "Opening the brain panel must expose the actual bounded activity observation");
  assert.match(h.element("native-brain-status").textContent, /Feed-forward activity reconstructed/);
  assert.equal(h.element("native-brain-content").hidden, false);
  h.element("native-brain-node").value = "1";
  h.element("native-brain-node").emit("input");
  assert.match(h.element("native-brain-node-value").textContent, /node 1 = -0.25/);
  h.element("native-brain-output").value = "6";
  h.element("native-brain-output").emit("input");
  assert.match(h.element("native-brain-output-value").textContent, /OFF at threshold 0.5/);
  assert.match(nativeText(h.element("native-brain-contributions")), /food -0.125 -0.25 0.5/);
  assert.ok(h.element("native-brain-heatmap").draws.some((draw) => draw.name === "fillRect"));
  const canvas = h.element("native-inspector-world").children[0], rect = canvas.getBoundingClientRect();
  const position = observed.payload.agents[1].position;
  canvas.emit("click", { type: "click", target: canvas, currentTarget: canvas,
    clientX: rect.left + position[0] / observed.payload.world.width * rect.width,
    clientY: rect.top + position[1] / observed.payload.world.height * rect.height });
  await waitFor(() => h.element("native-agent-inspector").dataset.uid === NATIVE_OTHER_UID
    && h.element("native-brain-inspector").dataset.state === "unavailable",
  "Picking the CSS-scaled body must select its exact stable UID and show its typed brain refusal");
  assert.equal(h.element("native-inspector-uid").value, NATIVE_OTHER_UID);
  assert.match(h.element("native-brain-status").textContent, /no bound brain/);
  assert.equal(h.element("native-brain-content").hidden, true);
  for (const { url, options } of nativeInspectionReads(h)) {
    assert.equal(url.searchParams.get("session_id"), source.sessionId);
    assert.equal(url.searchParams.get("epoch"), source.epoch);
    assert.equal(options.method, "GET");
    assert.equal(options.credentials, "omit");
    assert.equal(options.body, undefined);
  }
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native genome inspection pages exact loci and parent differences while binding immutable material across pages", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource(), digest = NATIVE_GENOME_DIGEST, parentUnavailable = false;
  h.route((request) => {
    if (request.url.pathname === "/lab/api/agents/inspect") return h.json(nativeAgentDetail(source, request.url.searchParams.get("uid"),
      { brain: "Assembly", hybrid: true, lineage: ["9007199254740992", "9007199254740991"] }));
    if (request.url.pathname === "/lab/api/agents/genome") return h.json(nativeGenomeDetail(request, source, { digest, parentUnavailable }));
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID]);
  h.openInspector();
  assert.equal(h.element("native-inspector-frame").dataset.preview, "unavailable");
  h.inspectUid(NATIVE_CREATURE_UID);
  await waitFor(() => h.element("native-agent-inspector").dataset.state === "ready",
    "Exact UID entry must remain usable when a browser has no canvas preview");
  assert.equal(nativeInspectionReads(h, "genome").length, 0);
  h.openInspector("genome");
  await waitFor(() => h.element("native-genome-inspector").dataset.state === "ready",
    "Opening genome must request the first canonical page");
  assert.equal(h.element("native-genome-loci").children.length, 64);
  assert.equal(h.element("native-genome-deltas").children.length, 32);
  assert.match(h.element("native-genome-digest").textContent, new RegExp(NATIVE_GENOME_DIGEST));
  assert.match(h.element("native-genome-parent").textContent, /35 of 130 loci changed/);
  assert.match(h.element("native-genome-parent").textContent, /does not attribute changes solely to mutation/);
  h.element("native-genome-locus-next").emit("click");
  await waitFor(() => h.element("native-genome-locus-page").textContent === "65–128 of 130",
    "Locus paging must retain its independent exact offset");
  h.element("native-genome-delta-next").emit("click");
  await waitFor(() => h.element("native-genome-delta-page").textContent === "33–35 of 35",
    "Parent differences must advance independently of the locus page");
  const paged = nativeInspectionReads(h, "genome").at(-1);
  assert.equal(paged.url.searchParams.get("locus_offset"), "64");
  assert.equal(paged.url.searchParams.get("delta_offset"), "32");
  assert.equal(h.element("native-genome-deltas").children.length, 3);
  const reads = nativeInspectionReads(h, "genome").length;
  source = { ...source, publicationRevision: "13", scientificRevision: "13", tick: "13" };
  nativeInterventionCanvas(h, socket, source, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID]);
  assert.equal(nativeInspectionReads(h, "genome").length, reads, "Publication churn must not repeatedly decode immutable genomes");
  assert.match(h.element("native-genome-source").textContent, /Observed tick 12 · displayed tick 13/);
  digest = "9".repeat(64);
  h.element("native-genome-locus-next").emit("click");
  await waitFor(() => h.element("native-genome-inspector").dataset.state === "error",
    "A page from different genome material must be refused");
  assert.match(h.element("native-genome-status").textContent, /material changed between pages/);
  assert.equal(h.element("native-genome-content").hidden, true);
  h.element("native-genome-refresh").emit("click");
  await waitFor(() => h.element("native-genome-inspector").dataset.state === "ready",
    "Explicit refresh must restart both independent pages and bind the newly observed material");
  assert.equal(nativeInspectionReads(h, "genome").at(-1).url.searchParams.get("locus_offset"), "0");
  assert.equal(nativeInspectionReads(h, "genome").at(-1).url.searchParams.get("delta_offset"), "0");
  assert.equal(h.element("native-genome-digest").textContent, "Genome " + digest);
  parentUnavailable = true;
  h.element("native-genome-refresh").emit("click");
  await waitFor(() => /Parent comparison unavailable/.test(h.element("native-genome-parent").textContent),
    "Unavailable parent material must preserve the selected genome's actual loci");
  assert.equal(h.element("native-genome-loci").children.length, 64);
  assert.equal(h.element("native-genome-deltas").children.length, 0);
  assert.equal(nativeInspectionReads(h, "brain").length, 0);
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native creature inspection refuses stale or foreign replies and never rebinds a missing UID to a reused arena handle", async () => {
  const h = await createNativeLabHarness();
  let source = nativeInterventionSource(), response = "ready";
  h.route((request) => {
    if (request.url.pathname !== "/lab/api/agents/inspect") return;
    const uid = request.url.searchParams.get("uid");
    if (response === "missing") return h.json({ message: "creature is no longer present in this host" }, 404);
    const from = response === "stale" ? { ...source, tick: "11", publicationRevision: "11", scientificRevision: "11" }
      : response === "foreign" ? { ...source, sessionId: "19" } : source;
    return h.json(nativeAgentDetail(from, response === "wrong-subject" ? NATIVE_OTHER_UID : uid));
  });
  const socket = await h.connect();
  nativeInterventionCanvas(h, socket, source, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID, "3"]);
  h.openInspector();
  h.inspectUid(NATIVE_CREATURE_UID);
  await waitFor(() => h.element("native-agent-inspector").dataset.state === "ready", "Select the actual stable UID");
  for (const [kind, message] of [["stale", /predates/], ["foreign", /another host session/], ["wrong-subject", /subject changed/]]) {
    response = kind;
    h.element("native-inspector-refresh").emit("click");
    await waitFor(() => h.element("native-agent-inspector").dataset.state === "error"
      && message.test(h.element("native-inspector-status").textContent), "Refuse the " + kind + " owner response");
    assert.equal(h.element("native-inspector-summary").children.length, 0);
  }
  response = "missing";
  h.element("native-inspector-refresh").emit("click");
  await waitFor(() => h.element("native-agent-inspector").dataset.state === "missing", "The actual owner404 must remain a missing observation");
  assert.match(h.element("native-inspector-status").textContent, /absent when the owner answered/);
  const reads = nativeInspectionReads(h).length;
  source = { ...source, publicationRevision: "13", scientificRevision: "13", tick: "13" };
  const replacement = nativeInterventionCanvas(h, socket, source, [NATIVE_OTHER_UID, "3"]);
  assert.equal(replacement.payload.agents[0].id, "1");
  assert.equal(h.element("native-agent-inspector").dataset.selectedUid, NATIVE_CREATURE_UID);
  assert.match(h.element("native-inspector-status").textContent, /not in the displayed population/);
  assert.equal(nativeInspectionReads(h).length, reads, "A reusable arena ID must not silently select the replacement creature");
  response = "ready";
  h.inspectUid(NATIVE_OTHER_UID);
  await waitFor(() => h.element("native-agent-inspector").dataset.uid === NATIVE_OTHER_UID,
    "Selecting the replacement is an explicit stable-UID action");
  assert.equal(nativeControlMutations(socket).length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native inspector aborts hidden and replaced-source reads and discards all late owner replies", async () => {
  for (const action of ["brain panel", "genome panel", "parent panel", "hidden page", "disconnect", "socket close", "epoch", "session", "endpoint"]) {
    const h = await createNativeLabHarness();
    const source = nativeInterventionSource(), pending = [];
    h.route((request) => {
      if (!request.url.pathname.startsWith("/lab/api/agents/")) return;
      const uid = request.url.searchParams.get("uid");
      const detail = request.url.pathname.endsWith("/inspect") ? nativeAgentDetail(source, uid)
        : request.url.pathname.endsWith("/brain") ? nativeBrainDetail(source, uid, { reason: "no_recorded_evaluation" })
          : nativeGenomeDetail(request, source);
      return new Promise((resolve) => pending.push({ request, finish: () => resolve(h.json(detail)) }));
    });
    const socket = await h.connect();
    nativeInterventionCanvas(h, socket, source, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID]);
    h.openInspector("brain", "genome");
    h.inspectUid(NATIVE_CREATURE_UID);
    await waitFor(() => pending.length === 3, action + ": establish one real pending read per requested panel");
    if (action.endsWith("panel")) {
      const id = action === "parent panel" ? "native-creature-inspector"
        : "native-" + action.split(" ")[0] + "-inspector";
      h.element(id).open = false;
      h.element(id).emit("toggle");
    } else if (action === "hidden page") h.visibility(true);
    else if (action === "disconnect") h.api.disconnect();
    else if (action === "socket close") socket.close(1006, "Connection lost");
    else if (action === "epoch") nativeInterventionCanvas(h, socket, { ...source, epoch: "1",
      tick: "13", publicationRevision: "13", scientificRevision: "13" }, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID]);
    else if (action === "session") {
      h.api.disconnect();
      const next = await h.connect("19");
      nativeInterventionCanvas(h, next, { ...source, sessionId: "19" }, [NATIVE_CREATURE_UID, NATIVE_OTHER_UID]);
    } else if (action === "endpoint") {
      h.element("native-host-url").value = "wss://other-native.example/lab/api/ws/stream";
      h.element("native-connect").emit("click");
      await waitFor(() => h.sockets.length === 2, "An explicit new endpoint must replace the original connection");
    }
    for (const entry of pending) {
      const only = action === "brain panel" ? "brain" : action === "genome panel" ? "genome" : null;
      assert.equal(entry.request.options.signal.aborted, !only || entry.request.url.pathname.endsWith("/" + only),
        action + ": only the inactive source or panel cancels its own reads");
      entry.finish();
    }
    await flush();
    await flush();
    if (action === "brain panel") assert.equal(h.element("native-brain-inspector").dataset.state, "inactive");
    else if (action === "genome panel") assert.equal(h.element("native-genome-inspector").dataset.state, "inactive");
    else for (const name of ["agent", "brain", "genome"]) {
      assert.notEqual(h.element("native-" + name + "-inspector").dataset.state, "ready",
        action + ": late detail must not revive a hidden or replaced inspection");
    }
    assert.equal(nativeInspectionReads(h).length, 3, action + ": there is no automatic replacement selection");
    assert.equal(nativeControlMutations(socket).length, 0);
    h.assertLocalUnchanged();
    h.api.disconnect();
  }
});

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
  assert.deepEqual(socket.sent[0].channels, ["telemetry", "canvas"]);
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
  assert.ok(h.requests.length > 0);
  for (const { options } of h.requests) {
    assert.equal(options.credentials, "omit");
    assert.equal(options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
  }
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

test("portable replay worker protocol imports exact bytes once, seeks once and releases its detached handle", async () => {
  let initialized;
  const ready = new Promise((resolve) => { initialized = resolve; });
  const h = await createPortableReplayWorkerHarness({ initialize: () => ready });
  const bytes = portablePackageBytes();
  const first = h.send({ type: "review", bytes: bytes.slice().buffer, targetTick: "42" });
  await waitFor(() => h.calls.init === 1, "The real worker must initialize its WASM interface");
  await h.send({ type: "review", bytes: bytes.slice().buffer, targetTick: "50" });
  assert.equal(h.calls.imports.length, 0, "A second message cannot start science during initialization");
  initialized();
  await first;
  assert.deepEqual(h.calls.imports, [[...bytes]]);
  assert.deepEqual(h.calls.seeks, ["42"], "Metadata reads must not cause a second interval reconstruction");
  assert.equal(h.calls.free, 1);
  assert.equal(h.messages.length, 1);
  assert.equal(h.messages[0].type, "review");
  assert.equal(h.messages[0].value.sourceSessionId, NATIVE_SESSION);
  await h.send({ type: "review", bytes: bytes.slice().buffer, targetTick: "10" });
  assert.equal(h.calls.init, 1);
  assert.equal(h.messages.length, 1, "Completed workers never serve another request");
});

test("portable replay worker protocol bounds requests and releases handles after refusal without double free", async () => {
  for (const data of [
    { type: "other", bytes: new ArrayBuffer(1), targetTick: "" },
    { type: "review", bytes: new Uint8Array(1), targetTick: "" },
    { type: "review", bytes: new ArrayBuffer(1), targetTick: 10 },
    { type: "review", bytes: new ArrayBuffer(0), targetTick: "" },
    { type: "review", bytes: new ArrayBuffer(17), targetTick: "" },
  ]) {
    const h = await createPortableReplayWorkerHarness({ byteLimit: 16 });
    await h.send(data);
    assert.equal(h.messages.length, 1);
    assert.equal(h.messages[0].type, "error");
    assert.equal(h.calls.imports.length, 0);
    assert.equal(h.calls.free, 0);
  }
  for (const failure of ["import", "seek", "free"]) {
    const h = await createPortableReplayWorkerHarness({ failure });
    await h.send({ type: "review", bytes: portablePackageBytes().buffer, targetTick: "" });
    assert.equal(h.calls.imports.length, 1);
    assert.deepEqual(h.calls.seeks, failure === "import" ? [] : [""]);
    assert.equal(h.calls.free, failure === "import" ? 0 : 1);
    assert.equal(h.messages.length, 1);
    assert.equal(h.messages[0].type, "error");
    assert.ok(h.messages[0].message.length <= 2048);
    assert.match(h.messages[0].message, /unsupported recorded registry|endpoint mismatch|replay release failed/);
  }
});

test("browser portable review validates full interval and distinct saved, target and endpoint digest evidence", async () => {
  const { validatePortableReplayReview } = await loadModule("web/lib/portable-replay.mjs", environment());
  for (const target of ["10", "42", "50"]) {
    const result = validatePortableReplayReview(portableReview(target), target === "10" ? "" : target);
    assert.equal(result.preview.targetTick, target);
    assert.equal(result.verifiedThroughTick, "50");
    assert.equal(result.targetDigest, (target === "10" ? "b" : target === "50" ? "e" : "c").repeat(16));
    assert.equal(result.targetDigestStatus, "computed");
  }
  const pending = validatePortableReplayReview(portableReview("42", { pending: true }), "42");
  assert.equal(pending.targetDigest, null);
  assert.equal(pending.targetDigestStatus, "pending_inputs");
  const sameTick = portableReview("10");
  sameTick.verifiedThroughTick = "10";
  assert.equal(validatePortableReplayReview(sameTick).targetDigest, "b".repeat(16),
    "Later same-tick inputs may change the endpoint while the saved cut keeps its original digest");
  for (const mutate of [
    (value) => { value.schema = "scriptbots.checkpoint-replay.v1"; },
    (value) => { value.sourceSessionId = Number(NATIVE_SESSION); },
    (value) => { value.frame.identity.sessionId = "7"; },
    (value) => { value.targetTick = "41"; },
    (value) => { value.verifiedThroughTick = "41"; },
    (value) => { value.maxVerificationTicks = "0"; },
    (value) => { value.maxVerificationTicks = "39"; },
    (value) => { value.capturedCurrentDigest = "a".repeat(64); },
    (value) => { value.worldDigest = null; },
    (value) => { value.worldDigestStatus = "pending_inputs"; },
    (value) => { value.checkpoint.tick = "10"; },
    (value) => { value.frame.snapshot.tick = 41; },
  ]) {
    const value = portableReview("42");
    mutate(value);
    assert.throws(() => validatePortableReplayReview(value, "42"));
  }
  for (const target of ["10", "50"]) {
    const value = portableReview(target);
    value.worldDigest = "c".repeat(16);
    assert.throws(() => validatePortableReplayReview(value, target), "Source and endpoint digests must match their evidence");
    value.worldDigest = null;
    value.worldDigestStatus = "pending_inputs";
    assert.throws(() => validatePortableReplayReview(value, target), "Only intermediate targets may retain queued inputs");
  }
});

test("portable recording review defaults to an isolated browser worker and reseeks offline without live commands", async () => {
  const transport = portableReplayWorkers();
  let h;
  h = await createNativeLabHarness({ createReplayWorker: transport.createWorker, withCanvas: true,
    onReview(preview) { if (preview) h.api.enable(false); } });
  h.openPanel();
  assert.equal(h.element("portable-review-engine").value, "browser");
  const bytes = portablePackageBytes(), file = new Blob([bytes]);
  const picker = h.element("portable-review-file"), submit = h.element("portable-review-submit");
  picker.files = [file]; picker.emit("change");
  assert.equal(transport.workers.length, 0, "Choosing a file never starts scientific reconstruction");
  assert.equal(submit.disabled, false, "Offline review does not require a connected native helper");
  assert.match(h.element("portable-review-helper").textContent, /file stays on this device/);
  for (const [target, pending] of [["", false], ["42", true], ["50", false]]) {
    h.api.enable(true);
    const tick = h.element("portable-review-tick");
    tick.value = target; tick.emit("input");
    const index = transport.workers.length;
    submit.emit("click");
    await waitFor(() => transport.workers.length === index + 1, "Each seek must create one fresh worker");
    const worker = transport.workers[index];
    assert.equal(worker.message.type, "review");
    assert.equal(worker.message.targetTick, target);
    assert.deepEqual([...new Uint8Array(worker.message.bytes)], [...bytes]);
    if (index) {
      transport.workers[0].reply(portableReview("50"));
      assert.equal(h.reviews.length, index, "A completed worker cannot publish a later replacement");
    }
    worker.reply(portableReview(target || "10", { pending }));
    await waitFor(() => h.reviews.length === index + 1 && h.element("portable-review-cancel").disabled,
      "Only the validated worker result should open the selected recorded tick");
    const accepted = h.reviews.at(-1);
    assert.equal(accepted.preview.sourceSessionId, NATIVE_SESSION);
    assert.equal(accepted.preview.frame.snapshot.agents[0].uid, NATIVE_SESSION);
    assert.equal(accepted.preview.targetTick, target || "10");
    assert.equal(accepted.source.reconstruction, "browser");
    assert.equal(accepted.source.endpoint, null);
    assert.equal(accepted.source.helperSessionId, null);
    assert.equal(accepted.source.packageSha256, nativeHash(bytes));
    assert.equal(accepted.source.verifiedThroughTick, "50");
    assert.equal(accepted.source.targetDigestStatus, pending ? "pending_inputs" : "computed");
    assert.equal(worker.terminationCount, 1);
    assert.equal(worker.onmessage, null);
    assert.match(h.element("portable-review-status").textContent, /browser-verified endpoint digest/);
    if (pending) assert.match(h.element("portable-review-status").textContent, /queued recorded inputs/);
  }
  assert.equal(h.requests.length, 0, "No file or metadata may be uploaded for browser review");
  assert.equal(h.sockets.length, 0);
  assert.equal(h.wasmLoads(), 0, "Offline reconstruction must not load a native-host decoder");
  h.assertLocalUnchanged();
});

test("browser recording cancellation terminates exact work and fences late replies across view and input changes", async () => {
  for (const reason of ["explicit", "visibility", "file", "tick", "engine"]) {
    const transport = portableReplayWorkers();
    const h = await createNativeLabHarness({ createReplayWorker: transport.createWorker });
    h.openPanel();
    const picker = h.element("portable-review-file"), tick = h.element("portable-review-tick");
    const submit = h.element("portable-review-submit"), cancel = h.element("portable-review-cancel");
    picker.files = [new Blob([portablePackageBytes()])]; picker.emit("change");
    submit.emit("click");
    await waitFor(() => transport.workers.length === 1, "Start the worker to cancel: " + reason);
    const stale = transport.workers[0];
    if (reason === "explicit") cancel.emit("click");
    if (reason === "visibility") h.visibility(true);
    if (reason === "file") { picker.files = [new Blob([portablePackageBytes()])]; picker.emit("change"); }
    if (reason === "tick") { tick.value = "42"; tick.emit("input"); }
    if (reason === "engine") h.select("portable-review-engine", "native");
    assert.equal(stale.terminationCount, 1, reason);
    await waitFor(() => cancel.disabled, "Cancellation must release the pending request slot: " + reason);
    const cancelledStatus = h.element("portable-review-status").textContent;
    stale.reply(portableReview("10"));
    stale.refuse("late stale refusal");
    assert.equal(h.reviews.length, 0, reason);
    assert.equal(h.element("portable-review-status").textContent, cancelledStatus);
    if (reason === "visibility") h.visibility(false);
    if (reason === "engine") h.select("portable-review-engine", "browser");
    assert.equal(submit.disabled, false, "A cancelled recording remains retryable: " + reason);
    submit.emit("click");
    await waitFor(() => transport.workers.length === 2, "Retry must own a new worker: " + reason);
    transport.workers[1].reply(portableReview(tick.value || "10"));
    await waitFor(() => h.reviews.length === 1, "Only the fresh retry may open a review: " + reason);
    assert.equal(transport.workers[1].terminationCount, 1);
    assert.equal(h.requests.length, 0);
    h.assertLocalUnchanged();
  }
});

test("browser recording cancellation during file read or hashing cannot start a stale worker", async () => {
  for (const stage of ["read", "hash"]) {
    const transport = portableReplayWorkers();
    const h = await createNativeLabHarness({ createReplayWorker: transport.createWorker });
    h.openPanel();
    let finish, started = 0;
    const pending = new Promise((resolve) => { finish = resolve; });
    const bytes = portablePackageBytes(), file = new Blob([bytes]);
    if (stage === "read") file.arrayBuffer = async () => { started++; await pending; return bytes.slice().buffer; };
    else h.context.crypto = { subtle: { digest: async (...args) => {
      started++; await pending; return webcrypto.subtle.digest(...args);
    } } };
    const picker = h.element("portable-review-file"), submit = h.element("portable-review-submit");
    const cancel = h.element("portable-review-cancel");
    picker.files = [file]; picker.emit("change");
    submit.emit("click");
    await waitFor(() => started === 1, "Hold the actual asynchronous preflight: " + stage);
    cancel.emit("click");
    assert.equal(submit.disabled, true, "A pending preflight keeps its slot until it settles");
    submit.emit("click");
    assert.equal(started, 1, "Cancellation must not admit an overlapping preflight");
    finish();
    await waitFor(() => cancel.disabled, "The cancelled preflight must settle: " + stage);
    assert.equal(transport.workers.length, 0, "Late preflight completion cannot start science");
    assert.equal(h.reviews.length, 0);
    assert.match(h.element("portable-review-status").textContent, /cancelled/);
    submit.emit("click");
    await waitFor(() => transport.workers.length === 1, "A new request can reconstruct after cancellation");
    transport.workers[0].reply(portableReview());
    await waitFor(() => h.reviews.length === 1, "The explicit retry should complete");
    assert.equal(h.requests.length, 0);
    h.assertLocalUnchanged();
  }
});

test("malformed browser recording results preserve the accepted preview and allow a fresh retry", async () => {
  const transport = portableReplayWorkers();
  const h = await createNativeLabHarness({ createReplayWorker: transport.createWorker, withCanvas: true });
  h.openPanel();
  const picker = h.element("portable-review-file"), submit = h.element("portable-review-submit");
  picker.files = [new Blob([portablePackageBytes()])]; picker.emit("change");
  submit.emit("click");
  await waitFor(() => transport.workers.length === 1, "Start an initial valid review");
  transport.workers[0].reply(portableReview());
  await waitFor(() => h.reviews.length === 1 && !submit.disabled, "Retain an accepted original cut");
  const accepted = h.reviews[0].preview, caption = h.element("portable-review-caption").textContent;
  h.element("portable-review-tick").value = "42";
  h.element("portable-review-tick").emit("input");
  submit.emit("click");
  await waitFor(() => transport.workers.length === 2, "Request a replacement tick");
  const malformed = portableReview("42");
  malformed.frame.identity.sessionId = "7";
  transport.workers[1].reply(malformed);
  await waitFor(() => !submit.disabled, "A malformed reply releases the retry slot");
  assert.equal(transport.workers[1].terminationCount, 1);
  assert.equal(h.reviews.length, 1);
  assert.equal(h.element("portable-review-caption").textContent, caption);
  assert.match(h.element("portable-review-status").textContent, /Package review failed/);
  h.element("portable-review-open").emit("click");
  assert.equal(h.reviews.at(-1).preview, accepted, "The last accepted cut remains available after refusal");
  submit.emit("click");
  await waitFor(() => transport.workers.length === 3, "Retry the selected tick in a fresh worker");
  transport.workers[2].reply(portableReview("42", { pending: true }));
  await waitFor(() => h.reviews.length === 3, "The valid replacement must install after the preserved source");
  assert.equal(h.reviews.at(-1).preview.targetTick, "42");
  assert.equal(h.reviews.at(-1).source.targetDigest, null);
  assert.equal(h.requests.length, 0);
  h.assertLocalUnchanged();
});

test("browser portable replay transport failures terminate their worker and clear pending deadlines", async () => {
  for (const failure of ["error", "messageerror", "reported", "message", "post", "timeout"]) {
    const timers = new Map();
    let nextTimer = 0;
    const context = environment({
      setTimeout(callback, delay) { const id = ++nextTimer; timers.set(id, { callback, delay }); return id; },
      clearTimeout(id) { timers.delete(id); },
    });
    const { reviewPortableReplay, PORTABLE_REVIEW_TIMEOUT_MS } = await loadModule("web/lib/portable-replay.mjs", context);
    const transport = portableReplayWorkers();
    const pending = reviewPortableReplay(new Blob([portablePackageBytes()]), { createWorker() {
      const worker = transport.createWorker();
      if (failure === "post") worker.postMessage = () => { throw new Error("transfer failed"); };
      return worker;
    } });
    const refused = assert.rejects(pending,
      /worker failed|could not be read|unsupported recorded registry|invalid message|transfer failed|two-minute limit/);
    await waitFor(() => transport.workers.length === 1, "Create the transport to refuse: " + failure);
    const worker = transport.workers[0];
    if (failure === "error") {
      let prevented = false;
      worker.fail({ preventDefault() { prevented = true; } });
      assert.equal(prevented, true);
    }
    if (failure === "messageerror") worker.unreadable({});
    if (failure === "reported") worker.refuse("unsupported recorded registry");
    if (failure === "message") worker.deliver({ data: { type: "ready" } });
    if (failure === "timeout") {
      assert.equal(timers.size, 1);
      const deadline = [...timers.values()][0];
      assert.equal(deadline.delay, PORTABLE_REVIEW_TIMEOUT_MS);
      deadline.callback();
    }
    await refused;
    assert.equal(worker.terminationCount, 1, failure);
    assert.equal(worker.onmessage, null);
    assert.equal(worker.onerror, null);
    assert.equal(worker.onmessageerror, null);
    assert.equal(timers.size, 0, "Every completion path must release the deadline: " + failure);
    if (worker.deliver) worker.reply(portableReview());
    assert.equal(worker.terminationCount, 1, "Late replies cannot settle or terminate twice");
  }
  const { reviewPortableReplay } = await loadModule("web/lib/portable-replay.mjs", environment());
  const file = new Blob([portablePackageBytes()]);
  await assert.rejects(reviewPortableReplay(file, { createWorker() { throw new Error("worker startup refused"); } }), /startup refused/);
  const cancellation = new AbortController();
  cancellation.abort();
  await assert.rejects(reviewPortableReplay(file, { signal: cancellation.signal,
    createWorker() { assert.fail("Already-cancelled work must never create a worker"); } }), { name: "AbortError" });
});

test("browser replay provenance distinguishes the full endpoint proof from computed and pending target digests", async () => {
  const { validatePortableReplayReview } = await loadModule("web/lib/portable-replay.mjs", environment());
  const h = await createReplayHarness();
  const packageSha256 = nativeHash(portablePackageBytes());
  for (const [target, pending] of [["10", false], ["42", false], ["42", true], ["50", false]]) {
    const result = validatePortableReplayReview(portableReview(target, { pending }), target);
    h.api.openNativeReview(result.preview, { ...result, reconstruction: "browser", packageSha256,
      endpoint: null, helperSessionId: null });
    const provenance = nativeText(h.nativeStrip);
    for (const text of ["Reconstructed in this browser", packageSha256, NATIVE_SESSION,
      "at tick 10", "source world digest " + "b".repeat(16), "Target tick " + target, "50", "e".repeat(16)]) {
      assert.ok(provenance.includes(text), "Browser provenance must disclose " + text);
    }
    assert.doesNotMatch(provenance, /Reconstruction host|helper|host does not provide/);
    if (pending) {
      assert.match(provenance, /queued recorded inputs and has no separate quiescent world digest/);
      assert.doesNotMatch(provenance, /Target world digest/);
    } else assert.ok(provenance.includes("Target world digest " + result.targetDigest));
    if (target === "10") {
      assert.equal(result.preview.verification.kind, "saved_cut");
      assert.match(provenance, /browser verified the recording through tick 50/);
    } else assert.equal(result.preview.verification.kind, "captured_interval");
    const frame = h.api.current;
    h.api.presented(frame);
    assert.equal(h.nativeStrip.attributes["aria-busy"], "false");
  }
  assert.equal(h.api.exit(), true);
  assert.equal(h.api.current, undefined);
  assert.deepEqual(h.localSeeks, []);
  assert.deepEqual(h.localCloses, []);
});

test("a detached recording seeks through a different helper while retaining the recorded source", async () => {
  let h;
  h = await createNativeLabHarness({ withCanvas: true, onReview(preview) {
    if (preview) h.api.enable(false);
  } });
  const helper = "88";
  await h.connect(helper);
  h.select("portable-review-engine", "native");
  const picker = h.element("portable-review-file"), tick = h.element("portable-review-tick");
  const submit = h.element("portable-review-submit"), status = h.element("portable-review-status");
  const file = new Blob(['{"recorded_command":18446744073709551615}']);
  const checksum = createHash("sha256").update(await file.text()).digest("hex");
  const calls = [];
  let wrongDigest = false, defer = false, finish;
  h.route(async (request) => {
    if (!request.url.pathname.endsWith("/api/v1/replay/package")) return;
    calls.push(request);
    assert.equal(request.options.method, "POST");
    assert.equal(request.options.headers["X-ScriptBots-Session"], helper);
    assert.equal(request.options.redirect, "error");
    assert.equal(request.options.body, file, "reconstruction must preserve exact package bytes");
    const targetTick = request.url.searchParams.get("target_tick") ?? "10";
    const preview = nativePreview(h.fixture.checkpoint, { sessionId: NATIVE_SESSION, targetTick });
    const observation = await nativePreviewResponse(h, preview).json();
    const response = h.json({ schema: "scriptbots.detached-replay.v1", packageSha256: wrongDigest ? "0".repeat(64) : checksum,
      verifiedThroughTick: "50", capturedCurrentDigest: "e".repeat(16), observation });
    if (defer) return new Promise((resolve) => { finish = () => resolve(response); });
    return response;
  });
  picker.files = [file];
  picker.emit("change");
  assert.equal(calls.length, 0, "selecting a local file alone cannot upload it");
  assert.match(h.element("portable-review-helper").textContent, /native\.example.*session 88/);
  submit.emit("click");
  await waitFor(() => h.reviews.length === 1, "the saved cut should open without knowing its tick");
  assert.equal(calls[0].url.searchParams.has("target_tick"), false);
  assert.equal(h.reviews[0].preview.targetTick, "10");
  assert.equal(h.reviews[0].preview.sourceSessionId, NATIVE_SESSION);
  assert.equal(h.reviews[0].source.helperSessionId, helper);
  assert.equal(h.reviews[0].source.packageSha256, checksum);
  assert.match(status.textContent, /ticks 10–50/);
  h.api.enable(true);
  tick.value = "12"; tick.emit("input");
  submit.emit("click");
  await waitFor(() => h.reviews.length === 2, "seek should install the exact selected tick from the recording");
  assert.equal(h.reviews[1].preview.frame.identity.tick, "12");
  assert.equal(calls[1].url.searchParams.get("target_tick"), "12");
  h.api.enable(true);
  wrongDigest = true;
  submit.emit("click");
  await waitFor(() => status.textContent.includes("does not identify the selected replay file"), "refuse an unbound response");
  assert.equal(h.reviews.length, 2);
  wrongDigest = false;
  defer = true;
  submit.emit("click");
  await waitFor(() => finish, "a historical seek must be cancellable");
  h.api.disconnect();
  assert.equal(calls.at(-1).options.signal.aborted, true);
  finish();
  await flush();
  assert.equal(h.reviews.length, 2, "a stale helper cannot replace the World view");
  h.assertLocalUnchanged();
});

test("portable native replay downloads keep exact scientific bytes and refuse a replacement source", async () => {
  const h = await createNativeLabHarness();
  await h.connect();
  const checkpoint = h.fixture.checkpoint;
  h.select("lab-checkpoint-select", checkpoint.checkpoint_id);
  const button = h.element("lab-replay-package");
  const envelope = { schema: "scriptbots.portable-replay.v1", checksum_blake3: "f".repeat(64),
    payload: { source_session_id: NATIVE_SESSION, checkpoint, scientific_commands: [] } };
  const text = JSON.stringify(envelope, null, 2).replace('"scientific_commands": []',
    '"scientific_commands": [{"command_id":18446744073709551615}]') + "\n";
  const originalBytes = new TextEncoder().encode("\uFEFF" + text);
  let read, finish, response = originalBytes, status = 200;
  h.route((request) => {
    if (!request.url.pathname.endsWith("/replay-package")) return;
    read = request;
    return response === null
      ? new Promise((resolve) => { finish = resolve; })
      : new Response(response, { status, headers: { "Content-Type": "application/json" } });
  });
  button.emit("click");
  await waitFor(() => h.downloads.length === 1, "Selected native package must download");
  assert.equal(read.url.searchParams.get("session_id"), NATIVE_SESSION);
  assert.equal(read.options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
  assert.equal(h.downloads[0].name, "scriptbots-" + checkpoint.checkpoint_id + ".sbreplay");
  assert.deepEqual(new Uint8Array(await h.downloads[0].file.arrayBuffer()), originalBytes);
  response = JSON.stringify({ ...envelope, payload: { ...envelope.payload, source_session_id: "999" } });
  button.emit("click");
  await waitFor(() => /differs from the selected checkpoint/.test(h.element("lab-notice").textContent),
    "Foreign replay package must be refused");
  status = 400;
  response = JSON.stringify({ error: "Recorded scientific inputs have a retention gap" });
  button.emit("click");
  await waitFor(() => /Recorded scientific inputs have a retention gap/.test(h.element("lab-notice").textContent),
    "The Lab must show the host’s replay refusal reason");
  status = 200;
  response = null;
  button.emit("click");
  await waitFor(() => !!finish, "Wait for the pending source-bound read");
  h.api.disconnect();
  assert.equal(read.options.signal.aborted, true);
  finish(new Response(text));
  await flush();
  assert.equal(h.downloads.length, 1);
  h.assertLocalUnchanged();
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

function nativeArchivePage(h, cursor = null) {
  const offset = cursor === null ? 0 : Number(cursor);
  return { schema: "scriptbots.checkpoint-archive.v1", session_id: NATIVE_SESSION,
    checkpoint: h.fixture.checkpoint, source_checksum: h.fixture.checkpoint.checksum_blake3,
    archive: { space_version: 1, quality_metric: "lifetime_intake",
      total_cells: "18446744073709551615", occupied_cells: 8 },
    availability: "available", population_headroom: 997,
    items: Array.from({ length: Math.min(6, 8 - offset) }, (_, index) => ({
      cell_id: String(9007199254740993n + BigInt(offset + index)),
      agent_uid: String(18446744073709551615n - BigInt(offset + index)),
      inserted_tick: "8", generation: 2, quality: 1.5 + index,
      brain_family: offset === 6 && index === 0 ? '<img src=x onerror="bad()">' : "test.archived-brain",
      genome_hash: (index % 2 ? "e" : "d").repeat(64),
    })), offset, next_cursor: offset === 0 ? "6" : null };
}

test("native inspected archive form pages exact saved evidence and retries its original admission after source eviction", async () => {
  const storage = nativeTabStorage();
  const first = await createNativeLabHarness({ tabStorage: storage });
  first.fixture.checkpoint.schema = "scriptbots.host-checkpoint.v1";
  first.route((request) => {
    if (request.options.method === "GET" && request.url.pathname.endsWith("/archive")) {
      return first.json(nativeArchivePage(first, request.url.searchParams.get("cursor")));
    }
    if (request.options.method === "POST" && request.url.pathname.endsWith("/branches/archive")) {
      return first.json({ message: "Original admission response unavailable" }, 503);
    }
  });
  await first.connect();
  first.select("lab-checkpoint-select", first.fixture.checkpoint.checkpoint_id);
  nativeDraft(first, "archive_elite", { "lab-branch-name": "inspected_original",
    "lab-branch-ticks": 8, "lab-treatment-delay": 7 });
  assert.equal(first.requests.filter(({ url }) => url.pathname.endsWith("/archive")).length, 0,
    "Opening the treatment does not read an archive or admit a study implicitly");
  assert.equal(first.element("lab-branch-launch").disabled, true);
  assert.equal(first.element("lab-archive-inspect").disabled, false);
  first.element("lab-archive-inspect").emit("click");
  await waitFor(() => !first.element("lab-archive-select").disabled,
    "Only a verified occupied saved page enables explicit selection");
  assert.match(first.element("lab-archive-detail").textContent, /8 occupied of 18446744073709551615/);
  assert.ok(first.element("lab-archive-detail").textContent.includes(first.fixture.checkpoint.checksum_blake3));
  first.select("lab-archive-select", "9007199254740993");
  assert.equal(first.element("lab-branch-launch").disabled, false);
  first.element("lab-archive-next").emit("click");
  await waitFor(() => !first.element("lab-archive-select").disabled
    && first.element("lab-archive-select").children.some((node) => node.value === "9007199254740999"),
    "The next page must contain the observed continuation's cells");
  assert.equal(first.element("lab-archive-select").value, "", "Paging clears the previously inspected selection");
  assert.equal(first.element("lab-branch-launch").disabled, true);
  const read = first.requests.filter(({ url }) => url.pathname.endsWith("/archive"));
  assert.equal(read.length, 2);
  assert.equal(read[1].url.searchParams.get("cursor"), "6");
  assert.equal(read[1].url.searchParams.get("session_id"), NATIVE_SESSION);
  first.select("lab-archive-select", "9007199254740999");
  const observedText = first.element("lab-archive-selection").textContent;
  assert.match(observedText, /UID 18446744073709551609/);
  assert.ok(observedText.includes('<img src=x onerror="bad()">'));
  assert.ok(observedText.includes("d".repeat(64)));
  assert.match(observedText, /fresh evaluator state/);
  assert.equal(first.element("lab-archive-selection").children.length, 0, "Untrusted labels stay inert text");
  const seed = first.element("lab-archive-placement-seed");
  seed.value = "18446744073709551616"; seed.emit("input");
  assert.equal(first.element("lab-branch-launch").disabled, true);
  assert.match(first.element("lab-archive-seed-error").textContent, /18446744073709551615/);
  seed.value = "18446744073709551615"; seed.emit("input");
  assert.equal(first.element("lab-branch-launch").disabled, false);
  first.element("lab-branch-form").emit("submit");
  await waitFor(() => !first.element("lab-branch-retry").disabled,
    "An unknown admission retains the complete original selection before another request");
  const original = nativePosts(first, "/branches/archive")[0];
  const body = JSON.parse(original.options.body);
  assert.deepEqual(body.checkpoint, first.fixture.checkpoint);
  assert.deepEqual(body.archive_selection, {
    cell_id: "9007199254740999", agent_uid: "18446744073709551609",
    genome_hash: "d".repeat(64), source_checksum: first.fixture.checkpoint.checksum_blake3,
    placement_seed: "18446744073709551615",
  });
  assert.equal(body.session_id, NATIVE_SESSION);
  assert.equal(body.branch_name, "inspected_original");
  assert.equal(body.ticks, 8);
  assert.equal(Object.hasOwn(body, "intervention"), false);
  assert.equal(Object.hasOwn(body, "intervention_delay_ticks"), false, "The inspected selection is always immediate");
  assert.match(first.element("lab-branch-detail").textContent, /Requested comparison/);
  first.api.disconnect();

  const reloaded = await createNativeLabHarness({ tabStorage: storage });
  reloaded.route((request) => {
    if (request.options.method === "GET" && request.url.pathname.endsWith("/checkpoints")) {
      return reloaded.json({ ...reloaded.page([]), retention: {
        max_count: 128, max_bytes: 64 * 1024 * 1024, file_count: 0, file_bytes: 0 } });
    }
    if (request.options.method === "POST" && request.url.pathname.endsWith("/branches/archive")) {
      const retried = JSON.parse(request.options.body);
      return reloaded.json({ branch_id: "branch-archive-original", checkpoint_id: retried.checkpoint.checkpoint_id,
        branch_name: retried.branch_name, status: "running", source_tick: retried.checkpoint.tick,
        target_tick: retried.checkpoint.tick + retried.ticks, world_digest_v1: retried.checkpoint.world_digest_v1 });
    }
  });
  await reloaded.connect();
  await waitFor(() => !reloaded.element("lab-branch-retry").disabled,
    "Same-owner reload preserves exact retry even when the saved source left the catalog");
  assert.equal(reloaded.element("lab-checkpoint-select").value, "");
  assert.equal(nativePosts(reloaded).length, 0, "Recovery requires an explicit retry");
  nativeDraft(reloaded, "drought", { "lab-branch-name": "edited", "lab-branch-ticks": "" });
  reloaded.element("lab-branch-retry").emit("click");
  await waitFor(() => !reloaded.element("lab-branch-cancel").disabled, "The retained admission receives its observed status");
  assert.equal(nativePosts(reloaded)[0].options.body, original.options.body);
  assert.equal(reloaded.requests.filter(({ url, options }) => options.method === "GET"
    && /checkpoints\/[^/]+\/archive$/.test(url.pathname)).length, 0,
    "Retry uses original evidence and does not depend on re-reading an evicted source");
  assert.equal(storage.length, 0);
  assert.ok(reloaded.element("lab-branch-detail").textContent.includes("18446744073709551615"));
  first.assertLocalUnchanged();
  reloaded.assertLocalUnchanged();
  reloaded.api.disconnect();
});

test("native inspected archive exposes unavailable source evidence without allowing an injection", async () => {
  const h = await createNativeLabHarness();
  let observed = { ...nativeArchivePage(h), archive: null, availability: "raw_checkpoint", items: [], next_cursor: null };
  h.route((request) => request.options.method === "GET" && request.url.pathname.endsWith("/archive")
    ? h.json(observed) : undefined);
  await h.connect();
  h.select("lab-checkpoint-select", h.fixture.checkpoint.checkpoint_id);
  nativeDraft(h, "archive_elite");
  h.element("lab-archive-inspect").emit("click");
  await waitFor(() => /standalone checkpoint/.test(h.element("lab-archive-detail").textContent),
    "Raw scientific checkpoints explain the absent archive capability");
  assert.equal(h.element("lab-archive-select").disabled, true);
  assert.equal(h.element("lab-branch-launch").disabled, true);
  h.fixture.checkpoint = { ...h.fixture.checkpoint, schema: "scriptbots.host-checkpoint.v1",
    checkpoint_id: "ckpt-full-population", agent_count: 1000, byte_size: 4096 };
  h.element("lab-checkpoint-refresh").emit("click");
  await waitFor(() => h.element("lab-checkpoint-select").children.some((node) => node.value === "ckpt-full-population"),
    "The replacement saved source must come from an explicit catalog refresh");
  h.select("lab-checkpoint-select", "ckpt-full-population");
  observed = { ...nativeArchivePage(h), availability: "population_limit", population_headroom: 0 };
  h.element("lab-archive-inspect").emit("click");
  await waitFor(() => /no headroom/.test(h.element("lab-archive-detail").textContent),
    "A complete source still requires actual one-agent population headroom");
  assert.ok(h.element("lab-archive-select").children.some((node) => node.value === "9007199254740993"),
    "Full saved populations can still expose read-only occupied cells");
  assert.equal(h.element("lab-archive-select").disabled, true);
  assert.equal(h.element("lab-branch-launch").disabled, true);
  h.element("lab-branch-form").emit("submit");
  assert.equal(nativePosts(h).length, 0);
  assert.equal(h.tabStorage.length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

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

const NATIVE_SEEDS = ["9007199254740993", "18446744073709551615"];

// Native responses use numeric JSON seed tokens. Ordinary JSON.stringify on
// decimal strings would bypass the actual wire contract or force unsafe rounding.
function nativeExperimentJson(value, status = 200) {
  const encode = (item, field = "") => {
    if (field === "seed" || field === "resampling_seed") {
      assert.match(String(item), /^(0|[1-9][0-9]*)$/);
      return String(item);
    }
    if (Array.isArray(item)) return "[" + item.map((entry) =>
      encode(entry, field === "seeds" || field === "matched_seeds" ? "seed" : "")).join(",") + "]";
    if (item !== null && typeof item === "object") return "{" + Object.entries(item)
      .map(([key, entry]) => JSON.stringify(key) + ":" + encode(entry, key)).join(",") + "}";
    return JSON.stringify(item);
  };
  return new Response(encode(value), { status, headers: { "Content-Type": "application/json" } });
}

// Explicit native service DTOs qualify wiring and validation, not scientific
// outcomes. Each arm/seed cell has its own identity and independent evidence.
function nativeExperimentStatus({ id = "native-cohort", state = "completed", generation = 1 } = {}) {
  const complete = state === "completed";
  const runs = ["baseline", "challenger"].flatMap((variant, arm) => NATIVE_SEEDS.map((seed, index) => {
    const started = complete || (arm === 0 && index === 0);
    return { run_id: `${id}-${variant}-seed${seed}`, variant_id: variant,
      brain_family: arm === 0 ? "mlp.baseline" : "dwraon.baseline", seed,
      state: complete ? "completed" : started ? "running" : "pending", total_ticks: complete ? 20 : 0, target_ticks: 20,
      checkpoint_progress: complete
        ? { state: "observed", tick: 20, checkpoint_digest: "b".repeat(64), source: "published" }
        : { state: "unavailable", reason: started ? "awaiting_publication" : "not_started" },
      final_digest: complete ? "b".repeat(16) : null,
      bundle_path: complete ? `/retained/${id}/${variant}-${seed}` : null, error_reason: null };
  }));
  return { schema_version: 2, generation, plan_digest: "a".repeat(64), experiment_id: id, status: state,
    total_runs: runs.length, completed_runs: complete ? runs.length : 0, failed_runs: 0,
    runs, error_reason: null, created_at_utc: "1794456000", updated_at_utc: "1794456010" };
}

function nativeExperimentCatalog(statuses) {
  return { items: statuses.map(({ experiment_id, status, total_runs, completed_runs, failed_runs,
    created_at_utc, updated_at_utc }) => ({ experiment_id, status, total_runs, completed_runs,
    failed_runs, created_at_utc, updated_at_utc })), total: statuses.length, limit: 12, offset: 0,
    next_cursor: null, has_more: false, execution_capacity: { max_run_slots: 64, reserved_run_slots: 0,
      max_grid_cells: 1048576, reserved_grid_cells: 0, reserved_batches: 0 } };
}

function nativeExperimentDraft(h) {
  for (const [id, value] of Object.entries({ "experiment-id": "native-cohort",
    "experiment-description": "Independent matched seed fixture", "experiment-seeds": NATIVE_SEEDS.join(", "),
    "experiment-ticks": "20", "experiment-concurrency": "2" })) h.element(id).value = value;
  h.element("experiment-challenger-schedule").value = JSON.stringify([
    { tick: 8, set: { food_growth_rate: 0.001 } }, { tick: 8, set: { food_growth_rate: 0.003 } },
  ]);
  h.element("experiment-seeds").emit("input");
}

async function nativeRetainedExperiment(h) {
  h.openExperiments();
  await waitFor(() => !h.element("experiment-select").disabled,
    "The nested public panel must load the canonical bounded experiment catalog");
  h.select("experiment-select", h.fixture.experiment.experiment_id);
  await waitFor(() => !h.element("experiment-refresh").disabled,
    "Selecting the retained experiment must read its source-bound status");
}

function nativeComparison(status, changes = {}) {
  return { experiment_id: status.experiment_id, plan_digest: status.plan_digest, status_generation: status.generation,
    baseline_variant: "baseline", challenger_variant: "challenger", metric: "alive_agents", endpoint_tick: 20,
    matched_seeds: [...NATIVE_SEEDS], mean_difference: -2, ci_95: [-5, 1], standardized_effect: -0.5,
    p_value: 0.5, adjusted_p_value: 0.5, significant: false, descriptive_only: false,
    underpowered_reason: "Very small cohort", undefined_effect_reason: null, ...changes };
}

function nativeFamilyComparison(status, spec) {
  return { schema_version: 1, experiment_id: status.experiment_id, baseline_variant: spec.baseline_variant,
    challenger_variants: [...spec.challenger_variants], metrics: [...spec.metrics], endpoint_tick: 20,
    matched_seeds: [...NATIVE_SEEDS], plan_digest: status.plan_digest, status_generation: status.generation,
    params: { alpha: 0.05, correction: "benjamini_hochberg", alternative: "two_sided", bootstrap_iterations: 2000,
      permutation_iterations: 4000, resampling_seed: "29779", recommended_pairs: 10 },
    inference: { p_value_procedure: "paired_sign_flip_exact", sign_assignments_evaluated: 4,
      confidence_interval_procedure: "percentile_bootstrap" },
    comparisons: spec.challenger_variants.flatMap((challenger_variant, arm) => spec.metrics.map((metric, index) =>
      nativeComparison(status, { baseline_variant: spec.baseline_variant, challenger_variant, metric,
        mean_difference: -2 + arm + index }))) };
}

function nativeExperimentBundle(h, alterManifest = () => {}) {
  const status = h.fixture.experiment, run = status.runs.find((row) => row.state === "completed");
  assert.ok(run, "The transport fixture must have an observed completed run");
  const artifacts = [], files = new Map();
  const add = (path, content) => {
    const bytes = typeof content === "string" ? new TextEncoder().encode(content) : content;
    const artifact = { artifact_id: "experiment-" + String(artifacts.length + 1).padStart(64, "0"),
      filename: path.split("/").at(-1), content_type: "application/octet-stream", byte_size: bytes.length,
      checksum_blake3: "b".repeat(64), checksum_sha256: nativeHash(bytes), created_at_utc: "1794456010",
      relative_path: `experiments/${status.experiment_id}/${run.run_id}/${path}` };
    artifacts.push(artifact);
    files.set(path, bytes);
    h.fixture.artifacts.set(artifact.artifact_id, artifact);
    h.fixture.contents.set(artifact.artifact_id, bytes);
  };
  add("exports/summary.csv", "123456789");
  add("evidence/run.json", '{"seed":18446744073709551615,"fixture":true}\n');
  add("checkpoints/final.checkpoint", Uint8Array.of(0, 255, 128, 7, 0));
  const manifest = { bundle_version: "scriptbots.run-bundle.v1", digests: { max_tick: run.total_ticks },
    artifacts: artifacts.map((artifact) => ({ relative_path: artifact.relative_path.split(run.run_id + "/")[1],
      blake3_hex: artifact.checksum_blake3, bytes_len: artifact.byte_size, artifact_type: "fixture" })) };
  alterManifest(manifest);
  add("bundle_manifest.json", JSON.stringify(manifest));
  return { files, inventory: { experiment_id: status.experiment_id, plan_digest: status.plan_digest,
    status_generation: status.generation, run: structuredClone(run), artifacts,
    total_bytes: artifacts.reduce((sum, artifact) => sum + artifact.byte_size, 0) } };
}

async function nativeZipEntries(blob) {
  const bytes = new Uint8Array(await blob.arrayBuffer()), view = new DataView(bytes.buffer), entries = new Map();
  let offset = 0;
  while (view.getUint32(offset, true) === 0x04034b50) {
    assert.equal(view.getUint16(offset + 8, true), 0, "Bundle transfer must preserve original stored bytes");
    const size = view.getUint32(offset + 18, true), names = view.getUint16(offset + 26, true);
    const path = new TextDecoder().decode(bytes.slice(offset + 30, offset + 30 + names));
    assert.equal(entries.has(path), false, "A portable bundle must not silently replace a duplicate path");
    entries.set(path, bytes.slice(offset + 30 + names, offset + 30 + names + size));
    if (path === "exports/summary.csv") assert.equal(view.getUint32(offset + 14, true), 0xcbf43926);
    offset += 30 + names + size;
  }
  assert.equal(view.getUint32(offset, true), 0x02014b50, "Stored members must have a ZIP central directory");
  assert.equal(view.getUint32(bytes.length - 22, true), 0x06054b50);
  assert.equal(view.getUint16(bytes.length - 12, true), entries.size);
  return entries;
}

test("public native experiments expose real offline arm sweep and portable plan editors without host commands", async () => {
  const h = await createNativeLabHarness();
  h.openPanel();
  h.openExperiments();
  const form = h.element("native-experiment-form");
  assert.equal(form.querySelectorAll("[data-experiment-arm]").length, 2);
  assert.equal(h.element("experiment-launch").disabled, true);
  nativeExperimentDraft(h);
  h.element("experiment-plan-save").emit("click");
  await waitFor(() => h.downloads.length === 1, "The actual plan editor must export the authored draft offline");
  const saved = h.downloads[0];
  assert.equal(saved.name, "scriptbots-experiment-plan.json");
  const content = await saved.file.text();
  assert.match(content, /"schema":"scriptbots.browser-experiment-plan.v1"/);
  assert.match(content, /"seeds":\[9007199254740993,18446744073709551615\]/);
  assert.doesNotMatch(content, /idempotency_key|source_session_id|checkpoint_progress/);
  h.element("experiment-sweep-values").value = "0.001, 0.003, 0.01";
  h.element("experiment-sweep-preview").emit("click");
  assert.match(h.element("experiment-sweep-status").textContent, /3 arms × 2 seeds = 6 planned runs/);
  h.element("experiment-sweep-apply").emit("click");
  const cards = form.querySelectorAll("[data-experiment-arm]");
  assert.equal(cards.length, 3);
  assert.deepEqual(cards.map((card) => JSON.parse(card.querySelector('[data-experiment-field="config"]').value).food_growth_rate),
    [0.001, 0.003, 0.01], "The expanded sweep must have three distinct scientific inputs");
  h.element("experiment-sweep-undo").emit("click");
  assert.equal(form.querySelectorAll("[data-experiment-arm]").length, 2);
  h.element("experiment-description").value = "Keep this draft until explicit replacement";
  h.element("experiment-description").emit("input");
  h.element("experiment-plan-file").files = [saved.file];
  h.element("experiment-plan-file").emit("change");
  await waitFor(() => !h.element("experiment-plan-review").hidden, "The actual bounded plan parser must review imported bytes");
  assert.equal(h.element("experiment-description").value, "Keep this draft until explicit replacement");
  assert.match(nativeText(h.element("experiment-plan-review")), /9007199254740993, 18446744073709551615/);
  h.element("experiment-plan-apply").emit("click");
  assert.equal(h.element("experiment-description").value, "Independent matched seed fixture");
  const restored = form.querySelectorAll("[data-experiment-arm]")[1].querySelector('[data-experiment-field="schedule"]');
  assert.deepEqual(JSON.parse(restored.value), [
    { tick: 8, set: { food_growth_rate: 0.001 } }, { tick: 8, set: { food_growth_rate: 0.003 } },
  ], "Portable plan application must preserve the order of tied scientific changes");
  assert.equal(h.requests.length, 0);
  assert.equal(h.sockets.length, 0);
  assert.equal(h.wasmLoads(), 0);
  assert.equal(h.tabStorage.length, 0, "Authoring must not acquire an experiment admission identity");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public native experiment admissions preserve exact u64 seeds and the original request across reload recovery", async () => {
  const storage = nativeTabStorage(), first = await createNativeLabHarness({ tabStorage: storage });
  first.route((request) => request.options.method === "POST" && request.url.pathname.endsWith("/experiments")
    ? first.json({ error: "Response lost after possible admission" }, 503) : undefined);
  const socket = await first.connect();
  assert.equal(first.requests.some(({ url }) => url.pathname.includes("/experiments")), false,
    "The nested experiment panel must remain inactive until opened");
  first.openExperiments();
  await waitFor(() => !first.element("experiment-launch").disabled, "A consumed host frame must enable experiment submission");
  nativeExperimentDraft(first);
  first.element("native-experiment-form").emit("submit");
  await waitFor(() => !first.element("experiment-retry").disabled, "Lost admission must retain one explicit exact retry");
  assert.equal(nativePosts(first).length, 1, "Native admission must reach HTTP. Notice: "
    + first.element("experiment-notice").textContent + "; form: " + first.element("experiment-form-error").textContent
    + "; structuredClone preserves the VM object realm: "
    + runInContext("Object.getPrototypeOf(structuredClone({})) === Object.prototype", first.context));
  const original = nativePosts(first)[0];
  assert.match(original.options.body, /"seeds":\[9007199254740993,18446744073709551615\]/);
  const inputs = JSON.parse(original.options.body);
  assert.deepEqual(inputs.variants.map((arm) => arm.variant_id), ["baseline", "challenger"]);
  assert.deepEqual(inputs.variants[1].interventions, [
    { tick: 8, set: { food_growth_rate: 0.001 } }, { tick: 8, set: { food_growth_rate: 0.003 } },
  ]);
  assert.equal(original.options.headers["X-ScriptBots-Session"], NATIVE_SESSION);
  assert.equal(original.options.credentials, "omit");
  assert.equal(storage.length, 1);
  assert.equal(first.element("experiment-launch").disabled, true);
  assert.ok(socket.sent.every((row) => ["subscribe", "stream_ack"].includes(row.command)));
  first.assertLocalUnchanged();
  first.api.disconnect();

  const replacement = await createNativeLabHarness({ tabStorage: storage });
  await replacement.connect("19");
  replacement.openExperiments();
  await waitFor(() => !replacement.element("experiment-recovery-select").disabled
    && replacement.element("experiment-recovery-select").children.some((row) => row.textContent.includes(NATIVE_SESSION)),
  "The replacement must enable inspection of the earlier owner's reference after its catalog read");
  const reference = replacement.element("experiment-recovery-select").children.find((row) => row.textContent.includes(NATIVE_SESSION));
  replacement.select("experiment-recovery-select", reference.value);
  assert.match(replacement.element("experiment-recovery-detail").textContent, /replacement owner cannot receive this original request/);
  assert.ok(replacement.element("experiment-recovery-request").textContent.includes(inputs.idempotency_key));
  assert.match(replacement.element("experiment-recovery-request").textContent, /9007199254740993, 18446744073709551615/);
  assert.equal(replacement.element("experiment-retry").disabled, true);
  replacement.element("experiment-retry").emit("click");
  assert.equal(nativePosts(replacement).length, 0, "Recovery inspection cannot rebind an original to a replacement owner");
  assert.equal(storage.length, 1);
  replacement.assertLocalUnchanged();
  replacement.api.disconnect();

  const second = await createNativeLabHarness({ tabStorage: storage });
  second.route((request) => request.options.method === "POST" && request.url.pathname.endsWith("/experiments")
    ? nativeExperimentJson(nativeExperimentStatus({ state: "running" })) : undefined);
  await second.connect();
  second.openExperiments();
  await waitFor(() => !second.element("experiment-retry").disabled, "Reload must recover the original same-owner request");
  assert.equal(nativePosts(second).length, 0, "Reload and reconnection must never automatically replay uncertain mutations");
  second.element("experiment-seeds").value = "invalid edited draft";
  second.element("experiment-challenger-schedule").value = "not JSON";
  second.element("experiment-retry").emit("click");
  await waitFor(() => /native-cohort · running/.test(second.element("experiment-status").textContent),
    "Explicit retry must accept only the immutable request's matching matrix");
  assert.equal(nativePosts(second).length, 1);
  assert.equal(nativePosts(second)[0].options.body, original.options.body);
  assert.equal(storage.length, 0, "Only observed matching admission retires the retained original");
  assert.match(nativeText(second.element("experiment-runs")), /9007199254740993/);
  assert.match(nativeText(second.element("experiment-runs")), /18446744073709551615/);
  second.element("experiment-export").emit("click");
  await waitFor(() => second.downloads.length === 1, "An admitted experiment must export its observed request and status");
  const observation = JSON.parse(await second.downloads[0].file.text());
  assert.equal(observation.schema, "scriptbots.browser-experiment-observation.v1");
  assert.equal(observation.source_session_id, NATIVE_SESSION);
  assert.equal(observation.request_json, original.options.body);
  assert.deepEqual(observation.status.runs.map((run) => run.seed), [...NATIVE_SEEDS, ...NATIVE_SEEDS]);
  second.assertLocalUnchanged();
  second.api.disconnect();
});

test("public native experiment reports validate complete matched cohorts and export observed pair and family results", async () => {
  const h = await createNativeLabHarness();
  let invalidPair = false, invalidFamily = false;
  h.route((request) => {
    if (request.url.pathname.endsWith("/compare")) return nativeExperimentJson(nativeComparison(h.fixture.experiment,
      invalidPair ? { matched_seeds: [NATIVE_SEEDS[0]] } : {}));
    if (request.url.pathname.endsWith("/compare-family")) {
      const family = nativeFamilyComparison(h.fixture.experiment, JSON.parse(request.options.body));
      if (invalidFamily) family.status_generation += 1;
      return nativeExperimentJson(family);
    }
  });
  await h.connect();
  await nativeRetainedExperiment(h);
  assert.match(h.element("experiment-status").textContent, /native-cohort · completed · 4\/4 complete/);
  assert.match(h.element("experiment-capacity").textContent, /0\/64 run slots/);
  assert.equal(h.element("experiment-runs").children.length, 4);
  assert.equal(h.element("experiment-compare-baseline").value, "baseline");
  assert.equal(h.element("experiment-compare-challenger").value, "challenger");
  h.element("experiment-compare").emit("click");
  await waitFor(() => !h.element("experiment-comparison").hidden, "The actual paired report validator must accept the observed cohort");
  assert.deepEqual(JSON.parse(nativePosts(h, "/compare")[0].options.body),
    { baseline_variant: "baseline", challenger_variant: "challenger", metric: "alive_agents" });
  assert.match(nativeText(h.element("experiment-comparison")), /Mean paired difference: -2/);
  assert.match(nativeText(h.element("experiment-comparison")), /2 matched seed pairs/);
  assert.match(nativeText(h.element("experiment-comparison")), /Very small cohort/);
  h.element("experiment-compare-family").emit("click");
  await waitFor(() => !h.element("experiment-comparison-family").hidden,
    "The actual whole-experiment validator must accept one complete correction family");
  const familyRequest = JSON.parse(nativePosts(h, "/compare-family")[0].options.body);
  assert.deepEqual(familyRequest, { baseline_variant: "baseline", challenger_variants: ["challenger"],
    metrics: ["alive_agents", "total_food"] });
  const familyPanel = h.element("experiment-comparison-family");
  assert.match(nativeText(familyPanel), /Benjamini–Hochberg correction across all 2 comparisons/);
  const familyTable = familyPanel.children.find((node) => node.className === "experiment-family-table").children[0];
  assert.deepEqual(familyTable.children[1].children.map((row) => row.children.slice(0, 3).map((cell) => cell.textContent)),
    [["challenger", "alive_agents", "-2"], ["challenger", "total_food", "-1"]],
    "The report matrix must retain the distinct observed endpoint effects");
  const observedFamily = nativeText(familyPanel);
  invalidFamily = true;
  h.element("experiment-compare-family").emit("click");
  await waitFor(() => /family comparison unavailable/i.test(h.element("experiment-notice").textContent),
    "A report from another status generation must be visibly refused");
  assert.equal(nativeText(familyPanel), observedFamily, "A refused new report must preserve the previous verified observation");
  h.element("experiment-export").emit("click");
  await waitFor(() => h.downloads.length === 1, "The observation export must contain both validated reports");
  const observation = JSON.parse(await h.downloads[0].file.text());
  assert.equal(observation.source_session_id, NATIVE_SESSION);
  assert.equal(observation.request_json, null, "A retained catalog record must not fabricate its original authored plan");
  assert.equal(observation.comparison.mean_difference, -2);
  assert.deepEqual(observation.comparison.matched_seeds, NATIVE_SEEDS);
  assert.equal(observation.comparison_family.status_generation, h.fixture.experiment.generation);
  assert.deepEqual(observation.comparison_family.comparisons.map((row) => row.mean_difference), [-2, -1]);
  invalidPair = true;
  h.element("experiment-compare").emit("click");
  await waitFor(() => /Comparison unavailable/.test(h.element("experiment-notice").textContent),
    "A single-seed substitute must not be accepted as the selected two-seed cohort");
  assert.equal(h.element("experiment-comparison").hidden, true);
  assert.equal(nativeText(familyPanel), observedFamily);
  assert.ok(h.requests.every(({ options }) => options.headers["X-ScriptBots-Session"] === NATIVE_SESSION));
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public native experiments download original run files and ZIPs only after byte and manifest verification", async () => {
  const h = await createNativeLabHarness();
  let bundle = nativeExperimentBundle(h);
  h.route((request) => request.url.pathname.includes("/runs/") && request.url.pathname.endsWith("/artifacts")
    ? nativeExperimentJson(bundle.inventory) : undefined);
  await h.connect();
  await nativeRetainedExperiment(h);
  h.element("experiment-artifacts-load").emit("click");
  await waitFor(() => !h.element("experiment-bundle-download").disabled,
    "A completed run must load its entire validated inventory before download");
  assert.match(h.element("experiment-artifact-summary").textContent, /4 verified host files/);
  h.element("experiment-artifact-download").emit("click");
  await waitFor(() => h.downloads.length === 1, "The selected individual manifest must pass actual HTTP SHA-256 verification");
  assert.equal(h.downloads[0].name, "bundle_manifest.json");
  assert.deepEqual(new Uint8Array(await h.downloads[0].file.arrayBuffer()), bundle.files.get("bundle_manifest.json"));
  h.element("experiment-bundle-download").emit("click");
  await waitFor(() => h.downloads.length === 2, "A complete verified bundle must produce one portable ZIP");
  assert.equal(h.downloads[1].name, bundle.inventory.run.run_id + ".zip");
  assert.equal(h.downloads[1].file.type, "application/zip");
  const entries = await nativeZipEntries(h.downloads[1].file);
  assert.deepEqual([...entries.keys()], [...bundle.files.keys()]);
  for (const [path, bytes] of bundle.files) assert.deepEqual(entries.get(path), bytes, path + " must preserve its exact host bytes");
  assert.match(new TextDecoder().decode(entries.get("evidence/run.json")), /18446744073709551615/);

  const firstArtifact = bundle.inventory.artifacts[0];
  h.fixture.contents.set(firstArtifact.artifact_id, new TextEncoder().encode("987654321"));
  h.element("experiment-bundle-download").emit("click");
  await waitFor(() => /Run download unavailable/.test(h.element("experiment-download-status").textContent),
    "An equal-length artifact substitution must fail the actual SHA-256 check");
  assert.match(h.element("experiment-download-status").textContent, /SHA-256|checksum/i);
  assert.equal(h.downloads.length, 2);

  bundle = nativeExperimentBundle(h, (manifest) => { manifest.artifacts.pop(); });
  h.element("experiment-artifacts-load").emit("click");
  await waitFor(() => !h.element("experiment-bundle-download").disabled, "A new inventory read must bind the changed manifest checksum");
  h.element("experiment-bundle-download").emit("click");
  await waitFor(() => /manifest does not match/.test(h.element("experiment-download-status").textContent),
    "Even checksum-valid bytes must be refused when the manifest omits a verified member");
  assert.equal(h.downloads.length, 2, "No partial or semantically mismatched bundle may become a browser download");
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("native experiment disconnect aborts a pending bundle and rejects all late source bytes", async () => {
  const h = await createNativeLabHarness();
  const bundle = nativeExperimentBundle(h);
  let release, waiting = null, delivered = false;
  const paused = new Promise((resolve) => { release = resolve; });
  h.route(async (request) => {
    if (request.url.pathname.includes("/runs/") && request.url.pathname.endsWith("/artifacts")) {
      return nativeExperimentJson(bundle.inventory);
    }
    if (request.url.pathname.includes("/artifacts/experiment-") && request.url.pathname.endsWith("/download")) {
      waiting = request;
      await paused;
      delivered = true;
      return h.defaultResponse(request);
    }
  });
  await h.connect();
  await nativeRetainedExperiment(h);
  h.element("experiment-artifacts-load").emit("click");
  await waitFor(() => !h.element("experiment-bundle-download").disabled, "The completed source inventory must be observed");
  h.element("experiment-bundle-download").emit("click");
  await waitFor(() => waiting !== null, "The actual remote client must be awaiting the first run file");
  const runRequests = h.requests.filter(({ url }) => url.pathname.includes("/artifacts/experiment-")).length;
  h.api.disconnect();
  assert.equal(waiting.options.signal.aborted, true);
  assert.equal(h.element("experiment-bundle-download").disabled, true);
  release();
  await waitFor(() => delivered, "The fixture must deliver the late body after cancellation");
  await flush();
  assert.equal(h.downloads.length, 0);
  assert.equal(h.requests.filter(({ url }) => url.pathname.includes("/artifacts/experiment-")).length, runRequests,
    "Cancellation must stop before fetching any further bundle members");
  assert.equal(h.element("experiment-export").disabled, true, "Disconnected source observations must not survive as the current host");
  assert.equal(h.element("experiment-comparison").hidden, true);
  h.assertLocalUnchanged();
});

test("native experiment cancellation resume and failed-run retry require observed source-bound lifecycle generations", async () => {
  const h = await createNativeLabHarness();
  h.fixture.experiment = nativeExperimentStatus({ state: "running" });
  let completeCancel, completeResume;
  h.route((request) => {
    if (request.options.method !== "POST") return;
    if (request.url.pathname.endsWith("/cancel")) return new Promise((resolve) => {
      completeCancel = () => resolve(nativeExperimentJson(nativeExperimentStatus({ state: "cancelling", generation: 2 })));
    });
    if (request.url.pathname.endsWith("/resume")) return new Promise((resolve) => {
      completeResume = () => resolve(nativeExperimentJson(nativeExperimentStatus({ state: "running", generation: 4 })));
    });
    if (request.url.pathname.endsWith("/retry-failed")) return h.json({ error: "Retry receipt unavailable" }, 503);
  });
  await h.connect();
  await nativeRetainedExperiment(h);
  assert.equal(h.element("experiment-cancel").disabled, false);
  h.element("experiment-cancel").emit("click");
  await waitFor(() => completeCancel !== undefined, "Cancellation must reach the selected experiment's actual endpoint");
  assert.match(h.element("experiment-status").textContent, /native-cohort · running/);
  completeCancel();
  await waitFor(() => /native-cohort · cancelling/.test(h.element("experiment-status").textContent),
    "A cancellation request cannot claim that host workers have already stopped");
  assert.equal(h.element("experiment-resume").disabled, true);
  h.fixture.experiment = nativeExperimentStatus({ state: "cancelled", generation: 3 });
  h.element("experiment-refresh").emit("click");
  await waitFor(() => !h.element("experiment-resume").disabled, "Only an observed stopped lifecycle may enable resume");
  h.element("experiment-resume").emit("click");
  await waitFor(() => completeResume !== undefined, "Resume must reach the selected experiment's actual endpoint");
  assert.match(h.element("experiment-status").textContent, /native-cohort · cancelled/);
  completeResume();
  await waitFor(() => /generation 4/.test(h.element("experiment-status").textContent), "Resume must observe the newer running generation");

  const failed = nativeExperimentStatus({ generation: 9 });
  failed.status = "failed";
  failed.completed_runs = 3;
  failed.failed_runs = 1;
  const failedRun = failed.runs[0];
  failedRun.state = "failed";
  failedRun.total_ticks = 0;
  failedRun.final_digest = null;
  failedRun.bundle_path = null;
  failedRun.error_reason = "checkpoint publication failed";
  failedRun.checkpoint_progress = {
    state: "observed", tick: 5, checkpoint_digest: "b".repeat(64), source: "published",
  };
  h.fixture.experiment = failed;
  h.element("experiment-refresh").emit("click");
  await waitFor(() => !h.element("experiment-retry-failed").disabled, "The reported failed run must have its own explicit retry action");
  assert.match(nativeText(h.element("experiment-runs")), /checkpoint publication failed/);
  assert.equal(h.element("experiment-resume").disabled, true);
  h.element("experiment-retry-failed").emit("click");
  await waitFor(() => /Failed-run retry outcome unconfirmed/.test(h.element("experiment-notice").textContent),
    "A missing retry receipt cannot erase the observed failed attempt");
  assert.deepEqual(JSON.parse(nativePosts(h, "/retry-failed")[0].options.body), { expected_generation: 9 });
  assert.equal(h.element("experiment-retry-failed").disabled, true);
  h.element("experiment-retry-failed").emit("click");
  assert.equal(nativePosts(h, "/retry-failed").length, 1, "An uncertain failed-run retry must require another status observation");
  assert.match(h.element("experiment-status").textContent, /3\/4 complete · 1 failed · generation 9/);

  const resumed = structuredClone(failed);
  resumed.status = "running";
  resumed.generation = 10;
  resumed.failed_runs = 0;
  resumed.runs[0].state = "running";
  resumed.runs[0].error_reason = null;
  h.fixture.experiment = resumed;
  h.element("experiment-refresh").emit("click");
  await waitFor(() => /3\/4 complete · 0 failed · generation 10/.test(h.element("experiment-status").textContent),
    "A later verified observation may resolve the original retry without another POST");
  assert.equal(nativePosts(h, "/retry-failed").length, 1);
  h.element("experiment-export").emit("click");
  await waitFor(() => h.downloads.length === 1, "The resumed observation must retain completed peer evidence");
  const observation = JSON.parse(await h.downloads[0].file.text());
  assert.deepEqual(observation.status.runs.slice(1), failed.runs.slice(1));
  assert.ok(nativePosts(h).every(({ options, url }) => options.headers["X-ScriptBots-Session"] === NATIVE_SESSION
    && url.pathname.startsWith("/lab/api/v1/experiments/native-cohort/")));
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("hiding a pending native connection cancels experiment plan reads and blocks stale offline export authority", async () => {
  let releaseDecoder, releaseRead, reading = false, delivered = false;
  const wasmReady = new Promise((resolve) => { releaseDecoder = resolve; });
  const readReady = new Promise((resolve) => { releaseRead = resolve; });
  const h = await createNativeLabHarness({ wasmReady });
  h.openPanel();
  h.openExperiments();
  nativeExperimentDraft(h);
  h.element("experiment-plan-save").emit("click");
  await waitFor(() => h.downloads.length === 1, "Prepare an actual portable plan before the asynchronous read");
  const plan = h.downloads[0].file;
  h.element("experiment-description").value = "Unsubmitted edits must survive hiding";
  h.element("experiment-description").emit("input");
  h.element("native-connect").emit("click");
  await waitFor(() => h.wasmLoads() === 1, "The explicit connection must still be waiting for decoder initialization");
  class DelayedPlan extends Blob {
    async arrayBuffer() {
      reading = true;
      await readReady;
      try { return await super.arrayBuffer(); }
      finally { delivered = true; }
    }
  }
  h.element("experiment-plan-file").files = [new DelayedPlan([plan])];
  h.element("experiment-plan-file").emit("change");
  await waitFor(() => reading, "The canonical plan editor must be waiting for actual file bytes");
  assert.equal(h.element("experiment-plan-cancel").disabled, false, "The plan read must remain pending until hiding cancels it");
  h.api.enable(false);
  assert.equal(h.element("experiment-plan-cancel").disabled, true);
  assert.match(h.element("experiment-plan-status").textContent, /File read cancelled/);
  h.element("experiment-plan-save").emit("click");
  await waitFor(() => /Plan export unavailable/.test(h.element("experiment-plan-status").textContent),
    "Hidden outer controls must remove even the nested editor's offline export authority");
  releaseRead();
  releaseDecoder();
  await waitFor(() => delivered, "The obsolete file must actually return after its read was cancelled");
  await flush();
  assert.equal(h.element("experiment-plan-review").hidden, true);
  assert.equal(h.element("experiment-description").value, "Unsubmitted edits must survive hiding");
  assert.equal(h.downloads.length, 1);
  assert.equal(h.sockets.length, 0);
  assert.equal(h.requests.length, 0);
  h.assertLocalUnchanged();
  h.api.disconnect();
});

test("public native population evidence downloads and reopens both windows while disconnected", async () => {
  const h = await createNativeLabHarness();
  h.route(({ url }) => {
    if (url.pathname !== "/lab/api/narrative/population") return;
    const page = historyPopulation(url.searchParams.get("through_tick"));
    page.island_id = Number(url.searchParams.get("island_id"));
    if (page.island_id === 8) page.ticks.at(-1).agent_count = "9007199254740994";
    return h.json(page);
  });
  await h.connect();
  h.openInvestigation();
  chooseHistoryScope(h);
  h.element("narrative-population-load").emit("click");
  await waitFor(() => !h.element("narrative-comparison-pin").disabled, "The baseline must be available");
  h.element("narrative-comparison-pin").emit("click");
  h.element("narrative-island").value = "8";
  h.element("narrative-island").emit("input");
  h.element("narrative-comparison-load").emit("click");
  await waitFor(() => !h.element("narrative-comparison-export").disabled, "Both validated windows must be available");
  h.element("narrative-comparison-export").emit("click");
  assert.equal(h.downloads.length, 1);
  const [{ file }] = h.downloads;
  const evidence = JSON.parse(await file.text());
  assert.equal(evidence.session_id, NATIVE_SESSION);
  assert.deepEqual(evidence.baseline, historyPopulation());
  assert.equal(evidence.selected.island_id, 8);
  assert.equal(evidence.selected.ticks.at(-1).agent_count, "9007199254740994");
  h.api.disconnect();
  const sockets = h.sockets.length, requests = h.requests.length;
  h.context.FileReader = class {
    async readAsArrayBuffer(blob) {
      this.result = await blob.arrayBuffer();
      this.onloadend();
    }
    abort() {}
  };
  h.element("population-evidence").open = true;
  h.element("population-evidence-file").files = [file];
  h.element("population-evidence-file").emit("change");
  await waitFor(() => h.element("population-evidence-results").children.length === 1, "The offline file must render");
  assert.match(nativeText(h.element("population-evidence-results")), /\+1/);
  assert.match(h.element("population-evidence-summary").textContent, /Older summaries were omitted/);
  h.element("population-evidence-unpaired").checked = true;
  h.element("population-evidence-unpaired").emit("change");
  assert.match(nativeText(h.element("population-evidence-results")), /No row/);
  assert.match(h.element("population-evidence-status").textContent, /File-declared owner session/);
  assert.equal(h.requests.length, requests);
  assert.equal(h.sockets.length, sockets);
  assert.equal(h.element("narrative-investigation").hidden, true);
  h.assertLocalUnchanged();
});
