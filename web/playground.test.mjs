// Run inside DSR: node --experimental-vm-modules --test web/playground.test.mjs
// These module integration checks execute the public controllers and workers with
// the canonical shared protocols. Owner and DOM fixtures do not qualify packaged
// WASM, browser rendering, performance, or scientific behavior.
import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import test from "node:test";
import { createContext, SourceTextModule, SyntheticModule } from "node:vm";
import { downloadAsset } from "./lib/download.mjs";

const root = new URL("../", import.meta.url);
const shared = new URL("crates/scriptbots-web/web/", root);
const flush = () => new Promise((resolve) => setImmediate(resolve));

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
    console, Uint8Array, Float32Array, ArrayBuffer, TextEncoder, TextDecoder,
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
  setAttribute(name, value) { this.attributes[name] = String(value); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

async function createLabHarness(delayTicks = 0) {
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
  const restored = [];
  const emit = (data) => {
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
    postMessage(data, transfer = []) { posted.push(structuredClone(data, { transfer })); },
  };
  simulation.context.document = { getElementById: element, createElement: () => new ElementFixture() };
  const { labExperiments } = await loadModule("web/lib/lab-experiments.mjs", simulation.context);
  const requests = [];
  const api = labExperiments(async (action, data) => {
    requests.push({ action, data: structuredClone(data) });
    return simulation.request(action, data);
  }, worker);
  api.frame(simulation.frame);
  api.enable(true);
  await studyContext.onmessage({ data: { type: "init" } });
  await flush();
  assert.equal(element("run-study").disabled, false);
  return {
    simulation, api, element, requests, posted, restored,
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
    await flush();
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
  await flush();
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
