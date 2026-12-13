import assert from "node:assert/strict";
import test from "node:test";
import { NarrativeController, NARRATIVE_ROW_LIMIT, bindNarrativeInvestigation, bindOfflinePopulationEvidence, parsePopulationEvidence, renderNarrative, validateNarrativePage } from "../narrative.js";
import { NARRATIVE_RUN_PAGE_SIZE, NARRATIVE_ISLAND_PAGE_SIZE } from "../remote.js";

const SESSION = "340282366920938463463374607431768211450";
const flush = () => new Promise((resolve) => setImmediate(resolve));

function identity(changes = {}) {
  return { sessionId: SESSION, publicationRevision: "24", scientificRevision: "12",
    controlRevision: "5", configRevision: "2", tick: "10", ...changes };
}

function record(sequence) {
  return { sequence: String(sequence), record: { schemaVersion: 1, tick: "10", kind: "extinction",
    humanText: "The last creature died.", metric: "population", severity: 1, magnitude: -2,
    window: ["1", "10"], before: 2, after: 0, score: 3.5, subject: null } };
}

function page({ after = "0", earliest = "1", latest = "2", source = identity() } = {}) {
  const start = BigInt(after) + 1n > BigInt(earliest) ? BigInt(after) + 1n : BigInt(earliest);
  const end = start + 64n < BigInt(latest) + 1n ? start + 64n : BigInt(latest) + 1n;
  const events = [];
  for (let ordinal = start; ordinal < end; ordinal++) events.push(record(ordinal));
  return { schema: "scriptbots.remote-frame.v2", kind: "events", identity: source,
    playback: { paused: true, speedMultiplier: 0 }, coalescedPublications: "0", environment: null,
    payload: { afterEvent: after, earliestRetained: earliest, latestEvent: latest,
      gap: BigInt(after) + 1n < BigInt(earliest)
        ? { firstMissing: String(BigInt(after) + 1n), lastMissing: String(BigInt(earliest) - 1n) } : null, events } };
}

function harness() {
  let time = 0;
  const requests = [];
  const controller = new NarrativeController({ now: () => time,
    read: (afterEvent, sessionId) => new Promise((resolve, reject) => requests.push({ afterEvent, sessionId, resolve, reject })) });
  return { controller, requests, advance: (delta = 250) => { time += delta; } };
}

test("local history pages preserve canonical scientific values and full-width identities", () => {
  const source = identity({ tick: "9007199254740993", publicationRevision: "9007199254741000" });
  const value = page({ source });
  value.payload.events[0].record.tick = source.tick;
  value.payload.events[0].record.window = ["9007199254740992", source.tick];
  assert.equal(validateNarrativePage(value), value);
  const controller = new NarrativeController();
  controller.accept(value);
  assert.equal(controller.sessionId, SESSION);
  assert.equal(controller.pageIdentity.tick, source.tick);
  assert.equal(controller.rows[0].record.tick, source.tick);
  assert.equal(controller.rows[0].record.humanText, "The last creature died.");
  value.payload.events[0].record.humanText = "changed after receipt";
  value.payload.events[0].record.window[0] = "0";
  assert.equal(controller.rows[0].record.humanText, "The last creature died.");
  assert.equal(controller.rows[0].record.window[0], "9007199254740992");
});

test("malformed narrative pages refuse atomically without adopting foreign authority or fabricated history", () => {
  for (const mutate of [
    (value) => { value.schema = "unknown"; },
    (value) => { value.identity.sessionId = "340282366920938463463374607431768211456"; },
    (value) => { value.identity.tick = 10; },
    (value) => { value.payload.earliestRetained = "01"; },
    (value) => { value.payload.latestEvent = "18446744073709551616"; },
    (value) => { value.payload.events[0].sequence = "2"; },
    (value) => { value.payload.events[0].record.tick = "11"; },
    (value) => { value.payload.events[0].record.humanText = "字".repeat(1366); },
    (value) => { value.payload.events[0].record.severity = NaN; },
    (value) => { value.payload.events[0].record.score = Infinity; },
    (value) => { value.payload.events[0].record.window = ["10", "9"]; },
    (value) => { value.payload.events.pop(); },
    (value) => { value.payload.gap = { firstMissing: "1", lastMissing: "1" }; },
  ]) {
    const controller = new NarrativeController();
    const invalid = page(); mutate(invalid);
    assert.throws(() => controller.accept(invalid));
    assert.equal(controller.sessionId, null);
    assert.equal(controller.afterEvent, "0");
    assert.deepEqual(controller.rows, []);
    controller.accept(page());
    assert.equal(controller.afterEvent, "2", "a rejected candidate must not poison the next valid source");
  }
});

test("a paused owner's backlog is paged four times per second and retained display stays bounded", async () => {
  const { controller, requests, advance } = harness();
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].sessionId, SESSION);
  requests[0].resolve(page({ latest: "70" }));
  await flush();
  assert.equal(controller.afterEvent, "64");
  assert.equal(controller.rows.length, NARRATIVE_ROW_LIMIT);
  assert.equal(controller.rows[0].sequence, "17");
  for (let i = 0; i < 20; i++) controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1, "extra RAF presentations must not drain the backlog eagerly");
  advance(249);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1);
  advance(1);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].afterEvent, "64");
  requests[1].resolve(page({ after: "64", latest: "70" }));
  await flush();
  assert.equal(controller.afterEvent, "70");
  assert.equal(controller.rows[0].sequence, "23");
  assert.equal(controller.omittedRows, 22n);
  advance(10_000);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 2, "a completed unchanged publication is read only once");
});

test("explicit retention gaps retain exact large cursors and duplicate remote delivery adds nothing", () => {
  const controller = new NarrativeController();
  controller.reset("remote");
  const value = page({ earliest: "9007199254740994", latest: "9007199254740995" });
  assert.equal(controller.accept(value), true);
  assert.equal(controller.afterEvent, "9007199254740995");
  assert.equal(controller.missingEvents, 9007199254740993n);
  assert.deepEqual(controller.lastGap, { firstMissing: "1", lastMissing: "9007199254740993" });
  assert.equal(controller.accept(value), false);
  assert.equal(controller.rows.length, 2);
  assert.equal(controller.missingEvents, 9007199254740993n);
  const invalidGap = page({ after: controller.afterEvent, earliest: "9007199254741000", latest: "9007199254741001" });
  invalidGap.payload.gap.firstMissing = "9007199254740995";
  assert.throws(() => controller.accept(invalidGap), /exact gap/);
  assert.equal(controller.afterEvent, "9007199254740995");
});

test("hidden pages issue no local reads and retain only one actual request across replacement owners", async () => {
  const { controller, requests, advance } = harness();
  controller.setEnabled(false);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 0);
  controller.setEnabled(true);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1);
  advance(5_000);
  controller.observe({ identity: identity({ publicationRevision: "25" }) }, 1);
  assert.equal(requests.length, 1, "an unresolved read cannot accumulate more requests");
  controller.reset("local");
  controller.observe({ identity: identity() }, 2);
  assert.equal(requests.length, 1, "owner replacement retains the in-flight request bound");
  requests[0].resolve(page());
  await flush();
  assert.equal(controller.rows.length, 0, "same-session continuation replacement rejects the old reply");
  controller.observe({ identity: identity() }, 2);
  assert.equal(requests.length, 2);
  requests[1].resolve(page());
  await flush();
  assert.equal(controller.rows.length, 2);
});

test("local query refusals stop repeated reads of one publication and explicit retry preserves cursor", async () => {
  const { controller, requests, advance } = harness();
  controller.observe({ identity: identity() }, 1);
  requests[0].reject(new Error("owner history unavailable"));
  await flush();
  advance(1_000);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1);
  assert.match(controller.error, /owner history unavailable/);
  const retry = controller.refresh(true);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].afterEvent, "0");
  requests[1].resolve(page());
  await retry;
  assert.equal(controller.error, null);
  assert.equal(controller.afterEvent, "2");
});

test("foreign or stale local responses leave scientific history unchanged", async () => {
  for (const source of [identity({ sessionId: "2" }), identity({ publicationRevision: "23" }), identity({ tick: "9" })]) {
    const { controller, requests } = harness();
    controller.observe({ identity: identity() }, 1);
    requests[0].resolve(page({ source }));
    await flush();
    assert.ok(controller.error);
    assert.equal(controller.afterEvent, "0");
    assert.equal(controller.rows.length, 0);
  }
});

test("a newer completed read does not poll again against an older presentation", async () => {
  const { controller, requests, advance } = harness();
  controller.observe({ identity: identity() }, 1);
  requests[0].resolve(page({ source: identity({ publicationRevision: "25" }) }));
  await flush();
  advance(1_000);
  controller.observe({ identity: identity() }, 1);
  assert.equal(requests.length, 1);
  assert.equal(controller.pageIdentity.publicationRevision, "25");
  assert.equal(controller.frameIdentity.publicationRevision, "24");
});

test("remote reconnect preserves consumed history while actual source switches clear it", () => {
  let reads = 0;
  const controller = new NarrativeController({ read: () => { reads += 1; } });
  controller.reset("remote");
  controller.accept(page());
  controller.observe({ identity: identity() }, 1);
  controller.setConnection("Server disconnected; retained history only.");
  assert.equal(controller.rows.length, 2);
  controller.setConnection(null);
  controller.accept(page({ after: "2", latest: "3", source: identity({ publicationRevision: "25" }) }));
  assert.equal(controller.afterEvent, "3");
  assert.equal(reads, 0, "remote history comes exclusively from its existing credited stream");
  controller.reset("local");
  assert.equal(controller.afterEvent, "0");
  assert.equal(controller.rows.length, 0);
  controller.setEnabled(false);
  controller.observe({ identity: identity({ sessionId: "7" }) }, 2);
  assert.equal(controller.sessionId, "7");
  assert.equal(reads, 0);
});

function panel() {
  function element() {
    return { textContent: "", dataset: {}, children: [], scrollHeight: 0, scrollTop: 0, clientHeight: 0,
      get lastElementChild() { return this.children.at(-1); },
      replaceChildren() { this.children = []; }, append(child) { this.children.push(child); } };
  }
  const fields = new Map(["status", "source", "retention", "gap", "refresh"].map((id) => [`#narrative-${id}`, element()]));
  fields.set("#remote-events", element());
  return { dataset: {}, ownerDocument: { createElement: element }, querySelector: (key) => fields.get(key) };
}

function investigationHarness() {
  const element = () => {
    const listeners = new Map();
    return { children: [], value: "", textContent: "",
      addEventListener: (type, fn) => listeners.set(type, fn),
      fire(type) { listeners.get(type)?.({ preventDefault() {} }); },
      querySelector(selector) { return selector === 'button[type="submit"]' ? (this.submit ??= element()) : null; },
      append(el) { this.children.push(el); }, replaceChildren() { this.children = []; } };
  };
  const fields = new Map();
  const field = (id) => {
    if (!fields.has(id)) fields.set(id, element());
    return fields.get(id);
  };
  const view = Object.assign(element(), { open: true, hidden: true,
    ownerDocument: { createElement: element }, querySelector: (selector) => field(selector.slice(11)) });
  const calls = [];
  const request = (kind, args) => new Promise((resolve, reject) => calls.push({ kind, args, resolve, reject }));
  const client = { searchNarrative: (args) => request("search", args), narrativeAround: (args) => request("around", args),
    narrativeRuns: (args) => request("runs", args), narrativeIslands: (args) => request("islands", args),
    narrativePopulation: (args) => request("population", args) };
  const timers = new Map();
  let nextTimer = 0;
  const investigation = bindNarrativeInvestigation(view, {
    scheduleTimeout(callback, milliseconds) {
      const id = ++nextTimer;
      timers.set(id, { callback, milliseconds });
      return id;
    },
    cancelTimeout(id) { timers.delete(id); },
  });
  investigation.setSource(client, SESSION);
  return { view, client, investigation, field, calls, timers,
    expireReads() {
      for (const [id, timer] of Array.from(timers)) {
        timers.delete(id);
        assert.equal(timer.milliseconds, 15_000);
        timer.callback();
      }
    } };
}

const historicalHit = { tick: "9007199254740993", island_id: 7, kind: "extinction",
  metric: "population", severity: 1, score: -0.2, human_text: "<b>Original detector text</b>" };

function storedRun(index = 0, changes = {}) {
  return { run_id: BigInt(500 - index).toString(16).padStart(32, "0"), manifest_schema_version: 0,
    scenario_id: "<b>meadow</b>", scenario_version: 0, experiment_id: null, variant_id: null,
    started_at_unix_ms: "18446744073709551615", reproducible_declared: false, ...changes };
}

function storedRunPage(runs, more = false) {
  const last = runs.at(-1);
  return { schema: "scriptbots.narrative-run-catalog.v1", runs, next_cursor: more
    ? BigInt(last.started_at_unix_ms).toString(16).padStart(16, "0") + ":" + last.run_id : null };
}

function storedIsland(island_id = 0, changes = {}) {
  return { island_id, label: "<b>Meadow</b>", configured: true, tick_count: "9007199254740993",
    metric_count: "18446744073709551615", narrative_count: "1", first_tick: "0", last_tick: "9007199254741000", ...changes };
}

function storedIslandPage(islands, { run_id = storedRun().run_id, more = false } = {}) {
  return { schema: "scriptbots.narrative-island-catalog.v1", run_id, islands, truncated: more,
    next_after_island_id: more ? islands.at(-1).island_id : null };
}

function storedPopulation(ticks = ["10", "9007199254740993"], changes = {}) {
  return { schema: "scriptbots.narrative-population.v2", run_id: storedRun().run_id, island_id: 0,
    row_limit: 64, through_tick: null, next_through_tick: null, truncated: false, ticks: ticks.map((tick) => ({ tick,
      epoch: "18446744073709551615", closed: true, agent_count: "9007199254740993", births: "2", deaths: "3",
      total_energy: 125.5, average_energy: 1.25, average_health: 0.75 })), ...changes };
}

function choosePopulation(harness) {
  harness.field("run").value = storedRun().run_id;
  harness.field("run").fire("input");
  harness.field("island").value = "0";
  harness.field("island").fire("input");
}

test("recorded population reads only explicit scope and connects exact observed ticks to narrative context", async () => {
  const h = investigationHarness(), { field, calls } = h;
  field("population-load").fire("click");
  assert.equal(calls.length, 0, "there is no implicit live or stored population selection");
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("population-load").fire("click");
  assert.equal(calls.length, 0, "a run without an explicit island remains ambiguous");
  choosePopulation(h);
  assert.equal(field("population-load").disabled, false);
  field("population-load").fire("click");
  field("population-load").fire("click");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].kind, "population");
  assert.deepEqual({ ...calls[0].args, signal: undefined }, {
    runId: storedRun().run_id, islandId: "0", limit: 64, throughTick: null, sessionId: SESSION, signal: undefined,
  });
  calls[0].resolve(storedPopulation());
  await flush();
  const table = field("population-results").children[0], rows = table.children[2].children;
  assert.equal(rows.length, 2, "cadence gaps never create invented intermediate samples");
  assert.match(table.children[0].textContent, new RegExp(`${storedRun().run_id}.*island 0`));
  assert.equal(rows[1].children[0].textContent, "9007199254740993");
  assert.equal(rows[1].children[1].textContent, "9007199254740993");
  assert.equal(rows[1].children[7].textContent, "18446744073709551615");
  assert.match(field("population-status").textContent, /Actual ticks 10–9007199254740993/);
  assert.match(field("population-status").textContent, /No older summary was observed/);
  rows[1].children[9].children[0].fire("click");
  assert.equal(calls[1].kind, "around");
  assert.equal(calls[1].args.tick, "9007199254740993");
  assert.equal(calls[1].args.runId, storedRun().run_id);
  assert.equal(calls[1].args.islandId, "0");
  assert.equal(field("center").value, "9007199254740993");
  calls[1].resolve([]);
  await flush();
});

test("population tables expose newest-window omissions, remain bounded and preserve prior evidence on a refused refresh", async () => {
  const h = investigationHarness(), { field, calls } = h;
  choosePopulation(h);
  field("population-limit").value = "128";
  field("population-limit").fire("change");
  field("population-load").fire("click");
  assert.equal(calls[0].args.limit, 128);
  calls[0].resolve(storedPopulation(Array.from({ length: 128 }, (_, i) => String(100 + i * 10)),
    { row_limit: 128, truncated: true, next_through_tick: "99" }));
  await flush();
  const table = field("population-results").children[0];
  assert.equal(table.children[2].children.length, 128);
  assert.match(field("population-status").textContent, /Older summaries were omitted.*continue through tick 99/);
  field("population-load").fire("click");
  calls[1].resolve(storedPopulation([], { row_limit: 128, run_id: storedRun(1).run_id }));
  await flush();
  assert.equal(field("population-results").children[0], table);
  assert.match(field("population-status").textContent, /unavailable.*Previous observed window retained/);
  field("population-load").fire("click");
  calls[2].resolve(storedPopulation([], { row_limit: 128 }));
  await flush();
  assert.equal(field("population-results").children.length, 0);
  assert.match(field("population-status").textContent, /no retained population summaries/);
  for (const invalid of ["0", "257", "1.5", "", "invalid"]) {
    field("population-limit").value = invalid;
    field("population-limit").fire("change");
    field("population-load").fire("click");
    assert.equal(field("population-load").disabled, true);
  }
  assert.equal(calls.length, 3, "malformed row limits cannot start another read");
});

test("population scope edits, owner replacement and panel closure cancel without releasing a pending read slot", async () => {
  for (const change of ["run", "island", "limit", "owner", "panel"]) {
    const h = investigationHarness(), { field, calls, investigation, client, view } = h;
    choosePopulation(h);
    field("population-load").fire("click");
    if (change === "run") { field("run").value = storedRun(1).run_id; field("run").fire("input"); }
    if (change === "island") { field("island").value = "7"; field("island").fire("input"); }
    if (change === "limit") { field("population-limit").value = "256"; field("population-limit").fire("change"); }
    if (change === "owner") investigation.setSource(client, "42");
    if (change === "panel") { view.open = false; view.fire("toggle"); view.open = true; view.fire("toggle"); }
    assert.equal(calls[0].args.signal.aborted, true, change);
    field("population-load").fire("click");
    assert.equal(calls.length, 1, `${change} must retain the real in-flight operation`);
    calls[0].resolve(storedPopulation());
    await flush();
    assert.equal(field("population-results").children.length, 0, `${change} rejects the stale population`);
    field("population-load").fire("click");
    assert.equal(calls.length, 2);
    calls[1].resolve(storedPopulation([], { run_id: calls[1].args.runId,
      island_id: Number(calls[1].args.islandId), row_limit: calls[1].args.limit }));
    await flush();
    assert.match(field("population-status").textContent, /no retained population summaries/);
  }
});

test("population explicit cancel and timeout keep capacity until settlement and ignore late results", async () => {
  for (const timeout of [false, true]) {
    const h = investigationHarness(), { field, calls } = h;
    choosePopulation(h);
    field("population-load").fire("click");
    if (timeout) h.expireReads();
    else field("population-cancel").fire("click");
    assert.equal(calls[0].args.signal.aborted, true);
    assert.equal(field("population-load").disabled, true);
    assert.equal(field("population-cancel").disabled, true);
    assert.match(field("population-status").textContent, /Waiting for/);
    field("population-load").fire("click");
    assert.equal(calls.length, 1);
    calls[0].resolve(storedPopulation());
    await flush();
    assert.equal(field("population-results").children.length, 0);
    assert.equal(field("population-load").disabled, false);
    if (timeout) assert.match(field("population-status").textContent, /timed out/);
    field("population-load").fire("click");
    calls[1].resolve(storedPopulation());
    await flush();
    assert.equal(field("population-results").children[0].children[2].children.length, 2);
  }
});

test("population results also fence programmatic selector changes without an input event", async () => {
  const h = investigationHarness(), { field, calls } = h;
  choosePopulation(h);
  field("population-load").fire("click");
  field("island").value = "7";
  calls[0].resolve(storedPopulation());
  await flush();
  assert.equal(field("population-results").children.length, 0);
  assert.equal(field("population-load").disabled, false);
});

test("historical population navigation preserves gaps and only commits successful window selections", async () => {
  const h = investigationHarness(), { field, calls } = h;
  choosePopulation(h);
  const newest = storedPopulation(Array.from({ length: 64 }, (_, i) => String(1000 + i * 10)),
    { truncated: true, next_through_tick: "999" });
  field("population-load").fire("click");
  calls[0].resolve(newest);
  await flush();
  assert.equal(field("population-older").disabled, false);
  assert.equal(field("population-back").disabled, true);
  const firstTable = field("population-results").children[0];
  field("population-older").fire("click");
  field("population-older").fire("click");
  assert.equal(calls.length, 2, "a page transition retains the one actual read slot");
  assert.equal(calls[1].args.throughTick, "999");
  assert.equal(field("population-through").value, "999");
  assert.equal(field("population-results").children[0], firstTable, "pending navigation retains observed evidence");
  assert.equal(field("population-back").disabled, true);
  calls[1].resolve(storedPopulation(Array.from({ length: 64 }, (_, i) => String(100 + i * 10)),
    { through_tick: "999", truncated: true, next_through_tick: "99" }));
  await flush();
  const olderTable = field("population-results").children[0];
  const olderRows = olderTable.children[2].children;
  assert.equal(olderRows[0].children[0].textContent, "100");
  assert.equal(olderRows.at(-1).children[0].textContent, "730", "an unobserved tick 999 is never fabricated");
  assert.equal(field("population-back").disabled, false);
  assert.match(field("population-status").textContent, /Window through tick 999 inclusive/);
  field("population-older").fire("click");
  assert.equal(calls[2].args.throughTick, "99");
  calls[2].reject(new Error("Recorded history unavailable"));
  await flush();
  assert.equal(field("population-results").children[0], olderTable);
  assert.equal(field("population-back").disabled, false);
  assert.equal(field("population-older").disabled, false);
  field("population-back").fire("click");
  assert.equal(calls[3].args.throughTick, null, "a failed older read must not enter back history");
  calls[3].resolve(storedPopulation(Array.from({ length: 64 }, (_, i) => String(2000 + i * 10)),
    { truncated: true, next_through_tick: "1999" }));
  await flush();
  assert.equal(field("population-through").value, "");
  assert.equal(field("population-back").disabled, true);
  assert.equal(field("population-results").children[0].children[2].children[0].children[0].textContent, "2000",
    "Back re-reads the earlier request, without pretending cached latest rows are a fixed snapshot");
  field("population-through").value = "75";
  field("population-through").fire("input");
  field("population-load").fire("click");
  assert.equal(calls[4].args.throughTick, "75");
  calls[4].resolve(storedPopulation([], { through_tick: "75" }));
  await flush();
  assert.match(field("population-status").textContent, /No retained population summaries were observed at or before this tick/);
  assert.equal(field("population-older").disabled, true);
  assert.equal(field("population-back").disabled, false);
  field("population-newest").fire("click");
  calls[5].reject(new Error("Refresh unavailable"));
  await flush();
  assert.equal(field("population-back").disabled, false, "a failed newest read retains useful navigation");
  field("population-newest").fire("click");
  assert.equal(calls[6].args.throughTick, null);
  calls[6].resolve(newest);
  await flush();
  assert.equal(field("population-back").disabled, true, "successful newest starts a fresh navigation history");
});

test("historical tick edits fence unsettled reads and keep full-width bounds exact", async () => {
  for (const inputEvent of [true, false]) {
    const h = investigationHarness(), { field, calls } = h;
    choosePopulation(h);
    field("population-through").value = "18446744073709551615";
    field("population-through").fire("input");
    field("population-load").fire("click");
    assert.equal(calls[0].args.throughTick, "18446744073709551615");
    field("population-through").value = "18446744073709551614";
    if (inputEvent) field("population-through").fire("input");
    assert.equal(calls[0].args.signal.aborted, inputEvent);
    field("population-load").fire("click");
    field("population-newest").fire("click");
    assert.equal(calls.length, 1, "editing a cursor cannot release an unsettled transport slot");
    assert.equal(field("population-through").value, "18446744073709551614");
    calls[0].resolve(storedPopulation(["18446744073709551615"], { through_tick: "18446744073709551615" }));
    await flush();
    assert.equal(field("population-results").children.length, 0, "stale cursor results cannot paint the changed window");
    field("population-load").fire("click");
    assert.equal(calls[1].args.throughTick, "18446744073709551614");
    calls[1].resolve(storedPopulation(["18446744073709551614"], { through_tick: "18446744073709551614" }));
    await flush();
    assert.equal(field("population-results").children[0].children[2].children[0].children[0].textContent,
      "18446744073709551614");
    for (const invalid of ["01", "-1", "+1", "1.5", "18446744073709551616"]) {
      field("population-through").value = invalid;
      field("population-through").fire("input");
      field("population-load").fire("click");
      assert.equal(field("population-load").disabled, true);
    }
    assert.equal(calls.length, 2, "invalid tick bounds never contact the source");
    field("population-newest").fire("click");
    assert.equal(calls[2].args.throughTick, null, "Newest clears even an invalid draft tick");
    calls[2].resolve(storedPopulation());
    await flush();
    assert.equal(field("population-through").value, "");
    assert.equal(field("population-back").disabled, true);
  }
});

test("recorded search events open their exact historical population without guessing or replacing an unsettled read", async () => {
  const h = investigationHarness(), { field, calls } = h;
  choosePopulation(h);
  field("population-load").fire("click");
  field("island").value = "";
  field("island").fire("input");
  field("query").value = "extinction";
  field("search-form").fire("submit");
  assert.equal(calls[1].args.islandId, "", "the event result belongs to a query across recorded islands");
  calls[1].resolve([historicalHit]);
  await flush();
  const action = field("search-results").children[0].children[1];
  assert.equal(action.textContent, "Population at tick");
  assert.equal(action.disabled, false);
  action.fire("click");
  assert.equal(calls.length, 2, "an event action cannot replace an outstanding population operation");
  assert.equal(field("island").value, "");
  assert.equal(field("population-through").value, "");
  calls[0].resolve(storedPopulation());
  await flush();
  action.fire("click");
  assert.equal(calls[2].kind, "population");
  assert.equal(calls[2].args.runId, storedRun().run_id);
  assert.equal(calls[2].args.islandId, "7");
  assert.equal(calls[2].args.throughTick, "9007199254740993");
  assert.equal(field("island").value, "7");
  assert.equal(field("population-through").value, "9007199254740993");
  calls[2].resolve(storedPopulation(["9007199254740993"], { island_id: 7, through_tick: "9007199254740993" }));
  await flush();
  action.fire("click");
  assert.equal(calls.length, 3, "an old result action is invalidated after it changes the source selection");
  const table = field("population-results").children[0];
  assert.match(table.children[0].textContent, /island 7/);
  assert.equal(table.children[2].children[0].children[0].textContent, "9007199254740993");
  for (const [runId, islandId] of [["", 7], [storedRun().run_id, null]]) {
    field("run").value = runId;
    field("run").fire("input");
    field("island").value = "";
    field("island").fire("input");
    field("search-form").fire("submit");
    calls.at(-1).resolve([{ ...historicalHit, island_id: islandId }]);
    await flush();
    const unavailable = field("search-results").children[0].children[1];
    assert.equal(unavailable.disabled, true);
    const count = calls.length;
    unavailable.fire("click");
    assert.equal(calls.length, count, "neither a default run nor an unknown island identifies a recorded population");
  }
});

test("island discovery requires an explicit run and changes the search only after an explicit island choice", async () => {
  const { field, calls } = investigationHarness();
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 0, "a default live source cannot silently choose a stored run");
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("island").value = "9";
  field("query").value = "extinction";
  field("islands-refresh").fire("click");
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 1, "discovery retains one actual request slot");
  assert.equal(calls[0].kind, "islands");
  assert.deepEqual({ ...calls[0].args, signal: undefined }, {
    sessionId: SESSION, runId: storedRun().run_id, afterIslandId: null, limit: NARRATIVE_ISLAND_PAGE_SIZE, signal: undefined,
  });
  calls[0].resolve(storedIslandPage([storedIsland(0), storedIsland(7, { configured: false, label: null })]));
  await flush();
  assert.equal(field("islands-select").value, "", "the first island is never selected implicitly");
  assert.equal(field("islands-use").disabled, true);
  assert.equal(field("island").value, "9");
  field("islands-select").value = "0";
  field("islands-select").fire("change");
  assert.equal(field("islands-use").disabled, false, "island zero is a real selection");
  assert.match(field("islands-detail").textContent, /<b>Meadow<\/b>/);
  assert.match(field("islands-detail").textContent, /9007199254740993/);
  assert.match(field("islands-detail").textContent, /18446744073709551615/);
  assert.match(field("islands-detail").textContent, /do not establish a complete history/);
  assert.equal(calls.length, 1, "browsing and selecting metadata never searches or mutates the owner");
  field("islands-use").fire("click");
  assert.equal(field("island").value, "0");
  assert.equal(field("run").value, storedRun().run_id);
  assert.match(field("island-scope").textContent, /Chosen from this run/);
  field("search-form").fire("submit");
  assert.equal(calls[1].args.islandId, "0");
  assert.equal(calls[1].args.runId, storedRun().run_id);
  calls[1].resolve([]);
  await flush();
});

test("island pagination replaces bounded pages and preserves the explicitly chosen search island", async () => {
  const { field, calls } = investigationHarness();
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("islands-refresh").fire("click");
  const first = storedIslandPage(Array.from({ length: NARRATIVE_ISLAND_PAGE_SIZE }, (_, index) => storedIsland(index)), { more: true });
  calls[0].resolve(first);
  await flush();
  field("islands-select").value = "0";
  field("islands-select").fire("change");
  field("islands-use").fire("click");
  field("islands-next").fire("click");
  assert.equal(calls[1].args.afterIslandId, NARRATIVE_ISLAND_PAGE_SIZE - 1);
  calls[1].resolve(storedIslandPage([storedIsland(0xffffffff, { tick_count: "0", metric_count: "0", narrative_count: "0", first_tick: null, last_tick: null })]));
  await flush();
  assert.equal(field("islands-select").children.length, 2);
  assert.equal(field("islands-select").value, "");
  assert.equal(field("islands-next").disabled, true);
  assert.equal(field("islands-first").disabled, false);
  assert.equal(field("island").value, "0");
  field("islands-select").value = "4294967295";
  field("islands-select").fire("change");
  assert.match(field("islands-detail").textContent, /No tick observations are retained/);
  assert.match(field("islands-detail").textContent, /Configuration recorded/);
  field("islands-use").fire("click");
  assert.equal(field("island").value, "4294967295");
  field("islands-next").fire("click");
  assert.equal(calls.length, 2);
  field("islands-first").fire("click");
  assert.equal(calls[2].args.afterIslandId, null);
  calls[2].resolve(first);
  await flush();
  assert.equal(field("islands-select").children.length, NARRATIVE_ISLAND_PAGE_SIZE + 1);
  assert.equal(field("island").value, "4294967295");
});

test("island discovery fences run edits, owner replacement and panel closure while preserving the pending read bound", async () => {
  const { field, calls, view, investigation, client } = investigationHarness();
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("islands-refresh").fire("click");
  field("run").value = storedRun(1).run_id;
  field("run").fire("input");
  assert.equal(calls[0].args.signal.aborted, true);
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 1);
  calls[0].resolve(storedIslandPage([storedIsland()]));
  await flush();
  assert.equal(field("islands-select").children.length, 1);
  field("islands-refresh").fire("click");
  assert.equal(calls[1].args.runId, storedRun(1).run_id);
  investigation.setSource(client, "42");
  assert.equal(calls[1].args.signal.aborted, true);
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 2);
  calls[1].reject(new Error("old owner's failure"));
  await flush();
  assert.doesNotMatch(field("islands-status").textContent, /old owner's failure/);
  field("islands-refresh").fire("click");
  assert.equal(calls[2].args.sessionId, "42");
  view.open = false;
  view.fire("toggle");
  assert.equal(calls[2].args.signal.aborted, true);
  view.open = true;
  view.fire("toggle");
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 3);
  calls[2].resolve(storedIslandPage([storedIsland(7)], { run_id: storedRun(1).run_id }));
  await flush();
  assert.equal(field("islands-select").children.length, 1);
});

test("invalid island pages cannot replace reviewed evidence or a manually entered scope", async () => {
  const { field, calls } = investigationHarness();
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("islands-refresh").fire("click");
  calls[0].resolve(storedIslandPage([storedIsland(7)]));
  await flush();
  field("island").value = "8";
  field("island").fire("input");
  field("islands-refresh").fire("click");
  calls[1].resolve(storedIslandPage([storedIsland(8)], { run_id: storedRun(1).run_id }));
  await flush();
  assert.match(field("islands-status").textContent, /unavailable.*Previous page retained/);
  assert.equal(field("islands-select").children[1].value, "7");
  assert.equal(field("island").value, "8");
  field("islands-select").value = "8";
  field("islands-use").fire("click");
  assert.equal(field("island").value, "8", "an injected option cannot claim catalog evidence");
  assert.doesNotMatch(field("island-scope").textContent, /Chosen from this run/);
  field("run").value = storedRun(1).run_id;
  field("run").fire("input");
  assert.equal(field("islands-select").children.length, 1);
  assert.equal(field("islands-use").disabled, true);
});

test("timed-out island discovery keeps its slot until completion and requires an explicit retry", async () => {
  const { field, calls, timers, expireReads } = investigationHarness();
  field("run").value = storedRun().run_id;
  field("run").fire("input");
  field("islands-refresh").fire("click");
  assert.equal(timers.size, 1);
  expireReads();
  assert.equal(calls[0].args.signal.aborted, true);
  assert.match(field("islands-status").textContent, /Waiting for the outstanding read/);
  field("islands-refresh").fire("click");
  assert.equal(calls.length, 1);
  calls[0].resolve(storedIslandPage([storedIsland()]));
  await flush();
  assert.equal(field("islands-select").children.length, 1);
  assert.match(field("islands-status").textContent, /timed out.*refresh explicitly/);
  assert.equal(calls.length, 1, "expiry never auto-retries");
  field("islands-refresh").fire("click");
  calls[1].resolve(storedIslandPage([]));
  await flush();
  assert.match(field("islands-status").textContent, /0 recorded islands/);
  assert.equal(field("islands-use").disabled, true);
  assert.equal(timers.size, 0);
});

test("run discovery leaves the query unchanged until the user explicitly applies a catalog selection", async () => {
  const { field, calls } = investigationHarness();
  assert.equal(calls.length, 0, "connecting does not automatically query the database");
  field("run").value = "f".repeat(32);
  field("island").value = "7";
  field("query").value = "extinction";
  field("search-form").fire("submit");
  calls[0].resolve([historicalHit]);
  await flush();
  const previous = field("search-results").children[0];
  field("runs-refresh").fire("click");
  field("runs-refresh").fire("click");
  assert.equal(calls.length, 2, "one actual catalog read at a time");
  assert.equal(calls[1].kind, "runs");
  assert.equal(calls[1].args.sessionId, SESSION);
  assert.equal(calls[1].args.cursor, null);
  assert.equal(calls[1].args.limit, NARRATIVE_RUN_PAGE_SIZE);
  assert.equal(field("run").value, "f".repeat(32));
  assert.equal(field("search-results").children[0], previous);
  const runs = Array.from({ length: NARRATIVE_RUN_PAGE_SIZE }, (_, index) => storedRun(index));
  calls[1].resolve(storedRunPage(runs, true));
  await flush();
  assert.equal(field("runs-select").value, "", "a catalog never silently chooses its first run");
  assert.equal(field("runs-use").disabled, true);
  assert.equal(field("runs-next").disabled, false);
  field("runs-select").value = runs[0].run_id;
  field("runs-select").fire("change");
  assert.match(field("runs-detail").textContent, /<b>meadow<\/b>/);
  assert.match(field("runs-detail").textContent, /18446744073709551615/);
  assert.match(field("runs-detail").textContent, /Reproducibility not declared/);
  assert.match(field("runs-detail").textContent, /does not confirm completion, recorded events/);
  assert.equal(field("run").value, "f".repeat(32), "choosing a candidate still requires Apply");
  assert.equal(field("search-results").children[0], previous);
  field("runs-use").fire("click");
  assert.equal(field("run").value, runs[0].run_id);
  assert.equal(field("island").value, "7");
  assert.equal(field("search-results").children.length, 0);
  assert.equal(calls.length, 2, "applying scope does not search, replay, mutate or select the live owner");
  assert.match(field("run-scope").textContent, /Chosen from this server/);
  field("search-form").fire("submit");
  assert.equal(calls[2].args.runId, runs[0].run_id);
  assert.equal(calls[2].args.islandId, "7");
  calls[2].resolve([]);
  await flush();
});

test("run catalog pages stay bounded and never replace an already chosen search scope", async () => {
  const { field, calls } = investigationHarness();
  const first = storedRunPage(Array.from({ length: NARRATIVE_RUN_PAGE_SIZE }, (_, index) => storedRun(index)), true);
  field("runs-refresh").fire("click");
  calls[0].resolve(first);
  await flush();
  field("runs-select").value = first.runs[0].run_id;
  field("runs-select").fire("change");
  field("runs-use").fire("click");
  field("runs-next").fire("click");
  assert.equal(calls[1].args.cursor, first.next_cursor);
  const final = storedRunPage([storedRun(20, { started_at_unix_ms: "9007199254740993" })]);
  calls[1].resolve(final);
  await flush();
  assert.equal(field("runs-select").children.length, 2, "only this page and its placeholder are retained");
  assert.equal(field("runs-select").value, "");
  assert.equal(field("runs-next").disabled, true);
  assert.equal(field("runs-first").disabled, false);
  assert.equal(field("run").value, first.runs[0].run_id);
  field("runs-next").fire("click");
  assert.equal(calls.length, 2, "a terminal page cannot invent a next cursor");
  field("runs-first").fire("click");
  assert.equal(calls[2].args.cursor, null);
  calls[2].resolve(first);
  await flush();
  assert.equal(field("runs-select").children.length, NARRATIVE_RUN_PAGE_SIZE + 1);
  assert.equal(field("run").value, first.runs[0].run_id);
  assert.equal(field("runs-first").disabled, true);
});

test("catalog owner replacement and panel closure abort reads, retain the actual slot and discard late outcomes", async () => {
  const { view, investigation, field, client, calls } = investigationHarness();
  field("runs-refresh").fire("click");
  investigation.setSource(null, null);
  assert.equal(calls[0].args.signal.aborted, true);
  investigation.setSource(client, "42");
  field("runs-refresh").fire("click");
  assert.equal(calls.length, 1, "cancelled work retains its slot until it actually settles");
  calls[0].resolve(storedRunPage([storedRun()]));
  await flush();
  assert.equal(field("runs-select").children.length, 1);
  assert.equal(field("runs-use").disabled, true);
  field("runs-refresh").fire("click");
  assert.equal(calls[1].args.sessionId, "42");
  view.open = false;
  view.fire("toggle");
  assert.equal(calls[1].args.signal.aborted, true);
  view.open = true;
  view.fire("toggle");
  field("runs-refresh").fire("click");
  assert.equal(calls.length, 2);
  calls[1].reject(new Error("old server unavailable"));
  await flush();
  assert.doesNotMatch(field("runs-status").textContent, /old server/);
  assert.equal(field("runs-select").children.length, 1);
  field("runs-refresh").fire("click");
  calls[2].resolve(storedRunPage([storedRun(3)]));
  await flush();
  assert.equal(field("runs-select").children.length, 2);
  assert.equal(field("runs-select").children[1].value, storedRun(3).run_id);
});

test("corrupt catalog pages cannot overwrite reviewed metadata or a manually entered run", async () => {
  const { investigation, field, client, calls } = investigationHarness();
  field("runs-refresh").fire("click");
  calls[0].resolve(storedRunPage([storedRun()]));
  await flush();
  field("runs-select").value = storedRun().run_id;
  field("runs-select").fire("change");
  field("runs-use").fire("click");
  const manual = "b".repeat(32);
  field("run").value = manual;
  field("run").fire("input");
  assert.doesNotMatch(field("run-scope").textContent, /Chosen from/);
  field("runs-refresh").fire("click");
  calls[1].resolve(storedRunPage([storedRun(2)], true));
  await flush();
  assert.match(field("runs-status").textContent, /unavailable.*Previous page retained/);
  assert.equal(field("runs-select").children[1].value, storedRun().run_id);
  assert.equal(field("run").value, manual);
  field("runs-refresh").fire("click");
  calls[2].resolve(storedRunPage(Array.from({ length: NARRATIVE_RUN_PAGE_SIZE + 1 }, (_, index) => storedRun(index))));
  await flush();
  assert.match(field("runs-status").textContent, /unavailable/);
  assert.equal(field("runs-select").children.length, 2);
  field("runs-select").value = "c".repeat(32);
  field("runs-select").fire("change");
  field("runs-use").fire("click");
  assert.equal(field("run").value, manual, "an unlisted candidate cannot change the search scope");
  investigation.setSource(client, "42");
  assert.equal(field("run").value, manual, "changing source never silently falls back to an unscoped search");
  assert.equal(field("runs-select").children.length, 1);
  assert.match(field("run-scope").textContent, /entered ID/);
  field("runs-refresh").fire("click");
  calls[3].resolve(storedRunPage([]));
  await flush();
  assert.match(field("runs-status").textContent, /0 stored runs/);
  assert.equal(field("runs-use").disabled, true);
  assert.equal(field("run").value, manual);
});

test("server search keeps the recorded scope and exact tick when opening chronological context", async () => {
  const { view, field, calls } = investigationHarness();
  assert.equal(view.hidden, false);
  field("run").value = "a".repeat(32);
  field("query").value = "extinction";
  field("from").value = "9007199254740992";
  field("window").value = "20";
  field("search-form").fire("submit");
  assert.equal(calls[0].args.sessionId, SESSION);
  assert.equal(calls[0].args.fromTick, "9007199254740992");
  assert.equal(calls[0].args.islandId, "");
  calls[0].resolve([historicalHit]);
  await flush();
  const hit = field("search-results").children[0];
  assert.match(hit.textContent, /island 7.*population.*<b>Original detector text/);
  hit.children[0].fire("click");
  const around = calls[1];
  assert.equal(around.kind, "around");
  assert.equal(around.args.runId, calls[0].args.runId);
  assert.equal(around.args.islandId, "7");
  assert.equal(around.args.tick, historicalHit.tick);
  assert.equal(around.args.window, "20");
  around.resolve(Array.from({ length: 50 }, (_, i) => ({ ...historicalHit, tick: String(i + 1), score: null })));
  await flush();
  assert.match(field("context-status").textContent, /island 7.*Showing 1–48/);
  const rows = field("context-results").children;
  assert.equal(rows.length, 49);
  rows.at(-1).children[0].fire("click");
  assert.match(field("context-status").textContent, /Showing 49–50/);
  assert.equal(field("context-results").children[0].children.length, 0, "historical windows cannot invoke live replay");
  assert.equal(field("search-results").children[0], hit);
});

test("new scopes, disconnected owners and stale row clicks cannot republish old search evidence", async () => {
  const { view, investigation, field, client, calls } = investigationHarness();
  field("search-form").fire("submit");
  field("island").value = "0";
  field("island").fire("input");
  assert.equal(calls[0].args.signal.aborted, true);
  field("search-form").fire("submit");
  assert.equal(calls.length, 1, "new scope cannot replace a still-running cancelled read");
  calls[0].reject(new Error("old source failure"));
  await flush();
  assert.doesNotMatch(field("search-status").textContent, /old source failure/);
  field("search-form").fire("submit");
  calls[1].resolve([{ ...historicalHit, island_id: 0 }]);
  await flush();
  const hit = field("search-results").children[0];
  assert.match(field("search-status").textContent, /island 0/);
  hit.children[0].fire("click");
  investigation.setSource(null, null);
  assert.equal(view.hidden, true);
  assert.equal(calls[2].args.signal.aborted, true);
  investigation.setSource(client, "42");
  calls[2].resolve([historicalHit]);
  await flush();
  hit.children[0].fire("click");
  assert.equal(calls.length, 3);
  assert.equal(field("context-results").children.length, 0);
  assert.equal(field("search-results").children.length, 0);
  field("context-form").fire("submit");
  view.open = false;
  view.fire("toggle");
  assert.equal(calls[3].args.signal.aborted, true);
});

test("repeated searches retain one actual read and edited scopes wait for cancellation to finish", async () => {
  const { field, calls, timers } = investigationHarness();
  const submit = field("search-form").querySelector('button[type="submit"]');
  field("query").value = "extinction";
  field("search-form").fire("submit");
  for (let i = 0; i < 100; i++) field("search-form").fire("submit");
  assert.equal(calls.length, 1);
  assert.equal(submit.disabled, true);
  assert.equal(calls[0].args.signal.aborted, false, "duplicate submit must not invalidate the accepted search");
  field("query").value = "recovery";
  field("query").fire("input");
  for (let i = 0; i < 100; i++) field("search-form").fire("submit");
  assert.equal(calls.length, 1, "ignored abort must not accumulate HTTP reads");
  assert.equal(calls[0].args.signal.aborted, true);
  assert.equal(submit.disabled, true);
  assert.match(field("search-status").textContent, /Cancelling.*outstanding read.*submit the current inputs/);
  calls[0].resolve([historicalHit]);
  await flush();
  assert.equal(field("search-results").children.length, 0);
  assert.equal(submit.disabled, false);
  assert.equal(calls.length, 1, "a cancelled search never queues an automatic replacement");
  assert.equal(timers.size, 0);
  field("search-form").fire("submit");
  assert.equal(calls[1].args.query, "recovery");
  calls[1].resolve([{ ...historicalHit, kind: "recovery", human_text: "Recovered population." }]);
  await flush();
  assert.match(field("search-results").children[0].textContent, /Recovered population/);
  assert.equal(timers.size, 0);
});

test("search and context each hold their slot across reconnect and panel closure until the old reads settle", async () => {
  const { view, investigation, client, field, calls } = investigationHarness();
  field("search-form").fire("submit");
  field("center").value = "10";
  field("context-form").fire("submit");
  assert.deepEqual(calls.map((call) => call.kind), ["search", "around"]);
  investigation.setSource(null, null);
  assert.ok(calls.every((call) => call.args.signal.aborted));
  investigation.setSource(client, "42");
  for (let i = 0; i < 100; i++) {
    field("search-form").fire("submit");
    field("context-form").fire("submit");
  }
  assert.equal(calls.length, 2, "replacement owner inherits both occupied operation slots");
  calls[0].resolve([historicalHit]);
  calls[1].reject(new Error("old owner is gone"));
  await flush();
  assert.equal(field("search-results").children.length, 0);
  assert.equal(field("context-results").children.length, 0);
  assert.doesNotMatch(field("context-status").textContent, /old owner/);
  field("search-form").fire("submit");
  field("context-form").fire("submit");
  assert.equal(calls[2].args.sessionId, "42");
  assert.equal(calls[3].args.sessionId, "42");
  view.open = false;
  view.fire("toggle");
  assert.equal(calls[2].args.signal.aborted, true);
  assert.equal(calls[3].args.signal.aborted, true);
  calls[2].resolve([historicalHit]);
  calls[3].resolve([historicalHit]);
  await flush();
  field("search-form").fire("submit");
  field("context-form").fire("submit");
  assert.equal(calls.length, 4, "closed panels refuse even programmatic submissions");
  for (const id of ["search-form", "context-form"]) {
    assert.equal(field(id).querySelector('button[type="submit"]').disabled, true);
  }
  view.open = true;
  view.fire("toggle");
  for (const id of ["search-form", "context-form"]) {
    assert.equal(field(id).querySelector('button[type="submit"]').disabled, false);
  }
  field("context-form").fire("submit");
  calls[4].resolve([]);
  await flush();
  assert.match(field("context-status").textContent, /0 events returned/);
});

test("timed-out investigation reads visibly request cancellation without freeing slots or accepting late rows", async () => {
  const { field, calls, expireReads, timers } = investigationHarness();
  field("search-form").fire("submit");
  field("context-form").fire("submit");
  expireReads();
  assert.ok(calls.every((call) => call.args.signal.aborted));
  for (const lane of ["search", "context"]) {
    assert.match(field(`${lane}-status`).textContent, /took too long.*outstanding read to finish/);
    assert.equal(field(`${lane}-form`).querySelector('button[type="submit"]').disabled, true);
    for (let i = 0; i < 100; i++) field(`${lane}-form`).fire("submit");
  }
  assert.equal(calls.length, 2, "a timeout is not evidence that its underlying read has stopped");
  calls[0].resolve([historicalHit]);
  calls[1].reject(new Error("transport aborted"));
  await flush();
  for (const lane of ["search", "context"]) {
    assert.equal(field(`${lane}-results`).children.length, 0);
    assert.match(field(`${lane}-status`).textContent, /timed out.*Submit.*retry/);
    assert.equal(field(`${lane}-form`).querySelector('button[type="submit"]').disabled, false);
  }
  assert.equal(timers.size, 0);
  assert.equal(calls.length, 2, "retry remains explicit");
  field("search-form").fire("submit");
  calls[2].resolve([historicalHit]);
  await flush();
  assert.match(field("search-results").children[0].textContent, /Original detector text/);
});

test("context row actions cannot change the active request's center while it is still running", async () => {
  const { field, calls } = investigationHarness();
  field("search-form").fire("submit");
  calls[0].resolve([historicalHit, { ...historicalHit, tick: "9007199254740994" }]);
  await flush();
  const rows = field("search-results").children;
  rows[0].children[0].fire("click");
  for (let i = 0; i < 100; i++) rows[1].children[0].fire("click");
  assert.equal(calls.length, 2);
  assert.equal(field("center").value, historicalHit.tick);
  assert.equal(calls[1].args.signal.aborted, false);
  calls[1].resolve([{ ...historicalHit, score: null }]);
  await flush();
  rows[1].children[0].fire("click");
  assert.equal(calls.length, 3);
  assert.equal(field("center").value, "9007199254740994");
  assert.equal(calls[2].args.tick, "9007199254740994");
  calls[2].resolve([]);
  await flush();
});

test("timeline renderer names its exact observation, preserves canonical text, and distinguishes gaps from display retention", () => {
  const view = panel();
  const controller = new NarrativeController();
  const value = page({ earliest: "3", latest: "52" });
  value.payload.events.at(-1).record.humanText = "<script>canonical text is never HTML</script>";
  controller.accept(value);
  controller.frameIdentity = identity({ publicationRevision: "26", tick: "12" });
  renderNarrative(view, controller);
  const list = view.querySelector("#remote-events");
  assert.equal(list.children.length, 48);
  assert.equal(list.children.at(-1).textContent, "#52 · tick 10: <script>canonical text is never HTML</script>");
  assert.match(view.querySelector("#narrative-source").textContent, /observed tick 10, publication 24/);
  assert.match(view.querySelector("#narrative-source").textContent, /Latest world observation: tick 12, publication 26/);
  assert.match(view.querySelector("#narrative-gap").textContent, /events 1–2 are no longer retained/);
  assert.match(view.querySelector("#narrative-retention").textContent, /2 older viewed events/);
  assert.match(view.querySelector("#narrative-retention").textContent, /does not confirm durable/);
  const last = list.lastElementChild;
  renderNarrative(view, controller);
  assert.equal(list.lastElementChild, last, "status updates must not rebuild unchanged scientific rows");
  controller.reset();
  controller.accept(page({ latest: "0" }));
  renderNarrative(view, controller);
  assert.equal(list.children.length, 0);
  assert.match(view.querySelector("#narrative-status").textContent, /No scientific narrative events/);
  assert.match(view.querySelector("#narrative-retention").textContent, /Source retains no events/);
});

test("identical event ordinals from a replacement session never reuse old-owner prose", () => {
  const view = panel();
  const controller = new NarrativeController();
  controller.accept(page());
  renderNarrative(view, controller);
  const prior = view.querySelector("#remote-events").lastElementChild;
  // Do not render the empty reset in this test: source identity itself must
  // invalidate reuse even when a render consumer coalesces the intermediate state.
  controller.reset();
  const next = page({ source: identity({ sessionId: "2" }) });
  next.payload.events.at(-1).record.humanText = "A different world's canonical narrative.";
  controller.accept(next);
  renderNarrative(view, controller);
  assert.notEqual(view.querySelector("#remote-events").lastElementChild, prior);
  assert.match(view.querySelector("#remote-events").lastElementChild.textContent, /different world's/);
  assert.equal(view.dataset.sessionId, "2");
});

test("recorded populations compare exact shared ticks and preserve full-width count deltas across stored runs", async () => {
  const h = investigationHarness(), { field, calls } = h;
  const shared = "9007199254740993", end = "18446744073709551615";
  choosePopulation(h);
  field("population-load").fire("click");
  const base = storedPopulation(["10", shared, end]);
  calls[0].resolve(base);
  await flush();
  field("comparison-pin").fire("click");
  assert.equal(field("comparison-load").disabled, true);
  field("run").value = storedRun(1).run_id;
  field("run").fire("input");
  field("island").value = "1";
  field("island").fire("input");
  field("population-limit").value = "256";
  field("population-limit").fire("change");
  assert.equal(field("comparison-load").disabled, false);
  field("comparison-load").fire("click");
  assert.equal(calls.length, 2);
  assert.deepEqual({ ...calls[1].args, signal: undefined }, {
    sessionId: SESSION, runId: storedRun(1).run_id, islandId: "1", limit: 64, throughTick: end, signal: undefined,
  });
  const target = storedPopulation(["9007199254740992", shared], {
    run_id: storedRun(1).run_id, island_id: 1, through_tick: end,
  });
  Object.assign(target.ticks[1], { agent_count: "9007199254740994", births: "0", average_health: 0.5 });
  calls[1].resolve(target);
  await flush();
  const status = field("comparison-status").textContent;
  assert.ok(status.includes(storedRun().run_id) && status.includes(storedRun(1).run_id));
  assert.match(status, /Shared ticks: 1. 2 ticks appear only in the baseline window and 1 only in the selected window/);
  const cells = () => field("comparison-results").children[0].children[2].children.map(
    (tr) => tr.children.map((td) => td.textContent));
  assert.deepEqual(cells(), [[shared, "9007199254740993", "9007199254740994", "+1"]]);
  field("comparison-metric").value = "births";
  field("comparison-metric").fire("change");
  assert.deepEqual(cells(), [[shared, "2", "0", "-2"]]);
  field("comparison-metric").value = "average_health";
  field("comparison-metric").fire("change");
  assert.deepEqual(cells(), [[shared, "0.75", "0.5", "-0.25"]]);
  assert.equal(calls.length, 2, "changing metrics reuses the two validated windows");
  field("comparison-clear").fire("click");
  assert.equal(field("comparison-results").children.length, 0);
  assert.equal(field("population-results").children.length, 1);
});

test("disjoint recorded windows yield no pairs, and closing or changing the owner discards the baseline", async () => {
  const h = investigationHarness(), { field, calls } = h;
  choosePopulation(h);
  field("population-load").fire("click");
  calls[0].resolve(storedPopulation(["10", "30"]));
  await flush();
  field("comparison-pin").fire("click");
  field("island").value = "1";
  field("island").fire("input");
  field("comparison-load").fire("click");
  calls[1].resolve(storedPopulation(["11", "29"], { island_id: 1, through_tick: "30" }));
  await flush();
  assert.match(field("comparison-status").textContent, /Shared ticks: 0. 2 ticks appear only in the baseline window and 2 only in the selected window/);
  assert.equal(field("comparison-results").children.length, 0);

  field("comparison-load").fire("click");
  h.investigation.setSource(h.client, "9");
  assert.equal(calls[2].args.signal.aborted, true);
  calls[2].resolve(storedPopulation(["10"], { island_id: 1, through_tick: "30" }));
  await flush();
  assert.equal(field("comparison-clear").disabled, true);
  assert.equal(field("comparison-results").children.length, 0);
  field("population-load").fire("click");
  calls[3].resolve(storedPopulation(["10"], { island_id: 1 }));
  await flush();
  field("comparison-pin").fire("click");
  assert.equal(field("comparison-clear").disabled, false);
  h.view.open = false;
  h.view.fire("toggle");
  assert.equal(field("comparison-clear").disabled, true);
});

function comparisonEvidence() {
  const baseline = storedPopulation(["10", "9007199254740993"]);
  const selected = storedPopulation(["9007199254740993"], { island_id: 1, through_tick: "9007199254740993" });
  selected.ticks[0].agent_count = "18446744073709551615";
  return { schema: "scriptbots.recorded-population-comparison.v1", session_id: SESSION, baseline, selected };
}

test("portable population evidence validates both complete windows and refuses ambiguity or fabricated comparisons", () => {
  const sample = comparisonEvidence();
  sample.selected.ticks[0].total_energy = Number.MAX_VALUE;
  const text = JSON.stringify(sample);
  const result = parsePopulationEvidence(text);
  assert.equal(result.sessionId, SESSION);
  assert.deepEqual(result.baseline, sample.baseline);
  assert.deepEqual(result.selected, sample.selected);
  for (const invalid of [
    text.replace('"session_id":', '"session_id":"1","session_id":'),
    text.replace('"island_id":1', '"island_id":1.00000000000000001'),
    text.replace('"row_limit":64', '"row_limit":"64"'),
    text.replace('"tick":"10"', '"tick":10'),
    text.replace('"truncated":false', '"truncated":true'),
    text.replace('"schema":', '"control":true,"schema":'),
    text.replace(SESSION, "0" + SESSION),
    JSON.stringify({ ...sample, selected: sample.baseline }),
    JSON.stringify({ ...sample, baseline: { ...sample.baseline, ticks: [] } }),
    text + " ".repeat(265 * 1024),
  ]) assert.throws(() => parsePopulationEvidence(invalid));
});

test("offline population review cancels a stalled file and ignores late completions after replacement and closure", () => {
  const h = investigationHarness(), readers = [], timers = new Map();
  const field = h.field, document = { ...h.view.ownerDocument, getElementById: field };
  const element = (suffix) => field("population-evidence" + suffix);
  element("").open = true;
  bindOfflinePopulationEvidence(document, {
    createReader() {
      const reader = { abort() { this.aborted = true; }, readAsArrayBuffer() {} };
      readers.push(reader);
      return reader;
    },
    scheduleTimeout(callback) { const id = readers.length; timers.set(id, callback); return id; },
    cancelTimeout(id) { timers.delete(id); },
  });
  const bytes = new TextEncoder().encode(JSON.stringify(comparisonEvidence())).buffer;
  const select = () => { element("-file").files = [{ size: bytes.byteLength }]; element("-file").fire("change"); };
  const complete = (reader) => { reader.result = bytes; reader.onloadend(); };
  select(); select();
  assert.ok(readers[0].aborted);
  complete(readers[0]);
  assert.equal(element("-results").children.length, 0);
  timers.get(2)();
  assert.match(element("-status").textContent, /timed out/);
  complete(readers[1]);
  assert.equal(element("-results").children.length, 0);
  select(); complete(readers[2]);
  assert.match(element("-status").textContent, new RegExp(SESSION));
  const cells = element("-results").children[0].children[2].children[0].children.map((cell) => cell.textContent);
  assert.deepEqual(cells, ["9007199254740993", "9007199254740993", "18446744073709551615", "+18437736874454810622"]);
  select();
  element("").open = false; element("").fire("toggle");
  complete(readers[3]);
  assert.equal(element("-results").children.length, 0);
  assert.equal(element("-status").textContent, "");
});
