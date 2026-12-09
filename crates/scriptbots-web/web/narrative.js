import { readStudyJson } from "./study-report.js";
import { RemoteFrameTracker, NARRATIVE_RUN_PAGE_SIZE, validateNarrativeRunCatalog,
  NARRATIVE_ISLAND_PAGE_SIZE, validateNarrativeIslandCatalog,
  NARRATIVE_POPULATION_PAGE_SIZE, MAX_NARRATIVE_POPULATION_PAGE_SIZE, validateNarrativePopulation } from "./remote.js";

// Narrative reads consume the same canonical pages as the remote stream. They
// never submit controls, drive the owner clock, or reconstruct detector prose.
export const NARRATIVE_ROW_LIMIT = 48;
const POPULATION_EVIDENCE_SCHEMA = "scriptbots.recorded-population-comparison.v1";
// Two 128 KiB wire windows and the enclosing record.
const MAX_POPULATION_EVIDENCE_BYTES = 264 * 1024;
const REFRESH_MS = 250;
const INVESTIGATION_TIMEOUT_MS = 15_000;
const IDENTITY_FIELDS = ["sessionId", "publicationRevision", "scientificRevision",
  "controlRevision", "configRevision", "tick"];
const encoder = new TextEncoder();
const POPULATION_METRICS = { agent_count: "Population", births: "Births", deaths: "Deaths",
  total_energy: "Total energy", average_energy: "Mean energy", average_health: "Mean health" };

function decimal(value, bits = 64) {
  if (typeof value !== "string" || value.length > (bits === 128 ? 39 : 20)
      || !/^(0|[1-9][0-9]*)$/.test(value) || BigInt(value) >= (1n << BigInt(bits))) {
    throw new Error("Narrative identities must be exact canonical decimal strings");
  }
  return BigInt(value);
}

function identity(value) {
  for (const field of IDENTITY_FIELDS) decimal(value?.[field], field === "sessionId" ? 128 : 64);
  return { ...value };
}

function boundedText(value, maximum) {
  return typeof value === "string" && value.length <= maximum && encoder.encode(value).length <= maximum;
}

/** Validate the scientific values rendered below, in addition to stream cursors. */
export function validateNarrativePage(frame) {
  if (frame?.schema !== "scriptbots.remote-frame.v2" || frame.kind !== "events") {
    throw new Error("Unsupported scientific narrative page");
  }
  identity(frame.identity);
  const page = frame.payload;
  if (!Array.isArray(page?.events) || page.events.length > 64) throw new Error("Narrative page exceeds its record bound");
  const after = decimal(page.afterEvent), earliest = decimal(page.earliestRetained), latest = decimal(page.latestEvent);
  const start = after + 1n > earliest ? after + 1n : earliest;
  const remaining = latest >= start ? latest - start + 1n : 0n;
  if (page.events.length !== Number(remaining > 64n ? 64n : remaining)) {
    throw new Error("Narrative page omits records before its declared latest event");
  }
  for (const { record } of page.events) {
    if (!record || record.schemaVersion !== 1 || !boundedText(record.humanText, 4096)
        || !boundedText(record.metric, 256) || !boundedText(record.kind, 64)
        || (record.subject !== null && !boundedText(record.subject, 256))
        || ![record.before, record.after, record.magnitude, record.score, record.severity].every(Number.isFinite)
        || record.severity < 0 || record.severity > 1 || !Array.isArray(record.window) || record.window.length !== 2
        || decimal(record.window[0]) > decimal(record.window[1]) || decimal(record.window[1]) > decimal(frame.identity.tick)
        || decimal(record.tick) > decimal(frame.identity.tick)) {
      throw new Error("Narrative record has invalid scientific values or text bounds");
    }
  }
  return frame;
}

/** One bounded timeline for the active owner; reconnect keeps its consumed cursor. */
export class NarrativeController {
  constructor({ read, onChange = () => {}, onFrame = () => {}, now = () => performance.now() } = {}) {
    this.read = read;
    this.onChange = onChange;
    this.onFrame = onFrame;
    this.now = now;
    this.enabled = true;
    this.pending = null;
    this.token = 0;
    this.reset();
  }

  reset(mode = "local") {
    this.token += 1;
    this.mode = mode;
    this.ownerGeneration = null;
    this.sessionId = null;
    this.frameIdentity = null;
    this.pageIdentity = null;
    this.tracker = new RemoteFrameTracker(["events"]);
    this.rows = [];
    this.earliestRetained = "1";
    this.latestEvent = "0";
    this.lastReadRevision = null;
    this.lastStarted = -Infinity;
    this.lastGap = null;
    this.missingEvents = 0n;
    this.omittedRows = 0n;
    this.error = null;
    this.connection = mode === "remote" ? "Waiting for server history." : null;
    this.onChange(this);
  }

  get afterEvent() { return String(this.tracker.afterEvent); }
  get hasMore() { return this.tracker.afterEvent < BigInt(this.latestEvent); }

  setEnabled(enabled) {
    if (this.enabled === Boolean(enabled)) return;
    this.enabled = Boolean(enabled);
    this.onChange(this);
  }

  setConnection(message) {
    this.connection = message;
    this.onChange(this);
  }

  /** Observe a canonical publication; extra presentation frames do not add reads. */
  observe(frame, generation) {
    const observed = identity(frame?.identity);
    if ((this.ownerGeneration !== null && this.ownerGeneration !== generation)
        || (this.sessionId !== null && this.sessionId !== observed.sessionId)) this.reset(this.mode);
    this.ownerGeneration = generation;
    if (this.sessionId === null) {
      this.tracker.acknowledge(observed.sessionId);
      this.sessionId = observed.sessionId;
    }
    if (this.frameIdentity && BigInt(observed.publicationRevision) < BigInt(this.frameIdentity.publicationRevision)) return;
    const changed = this.frameIdentity?.publicationRevision !== observed.publicationRevision;
    this.frameIdentity = observed;
    if (changed) this.onFrame(this);
    if (this.mode === "local") void this.refresh();
  }

  /** Consume synchronously before the socket returns its per-channel credit. */
  accept(frame) {
    validateNarrativePage(frame);
    const tracker = this.sessionId === null ? new RemoteFrameTracker(["events"]) : this.tracker;
    if (this.sessionId === null) tracker.acknowledge(frame.identity.sessionId);
    const accepted = tracker.accept(frame, (value) => {
      const page = value.payload;
      if (page.gap) {
        this.lastGap = { ...page.gap };
        this.missingEvents += BigInt(page.gap.lastMissing) - BigInt(page.gap.firstMissing) + 1n;
      }
      this.rows.push(...page.events.map((event) => ({ sequence: event.sequence,
        record: { ...event.record, window: [...event.record.window] } })));
      const excess = Math.max(0, this.rows.length - NARRATIVE_ROW_LIMIT);
      if (excess) {
        this.rows.splice(0, excess);
        this.omittedRows += BigInt(excess);
      }
      this.earliestRetained = page.earliestRetained;
      this.latestEvent = page.latestEvent;
      this.pageIdentity = identity(value.identity);
      this.lastReadRevision = value.identity.publicationRevision;
      this.error = null;
    });
    if (accepted) {
      this.tracker = tracker;
      this.sessionId = frame.identity.sessionId;
      this.onChange(this);
    }
    return accepted;
  }

  /** At most one page per 250 ms, including a paused owner's retained backlog. */
  async refresh(force = false) {
    if (this.mode !== "local" || !this.enabled || !this.frameIdentity || this.pending
        || this.now() - this.lastStarted < REFRESH_MS) return false;
    const alreadyRead = this.lastReadRevision !== null
      && BigInt(this.lastReadRevision) >= BigInt(this.frameIdentity.publicationRevision);
    if (!force && alreadyRead && (!this.hasMore || this.error)) return false;
    const request = { token: this.token, afterEvent: this.afterEvent, identity: { ...this.frameIdentity } };
    this.pending = request;
    this.lastStarted = this.now();
    this.error = null;
    this.onChange(this);
    try {
      if (typeof this.read !== "function") throw new Error("This browser package does not expose scientific narrative history");
      const page = await this.read(request.afterEvent, request.identity.sessionId);
      if (request.token !== this.token) return false;
      for (const field of IDENTITY_FIELDS.slice(1)) {
        if (decimal(page?.identity?.[field]) < decimal(request.identity[field])) {
          throw new Error("Narrative response is older than the requested owner publication");
        }
      }
      return this.accept(page);
    } catch (error) {
      if (request.token !== this.token) return false;
      this.error = String(error?.message || error).slice(0, 512);
      this.lastReadRevision = request.identity.publicationRevision;
      this.onChange(this);
      return false;
    } finally {
      if (this.pending === request) this.pending = null;
      if (request.token === this.token) this.onChange(this);
    }
  }
}

function setText(element, text) { if (element && element.textContent !== text) element.textContent = text; }

function showPopulationComparison(document, output, status, baseline, current, metric, includeUnpaired = false) {
  output.replaceChildren();
  if (!baseline) {
    status.textContent = "No baseline pinned.";
    return;
  }
  const identify = (p) => `run ${p.run_id} · island ${p.island_id}`;
  const firstTick = baseline.ticks[0].tick, lastTick = baseline.ticks.at(-1).tick;
  const origin = `Pinned ${identify(baseline)}, ${baseline.ticks.length} recorded at ticks ${firstTick}–${lastTick}.`;
  if (!current) {
    status.textContent = `${origin} Load another recorded run or island to compare.`;
    return;
  }
  const baselineByTick = new Map(baseline.ticks.map((row) => [row.tick, row]));
  const pairs = current.ticks.filter((row) => baselineByTick.has(row.tick));
  status.textContent = `${origin} Selected ${identify(current)}. Shared ticks: ${pairs.length}. `
    + `${baseline.ticks.length - pairs.length} ticks appear only in the baseline window and ${current.ticks.length - pairs.length} only in the selected window.`;
  const selectedByTick = new Map(current.ticks.map((row) => [row.tick, row]));
  const ticks = includeUnpaired ? [...new Set([...baselineByTick.keys(), ...selectedByTick.keys()])]
    .sort((left, right) => BigInt(left) < BigInt(right) ? -1 : left === right ? 0 : 1) : pairs.map((row) => row.tick);
  if (!ticks.length) return;
  const table = document.createElement("table"), caption = document.createElement("caption");
  caption.textContent = `${POPULATION_METRICS[metric]} at ${includeUnpaired ? "all" : "shared"} recorded ticks`;
  table.append(caption);
  const head = document.createElement("thead"), header = document.createElement("tr");
  for (const label of ["Tick", "Baseline", "Selected", "Selected − baseline"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    header.append(th);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  for (const tick of ticks) {
    const left = baselineByTick.get(tick)?.[metric], right = selectedByTick.get(tick)?.[metric];
    let delta = "—";
    if (left !== undefined && right !== undefined) {
      const difference = typeof left === "string" ? BigInt(right) - BigInt(left) : right - left;
      delta = typeof difference === "number" && !Number.isFinite(difference) ? "Outside numeric range"
        : (difference > 0 ? "+" : "") + String(difference);
    }
    const tr = document.createElement("tr");
    for (const text of [tick, left ?? "No row", right ?? "No row", delta]) {
      const cell = document.createElement("td");
      cell.textContent = String(text);
      tr.append(cell);
    }
    body.append(tr);
  }
  table.append(body);
  output.append(table);
}

/** Imported windows describe the file's source. They never seed a live owner or its comparison baseline. */
export function parsePopulationEvidence(text) {
  if (typeof text !== "string" || text.length > MAX_POPULATION_EVIDENCE_BYTES
      || encoder.encode(text).length > MAX_POPULATION_EVIDENCE_BYTES) throw new Error("Population evidence exceeds its file-size bound.");
  const record = readStudyJson(text, (raw, key) => {
    if ((key === "island_id" || key === "row_limit") && !/^(0|[1-9][0-9]*)$/.test(raw)) {
      throw new Error("Population evidence requires exact numeric island and page-size fields.");
    }
    return Number(raw);
  });
  const keys = ["schema", "session_id", "baseline", "selected"];
  if (record?.schema !== POPULATION_EVIDENCE_SCHEMA || Object.keys(record).length !== keys.length
      || !keys.every((key) => Object.hasOwn(record, key))) throw new Error("Unrecognized population comparison file.");
  decimal(record.session_id, 128);
  const window = (page) => validateNarrativePopulation(page, { runId: page?.run_id, islandId: String(page?.island_id),
    throughTick: page?.through_tick, limit: page?.row_limit });
  const baseline = window(record.baseline), selected = window(record.selected);
  if (!baseline.ticks.length || (baseline.run_id === selected.run_id && baseline.island_id === selected.island_id)) {
    throw new Error("The file requires a populated baseline and two distinct run/island selections.");
  }
  return { sessionId: record.session_id, baseline, selected };
}

export function bindOfflinePopulationEvidence(document, {
  createReader = () => new FileReader(), scheduleTimeout = setTimeout, cancelTimeout = clearTimeout,
} = {}) {
  const field = (id) => document.getElementById?.("population-evidence" + id);
  const panel = field("");
  if (!panel) return;
  const fileInput = field("-file"), status = field("-status"), summary = field("-summary");
  const output = field("-results"), select = field("-metric"), clear = field("-clear"), unpaired = field("-unpaired");
  let active = null, evidence = null;
  function stop() {
    const operation = active;
    active = null;
    if (operation) {
      cancelTimeout(operation.timer);
      operation.reader.abort();
    }
  }
  function reset() {
    stop();
    evidence = null;
    clear.disabled = true;
    fileInput.value = "";
    select.disabled = true;
    unpaired.disabled = true;
    unpaired.checked = false;
    output.replaceChildren();
    summary.textContent = "";
    status.textContent = "";
  }
  function draw() {
    if (!evidence) return;
    const metric = Object.hasOwn(POPULATION_METRICS, select.value) ? select.value : "agent_count";
    showPopulationComparison(document, output, summary, evidence.baseline, evidence.selected, metric, unpaired.checked);
    const window = (page) => `${page.through_tick === null ? "newest window" : "through tick " + page.through_tick}, `
      + `${page.ticks.length} of up to ${page.row_limit} rows. `
      + (page.truncated ? `Older summaries were omitted through tick ${page.next_through_tick}.` : "No older summary was observed.");
    summary.textContent += ` Baseline ${window(evidence.baseline)} Selected ${window(evidence.selected)}`;
  }
  function read(file) {
    reset();
    if (!file || !panel.open) return;
    if (!Number.isSafeInteger(file.size) || file.size < 1 || file.size > MAX_POPULATION_EVIDENCE_BYTES) {
      status.textContent = `Choose a nonempty comparison file of at most ${MAX_POPULATION_EVIDENCE_BYTES} bytes.`;
      return;
    }
    try {
      const reader = createReader(), operation = { reader, timer: null };
      active = operation;
      clear.disabled = false;
      status.textContent = "Reading comparison file…";
      operation.timer = scheduleTimeout(() => {
        if (active !== operation) return;
        reset();
        status.textContent = "The file read timed out. Choose the file again to retry.";
      }, INVESTIGATION_TIMEOUT_MS);
      reader.onloadend = () => {
        if (active !== operation) return;
        active = null;
        cancelTimeout(operation.timer);
        try {
          if (reader.error) throw reader.error;
          if (!(reader.result instanceof ArrayBuffer) || reader.result.byteLength !== file.size) {
            throw new Error("The file size changed while reading.");
          }
          evidence = parsePopulationEvidence(new TextDecoder("utf-8", { fatal: true }).decode(reader.result));
          select.disabled = false;
          unpaired.disabled = false;
          status.textContent = `File-declared owner session ${evidence.sessionId}. Both windows come from the selected file.`;
          draw();
        } catch (error) {
          reset();
          status.textContent = String(error?.message || error).slice(0, 512);
        }
      };
      reader.readAsArrayBuffer(file);
    } catch (error) {
      reset();
      status.textContent = String(error?.message || error).slice(0, 512);
    }
  }
  fileInput.addEventListener("change", () => read(fileInput.files?.[0]));
  select.addEventListener("change", draw);
  unpaired.addEventListener("change", draw);
  clear.addEventListener("click", reset);
  panel.addEventListener("toggle", () => { if (!panel.open) reset(); });
  reset();
}

/** Search server history independently of live stream ordinals and checkpoint replay. */
export function bindNarrativeInvestigation(panel, {
  scheduleTimeout = setTimeout, cancelTimeout = clearTimeout,
} = {}) {
  if (!panel) return { setSource() {} };
  const field = (id) => panel.querySelector(`#narrative-${id}`);
  const value = (id) => field(id).value.trim();
  const document = panel.ownerDocument;
  bindOfflinePopulationEvidence(document);
  let downloadUrl = null;
  function releaseDownload() {
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = null;
  }
  if (!value("population-limit")) field("population-limit").value = String(NARRATIVE_POPULATION_PAGE_SIZE);
  let client = null, sessionId = null;
  const search = { status: field("search-status"), list: field("search-results"), generation: 0,
    submit: field("search-form").querySelector('button[type="submit"]') };
  const context = { status: field("context-status"), list: field("context-results"), generation: 0,
    submit: field("context-form").querySelector('button[type="submit"]') };
  const catalog = { page: null, cursor: null, request: null, generation: 0, error: null, chosen: null };
  const islands = { page: null, cursor: null, request: null, generation: 0, error: null, chosen: null };
  // Keep bounded cursor metadata for Back, never a growing cache of historical rows.
  const populationHistoryLimit = 64;
  let baseline = null, comparisonView = null;
  const population = { page: null, request: null, generation: 0, error: null, back: [] };
  const ready = () => client && sessionId !== null && panel.open && !panel.hidden;
  function populationScope() {
    const runId = value("run"), islandId = value("island"), limit = Number(value("population-limit"));
    if (!/^[0-9a-f]{32}$/.test(runId) || runId === "0".repeat(32)
        || !Number.isSafeInteger(limit) || limit < 1 || limit > MAX_NARRATIVE_POPULATION_PAGE_SIZE) return null;
    try { decimal(islandId, 32); } catch { return null; }
    return { runId, islandId, limit };
  }
  function populationSelection() {
    const scope = populationScope(), throughTick = value("population-through") || null;
    if (!scope) return null;
    try { if (throughTick !== null) decimal(throughTick); } catch { return null; }
    return { ...scope, throughTick };
  }
  function populationMatchesScope(scope, page) {
    return scope && page && scope.runId === page.run_id
      && Number(scope.islandId) === page.island_id && scope.limit === page.row_limit;
  }
  function comparisonTarget(scope) {
    return scope && baseline && (scope.runId !== baseline.run_id || Number(scope.islandId) !== baseline.island_id);
  }
  function renderComparison(scope, page) {
    const target = comparisonTarget(scope);
    field("comparison-pin").disabled = !ready() || !!population.request || !page?.ticks.length || page === baseline;
    field("comparison-load").disabled = !ready() || !!population.request || !target;
    field("comparison-clear").disabled = !baseline;
    const selectedMetric = value("comparison-metric");
    const metric = Object.hasOwn(POPULATION_METRICS, selectedMetric) ? selectedMetric : "agent_count";
    const current = target && populationMatchesScope(scope, page) ? page : null;
    field("comparison-export").disabled = !ready() || !!population.request || !current;
    if (comparisonView?.baseline === baseline && comparisonView.page === current && comparisonView.metric === metric) return;
    releaseDownload();
    field("comparison-export-status").textContent = "";
    comparisonView = { baseline, page: current, metric };
    const output = field("comparison-results"), status = field("comparison-status");
    showPopulationComparison(document, output, status, baseline, current, metric);
  }
  function renderPopulation() {
    const scope = populationScope(), query = populationSelection(), page = population.page;
    renderComparison(scope, page);
    const canNavigate = ready() && !population.request && populationMatchesScope(scope, page);
    field("population-load").disabled = !ready() || !query || !!population.request;
    field("population-older").disabled = !canNavigate || page.next_through_tick === null;
    field("population-back").disabled = !canNavigate || !population.back.length;
    field("population-newest").disabled = !ready() || !scope || !!population.request;
    field("population-cancel").disabled = !population.request
      || population.request.generation !== population.generation || population.request.timedOut;
    if (population.renderedPage !== page) {
      const output = field("population-results");
      output.replaceChildren();
      if (page?.ticks.length) {
        const table = document.createElement("table");
        const caption = document.createElement("caption");
        caption.textContent = `Recorded population · run ${page.run_id} · island ${page.island_id}`;
        table.append(caption);
        const head = document.createElement("thead"), header = document.createElement("tr");
        for (const label of ["Tick", "Population", "Births", "Deaths", "Total energy", "Mean energy", "Mean health", "Epoch", "Closed", "Events"]) {
          const cell = document.createElement("th");
          cell.scope = "col";
          cell.textContent = label;
          header.append(cell);
        }
        head.append(header);
        table.append(head);
        const body = document.createElement("tbody");
        for (const row of page.ticks) {
          const tr = document.createElement("tr");
          for (const key of ["tick", "agent_count", "births", "deaths", "total_energy", "average_energy", "average_health", "epoch", "closed"]) {
            const cell = document.createElement("td");
            cell.textContent = String(row[key]);
            tr.append(cell);
          }
          const action = document.createElement("td");
          action.append(button("Events at tick", () => {
            if (!ready() || population.page !== page || context.request
                || !populationMatchesScope(populationScope(), page)) return;
            field("center").value = row.tick;
            void run(context, { runId: page.run_id, islandId: String(page.island_id),
              tick: row.tick, window: value("window") });
          }));
          tr.append(action);
          body.append(tr);
        }
        table.append(body);
        output.append(table);
      }
      population.renderedPage = page;
    }
    let message = !scope ? "Choose an exact stored run and island to read their recorded population."
      : page ? `Run ${page.run_id} · island ${page.island_id} · ${page.ticks.length} recorded summaries.`
        + (page.through_tick === null ? " Newest recorded window." : ` Window through tick ${page.through_tick} inclusive.`)
        + (page.ticks.length ? ` Actual ticks ${page.ticks[0].tick}–${page.ticks.at(-1).tick}.`
          : page.through_tick === null ? " This island has no retained population summaries."
            : " No retained population summaries were observed at or before this tick.")
        + (page.truncated ? ` Older summaries were omitted; load Older summaries to continue through tick ${page.next_through_tick}.`
          : " No older summary was observed beyond this window.")
      : "Load recorded summaries for this exact population, optionally through a selected tick.";
    if (scope && !query) message += " Enter an unsigned whole tick, or leave it blank for the newest summaries.";
    else if (page && query && page.through_tick !== query.throughTick) {
      message += " The displayed observations are retained from the previous window; Load applies the entered tick.";
    }
    if (population.request) message = population.request.timedOut
      ? "Population history took too long; cancellation was requested. Waiting for the outstanding read to finish before retrying."
      : population.request.generation === population.generation
        ? `Reading recorded population for run ${population.request.query.runId} · island ${population.request.query.islandId}`
          + (population.request.query.throughTick === null ? " · newest summaries…" : ` · through tick ${population.request.query.throughTick}…`)
        : "Cancelling the previous population read. Waiting for it to finish before another read can start.";
    else if (population.error) message = `Population history unavailable: ${population.error}.${page ? " Previous observed window retained; load again to retry." : ""}`;
    field("population-status").textContent = message;
  }
  function resetPopulation(keepThrough = false) {
    population.generation += 1;
    population.request?.abort.abort();
    population.page = null;
    population.error = null;
    population.back = [];
    if (!keepThrough) field("population-through").value = "";
    // Invalidating the view does not free an outstanding transport operation.
    renderPopulation();
  }
  async function loadPopulation({ throughTick = value("population-through") || null, navigation = "seek" } = {}) {
    const scope = populationScope();
    if (!ready() || !scope || population.request) return;
    try { if (throughTick !== null) decimal(throughTick); } catch { renderPopulation(); return; }
    const query = { ...scope, throughTick };
    field("population-through").value = throughTick ?? "";
    const request = { abort: new AbortController(), generation: population.generation,
      client, sessionId, query, timedOut: false, navigation, page: population.page, back: population.back.slice() };
    population.request = request;
    population.error = null;
    renderPopulation();
    const matchesSelection = () => {
      const selected = populationSelection();
      return request.generation === population.generation && request.client === client
        && request.sessionId === sessionId && ready() && selected
        && selected.runId === query.runId && selected.islandId === query.islandId && selected.limit === query.limit
        && selected.throughTick === query.throughTick;
    };
    const current = () => population.request === request && matchesSelection() && !request.timedOut;
    const timeout = scheduleTimeout(() => {
      if (population.request !== request) return;
      request.timedOut = true;
      request.abort.abort();
      renderPopulation();
    }, INVESTIGATION_TIMEOUT_MS);
    try {
      const result = await request.client.narrativePopulation({ ...query,
        sessionId: request.sessionId, signal: request.abort.signal });
      if (!current()) return;
      const page = validateNarrativePopulation(result, query);
      if (request.navigation === "back") population.back = request.back.slice(0, -1);
      else if (request.navigation === "newest" || !populationMatchesScope(query, request.page)) population.back = [];
      else if (request.page.through_tick !== page.through_tick) {
        population.back = [...request.back, request.page.through_tick].slice(-populationHistoryLimit);
      }
      population.page = page;
    } catch (error) {
      if (current()) population.error = String(error?.message || error).slice(0, 512);
    } finally {
      cancelTimeout(timeout);
      if (population.request === request) {
        population.request = null;
        if (request.timedOut && matchesSelection()) {
          population.error = "The previous read timed out; load explicitly to retry";
        }
      }
      renderPopulation();
    }
  }
  function renderReadState(view) {
    if (view.submit) view.submit.disabled = !ready() || !!view.request;
    if (!view.request) return;
    const request = view.request;
    view.status.textContent = request.timedOut
      ? "The query took too long; cancellation was requested. Waiting for the outstanding read to finish before another query can start."
      : request.generation !== view.generation
        ? "Cancelling the previous query. Waiting for the outstanding read to finish; then submit the current inputs again."
        : `Reading ${describeScope(request.query)}…`;
  }
  function renderScope() {
    const runId = value("run");
    const observed = catalog.chosen?.run_id === runId;
    field("run-scope").textContent = runId
      ? `Search source: stored run ${runId}.${observed ? " Chosen from this server's stored manifests." : " Queries verify this entered ID against the connected database."}`
      : "A blank run ID uses the server's default source. A database with multiple runs requires an explicit ID.";
    const islandId = value("island");
    const chosen = islands.chosen?.runId === runId && String(islands.chosen.island.island_id) === islandId;
    field("island-scope").textContent = islandId === ""
      ? "A blank island includes all available islands in the selected run."
      : `Search island: ${islandId}.${chosen ? " Chosen from this run's retained evidence." : " This entered ID has not been chosen from the current island catalog."}`;
  }
  function renderCatalog() {
    const select = field("runs-select"), page = catalog.page;
    if (catalog.renderedPage !== page) {
      const selected = select.value;
      select.replaceChildren();
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = page ? (page.runs.length ? "Choose a stored run" : "No stored runs on this page")
        : "Refresh to find stored runs";
      select.append(placeholder);
      for (const run of page?.runs ?? []) {
        const option = document.createElement("option");
        option.value = run.run_id;
        option.textContent = `${run.scenario_id} · ${run.run_id}`;
        select.append(option);
      }
      select.value = page?.runs.some((run) => run.run_id === selected) ? selected : "";
      catalog.renderedPage = page;
    }
    const selected = page?.runs.find((run) => run.run_id === select.value);
    const ready = client && sessionId !== null && panel.open && !panel.hidden;
    for (const [id, available] of [
      ["runs-refresh", true], ["runs-first", catalog.cursor !== null],
      ["runs-next", page?.next_cursor !== null && page?.next_cursor !== undefined],
      ["runs-select", !!page?.runs.length], ["runs-use", !!selected],
    ]) field(id).disabled = !ready || !!catalog.request || !available;
    let message = page ? `${page.runs.length} stored run${page.runs.length === 1 ? "" : "s"} on this page.`
      + (page.next_cursor ? " More runs are available." : " No further page was reported.")
      : "Refresh stored runs to discover their exact IDs.";
    if (catalog.request) message = catalog.request.generation === catalog.generation
      ? "Reading stored run manifests…" : "Cancelling the previous catalog read…";
    else if (catalog.error) message = `Stored runs unavailable: ${catalog.error}.${page ? " Previous page retained; refresh to retry." : ""}`;
    field("runs-status").textContent = message;
    if (selected) {
      const millis = BigInt(selected.started_at_unix_ms);
      const started = millis <= 8640000000000000n ? new Date(Number(millis)).toISOString()
        : `${selected.started_at_unix_ms} milliseconds after the Unix epoch`;
      field("runs-detail").textContent = `Scenario ${selected.scenario_id} v${selected.scenario_version} · started ${started}`
        + ` · experiment ${selected.experiment_id ?? "unattributed"} · variant ${selected.variant_id ?? "unattributed"}.`
        + ` Reproducibility ${selected.reproducible_declared ? "declared" : "not declared"} in the stored manifest.`
        + " This describes the saved manifest; it does not confirm completion, recorded events or replay verification.";
    } else field("runs-detail").textContent = "";
    renderScope();
  }
  function renderIslands() {
    const runId = value("run"), page = islands.page?.run_id === runId ? islands.page : null;
    const exactRun = /^[0-9a-f]{32}$/.test(runId) && runId !== "0".repeat(32);
    const select = field("islands-select");
    if (islands.renderedPage !== page) {
      const selected = select.value;
      select.replaceChildren();
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = page ? (page.islands.length ? "Choose a recorded island" : "No recorded islands on this page")
        : "Discover islands in the selected run";
      select.append(placeholder);
      for (const island of page?.islands ?? []) {
        const option = document.createElement("option");
        option.value = String(island.island_id);
        option.textContent = `Island ${island.island_id}${island.label ? ` · ${island.label}` : ""}`;
        select.append(option);
      }
      select.value = page?.islands.some((island) => String(island.island_id) === selected) ? selected : "";
      islands.renderedPage = page;
    }
    const selected = page?.islands.find((island) => String(island.island_id) === select.value);
    for (const [id, available] of [
      ["islands-refresh", exactRun], ["islands-first", exactRun && islands.cursor !== null],
      ["islands-next", exactRun && page?.truncated], ["islands-select", !!page?.islands.length],
      ["islands-use", !!selected],
    ]) field(id).disabled = !ready() || !!islands.request || !available;
    let message = !exactRun ? "Choose or enter an exact stored run ID to discover its islands."
      : page ? `${page.islands.length} recorded island${page.islands.length === 1 ? "" : "s"} on this page for run ${page.run_id}.`
        + (page.truncated ? " More islands are available." : " No further page was reported.")
        : "Discover islands to see which populations have retained evidence in this run.";
    if (islands.request) message = islands.request.timedOut
      ? "Island discovery took too long; cancellation was requested. Waiting for the outstanding read to finish before retrying."
      : islands.request.generation === islands.generation
        ? `Reading recorded islands for run ${islands.request.runId}…` : "Cancelling the previous island read…";
    else if (islands.error) message = `Recorded islands unavailable: ${islands.error}.${page ? " Previous page retained; refresh to retry." : ""}`;
    field("islands-status").textContent = message;
    field("islands-detail").textContent = selected
      ? `Run ${page.run_id} · island ${selected.island_id}${selected.label ? ` · ${selected.label}` : ""}.`
        + ` Configuration ${selected.configured ? "recorded" : "not recorded"}; population summaries ${selected.tick_count}; metric rows ${selected.metric_count}; narrative events ${selected.narrative_count}.`
        + (selected.first_tick === null ? " No tick observations are retained." : ` Observed ticks ${selected.first_tick}–${selected.last_tick}.`)
        + " Retained counts do not establish a complete history, a finished run or replay verification."
      : "";
    renderScope();
  }
  function resetIslands() {
    islands.generation += 1;
    islands.request?.abort.abort();
    islands.page = null;
    islands.cursor = null;
    islands.error = null;
    islands.chosen = null;
    // A replaced run or owner cannot free a read still occupying the transport.
    renderIslands();
  }
  async function loadIslands(afterIslandId = null) {
    const runId = value("run");
    if (!ready() || islands.request || !/^[0-9a-f]{32}$/.test(runId) || runId === "0".repeat(32)) return;
    const request = { abort: new AbortController(), generation: islands.generation, client, sessionId, runId, timedOut: false };
    islands.request = request;
    islands.error = null;
    renderIslands();
    const current = () => request.generation === islands.generation && request.runId === value("run")
      && request.client === client && request.sessionId === sessionId && ready() && !request.timedOut;
    const timeout = scheduleTimeout(() => {
      if (islands.request !== request) return;
      request.timedOut = true;
      request.abort.abort();
      renderIslands();
    }, 15_000);
    try {
      const result = await request.client.narrativeIslands({ sessionId: request.sessionId, runId,
        afterIslandId, limit: NARRATIVE_ISLAND_PAGE_SIZE, signal: request.abort.signal });
      if (!current()) return;
      islands.page = validateNarrativeIslandCatalog(result, { runId, afterIslandId, limit: NARRATIVE_ISLAND_PAGE_SIZE });
      islands.cursor = afterIslandId;
    } catch (error) {
      if (current()) islands.error = String(error?.message || error).slice(0, 512);
    } finally {
      cancelTimeout(timeout);
      if (islands.request === request) {
        islands.request = null;
        if (request.timedOut && request.generation === islands.generation) {
          islands.error = "The previous read timed out; refresh explicitly to retry";
        }
      }
      renderIslands();
    }
  }
  function resetCatalog() {
    catalog.generation += 1;
    catalog.request?.abort.abort();
    catalog.page = null;
    catalog.cursor = null;
    catalog.error = null;
    catalog.chosen = null;
    // Keep the actual read slot occupied until its promise settles, even if a
    // closing panel or replacement owner has already invalidated its result.
    renderCatalog();
  }
  async function loadRuns(cursor = null) {
    if (!client || sessionId === null || !panel.open || panel.hidden || catalog.request) return;
    const request = { abort: new AbortController(), generation: catalog.generation, client, sessionId };
    catalog.request = request;
    catalog.error = null;
    renderCatalog();
    try {
      const result = await request.client.narrativeRuns({
        sessionId: request.sessionId, cursor, limit: NARRATIVE_RUN_PAGE_SIZE, signal: request.abort.signal,
      });
      if (request.generation !== catalog.generation) return;
      catalog.page = validateNarrativeRunCatalog(result, { cursor, limit: NARRATIVE_RUN_PAGE_SIZE });
      catalog.cursor = cursor;
    } catch (error) {
      if (request.generation === catalog.generation) catalog.error = String(error?.message || error).slice(0, 512);
    } finally {
      if (catalog.request === request) catalog.request = null;
      renderCatalog();
    }
  }
  function clear(view) {
    view.generation += 1;
    view.request?.abort.abort();
    view.result = null;
    view.list.replaceChildren();
    view.status.textContent = "";
    // Cancellation invalidates the result, not the outstanding operation. A
    // replaced owner, closing panel or edited form cannot open another slot
    // until the original read actually settles, even when it ignores abort.
    renderReadState(view);
  }
  function invalidate() { clear(search); clear(context); }
  function describeScope(query) {
    return `${query.runId ? `run ${query.runId}` : "server default run"} · ${query.islandId !== "" ? `island ${query.islandId}` : "all available islands"}`;
  }
  function button(label, action) {
    const element = document.createElement("button");
    element.type = "button";
    element.textContent = label;
    element.addEventListener("click", action);
    return element;
  }
  function renderPage(view, result, page) {
    if (view.result !== result) return;
    const { rows, query } = result;
    const first = page * NARRATIVE_ROW_LIMIT;
    const chunk = rows.slice(first, first + NARRATIVE_ROW_LIMIT);
    const description = view === search
      ? `Search “${query.query}”${query.fromTick ? ` from ${query.fromTick}` : ""}${query.toTick ? ` before ${query.toTick}` : ""}`
      : `Around tick ${query.tick} ± ${query.window || "100"}`;
    view.status.textContent = `${description} · ${describeScope(query)} · ${rows.length} events returned.`
      + (rows.length > NARRATIVE_ROW_LIMIT ? ` Showing ${first + 1}–${first + chunk.length}.` : "");
    view.list.replaceChildren();
    for (const row of chunk) {
      const li = document.createElement("li");
      const source = row.island_id == null ? "island unknown" : `island ${row.island_id}`;
      const rank = row.score == null ? "" : ` · score ${row.score}`;
      li.textContent = `Tick ${row.tick} · ${source} · ${row.kind} · ${row.metric} · severity ${row.severity}${rank}: ${row.human_text}`;
      if (view === search) {
        li.append(button("Show context", () => {
          if (view.result !== result || context.request || !ready()) return;
          field("center").value = row.tick;
          void run(context, { runId: query.runId,
            islandId: row.island_id == null ? query.islandId : String(row.island_id),
            tick: row.tick, window: value("window") });
        }));
        const exactPopulation = /^[0-9a-f]{32}$/.test(query.runId) && query.runId !== "0".repeat(32)
          && Number.isInteger(row.island_id) && row.island_id >= 0 && row.island_id <= 0xffffffff;
        const populationAction = button("Population at tick", () => {
          if (!exactPopulation || view.result !== result || population.request || !ready()) return;
          invalidate();
          field("run").value = query.runId;
          field("island").value = String(row.island_id);
          catalog.chosen = null;
          resetIslands();
          resetPopulation();
          void loadPopulation({ throughTick: row.tick });
        });
        populationAction.disabled = !exactPopulation;
        populationAction.title = exactPopulation ? "Inspect this recorded population at or before the event"
          : "Choose an exact stored run and an event with a recorded island to inspect population history";
        li.append(populationAction);
      }
      view.list.append(li);
    }
    if (rows.length > NARRATIVE_ROW_LIMIT) {
      const pager = document.createElement("li");
      if (first > 0) pager.append(button("Previous events", () => renderPage(view, result, page - 1)));
      if (first + chunk.length < rows.length) pager.append(button("Next events", () => renderPage(view, result, page + 1)));
      view.list.append(pager);
    }
  }
  async function run(view, query) {
    if (!ready()) return;
    if (view.request) { renderReadState(view); return; }
    clear(view);
    if (view === search) clear(context);
    const request = { abort: new AbortController(), generation: view.generation,
      client, sessionId, query, timedOut: false };
    view.request = request;
    const timeout = scheduleTimeout(() => {
      if (view.request !== request) return;
      request.timedOut = true;
      request.abort.abort();
      renderReadState(view);
    }, INVESTIGATION_TIMEOUT_MS);
    const current = () => view.request === request && request.generation === view.generation && !request.timedOut;
    renderReadState(view);
    try {
      const options = { ...query, sessionId: request.sessionId, signal: request.abort.signal };
      const rows = await (view === search ? request.client.searchNarrative(options) : request.client.narrativeAround(options));
      if (!current()) return;
      const result = { query, rows };
      view.result = result;
      renderPage(view, result, 0);
    } catch (error) {
      if (current()) view.status.textContent = `Query unavailable: ${String(error?.message || error).slice(0, 512)}`;
    } finally {
      cancelTimeout(timeout);
      if (view.request === request) {
        view.request = null;
        if (request.generation !== view.generation || request.timedOut) {
          view.status.textContent = ready()
            ? `The previous query ${request.timedOut ? "timed out" : "was cancelled"}. Submit the current inputs to retry.` : "";
        }
      }
      renderReadState(view);
    }
  }
  const scope = () => ({ runId: value("run"), islandId: value("island") });
  field("search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    void run(search, { ...scope(), query: value("query"), fromTick: value("from"), toTick: value("to") });
  });
  field("context-form").addEventListener("submit", (event) => {
    event.preventDefault();
    void run(context, { ...scope(), tick: value("center"), window: value("window") });
  });
  for (const id of ["query", "from", "to"]) field(id).addEventListener("input", invalidate);
  field("island").addEventListener("input", () => {
    invalidate(); resetPopulation(); islands.chosen = null; renderScope();
  });
  for (const id of ["center", "window"]) field(id).addEventListener("input", () => clear(context));
  field("run").addEventListener("input", () => {
    invalidate();
    catalog.chosen = null;
    resetIslands();
    resetPopulation();
  });
  field("runs-select").addEventListener("change", renderCatalog);
  field("runs-refresh").addEventListener("click", () => { void loadRuns(); });
  field("runs-first").addEventListener("click", () => { void loadRuns(); });
  field("runs-next").addEventListener("click", () => {
    if (catalog.page?.next_cursor) void loadRuns(catalog.page.next_cursor);
  });
  field("runs-use").addEventListener("click", () => {
    if (!client || sessionId === null || !panel.open || panel.hidden || catalog.request) return;
    const run = catalog.page?.runs.find((run) => run.run_id === field("runs-select").value);
    if (!run) return;
    invalidate();
    field("run").value = run.run_id;
    catalog.chosen = run;
    resetIslands();
    resetPopulation();
  });
  field("islands-select").addEventListener("change", renderIslands);
  field("islands-refresh").addEventListener("click", () => { void loadIslands(); });
  field("islands-first").addEventListener("click", () => { void loadIslands(); });
  field("islands-next").addEventListener("click", () => {
    if (islands.page?.run_id === value("run") && islands.page.truncated) void loadIslands(islands.page.next_after_island_id);
  });
  field("islands-use").addEventListener("click", () => {
    if (!ready() || islands.request || islands.page?.run_id !== value("run")) return;
    const island = islands.page.islands.find((island) => String(island.island_id) === field("islands-select").value);
    if (!island) return;
    invalidate();
    field("island").value = String(island.island_id);
    islands.chosen = { runId: islands.page.run_id, island };
    resetPopulation();
    renderScope();
  });
  field("comparison-export").addEventListener("click", () => {
    const scope = populationScope(), page = population.page;
    if (!ready() || population.request || !comparisonTarget(scope) || !populationMatchesScope(scope, page)) return;
    const status = field("comparison-export-status");
    try {
      const text = JSON.stringify({ schema: POPULATION_EVIDENCE_SCHEMA, session_id: sessionId, baseline, selected: page });
      const blob = new Blob([text], { type: "application/json" });
      if (blob.size > MAX_POPULATION_EVIDENCE_BYTES) throw new Error("Evidence exceeds the file-size bound.");
      releaseDownload();
      downloadUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = downloadUrl;
      link.download = `scriptbots-populations-${baseline.run_id}-${baseline.island_id}-vs-${page.run_id}-${page.island_id}.json`;
      link.click();
      status.textContent = "Comparison file ready to save. It contains both observed windows and their retention bounds.";
    } catch (error) {
      status.textContent = String(error?.message || error).slice(0, 512);
    }
  });
  field("comparison-pin").addEventListener("click", () => {
    if (!ready() || population.request || !population.page?.ticks.length) return;
    baseline = population.page;
    renderPopulation();
  });
  field("comparison-clear").addEventListener("click", () => {
    baseline = null;
    renderPopulation();
  });
  field("comparison-load").addEventListener("click", () => {
    if (!ready() || population.request || !comparisonTarget(populationScope())) return;
    if (Number(value("population-limit")) !== baseline.row_limit) {
      field("population-limit").value = String(baseline.row_limit);
      resetPopulation(true);
    }
    void loadPopulation({ throughTick: baseline.ticks.at(-1).tick });
  });
  field("comparison-metric").addEventListener("change", renderPopulation);
  field("population-load").addEventListener("click", () => { void loadPopulation(); });
  field("population-older").addEventListener("click", () => {
    if (population.page?.next_through_tick != null && populationMatchesScope(populationScope(), population.page)) {
      void loadPopulation({ throughTick: population.page.next_through_tick, navigation: "older" });
    }
  });
  field("population-back").addEventListener("click", () => {
    if (population.back.length && populationMatchesScope(populationScope(), population.page)) {
      void loadPopulation({ throughTick: population.back.at(-1), navigation: "back" });
    }
  });
  field("population-newest").addEventListener("click", () => {
    void loadPopulation({ throughTick: null, navigation: "newest" });
  });
  field("population-through").addEventListener("input", () => {
    population.generation += 1;
    population.request?.abort.abort();
    population.error = null;
    renderPopulation();
  });
  field("population-limit").addEventListener("change", () => resetPopulation(true));
  field("population-cancel").addEventListener("click", () => {
    if (!population.request) return;
    population.generation += 1;
    population.request.abort.abort();
    renderPopulation();
  });
  panel.addEventListener("toggle", () => {
    if (!panel.open) { baseline = null; invalidate(); resetCatalog(); resetIslands(); resetPopulation(); }
    else { renderCatalog(); renderIslands(); renderPopulation(); }
    renderReadState(search);
    renderReadState(context);
  });
  return { setSource(nextClient, nextSession) {
    if (client === nextClient && sessionId === nextSession) return;
    invalidate();
    baseline = null;
    client = nextClient;
    sessionId = nextSession;
    panel.hidden = !client || sessionId === null;
    field("query-controls").disabled = panel.hidden;
    resetCatalog();
    resetIslands();
    resetPopulation();
    renderReadState(search);
    renderReadState(context);
  } };
}

export function renderNarrativeSource(panel, controller) {
  if (!panel) return;
  const page = controller.pageIdentity, world = controller.frameIdentity;
  let text = page ? `${controller.mode === "local" ? "Local" : "Server"} history · session ${page.sessionId} · observed tick ${page.tick}, publication ${page.publicationRevision}.` : "Waiting for a scientific narrative observation.";
  if (page && world && page.publicationRevision !== world.publicationRevision) {
    text += ` Latest world observation: tick ${world.tick}, publication ${world.publicationRevision}.`;
  }
  setText(panel.querySelector("#narrative-source"), text);
}

/** Canonical prose is inserted only as text; empty history stays an empty list. */
export function renderNarrative(panel, controller, onReviewEvent) {
  if (!panel) return;
  const state = controller.error ? "error" : controller.connection ? "disconnected"
    : controller.pending ? "reading" : controller.pageIdentity ? "ready" : "waiting";
  panel.dataset.state = state;
  panel.dataset.mode = controller.mode;
  panel.dataset.afterEvent = controller.afterEvent;
  panel.dataset.sessionId = controller.sessionId ?? "";
  let message = controller.error ? `History unavailable: ${controller.error}. Refresh to retry.`
    : controller.connection || (controller.pending ? "Reading scientific history…"
      : controller.hasMore ? "Reading more retained events…"
        : controller.pageIdentity ? controller.rows.length ? `${controller.rows.length} recent scientific events shown.`
          : "No scientific narrative events have been observed in the retained history."
          : "Waiting for scientific history.");
  if (!controller.enabled && controller.mode === "local") message += " Local reads pause while the page is hidden.";
  setText(panel.querySelector("#narrative-status"), message);
  renderNarrativeSource(panel, controller);
  let retention = controller.mode === "local"
    ? "Local history is retained in memory and saved continuations; this view does not confirm durable journal storage."
    : "Server-retained history; this view does not confirm durable journal storage.";
  if (controller.pageIdentity) retention += BigInt(controller.earliestRetained) > BigInt(controller.latestEvent)
    ? ` Source retains no events; latest ordinal #${controller.latestEvent}; consumed through #${controller.afterEvent}.`
    : ` Source retains #${controller.earliestRetained}–#${controller.latestEvent}; consumed through #${controller.afterEvent}.`;
  if (controller.omittedRows > 0n) retention += ` ${controller.omittedRows} older viewed events are outside this ${NARRATIVE_ROW_LIMIT}-row display.`;
  setText(panel.querySelector("#narrative-retention"), retention);
  setText(panel.querySelector("#narrative-gap"), controller.lastGap
    ? `History gap: narrative events ${controller.lastGap.firstMissing}–${controller.lastGap.lastMissing} are no longer retained by this ${controller.mode === "local" ? "owner" : "server"}. ${controller.missingEvents} requested events unavailable in this view.` : "");
  const refresh = panel.querySelector("#narrative-refresh");
  if (refresh) refresh.disabled = controller.mode !== "local" || !controller.enabled || !controller.frameIdentity || !!controller.pending;
  const list = panel.querySelector("#remote-events");
  if (!list) return;
  const ownerKey = `${controller.mode}/${controller.sessionId}/${controller.token}`;
  const previousLast = list.lastElementChild?.dataset.sequence;
  // No event nodes are rebuilt for a repeated paused observation or read status.
  if (list.dataset.narrativeOwner === ownerKey && list.children.length === controller.rows.length
      && previousLast === controller.rows.at(-1)?.sequence) return;
  const follow = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  list.replaceChildren();
  list.dataset.narrativeOwner = ownerKey;
  for (const event of controller.rows) {
    const item = panel.ownerDocument.createElement("li");
    item.dataset.sequence = event.sequence;
    const label = `#${event.sequence} · tick ${event.record.tick}: ${event.record.humanText}`;
    if (controller.mode === "remote" && onReviewEvent) {
      const button = panel.ownerDocument.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.setAttribute("aria-label", `Review event at tick ${event.record.tick}. ${label}`);
      const { token, sessionId } = controller;
      button.addEventListener("click", () => {
        if (controller.token === token && controller.rows.includes(event)) {
          onReviewEvent({ sessionId, targetTick: event.record.tick, sequence: event.sequence });
        }
      });
      item.append(button);
    } else item.textContent = label;
    item.title = `${event.record.kind} · ${event.record.metric}: ${event.record.before} → ${event.record.after} · window ${event.record.window[0]}–${event.record.window[1]}`;
    list.append(item);
  }
  if (follow) list.scrollTop = list.scrollHeight;
}
