// Remote presentation never owns or drives a local SimHandle. Binary decoding is
// supplied by the shared Rust/WASM protocol; this module owns connection and
// consumer cursors, with no queue of historical canvas frames.
import { MAX_LAB_ARTIFACT_BYTES, parseArchiveCursor, parseReplayTarget, sameCheckpoint, validateCheckpointCanvas, validateCheckpointReplay,
  validateArchiveBranchRequest, validateCheckpointArchivePage, validateLabArtifact, validateLabCheckpoint,
  validateLabIntervention, validateLabTreatmentDelay } from "./checkpoint-lab.js";
import { EXPERIMENT_LIMITS, EXPERIMENT_ENDPOINT_METRICS, parseExperimentJson,
  prepareExperimentRequest, prepareExperimentComparisonFamilyRequest } from "./experiment-protocol.js";

const VERSION = 1;
const STREAM_VERSION = 2;
const MAX_FRAME_BYTES = 8 * 1024 * 1024;
export const MAX_CHECKPOINT_CANVAS_BYTES = 12 * 1024 * 1024;
export const MAX_REPLAY_PACKAGE_BYTES = 32 * 1024 * 1024;
const MAX_CONTROL_BYTES = 16 * 1024;
const MAX_SEND_BUFFER_BYTES = 64 * 1024;
const MAX_REQUESTS = 32;
/** Recovery stores bounded identities, never saved authority or owner receipts. */
export const REMOTE_CONTROL_RECOVERY_LIMITS = Object.freeze({ entries: MAX_REQUESTS, bytes: 256 * 1024 });
const CONTROL_RECOVERY_SCHEMA = "scriptbots.remote-command-recovery.v1";
const MAX_INSPECTION_BYTES = 16 * 1024;
const MAX_BRAIN_ACTIVITY_BYTES = 512 * 1024;
const MAX_OWNER_STATUS_BYTES = 16 * 1024;
const OWNER_STATUS_POLL_MS = 1000;
const CHANNELS = ["canvas", "telemetry", "events"];
const IDENTITY_FIELDS = ["sessionId", "publicationRevision", "scientificRevision",
  "controlRevision", "configRevision", "tick"];
const encoder = new TextEncoder();

/** A replacement contains every native ControlSettings field, including disabled rules. */
export function validateRemotePauseRules(value) {
  const fields = ["auto_pause_on_spike_hit", "auto_pause_age_above", "auto_pause_population_below"];
  if (!value || typeof value !== "object" || Array.isArray(value)
      || Reflect.ownKeys(value).length !== fields.length || fields.some((field) => !Object.hasOwn(value, field))
      || typeof value.auto_pause_on_spike_hit !== "boolean"
      || fields.slice(1).some((field) => value[field] !== null
        && (!Number.isInteger(value[field]) || value[field] < 0 || value[field] > 0xffff_ffff))) {
    throw new Error("Pause rules require a spike-hit boolean and both unsigned 32-bit thresholds or null");
  }
  return Object.freeze(Object.fromEntries(fields.map((field) => [field, value[field]])));
}

// A command is usable for follow-up work once its application boundary is visible.
// Journal settlement remains independently available through the original receipt.
export function remoteControlApplicationPending(receipt, observedControlRevision) {
  if (!receipt || receipt.application_state === "admitted") return true;
  if (receipt.application_state !== "applied") return false;
  const boundary = receipt.control_revision;
  const exact = (Number.isSafeInteger(boundary) && boundary >= 0)
    || (typeof boundary === "string" && /^(0|[1-9][0-9]{0,19})$/.test(boundary));
  return !exact || observedControlRevision == null || BigInt(observedControlRevision) < BigInt(boundary);
}

export function remotePauseDockState(observation, requests, sessionId) {
  const paused = observation ? observation.playback.paused || observation.playback.speedMultiplier === 0 : null;
  let rulesPending = false, playbackPending = false;
  for (const request of requests) {
    if (request.sessionId !== sessionId
        || !remoteControlApplicationPending(request.receipt, observation?.identity.controlRevision)) continue;
    if (request.command === "pause_rules") rulesPending = true;
    else if (["step", "pause", "resume", "speed"].includes(request.command)) playbackPending = true;
  }
  return { paused, rulesPending, playbackPending };
}

/** Validate one canonical health observation, independently of socket connectivity. */
export function validateRemoteOwnerStatus(value, sessionId, previous = null) {
  if (value?.schema !== "scriptbots.remote-owner-status.v1" || !value.identity
      || !["running", "stopping", "stopped"].includes(value.lifecycle)
      || !["healthy", "blocked", "faulted"].includes(value.health)
      || typeof value.playback?.paused !== "boolean" || !Number.isFinite(value.playback.speedMultiplier)
      || value.playback.speedMultiplier < 0) {
    throw new Error("Invalid remote owner status");
  }
  for (const field of IDENTITY_FIELDS) decimal(value.identity[field]);
  if (value.identity.sessionId !== sessionId) throw new Error("Remote owner status belongs to another session");
  if (value.health === "blocked" ? typeof value.blocker !== "string" || encoder.encode(value.blocker).length > 512
    : value.blocker !== null) throw new Error("Invalid remote owner blocker");
  let fault = null;
  if (value.health === "faulted") {
    const detail = value.fault;
    if (!detail || !["scientific", "journal", "protocol"].includes(detail.kind)
        || typeof detail.code !== "string" || encoder.encode(detail.code).length > 128
        || typeof detail.message !== "string" || encoder.encode(detail.message).length > 2048
        || typeof detail.diagnostic_truncated !== "boolean") throw new Error("Invalid bounded remote owner fault");
    fault = { kind: detail.kind, code: detail.code, message: detail.message,
      diagnostic_truncated: detail.diagnostic_truncated };
    if (detail.kind === "scientific") {
      // An incomplete step retains the last coherent scientific publication.
      // With sparse snapshot cadence that canvas can precede the completed tick
      // where the owner observed the fault; these are distinct observations.
      decimal(detail.tick);
      fault.tick = detail.tick;
    } else if (detail.kind === "journal") {
      decimal(detail.session_id); decimal(detail.batch_sequence);
      if (detail.session_id !== sessionId) throw new Error("Remote journal fault belongs to another session");
      fault.session_id = detail.session_id; fault.batch_sequence = detail.batch_sequence;
    }
  } else if (value.fault !== null) throw new Error("Unexpected fault in healthy remote owner status");
  const status = { schema: value.schema,
    identity: Object.fromEntries(IDENTITY_FIELDS.map((field) => [field, value.identity[field]])),
    lifecycle: value.lifecycle, health: value.health, blocker: value.blocker, fault,
    playback: { paused: value.playback.paused, speedMultiplier: value.playback.speedMultiplier } };
  const hasRules = Object.hasOwn(value, "pauseRules"), hasReason = Object.hasOwn(value, "autoPauseReason");
  if (hasRules !== hasReason) throw new Error("Incomplete remote automatic-pause publication");
  if (hasRules) {
    status.pauseRules = validateRemotePauseRules(value.pauseRules);
    if (value.autoPauseReason !== null && (typeof value.autoPauseReason !== "string"
        || !value.autoPauseReason || encoder.encode(value.autoPauseReason).length > 512 || !value.playback.paused)) {
      throw new Error("Invalid bounded remote automatic-pause reason");
    }
    status.autoPauseReason = value.autoPauseReason;
  }
  if (previous) {
    if (previous.identity.sessionId !== sessionId
        || IDENTITY_FIELDS.some((field) => field !== "sessionId" && decimal(status.identity[field]) < decimal(previous.identity[field]))) {
      throw new Error("Remote owner status regressed behind its previous publication");
    }
    const lifecycle = ["running", "stopping", "stopped"];
    if ((previous.health === "faulted" && status.health !== "faulted")
        || lifecycle.indexOf(status.lifecycle) < lifecycle.indexOf(previous.lifecycle)
        || (status.identity.publicationRevision === previous.identity.publicationRevision
          && JSON.stringify(status) !== JSON.stringify(previous))) {
      throw new Error("Remote owner status contradicts its retained publication");
    }
  }
  Object.freeze(status.identity);
  Object.freeze(status.playback);
  if (status.fault) Object.freeze(status.fault);
  return Object.freeze(status);
}

/** Keep a terminal owner diagnosis distinct from its retained world publication. */
export function describeRemoteOwnerFault(status) {
  const fault = status.fault;
  if (!fault) return "";
  const boundary = fault.kind === "scientific" ? `owner boundary tick ${fault.tick}`
    : fault.kind === "journal" ? `journal batch ${fault.session_id}/${fault.batch_sequence}`
      : `published world tick ${status.identity.tick}`;
  return `${fault.kind} fault at ${boundary} (${fault.code}): ${fault.message}${fault.diagnostic_truncated ? " [diagnostic truncated]" : ""}. Published world tick ${status.identity.tick}.`;
}

/** Describe the owner's independent application and journal outcomes verbatim. */
export function describeRemoteCommandReceipt(receipt) {
  let text = `Command ${receipt.command_id}: application ${receipt.application_state}; journal ${receipt.journal_state}.`;
  if (receipt.settled === false) text += " Owner completion remains pending.";
  else if (receipt.journal_state === "committed_volatile" && receipt.settled !== true) {
    text += " Required journal completion is unconfirmed.";
  }
  if (receipt.application_state === "applied") {
    // These legacy DTO fields are JSON numbers. Never present a rounded u64 as
    // an exact applied boundary, or borrow the currently displayed frame's tick.
    const exact = (value) => Number.isSafeInteger(value) && value >= 0
      ? String(value) : "unavailable (not an exact browser integer)";
    text += ` Applied at tick ${exact(receipt.applied_tick)}; control revision ${exact(receipt.control_revision)}, scientific revision ${exact(receipt.scientific_revision)}, config revision ${exact(receipt.config_revision)}.`;
  }
  if (receipt.rejection_reason) text += ` Rejection: ${JSON.stringify(receipt.rejection_reason)}.`;
  for (const [label, failure] of [["Application", receipt.application_failure], ["Journal", receipt.journal_failure]]) {
    if (failure) text += ` ${label} failure (${failure.code}): ${failure.message}${failure.diagnostic_truncated ? " [diagnostic truncated]" : ""}.`;
  }
  return text;
}

/** Preserve actual HTTP refusal separately from transport failures and lost receipts. */
export class RemoteOwnerHttpError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "RemoteOwnerHttpError";
    this.status = status;
    // 503 includes both capacity refusal and unknown owner outcomes. Checkpoint
    // 507 can follow a retained file write, so both require the original retry key.
    this.admission = [400, 404, 409, 413, 415, 422].includes(status) ? "not_admitted" : "unknown";
  }
}

/** One deadline and one actual-byte ceiling cover every JSON owner response. */
async function boundedOwnerJson(url, byteLimit, { signal, method = "GET", body, missingMessage,
  sessionId, timeoutMs = 2000, parse = JSON.parse } = {}) {
  const abort = new AbortController();
  const cancel = () => abort.abort();
  if (signal?.aborted) cancel();
  signal?.addEventListener("abort", cancel, { once: true });
  const timeout = setTimeout(cancel, timeoutMs);
  try {
    const headers = { ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(sessionId === undefined ? {} : { "X-ScriptBots-Session": sessionId }) };
    const response = await fetch(url, { method, body, cache: "no-store", credentials: "omit",
      ...(Object.keys(headers).length ? { headers } : {}), ...(body !== undefined && typeof body !== "string" ? { redirect: "error" } : {}), signal: abort.signal });
    const advertised = response.headers.get("content-length");
    if (advertised !== null && (!/^\d+$/.test(advertised) || Number(advertised) > byteLimit)) {
      await response.body?.cancel();
      throw new Error(`Remote response exceeds its ${byteLimit / 1024} KiB bound`);
    }
    if (!response.body) throw new Error("Remote owner returned no response body");
    const reader = response.body.getReader();
    const chunks = [];
    let length = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        length += value.byteLength;
        if (length > byteLimit) { await reader.cancel(); throw new Error(`Remote response exceeds its ${byteLimit / 1024} KiB bound`); }
        chunks.push(value);
      }
    } finally { reader.releaseLock(); }
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
    let detail;
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
      detail = response.ok ? parse(text, bytes) : JSON.parse(text);
    }
    catch (error) {
      if (!response.ok) throw new RemoteOwnerHttpError(response.status, `Remote owner request failed (${response.status})`);
      throw error;
    }
    if (response.status === 404 && missingMessage && detail?.message === missingMessage) return null;
    if (!response.ok) throw new RemoteOwnerHttpError(response.status, detail?.error || detail?.message || `Remote owner request failed (${response.status})`);
    return detail;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", cancel);
  }
}

function labIdentifier(value) {
  if (typeof value !== "string" || !/^[A-Za-z0-9_-]{1,128}$/.test(value)) throw new Error("Invalid bounded Lab artifact identity");
  return value;
}

export const NARRATIVE_RUN_PAGE_SIZE = 16;
const MAX_NARRATIVE_RUN_PAGE_SIZE = 32;
const MAX_NARRATIVE_RUN_CATALOG_BYTES = 64 * 1024;
export const NARRATIVE_ISLAND_PAGE_SIZE = 16;
const MAX_NARRATIVE_ISLAND_PAGE_SIZE = 64;
const MAX_NARRATIVE_ISLAND_CATALOG_BYTES = 64 * 1024;
export const NARRATIVE_POPULATION_PAGE_SIZE = 64;
export const MAX_NARRATIVE_POPULATION_PAGE_SIZE = 256;
const MAX_NARRATIVE_POPULATION_BYTES = 128 * 1024;

function narrativePopulationRequest(runId, islandId, limit, throughTick) {
  if (typeof runId !== "string" || !/^[0-9a-f]{32}$/.test(runId) || runId === "0".repeat(32)) {
    throw new Error("Choose an exact nonzero stored run ID before reading its population");
  }
  decimal(islandId, 32);
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_NARRATIVE_POPULATION_PAGE_SIZE) {
    throw new Error("Invalid bounded recorded-population page size");
  }
  if (throughTick !== null) decimal(throughTick);
}

/** Actual retained ticks and exact counts, without inventing observations in cadence gaps. */
export function validateNarrativePopulation(value, { runId, islandId, limit = NARRATIVE_POPULATION_PAGE_SIZE, throughTick = null } = {}) {
  narrativePopulationRequest(runId, islandId, limit, throughTick);
  const fields = ["schema", "run_id", "island_id", "row_limit", "through_tick", "next_through_tick", "truncated", "ticks"];
  if (value?.schema !== "scriptbots.narrative-population.v2" || value.run_id !== runId
      || value.island_id !== Number(islandId) || value.row_limit !== limit || typeof value.truncated !== "boolean"
      || value.through_tick !== throughTick
      || !Array.isArray(value.ticks) || value.ticks.length > limit
      || (value.truncated && value.ticks.length !== limit) || Object.keys(value).some((key) => !fields.includes(key))) {
    throw new Error("Invalid recorded-population source, row bound or omission evidence");
  }
  const rowFields = ["tick", "epoch", "closed", "agent_count", "births", "deaths", "total_energy", "average_energy", "average_health"];
  const upper = throughTick === null ? null : decimal(throughTick);
  let previous = -1n;
  const ticks = value.ticks.map((row) => {
    if (!row || typeof row.closed !== "boolean" || Object.keys(row).some((key) => !rowFields.includes(key))
        || ![row.total_energy, row.average_energy, row.average_health].every(Number.isFinite)) {
      throw new Error("Invalid finite recorded-population observation");
    }
    const tick = decimal(row.tick);
    if (tick <= previous) throw new Error("Recorded-population ticks must be distinct and chronological");
    if (upper !== null && tick > upper) throw new Error("Recorded-population tick exceeds the requested historical window");
    previous = tick;
    for (const key of ["epoch", "agent_count", "births", "deaths"]) decimal(row[key]);
    return Object.freeze(Object.fromEntries(rowFields.map((key) => [key, row[key]])));
  });
  if (value.truncated) {
    const first = decimal(ticks[0].tick);
    if (first === 0n || value.next_through_tick !== (first - 1n).toString()) {
      throw new Error("Recorded-population continuation must precede the oldest observed tick exactly");
    }
  } else if (value.next_through_tick !== null) {
    throw new Error("Recorded-population continuation requires an observed older summary");
  }
  if (encoder.encode(JSON.stringify(value)).length > MAX_NARRATIVE_POPULATION_BYTES) {
    throw new Error("Recorded-population response exceeds its byte bound");
  }
  return Object.freeze({ schema: value.schema, run_id: runId, island_id: Number(islandId),
    row_limit: limit, through_tick: throughTick, next_through_tick: value.next_through_tick,
    truncated: value.truncated, ticks: Object.freeze(ticks) });
}

function narrativeIslandCatalogRequest(runId, afterIslandId, limit) {
  if (typeof runId !== "string" || !/^[0-9a-f]{32}$/.test(runId) || runId === "0".repeat(32)) {
    throw new Error("Choose an exact nonzero stored run ID before discovering islands");
  }
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_NARRATIVE_ISLAND_PAGE_SIZE) {
    throw new Error("Invalid bounded recorded-island page size");
  }
  if (afterIslandId !== null && (!Number.isInteger(afterIslandId) || afterIslandId < 0 || afterIslandId > 0xffffffff)) {
    throw new Error("Invalid recorded-island cursor");
  }
}

/** Retained evidence identifies an island without implying a completed or complete run. */
export function validateNarrativeIslandCatalog(value, { runId, afterIslandId = null, limit = NARRATIVE_ISLAND_PAGE_SIZE } = {}) {
  narrativeIslandCatalogRequest(runId, afterIslandId, limit);
  if (value?.schema !== "scriptbots.narrative-island-catalog.v1" || value.run_id !== runId
      || !Array.isArray(value.islands) || value.islands.length > limit || typeof value.truncated !== "boolean") {
    throw new Error("Invalid recorded-island catalog source or page shape");
  }
  let previous = afterIslandId ?? -1;
  const islands = value.islands.map((island) => {
    if (!island || !Number.isInteger(island.island_id) || island.island_id < 0 || island.island_id > 0xffffffff
        || island.island_id <= previous || typeof island.configured !== "boolean"
        || (island.label !== null && (typeof island.label !== "string"
          || encoder.encode(island.label).length > 512 || /\p{Cc}/u.test(island.label)))
        || (island.configured !== (island.label !== null))) {
      throw new Error("Invalid recorded-island metadata or ordering");
    }
    const counts = [island.tick_count, island.metric_count, island.narrative_count].map((count) => decimal(count));
    const observed = counts.some((count) => count > 0n);
    if (!island.configured && !observed) throw new Error("Recorded island has no retained evidence");
    if (observed) {
      if (island.first_tick === null || island.last_tick === null
          || decimal(island.first_tick) > decimal(island.last_tick)) {
        throw new Error("Recorded island has an invalid observed tick range");
      }
    } else if (island.first_tick !== null || island.last_tick !== null) {
      throw new Error("Empty recorded island cannot assert an observed tick range");
    }
    previous = island.island_id;
    return Object.freeze({ island_id: island.island_id, label: island.label, configured: island.configured,
      tick_count: island.tick_count, metric_count: island.metric_count, narrative_count: island.narrative_count,
      first_tick: island.first_tick, last_tick: island.last_tick });
  });
  if (value.truncated ? (islands.length !== limit || value.next_after_island_id !== previous || previous === 0xffffffff)
    : value.next_after_island_id !== null) {
    throw new Error("Recorded-island continuation disagrees with its observed page");
  }
  return Object.freeze({ schema: value.schema, run_id: runId, islands: Object.freeze(islands),
    next_after_island_id: value.next_after_island_id, truncated: value.truncated });
}

function narrativeRunCursor(value) {
  if (typeof value !== "string" || !/^[0-9a-f]{16}:[0-9a-f]{32}$/.test(value)
      || value.endsWith(":" + "0".repeat(32))) {
    throw new Error("Invalid stored-run catalog cursor");
  }
  return value;
}

function narrativeRunPageSize(limit) {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_NARRATIVE_RUN_PAGE_SIZE) {
    throw new Error("Invalid bounded stored-run catalog page size");
  }
}

function narrativeRunKey(run) {
  return decimal(run.started_at_unix_ms).toString(16).padStart(16, "0") + ":" + run.run_id;
}

/** A catalog names stored manifests, not completed runs or available event history. */
export function validateNarrativeRunCatalog(value, { cursor = null, limit = NARRATIVE_RUN_PAGE_SIZE } = {}) {
  narrativeRunPageSize(limit);
  if (cursor !== null) narrativeRunCursor(cursor);
  if (value?.schema !== "scriptbots.narrative-run-catalog.v1"
      || !Array.isArray(value.runs) || value.runs.length > limit
      || (value.next_cursor !== null && typeof value.next_cursor !== "string")) {
    throw new Error("Invalid bounded stored-run catalog response");
  }
  const text = (value) => typeof value === "string" && value.length <= 512
    && encoder.encode(value).length <= 512 && /\P{White_Space}/u.test(value) && !/\p{Cc}/u.test(value);
  const version = (value) => Number.isInteger(value) && value >= 0 && value <= 0xffff;
  const seen = new Set();
  let previous = cursor;
  const runs = value.runs.map((run) => {
    if (!run || typeof run.run_id !== "string" || !/^[0-9a-f]{32}$/.test(run.run_id)
        || run.run_id === "0".repeat(32) || seen.has(run.run_id) || !version(run.manifest_schema_version) || !version(run.scenario_version)
        || !text(run.scenario_id) || (run.experiment_id !== null && !text(run.experiment_id))
        || (run.variant_id !== null && !text(run.variant_id)) || typeof run.reproducible_declared !== "boolean") {
      throw new Error("Invalid stored-run catalog metadata");
    }
    const key = narrativeRunKey(run);
    if (previous !== null && key >= previous) throw new Error("Stored-run catalog order or cursor regressed");
    previous = key;
    seen.add(run.run_id);
    return Object.freeze({ run_id: run.run_id, manifest_schema_version: run.manifest_schema_version,
      experiment_id: run.experiment_id, variant_id: run.variant_id, scenario_id: run.scenario_id,
      scenario_version: run.scenario_version, started_at_unix_ms: run.started_at_unix_ms,
      reproducible_declared: run.reproducible_declared });
  });
  if (value.next_cursor !== null) {
    narrativeRunCursor(value.next_cursor);
    if (runs.length !== limit || value.next_cursor !== previous) {
      throw new Error("Stored-run catalog continuation does not match its complete page");
    }
  }
  return Object.freeze({ schema: value.schema, runs: Object.freeze(runs), next_cursor: value.next_cursor });
}

function narrativeScope(runId, islandId) {
  const params = {};
  if (runId !== undefined && runId !== "") {
    if (typeof runId !== "string" || !/^[0-9a-f]{32}$/.test(runId)) throw new Error("Invalid stored run ID");
    params.run_id = runId;
  }
  if (islandId !== undefined && islandId !== "") {
    decimal(islandId, 32);
    params.island_id = islandId;
  }
  return params;
}

// Rust's tick is a JSON u64. Preserve the original integer token on browsers
// with reviver source support; an older engine must refuse ambiguous large IDs.
function parseNarrativeJson(source) {
  return JSON.parse(source, (key, value, context) => {
    if (key !== "tick") return value;
    if (typeof value !== "number") throw new Error("Expected a numeric narrative tick");
    if (context?.source !== undefined) {
      decimal(context.source);
      return context.source;
    }
    if (!Number.isSafeInteger(value) || value < 0 || Object.is(value, -0)) {
      throw new Error("This browser cannot decode the exact narrative tick");
    }
    return String(value);
  });
}

function compareNarrativeText(a, b) {
  if (a === b) return 0;
  // Rust orders UTF-8 strings by their scalar values. JavaScript's native
  // comparison instead orders UTF-16 units for supplementary characters.
  const left = a[Symbol.iterator](), right = b[Symbol.iterator]();
  for (;;) {
    const x = left.next(), y = right.next();
    if (x.done || y.done) return x.done ? -1 : 1;
    const difference = x.value.codePointAt(0) - y.value.codePointAt(0);
    if (difference) return difference;
  }
}

function narrativeHits(rows, { around, scope, minTick, maxTick }) {
  if (!Array.isArray(rows) || rows.length > (around ? 4096 : 32)) throw new Error("Narrative response exceeds its row bound");
  let previous;
  return rows.map((row) => {
    const tick = decimal(row?.tick);
    const island = row.island_id;
    if (typeof row.kind !== "string" || !row.kind || typeof row.metric !== "string" || !row.metric
        || typeof row.human_text !== "string" || !Number.isFinite(row.severity) || row.severity < 0 || row.severity > 1
        || (island !== null && (!Number.isInteger(island) || island < 0 || island > 0xffffffff))
        || (scope.island_id !== undefined && Number(scope.island_id) !== island)
        || (scope.run_id !== undefined && island === null)
        || (minTick !== null && tick < minTick) || (maxTick !== null && tick > maxTick)
        || (row.score != null && (around || !Number.isFinite(row.score)))) {
      throw new Error("Invalid narrative result or different requested scope");
    }
    if (around && previous && (tick < previous.tick || (tick === previous.tick
        && (compareNarrativeText(previous.kind, row.kind) || compareNarrativeText(previous.metric, row.metric)
          || (previous.island ?? -1) - (island ?? -1)) > 0))) {
      throw new Error("Narrative window is out of chronological identity order");
    }
    previous = { tick, kind: row.kind, metric: row.metric, island };
    return { tick: row.tick, kind: row.kind, metric: row.metric, island_id: island,
      human_text: row.human_text, severity: row.severity, score: row.score ?? null };
  });
}

export const STEP_BATCH_LIMITS = Object.freeze({ count: 100000, page: 16, bytes: 9 * 1024 });

function stepBatchIdentifier(value) {
  if (typeof value !== "string" || !value || encoder.encode(value).length > 64) {
    throw new Error("Invalid bounded step batch identity");
  }
  return value;
}

function stepBatchCount(value) {
  if (!Number.isSafeInteger(value) || value < 1 || value > STEP_BATCH_LIMITS.count) {
    throw new Error("Choose a whole number of steps from 1 to 100,000");
  }
  return value;
}

/** A bounded receipt page identifies one retained batch, never a replacement run. */
export function validateRemoteStepBatch(value, { sessionId, batchId, count } = {}) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid step batch response");
  stepBatchIdentifier(value.batch_id);
  decimal(value.session_id);
  if (value.session_id !== sessionId || (batchId !== undefined && value.batch_id !== batchId)) {
    throw new Error("Step batch response belongs to another batch or owner");
  }
  stepBatchCount(value.requested_count);
  if (count !== undefined && value.requested_count !== count) throw new Error("Step batch count changed");
  for (const field of ["attempted_count", "admitted_count", "applied_count", "settled_count", "offset"]) {
    if (!Number.isSafeInteger(value[field]) || value[field] < 0 || value[field] > value.requested_count) {
      throw new Error("Invalid bounded step batch progress");
    }
  }
  if ([value.admitted_count, value.applied_count, value.settled_count].some((n) => n > value.attempted_count)
      || !["reserved", "ready", "waiting", "indeterminate", "stopped", "complete"].includes(value.phase)
      || typeof value.advancing !== "boolean" || !Array.isArray(value.entries) || value.entries.length > STEP_BATCH_LIMITS.page) {
    throw new Error("Invalid step batch outcome");
  }
  if (value.phase === "complete" && (value.applied_count !== value.requested_count
      || value.settled_count !== value.requested_count)) throw new Error("Step batch completion lacks settled applied steps");
  if (value.blocking_index != null && (!Number.isSafeInteger(value.blocking_index)
      || value.blocking_index < 0 || value.blocking_index >= value.attempted_count)) {
    throw new Error("Invalid step batch blocking entry");
  }
  if (value.next_offset != null && (!Number.isSafeInteger(value.next_offset)
      || value.next_offset !== value.offset + value.entries.length || value.next_offset <= value.offset
      || value.next_offset >= value.attempted_count)) throw new Error("Invalid step batch page cursor");
  const failure = (detail) => {
    if (detail != null && (typeof detail.code !== "string" || encoder.encode(detail.code).length > 128
        || typeof detail.message !== "string" || encoder.encode(detail.message).length > 512
        || typeof detail.diagnostic_truncated !== "boolean")) throw new Error("Invalid step batch diagnostic");
  };
  for (let i = 0; i < value.entries.length; i++) {
    const entry = value.entries[i];
    if (!entry || entry.index !== value.offset + i || entry.index >= value.attempted_count
        || typeof entry.command_id !== "string" || !entry.command_id || encoder.encode(entry.command_id).length > 128
        || !["in_flight", "not_admitted", "observed", "indeterminate"].includes(entry.submission_state)) {
      throw new Error("Invalid step batch receipt entry");
    }
    failure(entry.observation_error);
    if (entry.submission_state === "not_admitted" && (entry.receipt != null || entry.observation_error == null)) {
      throw new Error("A refused step admission must preserve its reason without inventing a receipt");
    }
    if (entry.receipt != null) {
      const receipt = entry.receipt;
      if (receipt.command_id !== entry.command_id
          || !["admitted", "applied", "rejected", "failed"].includes(receipt.application_state)
          || !["not_required", "pending", "committed_volatile", "durable", "failed"].includes(receipt.journal_state)
          || !validReceiptSettlement(receipt)) {
        throw new Error("Step batch receipt does not identify its attempted command");
      }
      if (value.phase === "complete" && receipt.settled === false) {
        throw new Error("Step batch completion contradicts an unsettled command receipt");
      }
      failure(receipt.application_failure);
      failure(receipt.journal_failure);
    }
  }
  const page = structuredClone(value);
  for (const entry of page.entries) {
    if (entry.observation_error) Object.freeze(entry.observation_error);
    if (entry.receipt) {
      if (entry.receipt.application_failure) Object.freeze(entry.receipt.application_failure);
      if (entry.receipt.journal_failure) Object.freeze(entry.receipt.journal_failure);
      Object.freeze(entry.receipt);
    }
    Object.freeze(entry);
  }
  Object.freeze(page.entries);
  return Object.freeze(page);
}

function waitForStepBatch(milliseconds, signal) {
  return new Promise((resolve) => {
    const finish = () => { clearTimeout(timer); signal.removeEventListener("abort", finish); resolve(); };
    const timer = setTimeout(finish, milliseconds);
    signal.addEventListener("abort", finish, { once: true });
    if (signal.aborted) finish();
  });
}

const STEP_BATCH_REFERENCE = "scriptbots.remote-step-batch.v1";
const STEP_BATCH_REFERENCE_BYTES = 4096;

function batchReferenceUrl(value) {
  if (typeof value !== "string" || value.length > 2048) throw new Error("Invalid batch endpoint");
  const url = new URL(value);
  if (!["ws:", "wss:"].includes(url.protocol) || value !== url.href || url.username || url.password
      || url.search || url.hash) throw new Error("Batch endpoint cannot be saved in this tab");
  return value;
}

function decodeBatchReference(raw) {
  if (typeof raw !== "string" || raw.length > STEP_BATCH_REFERENCE_BYTES
      || encoder.encode(raw).length > STEP_BATCH_REFERENCE_BYTES) throw new Error("Oversized or invalid batch reference");
  const value = JSON.parse(raw);
  const exactKeys = (object, keys) => object && typeof object === "object" && !Array.isArray(object)
    && Object.keys(object).length === keys.length && keys.every((key) => Object.hasOwn(object, key));
  if (!exactKeys(value, ["url", "sessionId", "creation", "batchId"])) throw new Error("Invalid saved batch fields");
  const { url, sessionId, creation, batchId } = value;
  batchReferenceUrl(url);
  decimal(sessionId);
  if (batchId !== null) stepBatchIdentifier(batchId);
  if (creation !== null) {
    if (!exactKeys(creation, ["count", "idempotency_key"])) throw new Error("Invalid saved reservation fields");
    stepBatchCount(creation.count);
    if (typeof creation.idempotency_key !== "string" || !/^web-step-batch-[0-9a-f]{32}$/.test(creation.idempotency_key)) {
      throw new Error("Invalid saved reservation key");
    }
  } else if (batchId === null) throw new Error("Missing saved batch identity");
  return { source: Object.freeze({ url, sessionId }),
    creation: creation && Object.freeze({ count: creation.count, idempotency_key: creation.idempotency_key }), batchId };
}

/** Explicit continuation retains creation identity and never guesses a missing admission. */
export class RemoteStepBatchController {
  #savedConflict = null;

  constructor({ getClient, canAdvance = () => true, onChange = () => {}, now = () => performance.now(), wait = waitForStepBatch, tabStorage }) {
    this.getClient = getClient;
    this.canAdvance = canAdvance;
    this.onChange = onChange;
    this.now = now;
    this.wait = wait;
    this.tabStorage = tabStorage;
    this.recoveryWarning = "";
    this.observedReference = undefined;
    this.recoveryBlocked = false;
    this.recoveryUnreadable = false;
    this.source = null;
    this.creation = null;
    this.batchId = null;
    this.page = null;
    this.pending = null;
    this.missing = false;
    this.notice = "Run a bounded number of steps on the connected server, or open a retained batch ID.";
    this.#restoreReference();
  }

  // Restore only identity. A reload neither contacts the server nor restores
  // a terminal outcome, a receipt, or permission to continue running steps.
  #restoreReference() {
    this.#savedConflict = null;
    if (!this.tabStorage) { this.observedReference = null; return true; }
    let raw;
    try {
      raw = this.tabStorage().getItem(STEP_BATCH_REFERENCE);
    } catch {
      this.recoveryUnreadable = true;
      if (!this.source) this.recoveryBlocked = true;
      this.recoveryWarning = "This tab could not read its saved batch reference. Refresh Saved Batch Reference before starting another batch.";
      return false;
    }
    this.observedReference = raw;
    this.recoveryUnreadable = false;
    if (raw === null) {
      this.recoveryBlocked = false;
      this.recoveryWarning = "";
      return true;
    }
    try {
      const saved = decodeBatchReference(raw);
      if (this.source && !this.#ownsReference(raw)) {
        this.#savedConflict = Object.freeze(saved);
        throw new Error("A different original is saved");
      }
      if (!this.source) {
        this.source = saved.source;
        this.creation = saved.creation;
        this.batchId = saved.batchId;
      } else if (this.batchId === null) this.batchId = saved.batchId;
      this.recoveryBlocked = false;
      this.recoveryWarning = "";
      this.notice = `Recovered this tab's batch reference. Reconnect to ${this.source.url} (session ${this.source.sessionId}) to inspect or explicitly resume it.`;
      return true;
    } catch {
      this.recoveryBlocked = true;
      this.recoveryWarning = "The saved batch reference is invalid or conflicts with the original held in memory. Reread it with Refresh Saved Batch Reference, then explicitly clear it before continuing.";
      return false;
    }
  }

  #ownsReference(raw) {
    if (!this.source || raw === null || raw === undefined) return false;
    try {
      const saved = decodeBatchReference(raw);
      if (saved.source.url !== this.source.url || saved.source.sessionId !== this.source.sessionId) return false;
      if (this.creation === null) return saved.creation === null && saved.batchId === this.batchId;
      return saved.creation?.count === this.creation.count
        && saved.creation.idempotency_key === this.creation.idempotency_key
        && (saved.batchId === this.batchId || saved.batchId === null || this.batchId === null);
    } catch { return false; }
  }

  // Recheck immediately before writing or continuing. An exact known original
  // remains retryable through a storage outage; a new reservation never does.
  #checkReference({ allowUnreadable = false } = {}) {
    if (!this.tabStorage) return true;
    let raw;
    try { raw = this.tabStorage().getItem(STEP_BATCH_REFERENCE); }
    catch {
      this.#savedConflict = null;
      this.recoveryUnreadable = true;
      this.recoveryWarning = "This tab could not read its saved batch reference. The current original remains in memory only; refresh saved recovery before starting another batch.";
      return allowUnreadable && !!this.source && !this.recoveryBlocked;
    }
    this.recoveryUnreadable = false;
    if (raw !== this.observedReference) {
      this.#savedConflict = null;
      if (this.#ownsReference(raw)) {
        this.observedReference = raw;
        this.recoveryBlocked = false;
      } else {
        this.recoveryBlocked = true;
        this.recoveryWarning = "The saved batch reference changed. The current original was retained. Refresh Saved Batch Reference before clearing or continuing.";
        return false;
      }
    }
    return !this.recoveryBlocked;
  }

  #saveReference() {
    if (!this.tabStorage) return true;
    if (!this.#checkReference()) return false;
    // A private endpoint is a memory-only choice, never permission to erase
    // another saved reference.
    try { batchReferenceUrl(this.source.url); }
    catch {
      this.recoveryWarning = "This private endpoint reference is held in memory only. Copy the batch ID before reloading.";
      return true;
    }
    try {
      const raw = JSON.stringify({ ...this.source, creation: this.creation, batchId: this.batchId });
      decodeBatchReference(raw);
      this.tabStorage().setItem(STEP_BATCH_REFERENCE, raw);
      this.observedReference = raw;
      this.recoveryWarning = "";
    } catch {
      this.recoveryWarning = "This reference is held in memory only; saving it could not be confirmed. Keep this tab open and copy the batch ID before reloading.";
    }
    return true;
  }

  get terminal() { return ["complete", "stopped"].includes(this.page?.phase); }
  get conflictingSavedReference() { return this.#savedConflict; }
  get canStart() { return !this.pending && !this.recoveryBlocked && !this.recoveryUnreadable && (!this.source || this.terminal); }
  get canRefreshReference() { return !this.pending; }
  get canClearReference() { return !this.pending && (!!this.source || this.recoveryBlocked || this.recoveryUnreadable || this.observedReference != null); }
  get canResume() { return !this.pending && this.connected && !this.terminal && !this.missing && !this.recoveryBlocked; }

  refreshReference() {
    if (this.pending) throw new Error("Wait for the pending batch request before refreshing its saved reference");
    const recovered = this.#restoreReference();
    if (recovered && this.observedReference === null) {
      this.notice = this.source
        ? "No batch reference is saved. The original in this tab remains selected; inspect or resume it explicitly."
        : "No batch reference is saved. Starting a batch requires an explicit request.";
    }
    this.onChange(this);
    return recovered;
  }

  get connected() {
    const client = this.getClient();
    return !!this.source && client?.state === "connected" && client.url === this.source.url
      && client.tracker.sessionId === this.source.sessionId;
  }

  client() {
    if (!this.connected) throw new Error("Reconnect to this batch's original server and session before continuing");
    return this.getClient();
  }

  attach() {
    const client = this.getClient();
    if (client?.state !== "connected" || !client.tracker.sessionId) throw new Error("Connect to a server before selecting a batch");
    this.source = Object.freeze({ url: client.url, sessionId: client.tracker.sessionId });
  }

  accept(value) {
    const page = validateRemoteStepBatch(value, { sessionId: this.source.sessionId,
      batchId: this.batchId ?? undefined, count: this.creation?.count });
    const learnedId = this.batchId === null;
    this.batchId = page.batch_id;
    if (learnedId) this.#saveReference();
    this.page = page;
    this.missing = false;
    this.onChange(this); // Expose the retained ID before the first advance request.
    return page;
  }

  async execute(operation, { continuation = false } = {}) {
    if (this.pending) throw new Error("A batch request is already pending");
    const pending = { abort: new AbortController(), reason: null, continuation };
    this.pending = pending;
    this.onChange(this);
    try {
      await operation(pending.abort.signal);
      return true;
    } catch (error) {
      this.missing = error instanceof RemoteOwnerHttpError && error.status === 404 && !!this.batchId;
      this.notice = pending.reason ?? (this.missing
        ? "This server has no retained record for this batch ID. Its earlier outcome is unknown; no replacement batch was created."
        : `Batch outcome could not be confirmed: ${error.message || error}. Refresh or resume the same request.`);
      return false;
    } finally {
      this.pending = null;
      this.onChange(this);
    }
  }

  async start(count) {
    stepBatchCount(count);
    if (!this.canStart) throw new Error("Resolve the retained batch before starting another one");
    if (!this.canAdvance()) throw new Error("Return to the live, healthy owner before running a batch");
    const previous = { source: this.source, creation: this.creation, batchId: this.batchId, page: this.page, missing: this.missing };
    const creation = Object.freeze({ count, idempotency_key: uniqueRequestId("step-batch") });
    this.attach();
    this.creation = creation;
    this.batchId = null;
    this.page = null;
    this.missing = false;
    if (!this.#saveReference()) {
      Object.assign(this, previous);
      this.onChange(this);
      throw new Error("Refresh Saved Batch Reference before starting another batch; no reservation was submitted");
    }
    return this.execute(async (signal) => {
      this.notice = "Reserving the batch; no steps have been requested yet.";
      this.accept(await this.client().createStepBatch(this.creation, { sessionId: this.source.sessionId, signal }));
      await this.advance(signal);
    }, { continuation: true });
  }

  async open(batchId) {
    stepBatchIdentifier(batchId);
    if (this.pending) throw new Error("Wait for the current batch request before opening another ID");
    if (this.source && this.connected && batchId === this.batchId) return this.refresh(0);
    if (this.source && !this.terminal) throw new Error("Resolve or explicitly clear the retained batch before opening another ID");
    this.attach();
    this.#savedConflict = null;
    this.creation = null;
    this.batchId = batchId;
    if (!this.#saveReference()) {
      this.recoveryBlocked = true;
      this.recoveryWarning += " This inspected reference is held in memory only; continuation requires rereading or explicitly clearing the saved reference.";
    }
    this.page = null;
    this.missing = false;
    return this.refresh(0);
  }

  clearReference() {
    if (this.pending) throw new Error("Wait for the pending batch request before clearing its reference");
    let preserveCurrent = false;
    if (this.tabStorage) {
      let storage, raw;
      try {
        storage = this.tabStorage();
        raw = storage.getItem(STEP_BATCH_REFERENCE);
      } catch {
        this.#savedConflict = null;
        this.recoveryUnreadable = true;
        this.recoveryWarning = "The saved batch reference could not be read, so nothing was cleared. The original remains in memory. Refresh Saved Batch Reference and try again.";
        this.onChange(this);
        return false;
      }
      if (raw !== this.observedReference) {
        this.#savedConflict = null;
        this.recoveryBlocked = true;
        this.recoveryWarning = "The saved batch reference changed, so nothing was cleared. Use Refresh Saved Batch Reference to reread it before clearing.";
        this.onChange(this);
        return false;
      }
      preserveCurrent = !!this.source && raw !== null && !this.#ownsReference(raw);
      try {
        if (raw !== null) storage.removeItem(STEP_BATCH_REFERENCE);
      } catch {
        this.#savedConflict = null;
        this.recoveryUnreadable = true;
        this.recoveryWarning = "Erasing the saved batch reference could not be confirmed. The original remains in memory. Refresh Saved Batch Reference before clearing again.";
        this.onChange(this);
        return false;
      }
    }
    this.observedReference = null;
    this.#savedConflict = null;
    this.recoveryBlocked = false;
    this.recoveryUnreadable = false;
    this.recoveryWarning = "";
    if (preserveCurrent) {
      this.notice = "Cleared the conflicting saved reference. The original held in this tab remains selected; inspect, resume, or clear it explicitly. Earlier server work is unchanged.";
      this.onChange(this);
      return true;
    }
    const previousId = this.batchId;
    this.source = null;
    this.creation = null;
    this.batchId = null;
    this.page = null;
    this.missing = false;
    this.notice = `Cleared the local batch reference${previousId ? ` to ${previousId}` : ""}. Earlier server work is unchanged; no step was cancelled, submitted or retried.`;
    this.onChange(this);
    return true;
  }

  async refresh(offset = this.page?.offset ?? 0) {
    if (!this.batchId) throw new Error("Resume the unchanged creation request to recover its batch ID");
    return this.execute(async (signal) => {
      this.accept(await this.client().stepBatchStatus(this.batchId, { sessionId: this.source.sessionId, offset, signal }));
      this.notice = "Read the retained batch outcome. Reading never submits another step.";
    });
  }

  async resume() {
    if (!this.source) throw new Error("Choose a batch before resuming");
    return this.execute(async (signal) => {
      if (!this.#checkReference({ allowUnreadable: true })) throw new Error("Reread the saved batch reference before resuming the retained original");
      const client = this.client();
      const options = { sessionId: this.source.sessionId, signal };
      if (!this.batchId && !this.canAdvance()) throw new Error("Return to the live owner before recovering a reservation");
      this.accept(this.batchId ? await client.stepBatchStatus(this.batchId, options)
        : await client.createStepBatch(this.creation, options));
      await this.advance(signal);
    }, { continuation: true });
  }

  async advance(signal) {
    const deadline = this.now() + 10000;
    let calls = 0;
    while (!signal.aborted && !this.terminal && this.page?.phase !== "indeterminate"
        && this.now() < deadline && calls < 100) {
      if (!this.#checkReference({ allowUnreadable: true })) {
        this.notice = "Batch continuation is paused because its saved reference changed. Refresh Saved Batch Reference; the original request and batch ID remain retained.";
        return;
      }
      if (!this.canAdvance()) {
        this.notice = "Batch continuation is paused. Return to the live, healthy owner, then resume explicitly.";
        return;
      }
      this.notice = "Advancing the retained batch; each request admits a bounded number of steps.";
      this.accept(await this.client().advanceStepBatch(this.batchId, { sessionId: this.source.sessionId, signal }));
      calls += 1;
      if (!this.terminal && this.page.phase !== "indeterminate") await this.wait(100, signal);
    }
    if (signal.aborted) return;
    this.notice = this.page?.phase === "complete" ? "All requested steps applied and their journal outcomes settled. See each receipt for its durability."
      : this.page?.phase === "stopped" ? "The batch stopped at a known command or journal failure. Earlier applied steps remain applied."
        : this.page?.phase === "indeterminate" ? "An attempted step has an unconfirmed outcome. Refresh its receipt; no later steps will be submitted while it is unknown."
          : "This continuation window finished. Resume the same batch to request further steps.";
  }

  syncAuthority() {
    if (this.pending?.continuation && (!this.connected || !this.canAdvance())) {
      this.pause("Batch continuation paused because its live owner is unavailable or the view changed. Refresh the retained outcome before resuming.");
    }
  }

  pause(reason = "Batch continuation paused. Refresh any outstanding outcome before resuming.") {
    if (!this.pending || this.pending.abort.signal.aborted) return;
    this.pending.reason = reason;
    this.pending.abort.abort();
    this.notice = reason;
    this.onChange(this);
  }
}

function experimentIdentifier(value) {
  if (typeof value !== "string" || !/^[A-Za-z0-9_.-]{1,128}$/.test(value) || value === "." || value.includes("..")) {
    throw new Error("Invalid bounded experiment identity");
  }
  return value;
}

function labPageQuery(cursor, limit) {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) throw new Error("Invalid bounded Lab page size");
  if (cursor !== null && (decimal(cursor) > BigInt(Number.MAX_SAFE_INTEGER))) throw new Error("Lab page cursor exceeds exact browser integers");
  return { limit: String(limit), ...(cursor === null ? {} : { cursor }) };
}

/** Bytes are bounded before allocation, then checked against the catalog's exact SHA-256. */
async function downloadLabBytes(url, metadata, sessionId, signal) {
  if (!globalThis.crypto?.subtle) throw new Error("SHA-256 verification requires a secure browser context");
  const abort = new AbortController();
  const cancel = () => abort.abort();
  if (signal?.aborted) cancel();
  signal?.addEventListener("abort", cancel, { once: true });
  const timeout = setTimeout(cancel, 15000);
  try {
    const response = await fetch(url, { cache: "no-store", credentials: "omit",
      headers: { "X-ScriptBots-Session": sessionId }, signal: abort.signal });
    const limit = response.ok ? metadata.byte_size : 16 * 1024;
    const advertised = response.headers.get("content-length");
    if (advertised !== null && (!/^(0|[1-9][0-9]*)$/.test(advertised)
        || Number(advertised) > limit || (response.ok && Number(advertised) !== metadata.byte_size))) {
      await response.body?.cancel();
      throw new Error("Artifact response size differs from its catalog metadata");
    }
    if (!response.body) throw new Error("The host returned no artifact bytes");
    const reader = response.body.getReader(), chunks = [];
    let length = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        length += value.byteLength;
        if (length > limit || length > MAX_LAB_ARTIFACT_BYTES) {
          await reader.cancel();
          throw new Error("Artifact response exceeds its exact byte bound");
        }
        chunks.push(value);
      }
    } finally { reader.releaseLock(); }
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
    if (!response.ok) {
      let detail;
      try { detail = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)); } catch (_) { /* Report bounded HTTP status when no JSON error exists. */ }
      throw new Error(detail?.message || detail?.error || `Artifact download failed (${response.status})`);
    }
    if (length !== metadata.byte_size) throw new Error("Artifact response is truncated");
    const checksum = Array.from(new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes)),
      (byte) => byte.toString(16).padStart(2, "0")).join("");
    if (checksum !== metadata.checksum_sha256) throw new Error("Downloaded artifact SHA-256 differs from its verified catalog entry");
    return new Blob([bytes], { type: metadata.content_type });
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", cancel);
  }
}

function decimal(value, bits = 64) {
  const maxDigits = bits === 128 ? 39 : 20;
  if (typeof value !== "string" || value.length > maxDigits || !/^(0|[1-9][0-9]*)$/.test(value)) {
    throw new Error("Remote identity must be a canonical decimal string");
  }
  const number = BigInt(value);
  if (number >= (1n << BigInt(bits))) throw new Error("Remote identity exceeds its integer range");
  return number;
}

function validateChannels(channels) {
  if (!Array.isArray(channels) || channels.length < 1 || channels.length > CHANNELS.length
      || new Set(channels).size !== channels.length || channels.some((channel) => !CHANNELS.includes(channel))) {
    throw new Error("Choose one to three distinct remote channels: canvas, telemetry, events");
  }
  return [...channels];
}

function validateRate(maxFps) {
  if (!Number.isInteger(maxFps) || maxFps < 1 || maxFps > 120) {
    throw new Error("Remote frame rate must be an integer from 1 through 120");
  }
  return maxFps;
}

function samePublication(left, right) {
  return IDENTITY_FIELDS.every((field) => left.identity[field] === right.identity[field])
    && left.playback.paused === right.playback.paused
    && left.playback.speedMultiplier === right.playback.speedMultiplier;
}

function metadata(frame) {
  return { identity: { ...frame.identity }, playback: { ...frame.playback } };
}

/** Pure consumer cursor state, shared by the socket adapter and focused tests. */
export class RemoteFrameTracker {
  constructor(channels = CHANNELS) {
    this.channels = validateChannels(channels);
    this.sessionId = null;
    this.afterEvent = 0n;
    this.observed = new Map();
    this.freshSnapshots = new Set();
  }

  /** Revalidate each new connection without discarding its earlier source floors. */
  beginConnection(channels = this.channels) {
    this.freshSnapshots = new Set(validateChannels(channels).filter((channel) => channel !== "events"));
  }

  acknowledge(sessionId, channels = this.channels) {
    decimal(sessionId, 128);
    if (this.sessionId !== null && this.sessionId !== sessionId) {
      const error = new Error("The server session changed; explicitly connect to the new session to start a fresh view");
      error.code = "session_changed";
      throw error;
    }
    this.channels = validateChannels(channels);
    this.sessionId = sessionId;
  }

  resume(channels = this.channels) {
    if (this.sessionId === null) return undefined;
    const snapshots = validateChannels(channels).filter((channel) => channel !== "events");
    // One scalar resume cursor must not skip a canvas that arrived after its
    // sibling telemetry. An unseen channel has no cursor: revision zero itself
    // may still need delivering from a paused, freshly started host.
    const resume = { session_id: this.sessionId, after_event: String(this.afterEvent) };
    if (snapshots.length && snapshots.every((channel) => this.observed.has(channel) && !this.freshSnapshots.has(channel))) {
      const revisions = snapshots.map((channel) => BigInt(this.observed.get(channel).identity.publicationRevision));
      resume.after_revision = String(revisions.reduce((minimum, value) => value < minimum ? value : minimum));
    }
    return resume;
  }

  /** Deliver synchronously, then commit cursors. Refusal leaves all cursors unchanged. */
  accept(frame, consume) {
    const freshSnapshots = this.freshSnapshots;
    if (frame?.schema !== "scriptbots.remote-frame.v2" || !this.channels.includes(frame.kind)
        || this.sessionId === null || frame.identity?.sessionId !== this.sessionId) {
      throw new Error("Remote frame has an unnegotiated schema, channel or session");
    }
    for (const field of IDENTITY_FIELDS) decimal(frame.identity[field], field === "sessionId" ? 128 : 64);
    decimal(frame.coalescedPublications);
    if (typeof frame.playback?.paused !== "boolean" || !Number.isFinite(frame.playback.speedMultiplier)
        || frame.playback.speedMultiplier < 0) throw new Error("Invalid observed remote playback state");
    const revision = BigInt(frame.identity.publicationRevision);
    const previous = this.observed.get(frame.kind);
    if (previous) {
      const priorRevision = BigInt(previous.identity.publicationRevision);
      if (revision < priorRevision) throw new Error("Remote channel publication regressed");
      for (const field of ["scientificRevision", "controlRevision", "configRevision", "tick"]) {
        if (BigInt(frame.identity[field]) < BigInt(previous.identity[field])) {
          throw new Error("Remote source revision regressed within a session");
        }
      }
    }
    for (const observed of this.observed.values()) {
      if (observed.identity.publicationRevision === frame.identity.publicationRevision
          && !samePublication(observed, frame)) {
        throw new Error("Remote channels disagree about the same publication");
      }
    }
    let nextEvent = this.afterEvent;
    if (frame.kind === "events") {
      const page = frame.payload;
      const after = decimal(page?.afterEvent);
      const earliest = decimal(page.earliestRetained);
      const latest = decimal(page.latestEvent);
      if (after > latest || earliest === 0n || earliest > latest + 1n
          || !Array.isArray(page.events) || page.events.length > 64) {
        throw new Error("Invalid remote event retention bounds");
      }
      const missing = after + 1n < earliest;
      if (missing !== (page.gap != null) || (missing
          && (decimal(page.gap.firstMissing) !== after + 1n || decimal(page.gap.lastMissing) !== earliest - 1n))) {
        throw new Error("Remote event loss was not described by an exact gap");
      }
      let next = after + 1n > earliest ? after + 1n : earliest;
      for (const event of page.events) {
        if (decimal(event.sequence) !== next || next > latest || event.record?.schemaVersion !== 1
            || decimal(event.record.tick) > BigInt(frame.identity.tick)) {
          throw new Error("Remote event page is not a contiguous source-bound sequence");
        }
        next += 1n;
      }
      nextEvent = page.events.length ? next - 1n : (missing ? earliest - 1n : after);
      if (after < this.afterEvent && nextEvent <= this.afterEvent) return false;
      if (after !== this.afterEvent) throw new Error("Remote event page does not follow the consumed cursor");
    } else {
      if (!Number.isSafeInteger(frame.payload?.tick) || frame.payload.tick < 0
          || String(frame.payload.tick) !== frame.identity.tick) {
        throw new Error("Remote payload tick differs from its exact publication identity");
      }
      if (previous?.identity.publicationRevision === frame.identity.publicationRevision && !freshSnapshots.has(frame.kind)) return false;
    }
    const accepted = consume(frame);
    if (accepted && typeof accepted.then === "function") {
      throw new Error("Remote frame consumers must commit synchronously");
    }
    if (accepted === false) throw new Error("Remote frame consumer refused the publication");
    this.afterEvent = nextEvent;
    this.observed.set(frame.kind, metadata(frame));
    freshSnapshots.delete(frame.kind);
    return true;
  }
}

/** Return the server's single-frame credit only after synchronous consumption. */
export function consumeRemoteFrame(tracker, frame, consume, acknowledge) {
  const delivered = tracker.accept(frame, consume);
  const ack = { protocol_version: VERSION, command: "stream_ack",
    session_id: frame.identity.sessionId, channel: frame.kind,
    publication_revision: frame.identity.publicationRevision };
  if (frame.kind === "events") {
    const page = frame.payload;
    ack.after_event = page.events.at(-1)?.sequence ?? page.gap?.lastMissing ?? page.afterEvent;
  }
  acknowledge(ack);
  return delivered;
}

function uniqueRequestId(kind) {
  const random = new Uint8Array(16);
  if (!globalThis.crypto?.getRandomValues) throw new Error("Secure request identities are unavailable");
  globalThis.crypto.getRandomValues(random);
  return `web-${kind}-${Array.from(random, (byte) => byte.toString(16).padStart(2, "0")).join("")}`;
}

function controlText(command, options) {
  const { speed, commandId, idempotencyKey, sessionId, expectedConfigRevision, rules } = options;
  const requestId = options.requestId ?? uniqueRequestId("control");
  if (typeof requestId !== "string" || requestId.trim() !== requestId || !requestId
      || encoder.encode(requestId).length > 1024) throw new Error("Invalid remote request identity");
  const request = { protocol_version: VERSION, request_id: requestId, command };
  if (command !== "status_by_key" && idempotencyKey !== undefined
      || !["status_by_key", "pause_rules"].includes(command) && sessionId !== undefined) {
    throw new Error("Unrelated remote recovery fields");
  }
  if (command !== "pause_rules" && (expectedConfigRevision !== undefined || rules !== undefined)) {
    throw new Error("Unrelated remote pause-rule fields");
  }
  if (["pause", "resume", "step"].includes(command)) {
    if (speed !== undefined || commandId !== undefined) throw new Error("Unrelated remote command fields");
  } else if (command === "speed") {
    if (!Number.isFinite(speed) || speed < 0 || commandId !== undefined) throw new Error("Invalid remote speed request");
    request.speed = speed;
  } else if (command === "pause_rules") {
    if (speed !== undefined || commandId !== undefined) throw new Error("Unrelated remote pause-rule fields");
    decimal(sessionId); decimal(expectedConfigRevision);
    request.session_id = sessionId;
    request.expected_config_revision = expectedConfigRevision;
    request.rules = validateRemotePauseRules(rules);
  } else if (command === "status") {
    if (speed !== undefined || typeof commandId !== "string"
        || !/^[0-9a-f]{32}$/.test(commandId)) throw new Error("Invalid remote status request");
    request.command_id = commandId;
  } else if (command === "status_by_key") {
    if (speed !== undefined || commandId !== undefined || typeof idempotencyKey !== "string"
        || !idempotencyKey || idempotencyKey.trim() !== idempotencyKey || idempotencyKey === requestId
        || encoder.encode(idempotencyKey).length > 1024) throw new Error("Invalid remote recovery key");
    decimal(sessionId);
    request.idempotency_key = idempotencyKey;
    request.session_id = sessionId;
  } else {
    throw new Error("Unknown remote control command");
  }
  return { requestId, text: JSON.stringify(request), command,
    commandId: command === "status" ? commandId : null,
    idempotencyKey: command === "status_by_key" ? idempotencyKey : null };
}

function controlRecoveryFields(value, fields) {
  if (!value || typeof value !== "object" || Array.isArray(value)
      || Object.keys(value).length !== fields.length || fields.some((field) => !Object.hasOwn(value, field))) {
    throw new Error("Saved command recovery has missing or unsupported fields");
  }
}

function controlRecoveryUrl(value) {
  if (typeof value !== "string" || value.length > 2048) throw new Error("Invalid saved command endpoint");
  const url = new URL(value);
  if (!["ws:", "wss:"].includes(url.protocol) || value !== url.href || url.username || url.password
      || url.search || url.hash) throw new Error("Command endpoints with credentials or private parameters cannot be saved");
  return value;
}

/** Parse untrusted tab storage before exposing any retained identity or changing a client. */
export function parseRemoteControlRecovery(raw) {
  if (typeof raw !== "string" || raw.length > REMOTE_CONTROL_RECOVERY_LIMITS.bytes
      || encoder.encode(raw).length > REMOTE_CONTROL_RECOVERY_LIMITS.bytes) {
    throw new Error("Saved command recovery exceeds its byte bound");
  }
  const record = JSON.parse(raw);
  controlRecoveryFields(record, ["schema", "url", "commands"]);
  if (record.schema !== CONTROL_RECOVERY_SCHEMA) throw new Error("Unsupported saved command recovery schema");
  controlRecoveryUrl(record.url);
  if (!Array.isArray(record.commands) || record.commands.length > REMOTE_CONTROL_RECOVERY_LIMITS.entries) {
    throw new Error("Saved command recovery exceeds its command bound");
  }
  const requestIds = new Set(), commandIds = new Set();
  const commands = record.commands.map((entry) => {
    controlRecoveryFields(entry, ["requestId", "sessionId", "command", "speed", "commandId",
      ...(entry?.command === "pause_rules" ? ["expectedConfigRevision", "rules"] : [])]);
    decimal(entry.sessionId);
    if (!["pause", "resume", "step", "speed", "pause_rules"].includes(entry.command)
        || (entry.command !== "speed" && entry.speed !== null)) {
      throw new Error("Saved recovery must identify an original mutation");
    }
    if (typeof entry.requestId !== "string" || !entry.requestId) {
      throw new Error("Invalid saved request identity");
    }
    controlText(entry.command, { requestId: entry.requestId,
      ...controlRecoveryOptions(entry) });
    if (entry.commandId !== null && (typeof entry.commandId !== "string" || !/^[0-9a-f]{32}$/.test(entry.commandId))) {
      throw new Error("Invalid saved canonical command identity");
    }
    const identity = `${entry.sessionId}/${entry.commandId}`;
    if (requestIds.has(entry.requestId) || (entry.commandId !== null && commandIds.has(identity))) {
      throw new Error("Saved command recovery contains duplicate identities");
    }
    requestIds.add(entry.requestId);
    if (entry.commandId !== null) commandIds.add(identity);
    return Object.freeze({ requestId: entry.requestId, sessionId: entry.sessionId, command: entry.command,
      speed: entry.speed, commandId: entry.commandId,
      ...(entry.command === "pause_rules" ? { expectedConfigRevision: entry.expectedConfigRevision,
        rules: validateRemotePauseRules(entry.rules) } : {}) });
  });
  return Object.freeze({ schema: record.schema, url: record.url, commands: Object.freeze(commands) });
}

function controlRecoveryOptions(entry) {
  return entry.command === "speed" ? { speed: entry.speed }
    : entry.command === "pause_rules" ? { sessionId: entry.sessionId,
      expectedConfigRevision: entry.expectedConfigRevision, rules: entry.rules } : {};
}

function retainedControlFields(request) {
  const original = JSON.parse(request.text);
  return { requestId: request.requestId, sessionId: request.sessionId, command: request.command,
    speed: request.command === "speed" ? original.speed : null, commandId: request.commandId,
    ...(request.command === "pause_rules" ? { expectedConfigRevision: original.expected_config_revision,
      rules: validateRemotePauseRules(original.rules) } : {}) };
}

function freezeControlEvidence(value) {
  const copy = structuredClone(value), pending = [copy];
  while (pending.length) {
    const item = pending.pop();
    if (!item || typeof item !== "object" || Object.isFrozen(item)) continue;
    pending.push(...Object.values(item));
    Object.freeze(item);
  }
  return copy;
}

/** Optional owner completion metadata is shared by live and batch receipts. */
function validReceiptSettlement(receipt) {
  return !Object.hasOwn(receipt, "settled") || (typeof receipt.settled === "boolean"
    && (!receipt.settled || (receipt.application_state !== "admitted" && receipt.journal_state !== "pending")));
}

/** A reply is not a settled outcome until both independent owner axes settle. */
function controlReceipt(receipt) {
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)
      || typeof receipt.command_id !== "string" || !/^[0-9a-f]{32}$/.test(receipt.command_id)
      || !["admitted", "applied", "rejected", "failed"].includes(receipt.application_state)
      || !["not_required", "pending", "committed_volatile", "durable", "failed"].includes(receipt.journal_state)
      || (receipt.application_state === "admitted" && !["not_required", "pending"].includes(receipt.journal_state))
      || !validReceiptSettlement(receipt)) {
    throw new Error("Invalid remote command receipt outcome");
  }
  for (const [axis, state] of [["application", receipt.application_state], ["journal", receipt.journal_state]]) {
    const failure = receipt[`${axis}_failure`];
    if (state === "failed" ? !failure || typeof failure.code !== "string"
        || encoder.encode(failure.code).length > 128 || typeof failure.message !== "string"
        || encoder.encode(failure.message).length > 512 || typeof failure.diagnostic_truncated !== "boolean"
      : failure != null) throw new Error("Invalid remote command failure diagnosis");
  }
  return freezeControlEvidence(receipt);
}

/** Legacy volatile receipts do not reveal the owner's required commitment. */
function controlReceiptSettled(receipt) {
  if (typeof receipt.settled === "boolean") return receipt.settled;
  return receipt.application_state !== "admitted"
    && ["not_required", "durable", "failed"].includes(receipt.journal_state);
}

/** Delayed replies cannot undo a previously observed application or commitment. */
function retainControlReceipt(previous, next) {
  if (!previous) return next;
  const retain = (receipt) => {
    // Completion is monotonic. A same-state metadata upgrade must not replace
    // the retained boundary or diagnosis with a later, less complete payload.
    if ((previous.settled === true || next.settled === true) && receipt.settled !== true) {
      return freezeControlEvidence({ ...receipt, settled: true });
    }
    if (receipt === previous && !Object.hasOwn(previous, "settled") && next.settled === false
        && previous.application_state === next.application_state && previous.journal_state === next.journal_state) {
      return freezeControlEvidence({ ...receipt, settled: false });
    }
    return receipt;
  };
  if (previous.application_state !== next.application_state) {
    if (previous.application_state === "admitted") return retain(next);
    if (next.application_state === "admitted") return retain(previous);
    throw new Error("Remote receipt contradicts its retained terminal application state");
  }
  if (previous.application_state === "applied") {
    for (const field of ["applied_tick", "control_revision", "scientific_revision", "config_revision"]) {
      if (previous[field] != null && next[field] != null && previous[field] !== next[field]) {
        throw new Error("Remote receipt changed its retained application boundary");
      }
    }
  }
  if (previous.journal_state === next.journal_state) return retain(previous);
  if (previous.journal_state === "pending") return retain(next);
  if (next.journal_state === "pending") return retain(previous);
  if (previous.journal_state === "committed_volatile" && ["durable", "failed"].includes(next.journal_state)) return retain(next);
  if (["durable", "failed"].includes(previous.journal_state) && next.journal_state === "committed_volatile") return retain(previous);
  throw new Error("Remote receipt contradicts its retained journal outcome");
}

/** One stable selection over retained mutation evidence; selecting never performs I/O. */
export function remoteCommandHistoryView(client, selectedRequestId = null) {
  const entries = client?.controlRequests() ?? Object.freeze([]);
  const selected = entries.find((entry) => entry.requestId === selectedRequestId)
    ?? entries.find((entry) => !entry.settled) ?? entries.at(-1) ?? null;
  const lookup = client?.statusRequest;
  const lookupPending = client?.state === "connected" && !!lookup && !lookup.received
    && lookup.generation === client.generation && lookup.sessionId === client.tracker.sessionId;
  const lookupTargetRequestId = lookup?.command === "status_by_key" ? lookup.idempotencyKey
    : lookup?.command === "status" ? entries.find((entry) =>
      entry.sessionId === lookup.sessionId && entry.commandId === lookup.commandId)?.requestId ?? null : null;
  const readable = client?.state === "connected" && !!selected && selected.sessionId === client.tracker.sessionId;
  return Object.freeze({
    entries, selectedRequestId: selected?.requestId ?? null, selected,
    unresolvedCount: entries.filter((entry) => !entry.settled).length,
    lookupPending, lookupRequestId: lookup?.requestId ?? null, lookupTargetRequestId,
    canRecover: readable && !lookupPending,
    canRefresh: readable && !lookupPending && !!selected.commandId,
  });
}

/** Shared bounded binary decoder for saved cuts and verified historical targets. */
function decodeCheckpointFrame(encoded, decodeFrame) {
  if (typeof encoded !== "string" || encoded.length === 0 || encoded.length % 4 !== 0
      || encoded.length > Math.ceil(MAX_FRAME_BYTES / 3) * 4 || /[^A-Za-z0-9+/=]/.test(encoded)) {
    throw new Error("The saved-world frame exceeds its byte bound or has invalid base64");
  }
  const padding = encoded.endsWith("==") ? 2 : encoded.endsWith("=") ? 1 : 0;
  if (encoded.length / 4 * 3 - padding > MAX_FRAME_BYTES) throw new Error("The saved-world frame exceeds its byte bound");
  const binary = atob(encoded);
  if (binary.length > MAX_FRAME_BYTES || btoa(binary) !== encoded) {
    throw new Error("The saved-world frame exceeds its byte bound or has noncanonical base64");
  }
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  const decoded = decodeFrame(bytes);
  if (decoded?.schema !== "scriptbots.remote-frame.v2" || decoded.kind !== "canvas"
      || decoded.coalescedPublications !== "0") {
    throw new Error("The saved-world response is not one complete reconstructed canvas");
  }
  return { schema: "scriptbots.browser-frame.v1", identity: decoded.identity, snapshot: decoded.payload,
    playback: decoded.playback, environment: decoded.environment };
}

function decodeReplayObservation(result, expected, decodeFrame) {
  if (result?.sourceSessionId !== expected.sessionId || !["scriptbots.checkpoint-replay.v1",
    "scriptbots.checkpoint-canvas.v1"].includes(result?.schema) || result.schema !== expected.schema) {
    throw new Error("The saved observation belongs to a different host or protocol");
  }
  const view = { schema: result.schema, sourceSessionId: result.sourceSessionId, checkpoint: result.checkpoint,
    frame: decodeCheckpointFrame(result.frameBase64, decodeFrame) };
  if (result.schema === "scriptbots.checkpoint-canvas.v1") return validateCheckpointCanvas(view, expected);
  return validateCheckpointReplay({ ...view, targetTick: result.targetTick, maxVerificationTicks: result.maxVerificationTicks,
    verification: result.verification }, expected);
}

/** Read one saved HTTP observation without contacting its host or starting a simulation. */
export async function readReplayObservation(file, decodeFrame, signal) {
  if (!(file instanceof Blob) || file.size < 1 || file.size > MAX_CHECKPOINT_CANVAS_BYTES) {
    throw new Error("Choose a recorded replay JSON file between 1 byte and 12 MiB.");
  }
  signal?.throwIfAborted();
  const bytes = await file.arrayBuffer();
  signal?.throwIfAborted();
  const result = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  return decodeReplayObservation(result, { schema: result?.schema, sessionId: result?.sourceSessionId,
    checkpoint: result?.checkpoint, targetTick: result?.targetTick }, decodeFrame);
}

/** Bounded browser WebSocket client. Reconnect and outcome recovery are explicit. */
export class RemoteStreamClient {
  constructor({ url, decodeFrame, channels = CHANNELS, maxFps = 60,
    onFrame = () => {}, onState = () => {}, onReceipt = () => {}, onOwnerStatus = () => {}, onControlHistoryChange = () => {} }) {
    const parsed = new URL(url, globalThis.location?.href);
    if (!["ws:", "wss:"].includes(parsed.protocol) || parsed.username || parsed.password) {
      throw new Error("Use a ws:// or wss:// endpoint without URL credentials");
    }
    if (typeof decodeFrame !== "function") throw new Error("The remote WASM decoder is unavailable");
    this.url = parsed.href;
    this.decodeFrame = decodeFrame;
    this.channels = validateChannels(channels);
    this.maxFps = validateRate(maxFps);
    this.onFrame = onFrame;
    this.onState = onState;
    this.onReceipt = onReceipt;
    this.onOwnerStatus = onOwnerStatus;
    this.onControlHistoryChange = onControlHistoryChange;
    this.ownerStatus = null;
    this.ownerStatusError = null;
    this.ownerStatusAvailable = false;
    this.ownerStatusEnabled = false;
    this.ownerStatusPending = null;
    this.ownerStatusEpoch = 0;
    this.ownerStatusAttemptAt = -Infinity;
    this.tracker = new RemoteFrameTracker(this.channels);
    this.requests = new Map();
    // Read-only outcome lookup remains possible when all 32 mutation envelopes
    // are unresolved. It has one independent, bounded request slot.
    this.statusRequest = null;
    this.socket = null;
    this.generation = 0;
    this.subscription = null;
    this.state = "disconnected";
  }

  get resume() { return this.tracker.resume(this.channels); }

  /** Immutable mutation history, independent of the single read-only lookup. */
  controlRequests() {
    return Object.freeze([...this.requests.values()].map((request) => Object.freeze({
      ...retainedControlFields(request), receipt: request.receipt, error: request.error, settled: request.settled,
    })));
  }

  /** Save unresolved keys before sending; only a current owner receipt can settle one. */
  exportControlRecovery() {
    const url = controlRecoveryUrl(this.url);
    const commands = [...this.requests.values()].filter((request) => !request.settled).map(retainedControlFields);
    const raw = JSON.stringify({ schema: CONTROL_RECOVERY_SCHEMA, url, commands });
    parseRemoteControlRecovery(raw);
    return raw;
  }

  /** Restore lookup references only; reconnecting and reading outcomes remain explicit. */
  restoreControlRecovery(raw) {
    if (this.state !== "disconnected" || this.socket || this.tracker.sessionId !== null
        || this.requests.size || this.statusRequest) throw new Error("Restore command recovery into a fresh disconnected client");
    const record = parseRemoteControlRecovery(raw);
    if (record.url !== this.url) throw new Error("Saved command recovery belongs to another endpoint");
    const requests = new Map(record.commands.map((entry) => {
      const request = controlText(entry.command, { requestId: entry.requestId,
        ...controlRecoveryOptions(entry) });
      return [entry.requestId, { ...request, sessionId: entry.sessionId, commandId: entry.commandId,
        received: false, receipt: null, error: null, settled: false }];
    }));
    this.requests = requests;
    return requests.size;
  }

  /** Preserve trusted observations across an explicit same-endpoint connection replacement. */
  inheritControlHistory(previous) {
    if (this.state !== "disconnected" || this.socket || this.tracker.sessionId !== null
        || this.requests.size || this.statusRequest) throw new Error("Inherit command history into a fresh disconnected client");
    if (!(previous instanceof RemoteStreamClient) || previous === this || previous.url !== this.url) {
      throw new Error("Command history must come from another client at the same endpoint");
    }
    // Receipts/errors are immutable observations. Copy the mutable envelopes so
    // a late reply on the old connection cannot alter the replacement's history.
    // No socket, subscription, lookup, resume cursor or owner health is inherited.
    this.requests = new Map([...previous.requests].map(([key, request]) => [key, { ...request }]));
    return this.requests.size;
  }

  get ownerAllowsMutation() {
    return this.state === "connected" && this.ownerStatusEnabled && this.ownerStatusAvailable
      && this.ownerStatus?.identity.sessionId === this.tracker.sessionId
      && this.ownerStatus.lifecycle === "running" && this.ownerStatus.health !== "faulted";
  }

  /** Hidden/disconnected sources retain their last observation, never its authority. */
  setOwnerStatusEnabled(value) {
    const enabled = Boolean(value) && this.state === "connected";
    if (enabled === this.ownerStatusEnabled) return;
    this.ownerStatusEnabled = enabled;
    this.ownerStatusAvailable = false;
    this.ownerStatusAttemptAt = -Infinity;
    this.ownerStatusEpoch += 1;
    this.ownerStatusPending?.abort.abort();
    this.onOwnerStatus(this);
    if (enabled) void this.pollOwnerStatus();
  }

  /** One pending request across source changes; a cancelled read cannot overwrite a new owner. */
  async pollOwnerStatus(now = performance.now()) {
    if (!this.ownerStatusEnabled || this.state !== "connected" || this.ownerStatusPending
        || now < this.ownerStatusAttemptAt + OWNER_STATUS_POLL_MS) return false;
    const pending = { abort: new AbortController(), epoch: this.ownerStatusEpoch,
      generation: this.generation, sessionId: this.tracker.sessionId };
    this.ownerStatusPending = pending;
    this.ownerStatusAttemptAt = now;
    const current = () => this.ownerStatusPending === pending && this.ownerStatusEnabled
      && this.state === "connected" && this.ownerStatusEpoch === pending.epoch
      && this.generation === pending.generation && this.tracker.sessionId === pending.sessionId;
    try {
      const response = await this.labJson("/api/v1/owner/status", pending.sessionId, MAX_OWNER_STATUS_BYTES,
        { signal: pending.abort.signal, timeoutMs: 2000 });
      if (!current()) return false;
      const previous = this.ownerStatus?.identity.sessionId === pending.sessionId ? this.ownerStatus : null;
      this.ownerStatus = validateRemoteOwnerStatus(response, pending.sessionId, previous);
      this.ownerStatusError = null;
      this.ownerStatusAvailable = true;
      this.onOwnerStatus(this);
      return true;
    } catch (error) {
      if (current()) {
        this.ownerStatusAvailable = false;
        this.ownerStatusError = String(error.message || error).slice(0, 1024);
        this.onOwnerStatus(this);
      }
      return false;
    } finally {
      if (this.ownerStatusPending === pending) this.ownerStatusPending = null;
    }
  }

  /** Read bounded scientific detail from the same host as the negotiated stream. */
  async inspectAgent(uid, { sessionId, epoch, signal } = {}) {
    return this.readInspection("inspect", MAX_INSPECTION_BYTES, uid, { sessionId, epoch, signal });
  }

  /** Explicit activity reads share the owner endpoint and never subscribe a background probe. */
  async inspectBrain(uid, { sessionId, epoch, signal } = {}) {
    return this.readInspection("brain", MAX_BRAIN_ACTIVITY_BYTES, uid, { sessionId, epoch, signal });
  }

  /** One explicit immutable genome page, independently bounded from activity reads. */
  async inspectGenome(uid, { sessionId, epoch, locusOffset = 0, deltaOffset = 0, signal } = {}) {
    if (!Number.isSafeInteger(locusOffset) || locusOffset < 0 || locusOffset > 65536 || locusOffset % 64 !== 0
        || !Number.isSafeInteger(deltaOffset) || deltaOffset < 0 || deltaOffset > 65536 || deltaOffset % 32 !== 0) {
      throw new Error("Invalid bounded genome page offsets");
    }
    return this.readInspection("genome", 65536, uid, { sessionId, epoch, signal,
      query: { locus_offset: String(locusOffset), delta_offset: String(deltaOffset) } });
  }

  /** Creation reserves identity only. An uncertain retry must keep this exact key/count. */
  async createStepBatch(request, { sessionId, signal } = {}) {
    stepBatchCount(request?.count);
    if (request.idempotency_key !== undefined && (typeof request.idempotency_key !== "string"
        || !request.idempotency_key.trim() || encoder.encode(request.idempotency_key).length > 1024)) {
      throw new Error("Invalid step batch creation key");
    }
    const body = JSON.stringify({ count: request.count, ...(request.idempotency_key === undefined
      ? {} : { idempotency_key: request.idempotency_key }) });
    if (encoder.encode(body).length > 16384) throw new Error("Step batch creation exceeds its 16 KiB request bound");
    const page = await this.labJson("/api/control/step-batches", sessionId, STEP_BATCH_LIMITS.bytes,
      { signal, method: "POST", body, timeoutMs: 2000 });
    return validateRemoteStepBatch(page, { sessionId, count: request.count });
  }

  async advanceStepBatch(batchId, { sessionId, signal } = {}) {
    stepBatchIdentifier(batchId);
    const page = await this.labJson(`/api/control/step-batches/${encodeURIComponent(batchId)}/advance`,
      sessionId, STEP_BATCH_LIMITS.bytes, { signal, method: "POST", timeoutMs: 2000 });
    return validateRemoteStepBatch(page, { sessionId, batchId });
  }

  async stepBatchStatus(batchId, { sessionId, offset = 0, limit = STEP_BATCH_LIMITS.page, signal } = {}) {
    stepBatchIdentifier(batchId);
    if (!Number.isSafeInteger(offset) || offset < 0 || offset > STEP_BATCH_LIMITS.count
        || !Number.isSafeInteger(limit) || limit < 1 || limit > STEP_BATCH_LIMITS.page) {
      throw new Error("Invalid bounded step batch receipt page");
    }
    const page = await this.labJson(`/api/control/step-batches/${encodeURIComponent(batchId)}`,
      sessionId, STEP_BATCH_LIMITS.bytes,
      { signal, query: { offset: String(offset), limit: String(limit) }, timeoutMs: 2000 });
    const result = validateRemoteStepBatch(page, { sessionId, batchId });
    if (result.offset !== offset || result.entries.length > limit) throw new Error("Step batch returned another receipt page");
    return result;
  }

  /** Stage or explicitly retry the same source-bound request through the canonical owner. */
  async intervene(request, { signal } = {}) {
    const url = this.apiUrl("/api/control/browser-intervention", request?.sessionId);
    const body = JSON.stringify(request);
    if (typeof body !== "string" || encoder.encode(body).length > 4096) throw new Error("Intervention request exceeds its 4 KiB bound");
    return boundedOwnerJson(url, 16 * 1024, { signal, method: "POST", body });
  }

  async interventionStatus(commandId, { sessionId, signal } = {}) {
    if (typeof commandId !== "string" || !/^[0-9a-f]{32}$/.test(commandId)) throw new Error("Invalid exact intervention command identity");
    const url = this.apiUrl(`/api/control/browser-intervention/${commandId}`, sessionId, { session_id: sessionId });
    return boundedOwnerJson(url, 16 * 1024, { signal, missingMessage: "no retained command receipt; admission remains unknown" });
  }

  async interventionHistory({ sessionId, epoch, afterSeq, limit = 32, signal } = {}) {
    decimal(epoch); decimal(afterSeq);
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 64) throw new Error("Invalid bounded intervention history page size");
    const url = this.apiUrl("/api/interventions/browser", sessionId,
      { session_id: sessionId, epoch, after_seq: afterSeq, limit: String(limit) });
    return boundedOwnerJson(url, 65536, { signal });
  }

  /** Every Lab read/write is bound to the negotiated owner, including at the HTTP server. */
  async labJson(path, sessionId, byteLimit, { signal, body, method = "GET", query = {}, parse = JSON.parse, timeoutMs = 15000 } = {}) {
    const url = this.apiUrl(path, sessionId, query);
    const generation = this.generation;
    const value = await boundedOwnerJson(url, byteLimit, { signal, body, method, sessionId, timeoutMs, parse });
    this.requireLabSource(sessionId, generation);
    return value;
  }

  requireLabSource(sessionId, generation) {
    if (this.state !== "connected" || this.tracker.sessionId !== sessionId || this.generation !== generation) {
      throw new Error("The remote connection changed while the Lab request was pending; its outcome is unconfirmed");
    }
  }

  /** Discover stored run identities without selecting a live or historical world. */
  async narrativeRuns({ sessionId, cursor = null, limit = NARRATIVE_RUN_PAGE_SIZE, signal } = {}) {
    narrativeRunPageSize(limit);
    if (cursor !== null) narrativeRunCursor(cursor);
    const result = await this.labJson("/api/narrative/runs", sessionId, MAX_NARRATIVE_RUN_CATALOG_BYTES, {
      query: { limit: String(limit), ...(cursor === null ? {} : { cursor }) }, signal,
    });
    return validateNarrativeRunCatalog(result, { cursor, limit });
  }

  /** Discover one explicit stored run's islands before choosing a search scope. */
  async narrativeIslands({ sessionId, runId, afterIslandId = null, limit = NARRATIVE_ISLAND_PAGE_SIZE, signal } = {}) {
    narrativeIslandCatalogRequest(runId, afterIslandId, limit);
    const result = await this.labJson("/api/narrative/islands", sessionId, MAX_NARRATIVE_ISLAND_CATALOG_BYTES, {
      query: { run_id: runId, limit: String(limit),
        ...(afterIslandId === null ? {} : { after_island_id: String(afterIslandId) }) }, signal,
    });
    return validateNarrativeIslandCatalog(result, { runId, afterIslandId, limit });
  }

  /** Read one explicitly selected stored population; the connected owner is never advanced. */
  async narrativePopulation({ sessionId, runId, islandId, limit = NARRATIVE_POPULATION_PAGE_SIZE, throughTick = null, signal } = {}) {
    narrativePopulationRequest(runId, islandId, limit, throughTick);
    const result = await this.labJson("/api/narrative/population", sessionId, MAX_NARRATIVE_POPULATION_BYTES, {
      query: { run_id: runId, island_id: islandId, limit: String(limit),
        ...(throughTick === null ? {} : { through_tick: throughTick }) }, signal,
    });
    return validateNarrativePopulation(result, { runId, islandId, limit, throughTick });
  }

  /** A bounded search over the negotiated host's saved run or live narrative. */
  async searchNarrative({ sessionId, query, runId, islandId, fromTick = "", toTick = "", signal } = {}) {
    if (typeof query !== "string" || !query.trim() || query.includes("\0")
        || query.length > 1024 || encoder.encode(query).length > 1024) throw new Error("Invalid bounded narrative search query");
    const scope = narrativeScope(runId, islandId);
    const from = fromTick === "" ? null : decimal(fromTick);
    const to = toTick === "" ? null : decimal(toTick);
    if (from !== null && to !== null && from >= to) throw new Error("Invalid narrative tick range");
    const rows = await this.labJson("/api/narrative/search", sessionId, 256 * 1024, {
      query: { ...scope, q: query, limit: "32", ...(from !== null ? { from: fromTick } : {}),
        ...(to !== null ? { to: toTick } : {}) }, signal, parse: parseNarrativeJson,
    });
    return narrativeHits(rows, { around: false, scope, minTick: from, maxTick: to === null ? null : to - 1n });
  }

  async narrativeAround({ sessionId, tick, runId, islandId, window = "", signal } = {}) {
    const center = decimal(tick);
    const radius = window === "" ? 100n : decimal(window);
    if (radius > 10000n) throw new Error("Narrative half-window exceeds 10000 ticks");
    const scope = narrativeScope(runId, islandId);
    const rows = await this.labJson("/api/narrative/around/" + tick, sessionId, 1024 * 1024, {
      query: { ...scope, window: String(radius) }, signal, parse: parseNarrativeJson,
    });
    return narrativeHits(rows, { around: true, scope, minTick: center - radius, maxTick: center + radius });
  }

  /** Isolated cohort execution shares the same negotiated owner and HTTP source fence. */
  async listExperiments({ sessionId, cursor = null, limit = 12, signal } = {}) {
    return this.labJson("/api/v1/experiments", sessionId, EXPERIMENT_LIMITS.maxResponseBytes,
      { signal, query: labPageQuery(cursor, limit), parse: parseExperimentJson });
  }

  async createExperiment({ sessionId, request, body }, { signal } = {}) {
    // Revalidate without regenerating the retry key, normalizing the seeds through
    // Number, or capturing a changed form. An uncertain admission retries these bytes.
    const prepared = prepareExperimentRequest(request);
    if (typeof body !== "string" || body !== prepared.body) throw new Error("Experiment retry payload changed");
    return this.labJson("/api/v1/experiments", sessionId, EXPERIMENT_LIMITS.maxResponseBytes,
      { signal, method: "POST", body, parse: parseExperimentJson });
  }

  async experimentStatus(experimentId, { sessionId, signal } = {}) {
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId),
      sessionId, EXPERIMENT_LIMITS.maxResponseBytes, { signal, parse: parseExperimentJson });
  }

  async experimentRunArtifacts(experimentId, runId, { sessionId, signal } = {}) {
    return this.labJson(`/api/v1/experiments/${experimentIdentifier(experimentId)}/runs/${experimentIdentifier(runId)}/artifacts`,
      sessionId, EXPERIMENT_LIMITS.maxRunArtifactResponseBytes, { signal, parse: parseExperimentJson });
  }

  async cancelExperiment(experimentId, { sessionId, signal } = {}) {
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId) + "/cancel",
      sessionId, EXPERIMENT_LIMITS.maxResponseBytes, { signal, method: "POST", parse: parseExperimentJson });
  }

  async resumeExperiment(experimentId, { sessionId, signal } = {}) {
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId) + "/resume",
      sessionId, EXPERIMENT_LIMITS.maxResponseBytes, { signal, method: "POST", parse: parseExperimentJson });
  }

  async retryFailedExperiment(experimentId, { sessionId, expectedGeneration, signal } = {}) {
    if (!Number.isSafeInteger(expectedGeneration) || expectedGeneration < 0) {
      throw new Error("Failed-run retry requires an exact observed status generation");
    }
    const body = JSON.stringify({ expected_generation: expectedGeneration });
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId) + "/retry-failed",
      sessionId, EXPERIMENT_LIMITS.maxResponseBytes, { signal, method: "POST", body, parse: parseExperimentJson });
  }

  /** The server restores complete endpoint evidence and performs its paired analysis. */
  async compareExperiment(experimentId, { sessionId, baseline_variant, challenger_variant, metric, signal } = {}) {
    experimentIdentifier(baseline_variant);
    experimentIdentifier(challenger_variant);
    if (baseline_variant === challenger_variant || !EXPERIMENT_ENDPOINT_METRICS.includes(metric)) {
      throw new Error("Choose distinct experiment variants and a supported endpoint metric");
    }
    const body = JSON.stringify({ baseline_variant, challenger_variant, metric });
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId) + "/compare",
      sessionId, EXPERIMENT_LIMITS.maxResponseBytes, { signal, method: "POST", body, parse: parseExperimentJson });
  }

  async compareExperimentFamily(experimentId, { sessionId, baseline_variant, challenger_variants, metrics, signal } = {}) {
    const request = prepareExperimentComparisonFamilyRequest({ baseline_variant, challenger_variants, metrics });
    return this.labJson("/api/v1/experiments/" + experimentIdentifier(experimentId) + "/compare-family",
      sessionId, EXPERIMENT_LIMITS.maxComparisonFamilyBytes,
      { signal, method: "POST", body: JSON.stringify(request), parse: parseExperimentJson });
  }

  async listCheckpoints({ sessionId, cursor = null, limit = 12, signal } = {}) {
    return this.labJson("/api/v1/checkpoints", sessionId, 128 * 1024,
      { signal, query: labPageQuery(cursor, limit) });
  }

  /** Inspect a bounded saved archive without reading or advancing the live owner. */
  async checkpointArchive(checkpointId, { sessionId, expected, cursor = null, signal } = {}) {
    labIdentifier(checkpointId);
    validateLabCheckpoint(expected);
    parseArchiveCursor(cursor);
    if (expected.checkpoint_id !== checkpointId) throw new Error("Archive request differs from its selected checkpoint");
    const query = { session_id: sessionId, ...(cursor === null ? {} : { cursor }) };
    const result = await this.labJson("/api/v1/checkpoints/" + checkpointId + "/archive", sessionId, 32 * 1024,
      { signal, query, timeoutMs: 35000 });
    return validateCheckpointArchivePage(result, { sessionId, checkpoint: expected, cursor });
  }

  /** Find the acknowledged cut for this owner's event, then verify that exact cut. */
  async eventReplay(targetTick, { sessionId, signal } = {}) {
    const target = parseReplayTarget(targetTick);
    const source = validateLabCheckpoint(await this.labJson("/api/v1/replay/source", sessionId, 16 * 1024,
      { signal, query: { session_id: sessionId, target_tick: targetTick } }));
    if (BigInt(source.tick) > target) throw new Error("The replay source follows the observed event tick");
    return this.checkpointReplay(source.checkpoint_id, { sessionId, expected: source, targetTick, signal });
  }

  /** Decode a bounded saved-world projection without admitting it to the live stream cursor. */
  async checkpointCanvas(checkpointId, { sessionId, expected, signal, includeObservationFile = false } = {}) {
    labIdentifier(checkpointId);
    validateLabCheckpoint(expected);
    if (expected.checkpoint_id !== checkpointId) throw new Error("Preview request differs from its selected checkpoint");
    return this.checkpointObservation(`/api/v1/checkpoints/${checkpointId}/canvas`,
      { schema: "scriptbots.checkpoint-canvas.v1", sessionId, checkpoint: expected },
      { session_id: sessionId }, signal, includeObservationFile);
  }

  /** Historical reads reuse the scientific replay engine and never consume live stream credits. */
  async checkpointReplay(checkpointId, { sessionId, expected, targetTick, signal, includeObservationFile = false } = {}) {
    labIdentifier(checkpointId);
    validateLabCheckpoint(expected);
    const target = parseReplayTarget(targetTick);
    if (expected.checkpoint_id !== checkpointId || target < BigInt(expected.tick)) {
      throw new Error("Replay request differs from its selected checkpoint or precedes its saved tick");
    }
    return this.checkpointObservation(`/api/v1/checkpoints/${checkpointId}/replay`,
      { schema: "scriptbots.checkpoint-replay.v1", sessionId, checkpoint: expected, targetTick },
      { session_id: sessionId, target_tick: targetTick }, signal, includeObservationFile);
  }

  /** Keep the original scientific JSON bytes, including all full-width journal identities. */
  async downloadReplayPackage(checkpoint, { sessionId, signal } = {}) {
    validateLabCheckpoint(checkpoint);
    const id = labIdentifier(checkpoint.checkpoint_id);
    return this.labJson(`/api/v1/checkpoints/${id}/replay-package`, sessionId, MAX_REPLAY_PACKAGE_BYTES, {
      query: { session_id: sessionId }, signal, timeoutMs: 35000,
      parse(text, bytes) {
        const envelope = JSON.parse(text);
        const payload = envelope?.payload;
        if (envelope?.schema !== "scriptbots.portable-replay.v1"
            || !/^[a-f0-9]{64}$/.test(envelope.checksum_blake3 || "")
            || payload?.source_session_id !== sessionId || !payload.checkpoint
            || !sameCheckpoint(validateLabCheckpoint(payload.checkpoint), checkpoint)) {
          throw new Error("The portable replay package differs from the selected checkpoint or host session");
        }
        return new Blob([bytes], { type: "application/json" });
      },
    });
  }

  /** Send the original bytes to an explicitly selected reconstruction helper. Its
   * live session identifies the recipient, independently of the recorded owner. */
  async reviewReplayPackage(file, { sessionId, targetTick = "", signal } = {}) {
    if (!(file instanceof Blob) || file.size < 1 || file.size > MAX_REPLAY_PACKAGE_BYTES) {
      throw new Error("Choose a portable replay between 1 byte and 32 MiB");
    }
    if (targetTick !== "") parseReplayTarget(targetTick);
    if (!globalThis.crypto?.subtle) throw new Error("Checking a replay package requires a secure browser context");
    const generation = this.generation;
    signal?.throwIfAborted();
    const bytes = await file.arrayBuffer();
    const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
    const checksum = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    signal?.throwIfAborted();
    this.requireLabSource(sessionId, generation);
    const result = await this.labJson("/api/v1/replay/package", sessionId, MAX_CHECKPOINT_CANVAS_BYTES, {
      method: "POST", body: file, signal, timeoutMs: 65000,
      query: targetTick === "" ? {} : { target_tick: targetTick },
    });
    if (result?.schema !== "scriptbots.detached-replay.v1" || result.packageSha256 !== checksum) {
      throw new Error("The helper's observation does not identify the selected replay file");
    }
    const wire = result.observation;
    const preview = decodeReplayObservation(wire, { schema: "scriptbots.checkpoint-replay.v1",
      sessionId: wire?.sourceSessionId, checkpoint: wire?.checkpoint,
      targetTick: targetTick || String(wire?.checkpoint?.tick) }, this.decodeFrame);
    const endpoint = decimal(result.verifiedThroughTick);
    if (typeof result.capturedCurrentDigest !== "string" || !/^[0-9a-f]{16}$/.test(result.capturedCurrentDigest)
        || endpoint < BigInt(preview.targetTick)
        || endpoint - BigInt(preview.checkpoint.tick) > BigInt(preview.maxVerificationTicks)
        || (preview.verification.kind === "captured_interval"
          && (preview.verification.verifiedThroughTick !== result.verifiedThroughTick
            || preview.verification.capturedCurrentDigest !== result.capturedCurrentDigest))) {
      throw new Error("The helper's endpoint proof differs from the observed interval");
    }
    return { preview, packageSha256: checksum, verifiedThroughTick: result.verifiedThroughTick,
      capturedCurrentDigest: result.capturedCurrentDigest };
  }

  async checkpointObservation(path, expected, query, signal, includeObservationFile) {
    let responseText;
    const parse = includeObservationFile ? (text) => { responseText = text; return JSON.parse(text); } : JSON.parse;
    const result = await this.labJson(path, expected.sessionId, MAX_CHECKPOINT_CANVAS_BYTES,
      { signal, query, timeoutMs: 35000, parse });
    const view = decodeReplayObservation(result, expected, this.decodeFrame);
    if (includeObservationFile) view.observationFile = new Blob([responseText], { type: "application/json" });
    return view;
  }

  decodeCheckpointFrame(encoded) {
    return decodeCheckpointFrame(encoded, this.decodeFrame);
  }

  async listCheckpointBranches({ sessionId, cursor = null, limit = 12, signal } = {}) {
    return this.labJson("/api/v1/checkpoints/branches", sessionId, 128 * 1024,
      { signal, query: labPageQuery(cursor, limit) });
  }

  async saveCheckpoint({ sessionId, description, idempotency_key }, { signal } = {}) {
    if (typeof idempotency_key !== "string" || !idempotency_key.trim() || encoder.encode(idempotency_key).length > 1024
        || (description != null && (typeof description !== "string" || encoder.encode(description).length > 4096))) {
      throw new Error("Invalid bounded checkpoint save or retry identity");
    }
    const body = JSON.stringify({ description, idempotency_key });
    return this.labJson("/api/v1/checkpoints", sessionId, 16 * 1024, { signal, method: "POST", body });
  }

  async launchCheckpointBranch(request, { signal } = {}) {
    if (Object.hasOwn(request, "archive_selection")) {
      validateArchiveBranchRequest(request);
      const body = JSON.stringify({ session_id: request.sessionId, checkpoint: request.checkpoint,
        branch_name: request.branch_name, ticks: request.ticks,
        archive_selection: request.archive_selection, idempotency_key: request.idempotency_key });
      if (encoder.encode(body).length > 16 * 1024) throw new Error("Checkpoint study request exceeds 16 KiB");
      return this.labJson("/api/v1/checkpoints/branches/archive", request.sessionId, 16 * 1024,
        { signal, method: "POST", body });
    }
    const { sessionId, ...payload } = request;
    labIdentifier(payload.checkpoint_id);
    if (typeof payload.branch_name !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(payload.branch_name)
        || !Number.isSafeInteger(payload.ticks) || payload.ticks < 1 || payload.ticks > 10000
        || typeof payload.idempotency_key !== "string" || !payload.idempotency_key.trim()
        || encoder.encode(payload.idempotency_key).length > 1024) throw new Error("Invalid bounded checkpoint study request");
    validateLabIntervention(payload.intervention ?? null);
    validateLabTreatmentDelay(payload.intervention_delay_ticks === undefined ? 0 : payload.intervention_delay_ticks,
      payload.ticks, payload.intervention ?? null);
    const body = JSON.stringify(payload);
    if (encoder.encode(body).length > 16 * 1024) throw new Error("Checkpoint study request exceeds 16 KiB");
    return this.labJson("/api/v1/checkpoints/branches", sessionId, 16 * 1024, { signal, method: "POST", body });
  }

  async checkpointBranchStatus(branchId, { sessionId, signal } = {}) {
    return this.labJson(`/api/v1/checkpoints/branches/${labIdentifier(branchId)}`, sessionId, 16 * 1024, { signal });
  }

  async cancelCheckpointBranch(branchId, { sessionId, signal } = {}) {
    return this.labJson(`/api/v1/checkpoints/branches/${labIdentifier(branchId)}/cancel`, sessionId, 16 * 1024,
      { signal, method: "POST" });
  }

  async checkpointBranchArtifacts(branchId, { sessionId, cursor = null, limit = 12, signal } = {}) {
    return this.labJson(`/api/v1/checkpoints/branches/${labIdentifier(branchId)}/artifacts`, sessionId, 128 * 1024,
      { signal, query: labPageQuery(cursor, limit) });
  }

  /** Download only an actual catalog entry, preserving its filename and verifying byte integrity. */
  async downloadArtifact(artifactId, { sessionId, signal, expected = null, maxBytes = MAX_LAB_ARTIFACT_BYTES } = {}) {
    labIdentifier(artifactId);
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > MAX_LAB_ARTIFACT_BYTES) {
      throw new Error("Invalid bounded artifact download size");
    }
    const generation = this.generation;
    const metadata = await this.labJson(`/api/v1/artifacts/${artifactId}`, sessionId, 16 * 1024, { signal });
    validateLabArtifact(metadata);
    if (metadata.byte_size > maxBytes) {
      throw new Error(`Artifact exceeds the ${maxBytes} byte browser download limit; the saved source remains available for server studies`);
    }
    if (metadata.artifact_id !== artifactId || (expected && (
      (expected.artifact_id ?? expected.checkpoint_id) !== artifactId
      || ["byte_size", "checksum_blake3", "checksum_sha256"].some((key) => metadata[key] !== expected[key])
      || ["filename", "relative_path", "content_type", "created_at_utc"].some((key) =>
        Object.hasOwn(expected, key) && metadata[key] !== expected[key])))) {
      throw new Error("Artifact catalog entry differs from the selected saved source");
    }
    const url = this.apiUrl(`/api/v1/artifacts/${artifactId}/download`, sessionId);
    const blob = await downloadLabBytes(url, metadata, sessionId, signal);
    this.requireLabSource(sessionId, generation);
    return { blob, filename: metadata.filename, metadata: Object.freeze(metadata) };
  }

  apiUrl(path, sessionId, query = {}) {
    decimal(sessionId, 128);
    if (this.state !== "connected" || this.tracker.sessionId !== sessionId) {
      throw new Error("Connect to the observed world’s host before reading or submitting an intervention");
    }
    const url = new URL(this.url);
    if (!url.pathname.endsWith("/api/ws/stream")) throw new Error("Owner APIs require the host’s /api/ws/stream endpoint");
    url.protocol = url.protocol === "wss:" ? "https:" : "http:";
    url.pathname = `${url.pathname.slice(0, -"/api/ws/stream".length)}${path}`;
    url.search = new URLSearchParams(query).toString();
    url.hash = "";
    return url;
  }

  async readInspection(endpoint, byteLimit, uid, { sessionId, epoch, signal, query = {} }) {
    decimal(uid);
    decimal(sessionId, 128);
    decimal(epoch);
    if (this.state !== "connected" || this.tracker.sessionId !== sessionId) {
      throw new Error("Connect to the selected creature's host before inspecting it");
    }
    const url = new URL(this.url);
    if (!url.pathname.endsWith("/api/ws/stream")) {
      throw new Error("The inspector requires the host's /api/ws/stream endpoint");
    }
    url.protocol = url.protocol === "wss:" ? "https:" : "http:";
    url.pathname = `${url.pathname.slice(0, -"/api/ws/stream".length)}/api/agents/${endpoint}`;
    url.search = new URLSearchParams({ ...query, uid, session_id: sessionId, epoch }).toString();
    url.hash = "";
    return boundedOwnerJson(url, byteLimit, { signal,
      missingMessage: endpoint === "inspect" ? "creature is no longer present in this host" : undefined });
  }

  report(state, message, extra = {}) {
    this.state = state;
    if (state !== "connected") this.setOwnerStatusEnabled(false);
    this.onState({ state, message, sessionId: this.tracker.sessionId, ...extra });
  }

  connect() {
    if (this.socket) throw new Error("A remote connection is already active");
    this.tracker.beginConnection(this.channels);
    const generation = ++this.generation;
    this.report("connecting", "Connecting to the remote host…");
    let socket;
    try {
      socket = new WebSocket(this.url);
    } catch (error) {
      this.fail(error);
      return;
    }
    this.socket = socket;
    socket.binaryType = "arraybuffer";
    const current = () => this.socket === socket && this.generation === generation;
    socket.addEventListener("open", () => {
      if (!current()) return;
      try { this.subscribe(); } catch (error) { this.fail(error); }
    });
    socket.addEventListener("message", (event) => {
      if (!current()) return;
      try { this.receive(event.data); } catch (error) { this.fail(error); }
    });
    socket.addEventListener("error", () => {
      if (current()) this.fail(new Error("Connection failed; check the endpoint and the server's allowed browser Origin"));
    });
    socket.addEventListener("close", (event) => {
      if (!current()) return;
      this.socket = null;
      this.subscription = null;
      this.report("disconnected", `Remote connection closed (${event.code}); reconnect explicitly to continue`);
    });
  }

  disconnect() {
    const socket = this.socket;
    this.socket = null;
    this.subscription = null;
    this.generation += 1;
    if (socket) socket.close(1000, "Client disconnected");
    this.report("disconnected", "Remote connection disconnected");
  }

  reconnect() {
    this.disconnect();
    this.connect();
  }

  setSubscriptions({ channels = this.channels, maxFps = this.maxFps } = {}) {
    if (this.subscription) throw new Error("A subscription acknowledgement is still pending");
    const checkedChannels = validateChannels(channels);
    const checkedRate = validateRate(maxFps);
    this.channels = checkedChannels;
    this.maxFps = checkedRate;
    // A replacement connection discards the old channel credits safely. Sending
    // a new mask on a busy socket could race with a frame still in transit.
    if (this.socket) this.reconnect();
  }

  subscribe() {
    const requestId = uniqueRequestId("subscribe");
    const request = { protocol_version: VERSION, request_id: requestId, command: "subscribe",
      channels: this.channels, max_fps: this.maxFps };
    const resume = this.resume;
    if (resume) request.resume = resume;
    this.sendText(JSON.stringify(request));
    this.subscription = request;
    this.report("subscribing", "Waiting for the remote stream subscription…");
  }

  sendText(text) {
    const bytes = encoder.encode(text).length;
    if (bytes > MAX_CONTROL_BYTES) throw new Error("Remote control request exceeds 16 KiB");
    if (!this.socket || this.socket.readyState !== 1) throw new Error("Remote socket is not open");
    if (this.socket.bufferedAmount + bytes > MAX_SEND_BUFFER_BYTES) {
      throw new Error("Remote send buffer is full; wait before retrying this request");
    }
    this.socket.send(text);
  }

  sendControl(command, options = {}) {
    if (this.state !== "connected") throw new Error("Wait for the remote subscription before sending controls");
    const sessionId = this.tracker.sessionId;
    if (sessionId === null) throw new Error("Wait for the negotiated owner before sending controls");
    if (command === "status_by_key" && options.sessionId !== sessionId) {
      throw new Error("The recovery request belongs to another owner session");
    }
    if (command === "pause_rules" && options.sessionId !== sessionId) {
      throw new Error("The pause-rule draft belongs to another owner session");
    }
    const lookup = this.statusRequest;
    const isLookup = command === "status" || command === "status_by_key";
    const reuseLookup = isLookup && lookup?.command === command && !lookup.received
      && lookup.generation === this.generation && lookup.sessionId === sessionId
      && lookup.commandId === (options.commandId ?? null)
      && lookup.idempotencyKey === (options.idempotencyKey ?? null) && options.requestId === undefined;
    const request = controlText(command, reuseLookup ? { ...options, requestId: lookup.requestId } : options);
    const existing = this.requests.get(request.requestId);
    if ((existing && (existing.text !== request.text || existing.sessionId !== sessionId))
        || (lookup?.requestId === request.requestId && (lookup.text !== request.text || lookup.sessionId !== sessionId))) {
      throw new Error("A request identity cannot be reused for a different command or owner");
    }
    // Native idempotency history is bounded. Even the exact old envelope can
    // execute again after eviction; an attempted mutation is only read back.
    if (existing) return this.retryControl(existing.requestId);
    let retained;
    if (isLookup) {
      if (lookup && !lookup.received && lookup.generation === this.generation) {
        if (lookup.requestId === request.requestId) return lookup.requestId;
        throw new Error("A command outcome lookup is pending; wait for its reply or reconnect before choosing another");
      }
      retained = { ...request, sessionId, generation: this.generation, received: false };
      this.statusRequest = retained;
    } else {
      if (this.requests.size === MAX_REQUESTS) {
        const settled = [...this.requests].find(([, item]) => item.settled);
        if (!settled) throw new Error("32 control outcomes remain unresolved; recover an existing outcome before sending another command");
        this.requests.delete(settled[0]);
      }
      retained = { ...request, sessionId, received: false, receipt: null, error: null, settled: false };
      this.requests.set(request.requestId, retained);
    }
    // Preserve the original key even when send throws. Recovery only queries
    // that key or its observed command ID; it never resubmits a mutation.
    try {
      if (!isLookup) this.onControlHistoryChange(this);
      this.sendText(retained.text);
    } catch (error) {
      // A failed read may be repeated safely; it must not occupy the only
      // lookup slot until a reconnect. The mutation envelope stays retained.
      if (isLookup) retained.generation = -1;
      error.requestId = request.requestId;
      throw error;
    }
    return request.requestId;
  }

  /** Recover an attempted command through reads, including a lost first receipt. */
  retryControl(requestId) {
    if (this.state !== "connected") throw new Error("Reconnect and subscribe before recovering a control outcome");
    const request = this.requests.get(requestId);
    if (!request) throw new Error("The exact request is no longer retained; its outcome cannot be recovered here");
    if (request.sessionId !== this.tracker.sessionId) throw new Error("The retained command belongs to another owner session; it cannot be recovered here");
    return request.commandId
      ? this.sendControl("status", { commandId: request.commandId })
      : this.sendControl("status_by_key", { idempotencyKey: request.requestId, sessionId: request.sessionId });
  }

  receive(data) {
    if (typeof data !== "string") {
      // Existing servers can send a legacy TickSummary before processing the
      // subscription. Its schema is never guessed or decoded as the new wire.
      if (this.state !== "connected") return;
      if (!(data instanceof ArrayBuffer) || data.byteLength > MAX_FRAME_BYTES) {
        throw new Error("Remote binary frame exceeds its size or type bound");
      }
      const frame = this.decodeFrame(new Uint8Array(data));
      const socket = this.socket;
      const generation = this.generation;
      consumeRemoteFrame(this.tracker, frame, this.onFrame, (ack) => {
        // A consumer may explicitly disconnect while presenting the frame. Its
        // credit belongs to this connection, never a replacement socket.
        if (this.socket === socket && this.generation === generation) this.sendText(JSON.stringify(ack));
      });
      return;
    }
    if (encoder.encode(data).length > MAX_CONTROL_BYTES) throw new Error("Remote reply exceeds 16 KiB");
    const reply = JSON.parse(data);
    if (reply.protocol_version !== VERSION) throw new Error("Unsupported remote control protocol version");
    if (reply.type === "subscribed") {
      const pending = this.subscription;
      if (!pending || reply.request_id !== pending.request_id || reply.stream_protocol_version !== STREAM_VERSION
          || reply.max_fps !== pending.max_fps
          || JSON.stringify(validateChannels(reply.channels).sort()) !== JSON.stringify([...pending.channels].sort())) {
        throw new Error("Remote subscription acknowledgement does not match the request");
      }
      this.tracker.acknowledge(reply.session_id, pending.channels);
      this.subscription = null;
      this.report("connected", "Remote stream connected", { channels: [...pending.channels], maxFps: reply.max_fps });
      return;
    }
    if (reply.type === "stream_rate") {
      // An observation for the previous subscription can precede the matching
      // replacement acknowledgement on the same ordered socket.
      if (this.state === "subscribing") return;
      if (this.state !== "connected" || !["slow_consumer", "recovering"].includes(reply.reason)
          || !Number.isSafeInteger(reply.requested_interval_us) || reply.requested_interval_us < 1
          || !Number.isSafeInteger(reply.effective_interval_us)
          || reply.effective_interval_us < reply.requested_interval_us) {
        throw new Error("Invalid remote stream-rate observation");
      }
      this.report("connected", `Remote stream interval: ${(reply.effective_interval_us / 1000).toFixed(1)} ms (${reply.reason})`,
        { requestedIntervalUs: reply.requested_interval_us, effectiveIntervalUs: reply.effective_interval_us, reason: reply.reason });
      return;
    }
    if (reply.type !== "receipt" && reply.type !== "error") throw new Error("Unknown remote reply type");
    if (reply.type === "error" && reply.request_id === this.subscription?.request_id) {
      throw new Error(`Remote subscription refused: ${reply.message}`);
    }
    const request = this.requests.get(reply.request_id)
      ?? (this.statusRequest?.requestId === reply.request_id ? this.statusRequest : null);
    if (!request) throw new Error(`Uncorrelated remote reply: ${reply.message ?? reply.type}`);
    if (request.sessionId !== this.tracker.sessionId) throw new Error("Remote reply belongs to another retained owner session");
    const target = request.command === "status_by_key" ? this.requests.get(request.idempotencyKey)
      : request.command === "status" ? [...this.requests.values()].find((item) =>
        item.sessionId === request.sessionId && item.commandId === request.commandId) : request;
    if (target && target.sessionId !== request.sessionId) throw new Error("Remote lookup belongs to another retained owner session");
    let observedReply = reply;
    if (reply.type === "receipt") {
      const receipt = controlReceipt(reply.receipt), commandId = receipt.command_id;
      if ((request.commandId && request.commandId !== commandId)
          || (target?.commandId && target.commandId !== commandId)) {
        throw new Error("Remote receipt changed its canonical command identity");
      }
      if (target && [...this.requests.values()].some((item) => item !== target
          && item.sessionId === request.sessionId && item.commandId === commandId)) {
        throw new Error("Remote receipt assigned one command identity to different requests");
      }
      const retained = retainControlReceipt(target?.receipt, receipt);
      request.commandId = commandId;
      if (target) {
        target.commandId = commandId;
        target.receipt = retained;
        target.error = null;
        target.settled = controlReceiptSettled(retained);
      }
      // The UI sees the strongest retained observation, not a delayed pending
      // response that would hide an already observed terminal outcome.
      observedReply = { ...reply, receipt: retained };
    } else {
      if (!Number.isSafeInteger(reply.status) || reply.status < 400 || reply.status > 599
          || typeof reply.message !== "string") throw new Error("Invalid remote command error");
      // An error is not an owner receipt. A 404 after lost admission cannot
      // prove non-admission or authorize replaying the original mutation.
      if (target) target.error = Object.freeze({ status: reply.status, message: reply.message, operation: request.command });
    }
    request.received = true;
    if (target) this.onControlHistoryChange(this);
    this.onReceipt(observedReply);
  }

  fail(error) {
    const socket = this.socket;
    this.socket = null;
    this.subscription = null;
    this.generation += 1;
    if (socket) socket.close(1002, "Remote protocol refused");
    this.report(error.code === "session_changed" ? "session_changed" : "error", error.message ?? String(error));
  }
}
