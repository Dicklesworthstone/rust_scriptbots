// Remote saved-world studies reuse the application's checkpoint and branch services.
// A saved scientific cut is neither a browser continuation nor a new live owner.
import { exactIdentity } from "./inspector.js";
import { interventionRequestId, validateInterventionAction } from "./interventions.js";
import { MAX_STUDY_REPORT_BYTES, parseSavedStudyReport } from "./study-report.js";
import { MAX_STUDY_TRAJECTORY_BYTES, parseSavedStudyTrajectories, studyTrajectorySources } from "./study-trajectories.js";

export const CHECKPOINT_LAB_PAGE_SIZE = 12;
export const CHECKPOINT_ARCHIVE_PAGE_SIZE = 6;
export const MAX_LAB_ARTIFACT_BYTES = 64 * 1024 * 1024;
// Independent browser scan budget; discovery never follows an unbounded catalog.
export const MAX_LAB_TRAJECTORY_CATALOG_ARTIFACTS = 256;
const MAX_BRANCH_TICKS = 10000;
const POLL_MS = 2000;
const MAX_ADMISSION_OWNERS = 16;
const MAX_ADMISSION_BYTES = 32768;
const MAX_STORAGE_KEYS = 512;
const encoder = new TextEncoder();
// WorldDigestV1 uses FNV-1a64. Artifact integrity uses BLAKE3/SHA-256;
// admitting one format must never make the other format interchangeable.
const WORLD_DIGEST = /^[0-9a-f]{16}$/;
const CHECKSUM = /^[0-9a-f]{64}$/;
const ID = /^[A-Za-z0-9_-]{1,128}$/;
const WORLD_CHECKPOINT_SCHEMA = "scriptbots.world-checkpoint.v1.3";
const HOST_CHECKPOINT_SCHEMA = "scriptbots.host-checkpoint.v1";
const CHECKPOINT_SCHEMAS = new Set([WORLD_CHECKPOINT_SCHEMA, HOST_CHECKPOINT_SCHEMA]);
const worldDigest = (value) => typeof value === "string" && WORLD_DIGEST.test(value);
const checksum = (value) => typeof value === "string" && CHECKSUM.test(value);
const identifier = (value) => typeof value === "string" && ID.test(value);
const TERMINAL = new Set(["completed", "cancelled", "failed", "stopped"]);
const integer = (value, min = 0, max = Number.MAX_SAFE_INTEGER) =>
  Number.isSafeInteger(value) && value >= min && value <= max;
const scalar = (value) => typeof value === "number" && Number.isFinite(value) && Number.isFinite(Math.fround(value));
const text = (value, limit) => typeof value === "string" && value.length <= limit;
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const keys = (value, required, optional = []) => object(value)
  && required.every((key) => Object.hasOwn(value, key))
  && Object.keys(value).every((key) => required.includes(key) || optional.includes(key));

function freeze(value) {
  if (value && typeof value === "object") {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

function copy(value) { return freeze(structuredClone(value)); }
function errorText(error) { return String(error?.message || error || "Unknown service failure").slice(0, 2048); }

/** Scientific checkpoint metadata is checked before it can become a study source. */
export function validateLabCheckpoint(value) {
  if (!object(value) || !identifier(value.checkpoint_id) || !integer(value.tick)
      || !integer(value.agent_count) || !integer(value.byte_size, 1)
      || value.agent_count > value.byte_size || !worldDigest(value.world_digest_v1)
      || !checksum(value.checksum_blake3) || !checksum(value.checksum_sha256)
      || !CHECKPOINT_SCHEMAS.has(value.schema)
      || !text(value.created_at_utc, 128) || !value.created_at_utc
      || (value.description != null && !text(value.description, 4096))) {
    throw new Error("The host returned invalid or inexact checkpoint metadata");
  }
  return value;
}

export function sameCheckpoint(left, right) {
  return ["checkpoint_id", "tick", "agent_count", "byte_size", "world_digest_v1", "checksum_blake3", "checksum_sha256", "schema", "created_at_utc", "description"]
    .every((key) => left[key] === right[key]);
}

/** A reconstructed canvas is a saved scientific cut, never a live publication. */
export function validateCheckpointCanvas(value, { sessionId, checkpoint }) {
  validateLabCheckpoint(checkpoint);
  validateLabCheckpoint(value?.checkpoint);
  exactIdentity(sessionId, 128);
  if (value?.schema !== "scriptbots.checkpoint-canvas.v1"
      || value.sourceSessionId !== sessionId || !sameCheckpoint(value.checkpoint, checkpoint)) {
    throw new Error("The saved-world preview does not match the selected checkpoint and host");
  }
  const frame = value.frame, identity = frame?.identity, snapshot = frame?.snapshot;
  for (const field of ["sessionId", "publicationRevision", "scientificRevision",
    "controlRevision", "configRevision", "tick"]) exactIdentity(identity?.[field], field === "sessionId" ? 128 : 64);
  if (frame?.schema !== "scriptbots.browser-frame.v1" || identity.sessionId !== sessionId
      || identity.tick !== String(checkpoint.tick) || snapshot?.tick !== checkpoint.tick
      || snapshot.summary?.agentCount !== checkpoint.agent_count || !Array.isArray(snapshot.agents)
      || snapshot.agents.length !== checkpoint.agent_count || frame.playback?.paused !== true
      || frame.playback.speedMultiplier !== 1 || !object(frame.environment)) {
    throw new Error("The reconstructed canvas disagrees with its saved scientific cut");
  }
  return value;
}

/** Preserve decimal targets exactly; the current browser snapshot uses safe Numbers. */
export function parseReplayTarget(value) {
  try { exactIdentity(value); }
  catch (_) { throw new Error("Enter a whole target tick using decimal digits without signs, spaces, exponents or leading zeroes"); }
  const tick = BigInt(value);
  if (tick > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("The browser cannot display ticks above 9007199254740991 exactly; use a native replay client for larger ticks");
  }
  return tick;
}

/** A replay carries the selected source and the actual scope of its digest check. */
export function validateCheckpointReplay(value, { sessionId, checkpoint, targetTick }) {
  validateLabCheckpoint(checkpoint);
  validateLabCheckpoint(value?.checkpoint);
  exactIdentity(sessionId, 128);
  const target = parseReplayTarget(targetTick), source = BigInt(checkpoint.tick);
  if (value?.schema !== "scriptbots.checkpoint-replay.v1"
      || value.sourceSessionId !== sessionId || !sameCheckpoint(value.checkpoint, checkpoint)
      || value.targetTick !== targetTick || target < source) {
    throw new Error("The historical replay does not match its selected checkpoint, target and host");
  }
  const bound = BigInt(exactIdentity(value.maxVerificationTicks));
  if (bound === 0n) throw new Error("The replay verification bound is invalid");
  const verification = value.verification;
  if (target === source) {
    if (!keys(verification, ["kind"]) || verification.kind !== "saved_cut") {
      throw new Error("A saved-cut review requires saved-cut verification");
    }
  } else {
    if (!keys(verification, ["kind", "verifiedThroughTick", "capturedCurrentDigest"])
        || verification.kind !== "captured_interval" || !worldDigest(verification.capturedCurrentDigest)) {
      throw new Error("Historical replay requires captured-current interval verification");
    }
    const endpoint = BigInt(exactIdentity(verification.verifiedThroughTick));
    if (endpoint < target || endpoint - source > bound) {
      throw new Error("The complete replay verification interval is outside its observed bounds");
    }
  }
  const frame = value.frame, identity = frame?.identity, snapshot = frame?.snapshot;
  for (const field of ["sessionId", "publicationRevision", "scientificRevision",
    "controlRevision", "configRevision", "tick"]) exactIdentity(identity?.[field], field === "sessionId" ? 128 : 64);
  if (frame?.schema !== "scriptbots.browser-frame.v1" || identity.sessionId !== sessionId
      || identity.tick !== targetTick || snapshot?.tick !== Number(target)
      || !integer(snapshot.summary?.agentCount) || !Array.isArray(snapshot.agents)
      || snapshot.agents.length !== snapshot.summary.agentCount
      || (target === source && snapshot.agents.length !== checkpoint.agent_count)
      || frame.playback?.paused !== true || frame.playback.speedMultiplier !== 1 || !object(frame.environment)) {
    throw new Error("The reconstructed canvas disagrees with its verified historical target");
  }
  return value;
}

function validatePage(page, cursor, validateItem, identityKey) {
  const offset = cursor === null ? 0 : Number(cursor);
  if (!object(page) || !Array.isArray(page.items) || page.items.length > CHECKPOINT_LAB_PAGE_SIZE
      || page.limit !== CHECKPOINT_LAB_PAGE_SIZE || !integer(page.total) || !integer(page.offset)
      || page.offset !== offset || page.offset > page.total || page.items.length > page.total - page.offset
      || typeof page.has_more !== "boolean") throw new Error("The host returned an invalid bounded catalog page");
  const end = page.offset + page.items.length;
  if (page.has_more !== (end < page.total) || (page.has_more && page.items.length !== CHECKPOINT_LAB_PAGE_SIZE)
      || (page.has_more ? page.next_cursor !== String(end) : page.next_cursor != null)) {
    throw new Error("The catalog cursor disagrees with its returned rows");
  }
  const ids = new Set();
  for (const row of page.items) {
    validateItem(row);
    const id = row[identityKey];
    if (ids.has(id)) throw new Error("The catalog repeats an artifact identity");
    ids.add(id);
  }
  return page;
}

export function validateLabCheckpointPage(page, cursor = null) {
  validatePage(page, cursor, validateLabCheckpoint, "checkpoint_id");
  const retention = page.retention;
  if (!object(retention) || !["max_count", "max_bytes", "file_count", "file_bytes"]
    .every((key) => integer(retention[key]))) throw new Error("Checkpoint retention usage is unavailable or inexact");
  return page;
}

/** Saved-archive cursors count occupied cells, with one fixed bounded page. */
export function parseArchiveCursor(cursor = null) {
  if (cursor === null) return 0;
  const offset = BigInt(exactIdentity(cursor));
  if (offset === 0n || offset > BigInt(Number.MAX_SAFE_INTEGER)
      || offset % BigInt(CHECKPOINT_ARCHIVE_PAGE_SIZE) !== 0n) {
    throw new Error("Choose a canonical saved-archive page cursor");
  }
  return Number(offset);
}

/** Read-only evidence for the exact saved source, never the later live archive. */
export function validateCheckpointArchivePage(value, { sessionId, checkpoint, cursor = null }) {
  exactIdentity(sessionId, 128);
  validateLabCheckpoint(checkpoint);
  validateLabCheckpoint(value?.checkpoint);
  const offset = parseArchiveCursor(cursor);
  if (!keys(value, ["schema", "session_id", "checkpoint", "source_checksum", "archive",
    "availability", "population_headroom", "items", "offset", "next_cursor"])
      || value.schema !== "scriptbots.checkpoint-archive.v1" || value.session_id !== sessionId
      || !sameCheckpoint(value.checkpoint, checkpoint) || !checksum(value.source_checksum)
      || value.source_checksum !== checkpoint.checksum_blake3
      || !integer(value.population_headroom) || !integer(value.population_headroom + checkpoint.agent_count)
      || value.offset !== offset || !Array.isArray(value.items)
      || value.items.length > CHECKPOINT_ARCHIVE_PAGE_SIZE) {
    throw new Error("The saved archive does not match its selected source, owner or page bounds");
  }
  const archive = value.archive;
  let total = 0, cells = 0n;
  if (archive !== null) {
    if (!keys(archive, ["space_version", "quality_metric", "total_cells", "occupied_cells"])
        || !integer(archive.space_version, 0, 65535)
        || !["lifetime_intake", "age_at_evaluation", "offspring_count"].includes(archive.quality_metric)
        || !integer(archive.occupied_cells)) {
      throw new Error("The saved archive has invalid behavioral-space metadata");
    }
    cells = BigInt(exactIdentity(archive.total_cells));
    total = archive.occupied_cells;
    if (cells === 0n || BigInt(total) > cells) throw new Error("The saved archive exceeds its behavioral grid");
  }
  const available = checkpoint.schema === WORLD_CHECKPOINT_SCHEMA ? "raw_checkpoint"
    : archive === null ? "disabled" : total === 0 ? "empty"
      : value.population_headroom === 0 ? "population_limit" : "available";
  if (value.availability !== available || (available === "raw_checkpoint" && archive !== null)
      || offset > total || (offset > 0 && offset === total)
      || value.items.length !== Math.min(CHECKPOINT_ARCHIVE_PAGE_SIZE, total - offset)
      || value.next_cursor !== (offset + value.items.length < total ? String(offset + value.items.length) : null)) {
    throw new Error("The saved archive availability or continuation disagrees with its occupied cells");
  }
  let previous = -1n;
  for (const elite of value.items) {
    if (!keys(elite, ["cell_id", "agent_uid", "inserted_tick", "generation", "quality", "brain_family", "genome_hash"])
        || !integer(elite.generation, 0, 0xffff_ffff) || !scalar(elite.quality)
        || !text(elite.brain_family, 128) || !elite.brain_family.trim()
        || encoder.encode(elite.brain_family).length > 128 || /[\u0000-\u001f\u007f]/.test(elite.brain_family)
        || !checksum(elite.genome_hash)) {
      throw new Error("The saved archive contains an invalid elite observation");
    }
    const cell = BigInt(exactIdentity(elite.cell_id));
    exactIdentity(elite.agent_uid);
    const inserted = BigInt(exactIdentity(elite.inserted_tick));
    if (cell <= previous || cell >= cells || inserted > BigInt(checkpoint.tick)) {
      throw new Error("The saved archive repeats, reorders or misattributes an elite");
    }
    previous = cell;
  }
  return value;
}

/** The retained evidence is revalidated by the host before creating a study. */
export function validateArchiveSelection(value, checkpoint) {
  validateLabCheckpoint(checkpoint);
  if (!keys(value, ["cell_id", "agent_uid", "genome_hash", "source_checksum", "placement_seed"])
      || checkpoint.schema !== HOST_CHECKPOINT_SCHEMA || !checksum(value.genome_hash)
      || !checksum(value.source_checksum) || value.source_checksum !== checkpoint.checksum_blake3) {
    throw new Error("The selected archived brain must retain its complete saved source and genome identity");
  }
  for (const field of ["cell_id", "agent_uid", "placement_seed"]) exactIdentity(value[field]);
  return value;
}

/** A distinct admission shape preserves ordinary study requests and exact retries. */
export function validateArchiveBranchRequest(request) {
  if (!keys(request, ["sessionId", "checkpoint_id", "checkpoint", "branch_name", "ticks", "archive_selection", "idempotency_key"])
      || !keys(request.checkpoint, ["checkpoint_id", "tick", "agent_count", "byte_size",
        "world_digest_v1", "checksum_blake3", "checksum_sha256", "schema", "created_at_utc"], ["description"])
      || request.checkpoint_id !== request.checkpoint.checkpoint_id
      || typeof request.branch_name !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(request.branch_name)
      || !integer(request.ticks, 1, MAX_BRANCH_TICKS)
      || !integer(request.checkpoint.tick + request.ticks)
      || !text(request.idempotency_key, 1024) || !request.idempotency_key.trim()
      || encoder.encode(request.idempotency_key).length > 1024) {
    throw new Error("Invalid inspected-archive study request");
  }
  exactIdentity(request.sessionId, 128);
  validateArchiveSelection(request.archive_selection, request.checkpoint);
  return request;
}

/** Build the bounded archive treatment offered by the saved-world form. */
export function archiveStudyTreatment(count, seed) {
  return validateLabIntervention({ type: "Core", params: {
    kind: "spawn_from_archive", selector: { TopKByQuality: count },
    placement: { placement: "seeded", region: { shape: "all" }, seed },
    headroom: count, herbivore_tendency: null,
  } });
}

/** The application also validates source capabilities and the actual saved population. */
export function validateLabIntervention(value) {
  if (value === null) return value;
  if (!keys(value, ["type", "params"])) throw new Error("Choose a supported checkpoint treatment");
  const p = value.params;
  if (value.type === "Drought" && keys(p, ["duration_ticks", "growth_scale"], ["region"])) {
    validateInterventionAction({ kind: "drought", region: p.region ?? { shape: "all" }, ticks: p.duration_ticks, growth_scale: p.growth_scale });
  } else if (value.type === "ResourceShock" && keys(p, ["bloom_amount", "scorch"], ["region"])) {
    validateInterventionAction({ kind: "bloom", region: p.region ?? { shape: "all" }, amount: p.bloom_amount });
    validateInterventionAction({ kind: "meteor", region: p.region ?? { shape: "all" }, lethality: 0, scorch: p.scorch });
    if (p.bloom_amount === 0 && p.scorch === 0) throw new Error("A resource shock must add or remove food");
  } else if (value.type === "TemperatureShift" && keys(p, ["discomfort_rate", "comfort_band"])) {
    if (![p.discomfort_rate, p.comfort_band].every((n) => scalar(n) && n >= 0)) {
      throw new Error("Temperature discomfort and comfort band must be finite and nonnegative");
    }
  } else if (value.type === "Cooperation" && keys(p,
    ["food_sharing_rate", "food_transfer_rate", "food_sharing_distance"], ["reproduction_partner_chance"])) {
    if (!scalar(p.food_sharing_rate) || p.food_sharing_rate < 0 || p.food_sharing_rate > 1) {
      throw new Error("Donor reserve fraction must be finite and between zero and one");
    }
    if (!scalar(p.food_transfer_rate) || p.food_transfer_rate < 0) {
      throw new Error("Sharing transfer amount must be finite and nonnegative");
    }
    if (!scalar(p.food_sharing_distance) || Math.fround(p.food_sharing_distance) <= 0) {
      throw new Error("Sharing distance must be positive and within the simulation's numeric range");
    }
    if (Object.hasOwn(p, "reproduction_partner_chance") && p.reproduction_partner_chance !== null
        && (!scalar(p.reproduction_partner_chance) || p.reproduction_partner_chance < 0
          || p.reproduction_partner_chance > 1)) {
      throw new Error("Reproduction partner chance must be blank or a finite number between zero and one");
    }
  } else if (value.type === "ClosedWorld" && keys(p, ["closed"]) && typeof p.closed === "boolean") {
    return value;
  } else if (value.type === "Core" && p?.kind === "spawn_from_archive") {
    if (!keys(p, ["kind", "selector", "placement", "headroom", "herbivore_tendency"])
        || !keys(p.selector, ["TopKByQuality"]) || !integer(p.selector.TopKByQuality, 1, 1000)
        || !keys(p.placement, ["placement", "region", "seed"]) || p.placement.placement !== "seeded"
        || !keys(p.placement.region, ["shape"]) || p.placement.region.shape !== "all"
        || !integer(p.placement.seed, 0, 0xffff_ffff)
        || !integer(p.headroom, p.selector.TopKByQuality, 1000)
        || (p.herbivore_tendency !== null && (!scalar(p.herbivore_tendency)
          || p.herbivore_tendency < 0 || p.herbivore_tendency > 1))) {
      throw new Error("Archive studies need 1–1000 top occupied cells, a whole-world placement seed from 0 through 4294967295, and sufficient population headroom");
    }
  } else if (value.type === "Core") {
    validateInterventionAction(p);
  } else {
    throw new Error("Choose a supported checkpoint treatment without extra fields");
  }
  return value;
}

/** A delay counts completed source transitions and must leave a treatment transition. */
export function validateLabTreatmentDelay(delay, ticks, intervention) {
  if (!integer(ticks, 1, MAX_BRANCH_TICKS) || !integer(delay, 0, ticks - 1)) {
    throw new Error("Treatment delay must be a whole number from zero through one less than the future tick horizon");
  }
  if (delay > 0 && intervention === null) {
    throw new Error("Choose a treatment before delaying its application");
  }
  return delay;
}

/** A retained receipt describes observed science without reconstructing its request. */
export function validateLabBranchObservation(value, previous = null) {
  if (!object(value) || !identifier(value.branch_id) || !identifier(value.checkpoint_id)
      || !text(value.branch_name, 64) || !/^[A-Za-z0-9_-]{1,64}$/.test(value.branch_name)
      || !["running", "cancelling", ...TERMINAL].includes(value.status)
      || !integer(value.source_tick) || !integer(value.target_tick)
      || !integer(value.target_tick - value.source_tick, 1, MAX_BRANCH_TICKS)
      || !worldDigest(value.world_digest_v1)
      || (value.error_reason != null && !text(value.error_reason, 4096))
      || (value.status === "completed" ? !identifier(value.artifact_id) || value.error_reason != null : value.artifact_id != null)) {
    throw new Error("The host returned invalid or inexact retained study metadata");
  }
  if (previous && ["branch_id", "checkpoint_id", "branch_name", "source_tick", "target_tick", "world_digest_v1"]
    .some((key) => value[key] !== previous[key])) {
    throw new Error("The study observation does not match its retained source identity");
  }
  if (previous && ((TERMINAL.has(previous.status) && value.status !== previous.status)
      || (previous.status === "cancelling" && value.status === "running")
      || (previous.artifact_id != null && value.artifact_id !== previous.artifact_id))) {
    throw new Error("The study lifecycle regressed or changed its identity");
  }
  return value;
}

/** Reject changed source identities and bounds for a request made by this browser. */
export function validateLabBranchStatus(value, request, checkpoint, previous = null) {
  validateLabBranchObservation(value, previous);
  if (value.checkpoint_id !== request.checkpoint_id || value.branch_name !== request.branch_name
      || value.source_tick !== checkpoint.tick || value.target_tick !== checkpoint.tick + request.ticks
      || value.world_digest_v1 !== checkpoint.world_digest_v1) {
    throw new Error("The study observation does not match its saved source and requested future");
  }
  return value;
}

export function validateLabBranchPage(page, cursor = null) {
  return validatePage(page, cursor, validateLabBranchObservation, "branch_id");
}

/** Catalog data supplies the identity and filename; no download URL comes from a report. */
export function validateLabArtifact(value, branchId = null) {
  if (!object(value) || !identifier(value.artifact_id) || !integer(value.byte_size)
      || !checksum(value.checksum_blake3) || !checksum(value.checksum_sha256)
      || !text(value.filename, 255) || !value.filename || /[/\\\u0000-\u001f\u007f]/.test(value.filename)
      || !text(value.content_type, 128) || !/^[a-z0-9.+-]+\/[a-z0-9.+-]+$/.test(value.content_type)
      || !text(value.relative_path, 2048) || !value.relative_path
      || value.relative_path.split("/").some((part) => !part || part === "." || part === ".." || /[\\\u0000-\u001f\u007f]/.test(part))
      || value.relative_path.split("/").at(-1) !== value.filename
      || (branchId !== null && !value.relative_path.startsWith(`branches/${branchId}/`))) {
    throw new Error("The host returned invalid or unrelated artifact metadata");
  }
  return value;
}

export function validateLabArtifactPage(page, branchId, cursor = null) {
  if (!identifier(branchId)) throw new Error("Invalid study identity");
  return validatePage(page, cursor, (row) => validateLabArtifact(row, branchId), "artifact_id");
}

function validateDownload(result, artifactId, expected, branchId) {
  validateLabArtifact(result?.metadata, branchId);
  const metadata = result.metadata;
  if (metadata.artifact_id !== artifactId || !(result.blob instanceof Blob)
      || result.blob.size !== metadata.byte_size || result.filename !== metadata.filename
      || (expected && ["byte_size", "checksum_blake3", "checksum_sha256"].some((key) => metadata[key] !== expected[key]))) {
    throw new Error("Downloaded artifact does not match the selected verified metadata");
  }
  return result;
}

// Only original requests and the metadata needed to check their replies belong
// in tab recovery. Stored receipts, status, and live authority are never loaded.
function validateAdmission(kind, value, sessionId) {
  if (!keys(value, kind === "save" ? ["request"] : ["request", "checkpoint"])) {
    throw new Error("Invalid saved request envelope");
  }
  const request = value.request;
  const archive = kind === "study" && object(request) && Object.hasOwn(request, "archive_selection");
  const common = ["sessionId", "idempotency_key"];
  if (!(archive ? keys(request, [...common, "checkpoint_id", "checkpoint", "branch_name", "ticks", "archive_selection"])
    : keys(request, kind === "save" ? [...common, "description"]
      : [...common, "checkpoint_id", "branch_name", "ticks", "intervention"],
    kind === "save" ? [] : ["intervention_delay_ticks"]))
      || request.sessionId !== sessionId || !text(request.idempotency_key, 1024)
      || !request.idempotency_key.trim() || encoder.encode(request.idempotency_key).length > 1024) {
    throw new Error("Invalid original request identity or fields");
  }
  exactIdentity(sessionId, 128);
  if (kind === "save") {
    if (!text(request.description, 4096) || encoder.encode(request.description).length > 4096) {
      throw new Error("Invalid checkpoint description");
    }
  } else {
    validateLabCheckpoint(value.checkpoint);
    if (!keys(value.checkpoint, ["checkpoint_id", "tick", "agent_count", "byte_size",
      "world_digest_v1", "checksum_blake3", "checksum_sha256", "schema", "created_at_utc"], ["description"])
        || request.checkpoint_id !== value.checkpoint.checkpoint_id
        || typeof request.branch_name !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(request.branch_name)
        || !integer(request.ticks, 1, MAX_BRANCH_TICKS) || !integer(value.checkpoint.tick + request.ticks)) {
      throw new Error("Invalid original study source or horizon");
    }
    if (archive) {
      validateArchiveBranchRequest(request);
      if (!sameCheckpoint(request.checkpoint, value.checkpoint)) {
        throw new Error("The original archive selection changed its saved source");
      }
    } else {
      validateLabIntervention(request.intervention);
      validateLabTreatmentDelay(request.intervention_delay_ticks ?? 0, request.ticks, request.intervention);
      if (Object.hasOwn(request, "intervention_delay_ticks") && request.intervention_delay_ticks === null) {
        throw new Error("Invalid original treatment delay");
      }
      if (request.intervention?.type === "Core" && request.intervention.params.kind === "spawn_from_archive"
          && value.checkpoint.schema !== HOST_CHECKPOINT_SCHEMA) {
        throw new Error("Archive studies require a complete owner checkpoint");
      }
    }
  }
  return value;
}

function admissionEndpoint(token) {
  if (typeof token !== "string" || token.length > 2048 || /[?#]/.test(token)) return false;
  try {
    const url = new URL(token);
    return ["ws:", "wss:"].includes(url.protocol) && !url.username && !url.password && url.href === token;
  } catch { return false; }
}

/** Bounded originals, isolated by endpoint and owner; tab storage is not authority. */
class CheckpointAdmissions {
  constructor(kind, tabStorage) {
    this.kind = kind;
    this.prefix = `scriptbots.lab-${kind}-admission.v1:`;
    this.tabStorage = tabStorage;
    this.pending = new Map();
    this.current = null;
    this.warning = "";
    this.blocked = false;
    this.storageFull = false;
  }

  select({ token, sessionId }) {
    this.identity = JSON.stringify([token, sessionId]);
    this.sessionId = sessionId;
    this.slot = admissionEndpoint(token) ? this.prefix + this.identity : null;
    return this.read();
  }

  encode(record, identity = this.identity) {
    const raw = JSON.stringify([identity, record]);
    if (raw.length > MAX_ADMISSION_BYTES || encoder.encode(raw).length > MAX_ADMISSION_BYTES) {
      throw new Error("The recovery reference exceeds its 32 KiB bound");
    }
    return raw;
  }

  decode(raw, identity = this.identity) {
    if (typeof raw !== "string" || raw.length > MAX_ADMISSION_BYTES
        || encoder.encode(raw).length > MAX_ADMISSION_BYTES || identity.length > 4096) {
      throw new Error("Invalid recovery reference size");
    }
    const pair = JSON.parse(raw), source = JSON.parse(identity);
    if (!Array.isArray(source) || source.length !== 2 || !admissionEndpoint(source[0])
        || JSON.stringify(source) !== identity || !Array.isArray(pair) || pair.length !== 2 || pair[0] !== identity) {
      throw new Error("Invalid recovery reference source");
    }
    validateAdmission(this.kind, pair[1], source[1]);
    if (this.encode(pair[1], identity) !== raw) throw new Error("Noncanonical recovery reference");
    return copy(pair[1]);
  }

  storageKeys(storage) {
    const length = storage.length;
    if (!integer(length, 0, MAX_STORAGE_KEYS) || typeof storage.key !== "function") {
      throw new Error("Tab storage cannot be inventoried within the 512-key recovery bound");
    }
    const found = [];
    for (let i = 0; i < length; i += 1) {
      const key = storage.key(i);
      if (typeof key === "string" && key.startsWith(this.prefix)) found.push(key);
    }
    return found;
  }

  full(storage) {
    const owners = new Set(this.storageKeys(storage));
    for (const identity of this.pending.keys()) owners.add(this.prefix + identity);
    return owners.size >= MAX_ADMISSION_OWNERS && !owners.has(this.prefix + this.identity);
  }

  get capacityReached() {
    return this.storageFull || (this.pending.size >= MAX_ADMISSION_OWNERS && !this.pending.has(this.identity));
  }

  read() {
    const memory = this.pending.get(this.identity)?.record;
    this.current = memory ?? null;
    this.warning = "";
    this.blocked = false;
    this.storageFull = false;
    this.observedRaw = undefined;
    if (!this.tabStorage || !this.slot) {
      if (memory && this.tabStorage) this.warning = "This endpoint's recovery reference is held in memory only.";
      if (this.tabStorage) {
        try { this.storageFull = this.full(this.tabStorage()); }
        catch (error) {
          this.storageFull = !memory;
          this.warning = `Recovery storage cannot be inventoried. ${errorText(error)}`;
        }
      }
      return this.current;
    }
    let raw;
    try {
      const storage = this.tabStorage();
      raw = storage.getItem(this.slot);
      this.observedRaw = raw;
      if (raw === null) {
        try { this.storageFull = this.full(storage); }
        catch (error) { this.storageFull = true; this.warning = errorText(error); }
      }
    } catch (error) {
      // An unseen saved original may exist. Only an already retained exact
      // request can be retried while reads fail; never invent a replacement key.
      this.blocked = !memory;
      this.warning = `Tab recovery storage is unavailable. Keep this page open to retain original requests. ${errorText(error)}`;
      return this.current;
    }
    if (raw === null) return this.current;
    try {
      const record = this.decode(raw);
      if (memory && this.encode(memory) !== raw) throw new Error("Conflicting original");
      if (!this.capacityReached) this.pending.set(this.identity, { record, possiblySaved: true });
      this.current = record;
    } catch {
      this.blocked = true;
      this.warning = "The saved reference is invalid or conflicts with this page's original request. Inspect retained checkpoints and studies before explicitly forgetting the reference.";
    }
    return this.current;
  }

  retain(record) {
    validateAdmission(this.kind, record, this.sessionId);
    const raw = this.encode(record);
    const prior = this.read();
    if (this.blocked || this.capacityReached || (prior && this.encode(prior) !== raw)) return false;
    const entry = this.pending.get(this.identity) ?? { record: copy(record), possiblySaved: false };
    this.pending.set(this.identity, entry);
    this.current = entry.record;
    if (this.tabStorage && this.slot && !this.warning) {
      try {
        entry.possiblySaved = true;
        this.tabStorage().setItem(this.slot, raw);
        this.observedRaw = raw;
      } catch {
        this.warning = "This tab could not confirm saving the original request. Keep this page open to retry it.";
      }
    } else if (this.tabStorage && !this.slot) this.warning = "This endpoint's recovery reference is held in memory only.";
    return true;
  }

  release(record, forget = false) {
    let retained = null;
    if (this.tabStorage && this.slot) {
      try {
        const storage = this.tabStorage(), raw = storage.getItem(this.slot);
        const expected = forget ? this.observedRaw : this.encode(record);
        if (forget ? raw !== expected : raw !== null && raw !== expected) {
          const observed = this.observedRaw;
          this.read();
          // A failed comparison does not itself approve a newly seen value
          // for the next forget click. Refresh must establish a new observation.
          this.observedRaw = observed;
          this.blocked = true;
          this.warning = "The saved reference changed. Refresh and review it before forgetting anything; the new reference was preserved.";
          return false;
        }
        const memory = this.pending.get(this.identity);
        if (forget && raw !== null && memory && this.encode(memory.record) !== raw) retained = memory;
        if (raw !== null) storage.removeItem(this.slot);
      } catch {
        if (!forget || this.blocked || this.pending.get(this.identity)?.possiblySaved !== false) {
          this.warning = "The tab could not confirm clearing the recovery reference. It may reappear after reload; refresh recovery storage to retry.";
          return false;
        }
      }
    }
    if (retained) retained.possiblySaved = false;
    else this.pending.delete(this.identity);
    this.current = retained?.record ?? null;
    this.blocked = false;
    this.storageFull = false;
    this.warning = "";
    this.observedRaw = null;
    return true;
  }

  references() {
    const rows = new Map();
    for (const [identity, entry] of this.pending) {
      const source = JSON.parse(identity);
      rows.set(identity, { kind: this.kind, identity, endpoint: source[0], sessionId: source[1],
        record: entry.record, raw: undefined, valid: true, possiblySaved: entry.possiblySaved });
    }
    if (this.tabStorage) {
      try {
        const storage = this.tabStorage();
        for (const [identity, row] of rows) {
          row.raw = storage.getItem(this.prefix + identity);
        }
        // Malformed references count toward capacity and remain visible for
        // explicit removal. Their contents never authorize a request.
        for (const key of this.storageKeys(storage).slice(0, MAX_ADMISSION_OWNERS)) {
          const identity = key.slice(this.prefix.length), raw = storage.getItem(key);
          let source = [], record = null, valid = false;
          try { record = this.decode(raw, identity); source = JSON.parse(identity); valid = true; } catch { /* Inspectable only. */ }
          rows.set(identity, { kind: this.kind, identity, endpoint: typeof source?.[0] === "string" ? source[0] : "Invalid saved endpoint",
            sessionId: typeof source?.[1] === "string" ? source[1] : "unknown", record, raw, valid, possiblySaved: true });
        }
      } catch { /* The selected owner's warning describes unavailable storage. */ }
    }
    return [...rows.values()].map((row) => ({ ...row, referenceId: this.prefix + row.identity }));
  }

  forgetReference(row) {
    if (row.kind !== this.kind) return false;
    const memory = this.pending.get(row.identity);
    const retained = memory && (!row.record || this.encode(memory.record, row.identity) !== this.encode(row.record, row.identity));
    if (this.tabStorage && row.possiblySaved) {
      try {
        const storage = this.tabStorage();
        if (storage.getItem(this.prefix + row.identity) !== row.raw) {
          this.warning = "The selected reference changed or could not be read. Refresh recovery storage and review it again.";
          return false;
        }
        if (row.raw !== null) storage.removeItem(this.prefix + row.identity);
      } catch {
        this.warning = "The selected reference could not be cleared. It remains retained; refresh recovery storage when available.";
        return false;
      }
    }
    if (retained) memory.possiblySaved = false;
    else this.pending.delete(row.identity);
    if (row.identity === this.identity) this.read();
    return true;
  }
}

/** One bounded request slot, with explicit retries for potentially admitted mutations. */
export class CheckpointLabController {
  constructor({ list, listStudies, save, archive, review, replay, eventReplay, packageReplay, launch, status, cancel, artifacts, download, onChange = () => {},
    id = interventionRequestId, now = () => performance.now(), parseReport = parseSavedStudyReport,
    parseTrajectories = parseSavedStudyTrajectories, tabStorage }) {
    this.services = { list, listStudies, save, archive, review, replay, eventReplay, packageReplay, launch, status, cancel, artifacts, download };
    this.onChange = onChange;
    this.id = id;
    this.now = now;
    this.parseReport = parseReport;
    this.parseTrajectories = parseTrajectories;
    this.saveAdmissions = new CheckpointAdmissions("save", tabStorage);
    this.studyAdmissions = new CheckpointAdmissions("study", tabStorage);
    this.enabled = false;
    this.ownerWritable = true;
    this.source = null;
    this.generation = 0;
    this.operation = null;
    this.clear();
  }

  clear() {
    this.page = null;
    this.cursor = null;
    this.selected = null;
    this.clearArchive();
    this.canvasPreview = null;
    this.replayTickText = "";
    this.saveRequest = null;
    this.saveReceipt = null;
    this.saveState = "idle";
    this.recoveryReferences = [];
    this.selectedRecoveryReference = null;
    this.branch = null;
    this.branchState = "idle";
    this.historyPage = null;
    this.historyCursor = null;
    this.reportModel = null;
    this.trajectoryModel = null;
    this.artifactsPage = null;
    this.artifactCursor = null;
    this.selectedArtifact = null;
    this.lastPageRead = -Infinity;
    this.lastBranchRead = -Infinity;
    this.lastHistoryRead = -Infinity;
    this.lastArtifactRead = -Infinity;
    this.notice = null;
  }

  get busy() { return this.operation !== null; }
  get canOperate() { return this.enabled && this.source !== null && !this.busy; }
  get canSave() { return this.canOperate && this.ownerWritable && this.canvasPreview === null && this.saveState !== "unconfirmed"
    && !this.saveAdmissions.current && !this.saveAdmissions.blocked && !this.saveAdmissions.capacityReached; }
  get canRetrySave() { return this.canOperate && this.ownerWritable && this.canvasPreview === null && this.saveState === "unconfirmed"
    && this.saveRequest?.sessionId === this.source.sessionId && !this.saveAdmissions.blocked && !this.saveAdmissions.capacityReached; }
  get canForgetSave() { return this.canOperate && (this.saveState === "unconfirmed" || this.saveAdmissions.blocked || this.saveAdmissions.current !== null); }
  get canRetryLaunch() { return this.canOperate && this.canvasPreview === null && this.branchState === "unconfirmed"
    && this.branch?.request?.sessionId === this.source.sessionId && !this.studyAdmissions.blocked && !this.studyAdmissions.capacityReached; }
  get canForgetLaunch() { return this.canOperate && (this.branchState === "unconfirmed" || this.studyAdmissions.blocked || this.studyAdmissions.current !== null); }
  get recoveryWarning() {
    if (!this.source) return "";
    return [this.saveAdmissions, this.studyAdmissions].map((store) => store.capacityReached
      ? `The ${store.kind === "save" ? "checkpoint" : "study"} recovery store has reached its bounded capacity. Resolve or explicitly forget an older reference below before creating another.`
      : store.warning).filter(Boolean).join(" ");
  }
  get canInspectArchive() { return this.canOperate && this.selected !== null && typeof this.services.archive === "function"; }
  get canLaunchArchive() {
    if (!this.canLaunch) return false;
    try { this.selectedArchiveSelection(); return true; }
    catch (_) { return false; }
  }
  get canReview() { return this.canOperate && this.selected !== null && typeof this.services.review === "function"; }
  get canImportLocally() { return this.canOperate && !this.canvasPreview?.recording && this.selected?.schema === WORLD_CHECKPOINT_SCHEMA; }
  get packageReviewPending() { return this.operation?.kind === "Package replay unavailable"; }
  get reviewPending() { return this.packageReviewPending || ["Saved-world review unavailable", "Historical replay unavailable"].includes(this.operation?.kind); }
  get canEditReplay() { return this.enabled && this.source !== null && this.selected !== null && (!this.busy || this.reviewPending); }
  get replayTarget() {
    try {
      const tick = parseReplayTarget(this.replayTickText);
      return this.selected && tick >= BigInt(this.selected.tick) ? String(tick) : null;
    } catch (_) { return null; }
  }
  get canSeekReplay() { return this.canOperate && this.replayTarget !== null && typeof this.services.replay === "function"; }
  get canSelectStudy() { return this.canOperate && this.branchState !== "unconfirmed"; }
  get canLaunch() { return this.canOperate && this.canvasPreview === null && this.selected !== null
    && !this.studyAdmissions.current && !this.studyAdmissions.blocked && !this.studyAdmissions.capacityReached
    && (!this.branch || this.branchState === "refused" || TERMINAL.has(this.branch.status?.status)); }

  emit() { this.onChange(this); }

  setOwnerWritable(value) {
    const writable = Boolean(value);
    if (writable === this.ownerWritable) return;
    this.ownerWritable = writable;
    this.emit();
  }

  invalidate() {
    this.generation += 1;
    this.operation?.abort.abort();
    if (this.saveState === "pending") this.saveState = "unconfirmed";
    if (this.branchState === "pending") this.branchState = "unconfirmed";
  }

  reset(message = "Connect to a remote host to save scientific checkpoints and study their futures.") {
    this.invalidate();
    this.source = null;
    this.enabled = false;
    this.clear();
    this.notice = message;
    this.emit();
  }

  observe(frame, sourceToken) {
    const sessionId = exactIdentity(frame?.identity?.sessionId, 128);
    const epoch = exactIdentity(frame?.snapshot?.epoch ?? "0");
    exactIdentity(frame?.identity?.tick);
    if (sourceToken === null || sourceToken === undefined) throw new Error("The Lab requires an explicit remote source identity");
    if (!this.source || this.source.sessionId !== sessionId || this.source.token !== sourceToken) {
      const replaced = this.source !== null;
      this.invalidate();
      this.clear();
      this.source = { sessionId, epoch, token: sourceToken };
      if (replaced) this.notice = "The remote source changed. Earlier requests may still finish on the previous host.";
      this.restoreRecovery();
      this.emit();
    } else {
      this.source.epoch = epoch;
    }
    this.poll();
  }

  refreshRecoveryInventory() {
    this.recoveryReferences = [...this.saveAdmissions.references(), ...this.studyAdmissions.references()];
    // Selection is an exact observation, not a mutable pointer into storage.
    // Refresh requires a fresh explicit selection before forgetting a record.
    this.selectedRecoveryReference = null;
  }

  restoreRecovery() {
    const saved = this.saveAdmissions.select(this.source);
    if (saved && !["saved", "refused"].includes(this.saveState)) {
      this.saveRequest = saved.request;
      this.saveState = "unconfirmed";
    }
    const study = this.studyAdmissions.select(this.source);
    if (study && !["observed", "refused"].includes(this.branchState)) {
      this.branch = { request: study.request, checkpoint: study.checkpoint, status: null };
      this.branchState = "unconfirmed";
    }
    if (this.saveState === "unconfirmed" || this.branchState === "unconfirmed") {
      this.notice = "Original requests for this owner are unconfirmed. Retry the same save or study explicitly; restoring a reference does not send it or establish success.";
    }
    this.refreshRecoveryInventory();
  }

  refreshRecovery() {
    if (!this.canOperate) return false;
    if (this.saveRequest && ["saved", "refused"].includes(this.saveState)) {
      this.saveAdmissions.release({ request: this.saveRequest });
    }
    if (this.branch?.request && ["observed", "refused"].includes(this.branchState)) {
      this.studyAdmissions.release({ request: this.branch.request, checkpoint: this.branch.checkpoint });
    }
    this.restoreRecovery();
    this.emit();
    return true;
  }

  forgetSave() {
    if (!this.canForgetSave) return false;
    if (!this.saveAdmissions.release(null, true)) { this.emit(); return false; }
    this.saveRequest = null;
    if (this.saveState === "unconfirmed") this.saveState = "idle";
    this.restoreRecovery();
    this.notice = this.saveAdmissions.current
      ? "The stored conflict was forgotten. A different original checkpoint request remains retained; resolve it before saving again."
      : "The checkpoint retry reference was forgotten. This does not cancel or prove the outcome of the original save; inspect retained checkpoints before saving again.";
    this.emit();
    return true;
  }

  forgetLaunch() {
    if (!this.canForgetLaunch) return false;
    if (!this.studyAdmissions.release(null, true)) { this.emit(); return false; }
    if (this.branchState === "unconfirmed") { this.branch = null; this.branchState = "idle"; }
    this.restoreRecovery();
    this.notice = this.studyAdmissions.current
      ? "The stored conflict was forgotten. A different original study request remains retained; resolve it before submitting another."
      : "The study retry reference was forgotten. This does not cancel the original study; inspect retained studies before submitting another.";
    this.emit();
    return true;
  }

  selectRecoveryReference(referenceId) {
    if (!this.canOperate) return false;
    this.selectedRecoveryReference = this.recoveryReferences.find((row) => row.referenceId === referenceId) ?? null;
    this.emit();
    return this.selectedRecoveryReference !== null;
  }

  forgetRecoveryReference() {
    const row = this.selectedRecoveryReference;
    if (!this.canOperate || !row) return false;
    const store = row.kind === "save" ? this.saveAdmissions : this.studyAdmissions;
    if (!store.forgetReference(row)) { this.emit(); return false; }
    if (row.identity === store.identity) {
      if (row.kind === "save") {
        this.saveRequest = null;
        if (this.saveState === "unconfirmed") this.saveState = "idle";
      } else if (this.branchState === "unconfirmed") { this.branch = null; this.branchState = "idle"; }
    }
    this.restoreRecovery();
    this.notice = "The selected retry reference was forgotten. Its original operation may still finish on that host. No server work was cancelled or restarted."
      + (store.pending.has(row.identity) ? " A different original request for that owner remains retained." : "");
    this.emit();
    return true;
  }

  setEnabled(value, poll = true) {
    const enabled = Boolean(value);
    if (enabled === this.enabled) return;
    this.enabled = enabled;
    if (!enabled) this.invalidate();
    this.emit();
    if (enabled && poll) this.poll();
  }

  async run(kind, action, accept, failure) {
    if (!this.canOperate) return null;
    const operation = { kind, abort: new AbortController(), generation: this.generation };
    this.operation = operation;
    this.emit();
    try {
      const result = await action(operation.abort.signal);
      if (operation.generation !== this.generation || !this.enabled) return null;
      const accepted = accept(result);
      return accepted ?? true;
    } catch (error) {
      if (operation.generation === this.generation && this.enabled) {
        const label = failure?.(error) ?? kind;
        this.notice = `${label}: ${errorText(error)}`;
      }
      return null;
    } finally {
      if (this.operation === operation) this.operation = null;
      this.emit();
    }
  }

  poll() {
    if (!this.canOperate) return;
    if (this.branch?.status && !TERMINAL.has(this.branch.status.status)) {
      if (this.now() - this.lastBranchRead >= POLL_MS) void this.refreshBranch();
    } else if (this.branch?.status?.status === "completed" && !this.artifactsPage) {
      if (this.now() - this.lastArtifactRead >= POLL_MS) void this.refreshArtifacts();
    } else if (!this.page && this.now() - this.lastPageRead >= POLL_MS) {
      void this.refresh();
    } else if (!this.historyPage && typeof this.services.listStudies === "function"
        && this.now() - this.lastHistoryRead >= POLL_MS) void this.refreshHistory();
  }

  refresh(force = false) {
    if (!this.canOperate || (!force && this.now() - this.lastPageRead < POLL_MS)) return Promise.resolve(null);
    this.lastPageRead = this.now();
    const request = { sessionId: this.source.sessionId, cursor: this.cursor, limit: CHECKPOINT_LAB_PAGE_SIZE };
    return this.run("Checkpoint catalog", (signal) => this.services.list(request, signal), (page) => {
      validateLabCheckpointPage(page, request.cursor);
      if (this.selected) {
        const same = page.items.find((row) => row.checkpoint_id === this.selected.checkpoint_id);
        if (same && !sameCheckpoint(same, this.selected)) throw new Error("A retained checkpoint changed its scientific identity");
      }
      this.page = copy(page);
    });
  }

  nextPage() {
    if (!this.canOperate || !this.page?.next_cursor) return Promise.resolve(null);
    this.cursor = this.page.next_cursor;
    this.page = null;
    return this.refresh(true);
  }

  firstPage() {
    if (!this.canOperate) return Promise.resolve(null);
    this.cursor = null;
    this.page = null;
    return this.refresh(true);
  }

  select(checkpointId) {
    if (this.busy) return;
    const selected = this.page?.items.find((row) => row.checkpoint_id === checkpointId)
      ?? (this.saveReceipt?.checkpoint_id === checkpointId ? this.saveReceipt : null);
    if (!selected) return;
    if (!this.selected || !sameCheckpoint(this.selected, selected)) {
      this.clearArchive();
      this.canvasPreview = null;
      this.replayTickText = String(selected.tick);
    }
    this.selected = copy(selected);
    this.emit();
  }

  clearArchive() {
    this.archivePage = null;
    this.archiveCursor = null;
    this.archiveElite = null;
    this.archiveSeedText = "42";
  }

  inspectArchive(cursor = null) {
    if (!this.canInspectArchive) return Promise.resolve(null);
    try { parseArchiveCursor(cursor); }
    catch (error) { this.notice = errorText(error); this.emit(); return Promise.resolve(null); }
    const request = { sessionId: this.source.sessionId, checkpoint: this.selected, cursor };
    this.archivePage = null;
    this.archiveElite = null;
    this.archiveCursor = cursor;
    return this.run("Saved archive unavailable", (signal) => this.services.archive(request, signal), (page) => {
      validateCheckpointArchivePage(page, request);
      if (!this.selected || !sameCheckpoint(this.selected, request.checkpoint)) {
        throw new Error("The selected saved archive changed before its response arrived");
      }
      this.archivePage = copy(page);
      this.notice = page.availability === "available"
        ? "Choose an inspected archived brain for an immediate one-agent treatment beside an unchanged control."
        : "The saved archive was inspected. Its availability and population headroom are shown below.";
    });
  }

  nextArchivePage() {
    if (!this.canInspectArchive || !this.archivePage?.next_cursor) return Promise.resolve(null);
    return this.inspectArchive(this.archivePage.next_cursor);
  }

  selectArchiveElite(cellId) {
    if (!this.canLaunch || this.archivePage?.availability !== "available") return false;
    const elite = this.archivePage.items.find((row) => row.cell_id === cellId);
    this.archiveElite = elite ? copy(elite) : null;
    this.emit();
    return Boolean(elite);
  }

  editArchiveSeed(value) {
    if (!this.canOperate || typeof value !== "string") return;
    // Keep an oversized paste invalid rather than truncating it to an admissible u64.
    this.archiveSeedText = value.slice(0, 64);
    this.emit();
  }

  selectedArchiveSelection() {
    if (!this.archivePage || !this.archiveElite || !this.selected || !this.source) {
      throw new Error("Inspect the selected saved archive and choose one of its observed brains");
    }
    validateCheckpointArchivePage(this.archivePage, {
      sessionId: this.source.sessionId, checkpoint: this.selected, cursor: this.archiveCursor,
    });
    const elite = this.archivePage.items.find((row) => row.cell_id === this.archiveElite.cell_id);
    if (this.archivePage.availability !== "available" || !elite
        || elite.agent_uid !== this.archiveElite.agent_uid || elite.genome_hash !== this.archiveElite.genome_hash) {
      throw new Error("The chosen archived brain is no longer available in the inspected source page");
    }
    try { exactIdentity(this.archiveSeedText); }
    catch (_) { throw new Error("Enter a placement seed from 0 through 18446744073709551615 using decimal digits without leading zeroes"); }
    return validateArchiveSelection({ cell_id: elite.cell_id, agent_uid: elite.agent_uid,
      genome_hash: elite.genome_hash, source_checksum: this.archivePage.source_checksum,
      placement_seed: this.archiveSeedText }, this.selected);
  }

  launchArchive({ branchName, ticks }) {
    return this.launch({ branchName, ticks, inspectedArchive: true });
  }

  /** An edit supersedes pending viewing intent without releasing its occupied worker. */
  editReplayTick(value) {
    if (!this.canEditReplay || typeof value !== "string" || value === this.replayTickText) return;
    if (this.reviewPending) this.invalidate();
    // An overlong paste remains invalid instead of truncating to an admissible tick.
    this.replayTickText = value.slice(0, 64);
    try {
      const target = parseReplayTarget(this.replayTickText);
      if (target < BigInt(this.selected.tick)) throw new Error("The replay target precedes the selected checkpoint");
      this.notice = `Target tick ${target}; seek explicitly to reconstruct it. The displayed world is unchanged.`;
    } catch (error) { this.notice = errorText(error); }
    this.emit();
  }

  stepReplayTick(delta) {
    if (!this.canEditReplay || ![-10, -1, 1, 10].includes(delta)) return;
    try {
      const next = parseReplayTarget(this.replayTickText) + BigInt(delta);
      if (next < BigInt(this.selected.tick) || next > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new Error("The stepped target is outside the selected checkpoint and exact browser tick range");
      }
      this.editReplayTick(String(next));
    } catch (error) { this.notice = errorText(error); this.emit(); }
  }

  /** Verify the selected source through the captured current endpoint before displaying a target. */
  seekReplay() {
    if (!this.canSeekReplay) return Promise.resolve(null);
    const request = copy({ sessionId: this.source.sessionId, checkpoint: this.selected, targetTick: this.replayTarget });
    this.notice = `Reconstructing tick ${request.targetTick} from the selected checkpoint; the live server continues independently.`;
    return this.run("Historical replay unavailable", (signal) => this.services.replay(request, signal), (value) => {
      validateCheckpointReplay(value, request);
      if (!this.selected || !sameCheckpoint(this.selected, request.checkpoint) || this.replayTarget !== request.targetTick) {
        throw new Error("The selected replay source or target changed while reconstruction was loading");
      }
      this.canvasPreview = freeze(value);
      this.notice = value.verification.kind === "saved_cut"
        ? `Saved cut verified at tick ${value.targetTick}. The live owner is unchanged.`
        : `Historical tick ${value.targetTick} ready; the complete interval was checked through captured current tick ${value.verification.verifiedThroughTick}, digest ${value.verification.capturedCurrentDigest}. This is not a separate target digest.`;
      return this.canvasPreview;
    });
  }

  /** Review the recording's own session through the currently negotiated helper. */
  reviewPackage(file, targetTick = "") {
    if (!this.canOperate || !this.services.packageReplay || !file) return Promise.resolve(null);
    const { sessionId, token } = this.source;
    this.notice = "Reconstructing the file on " + token + "…";
    return this.run("Package replay unavailable", (signal) => this.services.packageReplay({
      file, sessionId, targetTick,
    }, signal), ({ preview, packageSha256, verifiedThroughTick, capturedCurrentDigest }) => {
      validateCheckpointReplay(preview, { sessionId: preview.sourceSessionId, checkpoint: preview.checkpoint,
        targetTick: targetTick || String(preview.checkpoint.tick) });
      // A recording is never promoted to a catalog selection on the helper.
      this.canvasPreview = freeze({ ...preview, recording: { packageSha256, verifiedThroughTick,
        capturedCurrentDigest, helperSessionId: sessionId, endpoint: token } });
      this.notice = "Reviewing recorded session " + preview.sourceSessionId + ", tick " + preview.targetTick
        + ". Available interval " + preview.checkpoint.tick + "–" + verifiedThroughTick + ".";
      return this.canvasPreview;
    });
  }

  /** Install the event's historical view only after its exact source and target have been verified. */
  reviewEvent({ sessionId, targetTick, sequence }) {
    if (!this.canOperate || sessionId !== this.source.sessionId || !this.services.eventReplay) return Promise.resolve(null);
    try {
      parseReplayTarget(targetTick);
      exactIdentity(sequence);
    } catch (error) { this.notice = errorText(error); this.emit(); return Promise.resolve(null); }
    this.notice = `Finding a checkpoint for event #${sequence} at tick ${targetTick}…`;
    return this.run("Historical replay unavailable", (signal) => this.services.eventReplay({ sessionId, targetTick }, signal), (value) => {
      validateCheckpointReplay(value, { sessionId, targetTick, checkpoint: value.checkpoint });
      this.clearArchive();
      this.selected = copy(value.checkpoint);
      this.replayTickText = targetTick;
      this.canvasPreview = freeze(value);
      this.notice = `Showing event #${sequence} at tick ${targetTick} from checkpoint ${this.selected.checkpoint_id}.`;
      return this.canvasPreview;
    });
  }

  /** One explicit background reconstruction, through the existing bounded request slot. */
  reviewSelected() {
    if (!this.canReview) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, checkpoint: this.selected };
    this.notice = "Reconstructing the selected saved world; the live server continues independently.";
    return this.run("Saved-world review unavailable", (signal) => this.services.review(request, signal), (value) => {
      validateCheckpointCanvas(value, request);
      if (!this.selected || !sameCheckpoint(this.selected, request.checkpoint)) {
        throw new Error("The selected checkpoint changed while its preview was loading");
      }
      this.canvasPreview = freeze(value);
      this.notice = `Saved-world preview ready at tick ${value.checkpoint.tick}. Return to live before controlling or inspecting the current population.`;
      return this.canvasPreview;
    });
  }

  /** Leaving a preview cancels a pending replacement; its late result cannot replace live. */
  returnToLive() {
    const pending = this.reviewPending;
    if (pending) this.invalidate();
    if (this.canvasPreview === null && !pending) { this.emit(); return; }
    this.canvasPreview = null;
    this.notice = "Returned to the current live view. No simulation command was submitted.";
    this.emit();
  }

  checkStudySource(value) {
    for (const source of [this.selected, this.saveReceipt, this.branch?.checkpoint, ...(this.page?.items ?? [])]) {
      if (source?.checkpoint_id === value.checkpoint_id
          && (source.tick !== value.source_tick || source.world_digest_v1 !== value.world_digest_v1)) {
        throw new Error("The retained study does not match the known saved checkpoint identity");
      }
    }
  }

  refreshHistory(force = false) {
    if (!this.canOperate || typeof this.services.listStudies !== "function"
        || (!force && this.now() - this.lastHistoryRead < POLL_MS)) return Promise.resolve(null);
    this.lastHistoryRead = this.now();
    const request = { sessionId: this.source.sessionId, cursor: this.historyCursor, limit: CHECKPOINT_LAB_PAGE_SIZE };
    return this.run("Study history unavailable", (signal) => this.services.listStudies(request, signal), (page) => {
      validateLabBranchPage(page, request.cursor);
      for (const row of page.items) {
        this.checkStudySource(row);
        const previous = row.branch_id === this.branch?.status?.branch_id ? this.branch.status
          : this.historyPage?.items.find((item) => item.branch_id === row.branch_id);
        if (previous) validateLabBranchObservation(row, previous);
      }
      this.historyPage = copy(page);
      const current = page.items.find((row) => row.branch_id === this.branch?.status?.branch_id);
      if (current) this.acceptStatus(current, this.branch);
    });
  }

  firstHistoryPage() {
    if (!this.canOperate) return Promise.resolve(null);
    this.historyCursor = null;
    this.historyPage = null;
    return this.refreshHistory(true);
  }

  nextHistoryPage() {
    if (!this.canOperate || !this.historyPage?.next_cursor) return Promise.resolve(null);
    this.historyCursor = this.historyPage.next_cursor;
    this.historyPage = null;
    return this.refreshHistory(true);
  }

  selectStudy(branchId) {
    if (!this.canSelectStudy) {
      if (this.canOperate && this.branchState === "unconfirmed") {
        this.notice = "Study admission remains unconfirmed. Retry the unchanged request before selecting another study.";
        this.emit();
      }
      return Promise.resolve(null);
    }
    const receipt = this.branch?.status?.branch_id === branchId ? this.branch.status
      : this.historyPage?.items.find((row) => row.branch_id === branchId) ?? null;
    if (!receipt) return Promise.resolve(null);
    const observed = copy(receipt);
    const request = { sessionId: this.source.sessionId, branchId: observed.branch_id };
    return this.run("Retained study unavailable", (signal) => this.services.status(request, signal), (value) => {
      validateLabBranchObservation(value, observed);
      this.checkStudySource(value);
      const branch = { request: null, checkpoint: null, status: observed, origin: "history" };
      this.acceptStatus(value, branch);
      this.branch = branch;
      this.reportModel = null;
      this.trajectoryModel = null;
      this.artifactsPage = null;
      this.selectedArtifact = null;
      this.artifactCursor = null;
      this.lastArtifactRead = -Infinity;
    });
  }

  save() {
    if (!this.canSave) return Promise.resolve(null);
    try {
      const key = this.id();
      if (!text(key, 1024) || !key.trim()) throw new Error("A stable checkpoint retry identity is unavailable");
      const request = copy({ sessionId: this.source.sessionId, description: "Saved from the browser Evolution Lab", idempotency_key: key });
      if (!this.saveAdmissions.retain({ request })) {
        this.restoreRecovery();
        this.notice = "A retained checkpoint reference must be resolved or explicitly forgotten before a new save.";
        this.emit();
        return Promise.resolve(null);
      }
      this.saveRequest = request;
    } catch (error) { this.notice = errorText(error); this.emit(); return Promise.resolve(null); }
    this.saveReceipt = null;
    return this.submitSave();
  }

  retrySave() {
    if (!this.canRetrySave) return Promise.resolve(null);
    return this.submitSave();
  }

  submitSave() {
    if (!this.canOperate || !this.ownerWritable || this.canvasPreview !== null || !this.saveRequest) return Promise.resolve(null);
    const request = this.saveRequest;
    if (!this.saveAdmissions.retain({ request })) {
      this.notice = "The original save could not be retained without replacing another reference. Refresh recovery storage before retrying.";
      this.emit();
      return Promise.resolve(null);
    }
    const priorUncertainty = this.saveState === "unconfirmed";
    this.saveState = "pending";
    this.notice = "Saving a scientific checkpoint on the remote host; awaiting its verified receipt.";
    return this.run("Checkpoint outcome unconfirmed; retry the same save", (signal) => this.services.save(request, signal), (value) => {
      validateLabCheckpoint(value);
      this.saveReceipt = copy(value);
      this.selected = this.saveReceipt;
      this.clearArchive();
      this.replayTickText = String(value.tick);
      this.saveState = "saved";
      this.saveAdmissions.release({ request });
      this.refreshRecoveryInventory();
      this.page = null;
      this.cursor = null;
      this.notice = `Saved checkpoint at tick ${value.tick} with ${value.agent_count} agents.`;
    }, (error) => {
      this.saveState = !priorUncertainty && error?.admission === "not_admitted" ? "refused" : "unconfirmed";
      if (this.saveState === "refused") this.saveAdmissions.release({ request });
      this.refreshRecoveryInventory();
      return this.saveState === "refused" ? "Checkpoint save refused; a new save can be requested"
        : "Checkpoint outcome unconfirmed; retry the same save";
    });
  }

  launch({ branchName, ticks, intervention = null, interventionDelayTicks = 0, inspectedArchive = false }) {
    if (!this.canLaunch) return Promise.resolve(null);
    try {
      if (typeof branchName !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(branchName)) throw new Error("Study name needs 1–64 letters, digits, underscores or hyphens");
      if (!integer(ticks, 1, MAX_BRANCH_TICKS) || !integer(this.selected.tick + ticks)) throw new Error("Choose 1–10,000 future ticks within the exact browser integer range");
      validateLabIntervention(intervention);
      validateLabTreatmentDelay(interventionDelayTicks, ticks, intervention);
      if (inspectedArchive && (intervention !== null || interventionDelayTicks !== 0)) {
        throw new Error("An inspected archived brain requires immediate injection without a second treatment");
      }
      const selection = inspectedArchive ? this.selectedArchiveSelection() : null;
      if (intervention?.type === "Core" && intervention.params.kind === "spawn_from_archive"
          && this.selected.schema !== HOST_CHECKPOINT_SCHEMA) {
        throw new Error("Archive resurrection requires a complete checkpoint with a retained behavioral archive");
      }
      const key = this.id();
      if (!text(key, 1024) || !key.trim()) throw new Error("A stable study retry identity is unavailable");
      const request = copy({ sessionId: this.source.sessionId, checkpoint_id: this.selected.checkpoint_id,
        branch_name: branchName, ticks,
        ...(selection ? { checkpoint: this.selected, archive_selection: selection } : { intervention,
          ...(interventionDelayTicks > 0 ? { intervention_delay_ticks: interventionDelayTicks } : {}) }),
        idempotency_key: key });
      if (selection) validateArchiveBranchRequest(request);
      if (!this.studyAdmissions.retain({ request, checkpoint: this.selected })) {
        this.restoreRecovery();
        this.notice = "A retained study reference must be resolved or explicitly forgotten before another study is submitted.";
        this.emit();
        return Promise.resolve(null);
      }
      this.branch = { request, checkpoint: this.selected, status: null };
      this.reportModel = null;
      this.trajectoryModel = null;
      this.artifactsPage = null;
      this.selectedArtifact = null;
      this.artifactCursor = null;
    } catch (error) { this.notice = errorText(error); this.emit(); return Promise.resolve(null); }
    return this.submitBranch();
  }

  retryLaunch() {
    if (!this.canRetryLaunch) return Promise.resolve(null);
    return this.submitBranch();
  }

  submitBranch() {
    if (!this.canOperate || this.canvasPreview !== null || !this.branch?.request || !this.branch.checkpoint) return Promise.resolve(null);
    const branch = this.branch;
    if (!this.studyAdmissions.retain({ request: branch.request, checkpoint: branch.checkpoint })) {
      this.notice = "The original study could not be retained without replacing another reference. Refresh recovery storage before retrying.";
      this.emit();
      return Promise.resolve(null);
    }
    const priorUncertainty = this.branchState === "unconfirmed";
    this.branchState = "pending";
    this.notice = "Submitting an independent saved-world study; awaiting job admission.";
    return this.run("Study admission unconfirmed; retry the unchanged request", (signal) => this.services.launch(branch.request, signal), (value) => {
      this.acceptStatus(value, branch);
    }, (error) => {
      this.branchState = !priorUncertainty && error?.admission === "not_admitted" ? "refused" : "unconfirmed";
      if (this.branchState === "refused") this.studyAdmissions.release({ request: branch.request, checkpoint: branch.checkpoint });
      this.refreshRecoveryInventory();
      return this.branchState === "refused" ? "Study request refused; correct the inputs and start a new request"
        : "Study admission unconfirmed; retry the unchanged request";
    });
  }

  acceptStatus(value, branch) {
    if (branch.request && branch.checkpoint) validateLabBranchStatus(value, branch.request, branch.checkpoint, branch.status);
    else if (branch.origin === "history" && branch.status) validateLabBranchObservation(value, branch.status);
    else throw new Error("A study requires its submitted request or an observed retained identity");
    branch.status = copy(value);
    this.branchState = "observed";
    if (branch.request && branch.checkpoint) this.studyAdmissions.release({ request: branch.request, checkpoint: branch.checkpoint });
    this.refreshRecoveryInventory();
    this.lastBranchRead = this.now();
    this.notice = value.status === "completed"
      ? "Study completed. Its report and retained branch artifacts are available after server integrity verification."
      : value.status === "stopped" ? "The study stopped after a host interruption and will not rerun automatically. Choose a retained checkpoint and start a new study explicitly."
        : value.status === "cancelled" ? "The study stopped after cancellation; interrupted output remains on the host."
          : value.status === "failed" ? `Study failed: ${value.error_reason || "the host reported no additional detail"}`
          : value.status === "cancelling" ? "Cancellation requested; waiting for the worker to stop."
            : "Study admitted and running independently of the displayed world.";
  }

  refreshBranch(force = false) {
    if (!this.canOperate || !this.branch?.status || (!force && this.now() - this.lastBranchRead < POLL_MS)) return Promise.resolve(null);
    this.lastBranchRead = this.now();
    const branch = this.branch;
    const request = { sessionId: this.source.sessionId, branchId: branch.status.branch_id };
    return this.run("Study status unavailable", (signal) => this.services.status(request, signal), (value) => this.acceptStatus(value, branch));
  }

  cancelBranch() {
    if (!this.canOperate || this.canvasPreview !== null || !this.branch?.status || TERMINAL.has(this.branch.status.status)) return Promise.resolve(null);
    const branch = this.branch;
    const request = { sessionId: this.source.sessionId, branchId: branch.status.branch_id };
    this.notice = "Requesting cancellation; the previous status remains the last observed outcome.";
    return this.run("Cancellation outcome unconfirmed; refresh status or retry cancellation", (signal) => this.services.cancel(request, signal), (value) => this.acceptStatus(value, branch));
  }

  refreshArtifacts(force = false) {
    if (!this.canOperate || this.branch?.status?.status !== "completed" || typeof this.services.artifacts !== "function"
        || (!force && this.now() - this.lastArtifactRead < POLL_MS)) return Promise.resolve(null);
    this.lastArtifactRead = this.now();
    const request = { sessionId: this.source.sessionId, branchId: this.branch.status.branch_id,
      cursor: this.artifactCursor, limit: CHECKPOINT_LAB_PAGE_SIZE };
    return this.run("Study artifacts unavailable", (signal) => this.services.artifacts(request, signal), (page) => {
      validateLabArtifactPage(page, request.branchId, request.cursor);
      this.artifactsPage = copy(page);
      if (this.selectedArtifact && !page.items.some((row) => row.artifact_id === this.selectedArtifact.artifact_id)) this.selectedArtifact = null;
    });
  }

  firstArtifactPage() {
    if (!this.canOperate) return Promise.resolve(null);
    this.artifactCursor = null;
    this.artifactsPage = null;
    this.selectedArtifact = null;
    return this.refreshArtifacts(true);
  }

  nextArtifactPage() {
    if (!this.canOperate || !this.artifactsPage?.next_cursor) return Promise.resolve(null);
    this.artifactCursor = this.artifactsPage.next_cursor;
    this.artifactsPage = null;
    this.selectedArtifact = null;
    return this.refreshArtifacts(true);
  }

  selectArtifact(id) {
    if (this.busy) return;
    this.selectedArtifact = this.artifactsPage?.items.find((row) => row.artifact_id === id) ?? null;
    this.emit();
  }

  downloadCheckpoint() {
    if (!this.selected) return Promise.resolve(null);
    return this.download(this.selected.checkpoint_id, this.selected, null);
  }

  /** Read one verified scientific file for an explicit new local owner. */
  prepareLocalImport(maxBytes) {
    if (!this.canOperate || !this.selected) return Promise.resolve(null);
    if (!integer(maxBytes, 1)) throw new Error("The browser package did not provide a valid scientific checkpoint limit");
    if (!this.canImportLocally) {
      this.notice = "This complete owner checkpoint requires native restoration. Review, download and server studies remain available; local import accepts standalone world checkpoints.";
      this.emit();
      return Promise.resolve(null);
    }
    const limit = Math.min(maxBytes, MAX_LAB_ARTIFACT_BYTES);
    const checkpoint = this.selected;
    if (checkpoint.byte_size > limit) {
      this.notice = `This checkpoint exceeds the ${limit} byte browser transfer limit. It remains available for server studies.`;
      this.emit();
      return Promise.resolve(null);
    }
    const request = { sessionId: this.source.sessionId, artifactId: checkpoint.checkpoint_id,
      expected: checkpoint, maxBytes: limit };
    const sourceToken = this.source.token;
    this.notice = "Reading the selected checkpoint for a new paused local world; the server continues independently.";
    return this.run("Local checkpoint transfer unavailable", async (signal) => {
      const result = validateDownload(await this.services.download(request, signal), request.artifactId, checkpoint, null);
      signal.throwIfAborted();
      if (result.blob.size > limit) throw new Error("Scientific checkpoint exceeds the browser transfer byte limit");
      const bytes = new Uint8Array(await result.blob.arrayBuffer());
      signal.throwIfAborted();
      return bytes;
    }, (bytes) => {
      if (!this.selected || !sameCheckpoint(this.selected, checkpoint) || bytes.length !== checkpoint.byte_size) {
        throw new Error("The selected checkpoint changed during local transfer");
      }
      this.notice = "Scientific bytes verified. The browser still must validate and restore their scientific state.";
      return { bytes, checkpoint, sourceSessionId: request.sessionId, sourceToken };
    });
  }

  downloadReport() {
    if (this.branch?.status?.status !== "completed") return Promise.resolve(null);
    return this.download(this.branch.status.artifact_id, null, this.branch.status.branch_id);
  }

  previewReport() {
    if (!this.canOperate || this.branch?.status?.status !== "completed") return Promise.resolve(null);
    const status = this.branch.status, checkpoint = this.branch.checkpoint;
    const submittedRequest = this.branch.request == null ? null : copy(this.branch.request);
    const request = { sessionId: this.source.sessionId, artifactId: status.artifact_id,
      expected: null, maxBytes: MAX_STUDY_REPORT_BYTES };
    return this.run("Study report unavailable", async (signal) => {
      const result = validateDownload(await this.services.download(request, signal),
        status.artifact_id, null, status.branch_id);
      signal.throwIfAborted();
      if (result.blob.size > MAX_STUDY_REPORT_BYTES) throw new Error("Study report exceeds the browser preview byte limit");
      return this.parseReport(result.blob, { status, checkpoint, request: submittedRequest, artifact: result.metadata });
    }, (model) => {
      this.reportModel = model;
      this.trajectoryModel = null;
      this.notice = "Verified saved-study report loaded. These descriptive trajectories come from one saved source.";
      return model;
    });
  }


  /** Discover and inspect the complete recorded curves without changing file-browser state. */
  previewTrajectories() {
    if (!this.canOperate || this.branch?.status?.status !== "completed" || !this.reportModel
        || typeof this.services.artifacts !== "function" || typeof this.services.download !== "function") {
      return Promise.resolve(null);
    }
    const retainedReport = this.reportModel, report = copy(retainedReport);
    const status = this.branch.status, sessionId = this.source.sessionId;
    this.notice = "Loading recorded study timepoints from the completed study.";
    return this.run("Study trajectories unavailable", async (signal) => {
      signal.throwIfAborted();
      if (report.studyId !== status.branch_id || report.checkpointId !== status.checkpoint_id
          || report.sourceTick !== status.source_tick || report.targetTick !== status.target_tick
          || report.worldDigest !== status.world_digest_v1) {
        throw new Error("The report no longer matches the selected study");
      }
      const sources = studyTrajectorySources(report);
      const catalog = new Map(), ids = new Set();
      let cursor = null, total = null;
      do {
        const page = await this.services.artifacts({ sessionId, branchId: status.branch_id,
          cursor, limit: CHECKPOINT_LAB_PAGE_SIZE }, signal);
        signal.throwIfAborted();
        validateLabArtifactPage(page, status.branch_id, cursor);
        if (page.total > MAX_LAB_TRAJECTORY_CATALOG_ARTIFACTS
            || (total !== null && page.total !== total)) {
          throw new Error("The study artifact catalog exceeds the inspection bound or changed while loading");
        }
        total = page.total;
        for (const row of page.items) {
          if (ids.has(row.artifact_id) || catalog.has(row.relative_path)) {
            throw new Error("The study artifact catalog repeats an identity or path");
          }
          ids.add(row.artifact_id);
          catalog.set(row.relative_path, copy(row));
        }
        cursor = page.next_cursor;
      } while (cursor != null);
      const selected = sources.map((source) => {
        const metadata = catalog.get(source.relativePath);
        if (!metadata || metadata.content_type !== "text/csv") {
          throw new Error("The " + source.label.toLowerCase() + " trajectory CSV is missing from the completed study");
        }
        if (metadata.byte_size < 1 || metadata.byte_size > MAX_STUDY_TRAJECTORY_BYTES) {
          throw new Error("A trajectory CSV exceeds the browser inspection byte limit");
        }
        return { source, metadata };
      });
      const downloads = [];
      for (const { source, metadata } of selected) {
        signal.throwIfAborted();
        const result = validateDownload(await this.services.download({ sessionId,
          artifactId: metadata.artifact_id, expected: metadata, maxBytes: MAX_STUDY_TRAJECTORY_BYTES }, signal),
        metadata.artifact_id, metadata, status.branch_id);
        signal.throwIfAborted();
        if (["relative_path", "filename", "content_type", "created_at_utc"]
          .some((key) => result.metadata[key] !== metadata[key])) {
          throw new Error("Downloaded trajectory does not match its catalog identity");
        }
        downloads.push({ armId: source.armId, blob: result.blob, metadata });
      }
      const model = await this.parseTrajectories(report, downloads);
      signal.throwIfAborted();
      return model;
    }, (model) => {
      if (this.reportModel !== retainedReport || this.branch?.status?.branch_id !== report.studyId) {
        throw new Error("The selected study changed while trajectories were loading");
      }
      this.trajectoryModel = model;
      this.notice = "Recorded trajectories loaded. Select a metric and inspect any completed tick.";
      return model;
    });
  }

  downloadSelectedArtifact() {
    if (!this.selectedArtifact || this.branch?.status?.status !== "completed") return Promise.resolve(null);
    return this.download(this.selectedArtifact.artifact_id, this.selectedArtifact, this.branch.status.branch_id);
  }

  download(artifactId, expected, branchId) {
    if (!this.canOperate) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, artifactId, expected };
    return this.run("Artifact download refused", (signal) => this.services.download(request, signal), (result) => {
      validateDownload(result, artifactId, expected, branchId);
      const metadata = result.metadata;
      this.notice = `Prepared ${metadata.filename}; downloaded bytes match its recorded size and SHA-256.`;
      return result;
    });
  }
}

function updateSelect(select, rows, selected, key, label) {
  if (!select) return;
  const entries = [["", "Choose a saved item"], ...rows.map((row) => [row[key], label(row)])];
  const optionsJson = JSON.stringify(entries);
  if (select.dataset.options !== optionsJson) {
    select.replaceChildren(...entries.map(([value, title]) => {
      const option = select.ownerDocument.createElement("option");
      option.value = value;
      option.textContent = title;
      return option;
    }));
    select.dataset.options = optionsJson;
  }
  select.value = selected ?? "";
}

/** Presentation only: callers attach events and handle the returned download Blob. */
export function renderCheckpointLab(panel, controller) {
  if (!panel) return;
  const find = (id) => panel.querySelector(`#${id}`);
  const write = (id, value) => { const node = find(id); if (node && node.textContent !== value) node.textContent = value; };
  const disable = (id, value) => { const node = find(id); if (node) node.disabled = value; };
  const ready = controller.canOperate;
  panel.dataset.state = controller.busy ? "busy" : controller.enabled ? "ready" : "inactive";
  write("lab-source", controller.source
    ? `Remote host session ${controller.source.sessionId}${controller.enabled ? "" : " — connect and open this panel to continue"}. Saved studies run on that host.`
    : "Connect to a remote simulation to save a scientific checkpoint and explore an independent future.");
  write("lab-notice", controller.notice || "Save the current remote world or select an existing scientific checkpoint.");
  write("lab-recovery-warning", controller.recoveryWarning);
  write("lab-save-recovery", controller.saveState === "unconfirmed"
    ? `Unconfirmed original save: ${controller.saveRequest?.idempotency_key}. Retry uses its unchanged description and owner session.` : "");
  write("lab-study-recovery", controller.branchState === "unconfirmed"
    ? `Unconfirmed original study: ${controller.branch?.request?.idempotency_key}. Retry preserves its source, treatment and timing; edited form inputs do not replace it.` : "");
  updateSelect(find("lab-recovery-select"), controller.recoveryReferences,
    controller.selectedRecoveryReference?.referenceId, "referenceId",
    (row) => `${row.kind === "save" ? "Checkpoint" : "Study"} · session ${row.sessionId} · ${row.endpoint}`);
  const recovery = controller.selectedRecoveryReference;
  write("lab-recovery-detail", recovery
    ? `${recovery.endpoint} · owner session ${recovery.sessionId}. ${recovery.valid
      ? `Original request: ${JSON.stringify(recovery.record.request)}. Saved references do not establish whether the operation ran.`
      : "This saved reference is invalid and cannot be retried. Inspect the host's retained checkpoints and studies before forgetting it."}`
    : `${controller.recoveryReferences.length} retained reference(s) are visible in this tab. Earlier sessions can be inspected and explicitly forgotten here; their requests are never rebound to the current owner.`);
  disable("lab-recovery-refresh", !ready);
  disable("lab-recovery-select", !ready || controller.recoveryReferences.length === 0);
  disable("lab-recovery-forget", !ready || !recovery);
  const rows = [...(controller.page?.items ?? [])];
  for (const row of [controller.saveReceipt, controller.selected]) {
    if (row && !rows.some((item) => item.checkpoint_id === row.checkpoint_id)) rows.unshift(row);
  }
  updateSelect(find("lab-checkpoint-select"), rows, controller.selected?.checkpoint_id, "checkpoint_id",
    (row) => `Tick ${row.tick} · ${row.agent_count} agents · ${row.checkpoint_id}`);
  const selected = controller.selected;
  const retention = controller.page?.retention;
  write("lab-checkpoint-detail", selected
    ? `Saved tick ${selected.tick}; ${selected.agent_count} agents; ${selected.byte_size} bytes. World digest ${selected.world_digest_v1}. ${selected.schema === HOST_CHECKPOINT_SCHEMA ? "Complete owner checkpoint. Review and server studies preserve its saved science. Independent studies do not inherit owner commands or schedules; local import requires a standalone world checkpoint." : "Standalone scientific checkpoint; the live owner remains unchanged."}`
    : retention ? `${controller.page.total} saved checkpoints; ${retention.file_bytes} of ${retention.max_bytes} retained bytes. Choose one to study.` : "No saved checkpoint selected.");
  disable("lab-checkpoint-select", !ready);
  disable("lab-checkpoint-save", !controller.canSave);
  disable("lab-checkpoint-retry", !controller.canRetrySave);
  disable("lab-checkpoint-forget", !controller.canForgetSave);
  disable("lab-checkpoint-refresh", !ready);
  disable("lab-checkpoint-first", !ready || controller.cursor === null);
  disable("lab-checkpoint-next", !ready || !controller.page?.next_cursor);
  disable("lab-checkpoint-download", !ready || !selected);
  disable("lab-checkpoint-review", !controller.canReview);
  const archive = controller.archivePage, elite = controller.archiveElite;
  updateSelect(find("lab-archive-select"), archive?.items ?? [], elite?.cell_id, "cell_id",
    (row) => "Cell " + row.cell_id + " · UID " + row.agent_uid + " · quality " + row.quality
      + " · generation " + row.generation + " · " + row.brain_family);
  const unavailable = {
    raw_checkpoint: "This standalone checkpoint does not retain a behavioral archive. Choose a complete owner checkpoint.",
    disabled: "The behavioral archive was disabled at this saved cut.",
    empty: "The saved behavioral archive has no occupied cells.",
    population_limit: "The saved population leaves no headroom for one injected agent under the study limit.",
  };
  write("lab-archive-detail", archive
    ? "Saved source " + archive.checkpoint.checkpoint_id + " at tick " + archive.checkpoint.tick
      + "; artifact BLAKE3 " + archive.source_checksum + ". "
      + (archive.archive ? "Quality metric " + archive.archive.quality_metric + "; behavior-space version "
        + archive.archive.space_version + "; " + archive.archive.occupied_cells + " occupied of "
        + archive.archive.total_cells + " cells. " : "")
      + "Population headroom: " + archive.population_headroom + ". "
      + (unavailable[archive.availability] ?? "Showing occupied cells " + (archive.offset + 1) + "–"
        + (archive.offset + archive.items.length) + ". Choose one explicitly.")
    : "Inspect the selected saved archive to see its occupied cells. This reads the checkpoint without advancing either world.");
  write("lab-archive-selection", elite && archive
    ? "Selected cell " + elite.cell_id + "; archived UID " + elite.agent_uid + "; generation " + elite.generation
      + "; inserted at tick " + elite.inserted_tick + "; brain family " + elite.brain_family
      + "; genome " + elite.genome_hash + ". The new agent receives that genome with fresh evaluator state, a new body"
      + " and diet tendency 0.5 at the seeded whole-world position. Historical age, body and energy are not restored."
    : "Choose an observed cell before running an inspected-archive study.");
  let seedError = "";
  if (elite) {
    try { exactIdentity(controller.archiveSeedText); }
    catch (_) { seedError = "Enter a whole placement seed from 0 through 18446744073709551615, without leading zeroes."; }
  }
  write("lab-archive-seed-error", seedError);
  const seedInput = find("lab-archive-placement-seed");
  if (seedInput && seedInput.value !== controller.archiveSeedText) seedInput.value = controller.archiveSeedText;
  disable("lab-archive-inspect", !controller.canInspectArchive);
  disable("lab-archive-first", !controller.canInspectArchive || controller.archiveCursor === null);
  disable("lab-archive-next", !controller.canInspectArchive || !archive?.next_cursor);
  disable("lab-archive-select", !controller.canLaunch || archive?.availability !== "available");
  disable("lab-archive-placement-seed", !controller.canLaunch || !elite);
  const targetInput = find("lab-replay-tick");
  if (targetInput && targetInput.value !== controller.replayTickText) targetInput.value = controller.replayTickText;
  disable("lab-replay-tick", !controller.canEditReplay);
  disable("lab-replay-seek", !controller.canSeekReplay);
  for (const [id, delta] of [["lab-replay-back-ten", -10], ["lab-replay-back-one", -1],
    ["lab-replay-forward-one", 1], ["lab-replay-forward-ten", 10]]) {
    const target = controller.replayTarget === null ? null : BigInt(controller.replayTarget) + BigInt(delta);
    disable(id, !controller.canEditReplay || target === null || target < BigInt(selected?.tick ?? 0)
      || target > BigInt(Number.MAX_SAFE_INTEGER));
  }
  disable("lab-checkpoint-local", !controller.canImportLocally);
  disable("lab-branch-launch", find("lab-branch-kind")?.value === "archive_elite"
    ? !controller.canLaunchArchive : !controller.canLaunch);
  disable("lab-branch-retry", !controller.canRetryLaunch);
  disable("lab-branch-forget", !controller.canForgetLaunch);
  const branch = controller.branch, status = branch?.status;
  const history = (controller.historyPage?.items ?? []).map((row) => row.branch_id === status?.branch_id ? status : row);
  if (status && !history.some((row) => row.branch_id === status.branch_id)) history.unshift(status);
  updateSelect(find("lab-history-select"), history, status?.branch_id, "branch_id",
    (row) => `${row.branch_name} · ${row.status} · ${row.source_tick} → ${row.target_tick} · ${row.branch_id}`);
  disable("lab-history-select", !controller.canSelectStudy);
  disable("lab-history-refresh", !ready);
  disable("lab-history-first", !ready || controller.historyCursor === null);
  disable("lab-history-next", !ready || !controller.historyPage?.next_cursor);
  write("lab-history-detail", controller.branchState === "unconfirmed"
    ? "Retry the unchanged pending admission before selecting a different retained study. Reading history does not resolve that request's identity."
    : controller.historyPage ? `${controller.historyPage.total} retained studies; page begins at ${controller.historyPage.offset + 1}. Selecting a study reads its current status without starting it again.`
      : "Load retained studies from this host to reconnect to their status and downloads after a browser refresh or host restart.");
  disable("lab-branch-refresh", !ready || !status);
  disable("lab-branch-cancel", !ready || controller.canvasPreview !== null || !status || TERMINAL.has(status.status));
  disable("lab-report-download", !ready || status?.status !== "completed");
  disable("lab-report-preview", !ready || status?.status !== "completed");
  disable("lab-trajectories-preview", !ready || status?.status !== "completed" || !controller.reportModel);
  const studyDesign = branch?.request
    ? branch.request.archive_selection
      ? "Requested comparison: inject one inspected archived brain immediately beside an unchanged control. Original selection: cell "
        + branch.request.archive_selection.cell_id + "; archived UID " + branch.request.archive_selection.agent_uid
        + "; genome " + branch.request.archive_selection.genome_hash + "; source BLAKE3 "
        + branch.request.archive_selection.source_checksum + "; whole-world placement seed "
        + branch.request.archive_selection.placement_seed
        + ". The requested agent has fresh evaluator state, a new body and diet tendency 0.5; historical body, age and energy are not restored. The receipt alone does not independently identify the selected genome."
      : branch.request.intervention
      ? `Treatment and unchanged control start from the identical saved state. Treatment requested at tick ${branch.checkpoint.tick + (branch.request.intervention_delay_ticks ?? 0)}, after ${branch.request.intervention_delay_ticks ?? 0} future ticks.`
      : "One unchanged scientific future."
    : "Selected from retained history. The original treatment is unknown from this receipt; inspect the verified plan or report for its design.";
  write("lab-branch-detail", branch
    ? `${status ? `Study ${status.branch_id}: ${status.status}` : controller.branchState === "refused" ? "Study request refused; no job admitted by this request" : "Study admission is unconfirmed"}. Saved tick ${status?.source_tick ?? branch.checkpoint.tick} → target ${status?.target_tick ?? branch.checkpoint.tick + branch.request.ticks}. Source ${status?.checkpoint_id ?? branch.request.checkpoint_id}; world digest ${status?.world_digest_v1 ?? branch.checkpoint.world_digest_v1}. ${studyDesign} These are bounds, not live progress. One source gives a descriptive trajectory comparison, not independent-seed statistical inference.`
    : "Choose a horizon and, optionally, a treatment beside an unchanged control. The remote live world is neither advanced nor replaced by this study.");
  updateSelect(find("lab-artifact-select"), controller.artifactsPage?.items ?? [], controller.selectedArtifact?.artifact_id,
    "artifact_id", (row) => `${row.relative_path.split("/").slice(2).join("/")} · ${row.byte_size} bytes`);
  write("lab-artifact-detail", controller.selectedArtifact
    ? `${controller.selectedArtifact.filename}; SHA-256 ${controller.selectedArtifact.checksum_sha256}. Downloads verify the recorded byte count and SHA-256.`
    : controller.artifactsPage ? `${controller.artifactsPage.total} retained study artifacts; page begins at ${controller.artifactsPage.offset + 1}. Bundle verification describes artifact integrity.` : "Completed studies publish their report, saved source, plan and branch bundle files here.");
  disable("lab-artifact-select", !ready || status?.status !== "completed");
  disable("lab-artifact-refresh", !ready || status?.status !== "completed");
  disable("lab-artifact-first", !ready || controller.artifactCursor === null);
  disable("lab-artifact-next", !ready || !controller.artifactsPage?.next_cursor);
  disable("lab-artifact-download", !ready || !controller.selectedArtifact);
}
