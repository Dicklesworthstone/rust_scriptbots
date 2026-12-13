// A browser experiment is a separate matched-seed cohort on the connected host.
// This controller owns requests and observations, never a world or a scientific clock.
import { exactIdentity } from "./inspector.js";
import { interventionRequestId } from "./interventions.js";
import { EXPERIMENT_LIMITS, prepareExperimentRequest, validateExperimentCatalog, validateExperimentStatus,
  validateExperimentComparison, validateExperimentRunArtifacts, experimentRunArtifactPath,
  prepareExperimentComparisonFamilyRequest, validateExperimentComparisonFamily,
  experimentCanResume } from "./experiment-protocol.js";

export const EXPERIMENT_PAGE_SIZE = 12;
export const EXPERIMENT_RUN_PAGE_SIZE = 16;
const POLL_MS = 2000;
const ACTIVE = new Set(["pending", "running", "cancelling"]);
const ZIP_CRC_TABLE = Uint32Array.from({ length: 256 }, (_, value) => {
  for (let bit = 0; bit < 8; bit += 1) value = (value >>> 1) ^ (0xedb88320 & -(value & 1));
  return value >>> 0;
});
const errorText = (error) => String(error?.message || error || "Unknown experiment failure").slice(0, 1024);
const MAX_PENDING_EXPERIMENT_OWNERS = 16;
const MAX_RECOVERY_BYTES = EXPERIMENT_LIMITS.maxRequestBytes + 4096;
const MAX_STORAGE_KEYS = 512;
const RECOVERY_PREFIX = "scriptbots.experiment-admission.v1:";
const utf8 = new TextEncoder();

function admissionEndpoint(token) {
  if (typeof token !== "string" || token.length > 2048 || /[?#]/.test(token)) return false;
  try {
    const url = new URL(token);
    return ["ws:", "wss:"].includes(url.protocol) && !url.username && !url.password && url.href === token;
  } catch { return false; }
}

// One unresolved creation per observed owner. Full-width seeds in the saved
// request are decimal strings; the original serializer restores their JSON
// integer tokens (and the original key) before an explicit retry.
class ExperimentAdmissions {
  constructor(tabStorage) {
    this.tabStorage = tabStorage;
    this.pending = new Map();
    this.current = null;
    this.warning = "";
    this.blocked = false;
    this.storageFull = false;
    this.inventoryWarning = "";
  }

  select({ token, sessionId }) {
    this.identity = JSON.stringify([token, sessionId]);
    this.slot = admissionEndpoint(token) ? RECOVERY_PREFIX + this.identity : null;
    return this.read();
  }

  encode(prepared, identity = this.identity) {
    const raw = JSON.stringify([identity, prepared.request]);
    if (raw.length > MAX_RECOVERY_BYTES || utf8.encode(raw).length > MAX_RECOVERY_BYTES) {
      throw new Error("Experiment recovery reference exceeds its " + MAX_RECOVERY_BYTES / 1024 + " KiB byte bound");
    }
    return raw;
  }

  decode(raw, identity = this.identity) {
    if (typeof raw !== "string" || raw.length > MAX_RECOVERY_BYTES
        || utf8.encode(raw).length > MAX_RECOVERY_BYTES || identity.length > 4096) {
      throw new Error("Invalid experiment recovery reference size");
    }
    const source = JSON.parse(identity), pair = JSON.parse(raw);
    if (!Array.isArray(source) || source.length !== 2 || !admissionEndpoint(source[0])
        || JSON.stringify(source) !== identity || !Array.isArray(pair) || pair.length !== 2 || pair[0] !== identity) {
      throw new Error("Invalid experiment recovery source");
    }
    exactIdentity(source[1], 128);
    const prepared = prepareExperimentRequest(pair[1]);
    if (this.encode(prepared, identity) !== raw) throw new Error("Noncanonical experiment recovery reference");
    return prepared;
  }

  storageKeys(storage) {
    const length = storage.length;
    if (!Number.isSafeInteger(length) || length < 0 || length > MAX_STORAGE_KEYS || typeof storage.key !== "function") {
      throw new Error("Tab recovery storage cannot be inventoried within its " + MAX_STORAGE_KEYS + "-key bound");
    }
    const keys = [], seen = new Set();
    for (let index = 0; index < length; index += 1) {
      const key = storage.key(index);
      if (typeof key !== "string" || seen.has(key)) {
        throw new Error("Tab recovery storage changed while its keys were being read; refresh before creating another experiment");
      }
      seen.add(key);
      if (key.startsWith(RECOVERY_PREFIX)) keys.push(key);
    }
    return keys;
  }

  full(storage) {
    // Saved and memory-only owners share one bound. Malformed slots still
    // occupy capacity until the operator explicitly reviews and removes them.
    const owners = new Set(this.storageKeys(storage));
    for (const identity of this.pending.keys()) owners.add(RECOVERY_PREFIX + identity);
    return owners.size >= MAX_PENDING_EXPERIMENT_OWNERS && !owners.has(RECOVERY_PREFIX + this.identity);
  }

  read() {
    const memory = this.pending.get(this.identity)?.prepared;
    this.current = memory ?? null;
    this.warning = "";
    this.blocked = false;
    this.storageFull = false;
    this.observedRaw = undefined;
    if (!this.tabStorage || !this.slot) {
      if (memory && this.tabStorage) this.warning = "This endpoint's request is held in memory only.";
      if (this.tabStorage) {
        try { this.storageFull = this.full(this.tabStorage()); }
        catch (error) {
          this.storageFull = !memory;
          this.warning = errorText(error);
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
        catch (error) { this.storageFull = !memory; this.warning = errorText(error); }
      }
    } catch {
      // An inaccessible slot may contain an earlier admitted request. Only a
      // known original can be retried; a fresh key could start duplicate work.
      this.blocked = !memory;
      this.warning = "Tab storage is unavailable. Keep this page open to retain an unconfirmed request.";
      return this.current;
    }
    if (raw === null) return this.current;
    try {
      const prepared = this.decode(raw);
      if (memory && memory.body !== prepared.body) throw new Error("Conflicting original");
      if (!this.capacityReached) this.pending.set(this.identity, { prepared, possiblySaved: true });
      this.current = prepared;
    } catch {
      this.blocked = true;
      this.warning = "The saved experiment request is invalid or conflicts with the in-memory request. Inspect the host catalog before forgetting the reference.";
    }
    return this.current;
  }

  get capacityReached() {
    return this.storageFull || (this.pending.size >= MAX_PENDING_EXPERIMENT_OWNERS && !this.pending.has(this.identity));
  }

  retain(prepared) {
    const raw = this.encode(prepared);
    const prior = this.read();
    if (this.blocked || this.capacityReached || (prior && prior.body !== prepared.body)) return false;
    const reference = this.pending.get(this.identity) ?? { prepared, possiblySaved: false };
    this.pending.set(this.identity, reference);
    this.current = reference.prepared;
    if (this.tabStorage && this.slot && !this.warning) {
      try {
        reference.possiblySaved = true;
        this.tabStorage().setItem(this.slot, raw);
        this.observedRaw = raw;
      } catch { this.warning = "This tab could not save the experiment request. Keep this page open to retry it."; }
    } else if (this.tabStorage && !this.slot) this.warning = "This endpoint's request is held in memory only.";
    return true;
  }

  release(prepared, forget = false) {
    // A response can settle only its own original. Preserve a conflicting
    // saved record until the operator explicitly forgets it.
    let retained = null;
    if (this.tabStorage && this.slot) {
      try {
        const storage = this.tabStorage();
        const raw = storage.getItem(this.slot);
        const expected = forget ? this.observedRaw : this.encode(prepared);
        if (forget ? raw !== expected : raw !== null && raw !== expected) {
          const observed = this.observedRaw;
          this.read();
          // Observing a replacement during a failed removal does not approve
          // it for the next click. Only an explicit refresh establishes that.
          this.observedRaw = observed;
          this.blocked = true;
          this.warning = "The saved request changed. Refresh recovery storage and review it before forgetting anything.";
          return false;
        }
        const memory = this.pending.get(this.identity);
        if (forget && raw !== null && memory && this.encode(memory.prepared) !== raw) retained = memory;
        if (raw !== null) storage.removeItem(this.slot);
      } catch {
        this.warning = "The tab could not confirm clearing the experiment reference. It may reappear after reload.";
        // Only a freshly generated original for which no write was attempted
        // can be explicitly forgotten while the storage API itself is failing.
        if (!forget || this.blocked || this.pending.get(this.identity)?.possiblySaved !== false) return false;
      }
    }
    if (retained) retained.possiblySaved = false;
    else this.pending.delete(this.identity);
    this.current = retained?.prepared ?? null;
    this.blocked = false;
    this.storageFull = false;
    this.warning = "";
    this.observedRaw = null;
    return true;
  }

  references() {
    const rows = new Map();
    this.inventoryWarning = "";
    for (const [identity, entry] of this.pending) {
      const [endpoint, sessionId] = JSON.parse(identity);
      rows.set(identity, { identity, endpoint, sessionId, prepared: entry.prepared,
        raw: undefined, valid: true, possiblySaved: entry.possiblySaved });
    }
    if (this.tabStorage) {
      try {
        const storage = this.tabStorage();
        for (const [identity, row] of rows) {
          if (row.possiblySaved) row.raw = storage.getItem(RECOVERY_PREFIX + identity);
        }
        // At most one page of saved owners is decoded. Invalid slots remain
        // inspectable/removable, and count toward admission just like originals.
        for (const key of this.storageKeys(storage).slice(0, MAX_PENDING_EXPERIMENT_OWNERS)) {
          const identity = key.slice(RECOVERY_PREFIX.length), raw = storage.getItem(key);
          if (raw === null) continue;
          let endpoint = "Invalid saved endpoint", sessionId = "unknown", prepared = null;
          try {
            if (identity.length > 4096) throw new Error("Oversized identity");
            const source = JSON.parse(identity);
            if (!Array.isArray(source) || source.length !== 2 || !admissionEndpoint(source[0])
                || JSON.stringify(source) !== identity) throw new Error("Invalid source");
            sessionId = exactIdentity(source[1], 128);
            endpoint = source[0];
            prepared = this.decode(raw, identity);
          } catch { /* Saved bytes are inspectable references, never authority. */ }
          rows.set(identity, { identity, endpoint, sessionId, prepared, raw,
            valid: prepared !== null, possiblySaved: true });
        }
      } catch (error) {
        this.inventoryWarning = "Recovery inventory could not be read completely. " + errorText(error);
      }
    }
    return [...rows.values()];
  }

  forgetReference(row) {
    const memory = this.pending.get(row.identity);
    const retained = memory && memory.prepared.body !== row.prepared?.body;
    if (row.possiblySaved) {
      try {
        const storage = this.tabStorage();
        const key = RECOVERY_PREFIX + row.identity;
        if (row.raw === undefined || storage.getItem(key) !== row.raw) {
          this.warning = "The selected reference changed or could not be read. Refresh recovery storage and review it again.";
          return false;
        }
        if (row.raw !== null) storage.removeItem(key);
      } catch {
        this.warning = "The selected reference could not be cleared. It remains retained; refresh recovery storage when available.";
        return false;
      }
    }
    if (retained) memory.possiblySaved = false;
    else this.pending.delete(row.identity);
    return true;
  }
}

function freeze(value) {
  if (value && typeof value === "object") {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}
const copy = (value) => freeze(structuredClone(value));

function completedVariants(status) {
  const variants = new Map();
  for (const run of status?.runs ?? []) {
    variants.set(run.variant_id, (variants.get(run.variant_id) ?? true) && run.state === "completed");
  }
  return new Set([...variants].filter(([, complete]) => complete).map(([id]) => id));
}

function requireDownloadActive(signal) {
  if (signal.aborted) throw new Error("Run download was cancelled; no file was exported");
}

async function verifiedRunFile(result, expected, signal) {
  requireDownloadActive(signal);
  if (!result || !(result.blob instanceof Blob) || result.blob.size !== expected.byte_size
      || result.filename !== expected.filename
      || Object.keys(expected).some((key) => result.metadata?.[key] !== expected[key])) {
    throw new Error("Downloaded file does not match the selected run's immutable inventory");
  }
  const bytes = new Uint8Array(await result.blob.arrayBuffer());
  requireDownloadActive(signal);
  if (!globalThis.crypto?.subtle) throw new Error("Verified downloads require Web Crypto on a secure connection");
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  requireDownloadActive(signal);
  const actual = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (actual !== expected.checksum_sha256) throw new Error("Downloaded run file failed SHA-256 verification");
  return bytes;
}

// Store original verified bytes without recompression or renaming. The bounded
// inventory fits classic ZIP; no ZIP64, host paths, or external archive dependency.
function runBundleZip(files) {
  const local = [], central = [];
  let offset = 0, centralBytes = 0;
  for (const { path, bytes } of files) {
    const name = new TextEncoder().encode(path);
    let crc = 0xffffffff;
    for (const byte of bytes) crc = (crc >>> 8) ^ ZIP_CRC_TABLE[(crc ^ byte) & 0xff];
    crc = (crc ^ 0xffffffff) >>> 0;
    const header = new Uint8Array(30), h = new DataView(header.buffer);
    h.setUint32(0, 0x04034b50, true);
    h.setUint16(4, 20, true);
    h.setUint16(6, 0x800, true);
    h.setUint16(12, 33, true); // 1980-01-01; the manifest retains scientific provenance.
    h.setUint32(14, crc, true);
    h.setUint32(18, bytes.length, true);
    h.setUint32(22, bytes.length, true);
    h.setUint16(26, name.length, true);
    const entry = new Uint8Array(46), c = new DataView(entry.buffer);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(8, 0x800, true);
    c.setUint16(14, 33, true);
    c.setUint32(16, crc, true);
    c.setUint32(20, bytes.length, true);
    c.setUint32(24, bytes.length, true);
    c.setUint16(28, name.length, true);
    c.setUint32(42, offset, true);
    local.push(header, name, bytes);
    central.push(entry, name);
    offset += header.length + name.length + bytes.length;
    centralBytes += entry.length + name.length;
  }
  const end = new Uint8Array(22), e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(8, files.length, true);
  e.setUint16(10, files.length, true);
  e.setUint32(12, centralBytes, true);
  e.setUint32(16, offset, true);
  return new Blob([...local, ...central, end], { type: "application/zip" });
}

function verifyBundleIndex(files, inventory) {
  const bytes = files.find((file) => file.path === "bundle_manifest.json")?.bytes;
  // Inspect only the portable artifact index. Preserve all original bytes;
  // full-width seeds inside the manifest are never interpreted or reserialized.
  const manifest = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  const expected = new Map(inventory.artifacts.filter((artifact) =>
    experimentRunArtifactPath(artifact, inventory) !== "bundle_manifest.json")
    .map((artifact) => [experimentRunArtifactPath(artifact, inventory), artifact]));
  if (manifest?.bundle_version !== "scriptbots.run-bundle.v1" || !Array.isArray(manifest.artifacts)
      || manifest.artifacts.length !== expected.size || manifest.digests?.max_tick !== inventory.run.total_ticks) {
    throw new Error("Run bundle manifest does not match the complete downloaded inventory");
  }
  for (const entry of manifest.artifacts) {
    const artifact = expected.get(entry?.relative_path);
    if (!artifact || entry.bytes_len !== artifact.byte_size || entry.blake3_hex !== artifact.checksum_blake3) {
      throw new Error("Run bundle manifest has a missing, replaced, or duplicated artifact");
    }
    expected.delete(entry.relative_path);
  }
}

/** One in-flight operation and one exact uncertain creation request per observed source. */
export class ExperimentController {
  constructor({ list, create, status, cancel, resume, retryFailed, compare, compareFamily, artifacts, download, onChange = () => {},
    id = interventionRequestId, now = () => performance.now(), tabStorage }) {
    this.services = { list, create, status, cancel, resume, retryFailed, compare, compareFamily, artifacts, download };
    this.onChange = onChange;
    this.id = id;
    this.now = now;
    this.admissions = new ExperimentAdmissions(tabStorage);
    this.enabled = false;
    this.source = null;
    this.generation = 0;
    this.operation = null;
    this.clear();
  }

  clear() {
    this.page = null;
    this.cursor = null;
    this.selected = null;
    this.creation = null;
    this.failedRetry = null;
    this.comparison = null;
    this.comparisonFamily = null;
    this.artifactRunId = null;
    this.runArtifacts = null;
    this.selectedArtifact = null;
    this.runPageIndex = 0;
    this.lastCatalogRead = -Infinity;
    this.lastStatusRead = -Infinity;
    this.recoveryReferences = Object.freeze([]);
    this.recoverySelection = null;
    this.recoveryEntries = new Map();
    this.notice = "Connect to a remote host to run independent matched-seed experiments.";
  }

  get busy() { return this.operation !== null; }
  get canOperate() { return this.enabled && this.source !== null && !this.busy; }
  get canSelect() { return this.canOperate && this.creation?.state !== "unconfirmed"; }
  get canLaunch() { return this.canSelect && !this.admissions.current && !this.admissions.blocked && !this.admissions.capacityReached; }
  get canRetry() { return this.canOperate && this.creation?.state === "unconfirmed"
    && !this.admissions.blocked && !this.admissions.capacityReached && this.creation.sessionId === this.source.sessionId; }
  get canForget() { return this.canOperate && (this.admissions.blocked || this.admissions.current !== null || this.creation?.state === "unconfirmed"); }
  get canRefreshRecovery() { return this.canOperate; }
  get canForgetRecovery() { return this.canRefreshRecovery && this.recoverySelection !== null; }
  get recoveryWarning() {
    if (!this.source) return "";
    return [this.admissions.warning, this.admissions.inventoryWarning, this.admissions.capacityReached
      ? "Recovery holds " + MAX_PENDING_EXPERIMENT_OWNERS + " unresolved experiment requests or cannot verify its capacity. Resolve or explicitly forget an older reference before creating another."
      : ""].filter(Boolean).join(" ");
  }
  get canCancel() { return this.canOperate && ACTIVE.has(this.selected?.status); }
  get canResume() { return this.canOperate && this.selected !== null && experimentCanResume(this.selected); }
  get canRetryFailed() { return this.canOperate
    && (!this.failedRetry || (this.failedRetry.refreshed
      && this.failedRetry.experimentId === this.selected?.experiment_id
      && this.failedRetry.generation === this.selected?.generation))
    && this.selected?.failed_runs > 0
    && ["stopped", "cancelled", "failed"].includes(this.selected.status); }
  get canCompare() { return this.canOperate && completedVariants(this.selected).size >= 2; }
  get comparisonVariants() { return [...new Set(this.selected?.runs.map((run) => run.variant_id) ?? [])]; }
  get canCompareFamily() { return this.canCompare && this.selected.status === "completed"
    && this.comparisonVariants.length <= EXPERIMENT_LIMITS.maxComparisonChallengers + 1; }
  get completedRuns() { return this.selected?.runs.filter((run) => run.state === "completed") ?? []; }
  get canReadArtifacts() { return this.canOperate && this.completedRuns.some((run) => run.run_id === this.artifactRunId); }
  get canDownloadBundle() { return this.canReadArtifacts && this.runArtifacts?.run.run_id === this.artifactRunId; }
  get canDownloadArtifact() { return this.canDownloadBundle && this.selectedArtifact !== null; }
  get totalRunPages() { return Math.max(1, Math.ceil((this.selected?.runs.length ?? 0) / EXPERIMENT_RUN_PAGE_SIZE)); }
  get visibleRuns() {
    const start = this.runPageIndex * EXPERIMENT_RUN_PAGE_SIZE;
    return this.selected?.runs.slice(start, start + EXPERIMENT_RUN_PAGE_SIZE) ?? [];
  }

  emit() { this.onChange(this); }

  invalidate() {
    this.generation += 1;
    this.operation?.abort.abort();
    if (this.creation?.state === "pending") {
      this.creation.state = "unconfirmed";
      this.notice = "Experiment admission is unconfirmed. Reconnect to this host and retry the unchanged request.";
    }
  }

  reset(message) {
    const uncertain = this.creation?.state === "pending" || this.creation?.state === "unconfirmed";
    this.invalidate();
    this.source = null;
    this.enabled = false;
    this.clear();
    if (message) this.notice = message;
    if (uncertain) this.notice += " An earlier request may still finish on its original host; inspect that host's retained experiments before starting another.";
    this.emit();
  }

  observe(frame, sourceToken) {
    const sessionId = exactIdentity(frame?.identity?.sessionId, 128);
    if (sourceToken === null || sourceToken === undefined) throw new Error("Experiments require an explicit remote source identity");
    if (!this.source || this.source.sessionId !== sessionId || this.source.token !== sourceToken) {
      const replaced = this.source !== null;
      this.invalidate();
      this.clear();
      this.source = { sessionId, token: sourceToken };
      if (replaced) this.notice = "The remote source changed. Prior experiments may still run on the previous host; its observations were cleared.";
      this.restoreRecovery();
      this.emit();
    }
    this.poll();
  }

  refreshRecoveryInventory() {
    const rows = this.admissions.references();
    this.recoveryEntries = new Map(rows.map((row, index) => ["experiment-reference-" + index, row]));
    this.recoveryReferences = copy([...this.recoveryEntries].map(([referenceId, row]) => ({
      referenceId, endpoint: typeof row.endpoint === "string" && row.endpoint.length <= 2048
        ? row.endpoint : "Memory-only endpoint (long address)",
      sessionId: row.sessionId, request: row.prepared?.request ?? null,
      valid: row.valid, possiblySaved: row.possiblySaved,
    })));
    // A refresh is a new observation, not approval to remove whichever row
    // happens to occupy a previously selected position.
    this.recoverySelection = null;
  }

  restoreRecovery() {
    const prepared = this.admissions.select(this.source);
    const settled = ["observed", "refused"].includes(this.creation?.state);
    if (prepared && (!settled || this.creation.prepared.body !== prepared.body)) {
      this.creation = { prepared, sessionId: this.source.sessionId, state: "unconfirmed" };
      this.notice = "An experiment request for this owner is unconfirmed. Retry the original request to observe its admission.";
    } else if (!prepared && this.creation?.state === "unconfirmed") {
      this.creation = null;
    }
    this.refreshRecoveryInventory();
  }

  refreshRecovery() {
    if (!this.canRefreshRecovery) return false;
    if (["observed", "refused"].includes(this.creation?.state)) {
      this.admissions.release(this.creation.prepared);
    }
    this.restoreRecovery();
    this.emit();
    return true;
  }

  selectRecovery(referenceId) {
    if (!this.canRefreshRecovery) return false;
    this.recoverySelection = this.recoveryReferences.find((row) => row.referenceId === referenceId) ?? null;
    this.emit();
    return this.recoverySelection !== null;
  }

  forgetRecovery() {
    if (!this.canForgetRecovery) return false;
    const row = this.recoveryEntries.get(this.recoverySelection.referenceId);
    if (!row || !this.admissions.forgetReference(row)) { this.emit(); return false; }
    this.restoreRecovery();
    this.notice = "The selected retry reference was forgotten. This does not cancel or establish the outcome of any server work; inspect the original host's catalog.";
    this.emit();
    return true;
  }

  setEnabled(value) {
    const enabled = Boolean(value);
    if (enabled === this.enabled) return;
    this.enabled = enabled;
    if (!enabled) this.invalidate();
    this.emit();
    if (enabled) this.poll();
  }

  async run(kind, action, accept, failure) {
    if (!this.canOperate) return null;
    const operation = { kind, abort: new AbortController(), generation: this.generation };
    this.operation = operation;
    this.emit();
    try {
      const value = await action(operation.abort.signal);
      if (operation.generation !== this.generation || !this.enabled) return null;
      return accept(value) ?? true;
    } catch (error) {
      if (operation.generation === this.generation && this.enabled) {
        const label = failure?.(error) ?? kind;
        this.notice = label + ": " + errorText(error);
      }
      return null;
    } finally {
      if (this.operation === operation) this.operation = null;
      this.emit();
    }
  }

  poll() {
    if (!this.canOperate) return;
    if (this.selected && ACTIVE.has(this.selected.status)) {
      if (this.now() - this.lastStatusRead >= POLL_MS) void this.refreshStatus();
    } else if (!this.page && this.now() - this.lastCatalogRead >= POLL_MS) {
      void this.refreshCatalog();
    }
  }

  refreshCatalog(force = false) {
    if (!this.canOperate || (!force && this.now() - this.lastCatalogRead < POLL_MS)) return Promise.resolve(null);
    this.lastCatalogRead = this.now();
    const request = { sessionId: this.source.sessionId, cursor: this.cursor, limit: EXPERIMENT_PAGE_SIZE };
    return this.run("Experiment catalog unavailable", (signal) => this.services.list(request, signal), (page) => {
      this.page = copy(validateExperimentCatalog(page, { cursor: request.cursor, limit: request.limit }));
      // A summary cannot replace the verified per-run observation or its plan identity.
    });
  }

  firstPage() {
    if (!this.canOperate) return Promise.resolve(null);
    this.cursor = null;
    this.page = null;
    return this.refreshCatalog(true);
  }

  nextPage() {
    if (!this.canOperate || !this.page?.next_cursor) return Promise.resolve(null);
    this.cursor = this.page.next_cursor;
    this.page = null;
    return this.refreshCatalog(true);
  }

  open(experimentId) {
    if (!this.canSelect) return Promise.resolve(null);
    const known = this.page?.items.find((row) => row.experiment_id === experimentId);
    if (!known && this.selected?.experiment_id !== experimentId) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, experimentId };
    return this.run("Retained experiment unavailable", (signal) => this.services.status(request, signal), (value) => {
      this.acceptStatus(value, experimentId);
      this.runPageIndex = 0;
    });
  }

  launch(input) {
    if (!this.canLaunch) return Promise.resolve(null);
    try {
      // Inputs are captured once before admission. Form edits cannot affect retry bytes.
      const prepared = prepareExperimentRequest({ ...input, idempotency_key: this.id() });
      this.creation = { prepared, sessionId: this.source.sessionId, state: "ready" };
    } catch (error) {
      this.notice = "Experiment request refused before submission: " + errorText(error);
      this.emit();
      return Promise.resolve(null);
    }
    this.comparison = null;
    this.comparisonFamily = null;
    return this.submitCreation();
  }

  retryLaunch() {
    if (!this.canRetry) return Promise.resolve(null);
    return this.submitCreation();
  }

  forgetLaunch() {
    if (!this.canForget) return;
    if (this.admissions.release(this.creation?.prepared, true)) {
      const original = this.admissions.current;
      this.creation = original ? { prepared: original, sessionId: this.source.sessionId, state: "unconfirmed" } : null;
      this.notice = original
        ? "The stored conflict was forgotten. A different original experiment request remains retained; resolve it before starting another."
        : "Experiment request forgotten in this tab. This does not cancel server work; check the host catalog for any batch it admitted.";
      this.refreshRecoveryInventory();
    }
    this.emit();
  }

  submitCreation() {
    if (!this.canOperate || !this.creation) return Promise.resolve(null);
    const creation = this.creation;
    if (!this.admissions.retain(creation.prepared)) {
      const original = this.admissions.read();
      this.creation = original ? { prepared: original, sessionId: creation.sessionId, state: "unconfirmed" } : null;
      this.notice = "A different or invalid experiment reference was found before submission. The new request was not sent.";
      this.emit();
      return Promise.resolve(null);
    }
    const priorUncertainty = creation.state === "unconfirmed";
    const request = copy({ sessionId: creation.sessionId, request: creation.prepared.request, body: creation.prepared.body });
    creation.state = "pending";
    this.refreshRecoveryInventory();
    this.notice = "Submitting fresh matched-seed worlds; awaiting an experiment receipt.";
    return this.run("Experiment admission unconfirmed; retry the unchanged request",
      (signal) => this.services.create(request, signal), (value) => {
        const checked = validateExperimentStatus(value, { request: creation.prepared.request });
        this.acceptStatus(checked, checked.experiment_id, creation.prepared.request);
        creation.state = "observed";
        creation.experimentId = checked.experiment_id;
        this.admissions.release(creation.prepared);
        this.refreshRecoveryInventory();
        this.page = null;
        this.cursor = null;
        this.runPageIndex = 0;
      }, (error) => {
        creation.state = !priorUncertainty && error?.admission === "not_admitted" ? "refused" : "unconfirmed";
        if (creation.state === "refused") this.admissions.release(creation.prepared);
        this.refreshRecoveryInventory();
        return creation.state === "refused" ? "Experiment refused; correct the inputs before submitting again"
          : "Experiment admission unconfirmed; retry the unchanged request";
      });
  }

  acceptStatus(value, experimentId, request) {
    const previous = this.selected?.experiment_id === experimentId ? this.selected : null;
    const capturedRequest = request ?? (this.creation?.state === "observed"
      && this.creation.experimentId === experimentId ? this.creation.prepared.request : undefined);
    const checked = validateExperimentStatus(value, { experimentId, request: capturedRequest,
      planDigest: previous?.plan_digest, minimumGeneration: previous?.generation, previousStatus: previous,
      retryGeneration: this.failedRetry?.experimentId === experimentId ? this.failedRetry.generation : undefined });
    if (this.comparison && (this.comparison.experiment_id !== checked.experiment_id
        || this.comparison.plan_digest !== checked.plan_digest || this.comparison.status_generation !== checked.generation)) {
      this.comparison = null;
    }
    if (this.comparisonFamily && (this.comparisonFamily.experiment_id !== checked.experiment_id
        || this.comparisonFamily.plan_digest !== checked.plan_digest || this.comparisonFamily.status_generation !== checked.generation)) {
      this.comparisonFamily = null;
    }
    this.selected = copy(checked);
    if (!previous || !this.completedRuns.some((run) => run.run_id === this.artifactRunId)) {
      this.artifactRunId = this.completedRuns[0]?.run_id ?? null;
      this.runArtifacts = null;
      this.selectedArtifact = null;
    }
    if (this.failedRetry) {
      if (checked.experiment_id !== this.failedRetry.experimentId
          || checked.generation > this.failedRetry.generation) this.failedRetry = null;
      // A lost POST may still be validating when this read sees the old status.
      // Preserve its authority for a later observation; only an explicit reissue
      // of this same generation is now allowed.
      else if (checked.generation === this.failedRetry.generation) this.failedRetry.refreshed = true;
    }
    this.runPageIndex = Math.min(this.runPageIndex, this.totalRunPages - 1);
    this.lastStatusRead = this.now();
    this.notice = checked.status === "completed"
      ? "All experiment runs completed. Choose two variants and an endpoint to request a verified comparison."
      : checked.status === "failed" ? "Experiment reported a failure: " + (checked.error_reason || "inspect its run records") + ". Completed runs remain visible."
        : checked.status === "cancelled" || checked.status === "stopped"
          ? "Experiment stopped. Retained progress is visible; resume explicitly to continue unfinished runs."
          : checked.status === "cancelling" ? "Cancellation requested; waiting for workers to stop at their saved boundaries."
            : "Experiment admitted. Its independent worlds run on the host without stepping the displayed world.";
    return this.selected;
  }

  refreshStatus(force = false) {
    if (!this.canOperate || !this.selected || (!force && this.now() - this.lastStatusRead < POLL_MS)) return Promise.resolve(null);
    this.lastStatusRead = this.now();
    const request = { sessionId: this.source.sessionId, experimentId: this.selected.experiment_id };
    return this.run("Experiment status unavailable", (signal) => this.services.status(request, signal),
      (value) => this.acceptStatus(value, request.experimentId));
  }

  cancel() {
    if (!this.canCancel) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, experimentId: this.selected.experiment_id };
    this.notice = "Requesting cancellation; displayed progress is the last observed state.";
    return this.run("Cancellation outcome unconfirmed; refresh status before retrying",
      (signal) => this.services.cancel(request, signal), (value) => this.acceptStatus(value, request.experimentId));
  }

  resume() {
    if (!this.canResume) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, experimentId: this.selected.experiment_id };
    this.notice = "Requesting continuation of this experiment's unfinished runs.";
    return this.run("Resume outcome unconfirmed; refresh status before retrying",
      (signal) => this.services.resume(request, signal), (value) => this.acceptStatus(value, request.experimentId));
  }

  retryFailed() {
    if (!this.canRetryFailed) return Promise.resolve(null);
    const request = { sessionId: this.source.sessionId, experimentId: this.selected.experiment_id,
      expectedGeneration: this.selected.generation };
    // Keep this authority after a lost response so an explicit status refresh
    // can observe the retry, without silently starting another failed attempt.
    this.failedRetry = { experimentId: request.experimentId, generation: request.expectedGeneration, refreshed: false };
    this.notice = "Verifying saved continuations and preserving the failed attempt before retrying.";
    return this.run("Failed-run retry outcome unconfirmed; refresh status before trying again",
      (signal) => this.services.retryFailed(request, signal), (value) => {
        if (!Number.isSafeInteger(value?.generation) || value.generation <= request.expectedGeneration) {
          throw new Error("The host did not observe a newer retry generation");
        }
        return this.acceptStatus(value, request.experimentId);
      });
  }

  compare({ baselineVariant, challengerVariant, metric }) {
    if (!this.canCompare) return Promise.resolve(null);
    const status = this.selected;
    const complete = completedVariants(status);
    if (baselineVariant === challengerVariant || !complete.has(baselineVariant) || !complete.has(challengerVariant)) {
      this.notice = "Choose two distinct variants with every declared seed completed.";
      this.emit();
      return Promise.resolve(null);
    }
    const request = { sessionId: this.source.sessionId, experimentId: status.experiment_id,
      baseline_variant: baselineVariant, challenger_variant: challengerVariant, metric };
    this.comparison = null;
    this.notice = "The host is verifying endpoint evidence and comparing independent matched seeds.";
    return this.run("Comparison unavailable", (signal) => this.services.compare(request, signal), (value) => {
      this.comparison = copy(validateExperimentComparison(value, { status, baselineVariant, challengerVariant, metric }));
      this.notice = this.comparison.descriptive_only
        ? "One matched seed: descriptive difference only. No confidence interval or significance conclusion is available."
        : "Verified endpoint comparison loaded. A larger endpoint is not automatically better fitness.";
      return this.comparison;
    });
  }

  clearComparison() { this.comparison = null; this.emit(); }

  compareFamily({ baselineVariant, metrics }) {
    if (!this.canCompareFamily) return Promise.resolve(null);
    const status = this.selected;
    let spec;
    try {
      if (!this.comparisonVariants.includes(baselineVariant)) throw new Error("Choose a baseline from this completed experiment.");
      spec = prepareExperimentComparisonFamilyRequest({ baseline_variant: baselineVariant,
        challenger_variants: this.comparisonVariants.filter((id) => id !== baselineVariant), metrics });
    } catch (error) {
      this.notice = "Experiment comparison refused before submission: " + errorText(error);
      this.emit();
      return Promise.resolve(null);
    }
    const request = copy({ sessionId: this.source.sessionId, experimentId: status.experiment_id, ...spec });
    this.notice = "The host is verifying every selected endpoint and analyzing one complete comparison family. Any earlier report remains the last observed result.";
    return this.run("Experiment family comparison unavailable", (signal) => this.services.compareFamily(request, signal), (value) => {
      this.comparisonFamily = validateExperimentComparisonFamily(value, { status,
        baselineVariant: spec.baseline_variant, challengerVariants: spec.challenger_variants, metrics: spec.metrics });
      this.notice = this.comparisonFamily.inference === null
        ? "Completed experiment report loaded. One matched seed supports descriptive differences only."
        : "Completed experiment report loaded. Every arm and endpoint shares one server-computed Benjamini–Hochberg correction family.";
      return this.comparisonFamily;
    });
  }

  selectArtifactRun(runId) {
    if (!this.canOperate || !this.completedRuns.some((run) => run.run_id === runId)) return false;
    if (this.artifactRunId !== runId) {
      this.artifactRunId = runId;
      this.runArtifacts = null;
      this.selectedArtifact = null;
    }
    this.emit();
    return true;
  }

  loadRunArtifacts() {
    if (!this.canReadArtifacts) return Promise.resolve(null);
    const status = this.selected;
    const request = copy({ sessionId: this.source.sessionId, experimentId: status.experiment_id, runId: this.artifactRunId });
    this.runArtifacts = null;
    this.selectedArtifact = null;
    this.notice = "Verifying the selected completed run and discovering its portable files.";
    return this.run("Completed run files unavailable", (signal) => this.services.artifacts(request, signal), (value) => {
      this.runArtifacts = copy(validateExperimentRunArtifacts(value, { status, runId: request.runId }));
      this.selectedArtifact = this.runArtifacts.artifacts.find((artifact) =>
        experimentRunArtifactPath(artifact, this.runArtifacts) === "bundle_manifest.json");
      this.notice = "The host verified this completed run. Choose an individual file or download the complete portable bundle.";
      return this.runArtifacts;
    });
  }

  selectArtifact(artifactId) {
    if (!this.canDownloadBundle) return false;
    const selected = this.runArtifacts.artifacts.find((artifact) => artifact.artifact_id === artifactId);
    if (!selected) return false;
    this.selectedArtifact = selected;
    this.emit();
    return true;
  }

  downloadSelectedArtifact() {
    if (!this.canDownloadArtifact) return Promise.resolve(null);
    const expected = this.selectedArtifact;
    const request = copy({ sessionId: this.source.sessionId, artifactId: expected.artifact_id,
      expected, maxBytes: EXPERIMENT_LIMITS.maxRunArtifactBytes });
    this.notice = "Downloading and checking the selected run file.";
    return this.run("Run file download unavailable", async (signal) => {
      const result = await this.services.download(request, signal);
      await verifiedRunFile(result, expected, signal);
      return { blob: result.blob, filename: expected.filename };
    }, (result) => {
      this.notice = "Verified run file is ready to save. Your browser manages the final file save.";
      return result;
    });
  }

  downloadRunBundle() {
    if (!this.canDownloadBundle) return Promise.resolve(null);
    const inventory = this.runArtifacts;
    const sessionId = this.source.sessionId;
    this.notice = "Downloading and checking every file before preparing the portable run bundle.";
    return this.run("Run bundle download unavailable", async (signal) => {
      const files = [];
      for (const expected of inventory.artifacts) {
        requireDownloadActive(signal);
        const request = copy({ sessionId, artifactId: expected.artifact_id, expected,
          maxBytes: EXPERIMENT_LIMITS.maxRunArtifactBytes });
        const result = await this.services.download(request, signal);
        const bytes = await verifiedRunFile(result, expected, signal);
        files.push({ path: experimentRunArtifactPath(expected, inventory), bytes });
      }
      requireDownloadActive(signal);
      verifyBundleIndex(files, inventory);
      return { blob: runBundleZip(files), filename: inventory.run.run_id + ".zip" };
    }, (result) => {
      this.notice = "Complete verified run bundle is ready to save. Extract the ZIP to preserve its manifest and relative paths.";
      return result;
    });
  }

  previousRuns() {
    if (this.runPageIndex > 0) { this.runPageIndex -= 1; this.emit(); }
  }

  nextRuns() {
    if (this.runPageIndex + 1 < this.totalRunPages) { this.runPageIndex += 1; this.emit(); }
  }
}
