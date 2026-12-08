import { makeInterventionRequest, validateInterventionAction, validateInterventionReceipt } from "./interventions.js";
import { exactIdentity } from "./inspector.js";

export const MAX_STUDY_TICKS = 512;
export const MAX_STUDY_INTERVENTIONS = 16;
const MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024;
const FILE_SCHEMA = "scriptbots.local-paired-study-file.v2";
const FILE_MAGIC = new TextEncoder().encode("SBSTUDY2");
const FILE_HEADER_BYTES = 44;
const MAX_METADATA_BYTES = 8192;
const MAX_SAMPLE_INTERVALS = 32;
export const MAX_LOCAL_STUDY_FILE_BYTES = FILE_HEADER_BYTES + MAX_METADATA_BYTES + MAX_CHECKPOINT_BYTES;
const revisions = ["sessionId", "tick", "scientificRevision", "configRevision", "controlRevision"];
const sourceFields = [...revisions, "publicationRevision", "epoch"];
const metricFields = ["population", "averageEnergy", "averageHealth"];
// WorldDigestV1.7 components from the Rust owner. A different digest schema can
// still supply an aggregate, but its component layout needs its own decoder.
const digestLanes = {
  agents: "agents", brains: "brains", food: "food", terrain: "terrain", hydrology: "hydrology",
  counters: "counters", brain_registry: "brain registry", config: "configuration", effects: "active effects",
  derived_transition: "derived transition state", origins: "ancestry origins",
};
const rngDomains = ["environment", "food", "population", "lineage", "mutation", "crossover"];
const digestHash = value => typeof value === "string" && /^[0-9a-f]{16}$/.test(value);

function shape(value, keys) {
  if (!value || typeof value !== "object" || Array.isArray(value)
      || Object.keys(value).length !== keys.length || keys.some(key => !Object.hasOwn(value, key))) {
    throw new Error("The study contains missing or unsupported fields");
  }
}

function freeze(value) {
  if (value && typeof value === "object") {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value && typeof value === "object") {
    return "{" + Object.keys(value).sort().map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}";
  }
  return JSON.stringify(value);
}

/** Keep the submitted order, including ties; silently sorting would change the treatment. */
export function validateLocalStudySchedule(schedule, ticks) {
  if (!Number.isSafeInteger(ticks) || ticks < 1 || ticks > MAX_STUDY_TICKS) {
    throw new Error(`Choose a study horizon of 1 to ${MAX_STUDY_TICKS} ticks`);
  }
  if (!Array.isArray(schedule) || schedule.length < 1 || schedule.length > MAX_STUDY_INTERVENTIONS) {
    throw new Error(`Choose between 1 and ${MAX_STUDY_INTERVENTIONS} scheduled interventions`);
  }
  let previous = 0;
  for (const entry of schedule) {
    shape(entry, ["delayTicks", "action"]);
    if (!Number.isSafeInteger(entry.delayTicks) || entry.delayTicks < 0 || entry.delayTicks >= ticks) {
      throw new Error("Each intervention delay must be a whole number from zero to one less than the study horizon");
    }
    if (entry.delayTicks < previous) throw new Error("Schedule interventions in nondecreasing delay order; entries at the same tick run in their listed order");
    validateInterventionAction(entry.action);
    previous = entry.delayTicks;
  }
  return freeze(structuredClone(schedule));
}

function plan({ source, ticks, schedule }) {
  const checked = validateLocalStudySchedule(schedule, ticks);
  shape(source, sourceFields);
  for (const key of sourceFields) exactIdentity(source[key], key === "sessionId" ? 128 : 64);
  if (BigInt(source.tick) + BigInt(ticks) > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("Study would exceed the exact browser tick range");
  }
  epochAtTick(source, BigInt(source.tick) + BigInt(ticks));
  return freeze(structuredClone({ source, ticks, schedule: checked }));
}

function checkpointLimit(codecLimit) {
  if (!Number.isSafeInteger(codecLimit) || codecLimit <= 0) throw new Error("The study checkpoint limit is invalid");
  return Math.min(codecLimit, MAX_CHECKPOINT_BYTES);
}

/** Shared capture, file and worker admission. Metadata is detached before any asynchronous work. */
export function validateLocalStudyJob(job, codecLimit = MAX_CHECKPOINT_BYTES) {
  shape(job, ["bytes", "source", "ticks", "schedule"]);
  const limit = checkpointLimit(codecLimit);
  if (!(job.bytes instanceof Uint8Array) || !job.bytes.byteLength || job.bytes.byteLength > limit) {
    throw new Error("The study needs a valid local continuation of at most 64 MiB");
  }
  return { ...plan(job), bytes: job.bytes };
}

function active(signal) {
  if (signal?.aborted) throw new Error("Study file operation was cancelled");
}

async function sha256(bytes, signal) {
  active(signal);
  if (!globalThis.crypto?.subtle) throw new Error("Portable study files require Web Crypto on a secure connection");
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  active(signal);
  return digest;
}

const hex = bytes => Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");

/** The metadata hash binds the entire canonical plan, including the checkpoint's SHA-256.
 * Original checkpoint bytes are embedded unchanged; this is integrity, not a replay attestation.
 */
export async function createLocalStudyFile(input, codecLimit, { signal } = {}) {
  active(signal);
  const job = validateLocalStudyJob(input, codecLimit);
  // Snapshot the exact view before the first await, including nonzero byte offsets.
  const payload = new Blob([job.bytes]);
  const bytes = new Uint8Array(await payload.arrayBuffer());
  const checkpoint = freeze({ bytes: bytes.length, sha256: hex(await sha256(bytes, signal)) });
  const metadata = new TextEncoder().encode(canonical({ schema: FILE_SCHEMA,
    source: job.source, ticks: job.ticks, schedule: job.schedule, checkpoint }));
  if (metadata.length > MAX_METADATA_BYTES) throw new Error("Study metadata exceeds the file limit");
  const header = new Uint8Array(FILE_HEADER_BYTES);
  header.set(FILE_MAGIC);
  new DataView(header.buffer).setUint32(8, metadata.length, true);
  header.set(await sha256(metadata, signal), 12);
  return { job: { ...job, bytes }, checkpoint,
    file: new Blob([header, metadata, payload], { type: "application/octet-stream" }) };
}

/** Verify bounded sections before allocating checkpoint bytes or invoking any owner decoder. */
export async function readLocalStudyFile(file, codecLimit, { signal } = {}) {
  active(signal);
  const limit = checkpointLimit(codecLimit);
  if (!(file instanceof Blob) || file.size <= FILE_HEADER_BYTES
      || file.size > FILE_HEADER_BYTES + MAX_METADATA_BYTES + limit) {
    throw new Error("Study file is empty or exceeds the bounded continuation size");
  }
  const header = new Uint8Array(await file.slice(0, FILE_HEADER_BYTES).arrayBuffer());
  active(signal);
  if (FILE_MAGIC.some((byte, index) => header[index] !== byte)) throw new Error("Unsupported study file version");
  const length = new DataView(header.buffer, header.byteOffset, header.byteLength).getUint32(8, true);
  if (length < 1 || length > MAX_METADATA_BYTES || FILE_HEADER_BYTES + length >= file.size) {
    throw new Error("Study file has an invalid metadata length");
  }
  const metadata = new Uint8Array(await file.slice(FILE_HEADER_BYTES, FILE_HEADER_BYTES + length).arrayBuffer());
  if (hex(await sha256(metadata, signal)) !== hex(header.subarray(12))) throw new Error("Study metadata checksum does not match");
  let text, decoded;
  try {
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(metadata);
    decoded = JSON.parse(text);
  } catch (_) { throw new Error("Study metadata is not valid UTF-8 JSON"); }
  shape(decoded, ["schema", "source", "ticks", "schedule", "checkpoint"]);
  if (decoded.schema !== FILE_SCHEMA) throw new Error("Unsupported study metadata schema");
  const expected = plan(decoded);
  shape(decoded.checkpoint, ["bytes", "sha256"]);
  const checkpoint = decoded.checkpoint;
  if (!Number.isSafeInteger(checkpoint.bytes) || checkpoint.bytes < 1 || checkpoint.bytes > limit
      || typeof checkpoint.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(checkpoint.sha256)
      || file.size !== FILE_HEADER_BYTES + length + checkpoint.bytes) {
    throw new Error("Study checkpoint size or checksum declaration is invalid");
  }
  // This also refuses duplicate fields, alternate number spellings and hidden extra syntax.
  if (canonical({ schema: FILE_SCHEMA, ...expected, checkpoint }) !== text) {
    throw new Error("Study metadata is not canonical or contains duplicate fields");
  }
  active(signal);
  const bytes = new Uint8Array(await file.slice(FILE_HEADER_BYTES + length).arrayBuffer());
  if (hex(await sha256(bytes, signal)) !== checkpoint.sha256) throw new Error("Study checkpoint checksum does not match");
  return { job: validateLocalStudyJob({ ...expected, bytes }, limit), checkpoint: freeze(checkpoint), file };
}

function observation(owner) {
  const frame = owner.frame();
  const status = owner.ownerStatus();
  if (!frame.playback?.paused || status.health !== "healthy" || status.lifecycle !== "running"
      || revisions.some(key => status.identity?.[key] !== frame.identity[key])) {
    throw new Error("The study requires a healthy owner at an observed paused boundary");
  }
  const { tick, summary } = frame.snapshot;
  if (!Number.isSafeInteger(tick) || tick < 0 || String(tick) !== frame.identity.tick
      || !Number.isSafeInteger(summary.agentCount) || summary.agentCount < 0
      || !Number.isFinite(summary.averageEnergy) || !Number.isFinite(summary.averageHealth)) {
    throw new Error("The owner returned an inexact tick or invalid scientific summary");
  }
  return frame;
}

function metrics(frame) {
  const { agentCount, averageEnergy, averageHealth } = frame.snapshot.summary;
  return { population: agentCount, averageEnergy: agentCount ? averageEnergy : null,
    averageHealth: agentCount ? averageHealth : null };
}

// Hash the terminal world once per isolated arm. A refused observation must
// leave the completed study available, with the digest failure visible.
function terminalDigest(owner, tick) {
  if (typeof owner.scientificDigest !== "function") return undefined;
  let observation;
  try { observation = owner.scientificDigest(); }
  catch (error) {
    return { status: "unavailable", reason: String(error?.message ?? error).slice(0, 256) || "Digest unavailable" };
  }
  if (String(observation.tick) !== tick) throw new Error("Scientific digest came from another tick");
  const digest = { status: "observed", tick, schema: observation.schema, algorithm: observation.algorithm,
    overall: observation.overall, evaluatorStateCovered: observation.evaluator_state_covered,
    factoryStateCovered: observation.factory_state_covered };
  if (observation.schema === "scriptbots.world-digest.v1.7") {
    if (observation.codec_version !== 7 || observation.agent_identity !== "AgentUid") {
      throw new Error("Unsupported scientific digest component identity");
    }
    digest.components = {
      ...Object.fromEntries(Object.keys(digestLanes).map(key => [key, observation[key]])),
      // Wasm represents Option::None as undefined. Keep absence explicit in JSON.
      hydrology: observation.hydrology ?? null,
      rng: observation.rng,
      uncovered_families: observation.uncovered_families,
      uncovered_factory_families: observation.uncovered_factory_families,
    };
  }
  validateTerminalDigest(digest, tick, Boolean(digest.components));
  return digest;
}

function validateTerminalDigest(digest, tick, withComponents) {
  if (digest?.status === "unavailable") {
    shape(digest, ["status", "reason"]);
    if (typeof digest.reason !== "string" || !digest.reason.length || digest.reason.length > 256) {
      throw new Error("Invalid terminal digest diagnostic");
    }
    return;
  }
  shape(digest, ["status", "tick", "schema", "algorithm", "overall", "evaluatorStateCovered", "factoryStateCovered",
    ...(withComponents ? ["components"] : [])]);
  if (digest.status !== "observed" || digest.tick !== tick || typeof digest.schema !== "string"
      || !/^scriptbots\.world-digest\.v1\.\d{1,3}$/.test(digest.schema)
      || digest.algorithm !== "fnv1a64-v0" || !digestHash(digest.overall)
      || typeof digest.evaluatorStateCovered !== "boolean" || typeof digest.factoryStateCovered !== "boolean") {
    throw new Error("Invalid terminal scientific digest");
  }
  if (!withComponents) return;
  const parts = digest.components;
  shape(parts, [...Object.keys(digestLanes), "rng", "uncovered_families", "uncovered_factory_families"]);
  shape(parts.rng, ["overall", "domains"]);
  shape(parts.rng.domains, rngDomains);
  const validCoverage = (families, covered) => Array.isArray(families) && (families.length === 0) === covered
    && families.every(name => typeof name === "string" && name.length > 0)
    && new Set(families).size === families.length;
  if (digest.schema !== "scriptbots.world-digest.v1.7"
      || Object.keys(digestLanes).some(key => !(key === "hydrology" && parts[key] === null) && !digestHash(parts[key]))
      || !digestHash(parts.rng.overall) || rngDomains.some(key => !digestHash(parts.rng.domains[key]))
      || !validCoverage(parts.uncovered_families, digest.evaluatorStateCovered)
      || !validCoverage(parts.uncovered_factory_families, digest.factoryStateCovered)) {
    throw new Error("Invalid terminal scientific digest components");
  }
}

function sameCut(frame, source) {
  return frame.snapshot.epoch === source.epoch && revisions.every(key => frame.identity[key] === source[key]);
}

/** Capture once, before dispatch. Capturing can settle a deferred journal receipt. */
export function captureLocalStudy(owner, schedule, ticks, codecLimit) {
  const selected = validateLocalStudySchedule(schedule, ticks);
  const before = observation(owner);
  if (!Number.isSafeInteger(before.snapshot.tick + ticks)) throw new Error("Study would exceed the exact browser tick range");
  const source = { ...before.identity, epoch: before.snapshot.epoch };
  const bytes = owner.checkpoint();
  if (!(bytes instanceof Uint8Array) || !bytes.length || !Number.isSafeInteger(codecLimit)
      || bytes.length > Math.min(codecLimit, MAX_CHECKPOINT_BYTES)) {
    throw new Error("The study needs a valid local continuation of at most 64 MiB");
  }
  const captured = observation(owner);
  if (!sameCut(captured, source)) throw new Error("The scientific source changed during capture");
  return validateLocalStudyJob({ bytes, source: { ...captured.identity, epoch: captured.snapshot.epoch }, ticks, schedule: selected }, codecLimit);
}

function queueTreatment(owner, frame, action) {
  const request = makeInterventionRequest(frame, action);
  const expected = { ...request, identity: frame.identity };
  let receipt = validateInterventionReceipt(owner.intervene(request), expected);
  // Both restored owners use a paused clock at its origin for the entire study.
  if (receipt.journalState === "pending" || receipt.applicationState === "admitted") {
    owner.drive(0);
    receipt = validateInterventionReceipt(owner.interventionStatus(receipt.commandId, request.sessionId), expected, receipt);
  }
  if (receipt.ownerError || receipt.applicationState !== "applied" || receipt.applicationBoundary.tick !== frame.identity.tick
      || !["committed_volatile", "durable"].includes(receipt.journalState)) {
    throw new Error("The treatment was not confirmed at its requested scientific tick");
  }
  return receipt;
}

function sampleOffsets(ticks, schedule) {
  const boundaries = [...new Set(schedule.map(entry => entry.delayTicks).filter(tick => tick > 0)), ticks];
  // Every split can add one interval. Reserve those slots before choosing the
  // uniform stride, so all exact intervention boundaries fit in 33 samples.
  const stride = Math.ceil(ticks / (MAX_SAMPLE_INTERVALS - boundaries.length + 1));
  const offsets = [0];
  let done = 0;
  for (const boundary of boundaries) {
    while (done < boundary) {
      done += Math.min(stride, boundary - done);
      offsets.push(done);
    }
  }
  return offsets;
}

// WorldState::advance_tick increments the epoch on completed ticks divisible by 10,000.
// Start from the captured epoch so restored cuts retain their original clock identity.
function epochAtTick(source, tick) {
  const ticksPerEpoch = 10_000n;
  const completedEpochs = BigInt(tick) / ticksPerEpoch - BigInt(source.tick) / ticksPerEpoch;
  return exactIdentity(String(BigInt(source.epoch) + completedEpochs));
}

function checkReceiptOrder(receipt, previous, source, delayTicks) {
  const checked = validateInterventionReceipt(receipt,
    { sessionId: source.sessionId, epoch: source.epoch, identity: source });
  const queueTick = (BigInt(source.tick) + BigInt(delayTicks)).toString();
  if (checked.ownerError || checked.applicationState !== "applied" || checked.applicationBoundary.tick !== queueTick
      || checked.source.tick !== queueTick || checked.source.epoch !== epochAtTick(source, queueTick) || checked.source.paused !== true
      || !["committed_volatile", "durable"].includes(checked.journalState)) {
    throw new Error("The treatment was not confirmed at its requested scientific tick");
  }
  if (BigInt(checked.applicationBoundary.controlRevision) <= BigInt(previous?.applicationBoundary.controlRevision ?? source.controlRevision)
      || ["scientificRevision", "configRevision"]
        .some(key => BigInt(checked.applicationBoundary[key]) < BigInt(previous?.applicationBoundary[key] ?? source[key]))
      || (previous && (checked.commandId === previous.commandId
        || BigInt(checked.admissionSequence) <= BigInt(previous.admissionSequence)
        || ["tick", "scientificRevision", "controlRevision", "configRevision", "publicationRevision"]
          .some(key => BigInt(checked.source[key]) < BigInt(previous.source[key]))))) {
    throw new Error("Treatment receipts do not preserve the scheduled command order");
  }
  return checked;
}

function* runStudyArm({ bytes, source, ticks, schedule }, name, restore, review) {
  const offsets = sampleOffsets(ticks, schedule);
  const owner = restore(bytes);
  try {
    const start = observation(owner);
    if (!sameCut(start, source)) throw new Error("Restored owner does not match the captured source");
    if (review?.offset === 0) review.capture(owner);
    const receipts = [];
    const samples = [{ tick: start.identity.tick, ...metrics(start) }];
    let end = start;
    let nextIntervention = 0;
    for (let index = 1; index < offsets.length; index += 1) {
      const done = offsets[index - 1];
      if (name === "treatment") {
        while (schedule[nextIntervention]?.delayTicks === done) {
          const entry = schedule[nextIntervention];
          // A preceding command at this same tick changes control authority.
          // Read it again before constructing the next request, without a tick.
          const boundary = observation(owner);
          if (boundary.identity.tick !== String(Number(source.tick) + done) || boundary.identity.sessionId !== source.sessionId
              || boundary.snapshot.epoch !== epochAtTick(source, boundary.identity.tick)) {
            throw new Error("The treatment owner left its requested scientific boundary");
          }
          const receipt = queueTreatment(owner, boundary, entry.action);
          checkReceiptOrder(receipt, receipts.at(-1), source, entry.delayTicks);
          if (receipts.some(previous => previous.commandId === receipt.commandId)) {
            throw new Error("Treatment receipts reused a command identity");
          }
          receipts.push(receipt);
          nextIntervention += 1;
        }
      }
      let current = done;
      while (current < offsets[index]) {
        const next = review ? Math.min(offsets[index], current + 8,
          review.offset > current ? review.offset : Infinity) : offsets[index];
        owner.tick(next - current);
        if (review?.offset === next) review.capture(owner);
        current = next;
        if (current < offsets[index]) yield { arm: name, done: current, total: ticks };
      }
      end = observation(owner);
      if (end.identity.sessionId !== source.sessionId || end.snapshot.epoch !== epochAtTick(source, end.identity.tick)
          || end.snapshot.tick !== start.snapshot.tick + offsets[index]) {
        throw new Error(`The ${name} arm did not reach its requested scientific tick`);
      }
      samples.push({ tick: end.identity.tick, ...metrics(end) });
      yield { arm: name, done: offsets[index], total: ticks };
    }
    const digest = terminalDigest(owner, end.identity.tick);
    return { start: metrics(start), end: metrics(end), finalTick: end.identity.tick, receipts, samples,
      ...(digest ? { terminalDigest: digest } : {}) };
  } finally {
    owner.free();
  }
}

/** Reconstruct a frame before inputs queued at its tick, then prove the full selected arm. */
export function* replayLocalStudyArm(input, expected, arm, targetTick, restore, project) {
  const job = validateLocalStudyJob(input);
  const result = validateLocalStudyResult(expected, job);
  if (!["control", "treatment"].includes(arm)) throw new Error("Choose a control or treatment arm.");
  const recorded = result[arm], proof = recorded.terminalDigest;
  if (proof?.status !== "observed" || !proof.evaluatorStateCovered || !proof.factoryStateCovered) {
    throw new Error("Arm review requires an observed terminal digest covering all evaluators and factories.");
  }
  if (typeof targetTick !== "string" || !/^(0|[1-9][0-9]{0,19})$/.test(targetTick)) throw new Error("Enter an exact study tick.");
  const offset = BigInt(targetTick) - BigInt(job.source.tick);
  if (offset < 0n || offset > BigInt(job.ticks)) throw new Error("Tick is outside the study's recorded interval.");
  let frame;
  const replayed = yield* runStudyArm(job, arm, restore, { offset: Number(offset), capture(owner) {
    frame = project(owner);
    if (frame.identity.tick !== targetTick) throw new Error("The independent study owner returned a different tick.");
  } });
  if (canonical(replayed.samples) !== canonical(recorded.samples)) {
    throw new Error("Replayed measurements differ from the recorded study arm.");
  }
  const digest = replayed.terminalDigest;
  if (digest?.status !== "observed" || Object.keys(proof).some(key =>
    digest[key] === undefined || canonical(digest[key]) !== canonical(proof[key]))) {
    throw new Error("Replayed terminal scientific digest differs from the recorded study arm.");
  }
  return frame;
}

/** Each yield is a completed observation. Closing the iterator releases the current owner. */
export function* localStudyProgress(input, restore) {
  const job = validateLocalStudyJob(input);
  const { source, ticks, schedule } = job;
  const control = yield* runStudyArm(job, "control", restore);
  const treatment = yield* runStudyArm(job, "treatment", restore);
  const keys = Object.keys(control.end);
  const queueTick = BigInt(source.tick) + BigInt(schedule[0].delayTicks);
  for (const [i, sample] of control.samples.entries()) {
    if (BigInt(sample.tick) > queueTick) break;
    if (keys.some(key => sample[key] !== treatment.samples[i][key])) {
      throw new Error("The two unchanged trajectories disagree before treatment");
    }
  }
  const difference = {};
  for (const key of keys) {
    difference[key] = treatment.end[key] === null || control.end[key] === null
      ? null : treatment.end[key] - control.end[key];
  }
  if (Boolean(control.terminalDigest) !== Boolean(treatment.terminalDigest)) {
    throw new Error("The study owners expose different scientific digest capabilities");
  }
  const components = control.terminalDigest?.components || treatment.terminalDigest?.components;
  const schema = components ? "scriptbots.local-paired-study.v4"
    : control.terminalDigest ? "scriptbots.local-paired-study.v3" : "scriptbots.local-paired-study.v2";
  return { schema, source, ticks, schedule, control, treatment, difference };
}

export function runLocalStudy(input, restore, onProgress = () => {}) {
  const study = localStudyProgress(input, restore);
  try {
    let step = study.next();
    while (!step.done) {
      const { arm, done, total } = step.value;
      onProgress(arm, done, total);
      step = study.next();
    }
    return step.value;
  } finally {
    study.return();
  }
}

/** Refuse a stale/malformed worker response before presenting it as the selected study. */
export function validateLocalStudyResult(result, expected) {
  shape(result, ["schema", "source", "ticks", "schedule", "control", "treatment", "difference"]);
  const selected = plan(expected);
  const withComponents = result.schema === "scriptbots.local-paired-study.v4";
  const hasDigest = withComponents || result.schema === "scriptbots.local-paired-study.v3";
  if ((!hasDigest && result.schema !== "scriptbots.local-paired-study.v2") || canonical(plan(result)) !== canonical(selected)) {
    throw new Error("Study result differs from the selected source or intervention");
  }
  const start = Number(selected.source.tick);
  const ticks = sampleOffsets(selected.ticks, selected.schedule).map(offset => start + offset);
  const validMetrics = value => {
    if (!Number.isSafeInteger(value.population) || value.population < 0
        || metricFields.slice(1).some(key => value.population === 0 ? value[key] !== null
          : typeof value[key] !== "number" || !Number.isFinite(value[key]))) throw new Error("Study result contains invalid measurements");
  };
  for (const name of ["control", "treatment"]) {
    const arm = result[name];
    shape(arm, ["start", "end", "finalTick", "receipts", "samples", ...(hasDigest ? ["terminalDigest"] : [])]);
    if (hasDigest) validateTerminalDigest(arm.terminalDigest, arm.finalTick, withComponents);
    for (const boundary of [arm.start, arm.end]) { shape(boundary, metricFields); validMetrics(boundary); }
    if (arm.finalTick !== String(start + selected.ticks) || !Array.isArray(arm.samples) || arm.samples.length !== ticks.length) {
      throw new Error("Study result does not contain the requested scientific horizon");
    }
    arm.samples.forEach((sample, index) => {
      shape(sample, ["tick", ...metricFields]);
      validMetrics(sample);
      if (sample.tick !== String(ticks[index])) throw new Error("Study observations do not match their scheduled ticks");
    });
    if (metricFields.some(key => arm.start[key] !== arm.samples[0][key] || arm.end[key] !== arm.samples.at(-1)[key])) {
      throw new Error("Study endpoint measurements disagree with the sampled series");
    }
  }
  if (!Array.isArray(result.control.receipts) || result.control.receipts.length !== 0) {
    throw new Error("Control arm unexpectedly received an intervention");
  }
  const receipts = result.treatment.receipts;
  if (!Array.isArray(receipts) || receipts.length !== selected.schedule.length) {
    throw new Error("The treatment is missing its complete scheduled receipts");
  }
  const identities = new Set();
  receipts.forEach((receipt, index) => {
    checkReceiptOrder(receipt, receipts[index - 1], selected.source, selected.schedule[index].delayTicks);
    if (identities.has(receipt.commandId)) throw new Error("Treatment receipts reused a command identity");
    identities.add(receipt.commandId);
  });
  const queueTick = BigInt(selected.source.tick) + BigInt(selected.schedule[0].delayTicks);
  for (const [index, sample] of result.control.samples.entries()) {
    if (BigInt(sample.tick) > queueTick) break;
    if (metricFields.some(key => sample[key] !== result.treatment.samples[index][key])) {
      throw new Error("Study comparison contains divergent pretreatment measurements");
    }
  }
  shape(result.difference, metricFields);
  for (const key of metricFields) {
    const left = result.control.end[key], right = result.treatment.end[key];
    const difference = left === null || right === null ? null : right - left;
    if (result.control.start[key] !== result.treatment.start[key] || result.difference[key] !== difference
        || (difference !== null && !Number.isFinite(difference))) throw new Error("Study comparison does not match its two independent arms");
  }
  return freeze(structuredClone(result));
}

/** Read a previous browser export only when its checkpoint and complete plan match. */
export async function readLocalStudyReference(file, expected, { signal } = {}) {
  active(signal);
  if (!(file instanceof Blob) || file.size === 0 || file.size > 512 * 1024) {
    throw new Error("Choose a study result JSON file of at most 512 KiB");
  }
  const bytes = await file.arrayBuffer();
  active(signal);
  let exported;
  try {
    exported = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch (_) { throw new Error("The study result is not valid UTF-8 JSON"); }
  if (!exported || typeof exported !== "object") throw new Error("The study result must be an exported observation");
  const { checkpoint, ...result } = exported;
  shape(checkpoint, ["bytes", "sha256"]);
  if (typeof checkpoint.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(checkpoint.sha256)
      || checkpoint.sha256 !== expected.checkpoint.sha256 || checkpoint.bytes !== expected.checkpoint.bytes) {
    throw new Error("The study result does not identify the selected checkpoint bytes");
  }
  return validateLocalStudyResult(result, expected);
}

/** Both results have already passed validation against the same verified file and plan. */
export function compareLocalStudySamples(reference, repeated) {
  let measurements = 0, differences = 0, first = null;
  for (let index = 0; index < reference.control.samples.length; index++) {
    for (const arm of ["control", "treatment"]) {
      const previous = reference[arm].samples[index], current = repeated[arm].samples[index];
      for (const metric of metricFields) {
        measurements++;
        if (previous[metric] === current[metric]) continue;
        differences++;
        if (!first) first = { tick: current.tick, arm, metric, expected: previous[metric], actual: current[metric] };
      }
    }
  }
  return { measurements, differences, first };
}

/** Describe the available endpoint evidence without implying coverage of opaque brain state. */
export function describeTerminalDigest(digest) {
  if (digest.status === "unavailable") return "Unavailable: " + digest.reason;
  const omissions = [];
  if (!digest.evaluatorStateCovered) omissions.push("evaluator state");
  if (!digest.factoryStateCovered) omissions.push("factory state");
  return digest.overall + (omissions.length ? " (excludes some " + omissions.join(" and ") + ")" : "");
}

/** Compare each arm with its own previous endpoint, independently of sampled means. */
export function compareTerminalDigest(previous, repeated) {
  if (previous?.status !== "observed" || repeated?.status !== "observed") return "unavailable";
  if (previous.schema !== repeated.schema || previous.algorithm !== repeated.algorithm
      || previous.tick !== repeated.tick) return "incomparable";
  const left = previous.components, right = repeated.components;
  const different = previous.overall !== repeated.overall || previous.evaluatorStateCovered !== repeated.evaluatorStateCovered
    || previous.factoryStateCovered !== repeated.factoryStateCovered;
  if (left && right) {
    const changes = Object.keys(digestLanes).filter(key => left[key] !== right[key]).map(key => digestLanes[key]);
    const domains = rngDomains.filter(key => left.rng.domains[key] !== right.rng.domains[key]);
    changes.push(...domains.map(key => "RNG " + key));
    if (!domains.length && left.rng.overall !== right.rng.overall) changes.push("RNG aggregate");
    const sameFamilies = (a, b) => {
      const names = new Set(a);
      return a.length === b.length && b.every(name => names.has(name));
    };
    if (!sameFamilies(left.uncovered_families, right.uncovered_families)) changes.push("evaluator coverage");
    if (!sameFamilies(left.uncovered_factory_families, right.uncovered_factory_families)) changes.push("factory coverage");
    if (changes.length) {
      const label = previous.overall === repeated.overall ? "component evidence differs despite matching overall hash" : "differs";
      return label + " (" + changes.join(", ") + ")";
    }
  }
  const missingComponents = Boolean(left) !== Boolean(right);
  if (different) return missingComponents ? "differs (component comparison unavailable)" : "differs";
  const limits = [];
  if (!previous.evaluatorStateCovered || !previous.factoryStateCovered) limits.push("partial brain coverage");
  if (missingComponents) limits.push("component comparison unavailable");
  return limits.length ? "matches (" + limits.join(", ") + ")" : "matches";
}
