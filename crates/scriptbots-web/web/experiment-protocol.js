// Browser boundaries for the existing matched-seed experiment owner. These
// checks validate observations; they never run science or recalculate inference.
import { validateLabArtifact } from "./checkpoint-lab.js";

export const EXPERIMENT_LIMITS = Object.freeze({
  maxVariants: 8,
  maxSeeds: 32,
  maxRuns: 256,
  maxConcurrency: 8,
  maxTicks: 10_000_000,
  maxRequestBytes: 64 * 1024,
  maxPlanBytes: 64 * 1024 + 1024,
  maxResponseBytes: 1024 * 1024,
  maxComparisonFamilyBytes: 256 * 1024,
  maxComparisonRequestBytes: 4096,
  maxComparisonChallengers: 7,
  maxStatusRuns: 4096,
  maxStatusVariants: 64,
  maxStatusSeeds: 128,
  maxCatalogRows: 100,
  maxCatalogExperiments: 1024,
  maxInterventions: 64,
  maxInterventionBytes: 4096,
  maxRunArtifactResponseBytes: 256 * 1024,
  maxRunArtifacts: 33,
  maxRunArtifactBytes: 16 * 1024 * 1024,
  maxRunDataBytes: 32 * 1024 * 1024,
  maxRunBundleBytes: 48 * 1024 * 1024,
});

export const EXPERIMENT_ENDPOINT_METRICS = Object.freeze([
  "alive_agents", "total_energy", "average_energy", "average_health",
  "mean_age", "max_age", "max_generation", "total_food",
]);

export const EXPERIMENT_PLAN_SCHEMA = "scriptbots.browser-experiment-plan.v1";

// A bounded authoring subset of core::KNOB_RANGES. These are ecological f32
// coefficients, never identity, recording, geometry or population-size controls.
// The connected owner's full configuration validation remains authoritative.
export const EXPERIMENT_SWEEP_PARAMETERS = Object.freeze([
  { path: "food_growth_rate", label: "Food regrowth", min: 0, max: 1, type: "f32" },
  { path: "food_decay_rate", label: "Food decay", min: 0, max: 1, type: "f32" },
  { path: "food_diffusion_rate", label: "Food diffusion", min: 0, max: 0.25, type: "f32" },
  { path: "food_intake_rate", label: "Food intake", min: 0, max: 1, type: "f32" },
  { path: "metabolism_drain", label: "Basal metabolism", min: 0, max: 1, type: "f32" },
  { path: "movement_drain", label: "Movement cost", min: 0, max: 1, type: "f32" },
  { path: "reproduction_energy_threshold", label: "Reproduction energy threshold", min: 0, max: 2, type: "f32" },
  { path: "reproduction_energy_cost", label: "Reproduction energy cost", min: 0, max: 2, type: "f32" },
  { path: "reproduction_attempt_chance", label: "Reproduction attempt probability", min: 0, max: 1, type: "f32" },
  { path: "spike_damage", label: "Spike damage", min: 0, max: 10, type: "f32" },
  { path: "temperature_discomfort_rate", label: "Temperature discomfort cost", min: 0, max: 10, type: "f32" },
].map(Object.freeze));

const MAX_JSON_NODES = 100_000;
const MAX_JSON_DEPTH = 24;
const U64_MAX = (1n << 64n) - 1n;
const DIGEST = /^[0-9a-f]{64}$/;
const WORLD_DIGEST = /^[0-9a-f]{16}$/;
const STATES = ["pending", "running", "cancelling", "cancelled", "stopped", "completed", "failed"];
const FAMILIES = Object.freeze({
  mlp: "mlp.baseline", "mlp.baseline": "mlp.baseline",
  dwraon: "dwraon.baseline", "dwraon.baseline": "dwraon.baseline",
  assembly: "assembly.experimental", "assembly.experimental": "assembly.experimental",
  neuro: "ml.neuroflow", neuroflow: "ml.neuroflow", "ml.neuroflow": "ml.neuroflow",
  ft: "ft", frankentorch: "ft",
});
const CANONICAL_FAMILIES = new Set(Object.values(FAMILIES));
const utf8 = new TextEncoder();

function refuse(message) { throw new Error("Experiment refused: " + message); }
function object(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    && [Object.prototype, null].includes(Object.getPrototypeOf(value));
}
function shape(value, required, optional = [], label = "record") {
  if (!object(value) || required.some((key) => !Object.hasOwn(value, key))
      || Object.keys(value).some((key) => !required.includes(key) && !optional.includes(key))) {
    refuse(label + " has missing or unsupported fields");
  }
}
function freeze(value) {
  if (value !== null && typeof value === "object") {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}
function text(value, label, maximum = 4096, allowEmpty = false) {
  if (typeof value !== "string" || (!allowEmpty && !value.trim())
      || value.length > maximum || utf8.encode(value).length > maximum) refuse(label + " is invalid or too long");
  return value;
}
function nullableText(value, label) { return value === null ? null : text(value, label); }
function integer(value, label, low = 0, high = Number.MAX_SAFE_INTEGER) {
  if (!Number.isSafeInteger(value) || value < low || value > high) refuse(label + " is not an exact bounded integer");
  return value;
}
function finite(value, label, low = -Infinity, high = Infinity) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < low || value > high) refuse(label + " is not a finite bounded number");
  return value;
}
function boolean(value, label) {
  if (typeof value !== "boolean") refuse(label + " is not a boolean");
  return value;
}
function digest(value, label) {
  if (typeof value !== "string" || !DIGEST.test(value)) refuse(label + " is not a canonical digest");
  return value;
}
function worldDigest(value, label) {
  if (typeof value !== "string" || !WORLD_DIGEST.test(value)) refuse(label + " is not a canonical scientific digest");
  return value;
}
function unsigned(value, label) {
  if (typeof value === "number") {
    integer(value, label);
    value = String(value);
  } else if (typeof value === "bigint") value = value.toString();
  if (typeof value !== "string" || !/^(0|[1-9][0-9]{0,19})$/.test(value)
      || BigInt(value) > U64_MAX) refuse(label + " is not an exact u64 decimal integer");
  return value;
}
function timestamp(value, label) {
  if (typeof value !== "string") refuse(label + " is not an epoch-seconds string");
  return unsigned(value, label);
}
function family(value) {
  if (typeof value !== "string" || !Object.hasOwn(FAMILIES, value)) refuse("unknown experiment brain family");
  return FAMILIES[value];
}
function canonicalFamily(value) {
  if (!CANONICAL_FAMILIES.has(value)) refuse("run does not name a canonical installed-family identity");
  return value;
}
export function validateExperimentIdentifier(value, label = "experiment identity", maximum = 128) {
  if (typeof value !== "string" || value.length > maximum
      || !/^[A-Za-z0-9_.-]+$/.test(value) || value === "." || value.includes("..")) refuse(label + " is invalid");
  return value;
}

// A reviver cannot undo JSON.parse's rounding of a full-width u64. This bounded
// reader retains only seed lanes as decimal strings and refuses unsafe integers
// elsewhere. Duplicate fields cannot replace identities before validation.
export function parseExperimentJson(source) {
  return parseBoundedExperimentJson(source);
}

// Portable plans have one exact seed lane: draft.seeds. A configuration field
// named seed or seeds remains ordinary authored JSON rather than wire identity.
// Network responses retain their existing protocol-wide seed-field convention.
function parseBoundedExperimentJson(source, portablePlan = false) {
  if (typeof source !== "string" || source.length > EXPERIMENT_LIMITS.maxResponseBytes
      || utf8.encode(source).length > EXPERIMENT_LIMITS.maxResponseBytes) refuse("response exceeds the 1 MiB browser bound");
  let position = 0, nodes = 0;
  const number = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
  const whitespace = () => {
    while (position < source.length && " \t\r\n".includes(source[position])) position += 1;
  };
  const quoted = () => {
    const start = position++;
    while (position < source.length) {
      const next = source[position++];
      if (next === "\\") { position += 1; continue; }
      if (next === '"') {
        try { return JSON.parse(source.slice(start, position)); }
        catch (_) { refuse("invalid JSON string"); }
      }
    }
    refuse("unterminated JSON string");
  };
  const read = (depth, isSeed = false, seedArray = false, planDraft = false) => {
    whitespace();
    if (++nodes > MAX_JSON_NODES || depth > MAX_JSON_DEPTH) refuse("JSON structure exceeds the browser bound");
    const next = source[position];
    if (isSeed && !(next === "0" || (next >= "1" && next <= "9"))) refuse("seed wire values must be unsigned JSON integers");
    if (next === '"') return quoted();
    if (next === "{") {
      position += 1;
      const result = Object.create(null);
      whitespace();
      if (source[position] === "}") { position += 1; return result; }
      for (;;) {
        whitespace();
        if (source[position] !== '"') refuse("invalid JSON object key");
        const key = quoted();
        if (["__proto__", "prototype", "constructor"].includes(key)) refuse("unsupported JSON object key");
        if (Object.hasOwn(result, key)) refuse("duplicate JSON field " + key.slice(0, 128));
        whitespace();
        if (source[position++] !== ":") refuse("missing JSON colon");
        result[key] = read(depth + 1, !portablePlan && (key === "seed" || key === "resampling_seed"),
          portablePlan ? planDraft && key === "seeds" : key === "matched_seeds" || key === "seeds",
          portablePlan && depth === 0 && key === "draft");
        whitespace();
        const separator = source[position++];
        if (separator === "}") return result;
        if (separator !== ",") refuse("invalid JSON object separator");
      }
    }
    if (next === "[") {
      position += 1;
      const result = [];
      whitespace();
      if (source[position] === "]") { position += 1; return result; }
      for (;;) {
        result.push(read(depth + 1, seedArray));
        whitespace();
        const separator = source[position++];
        if (separator === "]") return result;
        if (separator !== ",") refuse("invalid JSON array separator");
      }
    }
    for (const [token, value] of [["true", true], ["false", false], ["null", null]]) {
      if (source.startsWith(token, position)) { position += token.length; return value; }
    }
    number.lastIndex = position;
    const matched = number.exec(source);
    if (!matched) refuse("invalid JSON value");
    position = number.lastIndex;
    if (isSeed) return unsigned(matched[0], "seed");
    const value = Number(matched[0]);
    if (!Number.isFinite(value) || (Number.isInteger(value) && !Number.isSafeInteger(value))) refuse("nonfinite or inexact JSON number outside a seed field");
    return value;
  };
  const result = read(0);
  whitespace();
  if (position !== source.length) refuse("unexpected data after JSON");
  return result;
}

// Config semantics remain with the owner. The browser only admits bounded,
// finite JSON and preserves integer-vs-float values without unsafe coercions.
function configObject(value, label, numericOnly = false) {
  if (!object(value)) refuse(label + " must be an object");
  let nodes = 0;
  const visit = (entry, depth) => {
    if (++nodes > 2048 || depth > 12) refuse(label + " exceeds the configuration bound");
    if (typeof entry === "number") {
      finite(entry, label);
      if (Number.isInteger(entry) && !Number.isSafeInteger(entry)) refuse(label + " contains an inexact integer");
      return entry;
    }
    if (object(entry)) {
      const keys = Object.keys(entry).sort();
      if (numericOnly && !keys.length) refuse(label + " contains an empty numeric patch");
      const result = {};
      for (const key of keys) {
        if (!/^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$/.test(key)
            || key.length > 128 || key.split(".").some((part) => ["__proto__", "prototype", "constructor"].includes(part))) refuse(label + " contains an invalid config path");
        result[key] = visit(entry[key], depth + 1);
      }
      return result;
    }
    if (numericOnly) refuse(label + " may contain only numeric live patches");
    if (entry === null || typeof entry === "boolean") return entry;
    if (typeof entry === "string") return text(entry, label, 4096, true);
    if (Array.isArray(entry) && entry.length <= 256) return entry.map((item) => visit(item, depth + 1));
    refuse(label + " contains an unsupported JSON value");
  };
  const result = visit(value, 0);
  if (utf8.encode(JSON.stringify(result)).length > (numericOnly ? EXPERIMENT_LIMITS.maxInterventionBytes : 16 * 1024)) refuse(label + " exceeds its byte bound");
  return result;
}

// Prepare once, retain after uncertain admission, and retry these exact bytes.
export function prepareExperimentRequest(input) {
  shape(input, ["variants", "seeds", "ticks_per_run", "max_concurrency", "idempotency_key"],
    ["experiment_id", "description"], "experiment request");
  const experimentId = input.experiment_id == null ? null : validateExperimentIdentifier(input.experiment_id);
  const description = input.description == null ? null : text(input.description, "description", 2048, true);
  const ticks = integer(input.ticks_per_run, "run horizon", 1, EXPERIMENT_LIMITS.maxTicks);
  const concurrency = integer(input.max_concurrency, "concurrency", 1, EXPERIMENT_LIMITS.maxConcurrency);
  const key = text(input.idempotency_key, "retry identity", 1024);
  if (/[\u0000-\u001f\u007f]/.test(key)) refuse("retry identity contains control characters");
  if (!Array.isArray(input.variants) || input.variants.length < 2 || input.variants.length > EXPERIMENT_LIMITS.maxVariants) refuse("create between 2 and 8 distinct experiment arms");
  if (!Array.isArray(input.seeds) || !input.seeds.length || input.seeds.length > EXPERIMENT_LIMITS.maxSeeds) refuse("provide between 1 and 32 explicit independent seeds");
  const seeds = input.seeds.map((value) => unsigned(value, "seed"));
  if (new Set(seeds).size !== seeds.length) refuse("duplicate seeds are not independent replicates");
  if (seeds.length * input.variants.length > EXPERIMENT_LIMITS.maxRuns) refuse("experiment exceeds the browser run bound");
  const identifiers = new Set(), arms = new Set();
  const variants = input.variants.map((variant) => {
    shape(variant, ["variant_id", "brain_family"], ["config_overrides", "interventions"], "experiment arm");
    const id = variant.variant_id;
    if (typeof id !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(id) || identifiers.has(id)) refuse("arm identities must be unique ASCII names of at most 64 characters");
    identifiers.add(id);
    const brain = family(variant.brain_family);
    const config = configObject(variant.config_overrides ?? {}, "arm config");
    const schedule = variant.interventions ?? [];
    if (!Array.isArray(schedule) || schedule.length > EXPERIMENT_LIMITS.maxInterventions) refuse("intervention schedule exceeds 64 statements");
    let previous = 0;
    const interventions = schedule.map((statement) => {
      shape(statement, ["tick", "set"], [], "intervention");
      const tick = integer(statement.tick, "intervention tick", previous, ticks - 1);
      previous = tick;
      const set = configObject(statement.set, "intervention patch", true);
      return { tick, set };
    });
    const semantic = JSON.stringify([brain, config, interventions]);
    if (arms.has(semantic)) refuse("identical declared arms do not define a comparison");
    arms.add(semantic);
    if (experimentId !== null) {
      for (const seed of seeds) validateExperimentIdentifier(`${experimentId}-${id}-seed${seed}`, "derived run identity");
    }
    return { variant_id: id, brain_family: brain, config_overrides: config, interventions };
  });
  const request = { experiment_id: experimentId, description, variants, seeds,
    ticks_per_run: ticks, max_concurrency: concurrency, idempotency_key: key };
  const body = "{" + Object.entries(request).map(([name, value]) => JSON.stringify(name) + ":"
    + (name === "seeds" ? "[" + seeds.join(",") + "]" : JSON.stringify(value))).join(",") + "}";
  if (utf8.encode(body).length > EXPERIMENT_LIMITS.maxRequestBytes) refuse("creation request exceeds the 64 KiB browser bound");
  return freeze({ request, body });
}

// Authoring has no admission identity. Keep unknown fields, including a saved
// request's retry key or observed status, from being silently discarded.
function experimentDraft(input) {
  shape(input, ["variants", "seeds", "ticks_per_run", "max_concurrency"],
    ["experiment_id", "description"], "experiment draft");
  const { request } = prepareExperimentRequest({ ...input, idempotency_key: "browser-experiment-draft-validation" });
  return freeze({ experiment_id: request.experiment_id, description: request.description,
    variants: request.variants, seeds: request.seeds, ticks_per_run: request.ticks_per_run,
    max_concurrency: request.max_concurrency });
}

function portableExperimentDraft(input) {
  const draft = experimentDraft(input);
  // Match the production editor before any controls are replaced. HTML text
  // inputs strip CR/LF, while large schedules can satisfy individual statement
  // bounds but exceed the editor's complete-arm limit.
  if (draft.experiment_id !== null && !/^[A-Za-z0-9_-]{1,128}$/.test(draft.experiment_id)) {
    refuse("a portable plan's proposed experiment ID must contain only letters, digits, underscores or hyphens");
  }
  if (draft.description !== null
      && (draft.description.length > 1024 || /[\r\n]/.test(draft.description))) {
    refuse("a portable plan description must fit 1024 characters without line breaks");
  }
  if (draft.variants.some((variant) => JSON.stringify(variant.config_overrides).length > 16384
      || JSON.stringify(variant.interventions).length > 16384)) {
    refuse("a portable plan arm exceeds the 16 KiB configuration or schedule editor limit");
  }
  return draft.description === "" ? freeze({ ...draft, description: null }) : draft;
}

/** Export authored initial overrides and schedules, without host or admission authority. */
export function serializeExperimentPlan(input) {
  const draft = portableExperimentDraft(input);
  const body = "{" + Object.entries(draft).map(([name, value]) => JSON.stringify(name) + ":"
    + (name === "seeds" ? "[" + draft.seeds.join(",") + "]" : JSON.stringify(value))).join(",") + "}";
  const source = '{"schema":' + JSON.stringify(EXPERIMENT_PLAN_SCHEMA) + ',"draft":' + body + "}\n";
  if (utf8.encode(source).length > EXPERIMENT_LIMITS.maxPlanBytes) refuse("portable plan exceeds its byte bound");
  return source;
}

/** Read a bounded authoring artifact; importing it never admits or resumes an experiment. */
export function parseExperimentPlan(source) {
  if (typeof source !== "string" || source.length > EXPERIMENT_LIMITS.maxPlanBytes
      || utf8.encode(source).length > EXPERIMENT_LIMITS.maxPlanBytes) {
    refuse("portable plan exceeds its byte bound");
  }
  const envelope = parseBoundedExperimentJson(source, true);
  shape(envelope, ["schema", "draft"], [], "portable plan");
  if (envelope.schema !== EXPERIMENT_PLAN_SCHEMA) refuse("unsupported portable experiment plan schema");
  // Retain the expanded ordered matrix, not a recipe that a future sweep
  // algorithm could reinterpret. The proposed ID is text for a later launch;
  // defaults and founder construction still belong to that connected host.
  return portableExperimentDraft(envelope.draft);
}

/** Replace a draft's arms with a matched-seed sweep of one selected template. */
export function createExperimentSweep(input, specification) {
  shape(specification, ["variantId", "parameter", "values"], [], "sweep specification");
  const parameter = EXPERIMENT_SWEEP_PARAMETERS.find((entry) => entry.path === specification.parameter);
  if (!parameter) refuse("choose a supported ecological sweep parameter");
  const values = specification.values;
  if (!Array.isArray(values) || values.length < 2 || values.length > EXPERIMENT_LIMITS.maxVariants) {
    refuse("a sweep needs between 2 and 8 explicit values");
  }
  const represented = new Set();
  for (const value of values) {
    finite(value, parameter.label, parameter.min, parameter.max);
    const actual = Math.fround(value);
    if (!Number.isFinite(actual) || represented.has(actual)) {
      refuse("sweep values must remain distinct in the simulation's f32 representation");
    }
    represented.add(actual);
  }
  const draft = experimentDraft(input);
  const template = draft.variants.find((variant) => variant.variant_id === specification.variantId);
  if (!template) refuse("the selected sweep template is not an arm in this draft");
  const path = parameter.path;
  if ((Object.hasOwn(template.config_overrides, path) && typeof template.config_overrides[path] !== "number")
      || Object.keys(template.config_overrides).some((key) => key.startsWith(path + "."))) {
    refuse("the sweep parameter conflicts with a nonnumeric or nested initial override");
  }
  if (template.interventions.some((statement) => statement.tick === 0
      && Object.keys(statement.set).some((key) => key === path || key.startsWith(path + ".")))) {
    refuse("a tick-zero intervention would overwrite the swept parameter before the first scientific step");
  }
  const variants = values.map((value, index) => {
    const suffix = "_sweep_" + (index + 1);
    return {
      variant_id: template.variant_id.slice(0, 64 - suffix.length) + suffix,
      brain_family: template.brain_family,
      config_overrides: { ...template.config_overrides, [path]: value === 0 ? 0 : value },
      interventions: template.interventions,
    };
  });
  // The shared validator makes independent bounded copies of every arm, checks
  // the full expanded matrix and derived run identities, and freezes the result.
  return experimentDraft({ ...draft, variants });
}

function batchSummary(value) {
  const id = validateExperimentIdentifier(value.experiment_id);
  if (!STATES.includes(value.status)) refuse("unsupported experiment lifecycle state");
  const total = integer(value.total_runs, "total runs", 1, EXPERIMENT_LIMITS.maxStatusRuns);
  const completed = integer(value.completed_runs, "completed runs", 0, total);
  const failed = integer(value.failed_runs, "failed runs", 0, total - completed);
  if ((value.status === "completed" && completed !== total)
      || (value.status === "pending" && completed + failed !== 0)
      || (["stopped", "cancelled"].includes(value.status) && completed + failed === total)) refuse("lifecycle label contradicts the run counts");
  return { experiment_id: id, status: value.status, total_runs: total, completed_runs: completed,
    failed_runs: failed, created_at_utc: timestamp(value.created_at_utc, "creation time"),
    updated_at_utc: timestamp(value.updated_at_utc, "update time") };
}

export function validateExperimentCatalog(value, context = {}) {
  shape(value, ["items", "total", "limit", "offset", "has_more", "execution_capacity"], ["next_cursor"], "experiment catalog");
  const total = integer(value.total, "catalog size", 0, EXPERIMENT_LIMITS.maxCatalogExperiments);
  const limit = integer(value.limit, "catalog page limit", 1, EXPERIMENT_LIMITS.maxCatalogRows);
  const offset = integer(value.offset, "catalog offset");
  if (context.limit !== undefined && limit !== context.limit) refuse("catalog page limit changed");
  if (Object.hasOwn(context, "cursor")) {
    const cursor = context.cursor == null ? "0" : context.cursor;
    if (typeof cursor !== "string" || !/^(0|[1-9][0-9]*)$/.test(cursor)
        || !Number.isSafeInteger(Number(cursor)) || offset !== Number(cursor)) refuse("catalog offset does not match the requested cursor");
  }
  if (!Array.isArray(value.items) || value.items.length !== Math.min(limit, Math.max(0, total - offset))) refuse("catalog page is incomplete or exceeds its bound");
  const ids = new Set();
  const items = value.items.map((item) => {
    shape(item, ["experiment_id", "status", "total_runs", "completed_runs", "failed_runs", "created_at_utc", "updated_at_utc"], [], "catalog item");
    const row = batchSummary(item);
    if (ids.has(row.experiment_id)) refuse("catalog repeats an experiment identity");
    ids.add(row.experiment_id);
    return row;
  });
  const more = offset + items.length < total;
  if (boolean(value.has_more, "catalog continuation") !== more
      || (value.next_cursor ?? null) !== (more ? String(offset + items.length) : null)) refuse("catalog continuation disagrees with its rows");
  const capacity = value.execution_capacity;
  shape(capacity, ["max_run_slots", "reserved_run_slots", "max_grid_cells", "reserved_grid_cells", "reserved_batches"], [], "execution capacity");
  const maxSlots = integer(capacity.max_run_slots, "maximum run slots", 0);
  const maxCells = integer(capacity.max_grid_cells, "maximum grid cells", 1, 1_048_576);
  return freeze({ items, total, limit, offset, next_cursor: more ? String(offset + items.length) : null,
    has_more: more, execution_capacity: {
      max_run_slots: maxSlots, reserved_run_slots: integer(capacity.reserved_run_slots, "reserved run slots", 0, maxSlots),
      max_grid_cells: maxCells, reserved_grid_cells: integer(capacity.reserved_grid_cells, "reserved grid cells", 0, maxCells),
      reserved_batches: integer(capacity.reserved_batches, "reserved batches", 0, EXPERIMENT_LIMITS.maxCatalogExperiments),
    } });
}

function checkpointProgress(value, horizon) {
  if (!object(value)) refuse("checkpoint progress is missing");
  if (value.state === "observed") {
    shape(value, ["state", "tick", "checkpoint_digest", "source"], [], "observed checkpoint");
    if (!["published", "recovered"].includes(value.source)) refuse("checkpoint observation source is invalid");
    return { state: "observed", tick: integer(value.tick, "saved checkpoint tick", 0, horizon),
      checkpoint_digest: digest(value.checkpoint_digest, "checkpoint bytes digest"), source: value.source };
  }
  shape(value, ["state", "reason"], [], "checkpoint availability");
  const reasons = value.state === "unavailable"
    ? ["not_started", "awaiting_publication", "recovery_pending", "no_committed_checkpoint"]
    : value.state === "refused" ? ["invalid_checkpoint", "unreadable_checkpoint", "conflicting_observation"] : [];
  if (!reasons.includes(value.reason)) refuse("checkpoint availability is unsupported");
  return { state: value.state, reason: value.reason };
}

function runRecord(value, experimentId) {
  shape(value, ["run_id", "variant_id", "brain_family", "seed", "state", "total_ticks", "target_ticks",
    "checkpoint_progress", "final_digest", "bundle_path", "error_reason"], [], "experiment run");
  const variant = validateExperimentIdentifier(value.variant_id, "variant identity");
  const seed = unsigned(value.seed, "run seed");
  const id = validateExperimentIdentifier(value.run_id, "run identity");
  if (id !== `${experimentId}-${variant}-seed${seed}`) refuse("run identity differs from its experiment, arm or seed");
  const horizon = integer(value.target_ticks, "target tick", 1, EXPERIMENT_LIMITS.maxTicks);
  const total = integer(value.total_ticks, "terminal ticks", 0, horizon);
  const error = nullableText(value.error_reason, "run failure");
  const finalDigest = value.final_digest === null ? null : worldDigest(value.final_digest, "final world digest");
  const bundle = nullableText(value.bundle_path, "retained bundle path");
  if (!["pending", "running", "completed", "failed"].includes(value.state)) refuse("unsupported run lifecycle state");
  if (value.state === "completed") {
    if (total !== horizon || finalDigest === null || bundle === null || error !== null) refuse("completed run lacks consistent terminal evidence");
  } else if (total !== 0 || finalDigest !== null || bundle !== null
      || (value.state === "failed" ? error === null : error !== null)) refuse("unfinished or failed run carries inconsistent terminal evidence");
  const progress = checkpointProgress(value.checkpoint_progress, horizon);
  if (value.state === "pending" && !(progress.state === "unavailable" && progress.reason === "not_started")) refuse("pending run invents checkpoint progress");
  if (value.state !== "pending" && progress.state === "unavailable" && progress.reason === "not_started") refuse("started run is described as never started");
  if (value.state === "completed" && progress.state === "observed" && progress.tick !== total) refuse("completed run and observed checkpoint ticks differ");
  return { run_id: id, variant_id: variant, brain_family: canonicalFamily(value.brain_family), seed,
    state: value.state, total_ticks: total, target_ticks: horizon, checkpoint_progress: progress,
    final_digest: finalDigest, bundle_path: bundle, error_reason: error };
}

function sameSeeds(left, right) {
  return left.length === right.length && new Set(left).size === left.length
    && new Set(right).size === right.length && left.every((seed) => right.includes(seed));
}

export function validateExperimentStatus(value, context = {}) {
  shape(value, ["schema_version", "generation", "plan_digest", "experiment_id", "status", "total_runs",
    "completed_runs", "failed_runs", "runs", "error_reason", "created_at_utc", "updated_at_utc"], [], "experiment status");
  if (value.schema_version !== 2) refuse("unsupported experiment status schema");
  const summary = batchSummary(value);
  const generation = integer(value.generation, "status generation");
  const plan = digest(value.plan_digest, "experiment plan digest");
  if (context.experimentId !== undefined && summary.experiment_id !== context.experimentId) refuse("status belongs to a different experiment");
  if (context.planDigest !== undefined && plan !== context.planDigest) refuse("experiment plan changed");
  if (context.minimumGeneration !== undefined && generation < integer(context.minimumGeneration, "previous generation")) refuse("stale experiment status generation");
  if (!Array.isArray(value.runs) || value.runs.length !== summary.total_runs) refuse("status does not contain the complete declared run matrix");
  const ids = new Set(), variants = new Map();
  const runs = value.runs.map((record) => {
    const run = runRecord(record, summary.experiment_id);
    if (ids.has(run.run_id)) refuse("duplicate experiment run identity");
    ids.add(run.run_id);
    if (!variants.has(run.variant_id)) variants.set(run.variant_id, { family: run.brain_family, seeds: [] });
    const arm = variants.get(run.variant_id);
    if (arm.family !== run.brain_family || arm.seeds.includes(run.seed)) refuse("arm family or seed matrix is inconsistent");
    arm.seeds.push(run.seed);
    return run;
  });
  const seedSet = [...variants.values()][0].seeds;
  if (variants.size > EXPERIMENT_LIMITS.maxStatusVariants || seedSet.length > EXPERIMENT_LIMITS.maxStatusSeeds
      || [...variants.values()].some((arm) => !sameSeeds(seedSet, arm.seeds))) refuse("arms do not contain the same complete bounded seed schedule");
  if (runs.some((run) => run.target_ticks !== runs[0].target_ticks)) refuse("experiment run horizons disagree");
  if (runs.filter((run) => run.state === "completed").length !== summary.completed_runs
      || runs.filter((run) => run.state === "failed").length !== summary.failed_runs) refuse("status totals disagree with observed run states");
  const error = nullableText(value.error_reason, "batch failure");
  if (summary.status === "pending" && runs.some((run) => run.state !== "pending")) refuse("pending batch already contains started runs");
  if (summary.status === "running" && runs.every((run) => run.state === "pending")) refuse("running batch has no started run");
  if (summary.status === "completed" && error !== null) refuse("completed batch also declares a failure");
  if (summary.status === "failed" && error === null
      && (summary.failed_runs === 0 || summary.completed_runs + summary.failed_runs !== summary.total_runs)) refuse("failed batch has no observed terminal or batch failure");

  if (context.request !== undefined) {
    const request = prepareExperimentRequest(context.request.request ?? context.request).request;
    if (request.experiment_id !== null && request.experiment_id !== summary.experiment_id) refuse("admission returned another experiment identity");
    if (variants.size !== request.variants.length || !sameSeeds(seedSet, request.seeds)
        || runs[0].target_ticks !== request.ticks_per_run || request.variants.some((arm) => variants.get(arm.variant_id)?.family !== arm.brain_family)) refuse("admitted arm, family, seed or horizon differs from the immutable request");
  }
  if (context.previousStatus) {
    const previous = validateExperimentStatus(context.previousStatus);
    if (previous.experiment_id !== summary.experiment_id || previous.plan_digest !== plan
        || previous.created_at_utc !== summary.created_at_utc || generation < previous.generation
        || previous.runs.length !== runs.length) refuse("status identity or generation changed across observations");
    const byId = new Map(previous.runs.map((run) => [run.run_id, run]));
    // Only the caller's explicit generation-guarded retry can replace observed
    // failed evidence. Ordinary polling still refuses terminal regressions.
    const retryAuthorized = context.retryGeneration !== undefined
      && integer(context.retryGeneration, "retry generation") === previous.generation
      && generation > previous.generation;
    for (const run of runs) {
      const old = byId.get(run.run_id);
      if (!old || old.variant_id !== run.variant_id || old.seed !== run.seed
          || old.brain_family !== run.brain_family || old.target_ticks !== run.target_ticks) refuse("immutable run matrix changed across observations");
      const retried = retryAuthorized && old.state === "failed";
      if ((old.state === "running" && run.state === "pending")
          || (retried && run.state === "pending")
          || (["completed", "failed"].includes(old.state) && !retried && old.state !== run.state)) refuse("run lifecycle regressed");
      const terminalKeys = ["state", "total_ticks", "final_digest", "bundle_path", "error_reason"];
      if ((generation === previous.generation || (["completed", "failed"].includes(old.state) && !retried))
          && terminalKeys.some((key) => old[key] !== run[key])) refuse("unchanged or terminal run evidence was replaced");
    }
  }
  return freeze({ schema_version: 2, generation, plan_digest: plan, ...summary, runs, error_reason: error });
}

export function experimentCanResume(status) {
  return !!status && ["stopped", "cancelled", "failed"].includes(status.status)
    && status.runs.some((run) => ["pending", "running"].includes(run.state));
}

/** A bundle path is relative to this one completed run, never supplied as a URL. */
export function experimentRunArtifactPath(artifact, inventory) {
  const prefix = `experiments/${inventory.experiment_id}/${inventory.run.run_id}/`;
  if (typeof artifact.relative_path !== "string" || !artifact.relative_path.startsWith(prefix)) {
    refuse("artifact belongs to another experiment run");
  }
  const relative = artifact.relative_path.slice(prefix.length);
  if (!relative || relative.length > 1024 || relative.split("/").some((part) =>
    !/^[A-Za-z0-9_.-]+$/.test(part) || part === "." || part === ".." || part.endsWith(".")
      || /^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(part))) {
    refuse("bundle contains an unsafe or nonportable relative file path");
  }
  return relative;
}

/** Verify a completed run's inventory while unrelated cohort runs keep progressing. */
export function validateExperimentRunArtifacts(value, context) {
  shape(value, ["experiment_id", "plan_digest", "status_generation", "run", "artifacts", "total_bytes"],
    [], "experiment run artifacts");
  if (!context?.status || !context?.runId) refuse("artifact inventory requires an observed completed run");
  const status = validateExperimentStatus(context.status);
  const expected = status.runs.find((run) => run.run_id === context.runId);
  if (!expected || expected.state !== "completed") refuse("only completed runs have downloadable bundles");
  const run = runRecord(value.run, status.experiment_id);
  const generation = integer(value.status_generation, "artifact status generation");
  if (value.experiment_id !== status.experiment_id
      || digest(value.plan_digest, "artifact plan digest") !== status.plan_digest
      || generation < status.generation) refuse("artifact inventory has a foreign plan or stale generation");
  for (const key of ["run_id", "variant_id", "brain_family", "seed", "state", "total_ticks", "target_ticks",
    "final_digest", "bundle_path", "error_reason"]) {
    if (run[key] !== expected[key]) refuse("artifact inventory replaced the selected completed run");
  }
  if (!Array.isArray(value.artifacts) || value.artifacts.length < 4
      || value.artifacts.length > EXPERIMENT_LIMITS.maxRunArtifacts) refuse("bundle inventory is incomplete or exceeds its file bound");
  const inventory = { experiment_id: status.experiment_id, plan_digest: status.plan_digest,
    status_generation: generation, run };
  const ids = new Set(), paths = new Set();
  const required = new Set(["bundle_manifest.json", "exports/summary.csv", "evidence/run.json", "checkpoints/final.checkpoint"]);
  let total = 0, dataBytes = 0, manifests = 0;
  const artifacts = value.artifacts.map((value) => {
    shape(value, ["artifact_id", "filename", "content_type", "byte_size", "checksum_blake3", "checksum_sha256",
      "created_at_utc", "relative_path"], [], "run artifact");
    validateLabArtifact(value);
    if (!/^experiment-[0-9a-f]{64}$/.test(value.artifact_id)) refuse("invalid experiment artifact identity");
    text(value.created_at_utc, "artifact creation time", 128);
    integer(value.byte_size, "artifact byte count", 0, EXPERIMENT_LIMITS.maxRunArtifactBytes);
    const path = experimentRunArtifactPath(value, inventory);
    const folded = path.toLowerCase();
    if (ids.has(value.artifact_id) || paths.has(folded)
        || [...paths].some((other) => other.startsWith(folded + "/") || folded.startsWith(other + "/"))) {
      refuse("bundle inventory duplicates an identity or collides on a file path");
    }
    ids.add(value.artifact_id);
    paths.add(folded);
    required.delete(path);
    if (path === "bundle_manifest.json") manifests += 1;
    else dataBytes += value.byte_size;
    total += value.byte_size;
    if (total > EXPERIMENT_LIMITS.maxRunBundleBytes || dataBytes > EXPERIMENT_LIMITS.maxRunDataBytes) {
      refuse("bundle exceeds its aggregate browser transfer bound");
    }
    return { ...value };
  });
  if (manifests !== 1 || required.size || integer(value.total_bytes, "bundle byte count", 0, EXPERIMENT_LIMITS.maxRunBundleBytes) !== total) {
    refuse("bundle inventory lacks required run files or its byte total disagrees");
  }
  return freeze({ ...inventory, artifacts, total_bytes: total });
}

export function validateExperimentComparison(value, context) {
  if (!context?.status) refuse("comparison requires the currently observed experiment status");
  return comparisonAgainstStatus(value, context, validateExperimentStatus(context.status));
}

function comparisonAgainstStatus(value, context, status) {
  shape(value, ["experiment_id", "baseline_variant", "challenger_variant", "metric", "endpoint_tick",
    "matched_seeds", "mean_difference", "ci_95", "standardized_effect", "p_value", "adjusted_p_value",
    "significant", "descriptive_only", "underpowered_reason", "undefined_effect_reason", "plan_digest",
    "status_generation"], [], "experiment comparison");
  const baseline = validateExperimentIdentifier(value.baseline_variant, "baseline arm");
  const challenger = validateExperimentIdentifier(value.challenger_variant, "challenger arm");
  if (baseline === challenger || (context.baselineVariant !== undefined && baseline !== context.baselineVariant)
      || (context.challengerVariant !== undefined && challenger !== context.challengerVariant)) refuse("comparison arm identities disagree");
  if (!EXPERIMENT_ENDPOINT_METRICS.includes(value.metric)
      || (context.metric !== undefined && value.metric !== context.metric)) refuse("comparison endpoint metric disagrees");
  if (value.experiment_id !== status.experiment_id || digest(value.plan_digest, "comparison plan") !== status.plan_digest
      || integer(value.status_generation, "comparison generation") !== status.generation) refuse("comparison does not match the observed plan and generation");
  const arms = [baseline, challenger].map((id) => status.runs.filter((run) => run.variant_id === id));
  if (arms.some((arm) => !arm.length || arm.some((run) => run.state !== "completed"))) refuse("comparison requires every declared seed in both arms to complete");
  if (!Array.isArray(value.matched_seeds) || !value.matched_seeds.length
      || value.matched_seeds.length > EXPERIMENT_LIMITS.maxStatusSeeds) refuse("comparison seed schedule is missing or too large");
  const seeds = value.matched_seeds.map((seed) => unsigned(seed, "comparison seed"));
  if (arms.some((arm) => !sameSeeds(seeds, arm.map((run) => run.seed)))) refuse("comparison drops, duplicates or invents an independent seed pair");
  const endpoint = integer(value.endpoint_tick, "comparison endpoint", 1, EXPERIMENT_LIMITS.maxTicks);
  if (arms.some((arm) => arm.some((run) => run.total_ticks !== endpoint))) refuse("comparison endpoint differs from completed runs");
  const descriptive = boolean(value.descriptive_only, "descriptive-only flag");
  if (descriptive !== (seeds.length < 2)) refuse("comparison mislabels independent replication");
  const difference = finite(value.mean_difference, "challenger-minus-baseline difference");
  let interval = null;
  if (value.ci_95 !== null) {
    if (!Array.isArray(value.ci_95) || value.ci_95.length !== 2) refuse("confidence interval is invalid");
    interval = value.ci_95.map((bound) => finite(bound, "confidence bound"));
    if (interval[0] > interval[1]) refuse("confidence interval is reversed");
  }
  const effect = value.standardized_effect === null ? null : finite(value.standardized_effect, "paired standardized effect");
  const p = value.p_value === null ? null : finite(value.p_value, "p value", 0, 1);
  const adjusted = value.adjusted_p_value === null ? null : finite(value.adjusted_p_value, "adjusted p value", 0, 1);
  const significant = value.significant === null ? null : boolean(value.significant, "significance observation");
  const underpowered = nullableText(value.underpowered_reason, "underpowered reason");
  const undefinedEffect = nullableText(value.undefined_effect_reason, "undefined effect reason");
  if (descriptive && [interval, effect, p, adjusted, significant].some((field) => field !== null)) refuse("one independent seed pair cannot claim inferential statistics");
  if (!descriptive && [interval, p, adjusted, significant].some((field) => field === null)) refuse("replicated comparison omits its declared inference");
  if ((effect === null) !== (undefinedEffect !== null)) refuse("standardized effect availability lacks its matching explanation");
  return freeze({ experiment_id: status.experiment_id, baseline_variant: baseline, challenger_variant: challenger,
    metric: value.metric, endpoint_tick: endpoint, matched_seeds: seeds, mean_difference: difference,
    ci_95: interval, standardized_effect: effect, p_value: p, adjusted_p_value: adjusted,
    significant, descriptive_only: descriptive, underpowered_reason: underpowered,
    undefined_effect_reason: undefinedEffect, plan_digest: status.plan_digest, status_generation: status.generation });
}

/** One declared family; the server performs all endpoint inference together. */
export function prepareExperimentComparisonFamilyRequest(value) {
  shape(value, ["baseline_variant", "challenger_variants", "metrics"], [], "comparison family request");
  const baseline = validateExperimentIdentifier(value.baseline_variant, "baseline arm");
  if (!Array.isArray(value.challenger_variants) || !value.challenger_variants.length
      || value.challenger_variants.length > EXPERIMENT_LIMITS.maxComparisonChallengers) {
    refuse("choose between one and seven challenger arms");
  }
  const challengers = value.challenger_variants.map((id) => validateExperimentIdentifier(id, "challenger arm"));
  if (new Set([baseline, ...challengers]).size !== challengers.length + 1) refuse("comparison family arms must be distinct");
  if (!Array.isArray(value.metrics) || !value.metrics.length || value.metrics.length > EXPERIMENT_ENDPOINT_METRICS.length
      || new Set(value.metrics).size !== value.metrics.length
      || value.metrics.some((metric) => !EXPERIMENT_ENDPOINT_METRICS.includes(metric))) {
    refuse("choose distinct supported endpoint metrics for the comparison family");
  }
  const request = { baseline_variant: baseline, challenger_variants: challengers, metrics: [...value.metrics] };
  if (utf8.encode(JSON.stringify(request)).length > EXPERIMENT_LIMITS.maxComparisonRequestBytes) {
    refuse("comparison family request exceeds its byte bound");
  }
  return freeze(request);
}

export function validateExperimentComparisonFamily(value, context) {
  shape(value, ["schema_version", "experiment_id", "baseline_variant", "challenger_variants", "metrics",
    "endpoint_tick", "matched_seeds", "plan_digest", "status_generation", "params", "inference", "comparisons"],
  [], "comparison family");
  if (value.schema_version !== 1) refuse("unsupported comparison family schema");
  if (!context?.status) refuse("comparison family requires the currently observed experiment status");
  const expected = prepareExperimentComparisonFamilyRequest({ baseline_variant: context.baselineVariant,
    challenger_variants: context.challengerVariants, metrics: context.metrics });
  const request = prepareExperimentComparisonFamilyRequest({ baseline_variant: value.baseline_variant,
    challenger_variants: value.challenger_variants, metrics: value.metrics });
  if (JSON.stringify(request) !== JSON.stringify(expected)) refuse("comparison family differs from its requested arms or metrics");
  const status = validateExperimentStatus(context.status);
  if (value.experiment_id !== status.experiment_id || digest(value.plan_digest, "family plan") !== status.plan_digest
      || integer(value.status_generation, "family generation") !== status.generation) {
    refuse("comparison family does not match the observed plan and generation");
  }
  const endpoint = integer(value.endpoint_tick, "family endpoint", 1, EXPERIMENT_LIMITS.maxTicks);
  if (!Array.isArray(value.matched_seeds) || !value.matched_seeds.length
      || value.matched_seeds.length > EXPERIMENT_LIMITS.maxStatusSeeds) refuse("comparison family seed cohort is missing or too large");
  const seeds = value.matched_seeds.map((seed) => unsigned(seed, "family seed"));
  if (seeds.some((seed, index) => index > 0 && BigInt(seed) <= BigInt(seeds[index - 1]))) {
    refuse("comparison family seeds must be distinct and numerically ordered");
  }
  shape(value.params, ["alpha", "correction", "alternative", "bootstrap_iterations", "permutation_iterations",
    "resampling_seed", "recommended_pairs"], [], "comparison analysis parameters");
  const alpha = finite(value.params.alpha, "comparison alpha", 0, 1);
  if (alpha === 0 || alpha === 1 || value.params.correction !== "benjamini_hochberg"
      || value.params.alternative !== "two_sided") refuse("unsupported comparison analysis procedure");
  const params = { alpha, correction: value.params.correction, alternative: value.params.alternative,
    bootstrap_iterations: integer(value.params.bootstrap_iterations, "bootstrap count", 1, 1_000_000),
    permutation_iterations: integer(value.params.permutation_iterations, "permutation count", 1, 1_000_000),
    resampling_seed: unsigned(value.params.resampling_seed, "resampling seed"),
    recommended_pairs: integer(value.params.recommended_pairs, "recommended pairs", 1, EXPERIMENT_LIMITS.maxStatusSeeds) };
  let inference = null;
  if (seeds.length < 2) {
    if (value.inference !== null) refuse("one independent seed cannot declare family inference");
  } else {
    shape(value.inference, ["p_value_procedure", "sign_assignments_evaluated", "confidence_interval_procedure"], [], "family inference");
    const exact = seeds.length <= 12;
    if (value.inference.p_value_procedure !== (exact ? "paired_sign_flip_exact" : "paired_sign_flip_monte_carlo")
        || value.inference.sign_assignments_evaluated !== (exact ? 2 ** seeds.length : params.permutation_iterations)
        || value.inference.confidence_interval_procedure !== "percentile_bootstrap") {
      refuse("comparison family inference metadata disagrees with its seed cohort or parameters");
    }
    inference = { ...value.inference };
  }
  const cells = request.challenger_variants.length * request.metrics.length;
  if (!Array.isArray(value.comparisons) || value.comparisons.length !== cells) refuse("comparison family has an incomplete endpoint matrix");
  const comparisons = value.comparisons.map((cell, index) => {
    const checked = comparisonAgainstStatus(cell, { baselineVariant: request.baseline_variant,
      challengerVariant: request.challenger_variants[Math.floor(index / request.metrics.length)],
      metric: request.metrics[index % request.metrics.length] }, status);
    if (checked.endpoint_tick !== endpoint || checked.matched_seeds.length !== seeds.length
        || checked.matched_seeds.some((seed, offset) => seed !== seeds[offset])) {
      refuse("comparison family cells disagree on endpoint or exact ordered seeds");
    }
    return checked;
  });
  if (inference !== null) {
    // Verify the declared adjustment using only the bounded reported p-values.
    // Science estimates and unadjusted tests remain exclusively server-owned.
    // Eight f64 epsilon units allow rounding in rank scaling and alpha comparison.
    const tolerance = 8 * Number.EPSILON;
    const ranked = comparisons.map((cell, index) => ({ cell, index }))
      .sort((left, right) => left.cell.p_value - right.cell.p_value || left.index - right.index);
    let adjusted = 1;
    for (let rank = ranked.length; rank > 0; rank -= 1) {
      const cell = ranked[rank - 1].cell;
      adjusted = Math.min(adjusted, ranked.length * cell.p_value / rank);
      if (Math.abs(cell.adjusted_p_value - adjusted) > tolerance
          || (Math.abs(adjusted - alpha) > tolerance && cell.significant !== (adjusted <= alpha))) {
        refuse("comparison family does not apply its declared joint Benjamini–Hochberg adjustment");
      }
    }
  }
  return freeze({ schema_version: 1, experiment_id: status.experiment_id, ...request,
    endpoint_tick: endpoint, matched_seeds: seeds, plan_digest: status.plan_digest, status_generation: status.generation,
    params, inference, comparisons });
}
