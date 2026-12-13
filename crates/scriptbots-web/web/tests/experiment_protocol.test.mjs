import test from "node:test";
import assert from "node:assert/strict";
import {
  EXPERIMENT_LIMITS, EXPERIMENT_ENDPOINT_METRICS, prepareExperimentRequest,
  parseExperimentJson, validateExperimentStatus, validateExperimentCatalog,
  validateExperimentComparison, validateExperimentIdentifier, experimentCanResume,
  prepareExperimentComparisonFamilyRequest, validateExperimentComparisonFamily,
  validateExperimentRunArtifacts, experimentRunArtifactPath,
  EXPERIMENT_SWEEP_PARAMETERS, createExperimentSweep,
  EXPERIMENT_PLAN_SCHEMA, serializeExperimentPlan, parseExperimentPlan,
} from "../experiment-protocol.js";

const hash = (letter) => letter.repeat(64);
const worldDigest = (letter) => letter.repeat(16);
const largestSeed = "18446744073709551615";
const clone = (value) => structuredClone(value);

// Contract fixtures follow the actual Rust DTOs, including completed-only
// total_ticks and independent checkpoint observations. They are not science runs.
function requestFixture() {
  return {
    experiment_id: "browser-cohort", description: "Food conditions at identical independent seeds",
    variants: [
      { variant_id: "control", brain_family: "mlp", config_overrides: { food_growth_rate: 0.01 } },
      { variant_id: "treatment", brain_family: "mlp.baseline", config_overrides: { food_growth_rate: 0.02 } },
    ],
    seeds: ["7", largestSeed], ticks_per_run: 200, max_concurrency: 1,
    idempotency_key: "browser-retry-1",
  };
}

function draftFixture() {
  const request = requestFixture();
  delete request.idempotency_key;
  return request;
}

test("numeric sweeps replace the matrix with independent template copies and exact shared seeds", () => {
  const original = draftFixture();
  original.variants[1].brain_family = "neuroflow";
  original.variants[1].config_overrides.population_minimum = 20;
  original.variants[1].interventions = [
    { tick: 10, set: { food_growth_rate: 0.3 } },
    { tick: 10, set: { movement_drain: 0.05 } },
  ];
  const before = clone(original);
  const values = [0.01, 0.04, 0.2];
  const result = createExperimentSweep(original, { variantId: "treatment", parameter: "food_growth_rate", values });
  assert.deepEqual(original, before);
  assert.deepEqual(result.seeds, ["7", largestSeed]);
  assert.equal(result.experiment_id, original.experiment_id);
  assert.equal(result.description, original.description);
  assert.equal(result.ticks_per_run, original.ticks_per_run);
  assert.equal(result.max_concurrency, original.max_concurrency);
  assert.equal(Object.hasOwn(result, "idempotency_key"), false);
  assert.deepEqual(result.variants.map((arm) => arm.variant_id), ["treatment_sweep_1", "treatment_sweep_2", "treatment_sweep_3"]);
  assert.deepEqual(result.variants.map((arm) => arm.config_overrides.food_growth_rate), values);
  for (const arm of result.variants) {
    assert.equal(arm.brain_family, "ml.neuroflow");
    assert.equal(arm.config_overrides.population_minimum, 20);
    assert.deepEqual(arm.interventions, before.variants[1].interventions);
    assert.ok(Object.isFrozen(arm.config_overrides));
    assert.ok(Object.isFrozen(arm.interventions[0].set));
  }
  assert.notEqual(result.variants[0].interventions, result.variants[1].interventions);
  assert.notEqual(result.variants[0].interventions[0].set, result.variants[1].interventions[0].set);
  original.variants[1].interventions[0].set.food_growth_rate = 0.8;
  values[0] = 0.9;
  assert.equal(result.variants[0].interventions[0].set.food_growth_rate, 0.3);
  assert.equal(result.variants[0].config_overrides.food_growth_rate, 0.01);
  assert.match(prepareExperimentRequest({ ...result, idempotency_key: "explicit-new-request" }).body,
    /"seeds":\[7,18446744073709551615\]/);
});

test("sweep ranges are typed ecological coefficients and reject duplicate f32 treatments", () => {
  const draft = draftFixture();
  for (const parameter of EXPERIMENT_SWEEP_PARAMETERS) {
    assert.equal(parameter.type, "f32");
    const result = createExperimentSweep(draft, {
      variantId: "control", parameter: parameter.path, values: [parameter.min, parameter.max],
    });
    assert.deepEqual(result.variants.map((arm) => arm.config_overrides[parameter.path]), [parameter.min, parameter.max]);
    for (const values of [[parameter.min - 1, parameter.max], [parameter.min, parameter.max + 1],
      [0, NaN], [0, Infinity], [0, "0.1"], [0, null], [0, 0], [0, -0],
      [0, Number.MIN_VALUE], [0.1, 0.100000000001]]) {
      assert.throws(() => createExperimentSweep(draft, { variantId: "control", parameter: parameter.path, values }),
        /Experiment refused/);
    }
  }
  for (const parameter of ["rng_seed", "population_minimum", "world_width", "persistence_interval", "render.post.bloom.intensity", "__proto__", "unknown"]) {
    assert.throws(() => createExperimentSweep(draft, { variantId: "control", parameter, values: [0, 1] }),
      /supported ecological/);
  }
});

test("sweeps retain the maximum matrix and bounded deterministic identities", () => {
  const draft = draftFixture();
  draft.experiment_id = null;
  draft.variants[0].variant_id = "a".repeat(64);
  draft.seeds = Array.from({ length: EXPERIMENT_LIMITS.maxSeeds }, (_, index) => String(index));
  draft.seeds[draft.seeds.length - 1] = largestSeed;
  const specification = { variantId: draft.variants[0].variant_id, parameter: "food_growth_rate",
    values: Array.from({ length: EXPERIMENT_LIMITS.maxVariants }, (_, index) => index / 10) };
  const result = createExperimentSweep(draft, specification);
  assert.equal(result.variants.length * result.seeds.length, EXPERIMENT_LIMITS.maxRuns);
  assert.equal(new Set(result.variants.map((arm) => arm.variant_id)).size, EXPERIMENT_LIMITS.maxVariants);
  assert.ok(result.variants.every((arm) => arm.variant_id.length === 64));
  assert.deepEqual(createExperimentSweep(draft, specification), result);
  for (const values of [[], [0], Array.from({ length: 9 }, (_, index) => index / 10)]) {
    assert.throws(() => createExperimentSweep(draft, { ...specification, values }), /between 2 and 8/);
  }
  assert.throws(() => createExperimentSweep(draft, { ...specification, variantId: "missing" }), /template/);
  assert.throws(() => createExperimentSweep(draft, { ...specification, extra: true }), /unsupported fields/);
});

test("sweeps refuse conflicting paths and admission-bearing drafts without changing the source", () => {
  const specification = { variantId: "control", parameter: "food_growth_rate", values: [0.01, 0.02] };
  for (const overrides of [{ food_growth_rate: "0.1" }, { food_growth_rate: { nested: 0.1 } },
    { "food_growth_rate.child": 0.1 }]) {
    const draft = draftFixture();
    draft.variants[0].config_overrides = overrides;
    const before = clone(draft);
    assert.throws(() => createExperimentSweep(draft, specification), /conflicts/);
    assert.deepEqual(draft, before);
  }
  for (const extra of [{ idempotency_key: "saved-original" }, { session_id: "old-owner" }, { status: "completed" }]) {
    assert.throws(() => createExperimentSweep({ ...draftFixture(), ...extra }, specification), /draft.*unsupported fields/);
  }
});

test("sweep expansion rechecks aggregate bytes and full derived run identities", () => {
  const draft = draftFixture();
  draft.variants[0].config_overrides = { food_growth_rate: 0.01,
    extra_a: "a".repeat(4000), extra_b: "b".repeat(4000), extra_c: "c".repeat(4000) };
  const specification = { variantId: "control", parameter: "food_growth_rate",
    values: Array.from({ length: 8 }, (_, index) => index / 10) };
  assert.throws(() => createExperimentSweep(draft, specification), /64 KiB/);
  const named = draftFixture();
  named.experiment_id = "x".repeat(90);
  // The original names fit; extending them for the sweep would overflow the
  // real runner's 128-character derived-run identity and must fail before import.
  prepareExperimentRequest({ ...named, idempotency_key: "validate-original" });
  assert.throws(() => createExperimentSweep(named, { ...specification, values: [0.1, 0.2] }), /derived run identity/);
});

test("sweeps refuse tick-zero replacement but retain later and unrelated scheduled treatments", () => {
  const draft = draftFixture();
  const specification = { variantId: "control", parameter: "food_growth_rate", values: [0.1, 0.2] };
  draft.variants[0].interventions = [
    { tick: 0, set: { movement_drain: 0.01 } },
    { tick: 10, set: { food_growth_rate: 0.05 } },
  ];
  const result = createExperimentSweep(draft, specification);
  assert.deepEqual(result.variants[0].interventions, draft.variants[0].interventions);
  draft.variants[0].interventions[0].set.food_growth_rate = 0.15;
  const before = clone(draft);
  assert.throws(() => createExperimentSweep(draft, specification), /tick-zero intervention/);
  assert.deepEqual(draft, before);
});

test("portable plans retain ordered full drafts and exact u64 seeds without admission authority", () => {
  const draft = draftFixture();
  draft.description = "  Regrowth and movement at shared seeds  ";
  draft.seeds = [largestSeed, "9007199254740993", "0"];
  draft.variants.reverse();
  draft.variants[0].brain_family = "neuroflow";
  draft.variants[0].config_overrides = { food_growth_rate: 0.02, population_minimum: 20,
    terrain: { climate: "temperate", enabled: true } };
  draft.variants[0].interventions = [
    { tick: 0, set: { movement_drain: 0.01 } },
    { tick: 10, set: { food_growth_rate: 0.07 } },
    { tick: 10, set: { food_growth_rate: 0.03 } },
  ];
  const before = clone(draft);
  const source = serializeExperimentPlan(draft);
  const restored = parseExperimentPlan(source);
  assert.deepEqual(draft, before);
  assert.match(source, /"seeds":\[18446744073709551615,9007199254740993,0\]/);
  assert.equal(JSON.parse(source).schema, EXPERIMENT_PLAN_SCHEMA);
  assert.deepEqual(Object.keys(JSON.parse(source)), ["schema", "draft"]);
  assert.deepEqual(restored.seeds, before.seeds);
  assert.equal(restored.description, before.description);
  assert.equal(restored.experiment_id, before.experiment_id);
  assert.equal(restored.ticks_per_run, before.ticks_per_run);
  assert.equal(restored.max_concurrency, before.max_concurrency);
  assert.deepEqual(restored.variants.map((arm) => arm.variant_id), ["treatment", "control"]);
  assert.equal(restored.variants[0].brain_family, "ml.neuroflow");
  assert.deepEqual(restored.variants[0].config_overrides, before.variants[0].config_overrides);
  assert.deepEqual(restored.variants[0].interventions, before.variants[0].interventions);
  assert.equal(serializeExperimentPlan(restored), source);
  assert.equal(Object.hasOwn(restored, "idempotency_key"), false);
  assert.ok(Object.isFrozen(restored));
  assert.ok(Object.isFrozen(restored.seeds));
  assert.ok(Object.isFrozen(restored.variants[0].config_overrides.terrain));
  assert.ok(Object.isFrozen(restored.variants[0].interventions[1].set));
  draft.variants[0].interventions[1].set.food_growth_rate = 0.8;
  assert.equal(restored.variants[0].interventions[1].set.food_growth_rate, 0.07);
  assert.match(prepareExperimentRequest({ ...restored, idempotency_key: "only-on-explicit-launch" }).body,
    /"seeds":\[18446744073709551615,9007199254740993,0\]/);
});

test("portable plans store expanded sweep arms rather than an executable sweep recipe", () => {
  const expanded = createExperimentSweep(draftFixture(), {
    variantId: "control", parameter: "food_growth_rate", values: [0, 0.02, 0.05, 0.1],
  });
  const source = serializeExperimentPlan(expanded);
  assert.deepEqual(parseExperimentPlan(source), expanded);
  const envelope = JSON.parse(source);
  assert.equal(Object.hasOwn(envelope, "sweep"), false);
  assert.deepEqual(envelope.draft.variants.map((arm) => arm.config_overrides.food_growth_rate), [0, 0.02, 0.05, 0.1]);
  const changed = source.replace('"draft":{', '"draft":{"sweep":{"parameter":"food_growth_rate","values":[0,1]},');
  assert.throws(() => parseExperimentPlan(changed), /draft.*unsupported fields/);
});

test("portable plan seed parsing is scoped and leaves ordinary nested configuration JSON intact", () => {
  const draft = draftFixture();
  // These are protocol-preservation fixtures, not a claim that an owner's
  // ecological configuration accepts these deliberately generic field names.
  draft.variants[0].config_overrides = {
    seed: "opaque authored value", seeds: [1, 2], matched_seeds: [3, 4],
    nested: { seed: 0.25, seeds: ["one", "two"], deeper: { seed: null } },
  };
  draft.variants[0].interventions = [{ tick: 0, set: { nested: { seed: 0.5 } } }];
  const restored = parseExperimentPlan(serializeExperimentPlan(draft));
  assert.deepEqual(restored.variants[0].config_overrides, draft.variants[0].config_overrides);
  assert.deepEqual(restored.variants[0].interventions, draft.variants[0].interventions);
  assert.deepEqual(restored.seeds, ["7", largestSeed]);
  assert.throws(() => parseExperimentJson('{"seeds":["7"]}'), /unsigned JSON integers/);
  assert.throws(() => parseExperimentJson('{"nested":{"seed":"7"}}'), /unsigned JSON integers/);
  assert.deepEqual([...parseExperimentJson('{"nested":{"seeds":[18446744073709551615]}}').nested.seeds], [largestSeed]);
});

test("portable plans refuse unknown schema and owner or result authority at every record boundary", () => {
  const original = JSON.parse(serializeExperimentPlan({ ...draftFixture(), seeds: ["7", "11"] }));
  const defects = [
    (plan) => { plan.schema = "scriptbots.browser-experiment-plan.v2"; },
    (plan) => { delete plan.schema; },
    (plan) => { delete plan.draft; },
    (plan) => { plan.draft = []; },
    (plan) => { plan.draft.variants[0].command_id = "old-command"; },
    (plan) => { plan.draft.variants[0].interventions = [{ tick: 1, set: { food_growth_rate: 0.2 }, applied: true }]; },
  ];
  for (const name of ["idempotency_key", "endpoint", "session_id", "plan_digest", "status", "admission", "result"]) {
    defects.push((plan) => { plan[name] = "untrusted-authority"; });
    defects.push((plan) => { plan.draft[name] = "untrusted-authority"; });
    assert.throws(() => serializeExperimentPlan({ ...draftFixture(), [name]: "untrusted-authority" }), /draft.*unsupported fields/);
  }
  for (const change of defects) {
    const plan = clone(original);
    change(plan);
    assert.throws(() => parseExperimentPlan(JSON.stringify(plan)), /Experiment refused/);
  }
  assert.throws(() => serializeExperimentPlan(requestFixture()), /draft.*unsupported fields/);
});

test("portable plan parsing refuses duplicate fields, malformed seeds and unsafe nested JSON", () => {
  const source = serializeExperimentPlan(draftFixture());
  const defects = [
    source.replace('"schema":', '"schema":"duplicate","schema":'),
    source.replace('"food_growth_rate":0.01', '"food_growth_rate":0.02,"food_growth_rate":0.01'),
    source.replace('"draft":{', '"draft":{"__proto__":{},'),
    source.replace('"seeds":[7,18446744073709551615]', '"seeds":["7",18446744073709551615]'),
    source.replace('"seeds":[7,18446744073709551615]', '"seeds":[7,18446744073709551616]'),
    source.replace('"seeds":[7,18446744073709551615]', '"seeds":[7e0,18446744073709551615]'),
    source.replace('"seeds":[7,18446744073709551615]', '"seeds":[-1,18446744073709551615]'),
    source.replace('"seeds":[7,18446744073709551615]', '"seeds":[7,7]'),
    source.replace('"food_growth_rate":0.01', '"food_growth_rate":9007199254740993'),
    source.replace('"food_growth_rate":0.01', '"food_growth_rate":1e999'),
    source + "true",
    '{"nested":' + '['.repeat(25) + '0' + ']'.repeat(25) + '}',
  ];
  for (const candidate of defects) {
    assert.notEqual(candidate, source, "the negative must actually change its input");
    assert.throws(() => parseExperimentPlan(candidate), /Experiment refused/);
  }
  for (const candidate of [null, {}, 123, "", "null", "[]"]) {
    assert.throws(() => parseExperimentPlan(candidate), /Experiment refused/);
  }
});

test("portable plan source size uses UTF-8 bytes and admits the exact declared boundary", () => {
  const source = serializeExperimentPlan(draftFixture());
  const bytes = new TextEncoder().encode(source).length;
  const atLimit = " ".repeat(EXPERIMENT_LIMITS.maxPlanBytes - bytes) + source;
  assert.equal(new TextEncoder().encode(atLimit).length, EXPERIMENT_LIMITS.maxPlanBytes);
  assert.deepEqual(parseExperimentPlan(atLimit), parseExperimentPlan(source));
  assert.throws(() => parseExperimentPlan(" " + atLimit), /portable plan.*byte bound/);
  const multibyte = "€".repeat(Math.floor(EXPERIMENT_LIMITS.maxPlanBytes / 3) + 1);
  assert.ok(multibyte.length < EXPERIMENT_LIMITS.maxPlanBytes);
  assert.throws(() => parseExperimentPlan(multibyte), /portable plan.*byte bound/);
  const unicodeDescription = "Δ temperatures 🌿";
  assert.equal(parseExperimentPlan(serializeExperimentPlan({ ...draftFixture(), description: unicodeDescription })).description,
    unicodeDescription);
});

test("portable plans validate production editor fidelity before returning a replaceable draft", () => {
  const original = draftFixture();
  for (const patch of [{ experiment_id: "valid-native.but-not-browser" }, { description: "x".repeat(1025) },
    { description: "first\nsecond" }, { description: "first\rsecond" }]) {
    const draft = { ...original, ...patch };
    // Each fixture satisfies the transport contract; the authoring editor has
    // narrower constraints and must reject before it can alter the field values.
    prepareExperimentRequest({ ...draft, idempotency_key: "transport-validation" });
    assert.throws(() => serializeExperimentPlan(draft), /portable plan/);
  }
  for (const description of ["", null, "  meaningful surrounding whitespace  ", "\tkept\t"]) {
    const restored = parseExperimentPlan(serializeExperimentPlan({ ...original, description }));
    assert.equal(restored.description, description === "" ? null : description);
  }
  const schedule = Array.from({ length: 64 }, () => ({ tick: 0,
    set: Object.fromEntries(Array.from({ length: 32 }, (_, index) => ["p" + index, index / 100])) }));
  assert.ok(JSON.stringify(schedule).length > 16384);
  const scheduled = draftFixture();
  scheduled.variants[0].interventions = schedule;
  prepareExperimentRequest({ ...scheduled, idempotency_key: "transport-validation" });
  assert.throws(() => serializeExperimentPlan(scheduled), /16 KiB.*editor limit/);
  // The reader uses the same editor check even when another producer wrote it.
  scheduled.seeds = [7, 11];
  assert.throws(() => parseExperimentPlan(JSON.stringify({ schema: EXPERIMENT_PLAN_SCHEMA, draft: scheduled })),
    /16 KiB.*editor limit/);
});

function statusFixture({ seeds = ["7", largestSeed], state = "completed", arms = ["control", "treatment"] } = {}) {
  const runs = arms.flatMap((variant, arm) => seeds.map((seed) => ({
    run_id: `browser-cohort-${variant}-seed${seed}`, variant_id: variant,
    brain_family: "mlp.baseline", seed, state,
    total_ticks: state === "completed" ? 200 : 0, target_ticks: 200,
    checkpoint_progress: state === "pending" ? { state: "unavailable", reason: "not_started" }
      : { state: "observed", tick: state === "completed" ? 200 : 50, checkpoint_digest: hash("d"), source: "published" },
    final_digest: state === "completed" ? worldDigest(arm === 0 ? "a" : "b") : null,
    bundle_path: state === "completed" ? `/retained/experiments/browser-cohort/browser-cohort-${variant}-seed${seed}` : null,
    error_reason: state === "failed" ? "owner construction refused" : null,
  })));
  return {
    schema_version: 2, generation: 9, plan_digest: hash("c"), experiment_id: "browser-cohort",
    status: state, total_runs: runs.length,
    completed_runs: state === "completed" ? runs.length : 0,
    failed_runs: state === "failed" ? runs.length : 0,
    runs, error_reason: null, created_at_utc: "1794456000", updated_at_utc: "1794456010",
  };
}

function comparisonFixture(status = statusFixture()) {
  return {
    experiment_id: status.experiment_id, baseline_variant: "control", challenger_variant: "treatment",
    metric: "total_food", endpoint_tick: 200,
    matched_seeds: status.runs.filter((run) => run.variant_id === "control").map((run) => run.seed),
    mean_difference: 12.5, ci_95: [10, 15], standardized_effect: 2.5,
    p_value: 0.01, adjusted_p_value: 0.01, significant: true, descriptive_only: false,
    underpowered_reason: "small_sample(have=2)", undefined_effect_reason: null,
    plan_digest: status.plan_digest, status_generation: status.generation,
  };
}

function comparisonFamilyFixture(status = statusFixture({ arms: ["control", "treatment", "third"] }), metrics = ["alive_agents", "total_food"]) {
  const challengers = [...new Set(status.runs.map((run) => run.variant_id))].filter((id) => id !== "control");
  const seeds = status.runs.filter((run) => run.variant_id === "control").map((run) => run.seed)
    .sort((left, right) => BigInt(left) < BigInt(right) ? -1 : 1);
  const comparisons = challengers.flatMap((challenger, arm) => metrics.map((metric, column) => ({
    ...comparisonFixture(status), challenger_variant: challenger, metric,
    matched_seeds: [...seeds], mean_difference: (arm + 1) * 10 + column,
    ci_95: [(arm + 1) * 10 + column - 2, (arm + 1) * 10 + column + 2],
    p_value: 0.04 * (arm * metrics.length + column + 1) / (challengers.length * metrics.length),
    adjusted_p_value: 0.04, significant: true,
  })));
  return { schema_version: 1, experiment_id: status.experiment_id, baseline_variant: "control",
    challenger_variants: challengers, metrics: [...metrics], endpoint_tick: 200,
    matched_seeds: seeds, plan_digest: status.plan_digest, status_generation: status.generation,
    params: { alpha: 0.05, correction: "benjamini_hochberg", alternative: "two_sided",
      bootstrap_iterations: 2000, permutation_iterations: 4000, resampling_seed: 29779, recommended_pairs: 10 },
    inference: { p_value_procedure: seeds.length <= 12 ? "paired_sign_flip_exact" : "paired_sign_flip_monte_carlo",
      sign_assignments_evaluated: seeds.length <= 12 ? 2 ** seeds.length : 4000,
      confidence_interval_procedure: "percentile_bootstrap" }, comparisons };
}

function familyContext(status, family = comparisonFamilyFixture(status)) {
  return { status, baselineVariant: family.baseline_variant,
    challengerVariants: family.challenger_variants, metrics: family.metrics };
}

function catalogFixture() {
  const status = statusFixture();
  const { experiment_id, total_runs, completed_runs, failed_runs, created_at_utc, updated_at_utc } = status;
  return {
    items: [{ experiment_id, status: "completed", total_runs, completed_runs, failed_runs, created_at_utc, updated_at_utc }],
    total: 1, limit: 12, offset: 0, next_cursor: null, has_more: false,
    execution_capacity: { max_run_slots: 64, reserved_run_slots: 0,
      max_grid_cells: 1_048_576, reserved_grid_cells: 0, reserved_batches: 0 },
  };
}

function artifactsFixture(status = statusFixture()) {
  const run = clone(status.runs.find((run) => run.seed === largestSeed && run.state === "completed"));
  const artifacts = ["bundle_manifest.json", "exports/summary.csv", "evidence/run.json", "checkpoints/final.checkpoint"]
    .map((path, index) => ({
      artifact_id: "experiment-" + String(index + 1).padStart(64, "0"),
      filename: path.split("/").at(-1), content_type: "application/octet-stream", byte_size: 10 + index,
      checksum_blake3: hash("a"), checksum_sha256: hash("b"), created_at_utc: "1794456010",
      relative_path: `experiments/${status.experiment_id}/${run.run_id}/${path}`,
    }));
  return { experiment_id: status.experiment_id, plan_digest: status.plan_digest,
    status_generation: status.generation, run, artifacts,
    total_bytes: artifacts.reduce((sum, artifact) => sum + artifact.byte_size, 0) };
}

test("completed-run inventory preserves full-width seeds while companion runs advance or fail", () => {
  const observed = statusFixture();
  observed.status = "failed";
  observed.completed_runs -= 1;
  observed.failed_runs = 1;
  Object.assign(observed.runs[0], { state: "failed", total_ticks: 0, final_digest: null,
    bundle_path: null, error_reason: "companion run failed" });
  const inventory = artifactsFixture(observed);
  inventory.status_generation += 3;
  inventory.run.checkpoint_progress = { state: "unavailable", reason: "awaiting_publication" };
  const wire = JSON.stringify(inventory).replace('"seed":"' + largestSeed + '"', '"seed":' + largestSeed);
  const checked = validateExperimentRunArtifacts(parseExperimentJson(wire), { status: observed, runId: inventory.run.run_id });
  assert.equal(checked.run.seed, largestSeed);
  assert.equal(checked.status_generation, observed.generation + 3);
  assert.equal(experimentRunArtifactPath(checked.artifacts[3], checked), "checkpoints/final.checkpoint");
  assert.ok(Object.isFrozen(checked.artifacts[0]));
  assert.throws(() => validateExperimentRunArtifacts(inventory, { status: observed, runId: observed.runs[0].run_id }), /completed/);
});

test("run inventories reject replaced owners, incomplete file sets, paths, duplicates and byte bounds", () => {
  const observed = statusFixture();
  const original = artifactsFixture(observed);
  const context = { status: observed, runId: original.run.run_id };
  const path = (value, relative) => {
    value.artifacts[1].relative_path = `experiments/${value.experiment_id}/${value.run.run_id}/${relative}`;
    value.artifacts[1].filename = relative.split("/").at(-1);
  };
  const defects = [
    (v) => { v.experiment_id = "foreign"; },
    (v) => { v.plan_digest = hash("d"); },
    (v) => { v.status_generation -= 1; },
    (v) => { v.run.final_digest = worldDigest("e"); },
    (v) => { v.run.bundle_path = "/foreign/owner"; },
    (v) => { v.run.brain_family = "dwraon.baseline"; },
    (v) => { v.run.seed = "7"; },
    (v) => { v.artifacts[0].artifact_id = "checkpoint-foreign"; },
    (v) => { v.artifacts[1].artifact_id = v.artifacts[0].artifact_id; },
    (v) => { v.artifacts[0].checksum_sha256 = "invalid"; },
    (v) => { v.artifacts[0].download_url = "https://foreign.example"; },
    (v) => { v.artifacts.pop(); v.total_bytes -= 13; },
    (v) => path(v, "exports/another.csv"),
    (v) => path(v, "../escape.csv"),
    (v) => path(v, "exports//summary.csv"),
    (v) => path(v, "exports/summary.csv."),
    (v) => path(v, "CON.txt"),
    (v) => path(v, "BUNDLE_MANIFEST.JSON"),
    (v) => path(v, "bundle_manifest.json/summary.csv"),
    (v) => { v.artifacts[1].relative_path = v.artifacts[1].relative_path.replace(v.run.run_id, "other-run"); },
    (v) => { v.total_bytes += 1; },
    (v) => { v.artifacts[0].byte_size = EXPERIMENT_LIMITS.maxRunArtifactBytes + 1; },
    (v) => { v.artifacts[2].byte_size = -1; },
    (v) => { for (const artifact of v.artifacts) artifact.byte_size = EXPERIMENT_LIMITS.maxRunArtifactBytes;
      v.total_bytes = v.artifacts.length * EXPERIMENT_LIMITS.maxRunArtifactBytes; },
  ];
  for (const defect of defects) {
    const value = clone(original);
    defect(value);
    assert.throws(() => validateExperimentRunArtifacts(value, context), undefined, defect.toString());
  }
});

test("prepared requests freeze exact full-width seeds and retain identical retry bytes", () => {
  const original = requestFixture();
  const prepared = prepareExperimentRequest(original);
  assert.match(prepared.body, /"seeds":\[7,18446744073709551615\]/);
  assert.deepEqual(prepared.request.seeds, ["7", largestSeed]);
  assert.equal(prepared.request.variants[0].brain_family, "mlp.baseline");
  assert.equal(prepareExperimentRequest(prepared.request).body, prepared.body);
  original.seeds[0] = "8";
  original.variants[0].config_overrides.food_growth_rate = 0.5;
  assert.equal(prepared.request.seeds[0], "7");
  assert.equal(prepared.request.variants[0].config_overrides.food_growth_rate, 0.01);
  assert.throws(() => { prepared.request.variants[0].config_overrides.food_growth_rate = 1; }, TypeError);
  assert.ok(Object.isFrozen(prepared));
  assert.equal(parseExperimentJson(prepared.body).seeds[1], largestSeed);
});

test("new requests reject ambiguous, unsafe or excessive independent seed schedules", () => {
  const cases = [[], ["7", "7"], [7, "7"], [Number.MAX_SAFE_INTEGER + 1],
    ["18446744073709551616"], ["-1"], ["01"], ["7.0"], ["7e0"], [" 7"],
    Array.from({ length: EXPERIMENT_LIMITS.maxSeeds + 1 }, (_, index) => String(index))];
  for (const seeds of cases) assert.throws(() => prepareExperimentRequest({ ...requestFixture(), seeds }), /Experiment refused/);
  const edge = prepareExperimentRequest({ ...requestFixture(), seeds: [0, 9007199254740991, largestSeed] });
  assert.deepEqual(edge.request.seeds, ["0", "9007199254740991", largestSeed]);
});

test("arm aliases and object key order cannot disguise identical declared comparisons", () => {
  const request = requestFixture();
  request.variants[0].config_overrides = { food_growth_rate: 0.01, population_minimum: 2 };
  request.variants[1].config_overrides = { population_minimum: 2, food_growth_rate: 0.01 };
  assert.throws(() => prepareExperimentRequest(request), /identical declared arms/);
  request.variants[1].brain_family = "dwraon";
  const different = prepareExperimentRequest(request);
  assert.equal(different.request.variants[1].brain_family, "dwraon.baseline");
  request.variants[1].variant_id = request.variants[0].variant_id;
  assert.throws(() => prepareExperimentRequest(request), /arm identities/);
});

test("NeuroFlow requests canonicalize aliases and require the actual family in retained status", () => {
  for (const alias of ["neuro", "neuroflow", "ml.neuroflow"]) {
    const request = requestFixture();
    request.variants[1].brain_family = alias;
    const prepared = prepareExperimentRequest(request);
    assert.equal(prepared.request.variants[1].brain_family, "ml.neuroflow");
    assert.equal(prepareExperimentRequest(prepared.request).body, prepared.body);

    const observed = statusFixture();
    for (const run of observed.runs) {
      if (run.variant_id === "treatment") run.brain_family = "ml.neuroflow";
    }
    const status = validateExperimentStatus(observed, { request: prepared });
    assert.deepEqual(
      status.runs.filter((run) => run.variant_id === "treatment").map((run) => run.brain_family),
      ["ml.neuroflow", "ml.neuroflow"],
    );
    for (const noncanonical of ["neuro", "neuroflow", "neuroflow-f64-v1"]) {
      const invalid = clone(observed);
      invalid.runs[2].brain_family = noncanonical;
      assert.throws(() => validateExperimentStatus(invalid, { request: prepared }), /canonical installed-family/);
    }
    const wrongFamily = clone(observed);
    for (const run of wrongFamily.runs) {
      if (run.variant_id === "treatment") run.brain_family = "mlp.baseline";
    }
    assert.throws(() => validateExperimentStatus(wrongFamily, { request: prepared }), /immutable request/);
  }
});

test("request identities, counts and controls are bounded before admission", () => {
  const mutations = [
    (r) => { r.variants.length = 1; },
    (r) => { r.variants = Array.from({ length: 9 }, (_, i) => ({ variant_id: `arm${i}`, brain_family: "mlp", config_overrides: { food_growth_rate: i / 100 } })); },
    (r) => { r.experiment_id = "../other"; },
    (r) => { r.experiment_id = "a".repeat(128); },
    (r) => { r.variants[0].variant_id = "a".repeat(65); },
    (r) => { r.variants[0].brain_family = "unregistered-family"; },
    (r) => { r.variants[0].ignored_setting = true; },
    (r) => { r.ticks_per_run = 0; },
    (r) => { r.ticks_per_run = EXPERIMENT_LIMITS.maxTicks + 1; },
    (r) => { r.max_concurrency = 9; },
    (r) => { r.max_concurrency = 1.5; },
    (r) => { r.idempotency_key = ""; },
    (r) => { r.idempotency_key = "line\nbreak"; },
    (r) => { r.description = "🦋".repeat(600); },
    (r) => { r.unrecognized = "cannot vanish silently"; },
  ];
  for (const mutate of mutations) {
    const request = requestFixture(); mutate(request);
    assert.throws(() => prepareExperimentRequest(request), /Experiment refused/);
  }
  assert.equal(validateExperimentIdentifier("experiment.v2"), "experiment.v2");
  assert.throws(() => validateExperimentIdentifier("experiment..v2"), /identity/);
});

test("same-tick interventions retain order and cannot move outside the scientific horizon", () => {
  const request = requestFixture();
  request.variants[1].interventions = [
    { tick: 0, set: { food_growth_rate: 0.03 } },
    { tick: 20, set: { food_growth_rate: 0.04 } },
    { tick: 20, set: { food_growth_rate: 0.01 } },
  ];
  const prepared = prepareExperimentRequest(request);
  assert.deepEqual(prepared.request.variants[1].interventions.map((row) => row.set.food_growth_rate), [0.03, 0.04, 0.01]);
  for (const schedule of [
    [{ tick: 200, set: { food_growth_rate: 0.01 } }],
    [{ tick: 20, set: { food_growth_rate: 0.01 } }, { tick: 19, set: { food_growth_rate: 0.02 } }],
    [{ tick: 0, set: {} }], [{ tick: 0, set: { terrain_enabled: false } }],
    [{ tick: 0, set: { food_growth_rate: NaN } }],
    [{ tick: 0, set: { food_growth_rate: 0.02 }, unexpected: 1 }],
    Array.from({ length: 65 }, () => ({ tick: 0, set: { food_growth_rate: 0.01 } })),
  ]) {
    request.variants[1].interventions = schedule;
    assert.throws(() => prepareExperimentRequest(request), /Experiment refused/);
  }
});

test("configuration values preserve booleans and nested JSON while unsafe values are refused", () => {
  const request = requestFixture();
  request.variants[0].config_overrides = { terrain_enabled: true, "terrain.climate": "temperate", nested: { choice: null, weights: [0.25, 0.75] } };
  assert.deepEqual(prepareExperimentRequest(request).request.variants[0].config_overrides, request.variants[0].config_overrides);
  for (const config of [{ number: Infinity }, { number: 9007199254740992 }, { bad: undefined },
    { bad: () => 1 }, JSON.parse('{"__proto__":{"polluted":true}}'), { "bad/path": 1 }]) {
    request.variants[0].config_overrides = config;
    assert.throws(() => prepareExperimentRequest(request), /Experiment refused/);
  }
  assert.equal({}.polluted, undefined);
});

test("lossless JSON keeps adjacent u64 seeds distinct and refuses unsafe numbers elsewhere", () => {
  const observed = parseExperimentJson('{"seed":18446744073709551615,"matched_seeds":[9007199254740992,9007199254740993],"mean_difference":-0.125}');
  assert.equal(observed.seed, largestSeed);
  assert.deepEqual(observed.matched_seeds, ["9007199254740992", "9007199254740993"]);
  assert.equal(observed.mean_difference, -0.125);
  for (const wire of [
    '{"seed":18446744073709551616}', '{"seed":7.0}', '{"seed":7e0}', '{"seed":"7"}',
    '{"matched_seeds":["7"]}', '{"generation":9007199254740992}', '{"tick":9.007199254740992e15}',
    '{"value":1e309}', '{"seed":1,"se\\u0065d":2}', '{"__proto__":{}}',
    '{"value":1} trailing', '{"value":01}', '{"value":1,}', '[1,]', '"unterminated',
  ]) assert.throws(() => parseExperimentJson(wire), /Experiment refused/);
});

test("JSON byte, depth and node limits apply independently before schema use", () => {
  assert.throws(() => parseExperimentJson('"' + "x".repeat(EXPERIMENT_LIMITS.maxResponseBytes) + '"'), /response exceeds/);
  assert.throws(() => parseExperimentJson('"' + "🦋".repeat(270000) + '"'), /response exceeds/);
  assert.throws(() => parseExperimentJson("[".repeat(26) + "0" + "]".repeat(26)), /structure exceeds/);
  assert.throws(() => parseExperimentJson("[" + Array(100001).fill("0").join(",") + "]"), /structure exceeds/);
});

test("status binds the complete canonical family, seed and run matrix to the request", () => {
  const status = validateExperimentStatus(statusFixture(), {
    experimentId: "browser-cohort", request: prepareExperimentRequest(requestFixture()),
    planDigest: hash("c"), minimumGeneration: 8,
  });
  assert.equal(status.runs[1].seed, largestSeed);
  assert.equal(status.runs[0].final_digest, worldDigest("a"));
  assert.equal(status.runs[0].checkpoint_progress.checkpoint_digest, hash("d"));
  assert.ok(Object.isFrozen(status.runs[0].checkpoint_progress));
  assert.throws(() => { status.runs[0].seed = "8"; }, TypeError);
  assert.throws(() => validateExperimentStatus(statusFixture(), { experimentId: "other" }), /different experiment/);
  assert.throws(() => validateExperimentStatus(statusFixture(), { planDigest: hash("f") }), /plan changed/);
  assert.throws(() => validateExperimentStatus(statusFixture(), { minimumGeneration: 10 }), /stale/);
  const request = requestFixture(); request.seeds[0] = "8";
  assert.throws(() => validateExperimentStatus(statusFixture(), { request }), /immutable request/);
});

test("scientific state digests and artifact checksums retain their distinct wire formats", () => {
  assert.equal(validateExperimentStatus(statusFixture()).runs[0].final_digest, worldDigest("a"));
  for (const finalDigest of [hash("a"), "a".repeat(15), "a".repeat(17), "A".repeat(16), "g".repeat(16)]) {
    const fixture = statusFixture();
    fixture.runs[0].final_digest = finalDigest;
    assert.throws(() => validateExperimentStatus(fixture), /final world digest/);
  }
  const checkpoint = statusFixture();
  checkpoint.runs[0].checkpoint_progress.checkpoint_digest = worldDigest("a");
  assert.throws(() => validateExperimentStatus(checkpoint), /checkpoint bytes digest/);
  const plan = statusFixture();
  plan.plan_digest = worldDigest("a");
  assert.throws(() => validateExperimentStatus(plan), /experiment plan digest/);
});

test("historical catalogs can inspect more arms than this browser admits for creation", () => {
  const fixture = statusFixture({ arms: Array.from({ length: 64 }, (_, index) => `arm${index}`), seeds: ["7"] });
  assert.equal(validateExperimentStatus(fixture).runs.length, 64);
  const excessive = statusFixture({ arms: Array.from({ length: 65 }, (_, index) => `arm${index}`), seeds: ["7"] });
  assert.throws(() => validateExperimentStatus(excessive), /bounded seed schedule/);
});

test("missing, duplicate, mismatched and falsely completed matrix cells cannot be displayed", () => {
  const mutations = [
    (s) => { s.runs.pop(); },
    (s) => { s.runs[1] = clone(s.runs[0]); },
    (s) => { s.runs[1].run_id = "unrelated"; },
    (s) => { s.runs[1].brain_family = "dwraon.baseline"; },
    (s) => { s.runs[1].seed = "8"; s.runs[1].run_id = "browser-cohort-control-seed8"; },
    (s) => { s.runs[1].target_ticks = 201; s.runs[1].total_ticks = 201; s.runs[1].checkpoint_progress.tick = 201; },
    (s) => { s.completed_runs = 3; },
    (s) => { s.runs[1].final_digest = null; },
    (s) => { s.runs[1].bundle_path = null; },
    (s) => { s.runs[1].total_ticks = 0; },
    (s) => { s.runs[1].error_reason = "failed despite the label"; },
    (s) => { s.runs[1].checkpoint_progress.tick = 199; },
    (s) => { s.schema_version = 1; },
    (s) => { s.unknown = true; },
  ];
  for (const mutate of mutations) {
    const status = statusFixture(); mutate(status);
    assert.throws(() => validateExperimentStatus(status), /Experiment refused/);
  }
});

test("running progress is a checkpoint observation and never invented terminal ticks", () => {
  const running = statusFixture({ state: "running" });
  const observed = validateExperimentStatus(running);
  assert.equal(observed.runs[0].total_ticks, 0);
  assert.equal(observed.runs[0].checkpoint_progress.tick, 50);
  running.runs[0].total_ticks = 50;
  assert.throws(() => validateExperimentStatus(running), /terminal evidence/);
  const pending = statusFixture({ state: "pending" });
  pending.runs[0].checkpoint_progress = { state: "observed", tick: 0, checkpoint_digest: hash("d"), source: "published" };
  assert.throws(() => validateExperimentStatus(pending), /pending run invents/);
  const refusal = statusFixture({ state: "running" });
  refusal.runs[0].checkpoint_progress = { state: "refused", reason: "invalid_checkpoint" };
  assert.equal(validateExperimentStatus(refusal).runs[0].checkpoint_progress.state, "refused");
});

test("only stopped incomplete batches offer resume and cancellation is not completion", () => {
  for (const state of ["pending", "running", "completed", "failed"]) {
    assert.equal(experimentCanResume(validateExperimentStatus(statusFixture({ state }))), false);
  }
  for (const status of ["stopped", "cancelled", "failed"]) {
    const fixture = statusFixture({ state: "running" }); fixture.status = status;
    if (status === "failed") fixture.error_reason = "worker exited during publication";
    assert.equal(experimentCanResume(validateExperimentStatus(fixture)), true);
  }
  const cancelling = statusFixture({ state: "running" }); cancelling.status = "cancelling";
  assert.equal(experimentCanResume(validateExperimentStatus(cancelling)), false);
  const fabricatedFailure = statusFixture({ state: "running" }); fabricatedFailure.status = "failed";
  assert.throws(() => validateExperimentStatus(fabricatedFailure), /no observed terminal or batch failure/);
  const noStartedRun = statusFixture({ state: "pending" }); noStartedRun.status = "running";
  assert.throws(() => validateExperimentStatus(noStartedRun), /no started run/);
});

test("generation binding preserves terminal evidence while allowing newer checkpoint observations", () => {
  const previous = statusFixture({ state: "running" });
  const next = clone(previous); next.runs[0].checkpoint_progress.tick = 60;
  assert.equal(validateExperimentStatus(next, { previousStatus: previous }).runs[0].checkpoint_progress.tick, 60);
  for (const change of [
    (s) => { s.generation = 8; },
    (s) => { s.plan_digest = hash("f"); },
    (s) => { s.created_at_utc = "1794455999"; },
    (s) => { s.runs[0].state = "pending"; s.runs[0].checkpoint_progress = { state: "unavailable", reason: "not_started" }; },
  ]) {
    const changed = clone(previous); change(changed);
    assert.throws(() => validateExperimentStatus(changed, { previousStatus: previous }), /Experiment refused/);
  }
  const completed = statusFixture();
  assert.throws(() => validateExperimentStatus(completed, { previousStatus: previous }), /unchanged or terminal/);
  completed.generation += 1;
  assert.equal(validateExperimentStatus(completed, { previousStatus: previous }).status, "completed");
  const tampered = clone(completed); tampered.generation += 1; tampered.runs[0].final_digest = worldDigest("f");
  assert.throws(() => validateExperimentStatus(tampered, { previousStatus: completed }), /terminal run evidence/);
});

test("catalog pagination binds request cursor, complete rows and capacity observations", () => {
  const page = catalogFixture();
  const validated = validateExperimentCatalog(page, { cursor: null, limit: 12 });
  assert.equal(validated.items[0].experiment_id, "browser-cohort");
  assert.equal(validated.execution_capacity.reserved_run_slots, 0);
  assert.ok(Object.isFrozen(validated.items));
  for (const mutate of [
    (p) => { p.offset = 1; }, (p) => { p.total = 2; }, (p) => { p.has_more = true; },
    (p) => { p.next_cursor = "1"; }, (p) => { p.execution_capacity.reserved_run_slots = 65; },
    (p) => { p.execution_capacity.reserved_grid_cells = 1_048_577; },
    (p) => { p.items[0].completed_runs = 3; },
  ]) {
    const changed = clone(page); mutate(changed);
    assert.throws(() => validateExperimentCatalog(changed, { cursor: null, limit: 12 }), /Experiment refused/);
  }
  const beyond = { ...page, items: [], offset: 20 };
  assert.equal(validateExperimentCatalog(beyond, { cursor: "20", limit: 12 }).items.length, 0);
  const first = { ...page, total: 2, limit: 1, has_more: true, next_cursor: "1" };
  assert.equal(validateExperimentCatalog(first, { cursor: null, limit: 1 }).next_cursor, "1");
  const duplicate = { ...page, items: [page.items[0], page.items[0]], total: 2 };
  assert.throws(() => validateExperimentCatalog(duplicate), /repeats an experiment/);
});


test("catalog reports owner-configured disabled and enlarged shared capacity", () => {
  for (const [maximum, reserved] of [[0, 0], [128, 96], [Number.MAX_SAFE_INTEGER, 128]]) {
    const page = catalogFixture();
    Object.assign(page.execution_capacity, { max_run_slots: maximum, reserved_run_slots: reserved });
    const checked = validateExperimentCatalog(page);
    assert.equal(checked.execution_capacity.max_run_slots, maximum);
    assert.equal(checked.execution_capacity.reserved_run_slots, reserved);
  }
  for (const [maximum, reserved] of [[0, 1], [128, 129], [-1, 0], [Infinity, 0], [Number.MAX_SAFE_INTEGER + 1, 0]]) {
    const page = catalogFixture();
    Object.assign(page.execution_capacity, { max_run_slots: maximum, reserved_run_slots: reserved });
    assert.throws(() => validateExperimentCatalog(page), /Experiment refused/);
  }
});

test("paired comparison binds each independent seed and preserves signed endpoint observations", () => {
  const status = statusFixture(), value = comparisonFixture(status);
  value.matched_seeds.reverse();
  value.mean_difference = -12.5; value.ci_95 = [-15, -10]; value.standardized_effect = -2.5;
  const result = validateExperimentComparison(value, { status, baselineVariant: "control", challengerVariant: "treatment", metric: "total_food" });
  assert.equal(result.mean_difference, -12.5);
  assert.deepEqual(result.matched_seeds, [largestSeed, "7"]);
  assert.equal(result.descriptive_only, false);
  assert.ok(Object.isFrozen(result.ci_95));
  assert.equal(EXPERIMENT_ENDPOINT_METRICS.length, 8);
});

test("one pair stays descriptive and zero variance does not manufacture an effect size", () => {
  const status = statusFixture({ seeds: [largestSeed] }), value = comparisonFixture(status);
  Object.assign(value, { descriptive_only: true, ci_95: null, standardized_effect: null,
    p_value: null, adjusted_p_value: null, significant: null,
    underpowered_reason: "insufficient_pairs(have=1, need=2)", undefined_effect_reason: "insufficient_pairs(have=1, need=2)" });
  assert.equal(validateExperimentComparison(value, { status }).matched_seeds[0], largestSeed);
  for (const [key, field] of [["ci_95", [1, 2]], ["p_value", 0.01], ["standardized_effect", 4], ["significant", false]]) {
    assert.throws(() => validateExperimentComparison({ ...value, [key]: field }, { status }), /one independent seed pair/);
  }
  const repeated = statusFixture(), zero = comparisonFixture(repeated);
  Object.assign(zero, { mean_difference: 0, ci_95: [0, 0], standardized_effect: null,
    p_value: 1, adjusted_p_value: 1, significant: false, undefined_effect_reason: "zero_variance" });
  assert.equal(validateExperimentComparison(zero, { status: repeated }).standardized_effect, null);
});

test("comparison refuses stale provenance, unpaired seeds, incomplete arms and invented inference", () => {
  const status = statusFixture(), base = comparisonFixture(status);
  const changes = [
    (r) => { r.experiment_id = "other"; }, (r) => { r.plan_digest = hash("f"); },
    (r) => { r.status_generation -= 1; }, (r) => { r.endpoint_tick = 199; },
    (r) => { r.baseline_variant = "treatment"; }, (r) => { r.metric = "fitness"; },
    (r) => { r.matched_seeds = ["7"]; }, (r) => { r.matched_seeds = ["7", "7"]; },
    (r) => { r.matched_seeds = ["7", "8"]; }, (r) => { r.descriptive_only = true; },
    (r) => { r.mean_difference = NaN; }, (r) => { r.ci_95 = [15, 10]; },
    (r) => { r.p_value = 1.1; }, (r) => { r.significant = 1; },
    (r) => { r.standardized_effect = null; }, (r) => { r.extra = "unsupported"; },
  ];
  for (const change of changes) {
    const value = clone(base); change(value);
    assert.throws(() => validateExperimentComparison(value, { status }), /Experiment refused/);
  }
  assert.throws(() => validateExperimentComparison(base, { status, metric: "total_energy" }), /metric disagrees/);
  assert.throws(() => validateExperimentComparison(base, { status: statusFixture({ state: "running" }) }), /every declared seed/);
  assert.throws(() => validateExperimentComparison(base, {}), /currently observed/);
});

test("a whole-experiment family retains the exact rectangle, shared source and full-width seeds", () => {
  const status = statusFixture({ arms: ["control", "treatment", "third"] });
  const value = comparisonFamilyFixture(status);
  const result = validateExperimentComparisonFamily(value, familyContext(status));
  assert.deepEqual(result.comparisons.map((cell) => [cell.challenger_variant, cell.metric, cell.mean_difference]), [
    ["treatment", "alive_agents", 10], ["treatment", "total_food", 11],
    ["third", "alive_agents", 20], ["third", "total_food", 21],
  ]);
  assert.deepEqual(result.matched_seeds, ["7", largestSeed]);
  assert.equal(result.params.resampling_seed, "29779");
  assert.equal(result.inference.sign_assignments_evaluated, 4);
  assert.ok(Object.isFrozen(result.comparisons[3].ci_95));
  assert.ok(Object.isFrozen(result.params));
  value.comparisons[0].mean_difference = 1000;
  assert.equal(result.comparisons[0].mean_difference, 10);
  const wire = parseExperimentJson('{"params":{"resampling_seed":18446744073709551615},"matched_seeds":[7,18446744073709551615]}');
  assert.equal(wire.params.resampling_seed, largestSeed);
  assert.deepEqual(wire.matched_seeds, ["7", largestSeed]);
});

test("comparison-family requests refuse ambiguous identity, excess cells and undeclared metrics", () => {
  const valid = { baseline_variant: "control", challenger_variants: ["treatment", "third"], metrics: ["alive_agents", "total_food"] };
  const prepared = prepareExperimentComparisonFamilyRequest(valid);
  assert.deepEqual(prepared, valid);
  valid.metrics.reverse();
  assert.deepEqual(prepared.metrics, ["alive_agents", "total_food"]);
  for (const override of [
    { baseline_variant: "../other" }, { challenger_variants: [] }, { challenger_variants: null },
    { challenger_variants: ["control"] }, { challenger_variants: ["treatment", "treatment"] },
    { challenger_variants: Array.from({ length: 8 }, (_, index) => "arm" + index) },
    { metrics: [] }, { metrics: ["total_food", "total_food"] }, { metrics: ["fitness"] },
    { metrics: [...EXPERIMENT_ENDPOINT_METRICS, "alive_agents"] }, { unexpected: true },
  ]) assert.throws(() => prepareExperimentComparisonFamilyRequest({ ...prepared, ...override }), /Experiment refused/);
});

test("the maximum family has 56 distinct cells and retains all 128 independent seeds", () => {
  const status = statusFixture({ arms: ["control", ...Array.from({ length: 7 }, (_, index) => "arm" + index)],
    seeds: Array.from({ length: 128 }, (_, index) => String(index)) });
  const family = comparisonFamilyFixture(status, EXPERIMENT_ENDPOINT_METRICS);
  const result = validateExperimentComparisonFamily(family, familyContext(status, family));
  assert.equal(result.comparisons.length, 56);
  assert.equal(new Set(result.comparisons.map((cell) => cell.challenger_variant + ":" + cell.metric)).size, 56);
  assert.equal(result.matched_seeds.length, 128);
  assert.equal(result.inference.p_value_procedure, "paired_sign_flip_monte_carlo");
  assert.equal(result.inference.sign_assignments_evaluated, 4000);
  assert.ok(new TextEncoder().encode(JSON.stringify(family)).length < EXPERIMENT_LIMITS.maxComparisonFamilyBytes);
});

test("family validation rejects missing, reordered, duplicated or cross-source cells as a whole", () => {
  const status = statusFixture({ arms: ["control", "treatment", "third"] });
  const original = comparisonFamilyFixture(status);
  const changes = [
    (r) => { r.schema_version = 2; }, (r) => { r.extra = true; },
    (r) => { r.experiment_id = "foreign"; }, (r) => { r.plan_digest = hash("f"); },
    (r) => { r.status_generation += 1; }, (r) => { r.endpoint_tick -= 1; },
    (r) => { r.challenger_variants.reverse(); }, (r) => { r.metrics.reverse(); },
    (r) => { r.comparisons.pop(); }, (r) => { r.comparisons.push(clone(r.comparisons[0])); },
    (r) => { r.comparisons.reverse(); }, (r) => { r.comparisons[1] = clone(r.comparisons[0]); },
    (r) => { r.comparisons[3].plan_digest = hash("e"); },
    (r) => { r.comparisons[2].status_generation += 1; },
    (r) => { r.comparisons[2].matched_seeds.reverse(); },
    (r) => { r.matched_seeds = ["7", "7"]; }, (r) => { r.matched_seeds.reverse(); },
    (r) => { r.matched_seeds = ["7", "8"]; }, (r) => { r.comparisons[0].mean_difference = Infinity; },
  ];
  for (const change of changes) {
    const value = clone(original); change(value);
    assert.throws(() => validateExperimentComparisonFamily(value, familyContext(status)), /Experiment refused/);
  }
  assert.throws(() => validateExperimentComparisonFamily(original, {}), /currently observed/);
  assert.throws(() => validateExperimentComparisonFamily(original,
    familyContext(statusFixture({ state: "running", arms: ["control", "treatment", "third"] }))), /every declared seed/);
});

test("family inference metadata cannot replace the declared correction or invent replication", () => {
  const status = statusFixture({ arms: ["control", "treatment", "third"] });
  const original = comparisonFamilyFixture(status);
  for (const change of [
    (r) => { r.params.correction = "none"; }, (r) => { r.params.alternative = "treatment_greater"; },
    (r) => { r.params.alpha = 0; }, (r) => { r.params.alpha = 1; },
    (r) => { r.params.bootstrap_iterations = 0; }, (r) => { r.params.resampling_seed = Number.MAX_SAFE_INTEGER + 1; },
    (r) => { r.inference = null; }, (r) => { r.inference.sign_assignments_evaluated = 4000; },
    (r) => { r.inference.p_value_procedure = "paired_sign_flip_monte_carlo"; },
    (r) => { r.inference.confidence_interval_procedure = "student_t"; },
    (r) => { r.comparisons[0].adjusted_p_value = 0.001; },
    (r) => { r.comparisons[0].significant = false; },
  ]) {
    const value = clone(original); change(value);
    assert.throws(() => validateExperimentComparisonFamily(value, familyContext(status)), /Experiment refused/);
  }
  const singleton = statusFixture({ arms: ["control", "treatment", "third"], seeds: [largestSeed] });
  const descriptive = comparisonFamilyFixture(singleton);
  descriptive.inference = null;
  for (const cell of descriptive.comparisons) Object.assign(cell, { descriptive_only: true,
    ci_95: null, standardized_effect: null, p_value: null, adjusted_p_value: null, significant: null,
    undefined_effect_reason: "insufficient_pairs(have=1, need=2)" });
  const result = validateExperimentComparisonFamily(descriptive, familyContext(singleton));
  assert.equal(result.inference, null);
  assert.ok(result.comparisons.every((cell) => cell.significant === null));
  descriptive.inference = original.inference;
  assert.throws(() => validateExperimentComparisonFamily(descriptive, familyContext(singleton)), /one independent seed/);
});

test("family adjustment verifies one joint family including ties and zero-or-one p-values", () => {
  const status = statusFixture({ arms: ["control", "treatment", "third"] });
  const report = comparisonFamilyFixture(status);
  // Both independent one-endpoint corrections would equal their own p-values.
  // That is insufficient evidence of the jointly declared four-cell family.
  const separate = clone(report);
  for (const cell of separate.comparisons) cell.adjusted_p_value = cell.p_value;
  assert.throws(() => validateExperimentComparisonFamily(separate, familyContext(status)), /joint Benjamini/);
  for (const [pValues, adjusted] of [
    [[0.01, 0.01, 0.04, 0.5], [0.02, 0.02, 0.04 * 4 / 3, 0.5]],
    [[0, 1, 0, 1], [0, 1, 0, 1]],
    [[0.6, 0.8, 0.7, 0.9], [0.9, 0.9, 0.9, 0.9]],
  ]) {
    const value = clone(report);
    value.comparisons.forEach((cell, index) => Object.assign(cell, {
      p_value: pValues[index], adjusted_p_value: adjusted[index], significant: adjusted[index] <= value.params.alpha,
    }));
    assert.deepEqual(validateExperimentComparisonFamily(value, familyContext(status)).comparisons
      .map((cell) => cell.adjusted_p_value), adjusted);
    value.comparisons[0].adjusted_p_value += Number.EPSILON;
    if (value.comparisons[0].adjusted_p_value <= 1) {
      assert.ok(validateExperimentComparisonFamily(value, familyContext(status)), "one final-bit rounding difference is tolerated");
    }
  }
});

test("only an explicit observed retry generation can replace failed run evidence", () => {
  const previous = statusFixture({ state: "failed" });
  const completed = statusFixture().runs[0];
  previous.runs[0] = clone(completed);
  previous.completed_runs = 1;
  previous.failed_runs -= 1;
  const resumed = clone(previous);
  resumed.generation += 1;
  resumed.status = "running";
  resumed.failed_runs = 0;
  for (const run of resumed.runs.filter((row) => row.state === "failed")) {
    run.state = "running";
    run.error_reason = null;
  }
  const context = { previousStatus: previous, retryGeneration: previous.generation };
  assert.throws(() => validateExperimentStatus(resumed, { previousStatus: previous }), /lifecycle regressed/);
  assert.throws(() => validateExperimentStatus(resumed, { ...context, retryGeneration: 8 }), /lifecycle regressed/);
  assert.throws(() => validateExperimentStatus({ ...resumed, generation: previous.generation }, context), /lifecycle regressed/);
  assert.equal(validateExperimentStatus(resumed, context).runs[1].state, "running");
  assert.deepEqual(validateExperimentStatus(resumed, context).runs[0], completed);

  const changedPeer = clone(resumed);
  changedPeer.runs[0].final_digest = worldDigest("f");
  assert.throws(() => validateExperimentStatus(changedPeer, context), /terminal run evidence/);
  const reset = clone(resumed);
  Object.assign(reset.runs[1], { state: "pending",
    checkpoint_progress: { state: "unavailable", reason: "not_started" } });
  assert.throws(() => validateExperimentStatus(reset, context), /lifecycle regressed/);
  const foreign = clone(resumed);
  foreign.plan_digest = hash("f");
  assert.throws(() => validateExperimentStatus(foreign, context), /identity or generation/);

  const failedAgain = clone(previous);
  failedAgain.generation += 2;
  failedAgain.runs[1].error_reason = "a different observed failure";
  assert.throws(() => validateExperimentStatus(failedAgain, { previousStatus: previous }), /terminal run evidence/);
  assert.equal(validateExperimentStatus(failedAgain, context).runs[1].error_reason, "a different observed failure");
});

test("two completed arms remain comparable when a separate arm fails", () => {
  const status = statusFixture({ arms: ["control", "treatment", "third"] });
  for (const run of status.runs.filter((row) => row.variant_id === "third")) {
    Object.assign(run, { state: "failed", total_ticks: 0, final_digest: null,
      bundle_path: null, error_reason: "unsupported evaluated state" });
  }
  status.status = "failed"; status.completed_runs = 4; status.failed_runs = 2;
  assert.equal(validateExperimentComparison(comparisonFixture(status), { status }).matched_seeds.length, 2);
});
