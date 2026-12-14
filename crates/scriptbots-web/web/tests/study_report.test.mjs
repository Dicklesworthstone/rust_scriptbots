import test from "node:test";
import assert from "node:assert/strict";
import { MAX_STUDY_REPORT_BYTES, parseSavedStudyReport, renderStudyReport, renderStudyTrajectories } from "../study-report.js";

const hash = (letter) => letter.repeat(64);
const worldDigest = (letter) => letter.repeat(16);
const status = Object.freeze({
  branch_id: "branch-browser-study", checkpoint_id: "ckpt-browser-source",
  branch_name: "browser-study", status: "completed", source_tick: 10, target_tick: 12,
  world_digest_v1: worldDigest("b"), artifact_id: "checkpoint-branch-report",
});
const checkpoint = Object.freeze({
  checkpoint_id: status.checkpoint_id, tick: 10, byte_size: 128, agent_count: 3,
  world_digest_v1: status.world_digest_v1, checksum_blake3: hash("a"),
});

// Explicit contract fixture matching BranchStudyReport schema 4 and its serde
// field names. These hand-computed observations are not real-run science evidence.
function reportFixture() {
  const sample = { tick: 12, population: 3, food_total: 10, births: 0, deaths: 0,
    total_energy: 3, average_health: 1, spike_hits: 0, digest_overall: worldDigest("c") };
  const recovery = { baseline_tick: 10, pre_intervention_population: 3, trough_population: 3,
    trough_tick: 10, final_population: 3, recovered: true, recovery_ratio: 1, recovery_ticks: 1 };
  const control = {
    branch_id: "control", description: "browser-study: unchanged scientific future",
    command_applied_tick: null, first_divergence: null,
    extinction: { extinct: false, extinction_tick: null, min_population: 3, final_population: 3 },
    recovery,
    hysteresis: { integrated_trajectory_deficit: 0, normalized_trajectory_difference: 0,
      terminal_trajectory_gap: 0, hysteresis_index: 0, path_dependence_detected: false },
    effect_sizes: {}, final_digest: worldDigest("c"), terminal_sample: sample,
    bundle_path: "/retained/branches/branch-browser-study/study/bundle_control", bundle_verified: true,
  };
  const effect = (metric, mean, sd) => ({ metric,
    analysis_basis: { kind: "single_seed_trajectory", seed: 42 }, n_samples: 3, mean_diff: mean, sd_diff: sd });
  const treatment = {
    branch_id: "treatment", description: "browser-study: requested intervention",
    command_applied_tick: 10,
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
    bundle_path: "/retained/branches/branch-browser-study/study/bundle_treatment", bundle_verified: true,
  };
  return {
    study_id: status.branch_id, schema_version: 4, base_seed: 42,
    source: { kind: "saved_checkpoint", artifact_path: "source_checkpoint.bin", byte_size: 128, checksum_blake3: hash("a") },
    checkpoint_tick: 10, horizon_ticks: 2, pre_intervention_digest: worldDigest("b"),
    pre_intervention_digest_verified_for_all_branches: true, control_branch_id: "control",
    branch_reports: [control, treatment], summary_markdown: "# Saved study\nDescriptive trajectory comparison.",
  };
}

function input(value = reportFixture(), context = {}) {
  const blob = value instanceof Blob ? value : new Blob([typeof value === "string" ? value : JSON.stringify(value)]);
  return { blob, context: { status, checkpoint,
    artifact: { artifact_id: status.artifact_id, byte_size: blob.size, checksum_sha256: hash("e"),
      relative_path: "branches/" + status.branch_id + "/study/study_report.json" }, ...context } };
}
async function parse(value, context) {
  const prepared = input(value, context);
  return parseSavedStudyReport(prepared.blob, prepared.context);
}

test("schema 4 saved report binds source and separates endpoint deltas from trajectory means", async () => {
  const model = await parse(reportFixture());
  assert.equal(model.studyId, status.branch_id);
  assert.equal(model.checkpointId, checkpoint.checkpoint_id);
  assert.equal(model.seed, "42");
  assert.equal(model.sourceTick, 10);
  assert.equal(model.targetTick, 12);
  assert.equal(model.source.checksumBlake3, checkpoint.checksum_blake3);
  assert.deepEqual(model.endpoints.find((row) => row.metric === "population"), {
    metric: "population", label: "Population", integral: true, control: 3, treatment: 2, difference: -1,
  });
  assert.equal(model.trajectoryComparisons.find((row) => row.metric === "population").meanDifference, -2 / 3);
  assert.equal(model.trajectoryComparisons[0].observations, 3);
  assert.equal(model.arms[1].divergence.tick, 11);
  assert.deepEqual(model.arms[0].recovery, {
    thresholdPopulation: 3, recoveredAtEnd: true, ticksFromTrough: 1, thresholdTick: 11,
  });
  assert.deepEqual(model.arms[1].recovery, {
    thresholdPopulation: 3, recoveredAtEnd: false, ticksFromTrough: null, thresholdTick: null,
  });
  assert.equal(model.arms[0].populationDifference, null);
  assert.deepEqual(model.arms[1].populationDifference, {
    integratedDeficit: 2, normalizedDifference: 2 / 9, terminalGap: 1 / 3,
    residualDeficitFraction: 1, exceedsFivePercent: true,
  });
  assert.ok(Object.isFrozen(model));
  assert.ok(Object.isFrozen(model.arms[1].terminal));
  assert.ok(Object.isFrozen(model.arms[1].recovery));
  assert.ok(Object.isFrozen(model.arms[1].populationDifference));
  assert.throws(() => { model.endpoints[0].difference = 900; }, TypeError);
});

test("reports admit FNV scientific digests without accepting truncated artifact checksums", async () => {
  assert.equal((await parse(reportFixture())).arms[0].terminal.digest, worldDigest("c"));
  for (const invalid of [hash("c"), "c".repeat(15), "c".repeat(17), "C".repeat(16), "g".repeat(16)]) {
    const report = reportFixture();
    report.branch_reports[0].final_digest = invalid;
    report.branch_reports[0].terminal_sample.digest_overall = invalid;
    await assert.rejects(parse(report), /terminal sample digest/);
  }
  const source = reportFixture();
  source.source.checksum_blake3 = worldDigest("a");
  await assert.rejects(parse(source), /saved source checksum/);
  const { blob, context } = input();
  context.artifact.checksum_sha256 = worldDigest("e");
  await assert.rejects(parseSavedStudyReport(blob, context), /downloaded report checksum/);
  await assert.rejects(parse(reportFixture(), { status: { ...status, world_digest_v1: hash("b") } }), /saved world digest/);
});

test("exact full-width u64 seed survives JSON reading and binds every comparison", async () => {
  const wire = JSON.stringify(reportFixture()).replace('"base_seed":42', '"base_seed":18446744073709551615')
    .split('"seed":42').join('"seed":18446744073709551615');
  assert.equal((await parse(wire)).seed, "18446744073709551615");
  await assert.rejects(parse(wire.replace('"base_seed":18446744073709551615', '"base_seed":18446744073709551616')), /exact bounded integer/);
  await assert.rejects(parse(wire.replace('"seed":18446744073709551615', '"seed":18446744073709551614')), /independent-seed statistical inference/);
});

test("retained history can validate a report from its exact completed status without a live checkpoint row", async () => {
  const model = await parse(reportFixture(), { checkpoint: null });
  assert.equal(model.checkpointId, status.checkpoint_id);
  assert.equal(model.worldDigest, status.world_digest_v1);
  await assert.rejects(parse(reportFixture(), { checkpoint: null, status: { ...status, world_digest_v1: worldDigest("f") } }), /selected saved-world study/);
  await assert.rejects(parse(reportFixture(), { checkpoint: { ...checkpoint, agent_count: 4 } }), /population baseline/);
});

test("control-only report produces no invented treatment, differences, or significance", async () => {
  const report = reportFixture();
  report.branch_reports.length = 1;
  const model = await parse(report);
  assert.equal(model.hasTreatment, false);
  assert.equal(model.arms.length, 1);
  assert.deepEqual(model.trajectoryComparisons, []);
  assert.ok(model.endpoints.every((row) => row.treatment === null && row.difference === null));
});

function submittedRequest(changes = {}) {
  return { checkpoint_id: status.checkpoint_id, branch_name: status.branch_name,
    ticks: status.target_tick - status.source_tick,
    intervention: { type: "Drought", params: { region: null, duration_ticks: 1, growth_scale: 0.1 } },
    ...changes };
}

function delayedReportFixture() {
  const report = reportFixture(), treatment = report.branch_reports[1];
  treatment.command_applied_tick = 11;
  treatment.first_divergence.command_applied_tick = 11;
  treatment.first_divergence.tick = 12;
  treatment.recovery.baseline_tick = 11;
  treatment.recovery.trough_tick = 12;
  treatment.effect_sizes = {};
  return report;
}

test("submitted request binds treatment presence and the exact application boundary", async () => {
  assert.equal((await parse(reportFixture(), { request: submittedRequest() })).arms[1].interventionTick, 10);
  assert.equal((await parse(reportFixture(), { request: submittedRequest({ intervention_delay_ticks: 0 }) })).arms[1].interventionTick, 10);
  const delayed = delayedReportFixture();
  assert.equal((await parse(delayed, { request: submittedRequest({ intervention_delay_ticks: 1 }) })).arms[1].interventionTick, 11);
  await assert.rejects(parse(reportFixture(), { request: submittedRequest({ intervention_delay_ticks: 1 }) }), /application boundary differ from the submitted request/);
  await assert.rejects(parse(delayed, { request: submittedRequest() }), /application boundary differ from the submitted request/);
  const controlOnly = reportFixture();
  controlOnly.branch_reports.length = 1;
  assert.equal((await parse(controlOnly, { request: submittedRequest({ intervention: null }) })).hasTreatment, false);
  await assert.rejects(parse(controlOnly, { request: submittedRequest() }), /treatment and application boundary/);
  await assert.rejects(parse(reportFixture(), { request: submittedRequest({ intervention: null }) }), /treatment and application boundary/);
});

function submittedArchiveRequest() {
  return { sessionId: "18446744073709551615", checkpoint_id: status.checkpoint_id,
    checkpoint: { ...checkpoint, checksum_sha256: hash("c"), schema: "scriptbots.host-checkpoint.v1",
      created_at_utc: "2025-01-01T00:00:00Z" },
    branch_name: status.branch_name, ticks: 2, idempotency_key: "inspected-archive-original",
    archive_selection: { cell_id: "9007199254740993", agent_uid: "18446744073709551615",
      genome_hash: hash("d"), source_checksum: checkpoint.checksum_blake3,
      placement_seed: "18446744073709551615" } };
}

test("inspected archive report binds its original source and immediate treatment without inventing genome observations", async () => {
  const request = submittedArchiveRequest();
  const model = await parse(reportFixture(), { request });
  assert.equal(model.arms[1].interventionTick, 10);
  assert.equal(model.source.checksumBlake3, request.archive_selection.source_checksum);
  assert.equal(model.source.byteSize, request.checkpoint.byte_size);
  assert.equal(Object.hasOwn(model, "archiveSelection"), false,
    "Schema 4 reports prove source and observed timing, not an independently reported genome selection");
  assert.equal(request.archive_selection.agent_uid, "18446744073709551615");
  await assert.rejects(parse(delayedReportFixture(), { request }), /treatment and application boundary/);
  const controlOnly = reportFixture();
  controlOnly.branch_reports.length = 1;
  await assert.rejects(parse(controlOnly, { request }), /treatment and application boundary/);
  const differentSource = reportFixture();
  differentSource.source.checksum_blake3 = hash("f");
  await assert.rejects(parse(differentSource, { request, checkpoint: null }), /original archive selection/);
  const differentSize = reportFixture();
  differentSize.source.byte_size++;
  await assert.rejects(parse(differentSize, { request, checkpoint: null }), /original archive selection/);
});

test("inspected archive report refuses malformed original identity and undeclared delay or intervention fields", async () => {
  const changes = [
    (r) => { r.archive_selection.cell_id = 9007199254740992; },
    (r) => { r.archive_selection.agent_uid = "01"; },
    (r) => { r.archive_selection.placement_seed = "18446744073709551616"; },
    (r) => { r.archive_selection.genome_hash = "d".repeat(63); },
    (r) => { r.archive_selection.source_checksum = hash("f"); },
    (r) => { r.archive_selection.extra = true; },
    (r) => { r.checkpoint.schema = "scriptbots.world-checkpoint.v1.3"; },
    (r) => { r.checkpoint.tick = 9; },
    (r) => { r.checkpoint.world_digest_v1 = worldDigest("f"); },
    (r) => { r.intervention_delay_ticks = 0; },
    (r) => { r.intervention = null; },
  ];
  for (const change of changes) {
    const request = submittedArchiveRequest();
    change(request);
    await assert.rejects(parse(reportFixture(), { request }), /submitted archive/);
  }
});

test("inspected archive report captures source and timing before asynchronous file reading", async () => {
  const request = submittedArchiveRequest();
  const { blob, context } = input(reportFixture(), { request, checkpoint: null });
  const read = blob.arrayBuffer.bind(blob);
  let finish;
  blob.arrayBuffer = () => new Promise((resolve) => { finish = async () => resolve(await read()); });
  const pending = parseSavedStudyReport(blob, context);
  request.checkpoint.byte_size++;
  request.checkpoint.checksum_blake3 = hash("f");
  request.archive_selection.source_checksum = hash("f");
  request.intervention_delay_ticks = 1;
  await finish();
  const model = await pending;
  assert.equal(model.source.checksumBlake3, checkpoint.checksum_blake3);
  assert.equal(model.arms[1].interventionTick, 10);
});

test("submitted request source, horizon and delay cannot be substituted", async (t) => {
  const cases = [
    ["different checkpoint", { checkpoint_id: "ckpt-another" }],
    ["different study name", { branch_name: "another-study" }],
    ["missing study name", { branch_name: undefined }],
    ["different horizon", { ticks: 3 }],
    ["string horizon", { ticks: "2" }],
    ["negative delay", { intervention_delay_ticks: -1 }],
    ["fractional delay", { intervention_delay_ticks: 0.5 }],
    ["string delay", { intervention_delay_ticks: "0" }],
    ["null delay", { intervention_delay_ticks: null }],
    ["delay outside horizon", { intervention_delay_ticks: 2 }],
    ["delay without treatment", { intervention: null, intervention_delay_ticks: 1 }],
    ["missing treatment declaration", { intervention: undefined }],
    ["invalid treatment declaration", { intervention: [] }],
  ];
  for (const [label, changes] of cases) await t.test(label, async () => {
    await assert.rejects(parse(reportFixture(), { request: submittedRequest(changes) }), /submitted request differs from the retained study/);
  });
  const undeclared = submittedRequest();
  delete undeclared.intervention;
  await assert.rejects(parse(reportFixture(), { request: undeclared }), /submitted request differs from the retained study/);
  await assert.rejects(parse(reportFixture(), { request: "unknown" }), /submitted request differs from the retained study/);
});

test("retained history accepts observed timing without inventing an original request", async () => {
  for (const request of [null, undefined]) {
    const model = await parse(delayedReportFixture(), { checkpoint: null, request });
    assert.equal(model.arms[1].interventionTick, 11);
    const controlOnly = reportFixture();
    controlOnly.branch_reports.length = 1;
    assert.equal((await parse(controlOnly, { checkpoint: null, request })).hasTreatment, false);
  }
});

test("report parsing captures requested timing before an asynchronous byte read", async () => {
  for (const originalDelay of [0, 1]) {
    const request = submittedRequest({ intervention_delay_ticks: originalDelay });
    const { blob, context } = input(reportFixture(), { request });
    const bytes = await blob.arrayBuffer();
    let release;
    Object.defineProperty(blob, "arrayBuffer", { value: () => new Promise((resolve) => { release = resolve; }) });
    const pending = parseSavedStudyReport(blob, context);
    assert.equal(typeof release, "function");
    request.intervention_delay_ticks = 1 - originalDelay;
    release(bytes);
    if (originalDelay === 0) assert.equal((await pending).arms[1].interventionTick, 10);
    else await assert.rejects(pending, /application boundary differ from the submitted request/);
  }
});

test("arm order is immaterial, while duplicates and absent controls are refused", async () => {
  const report = reportFixture();
  report.branch_reports.reverse();
  assert.deepEqual((await parse(report)).arms.map((arm) => arm.id), ["control", "treatment"]);
  report.branch_reports = [report.branch_reports[0], report.branch_reports[0]];
  await assert.rejects(parse(report), /missing or duplicate study arm/);
  report.branch_reports.length = 1;
  await assert.rejects(parse(report), /missing or duplicate study arm/);
});

test("report identities, bounds, source bytes and terminal digests are never substituted", async (t) => {
  const cases = [
    ["another study", (r) => { r.study_id = "branch-another"; }],
    ["unsupported schema", (r) => { r.schema_version = 3; }],
    ["different saved tick", (r) => { r.checkpoint_tick = 11; }],
    ["different horizon", (r) => { r.horizon_ticks = 3; }],
    ["unverified initial state", (r) => { r.pre_intervention_digest_verified_for_all_branches = false; }],
    ["different source digest", (r) => { r.pre_intervention_digest = worldDigest("f"); }],
    ["different source bytes", (r) => { r.source.byte_size = 129; }],
    ["different source checksum", (r) => { r.source.checksum_blake3 = hash("e"); }],
    ["warmup cannot replace saved source", (r) => { r.source = { kind: "seeded_warmup" }; }],
    ["source traversal", (r) => { r.source.artifact_path = "../source_checkpoint.bin"; }],
    ["wrong final boundary", (r) => { r.branch_reports[1].terminal_sample.tick = 11; }],
    ["digest disagreement", (r) => { r.branch_reports[1].final_digest = worldDigest("f"); }],
    ["unverified bundle", (r) => { r.branch_reports[0].bundle_verified = false; }],
    ["unrelated arm", (r) => { r.branch_reports[1].branch_id = "another"; }],
    ["too many arms", (r) => { r.branch_reports.push(structuredClone(r.branch_reports[1])); }],
  ];
  for (const [label, change] of cases) await t.test(label, async () => {
    const report = reportFixture(); change(report);
    await assert.rejects(parse(report), /Study report refused/);
  });
});

test("status and downloaded artifact must identify the currently selected completed study", async () => {
  const { blob, context } = input();
  for (const wrongStatus of [
    { ...status, status: "running" }, { ...status, status: "stopped" },
    { ...status, source_tick: Number.MAX_SAFE_INTEGER + 1 },
  ]) await assert.rejects(parseSavedStudyReport(blob, { ...context, status: wrongStatus }), /completed, exact study receipt/);
  await assert.rejects(parseSavedStudyReport(blob, { ...context, artifact: { ...context.artifact, artifact_id: "wrong" } }), /selected artifact receipt/);
  await assert.rejects(parseSavedStudyReport(blob, { ...context, artifact: { ...context.artifact, byte_size: blob.size + 1 } }), /selected artifact receipt/);
  await assert.rejects(parseSavedStudyReport(blob, { ...context, artifact: { ...context.artifact, relative_path: "branches/another/study_report.json" } }), /selected artifact receipt/);
});

test("nonfinite, negative, inexact or wrong-type observations are refused", async () => {
  const cases = [
    (r) => { r.branch_reports[0].terminal_sample.food_total = -1; },
    (r) => { r.branch_reports[0].terminal_sample.total_energy = null; },
    (r) => { r.branch_reports[0].terminal_sample.population = 1.5; },
    (r) => { r.branch_reports[0].terminal_sample.population = Number.MAX_SAFE_INTEGER + 1; },
    (r) => { r.branch_reports[0].terminal_sample.average_health = "1"; },
    (r) => { r.schema_version = "4"; },
    (r) => { r.base_seed = "42"; },
  ];
  for (const change of cases) {
    const report = reportFixture(); change(report);
    await assert.rejects(parse(report), /Study report refused/);
  }
  await assert.rejects(parse(JSON.stringify(reportFixture()).replace('"food_total":10', '"food_total":1e309')), /finite bounded number/);
  await assert.rejects(parse(JSON.stringify(reportFixture()).replace('"checkpoint_tick":10', '"checkpoint_tick":10.0')), /exact bounded integer/);
});

test("a single trajectory cannot smuggle replicated confidence intervals or mismatched samples", async () => {
  for (const [field, value] of [["ci_95", [-2, -1]], ["p_value", 0.01], ["cohens_d", 2], ["hedges_g", 2]]) {
    const report = reportFixture();
    report.branch_reports[1].effect_sizes.population[field] = value;
    await assert.rejects(parse(report), /independent-seed statistical inference/);
  }
  const report = reportFixture(), effect = report.branch_reports[1].effect_sizes.population;
  effect.n_samples = 2;
  await assert.rejects(parse(report), /observation count/);
  effect.n_samples = 3;
  effect.analysis_basis = { kind: "independent_paired_replicates", pairs: 3 };
  await assert.rejects(parse(report), /analysis basis/);
});

test("missing recorded effects stay absent rather than becoming zero-valued claims", async () => {
  const report = reportFixture();
  delete report.branch_reports[1].effect_sizes.population;
  const model = await parse(report);
  assert.equal(model.trajectoryComparisons.length, 2);
  assert.ok(model.trajectoryComparisons.every((effect) => effect.metric !== "population"));
  assert.equal(model.endpoints[0].difference, -1);
});

test("first divergence and extinction bind their actual branch and observation boundaries", async () => {
  const changes = [
    (arm) => { arm.first_divergence.branch_id = "control"; },
    (arm) => { arm.first_divergence.tick = 10; },
    (arm) => { arm.first_divergence.control_digest = arm.first_divergence.branch_digest; },
    (arm) => { arm.first_divergence = null; },
    (arm) => { arm.extinction.extinct = true; },
    (arm) => { arm.extinction.final_population = 100; },
    (arm) => { arm.recovery.recovery_ratio = 10; },
  ];
  for (const change of changes) {
    const report = reportFixture(); change(report.branch_reports[1]);
    await assert.rejects(parse(report), /Study report refused/);
  }
});

test("canonical non-hash RNG and absent hydrology divergence evidence remains inspectable", async () => {
  for (const [stage, controlEvidence, branchEvidence] of [
    ["rng", "RngProbe { words: [1, 2, 3, 4] }", "RngProbe { words: [1, 2, 3, 5] }"],
    ["hydrology", "absent", worldDigest("f")],
    ["hydrology", worldDigest("e"), "absent"],
  ]) {
    const report = reportFixture(), first = report.branch_reports[1].first_divergence;
    first.stage = stage;
    first.control_digest = controlEvidence;
    first.branch_digest = branchEvidence;
    const model = await parse(report);
    assert.equal(model.arms[1].divergence.controlEvidence, controlEvidence);
    assert.equal(model.arms[1].divergence.branchEvidence, branchEvidence);
    assert.equal(model.arms[1].divergence.stage, stage);
  }
  for (const invalid of ["", "x".repeat(4097), ["absent"]]) {
    const report = reportFixture();
    report.branch_reports[1].first_divergence.control_digest = invalid;
    await assert.rejects(parse(report), /divergence evidence/);
  }
  const report = reportFixture();
  report.branch_reports[1].first_divergence.control_digest = "absent";
  report.branch_reports[1].first_divergence.branch_digest = "absent";
  await assert.rejects(parse(report), /evidence is identical/);
});

test("a zero-population baseline never becomes a fabricated recovery percentage", async () => {
  const report = reportFixture();
  report.branch_reports.length = 1;
  const arm = report.branch_reports[0];
  arm.extinction = { extinct: true, extinction_tick: 10, min_population: 0, final_population: 3 };
  arm.recovery = { baseline_tick: 10, pre_intervention_population: 0, trough_population: 0,
    trough_tick: 10, final_population: 3, recovered: true, recovery_ratio: 3, recovery_ticks: 1 };
  const model = await parse(report, { checkpoint: null });
  assert.equal(model.arms[0].recoveryRatio, null);
  assert.equal(model.arms[0].firstZeroTick, 10);
  assert.equal(model.arms[0].terminal.population, 3);
  assert.deepEqual(model.arms[0].recovery, {
    thresholdPopulation: 1, recoveredAtEnd: true, ticksFromTrough: 1, thresholdTick: 11,
  });
  const container = containerFixture();
  renderStudyReport(container, model);
  assert.match(container.textContent, /recovery percentage is undefined/);
  assert.match(container.textContent, /recovery threshold and recovery duration are unavailable for this empty baseline/);
  assert.ok(!container.textContent.includes("Recovery threshold:"));
  assert.ok(!container.textContent.includes("First qualifying observation"));
  assert.ok(!container.textContent.includes("300%"));
});

test("recovery retains the observed time from the earliest trough, with no residual terminal deficit", async () => {
  const report = reportFixture(), [control, treatment] = report.branch_reports;
  // At ticks 10..15, control is [3, 3, 3, 3, 3, 3] and treatment is
  // [3, 2, 1, 1, 2, 3]. The first post-trough threshold observation is tick 15.
  report.horizon_ticks = 5;
  control.terminal_sample.tick = 15;
  treatment.terminal_sample.tick = 15;
  treatment.terminal_sample.population = 3;
  treatment.extinction.min_population = 1;
  treatment.extinction.final_population = 3;
  treatment.recovery = { baseline_tick: 10, pre_intervention_population: 3, trough_population: 1,
    trough_tick: 12, final_population: 3, recovered: true, recovery_ratio: 1, recovery_ticks: 3 };
  treatment.hysteresis = { integrated_trajectory_deficit: 6, normalized_trajectory_difference: 1 / 3,
    terminal_trajectory_gap: 0, hysteresis_index: 0, path_dependence_detected: false };
  treatment.effect_sizes = { population: { metric: "population",
    analysis_basis: { kind: "single_seed_trajectory", seed: 42 }, n_samples: 6,
    mean_diff: -1, sd_diff: Math.sqrt(4 / 5) } };
  const model = await parse(report, { status: { ...status, target_tick: 15 } });
  assert.deepEqual(model.arms[1].recovery, {
    thresholdPopulation: 3, recoveredAtEnd: true, ticksFromTrough: 3, thresholdTick: 15,
  });
  const container = containerFixture();
  renderStudyReport(container, model);
  assert.match(container.textContent, /tick 15, 3 tick\(s\) after the trough at tick 12/);
  assert.deepEqual(populationDifferenceRows(container), [
    ["Accumulated control − treatment", "+6 agent-ticks"],
    ["Normalized absolute trajectory difference", fixedDecimal("0.3333333")],
    ["Terminal control − treatment", "0 agents"],
    ["Terminal gap relative to control", "0%"],
    ["Terminal deficit / largest observed deficit", "0"],
    ["Absolute terminal gap above 5%", "No"],
  ]);
});

test("a threshold-met terminal trough has no invented later recovery observation", async () => {
  const report = reportFixture(); report.branch_reports.length = 1;
  const arm = report.branch_reports[0];
  arm.terminal_sample.population = 4;
  arm.extinction.min_population = 4;
  arm.extinction.final_population = 4;
  arm.recovery = { baseline_tick: 10, pre_intervention_population: 5, trough_population: 4,
    trough_tick: 12, final_population: 4, recovered: true, recovery_ratio: 0.8, recovery_ticks: null };
  const model = await parse(report, { checkpoint: null }), container = containerFixture();
  assert.deepEqual(model.arms[0].recovery, {
    thresholdPopulation: 4, recoveredAtEnd: true, ticksFromTrough: null, thresholdTick: null,
  });
  renderStudyReport(container, model);
  assert.match(container.textContent, /Recovery threshold: 4 living agents/);
  assert.match(container.textContent, /final population meets that threshold/);
  assert.match(container.textContent, /no later observation exists to measure a recovery duration/);
  assert.ok(!container.textContent.includes("First qualifying observation"));
  arm.terminal_sample.population = 5;
  arm.extinction.final_population = 5;
  arm.recovery.final_population = 5;
  arm.recovery.recovery_ratio = 1;
  await assert.rejects(parse(report, { checkpoint: null }), /earliest observed minimum/);
});

test("zero terminal control population keeps the signed count but no relative percentage claim", async () => {
  const report = reportFixture(), [control, treatment] = report.branch_reports;
  // Control [3, 1, 0], treatment [3, 2, 2]: accumulated deficit -3,
  // absolute difference sum 3 / control sum 4, terminal deficit -2.
  control.terminal_sample.population = 0;
  control.terminal_sample.total_energy = 0;
  control.terminal_sample.average_health = 0;
  control.extinction = { extinct: true, extinction_tick: 12, min_population: 0, final_population: 0 };
  control.recovery = { baseline_tick: 10, pre_intervention_population: 3, trough_population: 0,
    trough_tick: 12, final_population: 0, recovered: false, recovery_ratio: 0, recovery_ticks: null };
  treatment.hysteresis = { integrated_trajectory_deficit: -3, normalized_trajectory_difference: 0.75,
    terminal_trajectory_gap: -2, hysteresis_index: 0, path_dependence_detected: true };
  treatment.effect_sizes = { population: { metric: "population",
    analysis_basis: { kind: "single_seed_trajectory", seed: 42 }, n_samples: 3, mean_diff: 1, sd_diff: 1 } };
  const model = await parse(report), container = containerFixture();
  assert.equal(model.arms[1].populationDifference.terminalGap, -2);
  renderStudyReport(container, model);
  assert.deepEqual(populationDifferenceRows(container), [
    ["Accumulated control − treatment", "-3 agent-ticks"],
    ["Normalized absolute trajectory difference", fixedDecimal("0.75")],
    ["Terminal control − treatment", "-2 agents"],
    ["Terminal gap relative to control", "Unavailable: the control population is zero."],
    ["Terminal deficit / largest observed deficit", "0"],
    ["Absolute terminal gap above 5%", "Unavailable: the control population is zero."],
  ]);
  assert.ok(!container.textContent.includes("-200%"));
});

test("recovery threshold uses an exact integer ceiling for large supported populations", async () => {
  const report = reportFixture(); report.branch_reports.length = 1;
  const arm = report.branch_reports[0], baseline = 9007199254740991, threshold = 7205759403792793;
  arm.terminal_sample.population = threshold;
  arm.extinction.min_population = threshold;
  arm.extinction.final_population = threshold;
  arm.recovery = { baseline_tick: 10, pre_intervention_population: baseline, trough_population: threshold,
    trough_tick: 12, final_population: threshold, recovered: true,
    recovery_ratio: threshold / baseline, recovery_ticks: null };
  assert.equal((await parse(report, { checkpoint: null })).arms[0].recovery.thresholdPopulation, threshold);
});

test("recovery flags, durations and earliest-trough observations must agree", async (t) => {
  const cases = [
    ["recovery flag below threshold", (r) => { r.branch_reports[1].recovery.recovered = true; }, /recovery flag/],
    ["unrecovered flag above threshold", (r) => { r.branch_reports[0].recovery.recovered = false; }, /recovery flag/],
    ["missing observed duration", (r) => { r.branch_reports[0].recovery.recovery_ticks = null; }, /recovery duration/],
    ["duration despite unrecovered endpoint", (r) => { r.branch_reports[1].recovery.recovery_ticks = 1; }, /recovery duration/],
    ["zero duration", (r) => { r.branch_reports[0].recovery.recovery_ticks = 0; }, /recovery duration/],
    ["fractional duration", (r) => { r.branch_reports[0].recovery.recovery_ticks = 1.5; }, /recovery duration/],
    ["duration beyond observed horizon", (r) => { r.branch_reports[0].recovery.recovery_ticks = 3; }, /recovery duration/],
    ["string duration", (r) => { r.branch_reports[0].recovery.recovery_ticks = "1"; }, /recovery duration/],
    ["delayed first threshold while every observation qualifies", (r) => { r.branch_reports[0].recovery.recovery_ticks = 2; }, /recovery duration/],
    ["later trough tied with baseline", (r) => { r.branch_reports[0].recovery.trough_tick = 11; }, /earliest observed minimum/],
    ["baseline trough below baseline population", (r) => { r.branch_reports[1].recovery.trough_tick = 10; }, /earliest observed minimum/],
    ["first zero disagrees with trough", (r) => {
      r.branch_reports[1].extinction = { extinct: true, extinction_tick: 12, min_population: 0, final_population: 2 };
      r.branch_reports[1].recovery.trough_population = 0;
    }, /earliest observed minimum/],
  ];
  for (const [label, change, reason] of cases) await t.test(label, async () => {
    const report = reportFixture(); change(report);
    await assert.rejects(parse(report), reason);
  });
});

test("population-difference values bind their domains, endpoint pair and recorded mean", async (t) => {
  const cases = [
    ["negative normalized difference", (r) => { r.branch_reports[1].hysteresis.normalized_trajectory_difference = -1; }, /normalized population difference/],
    ["residual fraction above one", (r) => { r.branch_reports[1].hysteresis.hysteresis_index = 1.1; }, /residual population deficit fraction/],
    ["negative residual fraction", (r) => { r.branch_reports[1].hysteresis.hysteresis_index = -0.1; }, /residual population deficit fraction/],
    ["terminal gap from different endpoints", (r) => { r.branch_reports[1].hysteresis.terminal_trajectory_gap = 0.5; }, /paired endpoint observations/],
    ["five-percent marker contradicts gap", (r) => { r.branch_reports[1].hysteresis.path_dependence_detected = false; }, /population difference observations/],
    ["missing residual for positive endpoint deficit", (r) => { r.branch_reports[1].hysteresis.hysteresis_index = 0; }, /population difference observations/],
    ["zero absolute difference with a deficit", (r) => { r.branch_reports[1].hysteresis.normalized_trajectory_difference = 0; }, /population difference observations/],
    ["control has accumulated self-difference", (r) => { r.branch_reports[0].hysteresis.integrated_trajectory_deficit = 1; }, /population difference observations/],
    ["control has normalized self-difference", (r) => { r.branch_reports[0].hysteresis.normalized_trajectory_difference = 0.1; }, /population difference observations/],
    ["integral contradicts paired population mean", (r) => { r.branch_reports[1].hysteresis.integrated_trajectory_deficit = 3; }, /recorded trajectory mean/],
    ["finite mean overflows the accumulated comparison", (r) => { r.branch_reports[1].effect_sizes.population.mean_diff = 1e308; }, /recorded trajectory mean/],
    ["string integral", (r) => { r.branch_reports[1].hysteresis.integrated_trajectory_deficit = "2"; }, /finite bounded number/],
    ["null normalized difference", (r) => { r.branch_reports[1].hysteresis.normalized_trajectory_difference = null; }, /finite bounded number/],
    ["numeric marker", (r) => { r.branch_reports[1].hysteresis.path_dependence_detected = 1; }, /terminal population difference marker/],
  ];
  for (const [label, change, reason] of cases) await t.test(label, async () => {
    const report = reportFixture(); change(report);
    await assert.rejects(parse(report), reason);
  });
  const wire = JSON.stringify(reportFixture()).replace('"normalized_trajectory_difference":0', '"normalized_trajectory_difference":1e309');
  await assert.rejects(parse(wire), /finite bounded number/);
});

test("a historical population difference requires divergence even when endpoints agree", async () => {
  const report = reportFixture();
  const treatment = structuredClone(report.branch_reports[0]);
  treatment.branch_id = "treatment";
  treatment.command_applied_tick = 10;
  treatment.hysteresis.normalized_trajectory_difference = 1 / 3;
  report.branch_reports[1] = treatment;
  await assert.rejects(parse(report), /changed outcomes lack a reported first divergence/);
});

test("oversized, malformed, duplicate-field and excessively nested reports fail before presentation", async () => {
  const oversized = new Blob([new Uint8Array(MAX_STUDY_REPORT_BYTES + 1)]);
  let read = false;
  Object.defineProperty(oversized, "arrayBuffer", { value: async () => { read = true; return new ArrayBuffer(0); } });
  await assert.rejects(parse(oversized), /1 MiB/);
  assert.equal(read, false);
  await assert.rejects(parse(new Blob([new Uint8Array([0xff])])), /UTF-8/);
  await assert.rejects(parse("{"), /JSON/);
  await assert.rejects(parse(JSON.stringify(reportFixture()) + "garbage"), /unexpected data/);
  await assert.rejects(parse(JSON.stringify(reportFixture()).replace('{"study_id":', '{"study_id":"duplicate","study_id":')), /duplicate JSON field/);
  await assert.rejects(parse("[".repeat(30) + "0" + "]".repeat(30)), /structure exceeds/);
  await assert.rejects(parse(JSON.stringify(Array(8193).fill(0))), /structure exceeds/);
  await assert.rejects(parse('{"__proto__":{"polluted":true}}'), /missing or unsupported fields/);
  assert.equal({}.polluted, undefined);
});

class Element {
  constructor(tag, ownerDocument, namespaceURI = null) {
    this.tagName = tag;
    this.ownerDocument = ownerDocument;
    this.namespaceURI = namespaceURI;
    this.children = [];
    this.value = "";
    this.hidden = false;
    this.attributes = new Map();
    this.listeners = new Map();
    this.validationMessage = "";
    this.text = "";
  }
  set textContent(value) { this.text = String(value); this.children = []; }
  get textContent() { return [this.text, ...this.children.map((child) => child.textContent)].filter(Boolean).join(" "); }
  set innerHTML(_) { throw new Error("Report renderer must not execute markup"); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.text = ""; this.children = [...children]; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }
  dispatchEvent(event) {
    for (const listener of this.listeners.get(event.type) ?? []) {
      listener.call(this, { ...event, target: this, currentTarget: this });
    }
    return true;
  }
  setCustomValidity(message) { this.validationMessage = String(message); }
}
function containerFixture() {
  const doc = {
    createElement(tag) { return new Element(tag, doc); },
    createElementNS(namespaceURI, tag) { return new Element(tag, doc, namespaceURI); },
  };
  return new Element("section", doc);
}
function descendants(node) { return [node, ...node.children.flatMap(descendants)]; }

function populationDifferenceRows(container) {
  const table = descendants(container).find((node) => node.tagName === "table"
    && node.children.some((child) => child.tagName === "caption"
      && child.textContent === "Persistent population differences across the recorded interval"));
  assert.ok(table, "the saved report needs its observed population-difference table");
  return table.children.find((node) => node.tagName === "tbody").children
    .map((row) => row.children.map((cell) => cell.textContent));
}

test("rendered outcomes expose the measured recovery threshold and descriptive population differences", async () => {
  const container = containerFixture();
  renderStudyReport(container, await parse(reportFixture()));
  assert.match(container.textContent, /Recovery threshold: 3 living agents \(at least 80% of the baseline, rounded up\)/);
  assert.match(container.textContent, /tick 11, 1 tick\(s\) after the trough at tick 10/);
  assert.match(container.textContent, /No recovery duration is reported because the final population is below the threshold/);
  assert.deepEqual(populationDifferenceRows(container), [
    ["Accumulated control − treatment", "+2 agent-ticks"],
    ["Normalized absolute trajectory difference", fixedDecimal("0.2222222")],
    ["Terminal control − treatment", "+1 agents"],
    ["Terminal gap relative to control", "+" + fixedDecimal("33.33333") + "%"],
    ["Terminal deficit / largest observed deficit", "1"],
    ["Absolute terminal gap above 5%", "Yes"],
  ]);
  assert.match(container.textContent, /whole recorded interval, including the shared boundary and any ticks before the intervention/);
  assert.match(container.textContent, /do not establish causality, irreversible change or statistical significance/);
});

test("report rendering uses safe text, measured endpoint labels and exact provenance", async () => {
  const report = reportFixture();
  report.summary_markdown = "<img src=x onerror=alert(1)>";
  report.branch_reports[1].first_divergence.stage = "<script>untrusted lane</script>";
  const model = await parse(report), container = containerFixture();
  renderStudyReport(container, model);
  const nodes = descendants(container), text = container.textContent;
  assert.equal(container.hidden, false);
  assert.equal(nodes.filter((node) => node.tagName === "table").length, 3);
  assert.ok(nodes.every((node) => !["img", "script", "a"].includes(node.tagName)));
  assert.match(text, /Δ treatment − control/);
  assert.match(text, /Births in final tick/);
  assert.match(text, /one starting seed/);
  assert.match(text, /independent-seed confidence intervals and significance tests are unavailable/);
  assert.ok(text.includes(model.worldDigest));
  assert.ok(text.includes(model.artifact.checksumSha256));
  assert.ok(text.includes("<script>untrusted lane</script>"));
  assert.ok(!text.includes("onerror"));
  renderStudyReport(container, null);
  assert.equal(container.hidden, true);
  assert.equal(container.children.length, 0);
});

test("control-only presentation omits the treatment column", async () => {
  const report = reportFixture(); report.branch_reports.length = 1;
  const container = containerFixture();
  renderStudyReport(container, await parse(report));
  assert.equal(descendants(container).filter((node) => node.tagName === "table").length, 1);
  assert.ok(!container.textContent.includes("Δ treatment"));
  assert.match(container.textContent, /one unchanged future/);
});


// These independent, hand-calculated samples exercise presentation only.
// They are not a claim that a scientific run or checkpoint was executed here.
function trajectoryFixture({ treatment = true, zero = false } = {}) {
  const samples = (rows, finalDigest) => Object.freeze(rows.map(([tick, population, food, energy, health], index) =>
    Object.freeze({ tick, population: zero ? 0 : population, food_total: zero ? 0 : food,
      total_energy: zero ? 0 : energy, average_health: zero ? 0 : health,
      births: 0, deaths: 0, spike_hits: 0,
      digest: worldDigest(index === 2 ? finalDigest : String(index + 1)) })));
  const arm = (id, label, rows, finalDigest, letter) => Object.freeze({
    id, label, artifact: Object.freeze({ id: "artifact-" + id,
      relativePath: "branches/browser-study/study/timeseries_" + id + ".csv",
      byteSize: 512, checksumSha256: hash(letter) }),
    samples: samples(rows, finalDigest),
  });
  const arms = [arm("control", "Control",
    [[10, 3, 10.125, 3, 0.8], [11, 2, 9.5, 2.25, 0.75], [12, 2, 8.25, 1.5, 0.5]], "3", "a")];
  if (treatment) arms.push(arm("treatment", "Treatment",
    [[10, 3, 10.125, 3, 0.8], [11, 2, 9.5, 2.25, 0.75], [12, 1, 4.125, 1.625, 0.4]], "4", "b"));
  return Object.freeze({ studyId: "browser-study", checkpointId: "saved-world",
    sourceTick: 10, targetTick: 12, horizonTicks: 2,
    interventionTick: treatment ? 11 : null, hasTreatment: treatment,
    decimalPlaces: 4, arms: Object.freeze(arms) });
}

function trajectoryControl(container, label) {
  const node = descendants(container).find((item) => item.getAttribute("aria-label") === label);
  assert.ok(node, "missing accessible trajectory control: " + label);
  return node;
}
function trajectoryButton(container, label) {
  return descendants(container).find((item) => item.tagName === "button" && item.textContent === label);
}
function trajectoryRows(container) {
  const body = descendants(container).find((item) => item.tagName === "tbody");
  assert.ok(body, "the selected tick needs an exact-values table");
  return body.children.map((row) => row.children.map((cell) => cell.textContent));
}
function trajectoryCurves(container) {
  return descendants(container).filter((item) => item.getAttribute("class") === "trajectory-curve");
}
function trajectoryPoints(curve) {
  const path = curve.getAttribute("d");
  assert.equal(typeof path, "string");
  assert.ok(!/NaN|Infinity|undefined/.test(path), "chart coordinates must remain finite");
  return [...path.matchAll(/[ML](-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)/g)]
    .map((match) => [Number(match[1]), Number(match[2])]);
}
function fixedDecimal(literal) {
  const separator = new Intl.NumberFormat().formatToParts(1.5).find((part) => part.type === "decimal").value;
  return literal.replace(".", separator);
}
function chooseTrajectoryMetric(container, key) {
  const select = trajectoryControl(container, "Trajectory metric");
  select.value = key;
  select.dispatchEvent({ type: "change" });
  return select;
}

test("trajectory explorer starts at the final recorded tick with exact values, differences and every sample", () => {
  const model = trajectoryFixture(), container = containerFixture();
  renderStudyTrajectories(container, model);
  assert.equal(container.hidden, false);
  const metric = trajectoryControl(container, "Trajectory metric");
  assert.deepEqual(metric.children.map((option) => option.value),
    ["population", "food_total", "total_energy", "average_health"]);
  assert.equal(metric.value, "population");
  const slider = trajectoryControl(container, "Recorded tick offset");
  const tick = trajectoryControl(container, "Recorded tick");
  assert.deepEqual([slider.min, slider.max, slider.step, slider.value], ["0", "2", "1", "2"]);
  assert.deepEqual([tick.min, tick.max, tick.step, tick.value], ["10", "12", "1", "12"]);
  assert.deepEqual(trajectoryRows(container), [
    ["Population", "2", "1", "-1"],
    ["Ground food", fixedDecimal("8.2500"), fixedDecimal("4.1250"), fixedDecimal("-4.1250")],
    ["Total energy", fixedDecimal("1.5000"), fixedDecimal("1.6250"), fixedDecimal("+0.1250")],
    ["Average health", fixedDecimal("0.5000"), fixedDecimal("0.4000"), fixedDecimal("-0.1000")],
  ]);
  const chart = descendants(container).find((node) => node.tagName === "svg");
  assert.equal(chart.namespaceURI, "http://www.w3.org/2000/svg");
  assert.equal(chart.getAttribute("aria-label"), "Population recorded at every tick; exact values follow the chart");
  assert.equal(descendants(chart).find((node) => node.tagName === "title").textContent, "Population from tick 10 to 12");
  const curves = trajectoryCurves(container);
  assert.equal(curves.length, 2);
  const control = trajectoryPoints(curves[0]), treatment = trajectoryPoints(curves[1]);
  assert.equal(control.length, 3);
  assert.equal(treatment.length, 3);
  assert.deepEqual(control.map(([x]) => x), treatment.map(([x]) => x));
  assert.ok(control[0][0] < control[1][0] && control[1][0] < control[2][0]);
  assert.notEqual(control[0][1], control[1][1], "the second recorded value must not repeat the first");
  assert.notEqual(control[2][1], treatment[2][1], "different observed endpoints must remain distinct");
  const selected = descendants(chart).find((node) => node.getAttribute("class") === "trajectory-selected-tick");
  const intervention = descendants(chart).find((node) => node.getAttribute("class") === "trajectory-intervention");
  assert.equal(Number(selected.getAttribute("x1")), control[2][0]);
  assert.equal(Number(intervention.getAttribute("x1")), control[1][0]);
  for (const arm of model.arms) {
    assert.ok(container.textContent.includes(arm.artifact.relativePath));
    assert.ok(container.textContent.includes(arm.artifact.checksumSha256));
  }
});

test("trajectory controls inspect exact ticks, respect endpoints and preserve data while rejecting invalid tick input", () => {
  const model = trajectoryFixture(), original = JSON.stringify(model), container = containerFixture();
  renderStudyTrajectories(container, model);
  const previous = trajectoryButton(container, "Previous tick"), next = trajectoryButton(container, "Next tick");
  const slider = trajectoryControl(container, "Recorded tick offset"), tick = trajectoryControl(container, "Recorded tick");
  assert.equal(previous.disabled, false);
  assert.equal(next.disabled, true);
  previous.dispatchEvent({ type: "click" });
  assert.equal(tick.value, "11");
  assert.deepEqual(trajectoryRows(container)[0], ["Population", "2", "2", "0"]);
  previous.dispatchEvent({ type: "click" });
  assert.equal(tick.value, "10");
  assert.equal(previous.disabled, true);
  assert.equal(next.disabled, false);
  assert.deepEqual(trajectoryRows(container)[0], ["Population", "3", "3", "0"]);
  previous.dispatchEvent({ type: "click" });
  assert.equal(tick.value, "10");
  next.dispatchEvent({ type: "click" });
  next.dispatchEvent({ type: "click" });
  assert.equal(tick.value, "12");
  assert.equal(next.disabled, true);
  slider.value = "0";
  slider.dispatchEvent({ type: "input" });
  assert.equal(tick.value, "10");
  trajectoryButton(container, "Intervention tick").dispatchEvent({ type: "click" });
  assert.equal(tick.value, "11");
  assert.equal(slider.value, "1");
  assert.match(container.textContent, /intervention boundary/);
  const before = trajectoryRows(container);
  for (const invalid of ["9", "13", "11.5", "11e0", "011", "9007199254740992", ""]) {
    tick.value = invalid;
    tick.dispatchEvent({ type: "change" });
    assert.ok(tick.validationMessage.length > 0, "invalid tick needs an accessible validity error");
    assert.equal(slider.value, "1");
    assert.deepEqual(trajectoryRows(container), before);
  }
  tick.value = "12";
  tick.dispatchEvent({ type: "change" });
  assert.equal(tick.validationMessage, "");
  assert.equal(slider.value, "2");
  assert.deepEqual(trajectoryRows(container)[0], ["Population", "2", "1", "-1"]);
  assert.equal(JSON.stringify(model), original);
});

test("changing the trajectory metric redraws its actual values without changing the inspected tick or table", () => {
  const container = containerFixture();
  renderStudyTrajectories(container, trajectoryFixture());
  const slider = trajectoryControl(container, "Recorded tick offset");
  slider.value = "1";
  slider.dispatchEvent({ type: "input" });
  const rows = trajectoryRows(container), paths = new Set();
  for (const [key, label] of [["population", "Population"], ["food_total", "Ground food"],
    ["total_energy", "Total energy"], ["average_health", "Average health"]]) {
    chooseTrajectoryMetric(container, key);
    const chart = descendants(container).find((node) => node.tagName === "svg");
    assert.equal(chart.getAttribute("aria-label"), label + " recorded at every tick; exact values follow the chart");
    assert.equal(trajectoryControl(container, "Recorded tick").value, "11");
    assert.deepEqual(trajectoryRows(container), rows);
    paths.add(trajectoryCurves(container)[0].getAttribute("d"));
  }
  assert.equal(paths.size, 4, "different metrics must not reuse one metric's curve");
  const before = trajectoryCurves(container)[0].getAttribute("d");
  const select = chooseTrajectoryMetric(container, "unsupported_metric");
  assert.equal(select.value, "average_health");
  assert.equal(trajectoryCurves(container)[0].getAttribute("d"), before);
  assert.equal(trajectoryControl(container, "Recorded tick").value, "11");
});

test("trajectory selection survives the same model, stays local to its container, and resets for replacement or clearing", () => {
  const model = trajectoryFixture(), container = containerFixture(), other = containerFixture();
  renderStudyTrajectories(container, model);
  renderStudyTrajectories(other, model);
  chooseTrajectoryMetric(container, "average_health");
  const tick = trajectoryControl(container, "Recorded tick");
  tick.value = "10";
  tick.dispatchEvent({ type: "change" });
  renderStudyTrajectories(container, model);
  assert.equal(trajectoryControl(container, "Trajectory metric").value, "average_health");
  assert.equal(trajectoryControl(container, "Recorded tick").value, "10");
  assert.equal(trajectoryControl(other, "Recorded tick").value, "12");
  assert.equal(trajectoryControl(other, "Trajectory metric").value, "population");
  renderStudyTrajectories(container, { ...model, studyId: "replacement-study" });
  assert.equal(trajectoryControl(container, "Trajectory metric").value, "population");
  assert.equal(trajectoryControl(container, "Recorded tick").value, "12");
  renderStudyTrajectories(container, null);
  assert.equal(container.hidden, true);
  assert.deepEqual(container.children, []);
  renderStudyTrajectories(container, model);
  assert.equal(container.hidden, false);
  assert.equal(trajectoryControl(container, "Recorded tick").value, "12");
});

test("all-zero trajectories remain finite, flat and exactly zero for every displayed metric", () => {
  const container = containerFixture();
  renderStudyTrajectories(container, trajectoryFixture({ zero: true }));
  for (const key of ["population", "food_total", "total_energy", "average_health"]) {
    chooseTrajectoryMetric(container, key);
    for (const curve of trajectoryCurves(container)) {
      const points = trajectoryPoints(curve);
      assert.equal(points.length, 3);
      assert.ok(points.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y)));
      assert.equal(new Set(points.map(([, y]) => y)).size, 1);
    }
  }
  const rows = trajectoryRows(container);
  assert.deepEqual(rows[0], ["Population", "0", "0", "0"]);
  for (const row of rows.slice(1)) assert.deepEqual(row.slice(1),
    [fixedDecimal("0.0000"), fixedDecimal("0.0000"), fixedDecimal("0.0000")]);
});

test("control-only trajectories expose no treatment column, effect or intervention control", () => {
  const container = containerFixture();
  renderStudyTrajectories(container, trajectoryFixture({ treatment: false }));
  assert.equal(trajectoryCurves(container).length, 1);
  assert.equal(trajectoryButton(container, "Intervention tick"), undefined);
  assert.ok(!descendants(container).some((node) => node.getAttribute("class") === "trajectory-intervention"));
  assert.ok(trajectoryRows(container).every((row) => row.length === 2));
  assert.deepEqual(trajectoryRows(container)[0], ["Population", "2"]);
  assert.ok(!container.textContent.includes("Treatment"));
  assert.ok(!container.textContent.includes("Δ treatment"));
});

test("trajectory labels and artifact provenance remain literal text, never executable markup", () => {
  const model = structuredClone(trajectoryFixture()), container = containerFixture();
  const marker = "<img src=x onerror=unexpected()>";
  model.arms[0].label = "Control " + marker;
  model.arms[0].artifact.relativePath = "branches/" + marker + "/timeseries_control.csv";
  renderStudyTrajectories(container, model);
  assert.ok(container.textContent.includes(marker));
  assert.ok(container.textContent.includes(model.arms[0].artifact.relativePath));
  assert.ok(descendants(container).every((node) => !["img", "script", "iframe", "a"].includes(node.tagName)));
  assert.equal(trajectoryCurves(container).length, 2);
});
