import assert from "node:assert/strict";
import test from "node:test";
import { webcrypto } from "node:crypto";
import { captureLocalStudy, runLocalStudy, replayLocalStudyArm, createLocalStudyFile, readLocalStudyFile, readLocalStudyReference,
  compareTerminalDigest, validateLocalStudyJob, validateLocalStudyResult, validateLocalStudySchedule,
  MAX_LOCAL_STUDY_FILE_BYTES, MAX_STUDY_INTERVENTIONS } from "../local-study.js";
import { attachLocalStudy } from "../local-study-view.js";

if (!globalThis.crypto) Object.defineProperty(globalThis, "crypto", { value: webcrypto });

const action = { kind: "drought", region: { shape: "all" }, ticks: 5, growth_scale: 0.1 };
const captureOne = (owner, action, ticks, limit, delayTicks = 0) =>
  captureLocalStudy(owner, [{ delayTicks, action }], ticks, limit);

function fixture(maxBatch = 16) {
  const bytes = Uint8Array.of(9, 2);
  let checkpointCalls = 0;
  const released = [];
  function owner() {
    let tick = 71, control = 3, staged = false, committed = false, energy = 1;
    let appliedAt = null;
    const identity = () => ({ sessionId: "340282366920938463463374607431768211455", tick: String(tick),
      scientificRevision: String(tick), controlRevision: String(control), configRevision: "0",
      publicationRevision: String(tick + control) });
    const receipt = () => ({ schema: "scriptbots.browser-intervention-receipt.v1", commandId: "d".repeat(32),
      applicationState: "applied", journalState: committed ? "committed_volatile" : "pending",
      admissionSequence: "4", applicationBoundary: appliedAt,
      source: { ...identity(), epoch: "2", paused: true }, ownerError: null, message: null, messageTruncated: false });
    return {
      frame: () => ({ identity: identity(), playback: { paused: true }, snapshot: { epoch: "2", tick,
        summary: { agentCount: 12, averageEnergy: energy, averageHealth: 0.5 } } }),
      ownerStatus: () => ({ health: "healthy", lifecycle: "running", identity: identity() }),
      checkpoint() { checkpointCalls++; return bytes; },
      intervene(request) {
        assert.deepEqual(request.intervention, action);
        assert.equal(request.expectedControlRevision, String(control));
        assert.equal(request.sessionId, identity().sessionId);
        control++; staged = true;
        appliedAt = { tick: String(tick), scientificRevision: String(tick), controlRevision: String(control), configRevision: "0" };
        return receipt();
      },
      drive(elapsed) { assert.equal(elapsed, 0); committed = true; },
      interventionStatus(commandId) { assert.equal(commandId, receipt().commandId); return receipt(); },
      tick(count) {
        assert.ok(count > 0 && count <= maxBatch);
        assert.ok(!staged || committed);
        tick += count;
        control += count;
        energy += (staged ? -1 : 1) * count;
      },
      free() { released.push(tick); },
    };
  }
  const live = owner();
  return { bytes, live, owner, released, captures: () => checkpointCalls };
}

// A controlled owner with noncommuting actions makes execution order observable.
// These simple measurement updates test scheduling, not native ecological physics.
function scheduleFixture({ failAt = null, startTick = 71 } = {}) {
  const bytes = Uint8Array.of(9, 2), released = [], submissions = [];
  let captures = 0;
  function owner() {
    let tick = startTick, control = 3, energy = 1, sequence = 0, committed = false, pending = [];
    const epoch = () => String(2 + Math.floor(tick / 10000) - Math.floor(startTick / 10000));
    let current = null;
    const identity = () => ({ sessionId: "340282366920938463463374607431768211455", tick: String(tick),
      scientificRevision: String(tick), controlRevision: String(control), configRevision: "0",
      publicationRevision: String(tick + control) });
    const receipt = () => ({ schema: "scriptbots.browser-intervention-receipt.v1", commandId: sequence.toString(16).padStart(32, "0"),
      applicationState: "applied", journalState: sequence === failAt ? "failed" : committed ? "committed_volatile" : "pending",
      admissionSequence: String(control), applicationBoundary: current,
      source: { ...identity(), epoch: epoch(), paused: true }, ownerError: null, message: null, messageTruncated: false });
    return {
      frame: () => ({ identity: identity(), playback: { paused: true }, snapshot: { epoch: epoch(), tick,
        summary: { agentCount: 12, averageEnergy: energy, averageHealth: 0.5 } } }),
      ownerStatus: () => ({ health: "healthy", lifecycle: "running", identity: identity() }),
      checkpoint() { captures++; return bytes.slice(); },
      intervene(request) {
        assert.equal(request.epoch, epoch());
        assert.equal(request.expectedControlRevision, String(control), "each action must use the newly observed owner authority");
        assert.equal(request.sessionId, identity().sessionId);
        assert.ok(sequence === 0 || committed, "the previous receipt must settle before another action");
        sequence++;
        control++;
        committed = false;
        pending.push(structuredClone(request.intervention));
        submissions.push({ tick, control, action: structuredClone(request.intervention) });
        current = { tick: String(tick), scientificRevision: String(tick), controlRevision: String(control), configRevision: "0" };
        return receipt();
      },
      drive(elapsed) { assert.equal(elapsed, 0); committed = true; },
      interventionStatus(commandId) { assert.equal(commandId, receipt().commandId); return receipt(); },
      tick(count) {
        assert.ok(count > 0 && count <= 32);
        assert.ok(!pending.length || committed);
        for (const command of pending) {
          if (command.kind === "bloom") energy += command.amount;
          else if (command.kind === "meteor") energy *= 1 - command.scorch;
        }
        pending = [];
        energy += count;
        tick += count;
        control += count;
      },
      free() { released.push(tick); },
    };
  }
  return { bytes, live: owner(), owner, released, submissions, captures: () => captures };
}

const multiSchedule = () => [
  { delayTicks: 2, action: { kind: "bloom", region: { shape: "all" }, amount: 10 } },
  { delayTicks: 2, action: { kind: "meteor", region: { shape: "all" }, lethality: 0, scorch: 0.5 } },
  { delayTicks: 7, action: { kind: "bloom", region: { shape: "all" }, amount: 2 } },
];

test("ordered multi-phase treatments use exact boundaries and fresh authority for same-tick actions", () => {
  const f = scheduleFixture();
  const job = captureLocalStudy(f.live, multiSchedule(), 10, 1024);
  const result = runLocalStudy(job, f.owner);
  assert.deepEqual(f.submissions.map(({ tick, control, action }) => [tick, control, action.kind]),
    [[73, 6, "bloom"], [73, 7, "meteor"], [78, 13, "bloom"]]);
  assert.deepEqual(result.treatment.receipts.map(receipt => receipt.applicationBoundary.tick), ["73", "73", "78"]);
  assert.deepEqual(result.control.receipts, []);
  assert.equal(result.control.end.averageEnergy, 11);
  assert.equal(result.treatment.end.averageEnergy, 16.5);
  assert.equal(result.difference.averageEnergy, 5.5);
  assert.deepEqual(result.control.samples.slice(0, 3), result.treatment.samples.slice(0, 3));
  assert.equal(result.control.samples[2].tick, "73", "the boundary observation precedes its queued actions");
  assert.deepEqual(f.released, [81, 81]);
  assert.equal(f.live.frame().identity.tick, "71");
  assert.ok(Object.isFrozen(validateLocalStudyResult(result, job)));

  const reversed = multiSchedule();
  [reversed[0], reversed[1]] = [reversed[1], reversed[0]];
  const other = scheduleFixture();
  const changed = runLocalStudy(captureLocalStudy(other.live, reversed, 10, 1024), other.owner);
  assert.equal(changed.treatment.end.averageEnergy, 21.5, "same-tick order is scientifically observable and cannot be sorted away");
  assert.throws(() => validateLocalStudyResult(changed, job), /selected source or intervention/);
});

test("a checkpoint study can stage treatments before, at and after an epoch rollover", () => {
  const f = scheduleFixture({ startTick: 9998 });
  const schedule = [1, 2, 3].map(delayTicks => ({ delayTicks, action }));
  const job = captureLocalStudy(f.live, schedule, 5, 1024);
  const result = validateLocalStudyResult(runLocalStudy(job, f.owner), job);
  assert.deepEqual(result.treatment.receipts.map(receipt => [receipt.source.tick, receipt.source.epoch]),
    [["9999", "2"], ["10000", "3"], ["10001", "3"]]);
  assert.equal(result.control.finalTick, "10003");
  assert.equal(result.treatment.finalTick, "10003");
  assert.equal(f.live.frame().identity.tick, "9998");
  const overflow = { ...job, source: { ...job.source, epoch: "18446744073709551615" } };
  assert.throws(() => validateLocalStudyJob(overflow), /exact canonical/);
  const stale = structuredClone(result);
  stale.treatment.receipts[1].source.epoch = "2";
  assert.throws(() => validateLocalStudyResult(stale, job), /requested scientific tick/);
});

test("exact study review reconstructs a selected arm and refuses frames from an unverified interval", () => {
  const f = scheduleFixture();
  const job = captureLocalStudy(f.live, multiSchedule(), 160, 1024);
  const restore = () => {
    const owner = f.owner();
    owner.scientificDigest = () => {
      const { tick, summary } = owner.frame().snapshot;
      return { tick, schema: "scriptbots.world-digest.v1.6", algorithm: "fnv1a64-v0",
        overall: Math.round(summary.averageEnergy * 1000).toString(16).padStart(16, "0"),
        evaluator_state_covered: true, factory_state_covered: true };
    };
    return owner;
  };
  const result = runLocalStudy(job, restore);
  const seek = (arm, tick, expected = result) => {
    const pending = replayLocalStudyArm(job, expected, arm, tick, restore, owner => owner.frame());
    let step;
    do { step = pending.next(); } while (!step.done);
    return step.value;
  };
  const control = seek("control", "75"), treatment = seek("treatment", "75");
  assert.equal(control.snapshot.summary.averageEnergy, 5);
  assert.notEqual(treatment.snapshot.summary.averageEnergy, control.snapshot.summary.averageEnergy);
  assert.equal(seek("treatment", "73").snapshot.summary.averageEnergy, 3, "same-tick actions follow the observation");
  assert.deepEqual(seek("treatment", "75"), treatment);
  assert.equal(f.live.frame().identity.tick, "71");
  assert.deepEqual(f.released, Array(6).fill(231), "even an early seek verifies the recorded terminal owner");
  const altered = structuredClone(result);
  altered.treatment.terminalDigest.overall = "ffffffffffffffff";
  assert.throws(() => seek("treatment", "71", altered), /terminal scientific digest differs/);
  const changedSample = structuredClone(result);
  changedSample.treatment.samples.at(-2).averageEnergy += 0.5;
  assert.throws(() => seek("treatment", "74", changedSample), /measurements differ/);
  altered.treatment.terminalDigest.evaluatorStateCovered = false;
  assert.throws(() => seek("treatment", "71", altered), /covering all/);
  assert.throws(() => seek("treatment", "232"), /outside/);
  const cancelled = replayLocalStudyArm(job, result, "treatment", "75", restore, owner => owner.frame());
  assert.equal(cancelled.next().done, false);
  cancelled.return();
  assert.ok(f.released.at(-1) < 231);
});

test("a missing or excessive epoch increment invalidates an independently restored arm", () => {
  for (const wrongEpoch of ["2", "4"]) {
    const f = scheduleFixture({ startTick: 9999 });
    const job = captureLocalStudy(f.live, [{ delayTicks: 1, action }], 2, 1024);
    assert.throws(() => runLocalStudy(job, () => {
      const owner = f.owner();
      const frame = owner.frame;
      owner.frame = () => {
        const observed = frame();
        if (observed.snapshot.tick >= 10000) observed.snapshot.epoch = wrongEpoch;
        return observed;
      };
      return owner;
    }), /did not reach its requested scientific tick/);
    assert.deepEqual(f.released, [10000]);
  }
});

test("schedule admission bounds count, timing, exact shape and order before capturing or restoring", () => {
  const f = fixture(), valid = multiSchedule();
  for (const schedule of [null, {}, [], Array(17).fill(valid[0]),
    [valid[2], valid[0]], [{ ...valid[0], delayTicks: -1 }], [{ ...valid[0], delayTicks: 10 }],
    [{ ...valid[0], delayTicks: 1.5 }], [{ ...valid[0], delayTicks: "2" }],
    [{ ...valid[0], extra: true }], [{ delayTicks: 0 }],
    [{ delayTicks: 0, action: { kind: "bloom", region: { shape: "all" }, amount: Infinity } }]]) {
    assert.throws(() => captureLocalStudy(f.live, schedule, 10, 1024));
    const source = { ...f.live.frame().identity, epoch: "2" };
    assert.throws(() => runLocalStudy({ bytes: f.bytes, source, ticks: 10, schedule },
      () => assert.fail("invalid schedules must not restore an owner")));
  }
  assert.equal(f.captures(), 0);
  const selected = validateLocalStudySchedule(valid, 10);
  valid[0].action.amount = 99;
  assert.equal(selected[0].action.amount, 10);
  assert.ok(Object.isFrozen(selected[0].action.region));
});

test("the complete sixteen-action schedule retains every boundary within the trajectory bound", () => {
  for (const delays of [Array.from({ length: MAX_STUDY_INTERVENTIONS }, (_, i) => 1 + 32 * i),
    Array(MAX_STUDY_INTERVENTIONS).fill(511), Array(MAX_STUDY_INTERVENTIONS).fill(0)]) {
    const f = scheduleFixture();
    const schedule = delays.map(delayTicks => ({ delayTicks,
      action: { kind: "bloom", region: { shape: "all" }, amount: 0.25 } }));
    const job = captureLocalStudy(f.live, schedule, 512, 1024);
    const result = runLocalStudy(job, f.owner);
    assert.equal(result.treatment.receipts.length, MAX_STUDY_INTERVENTIONS);
    assert.ok(result.control.samples.length <= 33);
    const ticks = result.control.samples.map(row => row.tick);
    assert.deepEqual(ticks, result.treatment.samples.map(row => row.tick));
    assert.equal(ticks.at(-1), "583");
    assert.ok(delays.every(delay => ticks.includes(String(71 + delay))));
    assert.equal(result.difference.averageEnergy, 4);
    validateLocalStudyResult(result, job);
  }
});

test("a later uncommitted treatment stops all subsequent work and releases both independent owners", () => {
  const f = scheduleFixture({ failAt: 2 });
  const job = captureLocalStudy(f.live, multiSchedule(), 10, 1024);
  assert.throws(() => runLocalStudy(job, f.owner), /requested scientific tick/);
  assert.deepEqual(f.submissions.map(value => value.tick), [73, 73]);
  assert.deepEqual(f.released, [81, 73]);
  assert.equal(f.live.frame().identity.tick, "71");
});

test("a multi-action result requires the complete ordered distinct command receipts", () => {
  const f = scheduleFixture(), job = captureLocalStudy(f.live, multiSchedule(), 10, 1024);
  const result = runLocalStudy(job, f.owner);
  for (const mutate of [
    value => { value.treatment.receipts.pop(); },
    value => { value.treatment.receipts[0].applicationBoundary.scientificRevision = "0"; },
    value => { value.treatment.receipts[1] = value.treatment.receipts[0]; },
    value => { [value.treatment.receipts[0], value.treatment.receipts[1]] = [value.treatment.receipts[1], value.treatment.receipts[0]]; },
    value => { value.treatment.receipts[2].commandId = value.treatment.receipts[0].commandId; },
    value => { value.treatment.receipts[2].admissionSequence = "1"; },
    value => { value.treatment.receipts[2].journalState = "failed"; },
    value => { value.treatment.receipts[2].applicationBoundary.tick = "77"; },
    value => { value.treatment.receipts[2].source.tick = "79"; },
    value => { value.treatment.receipts[2].source.epoch = "3"; },
    value => { value.treatment.receipts[2].source.paused = false; },
    value => { value.treatment.receipts[2].source.publicationRevision = "79"; },
    value => { value.treatment.receipts[1].source.scientificRevision = "79"; },
    value => { value.treatment.receipts[1].source.configRevision = "2"; value.treatment.receipts[2].source.configRevision = "1"; },
    value => { value.treatment.receipts[1].source.controlRevision = "14"; },
    value => { value.treatment.receipts[2].applicationBoundary.scientificRevision = "72"; },
    value => {
      value.treatment.receipts[1].source.configRevision = "2";
      value.treatment.receipts[1].applicationBoundary.configRevision = "2";
      value.treatment.receipts[2].source.configRevision = "3";
      value.treatment.receipts[2].applicationBoundary.configRevision = "1";
    },
  ]) {
    const changed = structuredClone(result);
    mutate(changed);
    assert.throws(() => validateLocalStudyResult(changed, job));
  }
});

test("the same paused cut feeds independent arms and only the treatment receives a command", () => {
  const f = fixture(), progress = [];
  const job = captureOne(f.live, action, 35, 65536);
  let arms = 0;
  const result = runLocalStudy(job, bytes => {
    assert.equal(bytes, f.bytes);
    assert.equal(arms++, f.released.length, "only one restored owner exists at a time");
    return f.owner();
  }, (...value) => progress.push(value));
  assert.equal(f.captures(), 1);
  assert.deepEqual(f.released, [106, 106]);
  assert.equal(f.live.frame().identity.tick, "71");
  assert.equal(f.live.frame().identity.controlRevision, "3");
  const ticks = result.control.samples.map(row => row.tick);
  assert.deepEqual(ticks, result.treatment.samples.map(row => row.tick));
  assert.deepEqual(ticks, ["71", ...Array.from({ length: 17 }, (_, i) => String(73 + 2 * i)), "106"]);
  assert.equal(result.treatment.samples[1].averageEnergy - result.control.samples[1].averageEnergy, -4);
  assert.deepEqual(result.control.receipts, []);
  assert.equal(result.treatment.receipts[0].journalState, "committed_volatile");
  assert.deepEqual(result.difference, { population: 0, averageEnergy: -70, averageHealth: 0 });
  assert.deepEqual(progress.at(-1), ["treatment", 35, 35]);
});

test("invalid horizon, active playback and oversized continuations cannot launch a study", () => {
  const f = fixture();
  for (const n of [0, 1.5, 513]) assert.throws(() => captureOne(f.live, action, n, 10), /horizon/);
  const moving = { ...f.live, frame: () => ({ ...f.live.frame(), playback: { paused: false } }) };
  assert.throws(() => captureOne(moving, action, 1, 10), /paused/);
  assert.equal(f.captures(), 0);
  assert.throws(() => captureOne(f.live, action, 1, 1), /continuation/);
});

test("source mismatch, incomplete steps and unconfirmed treatments refuse a result and release owners", () => {
  for (const fault of ["source", "step", "receipt", "journal"]) {
    const f = fixture();
    const job = captureOne(f.live, action, 1, 65536);
    let arm = 0;
    assert.throws(() => runLocalStudy(job, () => {
      const cloned = f.owner();
      arm++;
      if (fault === "source") cloned.tick(1);
      if (fault === "step") cloned.tick = () => {};
      if (fault === "receipt") cloned.intervene = () => ({});
      if (fault === "journal") cloned.drive = () => {};
      return cloned;
    }));
    assert.equal(f.released.length, arm);
    assert.equal(f.live.frame().identity.tick, "71");
  }
});

test("extinction retains a population endpoint and leaves means and their differences unavailable", () => {
  const f = fixture();
  const job = captureOne(f.live, action, 1, 1024);
  const result = runLocalStudy(job, () => {
    const copy = f.owner(), originalFrame = copy.frame;
    if (f.released.length) copy.frame = () => {
      const frame = originalFrame();
      if (frame.snapshot.tick > 71) frame.snapshot.summary = { agentCount: 0, averageEnergy: 0, averageHealth: 0 };
      return frame;
    };
    return copy;
  });
  assert.deepEqual(result.treatment.end, { population: 0, averageEnergy: null, averageHealth: null });
  assert.deepEqual(result.difference, { population: -12, averageEnergy: null, averageHealth: null });
});

test("long horizons include their endpoint and stay within thirty-three observations per arm", () => {
  for (const horizon of [1, 31, 32, 33, 511, 512]) {
    const f = fixture();
    const result = runLocalStudy(captureOne(f.live, action, horizon, 1024), f.owner);
    const rows = result.control.samples;
    assert.ok(rows.length >= 2 && rows.length <= 33);
    assert.equal(rows.at(-1).tick, String(71 + horizon));
    assert.deepEqual(rows.map(row => row.tick), result.treatment.samples.map(row => row.tick));
    assert.ok(rows.slice(1).every((row, i) => BigInt(row.tick) > BigInt(rows[i].tick)));
  }
});

test("delayed treatments split both arms at the same exact boundary, including the last possible tick", () => {
  for (const [ticks, delay] of [[35, 7], [512, 1], [512, 511]]) {
    const f = fixture(17);
    const job = captureOne(f.live, action, ticks, 1024, delay);
    const result = runLocalStudy(job, f.owner);
    const boundary = String(71 + delay);
    assert.equal(result.schedule[0].delayTicks, delay);
    assert.equal(result.treatment.receipts[0].applicationBoundary.tick, boundary);
    assert.equal(result.treatment.receipts[0].applicationBoundary.controlRevision, String(4 + delay));
    const { control, treatment } = result;
    assert.deepEqual(control.samples.map(row => row.tick), treatment.samples.map(row => row.tick));
    const at = control.samples.findIndex(row => row.tick === boundary);
    assert.ok(at > 0 && at < control.samples.length - 1 && control.samples.length <= 33);
    assert.deepEqual(control.samples.slice(0, at + 1), treatment.samples.slice(0, at + 1));
    assert.equal(result.difference.averageEnergy, -2 * (ticks - delay));
    assert.equal(job.source.tick, f.live.frame().identity.tick);
    assert.deepEqual(f.released, [71 + ticks, 71 + ticks]);
    assert.ok(Object.isFrozen(validateLocalStudyResult(result, job)));
  }
});

test("impossible delays are refused by both capture and worker before allocating an owner", () => {
  const f = fixture(), job = captureOne(f.live, action, 4, 1024);
  for (const delay of [-1, 0.5, 4, 5, NaN, "1", null]) {
    assert.throws(() => captureOne(f.live, action, 4, 1024, delay), /delay/);
    assert.throws(() => runLocalStudy({ ...job, schedule: [{ delayTicks: delay, action }] }, () => assert.fail("unexpected restore")), /delay/);
  }
  assert.equal(f.captures(), 1);
});

test("wrong queue timing and divergent pretreatment samples cannot produce a paired result", () => {
  for (const fault of ["early receipt", "divergent baseline"]) {
    const f = fixture();
    const job = captureOne(f.live, action, 8, 1024, 4);
    assert.throws(() => runLocalStudy(job, () => {
      const copy = f.owner();
      if (f.released.length && fault === "early receipt") {
        const observe = copy.interventionStatus;
        const earlier = r => ({ ...r, applicationBoundary: { ...r.applicationBoundary, tick: "71" } });
        const submit = copy.intervene;
        copy.intervene = request => earlier(submit(request));
        copy.interventionStatus = (...args) => earlier(observe(...args));
      }
      if (f.released.length && fault === "divergent baseline") {
        const read = copy.frame;
        copy.frame = () => {
          const frame = read();
          if (frame.identity.tick === "73") frame.snapshot.summary.averageEnergy++;
          return frame;
        };
      }
      return copy;
    }), fault === "early receipt" ? /requested scientific tick/ : /unchanged trajectories/);
    assert.equal(f.released.length, 2);
  }
});

async function sections(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const length = new DataView(bytes.buffer).getUint32(8, true);
  return { bytes, text: new TextDecoder().decode(bytes.subarray(44, 44 + length)), payload: bytes.slice(44 + length) };
}

// Independent wire construction lets malformed but correctly checksummed metadata
// reach the reader's semantic gates rather than merely failing checksum validation.
async function wire(text, payload) {
  const metadata = typeof text === "string" ? new TextEncoder().encode(text) : text;
  const header = new Uint8Array(44);
  header.set(new TextEncoder().encode("SBSTUDY2"));
  new DataView(header.buffer).setUint32(8, metadata.length, true);
  header.set(new Uint8Array(await webcrypto.subtle.digest("SHA-256", metadata)), 12);
  return new Blob([header, metadata, payload]);
}

test("portable studies retain the exact checkpoint, delayed treatment and full-width source for independent repeated science", async () => {
  const f = fixture(), job = captureOne(f.live, action, 35, 1024, 7);
  const prepared = await createLocalStudyFile(job, 1024);
  const raw = await sections(prepared.file), metadata = JSON.parse(raw.text);
  assert.equal(new TextDecoder().decode(raw.bytes.subarray(0, 8)), "SBSTUDY2");
  assert.deepEqual(raw.payload, Uint8Array.of(9, 2));
  assert.equal(metadata.schema, "scriptbots.local-paired-study-file.v2");
  assert.equal(metadata.source.sessionId, "340282366920938463463374607431768211455");
  assert.deepEqual(metadata.schedule, [{ delayTicks: 7, action }]);
  assert.equal(metadata.ticks, 35);
  const digest = Buffer.from(await webcrypto.subtle.digest("SHA-256", raw.payload)).toString("hex");
  assert.equal(metadata.checkpoint.sha256, digest);
  const loaded = await readLocalStudyFile(prepared.file, 1024);
  assert.deepEqual(loaded.job, job);
  assert.deepEqual(loaded.checkpoint, { bytes: 2, sha256: digest });
  const original = runLocalStudy(job, f.owner), repeated = runLocalStudy(loaded.job, f.owner);
  assert.deepEqual(repeated.control.samples, original.control.samples);
  assert.deepEqual(repeated.treatment.samples, original.treatment.samples);
  assert.deepEqual(repeated.difference, original.difference);
  assert.equal(validateLocalStudyResult(repeated, loaded.job).source.tick, "71");
  assert.equal(f.live.frame().identity.tick, "71");
  assert.equal(f.captures(), 1, "import and repetition never capture a different live owner");
});

test("portable schedules retain action order and exact times for repeated multi-phase studies", async () => {
  const f = scheduleFixture(), job = captureLocalStudy(f.live, multiSchedule(), 10, 1024);
  const prepared = await createLocalStudyFile(job, 1024);
  const { bytes, text, payload } = await sections(prepared.file);
  const metadata = JSON.parse(text);
  assert.deepEqual(metadata.schedule, multiSchedule());
  const loaded = await readLocalStudyFile(prepared.file, 1024);
  assert.deepEqual(loaded.job.schedule, multiSchedule());
  const actual = runLocalStudy(loaded.job, f.owner);
  assert.equal(actual.treatment.end.averageEnergy, 16.5);
  assert.equal(validateLocalStudyResult(actual, job).treatment.receipts.length, 3);
  const repeated = runLocalStudy((await readLocalStudyFile(prepared.file, 1024)).job, f.owner);
  assert.deepEqual(repeated.treatment.samples, actual.treatment.samples);

  const swapped = [...metadata.schedule];
  [swapped[0], swapped[1]] = [swapped[1], swapped[0]];
  const reordered = text.replace(JSON.stringify(metadata.schedule), JSON.stringify(swapped));
  assert.notEqual(reordered, text);
  const header = bytes.slice(0, 44);
  await assert.rejects(readLocalStudyFile(new Blob([header, reordered, payload]), 1024), /metadata checksum/);
  // A valid checksum cannot authorize a schedule that moves back in time.
  const backward = [metadata.schedule[2], metadata.schedule[0], metadata.schedule[1]];
  await assert.rejects(readLocalStudyFile(await wire(text.replace(JSON.stringify(metadata.schedule), JSON.stringify(backward)), payload), 1024), /nondecreasing/);
  const oldHeader = header.slice();
  oldHeader.set(new TextEncoder().encode("SBSTUDY1"));
  await assert.rejects(readLocalStudyFile(new Blob([oldHeader, text, payload]), 1024), /version/);
  assert.equal(f.captures(), 1);
  assert.equal(f.live.frame().identity.tick, "71");
});

test("the portable metadata bound accommodates all sixteen detailed intervention entries", async () => {
  const f = scheduleFixture();
  const schedule = Array.from({ length: MAX_STUDY_INTERVENTIONS }, (_, index) => ({
    delayTicks: index, action: { kind: "meteor",
      region: { shape: "rect", x: -1234.56789, y: 2345.67891, w: 145.678912, h: 298.765432 },
      lethality: 0.123456789, scorch: 0.234567891 },
  }));
  const job = captureLocalStudy(f.live, schedule, 512, 1024);
  const prepared = await createLocalStudyFile(job, 1024);
  const raw = await sections(prepared.file);
  assert.ok(new TextEncoder().encode(raw.text).length <= 8192);
  assert.deepEqual((await readLocalStudyFile(prepared.file, 1024)).job.schedule, schedule);
});

test("async file preparation snapshots metadata and only the exact checkpoint view before hashing", async () => {
  const f = fixture(), captured = captureOne(f.live, action, 4, 1024, 2);
  const backing = Uint8Array.of(99, 9, 2, 88);
  const job = { ...structuredClone(captured), bytes: backing.subarray(1, 3) };
  const pending = createLocalStudyFile(job, 1024);
  job.source.tick = "72";
  job.schedule[0].action.growth_scale = 0.9;
  job.ticks = 512;
  job.schedule[0].delayTicks = 511;
  backing.fill(0);
  const prepared = await pending;
  assert.deepEqual(prepared.job.bytes, Uint8Array.of(9, 2));
  assert.equal(prepared.job.source.tick, "71");
  assert.equal(prepared.job.schedule[0].action.growth_scale, 0.1);
  assert.equal(prepared.job.ticks, 4);
  assert.equal(prepared.job.schedule[0].delayTicks, 2);
  assert.deepEqual((await readLocalStudyFile(prepared.file, 1024)).job, captured);
});

test("file size, header, metadata and payload corruption refuse without restoring any owner", async () => {
  const f = fixture(), prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  const { bytes } = await sections(prepared.file);
  const mutations = [
    [0, bytes[0] ^ 1, /version/],
    [12, bytes[12] ^ 1, /metadata checksum/],
    [44, bytes[44] ^ 1, /metadata checksum/],
    [bytes.length - 1, bytes.at(-1) ^ 1, /checkpoint checksum/],
  ];
  for (const [offset, value, error] of mutations) {
    const changed = bytes.slice(); changed[offset] = value;
    await assert.rejects(readLocalStudyFile(new Blob([changed]), 1024), error);
  }
  for (const length of [0, 8193, 0xffff_ffff]) {
    const changed = bytes.slice(); new DataView(changed.buffer).setUint32(8, length, true);
    await assert.rejects(readLocalStudyFile(new Blob([changed]), 1024), /metadata length/);
  }
  await assert.rejects(readLocalStudyFile(new Blob([bytes.slice(0, 12)]), 1024), /empty|size/);
  await assert.rejects(readLocalStudyFile(new Blob([bytes.slice(0, -1)]), 1024), /size/);
  await assert.rejects(readLocalStudyFile(new Blob([bytes, Uint8Array.of(0)]), 1024), /size/);
  await assert.rejects(readLocalStudyFile(prepared.file, 1), /size/);
  class TooLarge extends Blob {
    get size() { return MAX_LOCAL_STUDY_FILE_BYTES + 1; }
    slice() { assert.fail("oversized file must be refused before any read"); }
  }
  await assert.rejects(readLocalStudyFile(new TooLarge(), 64 * 1024 * 1024), /size/);
  assert.deepEqual(f.released, []);
});

test("correct checksums cannot bless invalid plans, ambiguous JSON or unsupported file metadata", async () => {
  const f = fixture(), prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  const { text, payload } = await sections(prepared.file);
  for (const [changed, reason] of [
    [text.replace('"ticks":1}', '"ticks":0}'), /horizon/],
    [text.replace('"ticks":1}', '"ticks":513}'), /horizon/],
    [text.replace('"delayTicks":0', '"delayTicks":1'), /delay/],
    [text.replace('"delayTicks":0', '"delayTicks":null'), /delay/],
    [text.replace('"delayTicks":0', '"delayTicks":"0"'), /delay/],
    [text.replace(',"delayTicks":0', ''), /fields/],
    [text.replace('"tick":"71"', '"tick":"9007199254740991"'), /exact browser tick/],
    [text.replace('"sessionId":"340282366920938463463374607431768211455"', '"sessionId":1'), /identities/],
    [text.replace('"growth_scale":0.1', '"growth_scale":2'), /Growth scale/],
    [text.replace('"ticks":1}', '"ticks":1,"ticks":1}'), /canonical|duplicate/],
    [text.replace('"ticks":1}', '"ticks":1,"ignored":true}'), /fields/],
    [text.replace('"schema":"scriptbots.local-paired-study-file.v2"', '"schema":"unknown"'), /schema/],
    [text.replace('"bytes":2', '"bytes":3'), /size/],
    [text.replace('"ticks":1}', '"ticks":1.0}'), /canonical/],
  ]) {
    assert.notEqual(changed, text);
    await assert.rejects(readLocalStudyFile(await wire(changed, payload), 1024), reason);
  }
  await assert.rejects(readLocalStudyFile(await wire(Uint8Array.of(0xff), payload), 1024), /UTF-8/);
});

test("file metadata failures are rejected before reading the larger checkpoint section", async () => {
  const f = fixture(), prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  const { text, payload } = await sections(prepared.file);
  const invalid = await wire(text.replace('"bytes":2', '"bytes":100'), payload);
  let reads = 0;
  class Counted extends Blob {
    slice(...args) { reads++; assert.ok(reads <= 2, "only header and bounded metadata may be read"); return super.slice(...args); }
  }
  await assert.rejects(readLocalStudyFile(new Counted([invalid]), 1024), /size/);
  assert.equal(reads, 2);
});

test("capture and worker admission refuse malformed jobs before restoring a world", () => {
  const f = fixture(), job = captureOne(f.live, action, 1, 1024);
  for (const mutate of [
    value => { value.bytes = new Uint8Array(); },
    value => { value.source.epoch = "01"; },
    value => { value.source.sessionId = "340282366920938463463374607431768211456"; },
    value => { value.source.extra = "unobserved"; },
    value => { value.ticks = 513; },
    value => { value.schedule[0].delayTicks = 1; },
    value => { value.schedule[0].action.region.radius = 12; },
  ]) {
    const changed = structuredClone(job); mutate(changed);
    assert.throws(() => runLocalStudy(changed, () => assert.fail("invalid worker input must not restore")));
  }
  for (const limit of [0, -1, 1.5, NaN]) assert.throws(() => validateLocalStudyJob(job, limit), /limit/);
  assert.ok(Object.isFrozen(job.schedule));
  assert.ok(Object.isFrozen(job.schedule[0].action));
  assert.ok(Object.isFrozen(job.schedule[0].action.region));
});

test("result admission binds exact inputs, ordered samples and independently observed endpoints", () => {
  const f = fixture(), job = captureOne(f.live, action, 35, 1024, 7);
  const result = runLocalStudy(job, f.owner);
  assert.ok(Object.isFrozen(validateLocalStudyResult(result, job)));
  for (const mutate of [
    value => { value.source.tick = "72"; },
    value => { value.schedule[0].action.growth_scale = 0.2; },
    value => { value.ticks = 34; },
    value => { value.schedule[0].delayTicks = 8; },
    value => { value.treatment.samples[1].tick = "74"; },
    value => { value.control.samples.pop(); },
    value => { value.control.samples[0].population = 0; },
    value => { value.treatment.end.averageEnergy = Infinity; },
    value => { value.control.finalTick = "107"; },
    value => { value.difference.population = 1; },
    value => { value.control.receipts = value.treatment.receipts; },
    value => { value.treatment.receipts[0].journalState = "pending"; },
    value => { value.treatment.receipts[0].applicationBoundary.tick = "77"; },
    value => { value.treatment.samples[1].averageEnergy++; },
  ]) {
    const changed = structuredClone(result); mutate(changed);
    assert.throws(() => validateLocalStudyResult(changed, job));
  }
});

function viewFixture(f = fixture()) {
  class Element {
    constructor(document) { this.ownerDocument = document; this.events = {}; this.children = []; this.value = ""; this.textContent = ""; this.hidden = false; }
    get valueAsNumber() { return this.value.trim() === "" ? NaN : Number(this.value); }
    get validity() { return { valid: Number.isSafeInteger(this.valueAsNumber) && this.valueAsNumber >= 1 && this.valueAsNumber <= 512 }; }
    addEventListener(name, fn) { this.events[name] = fn; }
    async dispatch(name) { return this.events[name]?.(); }
    removeAttribute(name) { delete this[name]; }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    insertRow() { const row = new Element(this.ownerDocument); this.append(row); return row; }
  }
  const document = { createElement: () => new Element(document) };
  const panel = new Element(document), nodes = new Map(), workers = [];
  panel.querySelector = selector => {
    if (!nodes.has(selector)) nodes.set(selector, new Element(document));
    return nodes.get(selector);
  };
  const field = name => panel.querySelector("#local-study-" + name);
  field("ticks").value = "1";
  field("delay").value = "0";
  let ownerReads = 0, actionReads = 0;
  let selectedAction = action;
  const controller = attachLocalStudy(panel, {
    getOwner() { ownerReads++; return f.live; },
    getAction() { actionReads++; return selectedAction; }, getLimit: () => 1024,
    createWorker() {
      const worker = { terminated: false,
        terminate() { this.terminated = true; },
        postMessage(job, transfer) { this.job = structuredClone(job, { transfer }); },
        finish(result = runLocalStudy(this.job, f.owner)) { this.onmessage({ data: { result } }); },
      };
      workers.push(worker);
      return worker;
    },
  });
  controller.setAvailable(true, true);
  return { f, controller, field, workers, ownerReads: () => ownerReads, actionReads: () => actionReads,
    setAction(value) { selectedAction = value; } };
}

test("the live schedule editor snapshots actions and allows intentional same-tick order changes", async () => {
  const v = viewFixture(scheduleFixture()), entries = multiSchedule();
  v.field("ticks").value = "10";
  await v.field("ticks").dispatch("input");
  for (const entry of entries) {
    v.setAction(entry.action);
    v.field("delay").value = String(entry.delayTicks);
    await v.field("add").dispatch("click");
  }
  assert.equal(v.field("schedule").children.length, 3);
  assert.match(v.field("schedule-status").textContent, /3 of 16.*only this saved schedule/);
  assert.equal(v.f.captures(), 0, "editing a schedule never captures or mutates the live world");
  assert.deepEqual(v.f.submissions, []);
  const second = v.field("schedule").children[1];
  assert.equal(second.children[1].textContent, "Earlier at this tick");
  assert.equal(second.children[1].disabled, false);
  await second.children[1].dispatch("click");
  assert.match(v.field("schedule").children[0].children[0].textContent, /Meteor/);
  assert.equal(v.field("schedule").children[2].children[1].disabled, true, "a move cannot silently reorder distinct scientific ticks");
  entries[0].action.amount = 999;
  v.setAction(action);
  v.field("delay").value = "9";
  await v.field("run").dispatch("click");
  const job = v.workers[0].job;
  assert.deepEqual(job.schedule.map(entry => entry.action.kind), ["meteor", "bloom", "bloom"]);
  assert.equal(job.schedule[1].action.amount, 10);
  assert.equal(v.actionReads(), 3, "the current unsaved toolbox action does not become an extra treatment");
  assert.equal(v.field("add").disabled, true);
  assert.equal(v.field("clear").disabled, true);
  await v.field("clear").dispatch("click");
  assert.equal(v.field("schedule").children.length, 3);
  v.workers[0].finish();
  assert.match(v.field("status").textContent, /meteor queued at tick 73; bloom queued at tick 73; bloom queued at tick 78/);
  const output = await (await fetch(v.field("export").href)).json();
  assert.equal(output.treatment.end.averageEnergy, 21.5);
  assert.equal(output.treatment.receipts.length, 3);
  v.field("sample").value = "2";
  await v.field("sample").dispatch("input");
  assert.match(v.field("sample-label").textContent, /2 treatments queued here; observation precedes these actions/);
  const exported = await (await fetch(v.field("file-export").href)).blob();
  assert.deepEqual((await readLocalStudyFile(exported, 1024)).job.schedule, job.schedule);
  v.controller.reset();
});

test("invalid draft timing preserves the schedule and cancellation retains it for an explicit retry", async () => {
  const v = viewFixture(scheduleFixture()), entries = multiSchedule();
  v.field("ticks").value = "10";
  v.setAction(entries[2].action);
  v.field("delay").value = "7";
  await v.field("add").dispatch("click");
  v.setAction(entries[0].action);
  v.field("delay").value = "2";
  await v.field("add").dispatch("click");
  assert.match(v.field("schedule-status").textContent, /not added.*nondecreasing/);
  assert.equal(v.field("schedule").children.length, 1);
  v.field("ticks").value = "7";
  await v.field("ticks").dispatch("input");
  assert.match(v.field("schedule-status").textContent, /needs correction.*delay/);
  await v.field("run").dispatch("click");
  assert.equal(v.f.captures(), 0);
  assert.equal(v.workers.length, 0);
  v.field("ticks").value = "10";
  await v.field("ticks").dispatch("input");
  await v.field("run").dispatch("click");
  await v.field("cancel").dispatch("click");
  assert.equal(v.workers[0].terminated, true);
  assert.equal(v.field("schedule").children.length, 1);
  await v.field("run").dispatch("click");
  assert.deepEqual(v.workers[1].job.schedule, [entries[2]]);
  await v.field("cancel").dispatch("click");
  await v.field("schedule").children[0].children[3].dispatch("click");
  assert.equal(v.field("schedule").children.length, 0);
  assert.match(v.field("schedule-status").textContent, /Run uses the selected intervention/);
  v.controller.reset();
});

test("opening a portable study never restores or captures; explicit replay ignores live form inputs", async () => {
  const v = viewFixture(), f = fixture();
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 35, 1024, 7), 1024);
  v.controller.setAvailable(false, true); // Independent repetition works with no capture authority.
  v.field("import").files = [prepared.file];
  await v.field("import").dispatch("change");
  assert.equal(v.workers.length, 0);
  assert.equal(v.ownerReads(), 0);
  assert.equal(v.actionReads(), 0);
  assert.equal(v.field("run").disabled, true);
  assert.equal(v.field("replay").disabled, false);
  assert.match(v.field("file-status").textContent, /source tick 71.*35 ticks.*queued at tick 78 after 7 ticks.*no world has been restored/);
  v.field("ticks").value = "512";
  v.field("delay").value = "511";
  await v.field("replay").dispatch("click");
  assert.equal(v.workers[0].job.ticks, 35);
  assert.equal(v.workers[0].job.schedule[0].delayTicks, 7);
  assert.deepEqual(v.workers[0].job.schedule[0].action, action);
  v.workers[0].finish();
  assert.match(v.field("status").textContent, /queued at tick 78/);
  assert.match(v.field("sample-label").textContent, /after 1 of 1 scheduled treatments/);
  v.field("sample").value = "0";
  await v.field("sample").dispatch("input");
  assert.match(v.field("sample-label").textContent, /before treatment/);
  v.field("sample").value = "4";
  await v.field("sample").dispatch("input");
  assert.match(v.field("sample-label").textContent, /tick 78.*treatment queued here/);
  assert.equal(v.field("file-export").hidden, false);
  assert.equal(v.field("export").hidden, false);
  assert.equal(v.workers[0].terminated, true);
  const output = await (await fetch(v.field("export").href)).json();
  assert.deepEqual(output.checkpoint, prepared.checkpoint);
  const exported = await (await fetch(v.field("file-export").href)).blob();
  assert.deepEqual(new Uint8Array(await exported.arrayBuffer()), new Uint8Array(await prepared.file.arrayBuffer()));
  assert.equal(v.f.live.frame().identity.tick, "71");
  assert.equal(v.ownerReads(), 0);
  assert.equal(v.actionReads(), 0);
  // A second repetition rereads the immutable source file after the first buffer was transferred.
  await v.field("replay").dispatch("click");
  assert.deepEqual(v.workers[1].job.bytes, Uint8Array.of(9, 2));
  v.controller.reset();
});

test("live capture retains the requested delay and refuses invalid timing before checkpoint work", async () => {
  const v = viewFixture();
  v.field("ticks").value = "8";
  await v.field("ticks").dispatch("input");
  assert.equal(v.field("delay").max, "7");
  v.field("delay").value = "3";
  await v.field("run").dispatch("click");
  assert.equal(v.workers[0].job.schedule[0].delayTicks, 3);
  v.workers[0].finish();
  assert.match(v.field("status").textContent, /queued at tick 74/);
  for (const invalid of ["", "0.5", "8"]) {
    v.field("delay").value = invalid;
    await v.field("run").dispatch("click");
    assert.match(v.field("status").textContent, /unavailable.*delay/);
    assert.equal(v.workers.length, 1);
    assert.equal(v.f.captures(), 1);
  }
  v.controller.reset();
});

test("repetition compares both sample series, exposes the earliest drift and selects its tick", async () => {
  const v = viewFixture(), f = fixture();
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 8, 1024), 1024);
  const reference = { ...runLocalStudy(prepared.job, f.owner), checkpoint: prepared.checkpoint };
  const loadReference = async () => {
    v.field("reference").files = [new Blob([JSON.stringify(reference)])];
    await v.field("reference").dispatch("change");
  };
  v.field("import").files = [prepared.file];
  await v.field("import").dispatch("change");
  await loadReference();
  assert.equal(v.workers.length, 0);
  assert.match(v.field("reference-status").textContent, /9 recorded ticks/);
  await v.field("replay").dispatch("click");
  v.workers[0].finish();
  assert.match(v.field("status").textContent, /All 54 sampled measurements match/);
  const saved = reference.treatment.samples[2].averageEnergy;
  reference.treatment.samples[2].averageEnergy += 10;
  reference.control.samples[4].averageHealth += 1;
  await loadReference();
  await v.field("replay").dispatch("click");
  v.workers[1].finish();
  assert.match(v.field("status").textContent, /2 of 54.*First difference at tick 73, treatment mean energy/);
  assert.ok(v.field("status").textContent.includes(`saved ${saved + 10}, repeated ${saved}`));
  assert.equal(v.field("sample").value, "2");
  assert.equal(v.ownerReads(), 0);
  const exported = await (await fetch(v.field("export").href)).json();
  assert.equal(exported.treatment.samples[2].averageEnergy, saved, "a comparison never replaces observed measurements");
  v.controller.reset();
});

test("historical JSON must identify the verified checkpoint and exact intervention plan", async () => {
  const f = fixture(), prepared = await createLocalStudyFile(captureOne(f.live, action, 8, 1024), 1024);
  const exported = { ...runLocalStudy(prepared.job, f.owner), checkpoint: prepared.checkpoint };
  const expected = { ...prepared.job, checkpoint: prepared.checkpoint };
  for (const change of [
    r => { r.checkpoint.sha256 = "0".repeat(64); },
    r => { r.checkpoint.sha256 = null; },
    r => { r.checkpoint.bytes++; },
    r => { r.schedule[0].action.ticks++; },
    r => { r.source.epoch = "3"; },
    r => { r.treatment.samples.pop(); },
  ]) {
    const wrong = structuredClone(exported);
    change(wrong);
    await assert.rejects(readLocalStudyReference(new Blob([JSON.stringify(wrong)]), expected));
  }
  class Oversize extends Blob {
    async arrayBuffer() { assert.fail("oversized files must be refused before reading"); }
  }
  await assert.rejects(readLocalStudyReference(new Oversize([new Uint8Array(512 * 1024 + 1)]), expected), /512 KiB/);
  await assert.rejects(readLocalStudyReference(new Blob([Uint8Array.of(255)]), expected), /UTF-8 JSON/);
});

test("a refused or interrupted reference cannot silently become an unchecked replay", async () => {
  const v = viewFixture(), f = fixture();
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  const exported = { ...runLocalStudy(prepared.job, f.owner), checkpoint: prepared.checkpoint };
  v.field("import").files = [prepared.file];
  await v.field("import").dispatch("change");
  v.field("reference").files = [new Blob(["{}"])];
  await v.field("reference").dispatch("change");
  assert.match(v.field("reference-status").textContent, /Reference refused/);
  assert.equal(v.field("replay").disabled, true);
  await v.field("replay").dispatch("click");
  assert.equal(v.workers.length, 0);
  let release;
  class Delayed extends Blob {
    async arrayBuffer() { await new Promise(resolve => { release = resolve; }); return super.arrayBuffer(); }
  }
  v.field("reference").files = [new Delayed([JSON.stringify(exported)])];
  const reading = v.field("reference").dispatch("change");
  await v.field("cancel").dispatch("click");
  release();
  await reading;
  assert.match(v.field("reference-status").textContent, /cancelled/);
  assert.equal(v.field("replay").disabled, true);
  await v.field("reference-clear").dispatch("click");
  assert.equal(v.field("replay").disabled, false);
  await v.field("replay").dispatch("click");
  v.workers[0].finish();
  assert.doesNotMatch(v.field("status").textContent, /match the saved result/);
  v.controller.reset();
});

test("cancellation and reset fence asynchronous import and export preparation", async () => {
  const v = viewFixture(), f = fixture();
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  let release;
  class Delayed extends Blob {
    slice(...args) {
      const section = super.slice(...args);
      return { arrayBuffer: () => new Promise(resolve => { release = async () => resolve(await section.arrayBuffer()); }) };
    }
  }
  v.field("import").files = [new Delayed([prepared.file])];
  const reading = v.field("import").dispatch("change");
  v.controller.reset();
  await release();
  await reading;
  assert.equal(v.field("replay").disabled, true);
  assert.equal(v.workers.length, 0);
  assert.match(v.field("file-status").textContent, /Choose a saved study/);
  const preparing = v.field("run").dispatch("click");
  await v.field("cancel").dispatch("click");
  await preparing;
  assert.equal(v.workers.length, 0);
  assert.equal(v.field("status").textContent, "Study cancelled.");
  assert.equal(v.field("file-export").hidden, true);
});

test("cancelled worker messages and mismatched results cannot replace the selected comparison", async () => {
  const v = viewFixture();
  await v.field("run").dispatch("click");
  const old = v.workers[0], oldResult = runLocalStudy(old.job, v.f.owner);
  await v.field("cancel").dispatch("click");
  await v.field("run").dispatch("click");
  old.finish(oldResult);
  assert.match(v.field("status").textContent, /Restoring the control/);
  const current = v.workers[1], wrong = runLocalStudy(current.job, v.f.owner);
  wrong.ticks = 2;
  current.finish(wrong);
  assert.match(v.field("status").textContent, /Study failed.*selected source/);
  assert.equal(v.field("file-export").hidden, true);
  assert.equal(v.field("export").hidden, true);
  assert.equal(current.terminated, true);
  v.controller.reset();
});

test("file cancellation permits the same selection again and malformed worker envelopes release the task", async () => {
  const v = viewFixture(), f = fixture();
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 1, 1024), 1024);
  let release;
  class Delayed extends Blob {
    slice(...args) {
      const section = super.slice(...args);
      return { arrayBuffer: () => new Promise(resolve => { release = async () => resolve(await section.arrayBuffer()); }) };
    }
  }
  v.field("import").value = "same-file.sbstudy";
  v.field("import").files = [new Delayed([prepared.file])];
  const reading = v.field("import").dispatch("change");
  assert.equal(v.field("import").value, "", "the same file must trigger another native change event");
  await v.field("cancel").dispatch("click");
  assert.match(v.field("file-status").textContent, /cancelled.*again/);
  await release(); await reading;
  assert.match(v.field("file-status").textContent, /cancelled.*again/);
  v.field("import").files = [prepared.file];
  await v.field("import").dispatch("change");
  await v.field("replay").dispatch("click");
  v.workers[0].onmessage({ data: null });
  assert.equal(v.workers[0].terminated, true);
  assert.match(v.field("status").textContent, /Study failed/);
  assert.equal(v.field("replay").disabled, false);
  v.controller.reset();
});

test("terminal digests detect hidden drift even when every sampled measurement repeats", () => {
  const f = fixture(), job = captureOne(f.live, action, 4, 1024);
  let calls = 0;
  const run = hash => runLocalStudy(job, () => {
    const owner = f.owner();
    owner.scientificDigest = () => {
      calls++;
      const tick = owner.frame().snapshot.tick;
      assert.equal(tick, 75);
      return { tick, schema: "scriptbots.world-digest.v1.6", algorithm: "fnv1a64-v0", overall: hash,
        evaluator_state_covered: true, factory_state_covered: true };
    };
    return owner;
  });
  const before = validateLocalStudyResult(run("0".repeat(16)), job);
  const after = validateLocalStudyResult(run("1".repeat(16)), job);
  assert.equal(calls, 4);
  assert.equal(after.schema, "scriptbots.local-paired-study.v3");
  assert.deepEqual(before.control.samples, after.control.samples);
  assert.deepEqual(before.treatment.samples, after.treatment.samples);
  const digest = before.control.terminalDigest;
  assert.equal(compareTerminalDigest(digest, after.control.terminalDigest), "differs");
  assert.equal(compareTerminalDigest(digest, digest), "matches");
  const partial = { ...digest, factoryStateCovered: false };
  assert.equal(compareTerminalDigest(partial, partial), "matches (partial brain coverage)");
  assert.equal(compareTerminalDigest(digest, { ...digest, schema: "scriptbots.world-digest.v1.8" }), "incomparable");
  assert.equal(compareTerminalDigest(digest, undefined), "unavailable");

  for (const change of [d => { d.tick = "74"; }, d => { d.overall = "short"; },
    d => { d.factoryStateCovered = "yes"; }, d => { delete d.status; }]) {
    const bad = structuredClone(after);
    change(bad.treatment.terminalDigest);
    assert.throws(() => validateLocalStudyResult(bad, job));
  }
});

test("a refused terminal digest preserves completed observations and its reason", () => {
  const f = fixture(), job = captureOne(f.live, action, 1, 1024);
  const result = validateLocalStudyResult(runLocalStudy(job, () => {
    const owner = f.owner();
    owner.scientificDigest = () => { throw new Error("unsettled persistence"); };
    return owner;
  }), job);
  assert.equal(result.control.finalTick, "72");
  assert.deepEqual(result.control.terminalDigest, { status: "unavailable", reason: "unsettled persistence" });
  const legacy = validateLocalStudyResult(runLocalStudy(job, f.owner), job);
  assert.equal(legacy.schema, "scriptbots.local-paired-study.v2");
  assert.equal(compareTerminalDigest(legacy.control.terminalDigest, result.control.terminalDigest), "unavailable");
});

function componentObservation(tick) {
  const digest = "1".repeat(16);
  return {
    tick, schema: "scriptbots.world-digest.v1.7", codec_version: 7, algorithm: "fnv1a64-v0", agent_identity: "AgentUid",
    overall: digest, agents: digest, brains: digest, food: digest, terrain: digest, hydrology: undefined,
    counters: digest, brain_registry: digest, config: digest, effects: digest, derived_transition: digest, origins: digest,
    rng: { overall: digest, domains: { environment: digest, food: digest, population: digest,
      lineage: digest, mutation: digest, crossover: digest } },
    evaluator_state_covered: true, uncovered_families: [], factory_state_covered: true, uncovered_factory_families: [],
  };
}

function componentRun(job, f, edit = () => {}) {
  let arm = 0;
  return runLocalStudy(job, () => {
    const name = arm++ ? "treatment" : "control";
    const owner = f.owner();
    owner.scientificDigest = () => {
      const observation = componentObservation(owner.frame().snapshot.tick);
      edit(observation, name);
      return observation;
    };
    return owner;
  });
}

test("saved results retain endpoint components and identify hidden treatment drift when the samples repeat", async () => {
  const f = fixture(), v = viewFixture(f);
  const prepared = await createLocalStudyFile(captureOne(f.live, action, 4, 1024), 1024);
  v.field("import").files = [prepared.file];
  await v.field("import").dispatch("change");
  await v.field("replay").dispatch("click");
  v.workers[0].finish(componentRun(v.workers[0].job, f));
  const exported = await (await fetch(v.field("export").href)).json();
  assert.equal(exported.schema, "scriptbots.local-paired-study.v4");
  assert.equal(exported.control.terminalDigest.components.hydrology, null);
  assert.deepEqual(exported.control.terminalDigest.components.rng, componentObservation(75).rng);
  v.field("reference").files = [new Blob([JSON.stringify(exported)])];
  await v.field("reference").dispatch("change");
  await v.field("replay").dispatch("click");
  v.workers[1].finish(componentRun(v.workers[1].job, f, (observation, arm) => {
    if (arm === "treatment") {
      const changed = "2".repeat(16);
      observation.overall = observation.brains = observation.rng.overall = observation.rng.domains.mutation = changed;
      observation.factory_state_covered = false;
      observation.uncovered_factory_families = ["custom"];
    }
  }));
  assert.match(v.field("status").textContent, /All 30 sampled measurements match/);
  assert.match(v.field("status").textContent, /control matches, treatment differs \(brains, RNG mutation, factory coverage\)/);
  const repeated = await (await fetch(v.field("export").href)).json();
  assert.deepEqual(repeated.treatment.terminalDigest.components.uncovered_factory_families, ["custom"]);
  v.controller.reset();
});

test("component evidence rejects missing or invented fields and reads aggregate-only historical references", async () => {
  const f = fixture(), prepared = await createLocalStudyFile(captureOne(f.live, action, 4, 1024), 1024);
  const expected = { ...prepared.job, checkpoint: prepared.checkpoint };
  const result = componentRun(prepared.job, f);
  const read = value => readLocalStudyReference(new Blob([JSON.stringify({ ...value, checkpoint: prepared.checkpoint })]), expected);
  for (const edit of [
    c => { delete c.brains; },
    c => { c.extra = "unused"; },
    c => { c.hydrology = "unknown"; },
    c => { delete c.rng.domains.lineage; },
    c => { c.rng.domains.mutation = "short"; },
    c => { c.uncovered_factory_families = ["undeclared"]; },
  ]) {
    const bad = structuredClone(result);
    edit(bad.treatment.terminalDigest.components);
    await assert.rejects(read(bad));
  }
  assert.throws(() => componentRun(prepared.job, f, d => { delete d.agents; }));
  const source = result.control.terminalDigest;
  const changed = structuredClone(source);
  changed.components.hydrology = "4".repeat(16);
  assert.match(compareTerminalDigest(source, changed), /component evidence differs despite matching overall hash \(hydrology\)/);
  const old = structuredClone(result);
  old.schema = "scriptbots.local-paired-study.v3";
  for (const arm of [old.control, old.treatment]) delete arm.terminalDigest.components;
  const historical = await read(old);
  assert.equal(compareTerminalDigest(historical.control.terminalDigest, source), "matches (component comparison unavailable)");
  assert.equal(compareTerminalDigest(historical.control.terminalDigest, { ...source, overall: "9".repeat(16) }),
    "differs (component comparison unavailable)");
  const partial = componentRun(prepared.job, f, (_, arm) => {
    if (arm === "control") throw new Error("Unsettled observation");
  });
  assert.equal((await read(partial)).control.terminalDigest.reason, "Unsettled observation");
  assert.equal(compareTerminalDigest(source, partial.control.terminalDigest), "unavailable");
});
