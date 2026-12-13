// crates/scriptbots-web/web/tests/permalink_fork_dom.test.js
// Real-browser Playwright test for permalink loading, fork-this-world UX,
// parent-diff display, honest build mismatch banner, local owner replacement,
// and presentation recovery through the production page and Canvas renderer.
// The WASM double exercises browser lifecycle behavior, not checkpoint codec proof.

import fs from "node:fs";
import http from "node:http";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webDir = path.resolve(__dirname, "..");

const mockWasmModule = `
  export default async function initWasm() { return {}; }
  export function version() { return "0.1.0-permalink-fork-test"; }
  export function default_init_options() { return { world_width: 1280, world_height: 720 }; }
  
  const currentWorldLink = "sbw1.root_world_link";
  const owners = window.__ownerTest = { records: [], nextFailure: null, failDriveId: null, frameFailure: null, forkCalls: 0 };
  const timers = window.__ownerTimers = { pending: new Set(), maximum: 0 };
  const frames = window.__ownerFrames = { pending: new Set(), maximum: 0, callbacks: 0 };
  const schedule = window.setTimeout.bind(window);
  const cancel = window.clearTimeout.bind(window);
  window.setTimeout = (callback, delay, ...args) => {
    if (callback?.name !== "pumpSimulation") return schedule(callback, delay, ...args);
    const id = schedule(() => { timers.pending.delete(id); callback(...args); }, delay);
    timers.pending.add(id);
    timers.maximum = Math.max(timers.maximum, timers.pending.size);
    return id;
  };
  window.clearTimeout = (id) => { timers.pending.delete(id); cancel(id); };
  const scheduleFrame = window.requestAnimationFrame.bind(window);
  const cancelFrame = window.cancelAnimationFrame.bind(window);
  window.requestAnimationFrame = (callback) => {
    if (callback?.name !== "presentSimulation") return scheduleFrame(callback);
    const id = scheduleFrame((now) => {
      frames.pending.delete(id);
      frames.callbacks += 1;
      callback(now);
    });
    frames.pending.add(id);
    frames.maximum = Math.max(frames.maximum, frames.pending.size);
    return id;
  };
  window.cancelAnimationFrame = (id) => { frames.pending.delete(id); cancelFrame(id); };

  export function build_identity() {
    return {
      toolchain_digest: "0x1111111111111111",
      lockfile_digest: "0x2222222222222222",
      core_digest: "0x3333333333333333"
    };
  }

  export function check_build_match(link) {
    if (link.startsWith("sbb1.")) {
      const status = link.includes("unavailable") ? "unavailable" : link.includes("mismatch") ? "mismatch" : "recorded_match";
      return {
        status, identity_scope: "recorded_browser_build_inputs",
        evidence: "<em>Recorded recipe fixture; source input fingerprints only.</em>",
        link_toolchain_digest: status === "unavailable" ? "unavailable" : "0x1111111111111111",
        link_lockfile_digest: "0x2222222222222222",
        link_core_digest: status === "mismatch" ? "0xcccccccccccccccc" : "0x3333333333333333",
        local_toolchain_digest: "0x1111111111111111",
        local_lockfile_digest: "0x2222222222222222",
        local_core_digest: "0x3333333333333333"
      };
    }
    if (link.includes("mismatch")) {
      return {
        status: "mismatch",
        link_toolchain_digest: link.includes("markup") ? "<img src=x onerror=window.__bannerExecuted=true>" : "0xaaaaaaaaaaaaaaaa",
        link_lockfile_digest: "0xbbbbbbbbbbbbbbbb",
        link_core_digest: link.includes("markup") ? "<img src=x onerror=window.__bannerExecuted=true>" : "0xcccccccccccccccc",
        local_toolchain_digest: "0x1111111111111111",
        local_lockfile_digest: "0x2222222222222222",
        local_core_digest: "0x3333333333333333"
      };
    }
    if (link.includes("compatible")) {
      return {
        status: "compatible",
        link_toolchain_digest: link.includes("markup") ? "<img src=x onerror=window.__bannerExecuted=true>" : "0xaaaaaaaaaaaaaaaa",
        link_lockfile_digest: "0xbbbbbbbbbbbbbbbb",
        link_core_digest: "0x3333333333333333",
        local_toolchain_digest: "0x1111111111111111",
        local_lockfile_digest: "0x2222222222222222",
        local_core_digest: "0x3333333333333333"
      };
    }
    return {
      status: "exact",
      identity_scope: "legacy_gallery_reference",
      evidence: "Gallery fixture identifiers are not measured compiler or source identity.",
      link_toolchain_digest: "0x1111111111111111",
      link_lockfile_digest: "0x2222222222222222",
      link_core_digest: "0x3333333333333333",
      local_toolchain_digest: "0x1111111111111111",
      local_lockfile_digest: "0x2222222222222222",
      local_core_digest: "0x3333333333333333"
    };
  }

  export function permalink_diff(link) {
    if (link.includes("with_diff")) {
      return [
        { knob: "food_growth_rate", parent_value: 0.01, this_value: 0.05 },
        { knob: "population_minimum", parent_value: 24, this_value: 48 }
      ];
    }
    return [];
  }

  export function permalink_of(handle) {
    return handle.permalinkOf();
  }

  export function fork(handle, patch) {
    owners.forkCalls += 1;
    return handle.launchInfo().kind === "browser_launch" ? "sbb1.child_recipe_with_diff" : "sbw1.child_fork_link_with_diff";
  }

  export function permalink_info(link) {
    if (link === "sbb1.mixed_fixture") return {
      kind: "browser_launch", semantics: "initial_conditions_restart", shareable: true,
      seed: owners.mixedRecipe.seed, initial_population: owners.mixedRecipe.population,
      brain_preset: "mixed", recipe_version: 2, reason: null
    };
    return link.startsWith("sbb1.") ? {
      kind: "browser_launch", semantics: "initial_conditions_restart", shareable: true,
      seed: "18446744073709551615", initial_population: 151, brain_preset: "dwraon", recipe_version: 1, reason: null
    } : {
      kind: "gallery_reference", semantics: "gallery_configuration_restart", shareable: true,
      seed: "1", initial_population: null, brain_preset: null, recipe_version: null,
      reason: "No browser founder recipe is encoded in this gallery reference."
    };
  }

  export function init_from_permalink(link) {
    if (link.startsWith("invalid") || link.includes("corrupt")) {
      throw new Error("permalink magic mismatch (first bytes: " + link.slice(0, 8) + ")");
    }
    if (link === "sbb1.mixed_fixture") {
      const recipe = permalink_info(link);
      return createHandle("permalink", link, 0, "mixed", recipe.seed, recipe.initial_population);
    }
    return createHandle("permalink", link, 0, link.startsWith("sbb1.") ? "dwraon" : "none");
  }

  export function init_sim(opts) {
    const preset = opts.mixed_brains && !owners.ignoreMixedChoice ? "mixed"
      : opts.default_brain || (opts.seed_strategy === "wander" ? "wander" : "none");
    if (preset === "mixed") owners.mixedRecipe = { seed: String(opts.seed), population: opts.population };
    return createHandle("reset", preset === "mixed" ? "sbb1.mixed_fixture" : currentWorldLink, 0, preset, opts.seed, opts.population);
  }

  export function checkpoint_byte_limit() { return 1024; }
  export function restore_checkpoint(bytes) {
    if (![1, 9, 17].includes(bytes.length) || bytes[0] !== 42) throw new Error("intentional checkpoint refusal");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const tick = bytes.length === 1 ? 37 : Number(view.getBigUint64(1, true));
    const sessionId = bytes.length === 17 ? String(view.getBigUint64(9, true)) : null;
    return createHandle("checkpoint", "sbw1.continuation", tick, owners.checkpointPreset || "mlp", 1, 200, sessionId);
  }
  export function world_checkpoint_byte_limit() { return 1024; }
  export function import_world_checkpoint(bytes) {
    if (bytes.length !== 1 || bytes[0] !== 77) throw new Error("intentional scientific checkpoint refusal");
    return createHandle("scientific", "", 73, owners.checkpointPreset || "mlp", "18446744073709551615");
  }
  export function decode_remote_frame_binary(bytes) {
    const fixture = window.__remoteTransferTest;
    const value = bytes[0] === 91 ? fixture?.frame : fixture?.otherFrames?.[bytes[0]];
    if (!value || bytes.length !== 1) throw new Error("No remote frame in this lifecycle fixture");
    return structuredClone(value);
  }

  function createHandle(kind, link, initialTick = 0, preset = "mlp", seed = 1, population = 200, restoredSessionId = null) {
    const failure = owners.nextFailure;
    owners.nextFailure = null;
    if (failure === "create") throw new Error("intentional create failure");
    const families = preset === "mixed"
      ? [...(["checkpoint", "scientific"].includes(kind) ? owners.checkpointFamilies || ["assembly", "mlp", "dwraon"]
        : owners.mixedFounderFamilies || ["mlp", "dwraon", "assembly"])]
      : ["mlp", "dwraon", "assembly"].includes(preset) ? [preset] : [];
    const record = { id: owners.records.length + 1, kind, preset, seed: String(seed), population, tick: initialTick,
      freeCalls: 0, driveCalls: 0, frameCalls: 0, narrativeReads: 0, permalinkCalls: 0, elapsed: 0, speed: 1,
      speedCalls: 0, stepCalls: 0, checkpointCalls: 0, fault: null, drainRemaining: 0, journalSettled: false };
    record.sessionId = restoredSessionId ?? String(2000 + record.id);
    owners.records.push(record);
    let credit = 0;
    function check(stage) {
      if (record.freeCalls !== 0) throw new Error("owner used after free: " + record.id);
      if (failure === stage) throw new Error("intentional " + stage + " failure");
    }
    return {
      free() {
        record.freeCalls += 1;
        if (record.freeCalls !== 1) throw new Error("owner freed twice: " + record.id);
      },
      permalinkOf() { check("permalink"); record.permalinkCalls += 1; return link; },
      brainPreset() { check("preset"); return preset; },
      brainFamilies() { check("families"); return [...families]; },
      ownerStatus: failure === "owner_status_missing" ? undefined : function () {
        check("owner_status");
        return { schema: failure === "owner_status_schema" ? "unsupported" : "scriptbots.browser-owner-status.v1",
          identity: { sessionId: failure === "owner_status_foreign" ? String(BigInt(record.sessionId) + 1n) : record.sessionId,
            publicationRevision: String(record.tick + 400), scientificRevision: String(record.tick + 100),
            controlRevision: "20", configRevision: "10", tick: String(record.tick) },
          lifecycle: "running", health: record.fault ? "faulted" : "healthy", blocker: null,
          fault: record.fault, driveInterest: record.fault ? record.drainRemaining ? "draining" : "faulted"
            : record.speed === 0 ? "wake_only" : "deadline" };
      },
      launchInfo: failure === "launch_missing" ? undefined : function () {
        check("launch");
        if (failure === "launch_schema") return { kind: "browser_launch", semantics: "saved_owner_continuation", shareable: true };
        if (failure === "launch_seed") return { ...permalink_info("sbb1.fixture"), seed: "18446744073709551616" };
        if (kind === "checkpoint") return {
          kind: "checkpoint_continuation", semantics: "saved_owner_continuation", shareable: false,
          seed: null, initial_population: null, brain_preset: null, recipe_version: null,
          reason: "Use a saved-owner continuation; the original launch recipe is unavailable."
        };
        if (kind === "scientific") return {
          kind: "scientific_checkpoint", semantics: "scientific_cut_new_owner", shareable: false,
          seed: record.seed, initial_population: null, brain_preset: null, recipe_version: null,
          reason: "New owner at a saved scientific cut, without the original host journal."
        };
        if (kind === "permalink") return permalink_info(link);
        return { kind: "browser_launch", semantics: "initial_conditions_restart", shareable: failure !== "launch_unshareable",
          seed: String(seed), initial_population: population, brain_preset: preset, recipe_version: preset === "mixed" ? 2 : 1,
          reason: failure === "launch_unshareable" ? "This owner recipe exceeds the link size limit." : null };
      },
      narrativePage(afterEvent, expectedSessionId) {
        check("narrative");
        record.narrativeReads += 1;
        if (expectedSessionId !== record.sessionId || !["0", "1"].includes(afterEvent)) {
          throw new Error("narrative fixture refused a foreign session or cursor");
        }
        return { schema: "scriptbots.remote-frame.v2", kind: "events", identity: {
          sessionId: expectedSessionId, publicationRevision: String(record.tick + 400),
          scientificRevision: String(record.tick + 100), controlRevision: "20", configRevision: "10", tick: String(record.tick)
        }, playback: { paused: record.speed === 0, speedMultiplier: record.speed }, coalescedPublications: "0", environment: null,
          payload: { afterEvent, earliestRetained: "1", latestEvent: "1", gap: null,
            events: afterEvent === "1" ? [] : [{ sequence: "1", record: { schemaVersion: 1, tick: "0",
              kind: "extinction", humanText: "<em>owner " + record.id + " narrative fixture</em>", metric: "population",
              severity: 1, magnitude: -1, window: ["0", "0"], before: 1, after: 0, score: 1, subject: null } }] } };
      },
      checkpoint() {
        check("checkpoint");
        record.checkpointCalls += 1;
        if (record.fault) throw new Error("faulted fixture cannot checkpoint");
        const bytes = new Uint8Array(17);
        bytes[0] = 42;
        const view = new DataView(bytes.buffer);
        view.setBigUint64(1, BigInt(record.tick), true);
        view.setBigUint64(9, BigInt(record.sessionId), true);
        return bytes;
      },
      worldCheckpoint() {
        check("world_checkpoint");
        record.worldExports = (record.worldExports || 0) + 1;
        return new Uint8Array([77]);
      },
      setSpeed(value) {
        check("speed");
        record.speedCalls += 1;
        if (record.fault) throw new Error("faulted fixture cannot change playback");
        record.speed = value;
      },
      drive(now) {
        check("drive");
        record.driveCalls += 1;
        if (owners.failDriveId === record.id) throw new Error("intentional clock failure");
        if (record.fault) {
          if (owners.holdFaultDrain) return { scientific_steps: 0, automatic_steps_skipped: 0 };
          if (record.drainRemaining > 0) record.drainRemaining -= 1;
          if (record.drainRemaining === 0) {
            record.journalSettled = true;
            throw new Error("fixture completed scientific fault: " + record.fault.code);
          }
          return { scientific_steps: 0, automatic_steps_skipped: 0 };
        }
        if (owners.scientificFaultId === record.id) {
          record.tick += 1;
          record.elapsed = now;
          record.fault = { kind: "scientific", tick: String(record.tick), code: "brain_spawn_fixture",
            message: "<img src=x onerror=window.__faultMarkupExecuted=true> deliberate completed fault" };
          record.drainRemaining = 2;
          return { scientific_steps: 1, automatic_steps_skipped: 0 };
        }
        if (now < record.elapsed) throw new Error("owner clock rewound");
        credit += (now - record.elapsed) * record.speed * 60 / 1000;
        record.elapsed = now;
        const steps = Math.floor(credit);
        credit -= steps;
        record.tick += steps;
        return { scientific_steps: steps, automatic_steps_skipped: 0 };
      },
      frame() {
        record.frameCalls += 1;
        check("frame");
        if (owners.frameFailure?.ownerId === record.id && owners.frameFailure.remaining !== 0) {
          if (owners.frameFailure.remaining > 0) owners.frameFailure.remaining -= 1;
          throw new Error("intentional presentation frame failure " + record.frameCalls);
        }
        const snapshot = this.snapshot();
        return { schema: "scriptbots.browser-frame.v1", snapshot, identity: {
          sessionId: record.sessionId, publicationRevision: String(snapshot.tick + 400),
          scientificRevision: String(snapshot.tick + 100), controlRevision: "20",
          configRevision: "10", tick: String(snapshot.tick + (failure === "identity" ? 1 : 0))
        } };
      },
      tick(steps) {
        check("tick");
        record.stepCalls += 1;
        record.tick += steps;
        return this.snapshot();
      },
      snapshot() {
        check("snapshot");
        const fromPermalink = kind === "permalink";
        return {
          tick: record.tick,
          epoch: owners.viewEpoch ?? "0",
          world: { width: 1280, height: 720, closed: true },
          summary: {
            agentCount: owners.viewAgents ? owners.viewAgents.length : fromPermalink ? 150 : 200,
            births: fromPermalink ? 5 : 10,
            deaths: fromPermalink ? 2 : 4,
            totalEnergy: fromPermalink ? 300 : 400,
            averageEnergy: 2.0,
            averageHealth: fromPermalink ? 0.95 : 0.9
          },
          agents: owners.viewAgents ? structuredClone(owners.viewAgents) : fromPermalink ? [{ position: [200.0, 200.0], health: 0.95,
            color: [0.1, 0.7, 0.3], boost: false }] : []
        };
      }
    };
  }
`;

async function runOwnerLifecycleCases(page, context) {
  const observations = { refusals: [], recoveries: [], replacements: [], presentationRecoveries: [], automaticFaults: [] };
  await page.evaluate(() => {
    const read = File.prototype.arrayBuffer;
    File.prototype.arrayBuffer = function () {
      window.__ownerFileRead = read.call(this);
      return window.__ownerFileRead;
    };
  });
  const state = () => page.evaluate(() => ({
    records: window.__ownerTest.records,
    session: document.getElementById("renderer-status").dataset.sessionId,
    pendingTimers: window.__ownerTimers.pending.size,
    maximumTimers: window.__ownerTimers.maximum,
    pendingFrames: window.__ownerFrames.pending.size,
    maximumFrames: window.__ownerFrames.maximum,
    frameCallbacks: window.__ownerFrames.callbacks,
    presentedTick: document.getElementById("renderer-status").dataset.snapshotTick,
    presentationState: document.getElementById("renderer-status").dataset.presentationState,
    rendererStatus: document.getElementById("renderer-status").textContent,
    ownerState: { ...document.getElementById("local-owner-state").dataset },
    ownerNotice: document.getElementById("local-owner-state").textContent,
    ownerNoticeHidden: document.getElementById("local-owner-state").hidden,
    speed: document.getElementById("steps-per-frame").value,
    preset: document.getElementById("brain-preset").value,
  }));
  const activeOwner = (value) => {
    const live = value.records.filter((owner) => owner.freeCalls === 0);
    if (live.length !== 1 || value.records.some((owner) => owner.freeCalls > 1)
        || value.session !== live[0].sessionId
        || value.pendingFrames !== 1 || value.maximumFrames !== 1) {
      throw new Error(`Expected one live, presented owner: ${JSON.stringify(value)}`);
    }
    return live[0];
  };
  const setSpeed = (speed) => page.evaluate((value) => {
    const input = document.getElementById("steps-per-frame");
    input.value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, speed);
  const checkpointFile = { name: "lifecycle.sbcheckpoint", mimeType: "application/octet-stream", buffer: Buffer.from([42]) };
  const scientificFile = { name: "native-world.sbworld", mimeType: "application/octet-stream", buffer: Buffer.from([77]) };
  const replace = async (operation) => {
    if (operation === "checkpoint" || operation === "scientific") {
      const selector = operation === "scientific" ? "#world-checkpoint-import" : "#checkpoint-load";
      await page.evaluate(() => { window.__ownerFileRead = null; });
      await page.setInputFiles(selector, operation === "scientific" ? scientificFile : checkpointFile);
      await page.evaluate(async (input) => {
        if (!window.__ownerFileRead) throw new Error("Checkpoint import did not read its file");
        await window.__ownerFileRead;
        if (document.querySelector(input).disabled) throw new Error("Checkpoint import did not finish");
      }, selector);
    } else {
      await page.evaluate((kind) => {
        if (kind === "permalink") {
          document.getElementById("permalink-input").value = "sbw1.replacement";
          document.getElementById("load-permalink-btn").click();
        } else {
          document.getElementById("reset-btn").click();
        }
      }, operation);
    }
    await context.clock.runFor(32);
  };

  observations.brainFamilies = [];
  const defaultFamily = activeOwner(await state()).preset;
  if (defaultFamily !== "mlp") throw new Error("Browser did not pass its default real MLP family to the owner");
  for (const preset of ["dwraon", "assembly", "wander", "none", "mlp"]) {
    await page.selectOption("#brain-preset", preset);
    await replace("reset");
    const current = activeOwner(await state());
    const disabled = await page.evaluate(() => ["checkpoint-save", "checkpoint-browser-save"].map((id) => document.getElementById(id).disabled));
    if (current.preset !== preset || disabled.some((value) => value !== (preset === "wander"))) {
      throw new Error(`Family selection or continuation capability is incorrect: ${JSON.stringify({ preset, current, disabled })}`);
    }
    observations.brainFamilies.push({ preset, owner: current.id, saveDisabled: disabled });
  }

  // A stale package that ignores mixed_brains, or an incomplete producer that
  // labels only two families as mixed, must not replace the active owner.
  const beforeMixedRequest = activeOwner(await state());
  for (const mismatch of ["ignored", "missing_family"]) {
    await page.evaluate((kind) => {
      window.__ownerTest.ignoreMixedChoice = kind === "ignored";
      window.__ownerTest.mixedFounderFamilies = kind === "missing_family" ? ["mlp", "dwraon"] : null;
    }, mismatch);
    await page.selectOption("#brain-preset", "mixed");
    await replace("reset");
    const refused = await state();
    if (activeOwner(refused).id !== beforeMixedRequest.id || refused.records.at(-1).freeCalls !== 1) {
      throw new Error("An unsupported mixed founder request replaced the active owner or leaked its candidate");
    }
  }
  await page.evaluate(() => {
    window.__ownerTest.ignoreMixedChoice = false;
    window.__ownerTest.mixedFounderFamilies = null;
  });
  await replace("reset");
  const freshMixed = activeOwner(await state());
  const freshMixedControls = await page.evaluate(() => ({
    resetDisabled: document.getElementById("reset-btn").disabled,
    saveDisabled: document.getElementById("checkpoint-save").disabled,
    recipeKind: document.getElementById("launch-info").dataset.kind,
    recipeText: document.getElementById("launch-info").textContent,
  }));
  if (freshMixed.preset !== "mixed" || freshMixedControls.resetDisabled || freshMixedControls.saveDisabled
      || freshMixedControls.recipeKind !== "browser_launch" || !freshMixedControls.recipeText.includes("Recipe v2")
      || !freshMixedControls.recipeText.includes("MLP + DWRAON + Assembly")) {
    throw new Error("The explicit mixed founder choice did not create a usable version two recipe");
  }

  // A continuation can carry several actual evaluator families without inventing
  // a founder distribution. Its saved state remains runnable and saveable; only
  // an explicit new-world choice permits reset.
  await page.evaluate(() => {
    window.__ownerTest.checkpointPreset = "mixed";
    window.__ownerTest.checkpointFamilies = ["assembly", "mlp", "dwraon"];
  });
  await replace("checkpoint");
  const mixedState = await state();
  const mixedOwner = activeOwner(mixedState);
  const mixedControls = await page.evaluate(() => ({
    resetDisabled: document.getElementById("reset-btn").disabled,
    saveDisabled: document.getElementById("checkpoint-save").disabled,
    browserSaveDisabled: document.getElementById("checkpoint-browser-save").disabled,
    capability: document.getElementById("checkpoint-capability").textContent,
    recipeKind: document.getElementById("launch-info").dataset.kind,
  }));
  if (mixedOwner.preset !== "mixed" || mixedState.preset !== "mixed_continuation" || mixedState.speed !== "0"
      || !mixedControls.resetDisabled || mixedControls.saveDisabled || mixedControls.browserSaveDisabled
      || !mixedControls.capability.includes("assembly + mlp + dwraon")
      || mixedControls.recipeKind !== "checkpoint_continuation") {
    throw new Error(`Mixed continuation was collapsed or could not continue: ${JSON.stringify({ mixedState, mixedControls })}`);
  }
  await page.evaluate(() => document.getElementById("reset-btn").dispatchEvent(new Event("click")));
  await context.clock.runFor(32);
  if (activeOwner(await state()).id !== mixedOwner.id) {
    throw new Error("A reset without a new family discarded the mixed continuation");
  }
  await setSpeed(1);
  await context.clock.runFor(96);
  if (activeOwner(await state()).tick <= mixedOwner.tick) throw new Error("Mixed continuation did not resume");
  await page.selectOption("#brain-preset", "assembly");
  if (await page.isDisabled("#reset-btn")
      || await page.getAttribute("#launch-info", "data-kind") !== "checkpoint_continuation") {
    throw new Error("A family choice changed the live recipe or left reset unavailable");
  }
  await replace("reset");
  const chosenOwner = activeOwner(await state());
  if (chosenOwner.id === mixedOwner.id || chosenOwner.preset !== "assembly") {
    throw new Error("An explicit family choice did not create the requested new world");
  }
  await page.evaluate(() => { window.__ownerTest.checkpointFamilies = ["mlp", "neuroflow"]; });
  await replace("checkpoint");
  if (activeOwner(await state()).id !== chosenOwner.id
      || !await page.textContent("#checkpoint-status").then((text) => text.includes("brain-family roster"))) {
    throw new Error("Unsupported mixed families replaced the active world");
  }
  await page.evaluate(() => {
    window.__ownerTest.checkpointFamilies = ["assembly", "mlp"];
  });
  await replace("checkpoint");
  if ((await state()).preset !== "mixed_continuation" || !await page.isDisabled("#reset-btn")) {
    throw new Error("A saved mixture lost its explicit-reset guard");
  }
  await page.evaluate(() => {
    document.getElementById("permalink-input").value = "sbb1.mixed_fixture";
    document.getElementById("load-permalink-btn").click();
  });
  await context.clock.runFor(32);
  const mixedRestart = activeOwner(await state());
  if (mixedRestart.preset !== "mixed" || (await state()).preset !== "mixed"
      || await page.isDisabled("#reset-btn")
      || await page.getAttribute("#launch-info", "data-kind") !== "browser_launch") {
    throw new Error("Loading a mixed founder recipe retained the saved-continuation reset guard");
  }
  observations.mixedFounders = { owner: freshMixed.id, restartedOwner: mixedRestart.id,
    stalePackageRefused: true, missingFamilyRefused: true, recipeVersion: 2 };
  await page.evaluate(() => {
    window.__ownerTest.checkpointPreset = null;
    window.__ownerTest.checkpointFamilies = null;
  });
  await page.selectOption("#brain-preset", "mlp");
  await replace("reset");
  observations.mixedContinuation = { owner: mixedOwner.id, families: ["assembly", "mlp", "dwraon"],
    resetRefused: true, explicitResetOwner: chosenOwner.id, unsupportedPreservedOwner: chosenOwner.id };

  // The raw scientific file is deliberately a different format and ownership
  // contract from a full browser continuation. Exercise the production controls
  // with this explicit owner double; Rust tests prove the actual codec/science.
  await setSpeed(0);
  const beforeScientific = activeOwner(await state());
  await page.evaluate(() => {
    window.__ownerTest.checkpointPreset = "mixed";
    window.__ownerTest.checkpointFamilies = ["assembly", "mlp"];
  });
  await replace("scientific");
  const scientificState = await state();
  const scientificOwner = activeOwner(scientificState);
  const scientificUi = await page.evaluate(() => ({
    kind: document.getElementById("launch-info").dataset.kind,
    text: document.getElementById("launch-info").textContent,
    sharingDisabled: ["copy-permalink-btn", "fork-btn"].every((id) => document.getElementById(id).disabled),
    continuationEnabled: !document.getElementById("checkpoint-save").disabled,
    exportEnabled: !document.getElementById("world-checkpoint-export").disabled,
    resetDisabled: document.getElementById("reset-btn").disabled,
    recoveryEnabled: document.getElementById("checkpoint-recovery-enabled").checked,
    link: document.getElementById("permalink-input").value,
  }));
  if (scientificOwner.id === beforeScientific.id || scientificOwner.tick !== 73 || scientificState.speed !== "0"
      || scientificState.records[beforeScientific.id - 1].freeCalls !== 1 || scientificState.pendingTimers !== 1
      || scientificOwner.preset !== "mixed" || scientificState.preset !== "mixed_continuation"
      || scientificUi.kind !== "scientific_checkpoint" || !scientificUi.text.includes("18446744073709551615")
      || !scientificUi.text.includes("new paused browser session") || !scientificUi.sharingDisabled
      || !scientificUi.continuationEnabled || !scientificUi.exportEnabled || !scientificUi.resetDisabled
      || scientificUi.recoveryEnabled || scientificUi.link !== "") {
    throw new Error(`Scientific import changed its saved cut, family, or ownership contract: ${JSON.stringify({ scientificState, scientificUi })}`);
  }
  const downloadPromise = page.waitForEvent("download");
  await page.evaluate(() => document.getElementById("world-checkpoint-export").click());
  const scientificDownload = await downloadPromise;
  const downloaded = [];
  for await (const chunk of await scientificDownload.createReadStream()) downloaded.push(chunk);
  const exported = activeOwner(await state());
  if (scientificDownload.suggestedFilename() !== "scriptbots-scientific-tick-73.sbworld"
      || !Buffer.concat(downloaded).equals(Buffer.from([77]))
      || exported.id !== scientificOwner.id || exported.tick !== scientificOwner.tick
      || exported.driveCalls !== scientificOwner.driveCalls || exported.worldExports !== 1) {
    throw new Error("Scientific export changed the owner or did not download its actual bytes");
  }
  const scientificRefusals = [];
  for (const [name, buffer, readExpected] of [["empty", Buffer.alloc(0), false],
    ["oversized", Buffer.alloc(1025), false], ["corrupt", Buffer.from([0]), true],
    ["full-owner-is-not-science", Buffer.from([42]), true]]) {
    await page.evaluate(() => { window.__ownerFileRead = null; });
    await page.setInputFiles("#world-checkpoint-import", { name: `${name}.sbworld`, mimeType: "application/octet-stream", buffer });
    await page.evaluate(async () => { if (window.__ownerFileRead) await window.__ownerFileRead; });
    await context.clock.runFor(32);
    const refused = await state();
    const message = await page.textContent("#world-checkpoint-status");
    const readObserved = await page.evaluate(() => window.__ownerFileRead !== null);
    if (activeOwner(refused).id !== scientificOwner.id || activeOwner(refused).tick !== 73
        || refused.records.length !== scientificState.records.length || readObserved !== readExpected
        || !message.startsWith("Scientific import failed:")) {
      throw new Error(`Scientific ${name} refusal replaced the world or read oversized bytes`);
    }
    scientificRefusals.push({ name, readObserved, message });
  }
  await page.evaluate(() => {
    window.__ownerTest.checkpointPreset = null;
    window.__ownerTest.checkpointFamilies = null;
  });
  observations.scientificTransfer = { sourceOwner: beforeScientific.id, importedOwner: scientificOwner.id,
    savedTick: scientificOwner.tick, ui: scientificUi, exportName: scientificDownload.suggestedFilename(),
    refusals: scientificRefusals, evidence: "real DOM/download and explicit WASM lifecycle double" };
  await page.selectOption("#brain-preset", "mlp");
  await replace("reset");

  // Keep reading the active owner after presentation faults, without flooding
  // the UI/log or creating a second scientific timer or RAF chain.
  await setSpeed(1);
  await context.clock.runFor(32);
  const beforeFrameFailure = await state();
  const frameOwner = activeOwner(beforeFrameFailure);
  await page.evaluate((ownerId) => {
    window.__presentationReports = 0;
    const status = document.getElementById("renderer-status");
    window.__presentationObserver = new MutationObserver(() => {
      if (status.textContent.startsWith("Presentation interrupted:")) window.__presentationReports += 1;
    });
    window.__presentationObserver.observe(status, { childList: true, characterData: true, subtree: true });
    window.__ownerTest.frameFailure = { ownerId, remaining: -1 };
  }, frameOwner.id);
  await context.clock.runFor(160);
  const failingFrames = await state();
  const reporting = await page.evaluate(() => ({
    updates: window.__presentationReports,
    logs: document.getElementById("log").textContent.split("Presentation interrupted:").length - 1,
  }));
  if (activeOwner(failingFrames).id !== frameOwner.id
      || activeOwner(failingFrames).frameCalls <= frameOwner.frameCalls + 1
      || activeOwner(failingFrames).tick <= frameOwner.tick || failingFrames.pendingTimers !== 1
      || failingFrames.presentationState !== "error" || reporting.updates !== 1 || reporting.logs !== 1) {
    throw new Error(`Presentation failure stopped scheduling or flooded reporting: ${JSON.stringify({ failingFrames, reporting })}`);
  }
  await page.evaluate(() => { window.__ownerTest.frameFailure = null; });
  await context.clock.runFor(64);
  const frameRecovered = await state();
  if (activeOwner(frameRecovered).id !== frameOwner.id || frameRecovered.presentationState
      || Number(frameRecovered.presentedTick) <= frameOwner.tick
      || frameRecovered.pendingTimers !== 1 || frameRecovered.maximumTimers !== 1
      || !await page.evaluate(() => document.getElementById("log").textContent.includes("Presentation resumed"))) {
    throw new Error("The existing owner failed to resume presentation after frame reads recovered");
  }
  await page.evaluate(() => window.__presentationObserver.disconnect());
  observations.presentationRecoveries.push({ fault: "repeated frame read", owner: frameOwner.id,
    attemptedFrames: activeOwner(failingFrames).frameCalls - frameOwner.frameCalls, reports: reporting,
    presentedTick: frameRecovered.presentedTick });

  // Fail after actually modifying the Canvas during capture of a paused world.
  // Recovery must repaint the same publication even though capture was refused;
  // merely continuing callbacks or trusting the old paint identity leaves red.
  await setSpeed(0);
  await context.clock.runFor(32);
  const pausedBeforePaint = await state();
  const pausedOwner = activeOwner(pausedBeforePaint);
  await page.evaluate(() => {
    const fill = CanvasRenderingContext2D.prototype.fillRect;
    window.__canvasFaults = 0;
    CanvasRenderingContext2D.prototype.fillRect = function (...args) {
      if (this.canvas.id !== "sim-canvas") return fill.apply(this, args);
      CanvasRenderingContext2D.prototype.fillRect = fill;
      this.fillStyle = "#ff0000";
      fill.apply(this, args);
      window.__canvasFaults += 1;
      throw new Error("intentional Canvas draw failure");
    };
    document.getElementById("capture-btn").click();
  });
  await context.clock.runFor(16);
  const interruptedPaint = await page.evaluate(() => ({
    faults: window.__canvasFaults,
    capture: document.getElementById("capture-status").dataset.state,
    pixel: Array.from(document.getElementById("sim-canvas").getContext("2d").getImageData(0, 0, 1, 1).data),
  }));
  if (interruptedPaint.faults !== 1 || interruptedPaint.capture !== "error"
      || interruptedPaint.pixel.join(",") !== "255,0,0,255") {
    throw new Error(`Canvas failure did not reach a partial paint and refuse capture: ${JSON.stringify(interruptedPaint)}`);
  }
  await context.clock.runFor(64);
  const repainted = await state();
  const pixel = await page.evaluate(() => Array.from(document.getElementById("sim-canvas")
    .getContext("2d").getImageData(0, 0, 1, 1).data));
  if (activeOwner(repainted).id !== pausedOwner.id || activeOwner(repainted).tick !== pausedOwner.tick
      || repainted.presentedTick !== pausedBeforePaint.presentedTick || repainted.presentationState
      || pixel.join(",") !== "11,17,32,255" || repainted.pendingTimers !== 1 || repainted.maximumTimers !== 1) {
    throw new Error(`Canvas failed to repaint the paused publication: ${JSON.stringify({ repainted, pixel })}`);
  }
  observations.presentationRecoveries.push({ fault: "partial Canvas draw", owner: pausedOwner.id,
    unchangedTick: repainted.presentedTick, interruptedPixel: interruptedPaint.pixel, recoveredPixel: pixel });

  for (const operation of ["reset", "permalink", "checkpoint"]) {
    const previous = activeOwner(await state());
    await page.evaluate((ownerId) => {
      window.__ownerTest.frameFailure = { ownerId, remaining: -1 };
    }, previous.id);
    await context.clock.runFor(32);
    if ((await state()).presentationState !== "error") throw new Error("Replacement case did not observe a presentation fault");
    await replace(operation);
    const recovered = await state();
    const next = activeOwner(recovered);
    if (next.id === previous.id || recovered.records[previous.id - 1].freeCalls !== 1
        || recovered.presentationState || recovered.pendingTimers !== 1 || recovered.maximumTimers !== 1) {
      throw new Error(`${operation} did not recover a failed presentation: ${JSON.stringify(recovered)}`);
    }
    observations.presentationRecoveries.push({ fault: "persistent owner frame read", operation,
      previousOwner: previous.id, presentedOwner: next.id, presentedTick: recovered.presentedTick });
  }
  await page.evaluate(() => { window.__ownerTest.frameFailure = null; });

  // Refusals after allocation are different from a decoder rejecting input:
  // each failed candidate must be freed without moving the paused old world.
  await setSpeed(0);
  for (const operation of ["reset", "permalink", "checkpoint", "scientific"]) {
    for (const failure of ["create", "speed", "frame", "snapshot", "identity", "owner_status", "owner_status_missing",
      "owner_status_schema", "owner_status_foreign", "launch", "launch_schema", "launch_seed",
      ["checkpoint", "scientific"].includes(operation) ? "preset" : "permalink",
      ...(operation === "scientific" ? ["launch_missing", "families"] : [])]) {
      const before = await state();
      const previous = activeOwner(before);
      await page.evaluate((stage) => { window.__ownerTest.nextFailure = stage; }, failure);
      await replace(operation);
      const after = await state();
      const retained = activeOwner(after);
      const candidates = after.records.slice(before.records.length);
      if (retained.id !== previous.id || retained.tick !== previous.tick
          || after.speed !== before.speed || after.preset !== before.preset
          || after.pendingTimers !== 1 || after.maximumTimers !== 1
          || candidates.length !== (failure === "create" ? 0 : 1)
          || candidates.some((owner) => owner.freeCalls !== 1)) {
        throw new Error(`${operation}/${failure} changed the active world or leaked its candidate: ${JSON.stringify(after)}`);
      }
      observations.refusals.push({ operation, failure, retainedOwner: retained.id,
        rejectedOwner: candidates[0]?.id ?? null, retainedTick: retained.tick });
    }
  }

  // A large but valid owner remains usable when the bounded URL codec cannot
  // admit its original recipe. Neither copy nor variant may invent a link.
  await page.evaluate(() => { window.__ownerTest.nextFailure = "launch_unshareable"; });
  await replace("reset");
  const unshareable = activeOwner(await state());
  const unshareableUi = await page.evaluate(() => ({
    text: document.getElementById("launch-info").textContent,
    controls: ["copy-permalink-btn", "fork-btn"].map((id) => document.getElementById(id).disabled),
    link: document.getElementById("permalink-input").value,
  }));
  if (unshareable.permalinkCalls !== 0 || !unshareableUi.controls.every(Boolean)
      || unshareableUi.link !== "" || !unshareableUi.text.includes("exceeds the link size limit")
      || !unshareableUi.text.includes(`Initial seed ${unshareable.seed}`)) {
    throw new Error(`A valid unshareable recipe lost its owner or offered an invented link: ${JSON.stringify(unshareableUi)}`);
  }
  await replace("reset");
  if (await page.locator("#copy-permalink-btn").isDisabled() || await page.locator("#fork-btn").isDisabled()) {
    throw new Error("A fresh bounded recipe did not restore sharing after an unshareable owner");
  }
  observations.unshareableRecipe = { owner: unshareable.id, ui: unshareableUi };

  // A stopped pump must stay stopped until a replacement succeeds. Check drive
  // calls as well as ticks: duplicate timers can drive the same elapsed boundary
  // without producing additional science, so tick progress alone is insufficient.
  for (const operation of ["reset", "permalink", "checkpoint"]) {
    await setSpeed(1);
    await context.clock.runFor(64);
    const previous = activeOwner(await state());
    await page.evaluate((id) => {
      window.__ownerTest.failDriveId = id;
      window.__ownerTest.frameFailure = { ownerId: id, remaining: 1 };
    }, previous.id);
    await context.clock.runFor(32);
    const stopped = await state();
    if (stopped.pendingTimers !== 0) throw new Error("Clock fault left a pump scheduled");
    await context.clock.runFor(80);
    const stillStopped = await state();
    if (activeOwner(stillStopped).driveCalls !== activeOwner(stopped).driveCalls
        || activeOwner(stillStopped).frameCalls <= activeOwner(stopped).frameCalls
        || stillStopped.pendingTimers !== 0 || stillStopped.presentationState
        || !await page.evaluate(() => document.getElementById("log").textContent.includes("Simulation clock stopped"))) {
      throw new Error("Presentation recovery restarted or concealed a stopped scientific clock");
    }
    await page.evaluate(() => {
      // The clock fault was transient. Refusing a candidate must still preserve
      // the old owner's stopped state rather than implicitly trying it again.
      window.__ownerTest.failDriveId = null;
      window.__ownerTest.frameFailure = null;
      window.__ownerTest.nextFailure = "speed";
    });
    await replace(operation);
    const refused = await state();
    if (activeOwner(refused).id !== previous.id || refused.pendingTimers !== 0
        || activeOwner(refused).driveCalls !== activeOwner(stopped).driveCalls
        || activeOwner(refused).tick !== activeOwner(stopped).tick) {
      throw new Error(`${operation} refusal restarted or changed the stopped owner`);
    }
    await replace(operation);
    const replaced = await state();
    const next = activeOwner(replaced);
    if (next.id === previous.id || replaced.records[previous.id - 1].freeCalls !== 1
        || replaced.pendingTimers !== 1 || replaced.maximumTimers !== 1
        || (operation === "checkpoint" && (next.tick !== 37 || replaced.speed !== "0" || replaced.preset !== "mlp"))) {
      throw new Error(`${operation} failed to replace the stopped world: ${JSON.stringify(replaced)}`);
    }
    await setSpeed(1);
    await context.clock.runFor(96);
    const resumed = await state();
    const running = activeOwner(resumed);
    if (running.tick <= next.tick || running.driveCalls <= next.driveCalls
        || resumed.records[previous.id - 1].driveCalls !== activeOwner(stopped).driveCalls
        || resumed.pendingTimers !== 1 || resumed.maximumTimers !== 1) {
      throw new Error(`${operation} did not resume exactly one new clock: ${JSON.stringify(resumed)}`);
    }
    observations.recoveries.push({ operation, previousOwner: previous.id, newOwner: next.id,
      tickBeforeResume: next.tick, tickAfterResume: running.tick, pendingTimers: resumed.pendingTimers });
  }

  // The explicit WASM double publishes a completed scientific fault before its
  // journal settles. The production timer must keep draining evidence, expose
  // the fault immediately, then stop only that timer while paint stays readable.
  for (const operation of ["reset", "permalink", "checkpoint"]) {
    await setSpeed(1);
    await context.clock.runFor(32);
    const previous = activeOwner(await state());
    await page.evaluate((ownerId) => {
      window.__ownerTest.scientificFaultId = ownerId;
      window.__ownerTest.holdFaultDrain = true;
    }, previous.id);
    await context.clock.runFor(64);
    const draining = await state();
    const faulted = activeOwner(draining);
    const controls = await page.evaluate(() => ({
      stopped: ["steps-per-frame", "checkpoint-save", "checkpoint-browser-save", "world-checkpoint-export",
        "checkpoint-recovery-enabled"].every((id) => document.getElementById(id).disabled),
      canReplace: ["reset-btn", "checkpoint-load", "load-permalink-btn"]
        .every((id) => !document.getElementById(id).disabled),
    }));
    if (faulted.id !== previous.id || faulted.tick !== previous.tick + 1 || faulted.journalSettled
        || draining.pendingTimers !== 1 || draining.ownerNoticeHidden
        || draining.ownerState.state !== "draining" || draining.ownerState.tick !== String(faulted.tick)
        || draining.ownerState.faultCode !== "brain_spawn_fixture" || !controls.stopped || !controls.canReplace
        || !draining.ownerNotice.includes("Waiting for the retained journal")
        || !draining.ownerNotice.includes("<img src=x onerror=window.__faultMarkupExecuted=true>")
        || await page.locator("#local-owner-state img").count() !== 0) {
      throw new Error(`Completed fault was concealed or abandoned before journal settlement: ${JSON.stringify({ draining, controls })}`);
    }
    await setSpeed(3);
    await page.evaluate(() => {
      document.dispatchEvent(new Event("visibilitychange"));
      document.getElementById("remote-connect").click();
    });
    await context.clock.runFor(32);
    const stillDraining = await state();
    if (activeOwner(stillDraining).tick !== faulted.tick
        || activeOwner(stillDraining).speedCalls !== faulted.speedCalls || stillDraining.pendingTimers !== 1
        || !await page.isDisabled("#remote-local")
        || !(await page.textContent("#remote-status")).includes("still settling its fault journal")
        || await page.evaluate(() => !!window.__faultMarkupExecuted)) {
      throw new Error("Playback or remote connection interrupted the faulted owner's journal drain");
    }
    await page.evaluate(() => { window.__ownerTest.holdFaultDrain = false; });
    await context.clock.runFor(64);
    const stopped = await state();
    if (!activeOwner(stopped).journalSettled || stopped.pendingTimers !== 0
        || stopped.ownerNoticeHidden || stopped.ownerState.state !== "faulted"
        || stopped.ownerState.tick !== String(faulted.tick) || stopped.presentedTick !== String(faulted.tick)
        || !stopped.ownerNotice.includes("Load a saved continuation or use Reset")) {
      throw new Error(`Settled scientific fault failed to stop its clock visibly: ${JSON.stringify(stopped)}`);
    }
    await context.clock.runFor(128);
    const retained = activeOwner(await state());
    if (retained.driveCalls !== activeOwner(stopped).driveCalls || retained.tick !== faulted.tick
        || retained.frameCalls <= activeOwner(stopped).frameCalls || retained.freeCalls !== 0) {
      throw new Error("Terminal fault restarted time or discarded its readable world");
    }
    await page.evaluate(() => { window.__ownerTest.nextFailure = "owner_status"; });
    await replace(operation);
    const refused = await state();
    if (activeOwner(refused).id !== previous.id || refused.pendingTimers !== 0
        || refused.ownerState.state !== "faulted" || activeOwner(refused).tick !== faulted.tick) {
      throw new Error(`${operation} refusal cleared the terminal scientific fault`);
    }
    await replace(operation);
    const recovered = await state();
    const next = activeOwner(recovered);
    if (next.id === previous.id || recovered.records[previous.id - 1].freeCalls !== 1
        || !recovered.ownerNoticeHidden || recovered.pendingTimers !== 1 || recovered.maximumTimers !== 1
        || recovered.records[previous.id - 1].driveCalls !== retained.driveCalls) {
      throw new Error(`${operation} did not explicitly replace the stopped owner exactly once`);
    }
    observations.automaticFaults.push({ operation, previousOwner: previous.id, completedTick: faulted.tick,
      drainingTimers: draining.pendingTimers, stoppedTimers: stopped.pendingTimers, journalSettled: true,
      retainedFrameReads: retained.frameCalls - activeOwner(stopped).frameCalls, replacementOwner: next.id });
  }

  for (const operation of ["permalink", "reset", "checkpoint", "reset"]) {
    const previous = activeOwner(await state());
    await replace(operation);
    const after = await state();
    const next = activeOwner(after);
    if (next.id === previous.id || after.records[previous.id - 1].freeCalls !== 1
        || after.pendingTimers !== 1 || after.maximumTimers !== 1) {
      throw new Error(`Running ${operation} replacement leaked an owner or duplicated its timer`);
    }
    observations.replacements.push({ operation, previousOwner: previous.id, newOwner: next.id });
  }

  const beginDelayedImport = async (scientific = false) => {
    await page.evaluate(() => {
      const read = File.prototype.arrayBuffer;
      window.__releaseOwnerRead = null;
      File.prototype.arrayBuffer = function () {
        return new Promise((resolve, reject) => {
          window.__releaseOwnerRead = () => {
            File.prototype.arrayBuffer = read;
            return read.call(this).then(resolve, reject);
          };
        });
      };
    });
    await page.setInputFiles(scientific ? "#world-checkpoint-import" : "#checkpoint-load", scientific ? scientificFile : checkpointFile);
    if (!await page.evaluate(() => typeof window.__releaseOwnerRead === "function")) {
      throw new Error("Delayed import did not reach its asynchronous read boundary");
    }
  };
  const releaseCancelledImport = async (scientific = false) => {
    await page.evaluate(() => window.__releaseOwnerRead());
    if (!await page.evaluate((isScientific) => document.getElementById(isScientific ? "world-checkpoint-status" : "checkpoint-status")
      .textContent.startsWith(isScientific ? "Scientific import cancelled" : "Load cancelled"), scientific)) {
      throw new Error("Stale continuation read was not cancelled");
    }
  };

  await setSpeed(0);
  await beginDelayedImport();
  await replace("reset");
  const reset = await state();
  await releaseCancelledImport();
  await context.clock.runFor(32);
  const afterStaleReset = await state();
  if (activeOwner(afterStaleReset).id !== activeOwner(reset).id
      || activeOwner(afterStaleReset).tick !== activeOwner(reset).tick
      || afterStaleReset.records.length !== reset.records.length) {
    throw new Error("Stale continuation replaced or allocated over the reset world");
  }
  observations.staleResetPreservedOwner = activeOwner(reset).id;

  // A connecting remote transport is enough to leave local mode. No server or
  // remote protocol behavior is asserted by this inert socket double.
  await beginDelayedImport();
  await page.evaluate(() => {
    window.WebSocket = class { addEventListener() {} close() {} };
    document.getElementById("remote-connect").click();
  });
  const remote = await state();
  if (remote.pendingTimers !== 0 || !await page.isDisabled("#reset-btn")) {
    throw new Error("Remote mode did not suspend local scheduling and replacement controls");
  }
  await releaseCancelledImport();
  await page.evaluate(() => {
    // Dispatch directly to exercise the guards even though the controls are disabled.
    document.getElementById("reset-btn").dispatchEvent(new Event("click"));
    document.getElementById("load-permalink-btn").dispatchEvent(new Event("click"));
  });
  await context.clock.runFor(64);
  const remoteAfter = await state();
  if (activeOwner(remoteAfter).id !== activeOwner(remote).id
      || activeOwner(remoteAfter).tick !== activeOwner(remote).tick
      || activeOwner(remoteAfter).driveCalls !== activeOwner(remote).driveCalls
      || remoteAfter.records.length !== remote.records.length || remoteAfter.pendingTimers !== 0) {
    throw new Error("Remote mode changed, freed, or drove the retained local owner");
  }
  await page.evaluate(() => document.getElementById("remote-local").click());
  await setSpeed(1);
  await context.clock.runFor(96);
  const returned = await state();
  if (activeOwner(returned).id !== activeOwner(remote).id
      || activeOwner(returned).tick <= activeOwner(remote).tick
      || returned.pendingTimers !== 1 || returned.maximumTimers !== 1) {
    throw new Error("Return to local failed to resume its retained world with one timer");
  }
  observations.staleRemotePreservedOwner = activeOwner(returned).id;

  await setSpeed(0);
  await beginDelayedImport(true);
  await replace("reset");
  const scientificReset = await state();
  await releaseCancelledImport(true);
  await context.clock.runFor(32);
  if (activeOwner(await state()).id !== activeOwner(scientificReset).id
      || (await state()).records.length !== scientificReset.records.length) {
    throw new Error("A delayed scientific import replaced a newer local world");
  }
  await beginDelayedImport(true);
  await page.evaluate(() => document.getElementById("remote-connect").click());
  const scientificRemote = await state();
  await releaseCancelledImport(true);
  if (!await page.isDisabled("#world-checkpoint-import") || !await page.isDisabled("#world-checkpoint-export")) {
    throw new Error("Scientific transfer controls stayed enabled while viewing a remote owner");
  }
  await page.evaluate(() => document.getElementById("world-checkpoint-export").dispatchEvent(new Event("click")));
  await context.clock.runFor(32);
  if ((await state()).records.length !== scientificRemote.records.length
      || activeOwner(await state()).id !== activeOwner(scientificRemote).id
      || activeOwner(await state()).worldExports !== activeOwner(scientificRemote).worldExports
      || (await state()).pendingTimers !== 0) {
    throw new Error("Scientific transfer changed the retained local owner during a remote session");
  }
  await page.evaluate(() => document.getElementById("remote-local").click());
  await context.clock.runFor(32);
  observations.scientificTransfer.staleResetOwner = activeOwner(scientificReset).id;
  observations.scientificTransfer.staleRemoteOwner = activeOwner(scientificRemote).id;

  // Real IndexedDB and DOM, with the same explicit WASM owner double. These
  // cases observe storage refusal and ownership races; stats_dom.test.js also
  // exercises reload and continuation through the generated Rust/WASM package.
  await setSpeed(0);
  await replace("checkpoint");
  const browserClick = async (selector, prefix) => {
    let timeout;
    try {
      return await Promise.race([
        page.evaluate(({ selector, prefix }) => new Promise((resolve) => {
          const status = document.getElementById("checkpoint-browser-status");
          const observer = new MutationObserver(() => {
            if (status.textContent.startsWith(prefix)) {
              observer.disconnect();
              resolve(status.textContent);
            }
          });
          observer.observe(status, { childList: true, characterData: true, subtree: true });
          document.querySelector(selector).click();
        }), { selector, prefix }),
        new Promise((_, reject) => {
          timeout = setTimeout(() => reject(new Error(`${selector} did not produce ${prefix}`)), 10_000);
        }),
      ]);
    } finally {
      clearTimeout(timeout);
    }
  };
  await browserClick("#checkpoint-browser-save", "Saved continuation in this browser:");
  await page.evaluate(async () => {
    const { BrowserContinuationStore } = await import("/continuation-store.js");
    window.__storedGoodRecord = await new BrowserContinuationStore(1024).read();
    window.__replaceStoredRecord = (record) => new Promise((resolve, reject) => {
      const open = indexedDB.open("scriptbots-continuations", 2);
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const database = open.result;
        const transaction = database.transaction("continuations", "readwrite");
        transaction.oncomplete = () => { database.close(); resolve(); };
        transaction.onabort = () => { database.close(); reject(transaction.error); };
        transaction.objectStore("continuations").put(record, "latest");
      };
    });
  });

  const storedRefusals = [];
  for (const defect of ["tick", "same-tick swap", "corrupt", "oversized", "version"]) {
    await page.evaluate(async (defect) => {
      const record = { ...window.__storedGoodRecord };
      if (defect === "tick") {
        delete record.source; // Legacy tick-only saves still verify their bytes.
        record.tick = String(BigInt(record.tick) + 1n);
      }
      if (defect === "same-tick swap") {
        const bytes = await record.blob.arrayBuffer();
        new DataView(bytes).setBigUint64(9, BigInt(record.source.sessionId) + 1n, true);
        record.blob = new Blob([bytes]);
      }
      if (defect === "corrupt") record.blob = new Blob([new Uint8Array([0])]);
      if (defect === "oversized") record.blob = new Blob([new Uint8Array(1025)]);
      if (defect === "version") record.schema = "scriptbots.browser-continuation.v999";
      await window.__replaceStoredRecord(record);
      const read = Blob.prototype.arrayBuffer;
      window.__storedReadCount = 0;
      window.__restoreBlobRead = () => { Blob.prototype.arrayBuffer = read; };
      Blob.prototype.arrayBuffer = function () { window.__storedReadCount += 1; return read.call(this); };
    }, defect);
    const before = await state();
    const message = await browserClick("#checkpoint-browser-restore", "Browser restore failed:");
    await context.clock.runFor(32);
    const after = await state();
    const reads = await page.evaluate(() => { window.__restoreBlobRead(); return window.__storedReadCount; });
    const candidates = after.records.slice(before.records.length);
    if (activeOwner(after).id !== activeOwner(before).id || activeOwner(after).tick !== activeOwner(before).tick
        || candidates.length !== (["tick", "same-tick swap"].includes(defect) ? 1 : 0)
        || candidates.some((owner) => owner.freeCalls !== 1 || owner.speedCalls !== 0)
        || after.pendingTimers !== 1 || after.maximumTimers !== 1
        || reads !== (["tick", "same-tick swap", "corrupt"].includes(defect) ? 1 : 0)) {
      throw new Error(`Stored ${defect} did not preserve the owner or byte-allocation boundary`);
    }
    storedRefusals.push({ defect, reads, candidates: candidates.length, message });
  }
  await page.evaluate(() => window.__replaceStoredRecord(window.__storedGoodRecord));

  await page.evaluate(() => {
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (...args) {
      IDBObjectStore.prototype.put = put;
      throw new DOMException("Controlled quota refusal", "QuotaExceededError");
    };
  });
  const beforeQuota = await state();
  const quotaMessage = await browserClick("#checkpoint-browser-save", "Browser save failed:");
  if (!quotaMessage.includes("quota") || activeOwner(await state()).id !== activeOwner(beforeQuota).id) {
    throw new Error("Browser quota refusal changed the active owner or lost its typed explanation");
  }
  await browserClick("#checkpoint-browser-restore", "Restored browser continuation at tick 37;");
  await context.clock.runFor(32);
  if (activeOwner(await state()).tick !== 37) throw new Error("Quota refusal replaced the saved checkpoint");

  const delayedRestore = async () => {
    await page.evaluate(() => {
      const read = Blob.prototype.arrayBuffer;
      let started;
      window.__browserReadStarted = new Promise((resolve) => { started = resolve; });
      Blob.prototype.arrayBuffer = function () {
        Blob.prototype.arrayBuffer = read;
        return new Promise((resolve, reject) => {
          window.__releaseBrowserRead = () => read.call(this).then(resolve, reject);
          started();
        });
      };
      document.getElementById("checkpoint-browser-restore").click();
    });
    await page.evaluate(() => window.__browserReadStarted);
  };
  const staleStoredReads = [];
  for (const change of ["reset", "remote"]) {
    await delayedRestore();
    if (change === "reset") await replace("reset");
    else await page.evaluate(() => document.getElementById("remote-connect").click());
    const changed = await state();
    await page.evaluate(() => window.__releaseBrowserRead());
    const after = await state();
    if (!await page.evaluate(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Browser restore cancelled"))
        || activeOwner(after).id !== activeOwner(changed).id || after.records.length !== changed.records.length
        || after.pendingTimers !== (change === "remote" ? 0 : 1)) {
      throw new Error(`Delayed browser restore ignored ${change}`);
    }
    if (change === "remote") {
      const disabled = await page.evaluate(() => ["checkpoint-browser-save", "checkpoint-browser-restore"].every((id) => {
        const button = document.getElementById(id);
        button.dispatchEvent(new Event("click"));
        return button.disabled;
      }));
      if (!disabled || (await state()).records.length !== changed.records.length) {
        throw new Error("Remote mode admitted a local browser continuation operation");
      }
      await page.evaluate(() => document.getElementById("remote-local").click());
    }
    staleStoredReads.push({ change, retainedOwner: activeOwner(after).id });
  }
  observations.browserStorage = { storedRefusals, quotaMessage, staleStoredReads };

  // Production recovery controls with real IndexedDB and the explicit owner
  // double. These observations cover persistence/lifecycle, not codec validity.
  const waitRecovery = async (expected) => {
    let timeout;
    try {
      return await Promise.race([
        page.evaluate((expected) => new Promise((resolve) => {
          const status = document.getElementById("checkpoint-recovery-status");
          const check = () => {
            if ((expected.state === undefined || status.dataset.state === expected.state)
                && (expected.tick === undefined || status.dataset.savedTick === expected.tick)
                && (expected.text === undefined || status.textContent.includes(expected.text))) {
              observer.disconnect();
              resolve(status.textContent);
            }
          };
          const observer = new MutationObserver(check);
          observer.observe(status, { attributes: true, childList: true, characterData: true, subtree: true });
          check();
        }), expected),
        new Promise((_, reject) => {
          timeout = setTimeout(() => reject(new Error(`Recovery did not reach ${JSON.stringify(expected)}`)), 10_000);
        }),
      ]);
    } finally {
      clearTimeout(timeout);
    }
  };
  const enableRecovery = (enabled) => page.evaluate((enabled) => {
    const input = document.getElementById("checkpoint-recovery-enabled");
    if (input.disabled) throw new Error("Recovery unexpectedly disabled for the active local world");
    input.checked = enabled;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, enabled);
  await setSpeed(0);
  await context.clock.runFor(32);
  const recoveryOwner = activeOwner(await state());
  if (await page.isChecked("#checkpoint-recovery-enabled")) throw new Error("Recovery opted in without user input");
  await enableRecovery(true);
  await context.clock.runFor(32);
  await waitRecovery({ state: "enabled", tick: String(recoveryOwner.tick) });
  const firstRecovery = await page.evaluate(async () => {
    const { BrowserContinuationStore } = await import("/continuation-store.js");
    const store = new BrowserContinuationStore(1024);
    const record = await store.readRecovery();
    const manual = await store.read();
    const bytes = new Uint8Array(await record.blob.arrayBuffer());
    return { tick: record.tick, source: record.source, manualTick: manual.tick,
      byteTick: String(new DataView(bytes.buffer).getBigUint64(1, true)), byteTag: bytes[0] };
  });
  if (firstRecovery.tick !== String(recoveryOwner.tick) || firstRecovery.byteTick !== firstRecovery.tick
      || firstRecovery.byteTag !== 42 || firstRecovery.source.sessionId !== recoveryOwner.sessionId
      || firstRecovery.manualTick !== "37" || activeOwner(await state()).tick !== recoveryOwner.tick) {
    throw new Error("Recovery saved a different owner cut, changed the manual slot, or advanced paused science");
  }

  await enableRecovery(false);
  await setSpeed(1);
  await context.clock.runFor(64);
  await setSpeed(0);
  let changedRecoveryTick = String(activeOwner(await state()).tick);
  if (changedRecoveryTick === firstRecovery.tick) throw new Error("Recovery fixture did not create a newer scientific state");
  await page.evaluate(() => {
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (record, key) {
      if (key === "recovery") {
        IDBObjectStore.prototype.put = put;
        throw new DOMException("Controlled recovery quota refusal", "QuotaExceededError");
      }
      return put.call(this, record, key);
    };
  });
  await enableRecovery(true);
  await context.clock.runFor(32);
  const recoveryQuota = await waitRecovery({ state: "error", tick: firstRecovery.tick, text: "quota" });
  if (await page.isDisabled("#checkpoint-recovery-retry")) throw new Error("Recovery failure did not offer explicit retry");
  const retainedRecoveryTick = await page.evaluate(async () => {
    const { BrowserContinuationStore } = await import("/continuation-store.js");
    return (await new BrowserContinuationStore(1024).readRecovery()).tick;
  });
  if (retainedRecoveryTick !== firstRecovery.tick) throw new Error("Quota refusal replaced the committed recovery slot");

  // A second page shares the actual origin's IndexedDB, but has no simulation
  // timer. Its fixture checkpoints use the same explicit byte format above.
  const competingPage = await context.newPage();
  const recoveryRaces = {};
  try {
    await competingPage.goto(new URL("/continuation-store.js", page.url()).href);
    await page.bringToFront();
    await competingPage.evaluate(async () => {
      const { BrowserContinuationStore } = await import("/continuation-store.js");
      window.__competingStore = new BrowserContinuationStore(1024);
      await window.__competingStore.readRecovery();
    });
    const sharedRecovery = () => competingPage.evaluate(async () => {
      const current = await window.__competingStore.readRecovery({ observe: false });
      return { tick: current.tick, source: current.source, writeToken: current.writeToken,
        bytes: Array.from(new Uint8Array(await current.blob.arrayBuffer())),
        manualTick: (await window.__competingStore.read()).tick };
    });
    const competingSave = (tick, observe = true) => competingPage.evaluate(async ({ tick, observe }) => {
      if (observe) await window.__competingStore.readRecovery();
      const bytes = new Uint8Array(17);
      bytes[0] = 42;
      const view = new DataView(bytes.buffer);
      view.setBigUint64(1, BigInt(tick), true);
      view.setBigUint64(9, 9001n, true);
      try {
        await window.__competingStore.saveRecovery(new Blob([bytes]), { sessionId: "9001", tick,
          scientificRevision: String(BigInt(tick) + 100n), controlRevision: "20", configRevision: "10" });
        return "saved";
      } catch (error) {
        return error.code;
      }
    }, { tick, observe });
    const unchangedRecovery = async (expected, reason) => {
      const current = await sharedRecovery();
      if (JSON.stringify(current) !== JSON.stringify(expected)) throw new Error(reason);
      return current;
    };

    // The UI is still latched on its own quota failure. A routine retry may
    // retry that comparison, but cannot implicitly take another tab's save.
    if (await competingSave("777") !== "saved") throw new Error("Competing page could not create its recovery fixture");
    const foreign = await sharedRecovery();
    await page.evaluate(() => document.getElementById("checkpoint-recovery-retry").click());
    await context.clock.runFor(32);
    recoveryRaces.quotaRetryConflict = await waitRecovery({ state: "error", text: "Another tab changed" });
    await unchangedRecovery(foreign, "Quota retry silently replaced the competing tab's checkpoint");
    if ((await page.textContent("#checkpoint-recovery-retry")) !== "Use this world for recovery") {
      throw new Error("A cross-tab conflict did not require an explicit recovery choice");
    }
    await context.clock.runFor(60_000);
    await unchangedRecovery(foreign, "Latched recovery continued writing in the background");

    await page.evaluate(() => document.getElementById("checkpoint-recovery-retry").click());
    await waitRecovery({ state: "enabled", text: "This world will replace" });
    await context.clock.runFor(32);
    await waitRecovery({ state: "enabled", tick: changedRecoveryTick });
    const taken = await sharedRecovery();
    if (taken.tick !== changedRecoveryTick || taken.source.sessionId !== firstRecovery.source.sessionId
        || taken.writeToken === foreign.writeToken || taken.manualTick !== "37") {
      throw new Error("Explicit recovery takeover did not commit the selected owner with a fresh compare token");
    }
    if (await competingSave("778", false) !== "conflict") throw new Error("A stale competing tab overwrote the successful takeover");
    await unchangedRecovery(taken, "A refused competing save changed the committed recovery bytes");

    // A subsequent foreign change must fence this page again. Advance its
    // owner first so the controller has new state to save after the interval.
    if (await competingSave("779") !== "saved") throw new Error("Explicit competing refresh did not authorize its next write");
    const newerForeign = await sharedRecovery();
    await enableRecovery(false);
    await setSpeed(1);
    await context.clock.runFor(64);
    await setSpeed(0);
    await enableRecovery(true);
    await context.clock.runFor(32);
    recoveryRaces.repeatedConflict = await waitRecovery({ state: "error", text: "Another tab changed" });
    await unchangedRecovery(newerForeign, "A later tab change bypassed the next compare token");

    // Hold a real transaction while the explicit refresh queues behind it.
    // The request pump has a hard bound and is released/aborted in finally.
    await competingPage.evaluate(() => new Promise((resolve, reject) => {
      const open = indexedDB.open("scriptbots-continuations", 2);
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const database = open.result;
        const transaction = database.transaction("continuations", "readwrite");
        const hold = window.__recoveryHold = { active: true, requests: 0, exhausted: false,
          release: () => { hold.active = false; }, abort: () => { hold.active = false; transaction.abort(); } };
        transaction.oncomplete = () => database.close();
        transaction.onabort = () => database.close();
        const pump = () => {
          const request = transaction.objectStore("continuations").get("recovery");
          request.onerror = () => reject(request.error);
          request.onsuccess = () => {
            hold.requests += 1;
            if (hold.requests === 1) resolve();
            if (hold.active && hold.requests < 10_000) pump();
            else if (hold.active) { hold.exhausted = true; hold.abort(); }
          };
        };
        pump();
      };
    }));
    await page.evaluate(() => document.getElementById("checkpoint-recovery-retry").click());
    await waitRecovery({ state: "error", text: "Checking the shared recovery" });
    await replace("reset");
    await setSpeed(0);
    const replacement = activeOwner(await state());
    await competingPage.evaluate(() => window.__recoveryHold.release());
    recoveryRaces.staleOwnerRefusal = await waitRecovery({ state: "off", text: "Recovery replacement cancelled" });
    await context.clock.runFor(32);
    if (activeOwner(await state()).id !== replacement.id || await page.isChecked("#checkpoint-recovery-enabled")
        || await competingPage.evaluate(() => window.__recoveryHold.exhausted)) {
      throw new Error("A delayed explicit recovery refresh reclaimed a replaced owner or exhausted its barrier");
    }
    await unchangedRecovery(newerForeign, "A stale-owner recovery refresh wrote the newly selected world's checkpoint");

    const oldVersion = await competingPage.evaluate(() => new Promise((resolve) => {
      const open = indexedDB.open("scriptbots-continuations", 1);
      open.onerror = (event) => { event.preventDefault(); resolve(open.error?.name); };
      open.onsuccess = () => { open.result.close(); resolve("opened"); };
    }));
    if (oldVersion !== "VersionError") throw new Error("An old unconditional writer could still open the updated recovery database");
    recoveryRaces.oldVersion = oldVersion;
    recoveryRaces.retainedForeign = newerForeign;
    recoveryRaces.explicitTakeover = taken;

    // The new owner's separate explicit opt-in remains usable after the stale
    // request was rejected; leave a valid fixture for the restore test below.
    changedRecoveryTick = String(activeOwner(await state()).tick);
    await enableRecovery(true);
    await context.clock.runFor(32);
    await waitRecovery({ state: "enabled", tick: changedRecoveryTick });
    if ((await sharedRecovery()).source.sessionId !== replacement.sessionId) {
      throw new Error("Fresh opt-in did not save the replacement owner");
    }
  } finally {
    await competingPage.evaluate(() => {
      try { window.__recoveryHold?.abort(); } catch (_) { /* The held transaction already completed. */ }
    }).catch(() => {});
    await competingPage.close();
  }

  await replace("reset");
  if (await page.isChecked("#checkpoint-recovery-enabled")) throw new Error("Reset inherited the previous owner's recovery opt-in");
  await page.evaluate(() => document.getElementById("checkpoint-recovery-restore").click());
  await waitRecovery({ state: "off", tick: changedRecoveryTick, text: "Restored recovery at tick" });
  await context.clock.runFor(32);
  const restoredRecovery = await state();
  if (String(activeOwner(restoredRecovery).tick) !== changedRecoveryTick || restoredRecovery.speed !== "0"
      || await page.isChecked("#checkpoint-recovery-enabled") || restoredRecovery.pendingTimers !== 1) {
    throw new Error("Recovery restore did not install exactly one paused owner with fresh opt-in");
  }
  observations.browserRecovery = { firstRecovery, recoveryQuota, restoredTick: changedRecoveryTick,
    restoredOwner: activeOwner(restoredRecovery).id, recoveryRaces };

  // A terminal scientific fault cannot replace the last committed IndexedDB
  // recovery with an unsaveable owner, or clear a previous quota diagnosis.
  observations.browserRecovery.automaticFaults = [];
  const storedRecoveryCut = () => page.evaluate(async () => {
    const { BrowserContinuationStore } = await import("/continuation-store.js");
    const saved = await new BrowserContinuationStore(1024).readRecovery();
    return { tick: saved.tick, source: saved.source, writeToken: saved.writeToken,
      bytes: Array.from(new Uint8Array(await saved.blob.arrayBuffer())) };
  });
  for (const failure of [null, "quota"]) {
    if (failure) await page.evaluate(() => {
      const put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function (record, key) {
        if (key === "recovery") {
          IDBObjectStore.prototype.put = put;
          throw new DOMException("Recovery quota before scientific fault", "QuotaExceededError");
        }
        return put.call(this, record, key);
      };
    });
    await enableRecovery(true);
    await context.clock.runFor(32);
    await waitRecovery({ state: failure ? "error" : "enabled", tick: changedRecoveryTick,
      ...(failure ? { text: "quota" } : {}) });
    const saved = await storedRecoveryCut();
    await setSpeed(1);
    const beforeFault = activeOwner(await state());
    await page.evaluate((ownerId) => { window.__ownerTest.scientificFaultId = ownerId; }, beforeFault.id);
    await context.clock.runFor(96);
    const stopped = await state();
    await context.clock.runFor(60_000);
    const after = await state();
    const recoveryUi = await page.evaluate(() => ({
      state: document.getElementById("checkpoint-recovery-status").dataset.state,
      text: document.getElementById("checkpoint-recovery-status").textContent,
      enabled: document.getElementById("checkpoint-recovery-enabled").checked,
      disabled: document.getElementById("checkpoint-recovery-enabled").disabled,
      retryDisabled: document.getElementById("checkpoint-recovery-retry").disabled,
      restoreDisabled: document.getElementById("checkpoint-recovery-restore").disabled,
    }));
    if (stopped.ownerState.state !== "faulted" || after.pendingTimers !== 0
        || activeOwner(after).tick !== beforeFault.tick + 1
        || activeOwner(after).checkpointCalls !== beforeFault.checkpointCalls
        || activeOwner(after).driveCalls !== activeOwner(stopped).driveCalls
        || JSON.stringify(await storedRecoveryCut()) !== JSON.stringify(saved)
        || !recoveryUi.enabled || !recoveryUi.disabled || !recoveryUi.retryDisabled || recoveryUi.restoreDisabled
        || recoveryUi.state !== (failure ? "error" : "enabled")
        || !recoveryUi.text.includes(failure ? "quota" : "last confirmed save is retained")) {
      throw new Error(`Faulted recovery lost its saved cut or failure diagnosis: ${JSON.stringify({ stopped, after, recoveryUi })}`);
    }
    await page.evaluate(() => document.getElementById("checkpoint-recovery-restore").click());
    await waitRecovery({ state: "off", tick: saved.tick, text: "Restored recovery at tick" });
    await context.clock.runFor(32);
    const resumed = await state();
    if (activeOwner(resumed).id === beforeFault.id || !resumed.ownerNoticeHidden
        || activeOwner(resumed).tick !== Number(saved.tick) || resumed.speed !== "0"
        || resumed.pendingTimers !== 1 || resumed.maximumTimers !== 1
        || resumed.records[beforeFault.id - 1].freeCalls !== 1) {
      throw new Error("Explicit IndexedDB restore did not recover the stopped scientific owner");
    }
    observations.browserRecovery.automaticFaults.push({ priorFailure: failure, savedTick: saved.tick,
      completedFaultTick: activeOwner(stopped).tick, retainedWriteToken: saved.writeToken,
      faultedOwner: beforeFault.id, restoredOwner: activeOwner(resumed).id });
  }

  // Production DOM/controller integration with the explicit WASM double above.
  // This proves presentation and owner lifetime, not real detector generation.
  await setSpeed(0);
  await context.clock.runFor(300);
  const narrativeBefore = activeOwner(await state());
  const narrativeText = await page.locator("#remote-events li").allTextContents();
  if (narrativeText.length !== 1 || narrativeText[0] !== `#1 · tick 0: <em>owner ${narrativeBefore.id} narrative fixture</em>`
      || await page.locator("#remote-events em").count() !== 0
      || await page.getAttribute("#narrative-timeline", "data-session-id") !== narrativeBefore.sessionId) {
    throw new Error("Local timeline did not consume exact canonical fixture prose as text for the active owner");
  }
  await context.clock.runFor(1_000);
  const narrativeQuiet = activeOwner(await state());
  if (narrativeQuiet.tick !== narrativeBefore.tick || narrativeQuiet.narrativeReads !== narrativeBefore.narrativeReads) {
    throw new Error("Paused timeline presentation advanced ticks or reread an unchanged publication");
  }
  await page.evaluate(() => document.getElementById("narrative-refresh").click());
  await context.clock.runFor(1);
  const narrativeRefreshed = activeOwner(await state());
  if (narrativeRefreshed.tick !== narrativeBefore.tick || narrativeRefreshed.narrativeReads !== narrativeBefore.narrativeReads + 1
      || await page.locator("#remote-events li").count() !== 1) {
    throw new Error("Explicit local history refresh changed science, duplicated events, or failed to read");
  }
  await replace("checkpoint");
  const narrativeReplaced = activeOwner(await state());
  const replacementText = await page.locator("#remote-events li").allTextContents();
  if (replacementText.length !== 1 || replacementText[0] !== `#1 · tick 0: <em>owner ${narrativeReplaced.id} narrative fixture</em>`
      || await page.getAttribute("#narrative-timeline", "data-session-id") !== narrativeReplaced.sessionId) {
    throw new Error("Timeline retained old-owner prose when a replacement reused event ordinal one");
  }
  observations.narrative = { evidence: "production DOM and JavaScript with explicit WASM double",
    before: narrativeBefore, refreshed: narrativeRefreshed, replacement: narrativeReplaced,
    narrativeText, replacementText };
  const continuationRecipe = await page.evaluate(() => {
    const before = window.__ownerTest.forkCalls;
    for (const id of ["copy-permalink-btn", "fork-btn"]) document.getElementById(id).dispatchEvent(new Event("click"));
    return { disabled: ["copy-permalink-btn", "fork-btn", "fork-patch-input"].every((id) => document.getElementById(id).disabled),
      kind: document.getElementById("launch-info").dataset.kind, text: document.getElementById("launch-info").textContent,
      forkCalls: window.__ownerTest.forkCalls - before,
      exports: window.__ownerTest.records.find((owner) => owner.freeCalls === 0).permalinkCalls };
  });
  if (!continuationRecipe.disabled || continuationRecipe.kind !== "checkpoint_continuation"
      || !continuationRecipe.text.includes("original launch recipe is unavailable")
      || continuationRecipe.forkCalls !== 0 || continuationRecipe.exports !== 0) {
    throw new Error(`Continuation offered an unrecorded initial-condition recipe: ${JSON.stringify(continuationRecipe)}`);
  }
  observations.continuationRecipe = continuationRecipe;
  await page.evaluate(() => { window.__ownerTest.nextFailure = "launch_missing"; });
  await replace("checkpoint");
  if (!(await page.locator("#copy-permalink-btn").isDisabled()) || !(await page.locator("#fork-btn").isDisabled())
      || await page.getAttribute("#launch-info", "data-kind") !== "checkpoint_continuation"
      || activeOwner(await state()).permalinkCalls !== 0) {
    throw new Error("An older package without launchInfo offered a recipe for a saved continuation");
  }
  const finalState = await state();
  observations.releasedOwners = finalState.records.filter((owner) => owner.freeCalls === 1).length;
  observations.maximumPendingTimers = finalState.maximumTimers;
  observations.maximumPendingFrames = finalState.maximumFrames;
  return observations;
}

async function runRemoteScientificTransferCase(page, context, baseUrl, localFault = false, reviewEvents = false) {
  // Real page, remote client, bounded HTTP reads and SHA-256 verification. The
  // socket and WASM codec are explicit doubles, as in the local lifecycle cases.
  const sessionId = "18446744073709551610";
  let ownerStatusHttp = 200;
  const ownerStatus = { schema: "scriptbots.remote-owner-status.v1",
    identity: { sessionId, publicationRevision: "100", scientificRevision: "91",
      controlRevision: "2", configRevision: "1", tick: "91" },
    lifecycle: "running", health: "healthy", blocker: null, fault: null,
    playback: { paused: false, speedMultiplier: 1 } };
  const bytes = Buffer.from([77]);
  const checkpoint = { checkpoint_id: "saved-native-world", tick: 73, agent_count: 0, byte_size: bytes.length,
    world_digest_v1: "a".repeat(16), checksum_blake3: "b".repeat(64),
    checksum_sha256: createHash("sha256").update(bytes).digest("hex"),
    schema: "scriptbots.world-checkpoint.v1.3", created_at_utc: "1794000000" };
  const artifact = { artifact_id: checkpoint.checkpoint_id, filename: "native-world.sbworld",
    content_type: "application/octet-stream", byte_size: bytes.length,
    checksum_blake3: checkpoint.checksum_blake3, checksum_sha256: checkpoint.checksum_sha256,
    created_at_utc: checkpoint.created_at_utc, relative_path: "checkpoints/native-world.sbworld" };
  const requests = [];
  await page.route("**/api/v1/**", async (route) => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    requests.push({ path: pathname, method: request.method(), session: request.headers()["x-scriptbots-session"] });
    if (request.method() !== "GET") return route.fulfill({ status: 405, body: "Unexpected mutation" });
    if (pathname === "/api/v1/owner/status") {
      if (request.headers()["x-scriptbots-session"] !== sessionId) throw new Error("Owner status omitted its exact session header");
      return route.fulfill({ status: ownerStatusHttp, contentType: "application/json",
        body: JSON.stringify(ownerStatusHttp === 200 ? ownerStatus : { message: "controlled status read refusal" }) });
    }
    if (pathname === `/api/v1/artifacts/${checkpoint.checkpoint_id}/download`) {
      return route.fulfill({ status: 200, contentType: artifact.content_type,
        headers: { "Content-Length": String(bytes.length) }, body: bytes });
    }
    const body = pathname === "/api/v1/checkpoints"
      ? { items: [checkpoint], total: 1, limit: 12, offset: 0, has_more: false,
        retention: { max_count: 128, max_bytes: 65536, file_count: 1, file_bytes: bytes.length } }
      : pathname === "/api/v1/checkpoints/branches"
        ? { items: [], total: 0, limit: 12, offset: 0, has_more: false }
        : pathname === `/api/v1/artifacts/${checkpoint.checkpoint_id}` ? artifact : null;
    return route.fulfill({ status: body ? 200 : 404, contentType: "application/json", body: JSON.stringify(body) });
  });
  const waitOwnerStatus = async (expected) => {
    let timeout;
    try {
      await Promise.race([
        page.evaluate((expected) => new Promise((resolve) => {
          const node = document.getElementById("remote-owner-state");
          const check = () => { if (node.dataset.state === expected) { observer.disconnect(); resolve(); } };
          const observer = new MutationObserver(check);
          observer.observe(node, { attributes: true });
          check();
        }), expected),
        new Promise((_, reject) => { timeout = setTimeout(() => reject(new Error(`Remote status never reached ${expected}`)), 10000); }),
      ]);
    } finally { clearTimeout(timeout); }
  };
  await page.goto(baseUrl);
  await context.clock.runFor(32);
  let faultedLocal = null;
  if (localFault) {
    await page.evaluate(() => {
      window.__ownerTest.scientificFaultId = window.__ownerTest.records.find((owner) => owner.freeCalls === 0).id;
    });
    await context.clock.runFor(96);
    faultedLocal = await page.evaluate(() => ({
      owner: window.__ownerTest.records.find((owner) => owner.freeCalls === 0),
      timers: window.__ownerTimers.pending.size,
      state: document.getElementById("local-owner-state").dataset.state,
      hidden: document.getElementById("local-owner-state").hidden,
    }));
    if (faultedLocal.timers !== 0 || faultedLocal.state !== "faulted" || faultedLocal.hidden
        || !faultedLocal.owner.journalSettled) throw new Error("Remote isolation fixture did not settle a local fault");
  }
  await page.evaluate((sourceSessionId) => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
    const fixture = window.__remoteTransferTest = { sent: [], closes: 0, frame: {
      schema: "scriptbots.remote-frame.v2", kind: "canvas", coalescedPublications: "0", environment: null,
      identity: { sessionId: sourceSessionId, publicationRevision: "100", scientificRevision: "91",
        controlRevision: "2", configRevision: "1", tick: "91" },
      playback: { paused: false, speedMultiplier: 1 },
      payload: { tick: 91, epoch: "0", world: { width: 1280, height: 720, closed: true }, agents: [],
        summary: { agentCount: 0, births: 4, deaths: 4, totalEnergy: 0, averageEnergy: 0, averageHealth: 0 } },
    } };
    window.WebSocket = class extends EventTarget {
      constructor() {
        super();
        fixture.socket = this;
        this.readyState = 1;
        this.bufferedAmount = 0;
        queueMicrotask(() => this.dispatchEvent(new Event("open")));
      }
      send(text) {
        const request = JSON.parse(text);
        fixture.sent.push(request);
        if (request.command === "subscribe") queueMicrotask(() => {
          this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify({
            protocol_version: 1, type: "subscribed", request_id: request.request_id,
            stream_protocol_version: 2, session_id: sourceSessionId,
            channels: request.channels, max_fps: request.max_fps,
          }) }));
          this.dispatchEvent(new MessageEvent("message", { data: new Uint8Array([91]).buffer }));
        });
      }
      close() { fixture.closes += 1; this.readyState = 3; }
    };
    document.getElementById("checkpoint-lab").open = true;
    document.getElementById("remote-url").value = location.origin.replace("http", "ws") + "/api/ws/stream";
    document.getElementById("remote-connect").click();
  }, sessionId);
  await context.clock.runFor(32);
  await waitOwnerStatus("healthy");
  await page.selectOption("#lab-checkpoint-select", checkpoint.checkpoint_id);
  // Both automatic catalog reads share the transfer slot. Wait for the second
  // read's actual result before checking whether a refused import frees it.
  await context.clock.runFor(32);
  await page.locator("#lab-history-detail").filter({ hasText: "0 retained studies" }).waitFor({ state: "attached" });
  const state = () => page.evaluate(() => ({
    records: window.__ownerTest.records, closes: window.__remoteTransferTest.closes,
    sent: window.__remoteTransferTest.sent, remote: document.getElementById("remote-status").dataset.state,
    session: document.getElementById("renderer-status").dataset.sessionId,
    speed: document.getElementById("steps-per-frame").value,
    timers: window.__ownerTimers.pending.size, maximumTimers: window.__ownerTimers.maximum,
    selected: document.getElementById("lab-checkpoint-select").value,
    transferDisabled: document.getElementById("lab-checkpoint-local").disabled,
    remoteStepDisabled: document.getElementById("remote-step").disabled,
    launchKind: document.getElementById("launch-info").dataset.kind,
    localNoticeHidden: document.getElementById("local-owner-state").hidden,
    ownerState: { ...document.getElementById("remote-owner-state").dataset },
    ownerNotice: document.getElementById("remote-owner-state").textContent,
  }));
  const connected = await state();
  const retained = connected.records.find((owner) => owner.freeCalls === 0);
  if (!retained || connected.remote !== "connected" || connected.session !== sessionId
      || connected.timers !== 0 || connected.transferDisabled || connected.remoteStepDisabled
      || !connected.localNoticeHidden || (faultedLocal && (retained.speedCalls !== faultedLocal.owner.speedCalls
        || retained.driveCalls !== faultedLocal.owner.driveCalls || retained.tick !== faultedLocal.owner.tick))) {
    throw new Error(`Remote transfer did not start from a usable observed host: ${JSON.stringify(connected)}`);
  }
  if (reviewEvents) return runNarrativeReplayCase(page, context, sessionId, checkpoint);
  const transfer = async (failure) => {
    let timeout;
    try {
      await Promise.race([
        page.evaluate((stage) => new Promise((resolve) => {
          window.__ownerTest.nextFailure = stage;
          const status = document.getElementById(stage ? "lab-notice" : "world-checkpoint-status");
          const prefix = stage ? "Local checkpoint transfer unavailable:" : "Imported server checkpoint";
          const observer = new MutationObserver(() => {
            if (status.textContent.startsWith(prefix)) { observer.disconnect(); resolve(); }
          });
          observer.observe(status, { childList: true, characterData: true, subtree: true });
          document.getElementById("lab-checkpoint-local").click();
        }), failure),
        new Promise((_, reject) => {
          timeout = setTimeout(() => reject(new Error(`Remote transfer did not finish (${failure ?? "success"})`)), 10000);
        }),
      ]);
    } finally { clearTimeout(timeout); }
    await context.clock.runFor(64);
    return state();
  };
  const refusals = [];
  for (const failure of ["create", "identity"]) {
    const before = await state();
    const refused = await transfer(failure);
    const live = refused.records.filter((owner) => owner.freeCalls === 0);
    const candidates = refused.records.slice(before.records.length);
    if (live.length !== 1 || live[0].id !== retained.id || live[0].tick !== retained.tick
        || live[0].driveCalls !== retained.driveCalls || refused.closes !== 0 || refused.remote !== "connected"
        || refused.session !== sessionId || refused.timers !== 0 || refused.transferDisabled || refused.remoteStepDisabled
        || refused.selected !== checkpoint.checkpoint_id || candidates.length !== (failure === "create" ? 0 : 1)
        || candidates.some((owner) => owner.freeCalls !== 1)) {
      throw new Error(`Failed remote import changed either owner or leaked its candidate: ${JSON.stringify({ failure, refused })}`);
    }
    refusals.push({ failure, retainedOwner: retained.id, rejectedOwner: candidates[0]?.id ?? null });
  }
  ownerStatusHttp = 503;
  // The first periodic wake can be less than one second after the initial
  // on-connect GET and is then deliberately throttled. Cross the next wake.
  await context.clock.runFor(2000);
  await waitOwnerStatus("unavailable");
  const unavailable = await state();
  if (unavailable.remote !== "connected" || !unavailable.remoteStepDisabled || unavailable.transferDisabled
      || !unavailable.ownerNotice.includes("Status read failed")) {
    throw new Error("A failed owner read disabled transport/read-only transfer or admitted unverified mutations");
  }
  ownerStatusHttp = 200;
  await context.clock.runFor(1100);
  await waitOwnerStatus("healthy");
  if ((await state()).remoteStepDisabled) throw new Error("A fresh valid owner observation did not restore controls");

  ownerStatus.identity.publicationRevision = "101";
  if (localFault) {
    ownerStatus.health = "faulted";
    ownerStatus.fault = { kind: "scientific", tick: "91", code: "brain_spawn",
      message: "<img src=x onerror=window.__remoteFaultMarkup=true> canonical remote fault", diagnostic_truncated: false };
  } else ownerStatus.lifecycle = "stopping";
  await context.clock.runFor(1100);
  await waitOwnerStatus(localFault ? "faulted" : "stopping");
  const terminal = await state();
  const disabled = await page.evaluate(() => {
    for (const id of ["remote-pause", "remote-resume", "remote-step"]) {
      document.getElementById(id).dispatchEvent(new Event("click"));
    }
    return ["remote-pause", "remote-resume", "remote-step", "lab-checkpoint-save"]
      .every((id) => document.getElementById(id).disabled);
  });
  if (!disabled || terminal.remote !== "connected" || terminal.transferDisabled
      || terminal.ownerState.sessionId !== sessionId || terminal.ownerState.tick !== "91"
      || terminal.records[retained.id - 1].driveCalls !== retained.driveCalls
      || await page.locator("#remote-owner-state img").count() !== 0
      || await page.evaluate(() => !!window.__remoteFaultMarkup)) {
    throw new Error(`Remote owner failure was not isolated from transport/local state: ${JSON.stringify(terminal)}`);
  }
  const imported = await transfer(null);
  const live = imported.records.filter((owner) => owner.freeCalls === 0);
  if (live.length !== 1 || live[0].id === retained.id || live[0].kind !== "scientific"
      || live[0].tick !== checkpoint.tick || live[0].speed !== 0 || imported.speed !== "0"
      || imported.records[retained.id - 1].freeCalls !== 1
      || imported.records[retained.id - 1].driveCalls !== retained.driveCalls
      || imported.closes !== 1 || imported.remote !== "local" || imported.session !== live[0].sessionId
      || imported.launchKind !== "scientific_checkpoint" || imported.timers !== 1 || imported.maximumTimers !== 1
      || !imported.localNoticeHidden
      || imported.sent.some((request) => !["subscribe", "stream_ack"].includes(request.command))
      || requests.some((request) => request.method !== "GET" || request.session !== sessionId)
      || requests.filter((request) => request.path.endsWith("/download")).length !== 3) {
    throw new Error(`Remote transfer did not create one paused local owner without server mutation: ${JSON.stringify({ imported, requests })}`);
  }
  return { evidence: "production DOM/remote client/HTTP integrity checks with explicit socket and WASM doubles",
    localOwnerHealth: localFault ? "settled_scientific_fault" : "healthy",
    remoteOwnerHealth: terminal.ownerState, unavailableOwnerRead: unavailable.ownerState,
    sourceSession: sessionId, sourceTick: 91, savedTick: checkpoint.tick, retainedOwner: retained.id,
    importedOwner: live[0].id, refusals, requests, remoteCommands: imported.sent.map((request) => request.command),
    socketCloses: imported.closes, paused: live[0].speed === 0 };
}

async function runNarrativeReplayCase(page, context, sessionId, catalogCheckpoint) {
  // The actual UI, HTTP client and Canvas render the observations. The socket,
  // binary decoder and server responses are controlled inputs for this journey.
  const checkpoint = { ...catalogCheckpoint, checkpoint_id: "event-source-outside-page", tick: 70 };
  const requests = [];
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  await page.route("**/api/v1/{replay/source,checkpoints/event-source-outside-page/replay}?*", async (route) => {
    const request = route.request(), url = new URL(request.url()), target = url.searchParams.get("target_tick");
    if (request.method() !== "GET" || url.searchParams.get("session_id") !== sessionId
        || request.headers()["x-scriptbots-session"] !== sessionId) throw new Error("Event review lost its read-only host identity");
    const lookup = url.pathname === "/api/v1/replay/source";
    requests.push([lookup ? "lookup" : "replay", target]);
    if (target === "82") return route.fulfill({ status: 409, json: { message: "controlled missing replay inputs" } });
    if (lookup) return route.fulfill({ json: checkpoint });
    if (target === "84") await pending;
    return route.fulfill({ json: { schema: "scriptbots.checkpoint-replay.v1", sourceSessionId: sessionId,
      checkpoint, targetTick: target, maxVerificationTicks: "1024", frameBase64: Buffer.from([target === "84" ? 94 : 93]).toString("base64"),
      verification: { kind: "captured_interval", verifiedThroughTick: "91", capturedCurrentDigest: "e".repeat(16) } } });
  });
  await page.evaluate(() => {
    document.getElementById("checkpoint-lab").open = false;
    const f = window.__remoteTransferTest;
    const events = ["80", "82", "84"].map((tick, i) => ({ sequence: String(i + 1), record: {
      schemaVersion: 1, tick, kind: "extinction", humanText: "Observed cohort " + tick, metric: "population",
      severity: 1, magnitude: -1, window: ["70", tick], before: 1, after: 0, score: 1, subject: null,
    } }));
    const historical = structuredClone(f.frame);
    Object.assign(historical.identity, { tick: "80", scientificRevision: "80" });
    historical.playback = { paused: true, speedMultiplier: 1 };
    historical.payload.tick = 80;
    historical.payload.world = { width: 100, height: 100, closed: true };
    historical.environment = { width: 1, height: 1, sourceWidth: 1, sourceHeight: 1, cellSize: 100,
      terrainRevision: "1", foodRevision: "1", hydrologyRevision: "1", foodMax: 1, hydrologyEnabled: false,
      cells: [{ terrain: "Grass", elevation: 0, food: 1, waterDepth: 0 }] };
    const late = structuredClone(historical);
    Object.assign(late.identity, { tick: "84", scientificRevision: "84" });
    late.payload.tick = 84;
    f.otherFrames = { 92: { ...f.frame, kind: "events", payload: { afterEvent: "0", earliestRetained: "1",
      latestEvent: "3", gap: null, events } }, 93: historical, 94: late };
    f.socket.dispatchEvent(new MessageEvent("message", { data: new Uint8Array([92]).buffer }));
  });
  const event = (tick) => page.getByRole("button", { name: new RegExp("Review event at tick " + tick + "\\.") });
  const notice = (text) => page.locator("#lab-notice").filter({ hasText: text }).waitFor();
  const paint = () => page.evaluate(() => ({
    ...document.getElementById("renderer-status").dataset,
    pixel: [...document.getElementById("sim-canvas").getContext("2d").getImageData(8, 8, 1, 1).data],
  }));
  const live = await paint();
  await event(80).evaluate((button) => button.click());
  await notice("Showing event #1 at tick 80");
  await context.clock.runFor(32);
  const reviewed = await paint();
  if (live.snapshotTick !== "91" || reviewed.view !== "checkpoint" || reviewed.snapshotTick !== "80"
      || reviewed.sourceTick !== "70" || reviewed.checkpointId !== checkpoint.checkpoint_id
      || reviewed.verifiedThroughTick !== "91" || reviewed.worldDigestV1 !== ""
      || reviewed.pixel[1] < 100 || reviewed.pixel[1] <= live.pixel[1] + 80) {
    throw new Error(`Event review did not paint the exact historical interval: ${JSON.stringify({ live, reviewed })}`);
  }
  await event(82).evaluate((button) => button.click());
  await notice("Historical replay unavailable");
  if (JSON.stringify(await paint()) !== JSON.stringify(reviewed)) throw new Error("A refused event replaced the verified canvas");
  await page.locator("#checkpoint-return-live").evaluate((button) => button.click());
  await context.clock.runFor(32);
  const returned = await paint();
  if (returned.snapshotTick !== "91" || JSON.stringify(returned.pixel) !== JSON.stringify(live.pixel)) {
    throw new Error("Return from event review lost the live publication");
  }
  const started = page.waitForRequest((r) => r.url().includes("/event-source-outside-page/replay?") && r.url().includes("target_tick=84"));
  await event(84).evaluate((button) => button.click());
  await started;
  await page.evaluate(() => {
    const socket = window.__remoteTransferTest.socket;
    socket.readyState = 3;
    socket.dispatchEvent(new CloseEvent("close", { code: 1000 }));
  });
  release();
  await context.clock.runFor(64);
  if (await page.getAttribute("#remote-status", "data-state") !== "disconnected"
      || !await event(84).isDisabled() || (await paint()).view !== "live"
      || JSON.stringify(requests) !== JSON.stringify([["lookup","80"],["replay","80"],["lookup","82"],["lookup","84"],["replay","84"]])
      || await page.evaluate(() => window.__remoteTransferTest.sent.some((r) => !["subscribe", "stream_ack"].includes(r.command)))) {
    throw new Error(`A disconnected replay retained authority or changed the host: ${JSON.stringify(requests)}`);
  }
  return { evidence: "production browser DOM and Canvas with controlled stream, decoder and HTTP", live, reviewed, requests };
}

async function runWorldNavigationCase(page, context, baseUrl) {
  const uid = "18446744073709551615";
  const agents = [
    { uid, position: [320, 360], health: 1, color: [0.9, 0.2, 0.1], boost: false },
    { uid: "9", position: [1279, 360], health: 1, color: [0.1, 0.3, 0.9], boost: false },
    { uid: "11", position: [640, 180], health: 1, color: [0.1, 0.9, 0.2], boost: false },
  ];
  await page.route("**/pkg/scriptbots_web.js", (route) => route.fulfill({ status: 200,
    contentType: "application/javascript; charset=utf-8",
    body: mockWasmModule + "\nwindow.__ownerTest.viewAgents = " + JSON.stringify(agents) + ";",
  }));
  await page.goto(baseUrl);
  await context.clock.runFor(32);
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await context.clock.runFor(32);
  const state = () => page.evaluate(() => {
    const canvas = document.getElementById("sim-canvas"), context = canvas.getContext("2d");
    const owner = window.__ownerTest.records.find((record) => record.freeCalls === 0);
    return { view: { ...document.getElementById("world-view-status").dataset },
      notice: document.getElementById("world-view-status").textContent,
      selectedUid: document.getElementById("agent-inspector").dataset.selectedUid,
      following: document.getElementById("world-follow").getAttribute("aria-pressed"),
      navigationDisabled: ["world-zoom-in", "world-zoom-out", "world-fit", "world-follow"]
        .map((id) => document.getElementById(id).disabled),
      dragging: canvas.dataset.dragging ?? null,
      owner: { id: owner.id, tick: owner.tick, speed: owner.speed, speedCalls: owner.speedCalls, stepCalls: owner.stepCalls },
      sourceAgents: JSON.stringify(window.__ownerTest.viewAgents),
      seam: [0, 1279].map((x) => [...context.getImageData(x, 360, 1, 1).data]),
      zoomPixel: [...context.getImageData(326, 360, 1, 1).data],
      centerPixel: [...context.getImageData(640, 360, 1, 1).data] };
  });
  const baseline = await state();
  if (baseline.view.zoom !== "1" || baseline.owner.speed !== 0 || baseline.seam.some((pixel) => pixel[2] < 150)) {
    throw new Error(`Camera fixture did not start paused with both toroidal seam images: ${JSON.stringify(baseline)}`);
  }

  // A queued zoom has not painted yet: selection must use the still-visible transform.
  await page.evaluate(() => {
    document.getElementById("world-zoom-in").click();
    const canvas = document.getElementById("sim-canvas"), rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new MouseEvent("click", { bubbles: true, button: 0,
      clientX: rect.left + rect.width / 4, clientY: rect.top + rect.height / 2 }));
  });
  await context.clock.runFor(32);
  const queuedPick = await state();
  if (queuedPick.selectedUid !== uid || queuedPick.view.zoom !== "1.5") {
    throw new Error(`Unpainted camera replaced the hit-test transform: ${JSON.stringify(queuedPick)}`);
  }

  await page.click("#world-fit");
  await context.clock.runFor(32);
  let bounds = await page.locator("#sim-canvas").boundingBox();
  await page.mouse.move(bounds.x + bounds.width / 4, bounds.y + bounds.height / 2);
  await page.mouse.wheel(0, -350);
  await context.clock.runFor(32);
  const zoomed = await state();
  if (!(Number(zoomed.view.zoom) > 1 && Number(zoomed.view.zoom) <= 32) || zoomed.zoomPixel[0] < 150) {
    throw new Error(`Real wheel input did not repaint the paused Canvas around its anchor: ${JSON.stringify(zoomed)}`);
  }

  bounds = await page.locator("#sim-canvas").boundingBox();
  const start = { x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 };
  await page.mouse.move(start.x, start.y); await page.mouse.down();
  await page.mouse.move(start.x + 80, start.y + 30, { steps: 5 }); await page.mouse.up();
  await context.clock.runFor(32);
  const dragged = await state();
  if (dragged.view.centerX === zoomed.view.centerX || dragged.selectedUid !== uid || dragged.dragging !== null) {
    throw new Error(`Drag failed to pan or selected a creature on release: ${JSON.stringify(dragged)}`);
  }
  await page.evaluate(() => document.getElementById("world-fit").dispatchEvent(
    new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
  await context.clock.runFor(32);
  const controlKey = await state();
  if (controlKey.view.centerX !== dragged.view.centerX || controlKey.view.centerY !== dragged.view.centerY) {
    throw new Error("A key on a control incorrectly panned the canvas");
  }
  await page.click("#world-follow");
  await context.clock.runFor(32);
  const followed = await state();
  if (followed.following !== "true" || followed.view.followedUid !== uid || followed.centerPixel[0] < 150
      || JSON.stringify(followed.owner) !== JSON.stringify(baseline.owner)
      || followed.sourceAgents !== baseline.sourceAgents) {
    throw new Error(`Camera controls changed science or failed to follow the selected UID: ${JSON.stringify(followed)}`);
  }

  // An explicit admission double retains the actual previous Canvas pixels while
  // production main.js observes a new epoch. This checks lifetime gating, not GPU execution.
  await page.evaluate(async () => {
    const { CanvasRenderer } = await import("/renderers/canvas.js");
    const original = CanvasRenderer.prototype.render;
    CanvasRenderer.prototype.render = function (...args) {
      return window.__ownerTest.refuseWorldPaint ? false : original.apply(this, args);
    };
    window.__ownerTest.refuseWorldPaint = true;
    window.__ownerTest.viewEpoch = "1";
    window.__ownerTest.records.find((record) => record.freeCalls === 0).tick += 1;
  });
  await context.clock.runFor(32);
  const refusedSource = await state();
  if (refusedSource.following !== "false" || Object.keys(refusedSource.view).length !== 0
      || refusedSource.navigationDisabled.some((disabled) => !disabled) || refusedSource.centerPixel[0] < 150) {
    throw new Error(`Retained old-source pixels still authorized camera controls: ${JSON.stringify(refusedSource)}`);
  }
  await page.evaluate(() => {
    document.getElementById("world-follow").dispatchEvent(new MouseEvent("click", { bubbles: true }));
    document.getElementById("sim-canvas").dispatchEvent(new KeyboardEvent("keydown", { key: "f", bubbles: true }));
  });
  await context.clock.runFor(32);
  await page.evaluate(() => { window.__ownerTest.refuseWorldPaint = false; });
  await context.clock.runFor(32);
  const acceptedSource = await state();
  if (acceptedSource.following !== "false" || acceptedSource.view.zoom !== "1"
      || acceptedSource.view.centerX !== "0.5" || acceptedSource.view.followedUid !== "") {
    throw new Error(`Old-source input transferred follow into a replacement epoch: ${JSON.stringify(acceptedSource)}`);
  }
  bounds = await page.locator("#sim-canvas").boundingBox();
  await page.mouse.click(bounds.x + bounds.width / 4, bounds.y + bounds.height / 2);
  await context.clock.runFor(32);
  await page.click("#world-follow");
  await context.clock.runFor(32);

  const seamFollow = [];
  for (const x of [1279, 1]) {
    // Publish an explicit changed owner observation; this does not stand in for a WASM simulation step.
    await page.evaluate((position) => {
      window.__ownerTest.viewAgents[0].position[0] = position;
      window.__ownerTest.records.find((record) => record.freeCalls === 0).tick += 1;
    }, x);
    await context.clock.runFor(32);
    const observed = await state();
    if (observed.view.followedUid !== uid || Math.abs(Number(observed.view.centerX) - x / 1280) > 1e-9
        || observed.centerPixel[0] < 150 || observed.owner.speedCalls !== baseline.owner.speedCalls
        || observed.owner.stepCalls !== baseline.owner.stepCalls) {
      throw new Error(`Follow lost the stable UID across the toroidal seam: ${JSON.stringify(observed)}`);
    }
    seamFollow.push(observed.view.centerX);
  }
  await page.evaluate(() => {
    window.__ownerTest.viewAgents.shift();
    window.__ownerTest.records.find((record) => record.freeCalls === 0).tick += 1;
  });
  await context.clock.runFor(32);
  const missing = await state();
  if (missing.following !== "false" || missing.view.followedUid !== "" || !missing.notice.includes("no longer present")) {
    throw new Error("Follow did not end visibly when its stable creature disappeared");
  }

  await page.locator("#sim-canvas").focus();
  await page.keyboard.press("Home");
  await context.clock.runFor(32);
  const fit = await state();
  if (fit.view.zoom !== "1" || fit.view.centerX !== "0.5" || fit.view.centerY !== "0.5") {
    throw new Error("Home did not recover the full-world view");
  }
  await page.keyboard.press("+");
  await context.clock.runFor(32);
  const beforeResize = await state();
  bounds = await page.locator("#sim-canvas").boundingBox();
  await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
  await page.mouse.down();
  await page.setViewportSize({ width: 1100, height: 800 });
  await context.clock.runFor(32);
  await page.mouse.move(bounds.x + bounds.width / 2 + 30, bounds.y + bounds.height / 2 + 20);
  await page.mouse.up();
  await context.clock.runFor(32);
  const resized = await state();
  if (resized.dragging !== null || resized.view.centerX !== beforeResize.view.centerX
      || resized.view.centerY !== beforeResize.view.centerY) throw new Error("Resize reinterpreted an old pointer gesture");
  await page.click("#reset-btn");
  await context.clock.runFor(64);
  const replaced = await state();
  if (replaced.owner.id === baseline.owner.id || replaced.view.zoom !== "1" || replaced.following !== "false"
      || replaced.view.sessionId === baseline.view.sessionId) throw new Error("A replacement owner inherited the previous camera or follow");
  return { evidence: "production DOM, Canvas pixels and real pointer/keyboard input with an explicit WASM owner double",
    queuedPaintSelection: queuedPick.selectedUid, zoom: zoomed.view.zoom, seamFollow,
    cameraOwnerBefore: baseline.owner, cameraOwnerAfter: followed.owner,
    refusedSourceInputBlocked: true, followEndedOnMissing: true,
    resizeCancelledDrag: true, replacementSession: replaced.view.sessionId };
}

function createServer() {
  return http.createServer((req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    if (url.pathname === "/" || url.pathname === "/index.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(fs.readFileSync(path.join(webDir, "index.html")));
    } else if (url.pathname === "/main.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(fs.readFileSync(path.join(webDir, "main.js")));
    } else if (["/remote.js", "/local-study.js", "/local-study-view.js", "/local-study-worker.js", "/experiments.js", "/experiment-protocol.js", "/experiment-view.js", "/checkpoint-lab.js", "/study-report.js", "/study-trajectories.js", "/continuation-store.js", "/inspector.js", "/genome.js", "/interventions.js", "/narrative.js", "/recipes.js", "/world-view.js", "/pause-rules.js", "/renderers/canvas.js", "/renderers/webgpu.js", "/renderers/environment.js"].includes(url.pathname)) {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(fs.readFileSync(path.join(webDir, url.pathname.slice(1))));
    } else {
      res.writeHead(404);
      res.end("Not found");
    }
  });
}

async function runTests() {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;

  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.SCRIPTBOTS_CHROMIUM_EXECUTABLE || undefined,
  });

  try {
    let ownerLifecycle, remoteScientificTransfer, narrativeReplay, worldNavigation;
    // =========================================================================
    // Test 1: Honest Build Mismatch Warning Banner & Simulation Execution
    // =========================================================================
    {
      const context = await browser.newContext();
      await context.clock.install();
      const page = await context.newPage();

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: mockWasmModule,
        }),
      );

      // Load with mismatch permalink
      await page.goto(`${baseUrl}/?world=sbw1.mismatch_sample`);

      // Verify the banner is rendered in the DOM with mismatch warning
      const bannerDisplay = await page.$eval(
        "#mismatch-banner",
        (el) => window.getComputedStyle(el).display,
      );
      if (bannerDisplay === "none") {
        throw new Error(
          "Expected #mismatch-banner to be visible on mismatch, but display was none",
        );
      }

      const bannerText = await page.textContent("#mismatch-banner");
      if (!bannerText.includes("Build Mismatch Warning")) {
        throw new Error(`Expected mismatch warning title in banner text, got: ${bannerText}`);
      }
      if (
        !bannerText.includes("0xcccccccccccccccc") ||
        !bannerText.includes("0x3333333333333333")
      ) {
        throw new Error(`Expected core digests in banner details, got: ${bannerText}`);
      }

      // Assert that the simulation is NOT blocked: advance clock past 500ms and verify tick updates
      await context.clock.runFor(600);
      const tickText = await page.textContent("#metric-tick");
      if (tickText === "–" || tickText === "0") {
        throw new Error(`Simulation should still run despite mismatch, got tick: ${tickText}`);
      }

      // DOM-boundary fixture: actual WASM formats these digests from u64, so
      // this proves safe text rendering, not an exploitable permalink path.
      for (const kind of ["mismatch", "compatible"]) {
        await page.fill("#permalink-input", `sbw1.${kind}_markup`);
        await page.click("#load-permalink-btn");
        const literal = await page.textContent("#mismatch-banner");
        if (!literal.includes("<img src=x onerror=window.__bannerExecuted=true>")
            || await page.locator("#mismatch-banner img").count() !== 0
            || await page.evaluate(() => !!window.__bannerExecuted)) {
          throw new Error(`${kind} banner interpreted build details as HTML`);
        }
      }

      for (const [status, heading] of [["recorded_match", "Recorded Build Inputs Match"],
        ["unavailable", "Build Identity Unavailable"], ["mismatch", "Build Mismatch Warning"]]) {
        await page.fill("#permalink-input", `sbb1.${status}_recipe`);
        await page.click("#load-permalink-btn");
        const banner = await page.textContent("#mismatch-banner");
        const info = await page.textContent("#launch-info");
        if (!banner.includes(heading) || !banner.includes("<em>Recorded recipe fixture; source input fingerprints only.</em>")
            || await page.locator("#mismatch-banner em").count() !== 0
            || !info.includes("18446744073709551615") || !info.includes("151 founders") || !info.includes("dwraon brains")
            || !info.includes("tick zero") || await page.locator("#copy-permalink-btn").isDisabled()) {
          throw new Error(`Browser recipe metadata or scoped build status was misrepresented: ${JSON.stringify({ status, banner, info })}`);
        }
        if (status === "unavailable" && (!banner.includes("equality is unknown") || banner.includes("Build Mismatch Warning"))) {
          throw new Error("Unavailable recorded identity was treated as failed reproduction");
        }
        // The metric strip refreshes every 500 ms. Observe this replacement
        // owner and its accepted paint directly in the 64 ms movement window.
        const before = await page.evaluate(() => window.__ownerTest.records.find((owner) => !owner.freeCalls));
        await context.clock.runFor(64);
        const painted = await page.locator("#renderer-status").evaluate((el) => ({ ...el.dataset }));
        if (painted.sessionId !== before.sessionId || BigInt(painted.snapshotTick) <= BigInt(before.tick)) {
          throw new Error(`${status} prevented the recipe owner from presenting a later tick`);
        }
        await context.clock.runFor(512);
        if (BigInt(await page.textContent("#metric-tick")) <= BigInt(before.tick)) throw new Error(`${status} did not refresh the live tick metric`);
      }

      await page.fill("#permalink-input", "sbw1.gallery_reference");
      await page.click("#load-permalink-btn");
      if (!(await page.textContent("#mismatch-banner")).includes("Gallery Build Reference")
          || !(await page.textContent("#launch-info")).includes("does not encode a browser founder population")) {
        throw new Error("Legacy gallery metadata was promoted to a measured browser recipe");
      }

      await context.close();
    }

    // =========================================================================
    // Test 2: Parent Diff Display
    // =========================================================================
    {
      const context = await browser.newContext();
      const page = await context.newPage();

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: mockWasmModule,
        }),
      );

      // Load with permalink that has diffs
      await page.goto(`${baseUrl}/?world=sbw1.with_diff_test`);

      const tableDisplay = await page.$eval(
        "#diff-table",
        (el) => window.getComputedStyle(el).display,
      );
      if (tableDisplay === "none") {
        throw new Error("Expected #diff-table to be visible for permalink with diffs");
      }

      const rowCount = await page.$$eval("#diff-tbody tr", (trs) => trs.length);
      if (rowCount !== 2) {
        throw new Error(`Expected exactly 2 diff rows, found: ${rowCount}`);
      }

      const row1Text = await page.textContent("#diff-tbody tr:nth-child(1)");
      if (!row1Text.includes("food_growth_rate") || !row1Text.includes("0.05")) {
        throw new Error(`Row 1 mismatch: ${row1Text}`);
      }

      await context.close();
    }

    // =========================================================================
    // Test 3: Fork Flow Produces Child Link Without Mutating Running World
    // =========================================================================
    {
      const context = await browser.newContext();
      const page = await context.newPage();

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: mockWasmModule,
        }),
      );

      await page.goto(`${baseUrl}/?world=sbw1.root_world_link`);

      // Input patch and trigger fork
      await page.fill("#fork-patch-input", '{"food_growth_rate": 0.05}');
      await page.click("#fork-btn");

      // Verify fork-output displays child link
      const outputDisplay = await page.$eval(
        "#fork-output",
        (el) => window.getComputedStyle(el).display,
      );
      if (outputDisplay === "none") {
        throw new Error("Expected #fork-output to be visible after fork");
      }

      const childLink = await page.textContent("#fork-child-link");
      if (!childLink.includes("sbw1.child_fork_link_with_diff")) {
        throw new Error(`Unexpected child link: ${childLink}`);
      }

      // Verify running world permalink input is unchanged
      const currentInput = await page.$eval("#permalink-input", (el) => el.value);
      if (currentInput !== "sbw1.root_world_link") {
        throw new Error(
          `Running world was mutated! Expected sbw1.root_world_link, got: ${currentInput}`,
        );
      }

      await page.fill("#permalink-input", "sbb1.root_recipe");
      await page.click("#load-permalink-btn");
      const parentOwner = await page.evaluate(() => window.__ownerTest.records.find((owner) => owner.freeCalls === 0).id);
      await page.fill("#fork-patch-input", '{"food_growth_rate": 0.05}');
      await page.click("#fork-btn");
      const childRecipe = await page.textContent("#fork-recipe-info");
      if ((await page.textContent("#fork-child-link")) !== "sbb1.child_recipe_with_diff"
          || !childRecipe.includes("18446744073709551615") || !childRecipe.includes("151 founders")
          || !childRecipe.includes("dwraon brains") || !childRecipe.includes("tick zero")
          || await page.inputValue("#permalink-input") !== "sbb1.root_recipe"
          || await page.evaluate(() => window.__ownerTest.records.find((owner) => owner.freeCalls === 0).id) !== parentOwner) {
        throw new Error("Variant recipe changed its running parent or lost founder recipe metadata");
      }
      await page.click("#load-forked-btn");
      if (await page.inputValue("#permalink-input") !== "sbb1.child_recipe_with_diff"
          || await page.evaluate(() => window.__ownerTest.records.find((owner) => owner.freeCalls === 0).id) === parentOwner
          || await page.$eval("#fork-output", (element) => window.getComputedStyle(element).display) !== "none") {
        throw new Error("Starting a variant did not replace its owner or clear the old child preview");
      }

      await context.close();
    }

    // =========================================================================
    // Test 4: Rejected Inputs, Atomic Owner Replacement, and Clock Recovery
    // =========================================================================
    {
      const context = await browser.newContext();
      const epoch = Date.UTC(2026, 0, 1);
      await context.clock.install({ time: epoch });
      await context.clock.pauseAt(epoch + 1_000);
      const page = await context.newPage();
      const pageErrors = [];
      page.on("pageerror", (err) => pageErrors.push(err.message));

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: mockWasmModule,
        }),
      );

      await page.goto(`${baseUrl}/?world=invalid_startup_link`);
      await context.clock.runFor(32);
      if (!await page.evaluate(() => document.getElementById("permalink-status").textContent.startsWith("Error:")
          && window.__ownerTest.records.length === 0 && window.__ownerTimers.pending.size === 0)) {
        throw new Error("Invalid startup permalink did not leave a recoverable ownerless page");
      }
      await page.evaluate(() => document.getElementById("reset-btn").click());
      await context.clock.runFor(32);
      if (!await page.evaluate(() => window.__ownerTest.records.length === 1
          && window.__ownerTest.records[0].freeCalls === 0 && window.__ownerTest.records[0].driveCalls > 0
          && document.getElementById("renderer-status").dataset.sessionId === "2001"
          && window.__ownerTimers.pending.size === 1)) {
        throw new Error("Reset failed to recover from an invalid startup permalink");
      }

      // Attempt to load an invalid permalink
      await page.evaluate(() => {
        document.getElementById("permalink-input").value = "invalid_corrupted_link";
        document.getElementById("load-permalink-btn").click();
      });

      // Verify error in status
      const statusText = await page.textContent("#permalink-status");
      if (!statusText.toLowerCase().includes("error")) {
        throw new Error(`Expected error status, got: ${statusText}`);
      }

      // Assert no unhandled JS page crashes
      if (pageErrors.length > 0) {
        throw new Error(`Unhandled page errors during bad link: ${pageErrors.join("; ")}`);
      }

      // Assert simulation can reset normally and runs without poison
      await page.evaluate(() => document.getElementById("reset-btn").click());
      await context.clock.runFor(32);
      const postResetStatus = await page.textContent("#permalink-status");
      if (postResetStatus.toLowerCase().includes("error")) {
        throw new Error(`Instance remained poisoned after reset: ${postResetStatus}`);
      }

      ownerLifecycle = await runOwnerLifecycleCases(page, context);
      ownerLifecycle.invalidStartupRecovered = true;
      if (pageErrors.length > 0) {
        throw new Error(`Unhandled page errors during owner replacement: ${pageErrors.join("; ")}`);
      }
      await context.close();
    }

    // Real remote-view handoff with healthy and faulted retained local owners,
    // including failures before and after allocation in both matrix cells.
    remoteScientificTransfer = [];
    for (const mode of ["healthy", "faulted", "event-replay"]) {
      const context = await browser.newContext();
      const epoch = Date.UTC(2026, 0, 1);
      await context.clock.install({ time: epoch });
      await context.clock.pauseAt(epoch + 1000);
      const page = await context.newPage();
      const pageErrors = [];
      page.on("pageerror", (error) => pageErrors.push(error.message));
      await page.route("**/pkg/scriptbots_web.js", (route) => route.fulfill({
        status: 200, contentType: "application/javascript; charset=utf-8", body: mockWasmModule,
      }));
      const observation = await runRemoteScientificTransferCase(page, context, baseUrl, mode === "faulted", mode === "event-replay");
      if (mode === "event-replay") narrativeReplay = observation;
      else remoteScientificTransfer.push(observation);
      if (pageErrors.length) throw new Error(`Unhandled remote handoff errors: ${pageErrors.join("; ")}`);
      await context.close();
    }

    {
      const context = await browser.newContext();
      const epoch = Date.UTC(2026, 0, 1);
      await context.clock.install({ time: epoch });
      await context.clock.pauseAt(epoch + 1000);
      const page = await context.newPage();
      const pageErrors = [];
      page.on("pageerror", (error) => pageErrors.push(error.message));
      worldNavigation = await runWorldNavigationCase(page, context, baseUrl);
      if (pageErrors.length) throw new Error(`Unhandled world navigation errors: ${pageErrors.join("; ")}`);
      await context.close();
    }

    const result = {
      schema: "scriptbots.browser-permalink-fork-dom.v1",
      timestamp: new Date().toISOString(),
      status: "pass",
      cases_passed: 7,
      cases_failed: 0,
      observations: { ownerLifecycle, remoteScientificTransfer, narrativeReplay, worldNavigation },
    };

    console.log(JSON.stringify(result));
    return true;
  } finally {
    await browser.close();
    server.close();
  }
}

runTests().catch((err) => {
  console.error("FATAL: Test run failed:", err);
  process.exit(1);
});
