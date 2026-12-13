// crates/scriptbots-web/web/tests/stats_dom.test.js
// DOM contract controls (bd-2z0.12.6) and actual packaged WASM loading (bd-azi3).

import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webDir = path.resolve(__dirname, "..");
const packageDir = path.resolve(process.env.SCRIPTBOTS_WASM_PACKAGE_DIR || path.join(webDir, "pkg"));

function readPackage() {
  const manifest = JSON.parse(fs.readFileSync(path.join(packageDir, "package.json"), "utf8"));
  const original = JSON.parse(fs.readFileSync(`${packageDir}.wasm-pack/package.json`, "utf8"));
  const moduleFile = original.module ?? original.main;
  const wasmFiles = original.files.filter((file) => file.endsWith(".wasm"));
  if (wasmFiles.length !== 1 || original.type !== "module") {
    throw new Error("Expected one WASM binary in the generated ES module package");
  }
  const wasmFile = wasmFiles[0];
  const expectedExports = {
    ".": { types: `./${original.types}`, import: `./${moduleFile}`, default: `./${moduleFile}` },
    "./package.json": "./package.json",
    [`./${wasmFile}`]: `./${wasmFile}`,
  };
  if (JSON.stringify(manifest.exports) !== JSON.stringify(expectedExports)) {
    throw new Error("Package exports do not address the generated module, types, and WASM");
  }
  for (const [key, value] of Object.entries(original)) {
    if (key !== "files" && JSON.stringify(manifest[key]) !== JSON.stringify(value)) {
      throw new Error(`Generated package metadata was changed: ${key}`);
    }
  }
  for (const file of original.files) {
    if (!manifest.files.includes(file)) throw new Error(`Generated package file was omitted: ${file}`);
  }
  const files = Object.fromEntries(manifest.files.map((file) => {
    if (!/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(file)) throw new Error(`Unsafe package file: ${file}`);
    const filePath = path.join(packageDir, file);
    if (!fs.lstatSync(filePath).isFile()) throw new Error(`Package entry is not a regular file: ${file}`);
    const bytes = fs.readFileSync(filePath);
    if (bytes.length === 0) throw new Error(`Empty package file: ${file}`);
    if (original.files.includes(file) && !bytes.equals(fs.readFileSync(path.join(`${packageDir}.wasm-pack`, file)))) {
      throw new Error(`Generated package bytes changed: ${file}`);
    }
    return [file, { bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") }];
  }));
  if (!files[moduleFile] || !files[original.types] || !files[wasmFile]) {
    throw new Error("Generated module, declarations, or binary is absent from the package files");
  }
  return { manifest, moduleFile, typesFile: original.types, wasmFile, files };
}

const camelCaseWasmModule = `
  export default async function initWasm() { return {}; }
  export function version() { return "0.1.0-camel-case-prod"; }
  export function checkpoint_byte_limit() { return 1024; }
  export function default_init_options() { return { world_width: 1280, world_height: 720 }; }
  export function init_sim(opts) {
    let tick = 0;
    let elapsed = 0;
    let speed = 1;
    let credit = 0;
    return {
      free() {},
      setSpeed(value) { speed = value; },
      ownerStatus() {
        return { schema: "scriptbots.browser-owner-status.v1", identity: this.frame().identity,
          lifecycle: "running", driveInterest: speed === 0 ? "wake_only" : "deadline",
          health: "healthy", blocker: null, fault: null };
      },
      drive(now) {
        credit += (now - elapsed) * speed * 60 / 1000;
        elapsed = now;
        const steps = Math.floor(credit);
        credit -= steps;
        this.tick(steps);
        return { scientific_steps: steps, automatic_steps_skipped: 0 };
      },
      snapshot() { return this.tick(0); },
      frame() {
        const snapshot = this.snapshot();
        return { schema: "scriptbots.browser-frame.v1", snapshot, identity: {
          sessionId: "1001", publicationRevision: String(snapshot.tick + 400),
          scientificRevision: String(snapshot.tick + 100), controlRevision: "20",
          configRevision: "10", tick: String(snapshot.tick)
        } };
      },
      tick(steps) {
        tick += steps;
        const pop = 200 + tick;
        const births = 10 + Math.floor(tick / 2);
        const deaths = Math.floor(tick / 4);
        const avgEnergy = 1.500 + (tick * 0.010);
        const avgHealth = 0.900 - (tick * 0.001);
        return {
          tick: tick,
          epoch: "0",
          world: { width: 1280, height: 720, closed: true },
          summary: {
            agentCount: pop,
            births: births,
            deaths: deaths,
            totalEnergy: pop * avgEnergy,
            averageEnergy: avgEnergy,
            averageHealth: avgHealth
          },
          agents: [
            {
              position: [100.0, 100.0],
              health: 1.0,
              color: [0.2, 0.8, 0.2],
              boost: false
            }
          ]
        };
      }
    };
  }
`;

const snakeCaseWasmModule = `
  export default async function initWasm() { return {}; }
  export function version() { return "0.1.0-snake-case-control"; }
  let useCamelCase = false;
  export function restoreContract() { useCamelCase = true; }
  export function checkpoint_byte_limit() { return 1024; }
  export function default_init_options() { return { world_width: 1280, world_height: 720 }; }
  export function init_sim(opts) {
    let tick = 0;
    let elapsed = 0;
    let speed = 1;
    return {
      free() {},
      setSpeed(value) { speed = value; },
      ownerStatus() {
        return { schema: "scriptbots.browser-owner-status.v1", identity: this.frame().identity,
          lifecycle: "running", driveInterest: speed === 0 ? "wake_only" : "deadline",
          health: "healthy", blocker: null, fault: null };
      },
      drive(now) {
        const steps = Math.floor((now - elapsed) * speed * 60 / 1000);
        elapsed = now;
        this.tick(steps);
        return { scientific_steps: steps, automatic_steps_skipped: 0 };
      },
      snapshot() { return this.tick(0); },
      frame() {
        const snapshot = this.snapshot();
        return { schema: "scriptbots.browser-frame.v1", snapshot, identity: {
          sessionId: "1002", publicationRevision: String(snapshot.tick + 400),
          scientificRevision: String(snapshot.tick + 100), controlRevision: "20",
          configRevision: "10", tick: String(snapshot.tick)
        } };
      },
      tick(steps) {
        tick += steps;
        return {
          tick: tick,
          epoch: "0",
          world: { width: 1280, height: 720, closed: true },
          summary: useCamelCase ? {
            agentCount: 256,
            births: 10,
            deaths: 2,
            totalEnergy: 384,
            averageEnergy: 1.5,
            averageHealth: 0.85
          } : {
            agent_count: 256,
            births: 10,
            deaths: 2,
            average_energy: 1.5,
            average_health: 0.85
          },
          agents: []
        };
      }
    };
  }
`;

/**
 * Creates the HTTP server that serves the production index.html and main.js.
 */
function createServer(packageInfo) {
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
    } else if (url.pathname.startsWith("/pkg/")
        && (url.pathname === "/pkg/package.json" || Object.hasOwn(packageInfo.files, url.pathname.slice(5)))) {
      const file = url.pathname.slice(5);
      const contentType = file.endsWith(".wasm") ? "application/wasm"
        : file.endsWith(".js") ? "application/javascript; charset=utf-8"
        : file.endsWith(".json") ? "application/json; charset=utf-8" : "text/plain; charset=utf-8";
      res.writeHead(200, { "Content-Type": contentType });
      res.end(fs.readFileSync(path.join(packageDir, file)));
    } else {
      res.writeHead(404);
      res.end("Not found");
    }
  });
}

async function installPausedClock(context) {
  // Freeze before app navigation so neither page loading nor evaluate() can
  // advance the first 500 ms stats window outside the declared runFor() steps.
  const epoch = Date.UTC(2026, 0, 1);
  await context.clock.install({ time: epoch });
  await context.clock.pauseAt(epoch + 1_000);
}

async function runCheckpointJourney(browser, baseUrl, moduleFile) {
  const proof = fs.mkdtempSync(path.join(process.env.SCRIPTBOTS_WASM_PROOF_DIR || "/tmp", "continuation-"));
  const context = await browser.newContext({ acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  const logs = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => logs.push({ type: message.type(), text: message.text() }));
  let downloads = 0;
  page.on("download", () => { downloads += 1; });
  const observeOwnerAndPause = async (expectOwner = true) => {
    await page.evaluate(async (file) => {
      const wasm = await import(`/pkg/${file}`);
      const frame = wasm.SimHandle.prototype.frame;
      wasm.SimHandle.prototype.frame = function () {
        window.__continuationOwner = this;
        return frame.call(this);
      };
      const speed = document.getElementById("steps-per-frame");
      speed.value = "0";
      speed.dispatchEvent(new Event("input", { bubbles: true }));
    }, moduleFile);
    if (expectOwner) await page.waitForFunction(() => !!window.__continuationOwner);
  };
  try {
    await page.goto(`${baseUrl}/`);
    await page.waitForFunction(() => document.getElementById("version").textContent !== "initializing…");
    await observeOwnerAndPause();
    const snapshot = () => page.evaluate(() => JSON.stringify(window.__continuationOwner.snapshot()));
    const defaultOwner = await page.evaluate(() => {
      const owner = window.__continuationOwner;
      const before = JSON.stringify(owner.snapshot());
      const bytes = owner.checkpoint();
      return { preset: owner.brainPreset(), selected: document.getElementById("brain-preset").value,
        bytes: bytes.length, unchanged: before === JSON.stringify(owner.snapshot()),
        canSave: !document.getElementById("checkpoint-save").disabled };
    });
    if (defaultOwner.preset !== "mlp" || defaultOwner.selected !== "mlp"
        || !defaultOwner.bytes || !defaultOwner.unchanged || !defaultOwner.canSave) {
      throw new Error(`Default browser world is not an evolvable, saveable MLP owner: ${JSON.stringify(defaultOwner)}`);
    }

    await page.selectOption("#brain-preset", "mlp");
    await page.evaluate(() => {
      const population = document.getElementById("population");
      population.value = "32";
      population.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await page.click("#reset-btn");
    await page.waitForFunction(() => window.__continuationOwner?.brainPreset() === "mlp"
      && window.__continuationOwner.snapshot().agents.length === 32);
    const saved = await page.evaluate(() => {
      const owner = window.__continuationOwner;
      owner.tick(3);
      return { snapshot: JSON.stringify(owner.snapshot()), identity: owner.frame().identity };
    });
    // Exercise the shipped module worker against the actual packaged WASM. The
    // reference control runs in a separate restored handle on the page.
    const expectedControl = await page.evaluate(async (file) => {
      const wasm = await import(`/pkg/${file}`);
      const copy = wasm.restore_checkpoint(window.__continuationOwner.checkpoint());
      try {
        copy.tick(2);
        return { ...copy.snapshot().summary, digest: copy.scientificDigest().overall };
      } finally { copy.free(); }
    }, moduleFile);
    await page.evaluate(() => { document.querySelector("#intervention-toolbox").open = true; });
    await page.selectOption("#intervention-kind", "meteor");
    await page.fill("#local-study-ticks", "2");
    await page.click("#local-study-run");
    await page.waitForFunction(() => !document.querySelector("#local-study-export").hidden
      || /failed|unavailable/i.test(document.querySelector("#local-study-status").textContent));
    const paired = await page.evaluate(async () => {
      const link = document.querySelector("#local-study-export");
      if (link.hidden) throw new Error(document.querySelector("#local-study-status").textContent);
      return (await fetch(link.href)).json();
    });
    if (!/^[0-9a-f]{64}$/.test(paired.checkpoint.sha256) || paired.checkpoint.bytes <= 0
        || paired.source.sessionId !== saved.identity.sessionId || paired.source.tick !== saved.identity.tick
        || paired.control.terminalDigest?.overall !== expectedControl.digest
        || paired.control.end.population !== expectedControl.agentCount
        || paired.control.end.averageEnergy !== (expectedControl.agentCount ? expectedControl.averageEnergy : null)
        || paired.control.end.averageHealth !== (expectedControl.agentCount ? expectedControl.averageHealth : null)
        || paired.schedule.length !== 1 || paired.schedule[0].delayTicks !== 0
        || paired.schedule[0].action.kind !== "meteor" || paired.treatment.receipts.length !== 1
        || paired.treatment.receipts[0].applicationState !== "applied"
        || paired.treatment.finalTick !== String(BigInt(saved.identity.tick) + 2n)
        || await snapshot() !== saved.snapshot) {
      throw new Error("Local paired study disagreed with the reference control or changed its live source");
    }
    const inspected = await page.evaluate(() => {
      const picker = document.querySelector("#local-study-sample");
      picker.value = "0";
      picker.dispatchEvent(new Event("input", { bubbles: true }));
      return { label: document.querySelector("#local-study-sample-label").textContent,
        rows: [...document.querySelectorAll("#local-study-metrics tr")].slice(1)
          .map(row => [...row.cells].map(cell => cell.textContent)) };
    });
    if (!inspected.label.startsWith(`Scientific tick ${saved.identity.tick} · observation 1 of 3`)
        || inspected.rows.length !== 3 || inspected.rows.some(([, control, treatment]) => control !== treatment)
        || await snapshot() !== saved.snapshot) throw new Error("Changing the sampled tick lost the common source");

    // Exercise the portable file, previous JSON and second WASM worker through
    // the same download / file-picker / repeat path used after reopening a study.
    const studyFiles = {};
    for (const [name, selector] of [["study", "#local-study-file-export"], ["result", "#local-study-export"]]) {
      const [download] = await Promise.all([page.waitForEvent("download"), page.click(selector)]);
      studyFiles[name] = path.join(proof, download.suggestedFilename());
      await download.saveAs(studyFiles[name]);
    }
    await page.setInputFiles("#local-study-import", studyFiles.study);
    await page.waitForFunction(() => !document.querySelector("#local-study-reference").disabled);
    await page.setInputFiles("#local-study-reference", studyFiles.result);
    await page.waitForFunction(() => document.querySelector("#local-study-reference-status").textContent.startsWith("Reference loaded"));
    await page.click("#local-study-replay");
    await page.waitForFunction(() => !document.querySelector("#local-study-export").hidden
      || /failed|unavailable/i.test(document.querySelector("#local-study-status").textContent));
    const comparison = await page.textContent("#local-study-status");
    if (!comparison.includes("All 18 sampled measurements match") || await snapshot() !== saved.snapshot) {
      throw new Error(`Repeating the downloaded study failed to reproduce both sampled arms independently: ${comparison}`);
    }
    const repeated = await page.evaluate(async () => (await fetch(document.querySelector("#local-study-export").href)).json());
    for (const arm of ["control", "treatment"]) {
      const firstDigest = paired[arm].terminalDigest, nextDigest = repeated[arm].terminalDigest;
      if (paired.schema !== "scriptbots.local-paired-study.v4" || repeated.schema !== paired.schema
          || firstDigest?.status !== "observed" || nextDigest?.status !== "observed"
          || firstDigest.tick !== paired[arm].finalTick || nextDigest.tick !== firstDigest.tick
          || !/^[0-9a-f]{16}$/.test(firstDigest.overall) || firstDigest.overall !== nextDigest.overall
          || firstDigest.schema !== nextDigest.schema || firstDigest.algorithm !== nextDigest.algorithm
          || !/^[0-9a-f]{16}$/.test(firstDigest.components?.brains)
          || Object.keys(firstDigest.components?.rng?.domains ?? {}).length !== 6
          || JSON.stringify(firstDigest.components) !== JSON.stringify(nextDigest.components)) {
        throw new Error(`The repeated ${arm} terminal scientific digest was missing or inconsistent`);
      }
      if (JSON.stringify(repeated[arm].samples) !== JSON.stringify(paired[arm].samples)) {
        throw new Error(`A matching repeat reported different ${arm} observations`);
      }
    }
    await page.evaluate(() => { document.querySelector("#intervention-toolbox").open = false; });
    const [download] = await Promise.all([page.waitForEvent("download"), page.click("#checkpoint-save")]);
    const artifact = path.join(proof, download.suggestedFilename());
    await download.saveAs(artifact);
    const bytes = fs.readFileSync(artifact);
    if (bytes.length === 0 || !artifact.endsWith(".sbcheckpoint")) throw new Error("Continuation download is empty or misnamed");
    await page.click("#checkpoint-browser-save");
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Saved continuation in this browser:"));
    if (await snapshot() !== saved.snapshot) throw new Error("Saving in IndexedDB advanced science");
    const expectedNext = await page.evaluate(() => {
      const owner = window.__continuationOwner;
      owner.tick(1);
      return JSON.stringify(owner.snapshot());
    });
    await page.setInputFiles("#checkpoint-load", artifact);
    await page.waitForFunction(() => document.getElementById("checkpoint-status").textContent.startsWith("Loaded continuation"));
    if (await snapshot() !== saved.snapshot || await page.inputValue("#steps-per-frame") !== "0") {
      throw new Error("Actual downloaded file failed to restore the saved paused science");
    }
    const continued = await page.evaluate(() => {
      const owner = window.__continuationOwner;
      owner.tick(1);
      return { snapshot: JSON.stringify(owner.snapshot()), identity: owner.frame().identity };
    });
    if (continued.snapshot !== expectedNext) throw new Error("Loaded MLP evaluators do not produce the uninterrupted next tick");

    // A real request succeeds, then its real IndexedDB transaction aborts.
    // Neither a success message nor a partial replacement may escape that abort.
    await page.evaluate(async (file) => {
      const { BrowserContinuationStore } = await import("/continuation-store.js");
      const wasm = await import(`/pkg/${file}`);
      window.__savedBrowserRecord = await new BrowserContinuationStore(wasm.checkpoint_byte_limit()).read();
      const put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function (...args) {
        IDBObjectStore.prototype.put = put;
        const request = put.apply(this, args);
        request.addEventListener("success", () => {
          window.__abortedSuccessfulPut = true;
          this.transaction.abort();
        }, { once: true });
        return request;
      };
    }, moduleFile);
    const beforeAbortedSave = await snapshot();
    await page.click("#checkpoint-browser-save");
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Browser save failed:"));
    const previousSlotPreserved = await page.evaluate(async (file) => {
      const { BrowserContinuationStore } = await import("/continuation-store.js");
      const wasm = await import(`/pkg/${file}`);
      const current = await new BrowserContinuationStore(wasm.checkpoint_byte_limit()).read();
      const before = window.__savedBrowserRecord;
      const oldBytes = new Uint8Array(await before.blob.arrayBuffer());
      const newBytes = new Uint8Array(await current.blob.arrayBuffer());
      return window.__abortedSuccessfulPut && current.tick === before.tick && current.savedAt === before.savedAt
        && newBytes.length === oldBytes.length && newBytes.every((value, index) => value === oldBytes[index]);
    }, moduleFile);
    if (!previousSlotPreserved || await snapshot() !== beforeAbortedSave) {
      throw new Error("An aborted IndexedDB replacement changed the saved slot or running science");
    }

    await page.reload();
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Saved continuation found:"));
    await observeOwnerAndPause();
    if (await snapshot() === saved.snapshot) throw new Error("Page reload restored a stored world without explicit consent");
    await page.selectOption("#brain-preset", "wander");
    await page.evaluate(() => { window.__browserBeforeWanderReset = window.__continuationOwner; });
    await page.click("#reset-btn");
    await page.waitForFunction(() => window.__continuationOwner !== window.__browserBeforeWanderReset
      && window.__continuationOwner?.brainPreset() === "wander");
    const legacyAfterReload = await snapshot();
    const legacyRefusal = await page.evaluate(() => {
      let refused = false;
      try { window.__continuationOwner.checkpoint(); } catch (_) { refused = true; }
      return { refused, disabled: ["checkpoint-save", "checkpoint-browser-save"].every((id) => document.getElementById(id).disabled),
        explanation: document.getElementById("checkpoint-capability").textContent };
    });
    if (!legacyRefusal.refused || !legacyRefusal.disabled || !legacyRefusal.explanation.includes("Wander")
        || await snapshot() !== legacyAfterReload) throw new Error("Legacy Wander continuation refusal is hidden or changes science");
    await page.click("#checkpoint-browser-restore");
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Restored browser continuation at tick"));
    if (await snapshot() !== saved.snapshot || await page.inputValue("#steps-per-frame") !== "0") {
      throw new Error("Explicit browser restore after reload did not recover the saved paused owner");
    }
    const browserNext = await page.evaluate(() => {
      window.__continuationOwner.tick(1);
      return JSON.stringify(window.__continuationOwner.snapshot());
    });
    if (browserNext !== expectedNext) throw new Error("IndexedDB continuation diverged from the uninterrupted next tick");

    await page.evaluate(async (file) => {
      const { BrowserContinuationStore } = await import("/continuation-store.js");
      const wasm = await import(`/pkg/${file}`);
      const store = new BrowserContinuationStore(wasm.checkpoint_byte_limit());
      const record = window.__savedBrowserRecord = await store.read();
      const bytes = new Uint8Array(await record.blob.arrayBuffer());
      bytes[Math.floor(bytes.length / 2)] ^= 1;
      await store.save(new Blob([bytes]), record.tick, record.savedAt);
    }, moduleFile);
    const beforeCorruptStored = await snapshot();
    await page.click("#checkpoint-browser-restore");
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Browser restore failed:"));
    if (await snapshot() !== beforeCorruptStored) throw new Error("Corrupt stored WASM checkpoint replaced the live world");
    const corruptStoredMessage = await page.textContent("#checkpoint-browser-status");
    await page.evaluate(async (file) => {
      const { BrowserContinuationStore } = await import("/continuation-store.js");
      const wasm = await import(`/pkg/${file}`);
      const record = window.__savedBrowserRecord;
      await new BrowserContinuationStore(wasm.checkpoint_byte_limit()).save(record.blob, record.tick, record.savedAt);
    }, moduleFile);

    // Discovery and explicit restore must also work when an invalid startup
    // permalink left no owner, no clock, and no rendered snapshot to replace.
    await page.goto(`${baseUrl}/?world=invalid_startup_link`);
    await page.waitForFunction(() => document.getElementById("permalink-status").textContent.startsWith("Error:")
      && document.getElementById("checkpoint-browser-status").textContent.startsWith("Saved continuation found:"));
    await observeOwnerAndPause(false);
    await page.click("#checkpoint-browser-restore");
    await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent.startsWith("Restored browser continuation at tick"));
    if (await snapshot() !== saved.snapshot || await page.inputValue("#steps-per-frame") !== "0") {
      throw new Error("Saved browser continuation could not recover an ownerless startup");
    }
    const browserStorage = { savedTick: JSON.parse(saved.snapshot).tick, nextTick: JSON.parse(browserNext).tick,
      previousSlotPreserved, explicitRestoreAfterReload: true, ownerlessStartupRecovered: true, corruptStoredMessage };

    const rejected = [];
    for (const [name, payload] of [
      ["empty", Buffer.alloc(0)], ["truncated", bytes.subarray(0, bytes.length - 1)],
      ["corrupt", Buffer.from(bytes)],
    ]) {
      if (name === "corrupt") payload[Math.floor(payload.length / 2)] ^= 1;
      const before = await snapshot();
      await page.setInputFiles("#checkpoint-load", { name: `${name}.sbcheckpoint`, mimeType: "application/octet-stream", buffer: payload });
      await page.waitForFunction(() => document.getElementById("checkpoint-status").textContent.startsWith("Load failed:")
        && !document.getElementById("checkpoint-load").disabled);
      if (await snapshot() !== before) throw new Error(`${name} import replaced the active world`);
      rejected.push({ name, bytes: payload.length, message: await page.textContent("#checkpoint-status") });
    }
    const limit = await page.evaluate(async (file) => (await import(`/pkg/${file}`)).checkpoint_byte_limit(), moduleFile);
    const oversized = path.join(proof, "oversized.sbcheckpoint");
    fs.writeFileSync(oversized, Buffer.alloc(0), { flag: "wx" });
    fs.truncateSync(oversized, limit + 1);
    await page.evaluate(() => {
      const read = File.prototype.arrayBuffer;
      window.__continuationReads = 0;
      File.prototype.arrayBuffer = function () { window.__continuationReads += 1; return read.call(this); };
    });
    const beforeOversize = await snapshot();
    await page.setInputFiles("#checkpoint-load", oversized);
    await page.waitForFunction(() => document.getElementById("checkpoint-status").textContent.includes("exceeds the browser size limit"));
    if (await snapshot() !== beforeOversize || await page.evaluate(() => window.__continuationReads) !== 0) {
      throw new Error("Oversized file was read or changed the running world");
    }
    const familyContinuations = [];
    for (const preset of ["dwraon", "assembly"]) {
      await page.selectOption("#brain-preset", preset);
      await page.evaluate(() => { window.__ownerBeforeFamilyReset = window.__continuationOwner; });
      await page.click("#reset-btn");
      await page.waitForFunction((family) => window.__continuationOwner !== window.__ownerBeforeFamilyReset
        && window.__continuationOwner.brainPreset() === family, preset);
      const before = await page.evaluate(() => {
        const owner = window.__continuationOwner;
        owner.tick(3);
        return { snapshot: JSON.stringify(owner.snapshot()), identity: owner.frame().identity };
      });
      const [familyDownload] = await Promise.all([page.waitForEvent("download"), page.click("#checkpoint-save")]);
      const familyPath = path.join(proof, `${preset}.sbcheckpoint`);
      await familyDownload.saveAs(familyPath);
      const expected = await page.evaluate(() => {
        window.__continuationOwner.tick(1);
        return JSON.stringify(window.__continuationOwner.snapshot());
      });
      await page.setInputFiles("#checkpoint-load", familyPath);
      await page.waitForFunction((family) => document.getElementById("checkpoint-status").textContent.startsWith("Loaded continuation")
        && document.getElementById("brain-preset").value === family, preset);
      if (await snapshot() !== before.snapshot || await page.inputValue("#steps-per-frame") !== "0") {
        throw new Error(`${preset} continuation did not restore the exact paused source`);
      }
      const actual = await page.evaluate(() => {
        window.__continuationOwner.tick(1);
        return JSON.stringify(window.__continuationOwner.snapshot());
      });
      if (actual !== expected) throw new Error(`${preset} continuation lost recurrent/program evaluator state`);
      familyContinuations.push({ preset, artifact: familyPath, bytes: fs.statSync(familyPath).size,
        identity: before.identity, nextTick: JSON.parse(actual).tick });
    }
    await page.evaluate(() => {
      const read = File.prototype.arrayBuffer;
      window.__ownerBeforeDelayedLoad = window.__continuationOwner;
      File.prototype.arrayBuffer = function () {
        return new Promise((resolve, reject) => {
          window.__releaseContinuationRead = () => read.call(this).then(resolve, reject);
        });
      };
    });
    await page.setInputFiles("#checkpoint-load", artifact);
    await page.waitForFunction(() => !!window.__releaseContinuationRead);
    await page.click("#reset-btn");
    await page.waitForFunction(() => window.__continuationOwner !== window.__ownerBeforeDelayedLoad);
    const reset = await snapshot();
    await page.evaluate(() => window.__releaseContinuationRead());
    await page.waitForFunction(() => document.getElementById("checkpoint-status").textContent.startsWith("Load cancelled"));
    if (await snapshot() !== reset || errors.length !== 0) throw new Error(`Stale file read or browser error: ${JSON.stringify(errors)}`);
    const result = { passed: true, artifact, bytes: bytes.length, sourceIdentity: saved.identity,
      continuedIdentity: continued.identity, savedTick: JSON.parse(saved.snapshot).tick,
      nextTick: JSON.parse(continued.snapshot).tick, rejected, oversizedBytes: limit + 1,
      oversizedReads: 0, staleReadPreservedReset: true, defaultOwner, legacyRefusal, familyContinuations,
      browserStorage, pairedReplay: { files: studyFiles, comparison, checkpoint: paired.checkpoint },
      downloads, errors, consoleLogs: logs };
    fs.writeFileSync(path.join(proof, "result.json"), JSON.stringify(result, null, 2), { flag: "wx" });
    return result;
  } finally {
    fs.writeFileSync(path.join(proof, "console.json"), JSON.stringify({ errors, logs }, null, 2), { flag: "wx" });
    await context.close();
  }
}

async function runRendererTests(browser, baseUrl) {
  const proof = fs.mkdtempSync(path.join(process.env.SCRIPTBOTS_WASM_PROOF_DIR || "/tmp", "renderer-"));
  // The compositor PNG is the visible-frame observation. A later GPU-canvas
  // drawImage read can be blank even when this retained screenshot is not.
  // The actual backdrop and gradient are below80; controls below reject both.
  const brightThreshold = 80;
  const inspectScreenshot = (page, png) => page.evaluate(async ({ bytes, threshold }) => {
    const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: "image/png" }));
    try {
      const canvas = document.createElement("canvas");
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let brightPixels = 0;
      let maxChannel = 0;
      for (let offset = 0; offset < pixels.length; offset += 4) {
        const max = Math.max(pixels[offset], pixels[offset + 1], pixels[offset + 2]);
        if (max > threshold) brightPixels += 1;
        maxChannel = Math.max(maxChannel, max);
      }
      return { width: canvas.width, height: canvas.height, threshold, brightPixels, maxChannel };
    } finally {
      bitmap.close();
    }
  }, { bytes: Array.from(png), threshold: brightThreshold });
  const paintedPixels = (page) => page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => {
    const canvas = document.getElementById("sim-canvas");
    const copy = document.createElement("canvas");
    copy.width = canvas.width;
    copy.height = canvas.height;
    const ctx = copy.getContext("2d");
    ctx.drawImage(canvas, 0, 0);
    const bytes = ctx.getImageData(0, 0, copy.width, copy.height).data;
    let colored = 0;
    for (let offset = 0; offset < bytes.length; offset += 4) {
      if (bytes[offset] > 30 || bytes[offset + 1] > 35 || bytes[offset + 2] > 50) colored += 1;
    }
    resolve(colored);
  })));
  const exports = {};
  const retainDownload = async (page, download, label, expected) => {
    const file = path.join(proof, `${label}-download.png`);
    await download.saveAs(file);
    if (await download.failure()) throw new Error(`PNG download failed: ${await download.failure()}`);
    await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "ready");
    const status = await page.evaluate(() => ({ ...document.getElementById("capture-status").dataset }));
    for (const [key, value] of Object.entries(expected)) {
      if (status[key] !== value) throw new Error(`PNG ${key} differs from its canonical frame: ${JSON.stringify({ expected, status })}`);
    }
    const filename = download.suggestedFilename();
    const match = /^scriptbots-session-(\d+)-p(\d+)-s(\d+)-c(\d+)-g(\d+)-t(\d+)-(canvas|webgpu)\.png$/.exec(filename);
    const names = ["sessionId", "publicationRevision", "scientificRevision", "controlRevision", "configRevision", "tick", "renderer"];
    if (!match || names.some((key, index) => status[key] !== match[index + 1]) || status.filename !== filename) {
      throw new Error(`PNG filename/status disagree: ${JSON.stringify({ filename, status })}`);
    }
    const bytes = fs.readFileSync(file);
    const image = await inspectScreenshot(page, bytes);
    const size = await page.evaluate(() => {
      const canvas = document.getElementById("sim-canvas");
      return { width: canvas.width, height: canvas.height };
    });
    if (image.width !== size.width || image.height !== size.height || image.brightPixels <= 0) {
      throw new Error(`PNG is empty or has incorrect dimensions: ${JSON.stringify({ image, size })}`);
    }
    return { filename, status, image, sha256: createHash("sha256").update(bytes).digest("hex"), file };
  };
  const saveFrame = async (page, label) => {
    const expected = await page.evaluate(() => window.__rendererSim.frame().identity);
    try {
      const [download] = await Promise.all([page.waitForEvent("download"), page.click("#capture-btn")]);
      return await retainDownload(page, download, label, expected);
    } catch (error) {
      console.error("PNG download failure state", JSON.stringify({ label, expected,
        observed: await page.evaluate(() => ({ hidden: document.hidden,
          capture: { ...document.getElementById("capture-status").dataset },
          message: document.getElementById("capture-status").textContent,
          disabled: document.getElementById("capture-btn").disabled,
          renderer: document.getElementById("renderer-status").textContent,
          identity: window.__rendererSim.frame().identity,
          serializer: document.getElementById("sim-canvas").toBlob.toString(),
          serializationCalls: window.__nativePngCalls,
          anchorClicks: window.__pngAnchorClicks,
          log: document.getElementById("log").textContent })), errors }));
      throw error;
    }
  };
  const context = await browser.newContext({ deviceScaleFactor: 1 });
  const errors = [];
  const page = await context.newPage();
  let downloadCount = 0;
  page.on("download", () => { downloadCount += 1; });
  page.on("pageerror", (error) => errors.push(error.message));
  await context.addInitScript(() => {
    window.__nativePngCalls = [];
    window.__pngAnchorClicks = [];
    const toBlob = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = function (callback, ...args) {
      if (this.id !== "sim-canvas") return toBlob.call(this, callback, ...args);
      const call = { startedAt: performance.now(), width: this.width, height: this.height };
      window.__nativePngCalls.push(call);
      return toBlob.call(this, (blob) => {
        call.deliveredAt = performance.now();
        call.type = blob?.type;
        callback(blob);
        call.returnedAt = performance.now();
      }, ...args);
    };
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () {
      const call = { filename: this.download, startedAt: performance.now(), userActivation: navigator.userActivation.isActive };
      window.__pngAnchorClicks.push(call);
      const result = click.call(this);
      call.returnedAt = performance.now();
      return result;
    };
    const presentation = { hold: false, pending: null, native: window.requestAnimationFrame.bind(window) };
    window.requestAnimationFrame = (callback) => {
      if (presentation.hold) {
        if (presentation.pending) throw new Error("More than one presentation callback retained");
        presentation.pending = callback;
        return 0;
      }
      return presentation.native(callback);
    };
    window.__presentationControl = presentation;
    if (typeof GPUAdapter === "undefined") throw new Error("Actual WebGPU is required for this lane");
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      window.__rendererAdapter = {
        vendor: this.info.vendor, architecture: this.info.architecture,
        device: this.info.device, description: this.info.description,
      };
      const device = await requestDevice.apply(this, args);
      window.__rendererDevice = device;
      return device;
    };
  });
  await page.goto(baseUrl);
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "canvas");
  await page.evaluate(async () => {
    const wasm = await import("/pkg/scriptbots_web.js");
    const frame = wasm.SimHandle.prototype.frame;
    wasm.SimHandle.prototype.frame = function () {
      window.__rendererSim = this;
      return frame.call(this);
    };
    const inspect = wasm.SimHandle.prototype.inspectBrain;
    window.__brainReadCount = 0;
    wasm.SimHandle.prototype.inspectBrain = function (uid) {
      window.__brainReadCount += 1;
      const detail = inspect.call(this, uid);
      window.__brainLastObservation = detail;
      return detail;
    };
  });
  await page.selectOption("#brain-preset", "mlp");
  await page.click("#reset-btn");
  await page.waitForFunction(() => window.__rendererSim?.brainPreset() === "mlp"
    && window.__rendererSim.frame().snapshot.tick > 0);
  if (await page.inputValue("#renderer") !== "canvas") throw new Error("Unmeasured WebGPU became the default renderer");
  await page.selectOption("#renderer", "webgpu");
  await page.waitForFunction(() => Number(document.getElementById("renderer-status").dataset.snapshotTick) > 0);
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  const selectedCreature = await page.evaluate(async () => {
    const { pickAgent } = await import("/inspector.js");
    const owner = window.__rendererSim;
    const frame = owner.frame();
    const first = frame.snapshot.agents[0];
    if (!first || typeof first.uid !== "string") throw new Error("Packaged owner must expose exact creature UIDs");
    const canvas = document.getElementById("sim-canvas");
    const bounds = canvas.getBoundingClientRect();
    const x = first.position[0] / frame.snapshot.world.width * bounds.width;
    const y = first.position[1] / frame.snapshot.world.height * bounds.height;
    const uid = pickAgent(frame.snapshot, x, y, { width: bounds.width, height: bounds.height,
      canvasWidth: canvas.width, canvasHeight: canvas.height });
    return { uid, x: bounds.left + x, y: bounds.top + y, before: JSON.stringify(owner.snapshot()) };
  });
  await page.mouse.click(selectedCreature.x, selectedCreature.y);
  await page.waitForFunction((uid) => document.getElementById("agent-inspector").dataset.state === "ready"
    && document.getElementById("agent-inspector").dataset.uid === uid, selectedCreature.uid);
  if (await page.locator("#inspector-signals tr").count() !== 34) throw new Error("Inspector omitted canonical sensor/actuator rows");
  await page.fill("#inspector-uid", "18446744073709551615");
  await page.click("#inspector-refresh");
  await page.waitForFunction(() => document.getElementById("agent-inspector").dataset.state === "ready");
  if (await page.inputValue("#inspector-uid") !== "18446744073709551615") throw new Error("Inspector refresh overwrote an edited UID");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== selectedCreature.before) {
    throw new Error("Creature picking or inspection changed the paused scientific snapshot");
  }
  if (await page.evaluate(() => window.__brainReadCount) !== 0) throw new Error("Closed brain panel performed an unsolicited evaluator read");
  await page.click("#brain-inspector > summary");
  await page.waitForFunction(() => document.getElementById("brain-inspector").dataset.state === "ready");
  const activityObservation = await page.evaluate(async () => {
    const { brainActivityColor } = await import("/inspector.js");
    const detail = window.__brainLastObservation;
    const layer = detail.activations.layers[0];
    if (!layer?.values.length || !detail.activations.connections.length) throw new Error("Real MLP inspection omitted activity or retained weights");
    if (detail.uid !== document.getElementById("agent-inspector").dataset.uid) throw new Error("Brain panel changed selected stable UID");
    const canvas = document.getElementById("brain-heatmap");
    const pixel = [...canvas.getContext("2d").getImageData(4, 4, 1, 1).data].slice(0, 3);
    const expected = brainActivityColor(layer.values[0]);
    if (pixel.some((value, index) => value !== expected[index])) throw new Error(`Brain heatmap differs from actual owner value: ${JSON.stringify({ pixel, expected })}`);
    const first = detail.activations.connections[0];
    const cells = [...document.querySelector("#brain-edges tr").children].map((cell) => cell.textContent);
    if (JSON.stringify(cells) !== JSON.stringify([String(first.from), String(first.to), String(first.weight)])) throw new Error("Brain table did not expose the owner's exact retained connection");
    return { uid: detail.uid, source: detail.source, values: detail.build.retained_values,
      edges: detail.build.retained_edges, clipped: detail.build.truncated, pixel, expected, reads: window.__brainReadCount };
  });
  await page.fill("#brain-node", "1");
  await page.selectOption("#brain-output", "6");
  if (activityObservation.edges > 32) {
    await page.click("#brain-edge-next");
    if (!(await page.textContent("#brain-edge-page")).includes("33–")) throw new Error("Brain connection paging did not advance");
    await page.click("#brain-edge-prev");
  }
  if (await page.evaluate(() => window.__brainReadCount) !== activityObservation.reads) throw new Error("Pure brain view navigation issued new owner reads");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== selectedCreature.before) throw new Error("Brain inspection or view navigation advanced paused science");
  await page.click("#brain-inspector > summary");
  await page.waitForFunction(() => document.getElementById("brain-inspector").dataset.state === "inactive");
  console.log(JSON.stringify({ schema: "scriptbots.browser-brain-observation.v1", ...activityObservation }));
  await page.click("#inspector-clear");
  await page.waitForFunction(() => document.getElementById("agent-inspector").dataset.state === "empty");

  const screenshotControl = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.id = "screenshot-control";
    canvas.width = 64;
    canvas.height = 64;
    canvas.style.cssText = "position:fixed;top:0;right:0;z-index:1;";
    canvas.style.width = `${canvas.width}px`;
    canvas.style.height = `${canvas.height}px`;
    canvas.style.backgroundColor = getComputedStyle(document.documentElement).backgroundColor;
    canvas.style.backgroundImage = getComputedStyle(document.getElementById("sim-container")).backgroundImage;
    canvas.getContext("2d");
    document.body.append(canvas);
    return { width: canvas.width, height: canvas.height, marker: { x: 16, y: 16, width: 1, height: 1 } };
  });
  const transparentBlank = await inspectScreenshot(page, await page.locator("#screenshot-control").screenshot());
  await page.evaluate(async () => {
    const { CanvasRenderer } = await import("/renderers/canvas.js");
    new CanvasRenderer(document.getElementById("screenshot-control"))
      .render({ world: { width: 64, height: 64 }, agents: [] });
  });
  const emptyFrame = await inspectScreenshot(page, await page.locator("#screenshot-control").screenshot());
  await page.evaluate((marker) => {
    const ctx = document.getElementById("screenshot-control").getContext("2d");
    ctx.fillStyle = "#ff0000";
    ctx.fillRect(marker.x, marker.y, marker.width, marker.height);
  }, screenshotControl.marker);
  const knownMarker = await inspectScreenshot(page, await page.locator("#screenshot-control").screenshot());
  const markerArea = screenshotControl.marker.width * screenshotControl.marker.height;
  if (transparentBlank.brightPixels !== 0 || emptyFrame.brightPixels !== 0
      || knownMarker.brightPixels !== markerArea || knownMarker.width !== screenshotControl.width
      || knownMarker.height !== screenshotControl.height) {
    throw new Error(`Invalid screenshot blank guard: ${JSON.stringify({ transparentBlank, emptyFrame, knownMarker })}`);
  }
  await page.evaluate(() => document.getElementById("screenshot-control").remove());
  // Known render inputs exercise the actual production modules and real GPU;
  // they are geometry fixtures, not simulation or hardware-qualification proof.
  const geometry = await page.evaluate(async () => {
    const { WebGpuRenderer } = await import("/renderers/webgpu.js");
    const { CanvasRenderer } = await import("/renderers/canvas.js");
    const results = {};
    for (const backend of ["canvas", "webgpu"]) {
      const canvas = document.createElement("canvas");
      canvas.width = 1280;
      canvas.height = 720;
      const renderer = backend === "webgpu" ? await WebGpuRenderer.create(canvas) : new CanvasRenderer(canvas);
      const snapshot = {
        tick: 0, world: { width: 2560, height: 1440 },
        agents: [
          { uid: "18446744073709551615", position: [640, 360], health: 1, color: [0.2, 0.8, 0.2], boost: true },
          { uid: "9007199254740993", position: [1280, 720], health: 1, color: [0.9, 0.1, 0.1], boost: false },
        ],
      };
      let capturedPixels = null;
      const read = async (input, points, presentation) => {
        if (input) renderer.render(input, presentation);
        const pendingPng = capturedPixels === null && input
          ? new Promise((resolve) => canvas.toBlob(resolve, "image/png")) : null;
        if (renderer.device) await renderer.device.queue.onSubmittedWorkDone();
        const copy = document.createElement("canvas");
        copy.width = canvas.width;
        copy.height = canvas.height;
        const ctx = copy.getContext("2d");
        ctx.drawImage(canvas, 0, 0);
        const pixels = points.map(([x, y]) => Array.from(ctx.getImageData(x, y, 1, 1).data));
        if (pendingPng) {
          const png = await pendingPng;
          if (!png || png.type !== "image/png") throw new Error(`${backend} did not serialize a PNG`);
          const bitmap = await createImageBitmap(png);
          try {
            ctx.clearRect(0, 0, copy.width, copy.height);
            ctx.drawImage(bitmap, 0, 0);
            capturedPixels = points.map(([x, y]) => Array.from(ctx.getImageData(x, y, 1, 1).data));
            if (JSON.stringify(capturedPixels) !== JSON.stringify(pixels)) {
              throw new Error(`${backend} PNG differs from the submitted geometry: ${JSON.stringify({ capturedPixels, pixels })}`);
            }
          } finally {
            bitmap.close();
          }
        }
        return pixels;
      };
      try {
        const pixels = await read(snapshot, [[320, 180], [640, 360], [644, 364], [325, 180]]);
        const [green, red, corner, ring] = pixels;
        if (green[1] <= green[0] + 70 || red[0] <= red[1] + 70
            || corner[0] > 15 || corner[1] > 22 || corner[2] > 38
            || ring[2] <= ring[0] + 70) {
          throw new Error(`${backend} failed world scaling, circular body or boost ring: ${JSON.stringify(pixels)}`);
        }
        const selected = await read(snapshot, [[328, 180], [648, 360]], { selectedUid: "18446744073709551615" });
        const selectedOther = await read(snapshot, [[328, 180], [648, 360]], { selectedUid: "9007199254740993" });
        const unselected = await read(snapshot, [[328, 180], [648, 360]], { selectedUid: null });
        const gold = (pixel) => pixel[0] > 180 && pixel[1] > 120 && pixel[2] < 80;
        if (!gold(selected[0]) || gold(selected[1]) || gold(selectedOther[0]) || !gold(selectedOther[1])
            || unselected.some(gold)) {
          throw new Error(`${backend} selected UID highlight was stale or rounded: ${JSON.stringify({ selected, selectedOther, unselected })}`);
        }
        const overlap = { ...snapshot, agents: snapshot.agents.map((agent) => ({ ...agent, position: [640, 360] })) };
        const [top] = await read(overlap, [[320, 180]], { selectedUid: overlap.agents[0].uid });
        const [ordinary] = await read(overlap, [[320, 180]]);
        if (top[1] < top[0] + 70 || ordinary[0] < ordinary[1] + 70) {
          throw new Error(`${backend} lost the inspected subject under a coincident creature: ${JSON.stringify({ top, ordinary })}`);
        }
        // Zoom four projects ten world units into twenty pixels. The first
        // two probes lie inside the health glyph, the last two beyond its rim.
        const poseView = { view: { centerX: 0.5, centerY: 0.5, zoom: 4 } };
        const posePoints = [[647, 360], [640, 367], [662, 360], [640, 382]];
        const posePixels = async (heading, spikeLength) => {
          const creature = { ...snapshot.agents[1], heading, spikeLength };
          return read({ ...snapshot, agents: [creature] }, posePoints, poseView);
        };
        const bright = (samples) => samples.map(([r, g, b]) => r > 200 && g > 190 && b > 160);
        const poses = [
          bright(await posePixels(0, 0)),
          bright(await posePixels(0, 10)),
          bright(await posePixels(Math.PI / 2, 10)),
        ];
        if (JSON.stringify(poses) !== JSON.stringify([[true, false, false, false],
          [true, false, true, false], [false, true, false, true]])) {
          throw new Error(`${backend} heading or measured spike differs from projected pose: ${JSON.stringify(poses)}`);
        }
        const empty = await read({ ...snapshot, agents: [] }, [[320, 180]]);
        if (empty[0][0] > 15 || empty[0][1] > 22 || empty[0][2] > 38 || empty[0][3] !== 255) {
          throw new Error(`${backend} did not clear an empty frame: ${empty}`);
        }
        // Grow beyond both the initial256-agent and subsequent512-agent buffers.
        await read({ ...snapshot, agents: Array(513).fill(snapshot.agents[0]) }, [[320, 180]]);
        canvas.width = 512;
        canvas.height = 256;
        const resized = await read(snapshot, [[128, 64], [256, 128]]);
        if (resized[0][1] <= resized[0][0] + 70 || resized[1][0] <= resized[1][1] + 70) {
          throw new Error(`${backend} did not rescale after resize: ${resized}`);
        }
        const environment = {
          width: 2, height: 2, sourceWidth: 2, sourceHeight: 2, cellSize: 40,
          terrainRevision: "1", foodRevision: "1", hydrologyRevision: "1", foodMax: 0.5,
          hydrologyEnabled: true,
          cells: [
            { terrain: "Grass", elevation: 0, food: 0, waterDepth: 0 },
            { terrain: "Sand", elevation: 1, food: 0.5, waterDepth: 0 },
            { terrain: "DeepWater", elevation: 0, food: 0.25, waterDepth: 0.15 },
            { terrain: "Rock", elevation: 0.5, food: 0, waterDepth: 1 },
          ],
        };
        const emptyWorld = { ...snapshot, world: { width: 80, height: 80 }, agents: [] };
        const observation = { environment, identity: { sessionId: "100" }, layer: "food" };
        const centers = [[128, 64], [384, 64], [128, 192], [384, 192]];
        const foodCells = await read(emptyWorld, centers, observation);
        const close = (actual, expected) => actual.every((value, index) => Math.abs(value - expected[index]) <= 1);
        if (!close(foodCells[0], [18, 27, 37, 255]) || !close(foodCells[1], [120, 180, 48, 255])) {
          throw new Error(`${backend} lost food cells in an empty world: ${JSON.stringify(foodCells)}`);
        }
        const sameRaster = renderer.environment.current;
        await read(emptyWorld, centers, observation);
        if (renderer.environment.current !== sameRaster) throw new Error(`${backend} rebuilt unchanged environment`);
        const waterCells = await read(emptyWorld, centers, { ...observation, layer: "water" });
        if (!close(waterCells[2], [29, 80, 116, 255])) {
          throw new Error(`${backend} lost actual water depth: ${JSON.stringify(waterCells)}`);
        }
        const depleted = { ...environment, foodRevision: "2",
          cells: environment.cells.map((cell) => ({ ...cell, food: 0 })) };
        const changedCells = await read(emptyWorld, centers, { ...observation, environment: depleted });
        if (!close(changedCells[1], [18, 27, 37, 255])) throw new Error(`${backend} retained stale food`);
        const sessionCells = await read(emptyWorld, centers, { ...observation, identity: { sessionId: "101" } });
        if (!close(sessionCells[1], [120, 180, 48, 255])) throw new Error(`${backend} reused another session's grid`);
        const replacementCells = await read(emptyWorld, centers, {
          ...observation, identity: { sessionId: "101" }, generation: 1,
          environment: { ...environment, cells: depleted.cells },
        });
        if (!close(replacementCells[1], [18, 27, 37, 255])) {
          throw new Error(`${backend} reused a replaced same-seed owner's grid`);
        }
        const absentCells = await read(emptyWorld, centers);
        if (absentCells.some((cell) => cell[0] > 15 || cell[1] > 22 || cell[2] > 38)) {
          throw new Error(`${backend} displayed stale environment when layers were absent`);
        }
        let capacityError = null;
        if (renderer.device) {
          try { renderer.ensureAgentCapacity(Number.MAX_SAFE_INTEGER); }
          catch (error) { capacityError = String(error); }
          if (!capacityError?.includes("exceeds WebGPU capacity")) throw new Error("Missing host capacity refusal");
        }
        let admission = null;
        if (renderer.device) {
          admission = [];
          const queue = renderer.device.queue;
          const workDone = queue.onSubmittedWorkDone.bind(queue);
          const submit = queue.submit.bind(queue);
          const writeBuffer = queue.writeBuffer.bind(queue);
          let submissions = 0;
          let writes = 0;
          let heldCompletion;
          let release;
          queue.submit = (...args) => { submissions += 1; return submit(...args); };
          queue.writeBuffer = (...args) => { writes += 1; return writeBuffer(...args); };
          try {
            for (const initial of [snapshot, { ...snapshot, agents: [] }]) {
              submissions = 0;
              writes = 0;
              release = null;
              queue.onSubmittedWorkDone = () => {
                const actual = workDone();
                heldCompletion = new Promise((resolve, reject) => {
                  release = () => actual.then(resolve, reject);
                });
                return heldCompletion;
              };
              const first = renderer.render(initial);
              const firstWrites = writes;
              const refused = Array.from({ length: 100 }, () => renderer.render({ ...snapshot, agents: [] }));
              const blockedSubmissions = submissions;
              const blockedWrites = writes;
              if (first !== true || !refused.every((value) => value === false)
                  || submissions !== 1 || writes !== firstWrites || !release) {
                throw new Error(`Unbounded GPU admission: ${JSON.stringify({ first, refused, submissions, writes, firstWrites })}`);
              }
              queue.onSubmittedWorkDone = workDone;
              release();
              await heldCompletion;
              const newest = { ...snapshot, agents: [snapshot.agents[1]] };
              const admitted = renderer.render(newest);
              await workDone();
              if (admitted !== true || submissions !== 2) throw new Error("GPU admission did not resume after completion");
              const newestPixels = await read(null, [[128, 64], [256, 128]]);
              if (submissions !== 2 || newestPixels[0][0] > 15 || newestPixels[0][1] > 22 || newestPixels[0][2] > 38
                  || newestPixels[1][0] <= newestPixels[1][1] + 70) {
                throw new Error(`GPU resumed with stale input: ${JSON.stringify(newestPixels)}`);
              }
              const observed = [first, ...refused];
              admission.push({ initialAgents: initial.agents.length, attempts: observed.length,
                refused: observed.filter((value) => value === false).length,
                admitted: observed.filter((value) => value === true).length,
                blockedSubmissions, blockedWrites, newestPixels });
            }
          } finally {
            queue.onSubmittedWorkDone = workDone;
            queue.submit = submit;
            queue.writeBuffer = writeBuffer;
          }
        }
        results[backend] = { pixels, capturedPixels, empty, resized, selected, selectedOther, unselected, poses, growthAgents: 513, capacityError, admission,
          environment: { foodCells, waterCells, changedCells, sessionCells, replacementCells, absentCells } };
      } finally {
        renderer.destroy();
      }
    }
    return results;
  });
  console.log(JSON.stringify({ schema: "scriptbots.browser-frame-admission-geometry.v1", observation: geometry }));
  await page.waitForFunction(() => document.getElementById("renderer-status")?.dataset.renderer === "webgpu");
  const aspect = await page.evaluate(() => {
    const canvas = document.getElementById("sim-canvas");
    const bounds = canvas.getBoundingClientRect();
    return { displayed: bounds.width / bounds.height, intrinsic: canvas.width / canvas.height };
  });
  if (Math.abs(aspect.displayed - aspect.intrinsic) > 0.01) throw new Error(`Canvas CSS stretches the world: ${JSON.stringify(aspect)}`);
  await page.evaluate(async () => {
    const wasm = await import("/pkg/scriptbots_web.js");
    const { CanvasRenderer } = await import("/renderers/canvas.js");
    const render = CanvasRenderer.prototype.render;
    window.__canvasRenderCalls = 0;
    CanvasRenderer.prototype.render = function (snapshot, presentation) {
      if (this.canvas.id === "sim-canvas") window.__canvasRenderCalls += 1;
      return render.call(this, snapshot, presentation);
    };
    const frame = wasm.SimHandle.prototype.frame;
    wasm.SimHandle.prototype.frame = function () {
      window.__rendererSim = this;
      return frame.call(this);
    };
    const drive = wasm.SimHandle.prototype.drive;
    wasm.SimHandle.prototype.drive = function (now) {
      const receipt = drive.call(this, now);
      window.__lastRendererDrive = { now, receipt };
      return receipt;
    };
    const setSpeed = wasm.SimHandle.prototype.setSpeed;
    wasm.SimHandle.prototype.setSpeed = function (value) {
      const receipt = setSpeed.call(this, value);
      window.__lastRendererSpeed = { value, receipt };
      return receipt;
    };
    window.__captureUrls = new Set();
    const create = URL.createObjectURL.bind(URL);
    const revoke = URL.revokeObjectURL.bind(URL);
    URL.createObjectURL = (blob) => {
      const url = create(blob);
      window.__captureUrls.add(url);
      return url;
    };
    URL.revokeObjectURL = (url) => {
      window.__captureUrls.delete(url);
      return revoke(url);
    };
  });
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await page.waitForFunction(() => !!document.getElementById("renderer-status").dataset.snapshotTick);
  const pausedTick = await page.getAttribute("#renderer-status", "data-snapshot-tick");
  const snapshotBefore = await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot()));
  if (String(JSON.parse(snapshotBefore).tick) !== pausedTick) throw new Error("Renderer snapshot tick differs from live host");
  await page.selectOption("#renderer", "canvas");
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "canvas"
    && !!document.getElementById("renderer-status").dataset.snapshotTick);
  await page.evaluate(() => { window.__presentationControl.hold = true; });
  await page.waitForFunction(() => !!window.__presentationControl.pending, undefined, { polling: 50 });
  const pausedPaints = await page.evaluate(() => {
    const presentation = window.__presentationControl;
    const invoke = () => {
      const callback = presentation.pending;
      presentation.pending = null;
      callback(performance.now());
    };
    const before = window.__canvasRenderCalls;
    const snapshot = JSON.stringify(window.__rendererSim.snapshot());
    const repetitions = 120;
    const canvas = document.getElementById("sim-canvas");
    const width = canvas.width;
    for (let index = 0; index < repetitions; index += 1) invoke();
    const afterUnchanged = window.__canvasRenderCalls;
    canvas.width = width + 1;
    invoke();
    const afterResize = window.__canvasRenderCalls;
    canvas.width = width;
    invoke();
    const afterRestore = window.__canvasRenderCalls;
    presentation.hold = false;
    const next = presentation.pending;
    presentation.pending = null;
    presentation.native(next);
    return { repetitions, unchangedCalls: afterUnchanged - before,
      resizeCalls: afterResize - afterUnchanged, restoreCalls: afterRestore - afterResize,
      unchangedState: snapshot === JSON.stringify(window.__rendererSim.snapshot()) };
  });
  if (pausedPaints.unchangedCalls !== 0 || pausedPaints.resizeCalls !== 1 || pausedPaints.restoreCalls !== 1
      || !pausedPaints.unchangedState) throw new Error(`Paused publication was repainted or resize ignored: ${JSON.stringify(pausedPaints)}`);
  const observedEnvironment = await page.evaluate(() => {
    const first = window.__rendererSim.frame();
    const second = window.__rendererSim.frame();
    const environment = first.environment;
    if (!environment || environment !== second.environment
        || environment.width !== Math.min(environment.sourceWidth, 128)
        || environment.height !== Math.min(environment.sourceHeight, 128)
        || environment.cells.length !== environment.width * environment.height
        || environment.sourceWidth * environment.cellSize !== first.snapshot.world.width
        || environment.sourceHeight * environment.cellSize !== first.snapshot.world.height) {
      throw new Error("Local frames lost their coherent bounded environment or reused-object cache");
    }
    if (!Object.isFrozen(environment) || !Object.isFrozen(environment.cells)
        || !Object.isFrozen(environment.cells[0])) {
      throw new Error("Shared environment objects must be immutable");
    }
    const originalFood = environment.cells[0].food;
    try { environment.cells[0].food = originalFood + 1; } catch {}
    if (window.__rendererSim.frame().environment.cells[0].food !== originalFood) {
      throw new Error("A caller poisoned the environment reused by a later frame");
    }
    return {
      sourceWidth: environment.sourceWidth, sourceHeight: environment.sourceHeight,
      width: environment.width, height: environment.height, cells: environment.cells.length,
      shared: true, immutable: true,
    };
  });
  await page.selectOption("#environment-layer", "food");
  await page.waitForFunction(() => document.getElementById("environment-status").dataset.layer === "food");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== snapshotBefore) {
    throw new Error("Changing the displayed environment layer changed the scientific snapshot");
  }
  await page.selectOption("#environment-layer", "combined");
  await page.waitForFunction(() => document.getElementById("environment-status").dataset.layer === "combined");
  await page.locator("#sim-canvas").screenshot({ path: path.join(proof, "main-canvas.png") });
  exports.canvas = await saveFrame(page, "canvas");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== snapshotBefore) throw new Error("Canvas switch changed exported snapshot");
  await page.selectOption("#renderer", "webgpu");
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "webgpu"
    && !!document.getElementById("renderer-status").dataset.snapshotTick);
  const beforeScreenshot = await page.locator("#sim-canvas").boundingBox();
  let gpuPng;
  try {
    gpuPng = await page.locator("#sim-canvas").screenshot({ path: path.join(proof, "main-webgpu.png") });
  } catch (error) {
    console.error("WebGPU screenshot failure state", JSON.stringify({ beforeScreenshot,
      afterScreenshot: await page.locator("#sim-canvas").boundingBox(),
      page: await page.evaluate(() => ({ hidden: document.hidden, status: document.getElementById("renderer-status").textContent,
        tick: window.__rendererSim.snapshot().tick, log: document.getElementById("log").textContent })), errors }));
    throw error;
  }
  const gpuCanvasCopyPixels = await paintedPixels(page);
  const gpuScreenshot = await inspectScreenshot(page, gpuPng);
  if (gpuScreenshot.brightPixels <= 0) throw new Error("Selected WebGPU screenshot has no bright agent pixels");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== snapshotBefore) throw new Error("GPU switch changed exported snapshot");
  const adapter = await page.evaluate(() => window.__rendererAdapter);
  exports.webgpu = await saveFrame(page, "webgpu");
  await page.evaluate(async () => {
    const device = window.__rendererDevice;
    device.destroy();
    await device.lost;
  });
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "canvas"
    && document.getElementById("renderer-status").textContent.includes("device lost")
    && !!document.getElementById("renderer-status").dataset.snapshotTick);
  await page.locator("#sim-canvas").screenshot({ path: path.join(proof, "main-device-lost.png") });
  const lostPaintedPixels = await paintedPixels(page);
  if (lostPaintedPixels <= 0) throw new Error("Device loss fallback painted no agents");
  if (await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== snapshotBefore) throw new Error("Device loss changed exported snapshot");

  // Acknowledge real GPU work only after the app has advanced science. This
  // controls delivery of completion, not whether the submitted work executes.
  await page.selectOption("#renderer", "canvas");
  await page.selectOption("#renderer", "webgpu");
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "webgpu"
    && !!document.getElementById("renderer-status").dataset.snapshotTick);
  await page.evaluate(() => {
    const queue = window.__rendererDevice.queue;
    const done = queue.onSubmittedWorkDone.bind(queue);
    const submit = queue.submit.bind(queue);
    const hold = { submissions: 0, release: null, completion: null };
    hold.restore = () => { queue.onSubmittedWorkDone = done; queue.submit = submit; };
    queue.submit = (...args) => { hold.submissions += 1; return submit(...args); };
    queue.onSubmittedWorkDone = () => {
      const actual = done();
      hold.completion = new Promise((resolve, reject) => { hold.release = () => actual.then(resolve, reject); });
      return hold.completion;
    };
    window.__frameHold = hold;
    const speed = document.getElementById("steps-per-frame");
    speed.value = "1";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.waitForFunction(() => !!window.__frameHold.release, undefined, { polling: 50 });
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
    window.__presentationControl.hold = true;
  });
  await page.waitForFunction(() => !!window.__presentationControl.pending, undefined, { polling: 50 });
  const beforeHold = await page.evaluate(() => ({
    tick: window.__rendererSim.snapshot().tick,
    submittedTick: Number(document.getElementById("renderer-status").dataset.snapshotTick),
  }));
  const beforeHeldDownloads = downloadCount;
  await page.evaluate(() => {
    const button = document.getElementById("capture-btn");
    button.click();
    button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    if (!button.disabled || document.getElementById("capture-status").dataset.state !== "waiting") {
      throw new Error("PNG request was not bounded while GPU admission was held");
    }
  });
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "2";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  try {
    await page.waitForFunction((tick) => window.__rendererSim.snapshot().tick > tick + 2, beforeHold.tick, { polling: 50 });
  } catch (error) {
    console.error("Independent clock failure state", JSON.stringify({ beforeHold,
      observed: await page.evaluate(() => ({ hidden: document.hidden, tick: window.__rendererSim.snapshot().tick,
        population: window.__rendererSim.snapshot().agents.length, drive: window.__lastRendererDrive,
        speed: window.__lastRendererSpeed, status: document.getElementById("renderer-status").textContent,
        log: document.getElementById("log").textContent })), errors }));
    throw error;
  }
  const duringHold = await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
    const beforePresentation = JSON.stringify(window.__rendererSim.snapshot());
    const presentation = window.__presentationControl;
    const callback = presentation.pending;
    presentation.pending = null;
    callback(performance.now());
    if (JSON.stringify(window.__rendererSim.snapshot()) !== beforePresentation) throw new Error("Presentation changed exported state");
    return { tick: window.__rendererSim.snapshot().tick,
      submittedTick: Number(document.getElementById("renderer-status").dataset.snapshotTick),
      submissions: window.__frameHold.submissions };
  });
  if (duringHold.tick <= beforeHold.tick || duringHold.submittedTick !== beforeHold.submittedTick
      || duringHold.submissions !== 1 || downloadCount !== beforeHeldDownloads
      || await page.getAttribute("#capture-status", "data-state") !== "waiting") {
    throw new Error(`GPU backlog or false snapshot stamp: ${JSON.stringify({ beforeHold, duringHold })}`);
  }
  const heldIdentity = await page.evaluate(() => window.__rendererSim.frame().identity);
  const heldDownload = page.waitForEvent("download");
  await page.evaluate(async () => {
    const hold = window.__frameHold;
    hold.restore();
    hold.release();
    await hold.completion;
    const presentation = window.__presentationControl;
    const callback = presentation.pending;
    presentation.pending = null;
    callback(performance.now());
    presentation.hold = false;
    const next = presentation.pending;
    presentation.pending = null;
    presentation.native(next);
  });
  await page.waitForFunction((tick) => Number(document.getElementById("renderer-status").dataset.snapshotTick) === tick, duringHold.tick);
  const afterHold = Number(await page.getAttribute("#renderer-status", "data-snapshot-tick"));
  exports.afterHeldAdmission = await retainDownload(page, await heldDownload, "after-held-admission", heldIdentity);
  const completionSnapshot = await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot()));
  await page.evaluate(() => {
    window.__rendererDevice.queue.onSubmittedWorkDone = () => Promise.reject(new Error("intentional completion acknowledgement refusal"));
    document.getElementById("sim-canvas").width += 1;
  });
  await page.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "canvas"
    && document.getElementById("renderer-status").textContent.includes("intentional completion acknowledgement refusal")
    && !!document.getElementById("renderer-status").dataset.snapshotTick);
  await page.evaluate(() => { document.getElementById("sim-canvas").width -= 1; });
  const rejectedCompletionPixels = await paintedPixels(page);
  if (rejectedCompletionPixels <= 0 || await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== completionSnapshot) {
    throw new Error("Injected completion rejection failed to retain a painted, unchanged paused snapshot");
  }
  // Hold delivery of a real serialization callback, not its pixel production.
  const holdSerialization = () => page.evaluate(() => {
    const canvas = document.getElementById("sim-canvas");
    const original = canvas.toBlob;
    window.__releasePng = null;
    window.__restorePng = () => { canvas.toBlob = original; };
    canvas.toBlob = function (callback, type) {
      return original.call(this, (blob) => { window.__releasePng = () => callback(blob); }, type);
    };
  });
  const beforeEncoding = await page.evaluate(() => window.__rendererSim.frame().identity);
  await holdSerialization();
  await page.click("#capture-btn");
  await page.waitForFunction(() => !!window.__releasePng);
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "2";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.waitForFunction((tick) => window.__rendererSim.snapshot().tick > tick + 2, Number(beforeEncoding.tick), { polling: 50 });
  await page.evaluate(() => {
    const speed = document.getElementById("steps-per-frame");
    speed.value = "0";
    speed.dispatchEvent(new Event("input", { bubbles: true }));
  });
  const afterEncoding = await page.evaluate(() => window.__rendererSim.frame().identity);
  const movedDownload = page.waitForEvent("download");
  await page.evaluate(() => { window.__restorePng(); window.__releasePng(); });
  exports.whileScienceMoves = await retainDownload(page, await movedDownload, "while-science-moves", beforeEncoding);
  exports.whileScienceMoves.laterIdentity = afterEncoding;
  if (beforeEncoding.tick === afterEncoding.tick || beforeEncoding.publicationRevision === afterEncoding.publicationRevision) {
    throw new Error("PNG callback test did not observe a later science publication");
  }
  const captureFailuresSnapshot = await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot()));
  const captureFailures = {};
  for (const mode of ["null", "throw", "identity"]) {
    const before = downloadCount;
    await page.evaluate(async (mode) => {
      const canvas = document.getElementById("sim-canvas");
      const wasm = await import("/pkg/scriptbots_web.js");
      const originalBlob = canvas.toBlob;
      const originalFrame = wasm.SimHandle.prototype.frame;
      window.__restoreCaptureFault = () => {
        canvas.toBlob = originalBlob;
        wasm.SimHandle.prototype.frame = originalFrame;
      };
      if (mode === "null") canvas.toBlob = (callback) => callback(null);
      if (mode === "throw") canvas.toBlob = () => { throw new DOMException("intentional PNG serialization refusal", "SecurityError"); };
      if (mode === "identity") wasm.SimHandle.prototype.frame = function () {
        const frame = originalFrame.call(this);
        frame.identity.tick = String(frame.snapshot.tick + 1);
        return frame;
      };
    }, mode);
    await page.click("#capture-btn");
    await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "error");
    const failure = await page.textContent("#capture-status");
    await page.evaluate(() => window.__restoreCaptureFault());
    if (downloadCount !== before || await page.isDisabled("#capture-btn")
        || await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== captureFailuresSnapshot) {
      throw new Error(`PNG ${mode} refusal downloaded or changed paused science`);
    }
    captureFailures[mode] = { injected: true, failure, downloads: downloadCount - before };
  }

  await holdSerialization();
  await page.click("#capture-btn");
  await page.waitForFunction(() => !!window.__releasePng);
  const beforeResetDownloads = downloadCount;
  await page.evaluate(() => {
    window.__beforeResetSim = window.__rendererSim;
    document.getElementById("reset-btn").click();
  });
  await page.waitForFunction(() => window.__rendererSim !== window.__beforeResetSim);
  const resetSnapshot = await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot()));
  await page.evaluate(() => { window.__restorePng(); window.__releasePng(); });
  await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "error");
  captureFailures.resetDuringEncoding = { injectedCallbackHold: true, failure: await page.textContent("#capture-status") };
  if (downloadCount !== beforeResetDownloads
      || await page.evaluate(() => JSON.stringify(window.__rendererSim.snapshot())) !== resetSnapshot) {
    throw new Error("Old-world PNG completed after reset or changed the new paused world");
  }
  await holdSerialization();
  await page.click("#capture-btn");
  await page.waitForFunction(() => !!window.__releasePng);
  const beforeTimeoutDownloads = downloadCount;
  await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "error");
  captureFailures.timeout = { injectedCallbackHold: true, failure: await page.textContent("#capture-status") };
  if (!captureFailures.timeout.failure.includes("10 seconds") || downloadCount !== beforeTimeoutDownloads) {
    throw new Error("PNG serialization deadline did not refuse the held callback");
  }
  const indeterminateEncoder = await page.evaluate(() => {
    const callsBefore = window.__nativePngCalls.length;
    const button = document.getElementById("capture-btn");
    const disabled = button.disabled;
    button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    return { callsBefore, disabled };
  });
  await page.evaluate(() => new Promise(requestAnimationFrame));
  indeterminateEncoder.callsAfter = await page.evaluate(() => window.__nativePngCalls.length);
  if (!indeterminateEncoder.disabled || indeterminateEncoder.callsBefore !== indeterminateEncoder.callsAfter) {
    throw new Error(`Retry started another encoder before the prior callback returned: ${JSON.stringify(indeterminateEncoder)}`);
  }
  captureFailures.timeout.indeterminateEncoder = indeterminateEncoder;
  await page.evaluate(() => { window.__restorePng(); window.__releasePng(); });
  await page.waitForFunction(() => !document.getElementById("capture-btn").disabled);
  exports.afterTimeout = await saveFrame(page, "after-timeout");
  const afterTimeoutDownloads = downloadCount;
  await page.evaluate(() => window.__releasePng());
  if (downloadCount !== afterTimeoutDownloads
      || await page.getAttribute("#capture-status", "data-filename") !== exports.afterTimeout.filename) {
    throw new Error("Duplicate stale PNG callback replaced the successful retry");
  }
  captureFailures.timeout.duplicateCallbackInjected = true;
  const urlLifecycle = await page.evaluate(() => {
    const retained = window.__captureUrls.size;
    window.dispatchEvent(new PageTransitionEvent("pagehide"));
    return { retained, afterPagehideSignal: window.__captureUrls.size, control: "injected pagehide event" };
  });
  if (urlLifecycle.retained !== 1 || urlLifecycle.afterPagehideSignal !== 0) {
    throw new Error(`PNG object URLs are unbounded or not released: ${JSON.stringify(urlLifecycle)}`);
  }
  await context.close();
  const fallbacks = {};
  for (const failure of ["unavailable", "adapter-null", "requestDevice-rejected", "requestDevice-pending"]) {
    const fallbackContext = await browser.newContext();
    const fallbackPage = await fallbackContext.newPage();
    fallbackPage.on("pageerror", (error) => errors.push(error.message));
    await fallbackContext.addInitScript((mode) => {
      if (mode === "unavailable") Object.defineProperty(navigator, "gpu", { value: undefined });
      else if (mode === "adapter-null") Object.defineProperty(navigator, "gpu", { value: { requestAdapter: async () => null } });
      else if (mode === "requestDevice-pending") GPUAdapter.prototype.requestDevice = () => new Promise(() => {});
      else GPUAdapter.prototype.requestDevice = async () => { throw new Error("intentional device creation refusal"); };
    }, failure);
    await fallbackPage.goto(baseUrl);
    await fallbackPage.selectOption("#renderer", "webgpu");
    await fallbackPage.waitForFunction(() => document.getElementById("renderer-status").dataset.renderer === "canvas"
      && Number(document.getElementById("renderer-status").dataset.snapshotTick) > 0);
    const status = await fallbackPage.textContent("#renderer-status");
    const expected = { unavailable: "not supported", "adapter-null": "Unable to acquire GPU adapter",
      "requestDevice-rejected": "intentional device creation refusal", "requestDevice-pending": "starting WebGPU" }[failure];
    if (!status.includes(expected)) throw new Error(`Fallback hid its cause: ${status}`);
    const painting = await paintedPixels(fallbackPage);
    if (painting <= 0) throw new Error(`Fallback had no painted agents: ${failure}`);
    fallbacks[failure] = { status, paintedPixels: painting };
    await fallbackPage.locator("#sim-canvas").screenshot({ path: path.join(proof, `${failure}.png`) });
    await fallbackContext.close();
  }
  if (errors.length !== 0) throw new Error(`Renderer page errors: ${JSON.stringify(errors)}`);
  const result = { schema: "scriptbots.browser-renderers.v2", status: "pass", browser: browser.version(), adapter,
    geometry, aspect, pausedTick, pausedPaints, observedEnvironment, exportedSnapshotSha256: createHash("sha256").update(snapshotBefore).digest("hex"),
    backpressure: { beforeHold, duringHold, afterHold,
      presentationControl: "one producer callback retained and invoked explicitly; real independent timer" },
    injectedCompletionRejection: { paintedPixels: rejectedCompletionPixels,
      exportedSnapshotSha256: createHash("sha256").update(completionSnapshot).digest("hex") },
    exports, captureFailures, urlLifecycle, screenshotControls: { transparentBlank, emptyFrame, knownMarker }, gpuCanvasCopyPixels, gpuScreenshot,
    lostPaintedPixels, deviceLoss: "actual GPUDevice.destroy, followed by Canvas painting", fallbacks, errors, proof };
  console.log(JSON.stringify(result));
  return true;
}

async function runRemoteReloadRecovery(context, baseUrl, endpoint, request, until, observation) {
  // A separate real page preserves the original journey's frozen local owner.
  // This observer is installed before app startup on every navigation so an
  // automatic reconnect cannot escape observation during a reload.
  const page = await context.newPage();
  const errors = [];
  Object.assign(observation, { status: "running", errors });
  page.on("pageerror", (error) => errors.push(error.message));
  const slot = "scriptbots.remote-command-recovery.v1";
  const url = endpoint.replace("http:", "ws:") + "/api/ws/stream";
  const observeStatus = (before, after) => {
    for (const field of ["tick", "scientific_revision", "config_revision", "paused", "last_applied_command", "command_queue_depth"]) {
      if (before[field] !== after[field]) throw new Error(`Reload recovery changed native ${field}`);
    }
  };
  try {
    await page.addInitScript((slot) => {
      const wire = window.__reloadRemoteWire = { sent: [], replies: [], dropped: [], sockets: 0,
        beforeSend: [], dropNextStep: false, dropRequest: null };
      const NativeSocket = WebSocket;
      window.WebSocket = class extends NativeSocket {
        constructor(...args) {
          super(...args);
          wire.sockets += 1;
          this.addEventListener("message", (event) => {
            if (typeof event.data !== "string") return;
            const reply = JSON.parse(event.data);
            wire.replies.push(reply);
            if (reply.type === "receipt" && reply.request_id === wire.dropRequest) {
              wire.dropped.push(reply);
              event.stopImmediatePropagation();
            }
          });
        }
        send(text) {
          const message = JSON.parse(text);
          wire.sent.push(message);
          if (["pause", "resume", "step", "speed"].includes(message.command)) {
            wire.beforeSend.push({ message, saved: sessionStorage.getItem(slot) });
          }
          if (message.command === "step" && wire.dropNextStep) {
            wire.dropNextStep = false;
            wire.dropRequest = message.request_id;
          }
          return super.send(text);
        }
      };
    }, slot);
    await page.goto(baseUrl);
    await page.waitForFunction(() => !document.getElementById("remote-connect").disabled);
    const beforeStep = await request("/api/status");
    if (!beforeStep.paused) throw new Error("Reload recovery requires the original native owner to remain paused");
    await page.fill("#remote-url", url);
    await page.click("#remote-connect");
    await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "connected"
      && document.getElementById("remote-owner-state").dataset.state === "healthy"
      && !document.getElementById("remote-step").disabled);
    const sessionId = await page.getAttribute("#remote-owner-state", "data-session-id");
    await page.evaluate(() => { window.__reloadRemoteWire.dropNextStep = true; });
    await page.click("#remote-step");
    const dropped = await until(() => page.evaluate(() => window.__reloadRemoteWire.dropped.at(-1)),
      (reply) => !!reply, "genuine lost Step receipt before reload");
    const originalReceipt = await until(() => request(`/api/control/status/${dropped.receipt.command_id}`),
      (receipt) => receipt.settled === true, "reload Step durable outcome");
    if (originalReceipt.application_state !== "applied" || originalReceipt.journal_state !== "durable"
        || !Number.isSafeInteger(originalReceipt.admission_sequence)) {
      throw new Error("Reload Step lacks independently observed durable admission evidence");
    }
    const afterStep = await request("/api/status");
    Object.assign(observation, { beforeStep, afterStep, originalReceipt });
    if (!afterStep.paused || afterStep.tick !== beforeStep.tick + 1
        || afterStep.scientific_revision !== beforeStep.scientific_revision + 1
        || afterStep.last_applied_command !== originalReceipt.command_id) {
      throw new Error("Lost-receipt reload Step did not apply exactly once before navigation");
    }
    const original = await page.evaluate((slot) => ({
      request: window.__reloadRemoteWire.sent.findLast((message) => message.command === "step"),
      beforeSend: window.__reloadRemoteWire.beforeSend,
      raw: sessionStorage.getItem(slot), receiptText: document.getElementById("remote-receipt").textContent,
    }), slot);
    const saved = JSON.parse(original.raw);
    observation.original = original;
    if (saved.url !== url || saved.commands.length !== 1 || saved.commands[0].requestId !== original.request.request_id
        || saved.commands[0].sessionId !== sessionId || saved.commands[0].command !== "step"
        || saved.commands[0].commandId !== null || original.beforeSend.length !== 1
        || original.beforeSend[0].saved !== original.raw
        || !original.receiptText.includes("awaiting the server's receipt")) {
      throw new Error("The lost Step's exact lookup reference was not saved before its real socket send");
    }
    const recoverAfterReload = async (raw, command, commandId) => {
      await page.reload();
      await page.waitForFunction(() => document.getElementById("remote-command-recovery-status").dataset.count === "1"
        && !document.getElementById("remote-command-recovery-connect").disabled
        && document.getElementById("metric-tick").textContent !== "–");
      const firstTick = await page.textContent("#metric-tick");
      await page.waitForFunction((tick) => document.getElementById("metric-tick").textContent !== tick, firstTick);
      const loaded = await page.evaluate((slot) => ({
        wire: window.__reloadRemoteWire, raw: sessionStorage.getItem(slot),
        recovery: { ...document.getElementById("remote-command-recovery-status").dataset },
        lookupDisabled: document.getElementById("remote-retry").disabled,
        receipt: document.getElementById("remote-receipt").textContent,
      }), slot);
      if (loaded.wire.sockets !== 0 || loaded.wire.sent.length !== 0 || loaded.wire.replies.length !== 0
          || loaded.raw !== raw || !loaded.lookupDisabled || loaded.receipt !== ""
          || loaded.recovery.state !== "saved" || loaded.recovery.endpoint !== url) {
        throw new Error("Reload automatically connected, trusted an outcome, or changed the saved original");
      }
      observeStatus(afterStep, await request("/api/status"));
      await page.click("#remote-command-recovery-connect");
      await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "connected"
        && document.getElementById("remote-owner-state").dataset.state === "healthy"
        && !document.getElementById("remote-retry").disabled);
      const connected = await page.evaluate(() => ({
        owner: document.getElementById("remote-owner-state").dataset.sessionId,
        selected: document.getElementById("remote-command-history").value,
        commandId: document.getElementById("remote-receipt").dataset.commandId,
        sent: [...window.__reloadRemoteWire.sent],
      }));
      if (connected.owner !== sessionId || connected.selected !== original.request.request_id
          || connected.commandId !== (commandId ?? "")
          || connected.sent.some((message) => ["pause", "resume", "step", "speed", "status", "status_by_key"].includes(message.command))) {
        throw new Error("Explicit saved reconnect submitted a mutation or performed an unrequested outcome lookup");
      }
      observeStatus(afterStep, await request("/api/status"));
      await page.click("#remote-retry");
      await page.waitForFunction(() => document.getElementById("remote-command-history-summary").dataset.unresolvedCount === "0"
        && document.getElementById("remote-command-recovery-status").dataset.count === "0");
      const recovered = await page.evaluate((slot) => ({ wire: window.__reloadRemoteWire,
        raw: sessionStorage.getItem(slot), selected: document.getElementById("remote-command-history").value,
        commandId: document.getElementById("remote-receipt").dataset.commandId,
      }), slot);
      const reads = recovered.wire.sent.filter((message) => ["status", "status_by_key"].includes(message.command));
      const lookup = reads[0];
      const reply = recovered.wire.replies.findLast((message) => message.type === "receipt" && message.request_id === lookup?.request_id);
      if (reads.length !== 1 || lookup.command !== command || lookup.request_id === original.request.request_id
          || (commandId === null ? lookup.idempotency_key !== original.request.request_id || lookup.session_id !== sessionId
            : lookup.command_id !== commandId)
          || recovered.wire.sent.some((message) => ["pause", "resume", "step", "speed"].includes(message.command))
          || reply?.receipt.command_id !== originalReceipt.command_id
          || reply?.receipt.admission_sequence !== originalReceipt.admission_sequence || reply?.receipt.settled !== true
          || recovered.raw !== null || recovered.selected !== original.request.request_id
          || recovered.commandId !== originalReceipt.command_id) {
        throw new Error("Reload recovery did not settle the exact original through one read-only lookup");
      }
      const afterRecovery = await request("/api/status");
      observeStatus(afterStep, afterRecovery);
      return { loaded, connected, recovered, afterRecovery };
    };
    observation.byKey = await recoverAfterReload(original.raw, "status_by_key", null);
    // Seed only a truthful lookup reference using the canonical ID observed in
    // the genuine dropped native receipt. No receipt, settlement or authority
    // is fabricated; this controls the known-ID branch independently of how
    // quickly the native journal happened to settle its initial response.
    const known = JSON.stringify({ ...saved, commands: [{ ...saved.commands[0], commandId: originalReceipt.command_id }] });
    await page.evaluate(({ slot, raw }) => sessionStorage.setItem(slot, raw), { slot, raw: known });
    observation.knownIdControl = "Saved original reference seeded only with the canonical command ID from the genuine dropped native receipt";
    observation.byId = await recoverAfterReload(known, "status", originalReceipt.command_id);
    // The next admitted real command is an independent check that neither
    // reconnect nor either lookup silently re-admitted the original Step.
    const sentinel = await request("/api/control/pause", { method: "POST" });
    const nextReceipt = await until(() => request(`/api/control/status/${sentinel.command_id}`),
      (receipt) => receipt.settled === true, "post-reload admission sentinel");
    observation.nextReceipt = nextReceipt;
    if (nextReceipt.application_state !== "applied" || nextReceipt.journal_state !== "durable"
        || nextReceipt.admission_sequence !== originalReceipt.admission_sequence + 1
        || (await request("/api/status")).tick !== afterStep.tick) {
      throw new Error("Reload or outcome recovery inserted an unobserved native command admission");
    }
    if (errors.length) throw new Error(`Reload recovery browser errors: ${JSON.stringify(errors)}`);
    observation.status = "pass";
  } catch (error) {
    observation.status = "fail";
    observation.failure = String(error.stack ?? error);
    observation.failureDom = await page.evaluate((slot) => ({
      status: document.getElementById("remote-status")?.textContent,
      recovery: document.getElementById("remote-command-recovery-status")?.textContent,
      receipt: document.getElementById("remote-receipt")?.textContent,
      wire: window.__reloadRemoteWire, raw: sessionStorage.getItem(slot),
    }), slot).catch(() => null);
    throw error;
  } finally {
    await page.close();
  }
}

async function runRemoteTests(browser, baseUrl, packageInfo) {
  const binary = process.env.SCRIPTBOTS_APP_BINARY;
  if (!binary || !fs.statSync(binary).isFile()) throw new Error("A source-bound production SCRIPTBOTS_APP_BINARY is required");
  const proof = fs.mkdtempSync(path.join(process.env.SCRIPTBOTS_WASM_PROOF_DIR || "/tmp", "remote-"));
  const result = { schema: "scriptbots.browser-remote.v1", status: "running", browser: browser.version(), proof,
    binary: { path: binary, sha256: createHash("sha256").update(fs.readFileSync(binary)).digest("hex") },
    package: packageInfo.files, observations: {}, errors: [] };
  const observations = result.observations;
  const context = await browser.newContext({ acceptDownloads: true });
  const page = await context.newPage();
  page.on("pageerror", (error) => result.errors.push(error.message));
  // Reserve an ephemeral loopback address, then fail explicitly if another
  // process takes it before the production listener starts.
  const reservation = http.createServer();
  await new Promise((resolve) => reservation.listen(0, "127.0.0.1", resolve));
  const port = reservation.address().port;
  await new Promise((resolve) => reservation.close(resolve));
  const endpoint = `http://127.0.0.1:${port}`;
  // Use a family compiled into both the native application and the browser.
  // The native Mixed preset may also register optional NeuroFlow adapters.
  const args = ["--mode", "server", "--storage", "file", "--threads", "1", "--bootstrap-ticks", "0", "--rng-seed", "17", "--brain", "mlp"];
  const log = fs.openSync(path.join(proof, "native.log"), "wx");
  const child = spawn(binary, args, { stdio: ["ignore", log, log], env: { ...process.env,
    SCRIPTBOTS_STORAGE_PATH: path.join(proof, "run.sqlite"),
    SCRIPTBOTS_CONTROL_REST_ADDR: `127.0.0.1:${port}`,
    SCRIPTBOTS_CONTROL_REST_ENABLED: "true", SCRIPTBOTS_CONTROL_MCP: "disabled",
    SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS: baseUrl } });
  fs.closeSync(log);
  let spawnError = null;
  child.on("error", (error) => { spawnError = error; });
  const exited = new Promise((resolve) => {
    child.once("exit", (code, signal) => resolve({ code, signal }));
    child.once("error", (error) => resolve({ error: String(error) }));
  });
  const request = async (pathname, options = {}) => {
    const response = await fetch(`${endpoint}${pathname}`, { ...options, signal: AbortSignal.timeout(5_000) });
    if (!response.ok) throw new Error(`${pathname}: HTTP ${response.status}: ${await response.text()}`);
    return response.json();
  };
  const until = async (observe, accept, description) => {
    const deadline = Date.now() + 30_000;
    let last;
    do {
      if (spawnError) throw spawnError;
      if (child.exitCode !== null || child.signalCode !== null) throw new Error(`Native server exited before ${description}`);
      last = await observe();
      if (accept(last)) return last;
      await new Promise((resolve) => setTimeout(resolve, 50));
    } while (Date.now() < deadline);
    throw new Error(`Timed out waiting for ${description}: ${JSON.stringify(last)}`);
  };
  try {
    await until(async () => {
      try { return await request("/api/status"); } catch (error) {
        if ((error.code ?? error.cause?.code) === "ECONNREFUSED") {
          observations.startupConnectionRefusals = (observations.startupConnectionRefusals ?? 0) + 1;
          return null;
        }
        throw error;
      }
    }, (status) => status !== null, "native startup");
    const initialPause = await request("/api/control/pause", { method: "POST" });
    await until(() => request(`/api/control/status/${initialPause.command_id}`),
      (receipt) => receipt.application_state === "applied" && receipt.journal_state === "durable", "initial durable pause");
    observations.initial = await until(() => request("/api/status"), (status) => status.paused, "initial pause");
    await page.goto(baseUrl);
    await page.waitForFunction(() => document.getElementById("metric-tick").textContent !== "–");
    await page.evaluate(async (moduleFile) => {
      const wasm = await import(`/pkg/${moduleFile}`);
      const originalFrame = wasm.SimHandle.prototype.frame;
      wasm.SimHandle.prototype.frame = function () {
        window.__remoteLocalHandle = this;
        return originalFrame.call(this);
      };
      const proof = window.__remoteWire = { sent: [], replies: [], frames: {}, binaries: [], sockets: [], decodeErrors: [],
        dropNextReceipt: false, droppedReceipts: [] };
      const NativeSocket = WebSocket;
      window.WebSocket = class extends NativeSocket {
        constructor(url) {
          super(url);
          proof.sockets.push(this);
          this.addEventListener("message", (event) => {
            const { data } = event;
            if (typeof data === "string") {
              const reply = JSON.parse(data);
              proof.replies.push(reply);
              // Drop one real server receipt before the production consumer.
              // The command itself and every binary frame remain unmodified.
              if (reply.type === "receipt" && proof.dropNextReceipt) {
                proof.dropNextReceipt = false;
                proof.droppedReceipts.push(reply);
                event.stopImmediatePropagation();
              }
              return;
            }
            const bytes = new Uint8Array(data);
            if (bytes[0] !== 83 || bytes[1] !== 66 || bytes[2] !== 87 || bytes[3] !== 83) return;
            try {
              const frame = wasm.decode_remote_frame_binary(bytes);
              proof.frames[frame.kind] = frame;
              if (proof.binaries.length < 6) proof.binaries.push(Array.from(bytes));
            } catch (error) { proof.decodeErrors.push(String(error)); }
          });
        }
        send(text) {
          proof.sent.push(JSON.parse(text));
          return super.send(text);
        }
      };
    }, packageInfo.moduleFile);
    await page.waitForFunction(() => !!window.__remoteLocalHandle);
    observations.localBefore = await page.evaluate(() => window.__remoteLocalHandle.frame().identity);
    await page.fill("#remote-url", endpoint.replace("http:", "ws:") + "/api/ws/stream");
    await page.click("#remote-connect");
    await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "connected"
      && document.getElementById("remote-owner-state").dataset.state === "healthy"
      && !document.getElementById("remote-step").disabled
      && ["canvas", "telemetry", "events"].every((kind) => window.__remoteWire.frames[kind]));
    observations.frozenLocal = await page.evaluate(() => window.__remoteLocalHandle.frame().identity);
    observations.connected = await page.evaluate(() => ({ frames: window.__remoteWire.frames,
      owner: { ...document.getElementById("remote-owner-state").dataset },
      sent: window.__remoteWire.sent, replies: window.__remoteWire.replies,
      disabled: ["steps-per-frame", "population", "reset-btn", "brain-preset", "checkpoint-save", "checkpoint-load",
        "checkpoint-browser-save", "checkpoint-browser-restore", "world-checkpoint-export", "world-checkpoint-import"]
        .map((id) => [id, document.getElementById(id)?.disabled]) }));
    const { canvas, telemetry, events } = observations.connected.frames;
    if (observations.connected.owner.sessionId !== canvas.identity.sessionId
        || observations.connected.owner.tick !== String(observations.initial.tick)) {
      throw new Error("Remote health observation does not identify the independently paused owner");
    }
    for (const frame of [canvas, telemetry, events]) {
      if (frame.identity.tick !== String(observations.initial.tick)
          || frame.identity.publicationRevision !== String(observations.initial.snapshot_revision)
          || !frame.playback.paused || !observations.connected.sent.some((message) => message.command === "stream_ack"
            && message.channel === frame.kind && message.session_id === frame.identity.sessionId
            && message.publication_revision === frame.identity.publicationRevision)) {
        throw new Error(`Remote ${frame.kind} identity/consumption differs from the independently paused owner`);
      }
    }
    if (canvas.payload.agents.length === 0 || canvas.payload.summary.agentCount !== observations.initial.agent_count
        || telemetry.payload.tick !== observations.initial.tick || observations.connected.disabled.some(([, disabled]) => !disabled)) {
      throw new Error("Remote world did not populate the production view or disable local controls");
    }
    observations.eventHistory = { observedRecords: events.payload.events.length, latestEvent: events.payload.latestEvent,
      rendered: await page.locator("#remote-events li").allTextContents() };
    for (const event of events.payload.events) {
      if (!observations.eventHistory.rendered.includes(`#${event.sequence} · tick ${event.record.tick}: ${event.record.humanText}`)) {
        throw new Error("A native narrative record was omitted or changed by the browser view");
      }
    }
    if (events.payload.events.length === 0 && !events.payload.gap && observations.eventHistory.rendered.length !== 0) {
      throw new Error("The browser fabricated narrative text for an empty native history");
    }
    observations.decoderNegatives = await page.evaluate(async (moduleFile) => {
      const { decode_remote_frame_binary: decode } = await import(`/pkg/${moduleFile}`);
      const original = new Uint8Array(window.__remoteWire.binaries[0]);
      const badVersion = original.slice();
      badVersion[4] = 255;
      return [original.subarray(0, original.length - 1), badVersion].map((bytes) => {
        try { decode(bytes); return null; } catch (error) { return String(error); }
      });
    }, packageInfo.moduleFile);
    if (observations.decoderNegatives.some((error) => !error)) throw new Error("Actual WASM accepted a truncated or foreign-version native frame");
    const control = async (selector, command) => {
      const start = await page.evaluate(() => window.__remoteWire.replies.length);
      await page.click(selector);
      const receipt = await until(() => page.evaluate(({ start, command }) => {
        const wire = window.__remoteWire;
        const sent = wire.sent.findLast((message) => message.command === command);
        return wire.replies.slice(start).findLast((reply) => reply.type === "receipt" && reply.request_id === sent?.request_id)?.receipt;
      }, { start, command }), (receipt) => !!receipt, `${command} receipt`);
      const settled = await until(() => request(`/api/control/status/${receipt.command_id}`),
        (status) => status.settled === true, `${command} owner-settled outcome`);
      if (settled.application_state !== "applied" || settled.journal_state !== "durable") {
        throw new Error(`Remote ${command} did not apply and journal durably: ${JSON.stringify(settled)}`);
      }
      return settled;
    };
    observations.pause = await control("#remote-pause", "pause");
    const beforeStep = await request("/api/status");
    await page.evaluate(() => { window.__remoteWire.dropNextReceipt = true; });
    observations.step = await control("#remote-step", "step");
    observations.afterStep = await request("/api/status");
    if (!observations.afterStep.paused || observations.afterStep.tick !== beforeStep.tick + 1
        || observations.afterStep.scientific_revision !== beforeStep.scientific_revision + 1) {
      throw new Error("Browser Step did not advance exactly one native science tick while paused");
    }
    observations.droppedReceipt = await page.evaluate(() => ({ dropped: window.__remoteWire.droppedReceipts,
      consumer: document.getElementById("remote-receipt").textContent }));
    if (observations.droppedReceipt.dropped.length !== 1 || !observations.droppedReceipt.consumer.includes("awaiting the server's receipt")) {
      throw new Error("The dropped-receipt control did not reach the actual browser consumer");
    }
    await page.waitForFunction(({ tick, population }) => document.getElementById("metric-tick").textContent === String(tick)
      && document.getElementById("metric-population").textContent === String(population),
    { tick: observations.afterStep.tick, population: observations.afterStep.agent_count });
    observations.remoteMetrics = await page.evaluate(() => Object.fromEntries(
      ["tick", "population", "energy", "health"].map((key) => [key, document.getElementById(`metric-${key}`).textContent])));
    await page.waitForFunction((tick) => window.__remoteWire.frames.canvas.identity.tick === String(tick), observations.afterStep.tick);
    const sourceFrame = await page.evaluate(() => window.__remoteWire.frames.canvas);
    const expectedPng = sourceFrame.identity;
    const saveRemotePng = async (backend) => {
      await page.selectOption("#renderer", backend);
      await page.waitForFunction((backend) => document.getElementById("renderer-status").dataset.renderer === backend, backend);
      const [download] = await Promise.all([page.waitForEvent("download"), page.click("#capture-btn")]);
      const file = path.join(proof, `remote-${backend}.png`);
      await download.saveAs(file);
      if (await download.failure()) throw new Error(`Remote PNG download failed: ${await download.failure()}`);
      await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "ready");
      const png = await page.evaluate(async ({ bytes, snapshot }) => {
        const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: "image/png" }));
        try {
          const canvas = document.createElement("canvas");
          canvas.width = bitmap.width; canvas.height = bitmap.height;
          const ctx = canvas.getContext("2d"); ctx.drawImage(bitmap, 0, 0);
          const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
          let brightPixels = 0;
          for (let offset = 0; offset < pixels.length; offset += 4) {
            if (Math.max(pixels[offset], pixels[offset + 1], pixels[offset + 2]) > 80) brightPixels += 1;
          }
          const sourceAgentPixels = snapshot.agents.filter((agent) => Math.max(...agent.color) > 0.5)
            .map((agent) => {
              const x = Math.floor(agent.position[0] / snapshot.world.width * canvas.width);
              const y = Math.floor(agent.position[1] / snapshot.world.height * canvas.height);
              return { x, y, color: agent.color, pixel: Array.from(ctx.getImageData(x, y, 1, 1).data) };
            }).filter(({ x, y }) => x >= 0 && y >= 0 && x < canvas.width && y < canvas.height);
          return { status: { ...document.getElementById("capture-status").dataset }, width: canvas.width, height: canvas.height,
            brightPixels, sourceAgentPixels };
        } finally { bitmap.close(); }
      }, { bytes: Array.from(fs.readFileSync(file)), snapshot: sourceFrame.payload });
      png.filename = download.suggestedFilename();
      for (const [key, value] of Object.entries(expectedPng)) {
        if (png.status[key] !== value) throw new Error(`Remote PNG ${key} identifies another owner/publication`);
      }
      const { sessionId, publicationRevision, scientificRevision, controlRevision, configRevision, tick } = expectedPng;
      if (png.brightPixels === 0 || png.sourceAgentPixels.length === 0
          || png.sourceAgentPixels.some(({ pixel }) => Math.max(...pixel.slice(0, 3)) <= 80)
          || png.width !== 1280 || png.height !== 720 || png.status.renderer !== backend
          || png.filename !== `scriptbots-session-${sessionId}-p${publicationRevision}-s${scientificRevision}-c${controlRevision}-g${configRevision}-t${tick}-${backend}.png`) {
        throw new Error("Remote PNG is empty or misidentified");
      }
      return png;
    };
    observations.png = { canvas: await saveRemotePng("canvas"), webgpu: await saveRemotePng("webgpu") };
    await page.evaluate(() => window.__remoteWire.sockets.at(-1).close(1000, "Live reconnect test"));
    await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "disconnected");
    const consumed = await page.evaluate(() => window.__remoteWire.sent.filter((message) => message.command === "stream_ack"));
    await page.click("#remote-reconnect");
    await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "connected"
      && document.getElementById("remote-owner-state").dataset.state === "healthy"
      && !document.getElementById("remote-step").disabled);
    observations.reconnect = await page.evaluate(() => window.__remoteWire.sent.filter((message) => message.command === "subscribe").at(-1));
    const cursor = observations.reconnect.resume;
    const revisions = ["canvas", "telemetry"].map((kind) => BigInt(consumed.findLast((ack) => ack.channel === kind).publication_revision));
    if (cursor?.session_id !== expectedPng.sessionId || BigInt(cursor.after_revision) !== (revisions[0] < revisions[1] ? revisions[0] : revisions[1])
        || cursor.after_event !== consumed.findLast((ack) => ack.channel === "events").after_event) throw new Error("Reconnect did not use independently consumed channel cursors");
    observations.laterPause = await control("#remote-pause", "pause");
    const retainedCommands = await page.evaluate(() => {
      const wire = window.__remoteWire;
      const history = document.getElementById("remote-command-history");
      return { lostStep: wire.sent.findLast((message) => message.command === "step").request_id,
        newerPause: wire.sent.findLast((message) => message.command === "pause").request_id,
        selected: history.value, options: [...history.options].map((option) => option.value) };
    });
    if (retainedCommands.selected !== retainedCommands.newerPause
        || !retainedCommands.options.includes(retainedCommands.lostStep)
        || !retainedCommands.options.includes(retainedCommands.newerPause)) {
      throw new Error("A newer command hid the earlier unresolved Step from the retained command selector");
    }
    await page.selectOption("#remote-command-history", retainedCommands.lostStep);
    if (!(await page.textContent("#remote-receipt")).includes("awaiting the server's receipt")) {
      throw new Error("Selecting the earlier unresolved Step must show its own missing receipt");
    }
    observations.retainedCommands = retainedCommands;
    const beforeRecovery = await page.evaluate(() => ({
      steps: window.__remoteWire.sent.filter((message) => message.command === "step").length,
      request: window.__remoteWire.sent.findLast((message) => message.command === "step"),
    }));
    await page.evaluate(() => { window.__remoteWire.dropNextReceipt = true; });
    observations.lostRecoveryReply = await control("#remote-retry", "status_by_key");
    observations.pendingRecovery = await page.evaluate(() => ({
      state: document.getElementById("remote-status").dataset.state,
      selected: document.getElementById("remote-command-history").value,
      readsBlocked: ["remote-retry", "remote-refresh"].every((id) => document.getElementById(id).disabled),
      reconnectAvailable: !document.getElementById("remote-reconnect").disabled,
      dropped: window.__remoteWire.droppedReceipts.length,
    }));
    if (observations.pendingRecovery.state !== "connected"
        || observations.pendingRecovery.selected !== retainedCommands.lostStep
        || !observations.pendingRecovery.readsBlocked || !observations.pendingRecovery.reconnectAvailable
        || observations.pendingRecovery.dropped !== 2) {
      throw new Error("A lost outcome lookup must preserve selection and allow cursor reconnect while the socket remains connected");
    }
    await page.click("#remote-reconnect");
    await page.waitForFunction(() => document.getElementById("remote-status").dataset.state === "connected"
      && document.getElementById("remote-owner-state").dataset.state === "healthy"
      && !document.getElementById("remote-retry").disabled);
    observations.retry = await control("#remote-retry", "status_by_key");
    observations.recoveryWire = await page.evaluate(() => ({
      steps: window.__remoteWire.sent.filter((message) => message.command === "step").length,
      lookup: window.__remoteWire.sent.findLast((message) => message.command === "status_by_key"),
    }));
    if (observations.retry.command_id !== observations.step.command_id
        || observations.retry.admission_sequence !== observations.step.admission_sequence
        || (await request("/api/status")).tick !== observations.afterStep.tick
        || observations.recoveryWire.steps !== beforeRecovery.steps
        || observations.recoveryWire.lookup.idempotency_key !== beforeRecovery.request.request_id
        || observations.recoveryWire.lookup.session_id !== expectedPng.sessionId
        || observations.recoveryWire.lookup.request_id === beforeRecovery.request.request_id) {
      throw new Error("Lost-receipt recovery must query the original owner's key without submitting another native Step");
    }
    await control("#remote-refresh", "status");
    observations.delayedOtherReceipt = await page.evaluate((newerPause) => {
      const wire = window.__remoteWire, history = document.getElementById("remote-command-history");
      const receipt = document.getElementById("remote-receipt");
      const before = { selected: history.value, text: receipt.textContent };
      const duplicate = wire.replies.find((reply) => reply.type === "receipt" && reply.request_id === newerPause);
      if (!duplicate) throw new Error("No original native Pause receipt is available for delayed-delivery control");
      // Repeat the genuine other-command response on the actual subscribed socket.
      // This controls delivery order without fabricating an owner outcome.
      wire.sockets.at(-1).dispatchEvent(new MessageEvent("message", { data: JSON.stringify(duplicate) }));
      return { before, after: { selected: history.value, text: receipt.textContent },
        requestId: duplicate.request_id, control: "repeated original native Pause receipt" };
    }, retainedCommands.newerPause);
    if (observations.delayedOtherReceipt.after.selected !== retainedCommands.lostStep
        || observations.delayedOtherReceipt.after.text !== observations.delayedOtherReceipt.before.text) {
      throw new Error("A delayed response for another command replaced the selected Step's recovered outcome");
    }
    // A saved scientific view must remain frozen while the real subscription
    // consumes new frames, then return to the latest verified live publication.
    await page.evaluate(() => { document.getElementById("checkpoint-lab").open = true; });
    await page.waitForFunction(() => !document.getElementById("lab-checkpoint-save").disabled);
    const [savedResponse] = await Promise.all([
      page.waitForResponse((response) => new URL(response.url()).pathname === "/api/v1/checkpoints"
        && response.request().method() === "POST"),
      page.click("#lab-checkpoint-save"),
    ]);
    if (!savedResponse.ok()) throw new Error("The browser could not save the native checkpoint");
    const saved = await savedResponse.json();
    await page.waitForFunction((id) => document.getElementById("lab-checkpoint-select").value === id
      && !document.getElementById("lab-checkpoint-review").disabled, saved.checkpoint_id);
    const savedConfig = await request("/api/config");
    if (savedConfig.tick !== saved.tick) throw new Error("Checkpoint configuration was not observed at its saved boundary");
    const [sourceDownload] = await Promise.all([
      page.waitForEvent("download"), page.click("#lab-checkpoint-download"),
    ]);
    const sourcePath = path.join(proof, "native-source.bin");
    await sourceDownload.saveAs(sourcePath);
    if (await sourceDownload.failure()) throw new Error("Native checkpoint download failed");
    const sourceBytes = fs.readFileSync(sourcePath);
    if (sourceBytes.length !== saved.byte_size
        || createHash("sha256").update(sourceBytes).digest("hex") !== saved.checksum_sha256) {
      throw new Error("Downloaded native checkpoint bytes disagree with the saved artifact");
    }
    const beforeReview = await request("/api/status");
    const controlsBeforeReview = await page.evaluate(() => window.__remoteWire.sent.filter(
      (message) => ["pause", "resume", "step", "speed"].includes(message.command)).length);
    const [reviewResponse] = await Promise.all([
      page.waitForResponse((response) => new URL(response.url()).pathname === `/api/v1/checkpoints/${saved.checkpoint_id}/canvas`),
      page.click("#lab-checkpoint-review"),
    ]);
    if (!reviewResponse.ok()) throw new Error("The native checkpoint canvas reconstruction was refused");
    const reviewEnvelope = await reviewResponse.json();
    const rebuilt = await page.evaluate(async ({ moduleFile, encoded }) => {
      const { decode_remote_frame_binary: decode } = await import(`/pkg/${moduleFile}`);
      return decode(Uint8Array.from(atob(encoded), (character) => character.charCodeAt(0)));
    }, { moduleFile: packageInfo.moduleFile, encoded: reviewEnvelope.frameBase64 });
    const savedEnvironment = (environment) => Object.fromEntries(
      ["width", "height", "sourceWidth", "sourceHeight", "cellSize", "foodMax", "hydrologyEnabled", "cells"]
        .map((key) => [key, environment[key]]));
    const savedAgents = (snapshot) => snapshot.agents.map(({ uid, position, health, color }) => ({ uid, position, health, color }))
      .sort((left, right) => BigInt(left.uid) < BigInt(right.uid) ? -1 : BigInt(left.uid) > BigInt(right.uid) ? 1 : 0);
    if (rebuilt.identity.sessionId !== expectedPng.sessionId || rebuilt.identity.tick !== String(saved.tick)
        || JSON.stringify(savedAgents(rebuilt.payload)) !== JSON.stringify(savedAgents(sourceFrame.payload))
        || JSON.stringify(savedEnvironment(rebuilt.environment)) !== JSON.stringify(savedEnvironment(sourceFrame.environment))) {
      throw new Error("Checkpoint reconstruction changed the saved agents or environment samples");
    }
    await page.waitForFunction((id) => document.getElementById("checkpoint-view-status").dataset.state === "ready"
      && document.getElementById("renderer-status").dataset.view === "checkpoint"
      && document.getElementById("renderer-status").dataset.checkpointId === id, saved.checkpoint_id);
    observations.checkpointReview = { checkpoint: saved, sourceSessionId: reviewEnvelope.sourceSessionId, png: {} };
    const reviewUi = await page.evaluate(() => ({
      tick: document.getElementById("metric-tick").textContent,
      births: document.getElementById("metric-births").textContent,
      deaths: document.getElementById("metric-deaths").textContent,
      tps: document.getElementById("metric-tps").textContent,
      blocked: ["remote-pause", "remote-step", "remote-resume", "inspector-uid",
        "lab-checkpoint-save", "lab-branch-launch"].every((id) => document.getElementById(id).disabled),
      recoveryAvailable: ["remote-retry", "remote-refresh"].every((id) => !document.getElementById(id).disabled),
    }));
    if (!reviewUi.blocked || !reviewUi.recoveryAvailable || reviewUi.tick !== saved.tick.toLocaleString()
        || [reviewUi.births, reviewUi.deaths, reviewUi.tps].some((value) => value !== "—")) {
      throw new Error("Saved-world review must block mutations, retain read-only command recovery, and preserve original activity evidence");
    }
    for (const backend of ["canvas", "webgpu"]) {
      await page.selectOption("#renderer", backend);
      await page.waitForFunction((backend) => document.getElementById("renderer-status").dataset.renderer === backend, backend);
      const [download] = await Promise.all([page.waitForEvent("download"), page.click("#capture-btn")]);
      await download.saveAs(path.join(proof, `checkpoint-${backend}.png`));
      if (await download.failure()) throw new Error("Saved-world PNG download failed");
      await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "ready");
      const exported = await page.evaluate(() => ({ ...document.getElementById("capture-status").dataset }));
      const expected = `scriptbots-checkpoint-${saved.checkpoint_id}-t${saved.tick}-${saved.world_digest_v1}-${backend}.png`;
      if (exported.view !== "checkpoint" || exported.checkpointId !== saved.checkpoint_id
          || exported.worldDigestV1 !== saved.world_digest_v1 || exported.tick !== String(saved.tick)
          || download.suggestedFilename() !== expected) throw new Error("Saved-world PNG was labeled as a live publication");
      observations.checkpointReview.png[backend] = exported;
    }
    const afterReview = await request("/api/status");
    for (const field of ["tick", "scientific_revision", "control_revision", "config_revision", "paused"]) {
      if (afterReview[field] !== beforeReview[field]) throw new Error("Saved-world review mutated the live owner");
    }
    if (await page.evaluate(() => window.__remoteWire.sent.filter(
      (message) => ["pause", "resume", "step", "speed"].includes(message.command)).length) !== controlsBeforeReview) {
      throw new Error("Review or PNG export submitted a live playback command");
    }
    const independentStep = await request("/api/control/step", { method: "POST" });
    await until(() => request(`/api/control/status/${independentStep.command_id}`),
      (receipt) => receipt.application_state === "applied" && receipt.journal_state === "durable", "live step during saved review");
    const advanced = await request("/api/status");
    await page.waitForFunction((tick) => window.__remoteWire.frames.canvas.identity.tick === String(tick), advanced.tick);
    if (await page.evaluate(() => document.getElementById("renderer-status").dataset.snapshotTick) !== String(saved.tick)) {
      throw new Error("Incoming live frame replaced the saved canvas");
    }
    // Retain a real intermediate publication, then let the owner advance once
    // more. Seeking must reconstruct that interior tick while verifying all
    // the way through the independently captured current endpoint.
    const targetFrame = await page.evaluate(() => window.__remoteWire.frames.canvas);
    const endpointStep = await request("/api/control/step", { method: "POST" });
    await until(() => request(`/api/control/status/${endpointStep.command_id}`),
      (receipt) => receipt.application_state === "applied" && receipt.journal_state === "durable", "replay verification endpoint");
    const replayEndpoint = await request("/api/status");
    await page.waitForFunction((tick) => window.__remoteWire.frames.canvas.identity.tick === String(tick), replayEndpoint.tick);
    if (targetFrame.identity.tick !== String(advanced.tick) || replayEndpoint.tick <= advanced.tick) {
      throw new Error("Historical replay test did not retain a genuine interior publication");
    }
    if (await page.inputValue("#lab-replay-tick") !== String(saved.tick)) {
      throw new Error("Saving a checkpoint did not initialize its historical target");
    }
    await page.fill("#lab-replay-tick", String(advanced.tick));
    await page.click("#lab-replay-forward-one");
    await page.click("#lab-replay-back-one");
    if (await page.inputValue("#lab-replay-tick") !== String(advanced.tick)) {
      throw new Error("Historical target step controls changed the exact target");
    }
    const [replayResponse] = await Promise.all([
      page.waitForResponse((response) => new URL(response.url()).pathname === `/api/v1/checkpoints/${saved.checkpoint_id}/replay`),
      page.click("#lab-replay-seek"),
    ]);
    if (!replayResponse.ok()) throw new Error("The native historical replay was refused");
    const replayEnvelope = await replayResponse.json();
    const replayed = await page.evaluate(async ({ moduleFile, encoded }) => {
      const { decode_remote_frame_binary: decode } = await import(`/pkg/${moduleFile}`);
      return decode(Uint8Array.from(atob(encoded), (character) => character.charCodeAt(0)));
    }, { moduleFile: packageInfo.moduleFile, encoded: replayEnvelope.frameBase64 });
    if (replayEnvelope.schema !== "scriptbots.checkpoint-replay.v1"
        || replayEnvelope.targetTick !== String(advanced.tick)
        || replayEnvelope.verification.kind !== "captured_interval"
        || replayEnvelope.verification.verifiedThroughTick !== String(replayEndpoint.tick)
        || !/^[0-9a-f]{16}$/.test(replayEnvelope.verification.capturedCurrentDigest)
        || BigInt(replayEndpoint.tick) - BigInt(saved.tick) > BigInt(replayEnvelope.maxVerificationTicks)
        || replayed.identity.sessionId !== expectedPng.sessionId || replayed.identity.tick !== String(advanced.tick)
        || !replayed.playback.paused || replayed.playback.speedMultiplier !== 1
        || JSON.stringify(savedAgents(replayed.payload)) !== JSON.stringify(savedAgents(targetFrame.payload))
        || JSON.stringify(savedEnvironment(replayed.environment)) !== JSON.stringify(savedEnvironment(targetFrame.environment))) {
      throw new Error("Historical replay disagreed with its real interior population, environment or verification interval");
    }
    await page.waitForFunction((tick) => document.getElementById("checkpoint-view-status").dataset.state === "ready"
      && document.getElementById("renderer-status").dataset.view === "checkpoint"
      && document.getElementById("renderer-status").dataset.snapshotTick === String(tick), advanced.tick);
    const replayUi = await page.evaluate(() => ({
      status: { ...document.getElementById("checkpoint-view-status").dataset },
      renderer: { ...document.getElementById("renderer-status").dataset },
      tick: document.getElementById("metric-tick").textContent,
      births: document.getElementById("metric-births").textContent,
      deaths: document.getElementById("metric-deaths").textContent,
      tps: document.getElementById("metric-tps").textContent,
      blocked: ["remote-pause", "remote-step", "remote-resume", "inspector-uid", "lab-checkpoint-save", "lab-branch-launch"]
        .every((id) => document.getElementById(id).disabled),
    }));
    for (const provenance of [replayUi.status, replayUi.renderer]) {
      if (provenance.targetTick !== String(advanced.tick) || provenance.sourceTick !== String(saved.tick)
          || provenance.sourceWorldDigestV1 !== saved.world_digest_v1 || provenance.worldDigestV1 !== ""
          || provenance.verificationKind !== "captured_interval"
          || provenance.verifiedThroughTick !== String(replayEndpoint.tick)
          || provenance.capturedCurrentDigest !== replayEnvelope.verification.capturedCurrentDigest) {
        throw new Error("Historical presentation mislabeled a source or endpoint digest as the target digest");
      }
    }
    if (!replayUi.blocked || replayUi.tick !== advanced.tick.toLocaleString()
        || [replayUi.births, replayUi.deaths, replayUi.tps].some((value) => value !== "—")) {
      throw new Error("Historical replay exposed live controls or claimed original per-tick counters");
    }
    observations.checkpointReplay = { targetTick: String(advanced.tick), verification: replayEnvelope.verification, png: {} };
    for (const backend of ["canvas", "webgpu"]) {
      await page.selectOption("#renderer", backend);
      await page.waitForFunction((backend) => document.getElementById("renderer-status").dataset.renderer === backend, backend);
      const [download] = await Promise.all([page.waitForEvent("download"), page.click("#capture-btn")]);
      await download.saveAs(path.join(proof, `replay-${backend}.png`));
      if (await download.failure()) throw new Error("Historical PNG download failed");
      await page.waitForFunction(() => document.getElementById("capture-status").dataset.state === "ready");
      const exported = await page.evaluate(() => ({ ...document.getElementById("capture-status").dataset }));
      const expected = `scriptbots-replay-${saved.checkpoint_id}-from${saved.tick}-t${advanced.tick}-${backend}.png`;
      if (exported.view !== "checkpoint" || exported.checkpointId !== saved.checkpoint_id
          || exported.tick !== String(advanced.tick) || exported.sourceTick !== String(saved.tick)
          || exported.sourceWorldDigestV1 !== saved.world_digest_v1 || exported.worldDigestV1 !== ""
          || exported.verificationKind !== "captured_interval"
          || exported.verifiedThroughTick !== String(replayEndpoint.tick)
          || exported.capturedCurrentDigest !== replayEnvelope.verification.capturedCurrentDigest
          || download.suggestedFilename() !== expected) throw new Error("Historical PNG lost its source, target or verification scope");
      observations.checkpointReplay.png[backend] = exported;
    }
    const afterReplay = await request("/api/status");
    for (const field of ["tick", "scientific_revision", "control_revision", "config_revision", "paused"]) {
      if (afterReplay[field] !== replayEndpoint[field]) throw new Error("Historical replay mutated the live owner");
    }
    if (await page.evaluate(() => window.__remoteWire.sent.filter(
      (message) => ["pause", "resume", "step", "speed"].includes(message.command)).length) !== controlsBeforeReview) {
      throw new Error("Historical seek or PNG export submitted a live playback command");
    }
    await page.click("#checkpoint-return-live");
    await page.waitForFunction((tick) => document.getElementById("renderer-status").dataset.view === "live"
      && document.getElementById("renderer-status").dataset.snapshotTick === String(tick)
      && !document.getElementById("remote-step").disabled
      && document.getElementById("checkpoint-view").hidden, replayEndpoint.tick);
    observations.checkpointReview.returnedLiveTick = replayEndpoint.tick;
    observations.resume = await control("#remote-resume", "resume");
    await until(() => request("/api/status"), (status) => !status.paused && status.tick > observations.afterStep.tick, "remote science after Resume");
    await control("#remote-pause", "pause");
    observations.localStillFrozen = await page.evaluate(() => window.__remoteLocalHandle.frame().identity);
    if (JSON.stringify(observations.localStillFrozen) !== JSON.stringify(observations.frozenLocal)) throw new Error("Remote viewing advanced or replaced the saved local owner");
    // Use a second real browser origin for the hostile-Origin control. The
    // positive lane above uses only the explicitly allowed static-server origin.
    const denied = await context.newPage();
    await denied.goto(baseUrl.replace("127.0.0.1", "localhost") + "/pkg/package.json");
    observations.deniedOrigin = await denied.evaluate((url) => new Promise((resolve) => {
      const socket = new WebSocket(url);
      socket.onopen = () => { socket.close(); resolve("opened"); };
      socket.onerror = () => resolve("refused");
      setTimeout(() => resolve("timeout"), 5_000);
    }), endpoint.replace("http:", "ws:") + "/api/ws/stream");
    await denied.close();
    if (observations.deniedOrigin !== "refused") throw new Error("Native server admitted an unlisted browser Origin");
    await page.click("#remote-local");
    await page.waitForFunction((tick) => document.getElementById("remote-status").dataset.state === "local"
      && Number(window.__remoteLocalHandle.frame().identity.tick) > tick, Number(observations.frozenLocal.tick));
    observations.returnedLocal = await page.evaluate(() => window.__remoteLocalHandle.frame().identity);
    if (observations.returnedLocal.sessionId !== observations.frozenLocal.sessionId
        || observations.returnedLocal.sessionId === expectedPng.sessionId) throw new Error("Return to Local replaced its saved owner or kept the native owner");

    // Exercise the real saved-file controls and packaged WASM, then give its
    // advanced raw cut to the same production native binary's study consumer.
    // This observes two new owners, not continuation of the remote journal or
    // equality of native and WASM trajectories after the transfer boundary.
    const nativeBeforeTransfer = await request("/api/status");
    if (!nativeBeforeTransfer.paused) throw new Error("Original native owner was not paused before scientific transfer");
    await page.evaluate(() => { document.getElementById("world-checkpoint-transfer").open = true; });
    await page.setInputFiles("#world-checkpoint-import", sourcePath);
    await page.waitForFunction(() => document.getElementById("world-checkpoint-status").textContent.startsWith("Imported scientific state at tick"));
    const imported = await page.evaluate(() => {
      const owner = window.__remoteLocalHandle;
      return { frame: owner.frame(), launch: owner.launchInfo(), preset: owner.brainPreset(),
        sourceBytes: Array.from(owner.worldCheckpoint()) };
    });
    if (imported.frame.identity.tick !== String(saved.tick)
        || imported.frame.identity.sessionId === expectedPng.sessionId
        || imported.frame.identity.sessionId === observations.returnedLocal.sessionId
        || !imported.frame.playback.paused || imported.preset !== "mlp"
        || imported.launch.kind !== "scientific_checkpoint" || imported.launch.shareable
        || imported.launch.semantics !== "scientific_cut_new_owner" || imported.launch.seed !== "17"
        || await page.inputValue("#steps-per-frame") !== "0"
        || !Buffer.from(imported.sourceBytes).equals(sourceBytes)) {
      throw new Error("Native scientific import did not preserve the exact cut in a new paused browser owner");
    }
    delete imported.sourceBytes;
    const advancedBrowser = await page.evaluate(() => {
      const owner = window.__remoteLocalHandle;
      owner.tick(2);
      return owner.frame();
    });
    if (advancedBrowser.identity.tick !== String(saved.tick + 2)
        || advancedBrowser.identity.sessionId !== imported.frame.identity.sessionId
        || !advancedBrowser.playback.paused) throw new Error("Imported browser owner did not complete two explicit steps");
    const [browserDownload] = await Promise.all([
      page.waitForEvent("download"), page.click("#world-checkpoint-export"),
    ]);
    const browserPath = path.join(proof, "browser-advanced.sbworld");
    await browserDownload.saveAs(browserPath);
    if (await browserDownload.failure() || !browserDownload.suggestedFilename().endsWith(".sbworld")) {
      throw new Error("Advanced browser scientific checkpoint download failed");
    }
    const browserBytes = fs.readFileSync(browserPath);
    if (browserBytes.length === 0 || browserBytes.equals(sourceBytes)) {
      throw new Error("Browser scientific export did not contain the advanced cut");
    }
    const checkpointTick = Number(advancedBrowser.identity.tick);
    const studyPlan = {
      study_id: "native-browser-native-transfer",
      description: "Continue an advanced browser scientific cut in isolated native control and treatment owners",
      base_seed: Number(imported.launch.seed), checkpoint_tick: checkpointTick, horizon_ticks: 2, brain_preset: "Mlp",
      // WorldState::capture_checkpoint_quiescent normalizes this one host-only
      // field to zero; /api/config still describes the original live recorder.
      config: { ...savedConfig.config, persistence_interval: 0 }, source_checkpoint: browserPath,
      branches: [
        { branch_id: "control", description: "Continue the exported browser science", intervention: null, scheduled_tick: null },
        { branch_id: "closure", description: "Change newcomer admission after one shared transition",
          intervention: { type: "ClosedWorld", params: { closed: !savedConfig.config.closed } }, scheduled_tick: checkpointTick + 1 },
      ],
    };
    const studyPlanPath = path.join(proof, "browser-study-plan.json");
    const studyOutput = path.join(proof, "browser-study");
    fs.writeFileSync(studyPlanPath, JSON.stringify(studyPlan, null, 2), { flag: "wx" });
    const studyArgs = ["branch-study", "--plan", studyPlanPath, "--out", studyOutput];
    const studyLog = fs.openSync(path.join(proof, "browser-study.log"), "wx");
    const studyChild = spawn(binary, studyArgs, { cwd: proof, stdio: ["ignore", studyLog, studyLog],
      env: { ...process.env, RAYON_NUM_THREADS: "1", SCRIPTBOTS_MAX_THREADS: "1", RUST_LOG: "warn" } });
    fs.closeSync(studyLog);
    let studyTimedOut = false;
    const studyExit = await new Promise((resolve, reject) => {
      const deadline = setTimeout(() => { studyTimedOut = true; studyChild.kill("SIGKILL"); }, 60_000);
      studyChild.once("error", (error) => { clearTimeout(deadline); reject(error); });
      studyChild.once("exit", (code, signal) => { clearTimeout(deadline); resolve({ code, signal }); });
    });
    if (studyTimedOut || studyExit.code !== 0 || studyExit.signal !== null) {
      throw new Error(`Native study refused the browser scientific cut: ${JSON.stringify({ ...studyExit, timedOut: studyTimedOut })}`);
    }
    const studyReport = JSON.parse(fs.readFileSync(path.join(studyOutput, "study_report.json"), "utf8"));
    const controlBranch = studyReport.branch_reports?.find((branch) => branch.branch_id === "control");
    const treatmentBranch = studyReport.branch_reports?.find((branch) => branch.branch_id === "closure");
    if (studyReport.study_id !== studyPlan.study_id || studyReport.checkpoint_tick !== checkpointTick
        || studyReport.base_seed !== studyPlan.base_seed || studyReport.horizon_ticks !== studyPlan.horizon_ticks
        || !studyReport.pre_intervention_digest_verified_for_all_branches
        || studyReport.source?.kind !== "saved_checkpoint" || studyReport.source?.byte_size !== browserBytes.length
        || !fs.readFileSync(path.join(studyOutput, "source_checkpoint.bin")).equals(browserBytes)
        || studyReport.branch_reports.length !== 2 || !controlBranch?.bundle_verified || !treatmentBranch?.bundle_verified
        || controlBranch.command_applied_tick !== null || controlBranch.first_divergence !== null
        || treatmentBranch.command_applied_tick !== checkpointTick + 1
        || treatmentBranch.first_divergence?.tick !== checkpointTick + 2
        || controlBranch.terminal_sample.tick !== checkpointTick + 2 || treatmentBranch.terminal_sample.tick !== checkpointTick + 2
        || treatmentBranch.final_digest === controlBranch.final_digest) {
      throw new Error("Native study did not retain the browser source or apply an isolated control/treatment comparison");
    }
    const nativeAfterTransfer = await request("/api/status");
    for (const field of ["tick", "scientific_revision", "config_revision", "paused", "last_applied_command"]) {
      if (nativeAfterTransfer[field] !== nativeBeforeTransfer[field]) {
        throw new Error("Scientific transfer or isolated native study mutated the original remote owner");
      }
    }
    observations.scientificTransfer = {
      sourcePath, sourceSha256: saved.checksum_sha256, sourceTick: saved.tick,
      importedIdentity: imported.frame.identity, importedLaunch: imported.launch, advancedIdentity: advancedBrowser.identity,
      browserPath, browserSha256: createHash("sha256").update(browserBytes).digest("hex"),
      studyPlanPath, studyOutput, studyArgs, studyExit, source: studyReport.source,
      preInterventionDigest: studyReport.pre_intervention_digest, controlDigest: controlBranch.final_digest,
      treatmentDigest: treatmentBranch.final_digest, originalRemoteOwnerUnchanged: true,
      scope: "Exact native cut imported by packaged WASM; browser advanced cut consumed by isolated native study. Cross-target future equivalence is not asserted.",
    };
    observations.reloadCommandRecovery = {};
    await runRemoteReloadRecovery(context, baseUrl, endpoint, request, until, observations.reloadCommandRecovery);
    const wire = await page.evaluate(() => ({ sent: window.__remoteWire.sent, replies: window.__remoteWire.replies,
      frames: window.__remoteWire.frames, decodeErrors: window.__remoteWire.decodeErrors, binaries: window.__remoteWire.binaries }));
    for (const [index, bytes] of wire.binaries.entries()) fs.writeFileSync(path.join(proof, `native-frame-${index}.bin`), new Uint8Array(bytes), { flag: "wx" });
    delete wire.binaries;
    observations.wire = wire;
    if (result.errors.length || wire.decodeErrors.length) throw new Error(`Remote browser errors: ${JSON.stringify(result.errors.concat(wire.decodeErrors))}`);
    result.status = "pass";
  } catch (error) {
    result.status = "fail";
    result.failure = String(error.stack ?? error);
    observations.failureDom = await page.evaluate(() => ({ status: document.getElementById("remote-status")?.textContent,
      receipt: document.getElementById("remote-receipt")?.textContent, log: document.getElementById("log")?.textContent,
      sent: window.__remoteWire?.sent, replies: window.__remoteWire?.replies, frames: window.__remoteWire?.frames })).catch(() => null);
    throw error;
  } finally {
    try { await context.close(); }
    catch (error) { result.browserCloseError = String(error); }
    if (child.exitCode === null && child.signalCode === null) {
      try { await request("/api/control/shutdown", { method: "POST" }); }
      catch (error) { result.shutdownRequestError = String(error); }
      const stopped = await Promise.race([exited, new Promise((resolve) => setTimeout(() => resolve(null), 10_000))]);
      if (!stopped) child.kill("SIGTERM");
      const terminated = stopped ?? await Promise.race([exited, new Promise((resolve) => setTimeout(() => resolve(null), 5_000))]);
      if (!terminated) { child.kill("SIGKILL"); await exited; }
    }
    result.process = { args, code: child.exitCode, signal: child.signalCode };
    const failedCleanup = result.status === "pass" && (child.exitCode !== 0 || child.signalCode !== null || result.browserCloseError);
    if (failedCleanup) result.status = "fail";
    fs.writeFileSync(path.join(proof, "result.json"), JSON.stringify(result, null, 2), { flag: "wx" });
    console.log(JSON.stringify(result));
    if (failedCleanup) throw new Error(`Remote test cleanup failed: ${JSON.stringify({ process: result.process, browserCloseError: result.browserCloseError })}`);
  }
  return true;
}

async function runTests() {
  const observations = {
    camelCasePositive: null,
    snakeCaseNegative: null,
    schedulingNegative: null,
    realPackage: null,
    consoleLogs: [],
    pageErrors: [],
  };

  const packageInfo = readPackage();
  const server = createServer(packageInfo);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;

  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.SCRIPTBOTS_CHROMIUM_EXECUTABLE || undefined,
    args: process.env.SCRIPTBOTS_WEB_RENDERER_TESTS === "1" || process.env.SCRIPTBOTS_WEB_REMOTE_TESTS === "1"
      ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--disable-vulkan-surface"] : [],
  });

  try {
    if (process.env.SCRIPTBOTS_WEB_REMOTE_TESTS === "1") return await runRemoteTests(browser, baseUrl, packageInfo);
    if (process.env.SCRIPTBOTS_WEB_RENDERER_TESTS === "1") return await runRendererTests(browser, baseUrl);
    // =========================================================================
    // Test 1: Production camelCase Contract & Multiple Window TPS Deltas
    // =========================================================================
    {
      const context = await browser.newContext();
      await installPausedClock(context);
      const page = await context.newPage();

      const pageLogs = [];
      const pageErrors = [];
      page.on("console", (msg) => pageLogs.push(msg.text()));
      page.on("pageerror", (err) => pageErrors.push(err.message));

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: camelCaseWasmModule,
        }),
      );

      await page.goto(`${baseUrl}/`);

      // Verify initialization text in header
      const versionText = await page.textContent("#version");
      if (versionText !== "0.1.0-camel-case-prod") {
        throw new Error(`Expected version '0.1.0-camel-case-prod', got '${versionText}'`);
      }

      // Check pre-500ms state: at t = 200ms, stats boundary must NOT have fired yet.
      await context.clock.runFor(200);
      const earlyPop = await page.textContent("#metric-population");
      const earlyTps = await page.textContent("#metric-tps");
      const earlyEnergy = await page.textContent("#metric-energy");
      const earlyHealth = await page.textContent("#metric-health");

      if (earlyPop !== "–" || earlyTps !== "–" || earlyEnergy !== "–" || earlyHealth !== "–") {
        throw new Error(
          `Scheduling defect: stats updated before 500ms boundary: pop=${earlyPop}, tps=${earlyTps}`,
        );
      }

      // Advance clock past 500ms: run additional 350ms (total 550ms) -> Window 1 fires!
      await context.clock.runFor(350);

      const w1 = {
        pop: await page.textContent("#metric-population"),
        energy: await page.textContent("#metric-energy"),
        health: await page.textContent("#metric-health"),
        tps: await page.textContent("#metric-tps"),
        fps: await page.textContent("#metric-fps"),
        tick: await page.textContent("#metric-tick"),
        births: await page.textContent("#metric-births"),
        deaths: await page.textContent("#metric-deaths"),
      };

      // Assert Window 1 DOM node values
      if (w1.pop === "–" || w1.tps === "–" || w1.energy === "–" || w1.health === "–") {
        throw new Error(
          `Window 1 failed to refresh DOM metrics after 550ms: ${JSON.stringify(w1)}`,
        );
      }

      const popNum1 = Number.parseInt(w1.pop.replace(/,/g, ""), 10);
      const tpsNum1 = Number.parseFloat(w1.tps);
      const energyNum1 = Number.parseFloat(w1.energy);
      const healthNum1 = Number.parseFloat(w1.health);
      const tickNum1 = Number.parseInt(w1.tick.replace(/,/g, ""), 10);

      if (Number.isNaN(popNum1) || popNum1 <= 200) {
        throw new Error(`Invalid population in window 1: ${w1.pop}`);
      }
      if (Number.isNaN(tpsNum1) || tpsNum1 <= 0) {
        throw new Error(`Invalid TPS in window 1: ${w1.tps}`);
      }
      if (Number.isNaN(energyNum1) || energyNum1 <= 1.0) {
        throw new Error(`Invalid average energy in window 1: ${w1.energy}`);
      }
      if (Number.isNaN(healthNum1) || healthNum1 <= 0.0 || healthNum1 > 1.0) {
        throw new Error(`Invalid average health in window 1: ${w1.health}`);
      }

      // Check intermediate frame (t = 800ms, statsDt = 250ms < 500ms): DOM must remain at w1 values
      await context.clock.runFor(250);
      const interPop = await page.textContent("#metric-population");
      if (interPop !== w1.pop) {
        throw new Error(
          `Stats refreshed prematurely at t=800ms: expected ${w1.pop}, got ${interPop}`,
        );
      }

      // Advance clock past second 500ms boundary: run additional 350ms (total 1150ms) -> Window 2 fires!
      await context.clock.runFor(350);

      const w2 = {
        pop: await page.textContent("#metric-population"),
        energy: await page.textContent("#metric-energy"),
        health: await page.textContent("#metric-health"),
        tps: await page.textContent("#metric-tps"),
        fps: await page.textContent("#metric-fps"),
        tick: await page.textContent("#metric-tick"),
        births: await page.textContent("#metric-births"),
        deaths: await page.textContent("#metric-deaths"),
      };

      const popNum2 = Number.parseInt(w2.pop.replace(/,/g, ""), 10);
      const tpsNum2 = Number.parseFloat(w2.tps);
      const tickNum2 = Number.parseInt(w2.tick.replace(/,/g, ""), 10);
      const energyNum2 = Number.parseFloat(w2.energy);
      const healthNum2 = Number.parseFloat(w2.health);

      // Verify that Window 2 progressed beyond Window 1
      if (popNum2 <= popNum1) {
        throw new Error(`Population did not advance in window 2: w1=${popNum1}, w2=${popNum2}`);
      }
      if (tickNum2 <= tickNum1) {
        throw new Error(`Tick did not advance in window 2: w1=${tickNum1}, w2=${tickNum2}`);
      }
      if (Number.isNaN(tpsNum2) || tpsNum2 <= 0) {
        throw new Error(`Invalid TPS in window 2: ${w2.tps}`);
      }

      // Calculate the expected delta ticks and delta TPS for window 2
      const deltaTicksWindow2 = tickNum2 - tickNum1;
      const expectedWindow2MinTps = 80.0; // At least 80 TPS for a healthy simulated loop
      if (tpsNum2 < expectedWindow2MinTps) {
        throw new Error(
          `TPS underreported in window 2: got ${tpsNum2}, expected >= ${expectedWindow2MinTps}`,
        );
      }

      observations.camelCasePositive = {
        passed: true,
        window1: {
          ...w1,
          popNum: popNum1,
          tpsNum: tpsNum1,
          tickNum: tickNum1,
          energyNum: energyNum1,
          healthNum: healthNum1,
        },
        window2: {
          ...w2,
          popNum: popNum2,
          tpsNum: tpsNum2,
          tickNum: tickNum2,
          energyNum: energyNum2,
          healthNum: healthNum2,
        },
        deltaTicksWindow2,
        pageErrorsCount: pageErrors.length,
      };
      observations.consoleLogs = pageLogs;

      await context.close();
    }

    // =========================================================================
    // Test 2: Negative Control 1 — Snake_case Contract Rejection
    // =========================================================================
    {
      const context = await browser.newContext();
      await installPausedClock(context);
      const page = await context.newPage();

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: snakeCaseWasmModule,
        }),
      );

      await page.goto(`${baseUrl}/`);
      const version = await page.textContent("#version");
      if (version !== "0.1.0-snake-case-control") {
        throw new Error(`Expected the legacy contract control, got '${version}'`);
      }

      // The first invalid stats window is caught by the real presentation error handler.
      const rendererStatus = page.locator("#renderer-status");
      await context.clock.runFor(600);
      // A later paint can clear the transient status between stats windows.
      const errorLog = await page.textContent("#log");
      const expectedError = "Presentation interrupted: Cannot read properties of undefined (reading 'toLocaleString')";
      const failure = errorLog.split("\n").find((line) => line.includes(expectedError));
      if (!failure) {
        throw new Error(`Snake_case negative control failed to report the missing agentCount: ${errorLog}`);
      }

      const popAfterFailure = await page.textContent("#metric-population");
      const failedSession = await rendererStatus.getAttribute("data-session-id");
      const failedTick = Number(await rendererStatus.getAttribute("data-snapshot-tick"));
      if (popAfterFailure !== "–" || failedSession !== "1002"
          || !Number.isSafeInteger(failedTick) || failedTick <= 0) {
        throw new Error(`Invalid population metric was published or the owner stalled: population=${popAfterFailure}, tick=${failedTick}`);
      }
      await page.evaluate(async () => {
        const control = await import("/pkg/scriptbots_web.js");
        control.restoreContract();
      });
      await context.clock.runFor(600);
      const recoveredTick = Number(await rendererStatus.getAttribute("data-snapshot-tick"));
      const recoveredPopulation = await page.textContent("#metric-population");
      if (!Number.isSafeInteger(recoveredTick) || recoveredTick <= failedTick || recoveredPopulation !== "256"
          || await rendererStatus.getAttribute("data-session-id") !== failedSession
          || await rendererStatus.getAttribute("data-presentation-state") !== null) {
        throw new Error(`Presentation failed to recover on the same owner: population=${recoveredPopulation}, tick=${recoveredTick}`);
      }

      observations.snakeCaseNegative = {
        passed: true,
        caughtError: failure,
        popRemainedPlaceholder: popAfterFailure === "–",
        failedTick,
        recoveredTick,
        recoveredPopulation,
      };

      await context.close();
    }

    // =========================================================================
    // Test 3: Negative Control 2 — Scheduling-Path First-Frame Defect Proof
    // =========================================================================
    {
      const context = await browser.newContext();
      await installPausedClock(context);
      const page = await context.newPage();

      await page.route("**/pkg/scriptbots_web.js", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/javascript; charset=utf-8",
          body: camelCaseWasmModule,
        }),
      );

      await page.goto(`${baseUrl}/`);

      // Sample strictly before the 500ms boundary from page init
      await context.clock.runFor(150);
      const earlyPop150 = await page.textContent("#metric-population");
      const earlyTps150 = await page.textContent("#metric-tps");
      if (earlyPop150 !== "–" || earlyTps150 !== "–") {
        throw new Error(
          `Premature stats update detected before 500ms at +150ms: pop=${earlyPop150}, tps=${earlyTps150}`,
        );
      }

      await context.clock.runFor(200);
      const earlyPop350 = await page.textContent("#metric-population");
      const earlyTps350 = await page.textContent("#metric-tps");
      if (earlyPop350 !== "–" || earlyTps350 !== "–") {
        throw new Error(
          `Premature stats update detected before 500ms at +350ms: pop=${earlyPop350}, tps=${earlyTps350}`,
        );
      }

      // Now advance across the 500ms threshold (+250ms, making +600ms total after page init)
      await context.clock.runFor(250);
      const popAfter500 = await page.textContent("#metric-population");
      const tpsAfter500 = await page.textContent("#metric-tps");

      if (popAfter500 === "–" || tpsAfter500 === "–") {
        throw new Error("Stats failed to update once 500ms boundary was reached");
      }

      observations.schedulingNegative = {
        passed: true,
        earlyChecks: [
          { at: "+150ms", pop: earlyPop150, tps: earlyTps150 },
          { at: "+350ms", pop: earlyPop350, tps: earlyTps350 },
        ],
        allSamplesRemainedPlaceholder: true,
        refreshedAfterBoundary: true,
        boundaryPop: popAfter500,
        boundaryTps: tpsAfter500,
      };

      await context.close();
    }

    // The production demo loads the exact generated package; no module replacement.
    {
      const context = await browser.newContext();
      const page = await context.newPage();
      const pageErrors = [];
      const consoleLogs = [];
      page.on("pageerror", (err) => pageErrors.push(err.message));
      page.on("console", (msg) => consoleLogs.push({ type: msg.type(), text: msg.text() }));
      const moduleUrl = `${baseUrl}/pkg/${packageInfo.moduleFile}`;
      const wasmUrl = `${baseUrl}/pkg/${packageInfo.wasmFile}`;
      const [moduleResponse, wasmResponse] = await Promise.all([
        page.waitForResponse(moduleUrl),
        page.waitForResponse(wasmUrl),
        page.goto(`${baseUrl}/`),
      ]);
      const loadedFiles = [];
      for (const [file, response] of [[packageInfo.moduleFile, moduleResponse], [packageInfo.wasmFile, wasmResponse]]) {
        const bytes = await response.body();
        const sha256 = createHash("sha256").update(bytes).digest("hex");
        if (response.status() !== 200 || sha256 !== packageInfo.files[file].sha256) {
          throw new Error(`Browser did not load the exact generated package bytes: ${file}`);
        }
        loadedFiles.push({ file, url: response.url(), status: response.status(), bytes: bytes.length, sha256 });
      }
      if (wasmResponse.headers()["content-type"] !== "application/wasm") {
        throw new Error("Packaged WASM must be served with its streaming MIME type");
      }
      const expectedVersion = `${packageInfo.manifest.name} ${packageInfo.manifest.version}`;
      await page.waitForFunction((version) => document.getElementById("version").textContent === version, expectedVersion);
      await page.waitForFunction(() => Number(document.getElementById("metric-tick").textContent.replaceAll(",", "")) > 0)
        .catch((error) => {
          console.error("Real packaged demo did not advance:", JSON.stringify({
            loadedFiles, pageErrors, consoleLogs,
          }));
          throw error;
        });
      const readMetrics = () => page.evaluate(() => Object.fromEntries(
        ["tick", "population", "tps", "energy", "health", "births", "deaths"].map((field) =>
          [field, document.getElementById(`metric-${field}`).textContent]),
      ));
      const window1 = await readMetrics();
      const firstTick = Number(window1.tick.replaceAll(",", ""));
      await page.waitForFunction((tick) => Number(document.getElementById("metric-tick").textContent.replaceAll(",", "")) > tick, firstTick);
      const window2 = await readMetrics();
      for (const window of [window1, window2]) {
        for (const value of Object.values(window)) {
          if (value.trim().length === 0 || !Number.isFinite(Number(value.replaceAll(",", "")))
              || Number(value.replaceAll(",", "")) < 0) {
            throw new Error(`Real packaged simulation produced an invalid DOM metric: ${JSON.stringify(window)}`);
          }
        }
        if (Number(window.tps) <= 0) throw new Error("Real packaged simulation did not advance its TPS window");
      }
      const api = await page.evaluate(async () => {
        const response = await fetch("/pkg/package.json", { signal: AbortSignal.timeout(30_000) });
        if (!response.ok) throw new Error("The exported package descriptor is unavailable");
        const manifest = await response.json();
        const wasm = await import(new URL(manifest.exports["."].import, response.url).href);
        await wasm.default();
        const options = { seed: 7, population: 8, seed_strategy: "none", snapshot_format: "json" };
        const steps = 2;
        const handle = wasm.init_sim(options);
        try {
          const initial = handle.snapshot();
          const advanced = handle.tick(steps);
          handle.reset(options.seed);
          const reset = handle.snapshot();
          if (initial.tick !== 0 || initial.summary.agentCount !== options.population
              || initial.agents.length !== options.population || advanced.tick !== initial.tick + steps
              || reset.tick !== initial.tick || reset.summary.agentCount !== options.population) {
            throw new Error("Packaged init/snapshot/tick/reset did not preserve their public contracts");
          }
          let unrepresentableTimeError = null;
          try {
            handle.drive(Number.MAX_SAFE_INTEGER / 1_000_000 + 1);
          } catch (error) {
            unrepresentableTimeError = String(error);
          }
          if (!unrepresentableTimeError?.includes("exact nanosecond range")
              || handle.snapshot().tick !== reset.tick) {
            throw new Error("Unrepresentable receipt time was not refused before scientific work");
          }
          const late = handle.drive(20_000);
          const afterLate = handle.snapshot();
          if (late.scientific_steps <= 0 || late.automatic_steps_skipped <= 0
              || late.automatic_steps_due !== late.scientific_steps + late.automatic_steps_skipped
              || afterLate.tick !== reset.tick + late.scientific_steps
              || handle.drive(20_000).scientific_steps !== 0) {
            throw new Error("Packaged host did not retain bounded catch-up and same-time idempotence");
          }
          let backwardsTimeError = null;
          try {
            handle.drive(19_999);
          } catch (error) {
            backwardsTimeError = String(error);
          }
          if (!backwardsTimeError?.includes("browser elapsed time moved backwards")
              || handle.snapshot().tick !== afterLate.tick
              || handle.drive(20_000).scientific_steps !== 0) {
            throw new Error("Packaged host admitted a clock rewind or changed science after refusal");
          }
          let invalidGeometryError = null;
          try {
            const invalid = wasm.init_sim({ ...options, world_width: initial.world.width + 1 });
            invalid.free();
            throw new Error("Packaged initialization admitted invalid food-grid geometry");
          } catch (error) {
            invalidGeometryError = error.message;
            if (invalidGeometryError !== "invalid configuration: world_width must be divisible by food_cell_size") {
              throw error;
            }
          }
          return {
            package: { name: manifest.name, version: manifest.version, exports: manifest.exports },
            options, steps,
            initial: { tick: initial.tick, summary: initial.summary, agentCount: initial.agents.length },
            advanced: { tick: advanced.tick, summary: advanced.summary, agentCount: advanced.agents.length },
            reset: { tick: reset.tick, summary: reset.summary, agentCount: reset.agents.length },
            boundedCatchUp: { receipt: late, observedTick: afterLate.tick, unrepresentableTimeError, backwardsTimeError },
            invalidGeometryError,
          };
        } finally {
          handle.free();
        }
      });
      if (pageErrors.length !== 0 || consoleLogs.some((entry) => entry.text.includes("Failed to initialise wasm module"))) {
        throw new Error(`Real packaged demo failed: ${JSON.stringify({ pageErrors, consoleLogs })}`);
      }
      // A threshold above the live population must stop the actual owner at a completed tick.
      await page.locator("#pause-rule-population").fill("4294967295");
      await page.locator("#pause-rule-apply").click();
      await page.waitForFunction(() => /^Tick \d+: population \d+ at or below 4294967295$/.test(
        document.getElementById("pause-rule-reason").textContent));
      const populationTrigger = await page.textContent("#pause-rule-reason");
      await page.locator("#checkpoint-browser-save").click();
      await page.waitForFunction(() => document.getElementById("checkpoint-browser-status").textContent
        .startsWith("Saved continuation in this browser:"));
      await page.evaluate(() => {
        for (const hidden of [true, false]) {
          Object.defineProperty(document, "hidden", { configurable: true, value: hidden });
          document.dispatchEvent(new Event("visibilitychange"));
        }
      });
      if (await page.textContent("#pause-rule-reason") !== populationTrigger) {
        throw new Error("Changing tab visibility cleared the automatic pause before Run");
      }
      await page.locator("#pause-rule-run").click();
      const triggerTick = Number(/^Tick (\d+)/.exec(populationTrigger)[1]);
      await page.waitForFunction((tick) =>
        document.getElementById("pause-rule-reason").textContent === "Running."
        && Number(document.getElementById("metric-tick").textContent.replaceAll(",", "")) > tick + 1, triggerTick);
      await page.locator("#pause-rule-pause").click();
      // The metric table can lag the owner. Read the exact status tick for the Step assertion.
      const pausedAt = Number(await page.locator("#local-owner-state").getAttribute("data-tick"));
      await page.locator("#pause-rule-step").click();
      const steppedTo = Number(await page.locator("#local-owner-state").getAttribute("data-tick"));
      if (steppedTo !== pausedAt + 1 || await page.textContent("#pause-rule-reason") !== "Paused.") {
        throw new Error(`Manual Step did not preserve a paused owner at exactly the next tick: ${pausedAt} → ${steppedTo}`);
      }
      await page.locator("#checkpoint-browser-restore").click();
      await page.waitForFunction((tick) => document.getElementById("checkpoint-browser-status").textContent
        === `Restored browser continuation at tick ${tick}; paused.`, triggerTick);
      const restoredReason = await page.textContent("#pause-rule-reason");
      if (restoredReason !== populationTrigger || await page.locator("#pause-rule-population").inputValue() !== "4294967295"
          || !await page.locator("#pause-rule-run").isEnabled()) {
        throw new Error("Restoring the paused continuation lost its trigger boundary, threshold or Run override");
      }
      await context.close();

      // Real package and production main.js, with RAF held by the browser test.
      // No simulation/module replacement: a render-authorized tick throws.
      const clockContext = await browser.newContext();
      await installPausedClock(clockContext);
      await clockContext.addInitScript(() => {
        window.__heldFrames = [];
        window.requestAnimationFrame = (callback) => window.__heldFrames.push(callback);
      });
      const clockPage = await clockContext.newPage();
      const clockErrors = [];
      clockPage.on("pageerror", (error) => clockErrors.push(error.message));
      await clockPage.goto(`${baseUrl}/`);
      await clockPage.waitForFunction((version) => document.getElementById("version").textContent === version, expectedVersion);
      await clockPage.evaluate(async () => {
        const wasm = await import("/pkg/scriptbots_web.js");
        const frame = wasm.SimHandle.prototype.frame;
        wasm.SimHandle.prototype.frame = function () {
          window.__clockHandle = this;
          return frame.call(this);
        };
        wasm.SimHandle.prototype.tick = function () {
          throw new Error("RAF attempted to authorize scientific work");
        };
        const setSpeed = wasm.SimHandle.prototype.setSpeed;
        window.__clockSpeedCommands = [];
        wasm.SimHandle.prototype.setSpeed = function (speed) {
          const status = setSpeed.call(this, speed);
          window.__clockSpeedCommands.push({ now: performance.now(), speed, status });
          return status;
        };
        const drive = wasm.SimHandle.prototype.drive;
        window.__clockDrives = [];
        wasm.SimHandle.prototype.drive = function (now) {
          const receipt = drive.call(this, now);
          window.__clockDrives.push({ now, receipt });
          if (window.__clockDrives.length > 8) window.__clockDrives.shift();
          return receipt;
        };
      });
      await clockContext.clock.runFor(600);
      const clockBefore = await clockPage.evaluate(() => {
        if (window.__heldFrames.length !== 1) throw new Error("Expected one outstanding presentation callback");
        window.__heldFrames.shift()(performance.now());
        return window.__clockHandle.snapshot().tick;
      });
      if (clockBefore <= 0) throw new Error("Science did not advance while RAF was held");
      const firstPresentedTps = Number(await clockPage.textContent("#metric-tps"));
      if (!Number.isFinite(firstPresentedTps) || firstPresentedTps <= 0) {
        throw new Error("First delayed presentation omitted the already observed science interval from TPS");
      }
      await clockContext.clock.runFor(300);
      const clockAfter = await clockPage.evaluate(() => {
        const before = window.__clockHandle.snapshot().tick;
        for (let index = 0; index < 120; index += 1) {
          window.__heldFrames.shift()(performance.now());
        }
        const after = window.__clockHandle.snapshot().tick;
        if (after !== before) throw new Error("Extra presentation callbacks advanced science");
        const speed = document.getElementById("steps-per-frame");
        speed.value = "0";
        speed.dispatchEvent(new Event("input", { bubbles: true }));
        return { before, after, pausedTick: window.__clockHandle.snapshot().tick };
      });
      if (clockAfter.before <= clockBefore) throw new Error("Independent timer stopped with RAF held");
      await clockContext.clock.runFor(300);
      const pausedTick = await clockPage.evaluate(() => window.__clockHandle.snapshot().tick);
      if (pausedTick !== clockAfter.pausedTick) throw new Error("Zero speed did not pause science");
      await clockPage.evaluate(() => {
        const speed = document.getElementById("steps-per-frame");
        speed.value = "2";
        speed.dispatchEvent(new Event("input", { bubbles: true }));
        Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
        document.dispatchEvent(new Event("visibilitychange"));
      });
      await clockContext.clock.runFor(5_000);
      const hiddenTick = await clockPage.evaluate(() => window.__clockHandle.snapshot().tick);
      if (hiddenTick !== pausedTick) throw new Error("Hidden page accrued scientific work");
      await clockPage.evaluate(() => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => false });
        document.dispatchEvent(new Event("visibilitychange"));
      });
      await clockContext.clock.runFor(100);
      const resumedTick = await clockPage.evaluate(() => window.__clockHandle.snapshot().tick);
      if (resumedTick <= hiddenTick || clockErrors.length !== 0) {
        const clockState = await clockPage.evaluate(() => ({
          now: performance.now(),
          hidden: document.hidden,
          speed: document.getElementById("steps-per-frame").value,
          commands: window.__clockSpeedCommands,
          drives: window.__clockDrives,
          log: document.getElementById("log").textContent,
        }));
        throw new Error(`Independent browser clock did not resume cleanly: ${JSON.stringify({ hiddenTick, resumedTick, clockErrors, clockState })}`);
      }
      await clockContext.close();

      // The same actual glue must refuse an invalid WASM version, rather than
      // allowing the DOM fixture to stand in for a compiled module.
      const corruptContext = await browser.newContext();
      const corruptPage = await corruptContext.newPage();
      const corruptConsole = [];
      let corruptRequests = 0;
      corruptPage.on("console", (msg) => corruptConsole.push({ type: msg.type(), text: msg.text() }));
      await corruptPage.route(wasmUrl, (route) => {
        corruptRequests += 1;
        return route.fulfill({ status: 200, contentType: "application/wasm", body: Buffer.from([0, 97, 115, 109, 255, 255, 255, 255]) });
      });
      await corruptPage.goto(`${baseUrl}/`);
      await corruptPage.waitForFunction(() => document.getElementById("log").textContent.includes("Bootstrap failed:"));
      const corruptDom = await corruptPage.evaluate(() => ({
        version: document.getElementById("version").textContent,
        tick: document.getElementById("metric-tick").textContent,
        population: document.getElementById("metric-population").textContent,
        log: document.getElementById("log").textContent,
      }));
      if (corruptRequests !== 1 || corruptDom.version !== "initializing…" || corruptDom.tick !== "–"
          || corruptDom.population !== "–" || !corruptConsole.some((entry) =>
            entry.type === "error" && entry.text.includes("Failed to initialise wasm module") && entry.text.includes("CompileError"))) {
        throw new Error(`Corrupt packaged WASM did not fail at bootstrap: ${JSON.stringify({ corruptRequests, corruptDom, corruptConsole })}`);
      }
      await corruptContext.close();
      const checkpointContinuation = await runCheckpointJourney(browser, baseUrl, packageInfo.moduleFile);
      observations.realPackage = {
        passed: true,
        directory: packageDir,
        name: packageInfo.manifest.name,
        version: packageInfo.manifest.version,
        exports: packageInfo.manifest.exports,
        types: packageInfo.typesFile,
        files: packageInfo.files,
        loadedFiles,
        window1, window2, api, pageErrors, consoleLogs,
        checkpointContinuation,
        pauseRules: { populationTrigger, triggerTick, manuallyPausedTick: pausedAt, steppedTo, restoredReason },
        independentClock: {
          passed: true, clockBefore, firstPresentedTps, clockAfter, pausedTick, hiddenTick, resumedTick,
          heldRaf: true, extraPresentations: 120, clockErrors,
          visibilityControl: "visibilitychange with injected document.hidden; not an OS suspension proof",
        },
        corruptedWasmNegative: { passed: true, requests: corruptRequests, dom: corruptDom, consoleLogs: corruptConsole },
      };
    }

    // All tests passed successfully!
    const caseNames = ["camelCasePositive", "snakeCaseNegative", "schedulingNegative", "realPackage"];
    if (!caseNames.every((name) => observations[name]?.passed === true)) {
      throw new Error("A required browser case has no successful observation");
    }
    const result = {
      schema: "scriptbots.browser-stats-dom.v1",
      timestamp: new Date().toISOString(),
      status: "pass",
      browser: { version: browser.version(), executable: process.env.SCRIPTBOTS_CHROMIUM_EXECUTABLE || null },
      cases_passed: caseNames.length,
      cases_failed: 0,
      observations,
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
