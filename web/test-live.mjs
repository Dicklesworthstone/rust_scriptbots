// Run with DSR against a staged directory or the deployed HTTPS site.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, resolve, sep } from "node:path";
import { once } from "node:events";

const [target, output] = process.argv.slice(2);
assert(target && output, "Usage: node web/test-live.mjs STAGED_DIRECTORY_OR_HTTPS_URL NEW_EVIDENCE_DIRECTORY");
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.SCRIPTBOTS_PLAYWRIGHT ?? "playwright");
const mime = {
  ".html": "text/html; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
  ".json": "application/json", ".wasm": "application/wasm", ".txt": "text/plain; charset=utf-8",
  ".png": "image/png", ".webp": "image/webp", ".ttf": "font/ttf", ".woff2": "font/woff2",
  ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".ico": "image/x-icon", ".webmanifest": "application/manifest+json",
};
const alternateAsset = "/assets/native/field-11.bin.gz";
const startupId = "long-meadow-42";
const startupAsset = "/assets/presets/" + startupId + ".sbworld";
const previousOpeningAsset = "/assets/presets/full-meadow-42.sbworld";
const startupTick = 31_750_000n;
const startupTitle = "Evolved Meadow · Long run";
const startupLiving = "348";
const startupGrid = [480, 240];
const startupTerrain = [6000 / 44, 3000 / 44];

async function serve(directory, alternateResponse) {
  const root = resolve(directory);
  const lines = (await readFile(resolve(root, "_headers"), "utf8")).split("\n");
  const headers = Object.fromEntries(lines.filter((line) => /^  [\w-]+:/.test(line)).map((line) => {
    const colon = line.indexOf(":");
    return [line.slice(2, colon), line.slice(colon + 1).trim()];
  }));
  const server = createServer(async (request, response) => {
    let requestPath = new URL(request.url, "http://localhost").pathname;
    if (requestPath.endsWith("/")) requestPath += "index.html";
    const path = resolve(root, "." + requestPath);
    if (!path.startsWith(root + sep)) { response.writeHead(403).end(); return; }
    try {
      if (requestPath.endsWith(alternateAsset)) await alternateResponse;
      const data = await readFile(path);
      response.writeHead(200, { ...headers, "Content-Type": mime[extname(path)] ?? "application/octet-stream" });
      response.end(data);
    } catch {
      response.writeHead(404, { ...headers, "Content-Type": "text/html; charset=utf-8" });
      response.end(await readFile(resolve(root, "404.html")));
    }
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return { server, url: `http://127.0.0.1:${server.address().port}/` };
}

const distance = (a, b) => Math.hypot(...a.map((value, i) => value - b[i]));
await mkdir(output);
const hosted = /^https:\/\//.test(target);
let releaseAlternate;
const alternateResponse = new Promise((resolve) => { releaseAlternate = resolve; });
const { server, url } = hosted ? { url: new URL(target).href } : await serve(target, alternateResponse);
const errors = [];
const requests = new Set();
let alternateRequests = 0;
let startupRequests = 0;
const screenshots = [];
let browser;
let page;
let entry;

async function waitRead(predicate, argument) {
  // Playwright's in-page polling tests promise objects before they resolve.
  if (predicate.constructor.name === "AsyncFunction") {
    const until = Date.now() + 15_000;
    while (Date.now() < until) {
      const value = await page.evaluate(predicate, argument);
      if (value) return value;
      await page.waitForTimeout(40);
    }
    throw new Error("Timed out waiting for browser state: " + predicate);
  }
  const handle = await page.waitForFunction(predicate, argument, { timeout: 15_000 });
  return handle.jsonValue();
}

function observe(probe) {
  return page.evaluate(async ({ entry, probe }) => (await import(entry)).observeMeadow(probe), { entry, probe });
}

async function showView(name) {
  const before = (await observe()).submittedViewRevision;
  const cameraMenu = page.locator("#camera-menu");
  if (await cameraMenu.isVisible() && await cameraMenu.getAttribute("aria-expanded") === "false") await cameraMenu.click();
  await page.getByRole("button", { name, exact: true }).click();
  await waitRead(async ({ entry, revision }) => {
    const { observeMeadow } = await import(entry);
    return observeMeadow()?.submittedViewRevision > revision;
  }, { entry, revision: before });
  return observe();
}

async function tick() { return BigInt(await page.locator("#field").getAttribute("data-tick")); }

async function replayTick() {
  const value = await waitRead(async (entry) => {
    const { observeMeadow } = await import(entry);
    const tick = observeMeadow()?.presentedTick;
    if (!tick) return false;
    const label = "Tick " + new Intl.NumberFormat().format(BigInt(tick));
    return document.querySelector("#replay-strip:not([hidden]) input")?.getAttribute("aria-valuetext") === label && tick;
  }, entry);
  return BigInt(value);
}

async function presentedAt(tick) {
  return waitRead(async ({ entry, expected }) => {
    const { observeMeadow } = await import(entry);
    const state = observeMeadow();
    return state?.presentedTick === expected ? state : false;
  }, { entry, expected: String(tick) });
}

function assertSameVisibleCreatures(actual, expected, message) {
  assert.deepEqual(actual.map(({ uid }) => uid), expected.map(({ uid }) => uid), message);
  for (const [index, point] of actual.entries()) {
    const reference = expected[index];
    // Remounting the same view can round projection arithmetic differently.
    assert(Math.hypot(point.x - reference.x, point.y - reference.y) < 1e-6
      && Math.abs(point.depth - reference.depth) < 1e-9, message + " · creature " + point.uid);
  }
}

async function save(name, selector) {
  if (entry && name !== "failure.png") {
    await page.evaluate(async (entry) => (await import(entry)).waitForMeadowPaint(), entry);
  } else if (!entry) {
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }
  const surface = selector ? page.locator(selector) : page;
  await surface.screenshot({ path: resolve(output, name) });
  screenshots.push(name);
}

async function drag(x, y, dx, dy, button, modifiers = []) {
  for (const modifier of modifiers) await page.keyboard.down(modifier);
  await page.mouse.move(x, y);
  await page.mouse.down({ button });
  await page.mouse.move(x + dx, y + dy, { steps: 8 });
  await page.mouse.up({ button });
  for (const modifier of modifiers) await page.keyboard.up(modifier);
}

async function followVisibleCreature(rect) {
  const candidates = (await observe()).visible
    .filter((point) => point.y > rect.y + 88 && point.y < rect.y + rect.height - 30)
    .sort((a, b) => a.depth - b.depth);
  const available = await page.evaluate((points) => points.filter(({ x, y }) =>
    document.elementFromPoint(x, y)?.id === "scene"), candidates);
  for (const point of available.slice(0, 12)) {
    await page.mouse.click(point.x, point.y);
    const state = await observe();
    if (state.following) return state;
  }
  throw Error("An actual pixel click did not follow a visible creature");
}

try {
  browser = await chromium.launch({
    executablePath: process.env.SCRIPTBOTS_CHROMIUM,
    headless: true,
    args: process.env.SCRIPTBOTS_SOFTWARE_GPU === "1"
      ? ["--use-angle=swiftshader", "--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"]
      : [],
  });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  page = await context.newPage();
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (event) => { if (event.type() === "error") errors.push(event.text()); });
  context.on("request", (request) => {
    requests.add(request.url());
    const { pathname } = new URL(request.url());
    if (pathname.endsWith(alternateAsset)) alternateRequests++;
    if (pathname.endsWith(startupAsset)) startupRequests++;
  });
  const response = await page.goto(url, { waitUntil: "domcontentloaded", timeout: 30_000 });
  assert.equal(response.status(), 200);
  entry = await page.locator('script[type=module][src$="/app.mjs"]').getAttribute("src");
  assert.match(entry, /^\/releases\/[a-f0-9]{40}\/app\.mjs$/);
  await waitRead((start) => {
    const field = document.getElementById("field");
    const status = document.getElementById("status");
    if (status.dataset.tone === "error") throw Error(document.getElementById("scene-detail").textContent);
    return field.dataset.renderer && BigInt(field.dataset.tick) >= BigInt(start) + 12n;
  }, String(startupTick));
  if (!hosted) {
    assert.equal(await page.locator("#field").getAttribute("data-scenario-assets"), "loading",
      "Meadow must present and run while the alternate field response is held");
    releaseAlternate();
  }
  assert.equal(new URL(page.url()).pathname, new URL(url).pathname, "The simulator navigated away from the landing page");
  assert.equal(await page.locator("#field-title").innerText(), startupTitle,
    "The landing page must continue the evolved population");
  assert.equal(await page.locator('dl[aria-label="The simulation in numbers"] dd b').first().innerText(), startupLiving,
    "The public opening census must match the checkpoint");
  assert.equal(await page.locator("#field").getAttribute("data-solid-bodies"), "true",
    "The landing page must use solid creature bodies");
  const evolved = await observe();
  assert.equal(evolved.surface, "desktop");
  assert.deepEqual(evolved.grid, startupGrid);
  assert(distance(evolved.terrain, startupTerrain) < 1e-9, "The opening Meadow must use the full default map");
  assert(evolved.visible.length >= 3, "The opening camera must frame several evolved creatures");
  const apps = page.locator("#native-apps");
  assert.deepEqual(await apps.locator("a").evaluateAll((links) => links.map((a) => a.getAttribute("href"))), [
    "https://apps.apple.com/us/app/scriptbots-artificial-life/id6843899969?mt=12",
    "https://downloads.scriptbots.org/ScriptBots-0.1.0-arm64.dmg",
    "./play/",
  ]);
  await save("scriptbots-site-desktop.png");
  await save("scriptbots-apps-desktop.png", "#native-apps");
  await page.locator("#plate-image").evaluate((image) => image.decode());
  await page.getByRole("button", { name: "Creatures", exact: true }).click();
  await waitRead(() => document.querySelector("#plate-image").currentSrc.endsWith("/creatures.webp"));
  await page.locator("#plate-image").evaluate((image) => image.decode());
  assert.equal(await page.getByRole("button", { name: "Creatures", exact: true }).getAttribute("aria-pressed"), "true");
  await page.getByRole("button", { name: "The field", exact: true }).click();
  await waitRead(() => document.querySelector("#plate-image").currentSrc.endsWith("/field.webp"));
  await page.locator("#plate-image").evaluate((image) => image.decode());
  await page.setViewportSize({ width: 440, height: 763 });
  const layout = await page.evaluate(() => ({
    width: document.documentElement.scrollWidth,
    hero: document.querySelector("#field").getBoundingClientRect().top,
    title: document.querySelector("#hero-title").getBoundingClientRect().top,
  }));
  assert.equal(layout.width, 440, "The homepage overflows on a phone");
  assert(layout.hero < layout.title, "The live field needs to be first on a phone");
  await page.evaluate(() => window.scrollTo(0, 0));
  await save("scriptbots-site-mobile.png");
  await save("scriptbots-apps-mobile.png", "#native-apps");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.setViewportSize({ width: 1440, height: 1000 });
  await waitRead(() => {
    const { scenarioAssets, presets } = document.getElementById("field").dataset;
    return scenarioAssets === "ready" && presets === "ready";
  });
  await context.setOffline(true);
  const evolvedBefore = await tick();
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) > BigInt(start), String(evolvedBefore));
  await page.getByRole("button", { name: "Replay", exact: true }).click();
  const replaySlider = page.getByRole("slider", { name: "Captured world state" });
  assert(await replaySlider.isVisible());
  await replaySlider.press("Home");
  const firstReplayTick = await replayTick();
  const liveDuringReplay = await tick();
  assert(firstReplayTick < liveDuringReplay, "The replay must show a captured tick older than the live owner");
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) > BigInt(start), String(liveDuringReplay));
  assert.equal(await replayTick(), firstReplayTick, "The live owner replaced the reviewed frame");
  await page.getByRole("button", { name: "Next captured state" }).click();
  const nextReplayTick = await replayTick();
  assert(nextReplayTick > firstReplayTick, "Replay's forward step did not present a newer capture");
  await showView("Isometric");
  assert.equal(await replayTick(), nextReplayTick, "A camera gesture replaced the replayed tick");
  assert.equal(await page.locator(".field-badge").isVisible(), false, "The live viewport badge showed over the replay");
  await save("workbench-replay.png", "#field");
  const highlights = page.locator("#replay-highlights");
  const moments = page.locator("#replay-moments");
  assert(await highlights.isEnabled(), "The running Meadow did not record highlights");
  const priorFocus = (await observe()).focus;
  await highlights.click();
  await moments.getByRole("combobox").selectOption("graze");
  const eventSlider = moments.getByRole("slider", { name: "Event in this category" });
  await eventSlider.press("Home");
  assert.match(await moments.getByRole("status").textContent(), /^1\//);
  await eventSlider.press("End");
  const detail = await moments.getByRole("status").textContent();
  const eater = detail.match(/Eater #(\d+)/)?.[1];
  const eventTick = BigInt(detail.match(/Event ([\d,]+)/)[1].replaceAll(",", ""));
  assert(eater, detail);
  const afterTick = await replayTick();
  assert(afterTick >= eventTick, detail);
  assert(distance((await observe()).focus, priorFocus) > 0.001, "The event site did not move the camera");
  await save("meadow-highlight-site.png", "#field");
  await moments.getByRole("button", { name: "Before" }).click();
  assert(await replayTick() < eventTick, "Before must be strictly earlier than the event");
  await moments.getByRole("button", { name: "After" }).click();
  assert.equal(await replayTick(), afterTick);
  await moments.getByRole("button", { name: "Inspect" }).click();
  const inspected = await waitRead(async ({ entry, eater }) => {
    const state = (await import(entry)).observeMeadow();
    return state.selection === eater && state.following && state.visible.some((point) => point.uid === eater) && state;
  }, { entry, eater });
  assert.equal(inspected.presentedTick, String(afterTick));
  await save("meadow-highlights.png", "#field");
  await page.setViewportSize({ width: 440, height: 763 });
  await save("meadow-highlights-mobile.png", "#field");
  assert(await moments.evaluate((el) => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().bottom <= innerHeight));
  const visibleEater = (await observe()).visible.find((point) => point.uid === eater);
  assert(visibleEater && await page.evaluate(({ x, y }) => [-48, 0, 60].every((dy) =>
    document.elementFromPoint(x, y + dy)?.id === "scene"), visibleEater),
  "Phone replay covers the followed creature");
  assert.equal(await replayTick(), afterTick);
  assert(await tick() > liveDuringReplay, "The live owner stopped while inspecting an event");
  await page.setViewportSize({ width: 1440, height: 1000 });
  console.log("Offline highlight", detail, "inspected at", afterTick, "live tick", await tick());
  await page.getByRole("button", { name: "Return to live field" }).click();
  assert(await moments.isHidden());
  await replaySlider.waitFor({ state: "hidden" });
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(({ start, living }) => document.getElementById("field").dataset.tick === start
    && document.getElementById("population").textContent === living, { start: String(startupTick), living: startupLiving });
  await waitRead(() => document.getElementById("diet-hunters").textContent === "46"
    && document.getElementById("diet-grazers").textContent === "297");
  assert(await page.getByRole("button", { name: "Replay", exact: true }).isDisabled(), "Reset kept the previous world's captures");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((next) => document.getElementById("field").dataset.tick === next, String(startupTick + 1n));
  console.log("Full-field Meadow opened already evolved and running, continued offline, then reset to the exact saved census.");
  await context.setOffline(false);

  // Keep the original terrain and controls coverage on the explicit founder scenario.
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Scenario", { exact: true }).selectOption("evolution_meadow_v1");
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "0"
    && document.getElementById("field-title").textContent === "Evolution Meadow");
  // A deterministic, always-active threshold exercises the owner at a real 32× boundary.
  const beforeRules = await page.locator("#field").getAttribute("data-publication");
  await page.locator("#pause-population").fill("4294967295");
  await page.getByRole("button", { name: "Apply pause rules" }).click();
  await waitRead((previous) => document.getElementById("field").dataset.publication !== previous
    && document.getElementById("pause-rules-result").textContent === "Pause rules applied.", beforeRules);
  await page.locator("#pause-population").fill("0");
  assert.equal(await page.locator("#pause-rules-result").textContent(), "", "An edit retained stale confirmation");
  await page.locator("#pause-population").fill("4294967295");
  await page.getByRole("button", { name: "Fast-forward", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "1"
    && document.getElementById("run").textContent === "Run"
    && !document.getElementById("pause-reason").hidden);
  const triggerReason = await page.locator("#pause-reason").textContent();
  const stoppedPopulation = Number((await page.locator("#population").textContent()).replaceAll(",", ""));
  assert.equal(triggerReason, "Tick 1: population " + stoppedPopulation + " at or below 4294967295");
  await page.getByRole("button", { name: "Show field", exact: true }).click();
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Save format").selectOption("owner");
  const [triggerCut] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Save checkpoint" }).click(),
  ]);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await waitRead(() => BigInt(document.getElementById("field").dataset.tick) > 2n);
  assert(await page.locator("#pause-reason").isHidden(), "Run kept the prior trigger latched");
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  const manuallyPaused = await tick();
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((next) => document.getElementById("field").dataset.tick === next, String(manuallyPaused + 1n));
  assert(await page.locator("#pause-reason").isHidden(), "Manual Step reported an automatic trigger");
  const triggerFile = await triggerCut.path();
  assert(triggerFile, "Chromium did not save the triggered continuation");
  const preRestore = await page.locator("#field").getAttribute("data-world");
  await page.locator("#checkpoint-file").setInputFiles(triggerFile);
  await waitRead(({ preRestore, triggerReason }) => document.getElementById("field").dataset.world !== preRestore
    && document.getElementById("field").dataset.tick === "1"
    && document.getElementById("pause-reason").textContent === triggerReason, { preRestore, triggerReason });
  assert.equal(await page.locator("#pause-population").inputValue(), "4294967295");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await waitRead(() => BigInt(document.getElementById("field").dataset.tick) > 2n);
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "0"
    && document.getElementById("field-title").textContent === "Evolution Meadow");
  assert.equal(await page.locator("#pause-population").inputValue(), "");
  console.log("Automatic population pause at tick 1, Run override, manual Step and continuation restore passed.");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await waitRead(() => BigInt(document.getElementById("field").dataset.tick) >= 12n);
  const initial = await observe();
  assert.equal(initial.route, "general-webgpu");
  assert.equal(initial.projection, "perspective");
  assert(initial.presentedRenders > 0 && initial.nativeDrawCalls > 0);
  assert(initial.terrain.every((size) => size > 60));
  assert.equal(initial.surface, "desktop", "Meadow did not select the native terrain matching its actual tiles");
  assert.deepEqual(initial.grid, [480, 240], "Meadow height geometry differs from the desktop mesh");
  await page.evaluate(() => window.scrollTo(0, 0));
  const heroField = await page.locator("#scene").boundingBox();
  const heroTitle = await page.locator("#hero-title").boundingBox();
  assert(heroField.width >= 760 && heroField.y >= 0 && heroField.y + heroField.height <= 1000, "The live field must fit the first desktop viewport");
  assert(heroTitle.x + heroTitle.width <= heroField.x, "The hero copy and the live field must sit side by side on desktop");
  const beforeFull = await tick();
  await page.getByRole("button", { name: "Full window", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.expanded === "true");
  await page.keyboard.press("Escape");
  await waitRead(() => document.getElementById("field").dataset.expanded === "false");
  assert.equal(await page.evaluate(() => document.activeElement.id), "expand", "Leaving the full window lost keyboard focus");
  await page.getByRole("button", { name: "Open the full window", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.expanded === "true");
  await page.goBack();
  await waitRead(() => document.getElementById("field").dataset.expanded === "false");
  assert.equal(new URL(page.url()).pathname, new URL(url).pathname, "Back from the full window left the page");
  await page.getByRole("button", { name: "Full window", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.expanded === "true");
  assert(await tick() >= beforeFull, "The full window restarted the world");
  assert.equal(await page.locator("header.top").evaluate((header) => header.inert), true, "The page behind the full window stays focusable");
  await waitRead(() => {
    const area = document.getElementById("scene").getBoundingClientRect();
    return area.x === 0 && area.y === 0 && area.width === 1440 && area.height === 1000;
  });
  console.log("Hero frame " + Math.round(heroField.width) + "×" + Math.round(heroField.height) + "; the full window opens and closes by button, Escape and Back");
  assert(Number(await page.locator("#population").innerText()) >= 10);
  await save("meadow-live.png");
  console.log(`Live scene: ${browser.version()}, ${initial.route}, tick ${initial.tick}, ${initial.nativeDrawCalls} native draw calls`);

  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  const paused = await tick();
  await page.waitForTimeout(280);
  assert.equal(await tick(), paused, "Pause must hold the scientific tick");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) > BigInt(start), String(paused));
  assert.equal(await tick(), paused + 1n, "Step must advance exactly one tick");

  const rect = await page.locator("#scene").boundingBox();
  const x = rect.x + rect.width * .51;
  const y = rect.y + rect.height * .58;
  const anchor = (await observe({ pointer: [x, y] })).groundPoint;
  assert(anchor, "The orbit test must grab actual terrain");
  await drag(x, y, 96, -23, "left");
  const orbit = await observe({ world: anchor });
  assert(distance(initial.rotation, orbit.rotation) > .15, "Left-drag did not orbit");
  assert.equal(orbit.selection, null);
  assert(Math.hypot(orbit.projectedPoint.x - x, orbit.projectedPoint.y - y) < 1, "The orbit pivot slipped from the grab point");
  await drag(x, y, 60, 25, "right");
  const panned = await observe();
  assert(distance(orbit.position, panned.position) > 1, "Right-drag did not pan");
  assert(distance(orbit.rotation, panned.rotation) < .0001, "Pan changed orientation");
  await page.mouse.move(x, y);
  await page.mouse.wheel(0, -180);
  await page.waitForTimeout(160);
  const zoomed = await observe();
  assert(zoomed.range < panned.range * .87, "Wheel did not zoom in");
  await drag(x, y, 0, 42, "left", ["Alt"]);
  const dolly = await observe();
  assert(dolly.range > zoomed.range * 1.2, "Alt-drag did not dolly");
  await drag(x, y, 40, 0, "left", ["Control"]);
  const precise = await observe();
  assert(distance(dolly.rotation, precise.rotation) > .01 && distance(dolly.rotation, precise.rotation) < .053);
  const overhead = await showView("Overhead");
  assert.equal(await page.locator("#overhead").getAttribute("aria-pressed"), "true");
  assert.equal(overhead.projection, "orthographic");
  await save("meadow-overhead.png");
  const framed = await showView("Frame world");
  assert(distance(overhead.rotation, framed.rotation) > .15, "Frame world did not change the view");
  const iso = await showView("Isometric");
  assert.equal(iso.projection, "orthographic");
  const spans = iso.position.map((coordinate, axis) => Math.abs(coordinate - iso.focus[axis]));
  assert(Math.max(...spans) - Math.min(...spans) < .0001, "Isometric view lacks equal axis angles");
  await save("meadow-isometric.png");
  let foundWater = false;
  await showView("Overhead");
  for (const x of [.21, .29, .38, .51, .67, .77, .82]) {
    for (const y of [.20, .35, .51, .66, .78]) {
      const water = (await observe({ pointer: [rect.x + rect.width * x, rect.y + rect.height * y] })).groundPoint;
      if (water && Math.abs(water[1] - initial.waterLevel) < .022) {
        foundWater = true;
        break;
      }
    }
    if (foundWater) break;
  }
  assert(foundWater, "The desktop water geometry is not a usable orbit pivot");
  await showView("Low");
  console.log("Pause, single-step, orbit, right-drag, wheel, Alt, Ctrl and camera presets passed");

  const selected = await followVisibleCreature(rect);
  await page.getByRole("heading", { name: `Creature ${selected.selection}`, exact: true }).waitFor();
  assert.equal(await page.locator("#follow").getAttribute("aria-pressed"), "true");
  await waitRead(() => document.querySelectorAll("#actuators .signal").length === 7);
  assert.equal(await page.locator("#eye-grid > div").count(), 4);
  assert.equal(await page.locator("#eye-grid canvas").count(), 4);
  assert.match(await page.locator("#eye-grid > div").first().getAttribute("title"), /Aim.*View ±.*Density.*RGB/);
  assert.equal(await page.locator("#wheel-requests .signal").count(), 2);
  await waitRead(() => document.querySelectorAll("#sensors .signal").length === 9);
  await waitRead(() => Boolean(document.querySelector("#brain-activity p")?.textContent.trim()));
  assert(await page.locator("#brain-activity p").isVisible(), "The recorded brain read did not report a typed outcome");
  assert.match(await page.locator("#brain-model").textContent(), /^(MLP|DWRAON|Assembly) brain$/);
  // The genome is read on demand, a checked page at a time.
  await page.locator("#genome-details summary").click();
  await waitRead(() => !document.getElementById("genome-content").hidden);
  assert.match(await page.locator("#genome-status").textContent(), /^(MLP|DWRAON|Assembly) brain · generation \d+ · (3,000|200) genes$/);
  assert.equal(await page.locator("#genome-loci tr").count(), 64);
  await page.locator("#genome-locus-next").click();
  await waitRead(() => document.getElementById("genome-locus-page").textContent.startsWith("65–128 of "));
  assert.equal(await page.locator("#genome-loci tr").first().locator("td").first().textContent(), "64");
  await page.locator("#genome-details summary").click();
  await waitRead(() => {
    const { scenarioAssets, studyReady, presets } = document.getElementById("field").dataset;
    return scenarioAssets === "ready" && studyReady === "true" && presets === "ready";
  });
  await context.setOffline(true);
  // This probe is intentionally routed through a fresh URL and bypasses the disk cache.
  const offline = await page.evaluate(async () => {
    try {
      await fetch(`/build.json?offline-probe=${Date.now()}`, { cache: "no-store" });
      return false;
    } catch {
      return !navigator.onLine;
    }
  });
  assert(offline, "Chromium did not block the network");
  const tickBefore = await tick();
  const offlineStart = await observe();
  await page.getByLabel("Simulation speed").selectOption("2");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) >= BigInt(start) + 18n, String(tickBefore));
  // A followed creature can pause for a few ticks, so the running world gets a few seconds to move it.
  let offlineEnd = await observe();
  for (let poll = 0; poll < 40 && distance(offlineStart.position, offlineEnd.position) <= .035; poll++) {
    await page.waitForTimeout(250);
    offlineEnd = await observe();
  }
  assert(offlineEnd.following && offlineEnd.selection === selected.selection, "Follow did not persist offline");
  assert(distance(offlineStart.position, offlineEnd.position) > .035, "The follow camera did not move with its creature");
  assert(offlineEnd.presentedRenders > offlineStart.presentedRenders, "Offline GPU presentation did not progress");
  await save("meadow-offline-follow.png");
  console.log(`Offline tick ${tickBefore} → ${offlineEnd.tick}, following creature ${selected.selection}`);

  const panel = await page.locator("#specimen").boundingBox();
  assert(panel && panel.x >= rect.x && panel.y >= rect.y);
  await drag(x, y, 50, -15, "right");
  assert.equal((await observe()).following, false);
  await page.getByRole("button", { name: "Follow: Off", exact: true }).click();
  assert.equal((await observe()).following, true);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  const offlinePaused = await tick();
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) > BigInt(start), String(offlinePaused));
  const offlineStep = await tick();
  assert.equal(offlineStep, offlinePaused + 1n, "Step must advance exactly one tick offline");

  await page.locator("#scene").focus();
  await page.keyboard.press("o");
  await page.getByRole("tabpanel", { name: "Observatory" }).waitFor();
  await waitRead((tick) => document.getElementById("observatory-source").dataset.tick === tick, String(offlineStep));
  assert.equal(await page.locator("#obs-living").textContent(), await page.locator("#population").textContent());
  assert.equal(await page.locator("#cohort-table tbody tr").count(), 8);
  await page.getByRole("button", { name: "Diet", exact: true }).click();
  assert.equal(await page.locator("#cohort-table thead th").count(), 5);
  await page.getByRole("button", { name: "Generation", exact: true }).click();
  assert.equal(await page.locator("#cohort-table thead th").count(), 7);
  await page.getByRole("button", { name: /^Spike reach, 0,/ }).click();
  await waitRead(() => document.getElementById("cohort-detail-title").textContent === "Generation 0 · Spike reach");
  assert.equal(await page.locator("#cohort-histogram button").count(), 12);
  await page.locator("#cohort-histogram button:enabled").first().click();
  await save("workbench-observatory.png");
  if (await page.locator("#cohort-follow").isDisabled()) {
    for (const bin of await page.locator("#cohort-histogram button:enabled").all()) {
      await bin.click();
      if (await page.locator("#cohort-follow").isEnabled()) break;
    }
  }
  await page.getByRole("button", { name: "Follow example", exact: true }).click();
  await page.getByRole("tabpanel", { name: "World" }).waitFor();
  assert.equal((await observe()).following, true, "Cohort drilldown did not return to a living creature");
  assert.equal(await tick(), offlineStep, "A cohort drilldown advanced the live simulation");
  await page.getByRole("tab", { name: "Observatory", exact: true }).click();
  await page.getByRole("button", { name: "Time & place", exact: true }).click();
  assert.equal(await page.locator("#atlas-cells button").count(), 50);
  assert.equal(await page.locator("#condition-cells button").count(), 64);
  const atlasTotal = await page.locator("#atlas-cells button").evaluateAll((cells) =>
    cells.reduce((sum, cell) => sum + Number(cell.textContent || 0), 0));
  assert.equal(String(atlasTotal), await page.locator("#population").textContent(), "Atlas counts should account for the living census");
  await page.getByRole("button", { name: "Lineages", exact: true }).click();
  const generationLabels = await page.locator("#generation-legend span:visible").allTextContents();
  assert(generationLabels.every((label) => /^Gen .+ · \d+$/.test(label)), "Generation legend needs readable counts");
  assert.equal(generationLabels.reduce((sum, label) => sum + Number(label.split(" · ")[1]), 0), atlasTotal,
    "Generation legend should account for the living census");
  await page.getByRole("button", { name: "History", exact: true }).click();
  await page.getByRole("button", { name: "256 ticks" }).click();
  await waitRead(() => document.getElementById("observatory-source").dataset.window === "256");
  await page.locator("#trend-cursor").focus();
  await page.keyboard.press("Home");
  await page.getByRole("button", { name: "Latest", exact: true }).click();
  await page.getByRole("button", { name: "Time & place", exact: true }).click();
  for (const name of ["Forage", "Stress", "Movement"]) await page.getByRole("button", { name, exact: true }).click();
  await page.getByRole("button", { name: "Crowding", exact: true }).click();
  await page.locator("#atlas-cells button").nth(14).click();
  await page.locator("#field").scrollIntoViewIfNeeded();
  await save("workbench-atlas.png");
  await page.getByRole("button", { name: "Visit region" }).click();
  await page.getByRole("tabpanel", { name: "World" }).waitFor();
  const visited = await observe();
  assert.equal(visited.following, false);
  assert(Math.abs(visited.focus[0] + visited.terrain[0] * .05) < .001);
  assert(Math.abs(visited.focus[2] - visited.terrain[1] * .2) < .001);
  await page.getByRole("tab", { name: "Observatory" }).click();
  await page.locator("#condition-cells button:enabled").first().click();
  await page.getByRole("tabpanel", { name: "World" }).waitFor();
  assert.equal((await observe()).following, true, "The condition census did not follow its living example");
  assert.equal(await tick(), offlineStep, "Observatory navigation changed scientific time");

  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await waitRead(() => /Observed at tick/.test(document.getElementById("timeline-source").textContent));
  const diagnostics = page.locator(".runtime-diagnostics");
  await diagnostics.locator("summary").click();
  const downloadDiagnostics = page.getByRole("button", { name: "Download diagnostics" });
  const [diagnosticsFile] = await Promise.all([
    page.waitForEvent("download", { timeout: 12000 }),
    downloadDiagnostics.click(),
  ]);
  assert.equal(diagnosticsFile.suggestedFilename(), "scriptbots-diagnostics.json");
  const diagnostic = JSON.parse(await readFile(await diagnosticsFile.path(), "utf8"));
  assert.equal(diagnostic.schema, "scriptbots.browser-diagnostics.v1");
  assert.equal(diagnostic.owner.identity.tick, String(offlineStep));
  assert.equal(diagnostic.owner.health, "healthy");
  assert.equal(diagnostic.owner.driveInterest, "wake_only");
  assert.equal(diagnostic.renderer.route, initial.route);
  assert(diagnostic.renderer.nativeDrawCalls > 0 && diagnostic.renderer.presentedTick === String(offlineStep));
  assert.equal(diagnostic.renderer.presentation, "quiet");
  await save("workbench-diagnostics.png", "#field");
  await page.getByLabel("Comparison ticks").fill("24");
  await page.getByLabel("Treatment delay").fill("4");
  await page.getByRole("button", { name: "Run comparison" }).click();
  await page.locator("#study-result").waitFor();
  assert.equal(await tick(), offlineStep, "The separate comparison advanced the live world");
  const endpointDigest = page.locator("#study-measures tr").filter({ hasText: "Terminal scientific digest" });
  assert.equal(await endpointDigest.count(), 1);
  const endpointCells = await endpointDigest.locator("td").allTextContents();
  assert.match(endpointCells[0], /^[0-9a-f]{16}\b/);
  assert.match(endpointCells[1], /^[0-9a-f]{16}\b/);
  const studyEndpoint = await page.locator("#study-source").textContent();
  assert(studyEndpoint.endsWith("viewing tick " + String(offlineStep + 24n)), studyEndpoint);
  await page.locator("#study-cursor").focus();
  await page.keyboard.press("Home");
  assert((await page.locator("#study-source").textContent()).endsWith("viewing tick " + String(offlineStep)));
  assert.equal(await endpointDigest.count(), 0);
  await page.keyboard.press("End");
  await page.locator("#intervention-title").scrollIntoViewIfNeeded();
  await save("workbench-comparison.png");
  await page.getByRole("button", { name: "Stage action" }).click();
  await waitRead(() => /Queued at completed tick/.test(document.getElementById("intervention-receipt").textContent));
  assert.equal(await tick(), offlineStep, "Staging an intervention advanced scientific time");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  const savedTick = offlineStep + 1n;
  await waitRead((tick) => document.getElementById("field").dataset.tick === tick, String(savedTick));
  await waitRead(() => /Observed effect at tick .* bloom/.test(document.getElementById("intervention-effect").textContent));
  const [download] = await Promise.all([
    page.waitForEvent("download", { timeout: 12000 }),
    page.getByRole("button", { name: "Save checkpoint" }).click(),
  ]);
  assert.equal(download.suggestedFilename(), `scriptbots-tick-${savedTick}.sbcheckpoint`);
  const saved = await download.path();
  assert(saved, "Chromium did not write the checkpoint");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((tick) => document.getElementById("field").dataset.tick === tick, String(savedTick + 1n));
  const ownerAtReview = await page.locator("#field").getAttribute("data-world");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await showView("Isometric");
  const liveEndpoint = await presentedAt(savedTick + 1n);
  assert(liveEndpoint.visible.length > 0, "Live reference contains creatures");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  const [reviewChooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "Review checkpoint" }).click(),
  ]);
  await reviewChooser.setFiles({ name: download.suggestedFilename(), mimeType: "application/octet-stream", buffer: await readFile(saved) });
  const review = page.getByRole("region", { name: "Checkpoint review" });
  const target = review.getByRole("textbox", { name: "Checkpoint tick" });
  await review.waitFor();
  assert(await review.evaluate((strip) => strip === document.activeElement),
    "Opening a review should focus its panel without focusing the tick input");
  await presentedAt(savedTick);
  await showView("Isometric");
  const reviewedStart = await presentedAt(savedTick);
  await review.getByRole("button", { name: "Next checkpoint tick" }).click();
  const reviewedEndpoint = await presentedAt(savedTick + 1n);
  assertSameVisibleCreatures(reviewedEndpoint.visible, liveEndpoint.visible,
    "The independent continuation diverged from the live step");
  await target.fill(String(savedTick - 1n));
  await review.getByRole("button", { name: "Seek", exact: true }).click();
  await review.getByRole("status").filter({ hasText: /outside/ }).waitFor({ timeout: 15_000 });
  assert.equal((await observe()).presentedTick, String(savedTick + 1n));
  await review.getByRole("button", { name: "Previous checkpoint tick" }).click();
  assertSameVisibleCreatures((await presentedAt(savedTick)).visible, reviewedStart.visible,
    "Rewinding did not restore the saved scene");
  assert.equal(await tick(), savedTick + 1n, "Checkpoint review changed the live tick");
  assert.equal(await page.locator("#field").getAttribute("data-world"), ownerAtReview);
  await save("workbench-checkpoint-review.png", "#field");
  await review.getByRole("button", { name: "Return to live field" }).click();
  await presentedAt(savedTick + 1n);
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.locator("#checkpoint-review-file").setInputFiles({
    name: "invalid.sbcheckpoint", mimeType: "application/octet-stream", buffer: Buffer.from("Invalid checkpoint"),
  });
  await waitRead(() => document.getElementById("lab-receipt").dataset.tone === "error");
  assert.equal(await page.locator("#field").getAttribute("data-world"), ownerAtReview);
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "Load checkpoint" }).click(),
  ]);
  await chooser.setFiles(saved);
  await waitRead((tick) => document.getElementById("field-title").textContent === "Restored world"
    && document.getElementById("field").dataset.tick === tick, String(savedTick));
  assert(await downloadDiagnostics.isDisabled(), "A replaced owner left the previous diagnostic downloadable");
  await diagnostics.locator("summary").click();
  await page.locator("#checkpoint-file").setInputFiles({ name: "invalid.sbcheckpoint", mimeType: "application/octet-stream", buffer: Buffer.from("Invalid checkpoint") });
  await waitRead(() => document.getElementById("lab-receipt").dataset.tone === "error");
  assert.equal(await tick(), savedTick, "A refused checkpoint changed the live owner");
  await page.getByLabel("Save format").selectOption("science");
  const [science] = await Promise.all([
    page.waitForEvent("download", { timeout: 12000 }),
    page.getByRole("button", { name: "Save checkpoint" }).click(),
  ]);
  assert.equal(science.suggestedFilename(), `scriptbots-scientific-tick-${savedTick}.sbworld`);
  await page.locator("#checkpoint-file").setInputFiles(await science.path());
  await waitRead((tick) => document.getElementById("field-title").textContent === "Imported world"
    && document.getElementById("field").dataset.tick === tick, String(savedTick));
  await page.getByLabel("Save format").selectOption("owner");
  await page.locator("#checkpoint-review-file").setInputFiles({
    name: science.suggestedFilename(), mimeType: "application/octet-stream", buffer: await readFile(await science.path()),
  });
  await review.waitFor();
  await presentedAt(savedTick);
  await review.getByRole("button", { name: "Next checkpoint tick" }).click();
  const scientificReview = await presentedAt(savedTick + 1n);
  assert.equal(await tick(), savedTick, "Scientific file review advanced the live owner");
  assert(scientificReview.visible.length > 0, "The saved scientific world should render creatures");
  await review.getByRole("button", { name: "Return to live field" }).click();
  await presentedAt(savedTick);
  // A meteor centered on the oldest creature strikes it, and only the disc around it.
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await page.getByRole("button", { name: "Follow oldest creature" }).click();
  await waitRead(() => /^Creature \d+/.test(document.getElementById("creature-title").textContent));
  const struck = (await page.locator("#creature-title").textContent()).match(/\d+/)[0];
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.locator("#intervention-kind").selectOption("meteor");
  await page.locator("#effect-region").selectOption("selected");
  assert.match(await page.locator("#action-description").textContent(), new RegExp("Centered on creature " + struck + " at "));
  assert(Number(await page.locator("#effect-radius").getAttribute("max")) >= 200, "The default radius exceeds half the map");
  const living = Number((await page.locator("#population").textContent()).replaceAll(",", ""));
  await page.getByRole("button", { name: "Stage action" }).click();
  await waitRead(() => /Queued at completed tick/.test(document.getElementById("intervention-receipt").textContent));
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead(() => /Observed effect at tick .* meteor · [\d,]+ cells?, [1-9][\d,]* creatures?( ·|$)/
    .test(document.getElementById("intervention-effect").textContent));
  const strike = await page.locator("#intervention-effect").textContent();
  const [, cells, hit] = strike.match(/meteor · ([\d,]+ cells?), ([\d,]+) creatures?( ·|$)/);
  assert(Number(hit.replaceAll(",", "")) < living, "The meteor struck the whole map: " + strike);
  console.log("A meteor centered on creature " + struck + " of " + living + " struck " + cells + " and " + hit
    + (hit === "1" ? " creature" : " creatures"));
  await page.locator("#intervention-kind").selectOption("bloom");
  await page.locator("#effect-region").selectOption("all");
  await page.getByLabel("Scenario", { exact: true }).selectOption("food_funded_meadow_v1");
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field-title").textContent === "Food-funded Meadow"
    && document.getElementById("field").dataset.tick === "0");
  await page.locator("#field").scrollIntoViewIfNeeded();
  // The homepage's annotated Lab capture (media/workbench-lab.webp) shows the panel from its top;
  // the intervention steps above leave it scrolled.
  await page.locator("#lab-panel").evaluate((panel) => panel.scrollTo(0, 0));
  await save("workbench-lab.png");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await showView("Isometric");
  assert((await observe()).terrain[0] < initial.terrain[0], "Scenario used the old scene dimensions");
  assert.equal((await observe()).surface, "desktop", "Food-funded Meadow did not use its own source-matched desktop map");
  assert.deepEqual((await observe()).grid, [160, 80], "Food-funded Meadow grid differs from the desktop mesh");
  await save("meadow-food-funded.png");
  const previewSourceGrid = (await observe()).grid;
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Saved world", { exact: true }).selectOption("shipped:evolved-meadow-42");
  await page.getByRole("button", { name: "Review preset", exact: true }).click();
  await review.waitFor();
  assert.notDeepEqual((await presentedAt(500000n)).grid, previewSourceGrid, "The checkpoint's displayed terrain came from the live view");
  const liveWhileReviewing = await tick();
  await waitRead((before) => BigInt(document.getElementById("field").dataset.tick) > BigInt(before), String(liveWhileReviewing));
  assert.equal((await observe()).presentedTick, "500000");
  await page.setViewportSize({ width: 440, height: 763 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 440);
  await save("workbench-checkpoint-review-mobile.png", "#field");
  await page.setViewportSize({ width: 1440, height: 1000 });
  await review.getByRole("button", { name: "Return to live field" }).click();
  await waitRead(async ({ entry, grid }) => {
    const { observeMeadow } = await import(entry);
    const state = observeMeadow();
    return state && state.grid.join() === grid && state.presentedTick !== "500000";
  }, { entry, grid: previewSourceGrid.join() });
  await page.getByRole("button", { name: "Fast-forward", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.fastForward === "true");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByRole("button", { name: "Review preset", exact: true }).click();
  await review.waitFor();
  await presentedAt(500000n);
  assert.equal(await page.locator("#field").getAttribute("data-fast-forward"), "false");
  await review.getByRole("button", { name: "Return to live field" }).click();
  await waitRead(() => document.getElementById("field").dataset.fastForward === "true");
  await page.getByRole("button", { name: "Show field", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.fastForward === "false");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByRole("button", { name: "Open preset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "500000"
    && document.getElementById("population").textContent === "176");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Name this world").fill("500,000-tick field");
  await page.getByRole("button", { name: "Save as preset", exact: true }).click();
  await waitRead(() => document.getElementById("world-preset").value === "saved:500,000-tick field");
  await page.getByRole("button", { name: "Open preset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "500000"
    && document.getElementById("field-title").textContent === "500,000-tick field");
  await waitRead(() => document.getElementById("diet-hunters").textContent === "17"
    && document.getElementById("population-pulse").childElementCount === 1);
  await save("workbench-evolved-preset.png");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "500001");
  await page.getByRole("button", { name: "Fast-forward", exact: true }).click();
  await page.getByRole("button", { name: "Show field", exact: true }).waitFor();
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Saved world", { exact: true }).selectOption("shipped:evolved-meadow-137");
  await page.getByRole("button", { name: "Open preset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "500000"
    && document.getElementById("population").textContent === "68");
  await page.getByRole("button", { name: "Fast-forward", exact: true }).waitFor();
  await page.locator("#scene").waitFor({ state: "visible" });
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "500001");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Saved world", { exact: true }).selectOption("shipped:deep-meadow-137");
  await page.getByRole("button", { name: "Open preset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "68083500"
    && document.getElementById("population").textContent === "67");
  await page.getByRole("tab", { name: "Observatory", exact: true }).click();
  await page.getByRole("button", { name: "Lineages", exact: true }).click();
  await page.getByRole("button", { name: "Follow generation 20,000", exact: true }).waitFor();
  await save("workbench-deep-lineage.png");
  await page.getByRole("button", { name: "Follow generation 20,000", exact: true }).click();
  await waitRead(() => document.getElementById("generation").textContent === "20000");
  await waitRead(() => document.getElementById("specimen-sample").dataset.tick === "68083500"
    && /^-?[0-9](?:\.\d+)?$/.test(document.getElementById("food-balance").textContent));
  assert.equal(await tick(), 68083500n, "Following the deepest descendant advanced scientific time");
  await save("workbench-deep-creature.png");
  assert(![...requests].some((url) => /\/assets\/(?:presets\/closed-meadow-350k|native\/field-closed-173)/.test(new URL(url).pathname)),
    "Closed Meadow and its terrain must wait until opened before downloading");
  const savedWorld = page.getByLabel("Saved world", { exact: true });
  async function openPreset(id, expectedTick, expectedPopulation) {
    await page.getByRole("tab", { name: "Lab", exact: true }).click();
    await savedWorld.selectOption("shipped:" + id);
    const previousWorld = await page.locator("#field").getAttribute("data-world");
    await page.getByRole("button", { name: "Open preset", exact: true }).click();
    await waitRead(({ previousWorld, expectedTick, expectedPopulation }) =>
      document.getElementById("field").dataset.world !== previousWorld
      && document.getElementById("field").dataset.tick === expectedTick
      && document.getElementById("population").textContent === expectedPopulation,
    { previousWorld, expectedTick, expectedPopulation });
    await page.getByRole("button", { name: "Run", exact: true }).waitFor();
    assert.equal((await observe()).surface, "desktop", "The preset must use its exact desktop terrain");
  }
  await openPreset(startupId, String(startupTick), startupLiving);
  assert(!(await savedWorld.locator("option").allTextContents()).some((name) => /closed basin/i.test(name)),
    "Retired Basin presets are still offered in the Lab");
  assert.equal((await observe()).selection, null, "A restored population kept an earlier world's selection");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await save("workbench-full-meadow.png", "#field");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead((next) => document.getElementById("field").dataset.tick === next, String(startupTick + 1n));
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(({ start, living }) => document.getElementById("field").dataset.tick === start
    && document.getElementById("population").textContent === living, { start: String(startupTick), living: startupLiving });
  assert.equal(await page.locator("#field-title").textContent(), startupTitle,
    "Reopening the evolved Meadow in Lab must keep its evolved reset point");
  assert(![...requests].some(url => new URL(url).pathname.endsWith(previousOpeningAsset)),
    "The prior opening checkpoint must wait until someone opens it");
  await context.setOffline(false);
  await openPreset("full-meadow-42", "504608", "301");
  await openPreset("closed-meadow-350k", "350000", "292");
  await context.setOffline(true);
  await openPreset("closed-meadow-350k", "350000", "292");
  console.log("Lab reopened the default checkpoint offline and fetched the separate Closed Meadow only on demand.");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Scenario", { exact: true }).selectOption("evolution_meadow_v1");
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field-title").textContent === "Evolution Meadow");

  // A world link rebuilds the same world byte for byte, a fork changes exactly one setting and
  // Reset reopens it, and a damaged link is refused without touching the open world. Offline.
  const stepTo = async (target) => {
    for (let next = await tick() + 1n; next <= target; next++) {
      await page.getByRole("button", { name: "Step", exact: true }).click();
      await waitRead((tick) => document.getElementById("field").dataset.tick === tick, String(next));
    }
  };
  const scienceDigest = async () => {
    await page.getByLabel("Save format").selectOption("science");
    const [cut] = await Promise.all([
      page.waitForEvent("download", { timeout: 12000 }),
      page.getByRole("button", { name: "Save checkpoint" }).click(),
    ]);
    return createHash("sha256").update(await readFile(await cut.path())).digest("hex");
  };
  await waitRead(() => !document.getElementById("copy-world-link").disabled);
  await page.getByRole("button", { name: "Copy link to this world" }).click();
  await waitRead(() => /^(Link copied|Copy the link below)/.test(document.getElementById("lab-receipt").textContent));
  const sharedUrl = await page.evaluate(async () => document.getElementById("share-link-text").value
    || await navigator.clipboard.readText());
  const sharedHash = new URL(sharedUrl).hash;
  assert.match(sharedHash, /^#world=sbb1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]{16}$/, "The copied address is not a world link");
  await stepTo(5n);
  const sourceDigest = await scienceDigest();
  await page.evaluate((hash) => { location.hash = hash; }, sharedHash);
  await waitRead(() => document.getElementById("field-title").textContent === "Shared world"
    && document.getElementById("field").dataset.tick === "0");
  await stepTo(5n);
  assert.equal(await scienceDigest(), sourceDigest, "A shared link did not rebuild the same world");
  assert(await page.locator("#field-notice").isHidden(), "A link made by this build raised a notice");
  // Back to the open world's own address (as after following a page anchor) keeps it running. The
  // page posts its open request in its hashchange listener, ahead of the Step that follows.
  const sharedWorld = await page.locator("#field").getAttribute("data-world");
  await page.evaluate(() => { location.hash = "#faq"; });
  await page.evaluate(() => new Promise((resolve) => {
    addEventListener("hashchange", resolve, { once: true });
    history.back();
  }));
  assert.equal(await page.evaluate(() => location.hash), sharedHash, "Back did not return to the world link");
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "6");
  assert.equal(await page.locator("#field").getAttribute("data-world"), sharedWorld, "Back to an open world's link rebuilt it");
  // The card states the limits that hold in this world, and refuses values outside them in words.
  const forkSetting = page.getByLabel("Fork with one setting changed");
  const refused = async (key, value, pattern) => {
    await forkSetting.selectOption(key);
    await page.getByLabel("New value").fill(value);
    await page.getByRole("button", { name: "Open the fork" }).click();
    await waitRead((source) => new RegExp(source).test(document.getElementById("lab-receipt").textContent), pattern.source);
    assert.equal(await page.locator("#field").getAttribute("data-world"), sharedWorld, `A refused ${key} fork replaced the world`);
  };
  await forkSetting.selectOption("food_max");
  await waitRead(() => document.getElementById("fork-current").textContent
    === "Now 0.5. Allowed 0.5 to 100; no less than the food a random refill adds (0.5).");
  await refused("food_max", "0.3", /^Most food a cell can hold: allowed 0\.5 to 100;/);
  await refused("world_width", "6010", /^World width: allowed 32 to 20,000, whole numbers; a multiple of the food cell size \(50\)\.$/);
  await page.getByLabel("Fork with one setting changed").selectOption("food_growth_rate");
  await waitRead(() => /^Now 0\.0002\. Allowed 0 to 1\.$/.test(document.getElementById("fork-current").textContent));
  await page.getByLabel("New value").fill("0.001");
  await page.getByRole("button", { name: "Open the fork" }).click();
  await waitRead(() => document.getElementById("share-lineage").textContent
    === "Changed from its source: Regrowth rate 0.0002 → 0.001."
    && document.getElementById("field").dataset.tick === "0");
  const forkHash = await page.evaluate(() => location.hash);
  assert(forkHash.startsWith("#world=sbb1.") && forkHash !== sharedHash, "The fork's link is not in the address bar");
  assert(await page.locator("#field-notice").isHidden(), "A fork made by this build raised a notice");
  await stepTo(3n);
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "0"
    && document.getElementById("share-lineage").textContent.includes("Regrowth rate 0.0002 → 0.001"));
  const forkWorld = await page.locator("#field").getAttribute("data-world");
  await page.evaluate(() => { location.hash = "#world=sbb1.AAAA.0000000000000000"; });
  await waitRead(() => !document.getElementById("field-notice").hidden
    && /could not be opened/.test(document.getElementById("field-notice-text").textContent));
  assert.equal(await page.locator("#field").getAttribute("data-world"), forkWorld, "A damaged link replaced the open world");
  await page.getByRole("button", { name: "Dismiss this notice" }).click();
  // A link recorded by another Wasm build still opens, and the page says its run may differ.
  const olderLink = (await readFile(new URL("./test-fixtures/world-link-476c02a0.txt", import.meta.url), "utf8"))
    .split("\n").find((line) => line.startsWith("sbb1."));
  await page.evaluate((link) => { location.hash = "#world=" + link; }, olderLink);
  // The worker posts the notice before the new world's first frame, and the fork is also a shared
  // world at tick 0, so wait for the field to show a different world too.
  await waitRead((previous) => document.getElementById("field").dataset.world !== previous
    && document.getElementById("field-title").textContent === "Shared world"
    && document.getElementById("field").dataset.tick === "0"
    && !document.getElementById("field-notice").hidden
    && /^This world link was made by a different build of the simulation\. It starts from the same seed, settings and founders, but the run may not match/
      .test(document.getElementById("field-notice-text").textContent), forkWorld);
  // Reset rebuilds the same link, so its notice stays until another world opens.
  const olderWorld = await page.locator("#field").getAttribute("data-world");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead((previous) => document.getElementById("field").dataset.world !== previous
    && document.getElementById("field").dataset.tick === "0", olderWorld);
  assert(await page.locator("#field-notice").isVisible(), "Reset removed the notice about a link from another build");
  // Founders on one brain family keep the scenario's settings and seed, and Reset keeps the family.
  const brainCensus = () => page.evaluate(() => ["mlp", "dwraon", "assembly"]
    .map((family) => document.getElementById("brains-" + family).textContent).join("/"));
  await page.getByLabel("Scenario", { exact: true }).selectOption("evolution_meadow_v1");
  await page.getByLabel("Founder brains").selectOption("assembly");
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field-title").textContent === "Evolution Meadow (Assembly only)"
    && location.hash === "");
  // The worker clears the notice before it posts the new world's first frame.
  assert(await page.locator("#field-notice").isHidden(), "The notice about another build's link outlived its world");
  await stepTo(2n);
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "0"
    && document.getElementById("field-title").textContent === "Evolution Meadow (Assembly only)");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await waitRead(() => document.getElementById("brains-assembly").textContent === "64");
  assert.equal(await brainCensus(), "0/0/64", "An Assembly-only world has other brain families");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  await page.getByLabel("Founder brains").selectOption("mixed");
  await page.getByRole("button", { name: "Start scenario" }).click();
  await waitRead(() => document.getElementById("field-title").textContent === "Evolution Meadow" && location.hash === "");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  await waitRead(() => document.getElementById("brains-assembly").textContent === "21");
  assert.equal(await brainCensus(), "22/21/21", "Evolution Meadow's founders are not split 22/21/21 among MLP, DWRAON and Assembly");
  await page.getByRole("tab", { name: "Lab", exact: true }).click();
  // Following a link is a navigation, which leaves the full window like Back does; restore it.
  if (await page.locator("#field").getAttribute("data-expanded") !== "true") {
    await page.getByRole("button", { name: "Full window", exact: true }).click();
    await waitRead(() => document.getElementById("field").dataset.expanded === "true");
  }
  console.log("World links rebuilt the same world, a fork changed one setting and survived Reset, a damaged link was refused, "
    + "a link from another build opened with a notice that stayed through Reset and went with the next world, "
    + "and an Assembly-only world kept its family through Reset");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  console.log("Offline native census, chart windows, atlas visit, creature drilldown, checkpoint restore and scenario switches passed");

  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.tick === "0");
  await page.getByRole("button", { name: "Exit full window", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.expanded === "false");
  assert.equal(await page.locator("#specimen").isVisible(), false);
  const wideMap = await showView("Overhead");
  await page.setViewportSize({ width: 440, height: 763 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await waitRead(async ({ entry, range }) => {
    const { observeMeadow } = await import(entry);
    const state = observeMeadow();
    return state?.range > range * 1.2 && state.visible.length === Number(document.getElementById("population").textContent);
  }, { entry, range: wideMap.range });
  const touch = await context.newCDPSession(page);
  await touch.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 2 });
  await showView("Low");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 440, "Narrow page horizontally overflows");
  await save("meadow-narrow.png");
  const narrowRect = await page.locator("#scene").boundingBox();
  await followVisibleCreature(narrowRect);
  const narrowPanel = await page.locator("#specimen").boundingBox();
  assert(narrowPanel && narrowPanel.height <= 145, "The compact specimen card obscures too much of the mobile field");
  assert.equal(await page.locator("#specimen-details").isVisible(), false);
  await page.locator("#specimen-expand").click();
  assert.equal(await page.locator("#specimen-details").isVisible(), true);
  const expandedMobileTick = await tick();
  await waitRead((tick) => document.getElementById("specimen-sample").dataset.tick === tick, String(expandedMobileTick));
  await waitRead(() => Boolean(document.querySelector("#brain-activity p")?.textContent.trim()));
  await save("meadow-mobile-inspector.png", "#field");
  await page.locator("#specimen-expand").click();
  const midX = narrowRect.x + narrowRect.width / 2;
  const midY = narrowRect.y + narrowRect.height * .31;
  const touchPoints = (radius) => [
    { x: midX - radius, y: midY, id: 1 }, { x: midX + radius, y: midY, id: 2 },
  ];
  const beforePinch = (await observe()).range;
  await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: touchPoints(30) });
  let previousRadius = 30;
  for (const radius of [38, 46, 57]) {
    const firstFinger = touchPoints(radius);
    firstFinger[1].x = midX + previousRadius;
    await touch.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: firstFinger });
    // Force one rendered frame between the two pointer updates.
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await touch.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: touchPoints(radius) });
    previousRadius = radius;
  }
  await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  assert((await observe()).range < beforePinch * .8, "Two-finger pinch did not zoom");
  assert.equal((await observe()).following, true, "A centered pinch stopped creature follow");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await waitRead(() => Number(document.getElementById("field").dataset.tick) >= 18);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  const mobileTick = await tick();
  assert(mobileTick > expandedMobileTick, "The world did not advance past the last expanded specimen sample");
  assert.equal(await page.locator("#specimen-details").isVisible(), false);
  await page.waitForTimeout(280);
  assert.equal(await page.locator("#specimen-sample").getAttribute("data-tick"), null,
    "The collapsed specimen published an owner sample during Run and Pause");
  await page.locator("#specimen-expand").click();
  await waitRead((tick) => document.getElementById("specimen-sample").dataset.tick === tick, String(mobileTick));
  await page.locator("#specimen-expand").click();
  assert.equal(await page.locator("#specimen-details").isVisible(), false);
  await save("meadow-mobile-follow.png", "#field");
  await page.getByRole("button", { name: "Replay", exact: true }).click();
  assert(await replayTick() <= mobileTick);
  assert.equal(await page.locator("#specimen-details").isVisible(), false,
    "Replay exposed live owner details in a historical view");
  const replayed = await observe();
  const subject = replayed.visible.find(({ uid }) => uid === replayed.selection);
  assert(subject && await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.id === "scene", subject),
    "Compact replay controls cover the followed creature");
  await save("workbench-mobile-replay.png", "#field");
  const beforeReplayRun = await tick();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await replaySlider.waitFor({ state: "hidden" });
  await waitRead((before) => BigInt(document.getElementById("field").dataset.tick) > BigInt(before), String(beforeReplayRun));
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  console.log("Responsive overhead fit, narrow layout and two-finger pinch while following passed");
  await page.getByRole("tab", { name: "Observatory", exact: true }).click();
  await waitRead(() => !!document.getElementById("observatory-source").dataset.tick);
  await page.setViewportSize({ width: 320, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320, "Narrow Observatory horizontally overflows");
  await page.locator("#camera-menu").click();
  const mobileDock = await page.locator(".dock button:visible, .dock select:visible").evaluateAll((buttons) => {
    const dock = document.querySelector(".dock").getBoundingClientRect();
    return {
      clipped: buttons.filter((button) => {
        const rect = button.getBoundingClientRect();
        return rect.left < dock.left || rect.right > dock.right || button.scrollWidth > button.clientWidth;
      }).map(({ id, scrollWidth, clientWidth }) => ({ id, scrollWidth, clientWidth })),
      buttonTops: buttons.filter(({ id }) => ["run", "step", "speed", "reset"].includes(id))
        .map((button) => button.getBoundingClientRect().top),
    };
  });
  assert.deepEqual(mobileDock.clipped, [], "A narrow dock control was clipped");
  assert.equal(await page.locator("#field").evaluate((field) => field.scrollLeft), 0,
    "Focusing a dock control scrolled the narrow field horizontally");
  const { buttonTops } = mobileDock;
  assert(Math.max(...buttonTops) - Math.min(...buttonTops) < 2, "Narrow playback controls split across rows");
  await save("workbench-mobile-observatory.png", "#field");
  await page.getByRole("button", { name: "Full window", exact: true }).click();
  await waitRead(() => document.getElementById("field").dataset.expanded === "true");
  const phoneFull = await page.locator("#field").boundingBox();
  assert.deepEqual([phoneFull.x, phoneFull.y, phoneFull.width, phoneFull.height], [0, 0, 320, 844], "The phone full window must cover the browser");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320, "The phone full window horizontally overflows");
  await save("workbench-mobile-full-window.png");
  await page.getByRole("tab", { name: "World", exact: true }).click();
  const beforeFastForward = await observe();
  const liveWorld = await page.locator("#field").getAttribute("data-world");
  await page.getByRole("button", { name: "Fast-forward", exact: true }).click();
  await page.getByRole("button", { name: "Show field", exact: true }).waitFor();
  assert(await page.locator("#fast-forward-message").isVisible());
  assert.equal(await page.locator("#scene").isVisible(), false);
  assert(await page.getByLabel("Simulation speed").isDisabled());
  const fastTick = await tick();
  const fastRenders = (await observe()).presentedRenders;
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) >= BigInt(start) + 120n,
    String(fastTick));
  assert.equal((await observe()).presentedRenders, fastRenders, "The hidden 3D field kept drawing");
  await save("workbench-fast-forward.png", "#field");
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  const fastPaused = await tick();
  await page.waitForTimeout(280);
  assert.equal(await tick(), fastPaused, "Fast-forward ignored Pause");
  await page.getByRole("button", { name: "Show field", exact: true }).click();
  await page.locator("#scene").waitFor({ state: "visible" });
  assert(await page.getByLabel("Simulation speed").isEnabled());
  assert.equal(await tick(), fastPaused);
  assert.equal(await page.locator("#field").getAttribute("data-world"), liveWorld);
  assert((await observe()).presentedRenders > fastRenders && fastRenders >= beforeFastForward.presentedRenders);
  await save("workbench-fast-forward-returned.png", "#field");
  await page.goBack();
  await waitRead(() => document.getElementById("field").dataset.expanded === "false");

  assert.equal([...requests].filter((request) => new URL(request).origin !== new URL(url).origin).length, 0, "Initial runtime contacted a third party");
  const prefix = entry.slice(0, entry.lastIndexOf("/") + 1);
  const runtimePaths = [...requests].map((request) => new URL(request).pathname).filter((path) => /\.(css|m?js|wasm)$/.test(path));
  assert(runtimePaths.includes(prefix + "assets/wasm/scriptbots_web_bg.wasm"), "Chromium did not fetch the namespaced Wasm");
  assert(runtimePaths.every((path) => path.startsWith(prefix)), "Chromium loaded runtime assets from different release paths");
  assert.equal(alternateRequests, 1, "The alternate field must be fetched once and reused offline");
  assert.equal(startupRequests, 1, "The starting checkpoint must be fetched once and reused by Reset and the Lab");
  await context.close();

  const phone = await browser.newContext({ viewport: { width: 440, height: 763 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  page = await phone.newPage();
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (event) => { if (event.type() === "error") errors.push(event.text()); });
  const standalone = await page.goto(new URL("play/", url).href, { waitUntil: "domcontentloaded", timeout: 30_000 });
  assert.equal(standalone.status(), 200);
  assert.equal(await page.locator('script[type=module][src$="/app.mjs"]').getAttribute("src"), entry);
  await waitRead((start) => {
    const field = document.getElementById("field");
    return field.dataset.renderer && BigInt(field.dataset.tick) >= BigInt(start) + 12n;
  }, String(startupTick));
  assert.equal(await page.locator("#field-title").innerText(), startupTitle);
  const phoneOpening = await observe();
  assert.equal(phoneOpening.surface, "desktop");
  assert.deepEqual(phoneOpening.grid, startupGrid);
  assert(distance(phoneOpening.terrain, startupTerrain) < 1e-9, "The phone opening must use the full default map");
  assert(phoneOpening.visible.length >= 3, "The phone opening must frame several evolved creatures");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 440);
  await save("meadow-mobile-opening.png");
  const phoneBefore = await tick();
  await phone.setOffline(true);
  await waitRead((start) => BigInt(document.getElementById("field").dataset.tick) >= BigInt(start) + 30n, String(phoneBefore));
  const phoneAfter = await tick();
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).waitFor();
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await waitRead(({ start, living }) => document.getElementById("field").dataset.tick === start
    && document.getElementById("population").textContent === living, { start: String(startupTick), living: startupLiving });
  await save("meadow-mobile-offline-reset.png");

  const applicationErrors = errors.filter((error) => !error.includes("ERR_INTERNET_DISCONNECTED"));
  assert.deepEqual(applicationErrors, [], "Browser reported an application error");
  const result = { browser: browser.version(), url, release: prefix.split("/")[2], offline: true, renderer: initial.route,
    evolvedStart: { tick: String(startupTick), living: Number(startupLiving), terrainGrid: evolved.grid,
      terrain: [6000, 3000], visible: evolved.visible.length, standalonePhoneVisible: phoneOpening.visible.length,
      standalonePhoneOfflineTicks: [String(phoneBefore), String(phoneAfter)], offlineReset: true },
    offlineReplay: { first: String(firstReplayTick), next: String(nextReplayTick), live: String(liveDuringReplay) },
    offlineCheckpointReview: { saved: String(savedTick), exactNext: reviewedEndpoint.presentedTick,
      scientificNext: scientificReview.presentedTick, restoresFastForward: true,
      liveDuringPresetReview: String(liveWhileReviewing), creaturePositionsMatched: liveEndpoint.visible.length },
    offlineDiagnostics: diagnostic,
    terrainSource: initial.surface, terrainGrid: initial.grid,
    startTick: String(tickBefore), offlineTick: offlineEnd.tick, offlineStep: [String(offlinePaused), String(offlineStep)],
    draws: offlineEnd.nativeDrawCalls, restoredTick: String(savedTick), scientificCutTick: String(savedTick),
    atlasTotal, studyEndpoint, screenshots, requests: [...requests] };
  console.log(JSON.stringify(result, null, 2));
  await writeFile(resolve(output, "result.json"), JSON.stringify(result, null, 2) + "\n");
} catch (error) {
  console.error(error, errors);
  if (page) {
    const failure = await page.locator("#scene-detail").textContent({ timeout: 1000 }).catch(() => null);
    for (const id of ["lab-receipt", "study-status", "intervention-receipt", "observatory-source"]) {
      const note = await page.locator("#" + id).textContent({ timeout: 1000 }).catch(() => null);
      if (note) console.error(id, note);
    }
    if (failure && await page.locator("#scene-message").isVisible()) console.error(failure);
    await save("failure.png").catch(() => {});
  }
  process.exitCode = 1;
} finally {
  releaseAlternate();
  await browser?.close();
  server?.close();
}
