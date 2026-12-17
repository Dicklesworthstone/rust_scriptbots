// Run the packaged browser owner on its real clock, then disconnect before Run.
// Retain the complete viewport. A canvas-only capture misses a scrolled-away field.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "playwright";

const web = path.resolve(import.meta.dir, "..");
const pkg = process.env.SCRIPTBOTS_WASM_PACKAGE_DIR;
assert(pkg, "Select a generated WASM package");
const proof = fs.mkdtempSync(path.join(process.env.SCRIPTBOTS_WASM_PROOF_DIR || os.tmpdir(), "playback-"));
const server = Bun.serve({
  hostname: "127.0.0.1", port: 0,
  async fetch(request) {
    const route = new URL(request.url).pathname;
    const key = route === "/" ? "/index.html" : route;
    if (!/^\/(?:renderers\/|pkg\/)?[\w-]+\.(?:html|js|wasm)$/.test(key)) {
      return new Response("Not found", { status: 404 });
    }
    const file = Bun.file(key.startsWith("/pkg/") ? path.join(pkg, key.slice(5)) : path.join(web, key));
    return await file.exists() ? new Response(file) : new Response("Not found", { status: 404 });
  },
});

async function capture(page, label) {
  const observation = await page.evaluate(() => {
    const visible = (id) => {
      const el = document.getElementById(id);
      const box = el.getBoundingClientRect();
      return box.width > 0 && box.height > 0 && box.left >= 0 && box.top >= 0
        && box.right <= innerWidth + 1 && box.bottom <= innerHeight + 1
        && el.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
    };
    const panel = document.getElementById("stats-panel");
    return {
      tick: document.getElementById("local-owner-state").dataset.tick,
      displayed: document.getElementById("metric-tick").textContent,
      reason: document.getElementById("pause-rule-reason").textContent,
      field: visible("sim-canvas"),
      controls: ["run", "pause", "step"].every((action) => visible("pause-rule-" + action)),
      panel: panel.scrollTop > 0 && panel.scrollWidth <= panel.clientWidth + 1,
      offline: !navigator.onLine,
    };
  });
  const { width, height } = page.viewportSize();
  const file = path.join(proof, `${width}x${height}-${label}.png`);
  await page.screenshot({ path: file });
  console.log(JSON.stringify({ file, ...observation }));
  assert(observation.field && observation.controls && observation.panel, "World and playback must remain visible");
  assert.match(observation.tick, /^\d+$/);
  if (label !== "automatic") assert(observation.offline);
  if (label !== "run") {
    assert.equal(observation.displayed, BigInt(observation.tick).toLocaleString("en-US"));
  }
  if (label === "run") assert.equal(observation.reason, "Running.");
  if (label === "pause" || label === "step") assert.equal(observation.reason, "Paused.");
  return Number(observation.tick);
}

async function verify(browser, width, height) {
  const context = await browser.newContext({ viewport: { width, height }, locale: "en-US" });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(server.url.href);
    await page.locator("#pause-rule-population").fill("4294967295");
    await page.locator("#pause-rule-apply").click();
    await page.waitForFunction(() => document.getElementById("pause-rule-reason").textContent.includes("at or below 4294967295"));
    await page.locator("#pause-rule-form").scrollIntoViewIfNeeded();
    const trigger = await capture(page, "automatic");
    await context.setOffline(true);
    await page.locator("#pause-rule-run").click();
    await page.waitForFunction((tick) => Number(document.getElementById("local-owner-state").dataset.tick) > tick + 1, trigger);
    const running = await capture(page, "run");
    await page.locator("#pause-rule-pause").click();
    const paused = await capture(page, "pause");
    assert(paused >= running);
    await page.locator("#pause-rule-step").click();
    assert.equal(await capture(page, "step"), paused + 1);
    assert.deepEqual(errors, []);
  } finally {
    await context.close();
  }
}

let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.SCRIPTBOTS_CHROMIUM_EXECUTABLE || undefined });
  for (const [width, height] of [[1440, 920], [440, 845], [844, 390]]) {
    await verify(browser, width, height);
  }
} finally {
  server.stop(true);
  await browser?.close();
}
