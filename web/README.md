# ScriptBots on the web

[Open ScriptBots](https://scriptbots.org/) in a WebGPU-capable browser.
Run, Pause, Step, speed and Reset are available in all three views.

- **World.** Drag to orbit about the grabbed point, right-drag to pan, and
  scroll to zoom at the pointer. Ctrl slows a drag and Alt-drag dollies
  the camera. On touch screens, drag, pan with two fingers, or pinch.
  Click a creature to follow it and read its vitals, nine outputs,
  25 inputs, inherited traits and available recorded brain activity.
- **Observatory.** The browser uses the same Rust projection as the native
  Observatory. Choose 120 or 480 completed ticks and pin a chart interval.
  Visit an atlas region from the crowding, forage, stress or movement
  layer. Follow a living example from the condition map or lineage and
  anomaly reports.
- **Lab.** Start Meadow or Food-funded Meadow. Read the scientific
  timeline, stage ecological actions at a paused tick, and compare a
  control and treatment from one saved cut. Comparison arms run in a
  separate worker and leave the live owner independent. Save and load
  browser continuations or compatible scientific world cuts using
  local files.

With the workbench focused outside a form, Space toggles playback, O and L
open Observatory and Lab, and F toggles follow for a selected creature.

The browser runs the Rust owner in a dedicated Wasm worker. It applies
`scenarios/meadow.scenario.toml` to the Rust defaults and seeds 64 mixed-brain
founders with the scenario's first seed. The worker has at most one unpublished
frame packet awaiting the viewport's acknowledgement. The scene uses the
owner's elevation field, and trees, shore beyond the simulation bounds and
lighting are visual. The same triangular height surface grounds the creatures
and their selection marker. FrankenThreeD presents the scene through WebGPU.

Fetching the static files on first launch requires a connection. After Meadow
opens, the loaded tab can simulate, analyze, stage actions, run comparisons,
and exchange files offline. Reloading offline depends on the browser cache.
The site has no API, account, or telemetry service. The desktop edition
provides native control servers and recorded-run review.

## Build and verify

Set up an external scratch directory, the locked Cargo dependencies, the
`wasm32-unknown-unknown` Rust target, the `wasm-bindgen` CLI version from
`Cargo.lock`, Bun, and Python 3.11 or newer. Run commands below as DSR quality
checks with the ScriptBots checkout as the work directory. Use a clean source
revision for the Wasm build and the public site.

1. Fetch the locked browser dependencies with `cargo fetch --locked --target wasm32-unknown-unknown`.
2. Build the release with `CARGO_TARGET_DIR=/scratch/target bash web/build-wasm.sh /scratch/wasm`.
3. Archive the exact FrankenThreeD source with Git.
   ```sh
   git -C /path/to/franken_threed -c tar.umask=0002 archive --format=tar \
     --output=/scratch/franken.tar 5f71c67c5a63e78a576e307dabf0418d8fb5ec01 tools/ingest LICENSE
   ```
4. Obtain [Three.js 0.186.0](https://registry.npmjs.org/three/-/three-0.186.0.tgz)
   as `/scratch/three.tgz`. The site builder verifies both archive digests.
5. Assemble fresh output with
   `bash web/build-site.sh /scratch/franken.tar /scratch/three.tgz /scratch/wasm /scratch/site`.
   The published `build.json` records source revisions and runtime asset digests.
6. Run `node web/test-live.mjs /scratch/site /scratch/local-proof` with
   Playwright available. Set `SCRIPTBOTS_PLAYWRIGHT` to an existing Playwright
   module path and `SCRIPTBOTS_CHROMIUM` to a Chromium executable if needed.
   The test drives the real canvas and lab, blocks network access, checks the
   Observatory against the census, and writes live screenshots to the evidence
   directory. It accepts an HTTPS URL in place of the local directory.

## Host

The deployment is a Cloudflare Workers Static Assets project. Use the tested
directory as the explicit Wrangler assets input. Run the dry run, deployment and
public smoke test through DSR.

The `scriptbots.org` zone redirects HTTP to HTTPS so WebGPU has a secure
context. The hostname's [Cloudflare configuration rule](https://developers.cloudflare.com/rules/configuration-rules/settings/#disable-real-user-monitoring-rum)
sets `disable_rum` to `true` to keep default analytics injection out of the
browser runtime.

```sh
wrangler deploy --dry-run --no-autoconfig --strict --config web/wrangler.jsonc --assets /scratch/site
wrangler deploy --no-autoconfig --strict --config web/wrangler.jsonc --assets /scratch/site
node web/test-live.mjs https://scriptbots.org/ /scratch/public-proof
```
