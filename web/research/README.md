# Measured runs on scriptbots.org

The Results chapter of https://scriptbots.org/ is drawn from the files in this folder. They come
from the serial WebAssembly build that site release `298c0f4466a6847b2741640183928d78627ba292`
served (SHA-256 `475ba9c9efdacb1b406fed60ba0de473a5f4ec79d17afea8a18c3586ce95947a`), run under
Node 26.8.1 on an Apple M5 Ultra. Each run is single-threaded and one run per seed was made, so
the numbers describe these runs. They are not averages and carry no intervals.

## Files

- `measure.mjs` runs one scenario and seed and writes a trajectory: every `<every>` ticks, the
  living count, cumulative births and deaths, mean energy and health, the Observatory's three
  diet groups, the count per brain family, the deepest and mean generation, and the mean wall
  time of the ticks since the last sample.
- `determinism.mjs` runs Meadow from seed 42 twice and from seed 43 once, and hashes each
  `worldCheckpoint()` with SHA-256. It also reports each declared Meadow seed's population at
  tick 360, the horizon of the scenario's envelope.
- `charts.py` turns the data into the page's SVG figures. `web/build-site.sh` calls it during
  every site build and places each figure at its `<!-- chart: name -->` marker in
  `web/index.html`.
- `data/` holds the outputs: `meadow-<seed>.json` for 1,500 ticks sampled every 25,
  `ffm-<seed>.json` for 10,000 ticks of Food-funded Meadow sampled every 100, and
  `determinism.json`.

## Reproduce

Both scripts configure the world the way the page's worker does: the Rust defaults, then the
scenario's settings, then `locomotion_model: "solid"`, with 64 founders and the mixed brain roster.

Each release is served under its own `/releases/<site>/` path, and a deploy replaces the previous
release's files. Later releases built from Wasm revision `476c02a06622731b544f1582d9c122e0091fceb8`
serve the same bytes, so fetch the current release named in `/build.json` and check the hash. If
it differs, the site has moved to a newer simulation build and its numbers may differ from these.

```sh
site=$(curl -fsS https://scriptbots.org/build.json | python3 -c 'import json, sys; print(json.load(sys.stdin)["site"])')
mkdir -p assets/wasm
curl -fsS -o assets/meadow.mjs "https://scriptbots.org/releases/$site/assets/meadow.mjs"
curl -fsS -o assets/wasm/scriptbots_web.js "https://scriptbots.org/releases/$site/assets/wasm/scriptbots_web.js"
curl -fsS -o assets/wasm/scriptbots_web_bg.wasm "https://scriptbots.org/releases/$site/assets/wasm/scriptbots_web_bg.wasm"
shasum -a 256 assets/wasm/scriptbots_web_bg.wasm   # 475ba9c9…947a

node measure.mjs "$PWD/assets" meadow 42 1500 25 meadow-42.json
node measure.mjs "$PWD/assets" food_funded_meadow_v1 11 10000 100 ffm-11.json
node determinism.mjs "$PWD/assets" 600 > determinism.json
python3 charts.py data charts/
```

The assets directory must be an absolute path, because the scripts import from it. Repeat
`measure.mjs` for Meadow seeds 137 and 20260717 and Food-funded Meadow seeds 42 and 137. The
`msPerTick` column depends on the machine; every other number in `rows` should match exactly,
since the simulation is deterministic. In the committed files, the local `assets` path the
scripts record was replaced with the public release URL the runs used, and `site` names that
release; `determinism.json` also records the machine, the configuration and the scenario's
envelope from `scenarios/meadow.scenario.toml`.

Births and deaths are summed from each tick's `snapshot().summary`. Arrivals that keep Meadow's
population floor are not counted as births, so a Meadow population can exceed
64 + births − deaths by the number of arrivals.
