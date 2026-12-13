#!/usr/bin/env bash
# Assemble Cloudflare Static Assets through DSR. Every runtime dependency is local to the output.
set -euo pipefail

if [[ $# != 5 || "$5" != /* || -e "$5" || -L "$5" ]]; then
    printf 'Usage: %s FRANKEN_THREED_TAR THREE_TARBALL WASM_DIRECTORY DESKTOP_ASSETS /absolute/fresh/output\n' "$0" >&2
    exit 64
fi

franken="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
three="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
wasm="$(cd "$3" && pwd)"
desktop_assets="$(cd "$4" && pwd)"
output="$5"
cd "$(dirname "$0")/.."

franken_revision=5f71c67c5a63e78a576e307dabf0418d8fb5ec01
franken_integrity=ef6f6aaf48043d108e2a55b88356640ee44e1e3ea6743c628adfc97f7ca6024f
three_revision=148ef33ecb6d2502ff796d4554abd1549c95d519
three_integrity=cr/fIM2ddMSVbYVgkfD4jLJv7Fh/8ZTjvo+7gQeSVGUZHxpx9FDwoL5iC7hUz/LiRA8wMbqfnb90xKfm1/HHkQ==
if [[ "$(openssl dgst -sha256 -r "$franken" | cut -d ' ' -f 1)" != "$franken_integrity" ]]; then
    printf 'FrankenThreeD source archive integrity mismatch\n' >&2
    exit 65
fi
actual="$(openssl dgst -sha512 -binary "$three" | openssl base64 -A)"
if [[ "$actual" != "$three_integrity" ]]; then
    printf 'Three.js r186 tarball integrity mismatch\n' >&2
    exit 65
fi

wasm_revision="$(cat "$wasm/source-revision.txt")"
git cat-file -e "$wasm_revision^{commit}"
git diff --quiet "$wasm_revision" -- Cargo.toml Cargo.lock crates rust-toolchain.toml .cargo
native_revision="$(cat "$desktop_assets/source-revision.txt")"
git cat-file -e "$native_revision^{commit}"
git diff --quiet "$native_revision" -- Cargo.toml Cargo.lock crates/scriptbots-bevy crates/scriptbots-core crates/scriptbots-render/src/terrain_grass.png crates/scriptbots-render/src/terrain_rock.png crates/scriptbots-render/src/terrain_water.png rust-toolchain.toml .cargo vendor
site_revision="$(git rev-parse HEAD)"
work="$(mktemp -d "${output}.inputs.XXXXXX")"
mkdir "$work/franken" "$work/three"
tar -xf "$franken" -C "$work/franken"
tar -xf "$three" -C "$work/three" package/build/three.webgpu.js package/build/three.core.js package/LICENSE
cat > "$work/engine.mjs" <<'ENGINE'
export * from "./three/package/build/three.webgpu.js";
export { createWebGPURendererClass } from "./franken/tools/ingest/three_renderer.mjs";
ENGINE

release="$output/releases/$site_revision"
mkdir -p "$release/assets/wasm" "$release/assets/native" "$release/assets/fonts" "$release/lib" "$release/media" "$output/licenses" "$output/play" "$output/privacy" "$output/research/data"
cp web/style.css web/site.css web/site.mjs web/app.mjs web/simulation.worker.mjs web/study.worker.mjs web/replay.worker.mjs "$release/"
cp web/media/*.webp web/media/*.jpg "$release/media/"
cp web/brand/* "$output/"
cp web/robots.txt web/sitemap.xml "$output/"
# The Results chapter's scripts and data are published beside the page they are drawn into.
cp web/research/README.md web/research/measure.mjs web/research/determinism.mjs web/research/defaults.mjs web/research/charts.py "$output/research/"
cp web/research/data/*.json "$output/research/data/"
cp scenarios/evolution_meadow_v1.scenario.toml "$output/research/"
cp web/fonts/*.woff2 "$release/assets/fonts/"
cp web/fonts/inter-license.txt "$output/licenses/inter.txt"
cp web/fonts/jetbrains-mono-license.txt "$output/licenses/jetbrains-mono.txt"
cp web/licenses/wasm-bindgen-rayon.txt "$output/licenses/"
cp web/lib/*.mjs "$release/lib/"
cp web/_headers "$output/"
cp LICENSE "$output/licenses/scriptbots.txt"
cp "$work/franken/LICENSE" "$output/licenses/franken-threed.txt"
cp "$work/three/package/LICENSE" "$output/licenses/three.txt"
cp "$wasm/scriptbots_web.js" "$wasm/scriptbots_web_bg.wasm" "$release/assets/wasm/"
cp -R "$wasm/threaded" "$release/assets/wasm/"
# The homepage's parameter table is drawn from the defaults of the Wasm this site ships.
bun web/research/defaults.mjs "$release/assets/wasm" > "$work/defaults.json"
cp "$desktop_assets/"{water,grass,rock}.png "$release/assets/native/"
gzip -n -c "$desktop_assets/creatures.bin" > "$release/assets/native/creatures.bin.gz"
bun build "$work/engine.mjs" --target=browser --format=esm --minify --outfile "$release/assets/engine.mjs"
mkdir -p "$release/lib/renderers"
for module in inspector genome narrative interventions local-study remote checkpoint-lab study-report experiments experiment-view continuation-store world-view renderers/canvas; do
    bun build "crates/scriptbots-web/web/$module.js" --target=browser --format=esm --minify \
        --outfile "$release/lib/$module.js"
done
SCRIPTBOTS_DEFAULTS="$work/defaults.json" python3 - "$output" "$site_revision" "$wasm_revision" "$native_revision" "$franken_revision" "$three_revision" "$desktop_assets" <<'PY'
import gzip
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tomllib


def round_for_attribute(value):
    # Math.round ties toward positive infinity. Integer typed arrays store
    # nonfinite values as zero and discard the sign of zero.
    if not math.isfinite(value):
        return 0
    lower = math.floor(value)
    return lower + (value - lower >= 0.5)


def pack_normals(source, vertices):
    normals = bytearray(vertices * 8)
    for vertex, (x, y, z) in enumerate(struct.iter_unpack("<3f", source)):
        struct.pack_into(
            "<3H2x", normals, vertex * 8,
            round_for_attribute(x * 32767) & 0xFFFF,
            round_for_attribute(y * 32767) & 0xFFFF,
            round_for_attribute(z * 32767) & 0xFFFF,
        )
    return normals


def write_byte_planes(target, interleaved, stride):
    for lane in range(stride):
        target.write(interleaved[lane::stride])


def pack_field(source, packed):
    if source.read(4) != b"SBM1":
        raise ValueError(f"{source.name}: expected native SBM1 geometry")
    length = os.fstat(source.fileno()).st_size
    # SBM3 groups corresponding bytes across vertices or indices so gzip can
    # compress repeats. It preserves the browser mesh values from SBM2.
    packed.write(b"SBM3")
    while layer := source.read(16):
        _, vertices, indices, flags = struct.unpack("<4I", layer)
        xyz_bytes = vertices * 12
        color_bytes = vertices * 16 if flags & 1 else 0
        tail_bytes = vertices * 8 * (flags & 0b110).bit_count() + indices * 4
        if flags & ~0b111 or source.tell() + 2 * xyz_bytes + color_bytes + tail_bytes > length:
            raise ValueError(f"{source.name}: invalid native mesh layer")
        packed.write(layer)
        write_byte_planes(packed, source.read(xyz_bytes), 12)
        write_byte_planes(packed, pack_normals(source.read(xyz_bytes), vertices), 8)
        if color_bytes:
            colors = bytes(
                round_for_attribute(255 * min(max(value, 0), 1))
                for (value,) in struct.iter_unpack("<f", source.read(color_bytes))
            )
            write_byte_planes(packed, colors, 4)
        for flag in (2, 4):
            if flags & flag:
                write_byte_planes(packed, source.read(vertices * 8), 8)
        write_byte_planes(packed, source.read(indices * 4), 4)


out = pathlib.Path(sys.argv[1])
prefix = f"/releases/{sys.argv[2]}/"
release = out / prefix.strip("/")
# The upstream helper uses a Blob for CDN hosting. These modules are shipped
# together on one origin, so keep the site's same-origin worker policy.
worker_helper, = release.glob(
    "assets/wasm/threaded/snippets/wasm-bindgen-rayon-*/src/workerHelpers.no-bundler.js"
)
worker_source = worker_helper.read_text()
blob_worker = """      // The script is fetched as a blob so it works even if this script is
      // hosted remotely (e.g. on a CDN). This avoids a cross-origin
      // security error.
      let scriptBlob = await fetch(import.meta.url).then(r => r.blob());
      let url = URL.createObjectURL(scriptBlob);
      const worker = new Worker(url, {"""
revoke = "      URL.revokeObjectURL(url);\n"
if worker_source.count(blob_worker) != 1 or worker_source.count(revoke) != 1:
    raise ValueError("Unexpected wasm-bindgen-rayon worker helper")
worker_helper.write_text(
    worker_source.replace(blob_worker, "      const worker = new Worker(import.meta.url, {").replace(revoke, "")
)
# Keep every dependency in the same release namespace. During a rollout a
# cached document must never resolve to another build's Wasm or worker.
for page, links in {
    "index.html": {"./site.css": "site.css", "./site.mjs": "site.mjs",
                   "./style.css": "style.css", "./app.mjs": "app.mjs"},
    "play/index.html": {"../style.css": "style.css", "../app.mjs": "app.mjs"},
    "404.html": {"/style.css": "style.css"},
    "licenses/index.html": {"../style.css": "style.css"},
    "privacy/index.html": {"../style.css": "style.css"},
}.items():
    html = (pathlib.Path("web") / page).read_text()
    for old, new in links.items():
        source = f'"{old}"'
        if html.count(source) != 1:
            raise ValueError(f"{page} must reference {old} exactly once")
        html = html.replace(source, f'"{prefix}{new}"')
    # Share cards are release-scoped too, so a social preview never mixes builds.
    html = html.replace('"https://scriptbots.org/media/', f'"https://scriptbots.org{prefix}media/')
    if page == "index.html":
        html = html.replace('"./media/', f'"{prefix}media/').replace('"./assets/', f'"{prefix}assets/')
        play = pathlib.Path("web/play/index.html").read_text()
        workbench = play.split("<!-- begin live workbench -->", 1)[1].split("<!-- end live workbench -->", 1)[0]
        html = html.replace("<!-- live workbench -->", workbench)
        # Each measured figure is drawn from the committed run data at build time.
        sys.dont_write_bytecode = True
        sys.path.insert(0, "web/research")
        import charts
        figures = charts.render(pathlib.Path("web/research/data"))
        figures["parameters"] = charts.parameters(
            json.loads(pathlib.Path(os.environ["SCRIPTBOTS_DEFAULTS"]).read_text()),
            {name: tomllib.loads(pathlib.Path("scenarios", f"{name}.scenario.toml").read_text())["config"]
             for name, _ in charts.WORLDS},
        )
        figures["crates"] = charts.crate_map(pathlib.Path("."))
        for name, figure in figures.items():
            marker = f"<!-- chart: {name} -->"
            if html.count(marker) != 1:
                raise ValueError(f"index.html must place chart {name} exactly once")
            html = html.replace(marker, figure)
        if "<!-- chart:" in html:
            raise ValueError("index.html names a chart that charts.py does not draw")
    (out / page).write_text(html)
scenarios = {}
fields = {}
desktop = pathlib.Path(sys.argv[-1])


def pack_desktop_field(stem, *, prewarm=True):
    if not stem.startswith("field-") or not all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in stem):
        raise ValueError(f"Invalid desktop field name {stem!r}")
    key, dimensions = (desktop / f"{stem}.txt").read_text().splitlines()
    cols, rows, vertices, waterline = dimensions.split()
    if len(key) != 64 or int(vertices) != (int(cols) + 1) * (int(rows) + 1):
        raise ValueError(f"Invalid geometry metadata for {stem}")
    if key in fields:
        if fields[key]["file"] != stem:
            raise ValueError(f"Duplicate desktop terrain for {stem}")
        return
    fields[key] = {"file": stem, "columns": int(cols), "rows": int(rows),
                   "waterline": float(waterline), "prewarm": prewarm}
    packed_path = release / "assets" / "native" / f"{stem}.bin.gz"
    with (desktop / f"{stem}.bin").open("rb") as source, packed_path.open("xb") as target:
        with gzip.GzipFile(filename="", fileobj=target, mode="wb", compresslevel=6, mtime=0) as packed:
            pack_field(source, packed)


for name, label in (("evolution_meadow_v1", "Evolution Meadow"), ("meadow", "Timed Meadow"),
                    ("food_funded_meadow_v1", "Food-funded Meadow")):
    source = pathlib.Path("scenarios", f"{name}.scenario.toml")
    scenario = tomllib.loads(source.read_text())
    scenarios[name] = {"label": label, "seed": scenario["seeds"][0], "config": scenario["config"]}
    pack_desktop_field(f"field-{scenario['seeds'][0]}")
presets_root = pathlib.Path("web/presets")
presets = json.loads((presets_root / "index.json").read_text())
startup_presets = [preset for preset in presets if preset.get("startup") is True]
if len(startup_presets) != 1 or "desktopField" not in startup_presets[0]:
    raise ValueError("Choose exactly one startup preset with a desktop field")
startup_index = presets.index(startup_presets[0])
preset_output = release / "assets" / "presets"
preset_output.mkdir()
for preset in presets:
    ident = preset["id"]
    if not ident or not all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in ident):
        raise ValueError(f"Invalid evolved preset ID {ident!r}")
    name = f"{ident}.sbworld"
    contents = (presets_root / name).read_bytes()
    if hashlib.sha256(contents).hexdigest() != preset["sha256"]:
        raise ValueError(f"Scientific preset hash mismatch: {name}")
    (preset_output / name).write_bytes(contents)
    if "desktopField" in preset:
        pack_desktop_field(preset["desktopField"], prewarm=False)
(release / "assets/native-fields.mjs").write_text("export const fields = " + json.dumps(fields, separators=(",", ":")) + ";\n")
(preset_output / "catalog.mjs").write_text(
    "export const presets = " + json.dumps(presets, separators=(",", ":")) + ";\n"
    + f"export const startupPreset = presets[{startup_index}];\n"
)
(release / "assets/meadow.mjs").write_text(
    "export const scenarios = " + json.dumps(scenarios, separators=(",", ":"))
    + ";\nexport const defaultScenario = 'evolution_meadow_v1';\nexport const meadow = scenarios[defaultScenario];\n"
)
paths = sorted(path for path in out.rglob("*") if path.is_file())
manifest = dict(zip(("site", "wasm", "desktopAssets", "frankenThreeD", "three"), sys.argv[2:-1], strict=True))
manifest["sourceTreeClean"] = not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"]).strip()
manifest["assets"] = {path.relative_to(out).as_posix(): {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()} for path in paths}
(out / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
