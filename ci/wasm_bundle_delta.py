"""Measure the bd-2z0.12.5 dependency change on the two original Git trees.

Run stage and report on the DSR controller, build on a single Linux RCH worker.
The proof directory is immutable input to verify. See README for the recipe.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SCHEMA = "scriptbots.wasm-bundle-delta.v1"
# git archive --format=tar with the default tar.umask. Pin the actual transfer,
# including file modes and Git's commit header, independently of the working tree.
REVISIONS = {
    "before": (
        "6659e6e116195aa66e15fdf61fdbab95c28f1088",
        "ab145cc093593e127088114897dfc580ce33d166b3dd68f7966a83afecfb9ee6",
    ),
    "after": (
        "0493a133b335e205620fdf5f3b8df9c5e5355a24",
        "563de70acafcdb45daf071962aac1651c2761c6e37728a5c7143fd65d98c0568",
    ),
}
LOCK = "6224dd2d4c1f3f967a0e525da9148bc9c153297d85ff54016ddb0a0d06373281"
REMOVED = {
    "rayon",
    "rayon-core",
    "wide",
    "crossbeam-deque",
    "crossbeam-epoch",
    "crossbeam-utils",
    "either",
    "bytemuck",
}
# wide 1.5.0 lists safe_arch in Cargo.lock but enables it only on x86/x86_64.
# Test every crate named in the old audit without claiming a phantom removal.
AUDITED = REMOVED | {"safe_arch"}
TARGET = "wasm32-unknown-unknown"
TOOLCHAIN = "nightly-2026-07-09"
ENV = {
    "RUSTUP_TOOLCHAIN": TOOLCHAIN,
    "CARGO_NET_GIT_FETCH_WITH_CLI": "true",
    "CARGO_BUILD_JOBS": "1",
    "CARGO_TERM_COLOR": "never",
    "CARGO_INCREMENTAL": "0",
    "CARGO_TARGET_DIR": "{work}/target",
    "RUSTFLAGS": "--remap-path-prefix={work}=/scriptbots",
    "LC_ALL": "C",
    "TZ": "UTC",
    "SOURCE_DATE_EPOCH": "0",
}
TREE = [
    "cargo",
    "tree",
    "--locked",
    "--target",
    TARGET,
    "-p",
    "scriptbots-web",
    "--edges",
    "normal,build",
    "--prefix",
    "depth",
    "--format",
    "{p}|{f}",
    "--no-dedupe",
]
PACK = [
    "wasm-pack",
    "build",
    "crates/scriptbots-web",
    "--target",
    "web",
    "--release",
    "--mode",
    "no-install",
    "--no-opt",
    "--out-dir",
    "{work}/pkg",
    "--",
    "--locked",
]
# Use the pinned executable directly, avoiding wasm-pack's cache/download fallback.
OPT = [
    "wasm-opt",
    "-O",
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "../pkg/scriptbots_web_bg.wasm",
    "-o",
    "../optimized.wasm",
]
ENCODERS = {"gzip": ["gzip", "-9", "-n", "-c"], "brotli": ["brotli", "-q", "11", "-c"]}
ASSETS = {
    "raw": "raw.wasm",
    "wasm": "pkg/scriptbots_web_bg.wasm",
    "javascript": "pkg/scriptbots_web.js",
}


class Refusal(ValueError):
    """The two observations cannot support this comparison."""


def require(condition, reason):
    if not condition:
        raise Refusal(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing or aliased file: {path}")
    return path.read_bytes()


def identity(data):
    return {"bytes": len(data), "sha256": sha(data)}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def read_json(path):
    try:
        value = json.loads(read(path))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise Refusal(f"invalid JSON in {path}: {exc}") from exc
    require(isinstance(value, dict), f"expected JSON object in {path}")
    return value


def stage(root):
    root.mkdir()
    for lane, (commit, expected) in REVISIONS.items():
        command = ["git", "-c", "tar.umask=0002", "archive", "--format=tar", commit]
        with (root / f"{lane}.tar").open("xb") as output:
            subprocess.run(command, check=True, stdout=output, timeout=120)
        require(sha(read(root / f"{lane}.tar")) == expected, f"{lane}: source drift")
    shutil.copyfile(__file__, root / "wasm_bundle_delta.py")


def check_source(source, archive):
    expected = set()
    for entry in archive:
        if entry.isdir():
            continue
        path = source / entry.name
        expected.add(path)
        require(
            entry.isfile() and read(path) == archive.extractfile(entry).read(), f"dirty source: {entry.name}"
        )
        require((entry.mode & 0o111) == (path.stat().st_mode & 0o111), f"mode drift: {entry.name}")
    actual = {p for p in source.rglob("*") if not p.is_dir() or p.is_symlink()}
    require(expected == actual, "unexpected files in source")
    require(sha(read(source / "Cargo.lock")) == LOCK, "lock drift")


PINNED = {
    "rustc": "commit-hash: 14cae681329a63c622a6e1fbe1d30f9374bc51d8",
    "cargo": "cargo 1.99.0-nightly (59800466c 2026-07-07)",
    "wasm-pack": "wasm-pack 0.14.0",
    "wasm-bindgen": "wasm-bindgen 0.2.126",
    "wasm-opt": "wasm-opt version 123 (version_123)",
}
COMMANDS = {"graph": TREE, "package": PACK, "optimize": OPT}


def check_tool(tool, version):
    pin = PINNED[tool]
    require(isinstance(version, str), f"{tool}: missing version")
    matches = pin in version.splitlines() if tool == "rustc" else version == pin
    require(matches, f"{tool}: expected {pin}, got {version}")
    if tool == "rustc":
        require("host: x86_64-unknown-linux-gnu" in version.splitlines(), "wrong compiler host")


def observe_tools(env):
    tools = {}
    for tool in PINNED:
        version = subprocess.check_output(
            [tool, "-Vv" if tool == "rustc" else "--version"], env=env, text=True, timeout=60
        ).strip()
        check_tool(tool, version)
        tools[tool] = version
    return tools


def build_lane(root, lane):
    commit, digest = REVISIONS[lane]
    archive = Path(f"{lane}.tar")
    require(sha(read(archive)) == digest, f"{lane}: source drift")
    output = root / lane
    output.mkdir()
    work = Path(tempfile.mkdtemp(prefix="scriptbots-wasm-")).resolve()
    source = work / "source"
    paths = {key: os.environ[key] for key in ("HOME", "PATH", "RUSTUP_HOME", "CARGO_HOME")}
    # This process is already on the RCH worker. Bind wasm-pack's child cargo
    # and rustc to the same toolchain as the version and dependency probes.
    cargo = subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, "cargo"], env=paths, text=True, timeout=60
    ).strip()
    require(Path(cargo).is_absolute() and Path(cargo).is_file(), "missing pinned Cargo")
    paths["PATH"] = str(Path(cargo).parent) + os.pathsep + paths["PATH"]
    env = {**paths, **{key: value.format(work=work) for key, value in ENV.items()}}
    print(f"{lane} source={commit} build={work}", flush=True)
    tools = observe_tools(env)
    with tarfile.open(archive) as contents:
        contents.extractall(source, filter="data")
        check_source(source, contents)
        for name, template in COMMANDS.items():
            args = [arg.replace("{work}", str(work)) for arg in template]
            print(f"{lane} {name}: {args}", flush=True)
            with (
                (output / f"{name}.log").open("xb") as log,
                (output / f"{name}.stdout").open("xb") as stdout,
            ):
                process = subprocess.run(
                    args, env=env, cwd=source, timeout=1800, stderr=log, stdout=stdout, check=False
                )
            if process.returncode:
                print(read(output / f"{name}.log")[-2000:].decode(errors="replace"), file=sys.stderr)
                raise Refusal(f"{lane}: {name} exit {process.returncode}")
        check_source(source, contents)
    require(tools == observe_tools(env), f"{lane}: tool drift")
    shutil.copyfile(work / "target" / TARGET / "release/scriptbots_web.wasm", output / "raw.wasm")
    shutil.copytree(work / "pkg", output / "pkg")
    # Keep wasm-pack's unoptimized binding for audit, outside the shipped payload.
    (output / ASSETS["wasm"]).rename(output / "bindgen.wasm")
    shutil.copyfile(work / "optimized.wasm", output / ASSETS["wasm"])
    evidence = {
        "commit": commit,
        "work": str(work),
        "archive_sha256": digest,
        "lock_sha256": LOCK,
        "commands": COMMANDS,
        "environment": {**paths, **ENV},
        "tools": tools,
        "outputs": inventory(output),
    }
    write_json(output / "build.json", evidence)


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"aliased output: {path}")
        name = path.relative_to(root).as_posix()
        if path.is_file() and name != "build.json":
            files[name] = identity(read(path))
    return files


def graph(data, lane):
    names = set()
    edges = set()
    stack = []
    for row in data.decode().splitlines():
        match = re.fullmatch(r"(\d+)([\w-]+) v[^|]+\|([^ ]*)(?: \(\*\))?", row)
        require(match, f"{lane}: malformed dependency row: {row}")
        level, name, features = match.groups()
        depth = int(level)
        require(depth <= len(stack) and (depth or not stack), f"{lane}: invalid tree depth")
        stack[depth:] = [name]
        require(stack[0] == "scriptbots-web", f"{lane}: graph root")
        if depth:
            edges.add((stack[-2], name))
        if name == "scriptbots-core":
            expected = {"default", "parallel", "simd_wide"} if lane == "before" else set()
            require(set(filter(None, features.split(","))) == expected, f"{lane}: core features")
        names.add(name)
    require(("scriptbots-brain", "scriptbots-core") in edges, f"{lane}: missing brain edge")
    require(("scriptbots-web", "scriptbots-core") in edges, f"{lane}: missing core edge")
    if lane == "before":
        for dep in ("rayon", "wide"):
            require(("scriptbots-core", dep) in edges, f"missing leaked edge: {dep}")
        require(AUDITED & names == REMOVED, "unexpected leaked graph")
    else:
        require(not AUDITED & names, f"leaked crates: {sorted(AUDITED & names)}")
    return names


def checked_build(root, lane):
    build = read_json(root / "build.json")
    commit, digest = REVISIONS[lane]
    require(build["commit"] == commit and build["archive_sha256"] == digest, f"{lane}: source mismatch")
    require(build["lock_sha256"] == LOCK, f"{lane}: lock drift")
    require(build["commands"] == COMMANDS, f"{lane}: command drift")
    env = build["environment"]
    require(all(env[k] == v for k, v in ENV.items()), f"{lane}: flag drift")
    require(
        set(env) - ENV.keys() == {"PATH", "HOME", "RUSTUP_HOME", "CARGO_HOME"},
        f"{lane}: unrecorded environment",
    )
    tools = build["tools"]
    for tool in PINNED:
        check_tool(tool, tools[tool])
    outputs = inventory(root)
    require(outputs == build["outputs"], f"{lane}: artifact drift")
    for step in COMMANDS:
        require(f"{step}.log" in outputs and f"{step}.stdout" in outputs, f"{lane}: missing logs")
    for name in ("raw.wasm", "bindgen.wasm", ASSETS["wasm"]):
        require(read(root / name).startswith(b"\0asm\x01\0\0\0"), f"{lane}: invalid {name}")
    package = read_json(root / "pkg/package.json")
    require(package["name"] == "scriptbots-web", f"{lane}: package mismatch")
    return build


def measure(data):
    sizes = {"plain": len(data)}
    for encoding, args in ENCODERS.items():
        encoded = subprocess.check_output(args, input=data, timeout=120)
        decoded = subprocess.check_output([args[0], "-d", "-c"], input=encoded, timeout=120)
        require(decoded == data, f"{encoding}: failed round trip")
        sizes[encoding] = len(encoded)
    require(all(size > 0 for size in sizes.values()), "empty asset or encoder result")
    return sizes


def encoder_versions():
    versions = {}
    for tool in ENCODERS:
        # Apple gzip writes its version to stderr. Only merge the version probe.
        versions[tool] = subprocess.check_output(
            [tool, "--version"], text=True, stderr=subprocess.STDOUT, timeout=30
        ).strip()
    require(all(versions.values()), "missing encoder version")
    return versions


def compare(root):
    require(not root.is_symlink(), "aliased proof directory")
    builds, graphs, sizes = {}, {}, {}
    for lane in REVISIONS:
        base = root / lane
        require(not base.is_symlink(), f"{lane}: aliased directory")
        builds[lane] = checked_build(base, lane)
        graphs[lane] = graph(read(base / "graph.stdout"), lane)
    for field in ("environment", "tools"):
        require(builds["before"][field] == builds["after"][field], f"{field} drift")
    require(graphs["before"] == graphs["after"] | REMOVED, "unrelated graph change")
    versions = encoder_versions()
    for lane in REVISIONS:
        sizes[lane] = {key: measure(read(root / lane / name)) for key, name in ASSETS.items()}
        # Browsers request the JS module and the optimized WASM independently.
        sizes[lane]["download"] = {
            codec: sizes[lane]["javascript"][codec] + sizes[lane]["wasm"][codec]
            for codec in sizes[lane]["wasm"]
        }
    delta = {}
    for asset, values in sizes["before"].items():
        delta[asset] = {}
        for codec, old in values.items():
            change = sizes["after"][asset][codec] - old
            delta[asset][codec] = {"bytes": change, "percent": round(change * 100 / old, 6)}
    require(encoder_versions() == versions, "encoder drift")
    return {
        "schema": SCHEMA,
        "scope": "Historical file bytes only. No runtime or browser parity measurement.",
        "parity_evidence": {"bd-2wj": "a4c63250", "bd-7mh6": "f577175d"},
        "builds": builds,
        "encoders": ENCODERS,
        "versions": versions,
        "assets": ASSETS,
        "graph": {k: sorted(v) for k, v in graphs.items()},
        "absent_in_both": sorted(AUDITED - graphs["before"] - graphs["after"]),
        "removed": sorted(REMOVED),
        "sizes": sizes,
        "after_minus_before": delta,
    }


def check_report(root, saved):
    actual = compare(root)
    require(saved == actual, "manifest differs from recomputed evidence")
    return actual


def verify(root):
    return check_report(root, read_json(root / "comparison.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["stage", "build", "report", "verify"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    if args.operation == "stage":
        stage(root)
    elif args.operation == "build":
        root.mkdir(exist_ok=True)
        require(not any(root.iterdir()), "output must be empty")
        for lane in REVISIONS:
            build_lane(root, lane)
    else:
        if args.operation == "report":
            write_json(root / "comparison.json", compare(root))
        result = verify(root)
        for lane, build in result["builds"].items():
            print(lane, build["commit"], len(result["graph"][lane]), "crates", result["sizes"][lane])
            print(json.dumps(build))
        print("Verified removed:", result["removed"], "delta:", result["after_minus_before"])


if __name__ == "__main__":
    try:
        main()
    except (Refusal, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"REFUSED {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
