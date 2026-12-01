#!/usr/bin/env bash
# Build the standalone site's Wasm assets through a source-pinned DSR lane.
set -euo pipefail

if [[ $# != 1 || "$1" != /* || -e "$1" || -L "$1" ]]; then
    printf 'Usage: %s /absolute/fresh/wasm-output-directory\n' "$0" >&2
    exit 64
fi

output="$1"
cd "$(dirname "$0")/.."
expected="$(awk '/^name = "wasm-bindgen"$/ { getline; print $3 }' Cargo.lock | tr -d '"')"
bindgen="${WASM_BINDGEN_BIN:-wasm-bindgen}"
if [[ "$("$bindgen" --version)" != "wasm-bindgen $expected" ]]; then
    printf 'The site requires wasm-bindgen %s from Cargo.lock\n' "$expected" >&2
    exit 65
fi

target_directory="${CARGO_TARGET_DIR:?Set CARGO_TARGET_DIR to an external build directory}"
export SCRIPTBOTS_SOURCE_REVISION="$(git rev-parse HEAD)"
export SCRIPTBOTS_GIT_SHA="$SCRIPTBOTS_SOURCE_REVISION"
export SCRIPTBOTS_SOURCE_TREE_CLEAN=true
git diff --quiet HEAD -- .
test -z "$(git ls-files --others --exclude-standard)"
cargo build --offline --locked --release -j 1 --target wasm32-unknown-unknown -p scriptbots-web
mkdir "$output"
"$bindgen" --target web --out-dir "$output" \
    "$target_directory/wasm32-unknown-unknown/release/scriptbots_web.wasm"
printf '%s\n' "$SCRIPTBOTS_SOURCE_REVISION" > "$output/source-revision.txt"
