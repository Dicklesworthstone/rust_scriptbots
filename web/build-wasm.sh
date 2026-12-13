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

# Shared memory is a link-time choice. Keep the compatible artifact above
# unshared and let the browser load this companion only on capable desktops.
threaded_target="${SCRIPTBOTS_THREADED_TARGET_DIR:-$target_directory/threaded}"
threaded_flags=(
    -C target-feature=+atomics,+bulk-memory,+mutable-globals
    -C link-arg=--shared-memory
    -C link-arg=--import-memory
    -C link-arg=--max-memory=2147483648
    -C link-arg=--export=__heap_base
    -C link-arg=--export=__tls_base
    -C link-arg=--export=__tls_size
    -C link-arg=--export=__tls_align
    -C link-arg=--export=__wasm_init_tls
)
CARGO_TARGET_DIR="$threaded_target" RUSTFLAGS="${threaded_flags[*]}" \
    cargo build --offline --locked --release -j 1 --target wasm32-unknown-unknown \
        --features wasm-threads -Z build-std=std,panic_abort -p scriptbots-web
"$bindgen" --target web --out-dir "$output/threaded" \
    "$threaded_target/wasm32-unknown-unknown/release/scriptbots_web.wasm"
printf '%s\n' "$SCRIPTBOTS_SOURCE_REVISION" > "$output/source-revision.txt"
