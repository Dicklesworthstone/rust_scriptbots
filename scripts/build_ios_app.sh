#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || $2 != /* || $2 != *.app ]]; then
    echo "Usage: bash scripts/build_ios_app.sh simulator|device /absolute/output/ScriptBots.app" >&2
    exit 64
fi

case "$1" in
    simulator) target=aarch64-apple-ios-sim; sdk=iphonesimulator; platform=iPhoneSimulator ;;
    device) target=aarch64-apple-ios; sdk=iphoneos; platform=iPhoneOS ;;
    *) echo "Choose simulator or device." >&2; exit 64 ;;
esac

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
app=$2
if [[ -e $app || -L $app ]]; then
    echo "Choose a fresh output path. $app already exists." >&2
    exit 73
fi
cd "$repo"
export SDKROOT="$(xcrun --sdk "$sdk" --show-sdk-path)"
export IPHONEOS_DEPLOYMENT_TARGET=17.0
target_dir=${CARGO_TARGET_DIR:-"$repo/target"}
export CARGO_TARGET_DIR="$target_dir"
cargo build --locked --release --target "$target" -p scriptbots-bevy --bin scriptbots-ios

mkdir -p "$app"
cp "$target_dir/$target/release/scriptbots-ios" "$app/scriptbots-ios"
cp "$repo/crates/scriptbots-bevy/ios/Info.plist" "$app/Info.plist"
/usr/libexec/PlistBuddy -c "Add :CFBundleSupportedPlatforms array" \
    -c "Add :CFBundleSupportedPlatforms:0 string $platform" "$app/Info.plist"
plutil -lint "$app/Info.plist"
if [[ $1 == simulator ]]; then
    codesign --sign - "$app"
    codesign --verify --strict "$app"
fi
printf '%s\n' "$app"
