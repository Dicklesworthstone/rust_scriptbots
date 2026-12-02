# Bevy render 0.17.3

The upstream source is the crates.io release archive. Its SHA-256 is
`44117cbc9448b5a3118eb9c65bd9ec4c574be996148793be2443257daae6eb05`.

ScriptBots enables Bevy's existing asynchronous pipeline compilation on macOS
when the multithreaded renderer is enabled. The previous macOS exception and
the Apple Silicon cold-start measurements are discussed in
[Bevy issue #26151](https://github.com/bevyengine/bevy/issues/26151).
Set `SCRIPTBOTS_METAL_SYNC_PIPELINES=1` for the synchronous fallback in the
desktop window. Deterministic capture explicitly requests synchronous pipelines.

The blocking presentation lookup starts its requested pipeline before the rest
of the queue. The normal render schedule still processes the rest each frame.
