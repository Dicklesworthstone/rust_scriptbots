// Print the Rust defaults of a serial browser build as JSON, exactly as default_config() returns them.
// Usage: bun defaults.mjs <wasm dir>   (or node; the directory holds scriptbots_web{.js,_bg.wasm})
// web/build-site.sh runs this against the Wasm it packages, so the homepage's parameter table is
// always drawn from the build it ships with.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const dir = resolve(process.argv[2]);
const wasm = await import(pathToFileURL(dir + "/scriptbots_web.js").href);
await wasm.default({ module_or_path: readFileSync(dir + "/scriptbots_web_bg.wasm") });
process.stdout.write(JSON.stringify(wasm.default_config()) + "\n");
