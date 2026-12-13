# wgpu-hal 26.0.6

The upstream source is the crates.io release archive. Its SHA-256 is
`a8d0e67224cc7305b3b4eb2cc57ca4c4c3afc665c1d1bee162ea806e19c47bdd`.

On macOS, the Metal backend retains the device before invoking synchronous
shader-library, raster-pipeline, and compute-pipeline compilation on a worker.
The retained `metal::Device` is `Send + Sync`. The short lock only guards
acquiring the handle, so unrelated render-time resource allocation can proceed.
