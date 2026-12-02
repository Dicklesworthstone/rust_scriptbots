//! Offscreen live-render capture + golden evidence machinery (bd-2z0.14.3.4).
//!
//! The plan's evidence taxonomy (9.4 / bd-2z0.1.3) distinguishes a
//! SemanticProjection (CPU reference image) from an OffscreenLiveRenderer:
//! the REAL Bevy render graph (terrain chunks, agent parts, lighting, HDR
//! tonemapping) rendered into an offscreen texture and read back. Until this
//! module existed the only "goldens" were CPU circle rasterizers that could
//! ship a dead GPU pipeline green. Everything here is adapter-honest: the
//! provenance block records exactly which adapter/backend produced a frame,
//! and golden comparison is a per-lane decision (software adapters in CI,
//! DSR-blessed goldens for real GPUs).
//!
//! Determinism contract: fixed exposure (no AutoExposure), fixed camera
//! poses, fixed viewport, synchronous pipeline compilation and attachment
//! warmup frames. Two captures of the same world state on the same
//! adapter are byte-identical (asserted in tests). Cross-adapter byte
//! identity is NOT claimed — that is what the provenance labels are for.
//!
//! Documented pipeline contract: captures render through the real HDR +
//! tonemapping chain (AcesFitted, fixed exposure — no AutoExposure).
//! The bd-x6v6 investigation proved the capture camera must be spawned
//! BEFORE `App::finish()` (Startup), because camera-dependent plugin
//! initialization for the HDR path only runs for cameras present at finish
//! time; a camera spawned later renders into its internal HDR texture but
//! the out attachment stays initial-fill black. `setup_capture_rig` is
//! therefore a Startup system and the camera/sun are app-lifetime entities
//! (configure_session never respawns them).

use anyhow::{Context, Result, anyhow};
use bevy::asset::RenderAssetUsages;
use bevy::camera::RenderTarget;
use bevy::camera::prelude::*;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue, WgpuWrapper,
};
use bevy::render::settings::{RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::{RenderApp, RenderPlugin};
use bevy::window::{ExitCondition, WindowPlugin};
use scriptbots_core::{RenderQuality, RenderSettings, WorldState};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

use crate::{
    AccessibilityState, AgentMeshes, AgentRegistry, ReflectionProbeAssets, SnapshotState,
    TerrainChunkRegistry, WorldSnapshot, sync_world,
};

// ---------------------------------------------------------------------------
// Provenance + comparison (pure, GPU-free).
// ---------------------------------------------------------------------------

/// Schema tag for provenance manifests (`scriptbots.capture-provenance.v1`).
pub const PROVENANCE_SCHEMA: &str = "scriptbots.capture-provenance.v1";

const READBACK_MAP_TIMEOUT: Duration = Duration::from_secs(10);
const READBACK_POLL_INTERVAL: Duration = Duration::from_millis(1);

fn wait_for_readback_map<E>(
    receiver: &std::sync::mpsc::Receiver<std::result::Result<(), E>>,
    timeout: Duration,
    mut poll_once: impl FnMut() -> Result<()>,
) -> Result<()>
where
    E: std::fmt::Display,
{
    let started = Instant::now();
    let timeout_error = || anyhow!("readback map timed out after {timeout:?} (wedged GPU?)");
    let mut has_polled = false;
    loop {
        // Permit one immediate progress check even for a zero timeout, then
        // never begin another poll after the deadline.
        if has_polled && started.elapsed() >= timeout {
            return Err(timeout_error());
        }
        has_polled = true;

        // wgpu 26 has no bounded `PollType::Wait`. Polling once is explicitly
        // nonblocking, so the deadline below remains reachable even when the
        // submitted GPU work never completes.
        let poll_result = poll_once();
        match receiver.try_recv() {
            Ok(result) => {
                return result.map_err(|error| anyhow!("readback buffer map failed: {error}"));
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(anyhow!(
                    "readback map callback channel disconnected before completion"
                ));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => poll_result?,
        }

        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(timeout_error());
        }
        std::thread::sleep(READBACK_POLL_INTERVAL.min(remaining));
    }
}

const fn readback_poll_type() -> wgpu::PollType {
    wgpu::PollType::Poll
}

fn poll_readback_device(device: &RenderDevice) -> Result<()> {
    device
        .poll(readback_poll_type())
        .map(|_| ())
        .map_err(|error| anyhow!("device poll during readback: {error}"))
}

/// Full provenance for one captured frame: everything needed to decide
/// whether a golden comparison is same-class and to reproduce the frame.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CaptureProvenance {
    /// Schema tag (`scriptbots.capture-provenance.v1`).
    pub schema: String,
    /// Scientific identity of the world state this frame depicts.
    ///
    /// `None` only when the digest could not be computed; it never means two
    /// worlds agreed. A capture that cannot say which world it shows is not
    /// evidence of anything (bd-2z0.14.3.4).
    #[serde(default)]
    pub world_digest: Option<String>,
    /// Explicit pose interpolation between two supplied science cuts. Such a
    /// frame is not itself a scientific state: `world_digest` is absent and
    /// both actual endpoint identities live here. Other cues use the later cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpolation: Option<CaptureInterpolation>,
    /// Scene name from the manifest.
    pub scene: String,
    /// World RNG seed.
    pub seed: u64,
    /// Tick captured.
    pub tick: u64,
    /// Frontend identifier (`bevy_offscreen`).
    pub frontend: String,
    /// Adapter name from the GPU probe (`unknown` when probing failed).
    pub adapter_name: String,
    /// Backend (Metal/Vulkan/D3D12/GL) or `unknown`.
    pub backend: String,
    /// Device class (DiscreteGpu/IntegratedGpu/Cpu/...) or `unknown`.
    pub device_type: String,
    /// Driver name reported by the adapter that produced this frame.
    ///
    /// The bd-2z0.14.3.3 acceptance names DRIVER explicitly, and it is not
    /// redundant with `adapter_name`: the same adapter on two driver builds can
    /// render differently, so a capture recording only the adapter cannot
    /// explain a golden that moved. `None` means the backend reported none.
    #[serde(default)]
    pub adapter_driver: Option<String>,
    /// Free-form driver version/build string from the same adapter.
    #[serde(default)]
    pub adapter_driver_info: Option<String>,
    /// Backend-specific vendor id, when reported.
    #[serde(default)]
    pub adapter_vendor_id: Option<u32>,
    /// Effective quality tier the capture rendered at.
    pub quality_tier: String,
    /// Viewport `[width, height]` in pixels.
    pub viewport: [u32; 2],
    /// Color encoding of the PNG bytes (`rgba8-srgb`).
    pub colorspace: String,
    /// `rustc -vV` first line (toolchain identity).
    pub rustc_version: String,
    /// Compile target triple.
    pub target_triple: String,
    /// Commit the source tree was on when this binary's build script ran,
    /// suffixed `-dirty` if that tree had uncommitted changes (bd-2z0.14.3.10).
    ///
    /// This is what lets a golden mismatch distinguish "the renderer changed"
    /// from "a different build produced this". World identity alone cannot:
    /// two trees can depict the same world and render it differently.
    ///
    /// Read it as an identifier, not a reproducibility proof. Cargo re-runs the
    /// build script when Git's HEAD or active ref moves, not on every source edit, so a
    /// value without `-dirty` means the tree was clean when the script last
    /// ran — not that it is clean now. `-dirty` appearing is therefore
    /// conclusive; its absence is merely the best the build can honestly claim.
    ///
    /// `None` when git is unavailable or this is not a repository (release
    /// tarballs, vendored builds).
    #[serde(default)]
    pub source_commit: Option<String>,
    /// FNV-1a-64 of the workspace `Cargo.lock` at build time (bd-2z0.14.3.10).
    ///
    /// Equal digests mean both artifacts linked the same resolved dependency
    /// graph, which `source_commit` does not establish on its own: the lock can
    /// move without a commit, and a commit can be rebuilt against a changed
    /// lock. Non-cryptographic — it answers "same file", not "untampered".
    ///
    /// `None` when the lock file could not be read.
    #[serde(default)]
    pub lock_digest: Option<String>,
    /// Whether the alarm-test corruption mode was active.
    pub corrupt: bool,
}

/// Reproducible presentation inputs; this does not certify that independently
/// supplied worlds belong to one verified replay or host session.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CaptureInterpolation {
    /// Versioned presentation rule, distinct from the scientific schema.
    pub schema: String,
    /// Earlier completed tick.
    pub previous_tick: u64,
    /// Later completed tick whose population, terrain and state cues are shown.
    pub current_tick: u64,
    /// Finite interpolation fraction in `[0, 1]`; never extrapolated.
    pub alpha: f32,
    /// Exact earlier scientific-state digest.
    pub previous_world_digest: String,
    /// Exact later scientific-state digest.
    pub current_world_digest: String,
}

/// One captured frame with its provenance.
#[derive(Debug, Clone)]
pub struct CapturedFrame {
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Tightly packed RGBA8 pixels (row-major, no row alignment padding).
    pub rgba8: Vec<u8>,
    /// Provenance block.
    pub provenance: CaptureProvenance,
}

/// Golden comparison thresholds. Defaults encode "same adapter, same
/// pipeline": sub-ULP raster jitter and timestamp-query nondeterminism must
/// not fail, but any real visual change must.
#[derive(Debug, Clone, Copy)]
pub struct CompareThresholds {
    /// A pixel counts as differing when any channel deviates by more.
    pub differing_channel: u8,
    /// Maximum allowed ratio of differing pixels.
    pub max_differing_ratio: f32,
    /// Maximum allowed mean absolute channel deviation over all pixels.
    pub max_mean_abs_diff: f32,
    /// Minimum allowed mean SSIM over all luma windows.
    pub min_ssim_mean: f32,
    /// Minimum allowed SSIM for the single worst luma window.
    pub min_ssim_window: f32,
}

impl Default for CompareThresholds {
    fn default() -> Self {
        Self {
            differing_channel: 8,
            max_differing_ratio: 0.005,
            max_mean_abs_diff: 0.5,
            // Structural gates are ADDITIVE: they can only fail a comparison the
            // per-channel gate would have passed, never rescue one it failed. A
            // perceptual score that could override a channel breach would be a
            // gate that talks itself out of a real regression, which is the
            // failure mode this whole harness exists to avoid.
            //
            // These defaults are deliberately loose because they are uncalibrated:
            // no GPU lane was available to measure real adapter jitter (bd-e6ff,
            // bd-oite). 0.98 mean rejects global structural change; 0.5 on a single
            // window rejects severe localized damage — a dead mesh, a material that
            // stopped shading, a bloom pass gone missing in one region — while
            // sitting far above anything raster jitter produces. Tighten once a
            // real-GPU lane can measure the true noise floor.
            min_ssim_mean: 0.98,
            min_ssim_window: 0.5,
        }
    }
}

/// Statistics from one frame comparison.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DiffStats {
    /// Pixels whose channel deviation exceeded the threshold.
    pub differing_pixels: u64,
    /// Total pixels.
    pub total_pixels: u64,
    /// differing / total.
    pub differing_ratio: f64,
    /// Largest single-channel absolute deviation.
    pub max_channel_diff: u8,
    /// Mean absolute channel deviation over all channels of all pixels.
    pub mean_abs_diff: f64,
    /// Mean SSIM over all 8x8 luma windows, in `[-1, 1]` (1.0 = identical).
    ///
    /// Structural, not per-channel: it answers "does this look like the same
    /// image" where [`mean_abs_diff`](Self::mean_abs_diff) answers "how far
    /// apart are the numbers" (bd-2z0.14.3.10 item 3).
    pub ssim_mean: f64,
    /// SSIM of the WORST 8x8 luma window.
    ///
    /// The mean is dominated by the many untouched windows, so localized damage
    /// — one dead mesh, a broken shader on one material, a bloom pass that
    /// stopped contributing in one region — barely moves it. The worst window
    /// is what actually notices, which is why the gate uses both.
    pub ssim_min: f64,
    /// Whether the comparison passed the thresholds.
    pub pass: bool,
}

/// Whether a lane may certify PIXELS, as opposed to merely proving the capture
/// path compiles and runs.
///
/// This is the bd-2z0.14.3.10 item 4 decision made explicit and given one home,
/// instead of an `eprintln!` inside a test helper that produced no record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelEvidenceVerdict {
    /// The adapter may produce pixel evidence: goldens rendered here mean something.
    Admissible,
    /// The lane may run as a smoke check but must never certify pixels. The
    /// payload is actionable text naming what was found and what to do.
    SmokeOnly(String),
}

impl PixelEvidenceVerdict {
    /// Whether pixel evidence from this lane can be trusted.
    #[must_use]
    pub const fn admissible(&self) -> bool {
        matches!(self, Self::Admissible)
    }
}

/// Decide whether an adapter may certify pixels (bd-2z0.14.3.10 item 4).
///
/// Earlier Linux worker builds returned blank frames despite reporting full
/// Vulkan capability. That observation established the smoke-only policy; it
/// was not a hardware impossibility proof. Later source-bound llvmpipe captures
/// produced nonuniform honest and material-corrupted frames with identical
/// world identity and unchanged background regions. Therefore neither this
/// verdict nor its message may claim that all current software captures are blank.
///
/// A successful diagnostic pair does not qualify the software lane's scene,
/// tier and repeatability coverage. Until that separate qualification is
/// reviewed, software may run diagnostics but cannot certify pixels. The
/// nonblank guard and comparison thresholds remain unchanged.
///
/// Scope note: `Virtual` and `Unknown` adapters stay admissible, preserving the
/// behaviour this replaced rather than quietly widening the refusal. Neither has
/// been measured returning blank frames. Whether an unclassifiable adapter should
/// be trusted to certify pixels is a real question, but it is a different one
/// than this bead asked, and answering it by side effect would be the same
/// overreach the decision above declines to make about llvmpipe.
#[must_use]
pub fn pixel_evidence_verdict(gpu: Option<&scriptbots_core::GpuInfo>) -> PixelEvidenceVerdict {
    match gpu {
        None => PixelEvidenceVerdict::SmokeOnly(
            "no GPU adapter was found, so nothing rendered; a capture from this lane \
             proves the code path runs, never what it looks like (bd-2z0.14.3.10)"
                .to_string(),
        ),
        Some(info) if info.class == scriptbots_core::GpuClass::Software => {
            PixelEvidenceVerdict::SmokeOnly(format!(
                "software rasterizer ({}) may run as a smoke check but must not certify \
                 pixels. Earlier builds returned blank frames; nonblank diagnostic \
                 captures now exist, but the software lane remains unqualified; \
                 investigate its scene, tier and repeatability coverage before \
                 promoting pixel evidence; use an admissible GPU lane for qualification \
                 (bd-2z0.14.3.10 item 4)",
                info.name
            ))
        }
        Some(_) => PixelEvidenceVerdict::Admissible,
    }
}

/// Explain a blank capture in terms of what the lane could ever have proven
/// (bd-2z0.14.3.3 item 4).
///
/// The blank guard used to report only its symptom — "produced a blank or
/// uniform RGB frame" — which reads identically in two situations that call for
/// opposite responses:
///
/// * a software rasterizer, where the observed blank is a failed diagnostic on
///   a lane that is not qualified to certify pixels. Software rendering can
///   produce content; its policy status does not excuse a blank result.
/// * a discrete or integrated GPU, where a uniform frame means the pipeline
///   genuinely failed. Something IS broken, and reading it as a lane limitation
///   would file a real rendering bug as an environment quirk.
///
/// Collapsing those into one message is how a harness trains its readers to
/// ignore it. The verdict is sourced from [`pixel_evidence_verdict`] rather than
/// re-deciding here, so there is exactly one place that knows which adapters can
/// certify pixels.
fn blank_frame_error(gpu: Option<&scriptbots_core::GpuInfo>) -> anyhow::Error {
    match pixel_evidence_verdict(gpu) {
        PixelEvidenceVerdict::SmokeOnly(reason) => anyhow!(
            "offscreen capture produced a blank or uniform RGB frame, and this lane \
             could not have certified pixels in the first place: {reason}"
        ),
        PixelEvidenceVerdict::Admissible => anyhow!(
            "offscreen capture produced a blank or uniform RGB frame on {}, an adapter \
             that IS admissible for pixel evidence — so this is a real pipeline failure \
             (camera, lighting, extraction or readback), not a lane limitation, and it \
             must not be dismissed as one",
            gpu.map_or("an unknown adapter", |info| info.name.as_str())
        ),
    }
}

/// Side length of the SSIM window, in pixels.
const SSIM_WINDOW: usize = 8;

/// Rec. 709 luma of an RGBA8 pixel, matching the luminance basis the rest of
/// the harness uses.
fn luma8(pixel: &[u8; 4]) -> f64 {
    0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
}

/// Mean and worst-window SSIM between two same-shape RGBA8 frames.
///
/// Standard single-scale SSIM over non-overlapping `SSIM_WINDOW` blocks of the
/// luma channel, with the usual C1/C2 stabilizers so flat identical regions
/// score exactly 1.0 instead of dividing by zero. Non-overlapping blocks (not a
/// sliding Gaussian) keep this O(pixels) and fully deterministic, which matters
/// because it runs inside a golden gate.
///
/// Edge blocks are skipped when the frame is not a multiple of the window; a
/// partial block has too few samples for a meaningful variance and would add
/// noise to the very statistic being gated on.
fn ssim_luma(golden: &[u8], candidate: &[u8], width: u32, height: u32) -> (f64, f64) {
    // 8-bit dynamic range, the standard SSIM constants.
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);

    let width = width as usize;
    let height = height as usize;
    let g = golden.as_chunks::<4>().0;
    let c = candidate.as_chunks::<4>().0;

    let mut sum = 0.0_f64;
    let mut windows = 0_u64;
    let mut worst = f64::INFINITY;

    let blocks_y = height / SSIM_WINDOW;
    let blocks_x = width / SSIM_WINDOW;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let (mut gs, mut cs) = (0.0_f64, 0.0_f64);
            let (mut gss, mut css, mut gcs) = (0.0_f64, 0.0_f64, 0.0_f64);
            for row in 0..SSIM_WINDOW {
                let base = (by * SSIM_WINDOW + row) * width + bx * SSIM_WINDOW;
                for col in 0..SSIM_WINDOW {
                    let gl = luma8(&g[base + col]);
                    let cl = luma8(&c[base + col]);
                    gs += gl;
                    cs += cl;
                    gss += gl * gl;
                    css += cl * cl;
                    gcs += gl * cl;
                }
            }
            let n = (SSIM_WINDOW * SSIM_WINDOW) as f64;
            let g_mean = gs / n;
            let c_mean = cs / n;
            // Population variance/covariance: the window IS the population.
            let g_var = (gss / n) - g_mean * g_mean;
            let c_var = (css / n) - c_mean * c_mean;
            let cov = (gcs / n) - g_mean * c_mean;

            let numerator = (2.0 * g_mean * c_mean + C1) * (2.0 * cov + C2);
            let denominator = (g_mean * g_mean + c_mean * c_mean + C1) * (g_var + c_var + C2);
            let score = if denominator == 0.0 {
                1.0
            } else {
                numerator / denominator
            };
            sum += score;
            worst = worst.min(score);
            windows += 1;
        }
    }

    if windows == 0 {
        // Frame smaller than one window: no structural claim is possible, so
        // report the neutral value and let the per-channel gate decide alone.
        return (1.0, 1.0);
    }
    (sum / windows as f64, worst)
}

/// Compare two tightly packed RGBA8 buffers of the same dimensions.
///
/// # Errors
/// Returns an error when the buffers do not both contain exactly
/// `width * height * 4` bytes (a fail-closed shape mismatch, never a pass).
pub fn compare_frames(
    golden: &[u8],
    candidate: &[u8],
    width: u32,
    height: u32,
    thresholds: &CompareThresholds,
) -> Result<DiffStats> {
    let expected = width as usize * height as usize * 4;
    if golden.len() != expected || candidate.len() != expected {
        return Err(anyhow!(
            "frame shape mismatch: expected {expected} bytes ({width}x{height} RGBA8), \
             golden {} bytes, candidate {} bytes",
            golden.len(),
            candidate.len()
        ));
    }
    // Count PIXELS, not channels. The previous form counted differing channels
    // and divided by four, which is only equivalent when every differing pixel
    // differs in all four channels. A single-channel regression — a red shift,
    // a dead blue term, an alpha-only change — was therefore reported at a
    // QUARTER of its true extent, making it four times less likely to breach
    // max_differing_ratio. A golden comparison that under-reports difference is
    // an evidence check weaker than it claims to be (bd-2z0.14.3.4 round-1
    // audit).
    let mut differing_pixels = 0_u64;
    let mut max_channel_diff = 0_u8;
    let mut abs_sum = 0_u64;
    for (g_px, c_px) in golden
        .as_chunks::<4>()
        .0
        .iter()
        .zip(candidate.as_chunks::<4>().0.iter())
    {
        let mut pixel_differs = false;
        for channel in 0..4 {
            let diff = g_px[channel].abs_diff(c_px[channel]);
            max_channel_diff = max_channel_diff.max(diff);
            abs_sum += u64::from(diff);
            pixel_differs |= diff > thresholds.differing_channel;
        }
        if pixel_differs {
            differing_pixels += 1;
        }
    }
    let total_pixels = u64::from(width) * u64::from(height);
    let differing_ratio = differing_pixels as f64 / total_pixels as f64;
    let mean_abs_diff = abs_sum as f64 / (total_pixels * 4) as f64;
    // Structural agreement, which the per-channel statistics above cannot see.
    // A localized regression can hold differing_ratio under its threshold and
    // mean_abs_diff near zero purely by being small, while looking obviously
    // wrong (bd-2z0.14.3.10 item 3).
    let (ssim_mean, ssim_min) = ssim_luma(golden, candidate, width, height);
    let pass = differing_ratio <= f64::from(thresholds.max_differing_ratio)
        && mean_abs_diff <= f64::from(thresholds.max_mean_abs_diff)
        && ssim_mean >= f64::from(thresholds.min_ssim_mean)
        && ssim_min >= f64::from(thresholds.min_ssim_window);
    Ok(DiffStats {
        differing_pixels,
        total_pixels,
        differing_ratio,
        max_channel_diff,
        mean_abs_diff,
        ssim_mean,
        ssim_min,
        pass,
    })
}

/// Render the per-pixel absolute difference of two same-shape frames as an
/// RGBA8 heatmap (green = identical, red = max deviation), for artifact
/// triage on golden mismatches.
///
/// # Errors
/// Same shape contract as [`compare_frames`].
pub fn diff_heatmap(golden: &[u8], candidate: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if golden.len() != expected || candidate.len() != expected {
        return Err(anyhow!(
            "heatmap shape mismatch: expected {expected} bytes, got {} + {}",
            golden.len(),
            candidate.len()
        ));
    }
    let mut out = Vec::with_capacity(expected);
    for px in golden
        .as_chunks::<4>()
        .0
        .iter()
        .zip(candidate.as_chunks::<4>().0.iter())
    {
        let (g, c) = (px.0, px.1);
        let diff = g[0]
            .abs_diff(c[0])
            .max(g[1].abs_diff(c[1]))
            .max(g[2].abs_diff(c[2]));
        out.push(diff);
        out.push(255 - diff);
        out.push(0);
        out.push(255);
    }
    Ok(out)
}

/// Undo the 256-byte row-pitch alignment wgpu applies to texture readbacks.
/// Returns the input unchanged when the pitch is already tight.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn unpad_readback(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    let tight_pitch = width as usize * 4;
    let aligned_pitch = tight_pitch.div_ceil(256) * 256;
    let mut out = Vec::with_capacity(tight_pitch * height as usize);
    for row in 0..height as usize {
        let start = row * aligned_pitch;
        let end = start + tight_pitch;
        if end > data.len() {
            break;
        }
        out.extend_from_slice(&data[start..end]);
    }
    out
}

/// Minimum summed per-channel RGB range for a frame to count as evidence.
///
/// Chosen to sit far below any real render and far above sampling noise
/// (bd-2z0.14.3.8). The live alarm test asserts a spread above 24 on an honest
/// frame, so a production floor of 8 rejects the degenerate cases without
/// second-guessing a legitimately dark scene that the alarm would still accept.
const MIN_EVIDENCE_RGB_SPREAD: u32 = 8;

/// Return true when an RGBA8 buffer contains no visible RGB evidence.
///
/// Alpha is deliberately ignored: the render target's initial fill is opaque
/// black, so counting its `255` alpha byte as content would turn a dead
/// pipeline into a successful capture.
///
/// A uniform clear colour is not evidence either — but neither is a frame that
/// differs from uniform by a single unit. The original form of this guard
/// asked only whether ANY pixel differed from the first in ANY channel by ANY
/// amount, and bd-2z0.14.3.8 caught it accepting a 160x120 frame whose total
/// per-channel range was 1. That is blank to a human and blank for every
/// evidentiary purpose, yet it was returned as a legitimate `CapturedFrame`
/// and would have been admitted to the golden-image lane. Only the live alarm
/// test, with a stricter threshold than production, noticed.
///
/// So the bar is now a measured range rather than mere inequality: the summed
/// per-channel spread must reach [`MIN_EVIDENCE_RGB_SPREAD`].
#[must_use]
pub fn rgba8_is_visually_blank(bytes: &[u8]) -> bool {
    let pixels = bytes.as_chunks::<4>().0;
    if pixels.is_empty() {
        return true;
    }
    let mut min = [u8::MAX; 3];
    let mut max = [u8::MIN; 3];
    let mut has_nonzero_rgb = false;
    for pixel in pixels {
        for channel in 0..3 {
            let value = pixel[channel];
            has_nonzero_rgb |= value != 0;
            min[channel] = min[channel].min(value);
            max[channel] = max[channel].max(value);
        }
    }
    let spread: u32 = (0..3).map(|c| u32::from(max[c] - min[c])).sum();
    !has_nonzero_rgb || spread < MIN_EVIDENCE_RGB_SPREAD
}

/// Encode tightly packed RGBA8 pixels as PNG bytes.
///
/// # Errors
/// Returns an error on shape mismatch or encoder failure.
pub fn encode_png(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if rgba8.len() != expected {
        return Err(anyhow!(
            "png encode shape mismatch: expected {expected} bytes, got {}",
            rgba8.len()
        ));
    }
    let mut out = std::io::Cursor::new(Vec::new());
    let buffer = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| anyhow!("png encode: buffer rejected"))?;
    image::DynamicImage::ImageRgba8(buffer)
        .write_to(&mut out, image::ImageFormat::Png)
        .context("png encode failed")?;
    Ok(out.into_inner())
}

/// Decode a PNG into `(width, height, tightly packed RGBA8)`.
///
/// # Errors
/// Returns an error on malformed input.
pub fn decode_png(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .context("png decode failed")?
        .to_rgba8();
    let (width, height) = image.dimensions();
    Ok((width, height, image.into_raw()))
}

// ---------------------------------------------------------------------------
// Offscreen live renderer.
// ---------------------------------------------------------------------------

/// Configuration for one offscreen capture context.
#[derive(Debug, Clone)]
pub struct OffscreenCaptureConfig {
    /// Viewport `(width, height)` in pixels.
    pub viewport: (u32, u32),
    /// Render settings (quality tier resolved against the probed adapter).
    pub render_settings: RenderSettings,
    /// Logging owner when the process-wide capture app is first constructed.
    /// Later sessions reuse that app and never initialize logging again.
    pub logging: crate::LoggingOwnership,
    /// Alarm-test corruption: bind a nonuniform emissive texture to terrain
    /// materials. Background, lighting and camera inputs stay unchanged; a
    /// difference requires the terrain render path to execute.
    pub corrupt: bool,
}

/// Failures that can occur before the Bevy render app owns a device.
///
/// Bevy's automatic renderer initialization uses `expect` for adapter
/// selection and `unwrap` for device creation. The release profile aborts on
/// panic, so the capture harness creates these resources itself and reports
/// every initialization failure before handing them to [`RenderPlugin`].
#[derive(Debug)]
pub enum CaptureRendererInitError {
    /// No adapter satisfies the selected backend and fallback policy.
    AdapterUnavailable,
    /// `WGPU_ADAPTER_NAME` selected an adapter that is not present.
    RequestedAdapterUnavailable {
        /// Requested adapter name.
        requested: String,
        /// Backends enabled for this process.
        backends: wgpu::Backends,
    },
    /// Bevy requested features the selected adapter does not expose.
    UnsupportedFeatures {
        /// Actual adapter name.
        adapter: String,
        /// Required features absent from the adapter.
        missing: wgpu::Features,
    },
    /// Bevy's requested limits exceed the selected adapter's limits.
    UnsupportedLimits {
        /// Actual adapter name.
        adapter: String,
        /// Human-readable list of violated limits.
        violations: String,
    },
    /// Bevy changed its defaults to use a constrained-limit policy that this
    /// manually mirrored initializer does not yet implement.
    UnsupportedConfiguration(&'static str),
    /// The adapter was selected, but creating its logical device failed.
    DeviceRequest {
        /// Actual adapter name.
        adapter: String,
        /// Actual adapter backend.
        backend: wgpu::Backend,
        /// Original wgpu failure.
        source: wgpu::RequestDeviceError,
    },
}

impl std::fmt::Display for CaptureRendererInitError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AdapterUnavailable => formatter.write_str(
                "no GPU adapter available for offscreen capture \
                 (software lane requires llvmpipe/lavapipe via WGPU_BACKEND, or a real GPU)",
            ),
            Self::RequestedAdapterUnavailable {
                requested,
                backends,
            } => write!(
                formatter,
                "requested GPU adapter {requested:?} is unavailable for backends {backends:?}"
            ),
            Self::UnsupportedFeatures { adapter, missing } => write!(
                formatter,
                "GPU adapter {adapter:?} lacks required Bevy features {missing:?}"
            ),
            Self::UnsupportedLimits {
                adapter,
                violations,
            } => write!(
                formatter,
                "GPU adapter {adapter:?} cannot satisfy Bevy limits: {violations}"
            ),
            Self::UnsupportedConfiguration(detail) => {
                write!(
                    formatter,
                    "unsupported Bevy renderer configuration: {detail}"
                )
            }
            Self::DeviceRequest {
                adapter,
                backend,
                source,
            } => write!(
                formatter,
                "GPU device creation failed for adapter {adapter:?} on {backend:?}: {source}"
            ),
        }
    }
}

impl std::error::Error for CaptureRendererInitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DeviceRequest { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// The offscreen image target handle shared with the scene setup.
#[derive(Resource, Clone)]
struct CaptureTarget(Handle<Image>);

/// Marker for the capture camera.
#[derive(Component)]
struct CaptureCamera;

/// Corruption flag resource (alarm tests).
#[derive(Resource, Clone, Copy, Default)]
struct CaptureCorrupt(bool);

#[derive(Component)]
struct CaptureMaterialBeforeCorruption {
    emissive: LinearRgba,
    texture: Option<Handle<Image>>,
}

fn apply_capture_corruption(
    corrupt: Res<CaptureCorrupt>,
    registry: Res<TerrainChunkRegistry>,
    originals: Query<&CaptureMaterialBeforeCorruption>,
    mut commands: Commands,
    mut materials: ResMut<Assets<crate::TerrainMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut cached_texture: Local<Option<Handle<Image>>>,
) {
    if registry.chunks.is_empty() {
        return;
    }
    let texture = corrupt.0.then(|| {
        cached_texture
            .get_or_insert_with(|| {
                // Distinct emission colors avoid replacing one blank frame
                // with another. Only rendered terrain can sample these pixels.
                let mut image = Image::new_fill(
                    Extent3d {
                        width: 2,
                        height: 2,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    &[
                        255, 0, 255, 255, 0, 255, 0, 255, 0, 255, 0, 255, 255, 0, 255, 255,
                    ],
                    TextureFormat::Rgba8UnormSrgb,
                    RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
                );
                image.sampler = bevy::image::ImageSampler::nearest();
                images.add(image)
            })
            .clone()
    });
    for chunk in registry.chunks.values() {
        if texture.is_none() && originals.get(chunk.entity).is_err() {
            continue;
        }
        let Some(material) = materials.get_mut(&chunk.material) else {
            continue;
        };
        let material = &mut material.base;
        if let Some(texture) = &texture {
            if originals.get(chunk.entity).is_err() {
                commands
                    .entity(chunk.entity)
                    .insert(CaptureMaterialBeforeCorruption {
                        emissive: material.emissive,
                        texture: material.emissive_texture.clone(),
                    });
            }
            material.emissive = LinearRgba::rgb(4.0, 4.0, 4.0);
            material.emissive_texture = Some(texture.clone());
        } else if let Ok(original) = originals.get(chunk.entity) {
            material.emissive = original.emissive;
            material.emissive_texture = original.texture.clone();
            commands
                .entity(chunk.entity)
                .remove::<CaptureMaterialBeforeCorruption>();
        }
    }
}

/// Process-wide capture app. `bevy_render` keeps a process-global empty
/// bind group layout, so constructing a second render App in one process
/// panics; the harness therefore builds exactly one App (lazily) and
/// reconfigures it per scene via [`OffscreenCapture::run`].
static CAPTURE_APP: LazyLock<Mutex<Option<SendCaptureApp>>> = LazyLock::new(|| Mutex::new(None));

/// Send wrapper for the capture App. Bevy's `App` is `!Send` (it stores a
/// non-Send runner trait object and can hold non-Send resources).
///
/// SAFETY: the App is only ever accessed while holding `CAPTURE_APP`'s
/// mutex, so all access is exclusive and serialized; the App is never
/// cloned, never moved out of the static, and no reference to it escapes
/// the critical section (the session borrows it from the guard by
/// construction). Moving the App across threads at lock time therefore
/// cannot create aliasing or data races.
struct SendCaptureApp(App);

#[allow(unsafe_code)]
unsafe impl Send for SendCaptureApp {}

/// A headless, offscreen capture session on the process-wide render app.
///
/// Every [`Self::render`] call syncs the scene from the world state through
/// the exact `sync_world` system the interactive renderer uses, renders
/// into the offscreen target, and reads the pixels back. Sessions are
/// created by [`Self::run`], which fully resets the previous scene (all
/// entities despawned, registries reset, fresh render target) so scenes
/// cannot contaminate each other.
pub struct OffscreenCapture<'a> {
    app: &'a mut App,
    target: Handle<Image>,
    viewport: (u32, u32),
    effective: crate::EffectiveRenderSettings,
    adapter_name: String,
    backend: String,
    device_type: String,
    corrupt: bool,
    next_snapshot_revision: u64,
}

impl<'a> OffscreenCapture<'a> {
    /// Run `f` with a freshly configured capture session.
    ///
    /// The first call in the process builds the render app; every call
    /// reconfigures it for `config`: previous scene entities are wiped,
    /// registries reset, a new offscreen target of the requested viewport
    /// is created, and the scene rig is respawned.
    ///
    /// # Errors
    /// Returns an error when the viewport is out of range, no GPU adapter is
    /// available, or render-device initialization failed on first build. A
    /// missing GPU must surface here, never as a silently black frame.
    pub fn run<R>(
        config: &OffscreenCaptureConfig,
        f: impl FnOnce(&mut OffscreenCapture) -> Result<R>,
    ) -> Result<R> {
        config.render_settings.validate()?;
        if config
            .render_settings
            .auto_exposure
            .as_ref()
            .is_some_and(|settings| settings.enabled)
        {
            return Err(anyhow!(
                "offscreen capture requires fixed exposure; disable render.auto_exposure"
            ));
        }
        let (width, height) = config.viewport;
        if width == 0 || height == 0 || width > 8192 || height > 8192 {
            return Err(anyhow!(
                "capture viewport {width}x{height} outside 1..=8192"
            ));
        }
        let mut guard = CAPTURE_APP.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(SendCaptureApp(build_capture_app(config)?));
        }
        let SendCaptureApp(app) = guard.as_mut().expect("capture app present");
        let mut session = configure_session(app, config)?;
        f(&mut session)
    }

    /// Probed GPU info (always `Some` inside a session).
    #[must_use]
    pub fn gpu_info(&self) -> Option<&scriptbots_core::GpuInfo> {
        self.effective.gpu.as_ref()
    }

    /// Quality request received by the renderer before adapter policy is applied.
    #[must_use]
    pub const fn requested_quality(&self) -> RenderQuality {
        self.effective.requested
    }

    /// Effective quality tier the capture renders at.
    #[must_use]
    pub const fn tier(&self) -> RenderQuality {
        self.effective.tier
    }

    /// Pose the capture camera (Bevy space: world X-Z is the ground plane,
    /// +Y up). `look_at` orients the camera; `fov_deg` is vertical FOV.
    pub fn set_camera_pose(&mut self, pos: [f32; 3], look_at: [f32; 3], fov_deg: f32) {
        let mut cameras = self
            .app
            .world_mut()
            .query_filtered::<(&mut Transform, &mut Projection), With<CaptureCamera>>();
        for (mut transform, mut projection) in cameras.iter_mut(self.app.world_mut()) {
            *transform = Transform::from_xyz(pos[0], pos[1], pos[2])
                .looking_at(Vec3::new(look_at[0], look_at[1], look_at[2]), Vec3::Y);
            if let Projection::Perspective(perspective) = projection.as_mut() {
                perspective.fov = fov_deg.to_radians();
            }
        }
    }

    /// Provenance block for one capture (pixel hash lives in the scene log).
    ///
    /// `world_digest` is the scientific identity of the state that produced the
    /// frame. Without it an artifact records how it was rendered but not WHAT
    /// it depicts, so two captures of different worlds are indistinguishable
    /// once the process exits — which is exactly the question a golden
    /// mismatch asks (bd-2z0.14.3.4 round-1 audit: provenance omits world
    /// identity). `None` means the digest was unavailable, never that the
    /// worlds matched.
    #[must_use]
    pub fn provenance(
        &self,
        scene: &str,
        seed: u64,
        tick: u64,
        world_digest: Option<String>,
    ) -> CaptureProvenance {
        CaptureProvenance {
            schema: PROVENANCE_SCHEMA.to_string(),
            scene: scene.to_string(),
            seed,
            tick,
            world_digest,
            interpolation: None,
            frontend: "bevy_offscreen".to_string(),
            adapter_name: self.adapter_name.clone(),
            backend: self.backend.clone(),
            device_type: self.device_type.clone(),
            // Sourced from the resolved adapter rather than restated, so the
            // evidence cannot disagree with the capability report.
            adapter_driver: self
                .effective
                .gpu
                .as_ref()
                .and_then(|info| info.driver.clone()),
            adapter_driver_info: self
                .effective
                .gpu
                .as_ref()
                .and_then(|info| info.driver_info.clone()),
            adapter_vendor_id: self.effective.gpu.as_ref().and_then(|info| info.vendor_id),
            quality_tier: format!("{:?}", self.effective.tier),
            viewport: [self.viewport.0, self.viewport.1],
            colorspace: "rgba8-srgb".to_string(),
            rustc_version: option_env!("SCRIPTBOTS_RUSTC_VERSION")
                .or(option_env!("CARGO_PKG_RUST_VERSION"))
                .unwrap_or("unknown")
                .to_string(),
            target_triple: option_env!("SCRIPTBOTS_TARGET_TRIPLE")
                .unwrap_or(
                    if cfg!(target_arch = "aarch64") && cfg!(target_os = "macos") {
                        "aarch64-apple-darwin"
                    } else if cfg!(target_os = "macos") {
                        "x86_64-apple-darwin"
                    } else if cfg!(target_os = "linux") && cfg!(target_arch = "aarch64") {
                        "aarch64-unknown-linux-gnu"
                    } else if cfg!(target_os = "linux") {
                        "x86_64-unknown-linux-gnu"
                    } else {
                        "windows-msvc"
                    },
                )
                .to_string(),
            source_commit: option_env!("SCRIPTBOTS_SOURCE_COMMIT").map(str::to_string),
            lock_digest: option_env!("SCRIPTBOTS_LOCK_DIGEST").map(str::to_string),
            corrupt: self.corrupt,
        }
    }

    /// Render one frame from the current world state and read it back.
    ///
    /// The camera stays inactive between calls, so non-capture ticks cost no
    /// GPU time; the readback pumps the app until the GPU copy lands (a few
    /// frames), then detaches so no per-frame readback traffic persists.
    ///
    /// # Errors
    /// Returns an error when the world snapshot cannot be built or the
    /// readback does not complete within the pump budget (a wedged GPU).
    pub fn render(
        &mut self,
        world: &WorldState,
        scene: &str,
        seed: u64,
        tick: u64,
    ) -> Result<CapturedFrame> {
        let snapshot = WorldSnapshot::from_world(world)
            .ok_or_else(|| anyhow!("world snapshot unavailable at tick {tick}"))?;
        validate_capture_tick(snapshot.tick, tick)?;
        validate_capture_seed(world.agent_substream_protocol_v1().root_seed(), seed)?;
        // Scientific identity of the state being depicted, recorded alongside
        // how it was rendered (bd-2z0.14.3.4). Taken BEFORE rendering, so it
        // describes the world the frame actually shows. A digest failure is
        // reported as absent rather than silently omitted or faked — capture
        // itself is read-only over the world and must not fail on it.
        let world_digest = match world.world_digest_v1() {
            Ok(digest) => Some(digest.overall),
            Err(error) => {
                warn!(%error, "world digest unavailable for capture provenance");
                None
            }
        };
        self.render_snapshot(snapshot, scene, seed, tick, world_digest, None)
    }

    /// Render a deterministic pose sample between two observed worlds.
    ///
    /// This uses the interactive renderer's stable-UID, shortest-torus and
    /// discontinuity rules. Terrain, births/deaths and non-positional cues are
    /// taken from `current`; no scientific state is synthesized or advanced.
    /// Reduced motion and discontinuous agent paths use the current endpoint.
    /// The frame records both endpoint digests and the explicit fraction,
    /// rather than labeling an interpolated image as either endpoint state.
    ///
    /// # Errors
    /// Refuses non-finite/out-of-range fractions, unordered ticks, changed
    /// seed/configuration/epoch or unavailable scientific identities, as well
    /// as normal renderer failures.
    pub fn render_interpolated(
        &mut self,
        previous: &WorldState,
        current: &WorldState,
        scene: &str,
        seed: u64,
        alpha: f32,
    ) -> Result<CapturedFrame> {
        let (snapshot, interpolation) =
            prepare_interpolated_capture(previous, current, seed, alpha)?;
        self.render_snapshot(
            snapshot,
            scene,
            seed,
            current.tick().0,
            None,
            Some(interpolation),
        )
    }

    fn render_snapshot(
        &mut self,
        mut snapshot: WorldSnapshot,
        scene: &str,
        seed: u64,
        tick: u64,
        world_digest: Option<String>,
        interpolation: Option<CaptureInterpolation>,
    ) -> Result<CapturedFrame> {
        snapshot.revision = self.next_snapshot_revision;
        self.next_snapshot_revision = self
            .next_snapshot_revision
            .checked_add(1)
            .ok_or_else(|| anyhow!("offscreen capture snapshot revision overflow"))?;
        self.app
            .world_mut()
            .resource_mut::<SnapshotState>()
            .install_snapshot(snapshot);
        self.set_camera_active(true);
        // Frame 1: sync_world applies the snapshot; pipelines compile.
        self.app.update();
        if let Some(error) = self
            .app
            .world()
            .resource::<crate::AppearanceTable>()
            .error()
        {
            return Err(anyhow!("capture creature appearance failed: {error}"));
        }
        if let Some(error) = self
            .app
            .world()
            .resource::<crate::particle_render::ParticleScene>()
            .error()
        {
            return Err(anyhow!("capture visual-event particles failed: {error}"));
        }
        // Frame 2: draw after scene synchronization. Pipeline compilation is
        // synchronous in this offscreen app; a fixed frame count alone cannot
        // establish that asynchronous compiler tasks finished.
        self.app.update();
        // Frames 3-4: attachment/ViewTarget preparation has frame latency
        // (prepare_assets runs after ManageViews on the first frame).
        self.app.update();
        self.app.update();
        {
            let world = self.app.world_mut();
            {
                let mut probe = world.query_filtered::<Entity, With<CaptureCamera>>();
                let entities: Vec<Entity> = probe.iter(world).collect();
                for entity in entities {
                    let has_camera_graph = world
                        .get::<bevy::render::camera::CameraRenderGraph>(entity)
                        .is_some();
                    let has_frustum = world
                        .get::<bevy::camera::primitives::Frustum>(entity)
                        .is_some();
                    let has_visible_entities = world
                        .get::<bevy::render::sync_world::RenderEntity>(entity)
                        .is_some();
                    debug!(
                        ?entity,
                        has_camera_graph,
                        has_frustum,
                        render_entity = has_visible_entities,
                        "capture camera component probe"
                    );
                }
            }
            let mut cameras = world.query_filtered::<&Camera, With<CaptureCamera>>();
            let mut camera_states = 0_u32;
            let mut any_active = false;
            let mut viewport: Option<(f32, f32)> = None;
            for camera in cameras.iter(world) {
                camera_states += 1;
                any_active |= camera.is_active;
                viewport = camera.logical_viewport_size().map(|v| (v.x, v.y));
            }
            let mut mesh_query = world.query::<&Mesh3d>();
            let mesh_count = mesh_query.iter(world).count();
            let mut light_query = world.query::<&DirectionalLight>();
            let light_count = light_query.iter(world).count();
            let (extracted_cameras, view_targets) = self
                .app
                .get_sub_app_mut(RenderApp)
                .map(|render_app| {
                    let render_world = render_app.world_mut();
                    let mut c = render_world.query::<&bevy::render::camera::ExtractedCamera>();
                    let camera_debug: Vec<String> = c
                        .iter(render_world)
                        .map(|camera| {
                            let attachment_present = camera
                                .target
                                .as_ref()
                                .and_then(|target| {
                                    render_world
                                        .get_resource::<bevy::render::view::ViewTargetAttachments>()
                                        .and_then(|attachments| attachments.get(target))
                                        .map(|_| ())
                                })
                                .is_some();
                            format!(
                                "physical_target_size={:?} target={:?} hdr={} attachment_present={}",
                                camera.physical_target_size, camera.target, camera.hdr,
                                attachment_present
                            )
                        })
                        .collect();
                    let extracted_count = camera_debug.len();
                    for line in &camera_debug {
                        debug!(%line, "extracted camera probe");
                    }
                    // prepare_view_targets requires the full tuple
                    // (ExtractedCamera, ExtractedView, CameraMainTextureUsages, Msaa);
                    // ExtractedView is crate-private, probe the public parts.
                    let with_usages_count = {
                        let mut with_usages = render_world.query::<(
                            &bevy::render::camera::ExtractedCamera,
                            &bevy::camera::CameraMainTextureUsages,
                        )>();
                        with_usages.iter(render_world).count()
                    };
                    let with_msaa_count = {
                        let mut with_msaa = render_world.query::<(
                            &bevy::render::camera::ExtractedCamera,
                            &bevy::render::view::Msaa,
                        )>();
                        with_msaa.iter(render_world).count()
                    };
                    debug!(
                        with_usages_count,
                        with_msaa_count,
                        "prepare_view_targets public-tuple probes"
                    );
                    let mut q = render_world.query::<&bevy::render::view::ViewTarget>();
                    (extracted_count, q.iter(render_world).count())
                })
                .unwrap_or((0, 0));
            debug!(
                camera_states,
                any_active,
                ?viewport,
                mesh_count,
                light_count,
                extracted_cameras,
                view_targets,
                "capture scene state before readback"
            );
        }
        // Manual texture readback (the official headless pattern): the
        // `Readback` component's completion depends on extraction/plugin
        // wiring, while this path drives the copy, submission, and device
        // poll directly and fails loudly at each step.
        let data = ensure_capture_pipelines(self.app).and_then(|()| self.readback_target());
        self.set_camera_active(false);
        let data = data?;
        let (width, height) = self.viewport;
        let rgba8 = unpad_readback(&data, width, height);
        let expected = width as usize * height as usize * 4;
        if rgba8.len() != expected {
            return Err(anyhow!(
                "readback shape drift: expected {expected} bytes after unpad, got {}",
                rgba8.len()
            ));
        }
        if rgba8_is_visually_blank(&rgba8) {
            return Err(blank_frame_error(self.effective.gpu.as_ref()));
        }
        let mut provenance = self.provenance(scene, seed, tick, world_digest);
        provenance.interpolation = interpolation;
        Ok(CapturedFrame {
            width,
            height,
            rgba8,
            provenance,
        })
    }

    fn set_camera_active(&mut self, active: bool) {
        let mut cameras = self
            .app
            .world_mut()
            .query_filtered::<&mut Camera, With<CaptureCamera>>();
        for mut camera in cameras.iter_mut(self.app.world_mut()) {
            camera.is_active = active;
        }
    }

    /// Manual texture readback via the render sub-app: copy the target to a
    /// MAP_READ buffer, submit, poll the device until the map completes.
    /// Every step has a typed failure — a missing GPU image, a wedged
    /// device, or a map error can never masquerade as a black frame.
    fn readback_target(&mut self) -> Result<Vec<u8>> {
        use bevy::render::render_asset::RenderAssets;
        use bevy::render::renderer::RenderQueue;
        use bevy::render::texture::GpuImage;

        let render_app = self
            .app
            .get_sub_app_mut(RenderApp)
            .ok_or_else(|| anyhow!("render sub-app missing"))?;
        let world = render_app.world_mut();
        let device = world
            .get_resource::<RenderDevice>()
            .ok_or_else(|| anyhow!("render device unavailable"))?
            .clone();
        let queue = world
            .get_resource::<RenderQueue>()
            .ok_or_else(|| anyhow!("render queue unavailable"))?
            .clone();
        let gpu_images = world
            .get_resource::<RenderAssets<GpuImage>>()
            .ok_or_else(|| anyhow!("gpu image registry unavailable"))?;
        let gpu_image = gpu_images.get(&self.target).ok_or_else(|| {
            anyhow!("capture target was never prepared on the GPU (image extraction failed)")
        })?;
        // The target is hardcoded Rgba8UnormSrgb = 4 bytes/pixel.
        let bytes_per_row =
            RenderDevice::align_copy_bytes_per_row(gpu_image.size.width as usize * 4) as u32;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scriptbots_capture_readback"),
            size: u64::from(bytes_per_row) * u64::from(gpu_image.size.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scriptbots_capture_copy"),
        });
        encoder.copy_texture_to_buffer(
            gpu_image.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            gpu_image.size,
        );
        queue.submit(std::iter::once(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        wait_for_readback_map(&rx, READBACK_MAP_TIMEOUT, || poll_readback_device(&device))?;
        let data = {
            let mapped = buffer.slice(..).get_mapped_range();
            Vec::from(&*mapped)
        };
        buffer.unmap();
        debug!(bytes = data.len(), "offscreen readback complete");
        Ok(data)
    }
}

fn prepare_interpolated_capture(
    previous: &WorldState,
    current: &WorldState,
    seed: u64,
    alpha: f32,
) -> Result<(WorldSnapshot, CaptureInterpolation)> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(anyhow!(
            "capture interpolation alpha must be finite and in [0, 1]"
        ));
    }
    validate_capture_seed(previous.agent_substream_protocol_v1().root_seed(), seed)?;
    validate_capture_seed(current.agent_substream_protocol_v1().root_seed(), seed)?;
    let ticks = current
        .tick()
        .0
        .checked_sub(previous.tick().0)
        .filter(|ticks| *ticks > 0)
        .ok_or_else(|| anyhow!("capture interpolation requires increasing completed ticks"))?;
    if previous.epoch() != current.epoch() || previous.config() != current.config() {
        return Err(anyhow!(
            "capture interpolation refuses changed epoch or configuration"
        ));
    }
    let previous_digest = previous.world_digest_v1()?.overall;
    let current_digest = current.world_digest_v1()?.overall;
    let previous_snapshot = WorldSnapshot::from_world(previous)
        .ok_or_else(|| anyhow!("previous capture snapshot unavailable"))?;
    let mut snapshot = WorldSnapshot::from_world(current)
        .ok_or_else(|| anyhow!("current capture snapshot unavailable"))?;
    let previous_poses: std::collections::HashMap<_, _> = previous_snapshot
        .agents
        .iter()
        .map(|agent| (agent.uid, crate::MotionPose::from(agent)))
        .collect();
    if !snapshot.reduced_motion {
        for agent in &mut snapshot.agents {
            let Some(previous) = previous_poses.get(&agent.uid) else {
                continue;
            };
            let pose = crate::interpolate_motion_pose(
                *previous,
                crate::MotionPose::from(&*agent),
                snapshot.world_size,
                snapshot.agent_radius,
                ticks,
                alpha,
            );
            agent.position = pose.position;
            agent.heading = pose.heading;
            agent.spike_length = pose.spike_length;
        }
    }
    Ok((
        snapshot,
        CaptureInterpolation {
            schema: "scriptbots.pose-interpolation.v1".to_owned(),
            previous_tick: previous.tick().0,
            current_tick: current.tick().0,
            alpha,
            previous_world_digest: previous_digest,
            current_world_digest: current_digest,
        },
    ))
}

fn validate_capture_tick(snapshot_tick: u64, requested_tick: u64) -> Result<()> {
    if snapshot_tick != requested_tick {
        return Err(anyhow!(
            "capture tick attribution mismatch: snapshot is tick {snapshot_tick}, \
             caller requested tick {requested_tick}"
        ));
    }
    Ok(())
}

fn validate_capture_seed(world_seed: u64, requested_seed: u64) -> Result<()> {
    if world_seed != requested_seed {
        return Err(anyhow!(
            "capture seed attribution mismatch: world root is {world_seed}, \
             caller requested seed {requested_seed}"
        ));
    }
    Ok(())
}

/// Build the process-wide render app (once). No window, no winit (macOS
/// demands EventLoop creation on the main thread; captures run on
/// test/worker threads), fixed exposure (no AutoExposure) for determinism.
///
/// The capture camera is spawned in Startup — BEFORE finish/cleanup —
/// because camera-dependent plugin initialization (the HDR/tonemapping
/// path) only runs for cameras that exist at finish time; a camera spawned
/// later renders into its internal HDR texture but the out attachment
/// stays initial-fill black (the bd-x6v6 root cause, isolated by the
/// minimal upstream canary in `tests/hdr_probe.rs`).
fn build_capture_app(config: &OffscreenCaptureConfig) -> Result<App> {
    let terrain_detail_source = crate::TerrainDetailSource::bake()
        .context("could not load the canonical biome detail atlas for capture")?;
    let render_creation = initialize_capture_renderer()?;
    let mut app = App::new();
    app.insert_resource(terrain_detail_source);
    app.insert_resource(CaptureCorrupt::default());
    app.insert_resource(AmbientLight {
        color: Color::srgb(0.45, 0.52, 0.65),
        brightness: 800.0,
        affects_lightmapped_meshes: true,
    })
    .insert_resource(SnapshotState::default())
    .insert_resource(AgentRegistry::default())
    .insert_resource(AccessibilityState::new())
    .add_plugins(
        config.logging.configure_plugins(
            DefaultPlugins
                .build()
                .disable::<bevy::winit::WinitPlugin>()
                .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
                .set(RenderPlugin {
                    render_creation,
                    // Captures need completed pipelines, not interactive startup
                    // responsiveness. Async compilation can outlive all warmup
                    // updates and leave the first readback blank on a cold run.
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    close_when_requested: false,
                    ..Default::default()
                }),
        ),
    )
    .add_plugins(crate::TerrainMaterialPlugin)
    .add_plugins(crate::AppearancePlugin)
    .add_plugins(crate::particle_render::ParticleRenderPlugin)
    .add_systems(
        Startup,
        (setup_capture_rig, setup_capture_resources).chain(),
    );
    add_capture_scene_systems(&mut app);
    // First session's render target: sRGB RGBA8, render attachment +
    // copy-src for the readback path. Later sessions create fresh targets
    // in configure_session and repoint this same camera.
    let target = add_target_image(&mut app, config.viewport);
    app.insert_resource(CaptureTarget(target));
    // finish/cleanup are required before manual update() pumping: the
    // render device initializes in RenderPlugin::finish. Pipelined rendering
    // is disabled above for exactly this reason: with the render app on its
    // own thread, `get_sub_app_mut(RenderApp)` returns None and the explicit
    // wgpu device poll the readback path needs never happens — the capture
    // wedges at "readback did not complete in budget" on Metal.
    app.finish();
    app.cleanup();
    crate::initialize_ssao_support(app.world_mut());
    let (effective, _) = resolve_capture_quality(&mut app, config)?;
    // Warmup: startup + two frames so base pipelines compile outside the
    // evidence path. Tier consumers run during these first frames too.
    warmup_capture_app(&mut app, effective);
    info!(
        viewport = ?config.viewport,
        "process-wide offscreen capture app built"
    );
    Ok(app)
}

fn add_capture_scene_systems(app: &mut App) {
    crate::terrain_cover::install(app);
    app.init_resource::<crate::WorldAntialiasing>();
    app.add_systems(
        Update,
        (
            sync_world,
            crate::sync_far_terrain_color,
            crate::apply_daynight_lighting,
            crate::apply_tier_to_fog,
            crate::apply_world_antialiasing,
            crate::conform_selection_ring,
            // Captures use the snapshot pose directly, but the wheel
            // suspension must still match the interactive scene.
            crate::conform_agent_wheels,
            crate::conform_wheel_joints,
            crate::apply_tier_to_reflection_probes,
            crate::apply_tier_to_terrain_detail,
            apply_capture_corruption,
        )
            .chain(),
    );
}

/// Create the exact wgpu resources that Bevy will render with.
///
/// This mirrors Bevy 0.17's automatic `initialize_renderer` policy for its
/// default settings, but replaces the adapter `expect` and device `unwrap`
/// with typed failures. It also makes `WGPU_ADAPTER_NAME` authoritative:
/// asking for an unavailable adapter fails instead of silently selecting a
/// different backend and mislabelling the resulting evidence.
fn initialize_capture_renderer() -> std::result::Result<RenderCreation, CaptureRendererInitError> {
    let settings = WgpuSettings::default();
    let backends = settings
        .backends
        .ok_or(CaptureRendererInitError::UnsupportedConfiguration(
            "WgpuSettings.backends must be explicit for offscreen capture",
        ))?;
    if settings.constrained_limits.is_some() {
        return Err(CaptureRendererInitError::UnsupportedConfiguration(
            "constrained_limits require updating the manual Bevy initializer",
        ));
    }

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        flags: settings.instance_flags,
        memory_budget_thresholds: settings.instance_memory_budget_thresholds,
        backend_options: wgpu::BackendOptions {
            gl: wgpu::GlBackendOptions {
                gles_minor_version: settings.gles3_minor_version,
                fence_behavior: wgpu::GlFenceBehavior::Normal,
            },
            dx12: wgpu::Dx12BackendOptions {
                shader_compiler: settings.dx12_shader_compiler.clone(),
            },
            noop: wgpu::NoopBackendOptions { enable: false },
        },
    });

    let force_fallback_adapter = force_fallback_adapter(
        settings.force_fallback_adapter,
        std::env::var("WGPU_FORCE_FALLBACK_ADAPTER").ok().as_deref(),
    );
    let requested_name = std::env::var("WGPU_ADAPTER_NAME")
        .ok()
        .filter(|name| !name.trim().is_empty())
        .or(settings.adapter_name.clone());
    let request_options = wgpu::RequestAdapterOptions {
        power_preference: settings.power_preference,
        compatible_surface: None,
        force_fallback_adapter,
    };
    let adapter = if let Some(requested) = requested_name {
        instance
            .enumerate_adapters(backends)
            .into_iter()
            .find(|adapter| adapter.get_info().name.eq_ignore_ascii_case(&requested))
            .ok_or(CaptureRendererInitError::RequestedAdapterUnavailable {
                requested,
                backends,
            })?
    } else {
        bevy::tasks::block_on(instance.request_adapter(&request_options))
            .map_err(|_| CaptureRendererInitError::AdapterUnavailable)?
    };
    let adapter_info = adapter.get_info();
    let adapter_features = adapter.features();
    let adapter_limits = adapter.limits();

    let mut features = wgpu::Features::empty();
    let mut limits = settings.limits.clone();
    if matches!(settings.priority, WgpuSettingsPriority::Functionality) {
        features = adapter_features;
        if adapter_info.device_type == wgpu::DeviceType::DiscreteGpu {
            features.remove(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        }
        limits = adapter_limits.clone();
    }
    if let Some(disabled_features) = settings.disabled_features {
        features.remove(disabled_features);
    }
    features |= settings.features;

    if !adapter_features.contains(features) {
        return Err(CaptureRendererInitError::UnsupportedFeatures {
            adapter: adapter_info.name,
            missing: features.difference(adapter_features),
        });
    }
    if !limits.check_limits(&adapter_limits) {
        let mut violations = Vec::new();
        limits.check_limits_with_fail_fn(&adapter_limits, false, |name, requested, allowed| {
            violations.push(format!("{name} requested={requested} available={allowed}"));
        });
        return Err(CaptureRendererInitError::UnsupportedLimits {
            adapter: adapter_info.name,
            violations: violations.join(", "),
        });
    }

    let descriptor = wgpu::DeviceDescriptor {
        label: settings.device_label.as_deref(),
        required_features: features,
        required_limits: limits,
        memory_hints: settings.memory_hints,
        trace: wgpu::Trace::Off,
    };
    let (device, queue) =
        bevy::tasks::block_on(adapter.request_device(&descriptor)).map_err(|source| {
            CaptureRendererInitError::DeviceRequest {
                adapter: adapter_info.name.clone(),
                backend: adapter_info.backend,
                source,
            }
        })?;
    debug!(
        adapter = %adapter_info.name,
        backend = ?adapter_info.backend,
        device_type = ?adapter_info.device_type,
        force_fallback_adapter,
        "initialized fallible Bevy offscreen renderer"
    );

    Ok(RenderCreation::manual(
        RenderDevice::from(device),
        RenderQueue(Arc::new(WgpuWrapper::new(queue))),
        RenderAdapterInfo(WgpuWrapper::new(adapter_info)),
        RenderAdapter(Arc::new(WgpuWrapper::new(adapter))),
        RenderInstance(Arc::new(WgpuWrapper::new(instance))),
    ))
}

fn force_fallback_adapter(default: bool, override_value: Option<&str>) -> bool {
    override_value.map_or(default, |value| {
        !(value.is_empty() || value == "0" || value == "false")
    })
}

/// Create the offscreen render target image (sRGB RGBA8, render attachment
/// + copy-src) and add it to the image assets.
fn add_target_image(app: &mut App, viewport: (u32, u32)) -> Handle<Image> {
    let size = Extent3d {
        width: viewport.0,
        height: viewport.1,
        depth_or_array_layers: 1,
    };
    let mut image = Image::new_fill(
        size,
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage =
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
    app.world_mut().resource_mut::<Assets<Image>>().add(image)
}

/// Resolve quality against the actual initialized render device, including
/// before the first warmup frame, not only when configuring later sessions.
fn resolve_capture_quality(
    app: &mut App,
    config: &OffscreenCaptureConfig,
) -> Result<(crate::EffectiveRenderSettings, String)> {
    let (actual_gpu, actual_device_type) = {
        let render_app = app
            .get_sub_app_mut(RenderApp)
            .ok_or_else(|| anyhow!("capture render sub-app unavailable"))?;
        let world = render_app.world();
        let info = world
            .get_resource::<RenderAdapterInfo>()
            .ok_or_else(|| anyhow!("actual Bevy render adapter identity unavailable"))?;
        let device = world
            .get_resource::<RenderDevice>()
            .ok_or_else(|| anyhow!("actual Bevy render device unavailable"))?;
        (
            scriptbots_core::GpuInfo {
                name: info.name.clone(),
                backend: format!("{:?}", info.backend),
                class: crate::gpu_class_from_device_type(info.device_type),
                vram_bytes: None,
                max_texture_2d: Some(device.limits().max_texture_dimension_2d),
                timestamp_queries: device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
                // The ACTUAL render device's identity, not None: this is the
                // adapter that produced the frame, so its driver is the thing
                // capture evidence has to be able to name (bd-2z0.14.3.3).
                // Absent rather than zero/empty, matching probe_gpu_capability.
                vendor_id: (info.vendor != 0).then_some(info.vendor),
                device_id: (info.device != 0).then_some(info.device),
                driver: (!info.driver.is_empty()).then(|| info.driver.clone()),
                driver_info: (!info.driver_info.is_empty()).then(|| info.driver_info.clone()),
            },
            format!("{:?}", info.device_type),
        )
    };
    let effective =
        crate::resolve_effective_render_settings_for_gpu(&config.render_settings, Some(actual_gpu));
    Ok((effective, actual_device_type))
}

fn terminal_pipeline_error(error: &bevy::shader::PipelineCacheError) -> bool {
    matches!(
        error,
        bevy::shader::PipelineCacheError::ProcessShaderError(_)
            | bevy::shader::PipelineCacheError::CreateShaderModule(_)
    )
}

/// Refuse a partially drawn image when a render or compute shader is broken.
/// Not-yet-loaded shader imports are transient and are handled by Bevy's retry.
fn ensure_capture_pipelines(app: &mut App) -> Result<()> {
    use bevy::render::render_resource::{CachedPipelineState, PipelineCache, PipelineDescriptor};
    let render = app
        .get_sub_app_mut(RenderApp)
        .ok_or_else(|| anyhow!("capture render sub-app unavailable while checking pipelines"))?;
    let cache = render
        .world()
        .get_resource::<PipelineCache>()
        .ok_or_else(|| anyhow!("capture pipeline cache unavailable"))?;
    for pipeline in cache.pipelines() {
        if let CachedPipelineState::Err(error) = &pipeline.state
            && terminal_pipeline_error(error)
        {
            let label = match &pipeline.descriptor {
                PipelineDescriptor::RenderPipelineDescriptor(descriptor) => {
                    descriptor.label.as_deref()
                }
                PipelineDescriptor::ComputePipelineDescriptor(descriptor) => {
                    descriptor.label.as_deref()
                }
            }
            .unwrap_or("unlabeled pipeline");
            return Err(anyhow!("capture GPU pipeline {label} failed: {error}"));
        }
    }
    Ok(())
}

fn warmup_capture_app(app: &mut App, effective: crate::EffectiveRenderSettings) {
    app.insert_resource(effective);
    app.update();
    app.update();
}

/// Reset scene content and configure a fresh target and effective tier while
/// retaining the app-lifetime camera, sun and plugin-owned entities.
fn configure_session<'a>(
    app: &'a mut App,
    config: &OffscreenCaptureConfig,
) -> Result<OffscreenCapture<'a>> {
    let (effective, actual_device_type) = resolve_capture_quality(app, config)?;
    reset_capture_scene(app.world_mut());
    app.insert_resource(CaptureCorrupt(config.corrupt));
    app.insert_resource(effective.clone());
    app.insert_resource(crate::WorldAntialiasing::from(&config.render_settings));
    configure_capture_palette(app.world_mut(), &config.render_settings);
    configure_capture_camera_effects(
        app.world_mut(),
        &config.render_settings,
        crate::effective_bloom(&effective),
    );
    configure_capture_fog(
        app.world_mut(),
        effective.features.fog,
        effective.fog_settings.as_ref(),
    );
    configure_capture_ssao(app.world_mut(), effective.features.ssao);

    // Fresh render target; repoint the app-lifetime capture camera and
    // retune the sun for the tier without respawning either.
    let target = add_target_image(app, config.viewport);
    app.insert_resource(CaptureTarget(target.clone()));
    configure_capture_rig(app.world_mut(), &target, effective.features.shadows);
    // Refresh the mesh/registry/probe resources for the new scene.
    app.world_mut()
        .run_system_once(setup_capture_resources)
        .map_err(|error| anyhow!("capture resource setup: {error}"))?;
    // Warmup: two frames with an empty scene so fresh-target state settles
    // outside the evidence path.
    app.update();
    app.update();
    let actual_gpu = effective
        .gpu
        .as_ref()
        .ok_or_else(|| anyhow!("resolved Bevy render adapter identity unavailable"))?;
    let adapter_name = actual_gpu.name.clone();
    let backend = actual_gpu.backend.clone();
    info!(
        viewport = ?config.viewport,
        tier = ?effective.tier,
        adapter = %adapter_name,
        backend = %backend,
        corrupt = config.corrupt,
        "offscreen capture session configured"
    );
    Ok(OffscreenCapture {
        app,
        target,
        viewport: config.viewport,
        effective,
        adapter_name,
        backend,
        device_type: actual_device_type,
        corrupt: config.corrupt,
        next_snapshot_revision: 1,
    })
}

fn configure_capture_palette(world: &mut World, settings: &RenderSettings) {
    world.insert_resource(AccessibilityState::from_render_settings(settings));
}

fn reset_capture_scene(world: &mut World) {
    // Keep the camera, sun and plugin-owned entities. Removing those would
    // prevent ViewTargets from being prepared and return initial-fill pixels.
    let scene_entities: Vec<Entity> = {
        let mut found = Vec::new();
        let mut meshes = world.query_filtered::<Entity, With<Mesh3d>>();
        found.extend(meshes.iter(world));
        let mut probes = world.query_filtered::<Entity, With<bevy::light::LightProbe>>();
        found.extend(probes.iter(world));
        let mut readbacks =
            world.query_filtered::<Entity, With<bevy::render::gpu_readback::Readback>>();
        found.extend(readbacks.iter(world));
        found
    };
    for entity in scene_entities {
        let _ = world.despawn(entity);
    }
    *world.resource_mut::<SnapshotState>() = SnapshotState::default();
    *world.resource_mut::<AgentRegistry>() = AgentRegistry::default();
    crate::terrain_cover::reset(world);
    crate::water_surface::reset(world);
    if let Some(mut appearance) = world.get_resource_mut::<crate::AppearanceTable>() {
        appearance.reset();
    }
    if let Some(mut particles) = world.get_resource_mut::<crate::particle_render::ParticleScene>() {
        particles.reset();
    }
}

fn configure_capture_rig(world: &mut World, target: &Handle<Image>, shadows: bool) {
    world.resource_mut::<AmbientLight>().brightness = 800.0;
    let mut cameras = world.query_filtered::<&mut Camera, With<CaptureCamera>>();
    for mut camera in cameras.iter_mut(world) {
        camera.target = RenderTarget::Image(target.clone().into());
        camera.clear_color = ClearColorConfig::Custom(crate::terrain_sky_color());
    }
    let mut lights = world.query::<&mut DirectionalLight>();
    for mut light in lights.iter_mut(world) {
        light.illuminance = 9000.0;
        light.shadows_enabled = shadows;
    }
}

/// Reset the persistent capture camera's tier fog between sessions.
fn configure_capture_fog(
    world: &mut World,
    enabled: bool,
    settings: Option<&scriptbots_core::RenderFogSettings>,
) {
    let mut cameras = world.query_filtered::<Entity, With<CaptureCamera>>();
    let entities: Vec<Entity> = cameras.iter(world).collect();
    for entity in entities {
        if let Some(fog) = crate::tier_distance_fog(enabled, settings) {
            world.entity_mut(entity).insert(fog);
        } else {
            world.entity_mut(entity).remove::<crate::DistanceFog>();
        }
    }
}

/// Reset native tonemapping, exposure and bloom on the persistent session camera.
fn configure_capture_camera_effects(
    world: &mut World,
    settings: &RenderSettings,
    bloom: Option<crate::Bloom>,
) {
    let state = crate::TonemappingState::from_render_settings(settings);
    let mut cameras = world
        .query_filtered::<
            (Entity, &mut crate::Tonemapping, &mut crate::ColorGrading),
            With<CaptureCamera>,
        >();
    let entities: Vec<Entity> = cameras
        .iter_mut(world)
        .map(|(entity, mut tonemap, mut grading)| {
            *tonemap = state.mode.to_component();
            grading.global.exposure = state.exposure_bias;
            entity
        })
        .collect();
    for entity in entities {
        // As in the native camera, component presence enables the effect.
        // Reset both directions because this camera outlives each session.
        if let Some(bloom) = &bloom {
            world.entity_mut(entity).insert(bloom.clone());
        } else {
            world.entity_mut(entity).remove::<crate::Bloom>();
        }
    }
}

/// Reused capture cameras obey the same actual-device gate and reversible
/// prepass/MSAA setup as the native camera.
fn configure_capture_ssao(world: &mut World, requested: bool) {
    let enabled = requested && world.resource::<crate::SsaoSupport>().0;
    let mut query = world.query_filtered::<Entity, With<CaptureCamera>>();
    let cameras: Vec<_> = query.iter(world).collect();
    for camera in cameras {
        crate::configure_camera_ssao(world, camera, enabled);
    }
}

/// The app-lifetime rig: HDR capture camera + sun. Spawned once in Startup
/// (see [`build_capture_app`] for the pre-finish requirement). The camera
/// starts inactive; sessions toggle it around readbacks.
fn setup_capture_rig(
    mut commands: Commands,
    target: Res<CaptureTarget>,
    mut images: ResMut<Assets<Image>>,
) {
    let sky_image = images.add(crate::sky_backdrop_image());
    commands.insert_resource(crate::SkyBackdrop {
        image: sky_image.clone(),
        daylight_step: 255,
    });
    commands.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(crate::terrain_sky_color()),
            target: RenderTarget::Image(target.0.clone().into()),
            is_active: false,
            ..default()
        },
        Transform::from_xyz(0.0, 1800.0, 1400.0).looking_at(Vec3::ZERO, Vec3::Y),
        GlobalTransform::default(),
        Visibility::default(),
        InheritedVisibility::default(),
        bevy::core_pipeline::tonemapping::Tonemapping::AcesFitted,
        bevy::render::view::ColorGrading::default(),
        bevy::render::view::Hdr,
        CaptureCamera,
        crate::WorldLightingCamera,
        crate::sky_backdrop_camera(sky_image),
    ));

    let light_transform =
        Transform::from_xyz(-1200.0, 1800.0, 900.0).looking_at(Vec3::ZERO, Vec3::Y);
    commands.spawn((
        DirectionalLight {
            illuminance: 9000.0,
            shadows_enabled: true,
            shadow_normal_bias: crate::CREATURE_SHADOW_NORMAL_BIAS,
            ..default()
        },
        crate::TierDrivenSunLight,
        light_transform,
        GlobalTransform::default(),
        Visibility::default(),
        InheritedVisibility::default(),
    ));
}

/// Per-session resources: creature/agent meshes, terrain chunk registry,
/// and valid (non-empty) reflection probe textures — empty `Handle`s panic
/// wgpu's cube/D2 texture validation on some backends.
fn setup_capture_resources(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    cameras: Query<Entity, With<CaptureCamera>>,
) {
    commands.insert_resource(AgentMeshes::build(&mut meshes));
    commands.insert_resource(TerrainChunkRegistry {
        chunk_size: crate::TERRAIN_CHUNK_SIZE,
        height_scale: crate::TERRAIN_HEIGHT_SCALE,
        ..default()
    });
    let environment = ReflectionProbeAssets::from_sky(&mut images);
    for camera in &cameras {
        commands
            .entity(camera)
            .insert((environment.light(), crate::TierDrivenReflectionProbe));
    }
    commands.insert_resource(environment);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interpolation_world(ticks: u32, x: f32, heading: f32, spike: f32) -> WorldState {
        use scriptbots_core::{AgentData, Position, ScriptBotsConfig, Velocity};
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 256,
            world_height: 256,
            food_cell_size: 32,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            rng_seed: Some(42),
            ..default()
        })
        .unwrap();
        let id = world.try_inject_agent(AgentData::default()).unwrap();
        for _ in 0..ticks {
            world.step().unwrap();
        }
        assert!(
            world
                .try_update_agent(id, |data, _| {
                    data.position = Position { x, y: 128.0 };
                    data.velocity = Velocity { vx: 20.0, vy: 0.0 };
                    data.heading = heading;
                    data.spike_length = spike;
                })
                .unwrap()
        );
        world
    }

    #[test]
    fn explicit_capture_fraction_has_exact_endpoints_and_never_changes_either_source() {
        let previous = interpolation_world(0, 250.0, 350.0_f32.to_radians(), 0.0);
        let current = interpolation_world(1, 6.0, 10.0_f32.to_radians(), 4.0);
        let previous_digest = previous.world_digest_v1().unwrap().overall;
        let current_digest = current.world_digest_v1().unwrap().overall;
        let previous_snapshot = WorldSnapshot::from_world(&previous).unwrap();
        let current_snapshot = WorldSnapshot::from_world(&current).unwrap();
        let mut midpoint = None;
        for alpha in [0.0, 0.25, 0.5, 1.0, 0.5] {
            let (snapshot, provenance) =
                prepare_interpolated_capture(&previous, &current, 42, alpha).unwrap();
            assert_eq!(snapshot.tick, current.tick().0);
            assert_eq!(snapshot.agents.len(), current_snapshot.agents.len());
            let agent = &snapshot.agents[0];
            assert_eq!(agent.uid, current_snapshot.agents[0].uid);
            assert_eq!(
                agent.position,
                Vec2::new((250.0 + 12.0 * alpha).rem_euclid(256.0), 128.0)
            );
            assert_eq!(agent.spike_length, 4.0 * alpha);
            assert_eq!(agent.health, current_snapshot.agents[0].health);
            if alpha <= 0.0 {
                assert_eq!(agent.position, previous_snapshot.agents[0].position);
                assert_eq!(agent.heading, previous_snapshot.agents[0].heading);
            } else if alpha >= 1.0 {
                assert!(snapshot.agents == current_snapshot.agents);
            } else if (alpha - 0.5).abs() < f32::EPSILON {
                assert!(Quat::from_rotation_y(agent.heading).angle_between(Quat::IDENTITY) < 0.001);
                if let Some(ref first_midpoint) = midpoint {
                    assert!(&snapshot.agents == first_midpoint);
                } else {
                    midpoint = Some(snapshot.agents.clone());
                }
            }
            assert_eq!(provenance.previous_tick, 0);
            assert_eq!(provenance.current_tick, 1);
            assert_eq!(provenance.alpha, alpha);
            assert_eq!(provenance.previous_world_digest, previous_digest);
            assert_eq!(provenance.current_world_digest, current_digest);
            // The digest includes RNG and all scientific domains; projection
            // must not step either source, including endpoint captures.
            assert_eq!(previous.world_digest_v1().unwrap().overall, previous_digest);
            assert_eq!(current.world_digest_v1().unwrap().overall, current_digest);
        }
    }

    #[test]
    fn explicit_capture_fraction_rejects_unbounded_or_mislabeled_sources() {
        let previous = interpolation_world(0, 250.0, 0.0, 0.0);
        let current = interpolation_world(1, 6.0, 0.0, 4.0);
        for alpha in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
            assert!(prepare_interpolated_capture(&previous, &current, 42, alpha).is_err());
        }
        assert!(prepare_interpolated_capture(&previous, &current, 43, 0.5).is_err());
        assert!(prepare_interpolated_capture(&current, &previous, 42, 0.5).is_err());
        assert!(prepare_interpolated_capture(&current, &current, 42, 0.5).is_err());
        let mut config = current.config().clone();
        config.world_width = 512;
        let other_config = WorldState::new(config).unwrap();
        assert!(prepare_interpolated_capture(&other_config, &current, 42, 0.5).is_err());
    }

    fn corruption_app(corrupt: bool) -> App {
        let mut app = App::new();
        app.insert_resource(crate::TerrainDetailSource::bake().unwrap());
        let world = WorldState::new(scriptbots_core::ScriptBotsConfig {
            world_width: 2304,
            world_height: 128,
            food_cell_size: 32,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            rng_seed: Some(42),
            ..default()
        })
        .unwrap();
        app.insert_resource(SnapshotState {
            latest: WorldSnapshot::from_world(&world),
            ..default()
        });
        app.insert_resource(AgentRegistry::default());
        app.insert_resource(AccessibilityState::new());
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<Image>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(Assets::<crate::TerrainMaterial>::default());
        app.insert_resource(AmbientLight::default());
        app.insert_resource(CaptureTarget(Handle::default()));
        app.insert_resource(CaptureCorrupt(corrupt));
        app.add_systems(
            Startup,
            (setup_capture_rig, setup_capture_resources).chain(),
        );
        add_capture_scene_systems(&mut app);
        let effective =
            crate::resolve_effective_render_settings_for_gpu(&RenderSettings::default(), None);
        warmup_capture_app(&mut app, effective);
        configure_capture_rig(app.world_mut(), &Handle::default(), false);
        app
    }

    #[test]
    fn capture_uses_the_same_selection_ring_mesh_as_live_rendering() {
        let app = corruption_app(false);
        let handle = &app.world().resource::<AgentMeshes>().ring;
        let actual = app.world().resource::<Assets<Mesh>>().get(handle).unwrap();
        let expected = crate::selection_ring_mesh();
        assert_eq!(
            actual.attribute(Mesh::ATTRIBUTE_POSITION),
            expected.attribute(Mesh::ATTRIBUTE_POSITION)
        );
        assert_eq!(
            actual.attribute(Mesh::ATTRIBUTE_COLOR),
            expected.attribute(Mesh::ATTRIBUTE_COLOR)
        );
        assert_eq!(actual.indices(), expected.indices());
        let Some(bevy_mesh::VertexAttributeValues::Float32x3(points)) =
            actual.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("selection ring positions missing")
        };
        assert_eq!(points.len(), 240);
    }

    #[test]
    fn capture_camera_uses_the_daylight_sky_backdrop() {
        let mut app = corruption_app(false);
        let world = app.world_mut();
        let skybox = world
            .query_filtered::<&bevy::core_pipeline::Skybox, With<CaptureCamera>>()
            .single(world)
            .expect("capture camera has a sky backdrop");
        assert_eq!(skybox.image, world.resource::<crate::SkyBackdrop>().image);
        assert!(
            world
                .resource::<Assets<Image>>()
                .get(&skybox.image)
                .is_some()
        );
    }

    #[test]
    fn capture_shared_appearance_reset_reuses_storage_and_invalidates_old_slots() {
        let mut app = corruption_app(false);
        app.init_resource::<crate::AppearanceTable>()
            .init_resource::<Assets<crate::AppearanceMaterial>>()
            .init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>();
        let mut previous_slot: Option<crate::appearance::AppearanceSlot> = None;
        let mut material = None;
        let mut selection_material = None;
        let mut standard_materials = None;
        for _ in 0..3 {
            reset_capture_scene(app.world_mut());
            assert!(
                app.world()
                    .resource::<Assets<StandardMaterial>>()
                    .is_empty()
            );
            app.world_mut()
                .run_system_once(setup_capture_resources)
                .unwrap();
            let mut snapshot = crate::terrain_tests::sample_world_snapshot();
            snapshot
                .agents
                .push(crate::terrain_tests::sample_agent_visual());
            app.world_mut().resource_mut::<SnapshotState>().latest = Some(snapshot);
            app.update();
            let table = app.world().resource::<crate::AppearanceTable>();
            assert!(table.error().is_none());
            let record =
                &app.world().resource::<AgentRegistry>().records[&scriptbots_core::AgentUid(1)];
            let appearance = record.body.appearance.as_ref().unwrap();
            if let Some(previous) = previous_slot {
                assert_ne!(
                    appearance.slot, previous,
                    "a new capture must invalidate old slot ownership"
                );
                assert_eq!(appearance.slot.index, previous.index);
            }
            if let Some(ref previous) = material {
                assert_eq!(&appearance.material, previous);
            }
            previous_slot = Some(appearance.slot);
            material = Some(appearance.material.clone());
            let marker = record.selection.appearance.as_ref().unwrap();
            let shared_marker = selection_material.get_or_insert_with(|| marker.material.clone());
            assert_eq!(marker.material, *shared_marker);
            assert_eq!(
                app.world()
                    .resource::<Assets<crate::AppearanceMaterial>>()
                    .len(),
                5
            );
            assert_eq!(
                app.world()
                    .resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
                    .len(),
                1
            );
            let count = app.world().resource::<Assets<StandardMaterial>>().len();
            assert!(
                (1..=2).contains(&count),
                "expected only landscape and vegetation materials"
            );
            assert_eq!(count, *standard_materials.get_or_insert(count));
        }
    }

    #[test]
    fn capture_pipeline_error_classifier_keeps_retryable_imports_distinct() {
        use bevy::shader::PipelineCacheError;
        assert!(!terminal_pipeline_error(
            &PipelineCacheError::ShaderImportNotYetAvailable
        ));
        assert!(terminal_pipeline_error(
            &PipelineCacheError::CreateShaderModule("invalid shader".to_string())
        ));
    }

    #[test]
    fn capture_pipeline_check_fails_closed_without_render_subapp() {
        let mut app = App::new();
        let error =
            ensure_capture_pipelines(&mut app).expect_err("missing renderer must be reported");
        assert!(error.to_string().contains("render sub-app unavailable"));
    }

    #[test]
    fn capture_uses_the_shared_daynight_lighting_system() {
        let mut app = corruption_app(false);
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.day_night_active = true;
            snapshot.night_ambient = 0.2;
            snapshot.terrain_height.daylight = scriptbots_core::visual::DAYLIGHT_NIGHT_FLOOR;
        }
        app.update();
        assert!((app.world().resource::<AmbientLight>().brightness - 160.0).abs() < 1e-4);
        let world = app.world_mut();
        let mut lights =
            world.query_filtered::<&DirectionalLight, With<crate::TierDrivenSunLight>>();
        assert_eq!(lights.single(world).unwrap().illuminance, 9000.0 * 0.18);
        let mut cameras = world.query_filtered::<&Camera, With<crate::WorldLightingCamera>>();
        assert!(
            matches!(cameras.single(world).unwrap().clear_color, ClearColorConfig::Custom(color) if color != crate::terrain_sky_color())
        );
    }

    #[test]
    fn capture_synchronizes_far_terrain_color_and_respects_palette() {
        let mut app = corruption_app(false);
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.revision += 1;
            snapshot.terrain_height.daylight = 1.0;
        }
        app.update();
        let canonical_pixels = |snapshot: &WorldSnapshot| {
            crate::far_terrain_color_image(&snapshot.terrain_height)
                .expect("supported terrain image")
                .data
                .expect("terrain image pixels")
        };
        let check_materials = |app: &App, enabled: bool| {
            let world = app.world();
            let registry = world.resource::<TerrainChunkRegistry>();
            let materials = world.resource::<Assets<crate::TerrainMaterial>>();
            let images = world.resource::<Assets<Image>>();
            let snapshot = world.resource::<SnapshotState>().latest.as_ref().unwrap();
            let expected = enabled.then(|| {
                crate::far_terrain_color_image(&snapshot.terrain_height)
                    .expect("supported terrain image")
            });
            assert!(!registry.chunks.is_empty());
            for chunk in registry.chunks.values() {
                let extension = &materials.get(&chunk.material).unwrap().extension;
                assert_eq!(
                    extension.far_color_mapping.w,
                    if enabled { 1.0 } else { 0.0 }
                );
                if enabled {
                    let image = extension
                        .far_color
                        .as_ref()
                        .expect("filtered terrain image");
                    let image = images.get(image).expect("bound image exists");
                    assert_eq!(image.data, expected.as_ref().unwrap().data);
                    assert_eq!(
                        extension.far_color_mapping.truncate(),
                        Vec3::new(
                            snapshot.world_size.x * 0.5,
                            snapshot.world_size.y * 0.5,
                            snapshot.terrain_height.cell_size.max(1) as f32,
                        )
                    );
                }
            }
        };

        check_materials(&app, true);
        let daylight_pixels = canonical_pixels(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap(),
        );
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.revision += 1;
            snapshot.terrain_height.daylight = scriptbots_core::visual::DAYLIGHT_NIGHT_FLOOR;
        }
        app.update();
        check_materials(&app, true);
        let night_pixels = canonical_pixels(
            app.world()
                .resource::<SnapshotState>()
                .latest
                .as_ref()
                .unwrap(),
        );
        assert_ne!(
            daylight_pixels, night_pixels,
            "daylight must change this fixture"
        );
        app.world_mut().resource_mut::<AccessibilityState>().cycle();
        app.update();
        check_materials(&app, false);
        for _ in 0..4 {
            app.world_mut().resource_mut::<AccessibilityState>().cycle();
        }
        app.update();
        check_materials(&app, true);

        let mut snapshot = app
            .world()
            .resource::<SnapshotState>()
            .latest
            .clone()
            .unwrap();
        snapshot.revision += 1;
        Arc::make_mut(&mut snapshot.terrain_height.kinds)
            .fill(scriptbots_core::TerrainKind::DeepWater);
        snapshot.terrain_height.water_depth.fill(4.0);
        assert_ne!(
            night_pixels,
            canonical_pixels(&snapshot),
            "the next capture must exercise a different terrain image"
        );
        reset_capture_scene(app.world_mut());
        app.world_mut()
            .run_system_once(setup_capture_resources)
            .unwrap();
        app.world_mut().resource_mut::<SnapshotState>().latest = Some(snapshot);
        app.update();
        check_materials(&app, true);
    }

    #[test]
    fn capture_scene_updates_default_fog_with_its_sky() {
        let mut app = corruption_app(false);
        app.world_mut()
            .resource_mut::<crate::EffectiveRenderSettings>()
            .features
            .fog = true;
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.day_night_active = true;
            snapshot.terrain_height.daylight = scriptbots_core::visual::DAYLIGHT_NIGHT_FLOOR;
        }
        app.update();
        let world = app.world_mut();
        let mut cameras =
            world.query_filtered::<(&Camera, &crate::DistanceFog), With<CaptureCamera>>();
        let (camera, fog) = cameras.single(world).unwrap();
        assert!(
            matches!(camera.clear_color, ClearColorConfig::Custom(color) if color == fog.color)
        );
        assert_ne!(fog.color, crate::terrain_sky_color());
    }

    #[test]
    fn capture_scene_runs_wheel_suspension_without_accumulating_travel() {
        let mut app = corruption_app(false);
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let terrain = &mut state.latest.as_mut().unwrap().terrain_height;
            std::sync::Arc::make_mut(&mut terrain.elevation).fill(0.0);
            terrain.smooth_grid = None;
        }
        let pose = crate::AgentPoseTarget {
            translation: Vec3::new(0.0, 30.0, 0.0),
            rotation: Quat::IDENTITY,
            tick: 1,
        };
        let root = app
            .world_mut()
            .spawn((
                Transform::from_translation(pose.translation),
                crate::AgentGroundFootprint {
                    radius: 10.0,
                    spike_extension: 0.0,
                    spike_tip_limit: None,
                },
                crate::AgentDisplayPose {
                    translation: pose.translation,
                    rotation: pose.rotation,
                    previous_target: pose,
                },
            ))
            .id();
        let wheel = app
            .world_mut()
            .spawn((
                Transform::from_translation(Vec3::new(0.0, -4.6, 9.856)),
                crate::WheelGroundContact { root, side: 1.0 },
            ))
            .id();

        let joint = app
            .world_mut()
            .spawn((Transform::default(), crate::WheelSuspensionJoint { wheel }))
            .id();
        app.update();
        let first = *app.world().get::<Transform>(wheel).unwrap();
        let first_joint = *app.world().get::<Transform>(joint).unwrap();
        let anchor = Vec3::new(0.0, 0.0, 6.5);
        assert!(
            first_joint
                .translation
                .distance((anchor + first.translation) * 0.5)
                < 0.001
        );
        assert!((pose.translation.y + first.translation.y - 4.5).abs() < 0.001);
        app.update();
        assert_eq!(*app.world().get::<Transform>(wheel).unwrap(), first);
        assert_eq!(*app.world().get::<Transform>(joint).unwrap(), first_joint);
    }

    #[test]
    fn capture_corruption_keeps_the_rig_identical() {
        let mut honest = corruption_app(false);
        let mut corrupt = corruption_app(true);
        let rig = |app: &mut App| {
            let world = app.world_mut();
            let ambient = world.resource::<AmbientLight>().brightness;
            let mut cameras = world.query_filtered::<
                (&Camera, &Transform, &bevy::render::view::ColorGrading),
                With<CaptureCamera>,
            >();
            let (camera, transform, grading) = cameras.single(world).unwrap();
            let ClearColorConfig::Custom(background) = camera.clear_color else {
                panic!("capture camera must declare its background");
            };
            let camera_inputs = (background, *transform, format!("{grading:?}"));
            let mut lights = world.query::<&DirectionalLight>();
            let light = lights.single(world).unwrap();
            (
                ambient,
                camera_inputs,
                light.illuminance,
                light.shadows_enabled,
            )
        };
        assert_eq!(
            rig(&mut corrupt),
            rig(&mut honest),
            "the alarm must not fire from changed background, lights, exposure or camera"
        );
    }

    #[test]
    fn capture_corruption_binds_a_nonuniform_texture_to_real_terrain_materials() {
        let honest = corruption_app(false);
        let corrupt = corruption_app(true);
        let honest_materials = honest.world().resource::<Assets<crate::TerrainMaterial>>();
        let materials = corrupt.world().resource::<Assets<crate::TerrainMaterial>>();
        let images = corrupt.world().resource::<Assets<Image>>();
        let chunks = corrupt.world().resource::<TerrainChunkRegistry>();
        assert!(
            !chunks.chunks.is_empty(),
            "the real scene must contain terrain"
        );
        for (key, chunk) in &chunks.chunks {
            let honest_chunk = &honest.world().resource::<TerrainChunkRegistry>().chunks[key];
            let original = &honest_materials.get(&honest_chunk.material).unwrap().base;
            assert!(original.emissive_texture.is_none());
            let material = &materials.get(&chunk.material).unwrap().base;
            let texture = material
                .emissive_texture
                .as_ref()
                .expect("corruption must reach the rendered material");
            let image = images.get(texture).expect("bound corruption image exists");
            let colors: std::collections::HashSet<_> = image
                .data
                .as_ref()
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .collect();
            assert!(
                colors.len() > 1,
                "uniform blackout is not a structural alarm"
            );
            assert_ne!(material.emissive, original.emissive);
            assert_eq!(material.base_color, original.base_color);
            let original_images = honest.world().resource::<Assets<Image>>();
            let original_detail = original_images
                .get(original.metallic_roughness_texture.as_ref().unwrap())
                .unwrap();
            let detail = images
                .get(material.metallic_roughness_texture.as_ref().unwrap())
                .unwrap();
            assert_eq!(detail.data, original_detail.data);
        }
    }

    #[test]
    fn capture_corruption_reuses_one_texture_and_restores_original_emission() {
        let mut app = corruption_app(false);
        let chunks = app.world().resource::<TerrainChunkRegistry>();
        assert!(chunks.chunks.len() > 1, "exercise shared texture bindings");
        let handles: Vec<_> = chunks
            .chunks
            .values()
            .map(|chunk| chunk.material.clone())
            .collect();
        // Retain a genuine existing image as a preexisting emission texture,
        // so restoration must preserve Some(handle) as well as None.
        {
            let mut materials = app
                .world_mut()
                .resource_mut::<Assets<crate::TerrainMaterial>>();
            let material = &mut materials.get_mut(&handles[0]).unwrap().base;
            material.emissive_texture = material.metallic_roughness_texture.clone();
        }
        let originals: Vec<_> = handles
            .iter()
            .map(|handle| {
                let material = app
                    .world()
                    .resource::<Assets<crate::TerrainMaterial>>()
                    .get(handle)
                    .unwrap();
                let material = &material.base;
                (material.emissive, material.emissive_texture.clone())
            })
            .collect();
        let image_count = app.world().resource::<Assets<Image>>().len();
        app.insert_resource(CaptureCorrupt(true));
        app.update();
        let texture = app
            .world()
            .resource::<Assets<crate::TerrainMaterial>>()
            .get(&handles[0])
            .unwrap()
            .base
            .emissive_texture
            .clone()
            .unwrap();
        for _ in 0..3 {
            app.update();
            assert_eq!(
                app.world().resource::<Assets<Image>>().len(),
                image_count + 1
            );
            for handle in &handles {
                let material = app
                    .world()
                    .resource::<Assets<crate::TerrainMaterial>>()
                    .get(handle)
                    .unwrap();
                let material = &material.base;
                assert_eq!(material.emissive_texture.as_ref(), Some(&texture));
            }
        }
        app.insert_resource(CaptureCorrupt(false));
        app.update();
        for (handle, original) in handles.iter().zip(originals) {
            let material = app
                .world()
                .resource::<Assets<crate::TerrainMaterial>>()
                .get(handle)
                .unwrap();
            let material = &material.base;
            assert_eq!(
                (material.emissive, material.emissive_texture.clone()),
                original
            );
        }
        let world = app.world_mut();
        assert_eq!(
            world
                .query::<&CaptureMaterialBeforeCorruption>()
                .iter(world)
                .count(),
            0
        );
        app.insert_resource(CaptureCorrupt(true));
        app.update();
        assert_eq!(
            app.world().resource::<Assets<Image>>().len(),
            image_count + 1
        );
        assert_eq!(
            app.world()
                .resource::<Assets<crate::TerrainMaterial>>()
                .get(&handles[0])
                .unwrap()
                .base
                .emissive_texture
                .as_ref(),
            Some(&texture)
        );
    }

    #[test]
    fn capture_corruption_does_not_leak_into_a_replacement_scene() {
        let mut app = corruption_app(true);
        let snapshot = app
            .world()
            .resource::<SnapshotState>()
            .latest
            .clone()
            .unwrap();
        let old_chunk = app
            .world()
            .resource::<TerrainChunkRegistry>()
            .chunks
            .values()
            .next()
            .unwrap();
        let old_entity = old_chunk.entity;
        let cached = app
            .world()
            .resource::<Assets<crate::TerrainMaterial>>()
            .get(&old_chunk.material)
            .unwrap()
            .base
            .emissive_texture
            .clone()
            .unwrap();
        reset_capture_scene(app.world_mut());
        assert!(app.world().get_entity(old_entity).is_err());
        app.world_mut()
            .run_system_once(setup_capture_resources)
            .unwrap();
        app.insert_resource(CaptureCorrupt(false));
        app.world_mut().resource_mut::<SnapshotState>().latest = Some(snapshot);
        app.update();
        for chunk in app
            .world()
            .resource::<TerrainChunkRegistry>()
            .chunks
            .values()
        {
            assert_ne!(chunk.entity, old_entity);
            let material = app
                .world()
                .resource::<Assets<crate::TerrainMaterial>>()
                .get(&chunk.material)
                .unwrap();
            let material = &material.base;
            assert!(material.emissive_texture.is_none());
            assert!(
                app.world()
                    .get::<CaptureMaterialBeforeCorruption>(chunk.entity)
                    .is_none()
            );
        }
        let count = app.world().resource::<Assets<Image>>().len();
        app.insert_resource(CaptureCorrupt(true));
        app.update();
        assert_eq!(app.world().resource::<Assets<Image>>().len(), count);
        for chunk in app
            .world()
            .resource::<TerrainChunkRegistry>()
            .chunks
            .values()
        {
            let material = app
                .world()
                .resource::<Assets<crate::TerrainMaterial>>()
                .get(&chunk.material)
                .unwrap();
            let material = &material.base;
            assert_eq!(material.emissive_texture.as_ref(), Some(&cached));
        }
    }

    #[test]
    fn first_capture_warmup_initializes_tier_before_real_consumers_run() {
        let mut app = App::new();
        app.insert_resource(crate::TerrainDetailSource::bake().unwrap());
        app.insert_resource(CaptureCorrupt::default());
        app.insert_resource(SnapshotState::default());
        app.insert_resource(AgentRegistry::default());
        app.insert_resource(AccessibilityState::new());
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<Image>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(Assets::<crate::TerrainMaterial>::default());
        app.add_systems(Startup, setup_capture_resources);
        add_capture_scene_systems(&mut app);
        assert!(
            !app.world()
                .contains_resource::<crate::EffectiveRenderSettings>()
        );
        let effective =
            crate::resolve_effective_render_settings_for_gpu(&RenderSettings::default(), None);
        let expected_tier = effective.tier;
        warmup_capture_app(&mut app, effective);
        assert_eq!(
            app.world()
                .resource::<crate::EffectiveRenderSettings>()
                .tier,
            expected_tier
        );
        let images = app.world().resource::<Assets<Image>>();
        assert!(
            images
                .iter()
                .any(|(_, image)| image.texture_descriptor.mip_level_count > 1),
            "terrain consumer executed during warmup"
        );
    }

    #[test]
    fn native_and_capture_setup_populate_reflection_cubemaps() {
        use bevy::render::render_resource::TextureViewDimension;
        for native in [true, false] {
            let mut app = App::new();
            app.insert_resource(Assets::<Mesh>::default());
            let mut images = Assets::<Image>::default();
            // ImagePlugin installs this real D2 sentinel at the default handle.
            // A handle can therefore resolve successfully and STILL be invalid
            // for the environment-map Cube binding; exercise that old failure.
            images.insert(&Handle::default(), Image::default()).unwrap();
            app.insert_resource(images);
            if native {
                app.insert_resource(crate::resolve_effective_render_settings_for_gpu(
                    &RenderSettings::default(),
                    None,
                ));
                // Run the production setup system, not just the constructor:
                // leaving native startup on empty handles must fail this test.
                app.add_systems(Startup, crate::setup_scene);
            } else {
                app.insert_resource(CaptureTarget(Handle::default()));
                app.add_systems(
                    Startup,
                    (setup_capture_rig, setup_capture_resources).chain(),
                );
            }
            app.update();
            let mut cameras = app
                .world_mut()
                .query_filtered::<Entity, With<crate::PrimaryCamera>>();
            assert_eq!(
                cameras.iter(app.world()).next().is_some(),
                native,
                "the two cases must execute distinct native/capture setup paths"
            );
            let mut lighting = app.world_mut().query_filtered::<
                &bevy::light::EnvironmentMapLight, With<crate::WorldLightingCamera>
            >();
            let camera_light = lighting.single(app.world()).unwrap();
            let probes = app.world().resource::<ReflectionProbeAssets>();
            let images = app.world().resource::<Assets<Image>>();
            assert_eq!(camera_light.diffuse_map, probes.diffuse);
            assert_eq!(camera_light.specular_map, probes.specular);
            for (handle, side, levels) in [
                (&probes.diffuse, 4u32, 1u32),
                (&probes.specular, 8, 4),
                (&probes.disabled_specular, 1, 1),
            ] {
                let image = images
                    .get(handle)
                    .expect("probe handle must resolve to an image");
                assert_eq!(image.texture_descriptor.dimension, TextureDimension::D2);
                assert_eq!(image.texture_descriptor.size.width, side);
                assert_eq!(image.texture_descriptor.size.height, side);
                assert_eq!(image.texture_descriptor.size.depth_or_array_layers, 6);
                assert_eq!(
                    image.texture_descriptor.format,
                    TextureFormat::Rgba8UnormSrgb
                );
                assert_eq!(image.texture_descriptor.mip_level_count, levels);
                assert!(
                    image
                        .texture_descriptor
                        .usage
                        .contains(TextureUsages::TEXTURE_BINDING)
                );
                assert_eq!(
                    image.texture_view_descriptor.as_ref().unwrap().dimension,
                    Some(TextureViewDimension::Cube)
                );
                let bytes = image.data.as_deref().unwrap();
                let face_pixels: usize = (0..levels).map(|m| (side >> m).pow(2) as usize).sum();
                assert_eq!(bytes.len(), 6 * 4 * face_pixels);
                if handle == &probes.disabled_specular {
                    assert!(bytes.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
                } else {
                    let blue =
                        |face: usize, index: usize| bytes[4 * (face * face_pixels + index) + 2];
                    let center = (side / 2 * side + side / 2) as usize;
                    assert!(
                        blue(2, center) > blue(3, center),
                        "sky should be bluer than ground"
                    );
                    if levels > 1 {
                        let last = face_pixels - 1;
                        assert!(
                            blue(2, center) - blue(3, center) > blue(2, last) - blue(3, last),
                            "rough reflections should lose directional contrast"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn capture_palette_consumes_settings_and_resets_between_sessions() {
        let mut world = World::new();
        for palette in [
            scriptbots_core::AccessibilityPalette::HighContrast,
            scriptbots_core::AccessibilityPalette::Deuteranopia,
            scriptbots_core::AccessibilityPalette::Protanopia,
            scriptbots_core::AccessibilityPalette::Tritanopia,
            scriptbots_core::AccessibilityPalette::Natural,
        ] {
            configure_capture_palette(
                &mut world,
                &RenderSettings {
                    palette: Some(palette),
                    ..Default::default()
                },
            );
            assert_eq!(
                world
                    .resource::<AccessibilityState>()
                    .palette()
                    .accessibility(),
                palette
            );
        }
        configure_capture_palette(
            &mut world,
            &RenderSettings {
                palette: Some(scriptbots_core::AccessibilityPalette::HighContrast),
                ..Default::default()
            },
        );
        configure_capture_palette(&mut world, &RenderSettings::default());
        assert_eq!(
            world
                .resource::<AccessibilityState>()
                .palette()
                .accessibility(),
            scriptbots_core::AccessibilityPalette::Natural
        );
    }

    #[test]
    fn capture_tonemapping_consumes_settings_and_resets_between_sessions() {
        let mut world = World::new();
        let camera = world
            .spawn((
                CaptureCamera,
                crate::Tonemapping::AcesFitted,
                crate::ColorGrading::default(),
            ))
            .id();
        let settings = RenderSettings {
            tonemap_mode: Some(scriptbots_core::RenderTonemapMode::Agx),
            tonemap_exposure_bias: Some(-0.75),
            ..Default::default()
        };
        configure_capture_camera_effects(&mut world, &settings, None);
        assert_eq!(
            world.get::<crate::Tonemapping>(camera),
            Some(&crate::Tonemapping::AgX)
        );
        assert_eq!(
            world
                .get::<crate::ColorGrading>(camera)
                .unwrap()
                .global
                .exposure,
            -0.75
        );
        configure_capture_camera_effects(&mut world, &RenderSettings::default(), None);
        assert_eq!(
            world.get::<crate::Tonemapping>(camera),
            Some(&crate::Tonemapping::AcesFitted)
        );
        assert_eq!(
            world
                .get::<crate::ColorGrading>(camera)
                .unwrap()
                .global
                .exposure,
            0.0
        );
    }

    #[test]
    fn capture_ssao_reuse_restores_camera_state_and_refuses_unsupported_devices() {
        let mut world = World::new();
        world.insert_resource(crate::SsaoSupport(true));
        let camera = world.spawn((CaptureCamera, Msaa::Sample4)).id();
        let unrelated = world.spawn(Msaa::Sample2).id();
        for (tier, expected) in [
            (RenderQuality::High, true),
            (RenderQuality::Low, false),
            (RenderQuality::Ultra, true),
            (RenderQuality::Potato, false),
        ] {
            configure_capture_ssao(&mut world, scriptbots_core::tier_features(tier).ssao);
            assert_eq!(
                world
                    .entity(camera)
                    .contains::<crate::ScreenSpaceAmbientOcclusion>(),
                expected,
                "{tier:?}"
            );
            assert_eq!(
                world.entity(camera).contains::<crate::NormalPrepass>(),
                expected
            );
            assert_eq!(
                world.get::<Msaa>(camera),
                Some(if expected { &Msaa::Off } else { &Msaa::Sample4 })
            );
            assert_eq!(world.get::<Msaa>(unrelated), Some(&Msaa::Sample2));
        }
        world.insert_resource(crate::SsaoSupport(false));
        configure_capture_ssao(&mut world, true);
        assert!(
            !world
                .entity(camera)
                .contains::<crate::ScreenSpaceAmbientOcclusion>()
        );
        assert_eq!(world.get::<Msaa>(camera), Some(&Msaa::Sample4));
    }

    #[test]
    fn capture_fog_tracks_resolved_tiers_across_sessions() {
        let mut world = World::new();
        let camera = world.spawn(CaptureCamera).id();
        let unrelated = world.spawn(crate::DistanceFog::default()).id();
        for tier in [
            RenderQuality::Medium,
            RenderQuality::Potato,
            RenderQuality::Ultra,
            RenderQuality::Low,
        ] {
            let enabled = scriptbots_core::tier_features(tier).fog;
            configure_capture_fog(&mut world, enabled, None);
            let actual = world.get::<crate::DistanceFog>(camera);
            assert_eq!(actual.is_some(), enabled);
            if let Some(actual) = actual {
                let native = crate::tier_distance_fog(enabled, None).unwrap();
                assert_eq!(actual.color, native.color);
                assert!(
                    matches!(actual.falloff, crate::FogFalloff::Exponential { density } if density > 0.0)
                );
            }
            assert!(world.get::<crate::DistanceFog>(unrelated).is_some());
        }
        let override_settings = scriptbots_core::RenderFogSettings {
            mode: Some(scriptbots_core::RenderFogMode::High),
            color: Some([0.2, 0.4, 0.6]),
        };
        configure_capture_fog(&mut world, true, Some(&override_settings));
        let fog = world.get::<crate::DistanceFog>(camera).unwrap();
        assert_eq!(fog.color, Color::linear_rgb(0.2, 0.4, 0.6));
        assert!(
            matches!(fog.falloff, crate::FogFalloff::Exponential { density } if density == 0.0006)
        );
        configure_capture_fog(&mut world, true, None);
        let fog = world.get::<crate::DistanceFog>(camera).unwrap();
        assert_ne!(fog.color, Color::linear_rgb(0.2, 0.4, 0.6));
        assert!(
            matches!(fog.falloff, crate::FogFalloff::Exponential { density } if density == 0.00004)
        );
    }

    #[test]
    fn capture_bloom_tracks_resolved_feature_across_sessions() {
        let mut world = World::new();
        let camera = world
            .spawn((
                CaptureCamera,
                crate::Tonemapping::AcesFitted,
                crate::ColorGrading::default(),
                bevy::render::view::Hdr,
            ))
            .id();
        let unrelated = world.spawn(crate::Bloom::NATURAL).id();
        for enabled in [true, false, true, false] {
            configure_capture_camera_effects(
                &mut world,
                &RenderSettings::default(),
                enabled.then_some(crate::Bloom::NATURAL),
            );
            let bloom = world.get::<crate::Bloom>(camera);
            assert_eq!(bloom.is_some(), enabled, "stale capture bloom state");
            if let Some(bloom) = bloom {
                assert_eq!(bloom.intensity, crate::Bloom::NATURAL.intensity);
            }
            assert!(world.get::<crate::Bloom>(unrelated).is_some());
            assert!(world.get::<bevy::render::view::Hdr>(camera).is_some());
        }
        let override_settings = RenderSettings {
            quality: Some(scriptbots_core::RenderQuality::Low),
            post: Some(scriptbots_core::RenderPostSettings {
                bloom: Some(scriptbots_core::RenderBloomSettings {
                    enabled: true,
                    threshold: Some(3.0),
                    intensity: Some(0.35),
                }),
                ..default()
            }),
            ..default()
        };
        let effective = crate::resolve_effective_render_settings_for_gpu(&override_settings, None);
        configure_capture_camera_effects(
            &mut world,
            &override_settings,
            crate::effective_bloom(&effective),
        );
        let bloom = world.get::<crate::Bloom>(camera).unwrap();
        assert_eq!(bloom.intensity, 0.35);
        assert_eq!(bloom.prefilter.threshold, 3.0);
        let default_effective = crate::resolve_effective_render_settings_for_gpu(
            &RenderSettings {
                quality: Some(scriptbots_core::RenderQuality::Low),
                ..default()
            },
            None,
        );
        configure_capture_camera_effects(
            &mut world,
            &RenderSettings::default(),
            crate::effective_bloom(&default_effective),
        );
        assert!(world.get::<crate::Bloom>(camera).is_none());
    }

    #[test]
    fn invalid_capture_exposure_is_rejected_before_gpu_initialization() {
        for bias in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let config = OffscreenCaptureConfig {
                viewport: (32, 32),
                logging: crate::LoggingOwnership::Renderer,
                render_settings: RenderSettings {
                    tonemap_exposure_bias: Some(bias),
                    ..Default::default()
                },
                corrupt: false,
            };
            let error =
                OffscreenCapture::run::<()>(&config, |_| panic!("invalid settings admitted"))
                    .expect_err("nonfinite exposure must fail");
            assert!(error.to_string().contains("tonemap_exposure_bias"));
        }
    }

    #[test]
    fn adaptive_capture_exposure_is_explicitly_refused() {
        let config = OffscreenCaptureConfig {
            viewport: (32, 32),
            logging: crate::LoggingOwnership::Renderer,
            render_settings: RenderSettings {
                auto_exposure: Some(scriptbots_core::RenderAutoExposureSettings {
                    enabled: true,
                    speed_brighten: None,
                    speed_darken: None,
                }),
                ..Default::default()
            },
            corrupt: false,
        };
        let error = OffscreenCapture::run::<()>(&config, |_| panic!("adaptive exposure admitted"))
            .expect_err("adaptive capture exposure must fail");
        assert!(error.to_string().contains("requires fixed exposure"));
    }

    fn frame(width: u32, height: u32, value: u8) -> Vec<u8> {
        vec![value; (width * height * 4) as usize]
    }

    #[test]
    fn readback_map_wait_keeps_the_timeout_reachable() {
        assert!(
            matches!(readback_poll_type(), wgpu::PollType::Poll),
            "the production poll seam must remain explicitly nonblocking"
        );
        let (_sender, receiver) =
            std::sync::mpsc::channel::<std::result::Result<(), &'static str>>();
        let mut polls = 0;
        let error = wait_for_readback_map(&receiver, Duration::ZERO, || {
            polls += 1;
            Ok(())
        })
        .expect_err("a map that never completes must time out");

        assert_eq!(
            polls, 1,
            "the nonblocking poll must run before the deadline"
        );
        assert!(
            error
                .to_string()
                .contains("readback map timed out after 0ns"),
            "timeout must remain explicit and attributable: {error}"
        );
    }

    #[test]
    fn readback_map_wait_observes_completion_from_the_poll_callback() {
        let (sender, receiver) =
            std::sync::mpsc::channel::<std::result::Result<(), &'static str>>();
        let mut sender = Some(sender);
        let mut polls = 0;

        wait_for_readback_map(&receiver, Duration::from_secs(1), || {
            polls += 1;
            sender
                .take()
                .expect("completion sent once")
                .send(Ok(()))
                .expect("receiver remains connected");
            Ok(())
        })
        .expect("poll-driven callback completion must be observed");

        assert_eq!(polls, 1);
    }

    #[test]
    fn readback_map_wait_preserves_map_and_poller_failures() {
        let (map_sender, map_receiver) =
            std::sync::mpsc::channel::<std::result::Result<(), &'static str>>();
        map_sender
            .send(Err("map rejected"))
            .expect("receiver remains connected");
        let map_error = wait_for_readback_map(&map_receiver, Duration::from_secs(1), || Ok(()))
            .expect_err("map failure must be surfaced");
        assert!(
            map_error.to_string().contains("map rejected"),
            "map failure must retain its cause: {map_error}"
        );

        let (_poll_sender, poll_receiver) =
            std::sync::mpsc::channel::<std::result::Result<(), &'static str>>();
        let poll_error = wait_for_readback_map(&poll_receiver, Duration::from_secs(1), || {
            Err(anyhow!("poll hook failed"))
        })
        .expect_err("poller failure must be surfaced");
        assert!(
            poll_error.to_string().contains("poll hook failed"),
            "poller failure must retain its cause: {poll_error}"
        );

        let (disconnected_sender, disconnected_receiver) =
            std::sync::mpsc::channel::<std::result::Result<(), &'static str>>();
        drop(disconnected_sender);
        let disconnected_error =
            wait_for_readback_map(&disconnected_receiver, Duration::from_secs(1), || Ok(()))
                .expect_err("a vanished callback sender must be surfaced");
        assert!(
            disconnected_error
                .to_string()
                .contains("channel disconnected"),
            "callback disconnection must be attributable: {disconnected_error}"
        );
    }

    fn seeded_world(seed: u64) -> scriptbots_core::WorldState {
        let mut world = scriptbots_core::WorldState::new(scriptbots_core::ScriptBotsConfig {
            rng_seed: Some(seed),
            ..scriptbots_core::ScriptBotsConfig::default()
        })
        .expect("world");
        for i in 0..4u32 {
            let mut agent = scriptbots_core::AgentData::default();
            agent.position.x = 100.0 + i as f32 * 60.0;
            agent.position.y = 100.0;
            agent.spike_length = 10.0;
            world.try_spawn_agent(agent).expect("spawn");
        }
        world.step().expect("step");
        world
    }

    /// Whether this host can produce trustworthy live GPU evidence.
    ///
    /// Software's historical blank captures established a smoke-only policy.
    /// Newer nonblank diagnostics do not automatically qualify that lane. These
    /// two tests require an admissible pixel lane, so their explicit early return
    /// must be reported separately from tests that actually exercise rendering.
    fn live_gpu_evidence_available(label: &str) -> bool {
        // One authority for "may this lane certify pixels", shared with any
        // non-test consumer, rather than a second copy of the rule here.
        match pixel_evidence_verdict(crate::probe_gpu_capability().as_ref()) {
            PixelEvidenceVerdict::Admissible => true,
            PixelEvidenceVerdict::SmokeOnly(reason) => {
                eprintln!("skipping {label}: {reason}");
                false
            }
        }
    }

    #[test]
    fn repeated_live_capture_is_byte_identical_and_science_digest_neutral() {
        if !live_gpu_evidence_available("live repeatability test") {
            return;
        }
        let world = seeded_world(0xD37E_2A11);
        let digest_before = world.world_digest_v1().expect("pre-render science digest");
        let config = OffscreenCaptureConfig {
            viewport: (160, 120),
            logging: crate::LoggingOwnership::Renderer,
            render_settings: RenderSettings::default(),
            corrupt: false,
        };
        let first = OffscreenCapture::run(&config, |session| {
            session.render(&world, "repeatability", 0xD37E_2A11, 1)
        })
        .expect("first live capture");
        assert_eq!(
            world.world_digest_v1().expect("digest after first render"),
            digest_before,
            "the first render must not advance or mutate scientific state"
        );
        let second = OffscreenCapture::run(&config, |session| {
            session.render(&world, "repeatability", 0xD37E_2A11, 1)
        })
        .expect("second live capture after a fresh session reset");

        assert_eq!(
            first.rgba8, second.rgba8,
            "the same frozen world across fresh sessions must produce identical RGBA bytes"
        );
        assert_eq!(
            world.world_digest_v1().expect("post-render science digest"),
            digest_before,
            "rendering must not advance or mutate scientific state"
        );
    }

    #[test]
    fn capture_tick_attribution_rejects_a_caller_mismatch() {
        let error = validate_capture_tick(41, 42).expect_err("mismatched tick must fail");
        assert!(
            error.to_string().contains("snapshot is tick 41"),
            "error must name the rendered snapshot tick: {error}"
        );
    }

    #[test]
    fn capture_seed_attribution_rejects_a_caller_mismatch() {
        let error = validate_capture_seed(41, 42).expect_err("mismatched seed must fail");
        assert!(
            error.to_string().contains("world root is 41"),
            "error must name the world root seed: {error}"
        );
    }

    #[test]
    fn fallback_adapter_override_matches_bevy_environment_contract() {
        assert_eq!(
            CaptureRendererInitError::AdapterUnavailable.to_string(),
            "no GPU adapter available for offscreen capture \
             (software lane requires llvmpipe/lavapipe via WGPU_BACKEND, or a real GPU)",
            "adapterless hosts must retain the one exact, auditable skip boundary"
        );
        assert!(!force_fallback_adapter(false, None));
        assert!(force_fallback_adapter(true, None));
        for disabled in ["", "0", "false"] {
            assert!(!force_fallback_adapter(true, Some(disabled)));
        }
        for enabled in ["1", "true", "TRUE", "yes"] {
            assert!(force_fallback_adapter(false, Some(enabled)));
        }
    }

    /// The C4 alarm contract: a deliberately corrupted terrain material
    /// MUST fail the golden comparison against the honest
    /// capture — if it passes, the harness cannot see a broken pipeline.
    #[test]
    fn corrupted_capture_fails_comparison_against_honest_frame() {
        if !live_gpu_evidence_available("live corruption alarm test") {
            return;
        }
        const ROOT_SEED: u64 = 0xA14A2;
        let world = seeded_world(ROOT_SEED);
        let honest_config = OffscreenCaptureConfig {
            viewport: (160, 120),
            logging: crate::LoggingOwnership::Renderer,
            render_settings: RenderSettings::default(),
            corrupt: false,
        };
        let corrupt_config = OffscreenCaptureConfig {
            corrupt: true,
            ..honest_config.clone()
        };
        let honest = OffscreenCapture::run(&honest_config, |session| {
            session.render(&world, "alarm-honest", ROOT_SEED, 1)
        })
        .expect("honest capture");
        let corrupted = OffscreenCapture::run(&corrupt_config, |session| {
            session.render(&world, "alarm-corrupt", ROOT_SEED, 1)
        })
        .expect("corrupted capture");
        let stats = compare_frames(
            &honest.rgba8,
            &corrupted.rgba8,
            honest.width,
            honest.height,
            &CompareThresholds::default(),
        )
        .expect("comparison runs");
        assert!(
            !stats.pass,
            "the corrupted frame MUST fail the golden comparison (alarm fires): {stats:?}"
        );
        // And the honest pipeline is not monochrome: a dead pipeline would
        // also 'pass' a black-golden comparison, so assert content variance.
        let mut min = [255u8; 3];
        let mut max = [0u8; 3];
        for px in honest.rgba8.as_chunks::<4>().0 {
            for channel in 0..3 {
                min[channel] = min[channel].min(px[channel]);
                max[channel] = max[channel].max(px[channel]);
            }
        }
        let spread: u32 = (0..3).map(|c| u32::from(max[c] - min[c])).sum();
        assert!(
            spread > 24,
            "honest capture must contain visual variance (live pipeline), got {spread}"
        );
    }

    #[test]
    fn compare_identical_frames_passes() {
        let golden = frame(64, 64, 128);
        let stats = compare_frames(
            &golden,
            &golden.clone(),
            64,
            64,
            &CompareThresholds::default(),
        )
        .expect("compare");
        assert!(stats.pass);
        assert_eq!(stats.differing_pixels, 0);
        assert_eq!(stats.max_channel_diff, 0);
    }

    #[test]
    fn compare_sub_threshold_jitter_passes_but_real_change_fails() {
        let golden = frame(64, 64, 100);
        // Jitter within the differing_channel bound on a few pixels: pass.
        let mut jittered = golden.clone();
        for px in jittered.as_chunks_mut::<4>().0.iter_mut().take(4) {
            px[0] += 3;
        }
        let stats = compare_frames(&golden, &jittered, 64, 64, &CompareThresholds::default())
            .expect("compare jitter");
        assert!(stats.pass, "jitter should pass: {stats:?}");
        // A real change: every pixel shifts hard. Fail.
        let shifted = frame(64, 64, 180);
        let stats = compare_frames(&golden, &shifted, 64, 64, &CompareThresholds::default())
            .expect("compare shifted");
        assert!(!stats.pass, "a real visual change must fail: {stats:?}");
        assert_eq!(stats.max_channel_diff, 80);
        assert!(stats.differing_ratio > 0.99);
    }

    #[test]
    fn compare_shape_mismatch_fails_closed() {
        let golden = frame(64, 64, 0);
        let short = frame(32, 32, 0);
        assert!(compare_frames(&golden, &short, 64, 64, &CompareThresholds::default()).is_err());
        assert!(compare_frames(&golden, &golden, 32, 32, &CompareThresholds::default()).is_err());
    }
    #[test]
    fn diff_heatmap_marks_deviations() {
        let golden = frame(8, 8, 0);
        let mut candidate = golden.clone();
        candidate[0] = 255; // one hot pixel
        let heat = diff_heatmap(&golden, &candidate, 8, 8).expect("heatmap");
        assert_eq!(&heat[0..4], &[255, 0, 0, 255], "hot pixel is red");
        assert_eq!(&heat[4..8], &[0, 255, 0, 255], "clean pixel is green");
    }

    #[test]
    fn unpad_readback_recovers_tight_rows() {
        // Width 3 => tight pitch 12 => aligned pitch 256.
        let (width, height) = (3_u32, 2_u32);
        let mut padded = vec![0_u8; 256 * 2];
        for row in 0..height as usize {
            for col in 0..12 {
                padded[row * 256 + col] = (row * 12 + col) as u8;
            }
        }
        let tight = unpad_readback(&padded, width, height);
        assert_eq!(tight.len(), (width * height * 4) as usize);
        assert_eq!(tight[0], 0);
        assert_eq!(tight[11], 11);
        assert_eq!(tight[12], 12, "second row starts at its tight offset");
        // Already-tight width (64*4 = 256) passes through unchanged.
        let aligned = frame(64, 4, 7);
        assert_eq!(unpad_readback(&aligned, 64, 4), aligned);
    }

    /// A single-channel regression must be counted at full extent.
    ///
    /// The previous implementation counted differing CHANNELS and divided by
    /// four, so a change confined to one channel — a red shift, a dead blue
    /// term — reported at a quarter of its true size and was four times less
    /// likely to breach the ratio threshold. Under the old arithmetic the four
    /// differing pixels below would have been reported as one.
    #[test]
    fn compare_counts_pixels_not_channels_for_single_channel_drift() {
        let thresholds = CompareThresholds {
            differing_channel: 0,
            max_differing_ratio: 0.0,
            max_mean_abs_diff: 255.0,
            // Disabled: this test isolates per-channel counting, and the frame
            // is smaller than one SSIM window anyway.
            min_ssim_mean: -1.0,
            min_ssim_window: -1.0,
        };
        // 4 pixels, each differing in RED only.
        let golden = [10u8, 20, 30, 255].repeat(4);
        let mut candidate = golden.clone();
        for pixel in 0..4 {
            candidate[pixel * 4] = 40;
        }
        let stats = compare_frames(&golden, &candidate, 4, 1, &thresholds).expect("shape matches");
        assert_eq!(
            stats.differing_pixels, 4,
            "every pixel differs in red, so all four must be counted"
        );
        assert_eq!(stats.total_pixels, 4);
        assert!((stats.differing_ratio - 1.0).abs() < f64::EPSILON);
        assert!(!stats.pass, "a full-frame red shift must not pass");
    }

    /// A pixel differing in all four channels is still ONE pixel.
    #[test]
    fn compare_does_not_multiply_a_fully_differing_pixel() {
        let thresholds = CompareThresholds {
            differing_channel: 0,
            max_differing_ratio: 1.0,
            max_mean_abs_diff: 255.0,
            // Disabled for the same reason as the sibling test above.
            min_ssim_mean: -1.0,
            min_ssim_window: -1.0,
        };
        let golden = [10u8, 20, 30, 40].repeat(2);
        let mut candidate = golden.clone();
        candidate[..4].fill(200);
        let stats = compare_frames(&golden, &candidate, 2, 1, &thresholds).expect("shape matches");
        assert_eq!(
            stats.differing_pixels, 1,
            "one pixel differing in four channels is one differing pixel"
        );
    }

    /// Alpha must never count as content, and neither must trivial variation.
    ///
    /// This test previously asserted that a ONE UNIT difference in a single
    /// channel made a frame valid evidence. That assertion encoded the
    /// bd-2z0.14.3.8 defect: a 160x120 capture whose total per-channel range
    /// was 1 passed the production guard and was returned as a legitimate
    /// frame, while the live alarm test — holding a stricter bar than
    /// production — was the only thing that noticed. The expectation was
    /// wrong, so it is inverted here rather than preserved.
    #[test]
    fn blank_detection_ignores_opaque_alpha_and_requires_real_rgb_range() {
        // All-black with opaque alpha: blank. Alpha is not content.
        assert!(rgba8_is_visually_blank(&[0, 0, 0, 255, 0, 0, 0, 255]));
        // Uniform non-black clear colour: blank.
        assert!(rgba8_is_visually_blank(&[20, 30, 40, 255, 20, 30, 40, 255]));
        // One unit of variation: STILL blank. This is the case that shipped.
        assert!(rgba8_is_visually_blank(&[20, 30, 40, 255, 21, 30, 40, 255]));
        // Just under the floor: blank.
        assert!(rgba8_is_visually_blank(&[
            20,
            30,
            40,
            255,
            20 + (MIN_EVIDENCE_RGB_SPREAD as u8 - 1),
            30,
            40,
            255
        ]));
        // At the floor: real evidence.
        assert!(!rgba8_is_visually_blank(&[
            20,
            30,
            40,
            255,
            20 + MIN_EVIDENCE_RGB_SPREAD as u8,
            30,
            40,
            255
        ]));
        // Spread summed ACROSS channels also clears the floor, so a scene
        // varying a little in each channel is not mistaken for a dead frame.
        assert!(!rgba8_is_visually_blank(&[
            20, 30, 40, 255, 23, 33, 43, 255
        ]));
        // Empty input is blank rather than a panic.
        assert!(rgba8_is_visually_blank(&[]));
    }

    #[test]
    fn provenance_serializes_with_required_fields() {
        let provenance = CaptureProvenance {
            schema: PROVENANCE_SCHEMA.to_string(),
            world_digest: Some("blake3:deadbeef".to_string()),
            interpolation: None,
            scene: "unit".to_string(),
            seed: 42,
            tick: 12,
            frontend: "bevy_offscreen".to_string(),
            adapter_name: "test-adapter".to_string(),
            backend: "Metal".to_string(),
            device_type: "IntegratedGpu".to_string(),
            adapter_driver: None,
            adapter_driver_info: None,
            adapter_vendor_id: None,
            quality_tier: "Medium".to_string(),
            viewport: [256, 256],
            colorspace: "rgba8-srgb".to_string(),
            rustc_version: "rustc test".to_string(),
            target_triple: "aarch64-apple-darwin".to_string(),
            source_commit: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
            lock_digest: Some("0f1e2d3c4b5a6978".to_string()),
            corrupt: false,
        };
        let json = serde_json::to_value(&provenance).expect("serialize");
        for field in [
            "schema",
            "scene",
            "seed",
            "tick",
            "frontend",
            "adapter_name",
            "backend",
            "device_type",
            "quality_tier",
            "viewport",
            "colorspace",
            "rustc_version",
            "target_triple",
            "corrupt",
            // A capture that cannot say which world it depicts records how it
            // was rendered but not what it shows (bd-2z0.14.3.4).
            "world_digest",
            // ...and one that cannot say which source tree rendered it cannot
            // separate a renderer change from a different build (bd-2z0.14.3.10).
            "source_commit",
            "lock_digest",
        ] {
            assert!(
                json.get(field).is_some(),
                "missing provenance field {field}"
            );
        }
        assert_eq!(json["schema"], PROVENANCE_SCHEMA);
        assert_eq!(json["world_digest"], "blake3:deadbeef");
    }

    fn gpu_info(name: &str, class: scriptbots_core::GpuClass) -> scriptbots_core::GpuInfo {
        scriptbots_core::GpuInfo {
            name: name.to_string(),
            backend: "Vulkan".to_string(),
            class,
            vram_bytes: None,
            max_texture_2d: Some(16_384),
            timestamp_queries: true,
            vendor_id: None,
            device_id: None,
            driver: None,
            driver_info: None,
        }
    }

    /// The item 4 decision, pinned: a software rasterizer may smoke-test the
    /// capture path but must never certify pixels.
    ///
    /// Full reported capability must NOT buy admissibility. llvmpipe advertises a
    /// Vulkan backend, 16384 max texture size and timestamp queries. Capability
    /// flags and successful diagnostic frames do not replace lane qualification.
    #[test]
    fn a_software_rasterizer_may_smoke_test_but_never_certify_pixels() {
        let verdict = pixel_evidence_verdict(Some(&gpu_info(
            "llvmpipe (LLVM 21.1.8, 256 bits)",
            scriptbots_core::GpuClass::Software,
        )));
        assert!(
            !verdict.admissible(),
            "a software rasterizer must not certify pixel evidence"
        );
        let PixelEvidenceVerdict::SmokeOnly(reason) = verdict else {
            panic!("expected a smoke-only verdict");
        };
        assert!(
            reason.contains("llvmpipe"),
            "the refusal must name what it found: {reason}"
        );
        assert!(
            reason.contains("investigate"),
            "the refusal must stay actionable rather than final: {reason}"
        );
    }

    /// A missing adapter is smoke-only for a different reason, and must say so
    /// rather than reusing the software-rasterizer text.
    #[test]
    fn an_absent_adapter_is_smoke_only_and_says_why() {
        let verdict = pixel_evidence_verdict(None);
        assert!(!verdict.admissible());
        let PixelEvidenceVerdict::SmokeOnly(reason) = verdict else {
            panic!("expected a smoke-only verdict");
        };
        assert!(
            reason.contains("no GPU adapter"),
            "an absent adapter must not be reported as a software rasterizer: {reason}"
        );
    }

    /// A blank frame from a software rasterizer must be explained as a lane
    /// limitation, naming the adapter, and must stay actionable.
    #[test]
    fn a_blank_frame_on_a_software_lane_is_explained_as_a_lane_limitation() {
        let error = blank_frame_error(Some(&gpu_info(
            "llvmpipe (LLVM 21.1.8, 256 bits)",
            scriptbots_core::GpuClass::Software,
        )))
        .to_string();
        assert!(
            error.contains("could not have certified pixels"),
            "the message must say the lane was never able to prove this: {error}"
        );
        assert!(
            error.contains("llvmpipe"),
            "the message must name the adapter it is talking about: {error}"
        );
    }

    /// The same blank frame on capable hardware is the OPPOSITE finding, and the
    /// message must not let a reader file it as an environment quirk.
    ///
    /// This is the distinction the old single message destroyed: identical text
    /// for "this lane never could" and "your pipeline just broke".
    #[test]
    fn a_blank_frame_on_capable_hardware_is_reported_as_a_real_pipeline_failure() {
        for class in [
            scriptbots_core::GpuClass::Discrete,
            scriptbots_core::GpuClass::Integrated,
        ] {
            let error = blank_frame_error(Some(&gpu_info("Apple M4", class))).to_string();
            assert!(
                error.contains("real pipeline failure"),
                "{class:?} must be reported as a genuine failure: {error}"
            );
            assert!(
                error.contains("Apple M4"),
                "the message must name the adapter: {error}"
            );
            assert!(
                !error.contains("could not have certified pixels"),
                "capable hardware must never be excused as a lane limitation: {error}"
            );
        }
    }

    /// Real hardware stays admissible, so this decision narrows nothing that
    /// currently works.
    #[test]
    fn real_hardware_still_certifies_pixels() {
        for class in [
            scriptbots_core::GpuClass::Discrete,
            scriptbots_core::GpuClass::Integrated,
        ] {
            assert!(
                pixel_evidence_verdict(Some(&gpu_info("Apple M4", class))).admissible(),
                "{class:?} must still be able to certify pixels"
            );
        }
    }

    /// Build a frame from a per-pixel closure, for structural comparison tests.
    fn frame_from(width: u32, height: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                out.extend_from_slice(&f(x, y));
            }
        }
        out
    }

    /// Identical frames must score a perfect 1.0 on both structural statistics,
    /// including across flat regions where variance is zero.
    #[test]
    fn ssim_of_identical_frames_is_one_even_on_flat_regions() {
        let flat = frame_from(64, 64, |_, _| [40, 40, 40, 255]);
        let (mean, min) = ssim_luma(&flat, &flat, 64, 64);
        assert!(
            (mean - 1.0).abs() < 1e-9 && (min - 1.0).abs() < 1e-9,
            "identical flat frames must be 1.0/1.0, got {mean}/{min}"
        );

        let textured = frame_from(64, 64, |x, y| {
            let v = ((x * 7 + y * 13) % 256) as u8;
            [v, v / 2, 255 - v, 255]
        });
        let (mean, min) = ssim_luma(&textured, &textured, 64, 64);
        assert!(
            (mean - 1.0).abs() < 1e-9 && (min - 1.0).abs() < 1e-9,
            "identical textured frames must be 1.0/1.0, got {mean}/{min}"
        );
    }

    /// The defect item 3 names: a small, severe, LOCALIZED regression passes
    /// every per-channel threshold purely by being small.
    ///
    /// One 8x8 block of a 256x256 frame is 64 of 65,536 pixels — a differing
    /// ratio of 0.00098, well under the 0.005 allowance — and inverting it
    /// moves the mean absolute deviation by a fraction of a unit. Per-channel
    /// statistics therefore report "pass" on a frame with a visibly destroyed
    /// region, which is exactly what a dead mesh or an unshaded material looks
    /// like. The worst-window structural score is what refuses it.
    #[test]
    fn a_localized_structural_regression_passes_per_channel_and_fails_perceptually() {
        let golden = frame_from(256, 256, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            [v, v, v, 255]
        });
        let candidate = frame_from(256, 256, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            if x < 8 && y < 8 {
                [255 - v, 255 - v, 255 - v, 255]
            } else {
                [v, v, v, 255]
            }
        });

        let thresholds = CompareThresholds::default();
        let stats = compare_frames(&golden, &candidate, 256, 256, &thresholds).expect("compare");

        // The per-channel half of the gate is genuinely satisfied.
        assert!(
            stats.differing_ratio <= f64::from(thresholds.max_differing_ratio),
            "premise: differing ratio {} must sit under the allowance",
            stats.differing_ratio
        );
        assert!(
            stats.mean_abs_diff <= f64::from(thresholds.max_mean_abs_diff),
            "premise: mean abs diff {} must sit under the allowance",
            stats.mean_abs_diff
        );

        // ...and the structural half still refuses it.
        assert!(
            stats.ssim_min < f64::from(thresholds.min_ssim_window),
            "worst window {} must breach the structural floor",
            stats.ssim_min
        );
        assert!(
            !stats.pass,
            "a destroyed 8x8 region must not pass merely because it is small"
        );
    }

    /// The mean alone is not enough, which is why the worst window is gated too.
    ///
    /// Averaged over 1,024 windows, a single destroyed one moves the mean by
    /// under a thousandth — it would sail past any mean threshold loose enough
    /// to tolerate real adapter jitter.
    #[test]
    fn mean_ssim_alone_would_miss_localized_damage() {
        let golden = frame_from(256, 256, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            [v, v, v, 255]
        });
        let candidate = frame_from(256, 256, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            if x < 8 && y < 8 {
                [255 - v, 255 - v, 255 - v, 255]
            } else {
                [v, v, v, 255]
            }
        });
        let (mean, min) = ssim_luma(&golden, &candidate, 256, 256);
        assert!(
            mean > 0.98,
            "premise: the mean stays above a realistic threshold ({mean})"
        );
        assert!(
            min < mean,
            "the worst window must be strictly more sensitive than the mean ({min} vs {mean})"
        );
    }

    /// The structural gate must never rescue a comparison the per-channel gate
    /// failed. It is additive by construction; this pins that it stays so.
    #[test]
    fn structural_agreement_cannot_rescue_a_per_channel_failure() {
        // A large, uniform brightness lift: structurally near-identical (every
        // window keeps its shape) but a gross per-channel deviation.
        let golden = frame_from(64, 64, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            [v, v, v, 255]
        });
        let candidate = frame_from(64, 64, |x, y| {
            let v = ((x * 3 + y * 5) % 200 + 28) as u8;
            [
                v.saturating_add(60),
                v.saturating_add(60),
                v.saturating_add(60),
                255,
            ]
        });
        let stats = compare_frames(&golden, &candidate, 64, 64, &CompareThresholds::default())
            .expect("compare");
        assert!(
            stats.mean_abs_diff > f64::from(CompareThresholds::default().max_mean_abs_diff),
            "premise: this must be a per-channel failure"
        );
        assert!(
            !stats.pass,
            "high structural similarity must not override a channel breach"
        );
    }

    /// Driver identity must survive into the serialized evidence.
    ///
    /// bd-2z0.14.3.3 names DRIVER explicitly in framebuffer evidence, and it is
    /// not redundant with the adapter name: the same adapter on two driver
    /// builds can render differently, so a capture recording only the adapter
    /// cannot explain a golden that moved. Absent is represented as an explicit
    /// null rather than an empty string, so "the backend reported nothing" stays
    /// distinguishable from "the driver is named nothing".
    #[test]
    fn provenance_carries_adapter_driver_identity() {
        let mut provenance = CaptureProvenance {
            schema: PROVENANCE_SCHEMA.to_string(),
            world_digest: None,
            interpolation: None,
            scene: "unit".to_string(),
            seed: 7,
            tick: 3,
            frontend: "bevy_offscreen".to_string(),
            adapter_name: "Apple M4".to_string(),
            backend: "Metal".to_string(),
            device_type: "IntegratedGpu".to_string(),
            adapter_driver: Some("Metal 3".to_string()),
            adapter_driver_info: Some("build 42".to_string()),
            adapter_vendor_id: Some(0x106b),
            quality_tier: "High".to_string(),
            viewport: [256, 256],
            colorspace: "rgba8-srgb".to_string(),
            rustc_version: "rustc test".to_string(),
            target_triple: "aarch64-apple-darwin".to_string(),
            source_commit: None,
            lock_digest: None,
            corrupt: false,
        };

        let json = serde_json::to_value(&provenance).expect("serialize");
        assert_eq!(json["adapter_driver"], "Metal 3");
        assert_eq!(json["adapter_driver_info"], "build 42");
        assert_eq!(json["adapter_vendor_id"], 0x106b);

        // Unreported driver stays an explicit null, never an empty string.
        provenance.adapter_driver = None;
        provenance.adapter_vendor_id = None;
        let json = serde_json::to_value(&provenance).expect("serialize");
        assert!(
            json.get("adapter_driver")
                .is_some_and(serde_json::Value::is_null),
            "an unreported driver must serialize as null, so absence of evidence \
             stays distinguishable from a driver named empty"
        );
        assert!(
            json.get("adapter_vendor_id")
                .is_some_and(serde_json::Value::is_null)
        );
    }

    /// Provenance JSON written before build identity existed must still decode.
    ///
    /// This is the exact shape of the committed goldens under
    /// `scriptbots-app/tests/scenes/goldens/`, which are parsed rather than
    /// byte-compared. If the new fields were required, every one of those
    /// artifacts would become unreadable and the harness would fail on its own
    /// history rather than on a visual regression.
    #[test]
    fn provenance_v1_json_without_build_identity_still_decodes() {
        let legacy = r#"{
            "schema": "scriptbots.capture-provenance.v1",
            "scene": "empty_world",
            "seed": 1001,
            "tick": 0,
            "frontend": "bevy_offscreen",
            "adapter_name": "Apple M4",
            "backend": "Metal",
            "device_type": "Integrated",
            "quality_tier": "Medium",
            "viewport": [1280, 720],
            "colorspace": "rgba8-srgb",
            "rustc_version": "",
            "target_triple": "aarch64-apple-darwin",
            "corrupt": false
        }"#;
        let decoded: CaptureProvenance =
            serde_json::from_str(legacy).expect("a pre-existing v1 golden must still decode");
        assert_eq!(decoded.scene, "empty_world");
        assert!(
            decoded.source_commit.is_none(),
            "an artifact from before the field existed must read as unknown, not as a value"
        );
        assert!(decoded.lock_digest.is_none());
        assert!(
            decoded.world_digest.is_none(),
            "the same additive rule that let world_digest land must still hold"
        );
    }

    /// The build script must actually inject build identity, not merely offer a
    /// field for it.
    ///
    /// `rustc_version` is the cautionary case this guards against: it was read
    /// via `option_env!("SCRIPTBOTS_RUSTC_VERSION").or(option_env!("CARGO_PKG_RUST_VERSION"))`
    /// with nothing in the workspace setting either, and because cargo sets
    /// `CARGO_PKG_RUST_VERSION` to an EMPTY string when `rust-version` is absent,
    /// the `.or` succeeded with `""` and never reached the `"unknown"` fallback.
    /// Every committed golden therefore carries `"rustc_version": ""`. A field
    /// that exists and is always blank looks like provenance and proves nothing.
    #[test]
    fn build_script_injects_real_build_identity() {
        let workspace_lock = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../Cargo.lock")
            .exists();
        if !workspace_lock {
            // Vendored or tarball build: the script correctly injects nothing.
            return;
        }

        // These values stay optional at compile time because build.rs permits vendored
        // builds without a workspace lock. This branch must still reject missing injection.
        let Some(lock_digest) = option_env!("SCRIPTBOTS_LOCK_DIGEST") else {
            panic!("build.rs must inject the lock digest");
        };
        assert_eq!(lock_digest.len(), 16, "FNV-1a-64 renders as 16 hex digits");
        assert!(
            lock_digest.chars().all(|c| c.is_ascii_hexdigit()),
            "lock digest must be hex, got {lock_digest}"
        );

        let Some(rustc) = option_env!("SCRIPTBOTS_RUSTC_VERSION") else {
            panic!("build.rs must inject the toolchain identity");
        };
        assert!(
            !rustc.trim().is_empty(),
            "the blank-rustc_version hole must stay closed"
        );

        let Some(target) = option_env!("SCRIPTBOTS_TARGET_TRIPLE") else {
            panic!("build.rs must inject the true target");
        };
        assert!(
            !target.trim().is_empty() && target.contains('-'),
            "target triple must be cargo's resolved TARGET, got {target}"
        );

        // Only assert shape when git was available; a repo-less build legitimately
        // has no commit to report.
        if let Some(commit) = option_env!("SCRIPTBOTS_SOURCE_COMMIT") {
            let base = commit.strip_suffix("-dirty").unwrap_or(commit);
            assert_eq!(
                base.len(),
                40,
                "git object names are 40 hex digits: {commit}"
            );
            assert!(
                base.chars().all(|c| c.is_ascii_hexdigit()),
                "commit must be hex, got {commit}"
            );
        }
    }

    /// An absent world digest must serialize as an explicit null, never vanish.
    ///
    /// A missing key would let a reader assume the field was simply not part of
    /// this schema version, rather than that identity was unavailable for this
    /// specific capture. Absence of evidence has to look different from absence
    /// of the question.
    #[test]
    fn provenance_records_an_unavailable_world_digest_explicitly() {
        let provenance = CaptureProvenance {
            schema: PROVENANCE_SCHEMA.to_string(),
            world_digest: None,
            interpolation: None,
            scene: "unit".to_string(),
            seed: 1,
            tick: 1,
            frontend: "bevy_offscreen".to_string(),
            adapter_name: "test-adapter".to_string(),
            backend: "Vulkan".to_string(),
            device_type: "Software".to_string(),
            adapter_driver: None,
            adapter_driver_info: None,
            adapter_vendor_id: None,
            quality_tier: "Potato".to_string(),
            viewport: [16, 16],
            colorspace: "rgba8-srgb".to_string(),
            rustc_version: "rustc test".to_string(),
            target_triple: "x86_64-unknown-linux-gnu".to_string(),
            source_commit: None,
            lock_digest: None,
            corrupt: false,
        };
        let json = serde_json::to_value(&provenance).expect("serialize");
        assert!(
            json.get("world_digest").is_some(),
            "the key must be present even when the digest is unavailable"
        );
        assert!(json["world_digest"].is_null());
    }
}
