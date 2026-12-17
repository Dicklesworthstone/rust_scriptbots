use std::{fs, path::PathBuf};

use image::{ImageBuffer, Rgba};
use scriptbots_bevy::render_png_offscreen;
use scriptbots_core::{AgentData, ScriptBotsConfig, WorldState};

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/rendering_reference/golden/bevy_default.png")
}

fn seed_visible_agents(world: &mut WorldState) {
    let world_width = world.config().world_width as f32;
    let world_height = world.config().world_height as f32;
    let mut agent = AgentData::default();

    for row in 0..4 {
        for column in 0..4 {
            agent.position.x = (column + 1) as f32 * world_width / 5.0;
            agent.position.y = (row + 1) as f32 * world_height / 5.0;
            agent.heading = (row * 4 + column) as f32 * std::f32::consts::FRAC_PI_8;
            agent.spike_length = 10.0;
            world
                .try_inject_agent(agent)
                .expect("snapshot agent is finite");
        }
    }
}

#[test]
fn bevy_scene_cpu_surrogate_raster_matches_semantic_golden() {
    let path = golden_path();
    let config = ScriptBotsConfig {
        rng_seed: Some(0xBEEF_F00D),
        bot_radius: 30.0,
        ..ScriptBotsConfig::default()
    };
    let mut world = WorldState::new(config).expect("world init");
    for _ in 0..120 {
        world
            .step()
            .expect("snapshot test world should accept each simulation step");
    }
    let terrain_only = render_png_offscreen(&world, 1600, 900).expect("render terrain fixture");
    seed_visible_agents(&mut world);
    let produced = render_png_offscreen(&world, 1600, 900).expect("render bevy png");
    let terrain_img = image::load_from_memory(&terrain_only)
        .expect("decode terrain fixture")
        .to_rgba8();
    let produced_img = image::load_from_memory(&produced)
        .expect("decode produced")
        .to_rgba8();
    let agent_signal_pixels = terrain_img
        .pixels()
        .zip(produced_img.pixels())
        .filter(|(terrain, rendered)| terrain.0[..3] != rendered.0[..3])
        .count();
    assert!(
        agent_signal_pixels >= 1_000,
        "snapshot fixture rendered only {agent_signal_pixels} agent-signal pixels"
    );
    // The aggregate count can pass with several missing creatures. Every
    // injected center must change its own pixel before we compare or record.
    let (width, height) = produced_img.dimensions();
    for row in 1..=4 {
        for column in 1..=4 {
            let x = column * width / 5;
            let y = height - row * height / 5;
            assert_ne!(
                terrain_img.get_pixel(x, y).0[..3],
                produced_img.get_pixel(x, y).0[..3],
                "missing injected creature in column {column}, row {row} at ({x}, {y})"
            );
        }
    }

    // A golden is only worth blessing if the frame it encodes is legible, and
    // `capture::rgba8_is_visually_blank` is too weak to establish that: it only
    // requires a summed per-channel spread of MIN_EVIDENCE_RGB_SPREAD = 8, which
    // a frame with no readable terrain still clears by a factor of ten.
    //
    // The former raw-albedo composition produced a spread of only 15.22 under
    // BIOLUMINESCENT_DARK_FIELD_V1, while the blank guard and agent-signal count
    // still passed. The surrogate now uses the shared terrain surface authority;
    // keep this independent readability check ahead of golden recording too.
    //
    // Checking it here, before both the regenerate branch and the comparison,
    // means BEVY_REGEN_GOLDEN cannot rubber-stamp an illegible frame and the
    // failure reports the observed spread rather than guessing its cause.
    // See bd-2z0.14.3.9.
    let spread = luminance_spread(&produced_img);
    assert!(
        spread >= MIN_LEGIBLE_LUMINANCE_SPREAD,
        "produced frame is not legible enough to bless or compare: p5..p95 luminance \
         spread {spread:.2} < {MIN_LEGIBLE_LUMINANCE_SPREAD:.2}. Inspect the shared \
         terrain composition and current palette before recording a new golden \
         (bd-2z0.14.3.9); this observation alone does not identify the cause"
    );

    let regenerate = std::env::var("BEVY_REGEN_GOLDEN")
        .map(|v| v == "1")
        .unwrap_or(false);
    assert!(
        !(regenerate && std::env::var_os("CI").is_some()),
        "CI must never regenerate or bless Bevy golden assets"
    );
    if regenerate {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create golden snapshot directory");
        }
        fs::write(&path, &produced).expect("write updated golden");
        return;
    }

    let golden = fs::read(&path).expect(
        "Bevy-scene CPU-surrogate semantic golden missing; this test does not construct a Bevy App, camera, PBR pipeline, render graph, or GPU framebuffer. Generate the candidate locally with: BEVY_REGEN_GOLDEN=1 cargo test -p scriptbots-bevy --test snapshot bevy_scene_cpu_surrogate_raster_matches_semantic_golden -- --exact --nocapture; then review the image and Git diff before committing it",
    );
    let golden_img = image::load_from_memory(&golden)
        .expect("decode golden")
        .to_rgba8();

    assert_eq!(golden_img.dimensions(), produced_img.dimensions());

    let mut total_diff = 0u64;
    let mut max_diff = 0u8;

    for (g, p) in golden_img.pixels().zip(produced_img.pixels()) {
        for c in 0..3 {
            let diff = g[c].abs_diff(p[c]);
            total_diff += diff as u64;
            max_diff = max_diff.max(diff);
        }
    }

    let channel_count = (width as u64) * (height as u64) * 3;
    let mean_diff = total_diff as f64 / channel_count as f64;

    let golden_hist = luminance_histogram(&golden_img);
    let produced_hist = luminance_histogram(&produced_img);
    let hist_delta: u64 = golden_hist
        .iter()
        .zip(produced_hist.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .sum();
    eprintln!(
        "Bevy CPU image {width}×{height} at tick {}: 16 visible centers, \
         {agent_signal_pixels} changed pixels, luminance spread {spread:.2}, \
         mean RGB difference {mean_diff:.4}, peak {max_diff}, histogram drift {hist_delta}",
        world.tick().0
    );
    assert!(mean_diff <= 40.0, "mean channel diff too high: {mean_diff}");
    assert!(max_diff <= 200, "max channel diff too high: {max_diff}");
    assert!(
        hist_delta <= (width as u64 * height as u64) / 5,
        "luminance histogram drift too large: {hist_delta}"
    );
}

/// Minimum p5..p95 luminance spread a frame must carry to be a usable oracle.
///
/// Calibrated against measured frames under BIOLUMINESCENT_DARK_FIELD_V1:
/// - The broken unshaded surrogate (bd-d26y defect) measured 15.22.
/// - The canonical shared-authority composition (visual::splat_weights +
///   visual::terrain_surface_srgb) measures 32.14 across the dark-field palette.
/// - The historical pre-dark-field golden carried 126.42.
///
/// Threshold 30.0 sits with a 2x margin above the broken unshaded surrogate,
/// rejecting that historical raw-albedo frame while admitting the canonical
/// shaded dark-field terrain. Other palettes must satisfy the same bound.
const MIN_LEGIBLE_LUMINANCE_SPREAD: f32 = 30.0;

/// Spread between the 5th and 95th luminance percentiles, in 0..255.
fn luminance_spread(image: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> f32 {
    let mut luminances: Vec<f32> = image
        .pixels()
        .map(|pixel| {
            0.2126 * f32::from(pixel[0])
                + 0.7152 * f32::from(pixel[1])
                + 0.0722 * f32::from(pixel[2])
        })
        .collect();
    if luminances.is_empty() {
        return 0.0;
    }
    luminances.sort_by(f32::total_cmp);
    let percentile = |q: f32| -> f32 {
        let idx = ((luminances.len() - 1) as f32 * q).round() as usize;
        luminances[idx]
    };
    percentile(0.95) - percentile(0.05)
}

fn luminance_histogram(image: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> [u64; 16] {
    let mut bins = [0u64; 16];
    for pixel in image.pixels() {
        let luminance = 0.2126 * f32::from(pixel[0])
            + 0.7152 * f32::from(pixel[1])
            + 0.0722 * f32::from(pixel[2]);
        let idx = ((luminance / 255.0) * 15.0).clamp(0.0, 15.0) as usize;
        bins[idx] += 1;
    }
    bins
}
