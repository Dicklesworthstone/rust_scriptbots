//! Presentation relief for the stock generated field.

use super::*;
use scriptbots_core::{
    TerrainLayer,
    rng_domains::{DomainStreams, RngDomain},
};
use water_surface::GENERATED_WATERLINE as WATERLINE;

#[derive(Default)]
pub(super) struct Landforms {
    cached: Option<LandformSource>,
}

struct LandformSource {
    seed: u64,
    terrain: TerrainHeightSnapshot,
    relief: Option<Relief>,
}

struct Relief {
    elevation: Arc<[f32]>,
    kinds: Arc<[TerrainKind]>,
}

impl Landforms {
    pub(super) fn apply(&mut self, terrain: &mut TerrainHeightSnapshot, seed: u64) {
        // Imported height maps and simulated hydrology describe a particular
        // surface. For very small fields a broader landform has no room to fit.
        if terrain.has_hydrology || terrain.dims.min_element() < 5 {
            return;
        }
        let source = self
            .cached
            .get_or_insert_with(|| LandformSource::new(terrain, seed));
        if !source.matches(terrain, seed) {
            *source = LandformSource::new(terrain, seed);
        }
        if let Some(relief) = &source.relief {
            terrain.elevation = Arc::clone(&relief.elevation);
            terrain.kinds = Arc::clone(&relief.kinds);
            terrain.smooth_grid = None;
        }
    }
}

impl LandformSource {
    fn new(terrain: &TerrainHeightSnapshot, seed: u64) -> Self {
        let relief = stock_field_matches(terrain, seed).then(|| make_relief(terrain, seed));
        Self {
            seed,
            terrain: terrain.clone(),
            relief,
        }
    }

    fn matches(&self, terrain: &TerrainHeightSnapshot, seed: u64) -> bool {
        let source = &self.terrain;
        self.seed == seed
            && source.dims == terrain.dims
            && source.cell_size == terrain.cell_size
            && source.elevation == terrain.elevation
            && source.kinds == terrain.kinds
            && source.moisture == terrain.moisture
            && source.accent == terrain.accent
            && source.fertility == terrain.fertility
            && source.temperature == terrain.temperature
    }
}

fn stock_field_matches(terrain: &TerrainHeightSnapshot, seed: u64) -> bool {
    let mut streams = DomainStreams::from_root_seed(seed);
    TerrainLayer::generate_from_environment(
        terrain.dims.x,
        terrain.dims.y,
        terrain.cell_size,
        streams.stream(RngDomain::Environment),
    )
    .is_ok_and(|generated| {
        generated.tiles().iter().enumerate().all(|(index, tile)| {
            tile.elevation == terrain.elevation[index]
                && tile.kind == terrain.kinds[index]
                && tile.moisture == terrain.moisture[index]
                && tile.accent == terrain.accent[index]
                && tile.fertility_bias == terrain.fertility[index]
                && tile.temperature_bias == terrain.temperature[index]
        })
    })
}

fn make_relief(terrain: &TerrainHeightSnapshot, seed: u64) -> Relief {
    let mut elevation = Vec::with_capacity(terrain.elevation.len());
    let mut kinds = Vec::with_capacity(elevation.capacity());
    // Use the shorter span so a small scene still has a readable landform.
    let span = terrain.dims.min_element() as f32;
    let upland_scale = (span * terrain.cell_size as f32 / 1800.0).min(1.0);
    for y in 0..terrain.dims.y {
        for x in 0..terrain.dims.x {
            let tile = terrain.sample_tile(x, y);
            let position = Vec2::new(x as f32, y as f32) / span;
            let rise = visual::value_noise_2d(seed ^ 0x3e6b, position.x * 2.3, position.y * 3.1);
            let fold_position = Vec2::new(
                position.x + position.y * 0.46,
                position.y - position.x * 0.32,
            );
            let fold =
                visual::value_noise_2d(seed ^ 0xa349, fold_position.x * 3.2, fold_position.y * 7.7);
            let broad = blurred_height(terrain, x, y);
            let shelf = terrain_cover::smoothstep(0.0, 0.29, (broad - WATERLINE).abs());
            let regional_relief = (0.105 * rise + 0.048 * fold) * (0.52 + 0.48 * shelf);
            let graded = broad + (tile.elevation - broad) * 0.12 + regional_relief;
            let (height, kind) = if tile.elevation < WATERLINE {
                // Keep the authoritative wet mask. Very shallow isolated
                // cells read as wet soil, while deeper pockets retain depth.
                let depth = (WATERLINE - tile.elevation).sqrt();
                let height = graded.min(WATERLINE - 0.002 - depth * 0.095).max(0.0);
                let kind = if height < 0.22 {
                    TerrainKind::DeepWater
                } else {
                    TerrainKind::ShallowWater
                };
                (height, kind)
            } else {
                let edge = WATERLINE + 0.002 + (tile.elevation - WATERLINE) * 0.025;
                let height = graded.max(edge);
                let ground = height - (height - 0.76).max(0.0) * 0.57;
                // At full arena scale the legacy relief is shallow enough
                // to read as flat. Lift the interior ridges above the marsh,
                // tapering the lift out before the shoreline.
                let inland = terrain_cover::smoothstep(0.065, 0.42, broad - WATERLINE);
                let ridge = terrain_cover::smoothstep(-0.42, 0.66, rise) * 0.86
                    + terrain_cover::smoothstep(-0.08, 0.62, fold) * 0.39;
                let height = ground + ridge * inland * upland_scale;
                let kind = match tile.kind {
                    _ if height < 0.345 => TerrainKind::Sand,
                    // Break the solid dark interior into exposed seams and
                    // vegetated slopes. The simulation still owns the biome.
                    TerrainKind::Rock if fold + rise * 0.45 > 0.24 => TerrainKind::Rock,
                    TerrainKind::Bloom => TerrainKind::Bloom,
                    _ => TerrainKind::Grass,
                };
                (height, kind)
            };
            elevation.push(height);
            kinds.push(kind);
        }
    }
    Relief {
        elevation: elevation.into(),
        kinds: kinds.into(),
    }
}

fn blurred_height(terrain: &TerrainHeightSnapshot, x: u32, y: u32) -> f32 {
    const WEIGHTS: [(i32, f32); 5] = [(-2, 1.0), (-1, 4.0), (0, 6.0), (1, 4.0), (2, 1.0)];
    let mut height = 0.0;
    for (dy, wy) in WEIGHTS {
        let y = y.saturating_add_signed(dy).min(terrain.dims.y - 1);
        for (dx, wx) in WEIGHTS {
            let x = x.saturating_add_signed(dx).min(terrain.dims.x - 1);
            height += terrain.elevation[terrain.index(x, y)] * wx * wy;
        }
    }
    height / 256.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> (WorldState, WorldSnapshot) {
        let world = WorldState::new(scriptbots_core::ScriptBotsConfig {
            rng_seed: Some(3),
            ..default()
        })
        .unwrap();
        let snapshot = WorldSnapshot::from_world(&world).unwrap();
        (world, snapshot)
    }

    fn interior_curvature(terrain: &TerrainHeightSnapshot) -> f32 {
        let mut curvature = 0.0;
        let margin = terrain.dims / 5;
        for y in margin.y..terrain.dims.y - margin.y {
            for x in margin.x..terrain.dims.x - margin.x {
                let height = |x, y| terrain.elevation[terrain.index(x, y)];
                let center = height(x, y);
                curvature += (height(x - 1, y) + height(x + 1, y) - 2.0 * center).abs();
                curvature += (height(x, y - 1) + height(x, y + 1) - 2.0 * center).abs();
            }
        }
        curvature
    }

    #[test]
    fn stock_relief_reduces_cell_scale_bumps_and_keeps_real_wet_cells() {
        let (world, source) = snapshot();
        let before = world.world_digest_v1().unwrap();
        let mut state = SnapshotState::default();
        state.install_snapshot(source.clone());
        let display = state.latest.as_ref().unwrap();
        let terrain = &display.terrain_height;
        let original = &source.terrain_height;
        assert!(interior_curvature(terrain) < interior_curvature(original) * 0.50);
        assert!(terrain.elevation.iter().any(|&height| height > 1.15));
        assert!(food_surface_signature(display, TERRAIN_HEIGHT_SCALE).is_some());
        assert!(original.elevation.iter().any(|&height| height < WATERLINE));
        for ((&raw, &graded), kind) in original
            .elevation
            .iter()
            .zip(&*terrain.elevation)
            .zip(&*terrain.kinds)
        {
            assert_eq!(raw < WATERLINE, graded < WATERLINE);
            assert_eq!(
                graded < WATERLINE,
                matches!(kind, TerrainKind::DeepWater | TerrainKind::ShallowWater)
            );
        }
        assert_eq!(world.world_digest_v1().unwrap(), before);
        let grid = terrain.smooth_grid.clone().unwrap();
        let mut following = source;
        following.revision += 1;
        following.terrain_height.daylight = 0.3;
        state.install_snapshot(following);
        let terrain = &state.latest.as_ref().unwrap().terrain_height;
        assert!(Arc::ptr_eq(terrain.smooth_grid.as_ref().unwrap(), &grid));
    }

    #[test]
    fn custom_or_rehydrated_heightmaps_keep_their_original_nodes() {
        let (_, source) = snapshot();
        let mut landforms = Landforms::default();
        let mut wet = source.terrain_height.clone();
        wet.has_hydrology = true;
        landforms.apply(&mut wet, 3);
        assert!(Arc::ptr_eq(
            &wet.elevation,
            &source.terrain_height.elevation
        ));

        let mut custom = source.terrain_height;
        Arc::make_mut(&mut custom.elevation)[0] = 0.59;
        let original = custom.elevation.clone();
        landforms.apply(&mut custom, 3);
        assert!(Arc::ptr_eq(&custom.elevation, &original));
    }
}
