//! Water geometry clipped against the triangles displayed by the terrain meshes.

use super::*;
use terrain_cover::smoothstep;

// TerrainLayer::generate classifies elevations below this level as water.
pub(super) const GENERATED_WATERLINE: f32 = 0.32;
pub(super) const TRANSPARENT_SORT_BIAS: f32 = 0.25;
const MIN_CLEARANCE: f32 = 0.08;

pub(super) fn install(app: &mut App) {
    app.init_resource::<WaterSurface>()
        .add_systems(Update, sync.after(sync_world));
}

#[derive(Default, Resource)]
struct WaterSurface {
    key: Option<(u64, ColorPaletteMode, Option<AssetId<Mesh>>)>,
    inputs: Option<SurfaceInputs>,
    material: Option<Handle<StandardMaterial>>,
    geometry: Option<(Entity, Handle<Mesh>)>,
}

pub(super) fn reset(world: &mut World) {
    if let Some(surface) = world.remove_resource::<WaterSurface>() {
        if let Some((entity, mesh)) = surface.geometry {
            let _ = world.despawn(entity);
            world.resource_mut::<Assets<Mesh>>().remove(&mesh);
        }
        if let Some(material) = surface.material {
            world
                .resource_mut::<Assets<StandardMaterial>>()
                .remove(&material);
        }
        world.init_resource::<WaterSurface>();
    }
}

struct SurfaceInputs {
    terrain: TerrainHeightSnapshot,
    size: Vec2,
}

impl SurfaceInputs {
    fn same_geometry(&self, terrain: &TerrainHeightSnapshot, size: Vec2) -> bool {
        let previous = &self.terrain;
        self.size == size
            && previous.dims == terrain.dims
            && previous.cell_size == terrain.cell_size
            && previous.has_hydrology == terrain.has_hydrology
            && previous.elevation == terrain.elevation
            && previous.kinds == terrain.kinds
            && previous.water_depth == terrain.water_depth
    }
}

fn sync(
    mut commands: Commands,
    mut surface: ResMut<WaterSurface>,
    snapshots: Res<SnapshotState>,
    cover: Option<Res<terrain_cover::Cover>>,
    accessibility: Res<AccessibilityState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Some(snapshot) = &snapshots.latest else {
        if let Some((entity, mesh)) = surface.geometry.take() {
            commands.entity(entity).despawn();
            meshes.remove(&mesh);
        }
        surface.key = None;
        surface.inputs = None;
        return;
    };
    let terrain = &snapshot.terrain_height;
    let palette = accessibility.palette();
    let exterior = cover
        .as_deref()
        .and_then(terrain_cover::Cover::landscape_mesh_id);
    let key = (snapshot.revision, palette, exterior);
    if surface.key == Some(key) {
        return;
    }
    let previous_key = surface.key.replace(key);
    if previous_key.is_some_and(|(_, p, e)| p == palette && e == exterior)
        && surface
            .inputs
            .as_ref()
            .is_some_and(|input| input.same_geometry(terrain, snapshot.world_size))
    {
        return;
    }

    let next = build_mesh(terrain, snapshot.world_size, palette, cover.as_deref());
    match (surface.geometry.take(), next) {
        (Some((entity, mesh)), Some(next)) => {
            // Replace the handle so Bevy recomputes the bounds when a pool moves.
            meshes.remove(&mesh);
            let mesh = meshes.add(next);
            commands.entity(entity).insert(Mesh3d(mesh.clone()));
            // Bevy's bounding-box system only runs on meshes without an Aabb.
            commands
                .entity(entity)
                .remove::<bevy::camera::primitives::Aabb>();
            surface.geometry = Some((entity, mesh));
        }
        (None, Some(next)) => {
            let mesh = meshes.add(next);
            let material = surface.material.get_or_insert_with(|| {
                materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    // Broad reflections keep shallow pools legible as the
                    // selected camera moves through the sun's reflection.
                    perceptual_roughness: 0.46,
                    reflectance: 0.19,
                    alpha_mode: AlphaMode::Blend,
                    // Food decals also use world-space vertices and an identity
                    // transform. Sort the water over those decals consistently.
                    depth_bias: TRANSPARENT_SORT_BIAS,
                    ..default()
                })
            });
            let entity = commands
                .spawn((
                    Name::new("Water surface"),
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    Transform::IDENTITY,
                    bevy::light::NotShadowCaster,
                ))
                .id();
            surface.geometry = Some((entity, mesh));
        }
        (Some((entity, mesh)), None) => {
            commands.entity(entity).despawn();
            meshes.remove(&mesh);
        }
        (None, None) => {}
    }
    surface.inputs = Some(SurfaceInputs {
        terrain: terrain.clone(),
        size: snapshot.world_size,
    });
}

fn wet(kind: TerrainKind) -> bool {
    matches!(kind, TerrainKind::DeepWater | TerrainKind::ShallowWater)
}

fn generated_level(terrain: &TerrainHeightSnapshot) -> Option<f32> {
    (!terrain.has_hydrology
        && terrain.kinds.iter().copied().any(wet)
        && terrain
            .kinds
            .iter()
            .zip(terrain.elevation.iter())
            .all(|(&kind, &height)| wet(kind) == (height < GENERATED_WATERLINE)))
    .then_some(GENERATED_WATERLINE * TERRAIN_HEIGHT_SCALE)
}

fn cell_depth(tile: TerrainTileSample, has_hydrology: bool) -> f32 {
    if has_hydrology {
        return tile.water_depth.max(0.0);
    }
    match tile.kind {
        TerrainKind::DeepWater => 0.045,
        TerrainKind::ShallowWater => 0.016,
        _ => 0.0,
    }
}

#[derive(Clone, Copy, Default)]
struct WaterVertex {
    point: Vec3,
    clearance: f32,
}

impl WaterVertex {
    fn new(ground: Vec3, level: f32) -> Self {
        Self {
            point: Vec3::new(ground.x, level, ground.z),
            clearance: level - ground.y - MIN_CLEARANCE,
        }
    }
}

struct SurfaceMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    shallow: Vec3,
    deep: Vec3,
}

impl SurfaceMesh {
    fn new(palette: ColorPaletteMode) -> Self {
        let tint = |rgb| {
            Vec3::from_array(srgb_to_linear_rgb(
                apply_palette_rgb(rgb, palette).to_array(),
            ))
        };
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            shallow: tint(Vec3::new(0.24, 0.42, 0.38)),
            deep: tint(Vec3::new(0.15, 0.31, 0.36)),
        }
    }

    fn clip_triangle(&mut self, triangle: [WaterVertex; 3]) {
        let mut clipped = [WaterVertex::default(); 4];
        let mut count = 0;
        let mut previous = triangle[2];
        for current in triangle {
            if (previous.clearance > 0.0) != (current.clearance > 0.0) {
                let t = previous.clearance / (previous.clearance - current.clearance);
                clipped[count] = WaterVertex {
                    point: previous.point.lerp(current.point, t),
                    clearance: 0.0,
                };
                count += 1;
            }
            if current.clearance > 0.0 {
                clipped[count] = current;
                count += 1;
            }
            previous = current;
        }

        for i in 1..count.saturating_sub(1) {
            let [a, b, c] = [clipped[0], clipped[i], clipped[i + 1]];
            let normal = (b.point - a.point).cross(c.point - a.point);
            let Some(upward) = normal.try_normalize() else {
                continue;
            };
            let (vertices, normal) = if upward.y >= 0.0 {
                ([a, b, c], upward)
            } else {
                ([a, c, b], -upward)
            };
            for vertex in vertices {
                let alpha = 0.88 * smoothstep(0.0, 4.0, vertex.clearance);
                let tint = self
                    .shallow
                    .lerp(self.deep, smoothstep(1.0, 19.0, vertex.clearance));
                self.positions.push(vertex.point.to_array());
                self.normals.push(normal.to_array());
                self.colors.push(tint.extend(alpha).to_array());
            }
        }
    }

    fn finish(self) -> Option<Mesh> {
        if self.positions.is_empty() {
            return None;
        }
        Some(
            Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors),
        )
    }
}

pub(super) fn build_mesh(
    terrain: &TerrainHeightSnapshot,
    size: Vec2,
    palette: ColorPaletteMode,
    cover: Option<&terrain_cover::Cover>,
) -> Option<Mesh> {
    let sea_level = generated_level(terrain);
    let mut mesh = SurfaceMesh::new(palette);
    let half = size * 0.5;
    let subdivisions = TERRAIN_SUBDIVISIONS;
    let vertex = |grid: UVec2| {
        let point = grid.as_vec2() / subdivisions as f32 * terrain.cell_size as f32;
        Vec3::new(
            point.x - half.x,
            terrain_render_vertex_height(terrain, grid.x, grid.y, TERRAIN_HEIGHT_SCALE),
            half.y - point.y,
        )
    };

    for y in 0..terrain.dims.y {
        for x in 0..terrain.dims.x {
            let tiles = [
                terrain.sample_tile(x, y),
                terrain.sample_tile(x + 1, y),
                terrain.sample_tile(x, y + 1),
                terrain.sample_tile(x + 1, y + 1),
            ];
            let depths = tiles.map(|tile| cell_depth(tile, terrain.has_hydrology));
            let min_elevation = tiles
                .iter()
                .map(|tile| tile.elevation)
                .fold(f32::INFINITY, f32::min);
            let has_water = sea_level.map_or_else(
                || depths.iter().any(|&depth| depth > 0.0),
                |level| min_elevation * TERRAIN_HEIGHT_SCALE < level - MIN_CLEARANCE,
            );
            if !has_water {
                continue;
            }
            let heads =
                std::array::from_fn(|i| (tiles[i].elevation + depths[i]) * TERRAIN_HEIGHT_SCALE);
            let origin = UVec2::new(x, y) * subdivisions;
            let stride = subdivisions as usize + 1;
            let mut vertices = [WaterVertex::default(); (TERRAIN_SUBDIVISIONS as usize + 1).pow(2)];
            for v in 0..=subdivisions {
                for u in 0..=subdivisions {
                    let ground = vertex(origin + UVec2::new(u, v));
                    let level = sea_level.unwrap_or_else(|| {
                        let s = u as f32 / subdivisions as f32;
                        let t = v as f32 / subdivisions as f32;
                        if bilinear(depths, s, t) > 0.0 {
                            bilinear(heads, s, t)
                        } else {
                            ground.y
                        }
                    });
                    vertices[v as usize * stride + u as usize] = WaterVertex::new(ground, level);
                }
            }
            for v in 0..subdivisions as usize {
                for u in 0..subdivisions as usize {
                    let i = v * stride + u;
                    let [a, b, c, d] = [i, i + 1, i + stride, i + stride + 1].map(|i| vertices[i]);
                    mesh.clip_triangle([a, b, c]);
                    mesh.clip_triangle([b, d, c]);
                }
            }
        }
    }
    if let (Some(level), Some(cover)) = (sea_level, cover) {
        cover.for_each_landscape_triangle(|triangle| {
            mesh.clip_triangle(triangle.map(|point| {
                WaterVertex::new(
                    Vec3::new(point.x - half.x, point.y, half.y - point.z),
                    level,
                )
            }));
        });
    }
    mesh.finish()
}

fn bilinear([a, b, c, d]: [f32; 4], s: f32, t: f32) -> f32 {
    (a * (1.0 - s) + b * s) * (1.0 - t) + (c * (1.0 - s) + d * s) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::{TerrainLayer, TerrainTile};

    const FIELD_SIZE: Vec2 = Vec2::splat(100.0);

    fn terrain(depths: Option<&[f32]>) -> TerrainHeightSnapshot {
        let tile = TerrainTile {
            kind: TerrainKind::DeepWater,
            elevation: 0.17,
            moisture: 0.4,
            accent: 0.0,
            fertility_bias: 0.0,
            temperature_bias: 0.0,
            palette_index: 0,
        };
        let bank = TerrainTile {
            kind: TerrainKind::Grass,
            elevation: 0.53,
            ..tile
        };
        let layer = TerrainLayer::from_tiles(2, 2, 50, vec![tile, bank, tile, bank]).unwrap();
        TerrainHeightSnapshot::new(&layer, depths, visual::DAYLIGHT_STATIC).unwrap()
    }

    fn positions(mesh: &Mesh) -> &[[f32; 3]] {
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("water mesh has no positions");
        };
        positions
    }

    #[test]
    fn generated_water_is_level_and_stops_at_the_rendered_bank() {
        let terrain = terrain(None);
        let mesh = build_mesh(&terrain, FIELD_SIZE, ColorPaletteMode::Natural, None).unwrap();
        let positions = positions(&mesh);
        let level = GENERATED_WATERLINE * TERRAIN_HEIGHT_SCALE;
        for &[x, y, z] in positions {
            assert!((y - level).abs() < 0.001);
            let ground = sample_height_world(
                &terrain,
                Vec2::new(x + FIELD_SIZE.x * 0.5, FIELD_SIZE.y * 0.5 - z),
                TERRAIN_HEIGHT_SCALE,
            );
            assert!(y - ground >= MIN_CLEARANCE - 0.001);
            assert!(x < 0.0, "surface crossed the dry bank");
        }
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("water mesh has no colors");
        };
        assert!(colors.iter().any(|color| color[3] == 0.0));
        assert!(colors.iter().any(|color| color[3] > 0.8));
    }

    #[test]
    fn explicit_depth_controls_the_surface_even_on_classified_water() {
        let flooded = terrain(Some(&[0.07, 0.0, 0.07, 0.0]));
        let mesh = build_mesh(&flooded, FIELD_SIZE, ColorPaletteMode::Natural, None).unwrap();
        let level = (0.17 + 0.07) * TERRAIN_HEIGHT_SCALE;
        let positions = positions(&mesh);
        assert!(positions.iter().any(|point| point[0] == -50.0));
        for &[_, y, _] in positions.iter().filter(|point| point[0] == -50.0) {
            assert!((y - level).abs() < 0.001);
        }
        let dry = terrain(Some(&[0.0; 4]));
        assert!(build_mesh(&dry, FIELD_SIZE, ColorPaletteMode::Natural, None).is_none());
    }

    #[test]
    fn ordinary_snapshot_updates_keep_water_geometry_but_draining_removes_it() {
        let mut snapshot = super::terrain_tests::sample_world_snapshot();
        snapshot.terrain_height = terrain(Some(&[0.07, 0.0, 0.07, 0.0]));
        snapshot.world_size = FIELD_SIZE;
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<AccessibilityState>()
            .insert_resource(SnapshotState {
                latest: Some(snapshot),
                ..default()
            });
        install(&mut app);
        app.update();
        let original = app.world().resource::<WaterSurface>().geometry.clone();
        let (entity, mesh) = original.as_ref().unwrap();
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.revision += 1;
            snapshot.terrain_height.daylight = 0.0;
        }
        app.update();
        assert_eq!(app.world().resource::<WaterSurface>().geometry, original);
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.revision += 1;
            snapshot.terrain_height.water_depth.fill(0.0);
        }
        app.update();
        assert!(app.world().resource::<WaterSurface>().geometry.is_none());
        assert!(app.world().get_entity(*entity).is_err());
        assert!(!app.world().resource::<Assets<Mesh>>().contains(mesh));
    }
}
