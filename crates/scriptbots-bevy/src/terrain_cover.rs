//! Decorative ground cover on the same triangles used for creature contact.

use super::*;

const CHUNK_SIDE: u32 = 16;
const SCATTER_PER_CELL: u32 = 6;
// Keep the graded bank and near meadow, then sample mountain slopes closely
// enough that the perimeter strips do not show as long radial faces.
const LANDSCAPE_RINGS: [f32; 41] = [
    0.0, 16.0, 38.0, 68.0, 108.0, 160.0, 228.0, 310.0, 410.0, 528.0, 660.0, 810.0, 970.0, 1110.0,
    1250.0, 1390.0, 1530.0, 1670.0, 1810.0, 1950.0, 2090.0, 2230.0, 2370.0, 2510.0, 2650.0, 2800.0,
    2960.0, 3130.0, 3310.0, 3500.0, 3700.0, 3910.0, 4130.0, 4360.0, 4600.0, 4860.0, 5140.0, 5440.0,
    5780.0, 6190.0, 6760.0,
];

pub(super) fn install(app: &mut App) {
    app.init_resource::<Cover>().add_systems(
        Update,
        sync.after(lab_workflows::update)
            .before(sync_world)
            .before(sync_far_terrain_color)
            .before(apply_tier_to_terrain_detail),
    );
}

#[derive(Default, Resource)]
pub(super) struct Cover {
    input: Option<CoverInput>,
    revision: Option<u64>,
    chunks: HashMap<UVec2, (Entity, Handle<Mesh>)>,
    material: Option<Handle<StandardMaterial>>,
    landscape: Option<Landscape>,
    landscape_cover: Option<(Entity, Handle<Mesh>)>,
}

struct Landscape {
    entity: Entity,
    mesh: Handle<Mesh>,
    material: Handle<TerrainMaterial>,
    surface: LandscapeSurface,
}

impl Cover {
    pub(super) fn landscape_material(&self) -> Option<&Handle<TerrainMaterial>> {
        self.landscape.as_ref().map(|landscape| &landscape.material)
    }

    pub(super) fn outside_height(&self, world_position: Vec2) -> Option<f32> {
        self.landscape.as_ref()?.surface.height(world_position)
    }

    pub(super) fn landscape_mesh_id(&self) -> Option<AssetId<Mesh>> {
        self.landscape.as_ref().map(|landscape| landscape.mesh.id())
    }

    pub(super) fn for_each_exterior_triangle(
        &self,
        min: Vec2,
        max: Vec2,
        visit: impl FnMut([Vec3; 3]),
    ) {
        if let Some(landscape) = &self.landscape {
            landscape.surface.for_each_triangle(min, max, visit);
        }
    }

    pub(super) fn for_each_landscape_triangle(&self, visit: impl FnMut([Vec3; 3])) {
        if let Some(landscape) = &self.landscape {
            let reach = Vec2::splat(LANDSCAPE_RINGS[LANDSCAPE_RINGS.len() - 1]);
            landscape
                .surface
                .for_each_triangle(-reach, landscape.surface.extent + reach, visit);
        }
    }

    fn remove_assets(
        &mut self,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        for (_, mesh) in self.chunks.values() {
            meshes.remove(mesh);
        }
        if let Some((_, mesh)) = self.landscape_cover.take() {
            meshes.remove(&mesh);
        }
        if let Some(material) = self.material.take() {
            materials.remove(&material);
        }
    }

    fn material(&mut self, materials: &mut Assets<StandardMaterial>) -> Handle<StandardMaterial> {
        self.material
            .get_or_insert_with(|| {
                materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    perceptual_roughness: 0.97,
                    reflectance: 0.14,
                    cull_mode: None,
                    ..default()
                })
            })
            .clone()
    }
}

pub(super) fn reset(world: &mut World) {
    if let Some(mut cover) = world.remove_resource::<Cover>() {
        world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            cover.remove_assets(
                &mut meshes,
                &mut world.resource_mut::<Assets<StandardMaterial>>(),
            );
            if let Some(landscape) = cover.landscape {
                meshes.remove(&landscape.mesh);
                world
                    .resource_mut::<Assets<TerrainMaterial>>()
                    .remove(&landscape.material);
            }
        });
        world.init_resource::<Cover>();
    }
}

struct CoverInput {
    seed: u64,
    size: Vec2,
    palette: ColorPaletteMode,
    terrain: TerrainHeightSnapshot,
}

impl CoverInput {
    fn same_landscape(&self, snapshot: &WorldSnapshot, palette: ColorPaletteMode) -> bool {
        let a = &self.terrain;
        let b = &snapshot.terrain_height;
        self.seed == snapshot.world_seed.unwrap_or_default()
            && self.size == snapshot.world_size
            && self.palette == palette
            && a.dims == b.dims
            && a.cell_size == b.cell_size
            && a.elevation == b.elevation
            && a.moisture == b.moisture
            && a.kinds == b.kinds
    }

    fn same_flood_mask(&self, terrain: &TerrainHeightSnapshot) -> bool {
        self.terrain
            .water_depth
            .iter()
            .map(|&d| flooded(d))
            .eq(terrain.water_depth.iter().map(|&d| flooded(d)))
    }

    fn chunk_flood_changed(
        &self,
        terrain: &TerrainHeightSnapshot,
        origin: UVec2,
        end: UVec2,
    ) -> bool {
        (origin.y..end.y).any(|y| {
            (origin.x..end.x).any(|x| {
                let index = y as usize * terrain.dims.x as usize + x as usize;
                flooded(self.terrain.water_depth[index]) != flooded(terrain.water_depth[index])
            })
        })
    }
}

fn flooded(depth: f32) -> bool {
    !depth.is_finite() || depth > 0.0
}

pub(super) fn browser_meshes(snapshot: &WorldSnapshot) -> Option<(Mesh, Vec<Mesh>, Cover)> {
    let input = CoverInput {
        seed: snapshot.world_seed.unwrap_or_default(),
        size: snapshot.world_size,
        palette: ColorPaletteMode::Natural,
        terrain: snapshot.terrain_height.clone(),
    };
    let (mesh, grass, surface) = surrounding_landscape(&input, true)?;
    let mut foliage: Vec<_> = grass.into_iter().collect();
    let dims = input.terrain.dims;
    for y in (0..dims.y).step_by(CHUNK_SIDE as usize) {
        for x in (0..dims.x).step_by(CHUNK_SIDE as usize) {
            let origin = UVec2::new(x, y);
            let end = (origin + UVec2::splat(CHUNK_SIDE)).min(dims);
            foliage.extend(build_chunk(&input, origin, end));
        }
    }
    let cover = Cover {
        landscape: Some(Landscape {
            entity: Entity::PLACEHOLDER,
            mesh: Handle::default(),
            material: Handle::default(),
            surface,
        }),
        ..default()
    };
    Some((mesh, foliage, cover))
}

fn sync(
    mut commands: Commands,
    mut cover: ResMut<Cover>,
    snapshots: Res<SnapshotState>,
    accessibility: Res<AccessibilityState>,
    (mut meshes, mut materials): (ResMut<Assets<Mesh>>, ResMut<Assets<StandardMaterial>>),
    mut landscape_materials: ResMut<Assets<TerrainMaterial>>,
    mut skip_landscape_cover: Local<Option<bool>>,
) {
    let Some(snapshot) = &snapshots.latest else {
        return;
    };
    let palette = accessibility.palette();
    if cover.revision == Some(snapshot.revision)
        && cover
            .input
            .as_ref()
            .is_some_and(|input| input.palette == palette)
    {
        return;
    }
    let same_landscape = cover
        .input
        .as_ref()
        .is_some_and(|input| input.same_landscape(snapshot, palette));
    if same_landscape
        && cover
            .input
            .as_ref()
            .is_some_and(|input| input.same_flood_mask(&snapshot.terrain_height))
    {
        cover.revision = Some(snapshot.revision);
        return;
    }
    let input = CoverInput {
        seed: snapshot.world_seed.unwrap_or_default(),
        size: snapshot.world_size,
        palette,
        terrain: snapshot.terrain_height.clone(),
    };
    // Flood-driven ground-cover changes should never resubmit the whole vista.
    if !same_landscape {
        for (_, (entity, mesh)) in cover.chunks.drain() {
            commands.entity(entity).despawn();
            meshes.remove(&mesh);
        }
        if let Some(landscape) = cover.landscape.take() {
            commands.entity(landscape.entity).despawn();
            meshes.remove(&landscape.mesh);
            landscape_materials.remove(&landscape.material);
        }
        if let Some((entity, mesh)) = cover.landscape_cover.take() {
            commands.entity(entity).despawn();
            meshes.remove(&mesh);
        }
        let skip = *skip_landscape_cover.get_or_insert_with(|| {
            let skip = diagnostics_enabled()
                && env::var("SB_DIAGNOSTICS_SKIP_PERIMETER_GRASS").as_deref() == Ok("1");
            if skip {
                info!("Perimeter grass disabled for frame-pacing comparison");
            }
            skip
        });
        if let Some((mesh, decoration, surface)) = surrounding_landscape(&input, !skip) {
            let material = landscape_materials.add(TerrainMaterial {
                base: StandardMaterial {
                    perceptual_roughness: 0.73,
                    reflectance: 0.045,
                    emissive: LinearRgba::rgb(0.032, 0.052, 0.043),
                    ..default()
                },
                extension: TerrainBlend::default(),
            });
            let mesh = meshes.add(mesh);
            let entity = commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    bevy::light::NotShadowCaster,
                ))
                .id();
            cover.landscape = Some(Landscape {
                entity,
                mesh,
                material,
                surface,
            });
            if let Some(decoration) = decoration {
                let mesh = meshes.add(decoration);
                let entity = commands
                    .spawn((
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(cover.material(&mut materials)),
                        bevy::light::NotShadowCaster,
                    ))
                    .id();
                cover.landscape_cover = Some((entity, mesh));
            }
        }
    }
    let dims = input.terrain.dims;
    for y in (0..dims.y).step_by(CHUNK_SIDE as usize) {
        for x in (0..dims.x).step_by(CHUNK_SIDE as usize) {
            let origin = UVec2::new(x, y);
            let end = (origin + UVec2::splat(CHUNK_SIDE)).min(dims);
            if same_landscape
                && cover
                    .input
                    .as_ref()
                    .is_some_and(|old| !old.chunk_flood_changed(&input.terrain, origin, end))
            {
                continue;
            }
            let previous = cover.chunks.get(&origin).cloned();
            match (build_chunk(&input, origin, end), previous) {
                (Some(mesh), Some((entity, handle))) => {
                    // Keep the material pipeline and visibility identity while
                    // a wet cell changes just this patch of the meadow.
                    if let Some(aabb) = bevy::camera::primitives::MeshAabb::compute_aabb(&mesh) {
                        commands.entity(entity).insert(aabb);
                    }
                    if let Some(asset) = meshes.get_mut(&handle) {
                        *asset = mesh;
                    } else {
                        let handle = meshes.add(mesh);
                        commands.entity(entity).insert(Mesh3d(handle.clone()));
                        cover.chunks.insert(origin, (entity, handle));
                    }
                }
                (Some(mesh), None) => {
                    let mesh = meshes.add(mesh);
                    let entity = commands
                        .spawn((
                            Mesh3d(mesh.clone()),
                            MeshMaterial3d(cover.material(&mut materials)),
                            bevy::light::NotShadowCaster,
                        ))
                        .id();
                    cover.chunks.insert(origin, (entity, mesh));
                }
                (None, Some((entity, mesh))) => {
                    commands.entity(entity).despawn();
                    meshes.remove(&mesh);
                    cover.chunks.remove(&origin);
                }
                (None, None) => {}
            }
        }
    }
    cover.input = Some(input);
    cover.revision = Some(snapshot.revision);
}

fn random(seed: u64, x: u32, y: u32) -> f32 {
    groundcover_study_random(
        seed ^ u64::from(x).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(y).wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

fn patch(seed: u64, point: Vec2) -> f32 {
    let cell = point.floor().as_uvec2();
    let f = point.fract();
    let t = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let sample = |x, y| random(seed, cell.x + x, cell.y + y);
    let a = sample(0, 0) + (sample(1, 0) - sample(0, 0)) * t.x;
    let b = sample(0, 1) + (sample(1, 1) - sample(0, 1)) * t.x;
    a + (b - a) * t.y
}

fn hillside_height(seed: u64, point: Vec2) -> f32 {
    let warp = Vec2::new(
        patch(seed ^ 0x51a6, point / 1740.0),
        patch(seed ^ 0x8be7, point / 2050.0),
    ) - Vec2::splat(0.5);
    let warped = point + warp * 610.0;
    let broad = patch(seed ^ 0xac7b, warped / 2120.0);
    // Longer folds cut across the perimeter spokes. Their amplitude follows
    // the mountain mass so foothills retain broad grassy slopes.
    let fold = Vec2::new(warped.x + warped.y * 0.43, warped.y + warped.x * 0.31);
    let hills = patch(seed ^ 0x5466, fold / Vec2::new(1300.0, 770.0));
    let ridge = 1.0 - (patch(seed ^ 0xbf23, fold / Vec2::new(990.0, 515.0)) * 2.0 - 1.0).abs();
    let ravine = (1.0 - (patch(seed ^ 0x5d41, fold / Vec2::new(1220.0, 790.0)) - 0.5).abs() * 6.0)
        .max(0.0)
        .powi(2);
    36.0 + broad.powi(3) * 860.0 + hills * 145.0 + ridge.powi(2) * broad * 105.0
        - ravine * (18.0 + broad * 64.0)
}

pub(super) fn smoothstep(start: f32, end: f32, value: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn grass_stand(seed: u64, root: Vec2, cell: f32) -> f32 {
    // Use the same world-space lattice for both meshes. The offset covers
    // the negative coordinates of the outer meadow.
    let point = (root + Vec2::splat(1100.0)) / cell;
    let broad = patch(seed ^ 0xc610, point / 6.2);
    let fine = patch(seed ^ 0xa918, point / 1.8);
    smoothstep(0.30, 0.75, broad.mul_add(0.72, fine * 0.28))
}

struct LandscapeSurface {
    positions: Vec<[f32; 3]>,
    edge: UVec2,
    extent: Vec2,
    world_center: Vec2,
}

impl LandscapeSurface {
    /// Visit triangles in the concentric strips that can overlap a footprint.
    /// Columns are derived from the same radial projection as the height query.
    fn for_each_triangle(&self, min: Vec2, max: Vec2, mut visit: impl FnMut([Vec3; 3])) {
        let half = self.extent * 0.5;
        let min = min - half;
        let max = max - half;
        let width = 2 * self.edge.element_sum() as usize;
        let x = self.edge.x as usize;
        let y = self.edge.y as usize;
        for (axis, positive, first_column, reversed) in [
            (1, false, 0, false),
            (0, true, x, false),
            (1, true, x + y, true),
            (0, false, 2 * x + y, true),
        ] {
            let (near, far) = if positive {
                (min[axis] - half[axis], max[axis] - half[axis])
            } else {
                (-max[axis] - half[axis], -min[axis] - half[axis])
            };
            if far <= 0.0 {
                continue;
            }
            let tangent = 1 - axis;
            let count = self.edge[tangent] as f32;
            let project = |value: f32, distance: f32| {
                let projected = (value / (half[tangent] + distance)).clamp(-1.0, 1.0);
                (1.0 + if reversed { -projected } else { projected }) * 0.5 * count
            };
            for (layer, pair) in LANDSCAPE_RINGS.windows(2).enumerate() {
                let inner = pair[0].max(near);
                let outer = pair[1].min(far);
                if inner > outer {
                    continue;
                }
                let columns = [
                    project(min[tangent], inner),
                    project(min[tangent], outer),
                    project(max[tangent], inner),
                    project(max[tangent], outer),
                ];
                let start = columns.iter().copied().fold(count, f32::min).floor() as usize;
                let end = columns.iter().copied().fold(0.0, f32::max).ceil() as usize;
                for column in first_column + start..first_column + end {
                    let next = (column + 1) % width;
                    let inner = layer * width;
                    let [a, b, c, d] = [
                        inner + column,
                        inner + column + width,
                        inner + next,
                        inner + next + width,
                    ]
                    .map(|index| {
                        let [x, y, z] = self.positions[index];
                        Vec3::new(x + self.world_center.x, y, self.world_center.y - z)
                    });
                    visit([a, b, c]);
                    visit([c, b, d]);
                }
            }
        }
    }

    fn height(&self, world_position: Vec2) -> Option<f32> {
        let half = self.extent * 0.5;
        let relative = world_position - half;
        let excess = relative.abs() - half;
        let distance = excess.max_element();
        if !distance.is_finite()
            || distance < 0.0
            || distance > LANDSCAPE_RINGS[LANDSCAPE_RINGS.len() - 1]
        {
            return None;
        }
        // The four trapezoidal fans share the same perimeter order as the mesh:
        // top, right, bottom, left. Project onto the inner rectangle to find
        // the column between the same two spokes, even at a corner.
        let grid = ((relative / (half + distance) + 1.0) * 0.5).clamp(Vec2::ZERO, Vec2::ONE)
            * self.edge.as_vec2();
        let (x, y) = (self.edge.x as f32, self.edge.y as f32);
        let column = if excess.x >= excess.y {
            if relative.x >= 0.0 {
                x + grid.y
            } else {
                2.0 * (x + y) - grid.y
            }
        } else if relative.y >= 0.0 {
            2.0 * x + y - grid.x
        } else {
            grid.x
        };
        let width = 2 * self.edge.element_sum() as usize;
        let layer = (LANDSCAPE_RINGS.partition_point(|&ring| ring <= distance) - 1)
            .min(LANDSCAPE_RINGS.len() - 2);
        let index = column.floor() as usize % width;
        let inner = layer * width + index;
        let next = layer * width + (index + 1) % width;
        let point = Vec2::new(
            world_position.x - self.world_center.x,
            self.world_center.y - world_position.y,
        );
        let [a, b, c, d] =
            [inner, inner + width, next, next + width].map(|i| Vec3::from_array(self.positions[i]));
        let interpolate = |a: Vec3, b: Vec3, c: Vec3| {
            let u = Vec2::new(b.x - a.x, b.z - a.z);
            let v = Vec2::new(c.x - a.x, c.z - a.z);
            let offset = point - Vec2::new(a.x, a.z);
            let area = u.perp_dot(v);
            let s = offset.perp_dot(v) / area;
            let t = u.perp_dot(offset) / area;
            (a.y + (b.y - a.y) * s + (c.y - a.y) * t, s + t)
        };
        let (height, weights) = interpolate(a, b, c);
        Some(if weights <= 1.0 {
            height
        } else {
            interpolate(d, c, b).0
        })
    }
}

/// Concentric terrain strips. The inner perimeter has one vertex for each
/// simulation-edge vertex, so this can meet the heightfield without overlap.
fn surrounding_landscape(
    input: &CoverInput,
    grass: bool,
) -> Option<(Mesh, Option<Mesh>, LandscapeSurface)> {
    let terrain = &input.terrain;
    if terrain.dims.min_element() < 2 || terrain.cell_size == 0 {
        return None;
    }
    let subdivisions = TERRAIN_SUBDIVISIONS;
    let edge = terrain.dims * subdivisions;
    let step = terrain.cell_size as f32 / subdivisions as f32;
    let extent = edge.as_vec2() * step;
    let center = extent * 0.5;
    let world_center = input.size * 0.5;
    let perimeter = (0..edge.x)
        .map(|x| UVec2::new(x, 0))
        .chain((0..edge.y).map(|y| UVec2::new(edge.x, y)))
        .chain((1..=edge.x).rev().map(|x| UVec2::new(x, edge.y)))
        .chain((1..=edge.y).rev().map(|y| UVec2::new(0, y)));
    let boundary: Vec<_> = perimeter
        .map(|vertex| {
            let height =
                terrain_render_vertex_height(terrain, vertex.x, vertex.y, TERRAIN_HEIGHT_SCALE);
            let tile = vertex / subdivisions;
            let local = vertex % subdivisions;
            let appearance = TerrainAppearanceGrid::new(
                terrain,
                TerrainChunkBounds {
                    origin: tile,
                    size: UVec2::ZERO,
                },
                input.palette,
            );
            let (color, weights) = appearance.at(local.x, local.y);
            let normal = terrain_vertex_normal(terrain, vertex, TERRAIN_HEIGHT_SCALE);
            (
                vertex.as_vec2() * step - center,
                height,
                Vec4::from_array(color),
                Vec2::from_array(weights),
                normal.to_array(),
            )
        })
        .collect();
    // Preserve the contour at the seam and shed its small-scale variation
    // before the wider interpolation into the hills.
    let count = boundary.len();
    let radius = (180.0 / step).round().clamp(2.0, 48.0) as isize;
    let averaged_edge: Vec<_> = (0..count)
        .map(|i| {
            let mut sum = 0.0;
            let mut color = Vec4::ZERO;
            let mut material = Vec2::ZERO;
            let mut weight_sum = 0.0;
            for offset in -radius..=radius {
                let neighbor = (i as isize + offset).rem_euclid(count as isize) as usize;
                let weight = (radius + 1 - offset.abs()) as f32;
                let (_, height, tint, biome, _) = boundary[neighbor];
                sum += height * weight;
                color += tint * weight;
                material += biome * weight;
                weight_sum += weight;
            }
            (sum / weight_sum, color / weight_sum, material / weight_sum)
        })
        .collect();
    let mut positions = Vec::with_capacity(count * LANDSCAPE_RINGS.len());
    for distance in LANDSCAPE_RINGS {
        let local_relief = 1.0 - smoothstep(16.0, 210.0, distance);
        let reflection = smoothstep(24.0, 175.0, distance);
        for (&(edge_point, edge_height, _, _, edge_normal), &(averaged, _, _)) in
            boundary.iter().zip(&averaged_edge)
        {
            let offset = edge_point * (Vec2::splat(distance) / center);
            let point = edge_point + center + offset;
            // Shift into the positive lattice range used by the patch sampler.
            let p = point + Vec2::splat(8000.0);
            let foothill_width = 420.0 + 1180.0 * patch(input.seed ^ 0x7348, p / 830.0);
            let blend = smoothstep(38.0, foothill_width, distance);
            let mut base_height = averaged;
            if local_relief > 0.0 {
                // Continue the derivative at the actual seam. Further out,
                // echo adjacent field relief before letting the valley widen.
                let [nx, ny, nz] = edge_normal;
                let grade = (Vec2::new(-nx, nz) / ny).clamp_length_max(0.48);
                let tangent = edge_height + grade.dot(offset);
                let clamped = point.clamp(Vec2::ZERO, extent);
                let reflected = (clamped * 2.0 - point).clamp(Vec2::ZERO, extent);
                let reflected_height =
                    sample_height_world(terrain, reflected, TERRAIN_HEIGHT_SCALE);
                let bank = tangent + (reflected_height - tangent) * reflection;
                base_height = averaged + (bank - averaged) * local_relief;
            }
            let hillside = hillside_height(input.seed, p);
            let height = base_height + (hillside - base_height) * blend;
            positions.push([point.x - world_center.x, height, world_center.y - point.y]);
        }
    }
    let width = count as u32;
    let mut indices = Vec::with_capacity((LANDSCAPE_RINGS.len() - 1) * count * 6);
    for layer in 0..LANDSCAPE_RINGS.len() as u32 - 1 {
        for i in 0..width {
            let inner = layer * width + i;
            let next = layer * width + (i + 1) % width;
            indices.extend([
                inner,
                inner + width,
                next,
                next,
                inner + width,
                next + width,
            ]);
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions.clone());
    mesh.insert_indices(Indices::U32(indices));
    mesh.compute_smooth_normals();
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    else {
        return None;
    };
    for (normal, &(_, _, _, _, edge_normal)) in normals.iter_mut().zip(&boundary) {
        *normal = edge_normal;
    }
    let mut colors = Vec::with_capacity(positions.len());
    let mut uvs = Vec::with_capacity(positions.len());
    let mut blend_weights = Vec::with_capacity(positions.len());
    for ((ring, normals), distance) in positions
        .chunks_exact(count)
        .zip(normals.chunks_exact(count))
        .zip(LANDSCAPE_RINGS)
    {
        let edge_blend = smoothstep(0.0, 105.0, distance);
        for (
            ((&[x, height, z], &[nx, ny, nz]), &(_, _, edge_color, edge_material, _)),
            &(_, broad_color, broad_material),
        ) in ring.iter().zip(normals).zip(&boundary).zip(&averaged_edge)
        {
            let edge_color = edge_color.lerp(broad_color, edge_blend);
            let edge_material = edge_material.lerp(broad_material, edge_blend);
            let point = Vec2::new(x + world_center.x, world_center.y - z);
            let p = point + Vec2::splat(8000.0);
            // Place scree where the rendered surface is actually steep.
            let rise = Vec2::new(nx, nz).length() / ny.max(0.05);
            let moisture = 0.70 * patch(input.seed ^ 0x4e75, p / 545.0)
                + 0.30 * patch(input.seed ^ 0x2dab, p / 150.0);
            let exposed = (0.85 * rise + 0.54 * (height / 640.0) + 0.32 * (1.0 - moisture) - 0.28)
                .clamp(0.0, 1.0);
            let scree = exposed * exposed * (3.0 - 2.0 * exposed);
            let meadow = Vec3::new(0.50, 0.48, 0.30).lerp(Vec3::new(0.26, 0.39, 0.24), moisture);
            let rock = Vec3::new(0.40, 0.43, 0.43).lerp(
                Vec3::new(0.61, 0.55, 0.44),
                patch(input.seed ^ 0x164d, p / 330.0),
            );
            let land = meadow.lerp(rock, scree);
            let rgb = apply_palette_rgb(land, input.palette);
            let linear = Vec3::from_array(srgb_to_linear_rgb(rgb.to_array())).extend(1.0);
            let material = Vec2::new(0.0, 1.0 - scree);
            let bank_width = moisture.mul_add(270.0, 145.0);
            let edge_weight = 1.0 - smoothstep(0.0, bank_width, distance);
            let water_weight = 1.0 - smoothstep(0.0, bank_width * 0.56, distance);
            let mut weights = material.lerp(edge_material, edge_weight);
            weights.x = edge_material.x * water_weight;
            // As the shallows become dry land, shift their material share
            // into the same mix of grass and rock as the local bank.
            weights.y += edge_material.x * (edge_weight - water_weight) * (1.0 - scree);
            let color_weight = edge_weight + (water_weight - edge_weight) * edge_material.x;
            colors.push(linear.lerp(edge_color, color_weight).to_array());
            blend_weights.push(weights.to_array());
            let tile = point / terrain.cell_size as f32;
            uvs.push([
                terrain_detail_uv(tile.x, terrain.dims.x),
                terrain_detail_uv(tile.y, terrain.dims.y),
            ]);
        }
    }
    let decoration = match mesh.indices() {
        Some(Indices::U32(indices)) if grass => {
            let cover_layers = LANDSCAPE_RINGS.partition_point(|&distance| distance <= 970.0) - 1;
            landscape_groundcover(
                input,
                extent,
                &positions,
                &blend_weights,
                &indices[..cover_layers * count * 6],
            )
        }
        _ => None,
    };
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, blend_weights);
    let surface = LandscapeSurface {
        positions,
        edge,
        extent,
        world_center,
    };
    Some((mesh, decoration, surface))
}

fn landscape_groundcover(
    input: &CoverInput,
    extent: Vec2,
    positions: &[[f32; 3]],
    biomes: &[[f32; 2]],
    indices: &[u32],
) -> Option<Mesh> {
    let mut geometry = Geometry::default();
    let cell = input.terrain.cell_size as f32;
    let center = input.size * 0.5;
    for (index, triangle) in indices.as_chunks::<3>().0.iter().enumerate() {
        let draw = |salt| {
            groundcover_study_random(input.seed ^ (index as u64).wrapping_mul(0xa076_1d64) ^ salt)
        };
        let [a, b, c] = std::array::from_fn(|i| Vec3::from_array(positions[triangle[i] as usize]));
        let normal = (b - a).cross(c - a);
        let area = normal.y * 0.5;
        if area <= 0.0 {
            continue;
        }
        let u = draw(0x1b).sqrt();
        let v = draw(0x29);
        let barycentric = [1.0 - u, u * (1.0 - v), u * v];
        let ground = a * barycentric[0] + b * barycentric[1] + c * barycentric[2];
        let root = Vec2::new(ground.x + center.x, center.y - ground.z);
        let distance = (-root).max(root - extent).max_element();
        let falloff = (1.0 - distance / 970.0).clamp(0.0, 1.0);
        let [wet, vegetation] = std::array::from_fn(|channel| {
            triangle
                .iter()
                .zip(barycentric)
                .map(|(&vertex, weight)| biomes[vertex as usize][channel] * weight)
                .sum::<f32>()
        });
        let stand = grass_stand(input.seed, root, cell);
        let density = (area / (cell * cell)) * stand.mul_add(3.05, 0.14);
        let probability = density * vegetation * (1.0 - wet) * falloff;
        if draw(0x8f) >= probability {
            continue;
        }
        let size = cell.min(65.0) * (0.105 + 0.155 * draw(0x48)) * (0.75 + 0.55 * stand);
        let surface = |point: Vec2, offset: f32| {
            let delta = point - root;
            Vec3::new(
                point.x - center.x,
                ground.y + offset - (normal.x * delta.x - normal.z * delta.y) / normal.y,
                center.y - point.y,
            )
        };
        geometry.tuft(surface, root, size, vegetation, input.palette, draw);
    }
    geometry.mesh()
}

fn build_chunk(input: &CoverInput, origin: UVec2, end: UVec2) -> Option<Mesh> {
    let mut geometry = Geometry::default();
    let cell = input.terrain.cell_size as f32;
    for y in origin.y..end.y {
        for x in origin.x..end.x {
            let tile = input.terrain.sample_tile(x, y);
            if matches!(
                tile.kind,
                TerrainKind::DeepWater | TerrainKind::ShallowWater
            ) || flooded(tile.water_depth)
            {
                continue;
            }
            let density = match tile.kind {
                TerrainKind::Grass | TerrainKind::Bloom => 0.53,
                TerrainKind::Sand => 0.24,
                _ => 0.39,
            };
            for index in 0..SCATTER_PER_CELL {
                let draw = |salt| {
                    random(
                        input.seed
                            ^ (u64::from(index + 1).wrapping_mul(0xd6e8_feb8_6659_fd93))
                            ^ salt,
                        x,
                        y,
                    )
                };
                let point = Vec2::new(
                    x as f32 + ((index % 3) as f32 + draw(0x31)) / 3.0,
                    y as f32 + ((index / 3) as f32 + draw(0x52)) / 2.0,
                );
                let root = point * cell;
                let stand = grass_stand(input.seed, root, cell);
                let coverage = density * stand.mul_add(1.52, 0.05);
                if draw(0x8f) >= coverage {
                    continue;
                }
                let size = cell.min(65.0) * (0.105 + 0.155 * draw(0x48)) * (0.75 + 0.55 * stand);
                // Rock biomes grow sparse tufts. Their outcrops are part of
                // the terrain mesh, so wheels can track the actual surface.
                if tile.kind == TerrainKind::Rock
                    && draw(0x77) < 0.30 + 0.42 * patch(input.seed ^ 0x6a1d, point / 2.2)
                {
                    continue;
                }
                let moisture = tile.moisture.clamp(0.0, 1.0);
                geometry.tuft(
                    |point, offset| input.surface(point, offset),
                    root,
                    size,
                    moisture,
                    input.palette,
                    draw,
                );
            }
        }
    }
    geometry.mesh()
}

impl CoverInput {
    fn surface(&self, point: Vec2, offset: f32) -> Vec3 {
        let point = point.clamp(Vec2::ZERO, self.size);
        let height = sample_height_world(&self.terrain, point, TERRAIN_HEIGHT_SCALE);
        Vec3::new(
            point.x - self.size.x * 0.5,
            height + offset,
            self.size.y * 0.5 - point.y,
        )
    }
}

#[derive(Default)]
struct Geometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Geometry {
    fn vertex(&mut self, point: Vec3, normal: Vec3, color: Vec3) {
        self.positions.push(point.to_array());
        self.normals.push(normal.to_array());
        let linear = Color::srgb(color.x, color.y, color.z).to_linear();
        self.colors
            .push([linear.red, linear.green, linear.blue, 1.0]);
    }

    fn tuft(
        &mut self,
        surface: impl Fn(Vec2, f32) -> Vec3,
        root: Vec2,
        size: f32,
        moisture: f32,
        palette: ColorPaletteMode,
        draw: impl Fn(u64) -> f32,
    ) {
        let heading = std::f32::consts::TAU * draw(0x20);
        let broad = smoothstep(0.44, 0.91, moisture.mul_add(0.74, 0.26 * draw(0x96)));
        let blade_count = 3 + (3.0 * draw(0x66)) as u64;
        let dry = Vec3::new(0.59, 0.50, 0.30);
        let fresh = Vec3::new(0.30, 0.43, 0.24);
        let base = dry.lerp(fresh, moisture);
        for blade in 0..blade_count {
            let azimuth = heading + blade as f32 * 2.4 + 0.75 * draw(0x400 + blade);
            let reach = size * (0.26 + 0.76 * draw(0x100 + blade)) * (0.68 + 0.55 * broad);
            let rise = size * (0.48 + 0.72 * draw(0x200 + blade));
            let half_width = size * (0.019 + 0.051 * broad) * (0.72 + 0.48 * draw(0x500 + blade));
            let color = base * (0.77 + 0.36 * draw(0x300 + blade));
            self.leaf(
                &surface,
                root,
                azimuth,
                Vec2::new(reach, rise),
                half_width,
                apply_palette_rgb(color, palette),
            );
        }
    }

    fn leaf(
        &mut self,
        surface: impl Fn(Vec2, f32) -> Vec3,
        root: Vec2,
        angle: f32,
        shape: Vec2,
        half_width: f32,
        color: Vec3,
    ) {
        let forward = Vec2::from_angle(angle);
        let across = forward.perp();
        let base = self.positions.len() as u32;
        let ground = surface(root, -0.10);
        for (reach, height, width, shade) in [
            (0.0, 0.0, 0.45, 0.70),
            (0.18, 0.54, 1.0, 0.91),
            (0.57, 0.93, 0.52, 1.0),
        ] {
            let point = root + forward * (reach * shape.x);
            for side in [-1.0, 1.0] {
                let edge = surface(point + across * (side * width * half_width), -0.10);
                let position = if height == 0.0 {
                    edge
                } else {
                    edge.with_y(edge.y.max(ground.y + height * shape.y))
                };
                let normal = Vec3::new(-forward.x, 1.4 + height, forward.y).normalize();
                self.vertex(position, normal, color * shade);
            }
        }
        let tip = surface(root + forward * shape.x, 0.0);
        self.vertex(
            tip.with_y(tip.y.max(ground.y + shape.y * 0.92)),
            Vec3::Y,
            color,
        );
        for triangle in [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [4, 5, 6]] {
            self.indices.extend(triangle.map(|i| base + i));
        }
    }

    fn mesh(self) -> Option<Mesh> {
        if self.positions.is_empty() {
            return None;
        }
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        mesh.insert_indices(Indices::U32(self.indices));
        Some(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_mesh::VertexAttributeValues;
    use scriptbots_core::{TerrainLayer, TerrainTile};

    fn hillside() -> CoverInput {
        hillside_size(UVec2::new(12, 8))
    }

    fn hillside_size(size: UVec2) -> CoverInput {
        let tiles = (0..size.x * size.y)
            .map(|index| TerrainTile {
                kind: TerrainKind::Grass,
                elevation: ((index % size.x) as f32 * 0.055 + (index / size.x) as f32 * 0.03)
                    .min(1.0),
                moisture: 0.64,
                accent: 0.0,
                fertility_bias: 0.0,
                temperature_bias: 0.0,
                palette_index: 0,
            })
            .collect();
        let terrain = TerrainLayer::from_tiles(size.x, size.y, 50, tiles).unwrap();
        CoverInput {
            seed: 42,
            size: size.as_vec2() * 50.0,
            palette: ColorPaletteMode::Natural,
            terrain: TerrainHeightSnapshot::new(&terrain, None, visual::DAYLIGHT_STATIC).unwrap(),
        }
    }

    #[test]
    fn landscape_perimeter_matches_the_rendered_heightfield_and_faces_up() {
        let input = hillside();
        let (mesh, decoration, _) = surrounding_landscape(&input, true).unwrap();
        let (without_grass, skipped, _) = surrounding_landscape(&input, false).unwrap();
        assert!(skipped.is_none());
        for attribute in [
            Mesh::ATTRIBUTE_POSITION,
            Mesh::ATTRIBUTE_COLOR,
            Mesh::ATTRIBUTE_NORMAL,
        ] {
            assert_eq!(
                mesh.attribute(attribute),
                without_grass.attribute(attribute)
            );
        }
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing landscape positions");
        };
        let Some(VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!("missing landscape normals");
        };
        let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("missing landscape colors");
        };
        let Some(VertexAttributeValues::Float32x2(uvs)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("missing landscape texture coordinates");
        };
        let Some(VertexAttributeValues::Float32x2(weights)) = mesh.attribute(Mesh::ATTRIBUTE_UV_1)
        else {
            panic!("missing landscape texture weights");
        };
        let half = input.size * 0.5;
        let inner_count = 2 * input.terrain.dims.element_sum() * TERRAIN_SUBDIVISIONS;
        let appearance = TerrainAppearanceGrid::new(
            &input.terrain,
            TerrainChunkBounds {
                origin: UVec2::ZERO,
                size: input.terrain.dims,
            },
            input.palette,
        );
        let mut sloped_join = false;
        for (index, &[x, height, z]) in positions[..inner_count as usize].iter().enumerate() {
            let world = Vec2::new(x + half.x, half.y - z);
            let ground = sample_height_world(&input.terrain, world, TERRAIN_HEIGHT_SCALE);
            assert!((height - ground).abs() < 0.001, "seam at {world:?}");
            let tile = world / input.terrain.cell_size as f32;
            let grid = (tile * TERRAIN_SUBDIVISIONS as f32).round().as_uvec2();
            let (color, weight) = appearance.at(grid.x, grid.y);
            assert!(Vec4::from_array(colors[index]).distance(Vec4::from_array(color)) < 1e-6);
            assert!(Vec2::from_array(weights[index]).distance(Vec2::from_array(weight)) < 1e-6);
            assert_eq!(
                normals[index],
                terrain_vertex_normal(&input.terrain, grid, TERRAIN_HEIGHT_SCALE).to_array()
            );
            let [nx, ny, nz] = normals[index];
            let next = positions[index + inner_count as usize];
            let expected_rise = -(nx * (next[0] - x) + nz * (next[2] - z)) / ny;
            sloped_join |= expected_rise.abs() > 0.5;
            assert!(
                (next[1] - height - expected_rise).abs() < 0.25,
                "first exterior strip lost the grade at {world:?}"
            );
            assert_eq!(
                uvs[index],
                [
                    terrain_detail_uv(tile.x, input.terrain.dims.x),
                    terrain_detail_uv(tile.y, input.terrain.dims.y),
                ]
            );
        }
        assert!(sloped_join, "fixture must exercise a sloped seam");
        assert!(normals.iter().all(|normal| normal[1] > 0.0));
        assert!(positions.iter().any(|position| position[1] > 200.0));
        let Some(VertexAttributeValues::Float32x3(leaves)) = decoration
            .as_ref()
            .and_then(|mesh| mesh.attribute(Mesh::ATTRIBUTE_POSITION))
        else {
            panic!("expected grass on the surrounding slopes");
        };
        // The first two vertices straddle the root of each seven-vertex leaf.
        for leaf in leaves.as_chunks::<7>().0 {
            let root = (Vec3::from_array(leaf[0]) + Vec3::from_array(leaf[1])) * 0.5;
            let distance = (Vec2::new(root.x, root.z).abs() - half).max_element();
            assert!((-0.001..970.0).contains(&distance));
        }
    }

    #[test]
    fn camera_sampler_matches_exterior_triangles_on_all_sides() {
        let input = hillside();
        let (mesh, _, surface) = surrounding_landscape(&input, false).unwrap();
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing landscape positions");
        };
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!("missing landscape triangles");
        };
        for triangle in indices.as_chunks::<3>().0 {
            let [a, b, c] =
                std::array::from_fn(|i| Vec3::from_array(positions[triangle[i] as usize]));
            let point = a * 0.19 + b * 0.32 + c * 0.49;
            let world = Vec2::new(point.x + input.size.x * 0.5, input.size.y * 0.5 - point.z);
            let height = surface.height(world).expect("point on a rendered triangle");
            assert!(
                (height - point.y).abs() < 0.01,
                "{world:?}: {height} != {}",
                point.y
            );
            let expected = [a, b, c]
                .map(|p| Vec3::new(p.x + input.size.x * 0.5, p.y, input.size.y * 0.5 - p.z));
            let mut found = false;
            surface.for_each_triangle(world - Vec2::ONE, world + Vec2::ONE, |candidate| {
                found |= candidate == expected;
            });
            assert!(
                found,
                "footprint lookup omitted a rendered triangle at {world:?}"
            );
        }
        assert_eq!(surface.height(input.size * 0.5), None);
        assert_eq!(surface.height(Vec2::splat(-10000.0)), None);
    }

    #[test]
    fn selection_ring_retains_area_and_clearance_across_the_perimeter() {
        let input = hillside();
        let (_, _, surface) = surrounding_landscape(&input, false).unwrap();
        let cover = Cover {
            landscape: Some(Landscape {
                entity: Entity::PLACEHOLDER,
                mesh: Handle::default(),
                material: Handle::default(),
                surface,
            }),
            ..default()
        };
        let template = creature_vertex_layout(selection_ring_mesh());
        let Some(VertexAttributeValues::Float32x3(positions)) =
            template.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing ring template");
        };
        let Some(Indices::U32(indices)) = template.indices() else {
            panic!("missing ring template indices");
        };
        let projected_area = |[a, b, c]: [Vec3; 3]| {
            let u = b - a;
            let v = c - a;
            (u.x * v.z - u.z * v.x).abs() * 0.5
        };
        let radius = 24.0;
        let expected_area = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|ids| projected_area(ids.map(|index| Vec3::from_array(positions[index as usize]))))
            .sum::<f32>()
            * radius
            * radius;
        for center in [
            Vec2::new(1.0, 1.0),
            Vec2::new(input.size.x - 1.0, 1.0),
            Vec2::new(1.0, input.size.y - 1.0),
            input.size - Vec2::ONE,
            Vec2::new(1.0, input.size.y * 0.5),
            Vec2::new(input.size.x - 1.0, input.size.y * 0.5),
            Vec2::new(input.size.x * 0.5, 1.0),
            Vec2::new(input.size.x * 0.5, input.size.y - 1.0),
        ] {
            let ring = selection_marker::project_ring(
                &template,
                &input.terrain,
                Some(&cover),
                center,
                radius,
            );
            let Some(VertexAttributeValues::Float32x3(positions)) =
                ring.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("missing projected ring positions");
            };
            let mut area = 0.0;
            for face in positions.as_chunks::<3>().0 {
                let [a, b, c] = face.map(Vec3::from_array);
                area += projected_area([a, b, c]);
                for point in [a, b, c, (a + b + c) / 3.0] {
                    let position = center + Vec2::new(point.x, -point.z);
                    let height = cover.outside_height(position).unwrap_or_else(|| {
                        sample_height_world(&input.terrain, position, TERRAIN_HEIGHT_SCALE)
                    });
                    let clearance = point.y - height;
                    assert!(
                        (clearance - selection_marker::GROUND_LIFT).abs() < 0.003,
                        "marker leaves the ground at {position:?}: {clearance}"
                    );
                }
            }
            assert!(
                (area - expected_area).abs() < expected_area * 0.0005,
                "ring clipped or overlapped at {center:?}: {area} vs {expected_area}"
            );
        }
    }

    #[test]
    fn displayed_wheels_meet_rendered_ground_across_the_perimeter() {
        let input = hillside();
        let mut snapshot = super::terrain_tests::sample_world_snapshot();
        snapshot.world_size = input.size;
        snapshot.world_seed = Some(input.seed);
        snapshot.terrain_height = input.terrain;
        snapshot.agent_radius = 10.0;
        let mut agent = super::terrain_tests::sample_agent_visual();
        agent.spike_length = 8.0;
        let footprint = agent_ground_footprint(&snapshot, &agent);
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .init_resource::<AccessibilityState>()
            .insert_resource(SnapshotState {
                latest: Some(snapshot.clone()),
                ..default()
            });
        install(&mut app);
        app.add_systems(Update, conform_agent_wheels.after(sync));
        let target = AgentPoseTarget {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            tick: snapshot.tick,
        };
        let root = app
            .world_mut()
            .spawn((
                Transform::default(),
                AgentDisplayPose {
                    translation: target.translation,
                    rotation: target.rotation,
                    previous_target: target,
                },
                footprint,
            ))
            .id();
        let wheels = [-1.0, 1.0].map(|side| {
            app.world_mut()
                .spawn((Transform::default(), WheelGroundContact { root, side }))
                .id()
        });
        app.update();

        // Pin a lip on one half of the vista and a drop on the other. Edit
        // both copies of the actual mesh positions while preserving the seam.
        app.world_mut()
            .resource_scope(|world, mut cover: Mut<Cover>| {
                let landscape = cover.landscape.as_mut().unwrap();
                let columns = 2 * landscape.surface.edge.element_sum() as usize;
                for (strip, points) in landscape
                    .surface
                    .positions
                    .chunks_exact_mut(columns)
                    .enumerate()
                {
                    let offset = LANDSCAPE_RINGS[strip].min(30.0) * 0.30;
                    for point in points {
                        point[1] += offset.copysign(point[0]);
                    }
                }
                world
                    .resource_mut::<Assets<Mesh>>()
                    .get_mut(&landscape.mesh)
                    .unwrap()
                    .insert_attribute(
                        Mesh::ATTRIBUTE_POSITION,
                        landscape.surface.positions.clone(),
                    );
            });

        let size = snapshot.world_size;
        let mut exterior_supported = [false; 8];
        let mut exterior_rises_above_clamp = false;
        let mut exterior_drops_below_clamp = false;
        for (index, position) in [
            Vec2::new(1.0, 87.0),
            Vec2::new(size.x - 1.0, 87.0),
            Vec2::new(143.0, 1.0),
            Vec2::new(143.0, size.y - 1.0),
            Vec2::ONE,
            Vec2::new(size.x - 1.0, 1.0),
            size - Vec2::ONE,
            Vec2::new(1.0, size.y - 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            for heading in [0.0, 0.9, 1.7, 3.1] {
                agent.position = position;
                agent.heading = heading;
                let cover = app.world().resource::<Cover>();
                let (translation, rotation) = agent_surface_pose(&snapshot, &agent, Some(cover));
                assert_eq!(translation.x, position.x - size.x * 0.5);
                assert_eq!(translation.z, size.y * 0.5 - position.y);
                let forward = rotation * Vec3::X;
                assert!(
                    Vec2::new(forward.x, -forward.z)
                        .normalize()
                        .distance(Vec2::new(heading.cos(), heading.sin()))
                        < 1e-5
                );
                let root_transform =
                    Transform::from_translation(translation).with_rotation(rotation);
                *app.world_mut().get_mut::<Transform>(root).unwrap() = root_transform;
                app.update();

                let cover = app.world().resource::<Cover>();
                for wheel in wheels {
                    let wheel = app.world().get::<Transform>(wheel).unwrap();
                    let tire = &ground_mesh_samples().wheel;
                    let points: Vec<_> = tire
                        .vertices
                        .iter()
                        .map(|&point| {
                            root_transform
                                .transform_point(wheel.translation + point * footprint.radius)
                        })
                        .collect();
                    let mut minimum = f32::INFINITY;
                    let mut exterior_minimum = f32::INFINITY;
                    for &[a, b, c] in &tire.faces {
                        for u in 0..=4 {
                            for v in 0..=4 - u {
                                let point = points[a]
                                    + (points[b] - points[a]) * (u as f32 / 4.0)
                                    + (points[c] - points[a]) * (v as f32 / 4.0);
                                let at = Vec2::new(point.x + size.x * 0.5, size.y * 0.5 - point.z);
                                let field = sample_height_world(
                                    &snapshot.terrain_height,
                                    at,
                                    TERRAIN_HEIGHT_SCALE,
                                );
                                let exterior = cover.outside_height(at);
                                let clearance = point.y - exterior.unwrap_or(field);
                                minimum = minimum.min(clearance);
                                if let Some(height) = exterior {
                                    exterior_minimum = exterior_minimum.min(clearance);
                                    exterior_rises_above_clamp |= height > field + 0.05;
                                    exterior_drops_below_clamp |= height < field - 0.05;
                                }
                            }
                        }
                    }
                    assert!(
                        (-0.005..=0.10).contains(&minimum),
                        "tire clearance {minimum} at {position:?}, heading {heading}"
                    );
                    exterior_supported[index] |= exterior_minimum <= 0.10;
                }
            }
        }
        assert!(exterior_supported.into_iter().all(|supported| supported));
        assert!(
            exterior_rises_above_clamp && exterior_drops_below_clamp,
            "fixture must include both climbing and descending exterior terrain"
        );
    }

    #[test]
    fn cover_scatter_is_seeded_and_skips_submerged_cells() {
        let mut input = hillside();
        let dims = input.terrain.dims;
        let a = build_chunk(&input, UVec2::ZERO, dims).unwrap();
        let b = build_chunk(&input, UVec2::ZERO, dims).unwrap();
        assert_eq!(
            a.attribute(Mesh::ATTRIBUTE_POSITION),
            b.attribute(Mesh::ATTRIBUTE_POSITION)
        );
        assert!(a.count_vertices() > 300);
        input.terrain.water_depth.fill(1.0);
        assert!(build_chunk(&input, UVec2::ZERO, dims).is_none());
    }

    #[test]
    fn grass_leaf_root_edges_stay_grounded_on_slopes() {
        let input = hillside();
        let mesh = build_chunk(&input, UVec2::ZERO, input.terrain.dims).expect("grass on hillside");
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing grass vertices");
        };
        let half = input.size * 0.5;
        let mut slope = false;
        for leaf in positions.as_chunks::<7>().0 {
            for &[x, y, z] in &leaf[..2] {
                let world = Vec2::new(x + half.x, half.y - z);
                let ground = sample_height_world(&input.terrain, world, TERRAIN_HEIGHT_SCALE);
                assert!(
                    (y + 0.10 - ground).abs() < 0.001,
                    "floating leaf at {world:?}"
                );
            }
            slope |= (leaf[0][1] - leaf[1][1]).abs() > 0.001;
        }
        assert!(slope, "fixture must exercise a root on a slope");
    }

    #[test]
    fn flood_updates_cover_without_replacing_landscape() {
        let input = hillside_size(UVec2::new(2 * CHUNK_SIDE, 8));
        let mut snapshot = super::terrain_tests::sample_world_snapshot();
        snapshot.world_size = input.size;
        snapshot.world_seed = Some(input.seed);
        snapshot.terrain_height = input.terrain;
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .init_resource::<AccessibilityState>()
            .insert_resource(SnapshotState {
                latest: Some(snapshot),
                ..default()
            });
        install(&mut app);
        app.update();
        let cover = app.world().resource::<Cover>();
        assert!(!cover.chunks.is_empty());
        let left = cover.chunks[&UVec2::ZERO].clone();
        let right = cover.chunks[&UVec2::new(CHUNK_SIDE, 0)].clone();
        let left_vertices = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&left.1)
            .unwrap()
            .count_vertices();
        let landscape = cover.landscape.as_ref().unwrap().entity;
        let decoration = cover.landscape_cover.as_ref().unwrap().clone();
        let material = cover.landscape_material().unwrap().clone();
        {
            let mut state = app.world_mut().resource_mut::<SnapshotState>();
            let snapshot = state.latest.as_mut().unwrap();
            snapshot.revision += 1;
            for row in snapshot
                .terrain_height
                .water_depth
                .as_chunks_mut::<{ (2 * CHUNK_SIDE) as usize }>()
                .0
            {
                row[..(CHUNK_SIDE / 2) as usize].fill(1.0);
            }
        }
        app.update();
        let cover = app.world().resource::<Cover>();
        assert_eq!(cover.chunks[&UVec2::ZERO], left);
        assert_eq!(cover.chunks[&UVec2::new(CHUNK_SIDE, 0)], right);
        let wet_vertices = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&left.1)
            .unwrap()
            .count_vertices();
        assert!(wet_vertices < left_vertices);
        let mut state = app.world_mut().resource_mut::<SnapshotState>();
        let snapshot = state.latest.as_mut().unwrap();
        snapshot.revision += 1;
        snapshot.terrain_height.water_depth.fill(1.0);
        app.update();
        let cover = app.world().resource::<Cover>();
        assert!(cover.chunks.is_empty());
        assert_eq!(cover.landscape.as_ref().unwrap().entity, landscape);
        assert_eq!(cover.landscape_cover.as_ref(), Some(&decoration));
        assert_eq!(cover.landscape_material(), Some(&material));
    }
}
