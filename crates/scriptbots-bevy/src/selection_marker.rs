//! Project creature markings and soft contact shadows onto the wheel support surface.

use super::*;
use bevy::camera::primitives::MeshAabb;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_mesh::VertexAttributeValues;

#[derive(Component)]
pub(super) struct SelectionRingGroundContact {
    pub(super) root: Entity,
    pub(super) projection: Option<(Vec2, f32, Option<AssetId<Mesh>>)>,
}

type Rings<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut SelectionRingGroundContact,
        &'static mut Mesh3d,
        &'static mut Transform,
        Ref<'static, Visibility>,
    ),
    Without<AgentDisplayPose>,
>;

pub(super) fn conform_selection_ring(
    mut commands: Commands,
    state: Res<SnapshotState>,
    cover: Option<Res<terrain_cover::Cover>>,
    (styles, mut meshes): (Res<AgentMeshes>, ResMut<Assets<Mesh>>),
    roots: Query<(&Transform, &AgentGroundFootprint), With<AgentDisplayPose>>,
    mut rings: Rings,
    mut previous_surface: Local<Option<TerrainSupportSurface>>,
) {
    let Some(snapshot) = &state.latest else {
        *previous_surface = None;
        return;
    };
    let surface_changed = TerrainSupportSurface::refresh(&mut previous_surface, snapshot);
    let origin = snapshot.world_size * 0.5;
    for (entity, mut contact, mut mesh, mut transform, visibility) in &mut rings {
        if *visibility == Visibility::Hidden {
            continue;
        }
        let Ok((root, footprint)) = roots.get(contact.root) else {
            continue;
        };
        let center = Vec2::new(root.translation.x, -root.translation.z) + origin;
        let radius = footprint.radius * 1.68;
        let surface = ContactSurface::near_creature(
            &snapshot.terrain_height,
            cover.as_deref(),
            center,
            *footprint,
        );
        let landscape = surface
            .exterior
            .and_then(terrain_cover::Cover::landscape_mesh_id);
        let projection = (center, radius, landscape);
        if !surface_changed
            && !visibility.is_changed()
            && contact.projection == Some(projection)
            && meshes.get(&mesh.0).is_some()
        {
            continue;
        }
        let Some(template) = meshes.get(&styles.ring) else {
            continue;
        };
        let projected = project_ring(template, surface.field, surface.exterior, center, radius);
        let bounds = projected.compute_aabb().unwrap_or_default();
        commands.entity(entity).insert(bounds);
        if mesh.0 != styles.ring
            && let Some(existing) = meshes.get_mut(&mesh.0)
        {
            *existing = projected;
        } else {
            mesh.0 = meshes.add(projected);
        }
        // The marker has world-aligned axes and its own ground height.
        let target = Transform::from_xyz(root.translation.x, 0.0, root.translation.z);
        if *transform != target {
            *transform = target;
        }
        contact.projection = Some(projection);
    }
}

// Small relative to the creature and the terrain grid, with enough clearance
// for rasterized depth at grazing angles. The underlying plane is exact.
pub(super) const GROUND_LIFT: f32 = 0.22;

const SHADOW_LIFT: f32 = 0.08;
const SHADOW_HALF_LENGTH: f32 = 1.46;
const SHADOW_HALF_WIDTH: f32 = 1.72;
const SHADOW_FAR: f32 = 1250.0;
const SHADOW_CAPACITY: usize = 192;

#[derive(Resource)]
pub(super) struct ContactShadows(Handle<Mesh>);

#[derive(Default)]
struct ShadowGeometry {
    positions: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
}

impl ShadowGeometry {
    fn into_mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
    }
}

fn contact_opacity(point: Vec2) -> f32 {
    let body = (1.0 - point.length_squared()).max(0.0).powi(2) * 0.43;
    let wheel = Vec2::new(point.x / 0.43, (point.y.abs() - 0.57) / 0.30);
    let tire = (1.0 - wheel.length_squared()).max(0.0).powi(2) * 0.36;
    1.0 - (1.0 - body) * (1.0 - tire)
}

pub(super) fn setup_contact_shadows(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    const SIZE: u32 = 64;
    let mut rgba = Vec::with_capacity((4 * SIZE * SIZE) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let point = Vec2::new(x as f32, y as f32) * (2.0 / (SIZE - 1) as f32) - Vec2::ONE;
            rgba.extend([
                255,
                255,
                255,
                (255.0 * contact_opacity(point)).round() as u8,
            ]);
        }
    }
    let mut stamp = Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    stamp.sampler = bevy::image::ImageSampler::linear();
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.014, 0.015, 0.018),
        base_color_texture: Some(images.add(stamp)),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        cull_mode: None,
        ..default()
    });
    let mesh = meshes.add(ShadowGeometry::default().into_mesh());
    commands.spawn((
        Name::new("Creature contact shadows"),
        Mesh3d(mesh.clone()),
        MeshMaterial3d(material),
        NoFrustumCulling,
        bevy::light::NotShadowCaster,
    ));
    commands.insert_resource(ContactShadows(mesh));
}

struct ShadowStamp {
    center: Vec2,
    forward: Vec2,
    radius: f32,
    opacity: f32,
}

impl ShadowStamp {
    fn append(
        &self,
        geometry: &mut ShadowGeometry,
        surface: ContactSurface<'_>,
        origin: Vec2,
        heights: &mut HashMap<UVec2, f32>,
    ) {
        let extent = Vec2::splat(SHADOW_HALF_WIDTH * self.radius);
        let min = self.center - extent;
        let max = self.center + extent;
        let lateral = self.forward.perp();
        let mut emit = |triangle: [Vec3; 3]| {
            for vertex in triangle {
                let point = Vec2::new(vertex.x, vertex.z);
                let delta = point - self.center;
                let uv = Vec2::new(
                    delta.dot(self.forward) / (SHADOW_HALF_LENGTH * self.radius),
                    delta.dot(lateral) / (SHADOW_HALF_WIDTH * self.radius),
                ) * 0.5
                    + Vec2::splat(0.5);
                let render = point - origin;
                geometry
                    .positions
                    .push([render.x, vertex.y + SHADOW_LIFT, -render.y]);
                geometry.uv.push(uv.to_array());
                geometry.colors.push([1.0, 1.0, 1.0, self.opacity]);
            }
        };
        let terrain = surface.field;
        let step = terrain.cell_size.max(1) as f32 / TERRAIN_SUBDIVISIONS as f32;
        let field_last = terrain.dims * TERRAIN_SUBDIVISIONS;
        let lower = (min / step).floor().as_uvec2().min(field_last);
        let upper = (max / step).ceil().as_uvec2().min(field_last);
        let mut vertex = |x, z| {
            let height = *heights.entry(UVec2::new(x, z)).or_insert_with(|| {
                terrain_render_vertex_height(terrain, x, z, TERRAIN_HEIGHT_SCALE)
            });
            Vec3::new(x as f32 * step, height, z as f32 * step)
        };
        for z in lower.y..upper.y {
            for x in lower.x..upper.x {
                let a = vertex(x, z);
                let b = vertex(x + 1, z);
                let c = vertex(x, z + 1);
                let d = vertex(x + 1, z + 1);
                emit([a, b, c]);
                emit([b, d, c]);
            }
        }
        if let Some(exterior) = surface.exterior {
            exterior.for_each_exterior_triangle(min, max, emit);
        }
    }
}

#[derive(Default)]
pub(super) struct ShadowFrame {
    surface: Option<TerrainSupportSurface>,
    view: Option<(Vec3, usize, Option<AssetId<Mesh>>)>,
    nearby: Vec<(f32, Entity)>,
    heights: HashMap<UVec2, f32>,
}

pub(super) fn update_contact_shadows(
    batch: Res<ContactShadows>,
    state: Res<SnapshotState>,
    cover: Option<Res<terrain_cover::Cover>>,
    camera: Single<&Transform, With<PrimaryCamera>>,
    roots: Query<(Entity, Ref<Transform>, Ref<AgentGroundFootprint>), With<AgentDisplayPose>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut frame: Local<ShadowFrame>,
) {
    let Some(snapshot) = &state.latest else {
        if frame.view.take().is_some()
            && let Some(mesh) = meshes.get_mut(&batch.0)
        {
            *mesh = ShadowGeometry::default().into_mesh();
        }
        frame.surface = None;
        return;
    };
    let surface_changed = TerrainSupportSurface::refresh(&mut frame.surface, snapshot);
    let exterior = cover.as_deref();
    let camera_position = camera.translation;
    let view = (
        camera_position,
        roots.iter().len(),
        exterior.and_then(terrain_cover::Cover::landscape_mesh_id),
    );
    if !surface_changed
        && frame.view == Some(view)
        && !roots
            .iter()
            .any(|(_, pose, footprint)| pose.is_changed() || footprint.is_changed())
    {
        return;
    }
    frame.view = Some(view);
    let ShadowFrame {
        nearby, heights, ..
    } = &mut *frame;
    nearby.clear();
    heights.clear();
    nearby.extend(roots.iter().filter_map(|(entity, pose, _)| {
        let distance_squared = camera_position.distance_squared(pose.translation);
        (distance_squared < SHADOW_FAR * SHADOW_FAR).then_some((distance_squared, entity))
    }));
    if nearby.len() > SHADOW_CAPACITY {
        nearby.select_nth_unstable_by(SHADOW_CAPACITY, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        nearby.truncate(SHADOW_CAPACITY);
    }
    let mut geometry = ShadowGeometry::default();
    let origin = snapshot.world_size * 0.5;
    for &(distance_squared, entity) in nearby.iter() {
        let Ok((_, pose, footprint)) = roots.get(entity) else {
            continue;
        };
        let center = Vec2::new(pose.translation.x, -pose.translation.z) + origin;
        let forward = pose.rotation * Vec3::X;
        let stamp = ShadowStamp {
            center,
            forward: Vec2::new(forward.x, -forward.z).normalize_or(Vec2::X),
            radius: footprint.radius,
            opacity: ((1.0 - distance_squared.sqrt() / SHADOW_FAR) * 3.0).clamp(0.0, 1.0),
        };
        let surface =
            ContactSurface::near_creature(&snapshot.terrain_height, exterior, center, *footprint);
        stamp.append(&mut geometry, surface, origin, heights);
    }
    if let Some(mesh) = meshes.get_mut(&batch.0) {
        *mesh = geometry.into_mesh();
    }
}

/// Split each marker triangle at the terrain grid lines and cell diagonal.
/// Every emitted face lies on exactly one plane of the field.
pub(super) fn project_ring(
    template: &Mesh,
    terrain: &TerrainHeightSnapshot,
    exterior: Option<&terrain_cover::Cover>,
    center: Vec2,
    radius: f32,
) -> Mesh {
    let Some(VertexAttributeValues::Float32x3(points)) =
        template.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        unreachable!("selection marker has no positions");
    };
    let Some(VertexAttributeValues::Float32x4(colors)) = template.attribute(Mesh::ATTRIBUTE_COLOR)
    else {
        unreachable!("selection marker has no colors");
    };
    let Some(Indices::U32(indices)) = template.indices() else {
        unreachable!("selection marker has no indices");
    };

    let step = terrain.cell_size.max(1) as f32 / TERRAIN_SUBDIVISIONS as f32;
    let field_last = terrain.dims * TERRAIN_SUBDIVISIONS;
    let center_in_cells = center / step;
    let mut projected = Vec::with_capacity(indices.len());
    let mut projected_colors = Vec::with_capacity(indices.len());
    let mut heights = HashMap::new();
    let mut polygon = Vec::with_capacity(8);
    let mut scratch = Vec::with_capacity(8);
    let mut face = Vec::with_capacity(8);
    let mut exterior_triangles = Vec::new();
    if let Some(exterior) = exterior {
        exterior.for_each_exterior_triangle(
            center - Vec2::splat(radius),
            center + Vec2::splat(radius),
            |triangle| exterior_triangles.push(triangle),
        );
    }

    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let local = [a, b, c].map(|i| {
            let [x, _, z] = points[i as usize];
            Vec2::new(x, -z) * radius
        });
        let triangle = local.map(|point| center_in_cells + point / step);
        let color = colors[a as usize];
        let [p, q, r] = triangle;
        let lo = p.min(q).min(r).floor().as_uvec2().min(field_last);
        let hi = p.max(q).max(r).ceil().as_uvec2().min(field_last);
        for z in lo.y..hi.y {
            for x in lo.x..hi.x {
                let x = x as f32;
                let z = z as f32;
                polygon.clear();
                polygon.extend(triangle);
                for (normal, constant) in [
                    (Vec2::X, x),
                    (-Vec2::X, -x - 1.0),
                    (Vec2::Y, z),
                    (-Vec2::Y, -z - 1.0),
                ] {
                    clip_into(&polygon, normal, constant, &mut scratch);
                    std::mem::swap(&mut polygon, &mut scratch);
                }
                for side in [1.0, -1.0] {
                    clip_into(&polygon, side * Vec2::ONE, side * (x + z + 1.0), &mut face);
                    for point in triangulated(&face) {
                        let point = point * step;
                        let y = sample_height_world_cached(
                            terrain,
                            point,
                            TERRAIN_HEIGHT_SCALE,
                            &mut heights,
                        );
                        let offset = point - center;
                        projected.push([offset.x, y + GROUND_LIFT, -offset.y]);
                        projected_colors.push(color);
                    }
                }
            }
        }
        // The visible hills outside the simulation use tapered strips. Their
        // spokes and diagonals differ from the inside of the field.
        for &[a, b, c] in &exterior_triangles {
            let [p, q, r] = [a, b, c].map(|v| Vec2::new(v.x, v.z) - center);
            let lower = p.min(q).min(r);
            let upper = p.max(q).max(r);
            let [s, t, u] = local;
            if (s.max(t).max(u).cmplt(lower) | s.min(t).min(u).cmpgt(upper)).any() {
                continue;
            }
            let area = (q - p).perp_dot(r - p);
            if area == 0.0 {
                continue;
            }
            polygon.clear();
            polygon.extend(local);
            for (start, end) in [(p, q), (q, r), (r, p)] {
                let edge = end - start;
                let normal = Vec2::new(-edge.y, edge.x) * area.signum();
                clip_into(&polygon, normal, normal.dot(start), &mut scratch);
                std::mem::swap(&mut polygon, &mut scratch);
            }
            for point in triangulated(&polygon) {
                let relative = point - p;
                let s = relative.perp_dot(r - p) / area;
                let t = (q - p).perp_dot(relative) / area;
                let y = a.y + (b.y - a.y) * s + (c.y - a.y) * t;
                projected.push([point.x, y + GROUND_LIFT, -point.y]);
                projected_colors.push(color);
            }
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0, 1.0, 0.0]; projected.len()],
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, projected);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, projected_colors);
    // Retain the layout used by the wheels when projection replaces the
    // template with new geometry. The marker keeps its authored band colors.
    creature_vertex_layout(mesh)
}

fn triangulated(polygon: &[Vec2]) -> impl Iterator<Item = Vec2> + '_ {
    polygon
        .split_first()
        .into_iter()
        .flat_map(|(&first, rest)| {
            rest.windows(2).filter_map(move |edge| {
                ((edge[0] - first).perp_dot(edge[1] - first) != 0.0)
                    .then_some([first, edge[0], edge[1]])
            })
        })
        .flatten()
}

fn clip_into(input: &[Vec2], normal: Vec2, constant: f32, output: &mut Vec<Vec2>) {
    output.clear();
    let Some(&last) = input.last() else { return };
    let mut previous = last;
    let mut previous_distance = normal.dot(previous) - constant;
    for &point in input {
        let distance = normal.dot(point) - constant;
        if (distance >= 0.0) != (previous_distance >= 0.0) {
            output.push(previous.lerp(point, previous_distance / (previous_distance - distance)));
        }
        if distance >= 0.0 {
            output.push(point);
        }
        previous = point;
        previous_distance = distance;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_shadow_stays_on_saddle_and_field_edge() {
        let terrain = TerrainHeightSnapshot {
            dims: UVec2::splat(3),
            cell_size: 20,
            elevation: vec![0.1, 0.7, 0.2, 0.8, 0.2, 0.6, 0.0, 0.5, 0.2].into(),
            moisture: vec![0.5; 9],
            accent: vec![0.0; 9],
            water_depth: vec![0.0; 9],
            has_hydrology: false,
            fertility: vec![0.0; 9],
            temperature: vec![0.0; 9],
            kinds: vec![TerrainKind::Grass; 9].into(),
            daylight: 1.0,
            smooth_grid: None,
        };
        let origin = Vec2::splat(30.0);
        for center in [Vec2::splat(19.0), Vec2::new(59.0, 2.0)] {
            let stamp = ShadowStamp {
                center,
                forward: Vec2::new(0.6, -0.8),
                radius: 8.0,
                opacity: 0.7,
            };
            let mut geometry = ShadowGeometry::default();
            stamp.append(
                &mut geometry,
                ContactSurface {
                    field: &terrain,
                    exterior: None,
                },
                origin,
                &mut HashMap::new(),
            );
            assert!(!geometry.positions.is_empty());
            assert_eq!(geometry.positions.len(), geometry.uv.len());
            for triangle in geometry.positions.as_chunks::<3>().0 {
                let [a, b, c] = triangle.map(Vec3::from_array);
                for sample in [a, b, c, (a + b + c) / 3.0] {
                    let point = Vec2::new(sample.x, -sample.z) + origin;
                    let expected = sample_height_world(&terrain, point, TERRAIN_HEIGHT_SCALE);
                    assert!((sample.y - expected - SHADOW_LIFT).abs() < 0.001);
                }
            }
        }
        assert!(contact_opacity(Vec2::ZERO) > 0.4);
        assert!(contact_opacity(Vec2::new(0.0, 0.57)) > 0.4);
        for x in [-1.0, 1.0] {
            assert_eq!(contact_opacity(Vec2::new(x, 0.0)), 0.0);
            assert_eq!(contact_opacity(Vec2::new(0.0, x)), 0.0);
        }
    }
}
