//! Project selection marks onto the same triangles that support the wheels.

use super::*;
use bevy::camera::primitives::MeshAabb;
use bevy_mesh::VertexAttributeValues;

#[derive(Component)]
pub(super) struct SelectionRingGroundContact {
    pub(super) root: Entity,
    pub(super) projection: Option<(Vec2, f32)>,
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
    styles: Res<AgentMeshes>,
    mut meshes: ResMut<Assets<Mesh>>,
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
        let radius = footprint.radius * 1.54;
        let projection = (center, radius);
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
        let projected = project_ring(template, &snapshot.terrain_height, center, radius);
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

pub(super) const GROUND_LIFT: f32 = 0.025;

/// Split each marker triangle at the terrain grid lines and cell diagonal.
/// Every emitted face lies on exactly one plane of the field.
pub(super) fn project_ring(
    template: &Mesh,
    terrain: &TerrainHeightSnapshot,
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
    let scale = radius / step;
    let center_in_cells = center / step;
    let mut projected = Vec::with_capacity(indices.len());
    let mut projected_colors = Vec::with_capacity(indices.len());
    let mut heights = HashMap::new();
    let mut polygon = Vec::with_capacity(8);
    let mut scratch = Vec::with_capacity(8);
    let mut face = Vec::with_capacity(8);

    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let triangle = [a, b, c].map(|i| {
            let [x, _, z] = points[i as usize];
            center_in_cells + Vec2::new(x, -z) * scale
        });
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
                    if let [first, rest @ ..] = face.as_slice() {
                        for edge in rest.windows(2) {
                            if (edge[0] - first).perp_dot(edge[1] - first) == 0.0 {
                                continue;
                            }
                            for point in [*first, edge[0], edge[1]] {
                                let point = point * step;
                                let y = sample_height_world_cached(
                                    terrain,
                                    point,
                                    TERRAIN_HEIGHT_SCALE,
                                    &mut heights,
                                );
                                let offset = point - center;
                                projected.push([offset.x, y + GROUND_LIFT, -offset.y]);
                                projected_colors.push(colors[a as usize]);
                            }
                        }
                    }
                }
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
