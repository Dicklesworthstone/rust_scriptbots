//! Project selection marks onto the same triangles that support the wheels.

use super::*;
use bevy::camera::primitives::MeshAabb;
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
