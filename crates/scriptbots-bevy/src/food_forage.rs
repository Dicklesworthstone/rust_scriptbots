//! Small, terrain-attached food leaves driven by the consumable food grid.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use super::*;

const LEAF_DIRECTIONS: [Vec2; 3] = [
    Vec2::X,
    Vec2::new(-0.5, 0.866_025_4),
    Vec2::new(-0.5, -0.866_025_4),
];
pub(super) const FOOD_PATCH_VERTICES: usize = 1 + 3 * LEAF_DIRECTIONS.len();

struct ForageSite {
    root: Vec2,
    clearance: f32,
    height: f32,
    slope: Vec2,
}

fn forage_site(
    terrain: &TerrainHeightSnapshot,
    origin: Vec2,
    cell: f32,
    seed: u64,
    scale: f32,
) -> ForageSite {
    let step = terrain.cell_size as f32 / TERRAIN_SUBDIVISIONS as f32;
    let random = groundcover_study_random;
    let jitter = Vec2::new(random(seed ^ 0xc67d), random(seed ^ 0x8cb1));
    let grid = ((origin + cell * jitter) / step).floor().as_uvec2();
    let corner = grid.as_vec2() * step;
    let lo = origin.max(corner);
    let hi = (origin + cell).min(corner + step);
    let midpoint = (lo + hi) * 0.5;
    let upper = (midpoint - corner).element_sum() > step;
    // Move into one rendered triangle. The intersection with the food cell
    // also bounds the patch when food and terrain have different resolutions.
    let root = midpoint.lerp(
        if upper { hi } else { lo },
        0.36 + 0.12 * random(seed ^ 0xa137),
    );
    let diagonal = ((root - corner).element_sum() - step).abs() * FRAC_1_SQRT_2;
    let clearance = (root - lo).min(hi - root).min_element().min(diagonal);
    let sample = |p: UVec2| terrain_render_vertex_height(terrain, p.x, p.y, scale);
    let edge = Vec2::new(sample(grid + UVec2::X), sample(grid + UVec2::Y));
    let (height, slope, plane_origin) = if upper {
        let height = sample(grid + UVec2::ONE);
        (
            height,
            Vec2::splat(height) - Vec2::new(edge.y, edge.x),
            corner + step,
        )
    } else {
        let height = sample(grid);
        (height, edge - height, corner)
    };
    let slope = slope / step;
    ForageSite {
        root,
        clearance,
        height: height + slope.dot(root - plane_origin),
        slope,
    }
}

pub(super) fn build_food_chunk_mesh(
    snapshot: &WorldSnapshot,
    bounds: TerrainChunkBounds,
    palette: ColorPaletteMode,
    height_scale: f32,
) -> Mesh {
    let cells = (bounds.size.x * bounds.size.y) as usize;
    let mut positions = Vec::with_capacity(cells * FOOD_PATCH_VERTICES);
    let mut normals = Vec::with_capacity(cells * FOOD_PATCH_VERTICES);
    let mut colors = Vec::with_capacity(cells * FOOD_PATCH_VERTICES);
    let mut indices = Vec::with_capacity(cells * LEAF_DIRECTIONS.len() * 6);
    let cell = snapshot.food_cell_size as f32;
    let half = snapshot.world_size * 0.5;
    let base = visual::food_visual_params(0.0);
    let leaf_color = if palette == ColorPaletteMode::Natural {
        Vec3::new(0.47, 0.61, 0.23)
    } else {
        apply_palette_rgb(Vec3::from_array(base.core_srgb), palette)
    };
    let leaf_color = Vec3::from_array(srgb_to_linear_rgb(leaf_color.to_array()));
    for y in bounds.origin.y..bounds.origin.y + bounds.size.y {
        for x in bounds.origin.x..bounds.origin.x + bounds.size.x {
            let amount =
                snapshot.food.cells[y as usize * snapshot.food.width as usize + x as usize];
            if amount <= 0.0 {
                continue;
            }
            let seed = (u64::from(x) << 32) | u64::from(y);
            let site = forage_site(
                &snapshot.terrain_height,
                Vec2::new(x as f32, y as f32) * cell,
                cell,
                seed,
                height_scale,
            );
            let density = (amount / snapshot.food_max).clamp(0.0, 1.0).sqrt();
            let radius = site.clearance * (0.22 + 0.72 * density);
            let (sin, cos) = (TAU * groundcover_study_random(seed ^ 0xc983)).sin_cos();
            let direction = Vec2::new(cos, sin);
            let normal = Vec3::new(-site.slope.x, 1.0, site.slope.y)
                .normalize()
                .to_array();
            let first = positions.len() as u32;
            let mut vertex = |offset: Vec2, lift: f32, tone: f32| {
                let point = site.root + offset - half;
                positions.push([
                    point.x,
                    site.height + site.slope.dot(offset) + 0.03 + lift,
                    -point.y,
                ]);
                normals.push(normal);
                colors.push(
                    (leaf_color * (tone * (0.62 + 0.38 * density)))
                        .extend(1.0)
                        .to_array(),
                );
            };
            vertex(Vec2::ZERO, 0.0, 0.62);
            for (leaf, axis) in LEAF_DIRECTIONS.into_iter().enumerate() {
                let axis = direction.rotate(axis) * radius;
                let middle = axis * 0.56;
                let side = axis.perp() * 0.25;
                vertex(middle - side, radius * 0.28, 0.89);
                vertex(middle + side, radius * 0.44, 1.06);
                vertex(axis, radius * 0.17, 1.19);
                let edge = first + 1 + leaf as u32 * 3;
                indices.extend_from_slice(&[first, edge, edge + 1, edge, edge + 2, edge + 1]);
            }
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}
