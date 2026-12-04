//! CPU-only export of the actual desktop mesh and texture inputs.

use super::*;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

/// Write the assets used by the FrankenThreeD port into an empty directory.
///
/// Each field is keyed to its source scientific terrain. Positions and other
/// attributes are the original Bevy mesh buffers in little-endian order,
/// with no GPU readback or reconstruction.
///
/// # Errors
///
/// Returns an error for a nonempty output directory, invalid geometry, or
/// an unsuccessful read or write.
pub fn export(directory: &Path, fields: Vec<scriptbots_core::ScriptBotsConfig>) -> Result<()> {
    anyhow::ensure!(
        std::fs::read_dir(directory)?.next().is_none(),
        "output directory must be empty"
    );
    let geometry = [
        creature_body_mesh(),
        creature_stripe_mesh(),
        creature_mouth_mesh(),
        creature_wheel_mesh(),
        creature_joint_mesh(),
        Mesh::from(Cone {
            radius: 0.45,
            height: 1.0,
        }),
        Mesh::from(Sphere::new(0.5)),
        selection_ring_mesh(),
        creature_meshes::creature_beard_mesh(),
    ];
    let mut out = create_pack(&directory.join("creatures.bin"))?;
    for (kind, mesh) in (0..).zip(&geometry) {
        write_mesh(&mut out, kind, mesh)?;
    }
    out.flush()?;

    for (layer, name) in ["water", "grass", "rock"].into_iter().enumerate() {
        let image = terrain_albedo_image(layer);
        let data = image.data.context("terrain photo has no pixels")?;
        let side = TERRAIN_ALBEDO_RESOLUTION;
        // The first mip is already the exact desktop-resized and modulated
        // photo. FrankenThreeD generates texture mips for its own backend.
        ::image::save_buffer(
            directory.join(format!("{name}.png")),
            &data[..(side * side * 4) as usize],
            side,
            side,
            ::image::ColorType::Rgba8,
        )?;
    }

    for config in fields {
        export_field(directory, config)?;
    }
    Ok(())
}

fn export_field(directory: &Path, config: scriptbots_core::ScriptBotsConfig) -> Result<()> {
    let seed = config.rng_seed.context("desktop terrain requires a seed")?;
    let extent = [config.world_width, config.world_height];
    let world = WorldState::new(config)?;
    let tiles = world.terrain();
    let key = visual::terrain_scene_key(
        seed,
        extent,
        [tiles.width(), tiles.height(), tiles.cell_size()],
        tiles.tiles().iter().map(|tile| {
            (
                tile.kind,
                [
                    tile.elevation,
                    tile.moisture,
                    tile.accent,
                    tile.fertility_bias,
                    tile.temperature_bias,
                ],
            )
        }),
    );
    let mut state = SnapshotState::default();
    state.install_snapshot(WorldSnapshot::from_world(&world).context("build desktop scene")?);
    let snapshot = state.latest.as_ref().context("missing desktop scene")?;
    let terrain = &snapshot.terrain_height;
    let palette = ColorPaletteMode::Natural;
    let ground = build_chunk_mesh(
        snapshot,
        TerrainChunkBounds {
            origin: UVec2::ZERO,
            size: terrain.dims,
        },
        TERRAIN_HEIGHT_SCALE,
        palette,
    )
    .mesh;
    let (mountains, grass, exterior) =
        terrain_cover::browser_meshes(snapshot).context("build desktop perimeter")?;
    let mut out = create_pack(&directory.join(format!("field-{seed}.bin")))?;
    write_mesh(&mut out, 0, &ground)?;
    write_mesh(&mut out, 1, &mountains)?;
    for patch in &grass {
        write_mesh(&mut out, 2, patch)?;
    }
    if let Some(water) =
        water_surface::build_mesh(terrain, snapshot.world_size, palette, Some(&exterior))
    {
        write_mesh(&mut out, 3, &water)?;
    }
    out.flush()?;
    std::fs::write(
        directory.join(format!("field-{seed}.txt")),
        format!(
            "{key}\n{} {} {} {}\n",
            terrain.dims.x * TERRAIN_SUBDIVISIONS,
            terrain.dims.y * TERRAIN_SUBDIVISIONS,
            u32::try_from(ground.count_vertices())?,
            water_surface::GENERATED_WATERLINE * TERRAIN_HEIGHT_SCALE
        ),
    )?;
    Ok(())
}

fn create_pack(path: &Path) -> Result<BufWriter<File>> {
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(b"SBM1")?;
    Ok(out)
}

fn write_mesh(out: &mut impl Write, kind: u32, mesh: &Mesh) -> Result<()> {
    use bevy::mesh::{Indices, VertexAttributeValues as Values};

    let position = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .context("mesh position")?;
    let normal = mesh
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .context("mesh normal")?;
    let attributes = [
        mesh.attribute(Mesh::ATTRIBUTE_COLOR),
        mesh.attribute(Mesh::ATTRIBUTE_UV_0),
        mesh.attribute(Mesh::ATTRIBUTE_UV_1),
    ];
    let flags = attributes
        .iter()
        .enumerate()
        .fold(0, |flags, (bit, value)| {
            flags | (u32::from(value.is_some()) << bit)
        });
    let index_count = mesh.indices().map_or(0, Indices::len);
    for value in [
        kind,
        u32::try_from(mesh.count_vertices())?,
        u32::try_from(index_count)?,
        flags,
    ] {
        out.write_all(&value.to_le_bytes())?;
    }
    for attribute in [Some(position), Some(normal)]
        .into_iter()
        .chain(attributes)
        .flatten()
    {
        let bytes = match attribute {
            Values::Float32x2(values) => write_values(out, values),
            Values::Float32x3(values) => write_values(out, values),
            Values::Float32x4(values) => write_values(out, values),
            _ => anyhow::bail!("unsupported desktop mesh attribute"),
        };
        bytes?;
    }
    if let Some(indices) = mesh.indices() {
        for index in indices.iter() {
            out.write_all(&u32::try_from(index)?.to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_values<const N: usize>(out: &mut impl Write, values: &[[f32; N]]) -> std::io::Result<()> {
    for value in values.as_flattened() {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
