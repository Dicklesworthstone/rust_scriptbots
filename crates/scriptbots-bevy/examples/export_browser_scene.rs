//! Export the native meshes and terrain photos for the static browser build.

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("expected output directory"))?;
    let fields = args
        .map(|argument| parse_field(&argument))
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(
        !fields.is_empty(),
        "expected a seed,width,height,cell-size field"
    );
    scriptbots_bevy::browser_scene::export(std::path::Path::new(&directory), fields)
}

fn parse_field(specification: &str) -> anyhow::Result<scriptbots_core::ScriptBotsConfig> {
    let values: Vec<_> = specification.split(',').collect();
    let [seed, width, height, cell] = values.as_slice() else {
        anyhow::bail!("expected seed,width,height,cell-size for every field");
    };
    Ok(scriptbots_core::ScriptBotsConfig {
        rng_seed: Some(seed.parse()?),
        world_width: width.parse()?,
        world_height: height.parse()?,
        food_cell_size: cell.parse()?,
        ..Default::default()
    })
}
