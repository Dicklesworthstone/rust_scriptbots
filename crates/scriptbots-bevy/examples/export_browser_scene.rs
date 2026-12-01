//! Export the native meshes and terrain photos for the static browser build.

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("expected output directory"))?;
    let seeds = args
        .map(|seed| seed.parse())
        .collect::<Result<Vec<u64>, _>>()?;
    anyhow::ensure!(!seeds.is_empty(), "expected at least one scene seed");
    scriptbots_bevy::browser_scene::export(std::path::Path::new(&directory), &seeds)
}
