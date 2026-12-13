//! Cohort validation for the curated scenario catalog (bd-2z0.10.3).
//!
//! Every catalog document must run its full seed cohort through the real binary,
//! satisfy its declared measurable envelope on EVERY seed, and replay identically
//! on reruns — including its scheduled interventions. No attractive-seed selection,
//! no undocumented overrides: the document is the whole story.

use std::path::{Path, PathBuf};
use std::process::Command;

use scriptbots_app::precedence::{ConfigLayerKind, ConfigLayerStatement, resolve_config_layers};
use scriptbots_app::terminal::MAX_HEADLESS_FRAMES;
use scriptbots_app::{ScenarioDocumentV1, ScenarioEnvelopeV1};
use scriptbots_core::ScriptBotsConfig;

const CATALOG: [&str; 8] = [
    "meadow",
    "evolution_meadow_v1",
    "food_funded_meadow_v1",
    "drought_recovery",
    "predator_prey",
    "islands_closed",
    "cooperation_kinship",
    "brain_arena",
];

fn catalog_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios")
}

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_scriptbots-app"))
}

fn run_dir(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "scriptbots_catalog_{label}_{}_{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("run dir");
    dir
}

#[derive(Debug, serde::Deserialize)]
struct HeadlessSummaryDto {
    frame_count: usize,
    final_agent_count: usize,
    total_births: usize,
    total_deaths: usize,
    total_spike_hits: u64,
    ticks_simulated: u64,
    world_digest: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct HeadlessReportDto {
    summary: HeadlessSummaryDto,
}

struct CohortRun {
    summary: HeadlessSummaryDto,
    world_digest: String,
}

fn launch_scenario(
    document_path: &Path,
    seed: u64,
    ticks: u64,
    report_path: &Path,
) -> std::process::Output {
    let mut command = Command::new(binary());
    command
        .env_remove("SSH_CONNECTION")
        .env_remove("SSH_CLIENT")
        .env_remove("SSH_TTY")
        .env_remove("SCRIPTBOTS_MAX_THREADS")
        .env("SCRIPTBOTS_RNG_SEED", seed.to_string())
        .env("SCRIPTBOTS_MODE", "terminal")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS", "1")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS_TICKS", ticks.to_string())
        .env(
            "SCRIPTBOTS_TERMINAL_HEADLESS_FRAMES",
            ticks.min(MAX_HEADLESS_FRAMES as u64).to_string(),
        )
        .env("SCRIPTBOTS_TERMINAL_HEADLESS_REPORT", report_path)
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "0")
        .env("SCRIPTBOTS_CONTROL_MCP", "disabled")
        .env("RUST_LOG", "scriptbots_app=info,info")
        .env("RUST_LOG_STYLE", "never")
        .args([
            "--scenario",
            document_path.to_str().expect("utf-8 scenario path"),
            "--storage",
            "memory",
            "--threads",
            "2",
        ]);
    command.output().expect("the app binary runs")
}

fn run_cohort(document_path: &Path, seed: u64, ticks: u64) -> CohortRun {
    let dir = run_dir(&format!("s{seed}"));
    let report_path = dir.join("report.json");
    let output = launch_scenario(document_path, seed, ticks, &report_path);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!(
        "=== LAUNCH RUN (seed={seed}, status={:?}) ===",
        output.status
    );
    eprintln!("--- STDOUT ---\n{stdout}");
    eprintln!("--- STDERR ---\n{stderr}");
    assert!(
        output.status.success(),
        "scenario run failed for seed {seed}:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report: HeadlessReportDto =
        serde_json::from_slice(&std::fs::read(&report_path).expect("headless report exists"))
            .expect("headless report parses");
    assert_eq!(
        report.summary.frame_count,
        ticks.min(MAX_HEADLESS_FRAMES as u64) as usize,
        "the requested capture budget is distinct from the complete scientific horizon"
    );
    let world_digest = report
        .summary
        .world_digest
        .clone()
        .expect("the completed report must contain its final scientific digest");
    let _ = std::fs::remove_dir_all(&dir);
    CohortRun {
        summary: report.summary,
        world_digest,
    }
}

fn assert_envelope(id: &str, seed: u64, envelope: &ScenarioEnvelopeV1, run: &CohortRun) {
    assert_eq!(
        run.summary.ticks_simulated, envelope.ticks,
        "{id}/seed {seed}: the run simulated fewer ticks than the envelope horizon"
    );
    if let Some(min) = envelope.population_min {
        assert!(
            run.summary.final_agent_count >= min as usize,
            "{id}/seed {seed}: final population {} fell below the envelope floor {min}",
            run.summary.final_agent_count
        );
    }
    if let Some(max) = envelope.population_max {
        assert!(
            run.summary.final_agent_count <= max as usize,
            "{id}/seed {seed}: final population {} exceeded the envelope ceiling {max}",
            run.summary.final_agent_count
        );
    }
    if let Some(min) = envelope.births_min {
        assert!(
            run.summary.total_births >= min as usize,
            "{id}/seed {seed}: total births {} below the envelope floor {min}",
            run.summary.total_births
        );
    }
    if let Some(min) = envelope.deaths_min {
        assert!(
            run.summary.total_deaths >= min as usize,
            "{id}/seed {seed}: total deaths {} below the envelope floor {min}",
            run.summary.total_deaths
        );
    }
    if let Some(min) = envelope.spike_events_min {
        assert!(
            run.summary.total_spike_hits >= min,
            "{id}/seed {seed}: spike hits {} below the envelope floor {min}",
            run.summary.total_spike_hits
        );
    }
}

fn launch_renderless(
    scenario: &Path,
    seed: u64,
    ticks: u64,
    output: &Path,
) -> std::process::Output {
    Command::new(binary())
        .args(["evolve", "--scenario"])
        .arg(scenario)
        .args(["--threads", "2", "--rng-seed", &seed.to_string()])
        .args(["--ticks", &ticks.to_string(), "--output"])
        .arg(output)
        .output()
        .expect("renderless scenario runs")
}

#[test]
fn renderless_scenario_saves_the_same_drought_boundary_as_the_terminal() {
    let scenario = catalog_dir().join("drought_recovery.scenario.toml");
    let seed = 42;
    let ticks = 300;
    let directory = tempfile::tempdir().expect("independent checkpoint directory");
    let cut = directory.path().join("restored-meadow.sbworld");

    let invalid = launch_renderless(&scenario, seed, 220, &cut);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("the patch at tick 220"));
    assert!(
        !cut.exists(),
        "an omitted scheduled patch must leave no cut"
    );

    let result = launch_renderless(&scenario, seed, ticks, &cut);
    assert!(
        result.status.success(),
        "renderless run failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&result.stdout).expect("summary");
    let bytes = std::fs::read(&cut).expect("portable cut exists");
    let checkpoint =
        scriptbots_core::WorldCheckpointV1::decode(&bytes).expect("the published cut validates");
    assert_eq!(checkpoint.config().persistence_interval, 0);

    let terminal = run_cohort(&scenario, seed, ticks);
    assert_eq!(summary["start_tick"], 0);
    assert_eq!(summary["end_tick"], ticks);
    assert_eq!(summary["seed"], seed);
    assert_eq!(summary["final_digest"], terminal.world_digest);
    assert_eq!(summary["living"], terminal.summary.final_agent_count);
    assert_eq!(summary["births"], terminal.summary.total_births);
    assert_eq!(summary["deaths"], terminal.summary.total_deaths);
    assert_eq!(summary["spike_hits"], terminal.summary.total_spike_hits);

    let duplicate = launch_renderless(&scenario, seed + 1, ticks, &cut);
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("world output already exists"));
    assert_eq!(std::fs::read(&cut).expect("original cut remains"), bytes);
}

#[test]
fn food_funded_meadow_uses_the_production_config_resolver_without_population_subsidies() {
    let bytes = std::fs::read(catalog_dir().join("food_funded_meadow_v1.scenario.toml"))
        .expect("food-funded meadow document");
    let document = ScenarioDocumentV1::parse_toml(&bytes).expect("versioned scenario");
    let defaults = serde_json::to_value(ScriptBotsConfig::default()).expect("core defaults");
    let resolved = resolve_config_layers(
        &defaults,
        &[ConfigLayerStatement {
            kind: ConfigLayerKind::File,
            label: document.id.clone(),
            fields: document.config.clone(),
        }],
    );
    let config: ScriptBotsConfig = serde_json::from_value(resolved.merged)
        .expect("scenario fields accepted by production schema");
    config.validate().expect("food-funded scenario config");
    assert_eq!(config.reproduction_rate_herbivore.to_bits(), 0);
    assert_eq!(config.reproduction_rate_carnivore.to_bits(), 0);
    assert!(config.reproduction_food_bonus > 0.0);
    assert!(config.carcass_reproduction_reward > 0.0);
    assert_eq!(config.reproduction_cooldown, 7);
    assert!(config.closed);
    assert_eq!(config.population_minimum, 0);
    assert_eq!(config.population_spawn_interval, 0);
    assert_eq!(config.food_respawn_interval, 0);
    assert_eq!(
        config.reproduction_energy_cost.to_bits(),
        config.reproduction_child_energy.to_bits()
    );
    assert!(config.food_growth_rate > 0.0);
    assert!(config.food_growth_rate < ScriptBotsConfig::default().food_growth_rate);
    assert_eq!(document.seeds, [11, 42, 137]);
    assert_eq!(
        document.envelope.expect("measurable study envelope").ticks,
        10_000
    );
    assert!(
        CATALOG.contains(&document.id.as_str()),
        "the real CLI cohort runner must consume this document"
    );
}

#[test]
fn every_catalog_scenario_satisfies_its_envelope_on_every_cohort_seed_and_replays_identically() {
    let mut validated = 0usize;
    for name in CATALOG {
        let document_path = catalog_dir().join(format!("{name}.scenario.toml"));
        let bytes = std::fs::read(&document_path)
            .unwrap_or_else(|error| panic!("catalog document {name} unreadable: {error}"));
        let document = ScenarioDocumentV1::parse_toml(&bytes)
            .unwrap_or_else(|error| panic!("catalog document {name} must validate: {error}"));
        assert_eq!(
            document.id, name,
            "catalog file name and scenario id must agree"
        );
        assert!(
            !document.seeds.is_empty(),
            "{name}: a curated scenario must declare its cohort seed schedule"
        );
        assert!(
            document.hypothesis.is_some(),
            "{name}: a curated scenario must state its intended phenomenon"
        );
        let envelope = document.envelope.clone().unwrap_or_else(|| {
            panic!("{name}: a curated scenario must declare a measurable envelope")
        });

        for &seed in &document.seeds {
            let first = run_cohort(&document_path, seed, envelope.ticks);
            assert_envelope(name, seed, &envelope, &first);

            // Replay: the identical scenario + seed must produce bit-identical science,
            // scheduled interventions included.
            let second = run_cohort(&document_path, seed, envelope.ticks);
            assert_eq!(
                first.world_digest, second.world_digest,
                "{name}/seed {seed}: rerun diverged — the scenario does not replay identically"
            );
        }
        validated += 1;
    }
    assert_eq!(
        validated,
        CATALOG.len(),
        "every catalog scenario was validated"
    );
}
