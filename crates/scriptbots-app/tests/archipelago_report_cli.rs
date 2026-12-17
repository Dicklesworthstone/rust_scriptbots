//! E2E tests for the archipelago reconstruction report CLI and per-island population conservation audit (bd-16g.5.5.5).

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fsqlite::compat::RowExt;
use scriptbots_app::BrainPreset;
use scriptbots_app::archipelago_report::{
    ReplayArchipelagoArgs, ReportArchipelagoArgs, replay_archipelago, run_archipelago_report,
};
use scriptbots_core::{AgentData, PersistenceBatch, ScriptBotsConfig, WorldState};
use scriptbots_runtime::migrator::EmigrantSelectionRule;
use scriptbots_runtime::{
    Archipelago, ArchipelagoConfig, ArchipelagoMigration, HostCoreOptions, IslandId, IslandSpec,
    RunId, Topology,
};
use scriptbots_storage::{
    ArchipelagoBarrierSink, ArchipelagoReport, Connection, RunManifestRecord, Storage,
    StorageReader,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn artifact_root() -> Result<PathBuf, std::io::Error> {
    let root = std::env::var_os("SCRIPTBOTS_TEST_ARTIFACT_ROOT")
        .map_or_else(std::env::temp_dir, PathBuf::from);
    std::fs::create_dir_all(&root)?;
    Ok(root)
}

fn retained_directory(prefix: &str) -> Result<PathBuf, std::io::Error> {
    Ok(tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(artifact_root()?)?
        .keep())
}

fn recorded_cli() -> std::process::Command {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_scriptbots-app"));
    for (name, _) in std::env::vars_os() {
        if name.as_encoded_bytes().starts_with(b"SCRIPTBOTS_")
            || name.as_encoded_bytes().starts_with(b"SB_")
        {
            command.env_remove(name);
        }
    }
    command.env("RUST_LOG", "info");
    command
}

fn retain_cli(
    directory: &std::path::Path,
    name: &str,
    command: &mut std::process::Command,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    let output = command.output()?;
    let metadata = serde_json::to_vec_pretty(&serde_json::json!({
        "command": format!("{command:?}"), "exit_code": output.status.code(),
        "stdout": format!("{name}.stdout"), "stderr": format!("{name}.stderr"),
    }))?;
    for (suffix, bytes) in [
        ("stdout", output.stdout.as_slice()),
        ("stderr", output.stderr.as_slice()),
        ("json", metadata.as_slice()),
    ] {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(format!("{name}.{suffix}")))?
            .write_all(bytes)?;
    }
    Ok(output)
}

/// Produce evidence with the actual recorder, including heterogeneous islands and real
/// migrations both before and at the terminal boundary. The replay oracle must reproduce
/// the saved science; agreement between two freshly simulated worlds is not sufficient.
fn recorded_replay_fixture(
    directory: &Path,
) -> Result<(PathBuf, serde_json::Value), Box<dyn std::error::Error>> {
    recorded_replay_with_topology(directory, &["--migration-topology", "ring"])
}

fn recorded_replay_with_topology(
    directory: &Path,
    topology: &[&str],
) -> Result<(PathBuf, serde_json::Value), Box<dyn std::error::Error>> {
    let database = directory.join("recorded.sqlite");
    let output = retain_cli(
        directory,
        "record",
        recorded_cli()
            .args(["--run-archipelago", "3", "--archipelago-ticks", "4"])
            .arg("--archipelago-db")
            .arg(&database)
            .args([
                "--threads",
                "1",
                "--brain",
                "mlp",
                "--migration-interval",
                "2",
                "--migration-selection",
                "random",
            ])
            .args(topology)
            .args([
                "--island-overlay",
                "1:{\"food_growth_rate\":0.04}",
                "--set",
                "rng_seed=42",
                "--set",
                "persistence_interval=1",
                "--set",
                "world_width=600",
                "--set",
                "world_height=600",
                "--set",
                "closed=true",
            ]),
    )?;
    assert!(
        output.status.success(),
        "real replay source recording failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(result["status"], "complete");
    assert!(result["migration_count"].as_u64().unwrap() > 0);
    assert!(
        result["islands"]
            .as_array()
            .unwrap()
            .iter()
            .all(|island| island["population"].as_u64().unwrap() > 0),
        "empty worlds cannot prove organism or migration replay"
    );
    Ok((database, result))
}

#[test]
fn custom_migration_corridor_preserves_an_isolated_control_and_replays_both_directions()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-custom-corridor-")?;
    let (database, recorded) =
        recorded_replay_with_topology(&directory, &["--migration-edge", "2:1"])?;
    let topology = serde_json::json!({"Custom": [[1, 2]]});
    assert_eq!(recorded["migration_policy"]["topology"], topology);
    let reader = StorageReader::open_finished(database.to_str().unwrap())?;
    let manifest: serde_json::Value = serde_json::from_str(&reader.run_manifest()?.manifest_json)?;
    assert_eq!(
        manifest["archipelago"]["migration_policy"]["topology"],
        topology
    );
    let mut moves: Vec<_> = reader
        .migrations()?
        .into_iter()
        .map(|m| (m.tick, m.island_id_from, m.island_id_to))
        .collect();
    moves.sort_unstable();
    assert_eq!(moves, [(2, 1, 2), (2, 2, 1), (4, 1, 2), (4, 2, 1)]);
    reader.close()?;
    let replay = replay_archipelago(&replay_args(&database, 3))?;
    assert!(replay.matched);
    assert_eq!(replay.checked_summaries, 12);
    assert_eq!(replay.checked_migrations, 4);

    rewrite_recorded_manifest(&database, |doc| {
        doc["archipelago"]["migration_policy"]["topology"] =
            serde_json::json!({"Custom": [[1, 3]]});
    })?;
    let error = replay_archipelago(&replay_args(&database, 1)).unwrap_err();
    assert!(format!("{error:#}").contains("outside the configured islands"));
    Ok(())
}

#[test]
fn trace_archipelago_follows_a_terminal_migrant_to_its_original_pedigree()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let (db, _) = recorded_replay_fixture(directory.path())?;
    let reader = StorageReader::open_finished(db.to_str().unwrap())?;
    let run_id = reader.run_id();
    let movement = reader.migrations()?.pop().expect("terminal migration");
    reader.close()?;

    let command = |island: u32, uid: u64| {
        let mut command = recorded_cli();
        command
            .arg("trace-archipelago")
            .arg(&db)
            .arg("--run-id")
            .arg(run_id.to_string())
            .arg("--island-id")
            .arg(island.to_string())
            .arg("--agent-uid")
            .arg(uid.to_string());
        command
    };
    let read_json =
        |output: std::process::Output| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(serde_json::from_slice(&output.stdout)?)
        };
    let old = read_json(command(movement.island_id_from, movement.agent_uid).output()?)?;
    let new = read_json(command(movement.island_id_to, movement.agent_uid_to).output()?)?;
    assert_eq!(new["schema"], "scriptbots.archipelago-pedigree.v1");
    assert_eq!(new["roots"], old["roots"]);
    assert!(!new["roots"].as_array().unwrap().is_empty());
    assert_eq!(new["manifest_digest"], old["manifest_digest"]);
    let last = new["nodes"].as_array().unwrap().last().unwrap();
    assert_eq!(last["identity"], new["selected"]);
    assert_eq!(last["entry"]["kind"], "migration");
    assert_eq!(last["entry"]["source"], old["selected"]);
    assert_eq!(last["entry"]["sequence"], movement.seq);
    assert_eq!(last["tick"], new["recorded_through_tick"]);

    let refused = command(movement.island_id_to, movement.agent_uid_to)
        .args(["--max-agents", "1"])
        .output()?;
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("1-identity limit"));
    assert!(
        !command(movement.island_id_to, i64::MAX as u64)
            .status()?
            .success()
    );
    Ok(())
}

#[test]
fn conservation_cli_binds_the_run_and_distinguishes_sparse_history_from_missing_evidence()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let (db, _) = recorded_replay_fixture(directory.path())?;
    let path = db.to_str().unwrap();
    let reader = StorageReader::open(path)?;
    let recorded = reader.run_id();
    reader.close()?;
    let sparse = RunId::new(u128::MAX - 3);
    assert_ne!(recorded, sparse);
    Storage::append_run(path, RunManifestRecord::unattributed(sparse))?.close()?;
    let json = directory.path().join("audit.json");
    let run = |selected: Option<RunId>| -> Result<bool, Box<dyn std::error::Error>> {
        let mut cmd = recorded_cli();
        cmd.arg("report-archipelago")
            .arg(&db)
            .arg("--verify-conservation")
            .arg("--json")
            .arg(&json);
        if let Some(id) = selected {
            cmd.arg("--run-id").arg(id.to_string());
        }
        Ok(cmd.output()?.status.success())
    };
    let read = || -> Result<ArchipelagoReport, Box<dyn std::error::Error>> {
        Ok(serde_json::from_slice(&std::fs::read(&json)?)?)
    };
    assert!(!run(None)?);
    assert!(!json.exists());
    assert!(run(Some(recorded))?);
    assert_eq!(read()?.run_id, recorded);
    assert!(!run(Some(sparse))?);
    let empty = read()?;
    assert_eq!(empty.run_id, sparse);
    assert!(empty.conservation_audit.coverage.is_empty());
    assert!(!empty.conservation_audit.passed);

    let conn = Connection::open(path)?;
    for tick in [20_i64, 200] {
        conn.execute_with_params(
            "INSERT INTO tick_summaries
             (run_id, tick, epoch, closed, agent_count, births, deaths, total_energy, average_energy, average_health, island_id)
             VALUES (?1, ?2, 0, 1, 0, 0, 0, 0.0, 0.0, 0.0, 9)",
            &[sparse.to_string().into(), tick.into()],
        )?;
    }
    conn.close()?;
    assert!(
        run(Some(sparse))?,
        "two sparse endpoints define one valid interval"
    );
    let sparse_audit = read()?.conservation_audit;
    assert_eq!(sparse_audit.required_terminal_tick, None);
    assert_eq!(sparse_audit.total_ticks_checked, 1);
    assert_eq!(sparse_audit.coverage[0].first_tick, Some(20));
    assert_eq!(sparse_audit.coverage[0].last_tick, Some(200));

    let conn = Connection::open(path)?;
    conn.execute_with_params(
        "DELETE FROM tick_summaries WHERE run_id = ?1 AND
         (island_id = 0 OR (island_id = 1 AND tick = 2))",
        &[recorded.to_string().into()],
    )?;
    conn.close()?;
    assert!(!run(Some(recorded))?);
    let damaged = read()?.conservation_audit;
    assert_eq!(damaged.required_terminal_tick, Some(4));
    assert_eq!(damaged.total_islands_checked, 2);
    assert_eq!(damaged.coverage[0].summary_count, 0);
    assert!(
        damaged.coverage[0]
            .gaps
            .contains(&scriptbots_storage::ConservationCoverageGap::NoInterval)
    );
    assert!(
        damaged.coverage[1]
            .gaps
            .contains(&scriptbots_storage::ConservationCoverageGap::IncompleteRecordedTicks)
    );
    assert!(damaged.coverage[2].gaps.is_empty());
    assert!(run(Some(sparse))?, "another run's damage is isolated");
    Ok(())
}

fn replay_args(database: &Path, threads: usize) -> ReplayArchipelagoArgs {
    ReplayArchipelagoArgs {
        db: database.to_owned(),
        run_id: None,
        brain: BrainPreset::Mlp,
        threads: NonZeroUsize::new(threads).expect("positive test thread budget"),
        max_island_transitions: NonZeroU64::new(12).expect("three islands times four ticks"),
    }
}

/// Preserve a valid outer manifest digest so negative controls actually exercise the
/// recorded-archipelago contract instead of stopping at a stale checksum.
fn rewrite_recorded_manifest(
    database: &Path,
    change: impl FnOnce(&mut serde_json::Value),
) -> Result<(), Box<dyn std::error::Error>> {
    let reader = StorageReader::open_finished(database.to_str().unwrap())?;
    let mut record = reader.run_manifest()?;
    reader.close()?;
    let mut manifest: serde_json::Value = serde_json::from_str(&record.manifest_json)?;
    change(&mut manifest);
    record.manifest_json = serde_json::to_string(&manifest)?;
    let digest = record.manifest_digest()?;
    let connection = Connection::open(database.to_str().unwrap())?;
    connection.execute_with_params(
        "UPDATE runs SET manifest_json = ?1, manifest_digest = ?2 WHERE run_id = ?3",
        &[
            record.manifest_json.clone().into(),
            digest.clone().into(),
            record.run_id.to_string().into(),
        ],
    )?;
    let observed = connection.query_row_with_params(
        "SELECT manifest_json, manifest_digest FROM runs WHERE run_id = ?1",
        &[record.run_id.to_string().into()],
    )?;
    assert_eq!(observed.get_typed::<String>(0)?, record.manifest_json);
    assert_eq!(observed.get_typed::<String>(1)?, digest);
    connection.close()?;
    Ok(())
}

#[test]
fn recorded_archipelago_replay_reexecutes_all_islands_and_real_migrations_read_only()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-recorded-replay-")?;
    let (database, recorded) = recorded_replay_fixture(&directory)?;
    let reader = StorageReader::open_finished(database.to_str().unwrap())?;
    let manifest = reader.run_manifest()?;
    let migrations = reader.migrations()?;
    assert_eq!(migrations.first().unwrap().tick, 2);
    assert_eq!(migrations.last().unwrap().tick, 4);
    assert!(reader.archipelago_report()?.conservation_audit.passed);
    reader.close()?;
    let connection = Connection::open(database.to_str().unwrap())?;
    let event_count: i64 = connection
        .query_row("SELECT COUNT(*) FROM replay_events")?
        .get_typed(0)?;
    let digest_count: i64 = connection
        .query_row("SELECT COUNT(*) FROM replay_events WHERE event_type = 'world_digest'")?
        .get_typed(0)?;
    connection.close()?;
    assert_eq!(
        digest_count, 12,
        "each island and tick must have its own anchor"
    );
    assert!(
        event_count > digest_count,
        "the replay must compare non-digest events too"
    );
    let source_bytes = std::fs::read(&database)?;

    for threads in [1, 3] {
        let actual = serde_json::to_value(replay_archipelago(&replay_args(&database, threads))?)?;
        assert_eq!(actual["matched"], true);
        assert_eq!(actual["run_id"], serde_json::to_value(manifest.run_id)?);
        assert_eq!(actual["manifest_digest"], manifest.manifest_digest()?);
        assert_eq!(actual["recorded_ticks"], 4);
        assert_eq!(actual["verified_through_tick"], 4);
        assert_eq!(actual["island_count"], 3);
        assert_eq!(actual["checked_summaries"], 12);
        assert_eq!(actual["checked_digest_events"], digest_count);
        assert_eq!(actual["checked_replay_events"], event_count);
        assert_eq!(actual["checked_migrations"], recorded["migration_count"]);
        assert!(actual["first_divergence"].is_null());
        assert_eq!(std::fs::read(&database)?, source_bytes);
    }

    let output = retain_cli(
        &directory,
        "replay",
        recorded_cli()
            .arg("replay-archipelago")
            .arg(&database)
            .args([
                "--brain",
                "mlp",
                "--threads",
                "3",
                "--max-island-transitions",
                "12",
            ]),
    )?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(actual["matched"], true);
    assert_eq!(actual["checked_summaries"], 12);
    assert_eq!(actual["checked_digest_events"], 12);
    assert_eq!(actual["checked_migrations"], recorded["migration_count"]);
    assert_eq!(std::fs::read(&database)?, source_bytes);
    Ok(())
}

#[test]
fn recorded_scenarios_replay_and_resume_across_same_tick_patches_and_migration()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-scheduled-scenarios-")?;
    let launch = r#"schema = "scriptbots.scenario.v1"
schema_version = 1
id = "archipelago-scheduled-boundaries"
[config]
world_width = 600
world_height = 600
closed = true
persistence_interval = 1
[[interventions]]
tick = 0
set = { food_growth_rate = 0.03 }
"#;
    let suffix = r#"
[[interventions]]
tick = 2
set = { metabolism_drain = 0.02 }
[[interventions]]
tick = 2
set = { metabolism_drain = 0.08 }
[[interventions]]
tick = 3
set = { food_growth_rate = 0.01 }
"#;
    let baseline_scenario = directory.join("baseline.scenario.toml");
    let treatment_scenario = directory.join("scheduled.scenario.toml");
    std::fs::write(&baseline_scenario, launch)?;
    std::fs::write(&treatment_scenario, format!("{launch}{suffix}"))?;
    let mut runs = Vec::new();
    for (name, ticks, scenario) in [
        ("baseline", "4", &baseline_scenario),
        ("prefix", "2", &treatment_scenario),
        ("uninterrupted", "4", &treatment_scenario),
    ] {
        let database = directory.join(format!("{name}.sqlite"));
        let checkpoint = directory.join(format!("{name}.checkpoint"));
        let output = retain_cli(
            &directory,
            name,
            recorded_cli()
                .args(["--run-archipelago", "3", "--archipelago-ticks", ticks])
                .arg("--archipelago-db")
                .arg(&database)
                .arg("--archipelago-checkpoint")
                .arg(&checkpoint)
                .arg("--scenario")
                .arg(scenario)
                .args([
                    "--threads",
                    "1",
                    "--brain",
                    "mlp",
                    "--migration-interval",
                    "2",
                    "--migration-selection",
                    "random",
                    "--island-overlay",
                    "1:{\"metabolism_drain\":0.001}",
                    "--set",
                    "rng_seed=42",
                ]),
        )?;
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(
            result["scenario_schedule"],
            "scriptbots.owner-config-schedule.v1"
        );
        assert_eq!(
            result["scheduled_patch_count"],
            if name == "baseline" { 1 } else { 4 }
        );
        assert!(result["migration_count"].as_u64().unwrap() > 0);
        runs.push((database, checkpoint, result));
    }

    let baseline = StorageReader::open_finished(runs[0].0.to_str().unwrap())?;
    let uninterrupted = StorageReader::open_finished(runs[2].0.to_str().unwrap())?;
    let manifest: serde_json::Value =
        serde_json::from_str(&uninterrupted.run_manifest()?.manifest_json)?;
    assert_eq!(
        manifest["scenario"]["interventions"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let launch_config: ScriptBotsConfig =
        serde_json::from_value(manifest["archipelago"]["islands"][1]["effective_config"].clone())?;
    assert_eq!(launch_config.metabolism_drain, 0.001_f32);
    for island in 0..3 {
        let baseline = baseline.recent_tick_page(4, Some(IslandId(island)))?;
        let actual = uninterrupted.recent_tick_page(4, Some(IslandId(island)))?;
        assert_eq!(actual.ticks.len(), 4);
        assert_eq!(actual.ticks[..2], baseline.ticks[..2]);
        assert!(
            actual.ticks[2].total_energy < baseline.ticks[2].total_energy,
            "the final same-boundary drain must first affect science tick 3 on island {island}"
        );
    }
    baseline.close()?;
    uninterrupted.close()?;
    let source_database = std::fs::read(&runs[1].0)?;
    let source_checkpoint = std::fs::read(&runs[1].1)?;
    let recorded_bytes = std::fs::read(&runs[2].0)?;
    for threads in [1, 3] {
        let replay = replay_archipelago(&replay_args(&runs[2].0, threads))?;
        assert!(replay.matched);
        assert_eq!(replay.checked_summaries, 12);
        assert_eq!(replay.checked_digest_events, 12);
        assert_eq!(
            replay.checked_migrations,
            runs[2].2["migration_count"].as_u64().unwrap()
        );
        assert_eq!(std::fs::read(&runs[2].0)?, recorded_bytes);
    }

    let output = retain_cli(
        &directory,
        "continued",
        recorded_cli()
            .arg("continue-archipelago")
            .arg(&runs[1].1)
            .args(["--barriers", "2", "--brain", "mlp", "--threads", "3"])
            .arg("--output")
            .arg(directory.join("continued.checkpoint")),
    )?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let continued: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    for (actual, expected) in continued["islands"]
        .as_array()
        .unwrap()
        .iter()
        .zip(runs[2].2["islands"].as_array().unwrap())
    {
        assert_eq!(actual["digest"], expected["digest"]);
        assert_eq!(actual["population"], expected["population"]);
    }
    assert_eq!(
        continued["migration_count"].as_u64().unwrap(),
        runs[2].2["migration_count"].as_u64().unwrap()
            - runs[1].2["migration_count"].as_u64().unwrap()
    );
    assert_eq!(std::fs::read(&runs[1].0)?, source_database);
    assert_eq!(std::fs::read(&runs[1].1)?, source_checkpoint);

    // Recompute the outer manifest checksum so these controls reach the execution
    // contract and scientific comparisons instead of merely failing a stale hash.
    for name in ["changed-value", "changed-boundary", "missing-contract"] {
        let changed = directory.join(format!("{name}.sqlite"));
        std::fs::copy(&runs[2].0, &changed)?;
        rewrite_recorded_manifest(&changed, |manifest| match name {
            "changed-value" => {
                manifest["scenario"]["interventions"][2]["set"]["metabolism_drain"] = 0.04.into();
            }
            "changed-boundary" => {
                manifest["scenario"]["interventions"][2]["tick"] = 3.into();
            }
            "missing-contract" => {
                manifest["archipelago"]
                    .as_object_mut()
                    .unwrap()
                    .remove("scenario_schedule");
            }
            _ => unreachable!(),
        })?;
        let changed_bytes = std::fs::read(&changed)?;
        if name == "missing-contract" {
            assert!(replay_archipelago(&replay_args(&changed, 1)).is_err());
        } else {
            let replay = replay_archipelago(&replay_args(&changed, 1))?;
            assert!(
                !replay.matched,
                "{name} must change the scientific evidence"
            );
            assert_eq!(replay.verified_through_tick, 2);
        }
        assert_eq!(std::fs::read(changed)?, changed_bytes);
    }
    Ok(())
}

#[test]
fn recorded_archipelago_replay_reports_the_first_changed_scientific_observation()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-replay-divergence-")?;
    let (database, _) = recorded_replay_fixture(&directory)?;
    let original = std::fs::read(&database)?;
    for (name, tick, island) in [
        ("summary", 3_u64, Some(1_u32)),
        ("digest", 3, Some(1)),
        ("action", 3, Some(1)),
        ("migration", 4, None),
    ] {
        let changed = directory.join(format!("{name}.sqlite"));
        std::fs::copy(&database, &changed)?;
        let connection = Connection::open(changed.to_str().unwrap())?;
        match name {
            "summary" => {
                let previous: i64 = connection
                    .query_row(
                        "SELECT agent_count FROM tick_summaries WHERE island_id = 1 AND tick = 3",
                    )?
                    .get_typed(0)?;
                connection.execute_with_params(
                    "UPDATE tick_summaries SET agent_count = ?1 WHERE island_id = 1 AND tick = 3",
                    &[(previous + 1).into()],
                )?;
                let actual: i64 = connection
                    .query_row(
                        "SELECT agent_count FROM tick_summaries WHERE island_id = 1 AND tick = 3",
                    )?
                    .get_typed(0)?;
                assert_eq!(actual, previous + 1);
            }
            "digest" | "action" => {
                let event_type = if name == "digest" {
                    "world_digest"
                } else {
                    "action"
                };
                let row = connection.query_row_with_params(
                    "SELECT seq, payload FROM replay_events
                     WHERE island_id = 1 AND tick = 3 AND event_type = ?1
                     ORDER BY seq ASC LIMIT 1",
                    &[event_type.into()],
                )?;
                let sequence: i64 = row.get_typed(0)?;
                let previous: String = row.get_typed(1)?;
                let mut payload: serde_json::Value = serde_json::from_str(&previous)?;
                if name == "digest" {
                    payload["overall"] = if payload["overall"] == "0000000000000000" {
                        "1111111111111111".into()
                    } else {
                        "0000000000000000".into()
                    };
                } else {
                    payload["left_wheel"] = if payload["left_wheel"].as_f64() == Some(0.0) {
                        0.25.into()
                    } else {
                        0.0.into()
                    };
                }
                let changed_payload = serde_json::to_string(&payload)?;
                assert_ne!(changed_payload, previous);
                connection.execute_with_params(
                    "UPDATE replay_events SET payload = ?1
                     WHERE island_id = 1 AND tick = 3 AND seq = ?2",
                    &[changed_payload.clone().into(), sequence.into()],
                )?;
                let actual: String = connection
                    .query_row_with_params(
                        "SELECT payload FROM replay_events WHERE island_id = 1 AND tick = 3 AND seq = ?1",
                        &[sequence.into()],
                    )?
                    .get_typed(0)?;
                assert_eq!(actual, changed_payload);
            }
            "migration" => {
                let previous: i64 = connection
                    .query_row("SELECT agent_uid_to FROM migrations WHERE tick = 4 AND seq = 0")?
                    .get_typed(0)?;
                connection.execute_with_params(
                    "UPDATE migrations SET agent_uid_to = ?1 WHERE tick = 4 AND seq = 0",
                    &[(previous + 1_000_000).into()],
                )?;
                let actual: i64 = connection
                    .query_row("SELECT agent_uid_to FROM migrations WHERE tick = 4 AND seq = 0")?
                    .get_typed(0)?;
                assert_eq!(actual, previous + 1_000_000);
            }
            _ => unreachable!("fixed mutation cases"),
        }
        connection.close()?;
        let changed_bytes = std::fs::read(&changed)?;
        assert_ne!(changed_bytes, original);
        let actual = serde_json::to_value(replay_archipelago(&replay_args(&changed, 1))?)?;
        assert_eq!(actual["matched"], false, "{name} was not detected");
        assert_eq!(actual["verified_through_tick"], tick - 1, "{name}");
        let first = &actual["first_divergence"];
        assert_eq!(first["tick"], tick, "{name}");
        if let Some(island) = island {
            assert_eq!(first["island_id"], island, "{name}");
        }
        let component = first["component"]
            .as_str()
            .expect("typed divergence component");
        assert!(
            match name {
                "summary" => component.contains("summary"),
                "digest" => component.contains("digest") || component.contains("replay"),
                "action" => component.contains("replay"),
                "migration" => component.contains("migration"),
                _ => false,
            },
            "{name} was classified as {component}"
        );
        assert_ne!(first["expected"], first["actual"], "{name}");
        let recent = first["recent_migrations"]
            .as_array()
            .expect("migration context");
        assert!(
            !recent.is_empty() && recent.len() <= 3,
            "{name}: {recent:?}"
        );
        assert!(
            recent
                .iter()
                .all(|movement| movement["tick"].as_u64().unwrap() <= tick)
        );
        assert_eq!(
            std::fs::read(&changed)?,
            changed_bytes,
            "{name} rewrote its evidence"
        );

        if name == "digest" {
            let output = retain_cli(
                &directory,
                "divergence-cli",
                recorded_cli()
                    .arg("replay-archipelago")
                    .arg(&changed)
                    .args(["--brain", "mlp", "--threads", "1"]),
            )?;
            assert!(
                !output.status.success(),
                "CLI accepted an observed digest difference"
            );
            let reported: serde_json::Value = serde_json::from_slice(&output.stdout)?;
            assert_eq!(reported["matched"], false);
            assert_eq!(reported["first_divergence"]["tick"], 3);
            assert_eq!(reported["first_divergence"]["island_id"], 1);
            assert_eq!(std::fs::read(&changed)?, changed_bytes);
        }
        assert_eq!(std::fs::read(&database)?, original);
    }
    Ok(())
}

#[test]
fn recorded_archipelago_replay_refuses_incomplete_scope_and_incoherent_manifest()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-replay-refusals-")?;
    let (database, _) = recorded_replay_fixture(&directory)?;
    let original = std::fs::read(&database)?;

    for (name, mutation, observation, expected) in [
        (
            "missing-summary",
            "DELETE FROM tick_summaries WHERE island_id = 1 AND tick = 2",
            "SELECT COUNT(*) FROM tick_summaries WHERE island_id = 1 AND tick = 2",
            0_i64,
        ),
        (
            "missing-digest",
            "DELETE FROM replay_events WHERE island_id = 1 AND tick = 2 AND event_type = 'world_digest'",
            "SELECT COUNT(*) FROM replay_events WHERE event_type = 'world_digest'",
            11,
        ),
        (
            "foreign-island",
            "UPDATE replay_events SET island_id = 99 WHERE island_id = 1 AND tick = 3 AND event_type = 'world_digest'",
            "SELECT COUNT(*) FROM replay_events WHERE island_id = 99",
            1,
        ),
        (
            "malformed-event",
            "UPDATE replay_events SET payload = '{' WHERE island_id = 1 AND tick = 3 AND event_type = 'world_digest'",
            "SELECT COUNT(*) FROM replay_events WHERE payload = '{'",
            1,
        ),
    ] {
        let changed = directory.join(format!("{name}.sqlite"));
        std::fs::copy(&database, &changed)?;
        let connection = Connection::open(changed.to_str().unwrap())?;
        connection.execute(mutation)?;
        assert_eq!(
            connection.query_row(observation)?.get_typed::<i64>(0)?,
            expected
        );
        connection.close()?;
        let changed_bytes = std::fs::read(&changed)?;
        let result = replay_archipelago(&replay_args(&changed, 1));
        assert!(
            result.is_err(),
            "{name} must refuse incomplete or malformed evidence"
        );
        assert_eq!(std::fs::read(changed)?, changed_bytes);
    }

    for name in [
        "missing-archipelago",
        "unknown-schema",
        "wrong-summary-phase",
        "wrong-root-seed",
    ] {
        let changed = directory.join(format!("{name}.sqlite"));
        std::fs::copy(&database, &changed)?;
        rewrite_recorded_manifest(&changed, |manifest| match name {
            "missing-archipelago" => {
                manifest.as_object_mut().unwrap().remove("archipelago");
            }
            "unknown-schema" => {
                manifest["archipelago"]["schema"] = "scriptbots.recorded-archipelago.v999".into()
            }
            "wrong-summary-phase" => {
                manifest["archipelago"]["tick_summary_phase"] = "after_migration".into()
            }
            "wrong-root-seed" => manifest["archipelago"]["root_seed"] = 43.into(),
            _ => unreachable!("fixed manifest mutations"),
        })?;
        let changed_bytes = std::fs::read(&changed)?;
        assert!(
            replay_archipelago(&replay_args(&changed, 1)).is_err(),
            "{name} must not manufacture a reproducible launch"
        );
        assert_eq!(std::fs::read(changed)?, changed_bytes);
    }

    let mut too_small = replay_args(&database, 1);
    too_small.max_island_transitions = NonZeroU64::new(11).unwrap();
    assert!(
        replay_archipelago(&too_small).is_err(),
        "the total island workload must be bounded"
    );
    let mut wrong_brain = replay_args(&database, 1);
    wrong_brain.brain = BrainPreset::Assembly;
    assert!(
        replay_archipelago(&wrong_brain).is_err(),
        "a different registry cannot replay the run"
    );
    let mut unknown_run = replay_args(&database, 1);
    unknown_run.run_id = Some(RunId::new(u128::MAX));
    assert!(replay_archipelago(&unknown_run).is_err());
    assert_eq!(std::fs::read(&database)?, original);

    let output = retain_cli(
        &directory,
        "bounded-cli",
        recorded_cli()
            .arg("replay-archipelago")
            .arg(&database)
            .args(["--brain", "mlp", "--max-island-transitions", "11"]),
    )?;
    assert!(!output.status.success());
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
        assert_ne!(value["matched"], true);
    }
    assert_eq!(std::fs::read(&database)?, original);

    let absent = directory.join("absent.sqlite");
    let output = retain_cli(
        &directory,
        "absent-cli",
        recorded_cli()
            .arg("replay-archipelago")
            .arg(&absent)
            .args(["--brain", "mlp"]),
    )?;
    assert!(!output.status.success());
    assert!(
        !absent.exists(),
        "read-only replay must not create its missing input"
    );
    Ok(())
}

#[test]
fn recorded_archipelago_replay_requires_explicit_run_selection_and_ignores_foreign_rows()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-replay-run-selection-")?;
    let (database, recorded) = recorded_replay_fixture(&directory)?;
    let reader = StorageReader::open_finished(database.to_str().unwrap())?;
    let source_run = reader.run_id();
    reader.close()?;
    let unrelated_run = RunId::new(u128::MAX - 1);
    assert_ne!(source_run, unrelated_run);
    Storage::append_run(
        database.to_str().unwrap(),
        RunManifestRecord::unattributed(unrelated_run),
    )?
    .close()?;
    let connection = Connection::open(database.to_str().unwrap())?;
    connection.execute_with_params(
        "INSERT INTO tick_summaries
         (run_id, tick, epoch, closed, agent_count, births, deaths, total_energy, average_energy, average_health, island_id)
         VALUES (?1, 9000, 0, 1, 999, 0, 0, 0.0, 0.0, 0.0, 99)",
        &[unrelated_run.to_string().into()],
    )?;
    connection.close()?;
    let source_bytes = std::fs::read(&database)?;
    assert!(replay_archipelago(&replay_args(&database, 1)).is_err());
    let mut args = replay_args(&database, 1);
    args.run_id = Some(source_run);
    let actual = serde_json::to_value(replay_archipelago(&args)?)?;
    assert_eq!(actual["matched"], true);
    assert_eq!(actual["run_id"], serde_json::to_value(source_run)?);
    assert_eq!(actual["recorded_ticks"], 4);
    assert_eq!(actual["checked_summaries"], 12);
    assert_eq!(actual["checked_digest_events"], 12);
    assert_eq!(actual["checked_migrations"], recorded["migration_count"]);
    args.run_id = Some(unrelated_run);
    assert!(
        replay_archipelago(&args).is_err(),
        "unattributed foreign run is not a replay source"
    );
    assert_eq!(std::fs::read(&database)?, source_bytes);

    let output = retain_cli(
        &directory,
        "selected-run-cli",
        recorded_cli()
            .arg("replay-archipelago")
            .arg(&database)
            .args(["--brain", "mlp", "--run-id"])
            .arg(source_run.to_string()),
    )?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(actual["matched"], true);
    assert_eq!(actual["run_id"], serde_json::to_value(source_run)?);
    assert_eq!(std::fs::read(&database)?, source_bytes);
    Ok(())
}

#[test]
fn archipelago_cli_capture_preserves_an_existing_report() -> Result<(), Box<dyn std::error::Error>>
{
    let directory = retained_directory("archipelago-capture-collision-")?;
    let report = directory.join("report.json");
    let original = br#"{"run_id":"existing-report-must-survive"}"#;
    std::fs::write(&report, original)?;
    let result = retain_cli(&directory, "report", recorded_cli().arg("--help"));
    let error = result.expect_err("capture metadata must not overwrite a report");
    assert_eq!(
        error.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(std::fs::read(report)?, original);
    Ok(())
}

#[test]
fn recorded_archipelago_checkpoint_continues_real_migrations_without_reopening_source_database()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("archipelago-checkpoint-continuation-")?;
    let mut runs = Vec::new();
    for (name, ticks) in [("prefix", "2"), ("uninterrupted", "4")] {
        let database = directory.join(format!("{name}.sqlite"));
        let checkpoint = directory.join(format!("{name}.checkpoint"));
        let mut command = recorded_cli();
        command
            .args(["--run-archipelago", "2", "--archipelago-ticks", ticks])
            .arg("--archipelago-db")
            .arg(&database)
            .arg("--archipelago-checkpoint")
            .arg(&checkpoint)
            .args([
                "--threads",
                "1",
                "--brain",
                "mlp",
                "--migration-interval",
                "2",
                "--migration-selection",
                "random",
                "--set",
                "rng_seed=42",
                "--set",
                "persistence_interval=1",
                "--set",
                "world_width=600",
                "--set",
                "world_height=600",
                "--set",
                "closed=true",
            ]);
        let output = retain_cli(&directory, name, &mut command)?;
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(result["checkpoint"]["tick"], ticks.parse::<u64>()?);
        assert_eq!(result["checkpoint"]["file_synced"], true);
        let bytes = std::fs::read(&checkpoint)?;
        assert_eq!(
            result["checkpoint"]["blake3"],
            blake3::hash(&bytes).to_hex().as_str()
        );
        let cut = scriptbots_runtime::archipelago::ArchipelagoCheckpointV1::decode(&bytes)?;
        assert_eq!(cut.island_metadata().len(), 2);
        runs.push((database, checkpoint, result, bytes));
    }
    let source_database = std::fs::read(&runs[0].0)?;
    let continued_path = directory.join("continued.checkpoint");
    let output = retain_cli(
        &directory,
        "continued",
        recorded_cli()
            .arg("continue-archipelago")
            .arg(&runs[0].1)
            .args(["--barriers", "2", "--brain", "mlp", "--threads", "2"])
            .arg("--output")
            .arg(&continued_path),
    )?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let continued: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(continued["source_tick"], 2);
    assert_eq!(continued["source_epoch"], 2);
    assert_eq!(continued["tick"], 4);
    assert_eq!(continued["epoch"], 4);
    assert_eq!(continued["island_transitions"], 4);
    assert_eq!(continued["rayon_threads"], 2);
    assert_eq!(continued["science_database_continued"], false);
    assert_eq!(continued["host_journal"], "committed_volatile");
    assert_eq!(std::fs::read(&runs[0].0)?, source_database);
    assert_eq!(std::fs::read(&runs[0].1)?, runs[0].3);
    let prefix_moves = runs[0].2["migration_count"].as_u64().unwrap();
    let total_moves = runs[1].2["migration_count"].as_u64().unwrap();
    assert!(prefix_moves > 0 && total_moves > prefix_moves);
    assert_eq!(continued["migration_count"], total_moves - prefix_moves);
    let continued_islands = continued["islands"].as_array().unwrap();
    let uninterrupted_islands = runs[1].2["islands"].as_array().unwrap();
    assert_eq!(continued_islands.len(), 2);
    assert_eq!(uninterrupted_islands.len(), 2);
    for (actual, oracle) in continued_islands.iter().zip(uninterrupted_islands) {
        assert_eq!(actual["island_id"], oracle["island_id"]);
        assert_eq!(
            actual["digest"], oracle["digest"],
            "all scientific digest components must continue exactly"
        );
        assert_eq!(actual["population"], oracle["population"]);
        assert!(actual["population"].as_u64().unwrap() > 0);
    }
    // An exclusive output and a mismatched executable registry must refuse without changing
    // the saved source. The original checkpoint remains a usable retry point after both.
    let saved_bytes = std::fs::read(&continued_path)?;
    let refused = retain_cli(
        &directory,
        "existing-output",
        recorded_cli()
            .arg("continue-archipelago")
            .arg(&runs[0].1)
            .args(["--barriers", "1", "--brain", "mlp"])
            .arg("--output")
            .arg(&continued_path),
    )?;
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("already exists"));
    assert_eq!(std::fs::read(&continued_path)?, saved_bytes);
    let mismatched_path = directory.join("wrong-registry.checkpoint");
    let refused = retain_cli(
        &directory,
        "wrong-registry",
        recorded_cli()
            .arg("continue-archipelago")
            .arg(&runs[0].1)
            .args(["--barriers", "1", "--brain", "assembly"])
            .arg("--output")
            .arg(&mismatched_path),
    )?;
    assert!(!refused.status.success());
    assert!(!mismatched_path.exists());
    assert_eq!(std::fs::read(&runs[0].1)?, runs[0].3);
    let next_path = directory.join("continued-again.checkpoint");
    let output = retain_cli(
        &directory,
        "continued-again",
        recorded_cli()
            .arg("continue-archipelago")
            .arg(&continued_path)
            .args(["--barriers", "1", "--brain", "mlp"])
            .arg("--output")
            .arg(&next_path),
    )?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let next: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(next["source_tick"], 4);
    assert_eq!(next["tick"], 5);
    assert_eq!(next["epoch"], 5);
    Ok(())
}

#[test]
fn recorded_archipelago_cli_executes_the_declared_spread_or_grid_founders()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("recorded-archipelago-founders-")?;
    let scenario = directory.join("fixed-grid.toml");
    std::fs::write(
        &scenario,
        "schema = \"scriptbots.scenario.v1\"\nschema_version = 1\nid = \"grid-founders\"\n",
    )?;
    let grid_positions: Vec<_> = [60.0_f64, 180.0, 300.0, 420.0]
        .into_iter()
        .flat_map(|y| {
            [60.0_f64, 180.0, 300.0, 420.0]
                .into_iter()
                .map(move |x| (x.to_bits(), y.to_bits()))
        })
        .collect();
    let mut spread_observation = None;
    for (name, recipe) in [
        ("spread", scriptbots_app::FounderRecipe::Spread),
        ("spread-repeat", scriptbots_app::FounderRecipe::Spread),
        ("scenario-grid", scriptbots_app::FounderRecipe::CornerGrid),
    ] {
        let database = directory.join(format!("{name}.sqlite"));
        let mut command = recorded_cli();
        command
            .args(["--run-archipelago", "2", "--archipelago-ticks", "1"])
            .arg("--archipelago-db")
            .arg(&database)
            .args([
                "--threads",
                "1",
                "--brain",
                "mlp",
                "--set",
                "rng_seed=42",
                "--set",
                "persistence_interval=1",
                "--set",
                "world_width=600",
                "--set",
                "world_height=600",
                "--set",
                "closed=true",
            ]);
        if recipe == scriptbots_app::FounderRecipe::CornerGrid {
            command.arg("--scenario").arg(&scenario);
        }
        let output = retain_cli(&directory, name, &mut command)?;
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(result["status"], "complete");
        let reader = StorageReader::open(database.to_str().unwrap())?;
        let manifest: serde_json::Value =
            serde_json::from_str(&reader.run_manifest()?.manifest_json)?;
        assert_eq!(
            manifest["scenario"]["population_recipe"],
            format!("{};brain=mlp", recipe.id())
        );
        let audit = reader.archipelago_report()?.conservation_audit;
        assert!(!audit.passed, "a single barrier provides a baseline only");
        assert_eq!(audit.total_ticks_checked, 0);
        assert!(audit.breaches.is_empty());
        reader.close()?;

        // Birth positions are the original tick-zero observations, before motion
        // or migration. Reading them avoids inferring founders from a final count.
        let connection = Connection::open(database.to_str().unwrap())?;
        let births = connection.query(
            "SELECT island_id, agent_uid, position_x, position_y FROM births
             WHERE tick = 0 AND origin = 'seeded' ORDER BY island_id, agent_uid",
        )?;
        let mut positions = BTreeMap::<i64, Vec<(u64, u64)>>::new();
        for row in births {
            let island: i64 = row.get_typed(0)?;
            let uid: i64 = row.get_typed(1)?;
            let x: f64 = row.get_typed(2)?;
            let y: f64 = row.get_typed(3)?;
            assert!((0.0..600.0).contains(&x) && (0.0..600.0).contains(&y));
            let island_positions = positions.entry(island).or_default();
            assert_eq!(uid, i64::try_from(island_positions.len())? + 1);
            island_positions.push((x.to_bits(), y.to_bits()));
        }
        connection.close()?;
        assert_eq!(positions.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
        match recipe {
            scriptbots_app::FounderRecipe::Spread => {
                for observed in positions.values() {
                    assert_eq!(observed.len(), scriptbots_app::SPREAD_FOUNDER_COUNT);
                    assert_eq!(
                        observed
                            .iter()
                            .collect::<std::collections::BTreeSet<_>>()
                            .len(),
                        observed.len()
                    );
                }
                assert_ne!(positions[&0], positions[&1]);
                let observed = (positions, result["islands"].clone());
                if let Some(reference) = &spread_observation {
                    assert_eq!(reference, &observed, "seeded founder science must repeat");
                } else {
                    spread_observation = Some(observed);
                }
            }
            scriptbots_app::FounderRecipe::CornerGrid => {
                for observed in positions.values() {
                    assert_eq!(observed, &grid_positions);
                }
            }
        }
        assert_eq!(result["founder_recipe"], recipe.id());
        assert_eq!(manifest["archipelago"]["founder_recipe"], recipe.id());
    }
    Ok(())
}

#[test]
fn recorded_archipelago_cli_persists_every_island_and_tick()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("recorded-archipelago-")?;
    println!(
        "recorded archipelago CLI artifacts: {}",
        directory.display()
    );
    let database = directory.join("run.sqlite");
    let mut command = recorded_cli();
    command
        .args([
            "--run-archipelago",
            "3",
            "--archipelago-ticks",
            "4",
            "--archipelago-db",
        ])
        .arg(&database)
        .args([
            "--threads",
            "1",
            "--brain",
            "mlp",
            "--set",
            "rng_seed=42",
            "--set",
            "persistence_interval=1",
            "--set",
            "world_width=600",
            "--set",
            "world_height=600",
            "--set",
            "closed=true",
        ]);
    let output = retain_cli(&directory, "run", &mut command)?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(result["status"], "complete");
    assert_eq!(result["ticks"], 4);
    assert_eq!(result["island_count"], 3);
    assert_eq!(result["host_journal"], "committed_volatile");
    assert_eq!(result["migration"], "disabled");
    assert_eq!(result["migration_count"], 0);
    assert!(result["migration_policy"].is_null());
    let digests: std::collections::BTreeSet<_> = result["islands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|island| island["digest"]["overall"].as_str().unwrap())
        .collect();
    assert_eq!(
        digests.len(),
        3,
        "all island identities must affect the observed science"
    );
    let energies: std::collections::BTreeSet<_> = result["islands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|island| island["total_energy"].as_f64().unwrap().to_bits())
        .collect();
    assert_eq!(
        energies.len(),
        3,
        "the stored-label comparison needs different observed energies on every island"
    );
    let reader = StorageReader::open(database.to_str().unwrap())?;
    assert_eq!(reader.max_tick()?, Some(4));
    let watermarks = reader.persistence_watermarks()?;
    assert_eq!(watermarks.admitted.unwrap().get(), 4);
    assert_eq!(watermarks.admitted, watermarks.applied);
    assert_eq!(watermarks.applied, watermarks.durable);
    assert_eq!(
        result["watermarks"]["durable"],
        watermarks.durable.unwrap().get()
    );
    let manifest = reader.run_manifest()?;
    let manifest_json: serde_json::Value = serde_json::from_str(&manifest.manifest_json)?;
    assert_eq!(manifest_json["archipelago"]["root_seed"], 42);
    assert_eq!(
        manifest_json["archipelago"]["islands"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        manifest.source_revision.as_deref(),
        result["source"].as_str()
    );
    if let Ok(expected) = std::env::var("SCRIPTBOTS_EXPECTED_COMMIT") {
        assert_eq!(result["source"].as_str(), Some(expected.as_str()));
    }
    let islands = reader.archipelago_islands()?;
    assert_eq!(islands.len(), 3);
    for island in &islands {
        let history = reader.island_history(island.island_id)?;
        assert_eq!(
            history
                .points
                .iter()
                .map(|point| point.tick)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert!(history.points.iter().all(|point| point.agent_count > 0));
        let observed = result["islands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["island_id"] == island.island_id)
            .unwrap();
        let final_point = history.points.last().unwrap();
        assert_eq!(observed["population"], final_point.agent_count);
        assert_eq!(
            observed["total_energy"].as_f64().unwrap().to_bits(),
            final_point.total_energy.to_bits(),
            "stored island labels must match the actual host summary, not merely remain distinct"
        );
    }
    reader.close()?;

    let connection = Connection::open(database.to_str().unwrap())?;
    let mut observations = Vec::new();
    for table in ["tick_summaries", "agents", "metrics", "replay_events"] {
        let rows = connection.query(&format!("SELECT tick, COUNT(DISTINCT island_id), COUNT(*) FROM {table} GROUP BY tick ORDER BY tick"))?;
        assert_eq!(rows.len(), 4, "{table} must carry all four ticks");
        for (index, row) in rows.iter().enumerate() {
            let tick: i64 = row.get_typed(0)?;
            let distinct: i64 = row.get_typed(1)?;
            let count: i64 = row.get_typed(2)?;
            assert_eq!(tick, i64::try_from(index)? + 1);
            assert_eq!(
                distinct, 3,
                "{table} at tick {tick} collapsed island attribution"
            );
            assert!(count >= distinct);
            observations.push(serde_json::json!({"table":table, "tick":tick, "distinct_islands":distinct,"rows":count}));
        }
    }
    let founders = connection.query(
        "SELECT island_id, COUNT(*) FROM births WHERE tick = 0 GROUP BY island_id ORDER BY island_id",
    )?;
    let genomes = connection.query(
        "SELECT island_id, COUNT(*), COUNT(DISTINCT agent_uid) FROM genomes
         WHERE created_at_tick = 0 GROUP BY island_id ORDER BY island_id",
    )?;
    assert_eq!(founders.len(), 3);
    assert_eq!(
        genomes.len(),
        founders.len(),
        "founder genomes must survive local UID collisions"
    );
    for (births, genomes) in founders.iter().zip(&genomes) {
        let island: i64 = births.get_typed(0)?;
        let count: i64 = births.get_typed(1)?;
        assert!(count > 0);
        assert_eq!(genomes.get_typed::<i64>(0)?, island);
        assert_eq!(genomes.get_typed::<i64>(1)?, count);
        assert_eq!(genomes.get_typed::<i64>(2)?, count);
        observations.push(serde_json::json!({"table":"genomes", "tick":0, "island":island, "rows":count, "founder_rows":count}));
    }
    connection.close()?;
    std::fs::write(
        directory.join("row-observations.json"),
        serde_json::to_vec_pretty(&observations)?,
    )?;

    let report_path = directory.join("archipelago-report.json");
    let report = retain_cli(
        &directory,
        "report",
        recorded_cli()
            .arg("report-archipelago")
            .arg(&database)
            .arg("--verify-conservation")
            .arg("--json")
            .arg(&report_path),
    )?;
    assert!(
        report.status.success(),
        "{}",
        String::from_utf8_lossy(&report.stderr)
    );
    let report: ArchipelagoReport = serde_json::from_slice(&std::fs::read(report_path)?)?;
    assert!(report.conservation_audit.passed);
    assert_eq!(report.conservation_audit.total_islands_checked, 3);
    assert!(report.migrations.is_empty());

    let recovery = retain_cli(
        &directory,
        "recover",
        recorded_cli().arg("--recover-storage").arg(&database),
    )?;
    assert!(
        recovery.status.success(),
        "{}",
        String::from_utf8_lossy(&recovery.stderr)
    );

    let before = blake3::hash(&std::fs::read(&database)?);
    let duplicate = retain_cli(&directory, "existing-file", &mut command)?;
    assert!(
        !duplicate.status.success(),
        "an existing run database must never be reused"
    );
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("exist"));
    assert_eq!(before, blake3::hash(&std::fs::read(&database)?));
    Ok(())
}

#[test]
fn recorded_archipelago_cli_refuses_invalid_runs_before_creating_storage()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("recorded-archipelago-refusals-")?;
    println!(
        "recorded archipelago refusal artifacts: {}",
        directory.display()
    );
    let too_many = (scriptbots_runtime::archipelago::MAX_ISLANDS + 1).to_string();
    for (name, islands, ticks, cadence, bootstrap, reason) in [
        ("empty", "0", "1", "1", "0", "island count"),
        ("too-many", too_many.as_str(), "1", "1", "0", "island count"),
        ("zero-ticks", "2", "0", "1", "0", "archipelago ticks"),
        (
            "no-persistence",
            "2",
            "1",
            "0",
            "0",
            "persistence_interval=1",
        ),
        (
            "deferred-persistence",
            "2",
            "1",
            "2",
            "0",
            "persistence_interval=1",
        ),
        ("bootstrap", "2", "1", "1", "1", "zero bootstrap"),
    ] {
        let database = directory.join(format!("{name}.sqlite"));
        let output = retain_cli(
            &directory,
            name,
            recorded_cli()
                .args([
                    "--run-archipelago",
                    islands,
                    "--archipelago-ticks",
                    ticks,
                    "--archipelago-db",
                ])
                .arg(&database)
                .args(["--set", "rng_seed=42", "--set"])
                .arg(format!("persistence_interval={cadence}"))
                .args(["--bootstrap-ticks", bootstrap]),
        )?;
        assert!(!output.status.success(), "{name} should refuse");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(reason),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !database.exists(),
            "{name} reserved a database before validation"
        );
    }
    Ok(())
}

#[test]
fn recorded_archipelago_cli_migration_persists_identity_policy_and_thread_determinism()
-> Result<(), Box<dyn std::error::Error>> {
    const ISLANDS: u32 = 4;
    const TICKS: u64 = 4;
    const INTERVAL: u64 = 2;
    let directory = retained_directory("recorded-migration-")?;
    println!("recorded migration CLI artifacts: {}", directory.display());
    for (rule, topology, stored_topology) in [
        ("random", "ring", "Ring"),
        ("fittest", "fully-connected", "FullyConnected"),
        ("youngest", "ring", "Ring"),
        ("wanderer", "fully-connected", "FullyConnected"),
    ] {
        let emigrants = if topology == "ring" { 1 } else { 2 };
        let expected_edges: std::collections::BTreeSet<_> = (0..ISLANDS)
            .flat_map(|from| (0..ISLANDS).map(move |to| (from, to)))
            .filter(|&(from, to)| {
                from != to
                    && (topology == "fully-connected"
                        || (from + 1) % ISLANDS == to
                        || (to + 1) % ISLANDS == from)
            })
            .collect();
        let expected_moves = u64::try_from(expected_edges.len())? * (TICKS / INTERVAL) * emigrants;
        let mut reference = None;
        for threads in ["1", "3"] {
            let name = format!("{rule}-{topology}-{threads}");
            let database = directory.join(format!("{name}.sqlite"));
            let output = retain_cli(
                &directory,
                &name,
                recorded_cli()
                    .args([
                        "--run-archipelago",
                        &ISLANDS.to_string(),
                        "--archipelago-ticks",
                        &TICKS.to_string(),
                        "--archipelago-db",
                    ])
                    .arg(&database)
                    .args([
                        "--threads",
                        threads,
                        "--brain",
                        "mlp",
                        "--migration-interval",
                        &INTERVAL.to_string(),
                        "--migration-emigrants",
                        &emigrants.to_string(),
                        "--migration-selection",
                        rule,
                        "--migration-topology",
                        topology,
                        "--set",
                        "rng_seed=42",
                        "--set",
                        "persistence_interval=1",
                        "--set",
                        "world_width=600",
                        "--set",
                        "world_height=600",
                        "--set",
                        "closed=true",
                    ]),
            )?;
            assert!(
                output.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let result: serde_json::Value = serde_json::from_slice(&output.stdout)?;
            assert_eq!(result["status"], "complete");
            assert_eq!(result["migration"], "enabled");
            assert_eq!(result["rayon_threads"], threads.parse::<u64>()?);
            assert_eq!(result["migration_count"], expected_moves);
            assert_eq!(result["migration_policy"]["selection_rule"], rule);
            assert_eq!(result["migration_policy"]["topology"], stored_topology);
            assert_eq!(
                result["migration_policy"]["edge_direction"],
                "bidirectional"
            );
            assert_eq!(result["migration_policy"]["interval_ticks"], INTERVAL);
            assert_eq!(
                result["migration_policy"]["emigrants_per_directed_edge"],
                emigrants
            );
            let reader = StorageReader::open(database.to_str().unwrap())?;
            let manifest = reader.run_manifest()?;
            let manifest: serde_json::Value = serde_json::from_str(&manifest.manifest_json)?;
            assert_eq!(
                manifest["archipelago"]["rayon_threads"],
                result["rayon_threads"]
            );
            assert_eq!(
                manifest["thread_policy"]["threads"],
                result["rayon_threads"]
            );
            assert_eq!(
                manifest["archipelago"]["migration_policy"],
                result["migration_policy"]
            );
            assert_eq!(
                manifest["archipelago"]["tick_summary_phase"],
                "before_migration"
            );
            assert_eq!(
                manifest["archipelago"]["membership_phase"],
                "after_migration"
            );
            let watermarks = reader.persistence_watermarks()?;
            assert_eq!(watermarks.admitted.unwrap().get(), TICKS);
            assert_eq!(watermarks.admitted, watermarks.applied);
            assert_eq!(watermarks.applied, watermarks.durable);
            let report = reader.archipelago_report()?;
            assert!(
                report.conservation_audit.passed,
                "{name}: {:?}",
                report.conservation_audit.breaches
            );
            assert_eq!(
                report.conservation_audit.total_islands_checked,
                ISLANDS as usize
            );
            assert_eq!(u64::try_from(report.migrations.len())?, expected_moves);
            assert_eq!(report.migrations, reader.migrations()?);
            let mut by_tick = BTreeMap::<_, Vec<_>>::new();
            for migration in &report.migrations {
                assert_eq!(migration.rule.to_ascii_lowercase(), rule);
                assert!(migration.key_value.is_finite());
                assert!(migration.agent_uid_to > 0);
                assert_ne!(migration.island_id_from, migration.island_id_to);
                by_tick.entry(migration.tick).or_default().push(migration);
            }
            assert_eq!(by_tick.keys().copied().collect::<Vec<_>>(), vec![2, 4]);
            for moves in by_tick.values() {
                let edges: std::collections::BTreeSet<_> = moves
                    .iter()
                    .map(|m| (m.island_id_from, m.island_id_to))
                    .collect();
                assert_eq!(expected_edges, edges);
                let departures: std::collections::BTreeSet<_> = moves
                    .iter()
                    .map(|m| (m.island_id_from, m.agent_uid))
                    .collect();
                let arrivals: std::collections::BTreeSet<_> = moves
                    .iter()
                    .map(|m| (m.island_id_to, m.agent_uid_to))
                    .collect();
                assert_eq!(
                    departures.len(),
                    moves.len(),
                    "an organism cannot leave twice"
                );
                assert_eq!(
                    arrivals.len(),
                    moves.len(),
                    "arrivals must have unique identities"
                );
                assert_eq!(
                    moves.iter().map(|m| m.seq).collect::<Vec<_>>(),
                    (0..u64::try_from(moves.len())?).collect::<Vec<_>>()
                );
            }
            assert_eq!(report.migration_graph.len(), expected_edges.len());
            for island in result["islands"].as_array().unwrap() {
                assert_eq!(island["population_phase"], "after_migration");
                assert_eq!(island["total_energy_phase"], "before_migration");
                let history =
                    reader.island_history(u32::try_from(island["island_id"].as_u64().unwrap())?)?;
                assert_eq!(history.points.len(), usize::try_from(TICKS)?);
                assert_eq!(
                    island["recorded_population"],
                    history.points.last().unwrap().agent_count
                );
            }
            let observed = (result["islands"].clone(), report.migrations.clone());
            if let Some(reference) = &reference {
                assert_eq!(
                    reference, &observed,
                    "{name}: science and moves must be thread-independent"
                );
            } else {
                reference = Some(observed);
            }
            reader.close()?;
            let report_path = directory.join(format!("{name}-report.json"));
            let offline = retain_cli(
                &directory,
                &format!("{name}-report-cli"),
                recorded_cli()
                    .arg("report-archipelago")
                    .arg(&database)
                    .arg("--json")
                    .arg(&report_path)
                    .arg("--verify-conservation"),
            )?;
            assert!(
                offline.status.success(),
                "{}",
                String::from_utf8_lossy(&offline.stderr)
            );
            let offline: ArchipelagoReport = serde_json::from_slice(&std::fs::read(report_path)?)?;
            assert_eq!(offline.migrations, report.migrations);
            assert!(offline.conservation_audit.passed);
        }
    }
    Ok(())
}

#[test]
fn recorded_archipelago_cli_migration_rejects_invalid_policy_without_creating_storage()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = retained_directory("recorded-migration-refusals-")?;
    for (name, islands, arguments, reason) in [
        (
            "one-island",
            "1",
            vec!["--migration-interval", "1"],
            "at least two islands",
        ),
        (
            "zero-interval",
            "2",
            vec!["--migration-interval", "0"],
            "invalid value",
        ),
        (
            "zero-emigrants",
            "2",
            vec!["--migration-interval", "1", "--migration-emigrants", "0"],
            "invalid value",
        ),
        (
            "missing-interval",
            "2",
            vec!["--migration-selection", "random"],
            "--migration-interval",
        ),
        (
            "bad-selection",
            "2",
            vec![
                "--migration-interval",
                "1",
                "--migration-selection",
                "loudest",
            ],
            "invalid value",
        ),
        (
            "bad-topology",
            "2",
            vec![
                "--migration-interval",
                "1",
                "--migration-topology",
                "unknown",
            ],
            "invalid value",
        ),
        (
            "out-of-range-overlay",
            "2",
            vec!["--island-overlay", "2:{}"],
            "outside the configured islands",
        ),
        (
            "custom-without-edges",
            "3",
            vec![
                "--migration-interval",
                "1",
                "--migration-topology",
                "custom",
            ],
            "at least one --migration-edge",
        ),
        (
            "custom-self-edge",
            "3",
            vec!["--migration-interval", "1", "--migration-edge", "1:1"],
            "two distinct islands",
        ),
        (
            "custom-unknown-endpoint",
            "3",
            vec!["--migration-interval", "1", "--migration-edge", "0:3"],
            "outside the configured islands",
        ),
        (
            "custom-duplicate-corridor",
            "3",
            vec![
                "--migration-interval",
                "1",
                "--migration-edge",
                "0:2",
                "--migration-edge",
                "2:0",
            ],
            "unique and sorted",
        ),
        (
            "conflicting-topology",
            "3",
            vec![
                "--migration-interval",
                "1",
                "--migration-topology",
                "ring",
                "--migration-edge",
                "0:2",
            ],
            "requires a custom migration topology",
        ),
        (
            "duplicate-overlay",
            "2",
            vec!["--island-overlay", "0:{}", "--island-overlay", "0:{}"],
            "duplicate overlay",
        ),
    ] {
        let database = directory.join(format!("{name}.sqlite"));
        let output = retain_cli(
            &directory,
            name,
            recorded_cli()
                .args([
                    "--run-archipelago",
                    islands,
                    "--archipelago-ticks",
                    "1",
                    "--archipelago-db",
                ])
                .arg(&database)
                .args(["--set", "rng_seed=42", "--set", "persistence_interval=1"])
                .args(arguments),
        )?;
        assert!(!output.status.success(), "{name} unexpectedly succeeded");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(reason),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !database.exists(),
            "{name} created storage before validation"
        );
    }
    Ok(())
}

fn temp_db_path(label: &str) -> PathBuf {
    let nonce = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    artifact_root()
        .expect("archipelago artifact directory must be writable")
        .join(format!(
            "scriptbots-{label}-{}-{nonce}.db",
            std::process::id()
        ))
}

struct HarnessJournal {
    island: IslandId,
    captured: Rc<RefCell<Vec<(IslandId, PersistenceBatch)>>>,
    pending: Rc<RefCell<VecDeque<scriptbots_runtime::JournalReceipt>>>,
}

impl scriptbots_runtime::JournalPort for HarnessJournal {
    fn try_admit(
        &mut self,
        batch: &Arc<scriptbots_runtime::JournalBatch>,
    ) -> scriptbots_runtime::JournalAdmission {
        if let Some(payload) = batch.persistence() {
            self.captured
                .borrow_mut()
                .push((self.island, (**payload).clone()));
        }
        self.pending
            .borrow_mut()
            .push_back(scriptbots_runtime::JournalReceipt::new(
                batch.id(),
                scriptbots_runtime::JournalReceiptState::Durable,
            ));
        scriptbots_runtime::JournalAdmission::Accepted {
            batch_id: batch.id(),
        }
    }

    fn poll_receipts(&mut self, limit: usize) -> Vec<scriptbots_runtime::JournalReceipt> {
        let mut pending = self.pending.borrow_mut();
        let count = limit.min(pending.len());
        pending.drain(..count).collect()
    }

    fn shutdown_commit_requirement(&self) -> scriptbots_runtime::ShutdownCommitRequirement {
        scriptbots_runtime::ShutdownCommitRequirement::CommittedVolatile
    }
}

#[test]
fn test_archipelago_report_reconstructs_and_verifies_conservation_e2e()
-> Result<(), Box<dyn std::error::Error>> {
    exercise_archipelago_report(false)
}

#[test]
fn local_injections_and_migration_are_conserved_at_their_own_boundaries()
-> Result<(), Box<dyn std::error::Error>> {
    exercise_archipelago_report(true)
}

fn exercise_archipelago_report(with_injections: bool) -> Result<(), Box<dyn std::error::Error>> {
    const ISLANDS: u32 = 4;
    const BARRIERS: u32 = 3;

    let db_path = temp_db_path("archipelago-report-e2e");
    let json_path = temp_db_path("archipelago-report-out").with_extension("json");
    let path_str = db_path.to_string_lossy().to_string();

    let mut storage = Storage::create_unattributed_file_with_thresholds(&path_str, 1, 1, 1, 1)?;
    let captured: Rc<RefCell<Vec<(IslandId, PersistenceBatch)>>> =
        Rc::new(RefCell::new(Vec::new()));

    let base = ScriptBotsConfig {
        world_width: 64,
        world_height: 64,
        food_cell_size: 16,
        rng_seed: Some(0x0151_a4d0),
        closed: !with_injections,
        population_minimum: 0,
        population_spawn_interval: 1,
        population_spawn_count: 1,
        population_crossover_chance: 0.0,
        history_capacity: 8,
        persistence_interval: 1,
        narrative_interval: 0,
        ..ScriptBotsConfig::default()
    };

    let specs: Vec<IslandSpec> = (0..ISLANDS)
        .map(|id| IslandSpec {
            id: IslandId(id),
            label: format!("island-{id}"),
            config: base.clone(),
        })
        .collect();

    let capture_handle = Rc::clone(&captured);
    let mut archipelago = Archipelago::with_factories(
        ArchipelagoConfig {
            islands: specs,
            topology: Topology::Ring,
            barrier_interval: std::num::NonZeroU64::new(1).expect("nonzero"),
            master_seed: 0x00c0_ffee,
            host_options: HostCoreOptions::default(),
            migration: Some(ArchipelagoMigration {
                interval_ticks: 1,
                emigrants_per_edge: 1,
                selection_rule: EmigrantSelectionRule::Fittest,
            }),
        },
        |meta| {
            let mut world = WorldState::new(meta.effective_config.clone())?;
            for _ in 0..5 {
                world
                    .try_spawn_agent(AgentData::default())
                    .expect("deterministic founding agent is finite");
            }
            Ok(world)
        },
        |meta| {
            Some(Box::new(HarnessJournal {
                island: meta.id,
                captured: Rc::clone(&capture_handle),
                pending: Rc::new(RefCell::new(VecDeque::new())),
            }) as Box<dyn scriptbots_runtime::JournalPort>)
        },
    )?;

    // Persist static metadata once at start
    let metas: Vec<scriptbots_runtime::IslandMeta> = archipelago.islands().cloned().collect();
    storage.persist_islands(&metas)?;

    for _ in 0..BARRIERS {
        let report = archipelago.step_to_barrier()?;

        let drained: Vec<(IslandId, PersistenceBatch)> = captured.borrow_mut().drain(..).collect();
        let mut by_tick: BTreeMap<u64, Vec<(IslandId, PersistenceBatch)>> = BTreeMap::new();
        for (island, batch) in drained {
            by_tick
                .entry(batch.summary.tick.0)
                .or_default()
                .push((island, batch));
        }

        for (_tick, island_batches) in by_tick {
            if u32::try_from(island_batches.len())? != ISLANDS {
                continue;
            }
            let mut sink = ArchipelagoBarrierSink::new((0..ISLANDS).map(IslandId))?;
            for (island, batch) in island_batches {
                sink.admit(island, batch)?;
            }
            if let Some(migration_report) = &report.migration {
                sink.admit_migrations(migration_report.moves.clone());
            }
            storage.persist_barrier_from(&sink)?;
        }
    }

    storage.flush()?;
    storage.close()?;

    // =======================================================================
    // 1. Run CLI report in strict conservation-verification mode
    // =======================================================================
    let args = ReportArchipelagoArgs {
        db: db_path.clone(),
        run_id: None,
        json: Some(json_path.clone()),
        verify_conservation: true,
    };

    let collision = ReportArchipelagoArgs {
        json: Some(db_path.clone()),
        ..args.clone()
    };
    let bytes_before = std::fs::read(&db_path)?;
    assert!(run_archipelago_report(&collision).is_err());
    assert_eq!(std::fs::read(&db_path)?, bytes_before);

    let pass = run_archipelago_report(&args)?;
    assert!(
        pass,
        "run_archipelago_report must pass when conservation holds"
    );

    // =======================================================================
    // 2. Validate JSON output artifact
    // =======================================================================
    let json_bytes = std::fs::read(&json_path)?;
    let reconstructed: ArchipelagoReport = serde_json::from_slice(&json_bytes)?;

    assert_eq!(reconstructed.islands.len(), ISLANDS as usize);
    assert_eq!(reconstructed.histories.len(), ISLANDS as usize);
    for island in 0..ISLANDS {
        let hist = reconstructed
            .histories
            .get(&island)
            .expect("must have history for each island");
        assert_eq!(hist.points.len(), BARRIERS as usize);
    }

    // Migration graph must have 8 edges for Ring topology of 4 islands
    assert_eq!(reconstructed.migration_graph.len(), 8);
    assert_eq!(
        reconstructed.migrations.len(),
        8 * (BARRIERS as usize),
        "total migrations across 3 barriers with 8 edges and 1 emigrant/edge"
    );

    // Conservation audit must have passed
    assert!(reconstructed.conservation_audit.passed);
    assert_eq!(
        reconstructed.conservation_audit.total_islands_checked,
        ISLANDS as usize
    );
    assert_eq!(reconstructed.conservation_audit.breaches.len(), 0);
    let expected_injections = if with_injections {
        i64::from(ISLANDS * (BARRIERS - 1))
    } else {
        0
    };
    assert_eq!(
        reconstructed.conservation_audit.local_injections,
        expected_injections
    );

    if with_injections {
        // Re-express the final local injection at a start-of-step cohort's timestamp.
        // Its identity was absent at the previous cut, present at the new cut, and is
        // not the re-identified destination of a movement. Only its phase changes.
        let conn = Connection::open(&path_str)?;
        let uid: i64 = conn
            .query_row(
                "SELECT b.agent_uid FROM births b WHERE b.island_id = 0 AND b.tick = 3
             AND b.origin = 'injected' AND NOT EXISTS (
                 SELECT 1 FROM migrations m WHERE m.run_id = b.run_id AND m.tick = b.tick
                 AND m.island_id_to = b.island_id AND m.agent_uid_to = b.agent_uid
             ) LIMIT 1",
            )?
            .get_typed(0)?;
        assert_eq!(
            conn.execute_with_params(
                "UPDATE births SET tick = 2 WHERE island_id = 0 AND agent_uid = ?1",
                &[uid.into()],
            )?,
            1
        );
        conn.close()?;
        let reader = StorageReader::open(&path_str)?;
        let adjusted = reader.audit_archipelago_conservation()?;
        assert!(adjusted.passed, "{adjusted:?}");
        assert_eq!(adjusted.local_injections, expected_injections);
        reader.close()?;
    }

    // =======================================================================
    // 3. Negative control: inject a phantom death to break conservation
    // =======================================================================
    {
        let reader = StorageReader::open(&path_str)?;
        let run_id_str = reader.run_id().to_string();
        reader.close()?;

        let conn = Connection::open(&path_str)?;
        conn.execute_with_params(
            "INSERT INTO deaths (run_id, tick, agent_uid, age, generation, herbivore_tendency, brain_kind, brain_key, energy, food_balance_total, cause, was_hybrid, spike_attacker, spike_victim, hit_carnivore, hit_herbivore, hit_by_carnivore, hit_by_herbivore, island_id)
             VALUES (?1, 2, 999999, 10, 1, 0.5, NULL, NULL, 1.0, 0.0, 'phantom_fault', 0, 0, 0, 0, 0, 0, 0, 0)",
            &[run_id_str.into()],
        )?;
        conn.close()?;
    }

    let fail_pass = run_archipelago_report(&args)?;
    assert!(
        !fail_pass,
        "run_archipelago_report must return false when a conservation breach is injected"
    );

    Ok(())
}

/// Full DSR proof for bd-5tyo / bd-16g.5.1:
/// - Four heterogeneous islands configured canonically via [`IslandSpec::with_overlay`].
/// - 2,000 ticks reached across 8 common barrier epochs (barrier_interval = 250).
/// - Dynamic Ring migration topology with emigrant selection and population transfer.
/// - Persisted into exactly ONE storage database file.
/// - Every island remains populated and evolves distinct scientific digests.
/// - Offline reconstruction and conservation audit succeed from the database alone.
#[test]
#[ignore = "DSR long lane: 4 heterogeneous islands to tick 2000 in one storage database"]
fn dsr_four_heterogeneous_islands_reach_2000_ticks_in_single_storage_file()
-> Result<(), Box<dyn std::error::Error>> {
    const ISLANDS: u32 = 4;
    const BARRIER_INTERVAL: u64 = 250;
    const BARRIERS: u32 = 8;
    const TARGET_TICKS: u64 = BARRIERS as u64 * BARRIER_INTERVAL; // 2,000 ticks

    let dir = tempfile::Builder::new()
        .prefix("archipelago-2k-single-db-")
        .tempdir()?;
    let db_path = dir.path().join("archipelago_2k.sqlite");
    let path_str = db_path.to_string_lossy().to_string();

    let mut storage = Storage::create_unattributed_file_with_thresholds(&path_str, 1, 1, 1, 1)?;
    let captured: Rc<RefCell<Vec<(IslandId, PersistenceBatch)>>> =
        Rc::new(RefCell::new(Vec::new()));

    let base = ScriptBotsConfig {
        world_width: 64,
        world_height: 64,
        food_cell_size: 16,
        food_max: 1.0,
        food_growth_rate: 0.02,
        food_respawn_amount: 0.5,
        rng_seed: Some(0x0151_a4d0),
        closed: true,
        history_capacity: 8,
        persistence_interval: BARRIER_INTERVAL as u32, // persists at each barrier tick
        narrative_interval: 0,
        population_minimum: 12,
        population_spawn_interval: 5,
        ..ScriptBotsConfig::default()
    };

    // Construct four heterogeneous islands using canonical scenario overlays
    let overlays = [
        serde_json::json!({ "food_growth_rate": 0.02 }),
        serde_json::json!({ "food_growth_rate": 0.04, "food_respawn_amount": 0.6 }),
        serde_json::json!({ "food_growth_rate": 0.06, "food_respawn_amount": 0.7 }),
        serde_json::json!({ "food_growth_rate": 0.08, "bot_speed": 0.35 }),
    ];

    let specs: Vec<IslandSpec> = (0..ISLANDS)
        .map(|id| {
            IslandSpec::with_overlay(
                IslandId(id),
                format!("island-{id}"),
                &base,
                &overlays[id as usize],
            )
            .expect("canonical per-island overlay")
        })
        .collect();

    // Verify heterogeneity up front
    assert_ne!(
        specs[0].config.food_growth_rate,
        specs[1].config.food_growth_rate
    );
    assert_ne!(
        specs[2].config.food_growth_rate,
        specs[3].config.food_growth_rate
    );

    let capture_handle = Rc::clone(&captured);
    let mut archipelago = Archipelago::with_factories(
        ArchipelagoConfig {
            islands: specs,
            topology: Topology::Ring,
            barrier_interval: std::num::NonZeroU64::new(BARRIER_INTERVAL).expect("nonzero"),
            master_seed: 0x00c0_ffee_2000,
            host_options: HostCoreOptions::default(),
            migration: Some(ArchipelagoMigration {
                interval_ticks: BARRIER_INTERVAL,
                emigrants_per_edge: 1,
                selection_rule: EmigrantSelectionRule::Fittest,
            }),
        },
        |meta| {
            let mut world = WorldState::new(meta.effective_config.clone())?;
            for _ in 0..12 {
                world
                    .try_spawn_agent(AgentData::default())
                    .expect("deterministic founding agent is finite");
            }
            Ok(world)
        },
        |meta| {
            Some(Box::new(HarnessJournal {
                island: meta.id,
                captured: Rc::clone(&capture_handle),
                pending: Rc::new(RefCell::new(VecDeque::new())),
            }) as Box<dyn scriptbots_runtime::JournalPort>)
        },
    )?;

    // Persist static metadata once at start into the single database
    let metas: Vec<scriptbots_runtime::IslandMeta> = archipelago.islands().cloned().collect();
    storage.persist_islands(&metas)?;

    for epoch in 1..=BARRIERS {
        let report = archipelago.step_to_barrier()?;
        assert_eq!(
            report.barrier_tick.0,
            epoch as u64 * BARRIER_INTERVAL,
            "barrier tick must match expected cadence"
        );

        let drained: Vec<(IslandId, PersistenceBatch)> = captured.borrow_mut().drain(..).collect();
        let mut by_tick: BTreeMap<u64, Vec<(IslandId, PersistenceBatch)>> = BTreeMap::new();
        for (island, batch) in drained {
            by_tick
                .entry(batch.summary.tick.0)
                .or_default()
                .push((island, batch));
        }

        for (tick, island_batches) in by_tick {
            assert_eq!(
                u32::try_from(island_batches.len())?,
                ISLANDS,
                "all {ISLANDS} islands must supply batches at barrier tick {tick}"
            );
            let mut sink = ArchipelagoBarrierSink::new((0..ISLANDS).map(IslandId))?;
            for (island, batch) in island_batches {
                sink.admit(island, batch)?;
            }
            if let Some(migration_report) = &report.migration {
                sink.admit_migrations(migration_report.moves.clone());
            }
            storage.persist_barrier_from(&sink)?;
        }
    }

    // 1. In-memory assertions at tick 2,000
    assert_eq!(archipelago.barrier_tick().0, TARGET_TICKS);
    assert_eq!(archipelago.epoch(), BARRIERS as u64);
    assert!(archipelago.latched().is_none());

    let mut digests = Vec::new();
    for id in 0..ISLANDS {
        let snapshot = archipelago
            .island_snapshot(IslandId(id))
            .expect("committed snapshot at tick 2,000");
        assert_eq!(snapshot.world.tick, TARGET_TICKS);
        assert!(
            snapshot.world.summary.agent_count > 0,
            "island {id} must remain populated at tick 2,000"
        );
        let digest = archipelago
            .island_digest(IslandId(id))
            .expect("island digest")
            .overall;
        digests.push(digest);
    }
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(
        digests.len(),
        ISLANDS as usize,
        "all {ISLANDS} heterogeneous islands must evolve distinct science"
    );

    // 2. Flush and close storage
    storage.flush()?;
    let run_id = storage.run_id();
    let run_id_str = run_id.to_string();
    storage.close()?;

    // 3. Exactly ONE storage database file on disk
    let sqlite_files: Vec<_> = std::fs::read_dir(dir.path())?
        .filter_map(|entry| entry.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "sqlite"))
        .collect();
    assert_eq!(
        sqlite_files.len(),
        1,
        "exactly ONE storage database file must exist"
    );

    // 4. Inspect the SQLite database alone
    let conn = Connection::open(&path_str)?;

    // tick_summaries: 4 distinct islands
    let distinct_islands: i64 = conn
        .query_row_with_params(
            "SELECT COUNT(DISTINCT island_id) FROM tick_summaries WHERE run_id = ?1",
            &[run_id_str.as_str().into()],
        )?
        .get_typed(0)?;
    assert_eq!(distinct_islands, ISLANDS as i64);

    // At every barrier tick (250, 500, ..., 2000), exactly 4 islands present
    for b in 1..=BARRIERS {
        let barrier_tick = (b as u64 * BARRIER_INTERVAL) as i64;
        let count_at_tick: i64 = conn
            .query_row_with_params(
                "SELECT COUNT(DISTINCT island_id) FROM tick_summaries WHERE run_id = ?1 AND tick = ?2",
                &[
                    run_id_str.as_str().into(),
                    barrier_tick.into(),
                ],
            )?
            .get_typed(0)?;
        assert_eq!(
            count_at_tick, ISLANDS as i64,
            "barrier tick {barrier_tick} must record all {ISLANDS} islands"
        );
    }

    // replay_events: all 4 islands recorded
    let replay_distinct_islands: i64 = conn
        .query_row_with_params(
            "SELECT COUNT(DISTINCT island_id) FROM replay_events WHERE run_id = ?1",
            &[run_id_str.as_str().into()],
        )?
        .get_typed(0)?;
    assert_eq!(replay_distinct_islands, ISLANDS as i64);

    // islands table: static metadata for all 4 islands
    let island_count_in_db: i64 = conn
        .query_row_with_params(
            "SELECT COUNT(*) FROM islands WHERE run_id = ?1",
            &[run_id_str.as_str().into()],
        )?
        .get_typed(0)?;
    assert_eq!(island_count_in_db, ISLANDS as i64);

    // migrations table: migration moves were persisted
    let migration_count: i64 = conn
        .query_row_with_params(
            "SELECT COUNT(*) FROM migrations WHERE run_id = ?1",
            &[run_id_str.as_str().into()],
        )?
        .get_typed(0)?;
    assert!(
        migration_count > 0,
        "migrations must be recorded in the single database"
    );

    conn.close()?;

    // 5. Offline reconstruction report & conservation audit from DB alone
    let reader = StorageReader::open(&path_str)?;
    let report = reader.archipelago_report()?;
    assert_eq!(report.islands.len(), ISLANDS as usize);
    assert_eq!(
        report.migration_graph.len(),
        8,
        "4-island Ring has 8 directed edges"
    );
    assert!(
        report.conservation_audit.passed,
        "conservation audit must hold across the 2,000-tick run"
    );
    assert_eq!(
        report.conservation_audit.total_islands_checked,
        ISLANDS as usize
    );
    assert_eq!(report.conservation_audit.breaches.len(), 0);
    reader.close()?;

    Ok(())
}
