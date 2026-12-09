//! Offline run discovery and selected outbox recovery through the executable.

use std::path::Path;
use std::process::{Command, Output};

use scriptbots_core::{PersistenceBatch, Tick, TickSummary};
use scriptbots_runtime::RunId;
use scriptbots_storage::{RunManifestRecord, Storage, StoragePipeline, StorageReader};
use serde_json::Value;

const DATABASE: &str = "study.sqlite";
const SELECTED: RunId = RunId::new(u128::MAX - 2);
const SIBLING: RunId = RunId::new(u128::MAX - 1);

fn batch(tick: u64) -> PersistenceBatch {
    PersistenceBatch {
        summary: TickSummary {
            tick: Tick(tick),
            agent_count: 0,
            births: 0,
            deaths: 0,
            total_energy: 0.0,
            average_energy: 0.0,
            average_health: 0.0,
            max_age: 0,
            spike_hits: 0,
        },
        epoch: 0,
        closed: false,
        metrics: vec![],
        events: vec![],
        agents: vec![],
        births: vec![],
        deaths: vec![],
        replay_events: vec![],
        narrative_events: vec![],
        genomes: vec![],
    }
}

fn invoke(directory: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scriptbots-app"))
        .current_dir(directory)
        .args(args)
        .output()
        .expect("run the offline CLI")
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("stdout must be exactly one JSON value")
}

#[test]
fn list_and_recover_one_interrupted_run() -> anyhow::Result<()> {
    // Storage::persist commits the outbox before applying its buffered rows.
    // Exiting this child skips Drop, modeling a stopped writer with no active lease.
    if std::env::var_os("SCRIPTBOTS_TEST_INTERRUPT_RUNS_CLI").is_some() {
        let mut writer = Storage::recover_existing_run(DATABASE, SELECTED)?;
        writer.persist(&batch(17))?;
        let pending = writer.persistence_watermarks()?;
        assert_eq!(pending.admitted.unwrap().get(), 1);
        assert_eq!(pending.applied, None);
        std::process::exit(0);
    }

    let temp = tempfile::tempdir()?;
    let directory = temp.path();
    let database = directory.join(DATABASE);
    let path = database.to_str().unwrap();
    let mut first =
        StoragePipeline::create_new_file_for_run(path, RunManifestRecord::unattributed(SELECTED))?;
    first.shutdown()?;
    let mut sibling = StoragePipeline::append_run(path, RunManifestRecord::unattributed(SIBLING))?;
    let admission = sibling.submit_with_receipt(&batch(43))?;
    let sibling_receipt = sibling.shutdown()?;

    let stopped = Command::new(std::env::current_exe()?)
        .args(["--exact", "list_and_recover_one_interrupted_run"])
        .current_dir(directory)
        .env("SCRIPTBOTS_TEST_INTERRUPT_RUNS_CLI", "1")
        .output()?;
    assert!(
        stopped.status.success(),
        "{}",
        String::from_utf8_lossy(&stopped.stderr)
    );

    let list = |offset| {
        success(invoke(
            directory,
            &["runs", "list", DATABASE, "--offset", offset, "--limit", "1"],
        ))
    };
    let latest = list("0");
    assert_eq!(latest["schema"], "scriptbots.run-catalog.v1");
    assert_eq!(latest["runs"].as_array().unwrap().len(), 1);
    assert_eq!(latest["runs"][0]["run_id"], SIBLING.to_string());
    assert_eq!(list("1")["runs"][0]["run_id"], SELECTED.to_string());
    assert_eq!(list("2")["runs"], serde_json::json!([]));
    assert!(
        !invoke(directory, &["runs", "recover", DATABASE, "7"])
            .status
            .success()
    );
    for bad in ["0", "4097"] {
        assert!(
            !invoke(directory, &["runs", "list", DATABASE, "--limit", bad])
                .status
                .success()
        );
    }
    assert!(
        !invoke(directory, &["--recover-storage", DATABASE])
            .status
            .success()
    );
    assert!(
        !invoke(
            directory,
            &["runs", "recover", DATABASE, &RunId::new(123).to_string()]
        )
        .status
        .success()
    );
    assert!(
        !invoke(
            directory,
            &["runs", "recover", "missing.sqlite", &SELECTED.to_string()]
        )
        .status
        .success()
    );
    assert!(!directory.join("missing.sqlite").exists());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&database, directory.join("alias.sqlite"))?;
        assert!(
            !invoke(
                directory,
                &["runs", "recover", "alias.sqlite", &SELECTED.to_string()]
            )
            .status
            .success()
        );
    }

    let before = StorageReader::open_for_run(path, SELECTED)?;
    assert_eq!(before.max_tick()?, None);
    assert_eq!(before.persistence_watermarks()?.durable, None);
    before.close()?;

    let receipt = success(invoke(
        directory,
        &["runs", "recover", DATABASE, &SELECTED.to_string()],
    ));
    assert_eq!(receipt["schema"], "scriptbots.run-recovery.v1");
    assert_eq!(receipt["run_id"], SELECTED.to_string());
    assert_eq!(receipt["committed_tick"], 17);
    assert_eq!(receipt["guarantee"], "durable");
    assert_eq!(
        receipt["watermarks"],
        serde_json::json!({"admitted": 1, "applied": 1, "durable": 1})
    );
    let repaired = StorageReader::open_for_run(path, SELECTED)?;
    assert_eq!(repaired.max_tick()?, Some(17));
    assert_eq!(repaired.persistence_watermarks()?.durable.unwrap().get(), 1);
    repaired.close()?;
    let other = StorageReader::open_for_run(path, SIBLING)?;
    assert_eq!(other.max_tick()?, Some(admission.tick));
    assert_eq!(other.persistence_watermarks()?, sibling_receipt.watermarks);
    other.close()?;
    assert_eq!(StorageReader::catalog_page(path, 0, 10)?.len(), 2);
    Ok(())
}

#[test]
fn footprint_counts_only_present_engine_files_without_opening_the_database() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    std::fs::write(path.join(DATABASE), [0; 7])?;
    std::fs::write(path.join("study.sqlite-wal"), [0; 19])?;
    std::fs::write(path.join("study.sqlite-wal-fec"), [0; 3])?;
    for (suffix, size) in [
        (".fsqlite-shm", 5),
        ("-wal-cert", 1),
        ("-wal-cert-head", 8),
        ("-wal-fec.lock", 2),
        (".fsqlite-migration-state", 4),
        (".fsqlite-migration-state.tmp", 3),
        ("-fsqlite-ns-use", 1),
        ("-fsqlite-ns-gate", 1),
        ("-wal-seg-000000000000000a", 13),
        ("-wal-seg-ffffffffffffffff", 17),
        ("-wal-fec.tmp.300.0", 23),
        ("-wal-fec.tmp.301.12", 29),
    ] {
        std::fs::write(path.join(format!("{DATABASE}{suffix}")), vec![0; size])?;
    }
    for neighbor in [
        "study.sqlite.unrelated",
        "study.wal-fec.tmp",
        "study.other-wal-fec.tmp.300.0",
        "study.sqlite-wal-seg-not-an-epoch",
        "study.sqlite-wal-seg-000A",
        "study.sqlite-wal-seg-000000000000000B",
        "study.sqlite-wal-fec.tmp.03.1",
        "study.sqlite-wal-fec.tmp.300.1.bak",
        "study.sqlite2-wal-seg-0000000000000000",
    ] {
        std::fs::write(path.join(neighbor), [0; 99])?;
    }
    let report = success(invoke(path, &["runs", "footprint", DATABASE]));
    assert_eq!(report["database_bytes"], 7);
    assert_eq!(report["total_bytes"], 136);
    assert_eq!(
        report["sidecars"],
        serde_json::json!({
            "-wal": 19, "-wal-fec": 3, ".fsqlite-shm": 5, "-wal-cert": 1, "-wal-cert-head": 8,
            "-wal-fec.lock": 2, ".fsqlite-migration-state": 4, ".fsqlite-migration-state.tmp": 3,
            "-fsqlite-ns-use": 1, "-fsqlite-ns-gate": 1, "-wal-seg-*": 30, "-wal-fec.tmp.*": 52
        })
    );
    assert!(
        !invoke(path, &["runs", "footprint", "missing"])
            .status
            .success()
    );
    std::fs::create_dir(path.join("study.sqlite-shm"))?;
    assert!(
        !invoke(path, &["runs", "footprint", DATABASE])
            .status
            .success()
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn footprint_counts_linked_files_once_and_refuses_ambiguous_engine_segment_names()
-> anyhow::Result<()> {
    use scriptbots_storage::footprint::measure;
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let db = path.join(DATABASE);
    std::fs::write(&db, [0; 7])?;
    std::fs::hard_link(&db, path.join(format!("{DATABASE}.fsqlite-shm")))?;
    let segment = path.join(format!("{DATABASE}-wal-seg-0000000000000001"));
    std::fs::write(&segment, [0; 13])?;
    std::fs::hard_link(
        &segment,
        path.join(format!("{DATABASE}-wal-seg-0000000000000002")),
    )?;
    assert_eq!(measure(&db)?.total_bytes, 20);
    let invalid = path.join(OsString::from_vec(vec![b'x', 0xfe]));
    std::fs::write(&invalid, [0; 2])?;
    std::fs::write(path.join("x�-wal-seg-0000000000000001"), [0; 5])?;
    assert_eq!(measure(&invalid)?.total_bytes, 7);
    std::fs::write(path.join(OsString::from_vec(vec![b'x', 0xff])), [0; 8])?;
    assert_eq!(
        measure(&invalid).unwrap_err().kind(),
        std::io::ErrorKind::InvalidData
    );
    Ok(())
}
