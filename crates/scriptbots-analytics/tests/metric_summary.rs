//! End-to-end proof that the `metric-summary` report reads a real run database and computes the
//! native statistics correctly (bd-2z0.11.6 item 2 foundation).
//!
//! The stats module is unit-tested in isolation; this test proves the REPORT — load metrics from a
//! `FrankenSQLite` run database through the real write→read path, group by metric, and render the
//! summary — produces the hand-computed answers. A report that computed the right statistics over
//! the wrong rows, or the wrong statistics over the right rows, would pass neither.

use scriptbots_analytics::{AnalyticsError, ReaderCtx, Registry, ReportParams};
use scriptbots_core::rng_domains::IslandId;
use scriptbots_core::{MetricSample, PersistenceBatch, Tick, TickSummary};
use scriptbots_runtime::RunId;
use scriptbots_storage::{
    OpenFlags, RowExt, RunManifestRecord, Storage, StorageError, open_with_flags,
};

/// A tick batch carrying a set of named metric samples.
const fn batch(tick: u64, metrics: Vec<MetricSample>) -> PersistenceBatch {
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
        epoch: 1,
        closed: false,
        metrics,
        events: Vec::new(),
        agents: Vec::new(),
        births: Vec::new(),
        deaths: Vec::new(),
        replay_events: Vec::new(),
        narrative_events: Vec::new(),
        genomes: Vec::new(),
    }
}

/// Build a run database whose metric `probe` takes the values 1..=5 across five ticks, and whose
/// metric `flat` is constant at 7.0. Both have hand-computable summaries.
fn fixture(dir: &tempfile::TempDir) -> String {
    let path = dir.path().join("run.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create fixture run db");
    for value in 1_u32..=5 {
        let metrics = vec![
            MetricSample::new("probe", f64::from(value)),
            MetricSample::new("flat", 7.0),
        ];
        storage
            .persist(&batch(u64::from(value), metrics))
            .expect("persist");
    }
    storage.flush().expect("flush");
    storage.close().expect("close");
    path
}

fn run_report(path: &str) -> serde_json::Value {
    let cx = ReaderCtx::open(path).expect("open reader");
    let out = Registry::builtin()
        .run("metric-summary", &cx, &ReportParams::default())
        .expect("metric-summary runs");
    out.machine
}

fn metric<'a>(machine: &'a serde_json::Value, name: &str) -> Result<&'a serde_json::Value, String> {
    machine["metrics"]
        .as_array()
        .expect("metrics array")
        .iter()
        .find(|m| m["name"] == name)
        .ok_or_else(|| format!("metric `{name}` missing from the report"))
}

#[test]
fn the_report_computes_the_hand_verified_summary_of_a_real_run() -> Result<(), String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = fixture(&dir);
    let machine = run_report(&path);

    // `probe` = {1,2,3,4,5}: mean 3, median 3, min 1, max 5, sd = sqrt(2.5) ≈ 1.5811 (n-1).
    let probe = metric(&machine, "probe")?;
    assert_eq!(
        probe["n"], 5,
        "the report must see all five persisted values"
    );
    assert!(
        (probe["mean"].as_f64().unwrap() - 3.0).abs() < 1e-9,
        "mean of 1..5 is 3"
    );
    assert!(
        (probe["median"].as_f64().unwrap() - 3.0).abs() < 1e-9,
        "median of 1..5 is 3"
    );
    assert!((probe["min"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert!((probe["max"].as_f64().unwrap() - 5.0).abs() < 1e-9);
    assert!(
        (probe["std_dev"].as_f64().unwrap() - 2.5_f64.sqrt()).abs() < 1e-9,
        "sample sd of 1..5 is sqrt(2.5); got {}",
        probe["std_dev"]
    );
    // CV = sd / |mean| = sqrt(2.5)/3.
    assert!(
        (probe["coefficient_of_variation"].as_f64().unwrap() - 2.5_f64.sqrt() / 3.0).abs() < 1e-9,
        "CV must be sd/mean"
    );

    // `flat` = constant 7.0: zero spread, and the CV is reported as present-but-zero (the mean is
    // far from zero), not omitted.
    let flat = metric(&machine, "flat")?;
    assert_eq!(flat["n"], 5);
    assert!((flat["mean"].as_f64().unwrap() - 7.0).abs() < 1e-9);
    assert_eq!(
        flat["std_dev"].as_f64().unwrap().to_bits(),
        0.0_f64.to_bits(),
        "a constant metric has zero spread"
    );
    assert_eq!(
        flat["coefficient_of_variation"].as_f64().unwrap().to_bits(),
        0.0_f64.to_bits(),
        "a constant non-zero metric has CV 0, not null"
    );
    Ok(())
}

#[test]
fn the_report_lists_metrics_in_a_stable_sorted_order() {
    // Two runs of the report over the same database must render byte-identical, so the machine
    // payload can be diffed. The BTreeMap grouping guarantees name-sorted order.
    let dir = tempfile::tempdir().expect("tempdir");
    let path = fixture(&dir);
    let first = run_report(&path);
    let second = run_report(&path);
    assert_eq!(
        first, second,
        "the report is not deterministic over a fixed database"
    );

    let names: Vec<&str> = first["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(
        names, sorted,
        "metrics must be rendered in name-sorted order: {names:?}"
    );
    // `flat` sorts before `probe`.
    assert_eq!(names, vec!["flat", "probe"]);
}

#[test]
fn the_report_is_registered_and_listed() {
    // A report nobody can discover is a report nobody runs. It must appear in the registry list
    // with its description, next to the reports that were already there.
    let listed = Registry::builtin().list();
    assert!(
        listed.iter().any(|(name, _)| *name == "metric-summary"),
        "metric-summary is missing from the report registry: {listed:?}"
    );
}

#[test]
fn the_report_refuses_real_mixed_island_metrics_instead_of_pooling_them() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("islands.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create island fixture");
    for value in 1_u32..=5 {
        let mut first = batch(
            u64::from(value),
            vec![MetricSample::new("probe", f64::from(value))],
        );
        first.summary.agent_count = usize::try_from(value).unwrap();
        first.summary.total_energy = f32::from(u16::try_from(value).unwrap());
        let mut second = batch(
            u64::from(value),
            vec![MetricSample::new("probe", 100.0 + f64::from(value))],
        );
        second.summary.agent_count = 100 + usize::try_from(value).unwrap();
        second.summary.total_energy = 100.0 + f32::from(u16::try_from(value).unwrap());
        storage
            .persist_barrier(&[(IslandId(0), &first), (IslandId(7), &second)])
            .expect("persist both populations at the same tick");
    }
    storage.flush().expect("flush islands");
    storage.close().expect("close islands");

    let connection = open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY).expect("SQL oracle");
    let actual = connection
        .query_row(
            "SELECT COUNT(DISTINCT island_id), COUNT(*), MIN(value), MAX(value)
             FROM metrics WHERE name = 'probe'",
        )
        .expect("query real island metrics");
    assert_eq!(actual.get_typed::<i64>(0).unwrap(), 2);
    assert_eq!(actual.get_typed::<i64>(1).unwrap(), 10);
    assert_eq!(
        actual.get_typed::<f64>(2).unwrap().to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        actual.get_typed::<f64>(3).unwrap().to_bits(),
        105.0_f64.to_bits()
    );
    connection
        .close_without_checkpoint()
        .expect("close SQL oracle");

    let cx = ReaderCtx::open(&path).expect("open real mixed-island recording");
    let error = Registry::builtin()
        .run("metric-summary", &cx, &ReportParams::default())
        .expect_err("a pooled mean of 53 would describe neither island");
    assert!(matches!(
        error,
        AnalyticsError::Storage(StorageError::InvalidData {
            context: "recent_metrics.island_scope",
            ref reason,
        }) if reason.contains("explicit island-scoped readers")
    ));

    assert!(matches!(
        Registry::builtin().run("run-summary", &cx, &ReportParams::default()),
        Err(AnalyticsError::Storage(StorageError::InvalidData {
            context: "recent_ticks.island_scope",
            ..
        }))
    ));

    for (island, expected_mean) in [(0_u32, 3.0_f64), (7, 103.0)] {
        let params = ReportParams::from_pairs([format!("island_id={island}")]).unwrap();
        let summary = Registry::builtin()
            .run("run-summary", &cx, &params)
            .unwrap();
        assert_eq!(
            summary.schema_version,
            scriptbots_analytics::RUN_SUMMARY_SCHEMA_VERSION
        );
        assert_eq!(
            summary.machine["source"]["run_id"],
            cx.reader.run_id().to_string()
        );
        assert_eq!(summary.machine["source"]["island_id"], island);
        assert_eq!(summary.machine["source"]["explicit_island_selection"], true);
        assert_eq!(summary.machine["source"]["row_count"], 5);
        assert_eq!(summary.machine["source"]["first_tick"], 1);
        assert_eq!(summary.machine["source"]["last_tick"], 5);
        assert_eq!(summary.machine["source"]["truncated"], false);
        assert_eq!(
            summary.machine["tick_count"], 5,
            "the other island's rows are excluded"
        );
        assert_eq!(summary.machine["population_first"], expected_mean - 2.0);
        assert_eq!(summary.machine["population_last"], expected_mean + 2.0);
        assert_eq!(summary.machine["population_mean"], expected_mean);
        assert_eq!(summary.machine["total_energy_first"], expected_mean - 2.0);
        assert_eq!(summary.machine["total_energy_last"], expected_mean + 2.0);
        assert_eq!(summary.machine["immigration_records"], 0);
        assert_eq!(summary.machine["emigration_records"], 0);
        assert_eq!(summary.machine["watermarks"]["scope"], "whole_run");
        assert!(summary.human_md.contains(&format!("island **{island}**")));
        assert!(summary.human_md.contains("biological birth records"));
        assert!(summary.human_md.contains("Whole-run persistence"));
        for report in ["metric-summary", "metric-distribution"] {
            let output = Registry::builtin().run(report, &cx, &params).unwrap();
            let probe = metric(&output.machine, "probe").unwrap();
            assert_eq!(probe["n"], 5);
            assert_eq!(
                probe["mean"].as_f64().unwrap().to_bits(),
                expected_mean.to_bits()
            );
            assert_eq!(
                output.machine["source"]["run_id"],
                cx.reader.run_id().to_string()
            );
            assert_eq!(output.machine["source"]["island_id"], island);
            assert_eq!(output.machine["source"]["explicit_island_selection"], true);
            assert_eq!(output.machine["source"]["row_count"], 5);
            assert_eq!(output.machine["source"]["first_tick"], 1);
            assert_eq!(output.machine["source"]["last_tick"], 5);
            assert_eq!(output.machine["source"]["truncated"], false);
            assert!(output.human_md.contains(&format!("island **{island}**")));
        }
        let params = ReportParams::from_pairs([
            format!("island_id={island}"),
            "window=2".to_owned(),
            "block_len=1".to_owned(),
            "resamples=64".to_owned(),
            "permutations=64".to_owned(),
        ])
        .unwrap();
        let output = Registry::builtin()
            .run("metric-changepoints", &cx, &params)
            .unwrap();
        assert_eq!(output.machine["source"]["island_id"], island);
        let shifts = output.machine["changepoints"].as_array().unwrap();
        assert_eq!(shifts.len(), 1);
        let before = shifts[0]["before_mean"].as_f64().unwrap();
        assert!((before - expected_mean).abs() < 3.0);

        let limited = cx
            .reader
            .recent_metric_page(2, Some(IslandId(island)))
            .unwrap();
        assert_eq!(limited.run_id, cx.reader.run_id());
        assert_eq!(limited.island_id, IslandId(island));
        assert!(limited.truncated);
        assert_eq!(
            limited
                .readings
                .iter()
                .map(|row| row.tick)
                .collect::<Vec<_>>(),
            [4, 5]
        );
        let exact = cx
            .reader
            .recent_metric_page(5, Some(IslandId(island)))
            .unwrap();
        assert!(
            !exact.truncated,
            "an exact-size page is not evidence of omitted history"
        );
    }
    cx.reader
        .close()
        .expect("release finished reader for the actual CLI");

    let refused_path = dir.path().join("unscoped-run-summary.json");
    let refused = std::process::Command::new(env!("CARGO_BIN_EXE_sb-analyze"))
        .arg(&path)
        .args(["run", "run-summary", "--json"])
        .arg(&refused_path)
        .output()
        .expect("execute the unscoped run-summary CLI");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("recent_ticks.island_scope"));
    assert!(
        !refused_path.exists(),
        "a refused summary must not publish JSON"
    );

    let json_path = dir.path().join("island-summary.json");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sb-analyze"))
        .arg(&path)
        .args(["run", "metric-summary", "--params", "island_id=7", "--json"])
        .arg(&json_path)
        .output()
        .expect("execute the report CLI");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(report["machine"]["source"]["island_id"], 7);
    assert_eq!(metric(&report["machine"], "probe").unwrap()["mean"], 103.0);

    let json_path = dir.path().join("island-run-summary.json");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sb-analyze"))
        .arg(&path)
        .args(["run", "run-summary", "--params", "island_id=7", "--json"])
        .arg(&json_path)
        .output()
        .expect("execute the scoped run-summary CLI");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(
        report["schema_version"],
        scriptbots_analytics::RUN_SUMMARY_SCHEMA_VERSION
    );
    assert_eq!(report["machine"]["source"]["island_id"], 7);
    assert_eq!(report["machine"]["population_mean"], 103.0);
    assert_eq!(report["machine"]["tick_count"], 5);
}

#[test]
fn a_recent_metric_page_cannot_hide_older_foreign_island_evidence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir
        .path()
        .join("sparse-islands.sqlite")
        .display()
        .to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create sparse islands");
    storage
        .persist_for_island(
            &batch(1, vec![MetricSample::new("probe", 100.0)]),
            IslandId(7),
        )
        .expect("persist older foreign population");
    storage
        .persist(&batch(9, vec![MetricSample::new("probe", 3.0)]))
        .expect("persist newest island-zero population");
    storage.flush().expect("flush");
    storage.close().expect("close");

    let cx = ReaderCtx::open(&path).expect("open recording");
    assert!(matches!(
        cx.reader.recent_ticks(1),
        Err(StorageError::InvalidData {
            context: "recent_ticks.island_scope",
            ..
        })
    ));
    assert!(matches!(
        cx.reader.recent_metrics(1),
        Err(StorageError::InvalidData {
            context: "recent_metrics.island_scope",
            ..
        })
    ));
    let older = cx.reader.recent_metric_page(1, Some(IslandId(7))).unwrap();
    assert_eq!(older.readings.len(), 1);
    assert_eq!(older.readings[0].tick, 1);
    assert_eq!(older.readings[0].value.to_bits(), 100.0_f64.to_bits());
    assert!(!older.truncated);
    let newest = cx.reader.recent_metric_page(1, Some(IslandId(0))).unwrap();
    assert_eq!(newest.readings[0].tick, 9);
    assert_eq!(newest.readings[0].value.to_bits(), 3.0_f64.to_bits());
    assert!(!newest.truncated);
}

#[test]
fn the_report_keeps_single_island_metrics_separate_from_other_runs() -> Result<(), String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("runs.sqlite").display().to_string();
    let single_run = RunId::new(101);
    let foreign_run = RunId::new(202);
    let mut storage =
        Storage::create_new_file_for_run(&path, RunManifestRecord::unattributed(single_run))
            .expect("create single-island run");
    for value in 1_u32..=5 {
        storage
            .persist(&batch(
                u64::from(value),
                vec![MetricSample::new("probe", f64::from(value))],
            ))
            .expect("persist single-island metrics");
    }
    storage.flush().expect("flush single-island run");
    storage.close().expect("close single-island run");
    let mut foreign = Storage::append_run(&path, RunManifestRecord::unattributed(foreign_run))
        .expect("append independent foreign-island run");
    foreign
        .persist_for_island(
            &batch(1, vec![MetricSample::new("probe", 100.0)]),
            IslandId(7),
        )
        .expect("persist foreign-island metric");
    foreign.flush().expect("flush foreign run");
    foreign.close().expect("close foreign run");

    let cx = ReaderCtx::open_for_run(&path, single_run).expect("select single-island run");
    let output = Registry::builtin()
        .run("metric-summary", &cx, &ReportParams::default())
        .expect("another run's islands must not contaminate or block this run");
    let probe = metric(&output.machine, "probe")?;
    assert_eq!(probe["n"], 5);
    assert_eq!(probe["mean"].as_f64().unwrap().to_bits(), 3.0_f64.to_bits());
    let summary = Registry::builtin()
        .run("run-summary", &cx, &ReportParams::default())
        .expect("foreign islands in another run must not block the selected run summary");
    assert_eq!(summary.machine["tick_count"], 5);
    cx.reader.close().expect("release finished-run lease");

    let cx = ReaderCtx::open_for_run(&path, foreign_run).expect("select nonzero-island run");
    assert!(matches!(
        Registry::builtin().run("metric-summary", &cx, &ReportParams::default()),
        Err(AnalyticsError::Storage(StorageError::InvalidData {
            context: "recent_metrics.island_scope",
            ..
        }))
    ));
    let params = ReportParams::from_pairs(["island_id=7".to_owned()]).unwrap();
    let output = Registry::builtin()
        .run("metric-summary", &cx, &params)
        .unwrap();
    assert_eq!(output.machine["source"]["run_id"], foreign_run.to_string());
    assert_eq!(metric(&output.machine, "probe")?["n"], 1);
    assert_eq!(metric(&output.machine, "probe")?["mean"], 100.0);
    assert!(cx.reader.recent_metric_page(8, Some(IslandId(0))).is_err());
    let summary = Registry::builtin()
        .run("run-summary", &cx, &params)
        .unwrap();
    assert_eq!(summary.machine["source"]["run_id"], foreign_run.to_string());
    assert_eq!(summary.machine["source"]["island_id"], 7);
    assert_eq!(summary.machine["tick_count"], 1);
    assert_eq!(summary.machine["source"]["row_count"], 1);
    assert_eq!(summary.machine["source"]["first_tick"], 1);
    assert_eq!(summary.machine["source"]["last_tick"], 1);
    Ok(())
}

#[test]
fn explicit_metric_selection_distinguishes_missing_islands_from_known_empty_ones() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty-island.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).unwrap();
    storage
        .persist_for_island(&batch(1, Vec::new()), IslandId(7))
        .unwrap();
    storage
        .persist_for_island(&batch(2, Vec::new()), IslandId(u32::MAX))
        .unwrap();
    storage.close().unwrap();

    let cx = ReaderCtx::open(&path).unwrap();
    let page = cx.reader.recent_metric_page(1, Some(IslandId(7))).unwrap();
    assert!(page.readings.is_empty());
    assert!(!page.truncated);
    let maximum = cx
        .reader
        .recent_metric_page(1, Some(IslandId(u32::MAX)))
        .unwrap();
    assert_eq!(maximum.island_id, IslandId(u32::MAX));
    assert!(maximum.readings.is_empty());
    for island in [0, 6] {
        assert!(matches!(
            cx.reader.recent_metric_page(1, Some(IslandId(island))),
            Err(StorageError::InvalidData {
                context: "recent_metrics.island_scope",
                ..
            })
        ));
    }
    for limit in [0, 4_097, usize::MAX] {
        assert!(matches!(
            cx.reader.recent_metric_page(limit, Some(IslandId(7))),
            Err(StorageError::InvalidData {
                context: "recent_metrics.limit",
                ..
            })
        ));
    }
    let params = ReportParams::from_pairs(["island_id=7".to_owned()]).unwrap();
    let output = Registry::builtin()
        .run("metric-summary", &cx, &params)
        .unwrap();
    assert_eq!(output.machine["source"]["row_count"], 0);
    assert!(output.machine["source"]["first_tick"].is_null());
    assert!(output.machine["metrics"].as_array().unwrap().is_empty());
    let params = ReportParams::from_pairs([format!("island_id={}", u32::MAX)]).unwrap();
    let output = Registry::builtin()
        .run("metric-summary", &cx, &params)
        .unwrap();
    assert_eq!(output.machine["source"]["island_id"], u32::MAX);
}

#[test]
fn scalar_metric_reports_reject_invalid_or_misspelled_island_selectors() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(&dir);
    let cx = ReaderCtx::open(&path).unwrap();
    for report in [
        "metric-summary",
        "metric-distribution",
        "metric-changepoints",
        "run-summary",
    ] {
        for raw in ["", "-1", "+1", "1.0", "4294967296", "any", "NaN"] {
            let params = ReportParams::from_pairs([format!("island_id={raw}")]).unwrap();
            assert!(
                matches!(
                    Registry::builtin().run(report, &cx, &params),
                    Err(AnalyticsError::BadParam { name, .. }) if name == "island_id"
                ),
                "{report} accepted {raw:?}"
            );
        }
        let params = ReportParams::from_pairs(["island=0".to_owned()]).unwrap();
        assert!(matches!(
            Registry::builtin().run(report, &cx, &params),
            Err(AnalyticsError::BadParam { name, .. }) if name == "island"
        ));
    }
}

#[test]
fn metric_pages_release_read_transactions_and_recheck_live_island_membership() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("live-metrics.sqlite").display().to_string();
    let mut writer = Storage::create_unattributed_file(&path).unwrap();
    writer
        .persist(&batch(1, vec![MetricSample::new("probe", 1.0)]))
        .unwrap();
    writer.flush().unwrap();
    let reader = scriptbots_storage::StorageReader::open(&path).unwrap();
    assert_eq!(
        reader.recent_metric_page(8, None).unwrap().readings.len(),
        1
    );
    assert_eq!(reader.recent_ticks(8).unwrap().len(), 1);

    let zero = batch(2, vec![MetricSample::new("probe", 2.0)]);
    let seven = batch(2, vec![MetricSample::new("probe", 102.0)]);
    writer
        .persist_barrier(&[(IslandId(0), &zero), (IslandId(7), &seven)])
        .unwrap();
    writer.flush().unwrap();
    assert!(matches!(
        reader.recent_ticks(8),
        Err(StorageError::InvalidData {
            context: "recent_ticks.island_scope",
            ..
        })
    ));
    assert!(matches!(
        reader.recent_metric_page(8, None),
        Err(StorageError::InvalidData {
            context: "recent_metrics.island_scope",
            ..
        })
    ));
    let selected = reader.recent_metric_page(8, Some(IslandId(7))).unwrap();
    assert_eq!(selected.readings.len(), 1);
    assert_eq!(selected.readings[0].value.to_bits(), 102.0_f64.to_bits());
    assert!(!selected.truncated);
    assert_eq!(
        reader
            .recent_metric_page(8, Some(IslandId(0)))
            .unwrap()
            .readings
            .len(),
        2
    );
    assert_eq!(
        reader.recent_tick_page(1, Some(IslandId(7))).unwrap().ticks[0].tick,
        2
    );
    assert!(
        !reader
            .recent_tick_page(1, Some(IslandId(7)))
            .unwrap()
            .truncated
    );
    assert!(
        reader
            .recent_tick_page(1, Some(IslandId(0)))
            .unwrap()
            .truncated
    );
    assert!(reader.recent_tick_page(1, Some(IslandId(8))).is_err());
    assert!(reader.island_ledger_summary(Some(IslandId(8))).is_err());
    assert_eq!(
        reader
            .island_ledger_summary(Some(IslandId(7)))
            .unwrap()
            .tick_count,
        1
    );
    writer.persist(&batch(3, Vec::new())).unwrap();
    writer.flush().unwrap();
    let newest = reader.recent_tick_page(1, Some(IslandId(0))).unwrap();
    assert_eq!(newest.ticks[0].tick, 3);
    assert!(newest.truncated);
    assert_eq!(
        reader
            .island_ledger_summary(Some(IslandId(0)))
            .unwrap()
            .tick_count,
        3
    );
    reader.close().unwrap();
    writer.close().unwrap();
}
