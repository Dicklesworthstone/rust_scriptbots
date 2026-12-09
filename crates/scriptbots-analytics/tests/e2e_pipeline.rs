//! End-to-end analytics pipeline integration test (`bd-2z0.11.9`).
//!
//! Validates the complete scientific analysis journey:
//! 1. A hand-built seeded fixture with a planted mean-energy collapse and periodic-combat
//!    null control derived from agent states and replay events. Separate synthetic metric series
//!    exercise distribution, changepoint, and paired-run reports.
//! 2. Execution of the registered report suite, with the real-world test also invoking the CLI.
//! 3. Ground-truth invariant assertions across reports (significance under FDR, false-positive control,
//!    lineage component conservation, descendant birth accounting).
//! 4. Parquet export (Apache `parquet` writer) with exact SQL row count equality & round-trip verification.
//! 5. Graph export verification (lineage, dynasty, interaction in `GraphML` and Edge-List).
//! 6. FTS5 narrative event search verification.
//! 7. Structured MANIFEST.json artifact emission.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use scriptbots_analytics::dataframe::{
    AnalyticsExportFormat, export_database_table, read_parquet_batch,
};
use scriptbots_analytics::{ReaderCtx, Registry, ReportParams};
use scriptbots_core::narrative::{
    EventKind, EventRecord, METRIC_COMBAT, METRIC_ENERGY, NarrativeInputRecordV1,
};
use scriptbots_core::{
    AgentData, AgentIdentity, AgentRuntime, AgentState, AgentUid, BirthOrigin, BirthRecord,
    BrainBinding, Generation, INTERACTION_EVENTS_OBSERVED_KIND, INTERACTION_EVENTS_PERSISTED_KIND,
    MetricSample, PersistenceBatch, PersistenceEvent, PersistenceEventKind, Position, ReplayEvent,
    ReplayEventKind, ReplayInteractionKind, Tick, TickSummary, Velocity,
};
use scriptbots_storage::{ExportTable, OpenFlags, RowExt, Storage, open_with_flags};
use serde::{Deserialize, Serialize};

// The existing public report contract, pinned by identities rather than a prose count.
const REQUIRED_REPORT_NAMES: &[&str] = &[
    "run-summary",
    "narrative-timeline",
    "narrative-reconstruct",
    "replay-timeline",
    "metric-summary",
    "metric-changepoints",
    "compare-runs",
    "metric-distribution",
    "phenotype-interactions",
    "lineage-fitness",
    "lineage-structure",
    "dynasty-communities",
    "interaction-centrality",
    "narrative-validate",
    "receiver-hearing-response",
    "resource-episodes",
];

fn response_params() -> ReportParams {
    ReportParams::from_pairs(
        ["island_id=0", "agent_uid=1", "first_tick=1", "last_tick=128"].map(str::to_owned),
    )
    .expect("receiver report selection")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StageRecord {
    stage: String,
    duration_ms: u128,
    status: String,
    details: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InvariantRecord {
    invariant: String,
    expected: serde_json::Value,
    observed: serde_json::Value,
    status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct E2eManifest {
    schema: String,
    evidence_class: String,
    source_commit: Option<String>,
    compiler_identity: Option<String>,
    retained_root: String,
    run_id: String,
    verdict: String,
    total_duration_ms: u128,
    stages: Vec<StageRecord>,
    invariants: Vec<InvariantRecord>,
}

fn make_agent(uid: u64, tick: u64, generation_num: u32, parent: Option<u64>) -> AgentState {
    let data = AgentData {
        position: Position::new(
            10.0 * f32::from(u16::try_from(uid).expect("uid fits u16")),
            20.0 * f32::from(u16::try_from(tick % 10).expect("tick fits u16")),
        ),
        velocity: Velocity::new(1.0, 0.0),
        heading: 0.0,
        health: 100.0,
        generation: Generation(generation_num),
        age: u32::try_from(tick).expect("tick fits u32"),
        ..AgentData::default()
    };
    let runtime = AgentRuntime {
        energy: 120.0,
        herbivore_tendency: 0.8,
        brain: BrainBinding::Legacy {
            runner: None,
            registry_key: None,
            kind: "mlp".to_string(),
        },
        lineage: [parent.map(AgentUid), None],
        hybrid: false,
        ..AgentRuntime::default()
    };
    AgentState {
        id: scriptbots_core::AgentId::default(),
        identity: AgentIdentity {
            uid: AgentUid(uid),
            spawn_ordinal: uid - 1,
            birth_ordinal: if parent.is_some() { Some(uid) } else { None },
        },
        data,
        runtime,
    }
}

fn make_birth(
    tick: u64,
    uid: u64,
    parent: Option<u64>,
    generation_num: u32,
    origin: BirthOrigin,
) -> BirthRecord {
    BirthRecord {
        tick: Tick(tick),
        agent_uid: AgentUid(uid),
        spawn_ordinal: uid.saturating_sub(1),
        birth_ordinal: if parent.is_some() { Some(uid) } else { None },
        origin,
        parent_a: parent.map(AgentUid),
        parent_b: None,
        brain_kind: Some("mlp".to_string()),
        brain_key: None,
        herbivore_tendency: 0.8,
        generation: Generation(generation_num),
        position: Position::new(10.0, 10.0),
        is_hybrid: false,
    }
}

fn empty_summary(tick: u64, pop: usize, births: usize) -> TickSummary {
    TickSummary {
        tick: Tick(tick),
        agent_count: pop,
        births,
        deaths: 0,
        total_energy: 120.0 * f32::from(u16::try_from(pop).expect("pop fits u16")),
        average_energy: 120.0,
        average_health: 100.0,
        max_age: u32::try_from(tick).expect("tick fits u32"),
        spike_hits: 0,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "fixture populates 200 ticks with seeded regime shift and control"
)]
fn populate_seeded_fixture(dir: &Path) -> (String, String) {
    let run_path = dir.join("run.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&run_path).expect("create run db");
    let narrative_config = scriptbots_core::ScriptBotsConfig::default();

    let wobble = |tick: u64| -> f64 {
        let phase = u32::try_from(tick % 5).expect("fit");
        (f64::from(phase) - 2.0) * 0.2
    };

    let noise = |tick: u64| -> f64 {
        let phase = u32::try_from(tick % 7).expect("fit");
        (f64::from(phase) - 3.0) * 0.4
    };

    for tick in 0..=200u64 {
        // These independent synthetic series exercise generic metric reports; they
        // do not stand in for the actual population or canonical detector inputs.
        let pop_val = if tick < 100 { 40.0 } else { 10.0 } + wobble(tick);
        let energy_val = 50.0 + noise(tick);

        let mut agents = Vec::new();
        let mut births = Vec::new();
        let mut replay_events = Vec::new();

        if tick == 0 {
            // Founders seeded at tick 0
            for uid in 1..=4u64 {
                agents.push(make_agent(uid, tick, 0, None));
                births.push(make_birth(tick, uid, None, 0, BirthOrigin::Seeded));
            }
        } else {
            // Founders alive throughout
            for uid in 1..=4u64 {
                agents.push(make_agent(uid, tick, 0, None));
            }

            // Offspring births at ticks 10, 20, 30
            if tick == 10 {
                births.push(make_birth(tick, 5, Some(1), 1, BirthOrigin::Born));
                agents.push(make_agent(5, tick, 1, Some(1)));
            } else if tick > 10 {
                agents.push(make_agent(5, tick, 1, Some(1)));
            }

            if tick == 20 {
                births.push(make_birth(tick, 6, Some(2), 1, BirthOrigin::Born));
                agents.push(make_agent(6, tick, 1, Some(2)));
            } else if tick > 20 {
                agents.push(make_agent(6, tick, 1, Some(2)));
            }

            if tick == 30 {
                births.push(make_birth(tick, 7, Some(3), 1, BirthOrigin::Born));
                agents.push(make_agent(7, tick, 1, Some(3)));
            } else if tick > 30 {
                agents.push(make_agent(7, tick, 1, Some(3)));
            }
        }

        // Plant a real change in this fixture's agent states, so persisted summary
        // energy and canonical detector inputs describe the same population.
        let phase = f32::from(u16::try_from(tick % 5).expect("energy phase fits u16"));
        #[expect(
            clippy::suboptimal_flops,
            reason = "fixture arithmetic; keep the exact f32 so planted energy stays bit-stable"
        )]
        let agent_energy = if tick < 100 { 40.0 } else { 10.0 } + (phase - 2.0) * 0.2;
        for agent in &mut agents {
            agent.runtime.energy = agent_energy;
        }

        // Interactions recorded periodically. Each 30-tick certification window
        // contains three combat hits, making their rate a stationary null control.
        if tick > 0 && tick % 10 == 0 {
            replay_events.push(ReplayEvent {
                agent_uid: Some(AgentUid(1)),
                position: None,
                counterpart: Some(AgentUid(2)),
                counterpart_position: None,
                kind: ReplayEventKind::Interaction {
                    tick: Tick(tick),
                    ordinal: 0,
                    kind: ReplayInteractionKind::Combat,
                    magnitude: 5.0,
                },
            });
            replay_events.push(ReplayEvent {
                agent_uid: Some(AgentUid(2)),
                position: None,
                counterpart: Some(AgentUid(3)),
                counterpart_position: None,
                kind: ReplayEventKind::Interaction {
                    tick: Tick(tick),
                    ordinal: 1,
                    kind: ReplayInteractionKind::FoodShare,
                    magnitude: 3.0,
                },
            });
        }

        let born_count = births
            .iter()
            .filter(|b| b.origin == BirthOrigin::Born)
            .count();

        let mut events = Vec::new();
        if born_count > 0 {
            events.push(PersistenceEvent::new(
                PersistenceEventKind::Births,
                born_count,
            ));
        }

        let interactions_count = replay_events
            .iter()
            .filter(|e| matches!(e.kind, ReplayEventKind::Interaction { .. }))
            .count();

        if interactions_count > 0 {
            events.push(PersistenceEvent::new(
                PersistenceEventKind::Custom(std::borrow::Cow::Borrowed(
                    INTERACTION_EVENTS_OBSERVED_KIND,
                )),
                interactions_count,
            ));
            events.push(PersistenceEvent::new(
                PersistenceEventKind::Custom(std::borrow::Cow::Borrowed(
                    INTERACTION_EVENTS_PERSISTED_KIND,
                )),
                interactions_count,
            ));
        }

        let mut summary = empty_summary(tick, agents.len(), born_count);
        summary.total_energy = agents.iter().map(|agent| agent.runtime.energy).sum();
        summary.average_energy = summary.total_energy
            / f32::from(u16::try_from(agents.len()).expect("fixture population fits u16"));
        summary.spike_hits = u32::try_from(
            replay_events
                .iter()
                .filter(|event| {
                    matches!(
                        event.kind,
                        ReplayEventKind::Interaction {
                            kind: ReplayInteractionKind::Combat,
                            ..
                        }
                    )
                })
                .count(),
        )
        .expect("fixture combat count fits u32");

        let mut batch = PersistenceBatch {
            summary,
            epoch: 1,
            closed: false,
            metrics: vec![
                MetricSample::new("population", pop_val),
                MetricSample::new("energy", energy_val),
            ],
            events,
            agents,
            births,
            deaths: Vec::new(),
            replay_events,
            narrative_events: Vec::new(),
            genomes: Vec::new(),
        };

        if tick > 0 {
            let record = NarrativeInputRecordV1::from_summary(&batch.summary, 0, &narrative_config)
                .expect("complete detector input fixture");
            batch.replay_events.push(ReplayEvent {
                agent_uid: None,
                position: None,
                counterpart: None,
                counterpart_position: None,
                kind: ReplayEventKind::NarrativeInputV1 { record },
            });
        }

        if tick == 100 {
            // Planted mean-energy change in the canonical detector evidence.
            batch.narrative_events.push(EventRecord {
                schema_version: 1,
                tick: Tick(100),
                kind: EventKind::EnergyCollapse,
                severity: 0.95,
                magnitude: 30.0,
                window: (70, 130),
                metric: METRIC_ENERGY.to_owned(),
                before: 40.0,
                after: 10.0,
                score: 15.0,
                subject: None,
                human_text: "drought triggered catastrophic mean energy collapse".to_owned(),
            });

            // Deliberately planted false-positive candidate: the combat rate has
            // the same nonzero variance and mean in both exact 30-tick windows.
            batch.narrative_events.push(EventRecord {
                schema_version: 1,
                tick: Tick(100),
                kind: EventKind::CombatSurge,
                severity: 0.2,
                magnitude: 0.0,
                window: (70, 130),
                metric: METRIC_COMBAT.to_owned(),
                before: 0.1,
                after: 0.1,
                score: 0.05,
                subject: None,
                human_text: "stationary periodic combat fluctuation".to_owned(),
            });
        }

        storage.persist(&batch).expect("persist batch");
    }

    storage.flush().expect("flush run db");
    storage.close().expect("close run db");

    // A second synthetic trajectory for descriptive endpoint comparison; these ticks
    // do not represent independent matched-seed replications.
    let ctrl_path = dir.join("control.sqlite").display().to_string();
    let mut ctrl_storage =
        Storage::create_unattributed_file(&ctrl_path).expect("create control db");
    for tick in 0..=200u64 {
        let pop_val = 40.0 + wobble(tick);
        let mut births = Vec::new();
        if tick == 0 {
            for uid in 1..=4u64 {
                births.push(make_birth(tick, uid, None, 0, BirthOrigin::Seeded));
            }
        }
        let batch = PersistenceBatch {
            summary: empty_summary(tick, 4, 0),
            epoch: 1,
            closed: false,
            metrics: vec![
                MetricSample::new("population", pop_val),
                MetricSample::new("energy", 50.0 + noise(tick)),
            ],
            events: Vec::new(),
            agents: (1..=4u64)
                .map(|uid| make_agent(uid, tick, 0, None))
                .collect(),
            births,
            deaths: Vec::new(),
            replay_events: Vec::new(),
            narrative_events: Vec::new(),
            genomes: Vec::new(),
        };
        ctrl_storage.persist(&batch).expect("persist control batch");
    }
    ctrl_storage.flush().expect("flush control db");
    ctrl_storage.close().expect("close control db");

    (run_path, ctrl_path)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive 7-stage end-to-end scientific analytics pipeline test"
)]
fn test_analytics_e2e_full_pipeline_and_invariants() {
    let start_total = Instant::now();
    let temp_dir = tempfile::tempdir().expect("tempdir").keep();
    let (run_db, ctrl_db) = populate_seeded_fixture(&temp_dir);

    let mut stages = Vec::new();
    let mut invariants = Vec::new();

    // ------------------------------------------------------------------------
    // STAGE 1: Verify the hand-built statistical fixture was persisted
    // ------------------------------------------------------------------------
    let t0 = Instant::now();
    let cx = ReaderCtx::open(&run_db).expect("open reader context");
    let total_metrics = cx.reader.recent_metrics(4096).expect("read metrics").len();
    let total_events = cx.reader.recent_run_events(100).expect("read events").len();
    assert!(total_metrics >= 400, "metrics table must have >= 400 rows");
    assert_eq!(total_events, 2, "must have exactly 2 narrative events");

    stages.push(StageRecord {
        stage: "synthetic_fixture_persistence".to_string(),
        duration_ms: t0.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({
            "metrics_rows": total_metrics,
            "events_rows": total_events,
            "run_db": run_db,
        }),
    });

    // ------------------------------------------------------------------------
    // STAGE 2: Execute every declared report
    // ------------------------------------------------------------------------
    let t1 = Instant::now();
    let registry = Registry::builtin();
    let report_names: Vec<&str> = registry.list().into_iter().map(|(n, _)| n).collect();

    assert_eq!(report_names.len(), REQUIRED_REPORT_NAMES.len());
    assert_eq!(
        report_names
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        REQUIRED_REPORT_NAMES
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        "every previously declared report must still be present"
    );
    assert_eq!(
        report_names
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        report_names.len(),
        "duplicate report declarations: {report_names:?}"
    );

    let mut report_machines = std::collections::BTreeMap::new();
    for name in &report_names {
        let t_rep = Instant::now();
        let params = if *name == "compare-runs" {
            ReportParams::from_pairs([format!("treatment_db={ctrl_db}")]).expect("compare params")
        } else if *name == "receiver-hearing-response" {
            response_params()
        } else if *name == "narrative-validate" {
            ReportParams::from_pairs([
                "window=30".to_string(),
                "fdr=0.05".to_string(),
                "resamples=100".to_string(),
                "permutations=100".to_string(),
            ])
            .expect("params")
        } else {
            ReportParams::default()
        };

        let output = registry.run(name, &cx, &params).unwrap_or_else(|e| {
            panic!("report '{name}' failed execution: {e}");
        });
        println!(
            "Report '{name}' executed in {} ms",
            t_rep.elapsed().as_millis()
        );
        assert!(
            !output.human_md.is_empty(),
            "report '{name}' markdown must not be empty"
        );
        if *name == "narrative-validate" {
            assert_eq!(
                output.schema_version,
                scriptbots_analytics::NARRATIVE_VALIDATE_SCHEMA_VERSION,
                "canonical evidence report schema"
            );
        }
        if *name == "compare-runs" {
            assert_eq!(output.schema_version, 3, "run/island endpoint comparison schema");
            assert_eq!(output.machine["mode"], "descriptive_pair");
            assert_eq!(
                output.machine["inference_status"],
                "insufficient_independent_pairs"
            );
            assert_eq!(output.machine["significant"], 0);
            for metric in output.machine["metrics"].as_array().expect("comparisons") {
                assert!(metric["p_value"].is_null());
                assert!(metric["ci_lower"].is_null());
                assert!(metric["ci_upper"].is_null());
            }
        }
        report_machines.insert(name.to_string(), output.machine);
    }

    stages.push(StageRecord {
        stage: "report_suite_execution".to_string(),
        duration_ms: t1.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({
            "reports_executed": report_names,
            "required_reports": REQUIRED_REPORT_NAMES,
        }),
    });

    // ------------------------------------------------------------------------
    // STAGE 3: Cross-Report Invariant Assertions
    // ------------------------------------------------------------------------
    let t2 = Instant::now();

    // Invariant 1: run-summary accounts for all 201 ticks and 3 birth records
    let run_summary = &report_machines["run-summary"];
    let ticks_persisted = run_summary["tick_count"].as_u64().unwrap_or(0);
    let births_persisted = run_summary["birth_records"].as_u64().unwrap_or(0);
    assert_eq!(
        ticks_persisted, 201,
        "run-summary must account for all 201 ticks"
    );
    assert_eq!(
        births_persisted, 3,
        "run-summary must account for 3 demographic births"
    );
    invariants.push(InvariantRecord {
        invariant: "run_summary_accounting_verified".to_string(),
        expected: serde_json::json!({ "tick_count": 201, "birth_records": 3 }),
        observed: serde_json::json!({ "tick_count": ticks_persisted, "birth_records": births_persisted }),
        status: "pass".to_string(),
    });

    // Invariant 2: both independently persisted streams reach their own timeline.
    let timeline = &report_machines["narrative-timeline"];
    let timeline_events = timeline["events"].as_array().expect("timeline events");
    assert_eq!(timeline_events.len(), 2, "both planted narrative records");
    assert_eq!(timeline_events[0]["record"]["tick"], 100);
    assert_eq!(timeline_events[0]["record"]["kind"], "combat_surge");
    assert_eq!(timeline_events[0]["record"]["metric"], METRIC_COMBAT);
    assert_eq!(timeline_events[1]["record"]["tick"], 100);
    assert_eq!(timeline_events[1]["record"]["kind"], "energy_collapse");
    assert_eq!(timeline_events[1]["record"]["metric"], METRIC_ENERGY);
    invariants.push(InvariantRecord {
        invariant: "narrative_timeline_typed_records_present".to_string(),
        expected: serde_json::json!({ "events_count": 2 }),
        observed: serde_json::json!({ "events_count": timeline_events.len() }),
        status: "pass".to_string(),
    });
    let replay_events = report_machines["replay-timeline"]["events"]
        .as_array()
        .expect("replay events");
    assert!(
        !replay_events.is_empty(),
        "replay-timeline must contain interaction replay events"
    );
    let replay_interactions = replay_events
        .iter()
        .filter(|event| event["event"]["kind"]["Interaction"].is_object())
        .count();
    assert_eq!(
        replay_interactions, 40,
        "canonical detector inputs must not mask missing interaction evidence"
    );
    invariants.push(InvariantRecord {
        invariant: "replay_timeline_replay_events_present".to_string(),
        expected: serde_json::json!({ "events_non_empty": true, "interaction_count": 40 }),
        observed: serde_json::json!({ "events_count": replay_events.len(), "interaction_count": replay_interactions }),
        status: "pass".to_string(),
    });

    // Invariant 3: narrative-validate certifies planted shift under FDR (p < 0.05, CI < 0)
    let validate = &report_machines["narrative-validate"];
    let validate_events = validate["events"].as_array().expect("validate events");
    assert_eq!(validate["inputs_read"], 200, "all canonical inputs read");
    assert_eq!(validate["skipped"], 0, "both exact windows are complete");
    let energy_validation = validate_events
        .iter()
        .find(|ev| ev["metric"] == METRIC_ENERGY)
        .expect("canonical energy event validated");

    assert_eq!(energy_validation["tick"].as_u64(), Some(100));
    assert_eq!(energy_validation["kind"].as_str(), Some("EnergyCollapse"));
    assert!(
        energy_validation["human_text"]
            .as_str()
            .is_some_and(|t| t.contains("drought")),
        "human_text must contain 'drought'"
    );

    let energy_sig = energy_validation["significant_fdr"].as_bool() == Some(true);
    let energy_p = energy_validation["p_value"].as_f64().unwrap_or(1.0);
    let energy_ci_upper = energy_validation["ci_upper"].as_f64().unwrap_or(0.0);
    let energy_valid = energy_sig && energy_p < 0.05 && energy_ci_upper < 0.0;

    invariants.push(InvariantRecord {
        invariant: "planted_shift_significant_fdr".to_string(),
        expected: serde_json::json!({ "significant_fdr": true, "p_value_max": 0.05, "ci_upper_max": 0.0, "tick": 100 }),
        observed: serde_json::json!({ "significant_fdr": energy_sig, "p_value": energy_p, "ci_upper": energy_ci_upper, "tick": energy_validation["tick"] }),
        status: if energy_valid { "pass" } else { "fail" }.to_string(),
    });
    assert!(
        energy_valid,
        "planted canonical energy shift must be certified significant with negative CI"
    );

    // Invariant 3: narrative-validate rejects null noise (false-positive control)
    let combat_validation = validate_events
        .iter()
        .find(|ev| ev["metric"] == METRIC_COMBAT)
        .expect("canonical combat event validated");
    assert_eq!(combat_validation["tick"].as_u64(), Some(100));
    assert_eq!(combat_validation["kind"].as_str(), Some("CombatSurge"));

    let combat_not_significant = combat_validation["significant_fdr"].as_bool() == Some(false);
    invariants.push(InvariantRecord {
        invariant: "null_noise_not_significant".to_string(),
        expected: serde_json::json!({ "significant_fdr": false }),
        observed: serde_json::json!({ "significant_fdr": !combat_not_significant }),
        status: if combat_not_significant {
            "pass"
        } else {
            "fail"
        }
        .to_string(),
    });
    assert!(
        combat_not_significant,
        "stationary periodic combat must not be certified significant"
    );

    // Invariant 4 & 5: lineage structure founder components and descendant conservation
    let lineage = &report_machines["lineage-structure"];
    let founder_components = lineage["weakly_connected_components_count"]
        .as_u64()
        .unwrap_or(0);
    let edge_count = lineage["edge_count"].as_u64().unwrap_or(0);
    let node_count = lineage["node_count"].as_u64().unwrap_or(0);

    invariants.push(InvariantRecord {
        invariant: "lineage_founder_components_conserved".to_string(),
        expected: serde_json::json!(4),
        observed: serde_json::json!(founder_components),
        status: if founder_components == 4 {
            "pass"
        } else {
            "fail"
        }
        .to_string(),
    });
    assert_eq!(
        founder_components, 4,
        "founder component count must strictly match initial 4 cohorts"
    );

    invariants.push(InvariantRecord {
        invariant: "lineage_descendants_match_births".to_string(),
        expected: serde_json::json!(3),
        observed: serde_json::json!(edge_count),
        status: if edge_count == 3 { "pass" } else { "fail" }.to_string(),
    });
    assert_eq!(
        edge_count, 3,
        "descendant counts must match the 3 recorded births"
    );
    assert_eq!(
        node_count, 7,
        "total lineage nodes must match 4 founders + 3 births"
    );

    stages.push(StageRecord {
        stage: "ground_truth_invariants".to_string(),
        duration_ms: t2.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({ "invariants_count": invariants.len() }),
    });

    // ------------------------------------------------------------------------
    // STAGE 4: FrankenPandas Export and SQL Count Verification
    // ------------------------------------------------------------------------
    let t3 = Instant::now();
    let export_dir = temp_dir.join("exports");
    fs::create_dir_all(&export_dir).expect("create export dir");

    let tables = [
        ExportTable::Run,
        ExportTable::Agent,
        ExportTable::Lineage,
        ExportTable::Event,
        ExportTable::Metric,
    ];

    let run_id = cx.reader.run_id().to_string();
    for table in tables {
        let path = export_database_table(
            &cx.reader,
            table,
            AnalyticsExportFormat::Parquet,
            &export_dir,
            true, // with round-trip verification
        )
        .expect("export table to parquet");
        assert!(path.exists(), "exported parquet file must exist");
    }
    drop(cx);

    // CLI invocation: sb-analyze export --format parquet --verify
    let cli_export_dir = temp_dir.join("cli_exports");
    let sb_analyze_bin = env!("CARGO_BIN_EXE_sb-analyze");
    let export_status = Command::new(sb_analyze_bin)
        .arg(&run_db)
        .arg("export")
        .arg("--format")
        .arg("parquet")
        .arg("--verify")
        .arg("--out-dir")
        .arg(&cli_export_dir)
        .status()
        .expect("run sb-analyze export");
    assert!(
        export_status.success(),
        "sb-analyze export CLI command failed"
    );

    // SQL row counts match DataFrame export row counts
    let conn =
        open_with_flags(&run_db, OpenFlags::SQLITE_OPEN_READ_ONLY).expect("open raw db connection");
    let sql_run_count: i64 = conn
        .query_row("SELECT count(*) FROM runs")
        .expect("query runs")
        .get_typed(0)
        .expect("get count");
    let sql_metric_count: i64 = conn
        .query_row("SELECT count(*) FROM metrics")
        .expect("query metrics")
        .get_typed(0)
        .expect("get count");
    let sql_agent_count: i64 = conn
        .query_row("SELECT count(*) FROM agents")
        .expect("query agents")
        .get_typed(0)
        .expect("get count");
    let sql_lineage_count: i64 = conn
        .query_row("SELECT count(*) FROM lineage_edges")
        .expect("query lineage_edges")
        .get_typed(0)
        .expect("get count");
    let sql_event_count: i64 = conn
        .query_row("SELECT count(*) FROM replay_events")
        .expect("query replay_events")
        .get_typed(0)
        .expect("get count");
    let _ = conn.close_without_checkpoint();

    let pq_run_rows = read_parquet_batch(&export_dir.join(format!("{run_id}_run.parquet")))
        .expect("read run pq")
        .num_rows();
    let pq_metric_rows = read_parquet_batch(&export_dir.join(format!("{run_id}_metric.parquet")))
        .expect("read metric pq")
        .num_rows();
    let pq_agent_rows = read_parquet_batch(&export_dir.join(format!("{run_id}_agent.parquet")))
        .expect("read agent pq")
        .num_rows();
    let pq_lineage_rows = read_parquet_batch(&export_dir.join(format!("{run_id}_lineage.parquet")))
        .expect("read lineage pq")
        .num_rows();
    let pq_event_rows = read_parquet_batch(&export_dir.join(format!("{run_id}_event.parquet")))
        .expect("read event pq")
        .num_rows();

    assert_eq!(
        pq_run_rows,
        usize::try_from(sql_run_count).unwrap(),
        "run parquet rows == sql"
    );
    assert_eq!(
        pq_metric_rows,
        usize::try_from(sql_metric_count).unwrap(),
        "metric parquet rows == sql"
    );
    assert_eq!(
        pq_agent_rows,
        usize::try_from(sql_agent_count).unwrap(),
        "agent parquet rows == sql"
    );
    assert_eq!(
        pq_lineage_rows,
        usize::try_from(sql_lineage_count).unwrap(),
        "lineage parquet rows == sql"
    );
    assert_eq!(
        pq_event_rows,
        usize::try_from(sql_event_count).unwrap(),
        "event parquet rows == sql"
    );

    invariants.push(InvariantRecord {
        invariant: "parquet_sql_row_count_equality".to_string(),
        expected: serde_json::json!({
            "sql_runs": sql_run_count,
            "sql_metrics": sql_metric_count,
            "sql_agents": sql_agent_count,
            "sql_lineage": sql_lineage_count,
            "sql_events": sql_event_count,
        }),
        observed: serde_json::json!({
            "pq_runs": pq_run_rows,
            "pq_metrics": pq_metric_rows,
            "pq_agents": pq_agent_rows,
            "pq_lineage": pq_lineage_rows,
            "pq_events": pq_event_rows,
        }),
        status: "pass".to_string(),
    });

    // Also run sb-analyze summarize
    let summary_dir = temp_dir.join("summaries");
    let summarize_status = Command::new(sb_analyze_bin)
        .arg(&run_db)
        .arg("summarize")
        .arg("--epoch-size")
        .arg("50")
        .arg("--rolling-window")
        .arg("10")
        .arg("--out-dir")
        .arg(&summary_dir)
        .status()
        .expect("run sb-analyze summarize");
    assert!(
        summarize_status.success(),
        "sb-analyze summarize CLI command failed"
    );
    assert!(
        summary_dir.join("summary.json").exists(),
        "summary.json must exist"
    );
    assert!(
        summary_dir.join("summary.md").exists(),
        "summary.md must exist"
    );

    stages.push(StageRecord {
        stage: "frankenpandas_export_and_summary".to_string(),
        duration_ms: t3.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({
            "parquet_tables_exported": tables.len(),
            "sql_metrics_count": sql_metric_count,
            "sql_runs_count": sql_run_count,
        }),
    });

    // ------------------------------------------------------------------------
    // STAGE 5: Graph Export Verification (Lineage, Dynasty, Interaction)
    // ------------------------------------------------------------------------
    let t4 = Instant::now();
    let graph_dir = temp_dir.join("graphs");
    fs::create_dir_all(&graph_dir).expect("create graph dir");

    let lineage_path = graph_dir.join("lineage.edgelist");
    let dynasty_path = graph_dir.join("dynasty.graphml");
    let interaction_path = graph_dir.join("interaction.edgelist");

    let g1 = Command::new(sb_analyze_bin)
        .arg(&run_db)
        .arg("export-graph")
        .arg("--graph")
        .arg("lineage")
        .arg("--format")
        .arg("edgelist")
        .arg("--out")
        .arg(&lineage_path)
        .status()
        .expect("export lineage graph");
    assert!(g1.success(), "export lineage graph failed");
    assert!(lineage_path.exists() && fs::metadata(&lineage_path).unwrap().len() > 0);

    let g2 = Command::new(sb_analyze_bin)
        .arg(&run_db)
        .arg("export-graph")
        .arg("--graph")
        .arg("dynasty")
        .arg("--format")
        .arg("graphml")
        .arg("--out")
        .arg(&dynasty_path)
        .status()
        .expect("export dynasty graph");
    assert!(g2.success(), "export dynasty graph failed");
    assert!(dynasty_path.exists() && fs::metadata(&dynasty_path).unwrap().len() > 0);

    let g3 = Command::new(sb_analyze_bin)
        .arg(&run_db)
        .arg("export-graph")
        .arg("--graph")
        .arg("interaction")
        .arg("--format")
        .arg("edgelist")
        .arg("--out")
        .arg(&interaction_path)
        .status()
        .expect("export interaction graph");
    assert!(g3.success(), "export interaction graph failed");
    assert!(interaction_path.exists() && fs::metadata(&interaction_path).unwrap().len() > 0);

    stages.push(StageRecord {
        stage: "graph_exports".to_string(),
        duration_ms: t4.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({
            "lineage_edgelist_bytes": fs::metadata(&lineage_path).unwrap().len(),
            "dynasty_graphml_bytes": fs::metadata(&dynasty_path).unwrap().len(),
            "interaction_edgelist_bytes": fs::metadata(&interaction_path).unwrap().len(),
        }),
    });

    // ------------------------------------------------------------------------
    // STAGE 6: FTS5 Narrative Search Verification
    // ------------------------------------------------------------------------
    let t5 = Instant::now();
    let cx = ReaderCtx::open(&run_db).expect("reopen reader context");
    let hits = cx
        .reader
        .search_narrative("drought", None, 10, None)
        .expect("search narrative for 'drought'");
    assert_eq!(hits.len(), 1, "drought search must find exactly 1 hit");
    assert_eq!(hits[0].tick(), Tick(100));
    assert!(hits[0].human_text().contains("drought"));

    invariants.push(InvariantRecord {
        invariant: "narrative_search_hit_confirmed".to_string(),
        expected: serde_json::json!({ "tick": 100, "query": "drought" }),
        observed: serde_json::json!({ "tick": hits[0].tick().0, "text": hits[0].human_text() }),
        status: "pass".to_string(),
    });

    stages.push(StageRecord {
        stage: "narrative_search_fts".to_string(),
        duration_ms: t5.elapsed().as_millis(),
        status: "pass".to_string(),
        details: serde_json::json!({ "hits_count": hits.len() }),
    });

    // ------------------------------------------------------------------------
    // STAGE 7: Emit Structured MANIFEST.json
    // ------------------------------------------------------------------------
    let total_duration = start_total.elapsed().as_millis();
    let manifest = E2eManifest {
        schema: "scriptbots.analytics.e2e-manifest.v2".to_string(),
        evidence_class: "synthetic_statistical_fixture".to_owned(),
        source_commit: option_env!("SCRIPTBOTS_SOURCE_REVISION").map(str::to_owned),
        compiler_identity: option_env!("SCRIPTBOTS_RUSTC_VV").map(str::to_owned),
        retained_root: temp_dir.display().to_string(),
        run_id: cx.reader.run_id().to_string(),
        verdict: "pass".to_string(),
        total_duration_ms: total_duration,
        stages,
        invariants,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    let manifest_path = temp_dir.join("MANIFEST.json");
    fs::write(&manifest_path, &manifest_json).expect("write manifest");

    if let Some(target_manifest) = std::env::var_os("SCRIPTBOTS_E2E_ANALYTICS_FIXTURE_MANIFEST") {
        fs::write(target_manifest, &manifest_json).expect("write manifest to target path");
    }

    // Machine-readable proof line for script/CI ingestion:
    println!(
        "E2E_ANALYTICS_MANIFEST: {}",
        serde_json::to_string(&manifest).expect("compact manifest")
    );
    println!(
        "MANIFEST successfully written to {}",
        manifest_path.display()
    );
}

/// Run a real seeded simulation into a run database, returning the database path and the
/// simulation's own ground truth: (ticks, born births, deaths, per-tick populations).
fn run_real_simulation(dir: &Path, name: &str, seed: u64) -> (String, u64, u64, u64, Vec<usize>) {
    use scriptbots_brain::mlp::{MlpBrain, MlpBrainFamily};
    use scriptbots_core::{ScriptBotsConfig, WorldState};
    use scriptbots_storage::StoragePipeline;

    const TICKS: u64 = 400;
    let run_path = dir.join(name).display().to_string();
    let mut pipeline = StoragePipeline::create_unattributed_file(&run_path).expect("create run db");
    let config = ScriptBotsConfig {
        rng_seed: Some(seed),
        persistence_interval: 1,
        reproduction_cooldown: 60,
        reproduction_attempt_chance: 0.2,
        ..ScriptBotsConfig::default()
    };
    let (width, height) = (config.world_width, config.world_height);
    let (mut world, mut session) =
        WorldState::with_persistence(config, Box::new(pipeline.sink())).expect("world");
    let brain = world
        .register_brain_family(MlpBrain::KIND.as_str(), Box::new(MlpBrainFamily::new()))
        .expect("register mlp");
    for index in 0..40_u16 {
        let agent = AgentData {
            position: Position::new(
                f32::from(index % 8)
                    .mul_add(f32::from(u16::try_from(width / 8).expect("fit")), 17.0),
                f32::from(index / 8)
                    .mul_add(f32::from(u16::try_from(height / 5).expect("fit")), 23.0),
            ),
            ..AgentData::default()
        };
        let id = world.try_spawn_agent(agent).expect("spawn founder");
        assert!(world.bind_agent_brain(id, brain).expect("bind brain"));
    }

    let (mut born, mut deaths) = (0_u64, 0_u64);
    let mut populations = Vec::new();
    for _ in 0..TICKS {
        let completion = session.step_outcome(&mut world).expect("step");
        let outcome = &completion.outcome;
        born += outcome
            .births
            .iter()
            .filter(|birth| birth.origin == BirthOrigin::Born)
            .count() as u64;
        deaths += outcome.deaths.len() as u64;
        populations.push(outcome.summary.agent_count);
        session.admit_pending(&mut world).expect("admit tick");
    }
    session.finalize(&mut world).expect("finalize persistence");
    drop(world);
    pipeline.shutdown().expect("storage shutdown");
    (run_path, TICKS, born, deaths, populations)
}

/// bd-2z0.11.9: the report suite on the output of an actual `WorldState` run (the test above
/// uses a hand-built fixture), with invariants checked against the simulation's own record.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "real-world pipeline joins the CLI, SQL, exports, ground truth and negative controls"
)]
fn report_suite_on_a_real_seeded_simulation_matches_the_simulation_ground_truth() {
    let started = Instant::now();
    let temp_dir = tempfile::tempdir().expect("tempdir").keep();
    let (run_db, ticks, born, deaths, populations) =
        run_real_simulation(&temp_dir, "real.sqlite", 7);
    let (treatment_db, ..) = run_real_simulation(&temp_dir, "real_treatment.sqlite", 8);
    assert!(
        born > 0,
        "the seeded run must produce natural births to be non-vacuous"
    );
    assert!(
        deaths > 0,
        "the seeded run must produce deaths to be non-vacuous"
    );

    let run_id = {
        let cx = ReaderCtx::open(&run_db).expect("open real run");
        cx.reader.run_id().to_string()
    };
    let registry = Registry::builtin();
    let mut summary = None;
    let mut report_evidence = Vec::new();
    let report_dir = temp_dir.join("reports");
    fs::create_dir(&report_dir).expect("create retained reports directory");
    let sb_analyze = env!("CARGO_BIN_EXE_sb-analyze");
    for (name, _) in registry.list() {
        let params = match name {
            "receiver-hearing-response" => response_params(),
            "compare-runs" => ReportParams::from_pairs([format!("treatment_db={treatment_db}")])
                .expect("compare params"),
            "narrative-validate" => ReportParams::from_pairs([
                "window=30".to_string(),
                "resamples=50".to_string(),
                "permutations=50".to_string(),
            ])
            .expect("narrative params"),
            _ => ReportParams::default(),
        };
        let cx = ReaderCtx::open(&run_db).expect("open real run for report");
        let output = registry
            .run(name, &cx, &params)
            .unwrap_or_else(|error| panic!("report '{name}' failed on a real run: {error}"));
        // Finished readers hold the OS lease too. Release this owner before the CLI
        // independently opens the same database; never bypass its lease contract.
        drop(cx);
        assert_eq!(
            output.latest_tick,
            Some(ticks),
            "report '{name}' latest tick"
        );
        let json_path = report_dir.join(format!("{name}.json"));
        let md_path = report_dir.join(format!("{name}.md"));
        let mut command = Command::new(sb_analyze);
        command.args([&run_db, "run", name, "--json"]);
        command.arg(&json_path).arg("--md").arg(&md_path);
        for (key, value) in params.iter() {
            command.arg("--params").arg(format!("{key}={value}"));
        }
        let command_record = format!("{command:?}");
        let cli_started = Instant::now();
        let cli_output = command.output().expect("execute actual analyzer report");
        fs::write(
            report_dir.join(format!("{name}.stdout.log")),
            &cli_output.stdout,
        )
        .expect("retain report stdout");
        fs::write(
            report_dir.join(format!("{name}.stderr.log")),
            &cli_output.stderr,
        )
        .expect("retain report stderr");
        assert!(
            cli_output.status.success(),
            "{command_record}: {cli_output:?}"
        );
        let json_bytes = fs::read(&json_path).expect("read CLI report JSON");
        let cli_json: serde_json::Value =
            serde_json::from_slice(&json_bytes).expect("parse actual CLI report envelope");
        assert_eq!(cli_json["report"], name);
        assert_eq!(cli_json["schema_version"], output.schema_version);
        if name == "narrative-validate" {
            assert_eq!(
                output.schema_version,
                scriptbots_analytics::NARRATIVE_VALIDATE_SCHEMA_VERSION,
                "canonical evidence report schema"
            );
        }
        if name == "compare-runs" {
            assert_eq!(output.schema_version, 3, "run/island endpoint comparison schema");
            assert_eq!(output.machine["mode"], "descriptive_pair");
            assert_eq!(
                output.machine["inference_status"],
                "insufficient_independent_pairs"
            );
            assert_eq!(output.machine["significant"], 0);
            for metric in output.machine["metrics"].as_array().expect("comparisons") {
                assert!(metric["p_value"].is_null());
                assert!(metric["ci_lower"].is_null());
                assert!(metric["ci_upper"].is_null());
            }
        }
        assert_eq!(cli_json["db_path"], run_db);
        assert_eq!(cli_json["latest_tick"], ticks);
        assert_eq!(cli_json["row_count"], output.row_count);
        assert!(fs::metadata(&md_path).expect("report markdown").len() > 0);
        if name == "run-summary" {
            assert_eq!(cli_json["machine"], output.machine);
        }
        report_evidence.push(serde_json::json!({
            "name": name,
            "command": command_record,
            "exit_code": cli_output.status.code(),
            "duration_ms": cli_started.elapsed().as_millis(),
            "json_path": json_path,
            "markdown_path": md_path,
            "schema_version": output.schema_version,
            "row_count": output.row_count,
            "json_blake3": blake3::hash(&json_bytes).to_hex().to_string(),
        }));
        if name == "run-summary" {
            summary = Some(output.machine);
        }
    }

    let summary = summary.expect("run-summary is a built-in report");
    let as_u64 = |key: &str| {
        summary[key]
            .as_u64()
            .unwrap_or_else(|| panic!("{key}: {summary}"))
    };
    assert_eq!(as_u64("tick_count"), ticks);
    assert_eq!(as_u64("birth_records"), born, "born births: {summary}");
    assert_eq!(as_u64("death_records"), deaths, "deaths: {summary}");
    assert_eq!(as_u64("population_first"), populations[0] as u64);
    assert_eq!(
        as_u64("population_last"),
        *populations.last().expect("ticks ran") as u64
    );
    assert_eq!(
        as_u64("population_min"),
        *populations.iter().min().expect("ticks ran") as u64
    );
    assert_eq!(
        as_u64("population_max"),
        *populations.iter().max().expect("ticks ran") as u64
    );
    #[allow(clippy::cast_precision_loss)]
    let mean = populations.iter().sum::<usize>() as f64 / populations.len() as f64;
    let reported_mean = summary["population_mean"].as_f64().expect("mean");
    assert!(
        (reported_mean - mean).abs() < 1e-9,
        "population mean {reported_mean} vs simulation {mean}"
    );

    let export_dir = temp_dir.join("parquet");
    let mut export = Command::new(sb_analyze);
    export.args([&run_db, "export", "--verify", "--out-dir"]);
    export.arg(&export_dir);
    let export_command = format!("{export:?}");
    let export_output = export.output().expect("export real simulation tables");
    fs::write(temp_dir.join("export.stdout.log"), &export_output.stdout)
        .expect("retain export stdout");
    fs::write(temp_dir.join("export.stderr.log"), &export_output.stderr)
        .expect("retain export stderr");
    assert!(
        export_output.status.success(),
        "{export_command}: {export_output:?}"
    );
    let conn = open_with_flags(&run_db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("independent SQL row-count reader");
    let mut table_evidence = Vec::new();
    for (artifact_name, sql_table) in [
        ("run", "runs"),
        ("agent", "agents"),
        ("lineage", "lineage_edges"),
        ("event", "replay_events"),
        ("metric", "metrics"),
    ] {
        let row = conn
            .query_row(&format!("SELECT COUNT(*) FROM {sql_table}"))
            .expect("SQL count");
        let sql_count: i64 = row.get_typed(0).expect("SQL count integer");
        let parquet_path = export_dir.join(format!("{run_id}_{artifact_name}.parquet"));
        let parquet = read_parquet_batch(&parquet_path).expect("read CLI Parquet artifact");
        assert_eq!(
            i64::try_from(parquet.num_rows()).expect("row count fits"),
            sql_count
        );
        table_evidence.push(serde_json::json!({
            "table": sql_table,
            "sql_count": sql_count,
            "parquet_count": parquet.num_rows(),
            "path": parquet_path,
            "blake3": blake3::hash(&fs::read(&parquet_path).expect("Parquet bytes")).to_hex().to_string(),
        }));
    }
    conn.close_without_checkpoint()
        .expect("close read-only count reader");

    let mut negative_evidence = Vec::new();
    let missing_db = temp_dir.join("missing.sqlite");
    let empty_db = temp_dir.join("empty.sqlite");
    let corrupt_db = temp_dir.join("corrupt.sqlite");
    fs::write(&empty_db, []).expect("create retained empty negative fixture");
    fs::write(&corrupt_db, b"deliberately invalid database")
        .expect("create retained corrupt negative fixture");
    for (label, database, report) in [
        ("missing_database", missing_db.as_path(), "run-summary"),
        ("empty_database", empty_db.as_path(), "run-summary"),
        ("corrupt_database", corrupt_db.as_path(), "run-summary"),
        (
            "missing_report",
            Path::new(&run_db),
            "missing-report-negative-control",
        ),
    ] {
        let negative = Command::new(sb_analyze)
            .arg(database)
            .args(["run", report])
            .output()
            .expect("execute actual negative analyzer command");
        fs::write(
            temp_dir.join(format!("{label}.stderr.log")),
            &negative.stderr,
        )
        .expect("retain negative stderr");
        assert!(
            !negative.status.success(),
            "negative {label} accepted: {negative:?}"
        );
        assert!(
            !negative.stderr.is_empty(),
            "negative {label} must explain refusal"
        );
        negative_evidence.push(serde_json::json!({
            "case": label,
            "database": database,
            "report": report,
            "exit_code": negative.status.code(),
            "stderr_path": temp_dir.join(format!("{label}.stderr.log")),
        }));
    }
    assert!(
        !missing_db.exists(),
        "read-only missing input must remain absent"
    );
    let manifest = serde_json::json!({
        "schema": "scriptbots.analytics.real-world-manifest.v1",
        "evidence_class": "seeded_world_reports_cli_and_parquet",
        "source_commit": option_env!("SCRIPTBOTS_SOURCE_REVISION"),
        "compiler_identity": option_env!("SCRIPTBOTS_RUSTC_VV"),
        "status": "pass",
        "retained_root": temp_dir,
        "run_id": run_id,
        "database": run_db,
        "database_blake3": blake3::hash(&fs::read(&run_db).expect("finished DB bytes")).to_hex().to_string(),
        "comparison_database": treatment_db,
        "seed": 7,
        "comparison_seed": 8,
        "ticks": ticks,
        "births": born,
        "deaths": deaths,
        "populations": populations,
        "ground_truth_summary": summary,
        "reports": report_evidence,
        "export_command": export_command,
        "export_exit_code": export_output.status.code(),
        "tables": table_evidence,
        "negative_controls": negative_evidence,
        "duration_ms": started.elapsed().as_millis(),
        "remaining_acceptance": ["real planted scarcity and stationary-null narrative validation", "control CLI narrative search on that same run", "interaction multievent export joins"],
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).expect("real-world manifest JSON");
    fs::write(temp_dir.join("MANIFEST.json"), &manifest_bytes).expect("retain real-world manifest");
    if let Some(target_manifest) = std::env::var_os("SCRIPTBOTS_E2E_ANALYTICS_REAL_MANIFEST") {
        fs::write(target_manifest, &manifest_bytes)
            .expect("write real-world manifest to proof directory");
    }
    println!(
        "E2E_ANALYTICS_REAL_MANIFEST: {}",
        serde_json::to_string(&manifest).expect("manifest")
    );
}
