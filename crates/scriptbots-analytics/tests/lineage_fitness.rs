//! Integration tests for the lineage fitness report (bd-2z0.11.10).
//!
//! Validates:
//! - Registration in `Registry::builtin()` and accessibility via `sb-analyze`.
//! - Closed accounting reconciliation: `total_arrivals == living_agents + total_deaths`.
//! - Explicit right-censored lifespans (`censored: true`) vs terminated lifespans (`censored: false`).
//! - Descendant lifespan distribution and bootstrap confidence intervals.
//! - Multi-generation dynamics and turnover rate calculations.
//! - Deterministic machine and markdown output across repeated runs.

use std::collections::BTreeMap;
use std::process::Command;

use scriptbots_analytics::{
    AnalyticsError, LINEAGE_FITNESS_SCHEMA_ID_V3, LINEAGE_FITNESS_SCHEMA_VERSION, ReaderCtx,
    Registry, ReportParams,
};
use scriptbots_core::rng_domains::IslandId;
use scriptbots_core::{
    AgentUid, BirthOrigin, BirthRecord, DeathCause, DeathRecord, Generation, PersistenceBatch,
    PersistenceEvent, PersistenceEventKind, Position, Tick, TickSummary,
};
use scriptbots_runtime::RunId;
use scriptbots_storage::{RunManifestRecord, Storage, StorageError};

fn batch(tick: u64, births_count: usize, deaths_count: usize) -> PersistenceBatch {
    let mut events = Vec::new();
    if births_count > 0 {
        events.push(PersistenceEvent::new(
            PersistenceEventKind::Births,
            births_count,
        ));
    }
    if deaths_count > 0 {
        events.push(PersistenceEvent::new(
            PersistenceEventKind::Deaths,
            deaths_count,
        ));
    }
    PersistenceBatch {
        summary: TickSummary {
            tick: Tick(tick),
            agent_count: 0,
            births: births_count,
            deaths: deaths_count,
            total_energy: 0.0,
            average_energy: 0.0,
            average_health: 1.0,
            max_age: 0,
            spike_hits: 0,
        },
        epoch: 1,
        closed: false,
        metrics: Vec::new(),
        events,
        agents: Vec::new(),
        births: Vec::new(),
        deaths: Vec::new(),
        replay_events: Vec::new(),
        narrative_events: Vec::new(),
        genomes: Vec::new(),
    }
}

fn birth_record(
    tick: u64,
    uid: u64,
    parent_a: Option<u64>,
    parent_b: Option<u64>,
    generation: u32,
    origin: BirthOrigin,
) -> BirthRecord {
    BirthRecord {
        tick: Tick(tick),
        agent_uid: AgentUid(uid),
        spawn_ordinal: uid,
        birth_ordinal: if origin == BirthOrigin::Born {
            Some(uid)
        } else {
            None
        },
        origin,
        parent_a: parent_a.map(AgentUid),
        parent_b: parent_b.map(AgentUid),
        brain_kind: Some("mlp".to_owned()),
        brain_key: Some(1),
        herbivore_tendency: 0.5,
        generation: Generation(generation),
        position: Position::new(10.0, 10.0),
        is_hybrid: parent_a.is_some() && parent_b.is_some(),
    }
}

fn death_record(tick: u64, uid: u64, age: u32, cause: DeathCause) -> DeathRecord {
    DeathRecord {
        tick: Tick(tick),
        agent_uid: AgentUid(uid),
        age,
        generation: Generation(0),
        herbivore_tendency: 0.5,
        brain_kind: Some("mlp".to_owned()),
        brain_key: Some(1),
        energy: 0.0,
        food_balance_total: 0.0,
        cause,
        was_hybrid: false,
        combat_flags: scriptbots_core::CombatEventFlags::default(),
    }
}

/// Creates a populated run database with 2 founders and 3 offspring across 20 ticks.
fn populated_fixture(dir: &tempfile::TempDir) -> String {
    let path = dir.path().join("lineage_run.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create run db");

    // Tick 0: Seed 2 founders (seeded arrivals do not count as demographic births)
    let mut b0 = batch(0, 0, 0);
    b0.births
        .push(birth_record(0, 100, None, None, 0, BirthOrigin::Seeded));
    b0.births
        .push(birth_record(0, 200, None, None, 0, BirthOrigin::Seeded));
    b0.summary.agent_count = 2;
    storage.persist(&b0).expect("persist tick 0");

    // Tick 4: Offspring 201 born to Founder 200
    let mut b4 = batch(4, 1, 0);
    b4.births
        .push(birth_record(4, 201, Some(200), None, 1, BirthOrigin::Born));
    b4.summary.agent_count = 3;
    storage.persist(&b4).expect("persist tick 4");

    // Tick 5: Offspring 101 born to Founder 100
    let mut b5 = batch(5, 1, 0);
    b5.births
        .push(birth_record(5, 101, Some(100), None, 1, BirthOrigin::Born));
    b5.summary.agent_count = 4;
    storage.persist(&b5).expect("persist tick 5");

    // Tick 8: Founder 200 dies
    let mut b8 = batch(8, 0, 1);
    b8.deaths.push(death_record(8, 200, 8, DeathCause::Aging));
    b8.summary.agent_count = 3;
    storage.persist(&b8).expect("persist tick 8");

    // Tick 9: Offspring 201 dies (Founder 200's lineage goes extinct)
    let mut b9 = batch(9, 0, 1);
    b9.deaths
        .push(death_record(9, 201, 5, DeathCause::Starvation));
    b9.summary.agent_count = 2;
    storage.persist(&b9).expect("persist tick 9");

    // Tick 10: Grandchild 102 born to Offspring 101
    let mut b10 = batch(10, 1, 0);
    b10.births
        .push(birth_record(10, 102, Some(101), None, 2, BirthOrigin::Born));
    b10.summary.agent_count = 3;
    storage.persist(&b10).expect("persist tick 10");

    // Tick 20: Run terminates with 3 living agents (100, 101, 102)
    let mut b20 = batch(20, 0, 0);
    b20.summary.agent_count = 3;
    storage.persist(&b20).expect("persist tick 20");

    storage.flush().expect("flush");
    storage.close().expect("close");
    path
}

/// Persist an explicit pedigree with coherent live counts at every lifecycle boundary.
fn pedigree_fixture(
    dir: &tempfile::TempDir,
    births: Vec<BirthRecord>,
    deaths: Vec<DeathRecord>,
    terminal_tick: u64,
) -> String {
    let path = dir.path().join("pedigree.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create pedigree fixture");
    let mut boundaries: BTreeMap<u64, (Vec<BirthRecord>, Vec<DeathRecord>)> = BTreeMap::new();
    for birth in births {
        boundaries.entry(birth.tick.0).or_default().0.push(birth);
    }
    for death in deaths {
        boundaries.entry(death.tick.0).or_default().1.push(death);
    }
    boundaries.entry(terminal_tick).or_default();
    let mut living = 0;
    for (tick, (arrivals, removals)) in boundaries {
        living += arrivals.len();
        living -= removals.len();
        let born = arrivals
            .iter()
            .filter(|row| row.origin == BirthOrigin::Born)
            .count();
        let mut boundary = batch(tick, born, removals.len());
        boundary.summary.agent_count = living;
        boundary.births = arrivals;
        boundary.deaths = removals;
        storage
            .persist(&boundary)
            .expect("persist pedigree boundary");
    }
    storage.close().expect("finish pedigree fixture");
    path
}

fn assert_near(actual: &serde_json::Value, expected: f64) {
    let actual = actual.as_f64().expect("finite report number");
    assert!(
        (actual - expected).abs() < 1e-12,
        "{actual} differs from {expected}"
    );
}

/// Two populations deliberately reuse local UIDs but have different pedigrees and horizons.
fn island_fixture(dir: &tempfile::TempDir) -> (String, RunId, RunId) {
    let path = dir
        .path()
        .join("island_lineages.sqlite")
        .display()
        .to_string();
    let first_run = RunId::new(101);
    let second_run = RunId::new(202);
    let mut storage =
        Storage::create_new_file_for_run(&path, RunManifestRecord::unattributed(first_run))
            .expect("create island fixture");
    let mut founders = batch(0, 0, 0);
    founders.births = vec![
        birth_record(0, 1, None, None, 0, BirthOrigin::Seeded),
        birth_record(0, 2, None, None, 0, BirthOrigin::Seeded),
    ];
    founders.summary.agent_count = 2;
    storage
        .persist_barrier(&[(IslandId(0), &founders), (IslandId(7), &founders)])
        .expect("persist founders at one barrier");

    let mut zero_child = batch(2, 1, 0);
    zero_child
        .births
        .push(birth_record(2, 3, Some(1), Some(2), 1, BirthOrigin::Born));
    zero_child.summary.agent_count = 3;
    let mut seven_child = batch(2, 1, 0);
    seven_child
        .births
        .push(birth_record(2, 3, Some(2), None, 1, BirthOrigin::Born));
    seven_child.summary.agent_count = 3;
    storage
        .persist_barrier(&[(IslandId(0), &zero_child), (IslandId(7), &seven_child)])
        .expect("persist distinct pedigrees at one barrier");

    let mut zero_removal = batch(4, 0, 1);
    zero_removal
        .deaths
        .push(death_record(4, 1, 4, DeathCause::Starvation));
    zero_removal.summary.agent_count = 2;
    let mut seven_removal = batch(4, 0, 1);
    seven_removal
        .deaths
        .push(death_record(4, 3, 2, DeathCause::Starvation));
    seven_removal.summary.agent_count = 2;
    storage
        .persist_barrier(&[(IslandId(0), &zero_removal), (IslandId(7), &seven_removal)])
        .expect("persist different deaths at one barrier");
    let mut grandchild = batch(6, 1, 0);
    grandchild
        .births
        .push(birth_record(6, 4, Some(3), None, 2, BirthOrigin::Born));
    grandchild.summary.agent_count = 3;
    storage
        .persist_for_island(&grandchild, IslandId(0))
        .expect("persist grandchild");
    let mut terminal = batch(10, 0, 0);
    terminal.summary.agent_count = 3;
    storage
        .persist_for_island(&terminal, IslandId(0))
        .expect("finish island zero");
    terminal.summary.tick = Tick(1000);
    terminal.summary.agent_count = 2;
    storage
        .persist_for_island(&terminal, IslandId(7))
        .expect("finish island seven");
    storage.close().expect("finish island run");

    let mut other = Storage::append_run(&path, RunManifestRecord::unattributed(second_run))
        .expect("append independent run");
    let mut founder = batch(0, 0, 0);
    founder
        .births
        .push(birth_record(0, 1, None, None, 0, BirthOrigin::Seeded));
    founder.summary.agent_count = 1;
    other
        .persist(&founder)
        .expect("persist reused UID in another run");
    let mut late = batch(9000, 0, 0);
    late.summary.agent_count = 1;
    other.persist(&late).expect("persist unrelated horizon");
    other.close().expect("finish independent run");
    (path, first_run, second_run)
}

#[test]
fn island_fitness_preserves_local_pedigree_deaths_and_censoring_horizon() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (path, first_run, second_run) = island_fixture(&dir);
    let before = std::fs::read(&path).expect("read original evidence");
    let cx = ReaderCtx::open_for_run(&path, first_run).expect("finished island run");
    let registry = Registry::builtin();
    let run_report = |island| {
        let params =
            ReportParams::from_pairs([format!("island_id={island}"), "resamples=50".to_owned()])
                .expect("scope params");
        registry
            .run("lineage-fitness", &cx, &params)
            .expect("island report")
    };
    let zero = run_report(0);
    let seven = run_report(7);
    assert_eq!(zero.latest_tick, Some(10));
    assert_eq!(seven.latest_tick, Some(1000));
    assert_eq!(zero.machine["latest_tick"], 10);
    assert_eq!(seven.machine["latest_tick"], 1000);
    assert_eq!(
        zero.machine["source"]["schema"],
        "scriptbots.lineage-source.v1"
    );
    assert_eq!(
        zero.machine["source"]["run_id"],
        serde_json::to_value(first_run).unwrap()
    );
    assert_eq!(zero.machine["source"]["island_id"], 0);
    assert_eq!(seven.machine["source"]["island_id"], 7);
    assert_eq!(zero.machine["source"]["explicit_island_selection"], true);
    assert_eq!(
        zero.machine["source"]["identity_scope"],
        "island_local_agent_uid"
    );
    assert_eq!(
        zero.machine["source"]["manifest_digest"],
        cx.reader.run_manifest().unwrap().manifest_digest().unwrap()
    );
    assert_eq!(zero.machine["source"]["birth_rows"], 4);
    assert_eq!(seven.machine["source"]["birth_rows"], 3);
    assert_eq!(zero.machine["source"]["death_rows"], 1);
    assert_eq!(seven.machine["source"]["death_rows"], 1);
    assert_eq!(zero.machine["reconciliation"]["living_agents"], 3);
    assert_eq!(seven.machine["reconciliation"]["living_agents"], 2);
    assert_eq!(
        zero.machine["reconciliation"]["pedigree_share_reconciled"],
        true
    );
    assert_eq!(
        seven.machine["reconciliation"]["pedigree_share_reconciled"],
        true
    );

    let zero_founders = zero.machine["founders"].as_array().expect("zero founders");
    let seven_founders = seven.machine["founders"]
        .as_array()
        .expect("seven founders");
    let zero_one = zero_founders
        .iter()
        .find(|f| f["founder_uid"] == 1)
        .unwrap();
    let zero_two = zero_founders
        .iter()
        .find(|f| f["founder_uid"] == 2)
        .unwrap();
    let seven_one = seven_founders
        .iter()
        .find(|f| f["founder_uid"] == 1)
        .unwrap();
    let seven_two = seven_founders
        .iter()
        .find(|f| f["founder_uid"] == 2)
        .unwrap();
    assert_eq!(zero_one["death_tick"], 4);
    assert_eq!(zero_one["censored"], false);
    assert_eq!(zero_one["max_generation_depth"], 2);
    assert_near(&zero_one["pedigree_share"], 1.0 / 3.0);
    assert_eq!(zero_two["lifespan_ticks"], 10);
    assert_eq!(zero_two["censored"], true);
    assert_near(&zero_two["pedigree_share"], 2.0 / 3.0);
    assert_eq!(seven_one["death_tick"], serde_json::Value::Null);
    assert_eq!(seven_one["total_descendants"], 0);
    assert_eq!(seven_one["lifespan_ticks"], 1000);
    assert_eq!(seven_two["living_descendants"], 0);
    assert_eq!(seven_two["max_generation_depth"], 1);
    assert_eq!(seven_two["descendant_lifespan"]["censored_count"], 0);
    assert_near(&seven_two["descendant_lifespan"]["mean"], 2.0);
    for founder in seven_founders {
        assert_near(&founder["pedigree_share"], 0.5);
    }
    assert!(zero.human_md.contains("island **0**"));
    assert!(seven.human_md.contains("island **7**"));
    assert!(zero.human_md.contains("latest observed tick **10**"));
    assert_eq!(
        run_report(0).machine,
        zero.machine,
        "another scope must not mutate the selected reader"
    );
    drop(cx);

    let other = ReaderCtx::open_for_run(&path, second_run).expect("independent run");
    let report = registry
        .run("lineage-fitness", &other, &ReportParams::default())
        .expect("single-world run still works");
    assert_eq!(report.latest_tick, Some(9000));
    assert_eq!(report.machine["reconciliation"]["total_arrivals"], 1);
    assert_eq!(report.machine["source"]["explicit_island_selection"], false);
    drop(other);
    assert_eq!(std::fs::read(&path).expect("read after reports"), before);
}

#[test]
fn island_fitness_refuses_ambiguous_unknown_and_misspelled_scope() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (path, run, _) = island_fixture(&dir);
    let cx = ReaderCtx::open_for_run(&path, run).expect("finished reader");
    let registry = Registry::builtin();
    for pairs in [
        vec![],
        vec!["island_id=404"],
        vec!["island_id=404", "top_founders=0"],
    ] {
        let params = ReportParams::from_pairs(pairs.into_iter().map(str::to_owned)).unwrap();
        assert!(matches!(
            registry.run("lineage-fitness", &cx, &params),
            Err(AnalyticsError::Storage(StorageError::InvalidData {
                context: "ancestry_ledger.island_scope",
                ..
            }))
        ));
    }
    for pair in [
        "island=0",
        "island_id=",
        "island_id=-1",
        "island_id=+0",
        "island_id=0.0",
        "island_id=4294967296",
        "top_founders=no",
        "resamples=no",
        "seed=no",
        "confidence=NaN",
        "confidence=inf",
        "confidence=0",
        "confidence=1",
    ] {
        let params = ReportParams::from_pairs([pair.to_owned()]).unwrap();
        assert!(
            matches!(
                registry.run("lineage-fitness", &cx, &params),
                Err(AnalyticsError::BadParam { .. })
            ),
            "invalid parameter {pair} must be refused before ambiguous input is read"
        );
    }
}

#[test]
fn registry_exposes_lineage_fitness() {
    let registry = Registry::builtin();
    let reports = registry.list();
    let found = reports.iter().find(|(name, _)| *name == "lineage-fitness");
    assert!(
        found.is_some(),
        "lineage-fitness must be registered in Registry::builtin()"
    );
}

#[test]
fn empty_database_reconciles_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("empty.sqlite").display().to_string();
    let mut storage = Storage::create_unattributed_file(&path).expect("create empty db");
    storage.flush().expect("flush");
    storage.close().expect("close");

    let cx = ReaderCtx::open(&path).expect("open reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("run lineage-fitness");

    assert_eq!(out.schema_version, LINEAGE_FITNESS_SCHEMA_VERSION);
    assert_eq!(out.report, "lineage-fitness");
    assert_eq!(out.row_count, 0);

    let m = &out.machine;
    assert_eq!(m["schema"], LINEAGE_FITNESS_SCHEMA_ID_V3);
    assert_eq!(m["reconciliation"]["total_arrivals"], 0);
    assert_eq!(m["reconciliation"]["total_deaths"], 0);
    assert_eq!(m["reconciliation"]["living_agents"], 0);
    assert_eq!(m["reconciliation"]["arrivals_accounted"], true);
    assert_eq!(m["reconciliation"]["founder_count"], 0);
    assert_eq!(m["reconciliation"]["contribution_share_reconciled"], true);
    assert_eq!(m["reconciliation"]["total_pedigree_share"], 0.0);
    assert_eq!(m["reconciliation"]["pedigree_share_reconciled"], true);
    assert_eq!(m["evolutionary_change"]["turnover_rate"], 0.0);
    assert_eq!(m["evolutionary_change"]["shannon_diversity"], 0.0);
    assert_eq!(m["evolutionary_change"]["simpson_diversity"], 0.0);
    assert_eq!(m["evolutionary_change"]["max_founder_dominance"], 0.0);
    assert!(out.human_md.contains("No founder lineages recorded"));
}

#[test]
fn reconciled_lineage_fitness_on_persisted_run() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = populated_fixture(&dir);

    let cx = ReaderCtx::open(&path).expect("open reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("run lineage-fitness");

    assert_eq!(out.schema_version, LINEAGE_FITNESS_SCHEMA_VERSION);
    assert_eq!(out.report, "lineage-fitness");
    assert_eq!(out.row_count, 2, "two founder lineages");

    let m = &out.machine;
    assert_eq!(m["latest_tick"], 20);

    // Closed accounting reconciliation: 5 arrivals == 3 living + 2 dead
    let rec = &m["reconciliation"];
    assert_eq!(rec["total_arrivals"], 5);
    assert_eq!(rec["total_deaths"], 2);
    assert_eq!(rec["living_agents"], 3);
    assert_eq!(rec["arrivals_accounted"], true);
    assert_eq!(rec["founder_count"], 2);
    assert_eq!(rec["living_founders"], 1);
    assert_eq!(rec["contribution_share_reconciled"], true);
    assert_eq!(rec["total_pedigree_share"], 1.0);
    assert_eq!(rec["pedigree_share_reconciled"], true);

    // Founder records
    let founders = m["founders"].as_array().expect("founders array");
    assert_eq!(founders.len(), 2);

    // Founder 100 (dominates living population)
    let f100 = &founders[0];
    assert_eq!(f100["founder_uid"], 100);
    assert_eq!(f100["origin"], "seeded");
    assert_eq!(f100["is_living"], true);
    assert_eq!(f100["censored"], true);
    assert_eq!(f100["lifespan_ticks"], 20); // 20 - 0
    assert_eq!(f100["direct_offspring_count"], 1); // 101
    assert_eq!(f100["total_descendants"], 2); // 101, 102
    assert_eq!(f100["living_descendants"], 2); // 101, 102
    assert_eq!(f100["living_lineage_members"], 3); // 100, 101, 102
    assert_eq!(f100["contribution_share"], 1.0); // 3 / 3
    assert_eq!(f100["pedigree_share"], 1.0);
    assert_eq!(f100["max_generation_depth"], 2);

    // Founder 200 (extinct lineage)
    let f200 = &founders[1];
    assert_eq!(f200["founder_uid"], 200);
    assert_eq!(f200["origin"], "seeded");
    assert_eq!(f200["is_living"], false);
    assert_eq!(f200["censored"], false);
    assert_eq!(f200["lifespan_ticks"], 8); // 8 - 0
    assert_eq!(f200["direct_offspring_count"], 1); // 201
    assert_eq!(f200["total_descendants"], 1); // 201
    assert_eq!(f200["living_descendants"], 0);
    assert_eq!(f200["living_lineage_members"], 0);
    assert_eq!(f200["contribution_share"], 0.0);
    assert_eq!(f200["pedigree_share"], 0.0);

    // Evolutionary change: 1 of 2 lineages extinct -> turnover = 0.5
    let evo = &m["evolutionary_change"];
    assert_eq!(evo["extinct_lineages"], 1);
    assert_eq!(evo["surviving_lineages"], 1);
    assert_eq!(evo["turnover_rate"], 0.5);
    assert_eq!(evo["max_founder_dominance"], 1.0);

    // Generations: 0, 1, 2
    let gens = evo["generations"].as_array().expect("generations array");
    assert_eq!(gens.len(), 3);
    assert_eq!(gens[0]["generation"], 0);
    assert_eq!(gens[0]["total_born"], 2);
    assert_eq!(gens[0]["living"], 1);
    assert_eq!(gens[0]["dead"], 1);

    assert_eq!(gens[1]["generation"], 1);
    assert_eq!(gens[1]["total_born"], 2);
    assert_eq!(gens[1]["living"], 1);
    assert_eq!(gens[1]["dead"], 1);

    assert_eq!(gens[2]["generation"], 2);
    assert_eq!(gens[2]["total_born"], 1);
    assert_eq!(gens[2]["living"], 1);
    assert_eq!(gens[2]["dead"], 0);

    // Human markdown contains key sections
    assert!(
        out.human_md
            .contains("# Lineage Fitness & Evolutionary Report")
    );
    assert!(out.human_md.contains("RECONCILED"));
    assert!(out.human_md.contains("## Founder Lineage Fitness"));
    assert!(out.human_md.contains("## Generation Dynamics"));
}

#[test]
fn shared_child_has_two_half_pedigrees_without_negative_simpson_diversity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = pedigree_fixture(
        &dir,
        vec![
            birth_record(0, 1, None, None, 0, BirthOrigin::Seeded),
            birth_record(0, 2, None, None, 0, BirthOrigin::Seeded),
            birth_record(1, 3, Some(1), Some(2), 1, BirthOrigin::Born),
        ],
        vec![
            death_record(2, 1, 2, DeathCause::Aging),
            death_record(2, 2, 2, DeathCause::Aging),
        ],
        3,
    );
    let cx = ReaderCtx::open(&path).expect("finished reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("shared-child report");
    let m = &out.machine;
    assert_eq!(m["schema"], "scriptbots.lineage-fitness.v3");
    assert_eq!(out.schema_version, 3);
    assert_eq!(m["reconciliation"]["living_agents"], 1);
    assert_eq!(m["reconciliation"]["total_contribution_share"], 2.0);
    assert_eq!(m["reconciliation"]["total_pedigree_share"], 1.0);
    assert_eq!(m["reconciliation"]["pedigree_share_reconciled"], true);
    for founder in m["founders"].as_array().unwrap() {
        assert_eq!(founder["contribution_share"], 1.0);
        assert_eq!(founder["pedigree_share"], 0.5);
        assert_eq!(founder["living_descendants"], 1);
    }
    assert_near(
        &m["evolutionary_change"]["shannon_diversity"],
        std::f64::consts::LN_2,
    );
    assert_eq!(m["evolutionary_change"]["simpson_diversity"], 0.5);
    assert_eq!(m["evolutionary_change"]["max_founder_dominance"], 0.5);
    assert_eq!(
        m["evolutionary_change"]["diversity_basis"],
        "equal_parent_pedigree_share_v1"
    );
    assert!(out.human_md.contains("Coverage (%)"));
    assert!(out.human_md.contains("Pedigree Share (%)"));
    assert!(out.human_md.contains("not measured genome fractions"));
}

#[test]
fn backcrossed_pedigree_weights_and_longest_paths_survive_shared_descendants() {
    for swap_parents in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (first, second) = if swap_parents { (20, 10) } else { (10, 20) };
        let (backcross_first, backcross_second) = if swap_parents { (30, 10) } else { (10, 30) };
        let path = pedigree_fixture(
            &dir,
            vec![
                birth_record(0, 10, None, None, 0, BirthOrigin::Seeded),
                birth_record(0, 20, None, None, 0, BirthOrigin::Seeded),
                birth_record(1, 30, Some(first), Some(second), 1, BirthOrigin::Born),
                birth_record(
                    2,
                    40,
                    Some(backcross_first),
                    Some(backcross_second),
                    2,
                    BirthOrigin::Born,
                ),
                // A one-parent arrival must copy all ancestry even when the parent
                // occupies the second slot, rather than treating it as half-known.
                birth_record(3, 50, None, Some(40), 3, BirthOrigin::Born),
            ],
            vec![
                death_record(4, 10, 4, DeathCause::Aging),
                death_record(4, 20, 4, DeathCause::Aging),
                death_record(4, 30, 3, DeathCause::Aging),
                death_record(4, 40, 2, DeathCause::Aging),
            ],
            5,
        );
        let cx = ReaderCtx::open(&path).expect("finished reader");
        let out = Registry::builtin()
            .run("lineage-fitness", &cx, &ReportParams::default())
            .expect("backcross report");
        let founders = out.machine["founders"].as_array().unwrap();
        assert_eq!(founders[0]["founder_uid"], 10);
        assert_eq!(founders[0]["pedigree_share"], 0.75);
        assert_eq!(founders[1]["founder_uid"], 20);
        assert_eq!(founders[1]["pedigree_share"], 0.25);
        for founder in founders {
            assert_eq!(founder["contribution_share"], 1.0);
            assert_eq!(founder["living_descendants"], 1);
            assert_eq!(
                founder["total_descendants"], 3,
                "one shared child is counted once"
            );
            assert_eq!(
                founder["max_generation_depth"], 3,
                "count the longest pedigree path"
            );
            assert_eq!(founder["descendant_lifespan"]["count"], 3);
            assert_eq!(founder["descendant_lifespan"]["censored_count"], 1);
        }
        let evo = &out.machine["evolutionary_change"];
        assert_near(
            &evo["shannon_diversity"],
            -(0.75_f64 * 0.75_f64.ln() + 0.25_f64 * 0.25_f64.ln()),
        );
        assert_eq!(evo["simpson_diversity"], 0.375);
        assert_eq!(evo["max_founder_dominance"], 0.75);
        assert_eq!(out.machine["reconciliation"]["total_pedigree_share"], 1.0);
    }
}

#[test]
fn extinct_population_has_zero_ancestry_and_zero_diversity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = pedigree_fixture(
        &dir,
        vec![
            birth_record(0, 1, None, None, 0, BirthOrigin::Seeded),
            birth_record(0, 2, None, None, 0, BirthOrigin::Seeded),
            birth_record(1, 3, Some(1), Some(2), 1, BirthOrigin::Born),
        ],
        vec![
            death_record(2, 1, 2, DeathCause::Aging),
            death_record(2, 2, 2, DeathCause::Aging),
            death_record(2, 3, 1, DeathCause::Starvation),
        ],
        3,
    );
    let cx = ReaderCtx::open(&path).expect("finished reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("extinct report");
    let m = &out.machine;
    assert_eq!(m["reconciliation"]["total_pedigree_share"], 0.0);
    assert_eq!(m["reconciliation"]["pedigree_share_reconciled"], true);
    assert_eq!(m["evolutionary_change"]["surviving_lineages"], 0);
    assert_eq!(m["evolutionary_change"]["extinct_lineages"], 2);
    assert_eq!(m["evolutionary_change"]["turnover_rate"], 1.0);
    for metric in [
        "shannon_diversity",
        "simpson_diversity",
        "max_founder_dominance",
    ] {
        assert_eq!(m["evolutionary_change"][metric], 0.0);
    }
    for founder in m["founders"].as_array().unwrap() {
        assert_eq!(founder["pedigree_share"], 0.0);
        assert_eq!(founder["contribution_share"], 0.0);
    }
}

#[test]
fn parentless_injected_arrivals_are_explicit_roots_with_ancestry_mass() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = pedigree_fixture(
        &dir,
        vec![
            birth_record(0, 1, None, None, 0, BirthOrigin::Seeded),
            birth_record(2, 2, None, None, 0, BirthOrigin::Injected),
        ],
        Vec::new(),
        3,
    );
    let cx = ReaderCtx::open(&path).expect("finished reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("injected-root report");
    let founders = out.machine["founders"].as_array().unwrap();
    assert_eq!(founders.len(), 2);
    assert_eq!(founders[1]["origin"], "injected");
    for founder in founders {
        assert_eq!(founder["pedigree_share"], 0.5);
        assert_eq!(founder["contribution_share"], 0.5);
        assert_eq!(founder["total_descendants"], 0);
        assert_eq!(founder["max_generation_depth"], 0);
    }
}

#[test]
fn censored_vs_uncensored_lifespan_semantics() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = populated_fixture(&dir);

    let cx = ReaderCtx::open(&path).expect("open reader");
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &ReportParams::default())
        .expect("run lineage-fitness");

    let founders = out.machine["founders"].as_array().expect("founders");
    for f in founders {
        let is_living = f["is_living"].as_bool().unwrap();
        let censored = f["censored"].as_bool().unwrap();
        assert_eq!(
            is_living, censored,
            "right-censored iff still living at run end"
        );
        if !is_living {
            assert!(
                !f["death_tick"].is_null(),
                "dead founder must have explicit death_tick"
            );
            assert!(
                !f["death_cause"].is_null(),
                "dead founder must have explicit death_cause"
            );
        }
    }
}

#[test]
fn descendant_lifespan_bootstrap_ci_uncertainty() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = populated_fixture(&dir);

    let cx = ReaderCtx::open(&path).expect("open reader");
    let params = ReportParams::default();
    let out = Registry::builtin()
        .run("lineage-fitness", &cx, &params)
        .expect("run lineage-fitness");

    let f100 = &out.machine["founders"][0];
    let ls = &f100["descendant_lifespan"];
    assert!(
        ls.is_object(),
        "founder 100 has 2 descendants so lifespan summary exists"
    );
    assert_eq!(ls["count"], 2);
    assert_eq!(
        ls["censored_count"], 2,
        "both descendants 101 and 102 are alive at tick 20"
    );

    let mean = ls["mean"].as_f64().unwrap();
    let ci_low = ls["ci_low"].as_f64().unwrap();
    let ci_high = ls["ci_high"].as_f64().unwrap();
    assert!(
        ci_low <= ci_high,
        "ci_low <= ci_high: [{ci_low}, {ci_high}]"
    );
    assert!(
        ci_low <= mean + 1e-9 && mean <= ci_high + 1e-9,
        "mean within CI bounds: {mean} in [{ci_low}, {ci_high}]"
    );
}

#[test]
fn deterministic_output_guarantee() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = populated_fixture(&dir);

    let cx = ReaderCtx::open(&path).expect("open reader");
    let params = ReportParams::default();
    let run1 = Registry::builtin()
        .run("lineage-fitness", &cx, &params)
        .expect("run 1");
    let run2 = Registry::builtin()
        .run("lineage-fitness", &cx, &params)
        .expect("run 2");

    assert_eq!(
        run1.machine, run2.machine,
        "machine payload must be bit-identical across runs"
    );
    assert_eq!(
        run1.human_md, run2.human_md,
        "markdown rendering must be identical across runs"
    );
}

#[test]
fn cli_sb_analyze_invocation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = populated_fixture(&dir);

    let output = Command::new(env!("CARGO_BIN_EXE_sb-analyze"))
        .arg(&path)
        .arg("run")
        .arg("lineage-fitness")
        .arg("--params")
        .arg("top_founders=5")
        .arg("--params")
        .arg("resamples=100")
        .output()
        .expect("execute sb-analyze");

    assert!(
        output.status.success(),
        "sb-analyze must succeed, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("# Lineage Fitness & Evolutionary Report"));
    assert!(stdout.contains("RECONCILED"));
}
