//! End-to-end acceptance tests for narrative search surfaces (bd-16g.2.7).
//!
//! Validates:
//! 1. Direct storage facade (`execute_narrative_search` / `execute_narrative_around`).
//! 2. REST endpoints `GET /api/narrative/search` and `GET /api/narrative/around/{tick}`.
//! 3. FastMCP tool execution for `narrative_search` and `narrative_around`.
//! 4. Cross-surface parity (identical hit count, ordering, and fields).
//! 5. Input validation error handling (empty query, too long, bounds, window).
//! 6. Human table formatting and JSON serialization.

use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result, anyhow};
use scriptbots_app::{
    CommandSubmit, ControlRuntime, ControlServerConfig,
    host_thread::HostThread,
    narrative_search::{
        MAX_NARRATIVE_PAGE_LIMIT, MAX_NARRATIVE_QUERY_BYTES, NarrativeAroundQuery,
        NarrativeIslandCatalogDto, NarrativeIslandCatalogQuery,
        NarrativePopulationDto, NarrativePopulationQuery,
        NarrativeRunCatalogDto, NarrativeRunCatalogQuery, NarrativeSearchError,
        NarrativeSearchHitDto, NarrativeSearchQuery, execute_narrative_around,
        execute_narrative_island_catalog, execute_narrative_run_catalog,
        execute_narrative_population, execute_narrative_search, format_hits_table,
    },
};
use scriptbots_core::{
    PersistenceBatch, ScriptBotsConfig, Tick, TickSummary, WorldState,
    narrative::{EventKind, EventRecord},
    rng_domains::IslandId,
};
use scriptbots_runtime::{
    HostCoreOptions, HostSessionId, RunId, VolatileJournal, channel::ChannelHostOptions,
};
use scriptbots_storage::{RunManifestRecord, Storage, StoragePipeline, StorageReader};
use serde_json::Value;
use serial_test::serial;

fn unused_loopback_address() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("ephemeral port");
    let address = listener.local_addr().expect("bound address");
    drop(listener);
    address
}

fn control_cli_cmd() -> std::process::Command {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_control_cli"));
    for (name, _) in std::env::vars_os() {
        if name.as_encoded_bytes().starts_with(b"SCRIPTBOTS_")
            || name.as_encoded_bytes().starts_with(b"SB_")
        {
            cmd.env_remove(name);
        }
    }
    cmd
}

fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> Result<(u16, String)> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut header_bytes = Vec::new();
    let body_len = body.map_or(0, |b| b.len());
    write!(
        header_bytes,
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {body_len}\r\nConnection: close\r\n"
    )?;
    for (k, v) in headers {
        write!(header_bytes, "{k}: {v}\r\n")?;
    }
    write!(header_bytes, "\r\n")?;
    stream.write_all(&header_bytes)?;
    if let Some(b) = body {
        stream.write_all(b)?;
    }
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_str) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| anyhow!("malformed HTTP response: {text:?}"))?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1).map(str::to_string))
        .ok_or_else(|| anyhow!("no status line in {head:?}"))?
        .parse()?;
    Ok((status, body_str.to_string()))
}

fn initialize_mcp(mcp_addr: SocketAddr) {
    let (status, res) = mcp_json_rpc(
        mcp_addr,
        Some(1),
        "initialize",
        Some(serde_json::json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "narrative-e2e-test",
                "version": "1.0.0"
            }
        })),
    )
    .expect("mcp initialize helper");
    assert_eq!(status, 200);
    assert_eq!(res["jsonrpc"], "2.0");
    assert_eq!(res["result"]["protocolVersion"], "2024-11-05");
}

fn mcp_json_rpc(
    mcp_addr: SocketAddr,
    id: Option<i64>,
    method: &str,
    params: Option<Value>,
) -> Result<(u16, Value)> {
    let mut obj = serde_json::Map::new();
    obj.insert("jsonrpc".to_string(), Value::String("2.0".to_string()));
    if let Some(id_val) = id {
        obj.insert("id".to_string(), Value::Number(id_val.into()));
    }
    obj.insert("method".to_string(), Value::String(method.to_string()));
    if let Some(p) = params {
        obj.insert("params".to_string(), p);
    }
    let body = serde_json::to_vec(&Value::Object(obj))?;
    let (status, resp_str) = http_request(
        mcp_addr,
        "POST",
        "/mcp",
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
        ],
        Some(&body),
    )?;
    let val: Value = if resp_str.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&resp_str)
            .with_context(|| format!("parsing MCP JSON-RPC response: {resp_str:?}"))?
    };
    Ok((status, val))
}

struct NarrativeFixture {
    _tempdir: tempfile::TempDir,
    db_path: PathBuf,
    host: Option<HostThread>,
    runtime: Option<ControlRuntime>,
    _submit: Option<CommandSubmit>,
    pub rest_addr: SocketAddr,
    pub mcp_addr: SocketAddr,
}

impl Drop for NarrativeFixture {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            let _ = rt.shutdown();
        }
        self._submit.take();
        if let Some(h) = self.host.take() {
            let _ = h.join();
        }
    }
}

fn make_event(tick: u64, kind: EventKind, severity: f32, text: &str) -> EventRecord {
    EventRecord {
        schema_version: 1,
        tick: Tick(tick),
        kind,
        severity,
        magnitude: 1.0,
        window: (tick.saturating_sub(10), tick),
        metric: "population".to_string(),
        before: 100.0,
        after: 50.0,
        score: 1.0,
        subject: None,
        human_text: text.to_string(),
    }
}

fn narrative_batch(tick: u64, narrative_events: Vec<EventRecord>) -> PersistenceBatch {
    PersistenceBatch {
        summary: TickSummary {
            tick: Tick(tick),
            agent_count: 50,
            births: 0,
            deaths: 0,
            total_energy: 500.0,
            average_energy: 10.0,
            average_health: 1.0,
            max_age: 100,
            spike_hits: 0,
        },
        epoch: 0,
        closed: false,
        metrics: Vec::new(),
        events: Vec::new(),
        agents: Vec::new(),
        births: Vec::new(),
        deaths: Vec::new(),
        replay_events: Vec::new(),
        narrative_events,
        genomes: Vec::new(),
    }
}

fn setup_narrative_fixture() -> NarrativeFixture {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let db_path = tempdir.path().join("narrative_e2e.sqlite");

    // Pre-populate FrankenSQLite database with seeded narrative events
    {
        let db_str = db_path.to_str().expect("db path utf8");
        let mut pipeline = StoragePipeline::create_unattributed_file_with_thresholds(
            db_str, 1_000, 1_000, 1_000, 1_000,
        )
        .expect("storage pipeline creation");

        let events = vec![
            make_event(
                10,
                EventKind::PopulationCrash,
                0.8,
                "Catastrophic population crash: colony dwindled rapidly",
            ),
            make_event(
                20,
                EventKind::Extinction,
                0.95,
                "Sudden extinction event: lineage alpha perished completely",
            ),
            make_event(
                50,
                EventKind::PopulationBoom,
                0.7,
                "Population boom: abundant food resources enabled rapid expansion",
            ),
            make_event(
                100,
                EventKind::SpeciationHint,
                0.6,
                "Novel speciation detected: divergence in lineage beta",
            ),
            make_event(
                150,
                EventKind::ResourceCollapse,
                0.85,
                "Severe drought in northern quadrant caused starvation",
            ),
        ];

        for event in events {
            let tick = event.tick.0;
            let batch = narrative_batch(tick, vec![event]);
            pipeline.submit(&batch).expect("batch admitted");
        }

        let receipt = pipeline.shutdown().expect("pipeline shutdown");
        assert!(receipt.committed_tick.is_some(), "database must be flushed");
    }

    launch_narrative_fixture(tempdir, db_path)
}

fn setup_island_narrative_fixture() -> NarrativeFixture {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let db_path = tempdir.path().join("narrative_islands_e2e.sqlite");
    let mut storage = Storage::create_unattributed_file_with_thresholds(
        db_path.to_str().expect("database path"),
        1_000,
        1_000,
        1_000,
        1_000,
    )
    .expect("island storage");
    let batches = [0.2, 0.7].map(|severity| {
        let population = make_event(
            10,
            EventKind::PopulationCrash,
            severity,
            "population crash shared across islands",
        );
        let energy = EventRecord {
            metric: "population.energy".into(),
            ..population.clone()
        };
        narrative_batch(10, vec![population, energy])
    });
    storage
        .persist_barrier(&[(IslandId(0), &batches[0]), (IslandId(7), &batches[1])])
        .expect("persist the complete same-tick island barrier");
    storage.flush().expect("flush island events");
    storage.close().expect("close island writer");
    launch_narrative_fixture(tempdir, db_path)
}

fn setup_population_fixture() -> NarrativeFixture {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let db_path = tempdir.path().join("recorded_population_e2e.sqlite");
    let mut storage = Storage::create_unattributed_file_with_thresholds(
        db_path.to_str().expect("database path"), 1_000, 1_000, 1_000, 1_000,
    ).expect("population storage");
    for (tick, count) in [(10, 30), (9_007_199_254_740_993, 20), (i64::MAX as u64, 12)] {
        let batches = [0, 7].map(|island| {
            let mut batch = narrative_batch(tick, Vec::new());
            batch.epoch = i64::MAX as u64;
            batch.closed = island == 7;
            batch.summary.agent_count = count + island;
            batch.summary.births = island;
            batch.summary.deaths = 2;
            batch.summary.total_energy = 10.0 * batch.summary.agent_count as f32;
            batch.summary.average_health = if island == 0 { 0.5 } else { 0.75 };
            batch
        });
        storage.persist_barrier(&[(IslandId(0), &batches[0]), (IslandId(7), &batches[1])])
            .expect("record distinct same-tick populations");
    }
    storage.flush().expect("flush recorded populations");
    storage.close().expect("close recorded population writer");
    launch_narrative_fixture(tempdir, db_path)
}

fn launch_narrative_fixture(tempdir: tempfile::TempDir, db_path: PathBuf) -> NarrativeFixture {
    // Start the control server attached to the fully persisted fixture.
    let mut world = WorldState::new(ScriptBotsConfig {
        world_width: 64,
        world_height: 64,
        food_cell_size: 16,
        rng_seed: Some(42),
        persistence_interval: 0,
        closed: true,
        ..ScriptBotsConfig::default()
    })
    .expect("world state");
    world.step().expect("step world");

    let persistence = world
        .bind_persistence(Box::new(scriptbots_core::NullPersistence))
        .expect("persistence binding");
    let host = HostThread::spawn(
        HostSessionId::new(0x4242),
        world,
        persistence,
        Box::new(VolatileJournal::default()),
        HostCoreOptions::default(),
        ChannelHostOptions::default(),
    )
    .expect("host thread");

    let rest_addr = unused_loopback_address();
    let mcp_addr = unused_loopback_address();
    let config = ControlServerConfig {
        rest_address: rest_addr,
        rest_enabled: true,
        mcp_transport: scriptbots_app::McpTransportConfig::Http {
            bind_address: mcp_addr,
        },
        database_path: Some(db_path.clone()),
        ..ControlServerConfig::default()
    };

    let (runtime, submit) =
        ControlRuntime::launch(host.port().clone(), config).expect("control runtime launch");

    std::thread::sleep(Duration::from_millis(150));
    initialize_mcp(mcp_addr);

    NarrativeFixture {
        _tempdir: tempdir,
        db_path,
        host: Some(host),
        runtime: Some(runtime),
        _submit: Some(submit),
        rest_addr,
        mcp_addr,
    }
}

#[test]
#[serial]
fn test_narrative_search_cross_surface_parity_and_ordering() {
    let fixture = setup_narrative_fixture();

    // 1. Direct Facade search for "population"
    let direct_hits = execute_narrative_search(
        Some(&fixture.db_path),
        None,
        NarrativeSearchQuery {
            query: "population".into(),
            from_tick: None,
            to_tick: None,
            limit: None,
            run_id: None,
            island_id: None,
        },
    )
    .expect("direct facade search");
    assert_eq!(direct_hits.len(), 2, "expected 2 hits for 'population'");
    assert_eq!(direct_hits[0].tick, 10);
    assert_eq!(direct_hits[0].kind, "population_crash");
    assert_eq!(direct_hits[1].tick, 50);
    assert_eq!(direct_hits[1].kind, "population_boom");
    assert!(direct_hits.iter().all(|hit| hit.island_id == Some(0)));
    assert!(direct_hits.iter().all(|hit| hit.metric == "population"));

    // 2. REST search for "population"
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=population",
        &[],
        None,
    )
    .expect("rest narrative search");
    assert_eq!(status, 200);
    let rest_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_str(&body).expect("parse rest hits");
    assert_eq!(rest_hits.len(), 2);

    // Cross-surface bit parity: direct vs REST
    assert_eq!(
        direct_hits, rest_hits,
        "direct and REST hits must be bit-identical"
    );

    // 3. FastMCP search for "population"
    let (mcp_status, mcp_resp) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(100),
        "tools/call",
        Some(serde_json::json!({
            "name": "narrative_search",
            "arguments": {
                "query": "population"
            }
        })),
    )
    .expect("mcp narrative search");
    assert_eq!(mcp_status, 200);

    let content_text = mcp_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("mcp text content");
    let mcp_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_str(content_text).expect("parse mcp hits");
    assert_eq!(mcp_hits.len(), 2);

    // Cross-surface bit parity: direct vs MCP
    assert_eq!(
        direct_hits, mcp_hits,
        "direct and MCP hits must be bit-identical"
    );

    // 4. control_cli narrative search --db (offline storage facade)
    let mut cli_db = control_cli_cmd();
    cli_db.args([
        "narrative",
        "search",
        "population",
        "--db",
        fixture.db_path.to_str().expect("utf8 path"),
        "--json",
    ]);
    let cli_db_out = cli_db.output().expect("control_cli search --db output");
    assert!(
        cli_db_out.status.success(),
        "cli --db search failed (status={:?}):\n--- STDOUT ---\n{}\n--- STDERR ---\n{}",
        cli_db_out.status.code(),
        String::from_utf8_lossy(&cli_db_out.stdout),
        String::from_utf8_lossy(&cli_db_out.stderr)
    );
    let cli_db_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_slice(&cli_db_out.stdout).expect("parse cli db hits");
    assert_eq!(
        direct_hits, cli_db_hits,
        "direct and CLI --db hits must be bit-identical"
    );

    // 5. control_cli narrative search --base-url (REST surface)
    let mut cli_rest = control_cli_cmd();
    cli_rest.args([
        "--base-url",
        &format!("http://{}", fixture.rest_addr),
        "narrative",
        "search",
        "population",
        "--json",
    ]);
    let cli_rest_out = cli_rest
        .output()
        .expect("control_cli search --base-url output");
    assert!(
        cli_rest_out.status.success(),
        "cli --base-url search failed: {}",
        String::from_utf8_lossy(&cli_rest_out.stderr)
    );
    let cli_rest_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_slice(&cli_rest_out.stdout).expect("parse cli rest hits");
    assert_eq!(
        direct_hits, cli_rest_hits,
        "direct and CLI --base-url hits must be bit-identical"
    );

    // 6. control_cli narrative search table output
    let mut cli_table = control_cli_cmd();
    cli_table.args([
        "narrative",
        "search",
        "population",
        "--db",
        fixture.db_path.to_str().expect("utf8 path"),
    ]);
    let cli_table_out = cli_table.output().expect("control_cli table output");
    assert!(cli_table_out.status.success());
    let table_str = String::from_utf8_lossy(&cli_table_out.stdout);
    assert!(table_str.contains("population_crash"));
    assert!(table_str.contains("population_boom"));

    println!(
        "E2E_EVIDENCE: {}",
        serde_json::json!({
            "schema": "scriptbots.narrative-search.e2e-evidence.v1",
            "phase": "cross_surface_parity_confirmed",
            "surfaces": ["direct_facade", "rest", "mcp", "cli_db", "cli_rest"],
            "query": "population",
            "hit_count": direct_hits.len(),
            "first_hit_tick": direct_hits.first().map(|h| h.tick),
            "status": "pass"
        })
    );
}

#[test]
#[serial]
fn test_narrative_around_cross_surface_parity() {
    let fixture = setup_narrative_fixture();

    // Center tick 20, window 15 => ticks [5, 35]
    // Should capture tick 10 (population crash) and tick 20 (extinction)

    // 1. Direct Facade around query
    let direct_hits = execute_narrative_around(
        Some(&fixture.db_path),
        None,
        NarrativeAroundQuery {
            tick: 20,
            window: Some(15),
            run_id: None,
            island_id: None,
        },
    )
    .expect("direct facade around");
    assert_eq!(direct_hits.len(), 2);
    assert_eq!(direct_hits[0].tick, 10);
    assert_eq!(direct_hits[1].tick, 20);

    // 2. REST around query
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/around/20?window=15",
        &[],
        None,
    )
    .expect("rest narrative around");
    assert_eq!(status, 200);
    let rest_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_str(&body).expect("parse rest hits");
    assert_eq!(direct_hits, rest_hits);

    // 3. FastMCP around query
    let (mcp_status, mcp_resp) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(200),
        "tools/call",
        Some(serde_json::json!({
            "name": "narrative_around",
            "arguments": {
                "tick": 20,
                "window": 15
            }
        })),
    )
    .expect("mcp narrative around");
    assert_eq!(mcp_status, 200);

    let content_text = mcp_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("mcp text content");
    let mcp_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_str(content_text).expect("parse mcp hits");
    assert_eq!(direct_hits, mcp_hits);

    // 4. control_cli narrative around --db
    let mut cli_around_db = control_cli_cmd();
    cli_around_db.args([
        "narrative",
        "around",
        "20",
        "--window",
        "15",
        "--db",
        fixture.db_path.to_str().expect("utf8 path"),
        "--json",
    ]);
    let cli_around_db_out = cli_around_db
        .output()
        .expect("control_cli around --db output");
    assert!(
        cli_around_db_out.status.success(),
        "cli --db around failed: {}",
        String::from_utf8_lossy(&cli_around_db_out.stderr)
    );
    let cli_around_db_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_slice(&cli_around_db_out.stdout).expect("parse cli around db hits");
    assert_eq!(
        direct_hits, cli_around_db_hits,
        "direct and CLI around --db hits must be bit-identical"
    );

    // 5. control_cli narrative around --base-url
    let mut cli_around_rest = control_cli_cmd();
    cli_around_rest.args([
        "--base-url",
        &format!("http://{}", fixture.rest_addr),
        "narrative",
        "around",
        "20",
        "--window",
        "15",
        "--json",
    ]);
    let cli_around_rest_out = cli_around_rest
        .output()
        .expect("control_cli around --base-url output");
    assert!(
        cli_around_rest_out.status.success(),
        "cli --base-url around failed: {}",
        String::from_utf8_lossy(&cli_around_rest_out.stderr)
    );
    let cli_around_rest_hits: Vec<NarrativeSearchHitDto> =
        serde_json::from_slice(&cli_around_rest_out.stdout).expect("parse cli around rest hits");
    assert_eq!(
        direct_hits, cli_around_rest_hits,
        "direct and CLI around --base-url hits must be bit-identical"
    );

    println!(
        "E2E_EVIDENCE: {}",
        serde_json::json!({
            "schema": "scriptbots.narrative-search.e2e-evidence.v1",
            "phase": "around_cross_surface_parity_confirmed",
            "surfaces": ["direct_facade", "rest", "mcp", "cli_db", "cli_rest"],
            "around_tick": 20,
            "window": 15,
            "hit_count": direct_hits.len(),
            "status": "pass"
        })
    );
}

#[test]
#[serial]
fn test_narrative_search_tick_bounds_and_limit() {
    let fixture = setup_narrative_fixture();

    // Search "population" with from_tick=20
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=population&from=20",
        &[],
        None,
    )
    .expect("rest query");
    assert_eq!(status, 200);
    let hits: Vec<NarrativeSearchHitDto> = serde_json::from_str(&body).expect("parse hits");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].tick, 50);

    // Search with limit=1
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=population&limit=1",
        &[],
        None,
    )
    .expect("rest query");
    assert_eq!(status, 200);
    let hits: Vec<NarrativeSearchHitDto> = serde_json::from_str(&body).expect("parse hits");
    assert_eq!(hits.len(), 1);
}

#[test]
#[serial]
fn test_narrative_validation_errors_consistent_envelope() {
    let fixture = setup_narrative_fixture();

    // 1. Empty query
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=",
        &[],
        None,
    )
    .expect("rest empty query");
    assert_eq!(status, 400);
    assert!(body.contains("empty") || body.contains("whitespace"));

    let (_, mcp_res) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(301),
        "tools/call",
        Some(serde_json::json!({
            "name": "narrative_search",
            "arguments": {"query": ""}
        })),
    )
    .expect("mcp empty query");
    let is_err = mcp_res["error"]["code"] == -32602
        || mcp_res["result"]["isError"] == true
        || mcp_res["result"]["is_error"] == true;
    assert!(is_err, "empty query must be rejected: {mcp_res:?}");
    let err_str = serde_json::to_string(&mcp_res).unwrap_or_default();
    assert!(
        err_str.contains("empty") || err_str.contains("whitespace"),
        "error message should cite empty query: {err_str}"
    );

    // 2. Whitespace query
    let (status, _) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=%20%20%20",
        &[],
        None,
    )
    .expect("rest whitespace query");
    assert_eq!(status, 400);

    // 3. Query too long
    let long_query = "a".repeat(MAX_NARRATIVE_QUERY_BYTES + 1);
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        &format!("/api/narrative/search?q={long_query}"),
        &[],
        None,
    )
    .expect("rest long query");
    assert_eq!(status, 400);
    assert!(body.contains("exceeds maximum"));

    // 4. Invalid tick range (from > to)
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/search?q=population&from=100&to=10",
        &[],
        None,
    )
    .expect("rest invalid range");
    assert_eq!(status, 400);
    assert!(body.contains("less than or equal to"));

    // 5. Limit too large (> 4096)
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        &format!(
            "/api/narrative/search?q=population&limit={}",
            MAX_NARRATIVE_PAGE_LIMIT + 1
        ),
        &[],
        None,
    )
    .expect("rest limit too large");
    assert_eq!(status, 400);
    assert!(body.contains("exceeds maximum allowable"));

    // 6. Window too large (> 10000)
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        "/api/narrative/around/50?window=10001",
        &[],
        None,
    )
    .expect("rest window too large");
    assert_eq!(status, 400);
    assert!(body.contains("exceeds maximum allowable"));
}

fn append_second_narrative_run(fixture: &NarrativeFixture) -> (RunId, RunId) {
    let path = fixture.db_path.to_str().expect("database path");
    let reader = StorageReader::open(path).expect("first run is initially unambiguous");
    let first = reader.run_id();
    reader
        .close()
        .expect("close first-run reader before append");
    let second = RunId::new(first.get().wrapping_add(1));
    assert_ne!(first, second);
    let mut pipeline = StoragePipeline::append_run(path, RunManifestRecord::unattributed(second))
        .expect("append an independent run after the original writer closed");
    pipeline
        .submit(&PersistenceBatch {
            summary: TickSummary {
                tick: Tick(10),
                agent_count: 50,
                births: 0,
                deaths: 0,
                total_energy: 500.0,
                average_energy: 10.0,
                average_health: 1.0,
                max_age: 100,
                spike_hits: 0,
            },
            epoch: 0,
            closed: false,
            metrics: Vec::new(),
            events: Vec::new(),
            agents: Vec::new(),
            births: Vec::new(),
            deaths: Vec::new(),
            replay_events: Vec::new(),
            narrative_events: vec![make_event(
                10,
                EventKind::PopulationCrash,
                0.25,
                "Population crash isolated to second-run violet",
            )],
            genomes: Vec::new(),
        })
        .expect("second-run narrative batch admitted");
    let receipt = pipeline.shutdown().expect("close second-run writer");
    assert_eq!(receipt.committed_tick, Some(10));
    let catalog = StorageReader::catalog_page(path, 0, 8).expect("retained run catalog");
    assert_eq!(catalog.len(), 2);
    assert!(catalog.iter().any(|entry| entry.run_id == first));
    assert!(catalog.iter().any(|entry| entry.run_id == second));
    (first, second)
}

fn run_selection_direct(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: Option<&str>,
    island_id: Option<u32>,
) -> std::result::Result<Vec<NarrativeSearchHitDto>, NarrativeSearchError> {
    let decoy = [make_event(
        10,
        EventKind::PopulationCrash,
        0.5,
        "Population crash in unrelated live memory",
    )];
    if search {
        execute_narrative_search(
            Some(&fixture.db_path),
            Some(&decoy),
            NarrativeSearchQuery {
                query: "population".into(),
                from_tick: Some(10),
                to_tick: Some(11),
                limit: Some(8),
                run_id: run_id.map(str::to_owned),
                island_id,
            },
        )
    } else {
        execute_narrative_around(
            Some(&fixture.db_path),
            Some(&decoy),
            NarrativeAroundQuery {
                tick: 10,
                window: Some(1),
                run_id: run_id.map(str::to_owned),
                island_id,
            },
        )
    }
}

fn run_selection_path(search: bool, run_id: Option<&str>, island_id: Option<u32>) -> String {
    let mut path = if search {
        "/api/narrative/search?q=population&from=10&to=11&limit=8"
    } else {
        "/api/narrative/around/10?window=1"
    }
    .to_owned();
    if let Some(run_id) = run_id {
        path.push_str("&run_id=");
        path.push_str(run_id);
    }
    if let Some(island_id) = island_id {
        path.push_str("&island_id=");
        path.push_str(&island_id.to_string());
    }
    path
}

fn run_selection_mcp(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: Option<&str>,
    island_id: Option<u32>,
) -> Value {
    let (name, mut arguments) = if search {
        (
            "narrative_search",
            serde_json::json!({
                "query": "population", "from_tick": 10, "to_tick": 11, "limit": 8
            }),
        )
    } else {
        (
            "narrative_around",
            serde_json::json!({"tick": 10, "window": 1}),
        )
    };
    if let Some(run_id) = run_id {
        arguments["run_id"] = serde_json::json!(run_id);
    }
    if let Some(island_id) = island_id {
        arguments["island_id"] = serde_json::json!(island_id);
    }
    let (status, response) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(401),
        "tools/call",
        Some(serde_json::json!({"name": name, "arguments": arguments})),
    )
    .expect("MCP narrative scope request");
    assert_eq!(
        status, 200,
        "MCP transport must return its JSON-RPC outcome"
    );
    response
}

fn run_selection_cli(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: Option<&str>,
    island_id: Option<u32>,
    local: bool,
) -> std::process::Output {
    let mut command = control_cli_cmd();
    if !local {
        command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
    }
    if search {
        command.args([
            "narrative",
            "search",
            "population",
            "--from-tick",
            "10",
            "--to-tick",
            "11",
            "--limit",
            "8",
        ]);
    } else {
        command.args(["narrative", "around", "10", "--window", "1"]);
    }
    if local {
        command.arg("--db").arg(&fixture.db_path);
    }
    if let Some(run_id) = run_id {
        command.args(["--run-id", run_id]);
    }
    if let Some(island_id) = island_id {
        command.arg("--island-id").arg(island_id.to_string());
    }
    command
        .arg("--json")
        .output()
        .expect("CLI narrative scope request")
}

fn assert_matching_narrative_surfaces(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: Option<&str>,
    island_id: Option<u32>,
) -> Vec<NarrativeSearchHitDto> {
    let direct =
        run_selection_direct(fixture, search, run_id, island_id).expect("selected stored scope");
    assert!(direct.iter().all(|hit| hit.score.is_some() == search));
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        &run_selection_path(search, run_id, island_id),
        &[],
        None,
    )
    .expect("REST selected narrative scope");
    assert_eq!(status, 200, "selected scope failed: {body}");
    let rest: Vec<NarrativeSearchHitDto> = serde_json::from_str(&body).expect("REST selected hits");
    assert_eq!(rest, direct, "REST must preserve the selected scope's rows");

    let response = run_selection_mcp(fixture, search, run_id, island_id);
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("MCP selected scope failed: {response}"));
    let mcp: Vec<NarrativeSearchHitDto> = serde_json::from_str(text).expect("MCP selected hits");
    assert_eq!(mcp, direct, "MCP must preserve the selected scope's rows");

    for local in [true, false] {
        let output = run_selection_cli(fixture, search, run_id, island_id, local);
        assert!(
            output.status.success(),
            "CLI local={local} selected scope failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hits: Vec<NarrativeSearchHitDto> =
            serde_json::from_slice(&output.stdout).expect("CLI selected hits");
        assert_eq!(
            hits, direct,
            "CLI local={local} must preserve the selected scope's rows"
        );
    }
    direct
}

fn assert_selected_narrative_surfaces(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: RunId,
    expected_text: &str,
    expected_severity: f32,
) {
    let run_id = run_id.to_string();
    let direct = assert_matching_narrative_surfaces(fixture, search, Some(&run_id), None);
    assert_eq!(
        direct.len(),
        1,
        "exactly one matching row from the selected run"
    );
    assert_eq!(direct[0].tick, 10);
    assert_eq!(direct[0].kind, "population_crash");
    assert_eq!(direct[0].metric, "population");
    assert_eq!(direct[0].island_id, Some(0));
    assert_eq!(direct[0].human_text, expected_text);
    assert_eq!(direct[0].severity.to_bits(), expected_severity.to_bits());
}

fn assert_refused_narrative_surfaces(
    fixture: &NarrativeFixture,
    search: bool,
    run_id: Option<&str>,
    expected_status: u16,
    expected_reason: &str,
) {
    let direct = run_selection_direct(fixture, search, run_id, None)
        .expect_err("invalid selection must not fall back to another run or live memory");
    assert!(direct.to_string().contains(expected_reason), "{direct}");
    let (status, body) = http_request(
        fixture.rest_addr,
        "GET",
        &run_selection_path(search, run_id, None),
        &[],
        None,
    )
    .expect("REST invalid narrative selection");
    assert_eq!(status, expected_status, "{body}");
    assert!(body.contains(expected_reason), "{body}");

    let response = run_selection_mcp(fixture, search, run_id, None);
    assert!(
        response["error"]["code"].is_number()
            || response["result"]["isError"] == true
            || response["result"]["is_error"] == true,
        "MCP must refuse this selection: {response}"
    );
    // Malformed values may be refused by MCP's schema before the service validator.
    if expected_status != 400 {
        assert_eq!(response["result"]["isError"], true, "{response}");
        let message = response["result"]["content"][0]["text"]
            .as_str()
            .expect("a rejected tool call includes a reason");
        assert!(message.contains(expected_reason), "{response}");
    }
    for local in [true, false] {
        let output = run_selection_cli(fixture, search, run_id, None, local);
        assert!(
            !output.status.success(),
            "CLI local={local} must refuse this selection"
        );
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains(expected_reason),
            "CLI local={local}: {error}"
        );
        assert!(
            serde_json::from_slice::<Vec<NarrativeSearchHitDto>>(&output.stdout).is_err(),
            "a refused CLI selection must not print success rows"
        );
    }
}

fn catalog_page_across_all_surfaces(
    fixture: &NarrativeFixture,
    cursor: Option<&str>,
) -> NarrativeRunCatalogDto {
    let query = NarrativeRunCatalogQuery {
        limit: Some(1),
        cursor: cursor.map(str::to_owned),
    };
    let direct = execute_narrative_run_catalog(Some(&fixture.db_path), query)
        .expect("discover runs without a preselected run identity");
    let expected = serde_json::to_value(&direct).expect("catalog JSON");
    let mut path = "/api/narrative/runs?limit=1".to_string();
    if let Some(cursor) = cursor {
        path.push_str("&cursor=");
        path.push_str(cursor);
    }
    let (status, body) = http_request(fixture.rest_addr, "GET", &path, &[], None)
        .expect("REST run discovery");
    assert_eq!(status, 200, "catalog request failed: {body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).expect("REST catalog page"),
        expected,
        "REST must expose the same manifest metadata and exact continuation"
    );

    let mut arguments = serde_json::json!({"limit": 1});
    if let Some(cursor) = cursor {
        arguments["cursor"] = serde_json::json!(cursor);
    }
    let (status, response) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(if cursor.is_some() { 502 } else { 501 }),
        "tools/call",
        Some(serde_json::json!({"name": "narrative_runs", "arguments": arguments})),
    )
    .expect("MCP run discovery");
    assert_eq!(status, 200);
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("MCP catalog request failed: {response}"));
    assert_eq!(
        serde_json::from_str::<Value>(text).expect("MCP catalog page"),
        expected
    );

    for local in [true, false] {
        let mut command = control_cli_cmd();
        if !local {
            command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
        }
        command.args(["narrative", "runs", "--limit", "1", "--json"]);
        if local {
            command.arg("--db").arg(&fixture.db_path);
        }
        if let Some(cursor) = cursor {
            command.args(["--cursor", cursor]);
        }
        let output = command.output().expect("CLI run discovery");
        assert!(
            output.status.success(),
            "CLI local={local} catalog failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&output.stdout).expect("CLI catalog page"),
            expected,
            "CLI local={local} must preserve the exact stored-run page"
        );
    }
    direct
}

#[test]
#[serial]
fn recorded_run_discovery_pages_feed_isolated_search_across_all_surfaces() {
    let fixture = setup_narrative_fixture();
    let (first, second) = append_second_narrative_run(&fixture);
    let page_one = catalog_page_across_all_surfaces(&fixture, None);
    assert_eq!(page_one.schema, "scriptbots.narrative-run-catalog.v1");
    assert_eq!(page_one.runs.len(), 1);
    let cursor = page_one.next_cursor.as_deref().expect("another retained run exists");
    let page_two = catalog_page_across_all_surfaces(&fixture, Some(cursor));
    assert_eq!(page_two.runs.len(), 1);
    assert!(page_two.next_cursor.is_none(), "the second page is complete");
    assert_ne!(page_one.runs[0].run_id, page_two.runs[0].run_id);
    let discovered: std::collections::BTreeSet<_> = [
        page_one.runs[0].run_id.clone(),
        page_two.runs[0].run_id.clone(),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        discovered,
        [first.to_string(), second.to_string()].into_iter().collect()
    );

    for page in [page_one, page_two] {
        let run_id: RunId = page.runs[0].run_id.parse().expect("canonical discovered run");
        let (text, severity) = if run_id == first {
            ("Catastrophic population crash: colony dwindled rapidly", 0.8)
        } else {
            ("Population crash isolated to second-run violet", 0.25)
        };
        assert_selected_narrative_surfaces(&fixture, true, run_id, text, severity);
    }
    // Discovery is not implicit selection: the original ambiguity refusal remains.
    assert_refused_narrative_surfaces(&fixture, true, None, 500, "multiple runs");
}

#[test]
#[serial]
fn recorded_run_discovery_refuses_invalid_bounds_across_all_surfaces() {
    let fixture = setup_narrative_fixture();
    for (request_id, limit, cursor) in [
        (601, 0, None),
        (602, 33, None),
        (603, 1, Some("not-a-cursor")),
    ] {
        assert!(
            execute_narrative_run_catalog(
                Some(&fixture.db_path),
                NarrativeRunCatalogQuery {
                    limit: Some(limit),
                    cursor: cursor.map(str::to_owned),
                },
            )
            .is_err()
        );
        let mut path = format!("/api/narrative/runs?limit={limit}");
        let mut arguments = serde_json::json!({"limit": limit});
        if let Some(cursor) = cursor {
            path.push_str("&cursor=");
            path.push_str(cursor);
            arguments["cursor"] = serde_json::json!(cursor);
        }
        let (status, body) = http_request(fixture.rest_addr, "GET", &path, &[], None)
            .expect("REST catalog refusal");
        assert_eq!(status, 400, "invalid page must be a client error: {body}");
        let (status, response) = mcp_json_rpc(
            fixture.mcp_addr,
            Some(request_id),
            "tools/call",
            Some(serde_json::json!({"name": "narrative_runs", "arguments": arguments})),
        )
        .expect("MCP catalog refusal");
        assert_eq!(status, 200);
        assert!(
            response["result"]["isError"] == true
                || response["result"]["is_error"] == true
                || !response["error"].is_null(),
            "MCP invalid page must refuse: {response}"
        );
        for local in [true, false] {
            let mut command = control_cli_cmd();
            if !local {
                command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
            }
            command.args(["narrative", "runs", "--json", "--limit", &limit.to_string()]);
            if local {
                command.arg("--db").arg(&fixture.db_path);
            }
            if let Some(cursor) = cursor {
                command.args(["--cursor", cursor]);
            }
            let output = command.output().expect("CLI catalog refusal");
            assert!(!output.status.success(), "invalid CLI page must refuse");
            assert!(
                serde_json::from_slice::<NarrativeRunCatalogDto>(&output.stdout).is_err(),
                "a refused page must not print a successful catalog"
            );
        }
    }
}

#[test]
#[serial]
fn test_narrative_selected_runs_remain_isolated_across_all_surfaces() {
    let fixture = setup_narrative_fixture();
    let (first, second) = append_second_narrative_run(&fixture);
    let unknown = RunId::new(second.get().wrapping_add(1)).to_string();
    for search in [true, false] {
        assert_selected_narrative_surfaces(
            &fixture,
            search,
            first,
            "Catastrophic population crash: colony dwindled rapidly",
            0.8,
        );
        assert_selected_narrative_surfaces(
            &fixture,
            search,
            second,
            "Population crash isolated to second-run violet",
            0.25,
        );
        assert_refused_narrative_surfaces(&fixture, search, None, 500, "multiple runs");
        assert_refused_narrative_surfaces(&fixture, search, Some(&unknown), 500, "does not exist");
        assert_refused_narrative_surfaces(
            &fixture,
            search,
            Some("not-a-run"),
            400,
            "32 lowercase hexadecimal",
        );
    }
}

#[test]
#[serial]
fn test_narrative_islands_preserve_identity_across_all_surfaces() {
    let fixture = setup_island_narrative_fixture();
    let identities = |hits: &[NarrativeSearchHitDto]| {
        let mut identities: Vec<_> = hits
            .iter()
            .map(|hit| (hit.metric.clone(), hit.island_id))
            .collect();
        identities.sort();
        identities
    };
    let all_identities = vec![
        ("population".to_owned(), Some(0)),
        ("population".to_owned(), Some(7)),
        ("population.energy".to_owned(), Some(0)),
        ("population.energy".to_owned(), Some(7)),
    ];
    for search in [true, false] {
        let all = assert_matching_narrative_surfaces(&fixture, search, None, None);
        assert_eq!(identities(&all), all_identities);
        assert!(
            all.iter()
                .all(|hit| hit.tick == 10 && hit.kind == "population_crash")
        );
        if !search {
            assert_eq!(
                all.iter()
                    .map(|hit| (hit.metric.clone(), hit.island_id))
                    .collect::<Vec<_>>(),
                all_identities,
                "chronological results must use complete event identity as the tie-break"
            );
        }
        for (island_id, severity) in [(0, 0.2_f32), (7, 0.7_f32)] {
            let selected =
                assert_matching_narrative_surfaces(&fixture, search, None, Some(island_id));
            assert_eq!(
                identities(&selected),
                vec![
                    ("population".to_owned(), Some(island_id)),
                    ("population.energy".to_owned(), Some(island_id)),
                ]
            );
            assert!(
                selected
                    .iter()
                    .all(|hit| hit.severity.to_bits() == severity.to_bits()),
                "same-tick, same-kind events must retain their source island's payload"
            );
        }
        assert!(
            assert_matching_narrative_surfaces(&fixture, search, None, Some(u32::MAX)).is_empty(),
            "unknown numeric islands are valid empty filters"
        );
    }

    let (first, second) = append_second_narrative_run(&fixture);
    let first = first.to_string();
    let second = second.to_string();
    for search in [true, false] {
        let selected = assert_matching_narrative_surfaces(&fixture, search, Some(&first), Some(7));
        assert_eq!(selected.len(), 2);
        assert!(selected.iter().all(|hit| hit.island_id == Some(7)));
        assert!(
            assert_matching_narrative_surfaces(&fixture, search, Some(&second), Some(7)).is_empty(),
            "an island from another run must not satisfy the selected run's query"
        );
        let selected = assert_matching_narrative_surfaces(&fixture, search, Some(&second), Some(0));
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].island_id, Some(0));
        assert_eq!(selected[0].metric, "population");
        assert_eq!(
            selected[0].human_text,
            "Population crash isolated to second-run violet"
        );
        let error = run_selection_direct(&fixture, search, None, Some(7))
            .expect_err("island selection must not choose a run implicitly");
        assert!(error.to_string().contains("multiple runs"), "{error}");
    }
}

#[test]
fn test_formatters_table_and_json() {
    let hits = vec![
        NarrativeSearchHitDto {
            tick: 10,
            kind: "population_crash".into(),
            metric: "population".into(),
            island_id: Some(7),
            severity: 0.8,
            human_text: "Severe crash in colony alpha".into(),
            score: Some(-2.5),
        },
        NarrativeSearchHitDto {
            tick: 50,
            kind: "boom".into(),
            metric: "food.total".into(),
            island_id: None,
            severity: 0.7,
            human_text: "Resource boom".into(),
            score: None,
        },
    ];

    // Table formatting
    let table = format_hits_table(&hits);
    assert!(table.contains("TICK"));
    assert!(table.contains("KIND"));
    assert!(table.contains("ISLAND"));
    assert!(table.contains("METRIC"));
    assert!(table.contains("food.total"));
    assert_eq!(
        table.lines().nth(2).unwrap().split_whitespace().nth(1),
        Some("7")
    );
    assert_eq!(
        table.lines().nth(3).unwrap().split_whitespace().nth(1),
        Some("-")
    );
    assert!(table.contains("SEVERITY"));
    assert!(table.contains("SCORE"));
    assert!(table.contains("TEXT"));
    assert!(table.contains("10"));
    assert!(table.contains("population_crash"));
    assert!(table.contains("Severe crash in colony alpha"));
    assert!(table.contains("-2.500"));
    assert!(table.contains("50"));
    assert!(table.contains("boom"));

    // Empty table
    let empty_table = format_hits_table(&[]);
    assert!(empty_table.contains("No narrative events found"));

    // JSON serialization
    let json_str = serde_json::to_string(&hits).expect("serialize json");
    let deserialized: Vec<NarrativeSearchHitDto> =
        serde_json::from_str(&json_str).expect("deserialize json");
    assert_eq!(deserialized, hits);
}

fn island_catalog_across_all_surfaces(
    fixture: &NarrativeFixture,
    run_id: RunId,
    after_island_id: Option<u32>,
) -> NarrativeIslandCatalogDto {
    let query = NarrativeIslandCatalogQuery {
        run_id: Some(run_id.to_string()),
        after_island_id,
        limit: Some(1),
    };
    let direct = execute_narrative_island_catalog(Some(&fixture.db_path), query.clone())
        .expect("discover configured and observed islands in the selected run");
    let expected = serde_json::to_value(&direct).expect("island catalog JSON");
    let mut path = format!("/api/narrative/islands?run_id={run_id}&limit=1");
    if let Some(after) = after_island_id {
        path.push_str(&format!("&after_island_id={after}"));
    }
    let (status, body) = http_request(fixture.rest_addr, "GET", &path, &[], None)
        .expect("REST island discovery");
    assert_eq!(status, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).expect("REST island page"), expected);

    let (_, response) = mcp_json_rpc(
        fixture.mcp_addr,
        Some(701),
        "tools/call",
        Some(serde_json::json!({
            "name": "narrative_islands",
            "arguments": serde_json::to_value(query).expect("island query")
        })),
    ).expect("MCP island discovery");
    let text = response["result"]["content"][0]["text"].as_str()
        .unwrap_or_else(|| panic!("MCP island request failed: {response}"));
    assert_eq!(serde_json::from_str::<Value>(text).expect("MCP island page"), expected);

    for local in [true, false] {
        let mut command = control_cli_cmd();
        if !local {
            command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
        }
        command.args(["narrative", "islands", "--run-id", &run_id.to_string(),
            "--limit", "1", "--json"]);
        if local {
            command.arg("--db").arg(&fixture.db_path);
        }
        if let Some(after) = after_island_id {
            command.args(["--after-island-id", &after.to_string()]);
        }
        let output = command.output().expect("CLI island discovery");
        assert!(output.status.success(), "CLI local={local}: {}",
            String::from_utf8_lossy(&output.stderr));
        assert_eq!(serde_json::from_slice::<Value>(&output.stdout).expect("CLI island page"),
            expected, "CLI local={local}");
    }
    direct
}

#[test]
#[serial]
fn recorded_islands_page_into_exact_narrative_scope_across_all_surfaces() {
    let fixture = setup_island_narrative_fixture();
    let (first, second) = append_second_narrative_run(&fixture);
    let page_one = island_catalog_across_all_surfaces(&fixture, first, None);
    assert_eq!(page_one.schema, "scriptbots.narrative-island-catalog.v1");
    assert_eq!(page_one.run_id, first.to_string());
    assert_eq!(page_one.islands.len(), 1);
    assert_eq!(page_one.islands[0].island_id, 0);
    assert_eq!(page_one.islands[0].tick_count, "1");
    assert_eq!(page_one.islands[0].narrative_count, "2");
    assert_eq!(page_one.islands[0].first_tick.as_deref(), Some("10"));
    assert_eq!(page_one.islands[0].last_tick.as_deref(), Some("10"));
    assert!(!page_one.islands[0].configured);
    assert_eq!(page_one.islands[0].label, None);
    assert!(page_one.truncated);
    assert_eq!(page_one.next_after_island_id, Some(0));

    let page_two = island_catalog_across_all_surfaces(
        &fixture, first, page_one.next_after_island_id,
    );
    assert_eq!(page_two.islands.len(), 1);
    assert_eq!(page_two.islands[0].island_id, 7);
    assert_eq!(page_two.islands[0].narrative_count, "2");
    assert!(!page_two.truncated, "an exactly full last page has no continuation");
    assert_eq!(page_two.next_after_island_id, None);
    for page in [page_one, page_two] {
        let hits = run_selection_direct(
            &fixture, true, Some(&page.run_id), Some(page.islands[0].island_id),
        ).expect("use the observed island identity to select actual narrative evidence");
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.island_id == Some(page.islands[0].island_id)));
        let expected_severity = if page.islands[0].island_id == 0 { 0.2 } else { 0.7 };
        assert!(hits.iter().all(|hit| hit.severity == expected_severity));
    }

    let other_run = island_catalog_across_all_surfaces(&fixture, second, None);
    assert_eq!(other_run.run_id, second.to_string());
    assert_eq!(other_run.islands.len(), 1);
    assert_eq!(other_run.islands[0].island_id, 0);
    assert_eq!(other_run.islands[0].narrative_count, "1");
    assert!(!other_run.truncated);
    let end = island_catalog_across_all_surfaces(&fixture, first, Some(u32::MAX));
    assert!(end.islands.is_empty());
    assert!(!end.truncated);
    assert!(execute_narrative_island_catalog(
        Some(&fixture.db_path), NarrativeIslandCatalogQuery::default(),
    ).is_err(), "discovering islands must not implicitly select one of multiple runs");
}

#[test]
#[serial]
fn island_discovery_refuses_malformed_scope_through_rest_mcp_and_cli() {
    let fixture = setup_narrative_fixture();
    for (query, arguments, cli_args) in [
        ("limit=0", serde_json::json!({"limit": 0}), vec!["--limit", "0"]),
        ("limit=65", serde_json::json!({"limit": 65}), vec!["--limit", "65"]),
        ("after_island_id=-1", serde_json::json!({"after_island_id": -1}),
            vec!["--after-island-id", "-1"]),
        ("run_id=wrong", serde_json::json!({"run_id": "wrong"}), vec!["--run-id", "wrong"]),
    ] {
        let (status, body) = http_request(fixture.rest_addr, "GET",
            &format!("/api/narrative/islands?{query}"), &[], None).expect("REST refusal");
        assert_eq!(status, 400, "{body}");
        let (_, response) = mcp_json_rpc(
            fixture.mcp_addr, Some(702), "tools/call",
            Some(serde_json::json!({"name": "narrative_islands", "arguments": arguments})),
        ).expect("MCP refusal");
        assert_eq!(response["error"]["code"], -32602, "{response}");
        for local in [true, false] {
            let mut command = control_cli_cmd();
            if !local {
                command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
            }
            command.args(["narrative", "islands", "--json"]).args(&cli_args);
            if local {
                command.arg("--db").arg(&fixture.db_path);
            }
            let output = command.output().expect("CLI refusal");
            assert!(!output.status.success());
            assert!(serde_json::from_slice::<NarrativeIslandCatalogDto>(&output.stdout).is_err());
        }
    }
}

fn population_across_all_surfaces(
    fixture: &NarrativeFixture,
    run_id: RunId,
    island_id: u32,
    limit: usize,
    through_tick: Option<&str>,
) -> NarrativePopulationDto {
    let query = NarrativePopulationQuery {
        run_id: run_id.to_string(), island_id, limit: Some(limit),
        through_tick: through_tick.map(str::to_owned),
    };
    let direct = execute_narrative_population(Some(&fixture.db_path), query.clone())
        .expect("read the explicitly selected stored population");
    let expected = serde_json::to_value(&direct).expect("population JSON");
    let mut path = format!("/api/narrative/population?run_id={run_id}&island_id={island_id}&limit={limit}");
    if let Some(tick) = through_tick {
        path.push_str("&through_tick=");
        path.push_str(tick);
    }
    let (status, body) = http_request(fixture.rest_addr, "GET", &path,
        &[], None).expect("REST population history");
    assert_eq!(status, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).expect("REST population JSON"), expected);
    let (_, response) = mcp_json_rpc(fixture.mcp_addr, Some(711), "tools/call",
        Some(serde_json::json!({
            "name": "narrative_population",
            "arguments": serde_json::to_value(query).expect("population query")
        }))).expect("MCP population history");
    let text = response["result"]["content"][0]["text"].as_str()
        .unwrap_or_else(|| panic!("MCP population request failed: {response}"));
    assert_eq!(serde_json::from_str::<Value>(text).expect("MCP population JSON"), expected);
    for local in [true, false] {
        let mut command = control_cli_cmd();
        if !local {
            command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
        }
        command.args(["narrative", "population", "--run-id", &run_id.to_string(),
            "--island-id", &island_id.to_string(), "--limit", &limit.to_string(), "--json"]);
        if let Some(tick) = through_tick {
            command.args(["--through-tick", tick]);
        }
        if local {
            command.arg("--db").arg(&fixture.db_path);
        }
        let output = command.output().expect("CLI population history");
        assert!(output.status.success(), "CLI local={local}: {}",
            String::from_utf8_lossy(&output.stderr));
        assert_eq!(serde_json::from_slice::<Value>(&output.stdout).expect("CLI population JSON"),
            expected, "CLI local={local}");
    }
    direct
}

#[test]
#[serial]
fn recorded_population_preserves_scope_actual_ticks_and_omissions_across_all_surfaces() {
    let fixture = setup_population_fixture();
    let (first, second) = append_second_narrative_run(&fixture);
    let recent = population_across_all_surfaces(&fixture, first, 0, 2, None);
    assert_eq!(recent.schema, "scriptbots.narrative-population.v2");
    assert_eq!(recent.run_id, first.to_string());
    assert_eq!(recent.island_id, 0);
    assert_eq!(recent.row_limit, 2);
    assert_eq!(recent.through_tick, None);
    assert_eq!(recent.next_through_tick.as_deref(), Some("9007199254740992"));
    assert!(recent.truncated, "a third older summary was actually recorded");
    assert_eq!(recent.ticks.iter().map(|row| row.tick.as_str()).collect::<Vec<_>>(),
        ["9007199254740993", "9223372036854775807"]);
    assert_eq!(recent.ticks.iter().map(|row| row.agent_count.as_str()).collect::<Vec<_>>(),
        ["20", "12"]);
    assert!(recent.ticks.iter().all(|row| row.epoch == i64::MAX.to_string()
        && row.births == "0" && row.deaths == "2" && row.average_health == 0.5 && !row.closed));
    let other_island = population_across_all_surfaces(&fixture, first, 7, 3, None);
    assert!(!other_island.truncated, "an exactly full page has no invented older row");
    assert_eq!(other_island.next_through_tick, None);
    assert_eq!(other_island.ticks[0].tick, "10");
    assert_eq!(other_island.ticks.iter().map(|row| row.agent_count.as_str()).collect::<Vec<_>>(),
        ["37", "27", "19"]);
    assert!(other_island.ticks.iter().all(|row| row.births == "7"
        && row.average_health == 0.75 && row.closed));
    let other_run = population_across_all_surfaces(&fixture, second, 0, 2, None);
    assert!(!other_run.truncated);
    assert_eq!(other_run.ticks.len(), 1);
    assert_eq!(other_run.ticks[0].tick, "10");
    assert_eq!(other_run.ticks[0].agent_count, "50");
    let older = population_across_all_surfaces(&fixture, first, 0, 2,
        recent.next_through_tick.as_deref());
    assert_eq!(older.through_tick, recent.next_through_tick);
    assert!(!older.truncated);
    assert_eq!(older.next_through_tick, None);
    assert_eq!(older.ticks.len(), 1);
    assert_eq!(older.ticks[0].tick, "10");
    assert_eq!(older.ticks[0].agent_count, "30");
    let inclusive = population_across_all_surfaces(&fixture, first, 7, 2,
        Some("9007199254740993"));
    assert_eq!(inclusive.ticks.iter().map(|row| row.tick.as_str()).collect::<Vec<_>>(),
        ["10", "9007199254740993"]);
    assert_eq!(inclusive.ticks[1].agent_count, "27");
    assert!(!inclusive.truncated);
    assert_eq!(inclusive.next_through_tick, None);
    let empty = population_across_all_surfaces(&fixture, first, 0, 2, Some("0"));
    assert_eq!(empty.through_tick.as_deref(), Some("0"));
    assert!(empty.ticks.is_empty());
    assert_eq!(empty.next_through_tick, None);
    let above_storage = population_across_all_surfaces(&fixture, first, 7, 3,
        Some("18446744073709551615"));
    assert_eq!(above_storage.through_tick.as_deref(), Some("18446744073709551615"));
    assert_eq!(above_storage.ticks, other_island.ticks);
    assert!(!above_storage.truncated);
    assert!(execute_narrative_population(Some(&fixture.db_path), NarrativePopulationQuery {
        run_id: second.to_string(), island_id: 7, limit: Some(2),
        through_tick: Some("10".to_owned()),
    }).is_err(), "an island in a different run cannot supply this population");
}

#[test]
#[serial]
fn population_history_refuses_missing_or_malformed_scope_through_rest_mcp_and_cli() {
    let fixture = setup_narrative_fixture();
    let run_id = StorageReader::open(fixture.db_path.to_str().expect("database path"))
        .expect("fixture reader").run_id().to_string();
    for (suffix, arguments, cli_args) in [
        (format!("run_id={run_id}"), serde_json::json!({"run_id": run_id}),
            vec!["--run-id".to_owned(), run_id.clone()]),
        ("island_id=0".to_owned(), serde_json::json!({"island_id": 0}),
            vec!["--island-id".to_owned(), "0".to_owned()]),
        (format!("run_id={run_id}&island_id=0&limit=0"),
            serde_json::json!({"run_id": run_id, "island_id": 0, "limit": 0}),
            vec!["--run-id".to_owned(), run_id.clone(), "--island-id".to_owned(), "0".to_owned(),
                "--limit".to_owned(), "0".to_owned()]),
        (format!("run_id={run_id}&island_id=0&limit=257"),
            serde_json::json!({"run_id": run_id, "island_id": 0, "limit": 257}),
            vec!["--run-id".to_owned(), run_id.clone(), "--island-id".to_owned(), "0".to_owned(),
                "--limit".to_owned(), "257".to_owned()]),
        ("run_id=wrong&island_id=0".to_owned(),
            serde_json::json!({"run_id": "wrong", "island_id": 0}),
            vec!["--run-id".to_owned(), "wrong".to_owned(), "--island-id".to_owned(), "0".to_owned()]),
        (format!("run_id={run_id}&island_id=0&through_tick=01"),
            serde_json::json!({"run_id": run_id, "island_id": 0, "through_tick": "01"}),
            vec!["--run-id".to_owned(), run_id.clone(), "--island-id".to_owned(), "0".to_owned(),
                "--through-tick".to_owned(), "01".to_owned()]),
        (format!("run_id={run_id}&island_id=0&through_tick=18446744073709551616"),
            serde_json::json!({"run_id": run_id, "island_id": 0, "through_tick": "18446744073709551616"}),
            vec!["--run-id".to_owned(), run_id.clone(), "--island-id".to_owned(), "0".to_owned(),
                "--through-tick".to_owned(), "18446744073709551616".to_owned()]),
    ] {
        let (status, body) = http_request(fixture.rest_addr, "GET",
            &format!("/api/narrative/population?{suffix}"), &[], None).expect("REST refusal");
        assert_eq!(status, 400, "{body}");
        let (_, response) = mcp_json_rpc(fixture.mcp_addr, Some(712), "tools/call",
            Some(serde_json::json!({"name": "narrative_population", "arguments": arguments})))
            .expect("MCP refusal");
        assert_eq!(response["error"]["code"], -32602, "{response}");
        for local in [true, false] {
            let mut command = control_cli_cmd();
            if !local {
                command.args(["--base-url", &format!("http://{}", fixture.rest_addr)]);
            }
            command.args(["narrative", "population", "--json"]).args(&cli_args);
            if local {
                command.arg("--db").arg(&fixture.db_path);
            }
            let output = command.output().expect("CLI refusal");
            assert!(!output.status.success());
            assert!(serde_json::from_slice::<NarrativePopulationDto>(&output.stdout).is_err());
        }
    }
}
