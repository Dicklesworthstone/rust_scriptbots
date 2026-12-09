//! Real-process control-plane and standalone experiment CLI E2E.
//!
//! Every other control-plane proof in this workspace builds a `ControlRuntime`
//! in-process. That is the adjacent thing: it skips `main.rs` wiring, CLI and env
//! config parsing, renderer-mode resolution, and process lifecycle — which is
//! precisely the surface a user meets first. This drives the SHIPPED BINARY.
//!
//! NOTHING HERE IS STUBBED. Real child processes exercise CLI input and durable
//! output or real REST listeners on OS-assigned ports, with bounded kill/reap.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serial_test::serial;
use tempfile::tempdir;

/// A persistence cadence no test run reaches, so a paused world is always mid-cadence.
const MID_CADENCE_INTERVAL: u32 = 1_000_000;

/// Seed of the checkpoint run, so its database can be replay-verified afterwards.
const CHECKPOINT_RUN_SEED: u64 = 0x5eed_2b91;

/// The shipped binary, following the house convention.
fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_scriptbots-app"))
}

/// Minimal HTTP/1.1 with optional body over a real socket.
fn http_with_body(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body_bytes: &[u8],
    content_type: Option<&str>,
) -> Result<(u16, String)> {
    http_with_headers(
        addr,
        method,
        path,
        body_bytes,
        content_type,
        &[("Host", &addr.to_string())],
    )
}

fn http_with_headers(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body_bytes: &[u8],
    content_type: Option<&str>,
    headers: &[(&str, &str)],
) -> Result<(u16, String)> {
    let (status, _, body) =
        http_with_response_headers(addr, method, path, body_bytes, content_type, headers)?;
    Ok((status, body))
}

fn http_with_response_headers(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body_bytes: &[u8],
    content_type: Option<&str>,
    headers: &[(&str, &str)],
) -> Result<(u16, String, String)> {
    let mut stream = TcpStream::connect(addr)
        .with_context(|| format!("connect failed for {method} {path} to {addr}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(20)))?;
    let ct_header = match content_type {
        Some(ct) => format!("Content-Type: {ct}\r\n"),
        None => String::new(),
    };
    write!(stream, "{method} {path} HTTP/1.1\r\n")?;
    for (name, value) in headers {
        write!(stream, "{name}: {value}\r\n")?;
    }
    write!(
        stream,
        "{ct_header}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    )
    .with_context(|| format!("write header failed for {method} {path} to {addr}"))?;
    if !body_bytes.is_empty() {
        stream
            .write_all(body_bytes)
            .with_context(|| format!("write body failed for {method} {path} to {addr}"))?;
    }
    stream
        .flush()
        .with_context(|| format!("flush failed for {method} {path} to {addr}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .with_context(|| format!("read_to_end failed for {method} {path} to {addr}"))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| anyhow!("malformed HTTP response for {method} {path}: {text:?}"))?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1).map(str::to_string))
        .ok_or_else(|| anyhow!("no status line in {head:?} for {method} {path}"))?
        .parse()
        .with_context(|| format!("parse status line for {method} {path}"))?;
    Ok((status, head.to_string(), body.to_string()))
}

fn http(addr: SocketAddr, method: &str, path: &str) -> Result<(u16, String)> {
    http_with_body(addr, method, path, &[], None)
}

fn http_with_body_raw(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body_bytes: &[u8],
    content_type: Option<&str>,
) -> Result<(u16, Vec<u8>)> {
    let mut stream = TcpStream::connect(addr)
        .with_context(|| format!("connect failed for {method} {path} to {addr}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(20)))?;
    let ct_header = match content_type {
        Some(ct) => format!("Content-Type: {ct}\r\n"),
        None => String::new(),
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{ct_header}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    )
    .with_context(|| format!("write header failed for {method} {path} to {addr}"))?;
    if !body_bytes.is_empty() {
        stream
            .write_all(body_bytes)
            .with_context(|| format!("write body failed for {method} {path} to {addr}"))?;
    }
    stream
        .flush()
        .with_context(|| format!("flush failed for {method} {path} to {addr}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .with_context(|| format!("read_to_end failed for {method} {path} to {addr}"))?;
    let sep = b"\r\n\r\n";
    let pos = raw
        .windows(sep.len())
        .position(|w| w == sep)
        .ok_or_else(|| anyhow!("malformed HTTP response for {method} {path}"))?;
    let head = std::str::from_utf8(&raw[..pos])?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1).map(str::to_string))
        .ok_or_else(|| anyhow!("no status line in {head:?} for {method} {path}"))?
        .parse()
        .with_context(|| format!("parse status line for {method} {path}"))?;
    let body = raw[pos + sep.len()..].to_vec();
    Ok((status, body))
}

/// Pull a string field out of a small JSON object without a parser dependency.
fn json_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = body.find(&needle)? + needle.len();
    let rest = &body[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Remove terminal styling before reading structured server fields.
///
/// Deliberately NOT a `split_whitespace().strip_prefix("address=")` match. The
/// tracing formatter colours field NAMES independently, so on a colour-enabled
/// child the token is `\x1b[..maddress\x1b[0m=127.0.0.1:38835` and a prefix match
/// silently never fires — the harness then reads the child's entire log without
/// recognising the line it was waiting for, and reports a timeout that looks like
/// "the server never started" when the server started in 0.4s. Strip ANSI first,
/// then search anywhere in the line.
fn plain_server_log(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' {
            for esc in chars.by_ref() {
                if esc.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_announced_address(line: &str) -> Option<SocketAddr> {
    let plain = plain_server_log(line);
    let start = plain.find("address=")? + "address=".len();
    let rest = &plain[start..];
    let end = rest.find(|c: char| c.is_whitespace()).unwrap_or(rest.len());
    rest[..end].parse::<SocketAddr>().ok()
}

/// Kill the child and reap it, so a failing assertion cannot leak a process that
/// keeps a port bound and wedges the next run.
struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

type ServerLog = Arc<Mutex<Vec<String>>>;
type ServerEndpoints = (SocketAddr, SocketAddr, ServerLog);

/// Read the child's stderr until both REST and MCP listeners announce their bound addresses.
fn wait_for_control_addresses(
    child: &mut Child,
    timeout: Duration,
    mut retained_stderr: Option<std::fs::File>,
) -> Result<ServerEndpoints> {
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("child stderr was not captured"))?;

    let log = Arc::new(Mutex::new(Vec::new()));
    let log_clone = Arc::clone(&log);
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if let Some(file) = retained_stderr.as_mut() {
                writeln!(file, "{line}").expect("retain actual server stderr");
            }
            let trimmed = line.trim_end().to_string();
            if let Ok(mut l) = log_clone.lock() {
                l.push(trimmed.clone());
            }
            let _ = tx.send(trimmed);
        }
    });

    let deadline = Instant::now() + timeout;
    let mut rest_addr: Option<SocketAddr> = None;
    let mut mcp_addr: Option<SocketAddr> = None;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let log_dump = log.lock().map_or_else(
                |_| "<log poisoned>".to_string(),
                |l| {
                    l.iter()
                        .rev()
                        .take(40)
                        .rev()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("\n")
                },
            );
            bail!(
                "timed out after {timeout:?} waiting for REST/MCP listeners; child alive={}; \
                 rest={:?}, mcp={:?}; last lines:\n{log_dump}",
                child.try_wait().ok().flatten().is_none(),
                rest_addr,
                mcp_addr,
            );
        }
        match rx.recv_timeout(remaining) {
            Ok(trimmed) => {
                if trimmed.contains("REST control server listening")
                    && let Some(parsed) = parse_announced_address(&trimmed)
                {
                    rest_addr = Some(parsed);
                }
                if trimmed.contains("MCP HTTP server listening")
                    && let Some(parsed) = parse_announced_address(&trimmed)
                {
                    mcp_addr = Some(parsed);
                }
                if let (Some(rest), Some(mcp)) = (rest_addr, mcp_addr) {
                    return Ok((rest, mcp, log));
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let log_dump = log.lock().map_or_else(
                    |_| "<log poisoned>".to_string(),
                    |l| {
                        l.iter()
                            .rev()
                            .take(40)
                            .rev()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join("\n")
                    },
                );
                bail!(
                    "child stderr closed before announcing listeners; child alive={}; \
                     rest={:?}, mcp={:?}; last lines:\n{log_dump}",
                    child.try_wait().ok().flatten().is_none(),
                    rest_addr,
                    mcp_addr,
                );
            }
        }
    }
}

/// Keep recording and replay configuration identical, without ambient app overrides.
fn cadence_replay_command() -> Command {
    let mut command = Command::new(binary());
    for (name, _) in std::env::vars_os() {
        let bytes = name.as_encoded_bytes();
        if bytes.starts_with(b"SCRIPTBOTS_") || bytes.starts_with(b"SB_") {
            command.env_remove(name);
        }
    }
    command
        .args(["--rng-seed", &CHECKPOINT_RUN_SEED.to_string()])
        .args(["--set", "persistence_interval=1"])
        .env("RUST_LOG", "warn,scriptbots_app=info");
    command
}

fn experiment_cli_command() -> Command {
    let mut command = Command::new(binary());
    for (name, _) in std::env::vars_os() {
        let bytes = name.as_encoded_bytes();
        if bytes.starts_with(b"SCRIPTBOTS_") || bytes.starts_with(b"SB_") {
            command.env_remove(name);
        }
    }
    command
        .arg("experiment")
        .env("RUST_LOG", "warn,scriptbots_app=info");
    command
}

fn spawn_retained_experiment_cli(
    directory: &Path,
    label: &str,
    command: &mut Command,
) -> Result<ChildGuard> {
    let log = |suffix: &str| {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(format!("{label}.{suffix}")))
    };
    serde_json::to_writer_pretty(
        log("command.json")?,
        &serde_json::json!({"command": format!("{command:?}")}),
    )?;
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::from(log("stdout")?))
        .stderr(Stdio::from(log("stderr")?))
        .spawn()?;
    Ok(ChildGuard(Some(child)))
}

fn retained_experiment_cli(
    directory: &Path,
    label: &str,
    command: &mut Command,
) -> Result<std::process::Output> {
    let mut child = spawn_retained_experiment_cli(directory, label, command)?;
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        if let Some(status) = child.0.as_mut().unwrap().try_wait()? {
            break status;
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "experiment CLI timed out; logs retained in {} for {label}",
            directory.display()
        );
        std::thread::sleep(Duration::from_millis(10));
    };
    serde_json::to_writer_pretty(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(format!("{label}.exit.json")))?,
        &serde_json::json!({"exit_code": status.code(), "success": status.success()}),
    )?;
    Ok(std::process::Output {
        status,
        stdout: std::fs::read(directory.join(format!("{label}.stdout")))?,
        stderr: std::fs::read(directory.join(format!("{label}.stderr")))?,
    })
}

/// Isolate finite-run startup from ambient app overrides and retain its database.
fn finite_run_cli_command(directory: &Path, database: &Path) -> Command {
    let mut command = Command::new(binary());
    for (name, _) in std::env::vars_os() {
        let bytes = name.as_encoded_bytes();
        if bytes.starts_with(b"SCRIPTBOTS_") || bytes.starts_with(b"SB_") {
            command.env_remove(name);
        }
    }
    command
        .args(["--storage", "file", "--threads", "1", "--brain", "mlp"])
        .args(["--rng-seed", &CHECKPOINT_RUN_SEED.to_string()])
        .args(["--checkpoint-interval", "0"])
        .args(["--set", "persistence_interval=60"])
        .args(["--set", "population_minimum=2"])
        .args(["--set", "world_width=200"])
        .args(["--set", "world_height=200"])
        .args(["--set", "food_cell_size=50"])
        .env("SCRIPTBOTS_STORAGE_PATH", database)
        .env("SCRIPTBOTS_ARTIFACTS_DIR", directory.join("artifacts"))
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "false")
        .env("SCRIPTBOTS_CONTROL_MCP", "disabled")
        .env("RUST_LOG", "warn,scriptbots_app=info")
        .current_dir(directory);
    command
}

/// A finite live run must stop itself and durably seal an off-cadence final tail.
#[test]
#[serial]
fn real_process_finite_server_run_retains_exact_tail_and_manifest() -> Result<()> {
    let directory = tempdir()?.keep();
    for (label, target_tick, bootstrap_ticks, controls_enabled) in [
        ("live-with-controls", 3_u64, 0_u64, true),
        ("bootstrap-and-live", 5, 2, false),
        ("bootstrap-complete", 3, 3, false),
    ] {
        let run_directory = directory.join(label);
        std::fs::create_dir(&run_directory)?;
        let database = run_directory.join("world.sqlite");
        let mut command = finite_run_cli_command(&run_directory, &database);
        command
            .args(["--mode", "server"])
            .args(["--run-ticks", &target_tick.to_string()])
            .args(["--bootstrap-ticks", &bootstrap_ticks.to_string()]);
        if controls_enabled {
            command
                .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
                .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
                .env("SCRIPTBOTS_CONTROL_MCP", "http")
                .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0");
        }
        let output = retained_experiment_cli(&run_directory, "finite-run", &mut command)?;
        assert!(
            output.status.success(),
            "{label}: finite server failed: {}\nstdout:\n{}\nstderr:\n{}\nlogs: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            run_directory.display()
        );

        let reader =
            scriptbots_storage::StorageReader::open_finished(&database.to_string_lossy())?;
        assert_eq!(
            reader.max_tick()?,
            Some(target_tick),
            "{label}: shutdown must retain exactly the requested terminal tick"
        );
        let summary_ticks: Vec<_> = reader
            .summary_ticks()?
            .into_iter()
            .filter(|tick| *tick > 0)
            .collect();
        assert_eq!(
            summary_ticks,
            vec![target_tick],
            "{label}: the final partial tail must persist below the 60-tick cadence"
        );
        let watermarks = reader.persistence_watermarks()?;
        assert!(
            watermarks.admitted.is_some(),
            "{label}: the completed run must admit persistence"
        );
        assert_eq!(
            watermarks.admitted, watermarks.applied,
            "{label}: every admitted batch must be applied"
        );
        assert_eq!(
            watermarks.applied, watermarks.durable,
            "{label}: every applied batch must be durable before process exit"
        );

        let replay_events = reader.load_replay_events()?;
        let mut narrative_ticks: Vec<_> = replay_events
            .iter()
            .filter_map(|entry| match &entry.event.kind {
                scriptbots_core::ReplayEventKind::NarrativeInputV1 { record } => {
                    Some(record.input.tick.0)
                }
                _ => None,
            })
            .collect();
        narrative_ticks.sort_unstable();
        assert_eq!(
            narrative_ticks,
            (1..=target_tick).collect::<Vec<_>>(),
            "{label}: shutdown must retain every completed tick's narrative input"
        );
        assert!(
            replay_events.iter().any(|entry| {
                entry.tick == target_tick
                    && matches!(
                        &entry.event.kind,
                        scriptbots_core::ReplayEventKind::WorldDigest { overall }
                            if !overall.is_empty()
                    )
            }),
            "{label}: the terminal persistence boundary must retain its world digest"
        );

        let manifest_record = reader.run_manifest()?;
        assert_eq!(manifest_record.requested_tick_budget, Some(target_tick));
        assert_eq!(manifest_record.live_run_policy, None);
        let manifest: serde_json::Value = serde_json::from_str(&manifest_record.manifest_json)?;
        assert_eq!(
            manifest["identity"]["requested_tick_budget"].as_u64(),
            Some(target_tick),
            "{label}: database provenance must describe the finite run"
        );
        assert!(manifest["identity"]["live_run_policy"].is_null());
        assert_eq!(
            manifest["scenario"]["bootstrap_ticks"].as_u64(),
            Some(bootstrap_ticks)
        );
        reader.close()?;

        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(database.with_extension("manifest.json"))?)?;
        assert_eq!(
            sidecar["identity"], manifest["identity"],
            "{label}: sidecar and database must name the same finite run"
        );
        assert_eq!(
            sidecar["bootstrap_evidence"]["completed"].as_u64(),
            Some(bootstrap_ticks),
            "{label}: reaching the horizon during bootstrap must retain its evidence"
        );
        println!(
            "FINITE_RUN: label={label}, target={target_tick}, bootstrap={bootstrap_ticks}, \
             summaries={summary_ticks:?}, narrative={narrative_ticks:?}, \
             watermarks={watermarks:?}, artifacts={}",
            run_directory.display()
        );
    }
    Ok(())
}

/// A limit below the initial database size drains at tick zero. Explicit science
/// budgets still report that their requested ticks were not reached.
#[test]
#[serial]
fn recording_size_limit_drains_and_preserves_the_requested_tick_contract() -> Result<()> {
    let directory = tempdir()?;
    for (label, args, should_succeed) in [
        ("initial", vec![], true),
        ("bootstrap", vec!["--bootstrap-ticks", "4"], false),
        ("finite", vec!["--run-ticks", "4"], false),
    ] {
        let run = directory.path().join(label);
        std::fs::create_dir(&run)?;
        let database = run.join("recording.sqlite");
        let mut command = finite_run_cli_command(&run, &database);
        command.args(["--mode", "server", "--storage-stop-bytes", "1"]).args(args);
        let output = retained_experiment_cli(&run, "size-stop", &mut command)?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.success(), should_succeed, "{label}: {stderr}");
        assert!(stderr.contains("reached --storage-stop-bytes 1 at observed tick 0"), "{stderr}");
        if label == "finite" {
            assert!(stderr.contains("before --run-ticks 4"), "{stderr}");
        }
        let reader = scriptbots_storage::StorageReader::open_finished(&database.to_string_lossy())?;
        assert_eq!(reader.max_tick()?.unwrap_or(0), 0);
        reader.close()?;
    }
    Ok(())
}

/// Invalid finite budgets must fail before creating a run or reserving its output.
#[test]
#[serial]
fn real_process_finite_run_refuses_invalid_startup_before_storage() -> Result<()> {
    let directory = tempdir()?.keep();
    let outside_storage_range = (u64::try_from(i64::MAX)? + 1).to_string();
    for (label, arguments) in [
        (
            "zero",
            vec!["--mode", "server", "--run-ticks", "0"],
        ),
        (
            "outside-storage-range",
            vec!["--mode", "server", "--run-ticks", outside_storage_range.as_str()],
        ),
        (
            "bootstrap-exceeds-limit",
            vec![
                "--mode", "server", "--run-ticks", "3", "--bootstrap-ticks", "4",
            ],
        ),
        (
            "interactive-mode",
            vec!["--mode", "terminal", "--run-ticks", "3"],
        ),
        (
            "replay",
            vec![
                "--mode", "server", "--run-ticks", "3", "--replay-db", "missing.sqlite",
            ],
        ),
        (
            "profile",
            vec!["--mode", "server", "--run-ticks", "3", "--profile-steps", "1"],
        ),
        (
            "checkpoint-handoff",
            vec![
                "--mode", "server", "--run-ticks", "3", "--checkpoint-handoff", "finite-cut",
            ],
        ),
    ] {
        let run_directory = directory.join(label);
        std::fs::create_dir(&run_directory)?;
        let database = run_directory.join("world.sqlite");
        let mut command = finite_run_cli_command(&run_directory, &database);
        command.args(arguments);
        let output = retained_experiment_cli(&run_directory, "invalid-finite-run", &mut command)?;
        assert!(
            !output.status.success(),
            "{label}: invalid finite-run startup unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--run-ticks"),
            "{label}: refusal must identify the finite-run option: {stderr}"
        );
        assert!(
            !database.exists(),
            "{label}: invalid startup must not create its database"
        );
        assert!(
            !database.with_extension("manifest.json").exists(),
            "{label}: invalid startup must not emit a manifest"
        );
        assert!(
            !run_directory.join("artifacts").exists(),
            "{label}: invalid startup must not create its artifact directory"
        );
        println!(
            "FINITE_RUN_REFUSAL: label={label}, status={}, artifacts={}",
            output.status,
            run_directory.display()
        );
    }
    Ok(())
}

fn small_experiment_cli_plan(ticks: u64) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "experiment_id": "standalone-continuation",
        "cohort_id": "same-seed",
        "seeds": [92],
        "variants": [{
            "variant_id": "mlp", "brain_family": "mlp",
            "config_overrides": {
                "world_width": 600, "world_height": 600, "food_cell_size": 50
            }
        }],
        "ticks_per_run": ticks,
        "max_concurrency": 1
    })
}

fn apply_cadence_control(addr: SocketAddr, path: &str, body: &[u8]) -> Result<()> {
    let (code, response) = http_with_body(addr, "POST", path, body, Some("application/json"))?;
    anyhow::ensure!(code == 200, "{path} returned {code}: {response}");
    let id = json_str(&response, "command_id").context("control receipt has a command id")?;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (code, body) = http(addr, "GET", &format!("/api/control/status/{id}"))?;
        if code == 200
            && json_str(&body, "application_state").as_deref() == Some("applied")
            && json_str(&body, "journal_state").as_deref() == Some("durable")
        {
            return Ok(());
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "{path} never became durable: {body}"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn verify_cadence_replay(database: &std::path::Path, tick: u64) -> Result<()> {
    let reader = scriptbots_storage::StorageReader::open_finished(&database.to_string_lossy())?;
    let watermarks = reader.persistence_watermarks()?;
    let summary_ticks: Vec<_> = reader
        .summary_ticks()?
        .into_iter()
        .filter(|tick| *tick > 0)
        .collect();
    let digest_ticks: Vec<_> = reader
        .load_replay_events()?
        .into_iter()
        .filter(|entry| {
            entry.tick > 0
                && matches!(
                    entry.event.kind,
                    scriptbots_core::ReplayEventKind::WorldDigest { .. }
                )
        })
        .map(|entry| entry.tick)
        .collect();
    anyhow::ensure!(
        reader.max_tick()? == Some(tick),
        "shutdown advanced science"
    );
    reader.close()?;
    println!(
        "CADENCE_REPLAY: tick={tick}, summaries={summary_ticks:?}, digests={digest_ticks:?}, watermarks={watermarks:?}"
    );
    let replay = cadence_replay_command()
        .arg("--replay-db")
        .arg(database)
        .output()?;
    let parent = database
        .parent()
        .context("database has an artifact directory")?;
    std::fs::write(parent.join("replay.stdout"), &replay.stdout)?;
    std::fs::write(parent.join("replay.stderr"), &replay.stderr)?;
    anyhow::ensure!(
        replay.status.success()
            && String::from_utf8_lossy(&replay.stdout).contains("Replay matched"),
        "cadence-aligned run did not replay: {}\n{}\n{}",
        replay.status,
        String::from_utf8_lossy(&replay.stdout),
        String::from_utf8_lossy(&replay.stderr)
    );
    anyhow::ensure!(
        !digest_ticks.is_empty(),
        "replay needs observed digest anchors"
    );
    anyhow::ensure!(
        digest_ticks == summary_ticks,
        "each completed cadence batch needs one digest"
    );
    anyhow::ensure!(
        watermarks.admitted.is_some()
            && watermarks.admitted == watermarks.applied
            && watermarks.applied == watermarks.durable,
        "finished run watermarks disagree: {watermarks:?}"
    );
    Ok(())
}

/// Configuration and legacy control clients must preserve the real receipt and
/// a usable polling command on the same executable and server.
#[test]
#[serial]
fn real_process_configuration_cli_receipts_and_rejections() -> Result<()> {
    let run_dir = if let Some(root) = std::env::var_os("SCRIPTBOTS_TEST_ARTIFACT_ROOT") {
        std::fs::create_dir_all(&root)?;
        tempfile::Builder::new()
            .prefix("configuration-cli-")
            .tempdir_in(root)?
    } else {
        tempdir()?
    }
    .keep();
    println!("configuration CLI artifacts: {}", run_dir.display());
    let database = run_dir.join("configuration.sqlite");
    let mut child = cadence_replay_command()
        .args(["--mode", "server", "--storage", "file", "--brain", "mlp"])
        .args(["--threads", "1", "--checkpoint-interval", "0"])
        .env("SCRIPTBOTS_STORAGE_PATH", &database)
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .current_dir(&run_dir)
        .stdout(std::fs::File::create(run_dir.join("server.stdout"))?)
        .stderr(Stdio::piped())
        .spawn()?;
    let (addr, _, log) = match wait_for_control_addresses(&mut child, Duration::from_secs(90), None)
    {
        Ok(found) => found,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    };
    let mut guard = ChildGuard(Some(child));
    let base_url = format!("http://{addr}");
    let run_cli = |name: &str, arguments: &[&str]| -> Result<std::process::Output> {
        let output = Command::new(env!("CARGO_BIN_EXE_control_cli"))
            .args(["--base-url", &base_url])
            .args(arguments)
            .env_remove("SCRIPTBOTS_CONTROL_IDEMPOTENCY_KEY")
            .env("NO_COLOR", "1")
            .current_dir(&run_dir)
            .output()?;
        std::fs::write(run_dir.join(format!("{name}.stdout")), &output.stdout)?;
        std::fs::write(run_dir.join(format!("{name}.stderr")), &output.stderr)?;
        Ok(output)
    };
    let read_cli_receipt =
        |name: &str, arguments: &[&str]| -> Result<scriptbots_app::CommandStatusDto> {
            let output = run_cli(name, arguments)?;
            let stdout = String::from_utf8(output.stdout)?;
            anyhow::ensure!(
                output.status.success(),
                "the real {name} CLI failed: {}\n{stdout}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr),
            );
            let start = stdout.find('{').context("receipt JSON must be printed")?;
            let receipt = serde_json::Deserializer::from_str(&stdout[start..])
                .into_iter::<scriptbots_app::CommandStatusDto>()
                .next()
                .context("one receipt")??;
            let hint = format!(
                "'{}' --base-url '{base_url}' lookup-status '{}'",
                std::fs::canonicalize(env!("CARGO_BIN_EXE_control_cli"))?.display(),
                receipt.command_id,
            );
            anyhow::ensure!(
                stdout.contains(&hint),
                "missing usable polling hint: {stdout}"
            );
            anyhow::ensure!(
                !stdout.contains("Configuration patch applied")
                    && !stdout.contains("Applied preset")
                    && !stdout.contains("updated"),
                "a receipt cannot assert a future configuration: {stdout}"
            );
            Ok(receipt)
        };
    let result = (|| {
        apply_cadence_control(addr, "/api/control/pause", b"")?;
        let (_, before) = http(addr, "GET", "/api/config")?;
        std::fs::write(run_dir.join("configuration-before.json"), &before)?;
        let before: serde_json::Value = serde_json::from_str(&before)?;
        let mut command_ids = Vec::new();
        for (name, arguments, field, expected) in [
            (
                "set",
                vec!["set", "food_growth_rate", "0.001"],
                "food_growth_rate",
                serde_json::json!(0.001_f32),
            ),
            (
                "patch",
                vec!["patch", r#"{"closed":true}"#],
                "closed",
                serde_json::json!(true),
            ),
            (
                "preset",
                vec!["apply-preset", "arctic"],
                "food_max",
                serde_json::json!(
                    scriptbots_core::PresetKind::Arctic.patch()["food_max"]
                        .as_f64()
                        .context("Arctic declares food_max")? as f32
                ),
            ),
        ] {
            anyhow::ensure!(
                before["config"].get(field).is_some() && before["config"][field] != expected,
                "{name} must exercise a real configuration change"
            );
            let receipt = read_cli_receipt(name, &arguments)?;
            anyhow::ensure!(
                !receipt.command_id.is_empty()
                    && receipt.admission_sequence.is_some()
                    && !command_ids.contains(&receipt.command_id),
                "each configuration edit needs its own observed admission: {receipt:?}"
            );
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut lookup_attempt = 0;
            loop {
                let output = run_cli(
                    &format!("{name}-lookup-{lookup_attempt}"),
                    &["lookup-status", &receipt.command_id],
                )?;
                lookup_attempt += 1;
                anyhow::ensure!(output.status.success(), "lookup failed: {output:?}");
                let status: scriptbots_app::CommandStatusDto =
                    serde_json::from_slice(&output.stdout)?;
                anyhow::ensure!(
                    status.command_id == receipt.command_id
                        && status.admission_sequence == receipt.admission_sequence,
                    "lookup changed command identity: {status:?}"
                );
                if status.application_state == "applied" && status.journal_state == "durable" {
                    println!(
                        "CONFIGURATION_CLI: {name}, admission={receipt:?}, observed={status:?}"
                    );
                    break;
                }
                anyhow::ensure!(
                    Instant::now() < deadline,
                    "{name} never settled: {status:?}"
                );
                std::thread::sleep(Duration::from_millis(25));
            }
            let (code, after) = http(addr, "GET", "/api/config")?;
            std::fs::write(
                run_dir.join(format!("{name}-configuration-after.json")),
                &after,
            )?;
            let after: serde_json::Value = serde_json::from_str(&after)?;
            let observation = serde_json::json!({
                "operation":name, "http_code":code, "field":field,
                "expected":expected, "observed":after["config"][field],
                "before_tick":before["tick"], "after_tick":after["tick"],
                "http_matches":code == 200,
                "value_matches":after["config"][field] == expected,
                "tick_matches":after["tick"] == before["tick"]
            });
            std::fs::write(
                run_dir.join(format!("{name}-configuration-observation.json")),
                serde_json::to_vec_pretty(&observation)?,
            )?;
            println!("CONFIGURATION_READBACK: {observation}");
            anyhow::ensure!(
                code == 200
                    && after["config"][field] == expected
                    && after["tick"] == before["tick"],
                "{name} configuration readback differs: expected {field}={expected}, before {before}, actual {after}"
            );
            command_ids.push(receipt.command_id);
        }
        let (_, settled) = http(addr, "GET", "/api/config")?;
        let settled: serde_json::Value = serde_json::from_str(&settled)?;
        for (name, arguments, reason) in [
            (
                "invalid-set",
                vec!["set", "no_such_knob", "1"],
                "no_such_knob",
            ),
            (
                "invalid-patch",
                vec!["patch", r#"{"food_growth_rate":-1}"#],
                "food_growth_rate",
            ),
            (
                "invalid-preset",
                vec!["apply-preset", "no-such-preset"],
                "unknown preset",
            ),
        ] {
            let output = run_cli(name, &arguments)?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::ensure!(
                !output.status.success()
                    && output.stdout.is_empty()
                    && stderr.contains("400 Bad Request")
                    && stderr.contains(reason),
                "{name} must preserve the real HTTP refusal: {output:?}"
            );
            let (_, after) = http(addr, "GET", "/api/config")?;
            let after: serde_json::Value = serde_json::from_str(&after)?;
            anyhow::ensure!(
                after == settled,
                "{name} changed owner configuration: {after}"
            );
        }
        apply_cadence_control(addr, "/api/control/resume", b"")?;
        for (name, arguments) in [
            ("control-pause", vec!["pause"]),
            ("control-step", vec!["step", "1"]),
        ] {
            let (code, before) = http(addr, "GET", "/api/status")?;
            anyhow::ensure!(code == 200, "status before {name}: {code}: {before}");
            std::fs::write(run_dir.join(format!("{name}-before-status.json")), &before)?;
            let before: scriptbots_app::SimulationStatusDto = serde_json::from_str(&before)?;
            anyhow::ensure!(
                before.paused == (name == "control-step"),
                "{name} must exercise its actual running/paused precondition: {before:?}"
            );
            let receipt = read_cli_receipt(name, &arguments)?;
            anyhow::ensure!(
                !receipt.command_id.is_empty()
                    && receipt.admission_sequence.is_some()
                    && !command_ids.contains(&receipt.command_id),
                "each control needs a distinct observed admission: {receipt:?}"
            );
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut lookup_attempt = 0;
            loop {
                let output = run_cli(
                    &format!("{name}-lookup-{lookup_attempt}"),
                    &["lookup-status", &receipt.command_id],
                )?;
                lookup_attempt += 1;
                anyhow::ensure!(output.status.success(), "lookup failed: {output:?}");
                let status: scriptbots_app::CommandStatusDto =
                    serde_json::from_slice(&output.stdout)?;
                anyhow::ensure!(
                    status.command_id == receipt.command_id
                        && status.admission_sequence == receipt.admission_sequence,
                    "lookup changed control identity: {status:?}"
                );
                if status.application_state == "applied" && status.journal_state == "durable" {
                    println!("CONTROL_CLI: {name}, admission={receipt:?}, observed={status:?}");
                    break;
                }
                anyhow::ensure!(
                    Instant::now() < deadline,
                    "{name} never settled: {status:?}"
                );
                std::thread::sleep(Duration::from_millis(25));
            }
            let (code, after) = http(addr, "GET", "/api/status")?;
            anyhow::ensure!(code == 200, "status after {name}: {code}: {after}");
            std::fs::write(run_dir.join(format!("{name}-after-status.json")), &after)?;
            let after: scriptbots_app::SimulationStatusDto = serde_json::from_str(&after)?;
            anyhow::ensure!(
                after.paused
                    && after.last_applied_command.as_deref() == Some(receipt.command_id.as_str()),
                "{name} readback does not identify the applied control: {after:?}"
            );
            if name == "control-step" {
                anyhow::ensure!(
                    Some(after.tick) == before.tick.checked_add(1),
                    "one CLI step must advance exactly one paused tick: {before:?} -> {after:?}"
                );
            }
            command_ids.push(receipt.command_id);
        }
        let (code, shutdown) = http(addr, "POST", "/api/control/shutdown")?;
        anyhow::ensure!(code == 200, "shutdown returned {code}: {shutdown}");
        let child = guard.0.as_mut().context("owned server child")?;
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::ensure!(status.success(), "server shutdown failed: {status}");
                break;
            }
            anyhow::ensure!(Instant::now() < deadline, "server did not shut down");
            std::thread::sleep(Duration::from_millis(25));
        }
        println!("CLI: distinct durable command identities: {command_ids:?}");
        Ok(())
    })();
    std::fs::write(
        run_dir.join("server.stderr"),
        log.lock().unwrap().join("\n"),
    )?;
    result
}

/// A sealed cadence batch must already contain the digest that shutdown cannot append.
#[test]
#[serial]
fn real_process_cadence_aligned_shutdown_replays_non_vacuously() -> Result<()> {
    let run_dir = tempdir()?.keep();
    println!("cadence replay artifacts: {}", run_dir.display());
    let database = run_dir.join("cadence.sqlite");
    let mut child = cadence_replay_command()
        .args(["--mode", "server", "--storage", "file"])
        .args(["--checkpoint-interval", "0"])
        .env("SCRIPTBOTS_STORAGE_PATH", &database)
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .current_dir(&run_dir)
        .stdout(std::fs::File::create(run_dir.join("server.stdout"))?)
        .stderr(Stdio::piped())
        .spawn()?;
    let (addr, _, log) = match wait_for_control_addresses(&mut child, Duration::from_secs(90), None)
    {
        Ok(found) => found,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    };
    let mut guard = ChildGuard(Some(child));
    let result = (|| {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let (code, body) = http(addr, "GET", "/api/status")?;
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if code == 200 && status["tick"].as_u64().is_some_and(|tick| tick > 0) {
                break;
            }
            anyhow::ensure!(
                Instant::now() < deadline,
                "automatic science never advanced: {body}"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        apply_cadence_control(addr, "/api/control/pause", b"")?;
        let (_, paused) = http(addr, "GET", "/api/status")?;
        let paused: serde_json::Value = serde_json::from_str(&paused)?;
        let before = paused["tick"].as_u64().context("paused tick")?;
        apply_cadence_control(addr, "/api/control/step", br#"{"count":1}"#)?;
        let (_, stepped) = http(addr, "GET", "/api/status")?;
        let stepped: serde_json::Value = serde_json::from_str(&stepped)?;
        let tick = stepped["tick"].as_u64().context("completed step tick")?;
        anyhow::ensure!(
            tick == before + 1 && stepped["paused"] == true,
            "single step: {stepped}"
        );
        let (code, body) = http(addr, "POST", "/api/control/shutdown")?;
        anyhow::ensure!(code == 200, "shutdown returned {code}: {body}");
        let child = guard.0.as_mut().context("owned server child")?;
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(exit) = child.try_wait()? {
                anyhow::ensure!(exit.success(), "ordered shutdown failed: {exit}");
                break;
            }
            anyhow::ensure!(
                Instant::now() < deadline,
                "ordered shutdown exceeded 15 seconds"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        verify_cadence_replay(&database, tick)
    })();
    let lines = log
        .lock()
        .map_err(|_| anyhow!("server log poisoned"))?
        .join("\n");
    std::fs::write(run_dir.join("server.stderr"), lines)?;
    result
}

/// Real filesystem partial-write retention through the shipped REST server (bd-2z0.16).
#[cfg(target_os = "linux")]
#[test]
#[serial]
fn real_process_partial_checkpoint_write_remains_charged_and_unpublished() -> Result<()> {
    let run_dir = tempdir()?.keep();
    let artifacts_dir = run_dir.join("artifacts");
    // The kernel writes the first 64 bytes and then returns EFBIG. Ignore SIGXFSZ
    // in this child only, so the real API can observe and report the write error.
    // Pipes remain unlimited, and the parent retains both child streams.
    let mut child = Command::new("prlimit")
        .args([
            "--fsize=64:64",
            "--",
            "bash",
            "-c",
            "trap '' XFSZ; exec \"$@\"",
            "checkpoint-write-probe",
        ])
        .arg(binary())
        .args(["--mode", "server", "--storage", "memory"])
        .args(["--checkpoint-interval", "0", "--checkpoint-max-count", "1"])
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_ARTIFACTS_DIR", &artifacts_dir)
        .env("RUST_LOG", "warn,scriptbots_app=info")
        .current_dir(&run_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn actual server under the kernel file-size limit")?;
    let (rest_addr, _, server_log) =
        match wait_for_control_addresses(&mut child, Duration::from_secs(90), None) {
            Ok(found) => found,
            Err(error) => {
                let _ = child.kill();
                let output = child.wait_with_output()?;
                std::fs::write(run_dir.join("stdout.log"), output.stdout)?;
                std::fs::write(run_dir.join("startup-error.txt"), error.to_string())?;
                return Err(error);
            }
        };
    let mut guard = ChildGuard(Some(child));
    let outcome: Result<()> = (|| {
        let request = br#"{"idempotency_key":"partial-write"}"#;
        let (code, body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/checkpoints",
            request,
            Some("application/json"),
        )?;
        assert_eq!(code, 503, "actual write failure: {body}");
        assert!(
            body.contains("retained partial/unconfirmed file data"),
            "{body}"
        );
        let files = std::fs::read_dir(&artifacts_dir)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(files.len(), 1);
        let partial = std::fs::read(&files[0])?;
        assert_eq!(partial.len(), 64, "observe an actual partial write");
        let (list_code, list_body) = http(rest_addr, "GET", "/api/v1/checkpoints")?;
        assert_eq!(list_code, 200);
        let list: serde_json::Value = serde_json::from_str(&list_body)?;
        assert_eq!(list["total"].as_u64(), Some(0));
        assert_eq!(list["retention"]["file_count"].as_u64(), Some(1));
        assert_eq!(list["retention"]["file_bytes"].as_u64(), Some(64));
        assert_eq!(list["retention"]["request_entries"].as_u64(), Some(1));
        assert_eq!(list["retention"]["pending_entries"].as_u64(), Some(1));
        assert_eq!(list["retention"]["sql_count"].as_u64(), Some(0));
        for _ in 0..2 {
            let (retry_code, retry_body) = http_with_body(
                rest_addr,
                "POST",
                "/api/v1/checkpoints",
                request,
                Some("application/json"),
            )?;
            assert_eq!(
                retry_code, 503,
                "partial evidence must not be overwritten: {retry_body}"
            );
            assert!(
                retry_body.contains("incomplete or changed retained file data"),
                "{retry_body}"
            );
            assert_eq!(std::fs::read(&files[0])?, partial);
        }
        let (quota_code, quota_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/checkpoints",
            b"{}",
            Some("application/json"),
        )?;
        assert_eq!(
            quota_code, 507,
            "partial file consumes retention: {quota_body}"
        );
        let (status_code, _) = http(rest_addr, "GET", "/api/status")?;
        assert_eq!(
            status_code, 200,
            "control reads survive the filesystem error"
        );
        std::fs::write(
            run_dir.join("partial-write-proof.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": "scriptbots.partial-checkpoint-write.v1", "request": "partial-write",
                "first_status": code, "first_body": body, "list": list,
                "retained_path": files[0], "actual_bytes": partial.len(),
                "blake3": blake3::hash(&partial).to_hex().to_string(), "quota_status": quota_code,
            }))?,
        )?;
        let (shutdown_code, shutdown_body) = http(rest_addr, "POST", "/api/control/shutdown")?;
        assert_eq!(
            shutdown_code, 200,
            "shutdown after partial write: {shutdown_body}"
        );
        let process = guard.0.as_mut().expect("owned process");
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(exit) = process.try_wait()? {
                assert!(
                    exit.success(),
                    "graceful shutdown after partial write: {exit}"
                );
                break;
            }
            if Instant::now() >= deadline {
                bail!("partial-write server did not shut down within the existing 15-second bound");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Ok(())
    })();
    let mut process = guard.0.take().expect("owned process");
    if process.try_wait()?.is_none() {
        process.kill()?;
    }
    process.wait()?;
    let mut stdout = String::new();
    process
        .stdout
        .take()
        .expect("captured stdout")
        .read_to_string(&mut stdout)?;
    std::fs::write(run_dir.join("stdout.log"), stdout)?;
    std::fs::write(
        run_dir.join("stderr.log"),
        server_log
            .lock()
            .map_err(|_| anyhow!("server log poisoned"))?
            .join("\n"),
    )?;
    println!("PARTIAL_WRITE_PROOF_DIR: {}", run_dir.display());
    outcome
}

/// THE REAL-PROCESS CONTROL-PLANE ACCEPTANCE PROBE (bd-6mus, bd-0n87).
///
/// Asserts wire-level contracts against the real SHIPPED BINARY:
///  1. `--mode server --storage memory` boots and binds OS-assigned REST and MCP ports.
///  2. GET /api-docs/openapi.json exposes >=29 paths; GET /api/knobs >=100 entries;
///     GET /api/status returns live tick/founding population.
///  3. POST /api/control/pause reaches `applied` and freezes ticks (f2 == f1).
///  4. POST /api/control/step {count:1} reaches `applied`, advances tick by exactly +1,
///     and leaves the world paused.
///  5. POST /api/control/resume reaches `applied` and unfreezes ticks.
///  6. Negative paths: malformed step body -> 400; unknown command status -> 404.
///  7. GET /api/screenshot/ascii refuses with 409 in unpresented server mode.
///  8. FastMCP HTTP endpoint: GET /health -> 200; POST /mcp initialize -> 200 with negotiated
///     protocolVersion; POST /mcp notifications/initialized -> 202; POST /mcp tools/list -> 200
///     with all 13 tools; POST /mcp tools/call get_status -> 200 with live tick;
///     POST /mcp tools/call unknown -> JSON-RPC error.
///  9. Process lifecycle: process remains alive throughout, then shuts down in owner order.
#[test]
#[serial]
fn real_process_server_mode_applies_commands_and_refuses_an_unpresented_screenshot() -> Result<()> {
    let run_dir = tempdir()?.keep();
    let artifacts_dir = run_dir.join("artifacts");

    let mut child = Command::new(binary())
        .args(["--mode", "server", "--storage", "memory"])
        .args(["--checkpoint-interval", "1", "--checkpoint-max-count", "0"])
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        // Port 0: the OS assigns and the process announces what it bound.
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES", "lab.example:8080")
        .env("SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS", "https://lab.example")
        .env("SCRIPTBOTS_ARTIFACTS_DIR", &artifacts_dir)
        // Narrow the filter deliberately: at bare `info` the fsqlite statement-reuse
        // telemetry emits thousands of lines and the listener announcement is
        // drowned in them, which is how the first run of this test timed out.
        .env("RUST_LOG", "warn,scriptbots_app=info")
        .current_dir(&run_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn the shipped binary")?;

    let (rest_addr, mcp_addr, server_log) =
        match wait_for_control_addresses(&mut child, Duration::from_secs(90), None) {
            Ok(found) => found,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };
    let mut guard = ChildGuard(Some(child));

    let outcome: Result<()> = (|| {
        // (1) REST /api/status is reachable and reports live world state.
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut status_val: serde_json::Value = serde_json::Value::Null;
        let mut status_code = 0;
        while Instant::now() < deadline {
            if let Ok((code, body)) = http(rest_addr, "GET", "/api/status") {
                status_code = code;
                if code == 200
                    && let Ok(v) = serde_json::from_str(&body)
                {
                    status_val = v;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            status_code, 200,
            "the shipped binary must serve /api/status in --mode server, got {status_code}"
        );
        assert!(
            status_val["agent_count"].as_u64().unwrap_or(0) >= 1,
            "world must report a live founding population; got: {status_val:?}"
        );

        // (2) REST metadata reads: OpenAPI and Knobs
        let (open_code, open_body) = http(rest_addr, "GET", "/api-docs/openapi.json")?;
        assert_eq!(open_code, 200, "openapi endpoint must return 200");
        let open_json: serde_json::Value = serde_json::from_str(&open_body)?;
        let paths_count = open_json["paths"].as_object().map_or(0, |p| p.len());
        assert!(
            paths_count >= 29,
            "openapi must publish >= 29 paths, found {paths_count}"
        );

        let (knobs_code, knobs_body) = http(rest_addr, "GET", "/api/knobs")?;
        assert_eq!(knobs_code, 200, "knobs endpoint must return 200");
        let knobs_json: serde_json::Value = serde_json::from_str(&knobs_body)?;
        let knobs_count = knobs_json.as_array().map_or(0, |a| a.len());
        assert!(
            knobs_count >= 100,
            "knobs roster must publish >= 100 knobs, found {knobs_count}"
        );

        // The configured periodic producer captures through a host-owned persistence
        // flush before its zero retention budget refuses the record. Observe its
        // disable event before taking the policy baseline so that a legitimate
        // background flush cannot be mistaken for a rejected HTTP command.
        let capture_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let disabled = server_log
                .lock()
                .expect("actual periodic producer logs")
                .iter()
                .any(|line| {
                    line.contains("interval checkpoint retention exhausted")
                        && line.contains("optional_capture_disabled")
                });
            if disabled {
                break;
            }
            assert!(
                Instant::now() < capture_deadline,
                "periodic producer must observe quota refusal before the policy baseline"
            );
            std::thread::sleep(Duration::from_millis(25));
        }

        // (3) Two-axis playback semantics: Pause
        let (pause_code, pause_body) = http(rest_addr, "POST", "/api/control/pause")?;
        assert_eq!(
            pause_code, 200,
            "pause must be accepted, got {pause_code}: {pause_body}"
        );
        let pause_id = json_str(&pause_body, "command_id")
            .ok_or_else(|| anyhow!("pause response carried no command_id: {pause_body}"))?;

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut pause_app_state = String::new();
        let mut journal_state = String::new();
        let mut receipt_body = String::new();
        while Instant::now() < deadline {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{pause_id}"))?;
            if code == 200 {
                receipt_body = body.clone();
                pause_app_state = json_str(&body, "application_state").unwrap_or_default();
                journal_state = json_str(&body, "journal_state").unwrap_or_default();
                if pause_app_state == "applied" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(
            pause_app_state, "applied",
            "the pause command must reach the WORLD, not merely the queue; receipt: {receipt_body}"
        );
        assert!(
            !journal_state.is_empty(),
            "the receipt must report a journal state, even if it is not_required: {receipt_body}"
        );

        // Verify ticks are frozen
        std::thread::sleep(Duration::from_millis(150));
        let (_, b1) = http(rest_addr, "GET", "/api/status")?;
        let f1: serde_json::Value = serde_json::from_str(&b1)?;
        let tick1 = f1["tick"].as_u64().expect("tick u64");
        std::thread::sleep(Duration::from_millis(150));
        let (_, b2) = http(rest_addr, "GET", "/api/status")?;
        let f2: serde_json::Value = serde_json::from_str(&b2)?;
        let tick2 = f2["tick"].as_u64().expect("tick u64");
        assert_eq!(
            tick2, tick1,
            "pause must freeze world ticks; got {tick1} then {tick2}"
        );

        // Both actual listeners enforce request targeting before command/body admission.
        {
            let logs = server_log.lock().expect("actual listener policy logs");
            for listener in [rest_addr, mcp_addr] {
                assert!(
                    logs.iter().any(|line| {
                        line.contains("Resolved control HTTP request targeting policy")
                            && line.contains(&listener.to_string())
                            && line.contains("lab.example:8080")
                            && line.contains("https://lab.example")
                    }),
                    "missing resolved policy log for actual listener {listener}"
                );
            }
        }
        let authority = rest_addr.to_string();
        let own_origin = format!("http://{authority}");
        let (_, before_checkpoints) = http(rest_addr, "GET", "/api/v1/checkpoints")?;
        let (_, before_artifacts) = http(rest_addr, "GET", "/api/v1/artifacts")?;
        let (_, before_experiments) = http(rest_addr, "GET", "/api/v1/experiments")?;
        assert_eq!(std::fs::read_dir(&artifacts_dir)?.count(), 0);
        let rejected_headers = [
            vec![("Host", "foreign.example:8080")],
            vec![("Host", "127.0.0.1:1")],
            vec![
                ("Host", authority.as_str()),
                ("Origin", "https://foreign.example"),
            ],
            vec![("Host", authority.as_str()), ("Origin", "null")],
            vec![
                ("Host", authority.as_str()),
                ("Origin", own_origin.as_str()),
                ("Origin", "https://foreign.example"),
            ],
            vec![
                ("Host", authority.as_str()),
                ("X-Forwarded-Host", authority.as_str()),
            ],
        ];
        for headers in &rejected_headers {
            for (path, payload) in [
                ("/api/control/step", br#"{"count":1}"#.as_slice()),
                ("/api/v1/checkpoints", b"{}".as_slice()),
                ("/api/v1/experiments", br#"{"variants":[{"variant_id":"mlp","brain_family":"mlp"}],"seeds":[1],"ticks_per_run":5}"#.as_slice()),
            ] {
                let (code, body) = http_with_headers(
                    rest_addr,
                    "POST",
                    path,
                    payload,
                    Some("application/json"),
                    headers,
                )?;
                assert_eq!(code, 403, "rejected {path}: {body}");
                println!("HTTP_POLICY_REJECTION: {}", serde_json::json!({
                    "listener": rest_addr, "method": "POST", "path": path,
                    "headers": headers, "status": code,
                }));
            }
        }
        let (code, body) = http_with_headers(
            rest_addr,
            "GET",
            "http://foreign.example/api/status",
            &[],
            None,
            &[("Host", &authority)],
        )?;
        assert_eq!(code, 403, "absolute-form foreign target: {body}");
        for headers in [
            vec![],
            vec![("Host", "not a valid authority")],
            vec![("Host", authority.as_str()), ("Host", authority.as_str())],
        ] {
            let (code, body) = http_with_headers(
                rest_addr,
                "POST",
                "/api/control/step",
                br#"{"count":1}"#,
                Some("application/json"),
                &headers,
            )?;
            assert!(matches!(code, 400 | 403), "invalid Host: {code} {body}");
        }
        let (code, body) = http_with_headers(
            rest_addr,
            "GET",
            "/api/ws/stream",
            &[],
            None,
            &[
                ("Host", &authority),
                ("Origin", "https://foreign.example"),
                ("Upgrade", "websocket"),
                ("Sec-WebSocket-Version", "13"),
                ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
            ],
        )?;
        assert_eq!(code, 403, "WebSocket foreign origin: {body}");
        let (code, response_headers, body) = http_with_response_headers(
            rest_addr,
            "OPTIONS",
            "/api/control/step",
            &[],
            None,
            &[
                ("Host", &authority),
                ("Origin", &own_origin),
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Headers", "content-type"),
            ],
        )?;
        assert_eq!(code, 204, "accepted browser preflight: {body}");
        assert!(
            response_headers
                .to_ascii_lowercase()
                .contains(&format!("access-control-allow-origin: {own_origin}"))
        );
        for headers in [
            vec![("Access-Control-Request-Method", "DELETE")],
            vec![
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Method", "GET"),
            ],
            vec![
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Headers", "x-unconfigured"),
            ],
            vec![
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Headers", "content-type"),
                ("Access-Control-Request-Headers", "accept"),
            ],
        ] {
            let mut request_headers = vec![
                ("Host", authority.as_str()),
                ("Origin", own_origin.as_str()),
            ];
            request_headers.extend(headers);
            let (code, body) = http_with_headers(
                rest_addr,
                "OPTIONS",
                "/api/control/step",
                &[],
                None,
                &request_headers,
            )?;
            assert_eq!(code, 403, "unsupported preflight: {body}");
        }
        for (key, before) in [
            ("checkpoints", before_checkpoints),
            ("artifacts", before_artifacts),
            ("experiments", before_experiments),
        ] {
            let (_, after) = http(rest_addr, "GET", &format!("/api/v1/{key}"))?;
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&before)?,
                serde_json::from_str::<serde_json::Value>(&after)?,
                "rejected requests changed {key}"
            );
        }
        let (_, after_status) = http(rest_addr, "GET", "/api/status")?;
        let after_status: serde_json::Value = serde_json::from_str(&after_status)?;
        assert_eq!(std::fs::read_dir(&artifacts_dir)?.count(), 0);
        for field in [
            "tick",
            "agent_count",
            "config_revision",
            "last_applied_command",
            "command_queue_depth",
        ] {
            assert_eq!(
                after_status.get(field).expect("observed status field"),
                f2.get(field).expect("observed original status field"),
                "rejected requests changed {field}"
            );
        }
        for (listener, path) in [(rest_addr, "/api/status"), (mcp_addr, "/health")] {
            let authority = listener.to_string();
            for origin in [None, Some("https://lab.example")] {
                let mut headers = vec![("Host", authority.as_str())];
                if let Some(origin) = origin {
                    headers.push(("Origin", origin));
                }
                let (code, body) = http_with_headers(listener, "GET", path, &[], None, &headers)?;
                assert_eq!(code, 200, "accepted configured client: {body}");
            }
            let (code, body) = http_with_headers(
                listener,
                "GET",
                path,
                &[],
                None,
                &[("Host", "lab.example:8080")],
            )?;
            assert_eq!(code, 200, "accepted advertised authority: {body}");
        }
        let mcp_authority = mcp_addr.to_string();
        for headers in [
            vec![("Host", "foreign.example:8080")],
            vec![
                ("Host", mcp_authority.as_str()),
                ("Origin", "https://foreign.example"),
            ],
        ] {
            let (code, body) = http_with_headers(
                mcp_addr,
                "POST",
                "/mcp",
                b"not JSON",
                Some("application/json"),
                &headers,
            )?;
            assert_eq!(
                code, 403,
                "MCP policy must run before JSON decoding: {body}"
            );
        }

        // (4) Single step: exactly one tick, remains paused
        let (step_code, step_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/control/step",
            b"{\"count\":1}",
            Some("application/json"),
        )?;
        assert_eq!(step_code, 200, "step must be accepted: {step_body}");
        let pause_receipt: serde_json::Value = serde_json::from_str(&receipt_body)?;
        let step_receipt: serde_json::Value = serde_json::from_str(&step_body)?;
        let pause_sequence = pause_receipt["admission_sequence"]
            .as_u64()
            .expect("observed pause admission");
        let step_sequence = step_receipt["admission_sequence"]
            .as_u64()
            .expect("observed step admission");
        assert_eq!(
            step_sequence,
            pause_sequence + 1,
            "rejected requests must admit zero owner commands"
        );
        println!(
            "HTTP_POLICY_STATE: {}",
            serde_json::json!({
                "rest_listener": rest_addr, "mcp_listener": mcp_addr,
                "advertised_authority": "lab.example:8080",
                "configured_origin": "https://lab.example",
                "before": f2, "after": after_status,
                "pause_admission": pause_sequence, "next_admission": step_sequence,
                "artifact_directory_entries": std::fs::read_dir(&artifacts_dir)?.count(),
            })
        );
        let step_id = json_str(&step_body, "command_id")
            .ok_or_else(|| anyhow!("step response carried no command_id: {step_body}"))?;

        let step_deadline = Instant::now() + Duration::from_secs(30);
        let mut step_app_state = String::new();
        while Instant::now() < step_deadline {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{step_id}"))?;
            if code == 200 {
                step_app_state = json_str(&body, "application_state").unwrap_or_default();
                if step_app_state == "applied" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(
            step_app_state, "applied",
            "step command must reach applied state"
        );

        let (_, b_step) = http(rest_addr, "GET", "/api/status")?;
        let v_step: serde_json::Value = serde_json::from_str(&b_step)?;
        let tick_step = v_step["tick"].as_u64().expect("tick u64");
        assert_eq!(
            tick_step,
            tick2 + 1,
            "step count 1 must advance tick by exactly 1"
        );

        std::thread::sleep(Duration::from_millis(150));
        let (_, b_step2) = http(rest_addr, "GET", "/api/status")?;
        let v_step2: serde_json::Value = serde_json::from_str(&b_step2)?;
        let tick_step2 = v_step2["tick"].as_u64().expect("tick u64");
        assert_eq!(tick_step2, tick_step, "stepped world must remain paused");

        // (5) Resume: unfreezes the world
        let (resume_code, resume_body) = http(rest_addr, "POST", "/api/control/resume")?;
        assert_eq!(resume_code, 200, "resume must be accepted: {resume_body}");
        let resume_id = json_str(&resume_body, "command_id")
            .ok_or_else(|| anyhow!("resume response carried no command_id: {resume_body}"))?;

        let res_deadline = Instant::now() + Duration::from_secs(30);
        let mut res_app_state = String::new();
        while Instant::now() < res_deadline {
            let (code, body) = http(
                rest_addr,
                "GET",
                &format!("/api/control/status/{resume_id}"),
            )?;
            if code == 200 {
                res_app_state = json_str(&body, "application_state").unwrap_or_default();
                if res_app_state == "applied" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(
            res_app_state, "applied",
            "resume command must reach applied state"
        );

        let advance_deadline = Instant::now() + Duration::from_secs(30);
        let mut advanced = false;
        while Instant::now() < advance_deadline {
            if let Ok((code, body)) = http(rest_addr, "GET", "/api/status")
                && code == 200
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(&body)
                && let Some(t) = v["tick"].as_u64()
                && t > tick_step
            {
                advanced = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            advanced,
            "resume must unfreeze world ticks past {tick_step}"
        );

        // (6) Negative paths: malformed payload/identifier and a valid unknown ID.
        let (bad_step_code, _) = http_with_body(
            rest_addr,
            "POST",
            "/api/control/step",
            b"not-json",
            Some("application/json"),
        )?;
        assert_eq!(bad_step_code, 400, "malformed step payload must return 400");

        let (malformed_id_code, _) =
            http(rest_addr, "GET", "/api/control/status/no-such-command-xyz")?;
        assert_eq!(
            malformed_id_code, 400,
            "malformed command ID must return 400"
        );
        let unknown_id = scriptbots_runtime::CommandId::new(u128::MAX);
        let (not_found_code, _) = http(
            rest_addr,
            "GET",
            &format!("/api/control/status/{unknown_id}"),
        )?;
        assert_eq!(
            not_found_code, 404,
            "unknown command status must return 404"
        );

        // (7) Terminal unpresented screenshot refusal
        let (shot_code, shot_body) = http(rest_addr, "GET", "/api/screenshot/ascii")?;
        assert_eq!(
            shot_code, 409,
            "--mode server presents no terminal frame, so the endpoint must refuse \
         rather than substitute a re-rasterized world map; got {shot_code}: {shot_body}"
        );
        assert!(
            shot_body.contains("no terminal frame has been presented"),
            "the refusal must explain itself: {shot_body}"
        );
        assert!(
            shot_body.contains("re-rasterized"),
            "and must name what it is deliberately not doing, so the fallback is not \
         restored as a convenience: {shot_body}"
        );

        // (7b) REST map generation and application
        let gen_payload = br#"{"width":120,"height":60,"cell_size":50,"seed":42}"#;
        let (gen_code, gen_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/map/generate",
            gen_payload,
            Some("application/json"),
        )?;
        assert_eq!(gen_code, 200, "REST map generate must succeed: {gen_body}");
        let gen_json: serde_json::Value = serde_json::from_str(&gen_body)?;
        assert_eq!(gen_json["terrain"]["width"], 120);
        assert_eq!(gen_json["terrain"]["height"], 60);

        let apply_req = serde_json::json!({ "artifact": gen_json });
        let apply_payload = serde_json::to_vec(&apply_req)?;
        let (apply_code, apply_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/map/apply",
            &apply_payload,
            Some("application/json"),
        )?;
        assert_eq!(apply_code, 200, "REST map apply must succeed: {apply_body}");
        let apply_id = json_str(&apply_body, "command_id")
            .ok_or_else(|| anyhow!("map apply carried no command_id: {apply_body}"))?;

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut map_apply_state = String::new();
        while Instant::now() < deadline {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{apply_id}"))?;
            if code == 200 {
                map_apply_state = json_str(&body, "application_state").unwrap_or_default();
                let journal_state = json_str(&body, "journal_state").unwrap_or_default();
                if map_apply_state == "applied" && journal_state != "pending" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(
            map_apply_state, "applied",
            "map apply must reach applied state"
        );

        // Negative REST control: mismatched dimensions
        let bad_gen_payload = br#"{"width":130,"height":60,"cell_size":50,"seed":42}"#;
        let (_, bad_gen_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/map/generate",
            bad_gen_payload,
            Some("application/json"),
        )?;
        let bad_gen_json: serde_json::Value = serde_json::from_str(&bad_gen_body)?;
        let bad_apply_req = serde_json::json!({ "artifact": bad_gen_json });
        let bad_apply_payload = serde_json::to_vec(&bad_apply_req)?;
        let mut bad_apply_code = 0;
        let mut bad_apply_body = String::new();
        let retry_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < retry_deadline {
            let (code, body) = http_with_body(
                rest_addr,
                "POST",
                "/api/v1/map/apply",
                &bad_apply_payload,
                Some("application/json"),
            )?;
            bad_apply_code = code;
            bad_apply_body = body;
            if bad_apply_code == 200 {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(
            bad_apply_code, 200,
            "bad map apply command must be enqueued: {bad_apply_body}"
        );
        let bad_apply_id = json_str(&bad_apply_body, "command_id")
            .ok_or_else(|| anyhow!("bad map apply carried no command_id: {bad_apply_body}"))?;

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut bad_map_apply_state = String::new();
        while Instant::now() < deadline {
            let (code, body) = http(
                rest_addr,
                "GET",
                &format!("/api/control/status/{bad_apply_id}"),
            )?;
            if code == 200 {
                bad_map_apply_state = json_str(&body, "application_state").unwrap_or_default();
                if bad_map_apply_state == "failed" || bad_map_apply_state == "rejected" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            bad_map_apply_state == "failed" || bad_map_apply_state == "rejected",
            "mismatched map apply must reach failed or rejected state, got: {bad_map_apply_state}"
        );

        // (8) FastMCP HTTP protocol verification
        let (health_code, health_body) = http(mcp_addr, "GET", "/health")?;
        assert_eq!(health_code, 200, "MCP /health must return 200");
        assert!(
            health_body.contains("healthy"),
            "MCP /health body: {health_body}"
        );

        // MCP initialize (protocolVersion 2024-11-05)
        let init_payload = br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"e2e-control-plane","version":"0"}}}"#;
        let (init_code, init_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            init_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            init_code, 200,
            "MCP initialize must return 200: {init_body}"
        );
        let init_json: serde_json::Value = serde_json::from_str(&init_body)?;
        assert_eq!(
            init_json["result"]["protocolVersion"], "2024-11-05",
            "MCP must negotiate protocolVersion: {init_body}"
        );

        // MCP 2024-11-05 lifecycle, Version Negotiation: an unsupported requested version
        // receives a server-supported alternative, not an echo of the unsupported value.
        // https://modelcontextprotocol.io/specification/2024-11-05/basic/lifecycle
        let future_version_payload = br#"{"jsonrpc":"2.0","id":99,"method":"initialize","params":{"protocolVersion":"2099-01-01","capabilities":{},"clientInfo":{"name":"e2e-control-plane","version":"0"}}}"#;
        let (future_version_code, future_version_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            future_version_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            future_version_code, 200,
            "MCP version negotiation must return a response: {future_version_body}"
        );
        let future_version: serde_json::Value = serde_json::from_str(&future_version_body)?;
        assert_eq!(future_version["id"], 99);
        assert!(future_version.get("error").is_none());
        assert_eq!(
            future_version["result"]["protocolVersion"], "2024-11-05",
            "MCP must choose its supported version: {future_version_body}"
        );

        // A malformed version TYPE is invalid initialize input, regardless of negotiation.
        let invalid_version_payload = br#"{"jsonrpc":"2.0","id":100,"method":"initialize","params":{"protocolVersion":42,"capabilities":{},"clientInfo":{"name":"e2e-control-plane","version":"0"}}}"#;
        let (invalid_version_code, invalid_version_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            invalid_version_payload,
            Some("application/json"),
        )?;
        assert_eq!(invalid_version_code, 200);
        let invalid_version: serde_json::Value = serde_json::from_str(&invalid_version_body)?;
        assert_eq!(invalid_version["id"], 100);
        assert!(invalid_version.get("result").is_none());
        assert_eq!(
            invalid_version["error"]["code"], -32602,
            "MCP malformed initialize parameters must be rejected: {invalid_version_body}"
        );
        assert!(
            !invalid_version["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .is_empty(),
            "MCP malformed-input refusal must include a diagnostic: {invalid_version_body}"
        );

        // MCP notifications/initialized
        let notify_payload = br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let (notify_code, _) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            notify_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            notify_code, 202,
            "MCP notifications/initialized must return 202"
        );

        // MCP tools/list
        let list_payload = br#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
        let (list_code, list_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            list_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            list_code, 200,
            "MCP tools/list must return 200: {list_body}"
        );
        let list_json: serde_json::Value = serde_json::from_str(&list_body)?;
        let tools = list_json["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert_eq!(tools.len(), 35, "MCP tools/list must return all 35 tools");

        // MCP tools/call get_status
        let status_payload = br#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}"#;
        let (status_call_code, status_call_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            status_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            status_call_code, 200,
            "MCP tools/call get_status must return 200: {status_call_body}"
        );
        assert!(
            status_call_body.contains("tick"),
            "MCP get_status must report tick: {status_call_body}"
        );

        // MCP map_generate
        let map_gen_payload = br#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"map_generate","arguments":{"width":120,"height":60,"cell_size":50,"seed":42}}}"#;
        let (mcp_gen_code, mcp_gen_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            map_gen_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            mcp_gen_code, 200,
            "MCP map_generate must return 200: {mcp_gen_body}"
        );
        let mcp_gen_json: serde_json::Value = serde_json::from_str(&mcp_gen_body)?;
        let artifact_text = mcp_gen_json["result"]["content"][0]["text"]
            .as_str()
            .expect("artifact text");
        let artifact_val: serde_json::Value = serde_json::from_str(artifact_text)?;
        assert_eq!(artifact_val["terrain"]["width"], 120);
        assert_eq!(artifact_val["terrain"]["height"], 60);

        // MCP map_apply via generated file path (large maps use file path / hex postcard to respect JSON-RPC node limits)
        let map_file = run_dir.join("mcp_generated_map.json");
        std::fs::write(&map_file, artifact_text.as_bytes())?;
        let mcp_apply_req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "map_apply",
                "arguments": {
                    "artifact": map_file.to_string_lossy()
                }
            }
        });
        let mcp_apply_payload = serde_json::to_vec(&mcp_apply_req)?;
        let (mcp_apply_code, mcp_apply_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &mcp_apply_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            mcp_apply_code, 200,
            "MCP map_apply must return 200: {mcp_apply_body}"
        );
        let mcp_apply_json: serde_json::Value = serde_json::from_str(&mcp_apply_body)?;
        let status_text = mcp_apply_json["result"]["content"][0]["text"]
            .as_str()
            .ok_or_else(|| anyhow!("status text missing in mcp_apply_body: {mcp_apply_body}"))?;
        let status_obj: serde_json::Value = serde_json::from_str(status_text)?;
        let mcp_cmd_id = status_obj["command_id"].as_str().expect("command_id");

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut mcp_apply_state = String::new();
        while Instant::now() < deadline {
            let (code, body) = http(
                rest_addr,
                "GET",
                &format!("/api/control/status/{mcp_cmd_id}"),
            )?;
            if code == 200 {
                mcp_apply_state = json_str(&body, "application_state").unwrap_or_default();
                if mcp_apply_state == "applied" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(
            mcp_apply_state, "applied",
            "MCP map_apply command must reach applied state"
        );

        // MCP tools/call unknown tool -> JSON-RPC error
        let unknown_payload = br#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"no_such_tool","arguments":{}}}"#;
        let (unknown_code, unknown_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            unknown_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            unknown_code, 200,
            "MCP unknown tool call returns JSON-RPC error response"
        );
        let unknown_json: serde_json::Value = serde_json::from_str(&unknown_body)?;
        assert!(
            unknown_json["error"].is_object(),
            "MCP unknown tool must return JSON-RPC error object: {unknown_body}"
        );

        // Optional periodic capture exhaustion must leave the owner responsive.
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let observed = server_log
                .lock()
                .expect("server logs retained")
                .iter()
                .any(|line| line.contains("optional_capture_disabled"));
            if observed {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "periodic quota disposition was not observed"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        let (usage_code, usage_body) = http(rest_addr, "GET", "/api/v1/checkpoints")?;
        assert_eq!(usage_code, 200, "{usage_body}");
        let usage: serde_json::Value = serde_json::from_str(&usage_body)?;
        assert_eq!(usage["retention"]["sql_count"].as_u64(), Some(0));
        assert_eq!(usage["retention"]["file_count"].as_u64(), Some(0));
        assert_eq!(usage["retention"]["max_count"].as_u64(), Some(0));
        println!("PERIODIC_CHECKPOINT_QUOTA: {usage_body}");

        // Observe a live child, then require the actual ordered shutdown to finish.
        let child = guard.0.as_mut().expect("child still held");
        assert!(
            child.try_wait()?.is_none(),
            "--mode server must still be running after the assertions; it exited early"
        );
        let (shutdown_code, shutdown_body) = http(rest_addr, "POST", "/api/control/shutdown")?;
        assert_eq!(shutdown_code, 200, "{shutdown_body}");
        let deadline = Instant::now() + Duration::from_secs(30);
        while child.try_wait()?.is_none() {
            assert!(
                Instant::now() < deadline,
                "graceful memory server shutdown did not complete"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        let exit = child.wait()?;
        assert!(exit.success(), "graceful shutdown failed: {exit}");
        guard.0 = None;

        println!(
            "{}",
            serde_json::json!({
                "schema": "scriptbots.real-process-e2e.v3", "binary": binary(),
                "mode": "server", "storage": "memory", "rest_address": rest_addr,
                "mcp_address": mcp_addr, "boot_log_lines": server_log.lock().expect("retained boot log").len(),
                "status_code": status_code, "pause_code": pause_code, "pause_id": pause_id,
                "step_id": step_id, "resume_id": resume_id, "application_state": "applied",
                "journal_state": journal_state, "proved_level": "applied", "screenshot_code": shot_code,
                "tools_count": tools.len(), "ordered_shutdown_exit_code": exit.code(),
                "source_commit": option_env!("SCRIPTBOTS_SOURCE_REVISION"),
                "compiler_identity": option_env!("SCRIPTBOTS_RUSTC_VV"),
                "retained_root": run_dir,
            })
        );

        Ok(())
    })();

    if let Err(ref e) = outcome {
        eprintln!("TEST FAILED WITH: {e:?}");
        if let Ok(lines) = server_log.lock() {
            std::fs::write(run_dir.join("server.stderr"), lines.join("\n"))?;
            eprintln!(
                "Retained server stderr: {}",
                run_dir.join("server.stderr").display()
            );
            eprintln!("=== SERVER STDERR ({} lines) ===", lines.len());
            for line in lines.iter().rev().take(100).rev() {
                eprintln!("{line}");
            }
        }
    }
    outcome
}

/// The original bd-w1oi command must keep advancing for the full 600-second
/// reproduction window, beyond both observed failure ticks (240 and 420).
/// Retain stderr and every REST observation, including on failure. This replaces
/// the former diagnostic whose success meant that the bug had reproduced.
#[test]
#[serial]
#[ignore = "bd-w1oi live server regression: 600 seconds per storage backend. Run explicitly: cargo test -p scriptbots-app \
            --test real_process_control_e2e -- --ignored bd_w1oi --nocapture"]
fn bd_w1oi_server_mode_keeps_advancing_with_memory_storage() -> Result<()> {
    verify_server_progress("memory", None)
}

/// Exercise the same progress requirement against the production file backend.
#[test]
#[serial]
#[ignore = "bd-w1oi live server regression: 600 seconds per storage backend. Run explicitly: cargo test -p scriptbots-app \
            --test real_process_control_e2e -- --ignored bd_w1oi --nocapture"]
fn bd_w1oi_server_mode_keeps_advancing_with_file_storage() -> Result<()> {
    verify_server_progress("file", None)
}

/// DSR30's seed and original corner-grid ecology produced Assembly cell 197 = infinity.
/// Pin those scientific inputs: later scenario-free defaults use different founders/ecology.
/// The same arithmetic must produce an explicit agent death while the real server advances.
#[test]
#[serial]
#[ignore = "bd-bfkd exact seeded server regression: 600 seconds; run explicitly through DSR"]
fn bd_bfkd_seeded_assembly_fault_keeps_server_advancing() -> Result<()> {
    verify_server_progress("memory", Some(12_659_881_219_344_128_065))
}

/// Observe actual tick progress, not merely a live process or HTTP 200 responses.
fn verify_server_progress(storage: &str, seed: Option<u64>) -> Result<()> {
    let run_dir = tempfile::Builder::new()
        .prefix(&format!("server-progress-{storage}-"))
        .tempdir()?
        .keep();
    println!("server progress artifacts: {}", run_dir.display());
    let stderr_path = run_dir.join("server.stderr");
    let mut observations = std::fs::File::create(run_dir.join("status.jsonl"))?;
    let mut command = Command::new(binary());
    for (name, _) in std::env::vars_os() {
        if name.as_encoded_bytes().starts_with(b"SCRIPTBOTS_")
            || name.as_encoded_bytes().starts_with(b"SB_")
        {
            command.env_remove(name);
        }
    }
    command
        .args(["--mode", "server", "--storage", storage])
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "disabled")
        .env("RUST_LOG", "warn,scriptbots_app=info")
        .current_dir(&run_dir)
        .stdout(std::fs::File::create(run_dir.join("server.stdout"))?)
        .stderr(std::fs::File::create(&stderr_path)?);
    if let Some(seed) = seed {
        // DSR53 at 5bb567ab qualified this fault with the original app-v1 launch.
        // A scenario retains its 4x4 founders and bypasses app-v2 ecology overrides;
        // the changed fields below come from the original source declarations.
        let scenario = run_dir.join("assembly-overflow-launch-v1.toml");
        std::fs::write(
            &scenario,
            r#"schema = "scriptbots.scenario.v1"
schema_version = 1
id = "bd-bfkd-original-launch-v1"

[config]
persistence_interval = 60
history_capacity = 600
food_growth_rate = 0.05
reproduction_cooldown = 300
reproduction_rate_herbivore = 1.0
reproduction_rate_carnivore = 1.0
population_minimum = 0
"#,
        )?;
        command.arg("--scenario").arg(scenario);
        command.args(["--rng-seed", &seed.to_string()]);
    }
    std::fs::write(run_dir.join("command.txt"), format!("{command:?}\n"))?;
    let child = command
        .spawn()
        .context("failed to spawn the shipped binary")?;
    let mut guard = ChildGuard(Some(child));
    let started = Instant::now();
    let duration = Duration::from_secs(600);
    let progress_deadline = scriptbots_storage::StorageDeadlines::default().admission_ack;
    let mut address = None;
    let mut last_tick = 0;
    let mut first_tick = None;
    let mut last_advance = started;
    let mut samples = 0_u64;
    loop {
        assert!(
            guard.0.as_mut().expect("child held").try_wait()?.is_none(),
            "server exited early; artifacts: {}",
            run_dir.display()
        );
        let stderr = std::fs::read_to_string(&stderr_path)?;
        assert!(
            !stderr.contains("Simulation step failed in server mode"),
            "server stopped simulating; artifacts: {}\n{stderr}",
            run_dir.display()
        );
        if address.is_none() {
            address = stderr
                .lines()
                .filter(|line| line.contains("REST control server listening"))
                .find_map(parse_announced_address);
        }
        if let Some(address) = address {
            let (code, body) = http(address, "GET", "/api/status")?;
            let status: serde_json::Value = serde_json::from_str(&body)?;
            writeln!(
                observations,
                "{}",
                serde_json::json!({
                    "elapsed_ms": started.elapsed().as_millis(),
                    "http_status": code, "status": status,
                })
            )?;
            observations.flush()?;
            assert_eq!(code, 200, "status failed: {body}");
            let tick = status["tick"].as_u64().context("missing live tick")?;
            assert!(tick >= last_tick, "tick regressed: {last_tick} -> {tick}");
            first_tick.get_or_insert(tick);
            if tick > last_tick {
                last_tick = tick;
                last_advance = Instant::now();
            }
            samples += 1;
        } else {
            assert!(
                started.elapsed() < Duration::from_secs(90),
                "REST did not bind"
            );
        }
        assert!(
            last_advance.elapsed() < progress_deadline,
            "no tick progress for {progress_deadline:?} at tick {last_tick}; artifacts: {}",
            run_dir.display()
        );
        if started.elapsed() >= duration {
            break;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    assert!(
        last_tick > 420,
        "did not pass the prior failure tick: {last_tick}"
    );
    assert!(samples >= 2 && Some(last_tick) > first_tick);
    let child = guard.0.as_mut().expect("child held");
    child.kill()?;
    let exit = child.wait()?;
    guard.0 = None;
    let stderr = std::fs::read_to_string(&stderr_path)?;
    assert!(
        !stderr.contains("Simulation step failed in server mode"),
        "server stopped simulating before termination: {stderr}"
    );
    if seed.is_some() {
        assert!(
            stderr.lines().any(|line| {
                line.contains("brain execution fault; agent scheduled for death cleanup")
                    && line.contains("working-state cell 197 became non-finite")
                    && line.contains("0x7f800000")
            }),
            "the seeded regression must exercise its original Assembly overflow, not just survive: {stderr}"
        );
    }
    let result = serde_json::json!({
        "storage": storage, "seed": seed, "elapsed_ms": started.elapsed().as_millis(),
        "first_tick": first_tick, "last_tick": last_tick, "samples": samples,
        "termination": "killed and reaped by test", "child_exit": exit.to_string(),
    });
    std::fs::write(
        run_dir.join("result.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "server progress observed: {result}; artifacts: {}",
        run_dir.display()
    );
    Ok(())
}

/// Real CLI subcommand acceptance for procedural map generation and application/validation.
#[test]
#[serial]
fn real_process_cli_map_generate_and_apply_roundtrip() -> Result<()> {
    let run_dir = tempdir()?;
    let json_map = run_dir.path().join("map.json");
    let postcard_map = run_dir.path().join("map.postcard");

    // 1. Generate JSON map artifact via CLI
    let output_json = Command::new(binary())
        .args([
            "map-generate",
            "--width",
            "120",
            "--height",
            "60",
            "--cell-size",
            "50",
            "--seed",
            "42",
            "--out",
        ])
        .arg(&json_map)
        .output()
        .context("execute map-generate --out map.json")?;
    assert!(
        output_json.status.success(),
        "CLI map-generate JSON failed: {}",
        String::from_utf8_lossy(&output_json.stderr)
    );
    assert!(json_map.exists(), "generated JSON map file must exist");

    // 2. Validate the generated JSON map via CLI map-apply
    let output_apply_json = Command::new(binary())
        .args(["map-apply", "--file"])
        .arg(&json_map)
        .output()
        .context("execute map-apply --file map.json")?;
    assert!(
        output_apply_json.status.success(),
        "CLI map-apply JSON failed: {}",
        String::from_utf8_lossy(&output_apply_json.stderr)
    );
    let stdout_apply = String::from_utf8_lossy(&output_apply_json.stdout);
    assert!(
        stdout_apply.contains("120x60"),
        "output must describe dimensions: {stdout_apply}"
    );

    // 3. Generate Postcard map artifact via CLI
    let output_postcard = Command::new(binary())
        .args([
            "map-generate",
            "--width",
            "120",
            "--height",
            "60",
            "--cell-size",
            "50",
            "--seed",
            "42",
            "--out",
        ])
        .arg(&postcard_map)
        .output()
        .context("execute map-generate --out map.postcard")?;
    assert!(
        output_postcard.status.success(),
        "CLI map-generate postcard failed: {}",
        String::from_utf8_lossy(&output_postcard.stderr)
    );
    assert!(
        postcard_map.exists(),
        "generated postcard map file must exist"
    );

    // 4. Validate the postcard map via CLI map-apply
    let output_apply_postcard = Command::new(binary())
        .args(["map-apply", "--file"])
        .arg(&postcard_map)
        .output()
        .context("execute map-apply --file map.postcard")?;
    assert!(
        output_apply_postcard.status.success(),
        "CLI map-apply postcard failed: {}",
        String::from_utf8_lossy(&output_apply_postcard.stderr)
    );

    Ok(())
}

/// Real process CLI replay subcommand test with positive replay, negative seed mismatch, and negative divergence.
#[test]
#[serial]
fn real_process_cli_replay_journal_roundtrip_and_divergence() -> Result<()> {
    let run_dir = tempdir()?;
    let journal_path = run_dir.path().join("journal.jsonl");
    let summary_path = run_dir.path().join("summary.json");

    let cmd = scriptbots_core::interventions::drought(scriptbots_core::Region::All, 50, 0.5)
        .expect("valid drought");

    let mut journal =
        scriptbots_core::interventions::InterventionJournal::new(42, "initial_test_config");
    journal.push(
        scriptbots_core::interventions::InterventionJournalRow::record(
            1,
            10,
            scriptbots_core::interventions::InterventionSurface::Cli,
            "operator",
            &cmd,
            true,
            None,
            0,
            0,
            None,
        ),
    );

    journal
        .to_file(&journal_path)
        .expect("write journal to file");

    // 1. Positive replay: run CLI replay with matching seed
    let output_replay = Command::new(binary())
        .args(["replay", "--journal"])
        .arg(&journal_path)
        .args(["--ticks", "60", "--seed", "42", "--out"])
        .arg(&summary_path)
        .output()
        .context("execute replay subcommand")?;

    assert!(
        output_replay.status.success(),
        "CLI replay failed: stderr={}",
        String::from_utf8_lossy(&output_replay.stderr)
    );
    assert!(summary_path.exists(), "summary JSON file must exist");
    let summary_content = std::fs::read_to_string(&summary_path)?;
    assert!(
        summary_content.contains("\"commands_applied\": 1"),
        "summary must show 1 applied command: {summary_content}"
    );

    // 2. Negative control: CLI replay with mismatched seed must fail
    let output_seed_mismatch = Command::new(binary())
        .args(["replay", "--journal"])
        .arg(&journal_path)
        .args(["--ticks", "60", "--seed", "999"])
        .output()
        .context("execute replay with seed mismatch")?;

    assert!(
        !output_seed_mismatch.status.success(),
        "CLI replay with wrong seed must fail"
    );
    let stderr_mismatch = String::from_utf8_lossy(&output_seed_mismatch.stderr);
    assert!(
        stderr_mismatch.contains("seed mismatch") || stderr_mismatch.contains("SeedMismatch"),
        "stderr must report seed mismatch: {stderr_mismatch}"
    );

    // 3. Negative control: Tampered journal row causes loud error
    let tampered_path = run_dir.path().join("tampered.jsonl");
    let raw_journal = std::fs::read_to_string(&journal_path)?;
    let tampered_content =
        raw_journal.replace("\"kind\":\"drought\"", "\"kind\":\"unknown_weapon\"");
    std::fs::write(&tampered_path, tampered_content)?;

    let output_tampered = Command::new(binary())
        .args(["replay", "--journal"])
        .arg(&tampered_path)
        .args(["--ticks", "60", "--seed", "42"])
        .output()
        .context("execute replay with tampered journal")?;

    assert!(
        !output_tampered.status.success(),
        "CLI replay with tampered journal must fail"
    );

    Ok(())
}

#[test]
#[serial]
fn real_process_experiment_cli_executes_matched_plan_and_reuses_verified_bundles() -> Result<()> {
    use scriptbots_app::experiment_runner::{
        ExperimentBatchStatus, RunState, verify_portable_run_bundle,
    };

    let directory = tempdir()?.keep();
    println!(
        "standalone matched experiment evidence: {}",
        directory.display()
    );
    let example = retained_experiment_cli(
        &directory,
        "example",
        experiment_cli_command().arg("--example"),
    )?;
    assert!(
        example.status.success(),
        "{}",
        String::from_utf8_lossy(&example.stderr)
    );
    let mut plan: serde_json::Value = serde_json::from_slice(&example.stdout)?;
    assert_eq!(plan["schema_version"], 1);
    assert_eq!(
        plan["variants"]
            .as_array()
            .context("example variants")?
            .len(),
        2
    );
    plan["seeds"] = serde_json::json!([7, u64::MAX]);
    plan["ticks_per_run"] = serde_json::json!(3);
    for variant in plan["variants"]
        .as_array_mut()
        .context("example variants")?
    {
        variant["interventions"] = serde_json::json!([
            {"tick": 1, "set": {"food_growth_rate": 0.01}}
        ]);
    }
    let plan_path = directory.join("plan.json");
    std::fs::write(&plan_path, serde_json::to_vec_pretty(&plan)?)?;
    let output_dir = directory.join("output");
    std::fs::create_dir(&output_dir)?;
    // This is the real crash window before the first status publication. An
    // empty lease file must not make an otherwise fresh experiment unusable.
    std::fs::write(output_dir.join("status.json.lock"), [])?;
    let completed = retained_experiment_cli(
        &directory,
        "completed",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir),
    )?;
    assert!(
        completed.status.success(),
        "{}",
        String::from_utf8_lossy(&completed.stderr)
    );
    let status: ExperimentBatchStatus = serde_json::from_slice(&completed.stdout)?;
    assert_eq!(
        (status.total_runs, status.completed_runs, status.failed_runs),
        (4, 4, 0)
    );
    let status_path = output_dir.join("status.json");
    let original_status = std::fs::read(&status_path)?;
    assert_eq!(
        completed.stdout, original_status,
        "stdout is the canonical status document"
    );
    let absent = directory.join("absent-comparison-output");
    let missing = retained_experiment_cli(
        &directory,
        "comparison-before-execution",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&absent)
            .args(["--compare", "mlp", "dwraon", "alive_agents"]),
    )?;
    assert!(!missing.status.success());
    assert!(
        !absent.exists(),
        "inspection must never start an experiment"
    );
    let mut cells = std::collections::BTreeSet::new();
    let mut digests = std::collections::BTreeSet::new();
    let mut original_artifacts = Vec::new();
    let mut population_difference = 0.0;
    for run in &status.runs {
        assert_eq!(run.state, RunState::Completed);
        assert_eq!(run.total_ticks, 3);
        cells.insert((run.brain_family.clone(), run.seed));
        let bundle_dir = output_dir.join("bundles").join(&run.run_id);
        let verified = verify_portable_run_bundle(&bundle_dir)?;
        let restored = verified
            .final_state
            .context("bundle carries executable final science")?;
        assert_eq!(restored.tick, 3);
        assert_eq!(restored.run_id, run.run_id);
        assert_eq!(Some(&restored.scientific_digest), run.final_digest.as_ref());
        match run.variant_id.as_str() {
            "mlp" => population_difference -= f64::from(restored.summary.alive_agents),
            "dwraon" => population_difference += f64::from(restored.summary.alive_agents),
            other => bail!("unexpected experiment variant {other}"),
        }
        digests.insert(restored.scientific_digest);
        let bundle: scriptbots_storage::RunBundleV1 =
            serde_json::from_slice(&std::fs::read(bundle_dir.join("bundle_manifest.json"))?)?;
        let manifest: scriptbots_app::RunManifestV3 =
            serde_json::from_str(&bundle.manifest.manifest_json)?;
        assert_eq!(manifest.root_seed, run.seed);
        assert_eq!(manifest.brain_roster[0].kind, run.brain_family);
        assert_eq!(manifest.scenario.interventions.len(), 1);
        assert_eq!(manifest.scenario.interventions[0].tick, 1);
        assert_eq!(
            manifest.scenario.interventions[0].set,
            serde_json::json!({"food_growth_rate": 0.01})
        );
        for relative in [
            "bundle_manifest.json",
            "exports/summary.csv",
            "evidence/run.json",
            "checkpoints/final.checkpoint",
        ] {
            let path = bundle_dir.join(relative);
            original_artifacts.push((path.clone(), std::fs::read(path)?));
        }
        let checkpoint = output_dir
            .join("bundles")
            .join(format!("{}.checkpoint", run.run_id));
        original_artifacts.push((checkpoint.clone(), std::fs::read(checkpoint)?));
    }
    assert_eq!(
        cells,
        std::collections::BTreeSet::from([
            ("mlp.baseline".to_string(), 7),
            ("mlp.baseline".to_string(), u64::MAX),
            ("dwraon.baseline".to_string(), 7),
            ("dwraon.baseline".to_string(), u64::MAX),
        ])
    );
    assert_eq!(
        digests.len(),
        4,
        "each admitted family/seed cell executes distinct state"
    );
    let comparison = retained_experiment_cli(
        &directory,
        "comparison",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir)
            .args(["--compare", "mlp", "dwraon", "alive_agents"]),
    )?;
    assert!(
        comparison.status.success(),
        "{}",
        String::from_utf8_lossy(&comparison.stderr)
    );
    let report: scriptbots_app::control::ExperimentComparisonDto =
        serde_json::from_slice(&comparison.stdout)?;
    assert_eq!(report.matched_seeds, [7, u64::MAX]);
    assert_eq!(report.endpoint_tick, 3);
    assert_eq!(report.baseline_variant, "mlp");
    assert_eq!(report.challenger_variant, "dwraon");
    assert_eq!(report.metric, "alive_agents");
    assert_eq!(report.mean_difference, population_difference / 2.0);
    assert_eq!(report.plan_digest, status.plan_digest);
    assert_eq!(report.status_generation, status.generation);
    let grouped = retained_experiment_cli(
        &directory,
        "endpoint-family",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir)
            .args(["--compare", "mlp", "dwraon", "total_food,alive_agents"]),
    )?;
    assert!(
        grouped.status.success(),
        "{}",
        String::from_utf8_lossy(&grouped.stderr)
    );
    let family: scriptbots_app::control::ExperimentComparisonFamily =
        serde_json::from_slice(&grouped.stdout)?;
    let inference = family.inference.context("missing paired-test procedure")?;
    assert_eq!(inference.sign_assignments_evaluated, 4);
    let [food, population] = family.comparisons.as_slice() else {
        bail!("incomplete endpoint family");
    };
    assert_eq!(food.metric, "total_food");
    assert_eq!(population.metric, "alive_agents");
    assert_eq!(population.mean_difference, report.mean_difference);
    assert_eq!(food.matched_seeds, report.matched_seeds);
    assert_eq!(population.plan_digest, report.plan_digest);
    let duplicate = retained_experiment_cli(
        &directory,
        "duplicate-endpoint",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir)
            .args(["--compare", "mlp", "dwraon", "total_food,total_food"]),
    )?;
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("duplicate experiment endpoint"));
    assert_eq!(std::fs::read(&status_path)?, original_status);

    let repeated = retained_experiment_cli(
        &directory,
        "repeated",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir),
    )?;
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    assert_eq!(repeated.stdout, original_status);
    plan["ticks_per_run"] = serde_json::json!(4);
    let changed_plan = directory.join("changed-plan.json");
    std::fs::write(&changed_plan, serde_json::to_vec_pretty(&plan)?)?;
    let refused = retained_experiment_cli(
        &directory,
        "changed-plan",
        experiment_cli_command()
            .arg("--plan")
            .arg(&changed_plan)
            .arg("--out")
            .arg(&output_dir),
    )?;
    assert!(
        !refused.status.success(),
        "a different plan must not reuse this experiment"
    );
    assert_eq!(std::fs::read(&status_path)?, original_status);
    for (path, bytes) in original_artifacts {
        assert_eq!(
            std::fs::read(&path)?,
            bytes,
            "retained artifact {}",
            path.display()
        );
    }
    Ok(())
}

#[test]
#[serial]
fn real_process_experiment_cli_refuses_bad_plans_before_creating_artifacts() -> Result<()> {
    let directory = tempdir()?.keep();
    println!(
        "standalone experiment refusal evidence: {}",
        directory.display()
    );
    let base = small_experiment_cli_plan(2);
    for case in [
        "schema",
        "unknown-field",
        "unknown-arm-field",
        "duplicate-seed",
        "unknown-family",
        "fractional-integer",
        "grid-budget",
        "late-treatment",
        "zero-concurrency",
    ] {
        let mut plan = base.clone();
        let expected_error = match case {
            "schema" => {
                plan["schema_version"] = serde_json::json!(2);
                "unsupported experiment plan schema_version"
            }
            "unknown-field" => {
                plan["tick_per_run"] = serde_json::json!(2);
                "invalid experiment plan"
            }
            "unknown-arm-field" => {
                plan["variants"][0]["config_override"] = serde_json::json!({});
                "invalid experiment plan"
            }
            "duplicate-seed" => {
                plan["seeds"] = serde_json::json!([92, 92]);
                "experiment plan was refused before creating artifacts"
            }
            "unknown-family" => {
                plan["variants"][0]["brain_family"] = serde_json::json!("unregistered-family");
                "experiment plan was refused before creating artifacts"
            }
            "fractional-integer" => {
                plan["variants"][0]["config_overrides"]["population_minimum"] =
                    serde_json::json!(1.5);
                "experiment plan was refused before creating artifacts"
            }
            "grid-budget" => {
                plan["variants"][0]["config_overrides"]["world_width"] = serde_json::json!(6000);
                plan["variants"][0]["config_overrides"]["world_height"] = serde_json::json!(3000);
                plan["variants"][0]["config_overrides"]["food_cell_size"] = serde_json::json!(1);
                "experiment plan was refused before creating artifacts"
            }
            "late-treatment" => {
                plan["variants"][0]["interventions"] = serde_json::json!([
                    {"tick": 100, "set": {"food_growth_rate": 0.01}}
                ]);
                "experiment plan was refused before creating artifacts"
            }
            "zero-concurrency" => {
                plan["max_concurrency"] = serde_json::json!(0);
                "experiment plan was refused before creating artifacts"
            }
            _ => unreachable!(),
        };
        let plan_path = directory.join(format!("{case}.json"));
        let output_dir = directory.join(format!("{case}-output"));
        std::fs::write(&plan_path, serde_json::to_vec_pretty(&plan)?)?;
        let result = retained_experiment_cli(
            &directory,
            case,
            experiment_cli_command()
                .arg("--plan")
                .arg(&plan_path)
                .arg("--out")
                .arg(&output_dir),
        )?;
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{case}");
        assert!(stderr.contains(expected_error), "{case}: {stderr}");
        assert!(!output_dir.exists(), "{case} created experiment artifacts");
    }
    let oversized = directory.join("oversized.json");
    std::fs::File::create(&oversized)?.set_len(1024 * 1024 + 1)?;
    let malformed = directory.join("malformed.json");
    std::fs::write(&malformed, br#"{"schema_version": 1,"#)?;
    let non_file = directory.join("plan-directory");
    std::fs::create_dir(&non_file)?;
    for (label, path) in [
        ("oversized", oversized),
        ("malformed", malformed),
        ("non-file", non_file),
    ] {
        let output_dir = directory.join(format!("{label}-output"));
        let result = retained_experiment_cli(
            &directory,
            label,
            experiment_cli_command()
                .arg("--plan")
                .arg(path)
                .arg("--out")
                .arg(&output_dir),
        )?;
        assert!(!result.status.success(), "{label}");
        assert!(!output_dir.exists(), "{label} created experiment artifacts");
    }
    let valid = directory.join("valid.json");
    std::fs::write(&valid, serde_json::to_vec_pretty(&base)?)?;
    let unrelated = directory.join("unrelated");
    std::fs::create_dir(&unrelated)?;
    std::fs::write(unrelated.join("keep.txt"), b"prior unrelated output")?;
    let refused = retained_experiment_cli(
        &directory,
        "unrelated",
        experiment_cli_command()
            .arg("--plan")
            .arg(&valid)
            .arg("--out")
            .arg(&unrelated),
    )?;
    assert!(!refused.status.success());
    assert_eq!(
        std::fs::read(unrelated.join("keep.txt"))?,
        b"prior unrelated output"
    );
    assert_eq!(std::fs::read_dir(&unrelated)?.count(), 1);
    #[cfg(unix)]
    {
        let linked = directory.join("linked-output");
        std::os::unix::fs::symlink(&unrelated, &linked)?;
        let refused = retained_experiment_cli(
            &directory,
            "linked-output",
            experiment_cli_command()
                .arg("--plan")
                .arg(&valid)
                .arg("--out")
                .arg(&linked),
        )?;
        assert!(!refused.status.success());
        assert_eq!(std::fs::read_dir(&unrelated)?.count(), 1);
    }
    let corrupt = directory.join("corrupt-status");
    std::fs::create_dir(&corrupt)?;
    let saved_bytes = b"interrupted or corrupt state must remain available for inspection";
    std::fs::write(corrupt.join("status.json"), saved_bytes)?;
    for attempt in 0..2 {
        let refused = retained_experiment_cli(
            &directory,
            &format!("corrupt-status-{attempt}"),
            experiment_cli_command()
                .arg("--plan")
                .arg(&valid)
                .arg("--out")
                .arg(&corrupt),
        )?;
        assert!(!refused.status.success());
        assert_eq!(std::fs::read(corrupt.join("status.json"))?, saved_bytes);
        assert!(
            !corrupt.join("bundles").exists(),
            "bad state must not restart from tick zero"
        );
    }
    Ok(())
}

#[test]
#[serial]
fn real_process_experiment_cli_continues_exact_cut_after_process_kill() -> Result<()> {
    use scriptbots_app::experiment_runner::{
        ExperimentBatchStatus, RunState, verify_portable_run_bundle,
    };

    const TICKS: u64 = 48;
    const MINIMUM_SAVED_CUTS: usize = 3;
    let directory = tempdir()?.keep();
    println!(
        "standalone exact continuation evidence: {}",
        directory.display()
    );
    let mut plan = small_experiment_cli_plan(TICKS);
    plan["variants"][0]["interventions"] = serde_json::json!([
        {"tick": 0, "set": {"food_growth_rate": 0.005}},
        {"tick": 8, "set": {"food_growth_rate": 0.01}}
    ]);
    let plan_path = directory.join("plan.json");
    std::fs::write(&plan_path, serde_json::to_vec_pretty(&plan)?)?;
    let output_dir = directory.join("interrupted");
    let mut first = spawn_retained_experiment_cli(
        &directory,
        "first",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir),
    )?;
    let status_path = output_dir.join("status.json");
    let mut run_id = None;
    let mut observed = std::collections::BTreeSet::new();
    let deadline = Instant::now() + Duration::from_secs(90);
    while observed.len() < MINIMUM_SAVED_CUTS {
        if run_id.is_none()
            && let Ok(bytes) = std::fs::read(&status_path)
            && let Ok(status) = serde_json::from_slice::<ExperimentBatchStatus>(&bytes)
        {
            assert_eq!(status.runs.len(), 1);
            run_id = Some(status.runs[0].run_id.clone());
        }
        if let Some(run_id) = &run_id
            && let Ok(bytes) = std::fs::read(
                output_dir
                    .join("bundles")
                    .join(format!("{run_id}.checkpoint")),
            )
            && let Some(end) = bytes.len().checked_sub(blake3::OUT_LEN)
            && blake3::hash(&bytes[..end]).as_bytes() == &bytes[end..]
        {
            observed.insert(blake3::hash(&bytes).to_hex().to_string());
        }
        assert!(
            first.0.as_mut().unwrap().try_wait()?.is_none(),
            "CLI exited before interruption"
        );
        assert!(
            Instant::now() < deadline,
            "distinct complete checkpoint cuts did not appear"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    first.0.as_mut().unwrap().kill()?;
    assert!(!first.0.as_mut().unwrap().wait()?.success());
    let interrupted_bytes = std::fs::read(&status_path)?;
    std::fs::write(
        directory.join("interrupted-status.json"),
        &interrupted_bytes,
    )?;
    let interrupted: ExperimentBatchStatus = serde_json::from_slice(&interrupted_bytes)?;
    assert_eq!(interrupted.runs[0].state, RunState::Running);
    let run_id = run_id.context("actual CLI run identity")?;
    let checkpoint = output_dir
        .join("bundles")
        .join(format!("{run_id}.checkpoint"));
    std::fs::write(
        directory.join("interrupted-cut.checkpoint"),
        std::fs::read(&checkpoint)?,
    )?;

    let resumed = retained_experiment_cli(
        &directory,
        "resumed",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&output_dir),
    )?;
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let completed: ExperimentBatchStatus = serde_json::from_slice(&resumed.stdout)?;
    assert_eq!(
        (
            completed.total_runs,
            completed.completed_runs,
            completed.failed_runs
        ),
        (1, 1, 0)
    );
    assert_eq!(completed.runs[0].total_ticks, TICKS);
    let resume_log = String::from_utf8(resumed.stderr)?;
    let restored_ticks = resume_log
        .lines()
        .filter(|line| line.contains("restored durable experiment continuation cut"))
        .filter_map(|line| {
            let plain = plain_server_log(line);
            plain
                .split_once("checkpoint_tick=")?
                .1
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .collect::<Vec<_>>();
    assert_eq!(restored_ticks.len(), 1, "actual restore log: {resume_log}");
    let minimum_tick = u64::try_from(MINIMUM_SAVED_CUTS - 1)?;
    assert!(
        (minimum_tick..TICKS).contains(&restored_ticks[0]),
        "restored tick {}",
        restored_ticks[0]
    );

    let oracle_dir = directory.join("oracle");
    let oracle = retained_experiment_cli(
        &directory,
        "oracle",
        experiment_cli_command()
            .arg("--plan")
            .arg(&plan_path)
            .arg("--out")
            .arg(&oracle_dir),
    )?;
    assert!(
        oracle.status.success(),
        "{}",
        String::from_utf8_lossy(&oracle.stderr)
    );
    let expected: ExperimentBatchStatus = serde_json::from_slice(&oracle.stdout)?;
    assert_eq!(expected.completed_runs, 1);
    assert_eq!(expected.failed_runs, 0);
    assert_eq!(completed.plan_digest, expected.plan_digest);
    assert_eq!(completed.runs[0].run_id, expected.runs[0].run_id);
    assert_eq!(
        completed.runs[0].final_digest,
        expected.runs[0].final_digest
    );
    for root in [&output_dir, &oracle_dir] {
        let restored = verify_portable_run_bundle(&root.join("bundles").join(&run_id))?
            .final_state
            .context("portable final science")?;
        assert_eq!(restored.tick, TICKS);
        assert_eq!(
            Some(restored.scientific_digest),
            completed.runs[0].final_digest
        );
    }
    println!(
        "standalone CLI restored tick {}, reached {TICKS}, matched uninterrupted digest {:?}",
        restored_ticks[0], completed.runs[0].final_digest
    );
    Ok(())
}

#[test]
#[serial]
fn real_process_named_experiment_continues_after_server_kill() -> Result<()> {
    const TICKS: u64 = 12;
    const MINIMUM_SAVED_CUTS: usize = 3;
    let directory = tempdir()?.keep();
    println!(
        "shipped server continuation evidence: {}",
        directory.display()
    );
    let spawn =
        |root: &Path, label: &str| -> Result<(ChildGuard, SocketAddr, SocketAddr, ServerLog)> {
            std::fs::create_dir_all(root)?;
            let stderr = std::fs::File::create(root.join(format!("{label}.stderr.log")))?;
            let child = cadence_replay_command()
                .args(["--mode", "server", "--storage", "memory", "--threads", "2"])
                .args(["--checkpoint-interval", "0"])
                .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
                .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
                .env("SCRIPTBOTS_CONTROL_MCP", "http")
                .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
                .env("SCRIPTBOTS_EXPERIMENT_RUN_SLOTS", "2")
                .env("SCRIPTBOTS_ARTIFACTS_DIR", root.join("artifacts"))
                .current_dir(root)
                .stdout(Stdio::from(std::fs::File::create(
                    root.join(format!("{label}.stdout.log")),
                )?))
                .stderr(Stdio::piped())
                .spawn()?;
            let mut guard = ChildGuard(Some(child));
            let (address, mcp_address, log) = wait_for_control_addresses(
                guard.0.as_mut().unwrap(),
                Duration::from_secs(90),
                Some(stderr),
            )?;
            let (code, body) = http(address, "POST", "/api/control/pause")?;
            assert_eq!(code, 200, "{body}");
            let id = json_str(&body, "command_id").context("pause command identity")?;
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                let (code, body) = http(address, "GET", &format!("/api/control/status/{id}"))?;
                let receipt: serde_json::Value = serde_json::from_str(&body)?;
                if code == 200
                    && receipt["application_state"] == "applied"
                    && receipt["journal_state"] == "committed_volatile"
                {
                    break;
                }
                assert!(Instant::now() < deadline, "pause did not settle: {body}");
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok((guard, address, mcp_address, log))
        };
    let payload = serde_json::json!({
        "experiment_id": "server-continuation", "description": "hard process restart",
        "variants": [{"variant_id":"mlp", "brain_family":"mlp"}],
        "seeds": [92], "ticks_per_run": TICKS, "max_concurrency": 1,
        "idempotency_key": "server-continuation-v1"
    });
    let bytes = serde_json::to_vec(&payload)?;
    let create = |address| -> Result<serde_json::Value> {
        let (code, body) = http_with_body(
            address,
            "POST",
            "/api/v1/experiments",
            &bytes,
            Some("application/json"),
        )?;
        assert_eq!(code, 201, "create: {body}");
        Ok(serde_json::from_str(&body)?)
    };
    let finish = |address| -> Result<serde_json::Value> {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let (code, body) = http(address, "GET", "/api/v1/experiments/server-continuation")?;
            assert_eq!(code, 200, "{body}");
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if status["status"] == "completed" {
                return Ok(status);
            }
            assert_ne!(status["status"], "failed", "{body}");
            assert!(
                Instant::now() < deadline,
                "experiment did not finish: {body}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    };
    let interrupted = directory.join("interrupted");
    let (mut first, address, _, _) = spawn(&interrupted, "first")?;
    let created = create(address)?;
    let run_id = created["runs"][0]["run_id"]
        .as_str()
        .context("actual run identity")?;
    let output = interrupted.join("artifacts/experiments/server-continuation");
    let checkpoint = output.join(format!("{run_id}.checkpoint"));
    let mut observed = std::collections::BTreeSet::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    while observed.len() < MINIMUM_SAVED_CUTS {
        if let Ok(bytes) = std::fs::read(&checkpoint)
            && let Some(end) = bytes.len().checked_sub(blake3::OUT_LEN)
            && blake3::hash(&bytes[..end]).as_bytes() == &bytes[end..]
        {
            observed.insert(blake3::hash(&bytes).to_hex().to_string());
        }
        assert!(
            first.0.as_mut().unwrap().try_wait()?.is_none(),
            "server exited before interruption"
        );
        assert!(
            Instant::now() < deadline,
            "no distinct complete checkpoint cuts appeared"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    first.0.as_mut().unwrap().kill()?;
    assert!(!first.0.as_mut().unwrap().wait()?.success());
    let interrupted_status: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("status.json"))?)?;
    assert_eq!(interrupted_status["runs"][0]["state"], "Running");
    let (resumed_guard, resumed_address, _, resumed_log) = spawn(&interrupted, "resumed")?;
    let (code, body) = http(resumed_address, "GET", "/api/v1/experiments")?;
    assert_eq!(code, 200, "discovered catalog: {body}");
    let catalog: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(catalog["total"], 1);
    assert_eq!(
        catalog["items"][0]["experiment_id"],
        created["experiment_id"]
    );
    let (code, body) = http(
        resumed_address,
        "GET",
        "/api/v1/experiments/server-continuation",
    )?;
    assert_eq!(code, 200, "recovered status: {body}");
    let attached: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(
        attached["status"], "stopped",
        "reads must not start science"
    );
    assert_eq!(attached["created_at_utc"], created["created_at_utc"]);
    let (code, body) = http(
        resumed_address,
        "POST",
        "/api/v1/experiments/server-continuation/resume",
    )?;
    assert_eq!(code, 200, "resume by ID only: {body}");
    let completed = finish(resumed_address)?;
    let restored_ticks = resumed_log
        .lock()
        .unwrap()
        .iter()
        .filter(|line| line.contains("restored durable experiment continuation cut"))
        .filter_map(|line| {
            let plain = plain_server_log(line);
            plain
                .split_once("checkpoint_tick=")?
                .1
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        restored_ticks.len(),
        1,
        "actual restore log: {:?}",
        *resumed_log.lock().unwrap()
    );
    let minimum_tick = u64::try_from(MINIMUM_SAVED_CUTS - 1)?;
    assert!(
        (minimum_tick..TICKS).contains(&restored_ticks[0]),
        "restored tick {}",
        restored_ticks[0]
    );
    let oracle_root = directory.join("oracle");
    let (oracle_guard, oracle_address, _, _) = spawn(&oracle_root, "oracle")?;
    create(oracle_address)?;
    let expected = finish(oracle_address)?;
    assert_eq!(completed["completed_runs"], 1);
    assert_eq!(completed["failed_runs"], 0);
    assert_eq!(completed["runs"][0]["total_ticks"], TICKS);
    let actual_digest = completed["runs"][0]["final_digest"]
        .as_str()
        .context("completed digest")?;
    let expected_digest = expected["runs"][0]["final_digest"]
        .as_str()
        .context("oracle digest")?;
    assert_eq!(actual_digest, expected_digest);
    for root in [&interrupted, &oracle_root] {
        let bundle = root
            .join("artifacts/experiments/server-continuation")
            .join(run_id);
        let verified = scriptbots_storage::bundle::verify_run_bundle(&bundle)?;
        assert_eq!(verified.max_tick, TICKS);
        let cli = Command::new(binary())
            .arg("--verify-bundle")
            .arg(&bundle)
            .output()?;
        std::fs::write(root.join("verify.stdout.log"), &cli.stdout)?;
        std::fs::write(root.join("verify.stderr.log"), &cli.stderr)?;
        assert!(
            cli.status.success(),
            "bundle CLI failed: {}",
            String::from_utf8_lossy(&cli.stderr)
        );
        assert!(String::from_utf8(cli.stdout)?.contains("Verified run bundle V1"));
    }
    // The restarted process receives only list/get/resume, never another create.
    println!(
        "shipped server restored tick {}, completed {TICKS}, digest {}",
        restored_ticks[0], completed["runs"][0]["final_digest"]
    );
    std::fs::write(
        directory.join("completed.json"),
        serde_json::to_vec_pretty(&completed)?,
    )?;
    std::fs::write(
        directory.join("oracle.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    let (code, body) = http(resumed_address, "GET", "/api/v1/artifacts?limit=100")?;
    assert_eq!(code, 200, "original artifact catalog: {body}");
    let original_catalog: serde_json::Value = serde_json::from_str(&body)?;
    let items = original_catalog["items"]
        .as_array()
        .context("actual artifact entries")?;
    let source_bundle = output.join(run_id);
    let manifest: scriptbots_storage::RunBundleV1 =
        serde_json::from_slice(&std::fs::read(source_bundle.join("bundle_manifest.json"))?)?;
    assert_eq!(items.len(), manifest.artifacts.len() + 1);
    let status_bytes = std::fs::read(output.join("status.json"))?;
    drop(resumed_guard);
    let (recovered_guard, recovered_address, recovered_mcp, recovered_log) =
        spawn(&interrupted, "completed-restart")?;
    // A known ID must work before any list, create or resume request.
    let first_id = items[0]["artifact_id"]
        .as_str()
        .context("saved artifact ID")?;
    let initialize = serde_json::json!({"jsonrpc":"2.0", "id":40, "method":"initialize",
        "params":{"protocolVersion":"2024-11-05", "capabilities":{},
            "clientInfo":{"name":"completed-artifact-recovery", "version":"1"}}});
    let (code, body) = http_with_body(
        recovered_mcp,
        "POST",
        "/mcp",
        &serde_json::to_vec(&initialize)?,
        Some("application/json"),
    )?;
    assert_eq!(code, 200, "MCP initialize: {body}");
    let initialized: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(initialized["id"], 40);
    assert!(initialized["error"].is_null(), "{body}");
    assert_eq!(initialized["result"]["protocolVersion"], "2024-11-05");
    let notification = serde_json::json!({"jsonrpc":"2.0", "method":"notifications/initialized"});
    let (code, body) = http_with_body(
        recovered_mcp,
        "POST",
        "/mcp",
        &serde_json::to_vec(&notification)?,
        Some("application/json"),
    )?;
    assert_eq!(code, 202, "MCP initialized notification: {body}");
    let request = serde_json::json!({"jsonrpc":"2.0", "id":41, "method":"tools/call",
        "params":{"name":"artifact_get","arguments":{"artifact_id":first_id}}});
    let (code, body) = http_with_body(
        recovered_mcp,
        "POST",
        "/mcp",
        &serde_json::to_vec(&request)?,
        Some("application/json"),
    )?;
    assert_eq!(code, 200, "cold MCP artifact lookup: {body}");
    let reply: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(reply["jsonrpc"], "2.0");
    assert_eq!(reply["id"], 41);
    assert!(reply["error"].is_null(), "{body}");
    assert!(
        matches!(
            reply["result"].get("isError"),
            None | Some(serde_json::Value::Bool(false))
        ),
        "{body}"
    );
    let metadata: serde_json::Value = serde_json::from_str(
        reply["result"]["content"][0]["text"]
            .as_str()
            .context("artifact metadata result")?,
    )?;
    assert_eq!(metadata, items[0], "MCP recovers the original metadata");
    let (code, _) = http_with_body_raw(
        recovered_address,
        "GET",
        &format!("/api/v1/artifacts/{first_id}/download"),
        &[],
        None,
    )?;
    assert_eq!(code, 200, "download by original artifact identity");
    let (code, body) = http(recovered_address, "GET", "/api/v1/artifacts?limit=100")?;
    assert_eq!(code, 200, "recovered artifact catalog: {body}");
    let recovered_catalog: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(recovered_catalog, original_catalog);
    let downloaded = interrupted.join("downloaded-after-restart");
    let prefix = format!("experiments/server-continuation/{run_id}/");
    for item in items {
        let id = item["artifact_id"].as_str().context("artifact ID")?;
        let relative = item["relative_path"].as_str().context("artifact path")?;
        let path = Path::new(relative.strip_prefix(&prefix).context("run-scoped path")?);
        assert!(
            path.components()
                .all(|part| matches!(part, std::path::Component::Normal(_)))
        );
        let (code, bytes) = http_with_body_raw(
            recovered_address,
            "GET",
            &format!("/api/v1/artifacts/{id}/download"),
            &[],
            None,
        )?;
        assert_eq!(code, 200, "recovered file: {id}");
        assert_eq!(bytes, std::fs::read(source_bundle.join(path))?);
        assert_eq!(
            item["checksum_blake3"],
            scriptbots_app::control::compute_blake3(&bytes)
        );
        assert_eq!(
            item["checksum_sha256"],
            scriptbots_app::control::compute_sha256(&bytes)
        );
        let destination = downloaded.join(path);
        std::fs::create_dir_all(destination.parent().context("download parent")?)?;
        std::fs::write(destination, bytes)?;
    }
    let verified = scriptbots_storage::verify_run_bundle(&downloaded)?;
    assert_eq!(verified.max_tick, TICKS);
    let cli = Command::new(binary())
        .arg("--verify-bundle")
        .arg(&downloaded)
        .output()?;
    std::fs::write(
        interrupted.join("recovered-download-verify.stdout.log"),
        &cli.stdout,
    )?;
    std::fs::write(
        interrupted.join("recovered-download-verify.stderr.log"),
        &cli.stderr,
    )?;
    assert!(
        cli.status.success(),
        "downloaded bundle CLI: {}",
        String::from_utf8_lossy(&cli.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cli.stdout)
            .contains(&format!("Scientific final state: restored; tick={TICKS};")),
        "{}",
        String::from_utf8_lossy(&cli.stdout)
    );
    assert_eq!(
        std::fs::read(output.join("status.json"))?,
        status_bytes,
        "completed recovery must not re-run or rewrite status"
    );
    println!(
        "completed server restart recovered and downloaded {} original artifact IDs",
        items.len()
    );

    // Exercise active cancellation through the shipped API after all original
    // kill/restart/download assertions, then resume by ID through initialized MCP.
    const CANCEL_TICKS: u64 = 40;
    let cancel_request = serde_json::json!({
        "experiment_id":"active-cancel", "idempotency_key":"active-cancel-v1",
        "variants":[
            {"variant_id":"mlp", "brain_family":"mlp",
             "config_overrides":{"world_width":40,"world_height":40,"food_cell_size":10}},
            {"variant_id":"dwraon", "brain_family":"dwraon",
             "config_overrides":{"world_width":40,"world_height":40,"food_cell_size":10}}
        ],
        "seeds":[93], "ticks_per_run":CANCEL_TICKS, "max_concurrency":2
    });
    let cancel_payload = serde_json::to_vec(&cancel_request)?;
    let (code, body) = http_with_body(
        recovered_address,
        "POST",
        "/api/v1/experiments",
        &cancel_payload,
        Some("application/json"),
    )?;
    assert_eq!(code, 201, "active create: {body}");
    let created: serde_json::Value = serde_json::from_str(&body)?;
    let active_runs = created["runs"]
        .as_array()
        .context("active run identities")?;
    let cancel_output = interrupted.join("artifacts/experiments/active-cancel");
    let mut observed = std::collections::BTreeMap::new();
    for run in active_runs {
        observed.insert(
            run["run_id"].as_str().context("active run ID")?.to_owned(),
            std::collections::BTreeSet::new(),
        );
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while observed
        .values()
        .any(|cuts| cuts.len() < MINIMUM_SAVED_CUTS)
    {
        for (id, cuts) in &mut observed {
            if let Ok(bytes) = std::fs::read(cancel_output.join(format!("{id}.checkpoint")))
                && let Some(end) = bytes.len().checked_sub(blake3::OUT_LEN)
                && blake3::hash(&bytes[..end]).as_bytes() == &bytes[end..]
            {
                cuts.insert(blake3::hash(&bytes).to_hex().to_string());
            }
        }
        assert!(Instant::now() < deadline, "both real families must advance");
        std::thread::sleep(Duration::from_millis(2));
    }
    let capacity_request = serde_json::json!({
        "experiment_id":"capacity-retry", "idempotency_key":"capacity-retry-v1",
        "variants":[{"variant_id":"mlp", "brain_family":"mlp",
            "config_overrides":{"world_width":40,"world_height":40,"food_cell_size":10}}],
        "seeds":[94], "ticks_per_run":2, "max_concurrency":64
    });
    let capacity_payload = serde_json::to_vec(&capacity_request)?;
    let (code, body) = http_with_body(
        recovered_address,
        "POST",
        "/api/v1/experiments",
        &capacity_payload,
        Some("application/json"),
    )?;
    assert_eq!(
        code, 503,
        "a separate real batch must not exceed shared capacity: {body}"
    );
    assert!(
        body.contains("experiment execution capacity exhausted"),
        "{body}"
    );
    let capacity_mcp = serde_json::json!({"jsonrpc":"2.0","id":43,"method":"tools/call",
        "params":{"name":"experiment_create","arguments":capacity_request}});
    let (code, body) = http_with_body(
        recovered_mcp,
        "POST",
        "/mcp",
        &serde_json::to_vec(&capacity_mcp)?,
        Some("application/json"),
    )?;
    assert_eq!(code, 200, "capacity MCP transport: {body}");
    let refused: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(refused["id"], 43);
    assert!(refused.get("error").is_none(), "{body}");
    assert_eq!(refused["result"]["isError"], true, "{body}");
    assert!(
        refused["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("experiment execution capacity exhausted")),
        "{body}"
    );
    assert!(
        !interrupted
            .join("artifacts/experiments/capacity-retry")
            .exists()
    );
    let (code, body) = http(recovered_address, "GET", "/api/v1/experiments")?;
    assert_eq!(code, 200, "capacity list: {body}");
    let capacity: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(capacity["execution_capacity"]["max_run_slots"], 2);
    assert_eq!(
        capacity["execution_capacity"]["reserved_run_slots"],
        observed.len()
    );
    assert_eq!(capacity["execution_capacity"]["reserved_batches"], 1);
    std::fs::write(
        interrupted.join("capacity-refused.json"),
        serde_json::to_vec_pretty(&refused)?,
    )?;
    let (code, body) = http(
        recovered_address,
        "POST",
        "/api/v1/experiments/active-cancel/cancel",
    )?;
    assert_eq!(code, 200, "active cancel: {body}");
    let deadline = Instant::now() + Duration::from_secs(30);
    let cancelled = loop {
        let (code, body) = http(
            recovered_address,
            "GET",
            "/api/v1/experiments/active-cancel",
        )?;
        assert_eq!(code, 200, "active status: {body}");
        let status: serde_json::Value = serde_json::from_str(&body)?;
        if status["status"] == "cancelled" {
            break status;
        }
        assert_ne!(
            status["status"], "completed",
            "active wave must stop before its full budget"
        );
        assert_ne!(status["status"], "failed", "{body}");
        assert!(
            Instant::now() < deadline,
            "active cancellation did not settle: {body}"
        );
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(cancelled["completed_runs"], 0);
    assert_eq!(cancelled["failed_runs"], 0);
    assert!(cancelled["runs"].as_array().unwrap().iter().all(|run| {
        run["state"] == "running" && run["final_digest"].is_null() && run["bundle_path"].is_null()
    }));
    std::fs::write(
        interrupted.join("active-cancelled.json"),
        serde_json::to_vec_pretty(&cancelled)?,
    )?;
    let saved_status = std::fs::read(cancel_output.join("status.json"))?;
    let mut saved_cuts = Vec::new();
    for id in observed.keys() {
        let path = cancel_output.join(format!("{id}.checkpoint"));
        let bytes = std::fs::read(&path)?;
        std::fs::write(
            interrupted.join(format!("cancelled-{id}.checkpoint")),
            &bytes,
        )?;
        saved_cuts.push((path, bytes));
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        std::fs::read(cancel_output.join("status.json"))?,
        saved_status
    );
    for (path, bytes) in &saved_cuts {
        assert_eq!(&std::fs::read(path)?, bytes);
    }
    let resume = serde_json::json!({"jsonrpc":"2.0","id":42,"method":"tools/call",
        "params":{"name":"experiment_resume","arguments":{"experiment_id":"active-cancel"}}});
    let (code, body) = http_with_body(
        recovered_mcp,
        "POST",
        "/mcp",
        &serde_json::to_vec(&resume)?,
        Some("application/json"),
    )?;
    assert_eq!(code, 200, "active MCP resume: {body}");
    let reply: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(reply["id"], 42);
    assert!(reply["error"].is_null(), "{body}");
    assert!(
        matches!(
            reply["result"].get("isError"),
            None | Some(serde_json::Value::Bool(false))
        ),
        "{body}"
    );
    let wait_for_active = |address| -> Result<serde_json::Value> {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let (code, body) = http(address, "GET", "/api/v1/experiments/active-cancel")?;
            assert_eq!(code, 200, "active finish: {body}");
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if status["status"] == "completed" {
                return Ok(status);
            }
            assert_ne!(status["status"], "failed", "{body}");
            assert!(
                Instant::now() < deadline,
                "active resume did not finish: {body}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let resumed = wait_for_active(recovered_address)?;
    let (code, body) = http_with_body(
        oracle_address,
        "POST",
        "/api/v1/experiments",
        &cancel_payload,
        Some("application/json"),
    )?;
    assert_eq!(code, 201, "active oracle: {body}");
    let expected = wait_for_active(oracle_address)?;
    let ticks_for = |message: &str, id: &str| -> Vec<u64> {
        recovered_log
            .lock()
            .unwrap()
            .iter()
            .filter_map(|line| {
                let plain = plain_server_log(line);
                if !plain.contains(message) {
                    return None;
                }
                let recorded_id = plain
                    .split_once("run_id=")?
                    .1
                    .split_whitespace()
                    .next()?
                    .trim_matches('"');
                if recorded_id != id {
                    return None;
                }
                plain
                    .split_once("checkpoint_tick=")?
                    .1
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
            .collect()
    };
    for (actual, expected) in resumed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected["runs"].as_array().unwrap())
    {
        let id = actual["run_id"].as_str().context("resumed run ID")?;
        assert_eq!(actual["run_id"], expected["run_id"]);
        assert_eq!(actual["final_digest"], expected["final_digest"]);
        assert_eq!(actual["total_ticks"], CANCEL_TICKS);
        let stopped = ticks_for(
            "experiment owner stopped after cancellation; durable cut retained",
            id,
        );
        assert_eq!(
            stopped.len(),
            1,
            "one observed cancellation per owner: {id}"
        );
        assert!((minimum_tick..CANCEL_TICKS).contains(&stopped[0]));
        let restored = ticks_for("restored durable experiment continuation cut", id);
        assert_eq!(
            restored,
            vec![0, stopped[0]],
            "exact nonzero continuation: {id}"
        );
        for (label, record) in [("resumed", actual), ("oracle", expected)] {
            let bundle = Path::new(record["bundle_path"].as_str().context("active bundle")?);
            let verified = scriptbots_storage::verify_run_bundle(bundle)?;
            assert_eq!(verified.max_tick, CANCEL_TICKS);
            let cli = Command::new(binary())
                .arg("--verify-bundle")
                .arg(bundle)
                .output()?;
            std::fs::write(
                interrupted.join(format!("active-{label}-{id}-verify.stdout.log")),
                &cli.stdout,
            )?;
            std::fs::write(
                interrupted.join(format!("active-{label}-{id}-verify.stderr.log")),
                &cli.stderr,
            )?;
            assert!(
                cli.status.success(),
                "active bundle CLI: {}",
                String::from_utf8_lossy(&cli.stderr)
            );
        }
        println!(
            "active cancel/resume {id}: durable tick {}, final {}, oracle digest {}",
            stopped[0], CANCEL_TICKS, actual["final_digest"]
        );
    }
    std::fs::write(
        interrupted.join("active-resumed.json"),
        serde_json::to_vec_pretty(&resumed)?,
    )?;
    std::fs::write(
        oracle_root.join("active-oracle.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    let wait_for_capacity_retry = |address| -> Result<serde_json::Value> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let (code, body) = http(address, "GET", "/api/v1/experiments/capacity-retry")?;
            assert_eq!(code, 200, "capacity retry status: {body}");
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if status["status"] == "completed" {
                return Ok(status);
            }
            assert_ne!(status["status"], "failed", "{body}");
            assert!(
                Instant::now() < deadline,
                "capacity retry did not finish: {body}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let mut capacity_results = Vec::new();
    for address in [recovered_address, oracle_address] {
        let (code, body) = http_with_body(
            address,
            "POST",
            "/api/v1/experiments",
            &capacity_payload,
            Some("application/json"),
        )?;
        assert_eq!(
            code, 201,
            "released capacity must admit the exact prior request: {body}"
        );
        let completed = wait_for_capacity_retry(address)?;
        assert_eq!(completed["total_runs"], 1);
        let bundle = Path::new(
            completed["runs"][0]["bundle_path"]
                .as_str()
                .context("capacity bundle")?,
        );
        scriptbots_storage::verify_run_bundle(bundle)?;
        let (code, body) = http_with_body(
            address,
            "POST",
            "/api/v1/experiments",
            &capacity_payload,
            Some("application/json"),
        )?;
        assert_eq!(code, 201, "idempotent completed retry: {body}");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&body)?, completed);
        let (code, body) = http(address, "GET", "/api/v1/experiments")?;
        assert_eq!(code, 200);
        let listed: serde_json::Value = serde_json::from_str(&body)?;
        assert_eq!(listed["execution_capacity"]["reserved_run_slots"], 0);
        assert_eq!(listed["execution_capacity"]["reserved_batches"], 0);
        capacity_results.push(completed);
    }
    assert_eq!(
        capacity_results[0]["runs"][0]["final_digest"],
        capacity_results[1]["runs"][0]["final_digest"]
    );
    std::fs::write(
        interrupted.join("capacity-retry-results.json"),
        serde_json::to_vec_pretty(&capacity_results)?,
    )?;
    println!(
        "shared capacity refused REST/MCP at {} slots; exact request later completed with oracle digest {}",
        observed.len(),
        capacity_results[0]["runs"][0]["final_digest"]
    );
    drop(oracle_guard);
    drop(recovered_guard);
    Ok(())
}

#[test]
#[serial]
fn real_process_experiments_checkpoints_artifacts_e2e() -> Result<()> {
    let run_dir = tempdir()?.keep();
    let artifacts_dir = run_dir.join("artifacts");
    let jsonl_log_path = run_dir.join("e2e_events.jsonl");
    println!("production experiment artifacts: {}", run_dir.display());
    let stdout = std::fs::File::create(run_dir.join("server.stdout.log"))?;
    let stderr = std::fs::File::create(run_dir.join("server.stderr.log"))?;

    // The cadence is far longer than this run, so the paused world is always between
    // persistence ticks: the checkpoint below must flush the partial tail itself (bd-2mpi).
    let mut child = Command::new(binary())
        .args(["--mode", "server", "--storage", "file"])
        .args(["--checkpoint-interval", "0", "--checkpoint-max-count", "2"])
        .args([
            "--set",
            &format!("persistence_interval={MID_CADENCE_INTERVAL}"),
        ])
        .args(["--rng-seed", &CHECKPOINT_RUN_SEED.to_string()])
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_ARTIFACTS_DIR", &artifacts_dir)
        .env("RUST_LOG", "warn,scriptbots_app=info")
        .current_dir(&run_dir)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn shipped binary in server mode with file storage")?;

    let (rest_addr, mcp_addr, server_log) =
        match wait_for_control_addresses(&mut child, Duration::from_secs(90), Some(stderr)) {
            Ok(found) => found,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };
    let mut guard = ChildGuard(Some(child));

    let log_event = |event: serde_json::Value| {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&jsonl_log_path)
        {
            let _ = writeln!(f, "{}", event);
        }
    };

    // Transport success is not tool success. Use the actual JSON-RPC identity
    // and typed tool envelope before interpreting any experiment observation.
    let tool_result = |code: u16, body: &str, id: u64| -> Result<serde_json::Value> {
        let envelope: serde_json::Value = serde_json::from_str(body)?;
        if code != 200
            || envelope["jsonrpc"] != "2.0"
            || envelope["id"].as_u64() != Some(id)
            || !envelope["error"].is_null()
            || !matches!(
                envelope["result"].get("isError"),
                None | Some(serde_json::Value::Bool(false))
            )
        {
            bail!("MCP tool {id} did not succeed ({code}): {body}");
        }
        let text = envelope["result"]["content"][0]["text"]
            .as_str()
            .ok_or_else(|| anyhow!("MCP tool {id} has no result JSON: {body}"))?;
        serde_json::from_str(text).context("decode actual MCP tool result JSON")
    };
    // Parser controls, not live-server fault observations: HTTP 200 alone,
    // wrong correlation, tool failure and missing JSON must not pass this gate.
    for invalid in [
        serde_json::json!({"jsonrpc":"2.0","id":10,"result":{"content":[{"text":"{}"}]},"error":{"code":-32603,"message":"Internal server error"}}),
        serde_json::json!({"jsonrpc":"2.0","id":11,"result":{"content":[{"text":"{}"}]}}),
        serde_json::json!({"jsonrpc":"2.0","id":10,"result":{"isError":true,"content":[{"text":"{}"}]}}),
        serde_json::json!({"jsonrpc":"2.0","id":10,"result":{}}),
    ] {
        assert!(tool_result(200, &invalid.to_string(), 10).is_err());
    }

    let outcome: Result<()> = (|| {
        // --- 1. Version and Schema Discovery ---
        let start = Instant::now();
        let (v_code, v_body) = http(rest_addr, "GET", "/api/v1/version")?;
        assert_eq!(v_code, 200);
        let v_json: serde_json::Value = serde_json::from_str(&v_body)?;
        assert_eq!(v_json["service_name"], "scriptbots-control");
        log_event(serde_json::json!({
            "schema": "scriptbots.e2e-experiment-checkpoint-artifact.v1",
            "transport": "rest",
            "phase": "discovery",
            "method": "GET",
            "path": "/api/v1/version",
            "status_code": v_code,
            "latency_ms": start.elapsed().as_millis(),
        }));

        let start = Instant::now();
        let (s_code, s_body) = http(rest_addr, "GET", "/api/v1/schema")?;
        assert_eq!(s_code, 200);
        let s_json: serde_json::Value = serde_json::from_str(&s_body)?;
        assert_eq!(s_json["mcp_tools"].as_array().map(|a| a.len()), Some(35));
        log_event(serde_json::json!({
            "schema": "scriptbots.e2e-experiment-checkpoint-artifact.v1",
            "transport": "rest",
            "phase": "discovery",
            "method": "GET",
            "path": "/api/v1/schema",
            "status_code": s_code,
            "latency_ms": start.elapsed().as_millis(),
        }));

        // --- 2. FastMCP Initialize and Tool Discovery ---
        let init_payload = br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"e2e-client","version":"1.0"}}}"#;
        let (init_code, _) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            init_payload,
            Some("application/json"),
        )?;
        assert_eq!(init_code, 200);

        let notif_payload = br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let (notif_code, _) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            notif_payload,
            Some("application/json"),
        )?;
        assert_eq!(notif_code, 202);

        let list_payload = br#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
        let (list_code, list_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            list_payload,
            Some("application/json"),
        )?;
        assert_eq!(list_code, 200);
        let list_json: serde_json::Value = serde_json::from_str(&list_body)?;
        let tools = list_json["result"]["tools"].as_array().expect("tools");
        assert_eq!(
            tools.len(),
            35,
            "FastMCP tools roster must have exactly 35 tools"
        );

        // --- 3. Fault Injection ---
        // 3a. Empty variants -> 400
        let bad_variants = br#"{"variants":[],"seeds":[1]}"#;
        let (bad_var_code, _) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/experiments",
            bad_variants,
            Some("application/json"),
        )?;
        assert_eq!(bad_var_code, 400);
        log_event(serde_json::json!({
            "schema": "scriptbots.e2e-experiment-checkpoint-artifact.v1",
            "transport": "rest",
            "phase": "fault_injection",
            "injected_fault": "empty_variants",
            "status_code": bad_var_code,
        }));

        // 3b. Invalid brain family -> 400
        let bad_brain = br#"{"variants":[{"variant_id":"bad","brain_family":"unknown_hyper_brain"}],"seeds":[1]}"#;
        let (bad_brain_code, _) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/experiments",
            bad_brain,
            Some("application/json"),
        )?;
        assert_eq!(bad_brain_code, 400);
        log_event(serde_json::json!({
            "schema": "scriptbots.e2e-experiment-checkpoint-artifact.v1",
            "transport": "rest",
            "phase": "fault_injection",
            "injected_fault": "unknown_brain_family",
            "status_code": bad_brain_code,
        }));

        // 3c. Non-existent experiment lookup -> 404
        let (not_found_code, _) = http(rest_addr, "GET", "/api/v1/experiments/exp_not_found_xyz")?;
        assert_eq!(not_found_code, 404);

        // 3d. Path traversal artifact download -> 400 or 404
        let (trav_code, _) = http(
            rest_addr,
            "GET",
            "/api/v1/artifacts/..%2F..%2Fetc%2Fpasswd/download",
        )?;
        assert!(trav_code == 400 || trav_code == 404);

        // 3e. Missing artifact download -> 404
        let (missing_art_code, _) = http(
            rest_addr,
            "GET",
            "/api/v1/artifacts/missing_artifact_xyz/download",
        )?;
        assert_eq!(missing_art_code, 404);

        // --- 4. Happy Path: Experiment Lifecycle ---
        let exp_payload = serde_json::json!({
            "description": "real process batch",
            "variants": [
                { "variant_id": "mlp_std", "brain_family": "mlp" }
            ],
            "seeds": [1, 2],
            "ticks_per_run": 5,
            "idempotency_key": "real-proc-exp-001"
        });
        let exp_bytes = serde_json::to_vec(&exp_payload)?;
        let (exp_code, exp_resp) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/experiments",
            &exp_bytes,
            Some("application/json"),
        )?;
        assert_eq!(exp_code, 201, "exp response: {exp_resp}");
        let exp_json: serde_json::Value = serde_json::from_str(&exp_resp)?;
        let exp_id = exp_json["experiment_id"]
            .as_str()
            .expect("experiment_id")
            .to_string();

        let (exp_st_code, _) = http(rest_addr, "GET", &format!("/api/v1/experiments/{exp_id}"))?;
        assert_eq!(exp_st_code, 200);

        // MCP experiment_status
        let mcp_st_payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "experiment_status",
                "arguments": { "experiment_id": exp_id }
            }
        });
        let (mcp_st_code, mcp_st_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&mcp_st_payload)?,
            Some("application/json"),
        )?;
        assert_eq!(mcp_st_code, 200);
        let mcp_status = tool_result(mcp_st_code, &mcp_st_body, 10)?;
        assert_eq!(mcp_status["experiment_id"], exp_id);
        assert_eq!(mcp_status["total_runs"], exp_json["total_runs"]);

        let retry_payload = serde_json::json!({
            "jsonrpc":"2.0", "id":12, "method":"tools/call",
            "params":{"name":"experiment_create","arguments":exp_payload}
        });
        let (retry_code, retry_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&retry_payload)?,
            Some("application/json"),
        )?;
        let retried = tool_result(retry_code, &retry_body, 12)?;
        assert_eq!(retried["experiment_id"], exp_id);
        assert_eq!(retried["plan_digest"], exp_json["plan_digest"]);

        // Cancel experiment
        let (cancel_code, cancel_resp) = http(
            rest_addr,
            "POST",
            &format!("/api/v1/experiments/{exp_id}/cancel"),
        )?;
        assert_eq!(cancel_code, 200);
        let cancel_json: serde_json::Value = serde_json::from_str(&cancel_resp)?;
        // Cancellation is observed by the runner between waves, so a job that is still
        // executing reports "cancelling". A 2-seed x 5-tick job may already have finished,
        // so the terminal state is "cancelled" or "completed" -- never still running.
        let cancel_status = cancel_json["status"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        assert!(
            matches!(
                cancel_status.as_str(),
                "cancelling" | "cancelled" | "completed"
            ),
            "unexpected status after cancel: {cancel_json}"
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        let terminal = loop {
            let (code, body) = http(rest_addr, "GET", &format!("/api/v1/experiments/{exp_id}"))?;
            assert_eq!(code, 200);
            let status: serde_json::Value = serde_json::from_str(&body)?;
            let label = status["status"].as_str().unwrap_or_default().to_owned();
            if label == "cancelled" || label == "completed" {
                break label;
            }
            assert!(
                matches!(label.as_str(), "cancelling" | "running" | "pending"),
                "experiment left the cancel path through {label}: {status}"
            );
            assert!(
                Instant::now() < deadline,
                "experiment still {label} 60 s after cancel"
            );
            std::thread::sleep(Duration::from_millis(100));
        };
        assert!(terminal == "cancelled" || terminal == "completed");

        // Resume experiment via MCP
        let mcp_res_payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "experiment_resume",
                "arguments": { "experiment_id": exp_id }
            }
        });
        let (mcp_res_code, mcp_res_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&mcp_res_payload)?,
            Some("application/json"),
        )?;
        assert_eq!(mcp_res_code, 200);
        if terminal == "cancelled" {
            let resumed = tool_result(mcp_res_code, &mcp_res_body, 11)?;
            assert_eq!(resumed["experiment_id"], exp_id);
        } else {
            let refused: serde_json::Value = serde_json::from_str(&mcp_res_body)?;
            assert_eq!(refused["id"], 11);
            assert!(refused["error"].is_null(), "{mcp_res_body}");
            assert_eq!(refused["result"]["isError"], true, "{mcp_res_body}");
            assert!(
                refused["result"]["content"][0]["text"]
                    .as_str()
                    .is_some_and(|text| text.contains("no pending runs")),
                "{mcp_res_body}"
            );
        }

        let completion_deadline = Instant::now() + Duration::from_secs(60);
        let completed = loop {
            let (code, body) = http(rest_addr, "GET", &format!("/api/v1/experiments/{exp_id}"))?;
            assert_eq!(code, 200, "{body}");
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if status["status"] == "completed" {
                break status;
            }
            assert!(
                matches!(status["status"].as_str(), Some("running" | "pending")),
                "{status}"
            );
            assert!(
                Instant::now() < completion_deadline,
                "actual completion: {status}"
            );
            std::thread::sleep(Duration::from_millis(100));
        };
        let expected_runs = exp_payload["seeds"]
            .as_array()
            .expect("declared seeds")
            .len()
            * exp_payload["variants"]
                .as_array()
                .expect("declared variants")
                .len();
        assert_eq!(
            completed["total_runs"].as_u64(),
            Some(u64::try_from(expected_runs)?)
        );
        assert_eq!(completed["completed_runs"], completed["total_runs"]);
        assert_eq!(completed["failed_runs"], 0);
        let runs = completed["runs"].as_array().expect("actual runs");
        assert_eq!(runs.len(), expected_runs);
        let mut run_ids = std::collections::BTreeSet::new();
        let mut digests = std::collections::BTreeSet::new();
        for run in runs {
            assert_eq!(run["state"], "completed");
            assert_eq!(run["total_ticks"], exp_payload["ticks_per_run"]);
            assert!(run_ids.insert(run["run_id"].as_str().expect("run identity")));
            let digest = run["final_digest"].as_str().expect("actual final digest");
            assert!(!digest.is_empty());
            assert!(digests.insert(digest), "different declared seeds: {run}");
        }
        for variant in exp_payload["variants"]
            .as_array()
            .expect("declared variants")
        {
            for seed in exp_payload["seeds"].as_array().expect("declared seeds") {
                assert_eq!(
                    runs.iter()
                        .filter(|run| {
                            run["variant_id"] == variant["variant_id"] && run["seed"] == *seed
                        })
                        .count(),
                    1,
                    "exactly one completed run per declared variant and seed"
                );
            }
        }
        log_event(
            serde_json::json!({"phase":"completed_experiment", "status":completed,
            "retry_experiment_id":retried["experiment_id"], "terminal_before_resume":terminal}),
        );

        // List experiments
        let (exp_list_code, exp_list_body) =
            http(rest_addr, "GET", "/api/v1/experiments?limit=10")?;
        assert_eq!(exp_list_code, 200);
        let experiment_list: serde_json::Value = serde_json::from_str(&exp_list_body)?;
        let experiments_count = experiment_list["total"]
            .as_u64()
            .expect("observed experiment count");
        assert_eq!(
            experiments_count, 1,
            "the actual created experiment is listed"
        );

        // Reconstruct the completed portable bundles exclusively from API bytes.
        // Local source files are an independent byte comparison, not the source
        // of the downloaded manifest or its declared file set.
        let (catalog_code, catalog_body) = http(rest_addr, "GET", "/api/v1/artifacts?limit=100")?;
        assert_eq!(catalog_code, 200, "{catalog_body}");
        let catalog: serde_json::Value = serde_json::from_str(&catalog_body)?;
        let catalog_request = serde_json::json!({
            "jsonrpc":"2.0", "id":13, "method":"tools/call",
            "params":{"name":"artifact_list","arguments":{"limit":100}}
        });
        let (code, body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&catalog_request)?,
            Some("application/json"),
        )?;
        assert_eq!(tool_result(code, &body, 13)?, catalog);
        assert_eq!(catalog["has_more"], false);
        let mut downloaded_files = Vec::new();
        let mut verified_experiments = Vec::new();
        for run in runs {
            let run_id = run["run_id"].as_str().expect("run identity");
            assert_eq!(std::path::Path::new(run_id).components().count(), 1);
            assert!(
                std::path::Path::new(run_id)
                    .components()
                    .all(|part| matches!(part, std::path::Component::Normal(_)))
            );
            let prefix = format!("experiments/{exp_id}/{run_id}/");
            let source = std::path::Path::new(run["bundle_path"].as_str().expect("source bundle"));
            let downloaded = run_dir.join("downloaded-experiments").join(run_id);
            let mut paths = std::collections::BTreeSet::new();
            for metadata in catalog["items"].as_array().expect("actual catalog") {
                let relative = metadata["relative_path"].as_str().expect("artifact path");
                let Some(path) = relative.strip_prefix(&prefix) else {
                    continue;
                };
                assert!(
                    std::path::Path::new(path)
                        .components()
                        .all(|part| matches!(part, std::path::Component::Normal(_)))
                );
                assert!(
                    paths.insert(path.to_owned()),
                    "duplicate catalog file: {relative}"
                );
                let id = metadata["artifact_id"].as_str().expect("artifact identity");
                let (code, bytes) = http_with_body_raw(
                    rest_addr,
                    "GET",
                    &format!("/api/v1/artifacts/{id}/download"),
                    &[],
                    None,
                )?;
                assert_eq!(code, 200, "{metadata}");
                assert_eq!(bytes, std::fs::read(source.join(path))?);
                assert_eq!(
                    metadata["byte_size"].as_u64(),
                    Some(u64::try_from(bytes.len())?)
                );
                let sha256 = scriptbots_app::control::compute_sha256(&bytes);
                let blake3 = scriptbots_app::control::compute_blake3(&bytes);
                assert_eq!(metadata["checksum_sha256"], sha256);
                assert_eq!(metadata["checksum_blake3"], blake3);
                let request = serde_json::json!({
                    "jsonrpc":"2.0", "id":14, "method":"tools/call",
                    "params":{"name":"artifact_get","arguments":{"artifact_id":id}}
                });
                let (code, body) = http_with_body(
                    mcp_addr,
                    "POST",
                    "/mcp",
                    &serde_json::to_vec(&request)?,
                    Some("application/json"),
                )?;
                assert_eq!(&tool_result(code, &body, 14)?, metadata);
                let destination = downloaded.join(path);
                std::fs::create_dir_all(destination.parent().expect("download parent"))?;
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(destination)?
                    .write_all(&bytes)?;
                downloaded_files.push(serde_json::json!({"run_id":run_id,"artifact_id":id,
                    "relative_path":relative,"byte_size":bytes.len(),"sha256":sha256,"blake3":blake3}));
            }
            let manifest: scriptbots_storage::RunBundleV1 =
                serde_json::from_slice(&std::fs::read(downloaded.join("bundle_manifest.json"))?)?;
            let required: std::collections::BTreeSet<_> =
                std::iter::once("bundle_manifest.json".to_owned())
                    .chain(
                        manifest
                            .artifacts
                            .iter()
                            .map(|entry| entry.relative_path.clone()),
                    )
                    .collect();
            assert_eq!(paths, required, "actual manifest's complete file set");
            let final_cuts = manifest
                .artifacts
                .iter()
                .filter(|entry| entry.artifact_type == "experiment-final-checkpoint")
                .collect::<Vec<_>>();
            assert_eq!(final_cuts.len(), 1, "exactly one portable final owner cut");
            let final_cut = std::fs::read(downloaded.join(&final_cuts[0].relative_path))?;
            assert_eq!(
                final_cut,
                std::fs::read(
                    source
                        .parent()
                        .context("experiment output directory")?
                        .join(format!("{run_id}.checkpoint")),
                )?,
                "API bytes must contain the actual sealed final owner cut"
            );
            let verified = scriptbots_storage::verify_run_bundle(&downloaded)?;
            assert_eq!(Some(verified.max_tick), run["total_ticks"].as_u64());
            let evidence: serde_json::Value =
                serde_json::from_slice(&std::fs::read(downloaded.join("evidence/run.json"))?)?;
            assert_eq!(evidence["experiment_id"], exp_id);
            assert_eq!(evidence["plan_digest"], completed["plan_digest"]);
            for field in [
                "run_id",
                "variant_id",
                "brain_family",
                "seed",
                "total_ticks",
                "final_digest",
            ] {
                assert_eq!(
                    evidence[field], run[field],
                    "downloaded science observation: {field}"
                );
            }
            let cli = Command::new(binary())
                .arg("--verify-bundle")
                .arg(&downloaded)
                .output()?;
            std::fs::write(
                run_dir.join(format!("{run_id}.verify.stdout.log")),
                &cli.stdout,
            )?;
            std::fs::write(
                run_dir.join(format!("{run_id}.verify.stderr.log")),
                &cli.stderr,
            )?;
            assert!(
                cli.status.success(),
                "standalone experiment CLI verification: {}\n{}",
                cli.status,
                String::from_utf8_lossy(&cli.stderr)
            );
            let cli_stdout = String::from_utf8(cli.stdout)?;
            assert!(
                cli_stdout.contains("Verified run bundle V1"),
                "{cli_stdout}"
            );
            assert!(
                cli_stdout.contains(&format!(
                    "Scientific final state: restored; tick={};",
                    verified.max_tick
                )),
                "{cli_stdout}"
            );
            assert!(
                cli_stdout.contains(&format!("digest={}", run["final_digest"].as_str().unwrap())),
                "{cli_stdout}"
            );
            let forged = run_dir.join("forged-downloads").join(run_id);
            let actual_digest = evidence["final_digest"]
                .as_str()
                .context("observed final digest")?;
            let false_digest = format!(
                "{:0width$x}",
                u64::from_str_radix(actual_digest, 16)?.wrapping_add(1),
                width = size_of::<u64>() * 2
            );
            assert_ne!(actual_digest, false_digest);
            let mut forged_manifest = manifest.clone();
            for entry in &mut forged_manifest.artifacts {
                let mut bytes = std::fs::read(downloaded.join(&entry.relative_path))?;
                if entry.artifact_type == "experiment-run-evidence" {
                    let mut changed = evidence.clone();
                    changed["final_digest"] = serde_json::json!(false_digest);
                    bytes = serde_json::to_vec(&changed)?;
                } else if entry.artifact_type == "experiment-summary" {
                    let summary = String::from_utf8(bytes)?;
                    assert!(summary.contains(actual_digest));
                    bytes = summary.replace(actual_digest, &false_digest).into_bytes();
                }
                let destination = forged.join(&entry.relative_path);
                std::fs::create_dir_all(destination.parent().context("forged artifact parent")?)?;
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(destination)?
                    .write_all(&bytes)?;
                entry.bytes_len = u64::try_from(bytes.len())?;
                entry.blake3_hex = scriptbots_app::control::compute_blake3(&bytes);
            }
            std::fs::write(
                forged.join("bundle_manifest.json"),
                serde_json::to_vec(&forged_manifest)?,
            )?;
            scriptbots_storage::verify_run_bundle(&forged)
                .context("forged reports must still pass actual artifact integrity checks")?;
            let refused = Command::new(binary())
                .arg("--verify-bundle")
                .arg(&forged)
                .output()?;
            std::fs::write(forged.join("verify.stdout.log"), &refused.stdout)?;
            std::fs::write(forged.join("verify.stderr.log"), &refused.stderr)?;
            println!(
                "CLI_FORGED_FINAL_DIGEST: {}",
                serde_json::json!({"run_id":run_id,"actual_digest":actual_digest,
                    "reported_digest":false_digest,"artifact_integrity":"pass",
                    "cli_exit_code":refused.status.code(),"directory":forged})
            );
            assert!(
                !refused.status.success(),
                "offline CLI must recompute final science instead of admitting byte-valid forged reports: {}",
                String::from_utf8_lossy(&refused.stdout)
            );
            assert!(
                String::from_utf8_lossy(&refused.stderr)
                    .contains("computed scientific digest differs from the reported result"),
                "forged-report refusal must observe the actual digest mismatch: {}",
                String::from_utf8_lossy(&refused.stderr)
            );
            verified_experiments.push(serde_json::json!({"run_id":run_id,
                "directory":downloaded,"max_tick":verified.max_tick,"file_count":paths.len(),
                "cli_exit_code":cli.status.code(),"cli_stdout":cli_stdout}));
        }
        assert_eq!(
            catalog["total"].as_u64(),
            Some(u64::try_from(downloaded_files.len())?)
        );
        assert_eq!(verified_experiments.len(), expected_runs);

        // Fault the real completed status, preserve it, then prove both transports
        // refuse it and read the exact original again after restoration.
        let state_file = std::path::Path::new(runs[0]["bundle_path"].as_str().expect("bundle"))
            .parent()
            .expect("experiment root")
            .join("status.json");
        let original = std::fs::read(&state_file)?;
        std::fs::copy(&state_file, state_file.with_extension("preserved-original"))?;
        let persisted: serde_json::Value = serde_json::from_slice(&original)?;
        let mut status_faults = Vec::new();
        for (pointer, replacement, reason) in [
            ("/schema_version", serde_json::json!(0), "schema_version"),
            (
                "/experiment_id",
                serde_json::json!("foreign-experiment"),
                "experiment_id",
            ),
            ("/completed_runs", serde_json::json!(0), "derived counters"),
        ] {
            let mut changed = persisted.clone();
            let field = changed.pointer_mut(pointer).expect("actual status field");
            assert_ne!(*field, replacement);
            *field = replacement;
            let changed = serde_json::to_vec(&changed)?;
            std::fs::write(&state_file, &changed)?;
            let mut rest_codes = Vec::new();
            for path in [
                format!("/api/v1/experiments/{exp_id}"),
                "/api/v1/experiments?limit=10".to_owned(),
            ] {
                let (code, body) = http(rest_addr, "GET", &path)?;
                assert_eq!(code, 500, "{pointer}: {body}");
                assert!(body.contains(reason), "{pointer}: {body}");
                rest_codes.push(code);
            }
            let mut mcp_codes = Vec::new();
            for (name, arguments) in [
                (
                    "experiment_status",
                    serde_json::json!({"experiment_id":exp_id}),
                ),
                ("experiment_list", serde_json::json!({"limit":10})),
            ] {
                let request = serde_json::json!({"jsonrpc":"2.0","id":15,"method":"tools/call",
                    "params":{"name":name,"arguments":arguments}});
                let (code, body) = http_with_body(
                    mcp_addr,
                    "POST",
                    "/mcp",
                    &serde_json::to_vec(&request)?,
                    Some("application/json"),
                )?;
                assert_eq!(code, 200, "{pointer}: {body}");
                let refused: serde_json::Value = serde_json::from_str(&body)?;
                assert_eq!(refused["id"], 15);
                assert!(refused.get("result").is_none(), "{body}");
                assert_eq!(refused["error"]["code"], -32603, "{body}");
                assert_eq!(
                    refused["error"]["message"], "Internal server error",
                    "{body}"
                );
                mcp_codes.push(
                    refused["error"]["code"]
                        .as_i64()
                        .expect("actual error code"),
                );
            }
            assert_eq!(std::fs::read(&state_file)?, changed);
            status_faults.push(serde_json::json!({"field":pointer,"rest_codes":rest_codes,
                "mcp_codes":mcp_codes,"input_sha256":scriptbots_app::control::compute_sha256(&changed)}));
        }
        std::fs::write(&state_file, &original)?;
        let (code, body) = http(rest_addr, "GET", &format!("/api/v1/experiments/{exp_id}"))?;
        assert_eq!(code, 200);
        let restored: serde_json::Value = serde_json::from_str(&body)?;
        assert_eq!(restored["runs"], completed["runs"]);
        assert_eq!(restored["plan_digest"], completed["plan_digest"]);
        let (code, body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&mcp_st_payload)?,
            Some("application/json"),
        )?;
        let restored_mcp = tool_result(code, &body, 10)?;
        assert_eq!(restored_mcp["runs"], completed["runs"]);
        assert_eq!(restored_mcp["plan_digest"], completed["plan_digest"]);
        assert_eq!(std::fs::read(&state_file)?, original);
        log_event(
            serde_json::json!({"phase":"experiment_delivery", "files":downloaded_files,
            "verified_bundles":verified_experiments,"status_faults":status_faults}),
        );

        // --- 5. Checkpoint and Artifact Lifecycle ---
        // A checkpoint is a real core capture: the owner answers it only at a quiescent
        // persistence boundary. A paused world between persistence ticks never reaches one
        // by itself, so the owner flushes the partial tail and answers once it is journaled.
        // A debug build on a loaded host can run with its journal permanently full, so pause
        // and let the journal drain first -- the way an operator snapshots a busy run.
        let (pause_code, pause_body) = http(rest_addr, "POST", "/api/control/pause")?;
        assert_eq!(pause_code, 200, "pause before checkpoint: {pause_body}");
        let pause_id = json_str(&pause_body, "command_id")
            .ok_or_else(|| anyhow!("pause response carried no command_id: {pause_body}"))?;
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{pause_id}"))?;
            if code == 200 && json_str(&body, "application_state").as_deref() == Some("applied") {
                break;
            }
            assert!(Instant::now() < deadline, "pause never applied: {body}");
            std::thread::sleep(Duration::from_millis(50));
        }
        // Operator commands that change science, applied while paused: replay from tick zero
        // must re-apply both at this tick or diverge (bd-1leq). They apply before the step
        // below, which the host processes in admission order.
        for (path, body) in [
            (
                "/api/control/intervene",
                &br#"{"intervention":{"kind":"bloom","region":{"shape":"all"},"amount":0.2}}"#[..],
            ),
            (
                "/api/knobs/apply",
                &br#"{"updates":[{"path":"food_growth_rate","value":0.002}]}"#[..],
            ),
        ] {
            let (code, response) =
                http_with_body(rest_addr, "POST", path, body, Some("application/json"))?;
            assert!(matches!(code, 200 | 202), "{path} ({code}): {response}");
        }

        // A debug build can pause before its first tick; one step puts the paused world
        // strictly between persistence ticks however fast or slow this host is.
        let (step_code, step_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/control/step",
            b"{\"count\":1}",
            Some("application/json"),
        )?;
        assert_eq!(step_code, 200, "step before checkpoint: {step_body}");
        let step_id = json_str(&step_body, "command_id")
            .ok_or_else(|| anyhow!("step response carried no command_id: {step_body}"))?;
        loop {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{step_id}"))?;
            if code == 200 && json_str(&body, "application_state").as_deref() == Some("applied") {
                break;
            }
            assert!(Instant::now() < deadline, "step never applied: {body}");
            std::thread::sleep(Duration::from_millis(50));
        }
        loop {
            let (code, body) = http(rest_addr, "GET", "/api/status")?;
            let status: serde_json::Value = serde_json::from_str(&body)?;
            if code == 200 && status["health"]["state"] == "healthy" {
                break;
            }
            assert!(Instant::now() < deadline, "journal never drained: {body}");
            std::thread::sleep(Duration::from_millis(100));
        }
        let chk_payload = serde_json::json!({
            "description": "real process checkpoint",
            "idempotency_key": "real-proc-chk-001"
        });
        let (chk_code, chk_resp) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/checkpoints",
            &serde_json::to_vec(&chk_payload)?,
            Some("application/json"),
        )?;
        assert_eq!(chk_code, 201, "chk response: {chk_resp}");
        let chk_json: serde_json::Value = serde_json::from_str(&chk_resp)?;
        let chk_tick = chk_json["tick"].as_u64().expect("checkpoint tick");
        assert!(
            chk_tick > 0 && !chk_tick.is_multiple_of(u64::from(MID_CADENCE_INTERVAL)),
            "checkpoint at tick {chk_tick} is not between persistence ticks, so it did not \
             exercise the paused-flush path"
        );
        let chk_id = chk_json["checkpoint_id"]
            .as_str()
            .expect("chk id")
            .to_string();
        let expected_sha256 = chk_json["checksum_sha256"]
            .as_str()
            .expect("sha256")
            .to_string();
        let expected_blake3 = chk_json["checksum_blake3"]
            .as_str()
            .expect("blake3")
            .to_string();

        let (chk_get_code, _) = http(rest_addr, "GET", &format!("/api/v1/checkpoints/{chk_id}"))?;
        assert_eq!(chk_get_code, 200);

        let (art_get_code, _) = http(rest_addr, "GET", &format!("/api/v1/artifacts/{chk_id}"))?;
        assert_eq!(art_get_code, 200);

        // Download raw artifact bytes
        let (dl_code, dl_bytes) = http_with_body_raw(
            rest_addr,
            "GET",
            &format!("/api/v1/artifacts/{chk_id}/download"),
            &[],
            None,
        )?;
        assert_eq!(dl_code, 200);
        assert!(
            !dl_bytes.is_empty(),
            "downloaded artifact bytes must not be empty"
        );

        let computed_sha256 = scriptbots_app::control::compute_sha256(&dl_bytes);
        let computed_blake3 = scriptbots_app::control::compute_blake3(&dl_bytes);
        assert_eq!(
            computed_sha256, expected_sha256,
            "sha256 checksum verification failed"
        );
        assert_eq!(
            computed_blake3, expected_blake3,
            "blake3 checksum verification failed"
        );

        let decoded_cp = scriptbots_core::WorldCheckpointV1::decode(&dl_bytes)
            .expect("downloaded artifact must decode as a valid WorldCheckpointV1");
        assert_eq!(
            decoded_cp.tick().0,
            chk_json["tick"].as_u64().expect("checkpoint tick")
        );

        // The second real capture uses MCP, sharing the REST service's actual budget.
        let mcp_checkpoint_request = serde_json::json!({
            "jsonrpc": "2.0", "id": 90, "method": "tools/call",
            "params": {"name": "checkpoint_create", "arguments": {
                "description": "MCP checkpoint é🦀", "idempotency_key": "real-proc-chk-002"
            }}
        });
        let (mcp_checkpoint_code, mcp_checkpoint_body) = http_with_body(
            mcp_addr,
            "POST",
            "/mcp",
            &serde_json::to_vec(&mcp_checkpoint_request)?,
            Some("application/json"),
        )?;
        assert_eq!(mcp_checkpoint_code, 200, "{mcp_checkpoint_body}");
        let mcp_checkpoint_result: serde_json::Value = serde_json::from_str(&mcp_checkpoint_body)?;
        assert!(
            mcp_checkpoint_result["error"].is_null(),
            "{mcp_checkpoint_body}"
        );
        let mcp_checkpoint: serde_json::Value = serde_json::from_str(
            mcp_checkpoint_result["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP checkpoint metadata"),
        )?;
        let mcp_checkpoint_id = mcp_checkpoint["checkpoint_id"]
            .as_str()
            .expect("second identity");
        assert_ne!(mcp_checkpoint_id, chk_id);
        assert_eq!(mcp_checkpoint["tick"].as_u64(), Some(chk_tick));
        let (second_code, second_bytes) = http_with_body_raw(
            rest_addr,
            "GET",
            &format!("/api/v1/artifacts/{mcp_checkpoint_id}/download"),
            &[],
            None,
        )?;
        assert_eq!(second_code, 200);
        assert_eq!(
            scriptbots_app::control::compute_blake3(&second_bytes),
            mcp_checkpoint["checksum_blake3"]
                .as_str()
                .expect("MCP BLAKE3")
        );
        assert_eq!(
            scriptbots_app::control::compute_sha256(&second_bytes),
            mcp_checkpoint["checksum_sha256"]
                .as_str()
                .expect("MCP SHA-256")
        );
        assert_eq!(
            second_bytes, dl_bytes,
            "paused captures must encode the same scientific boundary"
        );

        let (usage_code, usage_body) = http(rest_addr, "GET", "/api/v1/checkpoints")?;
        assert_eq!(usage_code, 200, "{usage_body}");
        let usage: serde_json::Value = serde_json::from_str(&usage_body)?;
        let retained_bytes = u64::try_from(dl_bytes.len() + second_bytes.len())?;
        let retention = &usage["retention"];
        for field in [
            "max_count",
            "file_count",
            "observed_file_count_high_water",
            "sql_count",
            "request_entries",
        ] {
            assert_eq!(
                retention[field].as_u64(),
                Some(2),
                "actual {field}: {usage_body}"
            );
        }
        assert_eq!(retention["file_bytes"].as_u64(), Some(retained_bytes));
        assert_eq!(
            retention["observed_file_bytes_high_water"].as_u64(),
            Some(retained_bytes)
        );
        assert_eq!(retention["pending_entries"].as_u64(), Some(0));
        assert_eq!(retention["payload_cache_bytes"].as_u64(), Some(0));
        assert!(retention["inventory_error"].is_null(), "{usage_body}");
        assert!(retention["sql_usage_error"].is_null(), "{usage_body}");
        assert!(
            retention["sql_bytes"]
                .as_u64()
                .expect("actual SQL byte observation")
                > retained_bytes
        );
        assert!(
            retention["sql_bytes"].as_u64().expect("SQL bytes")
                <= retention["max_bytes"].as_u64().expect("declared bytes")
        );

        // Exact retries succeed at capacity, whereas a changed keyed request conflicts.
        let (retry_code, retry_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/checkpoints",
            &serde_json::to_vec(&chk_payload)?,
            Some("application/json"),
        )?;
        assert_eq!(retry_code, 201, "{retry_body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&retry_body)?,
            chk_json
        );
        let changed =
            serde_json::json!({"description": "changed", "idempotency_key": "real-proc-chk-001"});
        let (collision_code, collision_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/v1/checkpoints",
            &serde_json::to_vec(&changed)?,
            Some("application/json"),
        )?;
        assert_eq!(collision_code, 409, "{collision_body}");
        let refusals: Vec<_> = (0..4)
            .map(|index| {
                std::thread::spawn(move || {
                    http_with_body(
                        rest_addr,
                        "POST",
                        "/api/v1/checkpoints",
                        format!("{{\"idempotency_key\":\"exhausted-{index}\"}}").as_bytes(),
                        Some("application/json"),
                    )
                })
            })
            .collect();
        for refusal in refusals {
            let (code, body) = refusal.join().expect("quota caller joined")?;
            assert_eq!(code, 507, "{body}");
            log_event(
                serde_json::json!({"transport": "rest", "phase": "checkpoint_quota", "code": code, "body": body}),
            );
        }
        let (_, after_body) = http(rest_addr, "GET", "/api/v1/checkpoints")?;
        let after: serde_json::Value = serde_json::from_str(&after_body)?;
        assert_eq!(
            after, usage,
            "refusals/retry must not add files, rows or metadata"
        );
        assert_eq!(
            std::fs::read_dir(&artifacts_dir)?
                .filter_map(Result::ok)
                .filter(|entry| entry
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "bin"))
                .count(),
            2
        );
        log_event(
            serde_json::json!({"phase": "checkpoint_retention", "usage": after,
            "rest_checkpoint": chk_json, "mcp_checkpoint": mcp_checkpoint}),
        );
        println!("CHECKPOINT_RETENTION_OBSERVED: {after_body}");

        let (catalog_code, catalog_body) = http(rest_addr, "GET", "/api/v1/artifacts?limit=100")?;
        assert_eq!(catalog_code, 200, "{catalog_body}");
        let final_catalog: serde_json::Value = serde_json::from_str(&catalog_body)?;
        assert_eq!(final_catalog["has_more"], false);
        assert_eq!(
            final_catalog["total"].as_u64(),
            Some(
                u64::try_from(downloaded_files.len())?
                    + retention["file_count"]
                        .as_u64()
                        .expect("observed checkpoint files")
            )
        );

        let db = std::fs::read_dir(run_dir.join("runs"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .find(|path| path.extension().is_some_and(|ext| ext == "sqlite"))
            .ok_or_else(|| anyhow!("server run left no database under runs/"))?;
        let live_export = Command::new(binary())
            .arg("--create-bundle")
            .arg(&db)
            .arg("--bundle-output")
            .arg(run_dir.join("live-export-refused"))
            .output()?;
        println!(
            "LIVE_EXPORT_REFUSAL: {}\n{}",
            live_export.status,
            String::from_utf8_lossy(&live_export.stderr)
        );
        assert!(
            !live_export.status.success(),
            "live writer export must be refused"
        );
        assert!(
            String::from_utf8_lossy(&live_export.stderr).contains("OS lease"),
            "live export must fail for the real writer lease: {}",
            String::from_utf8_lossy(&live_export.stderr)
        );
        assert!(
            !run_dir.join("live-export-refused").exists(),
            "refusal must precede destination creation"
        );

        let (status_code, status_body) = http(rest_addr, "GET", "/api/status")?;
        assert_eq!(
            status_code, 200,
            "controls/status remain available at exhaustion: {status_body}"
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&status_body)?["tick"].as_u64(),
            Some(chk_tick)
        );
        let (step_code, step_body) = http_with_body(
            rest_addr,
            "POST",
            "/api/control/step",
            b"{\"count\":1}",
            Some("application/json"),
        )?;
        assert_eq!(
            step_code, 200,
            "science step at checkpoint exhaustion: {step_body}"
        );
        let step_id = json_str(&step_body, "command_id").expect("step identity");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let (code, body) = http(rest_addr, "GET", &format!("/api/control/status/{step_id}"))?;
            if code == 200 && json_str(&body, "application_state").as_deref() == Some("applied") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "science step never applied at exhaustion: {body}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        let (_, advanced_body) = http(rest_addr, "GET", "/api/status")?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&advanced_body)?["tick"].as_u64(),
            Some(chk_tick + 1),
            "science must advance exactly once at exhaustion"
        );
        println!("QUOTA_SCIENCE_ADVANCE: {advanced_body}");

        // --- 6. Shutdown and Cleanup Verification ---
        let (shut_code, _) = http(rest_addr, "POST", "/api/control/shutdown")?;
        assert_eq!(shut_code, 200);

        let mut child = guard.0.take().unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(15);
        let mut exited = false;
        while Instant::now() < wait_deadline {
            if let Some(exit) = child.try_wait()? {
                assert!(exit.success(), "ordered shutdown failed: {exit}");
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if !exited {
            let _ = child.kill();
        }
        let shutdown_exit = child.wait()?;
        assert!(exited, "server did not finish its ordered shutdown");
        assert!(shutdown_exit.success(), "ordered shutdown: {shutdown_exit}");

        // --- 7. The run, paused-checkpoint flush included, replays exactly ---
        // The flush cut an off-cadence batch and replay ordinals are batch-relative, so this
        // fails unless replay mirrors the recorded boundaries; the shutdown tail carries the
        // final digest, so it is not vacuous either.
        let replay = Command::new(binary())
            .arg("--replay-db")
            .arg(&db)
            .args(["--rng-seed", &CHECKPOINT_RUN_SEED.to_string()])
            .args([
                "--set",
                &format!("persistence_interval={MID_CADENCE_INTERVAL}"),
            ])
            .env("RUST_LOG", "warn")
            .current_dir(&run_dir)
            .output()?;
        let replay_stdout = String::from_utf8_lossy(&replay.stdout);
        assert!(
            replay.status.success() && replay_stdout.contains("Replay matched"),
            "replay of the checkpointed server run failed: {}\n{replay_stdout}\n{}",
            replay.status,
            String::from_utf8_lossy(&replay.stderr)
        );

        // Independent readers and separate CLI processes join API identities to durable rows.
        let reader = scriptbots_storage::StorageReader::open_finished(&db.to_string_lossy())?;
        let checkpoints = reader.load_checkpoints()?;
        assert_eq!(checkpoints.len(), 2);
        for (id, bytes) in [
            (chk_id.as_str(), &dl_bytes),
            (mcp_checkpoint_id, &second_bytes),
        ] {
            let row = checkpoints
                .iter()
                .find(|row| row.checkpoint_id == id)
                .expect("API checkpoint identity must exist in durable SQL");
            assert_eq!(row.world_checkpoint()?.encode()?, *bytes);
        }
        let sql_bytes = checkpoints.iter().try_fold(0_u64, |total, row| {
            u64::try_from(
                row.checkpoint_id.len()
                    + row.format.len()
                    + row.payload.len()
                    + row.payload_digest.len()
                    + row.metadata_json.len(),
            )
            .map(|bytes| total + bytes)
        })?;
        assert_eq!(retention["sql_bytes"].as_u64(), Some(sql_bytes));
        let manifest = reader.run_manifest()?;
        let watermarks = reader.persistence_watermarks()?;
        assert!(watermarks.admitted.is_some(), "nonempty production outbox");
        assert_eq!(watermarks.admitted, watermarks.applied);
        assert_eq!(watermarks.applied, watermarks.durable);
        let events = reader.load_replay_events()?;
        let ledger = reader.run_ledger_summary()?;
        assert!(ledger.tick_count > 0);
        assert!(!events.is_empty());
        reader.close()?;
        let bundle_dir = run_dir.join("finished-bundle");
        let exported = Command::new(binary())
            .arg("--create-bundle")
            .arg(&db)
            .arg("--bundle-output")
            .arg(&bundle_dir)
            .output()?;
        println!(
            "FINISHED_BUNDLE_CREATE: {}\n{}\n{}",
            exported.status,
            String::from_utf8_lossy(&exported.stdout),
            String::from_utf8_lossy(&exported.stderr)
        );
        assert!(exported.status.success(), "finished export must succeed");
        let verified = Command::new(binary())
            .arg("--verify-bundle")
            .arg(&bundle_dir)
            .output()?;
        println!(
            "FINISHED_BUNDLE_VERIFY: {}\n{}\n{}",
            verified.status,
            String::from_utf8_lossy(&verified.stdout),
            String::from_utf8_lossy(&verified.stderr)
        );
        assert!(
            verified.status.success(),
            "separate bundle verification must succeed"
        );
        let copied = scriptbots_storage::StorageReader::open_finished(
            &bundle_dir.join("run.db").to_string_lossy(),
        )?;
        assert_eq!(copied.run_manifest()?, manifest);
        assert_eq!(copied.load_checkpoints()?, checkpoints);
        assert_eq!(copied.load_replay_events()?, events);
        assert_eq!(copied.persistence_watermarks()?, watermarks);
        assert_eq!(copied.run_ledger_summary()?.tick_count, ledger.tick_count);
        copied.close()?;
        let bundle: scriptbots_storage::bundle::RunBundleV1 =
            serde_json::from_slice(&std::fs::read(bundle_dir.join("bundle_manifest.json"))?)?;
        assert_eq!(bundle.manifest, manifest);
        assert_eq!(
            bundle.digests.checkpoint_count,
            u64::try_from(checkpoints.len())?
        );
        assert_eq!(bundle.digests.event_count, u64::try_from(events.len())?);
        assert_eq!(
            bundle.digests.persistence_watermarks,
            Some(scriptbots_storage::bundle::RunBundleWatermarks::from(
                watermarks
            ))
        );
        log_event(
            serde_json::json!({"phase": "durable_bundle_readback", "run": manifest.run_id,
            "watermarks": scriptbots_storage::bundle::RunBundleWatermarks::from(watermarks),
            "checkpoint_count": checkpoints.len(),
            "sql_bytes": sql_bytes, "event_count": events.len(), "tick_count": ledger.tick_count,
            "bundle": bundle_dir}),
        );

        let persisted_manifest: serde_json::Value = serde_json::from_str(&manifest.manifest_json)?;
        let persisted_source = persisted_manifest["build"]["source_revision"].as_str();
        // The embedded identity also accepts a plain RCH commit stamp when
        // explicit ScriptBots source metadata is absent.
        let compiled_build = scriptbots_app::BuildProvenanceV0::current();
        assert_eq!(persisted_source, compiled_build.source_revision.as_deref());
        let fault_observations = [
            ("empty_variants", bad_var_code),
            ("unknown_brain_family", bad_brain_code),
            ("missing_experiment", not_found_code),
            ("artifact_path_traversal", trav_code),
            ("missing_artifact", missing_art_code),
        ];
        println!(
            "{}",
            serde_json::json!({
                "schema": "scriptbots.e2e-experiment-checkpoint-artifact.v3",
                "status": "pass", "binary": binary(), "mode": "server", "storage": "file",
                "tools_count": tools.len(), "experiments_count": experiments_count,
                "checkpoints_count": checkpoints.len(), "checkpoint_artifacts_count": retention["file_count"],
                "artifacts_count": final_catalog["total"],
                "experiment_delivery": {
                    "experiment_id":exp_id, "retry_experiment_id":retried["experiment_id"],
                    "expected_run_count":expected_runs, "status":completed,
                    "expected_ticks_per_run":exp_payload["ticks_per_run"],
                    "downloaded_files":downloaded_files,"verified_bundles":verified_experiments,
                    "status_faults":status_faults,"restored_rest":restored,"restored_mcp":restored_mcp,
                    "status_before_sha256":scriptbots_app::control::compute_sha256(&original),
                    "status_after_sha256":scriptbots_app::control::compute_sha256(&std::fs::read(&state_file)?),
                },
                "injected_faults_handled": fault_observations.len(), "fault_observations": fault_observations,
                "checksums_verified": true, "ordered_shutdown_exit_code": shutdown_exit.code(),
                "source_commit": persisted_source, "compiler_identity": option_env!("SCRIPTBOTS_RUSTC_VV"),
                "retained_root": run_dir, "run_id": manifest.run_id,
                "watermarks": scriptbots_storage::bundle::RunBundleWatermarks::from(watermarks),
                "bundle_directory": bundle_dir,
            })
        );

        Ok(())
    })();

    if let Err(ref e) = outcome {
        eprintln!("E2E TEST FAILED: {e:?}");
        if let Ok(lines) = server_log.lock() {
            eprintln!("=== SERVER STDERR ({} lines) ===", lines.len());
            for line in lines.iter().rev().take(50).rev() {
                eprintln!("{line}");
            }
        }
    }

    outcome
}
