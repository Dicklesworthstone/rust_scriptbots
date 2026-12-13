//! A real run must leave a provenance record behind.
//!
//! The former V1 run manifest was well-built and thoroughly tested and was NEVER WRITTEN by
//! the binary a user actually runs. Every claim about provenanced, reproducible
//! runs was therefore true of the library and false of the product: a user could
//! not tell which build, which seed, or which config produced a run directory.
//!
//! The current contract is stronger: a base `RunManifestV3` is registered in the
//! run database before tick zero, and the adjacent V3.6 sidecar supplements that
//! durable record with post-bootstrap evidence. These tests drive the real binary
//! and inspect both records on disk.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use scriptbots_app::{
    CHARACTERIZATION_TRACE_V2_SCHEMA, CharacterizationTraceV2, ManifestMaskError,
    NON_REPRODUCIBLE_MANIFEST_BLOCK, RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA, RUN_MANIFEST_V3_SCHEMA,
    RunManifestV3, SPREAD_FOUNDER_COUNT, canonical_json_value_bytes, mask_canonical_manifest_bytes,
};
use scriptbots_core::{Tick, rng_domains::AgentSubstreamProtocolV1, world_counters_digest_v1};
use scriptbots_runtime::RunId;
use scriptbots_storage::StorageReader;

const MANIFEST_BOOTSTRAP_TICKS: u64 = 2;

fn run_dir(label: &str) -> PathBuf {
    // ubs:ignore[rust.security.non-crypto-random] — unique test directory suffix, not a security token.
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let root = std::env::var_os("SCRIPTBOTS_TEST_ARTIFACT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = root.join(format!(
        "scriptbots_manifest_{label}_{}_{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("run dir");
    dir
}

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_scriptbots-app"))
}

fn launch(dir: &Path) -> std::process::Output {
    launch_with(dir, &[], &[])
}

/// Launch the real binary with extra env vars and CLI args.
fn launch_with(dir: &Path, envs: &[(&str, &str)], args: &[&str]) -> std::process::Output {
    let db = dir.join("run.sqlite");
    // `--profile-steps` exits BEFORE the world is bootstrapped, so it never reaches
    // the manifest. A headless terminal run does: it bootstraps the world, renders a
    // couple of frames into a test backend, and exits.
    let mut command = Command::new(binary());
    command
        // The test process can inherit this from its verifier (DSR deliberately
        // pins it). Each case below must control the resolver's environment
        // input explicitly or it is testing the verifier rather than the app.
        .env_remove("SCRIPTBOTS_MAX_THREADS")
        .env_remove("SCRIPTBOTS_SENSE_PARITY_REPORT")
        .env("SCRIPTBOTS_STORAGE_PATH", &db)
        .env("SCRIPTBOTS_RNG_SEED", "4242")
        // Preserve real control-server startup while allowing parallel test cases
        // to reserve distinct REST and MCP sockets atomically through the operating system.
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS_FRAMES", "2")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS", "1")
        .args(["--mode", "terminal", "--bootstrap-ticks"])
        .arg(MANIFEST_BOOTSTRAP_TICKS.to_string());
    for (key, value) in envs {
        command.env(key, value);
    }
    command.args(args);
    command.output().expect("the app binary runs")
}

fn manifest_of(output: &std::process::Output, dir: &Path) -> serde_json::Value {
    assert!(
        output.status.success(),
        "the run did not complete, so this test proves nothing.\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(dir.join("run.manifest.json")).expect("manifest exists");
    serde_json::from_slice(&bytes).expect("valid JSON")
}

fn characterization_trace_of(
    output: &std::process::Output,
    path: &Path,
) -> CharacterizationTraceV2 {
    assert!(
        output.status.success(),
        "the characterization run did not complete, so this test proves nothing.\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(path).expect("characterization trace exists");
    serde_json::from_slice(&bytes).expect("valid characterization trace JSON")
}

fn manifest_digest_for_test(manifest: &RunManifestV3) -> String {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let bytes = manifest
        .canonical_json_bytes()
        .expect("manifest has canonical JSON");
    let mut hash = OFFSET_BASIS;
    for byte in b"run-manifest-v3"
        .iter()
        .copied()
        .chain(std::iter::once(0))
        .chain(bytes.iter().copied())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("fnv1a64:{hash:016x}")
}

fn observed_science_pool_widths(output: &std::process::Output) -> Vec<usize> {
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    text.lines()
        .filter(|line| line.contains("observed science-step Rayon pool"))
        .map(|line| {
            line.split_once("rayon_threads=")
                .expect("science-step observation names its measured width")
                .1
                .split_whitespace()
                .next()
                .expect("measured width")
                .parse()
                .expect("numeric measured width")
        })
        .collect()
}

#[test]
fn build_compiler_identity_is_present_and_ignores_launch_time_spoofing() {
    let dir = run_dir("build_compiler_identity");
    println!("build compiler identity evidence: {}", dir.display());
    let runtime_spoof = "launch-time compiler identity must never describe this executable";
    let output = launch_with(&dir, &[("SCRIPTBOTS_RUSTC_VV", runtime_spoof)], &[]);
    std::fs::write(dir.join("stdout.log"), &output.stdout).expect("retain app stdout");
    std::fs::write(dir.join("stderr.log"), &output.stderr).expect("retain app stderr");
    let sidecar = manifest_of(&output, &dir);
    println!(
        "BUILD_COMPILER_IDENTITY_OBSERVED: {}",
        serde_json::json!({"directory":dir, "compiler":sidecar["build"]["rustc_vv"],
            "runtime_spoof":runtime_spoof, "exit_code":output.status.code()})
    );
    let compiler = sidecar["build"]["rustc_vv"]
        .as_str()
        .expect("ordinary Cargo builds must embed their actual full compiler identity");
    assert!(compiler.starts_with("rustc "), "{compiler}");
    for field in [
        "binary: ",
        "commit-hash: ",
        "commit-date: ",
        "host: ",
        "release: ",
        "LLVM version: ",
    ] {
        assert!(
            compiler.lines().any(|line| line.starts_with(field)),
            "missing {field}: {compiler}"
        );
    }
    assert_ne!(compiler, runtime_spoof);
    let target = sidecar["build"]["target_triple"]
        .as_str()
        .expect("Cargo must record the executable target separately from the compiler host");
    assert_eq!(Some(target), option_env!("SCRIPTBOTS_COMPILE_TARGET"));
    let database = dir.join("run.sqlite");
    let reader = StorageReader::open(database.to_str().expect("database path"))
        .expect("open actual completed run");
    let persisted = reader
        .run_manifest()
        .expect("read actual persisted launch manifest");
    let durable: serde_json::Value =
        serde_json::from_str(&persisted.manifest_json).expect("persisted manifest JSON");
    assert_eq!(durable["build"]["rustc_vv"].as_str(), Some(compiler));
    assert_eq!(durable["build"]["target_triple"].as_str(), Some(target));
    assert_eq!(persisted.target_triple, target);
    reader.close().expect("close actual read-only run");
}

#[test]
fn manifest_projection_distinguishes_compiler_host_and_compilation_target() {
    // These are typed metadata countermodels, not claims of native ARM/musl execution.
    const HOST: &str = "x86_64-unknown-linux-gnu";
    let targets = [
        ("aarch64-apple-darwin", "aarch64", "macos"),
        ("x86_64-unknown-linux-musl", "x86_64", "linux"),
    ];
    let world = scriptbots_core::WorldState::new(scriptbots_core::ScriptBotsConfig {
        rng_seed: Some(7),
        population_minimum: 0,
        population_spawn_interval: 0,
        ..Default::default()
    })
    .expect("real launch-boundary world");
    let mut observed = Vec::new();
    for (index, (target, arch, os)) in targets.into_iter().enumerate() {
        let mut fields = serde_json::to_value(scriptbots_app::BuildProvenanceV0::current())
            .expect("build metadata JSON");
        fields["source_revision"] = serde_json::json!("explicit-projection-fixture");
        fields["source_tree_clean"] = serde_json::json!(true);
        fields["source_status_digest"] = serde_json::json!("fixture-status");
        fields["source_diff_digest"] = serde_json::json!("fixture-diff");
        fields["rustc_vv"] = serde_json::json!(format!("rustc projection fixture\nhost: {HOST}\n"));
        fields["target_triple"] = serde_json::json!(target);
        fields["core"]["target_arch"] = serde_json::json!(arch);
        fields["core"]["target_os"] = serde_json::json!(os);
        fields["provenance_complete"] = serde_json::json!(true);
        fields["warnings"] = serde_json::json!([]);
        let build = serde_json::from_value(fields).expect("typed countermodel");
        let identity =
            scriptbots_app::RunIdentityV1::new(RunId::new(1 + index as u128), 1, Some(0), None);
        let manifest = RunManifestV3::from_world_with_provenance(
            identity,
            scriptbots_app::ScenarioIdentityV0::caller_seeded("target-projection-fixture"),
            &world,
            build,
        )
        .expect("countermodel manifest");
        let record = manifest
            .to_storage_record()
            .expect("actual storage projection");
        assert_eq!(record.target_triple, target);
        assert_ne!(record.target_triple, HOST);
        observed.push(record.target_triple);
        for unknown in [serde_json::Value::Null, serde_json::json!(" ")] {
            let mut incomplete = serde_json::to_value(&manifest).expect("manifest JSON");
            incomplete["build"]["target_triple"] = unknown;
            let incomplete: RunManifestV3 =
                serde_json::from_value(incomplete).expect("unknown-target manifest");
            assert!(!incomplete.build.derived_provenance_complete());
            assert!(matches!(
                incomplete.to_storage_record(),
                Err(
                    scriptbots_app::RunManifestError::InconsistentBuildProvenance {
                        recorded: true,
                        derived: false
                    }
                )
            ));
            let mut partial = incomplete;
            partial.build.provenance_complete = false;
            partial.reproducible = false;
            let partial = partial
                .to_storage_record()
                .expect("an honestly partial target record remains admitted");
            assert!(!partial.reproducible);
            assert_eq!(partial.target_triple, format!("{arch}-unknown-{os}"));
        }
    }
    assert_ne!(observed.first(), observed.last());
    println!(
        "TARGET_PROJECTION_COUNTERMODELS: {}",
        serde_json::json!({"compiler_host":HOST,"observed_targets":observed})
    );
}

#[test]
fn persisted_manifests_withhold_unverified_host_session_continuation() {
    let mut previous_roster = None;
    for brain in ["mlp", "mixed"] {
        let dir = run_dir(&format!("checkpoint_guarantee_{brain}"));
        let output = launch_with(&dir, &[], &["--brain", brain]);
        std::fs::write(dir.join("stdout.log"), &output.stdout).expect("retain app stdout");
        std::fs::write(dir.join("stderr.log"), &output.stderr).expect("retain app stderr");
        let sidecar = manifest_of(&output, &dir);
        let database = dir.join("run.sqlite");
        let reader = StorageReader::open(database.to_str().expect("database path"))
            .expect("open actual completed run");
        let persisted = reader
            .run_manifest()
            .expect("read persisted launch manifest");
        let durable: serde_json::Value =
            serde_json::from_str(&persisted.manifest_json).expect("persisted manifest JSON");
        assert!(
            sidecar["agent_rng_counters"]
                .as_array()
                .is_some_and(|agents| !agents.is_empty()),
            "the production case must contain real launch agents"
        );
        assert_eq!(sidecar["brain_roster"], durable["brain_roster"]);
        if let Some(previous) = previous_roster.replace(sidecar["brain_roster"].clone()) {
            assert_ne!(
                previous, sidecar["brain_roster"],
                "MLP and mixed cases must exercise different registered rosters"
            );
        }

        for (location, manifest) in [("sidecar", &sidecar), ("database", &durable)] {
            // Comparing the records alone would miss the same false claim in both.
            // Missing/null/string values must not pass either.
            assert_eq!(
                manifest["limitations"]["checkpoint_replay_guarantee"].as_bool(),
                Some(false),
                "{location} must not advertise unverified full host/session continuation: {manifest}"
            );
            assert_eq!(
                manifest["limitations"]["rng_state_restorable"].as_bool(),
                Some(true),
                "the checkpoint limitation must preserve the separate real RNG capability"
            );
        }
        assert_eq!(sidecar["identity"]["run_id"], durable["identity"]["run_id"]);
        assert_eq!(sidecar["root_seed"], durable["root_seed"]);
        assert_eq!(sidecar["bootstrap_evidence"]["completed"].as_u64(), Some(2));
        println!(
            "E2E_EVIDENCE: {}",
            serde_json::json!({
                "schema": "scriptbots.checkpoint-claim.e2e.v1",
                "run_id": sidecar["identity"]["run_id"],
                "source": sidecar["build"]["source_revision"],
                "seed": sidecar["root_seed"],
                "brain": brain,
                "brain_roster": sidecar["brain_roster"],
                "bootstrap": sidecar["bootstrap_evidence"]["completed"],
                "database": database.display().to_string(),
                "sidecar": dir.join("run.manifest.json").display().to_string(),
                "checkpoint_replay_guarantee": sidecar["limitations"]["checkpoint_replay_guarantee"],
                "persisted_checkpoint_replay_guarantee": durable["limitations"]["checkpoint_replay_guarantee"],
                "rng_state_restorable": durable["limitations"]["rng_state_restorable"],
                "exit_code": output.status.code(),
            })
        );
        reader.close().expect("close actual read-only run");
    }
}

#[test]
fn resolved_thread_budget_controls_actual_science_pool() {
    let scenario_dir = run_dir("observed_pool_scenario");
    let scenario_path = write_scenario(&scenario_dir, FIXTURE_SCENARIO);
    let scenario_arg = scenario_path.to_str().expect("UTF-8 scenario path");
    let mut observations = Vec::new();
    let mut science = Vec::new();
    // Separate processes, with the same inherited Rayon setting. The no-override
    // control must actually differ from the explicit budgets; manifest policy
    // alone cannot prove which pool executed a scientific transition (bd-0oro).
    for (label, args, expected) in [
        ("inherited", vec![], 8),
        ("cli_one", vec!["--threads", "1"], 1),
        ("cli_three", vec!["--threads", "3"], 3),
    ] {
        let dir = run_dir(label);
        let mut args = args;
        args.extend(["--scenario", scenario_arg, "--brain", "mlp"]);
        let output = launch_with(
            &dir,
            &[
                ("RAYON_NUM_THREADS", "8"),
                ("RUST_LOG", "info,scriptbots_core::parallelism=debug"),
                ("NO_COLOR", "1"),
            ],
            &args,
        );
        std::fs::write(dir.join("stdout.log"), &output.stdout).expect("retain stdout");
        std::fs::write(dir.join("stderr.log"), &output.stderr).expect("retain stderr");
        let manifest = manifest_of(&output, &dir);
        assert_eq!(manifest["build"]["rayon_num_threads"], "8");
        let evidence: scriptbots_app::BootstrapEvidenceV0 =
            serde_json::from_value(manifest["bootstrap_evidence"].clone())
                .expect("actual typed bootstrap evidence, never equal null placeholders");
        assert_eq!(evidence.requested, MANIFEST_BOOTSTRAP_TICKS);
        assert_eq!(evidence.completed, evidence.requested);
        evidence
            .start
            .validate_contract()
            .expect("complete launch digest");
        evidence
            .end
            .validate_contract()
            .expect("complete bootstrap digest");
        let widths = observed_science_pool_widths(&output);
        println!(
            "{label}: actual science widths {widths:?}; retained {}",
            dir.display()
        );
        assert!(
            widths.len() >= usize::try_from(evidence.completed).expect("bounded bootstrap ticks"),
            "observe every actual bootstrap transition"
        );
        observations.push((label, widths, expected));
        science.push(evidence);
    }
    for (label, widths, expected) in &observations {
        assert!(
            widths.iter().all(|width| width == expected),
            "{label}: actual science widths {widths:?}, expected {expected}"
        );
    }
    let first = science.first().expect("the declared controls executed");
    for actual in science.iter().skip(1) {
        assert_eq!(
            actual, first,
            "same bootstrap science across observed pools"
        );
    }
}

#[test]
fn characterization_honors_an_explicit_thread_budget() {
    let dir = run_dir("characterization_thread_budget");
    let path = dir.join("characterization.json");
    let ticks = MANIFEST_BOOTSTRAP_TICKS.to_string();
    let output = launch_with(
        &dir,
        &[
            ("RAYON_NUM_THREADS", "8"),
            ("RUST_LOG", "info,scriptbots_core::parallelism=debug"),
            ("NO_COLOR", "1"),
        ],
        &[
            "--characterize-v0",
            &ticks,
            "--characterization-out",
            path.to_str().expect("UTF-8 output"),
            "--threads",
            "1",
            "--brain",
            "mlp",
            "--set",
            "population_minimum=24",
        ],
    );
    std::fs::write(dir.join("stdout.log"), &output.stdout).expect("retain stdout");
    std::fs::write(dir.join("stderr.log"), &output.stderr).expect("retain stderr");
    let trace = characterization_trace_of(&output, &path);
    assert_eq!(trace.manifest.build.rayon_num_threads.as_deref(), Some("8"));
    assert_eq!(
        observed_science_pool_widths(&output),
        vec![1; usize::try_from(MANIFEST_BOOTSTRAP_TICKS).expect("bounded steps")]
    );
}

#[test]
fn zero_thread_budget_is_rejected_before_storage_registration() {
    let dir = run_dir("zero_thread_budget");
    let output = launch_with(&dir, &[("RAYON_NUM_THREADS", "8")], &["--threads", "0"]);
    std::fs::write(dir.join("stdout.log"), &output.stdout).expect("retain stdout");
    std::fs::write(dir.join("stderr.log"), &output.stderr).expect("retain stderr");
    assert!(
        !output.status.success(),
        "zero is not an explicit thread budget"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("simulation thread budget must be greater than zero")
    );
    assert!(
        !dir.join("run.sqlite").exists(),
        "no run registered for an invalid budget"
    );
    assert!(!dir.join("run.manifest.json").exists());
}

#[test]
fn the_manifest_records_the_thread_policy_the_run_actually_resolved() {
    // A manifest that records the ENVIRONMENT rather than the DECISION describes a run that did
    // not happen.
    //
    // `BuildProvenanceV0` already captures SCRIPTBOTS_MAX_THREADS. But precedence exists precisely
    // because a more specific layer can override the environment: export 16 and pass `--threads 4`
    // and the run uses FOUR. A reader who trusted the environment capture would conclude the run
    // used sixteen — and would be comparing against a run that never existed.
    //
    // This is the exact conflict the bead's precedence rules were written for, driven through the
    // real binary rather than a unit test of the resolver.
    let dir = run_dir("policy_cli_beats_env");
    let output = launch_with(
        &dir,
        &[("SCRIPTBOTS_MAX_THREADS", "16")],
        &["--threads", "4"],
    );
    let manifest = manifest_of(&output, &dir);

    let policy = &manifest["thread_policy"];
    assert!(
        !policy.is_null(),
        "the run recorded NO thread policy. Nobody can say how many threads produced this run, \
         nor which layer decided — and the environment capture beside it would actively mislead \
         them."
    );
    assert_eq!(
        policy["threads"], 4,
        "the manifest reports a thread count other than the one the CLI asked for. The run used \
         4; anything else means the manifest is describing a different run."
    );
    assert_eq!(
        policy["source"], "cli-flag",
        "the manifest does not name the CLI as the deciding layer. Two runs that both used 4 \
         threads — one because the operator asked and one because a probe guessed — have \
         different provenance, and `source` is how a reader tells them apart."
    );

    // THE OVERRIDE MUST BE ON THE RECORD. The user exported 16; the run used 4. A manifest that
    // showed only the winner would leave them unable to see that their environment variable was
    // considered and declined — which is exactly the confusion the original bug caused.
    assert_eq!(
        policy["overridden"], "environment",
        "the manifest does not record that the exported SCRIPTBOTS_MAX_THREADS was DECLINED. A \
         user who exported 16 and got 4 must be able to see from the run's own record that their \
         variable was seen and outranked, rather than ignored or lost."
    );

    // AND THE ENVIRONMENT CAPTURE NOW AGREES WITH REALITY. The user exported 16; the run
    // used 4; the capture must say 16. Startup passes the resolved count directly to
    // Rayon's builder, while provenance reads the launch-pinned `LaunchEnvironmentV0`
    // snapshot (bd-3p7i). `thread_policy` above
    // records the DECISION; this field records the USER'S STATEMENT; they differ exactly
    // when precedence did its job.
    assert_eq!(
        manifest["build"]["scriptbots_max_threads"], "16",
        "the environment capture must report what the USER exported at launch (16), not \
         the resolved value passed to the pool builder (4). If this reports \
         4 again, the launch-environment snapshot is being taken after startup mutation — \
         the exact bd-3p7i clobber regressing."
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_manifest_names_the_layer_that_was_overridden() {
    // `--low-power` alongside an explicit `--threads` is the case a user is most likely to get
    // wrong, and the one the original bug punished: their explicit 8 was silently replaced by 2.
    //
    // The precedence rules now let the explicit value win — but the DECLINED layer must be
    // visible, or the user learns that low-power did nothing from their power bill rather than
    // from the record of their own run.
    let dir = run_dir("policy_overridden");
    let output = launch_with(&dir, &[], &["--threads", "8", "--low-power"]);
    let manifest = manifest_of(&output, &dir);

    let policy = &manifest["thread_policy"];
    assert_eq!(
        policy["threads"], 8,
        "the explicit --threads value must win"
    );
    assert_eq!(policy["source"], "cli-flag");
    assert_eq!(
        policy["overridden"], "low-power-default",
        "the manifest does not record that --low-power's suggestion was DECLINED. That is the \
         normal, correct outcome of the precedence rules — but a user who passed --low-power and \
         got 8 threads deserves to find out from the manifest, not from the electricity meter."
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_real_run_writes_a_manifest_next_to_its_database() {
    let dir = run_dir("emit");
    let output = launch(&dir);

    // If the binary refuses these flags the test would silently prove nothing, so
    // fail loudly rather than "pass" on a run that never happened.
    assert!(
        output.status.success(),
        "the run did not complete, so this test proves nothing about provenance.\n\
         stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let manifest_path = dir.join("run.manifest.json");
    assert!(
        manifest_path.is_file(),
        "the run left NO manifest at {}. Its provenance — which build, which seed, \
         which config — is unrecoverable, and every claim this project makes about \
         reproducible runs is a claim about the library rather than the product.",
        manifest_path.display()
    );

    let encoded = std::fs::read(&manifest_path).expect("manifest is readable");
    let manifest: serde_json::Value =
        serde_json::from_slice(&encoded).expect("the manifest must be valid JSON");

    // It must describe THIS run, not a plausible-looking default. A manifest that
    // parses but describes the wrong run is worse than none: it looks like evidence.
    assert_eq!(
        manifest["root_seed"], 4242,
        "the manifest records a different seed than the run actually used"
    );
    assert_eq!(
        manifest["schema"], RUN_MANIFEST_V3_BOOTSTRAP_SCHEMA,
        "bootstrap evidence must move the V3 manifest onto its V1.7-attested V3.6 schema"
    );
    assert_eq!(manifest["schema_version"], 3);
    assert_eq!(manifest["random_streams"]["root_seed"], 4242);
    let bootstrap = &manifest["bootstrap_evidence"];
    assert_eq!(bootstrap["requested"], 2);
    assert_eq!(bootstrap["completed"], 2);
    assert_eq!(bootstrap["start"]["tick"], 0);
    assert_eq!(bootstrap["end"]["tick"], 2);
    assert_ne!(
        bootstrap["start"]["overall"], bootstrap["end"]["overall"],
        "two completed bootstrap transitions must move the full-state digest"
    );
    for field in [
        "schema",
        "schema_version",
        "identity",
        "config_digest",
        "normalized_config",
        "build",
        "reproducible",
    ] {
        assert!(
            !manifest[field].is_null(),
            "the manifest is missing `{field}`, so it cannot answer what produced this run"
        );
    }
    assert!(
        manifest["normalized_config"]["sense_max_neighbors"].is_null(),
        "the retired no-op normalizer must not survive in emitted run provenance"
    );

    let sidecar: RunManifestV3 = serde_json::from_value(manifest.clone())
        .expect("the supplemental sidecar must satisfy the typed V3 manifest contract");
    let expected_agent_substream_protocol = AgentSubstreamProtocolV1::from_root_seed(4242);
    assert_eq!(
        sidecar.agent_substream_protocol, expected_agent_substream_protocol,
        "the sidecar must bind the exact portable agent-keyed RNG protocol for this seed"
    );
    assert_eq!(sidecar.agent_substream_protocol.root_seed(), 4242);
    assert_eq!(sidecar.agent_substream_protocol.version(), 1);
    assert_eq!(sidecar.agent_substream_protocol.codec_version(), 1);
    assert_eq!(
        sidecar.agent_substream_protocol.algorithm(),
        "scriptbots.agent-rng-substreams.v1"
    );
    assert!(
        !sidecar
            .agent_substream_protocol
            .stream_algorithm()
            .trim()
            .is_empty(),
        "the protocol must name the concrete target-independent random generator"
    );
    // A launch without a scenario document seeds the spread founder recipe.
    let founders = SPREAD_FOUNDER_COUNT as u64;
    assert_eq!(sidecar.next_agent_uid, founders + 1);
    assert_eq!(sidecar.next_spawn_ordinal, founders);
    assert_eq!(sidecar.next_birth_ordinal, 0);
    let launch_agent_uids = sidecar
        .agent_rng_counters
        .iter()
        .map(|state| state.agent_uid().get())
        .collect::<Vec<_>>();
    assert_eq!(
        launch_agent_uids,
        (1_u64..=founders).collect::<Vec<_>>(),
        "the launch continuation rows must be sorted by every founder's stable UID"
    );
    for state in &sidecar.agent_rng_counters {
        let counters = state.counters();
        assert_eq!(
            counters.reproduction_attempt_ordinal(),
            0,
            "founder {} must not consume a reproduction-attempt substream before tick zero",
            state.agent_uid().get()
        );
        assert_eq!(
            counters.birth_ordinal(),
            0,
            "founder {} must not consume a birth substream before tick zero",
            state.agent_uid().get()
        );
        assert_eq!(
            counters.brain_initialization_ordinal(),
            1,
            "founder {} must record its one startup brain construction",
            state.agent_uid().get()
        );
    }
    let bootstrap_evidence = sidecar
        .bootstrap_evidence
        .as_ref()
        .expect("the V3.6 sidecar must carry completed bootstrap evidence");
    let expected_start_counters = world_counters_digest_v1(
        &sidecar.agent_substream_protocol,
        Tick::zero(),
        0,
        sidecar.next_agent_uid,
        sidecar.next_spawn_ordinal,
        sidecar.next_birth_ordinal,
        &sidecar.agent_rng_counters,
    );
    assert_eq!(
        bootstrap_evidence.start.counters, expected_start_counters,
        "the bootstrap start digest must bind the exact launch continuation rows and protocol"
    );
    let run_id_text = manifest["identity"]["run_id"]
        .as_str()
        .expect("the run identity must encode its durable RunId as text");
    let parsed_run_id: RunId = run_id_text
        .parse()
        .expect("the run identity must use the canonical RunId wire format");
    assert_eq!(parsed_run_id, sidecar.identity.run_id);
    assert_ne!(
        parsed_run_id.get(),
        0,
        "a real run must not use the zero RunId sentinel"
    );
    assert!(
        sidecar.identity.started_at_unix_ms > 0,
        "the run identity must record a real launch boundary"
    );
    assert_ne!(
        sidecar.identity.requested_tick_budget.is_some(),
        sidecar.identity.live_run_policy.is_some(),
        "the run identity must carry exactly one finite or live execution boundary"
    );
    assert_eq!(sidecar.identity.requested_tick_budget, None);
    assert_eq!(
        sidecar.identity.live_run_policy.as_deref(),
        Some("operator-controlled-until-stop-v1"),
        "the terminal application is a live run whose stop policy must be explicit"
    );

    let build = manifest["build"]
        .as_object()
        .expect("build provenance must be a structured record");
    for field in [
        "source_revision",
        "source_tree_clean",
        "source_status_digest",
        "source_diff_digest",
        "declared_toolchain",
        "compiler_toolchain",
        "rustc_vv",
        "target_triple",
        "toolchain_file_digest",
        "lockfile_digest",
        "provenance_complete",
    ] {
        assert!(
            build.contains_key(field),
            "build provenance must represent `{field}` explicitly, using null when it is unknown"
        );
    }
    assert!(
        build["declared_toolchain"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty()),
        "the tracked Rust toolchain declaration must not be blank"
    );
    assert!(
        build["toolchain_file_digest"]
            .as_str()
            .is_some_and(|value| !value.is_empty()),
        "the tracked toolchain file must be content-addressed"
    );
    assert!(
        build["lockfile_digest"]
            .as_str()
            .is_some_and(|value| !value.is_empty()),
        "the Cargo lockfile must be content-addressed"
    );
    let provenance_is_complete = build["source_revision"]
        .as_str()
        .is_some_and(|value| !value.trim().is_empty())
        && build["source_tree_clean"] == true
        && build["source_status_digest"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
        && build["source_diff_digest"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
        && build["rustc_vv"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
        && build["target_triple"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty());
    assert_eq!(
        build["provenance_complete"], provenance_is_complete,
        "the completeness flag must report the captured source/toolchain evidence honestly"
    );
    assert_eq!(
        sidecar.reproducible, provenance_is_complete,
        "the run must not claim reproducibility when source or compiler identity is unknown"
    );

    // The sidecar is supplemental. The authoritative run row must already contain the same
    // identity and launch provenance, but remain at base V3 because it was registered before any
    // bootstrap transition executed.
    let database_path = dir.join("run.sqlite");
    let database_path = database_path
        .to_str()
        .expect("the temporary database path must be valid Unicode");
    let reader = StorageReader::open(database_path)
        .expect("the completed run database must be queryable read-only");
    assert_eq!(reader.run_id(), parsed_run_id);
    let durable = reader
        .run_manifest()
        .expect("the run database must contain its validated durable manifest");
    assert_eq!(durable.run_id, parsed_run_id);
    assert_eq!(durable.manifest_schema_version, 3);
    assert_eq!(durable.root_seed, sidecar.root_seed);
    assert_eq!(durable.rng_algorithm, sidecar.random_streams.algorithm);
    assert_eq!(durable.rng_version, sidecar.random_streams.version);
    assert_eq!(durable.config_digest, sidecar.config_digest);
    assert_eq!(
        durable.requested_tick_budget,
        sidecar.identity.requested_tick_budget
    );
    assert_eq!(durable.live_run_policy, sidecar.identity.live_run_policy);
    assert_eq!(durable.source_revision, sidecar.build.source_revision);
    assert_eq!(
        durable.source_tree_dirty,
        sidecar.build.source_tree_clean.map(|clean| !clean)
    );
    assert_eq!(
        durable.rust_toolchain,
        sidecar
            .build
            .compiler_toolchain
            .clone()
            .unwrap_or_else(|| sidecar.build.declared_toolchain.clone())
    );
    assert_eq!(durable.cargo_lock_digest, sidecar.build.lockfile_digest);

    let pre_tick: RunManifestV3 = serde_json::from_str(&durable.manifest_json)
        .expect("the durable launch manifest must retain its typed V3 representation");
    assert_eq!(pre_tick.schema, RUN_MANIFEST_V3_SCHEMA);
    assert_eq!(pre_tick.schema_version, 3);
    assert_eq!(pre_tick.identity, sidecar.identity);
    assert_eq!(pre_tick.root_seed, sidecar.root_seed);
    assert_eq!(pre_tick.random_streams, sidecar.random_streams);
    assert_eq!(
        pre_tick.agent_substream_protocol,
        sidecar.agent_substream_protocol
    );
    assert_eq!(pre_tick.agent_rng_counters, sidecar.agent_rng_counters);
    assert_eq!(pre_tick.normalized_config, sidecar.normalized_config);
    assert_eq!(pre_tick.build, sidecar.build);
    assert!(
        pre_tick.bootstrap_evidence.is_none(),
        "the database manifest must prove registration before bootstrap, not rewrite history afterward"
    );
    drop(reader);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_manifest_records_which_config_layers_built_the_run_and_who_displaced_whom() {
    // defaults -> scenario file -> environment -> CLI, driven through the real binary.
    // The file says 2000, the environment says 1000, the CLI says 500. The run must use
    // 500, and the manifest must carry BOTH displacements plus a kind-tagged digest for
    // every layer that spoke — that is what lets two runs that disagree be told apart by
    // their layer provenance rather than only by their final config digest.
    let dir = run_dir("config_layer_provenance");
    let scenario_path = dir.join("scenario.toml");
    std::fs::write(&scenario_path, b"world_width = 2000\n").expect("write scenario layer");
    let scenario_arg = scenario_path
        .to_str()
        .expect("temp path is valid Unicode")
        .to_owned();

    let output = launch_with(
        &dir,
        &[("SCRIPTBOTS_CONFIG_OVERRIDES", "world_width = 1000")],
        &["--config", &scenario_arg, "--set", "world_width=500"],
    );
    let manifest = manifest_of(&output, &dir);

    assert_eq!(
        manifest["normalized_config"]["world_width"], 500,
        "the CLI layer names the value for this exact invocation and must win"
    );

    let overrides = manifest["config_overrides"]
        .as_array()
        .expect("cross-layer displacements must be in the run record");
    let displaced: Vec<(&str, &str, &str)> = overrides
        .iter()
        .filter(|entry| entry["path"] == "world_width")
        .map(|entry| {
            (
                entry["losing_kind"].as_str().expect("losing kind"),
                entry["winning_kind"].as_str().expect("winning kind"),
                entry["winning_layer"].as_str().expect("winning layer"),
            )
        })
        .collect();
    assert_eq!(
        displaced
            .iter()
            .map(|(loser, winner, _)| (*loser, *winner))
            .collect::<Vec<_>>(),
        vec![("file", "environment"), ("environment", "cli")],
        "both displacements must be recorded in application order: {overrides:?}"
    );
    assert!(
        displaced[1].2.contains("--set world_width=500"),
        "the winning CLI layer must be attributable to the exact flag text, got {:?}",
        displaced[1].2
    );

    let digests: Vec<String> = manifest["scenario"]["ordered_config_layer_digests"]
        .as_array()
        .expect("ordered layer digests")
        .iter()
        .map(|value| value.as_str().expect("digest entry").to_owned())
        .collect();
    let kinds: Vec<&str> = digests
        .iter()
        .map(|entry| entry.split(':').next().unwrap_or(""))
        .collect();
    // The harness exports SCRIPTBOTS_RNG_SEED for every run, so the environment speaks
    // twice: once through SCRIPTBOTS_CONFIG_OVERRIDES and once through the typed
    // variables. Every statement appears, kind-tagged, in application order — starting
    // with the defaults every run is built from.
    assert_eq!(
        kinds,
        vec!["defaults", "file", "environment", "environment", "cli"],
        "every layer that spoke must appear as a kind-tagged digest, in order: {digests:?}"
    );

    // The displacement record must reach BOTH provenance artifacts: the durable
    // manifest registered in the run database before tick zero, and the supplemental
    // sidecar. A record that exists only beside the database can be lost with the
    // directory; one that exists only inside it cannot be read without tooling.
    let sidecar: RunManifestV3 = serde_json::from_value(manifest.clone())
        .expect("the sidecar must satisfy the typed V3 manifest contract");
    assert!(
        !sidecar.config_overrides.is_empty(),
        "the typed sidecar must carry the displacement record"
    );
    let database_path = dir.join("run.sqlite");
    let database_path = database_path
        .to_str()
        .expect("the temporary database path must be valid Unicode");
    let reader = StorageReader::open(database_path)
        .expect("the completed run database must be queryable read-only");
    let durable = reader
        .run_manifest()
        .expect("the run database must contain its validated durable manifest");
    let pre_tick: RunManifestV3 = serde_json::from_str(&durable.manifest_json)
        .expect("the durable launch manifest must retain its typed V3 representation");
    assert_eq!(
        pre_tick.config_overrides, sidecar.config_overrides,
        "the durable manifest and the sidecar must agree on the displacement record"
    );
    assert_eq!(
        pre_tick.scenario.ordered_config_layer_digests,
        sidecar.scenario.ordered_config_layer_digests,
        "the durable manifest and the sidecar must agree on the ordered layer digests"
    );
    drop(reader);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn characterization_records_the_same_config_layer_provenance_in_its_bound_manifest() {
    let dir = run_dir("characterization_config_layer_provenance");
    let scenario_path = dir.join("scenario.toml");
    let trace_path = dir.join("characterization.json");
    std::fs::write(&scenario_path, b"world_width = 2000\n").expect("write scenario layer");
    let scenario_arg = scenario_path
        .to_str()
        .expect("temp path is valid Unicode")
        .to_owned();
    let trace_arg = trace_path
        .to_str()
        .expect("trace path is valid Unicode")
        .to_owned();

    let output = launch_with(
        &dir,
        &[("SCRIPTBOTS_CONFIG_OVERRIDES", "world_width = 1000")],
        &[
            "--config",
            &scenario_arg,
            "--set",
            "world_width=500",
            "--characterize-v0",
            "0",
            "--characterization-out",
            &trace_arg,
        ],
    );
    let trace = characterization_trace_of(&output, &trace_path);

    assert_eq!(trace.schema, CHARACTERIZATION_TRACE_V2_SCHEMA);
    assert_eq!(
        trace.manifest.normalized_config["world_width"], 500,
        "the characterization world must use the CLI layer's winning value"
    );
    let overrides = &trace.manifest.config_overrides;
    let displaced: Vec<(&str, &str)> = overrides
        .iter()
        .filter(|entry| entry.path == "world_width")
        .map(|entry| (entry.losing_kind.wire_tag(), entry.winning_kind.wire_tag()))
        .collect();
    assert_eq!(
        displaced,
        vec![("file", "environment"), ("environment", "cli")],
        "the characterization manifest must preserve both displacements: {overrides:?}"
    );

    let digest_kinds: Vec<&str> = trace
        .manifest
        .scenario
        .ordered_config_layer_digests
        .iter()
        .map(|entry| entry.split(':').next().unwrap_or(""))
        .collect();
    assert_eq!(
        digest_kinds,
        vec!["defaults", "file", "environment", "environment", "cli"],
        "the characterization manifest must retain every ordered config layer"
    );

    assert_eq!(
        trace.manifest_digest,
        manifest_digest_for_test(&trace.manifest),
        "the trace digest must bind the manifest after override provenance is attached"
    );
    let mut without_overrides = trace.manifest.clone();
    without_overrides.config_overrides.clear();
    assert_ne!(
        trace.manifest_digest,
        manifest_digest_for_test(&without_overrides),
        "removing override provenance must change the bound manifest digest"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn two_identical_runs_produce_the_same_provenance() {
    // This is what makes "provenanced" mean something. If two runs of the same
    // build, seed and config disagreed about their own configuration, the manifest
    // would be describing something other than the run.
    let first = run_dir("same_a");
    let second = run_dir("same_b");

    let out_a = launch(&first);
    let out_b = launch(&second);
    assert!(
        out_a.status.success() && out_b.status.success(),
        "both runs must complete"
    );

    let raw_a = std::fs::read(first.join("run.manifest.json")).expect("manifest A exists");
    let raw_b = std::fs::read(second.join("run.manifest.json")).expect("manifest B exists");

    let a: serde_json::Value = serde_json::from_slice(&raw_a).expect("valid JSON A");
    let b: serde_json::Value = serde_json::from_slice(&raw_b).expect("valid JSON B");

    // The individual runs legitimately carry unique allocation identities and start timestamps.
    assert_ne!(
        a["identity"]["run_id"], b["identity"]["run_id"],
        "each real run must allocate its own unique run_id"
    );

    // Masking the authorized non-reproducible block yields 100% byte-identical whole documents!
    let masked_a = mask_canonical_manifest_bytes(&raw_a, &[NON_REPRODUCIBLE_MANIFEST_BLOCK])
        .expect("mask manifest A");
    let masked_b = mask_canonical_manifest_bytes(&raw_b, &[NON_REPRODUCIBLE_MANIFEST_BLOCK])
        .expect("mask manifest B");

    assert_eq!(
        masked_a, masked_b,
        "two runs of the same build, seed, and config must produce byte-identical canonical JSON \
         after removing only the non-reproducible block (bd-38us)"
    );

    // Injected negative 1: tampering a supposedly reproducible field (root_seed) breaks equality
    let mut tampered: serde_json::Value = serde_json::from_slice(&raw_b).expect("parse JSON");
    tampered["root_seed"] = serde_json::json!(9999);
    let tampered_raw = canonical_json_value_bytes(&tampered).expect("canonical JSON");
    let tampered_masked =
        mask_canonical_manifest_bytes(&tampered_raw, &[NON_REPRODUCIBLE_MANIFEST_BLOCK])
            .expect("mask tampered");
    assert_ne!(
        masked_a, tampered_masked,
        "tampering a supposedly reproducible field (root_seed) must make comparison fail"
    );

    // Injected negative 2: expanding the mask beyond the authorized block must be refused
    let expanded_err =
        mask_canonical_manifest_bytes(&raw_a, &[NON_REPRODUCIBLE_MANIFEST_BLOCK, "config_digest"]);
    assert!(
        matches!(
            expanded_err,
            Err(ManifestMaskError::UnauthorizedExclusion { ref found }) if found == "config_digest"
        ),
        "expanding the mask must be refused with UnauthorizedExclusion, got {expanded_err:?}"
    );

    let db_bytes_a = std::fs::read(first.join("run.sqlite")).expect("read db a");
    let db_bytes_b = std::fs::read(second.join("run.sqlite")).expect("read db b");
    let db_hash_a = blake3::hash(&db_bytes_a).to_hex().to_string();
    let db_hash_b = blake3::hash(&db_bytes_b).to_hex().to_string();
    let sidecar_hash_a = blake3::hash(&raw_a).to_hex().to_string();
    let sidecar_hash_b = blake3::hash(&raw_b).to_hex().to_string();
    let masked_hash_a = blake3::hash(&masked_a).to_hex().to_string();
    let masked_hash_b = blake3::hash(&masked_b).to_hex().to_string();

    println!(
        "E2E_EVIDENCE: {}",
        serde_json::json!({
            "schema": "scriptbots.run-manifest.e2e-evidence.v1",
            "phase": "finalized_pair",
            "run_id_a": a["identity"]["run_id"],
            "run_id_b": b["identity"]["run_id"],
            "path_a": first.join("run.manifest.json").display().to_string(),
            "path_b": second.join("run.manifest.json").display().to_string(),
            "database_hash_a": db_hash_a,
            "database_hash_b": db_hash_b,
            "sidecar_hash_a": sidecar_hash_a,
            "sidecar_hash_b": sidecar_hash_b,
            "masked_hash_a": masked_hash_a,
            "masked_hash_b": masked_hash_b,
            "digest": a["config_digest"],
            "reproducible": a["reproducible"],
            "warning_count": a["warnings"].as_array().map_or(0, |w| w.len()),
            "completion_count": a["bootstrap_evidence"]["completed"],
            "first_failure": null,
            "masked_bytes_identical": true,
        })
    );

    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&second);
}

const FIXTURE_SCENARIO: &str = r#"
schema = "scriptbots.scenario.v1"
schema_version = 1
id = "fixture-equilibrium-study"
description = "acceptance fixture for bd-2z0.10.1"

[config]
food_max = 0.6
population_minimum = 24
"#;

fn write_scenario(dir: &Path, contents: &str) -> PathBuf {
    let path = dir.join("fixture.scenario.toml");
    std::fs::write(&path, contents).expect("write scenario document");
    path
}

#[test]
fn a_scenario_document_binds_identity_bootstrap_and_config_into_the_manifest() {
    // The scenario document is the unit a researcher shares: the manifest must name
    // its stable id and schema version, its config body must actually configure the
    // world, and its bytes must appear in the ordered layer digests.
    let dir = run_dir("scenario_binds");
    let scenario_path = write_scenario(&dir, FIXTURE_SCENARIO);
    let scenario_arg = scenario_path.to_str().expect("utf-8 scenario path");
    let output = launch_with(&dir, &[], &["--scenario", scenario_arg]);
    let manifest = manifest_of(&output, &dir);

    assert_eq!(
        manifest["scenario"]["id"], "fixture-equilibrium-study",
        "the manifest does not name the scenario document's stable id"
    );
    assert_eq!(
        manifest["scenario"]["schema_version"], 1,
        "the manifest does not record the first-class scenario schema version"
    );
    // The launch helper passes --bootstrap-ticks 2 explicitly: the CLI must outrank
    // the document (which declares no policy here), and the manifest must say so.
    assert_eq!(manifest["scenario"]["bootstrap_ticks"], 2);
    let food_max = manifest["normalized_config"]["food_max"]
        .as_f64()
        .expect("food_max is numeric");
    assert!(
        (food_max - 0.6).abs() < 1e-6,
        "the scenario document's config body did not reach the world: food_max={food_max}"
    );
    assert_eq!(manifest["normalized_config"]["population_minimum"], 24);
    let digests = manifest["scenario"]["ordered_config_layer_digests"]
        .as_array()
        .expect("layer digests");
    assert!(
        digests.iter().any(|entry| entry
            .as_str()
            .is_some_and(|entry| entry.starts_with("file:"))),
        "the scenario document's exact bytes are missing from the ordered layer digests: {digests:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// bd-alvk: thread-count invariance IS the reproducibility claim.
///
/// README promises runs can be "re-run bit-for-bit". If the science-bearing manifest
/// fields varied with the Rayon budget, every such assertion would be silently
/// conditional on a thread count that no reproduction instruction records.
///
/// bd-2z0.1.11 closed claiming an "invariant 1/2/4/8-thread and repeated-suite proof"
/// that did not exist; its fixture instead hardcodes `rayon_threads`, which makes the
/// golden constant by REMOVING the variable rather than by proving invariance. This is
/// that missing proof, and it deliberately asserts the narrower, correct invariant.
///
/// What must be invariant: the seed, the RNG stream state, the tick-zero
/// `WorldDigestV1` (which binds every agent's placement), the normalized config, and
/// the ordered config-layer digests.
///
/// What must NOT be: `build.scriptbots_max_threads` and `identity.run_id`. The manifest
/// is provenance and is *supposed* to record the thread policy a run actually resolved
/// (bd-2z0.1.10), so a whole-manifest digest comparison would be wrong here — it would
/// fail for a legitimate reason and teach the next reader to weaken the test. The
/// differing-fields assertions below are the negative control that proves this test can
/// see thread configuration at all.
#[test]
fn the_manifest_science_is_invariant_across_thread_budgets() {
    let scenario_dir = run_dir("threads_scenario");
    let scenario_path = write_scenario(&scenario_dir, FIXTURE_SCENARIO);
    let scenario_arg = scenario_path.to_str().expect("utf-8 scenario path");

    // Each budget is a separate process, because the Rayon pool is global and
    // initialised once — varying it inside one test binary would prove nothing.
    let budgets = ["1", "2", "4", "8"];
    let mut runs: Vec<(&str, PathBuf, serde_json::Value)> = Vec::new();
    for threads in budgets {
        let dir = run_dir(&format!("threads_{threads}"));
        let output = launch_with(
            &dir,
            &[("SCRIPTBOTS_MAX_THREADS", threads)],
            &["--scenario", scenario_arg],
        );
        assert!(
            output.status.success(),
            "the {threads}-thread run must complete\nstderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let manifest = manifest_of(&output, &dir);
        runs.push((threads, dir, manifest));
    }

    let (base_threads, _, base) = &runs[0];
    for (threads, _, manifest) in &runs[1..] {
        for field in ["random_streams", "normalized_config", "config_overrides"] {
            assert_eq!(
                manifest[field], base[field],
                "`{field}` differs between the {base_threads}-thread and {threads}-thread runs, \
                 so the same scenario and seed do not reproduce across thread budgets"
            );
        }
        assert_eq!(
            manifest["bootstrap_evidence"]["start"]["overall"],
            base["bootstrap_evidence"]["start"]["overall"],
            "the tick-zero WorldDigestV1 differs between the {base_threads}-thread and \
             {threads}-thread runs; that digest binds every agent's placement, so agent \
             placement is thread-dependent and no run is reproducible without also \
             pinning the thread budget"
        );
        assert_eq!(
            manifest["scenario"]["ordered_config_layer_digests"],
            base["scenario"]["ordered_config_layer_digests"],
            "the ordered config-layer digests differ between {base_threads} and {threads} threads"
        );
    }

    // Negative control: the thread budget must actually have reached the app, and the
    // manifest must record it. Without this, every assertion above could pass simply
    // because SCRIPTBOTS_MAX_THREADS was ignored.
    let first_threads = base["build"]["scriptbots_max_threads"].clone();
    let last_threads = runs[runs.len() - 1].2["build"]["scriptbots_max_threads"].clone();
    assert_eq!(first_threads, serde_json::json!("1"));
    assert_eq!(last_threads, serde_json::json!("8"));
    assert_ne!(
        first_threads, last_threads,
        "the manifest must record the differing thread budgets it actually resolved; if these \
         match, the invariance assertions above proved nothing because the budget never varied"
    );

    // Run identity is per-run by construction and must NOT be invariant.
    assert_ne!(
        base["identity"]["run_id"], runs[1].2["identity"]["run_id"],
        "each run must carry its own run_id"
    );

    for (_, dir, _) in runs {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&scenario_dir);
}

#[test]
fn the_same_scenario_and_seed_produce_identical_placement_and_digests() {
    // THE acceptance row: starting the same scenario/seed produces identical
    // placement and trace. Two launches of one scenario document plus one seed must
    // agree on config digest, root seed, and the tick-zero world digest (which binds
    // every agent's placement); a third launch with a different seed must disagree.
    let first = run_dir("scenario_same_a");
    let second = run_dir("scenario_same_b");
    let third = run_dir("scenario_different_seed");
    let scenario_path = write_scenario(&first, FIXTURE_SCENARIO);
    let scenario_arg = scenario_path.to_str().expect("utf-8 scenario path");

    let out_a = launch_with(&first, &[], &["--scenario", scenario_arg]);
    let out_b = launch_with(&second, &[], &["--scenario", scenario_arg]);
    let out_c = launch_with(
        &third,
        &[("SCRIPTBOTS_RNG_SEED", "9999")],
        &["--scenario", scenario_arg],
    );
    assert!(
        out_a.status.success() && out_b.status.success() && out_c.status.success(),
        "all three runs must complete\na: {}\nb: {}\nc: {}",
        String::from_utf8_lossy(&out_a.stderr),
        String::from_utf8_lossy(&out_b.stderr),
        String::from_utf8_lossy(&out_c.stderr)
    );

    let read = |dir: &Path| -> serde_json::Value {
        let bytes = std::fs::read(dir.join("run.manifest.json")).expect("manifest exists");
        serde_json::from_slice(&bytes).expect("valid JSON")
    };
    let (a, b, c) = (read(&first), read(&second), read(&third));

    assert_eq!(a["config_digest"], b["config_digest"]);
    assert_eq!(a["root_seed"], b["root_seed"]);
    assert_eq!(a["scenario"], b["scenario"]);
    assert_ne!(
        a["config_digest"], c["config_digest"],
        "a different seed must not masquerade as the same scenario run"
    );

    // IDENTICAL PLACEMENT: the bootstrap sidecar's start digest binds every founder's
    // position, body, and brain genome at tick zero. Two same-seed runs must match
    // bit-for-bit; the different-seed run must not.
    let start_digest = |manifest: &serde_json::Value| {
        manifest["bootstrap_evidence"]["start"]["overall"]
            .as_str()
            .expect("bootstrap start digest")
            .to_owned()
    };
    assert_eq!(
        start_digest(&a),
        start_digest(&b),
        "same scenario + same seed produced different tick-zero world state"
    );
    assert_ne!(
        start_digest(&a),
        start_digest(&c),
        "different seed produced identical tick-zero world state — seed is not driving placement"
    );

    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&second);
    let _ = std::fs::remove_dir_all(&third);
}

#[test]
fn an_invalid_scenario_document_fails_before_any_run_artifacts_exist() {
    // A malformed scenario must fail closed: no run database, no manifest, no
    // storage sidecars — exactly the preflight discipline the config layers get.
    let dir = run_dir("scenario_invalid");
    let bad = FIXTURE_SCENARIO.replace("scriptbots.scenario.v1", "scriptbots.scenario.v0");
    let scenario_path = write_scenario(&dir, &bad);
    let scenario_arg = scenario_path.to_str().expect("utf-8 scenario path");
    let output = launch_with(&dir, &[], &["--scenario", scenario_arg]);

    assert!(
        !output.status.success(),
        "a wrong-schema scenario document must fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("scenario schema must be"),
        "the failure must name the schema contract, got:\n{stderr}"
    );
    assert!(
        !dir.join("run.sqlite").exists(),
        "an invalid scenario reserved a run database"
    );
    assert!(
        !dir.join("run.manifest.json").exists(),
        "an invalid scenario wrote a manifest"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn interrupted_run_leaves_initial_manifest_sidecar() {
    let dir = run_dir("interrupted");
    let db = dir.join("run.sqlite");
    let manifest_path = dir.join("run.manifest.json");

    // Launch headless with a large bootstrap count, then interrupt it once the initial sidecar is written
    let mut command = Command::new(binary());
    command
        .env_remove("SCRIPTBOTS_MAX_THREADS")
        .env("SCRIPTBOTS_STORAGE_PATH", &db)
        .env("SCRIPTBOTS_RNG_SEED", "4242")
        .env("SCRIPTBOTS_CONTROL_REST_ENABLED", "1")
        .env("SCRIPTBOTS_CONTROL_REST_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_CONTROL_MCP", "http")
        .env("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "127.0.0.1:0")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS_FRAMES", "100")
        .env("SCRIPTBOTS_TERMINAL_HEADLESS", "1")
        .args(["--mode", "terminal", "--bootstrap-ticks", "1000"]);

    let mut child = command.spawn().expect("spawn binary");

    // Wait until the initial sidecar is written before bootstrap completes
    let start = std::time::Instant::now();
    let mut sidecar_found = false;
    while start.elapsed() < std::time::Duration::from_secs(10) {
        if manifest_path.is_file() {
            sidecar_found = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        sidecar_found,
        "initial sidecar must appear before long bootstrap completes"
    );

    // Forcefully kill the process mid-bootstrap
    let _ = child.kill();
    let _ = child.wait();

    // The initial sidecar must exist and be valid JSON
    assert!(
        manifest_path.is_file(),
        "interrupted run must retain its initial manifest sidecar"
    );
    let bytes = std::fs::read(&manifest_path).expect("read manifest");
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).expect("parse manifest JSON");

    // The schema is the pre-bootstrap V3 schema
    assert_eq!(
        manifest["schema"], RUN_MANIFEST_V3_SCHEMA,
        "interrupted run must carry the initial launch manifest schema"
    );
    assert_eq!(manifest["root_seed"], 4242);
    assert!(
        manifest["bootstrap_evidence"].is_null(),
        "interrupted run has no finalized bootstrap evidence"
    );

    // The database must exist and match the manifest's run_id
    assert!(db.is_file(), "run database must exist on disk");
    let reader =
        StorageReader::open(db.to_str().expect("utf-8 path")).expect("open database reader");
    let db_manifest = reader.run_manifest().expect("read database manifest");
    let sidecar_run_id = manifest["identity"]["run_id"]
        .as_str()
        .expect("sidecar run_id string");
    assert_eq!(
        format!("{:032x}", db_manifest.run_id.get()),
        sidecar_run_id,
        "database run_id and manifest sidecar run_id must match"
    );

    let db_bytes = std::fs::read(&db).expect("read db");
    let db_hash = blake3::hash(&db_bytes).to_hex().to_string();
    let sidecar_hash = blake3::hash(&bytes).to_hex().to_string();

    println!(
        "E2E_EVIDENCE: {}",
        serde_json::json!({
            "schema": "scriptbots.run-manifest.e2e-evidence.v1",
            "phase": "interrupted",
            "run_id": sidecar_run_id,
            "path": manifest_path.display().to_string(),
            "database_hash": db_hash,
            "sidecar_hash": sidecar_hash,
            "digest": manifest["config_digest"],
            "reproducible": manifest["reproducible"],
            "warning_count": manifest["warnings"].as_array().map_or(0, |w| w.len()),
            "completion_count": 0,
            "first_failure": "SIGKILL/SIGTERM simulated interruption mid-bootstrap",
            "database_matches_sidecar": true,
        })
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explicit_sense_parity_report_failures_are_pre_storage_even_with_approximate_opt_in() {
    for backend in ["gpu", "auto"] {
        for malformed in [false, true] {
            let dir = run_dir("sense_parity_report_refusal");
            let path = dir.join("selected-evidence.json");
            if malformed {
                std::fs::write(&path, b"not a parity report").expect("malformed input fixture");
            }
            let output = launch_with(
                &dir,
                &[],
                &[
                    "--sense-backend",
                    backend,
                    "--allow-approximate-sense",
                    "--sense-parity-report",
                    path.to_str().unwrap(),
                ],
            );
            assert!(
                !output.status.success(),
                "invalid explicit evidence was accepted"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("cannot load --sense-parity-report"),
                "{stderr}"
            );
            assert!(
                !dir.join("run.sqlite").exists(),
                "invalid evidence must precede database creation"
            );
            assert!(
                !dir.join("run.manifest.json").exists(),
                "invalid evidence must precede manifest creation"
            );
        }
    }
}

#[test]
fn test_gpu_sense_backend_unvalidated_target_fails_pre_storage() {
    let dir = run_dir("gpu_sense_unvalidated");
    let output = launch_with(&dir, &[], &["--sense-backend", "gpu"]);

    // On unvalidated hardware (or when no adapter exists), --sense-backend gpu
    // without --allow-approximate-sense must fail closed before any storage artifacts exist.
    assert!(
        !output.status.success(),
        "unvalidated GPU sense backend must fail without --allow-approximate-sense"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("GPU sense backend error")
            || stderr.contains("not certified as exact")
            || stderr.contains("not been certified")
            || stderr.contains("certified bit-exact")
            || stderr.contains("No compatible GPU adapter"),
        "stderr must explain the GPU sense backend pre-storage refusal; got: {stderr}"
    );
    assert!(
        !dir.join("run.sqlite").exists(),
        "unvalidated GPU backend must fail closed BEFORE creating run database"
    );
    assert!(
        !dir.join("run.manifest.json").exists(),
        "unvalidated GPU backend must fail closed BEFORE creating run manifest"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_gpu_sense_backend_approximate_allowed() {
    let dir = run_dir("gpu_sense_approximate");
    let output = launch_with(
        &dir,
        &[],
        &["--sense-backend", "gpu", "--allow-approximate-sense"],
    );
    println!(
        "GPU_SENSE_APP_STDOUT:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
    println!(
        "GPU_SENSE_APP_STDERR:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    if output.status.success() {
        let manifest = manifest_of(&output, &dir);
        assert_eq!(
            manifest["sense_policy"]["backend"], "gpu",
            "manifest must record GPU sense backend"
        );
        assert_eq!(
            manifest["sense_policy"]["determinism"], "approximate",
            "manifest must record approximate determinism on uncertified GPU"
        );
        assert_eq!(
            manifest["reproducible"], false,
            "approximate GPU sensing must force reproducible = false"
        );
        let warnings = manifest["warnings"]
            .as_array()
            .expect("warnings must be an array");
        assert!(
            warnings.iter().any(|w| w
                .as_str()
                .unwrap_or("")
                .contains("gpu sensing is approximate; run is not certified as reproducible")),
            "manifest must contain approximate GPU warning; got: {:?}",
            warnings
        );
        let comparison_lane = manifest["limitations"]["comparison_lane"]
            .as_str()
            .unwrap_or("");
        assert!(
            comparison_lane.contains("approximate GPU sensing"),
            "manifest limitations must declare approximate GPU sensing; got: {comparison_lane}"
        );
        let reader =
            StorageReader::open_finished(dir.join("run.sqlite").to_str().expect("UTF-8 run path"))
                .expect("approximate run leaves a finished readable database");
        let persisted = reader.run_manifest().expect("durable run manifest");
        let stored: serde_json::Value =
            serde_json::from_str(&persisted.manifest_json).expect("durable manifest JSON");
        assert!(!persisted.reproducible);
        assert_eq!(stored["sense_policy"], manifest["sense_policy"]);
        assert_eq!(stored["build"], manifest["build"]);
        assert_eq!(stored["warnings"], manifest["warnings"]);
        assert_eq!(stored["limitations"], manifest["limitations"]);
        reader.close().expect("finished database reader closes");
    } else {
        // If the machine has no GPU adapter at all (neither hardware nor software)
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("No compatible GPU adapter"),
            "if run failed with --allow-approximate-sense, it must be because no adapter exists; got: {stderr}"
        );
        assert!(
            !dir.join("run.sqlite").exists(),
            "no-adapter refusal must fail closed before creating database"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_sense_backend_auto_selects_cpu_honestly() {
    let dir = run_dir("sense_auto");
    let output = launch_with(&dir, &[], &["--sense-backend", "auto"]);
    assert!(
        output.status.success(),
        "auto sense backend must succeed; stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = manifest_of(&output, &dir);
    assert_eq!(
        manifest["sense_policy"]["backend"], "cpu",
        "auto backend must resolve honestly to cpu reference lane"
    );
    assert_eq!(
        manifest["sense_policy"]["determinism"], "exact",
        "cpu reference lane has exact determinism"
    );
    let reason = manifest["sense_policy"]["reason"].as_str().unwrap_or("");
    assert!(
        reason.to_lowercase().contains("auto selected cpu")
            || reason.contains("auto mode chose CPU"),
        "reason must record honest auto-resolution; got: {reason}"
    );
    assert_eq!(
        manifest["reproducible"], manifest["build"]["provenance_complete"],
        "CPU reference run reproducibility tracks build provenance completeness"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
