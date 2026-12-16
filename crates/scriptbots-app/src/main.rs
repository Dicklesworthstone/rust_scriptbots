use anyhow::{Context, Result, anyhow, bail, ensure};
use asupersync::types::{Budget, Outcome};
use clap::{ArgAction, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use owo_colors::OwoColorize;
use ron::ser::PrettyConfig as RonPrettyConfig;
use scriptbots_app::archipelago_report::{self, ReportArchipelagoArgs};
use scriptbots_app::economy_audit::{self, EconomyAuditArgs};
use scriptbots_app::host_thread::{
    HostBootstrap, HostRecordingOptions, HostThread, HostThreadFaultError, HostThreadReceipt,
    RecordingSizeGuard,
};
#[cfg(test)]
use scriptbots_app::persisted_replay::{ReplayOperatorCommand, recorded_input_history};
use scriptbots_app::persisted_replay::{
    ReplayCheckpointSource, ReplayIdentityError, ReplayMirror, apply_recorded_operator_commands,
    canonicalize_replay_event_order, digest_due, format_replay_event, mirror_recorded_flush,
    recorded_digest_ticks, recorded_flush_ticks, recorded_input_history_through,
    replay_event_identity,
};
#[cfg(feature = "neuro")]
use scriptbots_app::validated_neuroflow_config;
use scriptbots_app::{
    BootstrapEvidenceV0, BrainPreset, CharacterizationLimitationsV0, CharacterizationTraceV2,
    ControlServerConfig, ControlServerReservation, FounderRecipe, RunIdentityV1, RunManifestV3,
    ScenarioDocumentV1, ScenarioIdentityV0, ScenarioInterventionV1, SharedAnalytics,
    ThreadPolicyV0, apply_scenario_interventions, create_brain_registry_for_config, install_brains,
    precedence::{
        ConfigFieldOverride, ConfigLayerKind, ConfigLayerStatement, ThreadPolicy,
        canonical_layer_bytes, resolve_config_layers, resolve_thread_policy,
    },
    regions::{AppRoot, RegionOutcome, ServiceRegion},
    renderer::{Renderer, RendererContext},
    terminal::TerminalRenderer,
    write_atomic_manifest_sidecar,
};
#[cfg(feature = "bevy_render")]
use scriptbots_bevy::{BevyRendererContext, render_png_offscreen as render_bevy_png};
#[cfg(test)]
use scriptbots_brain::{AssemblyBrain, DwraonBrain, MlpBrain};
use scriptbots_core::rng_domains::IslandId;
use scriptbots_core::sense_fixed::SenseProvider;
use scriptbots_core::{
    AgentUid, LEGACY_RENDER_ENV_NAMES, MapArtifact, NeuroflowActivationKind, NullPersistence,
    PersistenceAdmissionSession, RenderQuality, RenderTonemapMode, ReplayEventKind,
    ReplayInteractionKind, RuleBasedMapGenerator, ScriptBotsConfig, TickSummary, WorldDigestV1,
    WorldPersistence, WorldState, default_tileset_spec, map_legacy_render_env,
    parse_render_quality,
};
#[cfg(feature = "gui")]
use scriptbots_render::{render_png_offscreen, run_demo};
use scriptbots_runtime::HostPort;
use scriptbots_runtime::RunId;
use scriptbots_runtime::channel::{ChannelHostOptions, ChannelRunOutcome};
use scriptbots_runtime::{HostCoreOptions, HostSessionId, PlaybackSnapshot, ScheduledConfigPatch};
#[cfg(test)]
use scriptbots_storage::{INTERACTION_REPLAY_SEQ_BASE, NARRATIVE_INPUT_REPLAY_SEQ};
use scriptbots_storage::{
    PersistedReplayEvent, PersistenceGuarantee, ShutdownReceipt, StoragePipeline, StorageReader,
};
use scriptbots_world_gfx::sense_parity::{
    SenseBackendId, SenseDeterminism, SenseGateEvidenceV0, SenseLaneParityReport, SensePolicyV0,
    init_gpu_sense_provider, is_adapter_certified_exact, probe_gpu_adapter,
};
use scriptbots_world_gfx::wgpu;
use serde_json::{self, Value as JsonValue};
#[cfg(test)]
use std::collections::BTreeSet;
use std::process::{Command, Stdio};
use std::{
    collections::{BTreeMap, HashMap},
    env, fmt, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tracing::{debug, info, warn};

#[cfg(feature = "fast-alloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const DEFAULT_CHECKPOINT_INTERVAL: u64 = 1_000;
const DEFAULT_JOURNAL_STALL_TIMEOUT_SECS: u64 = 180;
const MAX_JOURNAL_STALL_TIMEOUT_SECS: u64 = 86_400;
const LIVE_RUN_POLICY: &str = "operator-controlled-until-stop-v1";

fn native_channel_options(cli: &AppCli) -> ChannelHostOptions {
    ChannelHostOptions {
        journal_stall_timeout: Some(std::time::Duration::from_secs(
            cli.journal_stall_timeout_secs,
        )),
        ..ChannelHostOptions::default()
    }
}

#[cfg(test)]
type SharedPersistenceAdmission = Arc<Mutex<PersistenceAdmissionSession>>;

#[derive(Clone, Copy)]
struct SenseRunSummary {
    tick: u64,
    saturations_total: u64,
}

impl SenseRunSummary {
    fn from_host_result(result: &Result<HostThreadReceipt>) -> Option<Self> {
        let receipt = host_observations(result)?;
        Some(Self {
            tick: receipt.snapshot.world.tick,
            saturations_total: receipt.sense_saturations_total,
        })
    }

    fn capture(world: &WorldState) -> Self {
        Self {
            tick: world.tick().0,
            saturations_total: world.sense_saturations_total(),
        }
    }
}

fn host_observations(result: &Result<HostThreadReceipt>) -> Option<&HostThreadReceipt> {
    match result {
        Ok(receipt) => Some(receipt),
        Err(error) => error
            .downcast_ref::<HostThreadFaultError>()
            .map(|failure| &failure.receipt),
    }
}

fn staged_interventions_at_stop(receipt: &HostThreadReceipt) -> Option<usize> {
    if !matches!(
        receipt.run.outcome,
        ChannelRunOutcome::Stopped | ChannelRunOutcome::ControllerDisconnected
    ) {
        return None;
    }
    match receipt.final_digest {
        Err(scriptbots_core::CharacterizationError::NonQuiescent {
            pending_deaths: 0,
            pending_spawns: 0,
            simulation_commands,
        }) if simulation_commands != 0 => Some(simulation_commands),
        _ => None,
    }
}

fn report_final_host_digest(result: &Result<HostThreadReceipt>) {
    let Some(receipt) = host_observations(result) else {
        return;
    };
    if let Some(pending_interventions) = staged_interventions_at_stop(receipt) {
        info!(
            target: "scriptbots::science",
            tick = receipt.snapshot.world.tick,
            pending_interventions,
            "Owner stopped with staged interventions and no final scientific digest"
        );
        return;
    }
    match &receipt.final_digest {
        Ok(digest) => info!(
            target: "scriptbots::science",
            tick = digest.tick.0,
            schema = %digest.schema,
            scientific_digest = %digest.overall,
            evaluator_state_covered = digest.evaluator_state_covered,
            factory_state_covered = digest.factory_state_covered,
            uncovered_families = ?digest.uncovered_families,
            uncovered_factory_families = ?digest.uncovered_factory_families,
            "Final owner scientific boundary observed"
        ),
        Err(error) => warn!(
            target: "scriptbots::science",
            tick = receipt.snapshot.world.tick,
            error = %error,
            "Final owner scientific digest unavailable"
        ),
    }
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum SenseBackendMode {
    /// Classical CPU fixed-point uniform grid spatial accumulator (deterministic reference).
    Cpu,
    /// GPU compute shader CSR binning and 64-bit integer tree reduction.
    Gpu,
    /// Auto-detect: select GPU only if certified exact on non-software adapter; otherwise honest CPU.
    Auto,
}

impl SenseBackendMode {
    #[allow(dead_code)]
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

struct ResolvedSenseConfig {
    policy: SensePolicyV0,
    provider: Option<Box<dyn SenseProvider>>,
}

fn resolve_sense_config(cli: &AppCli) -> Result<ResolvedSenseConfig> {
    let retained_report = load_sense_parity_report(cli)?;
    let certify = |info: &wgpu::AdapterInfo| {
        retained_report.as_ref().map_or_else(
            || is_adapter_certified_exact(info, None),
            |report| report.certified_evidence_for_adapter(info),
        )
    };
    match cli.sense_backend {
        SenseBackendMode::Cpu => Ok(ResolvedSenseConfig {
            policy: SensePolicyV0 {
                backend: SenseBackendId::Cpu,
                determinism: SenseDeterminism::Exact,
                source: "cli-flag".to_string(),
                certified_exact: true,
                allow_approximate: cli.allow_approximate_sense,
                gate_evidence: None,
                reason: "CPU fixed-point accumulator backend (default reference standard)"
                    .to_string(),
            },
            provider: None,
        }),
        SenseBackendMode::Gpu => {
            let (provider, info) = match init_gpu_sense_provider() {
                Ok(pair) => pair,
                Err(scriptbots_world_gfx::sense_wgsl::GpuSenseError::NoAdapter) => {
                    bail!(
                        "No compatible GPU adapter was found. Use '--sense-backend cpu' or install supported GPU hardware/drivers."
                    );
                }
                Err(err) => {
                    bail!(
                        "Failed to initialize GPU sensing device: {err}. Use '--sense-backend cpu' or verify GPU driver configuration."
                    );
                }
            };

            let certified_evidence = certify(&info);
            if let Some(evidence) = certified_evidence {
                info!(
                    adapter = %info.name,
                    backend = ?info.backend,
                    "GPU sensing backend initialized and certified exact by parity gate"
                );
                Ok(ResolvedSenseConfig {
                    policy: SensePolicyV0 {
                        backend: SenseBackendId::Gpu,
                        determinism: SenseDeterminism::Exact,
                        source: "cli-flag".to_string(),
                        certified_exact: true,
                        allow_approximate: cli.allow_approximate_sense,
                        gate_evidence: Some(evidence),
                        reason: format!("GPU sense backend certified exact on {}", info.name),
                    },
                    provider: Some(Box::new(provider)),
                })
            } else if cli.allow_approximate_sense {
                warn!(
                    adapter = %info.name,
                    backend = ?info.backend,
                    "Using approximate GPU sense backend under --allow-approximate-sense; run is NOT bit-exact reproducible"
                );
                eprintln!(
                    "WARNING: Using approximate GPU sense backend ({}). Simulation run is NOT bit-exact reproducible.",
                    info.name
                );
                Ok(ResolvedSenseConfig {
                    policy: SensePolicyV0 {
                        backend: SenseBackendId::Gpu,
                        determinism: SenseDeterminism::Approximate,
                        source: "cli-flag".to_string(),
                        certified_exact: false,
                        allow_approximate: true,
                        gate_evidence: None,
                        reason: format!(
                            "GPU sense backend permitted under --allow-approximate-sense for adapter '{}'",
                            info.name
                        ),
                    },
                    provider: Some(Box::new(provider)),
                })
            } else {
                let adapter_type_desc = if info.device_type == wgpu::DeviceType::Cpu {
                    " (software emulation)"
                } else {
                    ""
                };
                bail!(
                    "GPU sensing has not been certified bit-exact for adapter '{}{}' (backend {:?}). Running with GPU sensing on this target may produce non-reproducible simulation results. To proceed, explicitly specify '--allow-approximate-sense'.",
                    info.name,
                    adapter_type_desc,
                    info.backend
                );
            }
        }
        SenseBackendMode::Auto => Ok(resolve_auto_sense_config(
            cli.allow_approximate_sense,
            probe_gpu_adapter(),
            init_gpu_sense_provider,
            certify,
        )),
    }
}

fn load_sense_parity_report(cli: &AppCli) -> Result<Option<SenseLaneParityReport>> {
    let Some(path) = &cli.sense_parity_report else {
        return Ok(None);
    };
    if cli.sense_backend == SenseBackendMode::Cpu {
        bail!("--sense-parity-report requires --sense-backend gpu or auto");
    }
    // An explicit report is an input, not a best-effort discovery hint. Load it
    // once before adapter initialization and retain the same evidence for both
    // the auto probe and the independently selected production device.
    SenseLaneParityReport::load_from_file(path)
        .with_context(|| format!("cannot load --sense-parity-report {}", path.display()))
        .map(Some)
}

fn resolve_auto_sense_config<P: SenseProvider + 'static>(
    allow_approximate: bool,
    probed_info: Option<wgpu::AdapterInfo>,
    initialize: impl FnOnce() -> std::result::Result<
        (P, wgpu::AdapterInfo),
        scriptbots_world_gfx::sense_wgsl::GpuSenseError,
    >,
    mut certify: impl FnMut(&wgpu::AdapterInfo) -> Option<SenseGateEvidenceV0>,
) -> ResolvedSenseConfig {
    let probe_certified = probed_info
        .as_ref()
        .is_some_and(|info| certify(info).is_some());
    let reason = if probe_certified {
        match initialize() {
            Ok((provider, actual_info)) => {
                // Initialization selects its own adapter. Only evidence for that actual
                // device may certify the provider installed into the scientific world.
                if let Some(evidence) = certify(&actual_info) {
                    info!(
                        adapter = %actual_info.name,
                        "Auto selected GPU sense backend (certified exact)"
                    );
                    println!("Auto selected GPU sense backend ({})", actual_info.name);
                    return ResolvedSenseConfig {
                        policy: SensePolicyV0 {
                            backend: SenseBackendId::Gpu,
                            determinism: SenseDeterminism::Exact,
                            source: "auto".to_string(),
                            certified_exact: true,
                            allow_approximate,
                            gate_evidence: Some(evidence),
                            reason: format!(
                                "Auto selected certified exact GPU sense backend on {}",
                                actual_info.name
                            ),
                        },
                        provider: Some(Box::new(provider)),
                    };
                }
                format!(
                    "Auto selected CPU sense backend (honest default; initialized GPU adapter '{}' is not certified exact)",
                    actual_info.name
                )
            }
            Err(error) => format!(
                "Auto selected CPU sense backend (honest default; GPU initialization failed: {error})"
            ),
        }
    } else if let Some(info) = probed_info {
        if info.device_type == wgpu::DeviceType::Cpu {
            format!(
                "Auto selected CPU sense backend (honest default; detected adapter '{}' is a software fallback)",
                info.name
            )
        } else {
            format!(
                "Auto selected CPU sense backend (honest default; GPU adapter '{}' is not certified exact)",
                info.name
            )
        }
    } else {
        "Auto selected CPU sense backend (honest default; no GPU adapter available)".to_string()
    };
    info!(reason = %reason, "Auto selected CPU sense backend");
    println!("{reason}");
    ResolvedSenseConfig {
        policy: SensePolicyV0 {
            backend: SenseBackendId::Cpu,
            determinism: SenseDeterminism::Exact,
            source: "auto".to_string(),
            certified_exact: true,
            allow_approximate,
            gate_evidence: None,
            reason,
        },
        provider: None,
    }
}

fn emit_sense_startup_contract_policy(policy: &SensePolicyV0) {
    info!(
        target: "scriptbots::sense",
        sense_kernel = "fixed_point",
        sense_backend = %policy.backend,
        determinism = %policy.determinism,
        certified_exact = policy.certified_exact,
        frac_bits = scriptbots_core::sense_fixed::SENSE_FRAC_BITS,
        max_neighbors_assumed = scriptbots_core::sense_fixed::MAX_NEIGHBORS_ASSUMED,
        headroom_bits = scriptbots_core::sense_fixed::SENSE_HEADROOM_BITS,
        geometry = scriptbots_core::sense_fixed::SENSE_GEOMETRY,
        poly_max_err = scriptbots_core::sense_fixed::ACOS_MAX_ERROR,
        reason = %policy.reason,
        "sense numeric contract"
    );
    if policy.determinism == SenseDeterminism::Approximate {
        warn!(
            target: "scriptbots::sense",
            backend = %policy.backend,
            "approximate sensing backend enabled; run is NOT bit-exact reproducible across platforms or driver versions"
        );
        eprintln!(
            "WARNING: Using approximate GPU sense backend. Simulation run is NOT bit-exact reproducible across platforms/drivers."
        );
    }
}

fn emit_sense_startup_contract() {
    emit_sense_startup_contract_policy(&SensePolicyV0::default());
}

fn emit_sense_run_end(summary: SenseRunSummary, completed: bool) {
    emit_sense_run_end_policy(summary, completed, None);
}

fn emit_sense_run_end_policy(
    summary: SenseRunSummary,
    completed: bool,
    policy: Option<&SensePolicyV0>,
) {
    let determinism = policy
        .map(|p| p.determinism)
        .unwrap_or(SenseDeterminism::Exact);
    if determinism == SenseDeterminism::Approximate {
        warn!(
            target: "scriptbots::sense",
            "run completed with approximate sensing; results are non-reproducible"
        );
        eprintln!(
            "WARNING: Run completed with approximate GPU sense backend. Results are non-reproducible across platforms/drivers."
        );
    }
    let suspect = summary.saturations_total != 0;
    let status = if completed { "completed" } else { "error" };
    if suspect || !completed {
        warn!(
            target: "scriptbots::sense",
            tick = summary.tick,
            saturations_total = summary.saturations_total,
            determinism = %determinism,
            suspect,
            status,
            "sense run ended"
        );
    } else {
        info!(
            target: "scriptbots::sense",
            tick = summary.tick,
            saturations_total = summary.saturations_total,
            determinism = %determinism,
            suspect,
            status,
            "sense run ended"
        );
    }
}

fn main() -> Result<()> {
    // FIRST, before anything can mutate the process environment: pin the launch
    // environment so build provenance records what the user exported, not what
    // startup's thread-policy set_var smeared over it (bd-3p7i).
    let _launch_environment = scriptbots_app::LaunchEnvironmentV0::pin();
    // A self-check child consumes the parent's already-resolved launch, including
    // its schedule. Re-reading files or applying ambient configuration here could
    // make both children agree on a different experiment.
    if env::var("SCRIPTBOTS_DET_RUN").as_deref() == Ok("resolved-v1") {
        init_tracing();
        let (threads, input): (Option<usize>, DeterminismCheckInput) =
            serde_json::from_reader(io::stdin().lock())
                .context("read resolved determinism-check launch from stdin")?;
        configure_simulation_parallelism(threads)?;
        return run_det_child(
            &input.config,
            input.ticks,
            input.brain,
            founder_recipe_of(&input.scenario)?,
            &input.scenario.interventions,
        );
    }
    let (mut cli, requested_brain) = {
        let mut matches = AppCli::command().get_matches();
        // Fresh worlds default to Mixed. Only an operator-supplied preset constrains a restore.
        let brain_supplied = matches!(
            matches.value_source("brain"),
            Some(clap::parser::ValueSource::CommandLine | clap::parser::ValueSource::EnvVariable)
        );
        let cli = AppCli::from_arg_matches_mut(&mut matches).unwrap_or_else(|error| error.exit());
        let requested = brain_supplied.then_some(cli.brain);
        (cli, requested)
    };
    init_tracing();

    if cli.storage_stop_bytes.is_some() {
        ensure!(
            cli.storage == StorageMode::File && cli.subcommand.is_none(),
            "--storage-stop-bytes requires a fresh --storage file recording"
        );
    }
    if cli.checkpoint_at_start {
        anyhow::ensure!(cli.storage == StorageMode::File, "--checkpoint-at-start requires file storage");
        anyhow::ensure!(
            cli.subcommand.is_none() && storage_owning_startup_requested(&cli),
            "--checkpoint-at-start requires a fresh simulation launch"
        );
    }

    if let Some(AppSubcommand::Runs(command)) = &cli.subcommand {
        println!(
            "{}",
            serde_json::to_string_pretty(&run_storage_command(command)?)?
        );
        return Ok(());
    }

    if let Some(AppSubcommand::OpenPreset(args)) = &cli.subcommand {
        return open_scientific_preset(&cli, args);
    }

    if let Some(AppSubcommand::Evolve(args)) = cli
        .subcommand
        .take_if(|command| matches!(command, AppSubcommand::Evolve(_)))
    {
        return evolve_scenario(cli, args);
    }

    if let Some(AppSubcommand::Lab(ref lab_args)) = cli.subcommand {
        run_lab_subcommand(lab_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::LabReproduce(args)) = &cli.subcommand {
        return scriptbots_app::lab::reproduction::run(args);
    }

    if let Some(AppSubcommand::EconomyAudit(ref audit_args)) = cli.subcommand {
        let pass = economy_audit::run_economy_audit(audit_args)?;
        if pass {
            std::process::exit(0);
        } else {
            std::process::exit(1);
        }
    }

    if let Some(AppSubcommand::ReportArchipelago(ref report_args)) = cli.subcommand {
        let pass = archipelago_report::run_archipelago_report(report_args)?;
        if pass {
            std::process::exit(0);
        } else {
            std::process::exit(1);
        }
    }

    if let Some(AppSubcommand::TraceArchipelago(args)) = &cli.subcommand {
        return archipelago_report::trace_archipelago(args);
    }

    if let Some(AppSubcommand::ReplayArchipelago(args)) = &cli.subcommand {
        let report = archipelago_report::replay_archipelago(args)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.matched {
            bail!("archipelago replay diverged; see first_divergence in the comparison report");
        }
        return Ok(());
    }

    if let Some(AppSubcommand::ContinueArchipelago(args)) = &cli.subcommand {
        let result = archipelago_report::continue_archipelago(args)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }

    if let Some(AppSubcommand::MapGenerate(ref gen_args)) = cli.subcommand {
        run_map_generate(gen_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::MapApply(ref apply_args)) = cli.subcommand {
        run_map_apply(apply_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::Tournament(ref tournament_args)) = cli.subcommand {
        scriptbots_app::tournament::run_tournament_command(tournament_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::BranchStudy(ref study_args)) = cli.subcommand {
        run_branch_study_subcommand(study_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::Experiment(ref experiment_args)) = cli.subcommand {
        return run_experiment_subcommand(experiment_args);
    }

    if let Some(AppSubcommand::Replay(ref replay_args)) = cli.subcommand {
        run_replay_subcommand(replay_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::Reel(ref reel_args)) = cli.subcommand {
        run_reel_subcommand(reel_args)?;
        return Ok(());
    }

    if let Some(AppSubcommand::RenderAudio(ref render_args)) = cli.subcommand {
        scriptbots_app::render_audio::run_render_audio_subcommand(render_args)?;
        return Ok(());
    }

    if let Some(ref db_path) = cli.report_archipelago {
        let report_args = ReportArchipelagoArgs {
            db: db_path.clone(),
            run_id: None,
            json: None,
            verify_conservation: false,
        };
        let pass = archipelago_report::run_archipelago_report(&report_args)?;
        if pass {
            std::process::exit(0);
        } else {
            std::process::exit(1);
        }
    }

    if let Some(path) = cli.recover_storage.as_deref() {
        recover_storage(path)?;
        return Ok(());
    }

    if let Some(path) = cli.compare_host_db.as_deref() {
        return compare_host_checkpoint_cli(&cli, path);
    }
    if let Some(path) = cli.continue_host_db.as_deref() {
        return continue_host_checkpoint_cli(&cli, path, requested_brain);
    }
    if cli.checkpoint_handoff.is_some() && cli.storage != StorageMode::File {
        bail!(
            "--checkpoint-handoff requires --storage file for same-run, same-session continuation"
        );
    }

    // Determinism check child mode: run headless and emit JSON, then exit.
    if let Ok(flag) = env::var("SCRIPTBOTS_DET_RUN")
        && matches!(parse_bool(&flag), Some(true))
    {
        let ticks_env = env::var("SCRIPTBOTS_DET_TICKS").ok();
        let tick_limit = ticks_env.and_then(|s| s.parse::<u64>().ok()).unwrap_or(500);
        let (config, scenario, _) = compose_config_with_scenario(&cli)?;
        run_det_child(
            &config,
            tick_limit,
            cli.brain,
            founder_recipe_of(&scenario)?,
            &scenario.interventions,
        )?;
        return Ok(());
    }
    let (config, mut launch_scenario, config_overrides) = compose_config_with_scenario(&cli)?;
    // Resolve the effective bootstrap policy once: an explicit CLI/env value outranks
    // the scenario document's policy; the document outranks the built-in zero default.
    // The manifest, REST scenario view, and TUI header all read this same value.
    let effective_bootstrap_ticks = cli
        .bootstrap_ticks
        .unwrap_or(launch_scenario.bootstrap_ticks);
    if let Some(limit) = cli.run_ticks {
        if cli.mode != RendererMode::Server {
            bail!("--run-ticks requires --mode server");
        }
        if effective_bootstrap_ticks > limit {
            bail!(
                "--bootstrap-ticks {effective_bootstrap_ticks} exceeds --run-ticks {limit}; \
                 the finite-run limit includes bootstrap"
            );
        }
    }
    launch_scenario.bootstrap_ticks = effective_bootstrap_ticks;
    let launch_scenario_shared = Arc::new(launch_scenario.clone());

    if let Some(ticks) = cli.characterize_v0 {
        configure_simulation_parallelism(launch_thread_policy(&cli, None).threads)?;
        run_characterization_v0(&cli, config, launch_scenario, config_overrides, ticks)?;
        return Ok(());
    }

    // Resolve sense backend policy and preflight adapter requirements before any storage writes.
    let resolved_sense = resolve_sense_config(&cli)?;
    emit_sense_startup_contract_policy(&resolved_sense.policy);

    // Validate any path that will eventually create a world/storage runtime
    // before configuration writes, auto-tuning sweeps, thread-priority
    // changes, or database reservation. Explicitly non-interactive commands
    // do not need a renderer and retain their independent contracts.
    let storage_owning_startup = storage_owning_startup_requested(&cli);
    let resolved_renderer = if storage_owning_startup && cli.checkpoint_handoff.is_none() {
        preflight_renderer_startup(&cli)?
    } else {
        None
    };
    let control_reservation = if resolved_renderer.is_some() {
        let mut control_config = ControlServerConfig::try_from_env()?;
        control_config.checkpoint_retention_limits =
            scriptbots_storage::CheckpointRetentionLimits {
                max_count: cli.checkpoint_max_count,
                max_bytes: cli.checkpoint_max_bytes,
            };
        control_config.scenario = Some(Arc::clone(&launch_scenario_shared));
        Some(ControlServerReservation::prepare(control_config)?)
    } else {
        None
    };

    if let Some(outcome) = maybe_emit_config(&cli, &config)?
        && matches!(outcome, ConfigEmitOutcome::Exit)
    {
        return Ok(());
    }

    if cli.replay_db.is_some() {
        configure_simulation_parallelism(launch_thread_policy(&cli, None).threads)?;
        run_replay_cli(
            &cli,
            &config,
            founder_recipe_of(&launch_scenario)?,
            &launch_scenario.interventions,
        )?;
        return Ok(());
    }

    if let Some(islands) = cli.run_archipelago {
        ensure_recorded_archipelago_scenario(&launch_scenario)?;
        let founders = founder_recipe_of(&launch_scenario)?;
        let path = cli
            .archipelago_db
            .as_ref()
            .context("--archipelago-db is required")?;
        let path = path
            .to_str()
            .context("archipelago database path is not UTF-8")?;
        let ticks = cli.archipelago_ticks;
        let env_threads = std::env::var("SCRIPTBOTS_MAX_THREADS")
            .ok()
            .and_then(|raw| raw.parse::<usize>().ok())
            .filter(|threads| *threads > 0);
        let mut policy = resolve_thread_policy(cli.threads, env_threads, None, cli.low_power);
        let threads = policy.threads.unwrap_or(1);
        if threads == 0 {
            bail!("recorded archipelago requires a positive thread count");
        }
        policy.threads = Some(threads);
        let identity = RunIdentityV1::new(
            allocate_run_id(),
            run_started_at_unix_ms()?,
            Some(ticks),
            None,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let result = pool.install(|| {
            archipelago_report::run_recorded_archipelago(
                config,
                islands,
                ticks,
                cli.brain,
                founders,
                path,
                &cli.archipelago_options,
                |world| {
                    let manifest = build_run_manifest_with_sense_policy(
                        world,
                        identity,
                        launch_scenario,
                        policy,
                        config_overrides,
                        Some(resolved_sense.policy.clone()),
                    )?;
                    Ok(manifest.to_storage_record()?)
                },
            )
        })?;
        println!("{}", serde_json::to_string(&result)?);
        return Ok(());
    }

    if let Some(ref run_db) = cli.create_bundle {
        let output_dir = cli
            .bundle_output
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("{}-bundle", run_db.display())));
        run_create_bundle_cli(run_db, &output_dir)?;
        return Ok(());
    }

    if let Some(ref bundle_path) = cli.verify_bundle {
        run_verify_bundle_cli(bundle_path)?;
        return Ok(());
    }

    if let Some(ref goal) = cli.lab_goal {
        run_lab_cli(&cli, goal)?;
        return Ok(());
    }

    if let Some(ticks) = cli.det_check {
        run_det_check(
            config,
            launch_scenario,
            cli.brain,
            ticks,
            launch_thread_policy(&cli, None).threads,
        )?;
        return Ok(());
    }
    if let Some(ticks) = cli.det_check_archipelago {
        run_archipelago_det_check(
            config,
            &launch_scenario,
            cli.brain,
            &cli.archipelago_options,
            ticks,
        )?;
        return Ok(());
    }

    // Optional: profiling runs (headless). Execute and exit if specified.
    let thresholds = thresholds_from_cli(&cli);
    if cli.profile_steps.is_some() || cli.profile_storage_steps.is_some() {
        let profile_thread_policy = launch_thread_policy(&cli, None);
        // The same resolved value reaches Rayon's builder in the headless lane.
        configure_simulation_parallelism(profile_thread_policy.threads)?;
        if let Some(ticks) = cli.profile_steps {
            profile_world_steps(
                &config,
                ticks,
                cli.brain,
                founder_recipe_of(&launch_scenario)?,
                &launch_scenario.interventions,
            )?;
        }
        if let Some(ticks) = cli.profile_storage_steps {
            profile_world_steps_with_storage(
                &config,
                ticks,
                cli.brain,
                cli.storage,
                thresholds,
                profile_thread_policy,
                launch_scenario.clone(),
                config_overrides.clone(),
            )?;
        }
        return Ok(());
    }

    // Automated profiling sweep (child-process based)
    if let Some(ticks) = cli.profile_sweep {
        run_profile_sweep(&config, ticks, &cli)?;
        return Ok(());
    }

    if !storage_owning_startup {
        bail!("internal error: non-interactive command reached runtime startup");
    }

    // Auto-tune: run a quick sweep for the chosen storage mode, apply best settings, then continue.
    let mut thresholds = thresholds;
    let mut auto_tune_threads: Option<usize> = None;
    if let Some(ticks) = cli.auto_tune
        && let Some(best) = pick_best_for_storage(
            &config,
            ticks,
            cli.brain,
            cli.storage,
            cli.threads,
            cli.low_power,
        )?
    {
        // The probe RECOMMENDS; it does not decide. Whether the recommendation is
        // taken is settled by resolve_thread_policy below, which is what keeps a
        // probe child's tuning from leaking into a run whose operator had already
        // made the decision themselves.
        auto_tune_threads = Some(best.threads);
        // Apply thresholds if not provided via CLI
        if cli.storage_thresholds.is_none() {
            thresholds = ThresholdsOverride {
                tick: Some(best.tick),
                agent: Some(best.agent),
                event: Some(best.event),
                metric: Some(best.metric),
            };
        }
        println!(
            "{} Auto-tune selected: threads={} storage={} thresholds={},{},{},{} ({:.0} tps)",
            "✔".green().bold(),
            best.threads,
            match cli.storage {
                StorageMode::File => "file",
                StorageMode::Memory => "memory",
            },
            best.tick,
            best.agent,
            best.event,
            best.metric,
            best.tps
        );
    }

    // Resolve the thread budget before world creation. Precedence is resolved
    // in ONE place, by a pure function, rather than
    // by whichever branch of a chain happened to run last — see
    // `scriptbots_app::precedence`. The bug that arrangement used to hide: a user
    // who exported SCRIPTBOTS_MAX_THREADS=16 and passed --low-power had their
    // explicit value silently replaced with 2.
    let policy = launch_thread_policy(&cli, auto_tune_threads);
    tracing::info!(
        threads = ?policy.threads,
        source = %policy.source,
        overridden = ?policy.overridden.map(|source| source.to_string()),
        "resolved thread policy"
    );
    if let Some(overridden) = policy.overridden {
        // Visible, not silent. This is the correct outcome of the precedence
        // rules, but the user must learn it from the program rather than from a
        // surprising performance number.
        tracing::info!(
            winner = %policy.source,
            declined = %overridden,
            "a less specific configuration layer was declined"
        );
    }
    tracing::debug!(
        sensor_layout_digest = scriptbots_core::SENSOR_LAYOUT_DIGEST,
        sensor_count = scriptbots_core::INPUT_SIZE,
        "canonical sensor layout loaded"
    );
    // Publish renderer environment before creating any Rayon workers (bd-o0cq).
    PreThreadEnvironment {
        render_watermark: cli.debug_watermark,
        render_safe: cli.renderer_safe || cli.low_power,
        prefer_high_performance_gpu: true,
    }
    .publish();
    configure_simulation_parallelism(policy.threads)?;

    // Apply OS-level priority niceness where supported.
    apply_process_niceness(cli.low_power)?;
    let mut ordered_interventions = launch_scenario.interventions.iter().collect::<Vec<_>>();
    ordered_interventions.sort_by_key(|patch| patch.tick);
    let schedule = ordered_interventions
        .into_iter()
        .enumerate()
        .map(|(index, patch)| {
            let sequence = u64::try_from(index)
                .ok()
                .and_then(|index| index.checked_add(1))
                .ok_or_else(|| anyhow!("scenario schedule identity exhausted"))?;
            ScheduledConfigPatch::new(
                sequence,
                scriptbots_core::Tick(patch.tick),
                patch.set.clone(),
            )
            .map_err(anyhow::Error::msg)
        })
        .collect::<Result<Vec<_>>>()?;
    let (
        mut bootstrapped_world,
        mut persistence,
        analytics,
        mut storage_pipeline,
        pending_manifest,
    ) = bootstrap_world(
        config,
        BootstrapRequest {
            brain_preset: cli.brain,
            storage_mode: cli.storage,
            thresholds,
            bootstrap_ticks: effective_bootstrap_ticks,
            requested_tick_budget: cli.run_ticks,
            thread_policy: policy,
            scenario: launch_scenario,
            config_overrides,
            sense_policy: Some(resolved_sense.policy.clone()),
            sense_provider: resolved_sense.provider,
        },
    )?;
    let session_id = HostSessionId::new(rand::random());
    if let Err(error) = storage_pipeline.checkpoint_writer().configure_retention(
        scriptbots_storage::CheckpointRetentionLimits {
            max_count: cli.checkpoint_max_count,
            max_bytes: cli.checkpoint_max_bytes,
        },
    ) {
        return finish_with_storage(Err(error.into()), "checkpoint retention startup", || {
            shutdown_storage(&mut storage_pipeline).map(|_| ())
        });
    }
    let journal = match storage_pipeline.journal_port(session_id, Default::default()) {
        Ok(journal) => journal,
        Err(error) => {
            return finish_with_storage(Err(error.into()), "host journal startup", || {
                let finalization =
                    finalize_world_persistence(&mut bootstrapped_world, &mut persistence);
                finalize_then_shutdown_storage(finalization, &mut storage_pipeline)
            });
        }
    };
    let capture_agent_visuals = cli.dump_png.is_some()
        || resolved_renderer
            .as_ref()
            .is_some_and(|(_, renderer)| renderer.name() != "server");
    #[cfg(feature = "bevy_render")]
    let semantic_capture = cli.dump_semantic_png.clone().map(|path| {
        (
            path,
            cli.png_size
                .as_deref()
                .and_then(parse_png_size)
                .unwrap_or((1600, 900)),
        )
    });
    let bootstrap = HostBootstrap {
        ticks: effective_bootstrap_ticks,
        schedule,
        on_completed: Some(Box::new(move |world| {
            emit_run_manifest(world, pending_manifest, effective_bootstrap_ticks);
            if effective_bootstrap_ticks == 0 {
                info!("Initialized seeded world at tick zero without bootstrap advancement");
            } else {
                info!(
                    tick = world.tick().0,
                    bootstrap_ticks = effective_bootstrap_ticks,
                    "Owner completed bootstrap and its journal commitments"
                );
            }
            #[cfg(feature = "bevy_render")]
            if let Some((path, (width, height))) = semantic_capture {
                let bytes = render_bevy_png(world, width, height)?;
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, bytes)?;
                println!(
                    "Wrote semantic projection {} ({width}x{height}; CPU reference raster, NOT GPU-rendered)",
                    path.display()
                );
            }
            Ok(())
        })),
    };
    let mut size_guard = cli.storage_stop_bytes.map(|limit| {
        RecordingSizeGuard::new(PathBuf::from(storage_pipeline.storage_path()), limit)
    });
    let host = match HostThread::spawn_recorded(
        session_id,
        bootstrapped_world,
        persistence,
        Box::new(journal),
        HostCoreOptions {
            initial_playback: PlaybackSnapshot {
                paused: true,
                speed_multiplier: 1.0,
            },
            capture_agent_visuals,
            trace_history_capacity: if cli.checkpoint_handoff.is_some() {
                256
            } else {
                0
            },
            stop_at_tick: cli.run_ticks.map(scriptbots_core::Tick),
            ..Default::default()
        },
        native_channel_options(&cli),
        bootstrap,
        HostRecordingOptions {
            origin_writer: cli.checkpoint_at_start.then(|| storage_pipeline.checkpoint_writer()),
            size_guard: size_guard.clone(),
        },
    ) {
        Ok(host) => host,
        Err(error) => {
            return finish_with_storage(Err(error), "host startup", || {
                shutdown_storage(&mut storage_pipeline).map(|_| ())
            });
        }
    };
    if let Some(checkpoint_id) = cli.checkpoint_handoff.as_deref() {
        return finish_checkpoint_handoff(
            host,
            storage_pipeline,
            checkpoint_id,
            JsonValue::Object(Default::default()),
        );
    }
    let host_port = host.port();
    let mut control_to_close = None;

    // Capture every ordinary post-bootstrap exit so the exact retained tail is
    // finalized and the worker is acknowledged before this function returns.
    let runtime_result = (|| -> Result<()> {
        // Check size before launching controls or submitting the initial Resume.
        if let Some(guard) = &mut size_guard
            && let Some(reason) = guard.reached(host_port.snapshot_hub().latest().world.tick)?
        {
            eprintln!("{reason}; draining recording");
            return Ok(());
        }
        if cli.run_ticks == Some(effective_bootstrap_ticks) {
            return Ok(());
        }
        #[cfg(feature = "bevy_render")]
        if cli.dump_semantic_png.is_some() {
            return Ok(());
        }
        #[cfg(feature = "bevy_render")]
        if let Some(scene) = &cli.dump_scene_png {
            return run_scene_capture_cli(scene);
        }
        // Optional: dump a PNG snapshot and exit (no UI launched).
        if let Some(path) = cli.dump_png.as_ref() {
            #[cfg(feature = "gui")]
            {
                let (w, h) = cli
                    .png_size
                    .as_deref()
                    .and_then(parse_png_size)
                    .unwrap_or((1600, 900));

                let bytes = {
                    let snapshot = host_port.snapshot_hub().latest();
                    // Prefer wgpu compositor path if requested via env; otherwise fallback CPU raster
                    if matches!(
                        std::env::var("SB_WGPU_DUMP").ok().as_deref(),
                        Some("1" | "true" | "yes" | "on")
                    ) {
                        scriptbots_render::world_compositor::render_wgpu_png_offscreen(
                            &snapshot, w, h,
                        )
                        .map_err(|error| anyhow::anyhow!("wgpu snapshot failed: {error}"))?
                    } else {
                        render_png_offscreen(&snapshot, w, h)
                    }
                };
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                fs::write(path, &bytes)?;
                println!(
                    "{} Wrote snapshot {} ({}x{})",
                    "✔".green().bold(),
                    path.display(),
                    w,
                    h
                );
                return Ok(());
            }
            #[cfg(not(feature = "gui"))]
            {
                // Avoid unused-variable warning when GUI is not enabled.
                let _ = path;
                bail!("--dump-png requires GUI feature; recompile with --features gui");
            }
        }
        let (active_mode, renderer) = resolved_renderer.ok_or_else(|| {
            anyhow::anyhow!("interactive renderer was not resolved before startup")
        })?;
        let control_reservation = control_reservation
            .ok_or_else(|| {
                anyhow::anyhow!("control listeners were not reserved before runtime startup")
            })?
            .with_checkpoint_writer(storage_pipeline.checkpoint_writer());
        // Stopped and joined when this closure returns, before storage teardown.
        let _checkpoints = CheckpointRecorder::spawn(
            host_port.clone(),
            storage_pipeline.checkpoint_writer(),
            cli.checkpoint_interval,
        );
        let (control_runtime, command_submit) =
            control_reservation.launch(host_port.clone(), renderer.name() != "terminal")?;
        // Retain teardown ownership even if renderer startup fails.
        let control_runtime = control_to_close.insert(control_runtime);
        info!(
            requested_mode = cli.mode.as_str(),
            active_mode = active_mode.as_str(),
            renderer = renderer.name(),
            "Starting ScriptBots simulation shell"
        );
        let context = RendererContext {
            host: host_port.clone(),
            analytics: analytics.clone(),
            control_runtime,
            command_submit,
            scenario: Arc::clone(&launch_scenario_shared),
        };
        if let Some(guard) = &size_guard {
            guard.enable_live();
        }
        renderer.run(context)
    })();
    let runtime_result = runtime_result.and_then(|()| {
        if let Some(limit) = cli.run_ticks {
            let completed = host_port.snapshot_hub().latest().world.tick;
            if completed != limit {
                bail!("finite run stopped at tick {completed} before --run-ticks {limit}");
            }
        }
        Ok(())
    });
    drop(host_port);
    let teardown = close_runtime_regions(
        control_to_close,
        host,
        storage_pipeline,
        Some(resolved_sense.policy),
    );
    let measurement = size_guard.as_ref().map_or(Ok(()), RecordingSizeGuard::measurement_result);
    teardown.finish(prefer_storage_failure(runtime_result, measurement, "recording runtime"))
}

/// Records full owner replay sources when each interval is reached. The journal cut,
/// schedule and raw persistence state allow later reconstruction of intervening frames.
///
/// Capture happens on the world owner at a quiescent boundary and the row is written by
/// the storage worker. A refused capture (for example while a persistence batch is in
/// flight) is retried on the next poll; a paused world is not recorded twice.
struct CheckpointRecorder {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl CheckpointRecorder {
    const POLL: std::time::Duration = std::time::Duration::from_millis(250);

    fn spawn(
        host: scriptbots_runtime::channel::ChannelHostPort,
        writer: scriptbots_storage::StorageCheckpointWriter,
        interval: u64,
    ) -> Option<Self> {
        use std::sync::atomic::Ordering;
        if interval == 0 {
            return None;
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        // A bootstrap can finish past the first interval. Capture that stable cut
        // before the frontend can resume; publication still runs on the worker.
        let initial = if host.snapshot_hub().latest().world.tick >= interval {
            host.capture_host_checkpoint_v1().ok()
        } else {
            None
        };
        let spawned = std::thread::Builder::new()
            .name("scriptbots-checkpoints".to_owned())
            .spawn(move || {
                let mut last_recorded: Option<u64> = None;
                let mut pending = initial;
                loop {
                    // A short run can close the frontend before this worker's first
                    // timeslice. Give a due/pending capture one last bounded attempt.
                    let stopping = thread_stop.load(Ordering::Acquire);
                    let tick = host.snapshot_hub().latest().world.tick;
                    let due = last_recorded.map_or(tick >= interval, |last| {
                        tick >= (last / interval).saturating_add(1).saturating_mul(interval)
                    });
                    if due && pending.is_none() {
                        match host.capture_host_checkpoint_v1() {
                            Ok(checkpoint) => {
                                let captured = checkpoint.tick().0;
                                if last_recorded.is_none_or(|last| captured > last) {
                                    pending = Some(checkpoint);
                                }
                            }
                            Err(error) => {
                                debug!(tick, %error, "interval checkpoint capture deferred");
                            }
                        }
                    }
                    if let Some(checkpoint) = &pending {
                        let captured = checkpoint.tick().0;
                        match writer.record_interval(checkpoint, interval) {
                            Ok(ordinal) => {
                                info!(tick = captured, ordinal, "recorded interval checkpoint");
                                last_recorded = Some(captured);
                                pending = None;
                                // Give the window after this checkpoint a canonical
                                // digest so `--checkpoint-start` replay is non-vacuous.
                                if let Err(error) = host.request_replay_world_digest() {
                                    warn!(tick = captured, %error, "replay digest request refused");
                                }
                            }
                            Err(error) => {
                                if matches!(
                                    error,
                                    scriptbots_storage::StorageError::CheckpointCapacityExceeded { .. }
                                ) {
                                    warn!(tick = captured, %error, disposition = "optional_capture_disabled", "interval checkpoint retention exhausted; science and controls continue");
                                    break;
                                }
                                warn!(tick = captured, %error, "interval checkpoint receipt is unconfirmed; retaining exact payload for retry");
                            }
                        }
                    }
                    if stopping {
                        break;
                    }
                    std::thread::park_timeout(Self::POLL);
                }
            });
        match spawned {
            Ok(handle) => Some(Self {
                stop,
                handle: Some(handle),
            }),
            Err(error) => {
                warn!(%error, "interval checkpoint recorder could not start; continuing without it");
                None
            }
        }
    }
}

impl Drop for CheckpointRecorder {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

struct RuntimeTeardown {
    outcomes: Vec<RegionOutcome>,
    control_result: Result<()>,
    storage_result: Result<()>,
    sense_summary: Option<SenseRunSummary>,
    sense_policy: Option<SensePolicyV0>,
}

impl RuntimeTeardown {
    fn finish(self, runtime_result: Result<()>) -> Result<()> {
        let runtime_result = match (runtime_result, self.control_result) {
            (Ok(()), control_result) => control_result,
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(control_error)) => Err(error).context(format!(
                "control runtime shutdown also failed: {control_error:#}"
            )),
        };
        // Each region also has a recorded outcome, including panic isolation. The
        // one-shot results below retain typed causes instead of parsing those logs.
        debug!(regions = self.outcomes.len(), "runtime regions finalized");
        let result = prefer_storage_failure(runtime_result, self.storage_result, "runtime");
        if let Some(summary) = self.sense_summary {
            emit_sense_run_end_policy(summary, result.is_ok(), self.sense_policy.as_ref());
        }
        result
    }
}

/// Finalizers execute synchronously in dependency order. Their internal service
/// waits retain their existing limits; AppRoot cannot interrupt an in-flight join.
fn close_runtime_regions(
    control: Option<scriptbots_app::ControlRuntime>,
    host: HostThread,
    mut storage: StoragePipeline,
    sense_policy: Option<SensePolicyV0>,
) -> RuntimeTeardown {
    let (host_tx, host_rx) = std::sync::mpsc::sync_channel::<Result<HostThreadReceipt>>(1);
    let (control_tx, control_rx) = std::sync::mpsc::sync_channel(1);
    let (storage_tx, storage_rx) = std::sync::mpsc::sync_channel(1);
    let mut root = AppRoot::new();
    root.register(ServiceRegion::new(
        "storage-pipeline",
        Budget::with_deadline_at_secs(30),
        move |_| {
            // No blocking receive: the preceding host finalizer must already
            // have returned. Even a panicked host finalizer cannot skip storage.
            let host_result = host_rx.try_recv().unwrap_or_else(|error| {
                Err(anyhow!("host finalizer returned no owner receipt: {error}"))
            });
            let sense_summary = SenseRunSummary::from_host_result(&host_result);
            let finalization = host_result.and_then(|receipt| {
                // Ordered shutdown leaves the next tick's interventions
                // staged in the journal. This includes closing the last UI
                // controller, which requests the owner's fail-safe shutdown.
                // No digest exists for that boundary, but storage still
                // owes the full committed prefix.
                if staged_interventions_at_stop(&receipt).is_none() {
                    receipt
                        .final_digest
                        .context("final owner scientific digest unavailable")?;
                }
                Ok(StorageFinalization {
                    admitted_tail: false,
                    required_tick: receipt.required_persistence_tick,
                })
            });
            let has_finalization = finalization.is_ok();
            let shutdown = shutdown_storage(&mut storage);
            let shutdown_outcome = teardown_outcome(&shutdown, "storage shutdown acknowledged");
            let result = finish_storage_shutdown(finalization, shutdown);
            // A host failure must remain the returned primary cause, but it is
            // not evidence that the storage worker failed its own shutdown.
            let outcome = if has_finalization {
                teardown_outcome(&result, "storage shutdown acknowledged and tail validated")
            } else {
                shutdown_outcome
            };
            if storage_tx.send((result, sense_summary)).is_err() {
                return Outcome::Err("storage teardown result receiver disconnected".to_owned());
            }
            outcome
        },
    ));
    root.register(ServiceRegion::new(
        "simulation-host",
        Budget::with_deadline_at_secs(15),
        move |_| {
            let result = host.join();
            report_final_host_digest(&result);
            let outcome = teardown_outcome(&result, "host finalized and joined");
            if host_tx.send(result).is_err() {
                return Outcome::Err("host teardown result receiver disconnected".to_owned());
            }
            outcome
        },
    ));
    root.register(ServiceRegion::new(
        "control-server",
        Budget::with_deadline_at_secs(15),
        move |_| {
            let detail = if control.is_some() {
                "control runtime shut down"
            } else {
                "control runtime was not launched"
            };
            let result = control.map_or(Ok(()), |runtime| runtime.shutdown());
            let outcome = teardown_outcome(&result, detail);
            if control_tx.send(result).is_err() {
                return Outcome::Err("control teardown result receiver disconnected".to_owned());
            }
            outcome
        },
    ));
    let outcomes = root.close();
    let control_result = control_rx.try_recv().unwrap_or_else(|error| {
        region_result(&outcomes, "control-server")
            .and_then(|()| Err(anyhow!("control finalizer returned no result: {error}")))
    });
    let (storage_result, sense_summary) = storage_rx.try_recv().unwrap_or_else(|error| {
        (
            region_result(&outcomes, "storage-pipeline")
                .and_then(|()| Err(anyhow!("storage finalizer returned no result: {error}"))),
            None,
        )
    });
    RuntimeTeardown {
        outcomes,
        control_result,
        storage_result,
        sense_summary,
        sense_policy,
    }
}

fn teardown_outcome<T>(result: &Result<T>, success: &str) -> Outcome<String, String> {
    match result {
        Ok(_) => Outcome::ok(success.to_owned()),
        Err(error) => Outcome::Err(format!("{error:#}")),
    }
}

fn prefer_storage_failure<T>(
    operation: Result<T>,
    storage: Result<()>,
    operation_name: &str,
) -> Result<T> {
    match (operation, storage) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(operation_error), Ok(())) => Err(operation_error),
        (Ok(_), Err(storage_error)) => Err(storage_error),
        (Err(operation_error), Err(storage_error)) => {
            Err(storage_error).context(format!("{operation_name} also failed: {operation_error:#}"))
        }
    }
}

/// Map one region's recorded outcome back into the `Result` contract the caller
/// already had. Region errors currently carry diagnostic strings, not typed causes.
fn region_result(outcomes: &[RegionOutcome], name: &str) -> Result<()> {
    let Some(region) = outcomes.iter().find(|outcome| outcome.name == name) else {
        return Err(anyhow!("region {name} reported no teardown outcome"));
    };
    match &region.outcome {
        Outcome::Ok(_) => Ok(()),
        Outcome::Err(error) => Err(anyhow!(error.clone())),
        Outcome::Cancelled(reason) => Err(anyhow!(
            "region {name} finalizer reported cancellation: {reason:?}"
        )),
        Outcome::Panicked(payload) => Err(anyhow!("region {name} finalizer panicked: {payload}")),
    }
}

fn finish_with_storage<T>(
    operation: Result<T>,
    operation_name: &str,
    finish: impl FnOnce() -> Result<()>,
) -> Result<T> {
    // Invoke cleanup unconditionally before inspecting the operation result.
    // This is the ordinary-error boundary for every storage-owning host path.
    let storage = finish();
    prefer_storage_failure(operation, storage, operation_name)
}

fn shutdown_storage(pipeline: &mut StoragePipeline) -> Result<scriptbots_storage::ShutdownReceipt> {
    pipeline
        .shutdown()
        .context("FrankenSQLite worker failed during acknowledged shutdown")
}

#[derive(Debug, Clone, Copy)]
struct StorageFinalization {
    admitted_tail: bool,
    required_tick: Option<u64>,
}

fn finalize_world_persistence(
    world: &mut WorldState,
    persistence: &mut PersistenceAdmissionSession,
) -> Result<StorageFinalization> {
    let mut admitted_tail = false;
    if persistence.fault().is_some() {
        admitted_tail |= persistence
            .retry_pending(world)
            .context("failed to re-admit the retained persistence batch before shutdown")?;
    }

    match persistence.finalize(world) {
        Ok(admitted) => admitted_tail |= admitted,
        Err(first_error) if persistence.has_pending_batch() => {
            // Finalization itself can create the retained batch. Retry that
            // exact batch before closing worker admission; never reconstruct it.
            let retried = persistence.retry_pending(world).with_context(|| {
                format!(
                    "failed to re-admit the final partial persistence batch after its first rejection: {first_error}"
                )
            })?;
            if !retried {
                bail!(
                    "final persistence admission failed without retaining an exact retry batch: {first_error}"
                );
            }
            admitted_tail = true;
        }
        Err(error) => return Err(error).context("failed to finalize persistence boundary"),
    }

    if persistence.fault().is_some() || persistence.has_pending_batch() {
        bail!("storage finalization left an unresolved retained persistence batch");
    }

    Ok(StorageFinalization {
        admitted_tail,
        // Admission history, rather than the current cadence setting, is the
        // shutdown contract. A runtime update may disable persistence after a
        // batch was admitted, and bootstrap origins can admit a real tick-zero
        // batch even though an untouched tick-zero world has no batch at all.
        required_tick: persistence.last_admitted_tick().map(|tick| tick.0),
    })
}

#[cfg(test)]
fn finalize_and_shutdown_storage(
    world: &Arc<Mutex<WorldState>>,
    persistence: &SharedPersistenceAdmission,
    pipeline: &mut StoragePipeline,
) -> Result<()> {
    let finalization = (|| -> Result<StorageFinalization> {
        let mut world = world
            .lock()
            .map_err(|error| anyhow::anyhow!("world mutex poisoned during shutdown: {error}"))?;
        let mut persistence = persistence.lock().map_err(|error| {
            anyhow::anyhow!("persistence session mutex poisoned during shutdown: {error}")
        })?;
        finalize_world_persistence(&mut world, &mut persistence)
    })();
    finalize_then_shutdown_storage(finalization, pipeline)
}

fn finalize_then_shutdown_storage(
    finalization: Result<StorageFinalization>,
    pipeline: &mut StoragePipeline,
) -> Result<()> {
    let shutdown = shutdown_storage(pipeline);
    finish_storage_shutdown(finalization, shutdown)
}

fn finish_storage_shutdown(
    finalization: Result<StorageFinalization>,
    shutdown: Result<ShutdownReceipt>,
) -> Result<()> {
    match (finalization, shutdown) {
        (Ok(finalization), Ok(receipt)) => {
            let receipt = validate_shutdown_receipt(finalization, receipt)?;
            if finalization.admitted_tail {
                info!("Admitted and committed final partial persistence batch");
            }
            info!(
                committed_tick = ?receipt.committed_tick,
                guarantee = ?receipt.guarantee,
                admitted_batch_id = ?receipt.watermarks.admitted.map(|batch_id| batch_id.get()),
                applied_batch_id = ?receipt.watermarks.applied.map(|batch_id| batch_id.get()),
                durable_batch_id = ?receipt.watermarks.durable.map(|batch_id| batch_id.get()),
                analytics_revision = receipt.analytics_revision,
                "FrankenSQLite worker shut down with an explicit persistence receipt"
            );
            Ok(())
        }
        (Err(finalization_error), Ok(_)) => Err(finalization_error),
        (Ok(_), Err(shutdown_error)) => Err(shutdown_error),
        (Err(finalization_error), Err(shutdown_error)) => Err(finalization_error).context(format!(
            "FrankenSQLite worker shutdown also failed: {shutdown_error:#}"
        )),
    }
}

fn validate_shutdown_receipt(
    finalization: StorageFinalization,
    receipt: ShutdownReceipt,
) -> Result<ShutdownReceipt> {
    let watermarks = receipt.watermarks;
    let closed_watermark_prefix = match receipt.guarantee {
        PersistenceGuarantee::Durable => {
            watermarks.admitted == watermarks.applied && watermarks.applied == watermarks.durable
        }
        PersistenceGuarantee::CommittedVolatile => {
            watermarks.admitted == watermarks.applied && watermarks.durable.is_none()
        }
    };
    if receipt.committed_tick != finalization.required_tick || !closed_watermark_prefix {
        let expected = match receipt.guarantee {
            PersistenceGuarantee::Durable => "admitted == applied == durable",
            PersistenceGuarantee::CommittedVolatile => "admitted == applied and durable == None",
        };
        bail!(
            "invalid FrankenSQLite shutdown receipt: guarantee={:?}, committed_tick={:?}, required_tick={:?}, admitted={:?}, applied={:?}, durable={:?}; expected {expected}",
            receipt.guarantee,
            receipt.committed_tick,
            finalization.required_tick,
            watermarks.admitted.map(|batch_id| batch_id.get()),
            watermarks.applied.map(|batch_id| batch_id.get()),
            watermarks.durable.map(|batch_id| batch_id.get()),
        );
    }
    Ok(receipt)
}

/// Apply the resolved budget as a value before any world initializes Rayon.
/// An inherited `RAYON_NUM_THREADS` is a default, not an override of an explicit
/// policy. Failure to install the requested pool stops startup before storage
/// registration rather than silently running science at a different width.
fn configure_simulation_parallelism(threads: Option<usize>) -> Result<()> {
    if let Some(threads) = threads {
        if threads == 0 {
            bail!("simulation thread budget must be greater than zero");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .context("failed to initialize the resolved simulation thread budget")?;
    }
    Ok(())
}

/// Read the launch environment at one boundary; keep precedence in the pure resolver.
fn launch_thread_policy(cli: &AppCli, auto_tune_threads: Option<usize>) -> ThreadPolicy {
    let env_threads = std::env::var("SCRIPTBOTS_MAX_THREADS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|threads| *threads > 0);
    resolve_thread_policy(cli.threads, env_threads, auto_tune_threads, cli.low_power)
}

/// Every renderer environment value startup publishes for a later reader.
///
/// These three variables are consumed through the environment because their readers
/// require it, not by preference: `SCRIPTBOTS_RENDER_SAFE` and
/// `SCRIPTBOTS_RENDER_WATERMARK` by `scriptbots-render`, and
/// `WGPU_POWER_PREFERENCE` by `wgpu` itself, which offers no programmatic
/// equivalent. Collecting them in one value keeps the set closed and reviewable and
/// keeps a single audited write below (bd-o0cq). The simulation thread budget is
/// passed directly to Rayon and is never published into the environment.
///
/// A `false` field means "do not speak for this variable", which is not the
/// same as clearing it: an operator's exported value must survive a layer that
/// declined to override it.
struct PreThreadEnvironment {
    /// Overlay the diagnostics watermark in the render canvas.
    render_watermark: bool,
    /// Force the conservative paint path.
    render_safe: bool,
    /// Ask wgpu for the high-performance adapter (Windows only, and only if the
    /// operator has not already expressed a preference).
    prefer_high_performance_gpu: bool,
}

impl PreThreadEnvironment {
    /// Publish the requested values into the process environment.
    ///
    /// Must be called only from the startup path, before any world, Rayon pool,
    /// renderer, or control-runtime thread exists.
    fn publish(&self) {
        // SAFETY: `std::env::set_var` is unsound only when it races another thread
        // touching the environment. This is the one audited write for the whole
        // binary and the caller is on the single-threaded interactive startup path,
        // before `bootstrap_world`, the Rayon pool, the control runtime, and
        // every renderer. `LaunchEnvironmentV0::pin()` has already captured the
        // operator's pre-publication environment for build provenance (bd-3p7i), so
        // these writes cannot retroactively rewrite what the manifest reports.
        unsafe {
            if self.render_watermark {
                std::env::set_var("SCRIPTBOTS_RENDER_WATERMARK", "1");
            }
            if self.render_safe {
                std::env::set_var("SCRIPTBOTS_RENDER_SAFE", "1");
            }
            #[cfg(windows)]
            if self.prefer_high_performance_gpu && std::env::var("WGPU_POWER_PREFERENCE").is_err() {
                std::env::set_var("WGPU_POWER_PREFERENCE", "high_performance");
            }
        }
        // The adapter preference exists only on Windows; reference the field
        // elsewhere so a non-Windows build does not warn about one it cannot use.
        #[cfg(not(windows))]
        let _ = self.prefer_high_performance_gpu;
    }
}

#[cfg(unix)]
fn apply_process_niceness(low_power: bool) -> Result<()> {
    use libc::{PRIO_PROCESS, id_t, setpriority};
    // Always reduce CPU priority a bit when low_power; otherwise keep default niceness.
    if low_power {
        unsafe {
            // niceness +10 (lower priority); ignore errors on restricted environments
            let _ = setpriority(PRIO_PROCESS as _, 0 as id_t, 10);
        }
    }
    // Best-effort I/O niceness via ionice class 3 (idle) where available.
    // There is no stable libc wrapper; attempt calling the ionice syscall number is fragile.
    // We intentionally skip ionice here and rely on OS tools if needed.
    Ok(())
}

#[cfg(windows)]
fn apply_process_niceness(low_power: bool) -> Result<()> {
    use windows_sys::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass,
    };
    unsafe {
        let handle = GetCurrentProcess();
        let class = if low_power {
            BELOW_NORMAL_PRIORITY_CLASS
        } else {
            0
        };
        if class != 0 {
            let _ = SetPriorityClass(handle, class);
        }
    }
    Ok(())
}

fn init_tracing() {
    let raw_env = std::env::var("RUST_LOG").unwrap_or_default();
    let mut filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if !raw_env.contains("fsqlite") {
        for target in [
            "fsqlite=warn",
            "fsqlite_mvcc=warn",
            "fsqlite_vdbe=warn",
            "fsqlite_core=warn",
            "fsqlite_planner=warn",
        ] {
            if let Ok(directive) = target.parse() {
                filter = filter.add_directive(directive);
            }
        }
    }
    let _ = tracing_subscriber::fmt()
        .with_writer(scriptbots_app::log_sink::LogSinkWriter)
        .with_env_filter(filter)
        .try_init();
}

fn run_started_at_unix_ms() -> Result<u64> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch; cannot identify this run")?;
    u64::try_from(elapsed.as_millis())
        .context("current Unix timestamp does not fit the run-manifest u64 contract")
}

fn materialize_run_seed(config: &mut ScriptBotsConfig) -> (u64, bool) {
    match config.rng_seed {
        Some(seed) => (seed, false),
        None => {
            let seed = rand::random::<u64>();
            config.rng_seed = Some(seed);
            (seed, true)
        }
    }
}

fn allocate_run_id() -> RunId {
    // A run can outlive its originating process and be merged into a database produced on another
    // host, so process-local counters and wall-clock namespaces are not durable identity. Draw the
    // complete 128-bit identifier from the operating system-seeded RNG. Zero is reserved as an
    // invalid/sentinel identity; it is the only value that requires a retry.
    loop {
        let candidate = rand::random::<u128>();
        if candidate != 0 {
            return RunId::new(candidate);
        }
    }
}

fn run_characterization_v0(
    cli: &AppCli,
    mut config: ScriptBotsConfig,
    mut scenario: ScenarioIdentityV0,
    config_overrides: Vec<ConfigFieldOverride>,
    ticks: u64,
) -> Result<()> {
    let (root_seed, generated_seed) = materialize_run_seed(&mut config);
    if generated_seed {
        info!(
            root_seed,
            "Generated and pinned the characterization run's previously unspecified scientific seed"
        );
    }
    let (mut world, mut persistence) =
        WorldState::with_persistence(config, Box::new(NullPersistence))?;
    let brain_keys = install_brains(&mut world, cli.brain)?.population;
    seed_agents(&mut world, &brain_keys, founder_recipe_of(&scenario)?)?;

    scenario.bootstrap_ticks = 0;

    let started_at_unix_ms = run_started_at_unix_ms()?;
    let identity = RunIdentityV1::new(allocate_run_id(), started_at_unix_ms, Some(ticks), None);
    identity
        .validate()
        .context("invalid characterization run identity")?;
    emit_sense_startup_contract();
    let trace = CharacterizationTraceV2::capture_with_scenario_and_session(
        identity,
        scenario,
        config_overrides,
        &mut world,
        &mut persistence,
        ticks,
    );
    emit_sense_run_end(SenseRunSummary::capture(&world), trace.is_ok());
    let mut bytes = trace?.canonical_json_bytes()?;
    bytes.push(b'\n');

    if let Some(path) = cli.characterization_out.as_ref() {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create characterization output directory {}",
                    parent.display()
                )
            })?;
        }
        fs::write(path, bytes).with_context(|| {
            format!(
                "failed to write V2 characterization trace to {}",
                path.display()
            )
        })?;
    } else {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(&bytes)
            .context("failed to write V2 characterization trace to stdout")?;
        lock.flush()
            .context("failed to flush V2 characterization trace to stdout")?;
    }

    Ok(())
}

fn run_det_child(
    config: &ScriptBotsConfig,
    tick_limit: u64,
    brain_preset: BrainPreset,
    founders: FounderRecipe,
    interventions: &[ScenarioInterventionV1],
) -> Result<()> {
    let run = run_headless_simulation(
        config,
        tick_limit,
        brain_preset,
        founders,
        interventions,
        &ReplayMirror::default(),
    )?;
    #[derive(serde::Serialize)]
    struct DetOut {
        workers: usize,
        events: usize,
        ticks: u64,
        last_tick: u64,
        summaries: Vec<TickSummary>,
        world_digest: WorldDigestV1,
    }
    let last_tick = run.summaries.last().map(|s| s.tick.0).unwrap_or(0);
    let out = DetOut {
        workers: scriptbots_core::CoreBuildIdentityV0::current().rayon_threads,
        events: run.events.len(),
        ticks: run.simulated_ticks,
        last_tick,
        summaries: run.summaries,
        world_digest: run.final_digest,
    };
    let json = serde_json::to_string(&out)?;
    println!("{}", json);
    Ok(())
}

fn run_lab_subcommand(args: &LabArgs) -> Result<()> {
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    #[cfg(feature = "llm-anthropic")]
    use scriptbots_app::lab::llm::AnthropicClient;
    use scriptbots_app::lab::llm::{LlmClient, ScriptedClient};
    use scriptbots_app::lab_assistant::{
        LabStateMachine, builtin_offline_fixture, parse_lab_budget,
    };

    let output_root = &args.out;
    fs::create_dir_all(output_root)
        .with_context(|| format!("create lab output directory: {}", output_root.display()))?;

    let mut budget = parse_lab_budget(&args.budget)
        .map_err(|err| anyhow!("invalid lab budget '{}': {err}", args.budget))?;
    if let Some(runs) = args.runs {
        budget.max_runs = runs;
    }
    if let Some(ticks) = args.ticks {
        budget.max_ticks = ticks;
    }

    let rng_seed = args.seed.unwrap_or(42);
    let rng = SmallRng::seed_from_u64(rng_seed);

    let offline_mode = args.offline_fixture.as_deref().or_else(|| {
        if std::env::var("SCRIPTBOTS_LAB_OFFLINE").is_ok() {
            Some("builtin")
        } else {
            None
        }
    });

    let client: Box<dyn LlmClient> = match offline_mode {
        Some("builtin") | Some("") => {
            let fixture_turn = builtin_offline_fixture(&args.goal, &budget);
            Box::new(ScriptedClient::new("scripted-builtin", vec![fixture_turn]))
        }
        Some(path_str) => {
            let path = Path::new(path_str);
            let bytes = fs::read(path)
                .with_context(|| format!("read lab fixture from {}", path.display()))?;
            let fixture_client = ScriptedClient::from_fixture("offline-fixture", &bytes)
                .map_err(|err| anyhow!("invalid lab fixture: {err}"))?;
            Box::new(fixture_client)
        }
        None => {
            #[cfg(feature = "llm-anthropic")]
            {
                let anthropic = AnthropicClient::from_env("claude-3-5-sonnet-20241022", rng)
                    .map_err(|err| anyhow!("could not initialize Anthropic client: {err}"))?;
                Box::new(anthropic)
            }
            #[cfg(not(feature = "llm-anthropic"))]
            {
                let _ = rng;
                bail!(
                    "Autonomous lab assistant requires either an offline scripted fixture (--offline-fixture or --offline-fixture <FILE>) \
                     or the binary compiled with --features llm-anthropic and ANTHROPIC_API_KEY exported."
                );
            }
        }
    };

    let mut state_machine =
        LabStateMachine::new(client, budget, output_root.clone()).with_goal(&args.goal);

    info!(goal = %args.goal, budget = ?state_machine.budget, "starting autonomous lab assistant loop");
    let phase = state_machine
        .run_to_completion()
        .map_err(|err| anyhow!("lab assistant execution failure: {err}"))?;

    println!("Autonomous Lab Assistant completed with final phase: {phase:?}");
    if let Some(path) = state_machine.notebook_path() {
        println!("Rendered lab notebook: {}", path.display());
    }

    Ok(())
}

fn run_lab_cli(cli: &AppCli, goal: &str) -> Result<()> {
    let args = LabArgs {
        goal: goal.to_owned(),
        budget: format!("{}-runs", cli.lab_runs),
        offline_fixture: cli
            .lab_fixture
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        ticks: Some(cli.lab_ticks),
        runs: Some(cli.lab_runs),
        out: cli
            .lab_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("runs/lab")),
        seed: cli.rng_seed,
    };
    run_lab_subcommand(&args)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DeterminismCheckInput {
    config: ScriptBotsConfig,
    scenario: ScenarioIdentityV0,
    brain: BrainPreset,
    ticks: u64,
}

fn run_det_check(
    mut config: ScriptBotsConfig,
    scenario: ScenarioIdentityV0,
    brain: BrainPreset,
    ticks: u64,
    comparison_threads: Option<usize>,
) -> Result<()> {
    let exe = std::env::current_exe().context("failed to get current exe path")?;
    if let Ok(seed) = std::env::var("SCRIPTBOTS_DET_SEED") {
        let parsed = seed
            .trim()
            .parse::<u64>()
            .context("SCRIPTBOTS_DET_SEED must be a u64")?;
        config.rng_seed = Some(parsed);
    }
    let (seed, _) = materialize_run_seed(&mut config);
    let launch = DeterminismCheckInput {
        config,
        scenario,
        brain,
        ticks,
    };

    let run_child = |threads: Option<usize>| -> Result<std::process::Output> {
        let input = serde_json::to_vec(&(threads, &launch))
            .context("encode resolved determinism-check launch")?;
        let mut command = Command::new(&exe);
        command
            .env("SCRIPTBOTS_DET_RUN", "resolved-v1")
            .env("RUST_LOG", "error")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = command.spawn().context("spawn determinism-check child")?;
        let written = child
            .stdin
            .take()
            .expect("configured piped child stdin")
            .write_all(&input);
        let output = child
            .wait_with_output()
            .context("wait for determinism-check child")?;
        written.context("write resolved determinism-check launch to child")?;
        Ok(output)
    };

    // Reap both children even if the other fails to start or read its input.
    let (single, multiple) = std::thread::scope(|scope| {
        let single = scope.spawn(|| run_child(Some(1)));
        let multiple = run_child(comparison_threads);
        (single.join(), multiple)
    });
    let out1 = single.map_err(|_| anyhow!("single-thread determinism driver panicked"))??;
    let outn = multiple?;
    if !out1.status.success() {
        bail!("det child 1 failed: status {:?}", out1.status);
    }
    if !outn.status.success() {
        bail!("det child N failed: status {:?}", outn.status);
    }

    #[derive(serde::Deserialize)]
    struct DetOutIn {
        workers: usize,
        events: usize,
        ticks: u64,
        last_tick: u64,
        summaries: Vec<TickSummary>,
        world_digest: WorldDigestV1,
    }
    let left: DetOutIn =
        serde_json::from_slice(&out1.stdout).context("failed to parse child 1 JSON output")?;
    let right: DetOutIn =
        serde_json::from_slice(&outn.stdout).context("failed to parse child N JSON output")?;

    if left.workers != 1 || comparison_threads.is_some_and(|expected| expected != right.workers) {
        bail!(
            "determinism-check worker mismatch: requested 1 vs {comparison_threads:?}, observed {} vs {}",
            left.workers,
            right.workers
        );
    }
    if left.ticks != right.ticks || left.last_tick != right.last_tick {
        bail!(
            "tick count/last tick mismatch: 1t {:?} vs Nt {:?}",
            left.ticks,
            right.ticks
        );
    }
    for (idx, (a, b)) in left
        .summaries
        .iter()
        .zip(right.summaries.iter())
        .enumerate()
    {
        if a != b {
            println!(
                "{} divergence at idx {} tick {}",
                "✖".red().bold(),
                idx,
                a.tick.0
            );
            println!(
                "    1t: agents={} births={} deaths={} avgE={:.4}",
                a.agent_count, a.births, a.deaths, a.average_energy
            );
            println!(
                "    Nt: agents={} births={} deaths={} avgE={:.4}",
                b.agent_count, b.births, b.deaths, b.average_energy
            );
            bail!("determinism self-check failed");
        }
    }
    if left.events != right.events {
        bail!(
            "event count mismatch: 1t={} vs Nt={}",
            left.events,
            right.events
        );
    }
    if left.world_digest != right.world_digest {
        bail!(
            "WorldDigestV1 mismatch: 1t={} vs Nt={}",
            left.world_digest.overall,
            right.world_digest.overall
        );
    }
    let result = if right.workers == 1 {
        "Single-worker repeatability check passed"
    } else {
        "Determinism self-check passed"
    };
    println!(
        "{} {result} for {ticks} ticks (workers {} vs {}, seed {seed}, events {} vs {}, digest {})",
        "✔".green().bold(),
        left.workers,
        right.workers,
        left.events,
        right.events,
        left.world_digest.overall
    );
    Ok(())
}

/// Largest barrier width that lands on the migration cadence and the terminal tick.
fn archipelago_check_barrier(
    ticks: std::num::NonZeroU64,
    migration_interval: u64,
) -> std::num::NonZeroU64 {
    let mut divisor = ticks.get();
    let mut remainder = migration_interval;
    while remainder != 0 {
        (divisor, remainder) = (remainder, divisor % remainder);
    }
    std::num::NonZeroU64::new(divisor).expect("gcd with positive ticks is positive")
}

fn compare_archipelago_migrations(
    baseline: &[scriptbots_runtime::archipelago::MigrationBarrierReport],
    candidate: &[scriptbots_runtime::archipelago::MigrationBarrierReport],
    cell: &str,
) -> Result<()> {
    anyhow::ensure!(
        baseline.len() == candidate.len(),
        "migration barrier count diverged under {cell}"
    );
    for (left, right) in baseline.iter().zip(candidate) {
        // PartialEq covers the complete ordered receipts and both censuses.
        // Also distinguish signed zero in the exact selection score.
        if left != right
            || left
                .moves
                .iter()
                .zip(&right.moves)
                .any(|(a, b)| a.key_value.to_bits() != b.key_value.to_bits())
        {
            bail!(
                "migration record diverged at baseline tick {} under {cell}",
                left.barrier_tick.0
            );
        }
    }
    Ok(())
}

fn run_archipelago_det_check(
    mut base_config: ScriptBotsConfig,
    scenario: &ScenarioIdentityV0,
    preset: BrainPreset,
    options: &archipelago_report::RecordedArchipelagoOptions,
    ticks: u64,
) -> Result<()> {
    use scriptbots_runtime::archipelago::{ArchipelagoConfig, IslandId};

    const ISLANDS: u32 = 8;
    let horizon = std::num::NonZeroU64::new(ticks)
        .context("--det-check-archipelago requires a positive tick count")?;
    let (topology, migration) = options.check_migration_policy(ISLANDS, horizon)?;
    let barrier_interval = archipelago_check_barrier(horizon, migration.interval_ticks);
    ensure_recorded_archipelago_scenario(scenario)?;
    let founders = founder_recipe_of(scenario)?;
    let master_seed = base_config.rng_seed.take().unwrap_or(987_654_321);
    let specs = options.island_specs(&base_config, ISLANDS)?;
    println!(
        "migration_policy={}",
        serde_json::json!({"topology": topology, "interval_ticks": migration.interval_ticks,
            "selection_rule": migration.selection_rule, "emigrants_per_directed_edge": migration.emigrants_per_edge})
    );
    println!(
        "{} Starting archipelago determinism self-check for {ticks} ticks: scenario={}, seed={master_seed}, brain={}, founders={}.",
        "ℹ".blue().bold(),
        scenario.id,
        preset.as_str(),
        founders.id()
    );
    // Per-island digests plus the migration record, which is the half a
    // per-island comparison cannot see: every island can be individually
    // reproducible while the barrier that moves organisms between them is not.
    let run = |order: &[u32]| -> Result<_> {
        let mut arch = archipelago_report::build_seeded_archipelago(
            ArchipelagoConfig {
                islands: order.iter().map(|&id| specs[id as usize].clone()).collect(),
                topology: topology.clone(),
                barrier_interval,
                master_seed,
                host_options: scriptbots_runtime::HostCoreOptions::default(),
                migration: Some(migration.clone()),
            },
            preset,
            founders,
            |_| None,
        )?;
        archipelago_report::install_archipelago_scenario_schedule(&mut arch, scenario)?;
        let mut migrations = Vec::new();
        for barrier in 1..=ticks / barrier_interval.get() {
            let expected = barrier * barrier_interval.get();
            let report = arch.step_to_barrier().context("step to barrier")?;
            anyhow::ensure!(
                report.barrier_tick.0 == expected
                    && report.islands.len() == ISLANDS as usize
                    && report
                        .islands
                        .iter()
                        .all(|island| island.world_tick.0 == expected),
                "archipelago failed to reach requested barrier tick {expected} on every island"
            );
            if let Some(migration) = report.migration {
                migrations.push(migration);
            }
        }
        let digests = (0..ISLANDS)
            .map(|id| {
                let digest = arch.island_digest(IslandId(id)).context("island digest")?;
                anyhow::ensure!(
                    digest.tick.0 == ticks,
                    "island {id} digest was taken at tick {}, expected {ticks}",
                    digest.tick.0
                );
                Ok(digest.overall)
            })
            .collect::<Result<Vec<String>>>()?;
        Ok((digests, migrations))
    };

    // EXPLICIT BOUNDED POOLS, NOT `RAYON_NUM_THREADS`. This matrix previously
    // varied thread counts by writing that variable between cells. Rayon reads
    // it once, when the global pool is first built, so every later write is
    // inert and all four cells ran at one width while the summary line claimed
    // it had covered [1, 4, 8, 3]. That is a diagnostic tool reporting coverage
    // it never had. `bd_0dmc_setting_rayon_num_threads_at_runtime_does_not_
    // change_the_pool` in tests/archipelago_determinism.rs pins that behaviour
    // so the approach cannot come back.
    let run_on = |order: &[u32], threads: usize| -> Result<_> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .context("failed to build a bounded Rayon pool for the determinism matrix")?;
        let observed = pool.install(rayon::current_num_threads);
        if observed != threads {
            bail!(
                "Rayon reported {observed} threads inside a {threads}-thread pool; this \
                 matrix would compare identical configurations and prove nothing"
            );
        }
        pool.install(|| run(order))
    };

    let ascending: Vec<u32> = (0..ISLANDS).collect();
    let (baseline_digests, baseline_migrations) = run_on(&ascending, 1)?;

    let move_count: usize = baseline_migrations
        .iter()
        .map(|report| report.moves.len())
        .sum();
    if move_count == 0 {
        bail!(
            "no organism migrated during the baseline run, so the migration half of this \
             check compares two empty lists; raise --det-check-archipelago ticks"
        );
    }
    if baseline_digests
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len()
        < 2
    {
        bail!(
            "every island produced an identical digest, so this check would pass even if \
             the digest ignored island state entirely"
        );
    }

    // 4 threads puts islands > threads and forces work stealing; 3 is a
    // non-divisor of 8 and breaks chunking assumptions. Both are cells a plain
    // 1-vs-N comparison misses.
    let mut cells: Vec<(String, Vec<u32>, usize)> = vec![
        ("threads=8".to_owned(), ascending.clone(), 8),
        ("threads=4".to_owned(), ascending.clone(), 4),
        ("threads=3".to_owned(), ascending.clone(), 3),
    ];
    // Declaration order must not reach the science: this catches order-dependent
    // seeding and UID allocation, which no thread-count variation surfaces.
    cells.push((
        "island order reversed".to_owned(),
        (0..ISLANDS).rev().collect(),
        4,
    ));

    for (label, order, threads) in cells {
        let (digests, migrations) = run_on(&order, threads)?;
        for (island, (left, right)) in baseline_digests.iter().zip(&digests).enumerate() {
            if left != right {
                println!(
                    "{} FIRST DIVERGENCE at island {island} under {label}: baseline {left}, \
                     candidate {right}",
                    "✖".red().bold()
                );
                bail!("archipelago determinism check failed");
            }
        }
        compare_archipelago_migrations(&baseline_migrations, &migrations, &label)?;
    }

    for (island, digest) in baseline_digests.iter().enumerate() {
        println!("island={island} tick={ticks} digest={digest}");
    }
    println!(
        "{} Archipelago determinism self-check passed: {} islands x {} ticks, migration on, \
         across bounded pools [1, 8, 4, 3] and a reversed island order ({} moves compared).",
        "✔".green().bold(),
        ISLANDS,
        ticks,
        move_count
    );
    println!(
        "{} Scope: this compares runs of THIS binary. WorldDigestV1 is a regression oracle \
         for one pinned build lane, not a cross-platform reproducibility promise.",
        "ℹ".blue().bold()
    );
    Ok(())
}

fn ensure_recorded_archipelago_scenario(scenario: &ScenarioIdentityV0) -> Result<()> {
    if scenario.bootstrap_ticks != 0 {
        bail!("archipelago runs require zero bootstrap ticks");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct ThresholdsOverride {
    tick: Option<usize>,
    agent: Option<usize>,
    event: Option<usize>,
    metric: Option<usize>,
}

fn thresholds_from_cli(cli: &AppCli) -> ThresholdsOverride {
    if let Some(raw) = cli.storage_thresholds.as_ref() {
        let mut parts = raw.split(',').map(|s| s.trim());
        let tick = parts.next().and_then(|p| p.parse::<usize>().ok());
        let agent = parts.next().and_then(|p| p.parse::<usize>().ok());
        let event = parts.next().and_then(|p| p.parse::<usize>().ok());
        let metric = parts.next().and_then(|p| p.parse::<usize>().ok());
        return ThresholdsOverride {
            tick,
            agent,
            event,
            metric,
        };
    }
    ThresholdsOverride::default()
}

fn storage_path_from_env() -> Result<String> {
    match env::var("SCRIPTBOTS_STORAGE_PATH") {
        Ok(path) => Ok(path),
        Err(env::VarError::NotPresent) => {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_millis());
            Ok(format!(
                "runs/scriptbots-{timestamp}-{}.sqlite",
                std::process::id()
            ))
        }
        Err(env::VarError::NotUnicode(_)) => {
            bail!(
                "SCRIPTBOTS_STORAGE_PATH is not valid Unicode; refusing to choose a different run database silently"
            )
        }
    }
}

fn existing_run_database(path: &Path) -> Result<&str> {
    // Pass the original path to storage. Canonicalization would erase a symlink
    // before the writer's lease and opened-file identity checks can reject it.
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        let message = if error.kind() == io::ErrorKind::NotFound {
            format!("FrankenSQLite database {} does not exist", path.display())
        } else {
            format!("cannot inspect FrankenSQLite database {}", path.display())
        };
        anyhow::Error::new(error).context(message)
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        bail!(
            "refusing non-regular FrankenSQLite storage path {}",
            path.display()
        );
    }
    path.to_str()
        .with_context(|| format!("database path is not valid UTF-8: {}", path.display()))
}

fn recover_database(path: &str, run: Option<RunId>) -> Result<(RunId, ShutdownReceipt)> {
    let mut pipeline = match run {
        Some(id) => StoragePipeline::recover_existing_run(path, id).with_context(|| {
            format!("failed to recover run {id} from FrankenSQLite storage at {path}")
        })?,
        None => StoragePipeline::recover_existing(path)
            .with_context(|| format!("failed to recover FrankenSQLite storage at {path}"))?,
    };
    let run_id = pipeline.run_id();
    let receipt = pipeline
        .shutdown()
        .context("recovered FrankenSQLite worker failed during acknowledged shutdown")?;
    Ok((run_id, receipt))
}

fn run_storage_command(command: &RunsCommand) -> Result<serde_json::Value> {
    match command {
        RunsCommand::Footprint { database } => {
            let usage = scriptbots_storage::footprint::measure(database)?;
            Ok(serde_json::json!({
                "schema": "scriptbots.recording-footprint.v1",
                "database": database,
                "database_bytes": usage.database_bytes,
                "sidecars": usage.sidecars,
                "total_bytes": usage.total_bytes,
            }))
        }
        RunsCommand::List {
            database,
            offset,
            limit,
        } => {
            let path = existing_run_database(database)?;
            let entries = StorageReader::catalog_page(path, *offset, limit.get())
                .with_context(|| format!("read recorded runs from {path}"))?;
            let runs: Vec<_> = entries
                .into_iter()
                .map(|row| {
                    serde_json::json!({
                        "run_id": row.run_id,
                        "manifest_schema_version": row.manifest_schema_version,
                        "experiment_id": row.experiment_id,
                        "variant_id": row.variant_id,
                        "scenario_id": row.scenario_id,
                        "scenario_version": row.scenario_version,
                        "started_at_unix_ms": row.started_at_unix_ms,
                        "reproducible": row.reproducible,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "schema": "scriptbots.run-catalog.v1",
                "database": path, "offset": offset, "limit": limit.get(), "runs": runs,
            }))
        }
        RunsCommand::Recover { database, run_id } => {
            let path = existing_run_database(database)?;
            let (observed_id, receipt) = recover_database(path, Some(*run_id))?;
            let watermarks = receipt.watermarks;
            Ok(serde_json::json!({
                "schema": "scriptbots.run-recovery.v1",
                "database": path, "run_id": observed_id, "committed_tick": receipt.committed_tick,
                "guarantee": match receipt.guarantee {
                    PersistenceGuarantee::Durable => "durable",
                    PersistenceGuarantee::CommittedVolatile => "committed_volatile",
                },
                "watermarks": {
                    "admitted": watermarks.admitted.map(|id| id.get()),
                    "applied": watermarks.applied.map(|id| id.get()),
                    "durable": watermarks.durable.map(|id| id.get()),
                },
                "analytics_revision": receipt.analytics_revision,
            }))
        }
    }
}

fn recover_storage(path: &Path) -> Result<()> {
    let path = existing_run_database(path)?;
    let (_, receipt) = recover_database(path, None)?;
    println!(
        "{} Recovered storage {} (tick={:?}, admitted={:?}, applied={:?}, durable={:?})",
        "✔".green().bold(),
        path.cyan(),
        receipt.committed_tick,
        receipt.watermarks.admitted.map(|batch_id| batch_id.get()),
        receipt.watermarks.applied.map(|batch_id| batch_id.get()),
        receipt.watermarks.durable.map(|batch_id| batch_id.get()),
    );
    Ok(())
}

fn continue_host_checkpoint_cli(
    cli: &AppCli,
    path: &Path,
    requested_brain: Option<BrainPreset>,
) -> Result<()> {
    let path = path
        .to_str()
        .context("host continuation database path is not UTF-8")?;
    let checkpoint_id = cli
        .host_checkpoint_id
        .as_deref()
        .context("--host-checkpoint-id is required")?;
    let ticks = cli
        .continue_ticks
        .context("--continue-ticks is required")?
        .get();
    let reader = match (cli.continue_host_run_id, cli.recover_host_tail) {
        (Some(run_id), true) => StorageReader::open_finished_for_run(path, run_id),
        (None, true) => StorageReader::open_finished(path),
        (Some(run_id), false) => StorageReader::open_for_run(path, run_id),
        (None, false) => StorageReader::open(path),
    }
    .with_context(|| format!("failed to read host continuation database {path} for checkpoint {checkpoint_id} (use --continue-host-run-id for a multi-run database)"))?;
    let run_id = reader.run_id();
    let record = reader
        .load_checkpoint(checkpoint_id)
        .with_context(|| {
            format!("host checkpoint {checkpoint_id} in {path} failed retained artifact readback")
        })?
        .with_context(|| format!("host checkpoint {checkpoint_id} is absent from {path}"))?;
    let checkpoint = record.host_checkpoint().with_context(|| {
        format!("host checkpoint {checkpoint_id} in {path} failed artifact validation")
    })?;
    let source_tick = checkpoint.tick().0;
    source_tick
        .checked_add(ticks)
        .context("host continuation tick limit overflowed")?;
    let manifest = host_continuation_manifest(&reader.run_manifest()?)
        .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused launch provenance"))?;
    ensure!(
        manifest.identity.run_id == run_id,
        "host checkpoint {checkpoint_id} launch provenance belongs to a different run"
    );
    configure_simulation_parallelism(
        manifest
            .thread_policy
            .as_ref()
            .and_then(|policy| policy.threads),
    )?;
    let world = prepare_recorded_host_continuation(
        &checkpoint,
        requested_brain,
        &manifest,
        &scriptbots_app::BuildProvenanceV0::current(),
    )
    .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused world reconstruction"))?;
    let (checkpoint, world, recovery) = if cli.recover_host_tail {
        let (recovered, recovery) =
            recover_recorded_host_tail(&reader, &record, &checkpoint, world)
                .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused committed tail recovery"))?;
        let world = prepare_recorded_host_continuation(
            &recovered,
            requested_brain,
            &manifest,
            &scriptbots_app::BuildProvenanceV0::current(),
        )
        .context("verified host tail could not reconstruct its final continuation boundary")?;
        (recovered, world, Some(recovery))
    } else {
        (checkpoint, world, None)
    };
    let continuation_tick = checkpoint.tick().0;
    let final_tick = continuation_tick
        .checked_add(ticks)
        .context("recovered host continuation tick limit overflowed")?;
    let recovered_batches = recovery.as_ref().map_or(0, |proof| proof.records.len());
    let continuation_checkpoint_id = if recovered_batches == 0 {
        checkpoint_id.to_owned()
    } else {
        format!(
            "host-{:016x}-recovered-j{}",
            checkpoint.session_id().get(),
            checkpoint.journal_cut().last_journal_sequence,
        )
    };
    // The finished reader holds the immutable lease through replay and final-world validation.
    // A new writer lease revalidates the proof before writable open or outbox recovery.
    // The connection owner checks it again before recording the recovered cut.
    reader.close()?;
    let mut pipeline = match recovery.as_ref() {
        Some(proof) => StoragePipeline::recover_verified_host(path, proof),
        None => StoragePipeline::recover_existing_run(path, run_id),
    }
        .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused leased run recovery"))?;
    let prepared = (|| -> Result<HostThread> {
        let continuation_record = match recovery.as_ref() {
            Some(proof) if recovered_batches != 0 => pipeline
                .checkpoint_writer()
                .record_recovered_host(
                    proof,
                    &continuation_checkpoint_id,
                    &checkpoint,
                    &serde_json::json!({
                        "recovered_from_checkpoint": checkpoint_id,
                        "recovery_source_tick": source_tick,
                        "verified_journal_batches": recovered_batches,
                        "recovery_scope": "paused_serial_owner_journal",
                        "historical_presentation_cadence_recovered": false,
                    }),
                )
                .context("recovered host cut no longer matches the leased stored history")?
                .record,
            _ => record.clone(),
        };
        let journal = pipeline
            .continue_journal_port(&continuation_record, Default::default())
            .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused the exact stored journal/science cut"))?;
        let persistence = world
            .bind_persistence(Box::new(pipeline.sink()))
            .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} failed to bind continued persistence ownership"))?;
        HostThread::spawn_from_checkpoint(
            checkpoint,
            world,
            persistence,
            Box::new(journal),
            native_channel_options(cli),
            ticks,
        )
        .with_context(|| format!("host checkpoint {checkpoint_id} at source tick {source_tick} in {path} refused owner startup"))
    })();
    let host = match prepared {
        Ok(host) => host,
        Err(error) => {
            return finish_with_storage(Err(error), "host continuation startup", || {
                shutdown_storage(&mut pipeline).map(|_| ())
            });
        }
    };
    let next_id = format!(
        "host-{:016x}-t{}",
        host.port().session_id().get(),
        final_tick
    );
    let mut continuation_metadata = serde_json::json!({
        "continued_from_checkpoint": continuation_checkpoint_id,
        "source_tick": continuation_tick,
        "requested_steps": ticks,
    });
    if cli.recover_host_tail {
        continuation_metadata["recovered_from_checkpoint"] = serde_json::json!(checkpoint_id);
        continuation_metadata["recovery_source_tick"] = serde_json::json!(source_tick);
        continuation_metadata["verified_journal_batches"] = serde_json::json!(recovered_batches);
        continuation_metadata["recovery_scope"] =
            serde_json::json!("paused_serial_owner_journal");
        continuation_metadata["historical_presentation_cadence_recovered"] =
            serde_json::json!(false);
    }
    finish_checkpoint_handoff(host, pipeline, &next_id, continuation_metadata)
}

fn recover_recorded_host_tail(
    reader: &StorageReader,
    record: &scriptbots_storage::PersistedCheckpointRecord,
    checkpoint: &scriptbots_runtime::HostCheckpointV1,
    world: WorldState,
) -> Result<(
    scriptbots_runtime::HostCheckpointV1,
    scriptbots_storage::HostCheckpointRecovery,
)> {
    // These bound retained proof work; a larger history is refused, never truncated.
    const MAX_RECORDS: usize = 4_096;
    const MAX_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
    let recovery = reader.host_checkpoint_recovery(record, MAX_RECORDS, MAX_ARCHIVE_BYTES)?;
    let records = recovery
        .records
        .iter()
        .map(|entry| match (&entry.command_lifecycle, &entry.scheduled_patch) {
            (Some(command), None) => Ok(
                scriptbots_runtime::HostCheckpointTailRecordV1::Command(command.clone()),
            ),
            (None, Some(scheduled)) => Ok(
                scriptbots_runtime::HostCheckpointTailRecordV1::ScheduledPatch(scheduled.clone()),
            ),
            _ => bail!(
                "journal {} has no unambiguous serial owner input; automatic playback tail recovery is unsupported",
                entry.batch_id.sequence(),
            ),
        })
        .collect::<Result<Vec<_>>>()?;
    let persistence = world.bind_persistence(Box::new(recovery.persistence()))?;
    let recovered = scriptbots_runtime::HostCore::recover_paused_checkpoint_tail_v1(
        checkpoint,
        world,
        persistence,
        Box::new(recovery.journal()),
        &records,
        recovery.expected_cut(),
        checkpoint.has_schedule().then_some(
            scriptbots_app::resolve_scheduled_config_patch
                as scriptbots_runtime::PreparedConfigPatchResolver,
        ),
    )
    .with_context(|| {
        recovery.ensure_verified().map_or_else(
            |error| format!("host tail replay did not verify the stored archive: {error}"),
            |()| "host tail replay did not finish at a resumable owner boundary".to_owned(),
        )
    })?;
    recovery.ensure_verified()?;
    Ok((recovered, recovery))
}

fn host_continuation_manifest(
    record: &scriptbots_storage::RunManifestRecord,
) -> Result<RunManifestV3> {
    let manifest: RunManifestV3 = serde_json::from_str(&record.manifest_json)
        .context("host continuation requires readable launch provenance")?;
    ensure!(
        manifest.to_storage_record()? == *record,
        "host continuation manifest and queryable run provenance disagree"
    );
    Ok(manifest)
}

fn prepare_recorded_host_continuation(
    checkpoint: &scriptbots_runtime::HostCheckpointV1,
    requested_brain: Option<BrainPreset>,
    manifest: &RunManifestV3,
    current: &scriptbots_app::BuildProvenanceV0,
) -> Result<WorldState> {
    ensure!(
        manifest.build.permits_same_run_continuation(current),
        "host continuation build provenance mismatch or incomplete clean-source identity: recorded source {:?}, current source {:?}; use the original fully identified build",
        manifest.build.source_revision,
        current.source_revision,
    );
    let world = prepare_bounded_host_continuation(checkpoint, requested_brain)?;
    // `config.rng_seed` is an editable launch setting; changing it does not reseed
    // an existing world. Bind to the actual restored stream root instead.
    ensure!(
        world.random_streams_checkpoint().root_seed == manifest.root_seed,
        "host continuation checkpoint RNG root differs from the retained launch provenance"
    );
    Ok(world)
}

fn prepare_bounded_host_continuation(
    checkpoint: &scriptbots_runtime::HostCheckpointV1,
    requested_brain: Option<BrainPreset>,
) -> Result<WorldState> {
    if !checkpoint.playback().paused {
        bail!("bounded continuation requires a paused host checkpoint");
    }
    let digest = checkpoint.world_checkpoint().source_digest();
    if !digest.evaluator_state_covered || !digest.factory_state_covered {
        bail!("bounded continuation requires complete evaluator and factory state");
    }
    let registry = match requested_brain {
        Some(brain) => create_brain_registry_for_config(brain, checkpoint.config()),
        None => scriptbots_app::brains::create_brain_registry_for_checkpoint(
            checkpoint.world_checkpoint(),
        ),
    }
    .context("failed to prepare the checkpoint's executable brain registry")?;
    checkpoint
        .restore_world(registry)
        .context("prepared executable adapters refused the recorded full host world")
}

fn finish_checkpoint_handoff(
    host: HostThread,
    mut pipeline: StoragePipeline,
    checkpoint_id: &str,
    metadata: JsonValue,
) -> Result<()> {
    let port = host.port();
    let recorded = (|| -> Result<_> {
        if checkpoint_id.trim().is_empty() || checkpoint_id.len() > 1024 {
            bail!(
                "host checkpoint identity must contain 1..=1024 bytes and non-whitespace content"
            );
        }
        let checkpoint = port
            .capture_host_checkpoint_v1()
            .context("complete host checkpoint capture refused")?;
        if let (Some(source_tick), Some(steps)) = (
            metadata.get("source_tick").and_then(JsonValue::as_u64),
            metadata.get("requested_steps").and_then(JsonValue::as_u64),
        ) {
            let expected_tick = source_tick
                .checked_add(steps)
                .context("host continuation expected tick overflowed")?;
            if checkpoint.tick().0 != expected_tick {
                bail!(
                    "host continuation requested tick {expected_tick} but observed {} before checkpoint {checkpoint_id}",
                    checkpoint.tick().0
                );
            }
        }
        let receipt = pipeline.checkpoint_writer().record_host(checkpoint_id, &checkpoint, &metadata)
            .context("host checkpoint commitment/readback is unconfirmed; the exact database identity is retained when admitted")?;
        let handed_off = port.handoff_host_checkpoint_v1().context(
            "host retirement is unconfirmed; inspect the retained checkpoint before retry",
        )?;
        if handed_off.encode()? != checkpoint.encode()? {
            bail!(
                "retiring host differs from checkpoint {checkpoint_id}; same-session continuation must refuse its stale cut"
            );
        }
        Ok((checkpoint, receipt))
    })();
    drop(port);
    let (checkpoint, receipt) = match recorded {
        Ok(recorded) => recorded,
        Err(error) => return close_runtime_regions(None, host, pipeline, None).finish(Err(error)),
    };
    let owner = host.join().context("host handoff owner join failed");
    let finalized = shutdown_storage(&mut pipeline);
    let (owner, finalized) = match (owner, finalized) {
        (Ok(owner), Ok(finalized)) => (owner, finalized),
        (Err(error), Ok(_)) | (Ok(_), Err(error)) => return Err(error),
        (Err(owner_error), Err(storage_error)) => {
            return Err(storage_error)
                .context(format!("host handoff join also failed: {owner_error:#}"));
        }
    };
    if owner.run.outcome != scriptbots_runtime::channel::ChannelRunOutcome::HandedOff {
        bail!(
            "host checkpoint {checkpoint_id} did not retire by handoff: {:?}",
            owner.run.outcome
        );
    }
    if owner.final_digest? != *checkpoint.world_checkpoint().source_digest()
        || finalized.watermarks != receipt.watermarks
        || finalized.committed_tick
            != checkpoint
                .persistence_last_admitted_tick()
                .map(|tick| tick.0)
    {
        bail!(
            "host checkpoint {checkpoint_id} owner digest or final science watermarks differ from the recorded cut"
        );
    }
    let reader = StorageReader::open_for_run(pipeline.storage_path(), receipt.run_id)?;
    let retained = reader
        .load_checkpoint(checkpoint_id)?
        .context("handed-off checkpoint disappeared after worker close")?;
    if retained != receipt.record {
        bail!("handed-off checkpoint changed after worker close");
    }
    let manifest = reader.run_manifest()?;
    let row_ticks = reader.summary_ticks()?;
    reader.close()?;
    // This claim belongs to the independently retained full-owner artifact. The immutable
    // launch manifest cannot attest a later host/session cut and remains conservative.
    let retained_checkpoint = retained.host_checkpoint()?;
    let continuation = host_continuation_manifest(&manifest).and_then(|launch| {
        prepare_recorded_host_continuation(
            &retained_checkpoint,
            None,
            &launch,
            &scriptbots_app::BuildProvenanceV0::current(),
        )
    });
    let limitations = CharacterizationLimitationsV0 {
        purpose: "retained_full_host_checkpoint_continuation".to_owned(),
        evaluator_state_covered: retained_checkpoint
            .world_checkpoint()
            .source_digest()
            .evaluator_state_covered,
        checkpoint_replay_guarantee: continuation.is_ok(),
        ..CharacterizationLimitationsV0::default()
    };
    let continuation_refusal = continuation.err().map(|error| format!("{error:#}"));
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "scriptbots.host-checkpoint-handoff.v1", "status": "handed_off",
            "run_id": receipt.run_id.to_string(), "session_id": checkpoint.session_id().get(),
            "checkpoint_id": checkpoint_id, "checkpoint_tick": checkpoint.tick().0,
            "checkpoint_schema": scriptbots_runtime::HOST_CHECKPOINT_V1_SCHEMA,
            "checkpoint_format": retained.format, "payload_digest": retained.payload_digest,
            "artifact_path": pipeline.storage_path(), "root_seed": manifest.root_seed,
            "config": checkpoint.config(), "brain_roster": manifest.brain_roster_json,
            "source_commit": manifest.source_revision, "boundary_digest": checkpoint.world_checkpoint().source_digest(),
            "step_traces": checkpoint.step_traces(),
            "journal_cut": receipt.journal_cut, "persisted_summary_ticks": row_ticks,
            "characterization_limitations": limitations,
            "continuation_refusal": continuation_refusal,
            "watermarks": { "admitted": receipt.watermarks.admitted.map(|id| id.get()),
                "applied": receipt.watermarks.applied.map(|id| id.get()), "durable": receipt.watermarks.durable.map(|id| id.get()) },
            "metadata": metadata,
        }))?
    );
    Ok(())
}

struct HostCheckpointComparisonArtifact {
    checkpoint: scriptbots_runtime::HostCheckpointV1,
    provenance: JsonValue,
}

fn read_host_checkpoint_for_comparison(
    path: &Path,
    run_id: Option<RunId>,
    checkpoint_id: &str,
) -> Result<HostCheckpointComparisonArtifact> {
    let path = path
        .to_str()
        .context("host comparison database path is not UTF-8")?;
    // This lease rejects a live writer and holds the inspected file identity
    // throughout all artifact, ledger and journal reads. A handoff has no Host
    // Shutdown; the existing complete-graph validator does not invent one.
    let reader = match run_id {
        Some(run_id) => StorageReader::open_finished_for_run(path, run_id),
        None => StorageReader::open_finished(path),
    }
    .with_context(|| format!("host comparison refused immutable storage at {path}"))?;
    let record = reader
        .load_checkpoint(checkpoint_id)?
        .with_context(|| format!("host checkpoint {checkpoint_id} is absent from {path}"))?;
    let checkpoint = record.host_checkpoint().with_context(|| {
        format!("host checkpoint {checkpoint_id} in {path} failed comparison validation")
    })?;
    let watermarks = reader.persistence_watermarks()?;
    let page = reader.host_journal_session_conformance_page(
        checkpoint.session_id(),
        None,
        1,
        scriptbots_storage::MAX_HOST_JOURNAL_ARCHIVE_BYTES,
    )?;
    let cut = checkpoint.journal_cut();
    let prefixes_match = |prefixes: scriptbots_storage::HostJournalPrefixes, sequence: u64| {
        [
            prefixes.admitted,
            prefixes.applied,
            prefixes.committed_volatile,
            prefixes.durable,
        ]
        .into_iter()
        .all(|prefix| prefix == sequence)
    };
    if cut.commitment_requirement != scriptbots_runtime::ShutdownCommitRequirement::Durable
        || page.progress.shutdown.is_some()
        || !prefixes_match(page.progress.journal, cut.last_journal_sequence)
        || !prefixes_match(page.progress.events, cut.last_scientific_event_sequence)
        || watermarks.admitted != watermarks.applied
        || watermarks.admitted != watermarks.durable
        || reader.max_tick()?
            != checkpoint
                .persistence_last_admitted_tick()
                .map(|tick| tick.0)
    {
        bail!(
            "host checkpoint {checkpoint_id} in {path} differs from its actual durable science/journal cut"
        );
    }
    let actual_watermarks = serde_json::json!({
        "admitted": watermarks.admitted.map(|id| id.get()),
        "applied": watermarks.applied.map(|id| id.get()),
        "durable": watermarks.durable.map(|id| id.get()),
    });
    let metadata: JsonValue = serde_json::from_str(&record.metadata_json)?;
    let storage_cut = serde_json::json!({
        "schema_version": 1, "run_id": reader.run_id().to_string(),
        "admitted": actual_watermarks["admitted"], "applied": actual_watermarks["applied"],
        "durable": actual_watermarks["durable"],
        "last_admitted_tick": checkpoint.persistence_last_admitted_tick().map(|tick| tick.0),
    });
    if metadata.get("host_storage_cut") != Some(&storage_cut) {
        bail!("host checkpoint {checkpoint_id} in {path} has a stale or invalid storage-owned cut");
    }
    let continuation_source = match (
        metadata.get("continued_from_checkpoint"),
        metadata.get("source_tick"),
    ) {
        (None, None) => JsonValue::Null,
        (Some(id), Some(tick)) => {
            let id = id
                .as_str()
                .context("continued checkpoint source identity is not a string")?;
            let tick = tick
                .as_u64()
                .context("continued checkpoint source tick is not an integer")?;
            let source = reader
                .load_checkpoint(id)?
                .context("continued checkpoint source artifact is absent")?;
            let source_host = source.host_checkpoint()?;
            if source_host.tick().0 != tick
                || source_host.session_id() != checkpoint.session_id()
                || tick >= checkpoint.tick().0
            {
                bail!("continued checkpoint source identity/session/tick is inconsistent");
            }
            serde_json::json!({"checkpoint_id": id, "checkpoint_tick": tick, "payload_digest": source.payload_digest})
        }
        _ => bail!("continued checkpoint source identity and tick must occur together"),
    };
    let manifest = reader.run_manifest()?;
    let provenance = serde_json::json!({
        "artifact_path": path, "run_id": reader.run_id().to_string(),
        "session_id": checkpoint.session_id().get(), "checkpoint_id": checkpoint_id,
        "checkpoint_tick": checkpoint.tick().0, "payload_digest": record.payload_digest,
        "continuation_source": continuation_source, "source_commit": manifest.source_revision,
        "root_seed": manifest.root_seed, "brain_roster": manifest.brain_roster_json,
        "watermarks": actual_watermarks, "journal_cut": cut,
    });
    reader.close()?;
    Ok(HostCheckpointComparisonArtifact {
        checkpoint,
        provenance,
    })
}

fn validate_host_checkpoint_comparison_observations(
    artifact: &HostCheckpointComparisonArtifact,
) -> Result<()> {
    let tick = artifact.checkpoint.tick().0;
    let boundary = artifact.checkpoint.world_checkpoint().source_digest();
    if !boundary.evaluator_state_covered || !boundary.factory_state_covered {
        bail!(
            "host checkpoint {} cannot establish full boundary equivalence: evaluator gaps {:?}, factory gaps {:?}",
            artifact.provenance["checkpoint_id"],
            boundary.uncovered_families,
            boundary.uncovered_factory_families
        );
    }
    let traces = artifact.checkpoint.step_traces();
    if u64::try_from(traces.len())? != tick {
        bail!(
            "host checkpoint {} lacks a complete observed tick-one-to-{tick} trace prefix; retained traces cannot establish the first divergence",
            artifact.provenance["checkpoint_id"]
        );
    }
    for (index, trace) in traces.iter().enumerate() {
        let expected_tick = u64::try_from(index)?
            .checked_add(1)
            .context("trace tick overflowed")?;
        trace.validate_contract()?;
        if trace.tick.0 != expected_tick {
            bail!(
                "host checkpoint {} has a noncontiguous trace at tick {expected_tick}",
                artifact.provenance["checkpoint_id"]
            );
        }
        for stage in &trace.stages {
            let capture = stage.capture.as_ref().map_err(|error| {
                anyhow!(
                    "host checkpoint {} has an incomplete {} capture at tick {expected_tick}: {error:?}",
                    artifact.provenance["checkpoint_id"],
                    stage.point.as_str()
                )
            })?;
            if !capture.world.evaluator_state_covered || !capture.world.factory_state_covered {
                bail!(
                    "host checkpoint {} cannot establish full {} equivalence at tick {expected_tick}: evaluator gaps {:?}, factory gaps {:?}",
                    artifact.provenance["checkpoint_id"],
                    stage.point.as_str(),
                    capture.world.uncovered_families,
                    capture.world.uncovered_factory_families
                );
            }
        }
    }
    Ok(())
}

fn compare_host_checkpoint_cli(cli: &AppCli, expected_path: &Path) -> Result<()> {
    let expected_id = cli
        .compare_host_checkpoint_id
        .as_deref()
        .context("--compare-host-checkpoint-id is required")?;
    let actual_path = cli
        .host_candidate_db
        .as_deref()
        .context("--host-candidate-db is required")?;
    let actual_id = cli
        .host_candidate_checkpoint_id
        .as_deref()
        .context("--host-candidate-checkpoint-id is required")?;
    let expected =
        read_host_checkpoint_for_comparison(expected_path, cli.compare_host_run_id, expected_id)
            .context(
                "read expected checkpoint (use --compare-host-run-id for a multi-run database)",
            )?;
    let actual =
        read_host_checkpoint_for_comparison(actual_path, cli.host_candidate_run_id, actual_id)
            .context(
                "read candidate checkpoint (use --host-candidate-run-id for a multi-run database)",
            )?;
    let tick = expected.checkpoint.tick().0;
    if tick != actual.checkpoint.tick().0 {
        bail!(
            "host checkpoint comparison ticks differ: expected {tick}, actual {}",
            actual.checkpoint.tick().0
        );
    }
    for artifact in [&expected, &actual] {
        validate_host_checkpoint_comparison_observations(artifact)?;
    }
    let mut divergence = None;
    for (left, right) in expected
        .checkpoint
        .step_traces()
        .iter()
        .zip(actual.checkpoint.step_traces())
    {
        if let Some(point) = left.first_divergence(right)? {
            let stage = |trace: &scriptbots_core::WorldStepTrace| -> Result<String> {
                let stage = trace
                    .stages
                    .iter()
                    .find(|stage| stage.point == point)
                    .context("validated trace lost its declared stage")?;
                Ok(stage
                    .capture
                    .as_ref()
                    .map_err(|error| anyhow!("trace capture failed: {error:?}"))?
                    .overall
                    .clone())
            };
            divergence = Some(serde_json::json!({
                "tick": left.tick.0, "stage": point.as_str(),
                "expected_digest": stage(left)?, "actual_digest": stage(right)?,
            }));
            break;
        }
    }
    let expected_digest = expected.checkpoint.world_checkpoint().source_digest();
    let actual_digest = actual.checkpoint.world_checkpoint().source_digest();
    if divergence.is_none() && expected_digest != actual_digest {
        // The six trace points precede final bookkeeping. Only this completed
        // boundary is observed here; do not relabel it as an earlier stage.
        divergence = Some(serde_json::json!({
            "tick": tick, "stage": "completed_boundary",
            "expected_digest": expected_digest.overall, "actual_digest": actual_digest.overall,
        }));
    }
    let matches = divergence.is_none();
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "schema": "scriptbots.host-checkpoint-comparison.v1",
            "status": if matches { "match" } else { "diverged" },
            "basis": "complete_observed_step_trace_prefix_and_final_boundary",
            "compared_tick": tick, "compared_trace_ticks": expected.checkpoint.step_traces().len(),
            "expected": expected.provenance, "actual": actual.provenance,
            "first_observed_divergence": divergence,
            "expected_boundary_digest": expected_digest, "actual_boundary_digest": actual_digest,
        }))?
    );
    if !matches {
        bail!(
            "host checkpoint comparison diverged; see the observed tick/stage and retained artifact identities above"
        );
    }
    Ok(())
}

/// Build the canonical provenance record registered durably before tick zero.
fn build_run_manifest(
    world: &WorldState,
    identity: RunIdentityV1,
    scenario: ScenarioIdentityV0,
    thread_policy: ThreadPolicy,
    config_overrides: Vec<ConfigFieldOverride>,
) -> std::result::Result<RunManifestV3, scriptbots_app::RunManifestError> {
    build_run_manifest_with_sense_policy(
        world,
        identity,
        scenario,
        thread_policy,
        config_overrides,
        None,
    )
}

fn build_run_manifest_with_sense_policy(
    world: &WorldState,
    identity: RunIdentityV1,
    scenario: ScenarioIdentityV0,
    thread_policy: ThreadPolicy,
    config_overrides: Vec<ConfigFieldOverride>,
    sense_policy: Option<SensePolicyV0>,
) -> std::result::Result<RunManifestV3, scriptbots_app::RunManifestError> {
    RunManifestV3::from_world_with_provenance(
        identity,
        scenario,
        world,
        scriptbots_app::BuildProvenanceV0::current(),
    )
    .map(|manifest| {
        // Record what the run DECIDED, not merely what the environment said. Build provenance
        // captures environment declarations, which may have lost to a more specific policy layer.
        // The same rule covers the config itself: cross-layer displacements are part of how this
        // exact configuration came to be, so they ride beside the thread policy.
        let manifest = manifest
            .with_thread_policy(ThreadPolicyV0 {
                threads: thread_policy.threads,
                source: thread_policy.source.wire_tag().to_owned(),
                overridden: thread_policy
                    .overridden
                    .map(|declined| declined.wire_tag().to_owned()),
            })
            .with_config_overrides(config_overrides);
        if let Some(policy) = sense_policy {
            manifest.with_sense_policy(policy)
        } else {
            manifest
        }
    })
}

struct PendingRunManifest {
    path: PathBuf,
    manifest: RunManifestV3,
    start: WorldDigestV1,
    requested: u64,
    thread_policy: ThreadPolicy,
}

fn prepare_run_manifest(
    world: &WorldState,
    storage_path: Option<&str>,
    manifest: RunManifestV3,
    thread_policy: ThreadPolicy,
    bootstrap_ticks: u64,
) -> Option<PendingRunManifest> {
    let Some(storage_path) = storage_path else {
        // The in-memory database already contains the complete launch manifest; it simply has no
        // durable directory beside which a supplemental post-bootstrap JSON artifact can live.
        return None;
    };
    let manifest_path = std::path::Path::new(storage_path).with_extension("manifest.json");

    let start = match world.world_digest_v1() {
        Ok(digest) => digest,
        Err(error) => {
            warn!(
                error = %error,
                path = %manifest_path.display(),
                "could not capture the launch-state WorldDigestV1; the database provenance is \
                 durable, but the supplemental bootstrap sidecar cannot be emitted"
            );
            return None;
        }
    };

    // Emit the initial canonical sidecar BEFORE scientific advancement.
    // If the run is interrupted, fails during bootstrap, or process is killed,
    // this initial parseable sidecar remains next to the run database.
    match manifest.canonical_json_bytes() {
        Ok(encoded) => {
            if let Err(error) = write_atomic_manifest_sidecar(&manifest_path, &encoded) {
                warn!(
                    error = %error,
                    path = %manifest_path.display(),
                    "could not write initial run-manifest sidecar; database provenance remains durable"
                );
            } else {
                info!(
                    path = %manifest_path.display(),
                    config_digest = %manifest.config_digest,
                    root_seed = manifest.root_seed,
                    reproducible = manifest.reproducible,
                    warnings = manifest.warnings.len(),
                    "wrote initial run manifest sidecar"
                );
            }
        }
        Err(error) => {
            warn!(
                error = %error,
                path = %manifest_path.display(),
                "could not serialize initial run-manifest sidecar; database provenance remains durable"
            );
        }
    }

    Some(PendingRunManifest {
        path: manifest_path,
        manifest,
        start,
        requested: bootstrap_ticks,
        thread_policy,
    })
}

fn emit_run_manifest(world: &WorldState, pending: Option<PendingRunManifest>, completed: u64) {
    let Some(pending) = pending else {
        return;
    };
    let PendingRunManifest {
        path,
        manifest,
        start,
        requested,
        thread_policy,
    } = pending;
    let end = match world.world_digest_v1() {
        Ok(digest) => digest,
        Err(error) => {
            warn!(
                error = %error,
                path = %path.display(),
                completed,
                "could not capture the post-bootstrap WorldDigestV1; the database provenance is \
                 durable, but the supplemental bootstrap sidecar cannot be emitted"
            );
            return;
        }
    };
    let start_tick = start.tick.0;
    let end_tick = end.tick.0;
    let manifest = match manifest.with_bootstrap_evidence(BootstrapEvidenceV0 {
        requested,
        completed,
        start,
        end,
    }) {
        Ok(manifest) => manifest,
        Err(error) => {
            warn!(
                error = %error,
                path = %path.display(),
                "bootstrap evidence did not satisfy the run-manifest contract; the database \
                 provenance is durable, but the supplemental sidecar cannot be emitted"
            );
            return;
        }
    };

    match manifest.canonical_json_bytes() {
        Ok(encoded) => {
            if let Err(error) = write_atomic_manifest_sidecar(&path, &encoded) {
                warn!(
                    error = %error,
                    path = %path.display(),
                    "could not write the supplemental run-manifest sidecar; database provenance \
                     remains durable"
                );
                return;
            }
            info!(
                path = %path.display(),
                config_digest = %manifest.config_digest,
                root_seed = manifest.root_seed,
                reproducible = manifest.reproducible,
                warnings = manifest.warnings.len(),
                bootstrap_requested = requested,
                bootstrap_completed = completed,
                bootstrap_start_tick = start_tick,
                bootstrap_end_tick = end_tick,
                threads = ?thread_policy.threads,
                thread_source = %thread_policy.source,
                "wrote run manifest"
            );
            if !manifest.reproducible {
                // Say it out loud. A manifest that claims reproducibility it does
                // not have is worse than no manifest at all.
                warn!(
                    warnings = ?manifest.warnings,
                    "this run is NOT reproducible; the manifest records why"
                );
            }
        }
        Err(error) => warn!(
            error = %error,
            "could not encode the supplemental run-manifest sidecar; database provenance remains durable"
        ),
    }
}

struct BootstrapRequest {
    brain_preset: BrainPreset,
    storage_mode: StorageMode,
    thresholds: ThresholdsOverride,
    bootstrap_ticks: u64,
    requested_tick_budget: Option<u64>,
    thread_policy: ThreadPolicy,
    scenario: ScenarioIdentityV0,
    config_overrides: Vec<ConfigFieldOverride>,
    sense_policy: Option<SensePolicyV0>,
    sense_provider: Option<Box<dyn SenseProvider>>,
}

/// Prepare a seeded world, storage, and manifest inputs for owner-thread bootstrap.
/// No science ticks run here: one HostCore applies scheduled interventions and
/// executes bootstrap before it publishes the interactive port.
fn bootstrap_world(
    mut config: ScriptBotsConfig,
    request: BootstrapRequest,
) -> Result<(
    WorldState,
    PersistenceAdmissionSession,
    SharedAnalytics,
    StoragePipeline,
    Option<PendingRunManifest>,
)> {
    let BootstrapRequest {
        brain_preset,
        storage_mode,
        thresholds,
        bootstrap_ticks,
        requested_tick_budget,
        thread_policy,
        mut scenario,
        config_overrides,
        sense_policy,
        sense_provider,
    } = request;
    // Bind manifest inputs to the same requested count passed to the owner.
    scenario.bootstrap_ticks = bootstrap_ticks;
    let (root_seed, generated_seed) = materialize_run_seed(&mut config);
    let color_stdout = std::env::var_os("NO_COLOR").is_none()
        && supports_color::on_cached(supports_color::Stream::Stdout).is_some();
    if generated_seed {
        info!(
            root_seed,
            "Generated and pinned the run's previously unspecified scientific seed"
        );
        if color_stdout {
            println!(
                "{} Run seed: {}",
                "◆".bright_blue().bold(),
                root_seed.to_string().cyan()
            );
        } else {
            println!("◆ Run seed: {root_seed}");
        }
    }

    #[cfg(feature = "neuro")]
    if brain_preset == BrainPreset::Mixed {
        let _ = validated_neuroflow_config(&config)?;
    }

    // Establish the complete scientific launch state before opening a database. This keeps
    // invalid brain/seed configuration from reserving a run path and lets the manifest describe
    // the actual initial roster rather than a planned approximation.
    let mut world =
        WorldState::new(config).context("failed to construct world before tick zero")?;
    if let Some(provider) = sense_provider {
        world.set_sense_provider(provider);
    }
    let brain_keys = install_brains(&mut world, brain_preset)?.population;
    seed_agents(&mut world, &brain_keys, founder_recipe_of(&scenario)?)?;

    let started_at_unix_ms = run_started_at_unix_ms()?;
    let identity = RunIdentityV1::new(
        allocate_run_id(),
        started_at_unix_ms,
        requested_tick_budget,
        requested_tick_budget
            .is_none()
            .then(|| LIVE_RUN_POLICY.to_owned()),
    );
    identity
        .validate()
        .context("invalid live-run identity before storage registration")?;
    let manifest = build_run_manifest_with_sense_policy(
        &world,
        identity,
        scenario,
        thread_policy,
        config_overrides,
        sense_policy,
    )
    .context("failed to build durable run provenance before tick zero")?;
    let storage_record = manifest
        .to_storage_record()
        .context("failed to project durable run provenance before tick zero")?;

    // Pipeline startup atomically registers `storage_record`. A registration failure is fatal:
    // no sink is bound and no bootstrap transition can run without queryable database provenance.
    let (mut pipeline, storage_path) = match storage_mode {
        StorageMode::File => {
            let storage_path = storage_path_from_env()?;
            let pipeline = match (
                thresholds.tick,
                thresholds.agent,
                thresholds.event,
                thresholds.metric,
            ) {
                (Some(t), Some(a), Some(e), Some(m)) => {
                    StoragePipeline::create_new_file_for_run_with_thresholds(
                        &storage_path,
                        storage_record,
                        t,
                        a,
                        e,
                        m,
                    )
                }
                _ => StoragePipeline::create_new_file_for_run(&storage_path, storage_record),
            }
            .with_context(|| {
                format!(
                    "failed to register run provenance and initialize FrankenSQLite storage at {storage_path}"
                )
            })?;
            (pipeline, Some(storage_path))
        }
        StorageMode::Memory => (
            StoragePipeline::memory_for_run_with_thresholds(
                storage_record,
                thresholds.tick.unwrap_or(64),
                thresholds.agent.unwrap_or(2048),
                thresholds.event.unwrap_or(512),
                thresholds.metric.unwrap_or(512),
            )
            .context("failed to register run provenance in volatile FrankenSQLite storage")?,
            None,
        ),
    };
    let run_id = pipeline.run_id();
    if let Some(storage_path) = storage_path.as_deref() {
        info!(path = %storage_path, "Selected unique FrankenSQLite run database");
        if color_stdout {
            println!(
                "{} Run {} database: {}",
                "◆".bright_blue().bold(),
                run_id.to_string().cyan(),
                storage_path.cyan()
            );
        } else {
            println!("◆ Run {run_id} database: {storage_path}");
        }
    } else {
        info!(%run_id, "Selected volatile in-memory FrankenSQLite storage");
    }

    let pending_manifest = prepare_run_manifest(
        &world,
        storage_path.as_deref(),
        manifest,
        thread_policy,
        bootstrap_ticks,
    );
    let analytics = pipeline.analytics_provider();
    let persistence = match world.bind_persistence(Box::new(pipeline.sink())) {
        Ok(persistence) => persistence,
        Err(error) => {
            return finish_with_storage(Err(error.into()), "world persistence binding", || {
                shutdown_storage(&mut pipeline).map(|_| ())
            });
        }
    };
    emit_sense_startup_contract();
    // No science runs here: the same HostCore executes bootstrap and later user steps.
    Ok((world, persistence, analytics, pipeline, pending_manifest))
}

#[cfg(test)]
fn compose_config(cli: &AppCli) -> Result<ScriptBotsConfig> {
    compose_config_with_scenario(cli).map(|(config, _scenario, _overrides)| config)
}

/// Compose the effective configuration, its exact ordered layer provenance, and every
/// cross-layer displacement in one pass.
///
/// Load and validate a versioned scenario document, returning it with its exact
/// source bytes (those bytes ARE the provenance — digests must cover what was read,
/// not a re-serialization).
fn load_scenario_document(path: &std::path::Path) -> Result<(ScenarioDocumentV1, Vec<u8>)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read scenario document {}", path.display()))?;
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let document = match extension.as_str() {
        "toml" => ScenarioDocumentV1::parse_toml(&bytes),
        "ron" => ScenarioDocumentV1::parse_ron(&bytes),
        other => anyhow::bail!(
            "unsupported scenario document format '.{other}' for {}; expected .toml or .ron",
            path.display()
        ),
    }
    .with_context(|| format!("invalid scenario document {}", path.display()))?;
    Ok((document, bytes))
}

/// Layer order, most general first: built-in defaults -> configuration files (in
/// order) -> environment -> CLI. Statement GATHERING (file reads, environment reads,
/// flag interpretation) happens here; the merge itself is the pure
/// [`resolve_config_layers`], so the precedence rules are testable without a process.
/// Reading each file once is load-bearing: re-reading files after composition could
/// digest bytes different from those that actually configured the run.
fn compose_config_with_scenario(
    cli: &AppCli,
) -> Result<(
    ScriptBotsConfig,
    ScenarioIdentityV0,
    Vec<ConfigFieldOverride>,
)> {
    let scenario_document = match &cli.scenario {
        Some(path) => Some(load_scenario_document(path)?),
        None => None,
    };
    let base = ScriptBotsConfig {
        persistence_interval: 60,
        history_capacity: 600,
        ..ScriptBotsConfig::default()
    };
    // Interactive launches share the browser's food-earned ecology. Explicit scenario
    // documents and headless default recipes retain their recorded configurations.
    let mut interactive_ecology = false;
    let defaults = if scenario_document.is_none() {
        let environment = if cli.mode == RendererMode::Auto {
            RendererEnvironment::from_process(cli.low_power).ok()
        } else {
            Some(RendererEnvironment::default())
        };
        let graphical = environment
            .and_then(|environment| {
                select_renderer_mode(cli.mode, RendererAvailability::compiled(), environment).ok()
            })
            .is_some_and(|mode| matches!(mode, RendererMode::Bevy | RendererMode::Gui));
        let interactive_bodies = !snapshot_exit_requested(cli)
            && cli.characterize_v0.is_none()
            && storage_owning_startup_requested(cli)
            && graphical
            && !env::var("SCRIPTBOTS_DET_RUN").is_ok_and(|flag| parse_bool(&flag) == Some(true));
        interactive_ecology = interactive_bodies;
        if interactive_ecology {
            base.with_scenario_toml(include_str!(
                "../../../scenarios/evolution_meadow_v1.scenario.toml"
            ))
            .context("invalid built-in Evolution Meadow scenario")?
        } else {
            ScriptBotsConfig {
                reproduction_rate_herbivore: 0.0001,
                reproduction_rate_carnivore: 0.0001,
                reproduction_cooldown: 7,
                food_growth_rate: 0.0005,
                population_minimum: 20,
                ..base
            }
        }
    } else {
        base
    };
    let mut scenario = match &scenario_document {
        Some((document, _bytes)) => document.to_identity(),
        None => {
            let scenario_id = match (cli.config_layers.is_empty(), interactive_ecology) {
                (true, false) => "scriptbots-app-default-v2",
                (false, false) => "scriptbots-app-layered-v2",
                (true, true) => "scriptbots-app-default-v4",
                (false, true) => "scriptbots-app-layered-v4",
            };
            ScenarioIdentityV0::caller_seeded(scenario_id)
        }
    };
    // Founders follow the same rule as the ecology above: a scenario document keeps the
    // corner grid its trajectories were built on, a launch without one spreads its founders.
    let founders = if scenario_document.is_none() {
        FounderRecipe::Spread
    } else {
        FounderRecipe::CornerGrid
    };
    scenario.population_recipe = format!("{};brain={}", founders.id(), cli.brain.as_str());

    let defaults_value =
        serde_json::to_value(&defaults).context("failed to serialize base config")?;
    // The defaults are a layer too: "every applied layer appends its digest" includes
    // the layer every run starts from, so even a default-only run's manifest names
    // what built it instead of carrying an empty provenance list.
    scenario.record_config_layer(
        ConfigLayerKind::Defaults,
        &canonical_layer_bytes(&defaults_value),
    );

    let mut statements: Vec<ConfigLayerStatement> = Vec::new();
    // A scenario document speaks first among file layers: its identity is the run's,
    // its config body is the most general file statement, and `--config` files, the
    // environment, and the CLI can all still displace it later in the order.
    if let Some((document, source_bytes)) = &scenario_document {
        info!(id = %document.id, "Applying scenario document");
        scenario.record_config_layer(ConfigLayerKind::File, source_bytes);
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::File,
            label: format!(
                "scenario:{} ({})",
                cli.scenario
                    .as_ref()
                    .expect("scenario document implies --scenario")
                    .display(),
                document.id
            ),
            fields: document.config.clone(),
        });
    }
    for path in &cli.config_layers {
        let (fields, source_bytes) = load_config_layer_with_source(path)?;
        info!(layer = %path.display(), "Applying configuration layer");
        scenario.record_config_layer(ConfigLayerKind::File, &source_bytes);
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::File,
            label: format!("file:{}", path.display()),
            fields,
        });
    }

    // Whether anything before the environment layer already spoke for
    // `render.auto_exposure`. When nothing did, a speed-only environment override
    // must state the block's fresh default (`enabled: true`) itself — the merged
    // block replaces a `null` wholesale and `enabled` is a required field.
    let auto_exposure_already_spoken = defaults.render.auto_exposure.is_some()
        || statements.iter().any(|statement| {
            statement
                .fields
                .pointer("/render/auto_exposure")
                .is_some_and(|value| !value.is_null())
        });
    for statement in gather_env_statements(auto_exposure_already_spoken, &defaults_value)? {
        scenario.record_config_layer(
            ConfigLayerKind::Environment,
            &canonical_layer_bytes(&statement.fields),
        );
        statements.push(statement);
    }
    for statement in gather_cli_statements(cli, &defaults_value)? {
        scenario.record_config_layer(
            ConfigLayerKind::Cli,
            &canonical_layer_bytes(&statement.fields),
        );
        statements.push(statement);
    }

    let resolved = resolve_config_layers(&defaults_value, &statements);
    for displaced in &resolved.overrides {
        info!(
            path = %displaced.path,
            losing_layer = %displaced.losing_layer,
            winning_layer = %displaced.winning_layer,
            "Configuration layer displaced an earlier layer's value"
        );
    }

    let config = deserialize_merged_config(&resolved.merged)?;
    config
        .validate()
        .context("invalid composed ScriptBots configuration")?;
    Ok((config, scenario, resolved.overrides))
}

/// Decode the merged configuration tree, naming the exact field on failure.
fn deserialize_merged_config(merged: &JsonValue) -> Result<ScriptBotsConfig> {
    let json = serde_json::to_string(merged).context("failed to encode merged configuration")?;
    let mut deserializer = serde_json::Deserializer::from_str(&json);
    serde_path_to_error::deserialize::<_, ScriptBotsConfig>(&mut deserializer).map_err(
        |error: serde_path_to_error::Error<serde_json::Error>| {
            anyhow::anyhow!(
                "failed to deserialize merged configuration at {}: {}",
                error.path(),
                error.inner()
            )
        },
    )
}

/// Gather what the environment said about the configuration, without mutating anything.
///
/// Two statements, most general first:
/// 1. `SCRIPTBOTS_CONFIG_OVERRIDES` — one inline TOML document able to speak for any
///    knob. Malformed content fails closed, like every other control-environment value.
/// 2. The typed `SCRIPTBOTS_*` variables — each names exactly one knob, so together
///    they are more specific than the catch-all document and are applied after it.
///
/// The values are PASSED to the resolver, never written back into the process
/// environment: startup `set_var` smearing is exactly what made the thread-count
/// environment capture lie about what the user actually exported.
fn gather_env_statements(
    auto_exposure_already_spoken: bool,
    defaults_value: &JsonValue,
) -> Result<Vec<ConfigLayerStatement>> {
    let mut statements = Vec::new();
    if let Ok(raw) = env::var("SCRIPTBOTS_CONFIG_OVERRIDES") {
        let fields: JsonValue = toml::from_str(&raw)
            .context("failed to parse SCRIPTBOTS_CONFIG_OVERRIDES as a TOML document")?;
        if fields.as_object().is_some_and(|map| !map.is_empty()) {
            reject_unknown_paths(defaults_value, &fields, "SCRIPTBOTS_CONFIG_OVERRIDES")?;
            statements.push(ConfigLayerStatement {
                kind: ConfigLayerKind::Environment,
                label: "env:SCRIPTBOTS_CONFIG_OVERRIDES".to_owned(),
                fields,
            });
        }
    }
    let typed = typed_env_fields(auto_exposure_already_spoken)?;
    if typed.as_object().is_some_and(|map| !map.is_empty()) {
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::Environment,
            label: "env:SCRIPTBOTS_*".to_owned(),
            fields: typed,
        });
    }
    Ok(statements)
}

/// Insert `value` at a dotted path inside a JSON object, creating and
/// merging intermediate objects. Leaf values overwrite; object values merge
/// recursively so `render.post.bloom.enabled` and `render.tonemap_mode` can
/// arrive from different sources without clobbering each other.
fn insert_dotted_path(root: &mut serde_json::Map<String, JsonValue>, path: &str, value: JsonValue) {
    let mut segments = path.split('.');
    let Some(first) = segments.next() else {
        return;
    };
    // Our render paths always start below the `render` root handled by the caller.
    let mut current = root;
    let mut last = first;
    for segment in segments {
        let entry = current
            .entry(last.to_owned())
            .or_insert_with(|| JsonValue::Object(serde_json::Map::new()));
        if !entry.is_object() {
            *entry = JsonValue::Object(serde_json::Map::new());
        }
        let Some(next) = entry.as_object_mut() else {
            return;
        };
        current = next;
        last = segment;
    }
    current.insert(last.to_owned(), value);
}

/// The typed `SCRIPTBOTS_*` environment variables, decoded into the partial
/// configuration they state.
///
/// The pre-existing NeuroFlow/render variables keep their historical warn-and-skip
/// semantics for invalid values; the variables clap used to parse
/// (`SCRIPTBOTS_RNG_SEED` and the auto-pause family) keep their historical
/// fail-closed semantics.
#[allow(clippy::too_many_lines)]
fn typed_env_fields(auto_exposure_already_spoken: bool) -> Result<JsonValue> {
    let mut root = serde_json::Map::new();

    let mut neuroflow = serde_json::Map::new();
    if let Ok(value) = env::var("SCRIPTBOTS_NEUROFLOW_ENABLED") {
        match parse_bool(&value) {
            Some(flag) => {
                neuroflow.insert("enabled".to_owned(), JsonValue::Bool(flag));
            }
            None => {
                warn!(value = %value, "Invalid SCRIPTBOTS_NEUROFLOW_ENABLED value; expected true/false")
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_NEUROFLOW_HIDDEN") {
        match parse_layers(&value) {
            Some(layers) => {
                neuroflow.insert(
                    "hidden_layers".to_owned(),
                    serde_json::to_value(layers)
                        .context("failed to encode SCRIPTBOTS_NEUROFLOW_HIDDEN")?,
                );
            }
            None => {
                warn!(value = %value, "Invalid SCRIPTBOTS_NEUROFLOW_HIDDEN value; expected comma-separated integers")
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_NEUROFLOW_ACTIVATION") {
        match parse_activation(&value) {
            Some(activation) => {
                neuroflow.insert(
                    "activation".to_owned(),
                    serde_json::to_value(activation)
                        .context("failed to encode SCRIPTBOTS_NEUROFLOW_ACTIVATION")?,
                );
            }
            None => {
                warn!(value = %value, "Invalid SCRIPTBOTS_NEUROFLOW_ACTIVATION value; expected tanh|sigmoid|relu")
            }
        }
    }
    if !neuroflow.is_empty() {
        root.insert("neuroflow".to_owned(), JsonValue::Object(neuroflow));
    }

    let mut render = serde_json::Map::new();
    // Legacy `SB_WGPU_*` / `SCRIPTBOTS_TERMINAL_PALETTE` variables map onto the
    // typed RenderSettings v2 schema FIRST, so the canonical typed
    // `SCRIPTBOTS_RENDER_*` variables inserted below always outrank them.
    // Each applied mapping is logged once so operators learn the new knob names.
    for env_name in LEGACY_RENDER_ENV_NAMES {
        let Ok(value) = env::var(env_name) else {
            continue;
        };
        match map_legacy_render_env(env_name, &value) {
            Some(mapping) => {
                let paths: Vec<&str> = mapping
                    .assignments
                    .iter()
                    .map(|assignment| assignment.path)
                    .collect();
                for assignment in mapping.assignments {
                    // Mapping paths are config-rooted (`render.post...`); the
                    // env layer builds the `render` object itself, so insert
                    // below it.
                    let sub_path = assignment
                        .path
                        .strip_prefix("render.")
                        .unwrap_or(assignment.path);
                    insert_dotted_path(&mut render, sub_path, assignment.value);
                }
                info!(
                    env_name = mapping.env_name,
                    paths = ?paths,
                    note = mapping.note,
                    "Mapped legacy render environment variable onto typed render schema"
                );
            }
            None => {
                warn!(value = %value, "Invalid {env_name} value; ignoring legacy render override");
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_RENDER_TONEMAP") {
        match parse_tonemap(&value) {
            Some(mode) => {
                render.insert(
                    "tonemap_mode".to_owned(),
                    serde_json::to_value(mode)
                        .context("failed to encode SCRIPTBOTS_RENDER_TONEMAP")?,
                );
            }
            None => {
                warn!(value = %value, "Invalid SCRIPTBOTS_RENDER_TONEMAP value; expected aces|agx|tony")
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_RENDER_TONEMAP_BIAS") {
        match value.trim().parse::<f32>() {
            Ok(bias) if bias.is_finite() => {
                render.insert(
                    "tonemap_exposure_bias".to_owned(),
                    JsonValue::from(f64::from(bias)),
                );
            }
            _ => {
                warn!(value = %value, "Invalid SCRIPTBOTS_RENDER_TONEMAP_BIAS value; expected finite f32")
            }
        }
    }
    let mut auto_exposure = serde_json::Map::new();
    if let Ok(value) = env::var("SCRIPTBOTS_RENDER_AUTO_EXPOSURE") {
        match parse_bool(&value) {
            Some(enabled) => {
                auto_exposure.insert("enabled".to_owned(), JsonValue::Bool(enabled));
            }
            None => {
                warn!(value = %value, "Invalid SCRIPTBOTS_RENDER_AUTO_EXPOSURE value; expected true/false")
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_BRIGHTEN") {
        match value.trim().parse::<f32>() {
            Ok(speed) if speed.is_finite() && speed >= 0.0 => {
                auto_exposure.insert(
                    "speed_brighten".to_owned(),
                    JsonValue::from(f64::from(speed)),
                );
            }
            _ => {
                warn!(value = %value, "Invalid SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_BRIGHTEN value; expected non-negative f32")
            }
        }
    }
    if let Ok(value) = env::var("SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_DARKEN") {
        match value.trim().parse::<f32>() {
            Ok(speed) if speed.is_finite() && speed >= 0.0 => {
                auto_exposure.insert("speed_darken".to_owned(), JsonValue::from(f64::from(speed)));
            }
            _ => {
                warn!(value = %value, "Invalid SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_DARKEN value; expected non-negative f32")
            }
        }
    }
    if !auto_exposure.is_empty() {
        // A speed-only override creating a FRESH auto-exposure block states the
        // block's historical fresh default (`enabled: true`) itself, because the
        // merged block replaces a `null` wholesale and `enabled` is required. When an
        // earlier layer already spoke for the block, deep-merge preserves that
        // layer's `enabled` — exactly as the old take-or-init mutation did.
        if !auto_exposure.contains_key("enabled") && !auto_exposure_already_spoken {
            auto_exposure.insert("enabled".to_owned(), JsonValue::Bool(true));
        }
        render.insert("auto_exposure".to_owned(), JsonValue::Object(auto_exposure));
    }
    if !render.is_empty() {
        root.insert("render".to_owned(), JsonValue::Object(render));
    }

    if let Ok(value) = env::var("SCRIPTBOTS_RNG_SEED") {
        let seed: u64 = value.trim().parse().with_context(|| {
            format!("invalid SCRIPTBOTS_RNG_SEED value `{value}`; expected an unsigned 64-bit seed")
        })?;
        root.insert("rng_seed".to_owned(), JsonValue::from(seed));
    }
    let mut control = serde_json::Map::new();
    if let Ok(value) = env::var("SCRIPTBOTS_AUTO_PAUSE_BELOW") {
        let count: u32 = value.trim().parse().with_context(|| {
            format!("invalid SCRIPTBOTS_AUTO_PAUSE_BELOW value `{value}`; expected u32")
        })?;
        control.insert(
            "auto_pause_population_below".to_owned(),
            JsonValue::from(count),
        );
    }
    if let Ok(value) = env::var("SCRIPTBOTS_AUTO_PAUSE_AGE_ABOVE") {
        let age: u32 = value.trim().parse().with_context(|| {
            format!("invalid SCRIPTBOTS_AUTO_PAUSE_AGE_ABOVE value `{value}`; expected u32")
        })?;
        control.insert("auto_pause_age_above".to_owned(), JsonValue::from(age));
    }
    if let Ok(value) = env::var("SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE") {
        let flag = parse_bool(&value).with_context(|| {
            format!("invalid SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE value `{value}`; expected true/false")
        })?;
        // An explicit `false` is a statement too: it must be able to displace a file
        // layer's `true` and be evidenced in the override record, exactly like any
        // other explicitly stated value.
        control.insert("auto_pause_on_spike_hit".to_owned(), JsonValue::Bool(flag));
    }
    if !control.is_empty() {
        root.insert("control".to_owned(), JsonValue::Object(control));
    }

    Ok(JsonValue::Object(root))
}

/// Gather what the command line said about the configuration.
///
/// Generic `--set` entries come first, each as its own statement so a later entry
/// displacing an earlier one is attributable to the exact flag text; the typed flags
/// (`--rng-seed`, the auto-pause family) name single knobs and are applied last.
fn gather_cli_statements(
    cli: &AppCli,
    defaults_value: &JsonValue,
) -> Result<Vec<ConfigLayerStatement>> {
    let mut statements = Vec::new();
    for entry in &cli.set_overrides {
        let fields: JsonValue = toml::from_str(entry).with_context(|| {
            format!(
                "failed to parse --set {entry} as TOML (expected PATH=VALUE; string values \
                 use TOML quotes, e.g. --set 'label=\"dunes\"'; TOML integers are signed \
                 64-bit, so pass a printed run seed above 9223372036854775807 with --rng-seed)"
            )
        })?;
        if fields.as_object().is_none_or(serde_json::Map::is_empty) {
            bail!("--set {entry} names no configuration field (expected PATH=VALUE)");
        }
        reject_unknown_paths(defaults_value, &fields, &format!("--set {entry}"))?;
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::Cli,
            label: format!("cli:--set {entry}"),
            fields,
        });
    }
    let typed = typed_cli_fields(cli);
    if typed.as_object().is_some_and(|map| !map.is_empty()) {
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::Cli,
            label: "cli:flags".to_owned(),
            fields: typed,
        });
    }
    Ok(statements)
}

/// Reject generic-override paths the configuration schema does not contain.
///
/// The generic surfaces (`--set`, `SCRIPTBOTS_CONFIG_OVERRIDES`) can name any dotted
/// path, and serde deserialization silently IGNORES unknown keys — so a typo like
/// `world_widht=800` would merge, vanish, and leave the run configured differently
/// than its operator believes. Unknown keys fail closed instead, checked against the
/// serialized defaults tree (the complete schema: every config field is present in
/// it, and no config field is map-valued). Two deliberate limits:
/// - below a `null` (an unset `Option` block) the JSON shape is not introspectable,
///   so deeper keys are admitted and the typed deserializer owns their validation;
/// - type mismatches are not checked here because serde already fails them loudly
///   with an exact field path — only the SILENT failure class lives in this guard.
fn reject_unknown_paths(defaults: &JsonValue, incoming: &JsonValue, label: &str) -> Result<()> {
    fn walk(
        defaults: &JsonValue,
        incoming: &JsonValue,
        path: &mut Vec<String>,
        label: &str,
    ) -> Result<()> {
        let (JsonValue::Object(default_map), JsonValue::Object(incoming_map)) =
            (defaults, incoming)
        else {
            return Ok(());
        };
        for (key, value) in incoming_map {
            let Some(deeper) = default_map.get(key) else {
                path.push(key.clone());
                bail!(
                    "{label} names `{}`, which is not a configuration field",
                    path.join(".")
                );
            };
            path.push(key.clone());
            walk(deeper, value, path, label)?;
            path.pop();
        }
        Ok(())
    }
    let mut path = Vec::new();
    walk(defaults, incoming, &mut path, label)
}

/// The typed configuration-affecting CLI flags, as the partial they state.
fn typed_cli_fields(cli: &AppCli) -> JsonValue {
    let mut root = serde_json::Map::new();
    if let Some(seed) = cli.rng_seed {
        root.insert("rng_seed".to_owned(), JsonValue::from(seed));
    }
    let mut control = serde_json::Map::new();
    if let Some(limit) = cli.auto_pause_below {
        control.insert(
            "auto_pause_population_below".to_owned(),
            JsonValue::from(limit),
        );
    }
    if let Some(age) = cli.auto_pause_age_above {
        control.insert("auto_pause_age_above".to_owned(), JsonValue::from(age));
    }
    if cli.auto_pause_on_spike {
        control.insert("auto_pause_on_spike_hit".to_owned(), JsonValue::Bool(true));
    }
    if !control.is_empty() {
        root.insert("control".to_owned(), JsonValue::Object(control));
    }
    if let Some(quality) = cli.quality {
        let mut render = serde_json::Map::new();
        if let Ok(value) = serde_json::to_value(quality) {
            render.insert("quality".to_owned(), value);
        }
        root.insert("render".to_owned(), JsonValue::Object(render));
    }
    JsonValue::Object(root)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfigEmitOutcome {
    Continue,
    Exit,
}

fn maybe_emit_config(cli: &AppCli, config: &ScriptBotsConfig) -> Result<Option<ConfigEmitOutcome>> {
    if !cli.print_config && cli.write_config.is_none() {
        return Ok(None);
    }

    let rendered = match cli.config_format {
        ConfigFormat::Json => serde_json::to_string_pretty(config)?,
        ConfigFormat::Toml => toml::to_string_pretty(config)?,
        ConfigFormat::Ron => ron::ser::to_string_pretty(config, RonPrettyConfig::new())?,
    };

    if cli.print_config {
        println!("{}", rendered);
    }

    if let Some(path) = cli.write_config.as_ref() {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, rendered.as_bytes())?;
        info!(path = %path.display(), "Wrote composed configuration to file");
    }

    let outcome = if cli.config_only {
        ConfigEmitOutcome::Exit
    } else {
        ConfigEmitOutcome::Continue
    };

    Ok(Some(outcome))
}

#[derive(Subcommand, Debug, Clone, PartialEq)]
enum AppSubcommand {
    /// Discover recorded runs or repair the outbox of one selected run.
    #[command(subcommand)]
    Runs(RunsCommand),
    /// Autonomous LLM lab assistant: hypothesis -> matched-seed sweep -> analysis -> lab notebook (bd-16g.1).
    Lab(LabArgs),
    /// Economy conservation audit (bd-9sg6 / bd-16g.11.2)
    EconomyAudit(EconomyAuditArgs),
    /// Offline archipelago reconstruction report and population conservation audit (bd-16g.5.5.5)
    ReportArchipelago(ReportArchipelagoArgs),
    /// Trace a recorded agent's pedigree and root shares across island migrations.
    TraceArchipelago(archipelago_report::TraceArchipelagoArgs),
    /// Re-execute a recorded multi-island run and compare its science and migrations.
    ReplayArchipelago(archipelago_report::ReplayArchipelagoArgs),
    /// Continue a complete saved multi-island checkpoint for additional barriers.
    ContinueArchipelago(archipelago_report::ContinueArchipelagoArgs),
    /// Re-execute and compare a retained same-build matched-seed notebook.
    LabReproduce(scriptbots_app::lab::reproduction::ReproduceArgs),
    /// Generate a procedural map sandbox artifact offline.
    MapGenerate(MapGenerateArgs),
    /// Inspect and validate a procedural map artifact file.
    MapApply(MapApplyArgs),
    /// Round-robin brain tournament, rating estimation, and leaderboard generation (bd-16g.12.3).
    Tournament(scriptbots_app::tournament::TournamentArgs),
    /// Compare ecological interventions restored from one shared scientific checkpoint.
    BranchStudy(BranchStudyArgs),
    /// Execute or resume a bounded matched-seed experiment and export portable run bundles.
    Experiment(ExperimentArgs),
    /// Replay an intervention journal, a scripted experiment, or a portable native checkpoint interval.
    Replay(ReplayArgs),
    /// Open a portable scientific world or a built-in evolved population.
    OpenPreset(OpenPresetArgs),
    /// Run a fresh scenario without a renderer and save its final scientific world.
    Evolve(EvolveArgs),
    /// Headless highlight reel montage exporter (ASCII/GIF) (bd-16g.9.2).
    Reel(ReelArgs),
    /// Deterministic offline soundtrack render for reels + tick-rate impact gate (bd-16g.14.2).
    RenderAudio(scriptbots_app::render_audio::RenderAudioArgs),
}

#[derive(Subcommand, Debug, Clone, PartialEq)]
enum RunsCommand {
    /// Measure database and sidecar file lengths as JSON, including during a recording.
    Footprint { database: PathBuf },
    /// List a bounded page of recorded runs as JSON, newest launch first.
    List {
        database: PathBuf,
        /// Skip this many catalog rows.
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Maximum number of runs to return (1–4096).
        #[arg(long, default_value = "50")]
        limit: std::num::NonZeroUsize,
    },
    /// Recover a selected run's admitted storage batches and print the acknowledged receipt as JSON.
    Recover { database: PathBuf, run_id: RunId },
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
struct OpenPresetArgs {
    /// Built-in preset ID or a path to a .sbworld file.
    source: PathBuf,
    /// Perform this many steps without drawing and report the completed boundary.
    #[arg(long)]
    headless_ticks: Option<u64>,
    /// Keep the final scientific cut as a new file.
    #[arg(long, requires = "headless_ticks")]
    output: Option<PathBuf>,
    /// Enable the configured local REST and MCP control servers for the new window.
    #[arg(long, conflicts_with = "headless_ticks")]
    control: bool,
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
struct EvolveArgs {
    /// Versioned scenario document (TOML or RON).
    #[arg(long, value_name = "FILE")]
    scenario: PathBuf,
    /// Configuration overrides layered on top of the scenario.
    #[arg(long = "config", value_name = "FILE", value_delimiter = ';')]
    config_layers: Vec<PathBuf>,
    /// RNG seed override for reproducible runs.
    #[arg(long, value_name = "SEED")]
    rng_seed: Option<u64>,
    /// Simulation worker budget.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,
    /// Brain-family preset for founders and later population injection.
    #[arg(long, value_enum)]
    brain: Option<BrainPreset>,
    /// Total number of scientific ticks from founding.
    #[arg(long)]
    ticks: u64,
    /// Number of communication bands. Extended layouts require --brain mlp.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=8))]
    signal_bands: u8,
    /// New .sbworld file for the final world.
    #[arg(long)]
    output: PathBuf,
}

struct ScientificPreset {
    id: &'static str,
    name: &'static str,
    bytes: &'static [u8],
    follow_uid: Option<AgentUid>,
}

const EVOLVED_PRESETS: &[ScientificPreset] = &[
    ScientificPreset {
        id: "evolved-meadow-42",
        name: "Evolved Meadow · Seed 42",
        bytes: include_bytes!("../../../web/presets/evolved-meadow-42.sbworld"),
        follow_uid: None,
    },
    ScientificPreset {
        id: "evolved-meadow-137",
        name: "Evolved Meadow · Seed 137",
        bytes: include_bytes!("../../../web/presets/evolved-meadow-137.sbworld"),
        follow_uid: None,
    },
    ScientificPreset {
        id: "deep-meadow-137",
        name: "Deep Meadow · Generation 20,000",
        bytes: include_bytes!("../../../web/presets/deep-meadow-137.sbworld"),
        follow_uid: None,
    },
    ScientificPreset {
        id: "closed-basin-million",
        name: "Closed Basin · 1,000,000 ticks",
        bytes: include_bytes!("../../../web/presets/closed-basin-million.sbworld"),
        follow_uid: None,
    },
    ScientificPreset {
        id: "closed-basin-hunt",
        name: "Closed Basin · Two-sided hunt",
        bytes: include_bytes!("../../../web/presets/closed-basin-hunt.sbworld"),
        follow_uid: Some(AgentUid(24631)),
    },
    ScientificPreset {
        id: "closed-meadow-350k",
        name: "Closed Meadow · 350,000 ticks",
        bytes: include_bytes!("../../../web/presets/closed-meadow-350k.sbworld"),
        follow_uid: None,
    },
];

fn read_scientific_preset(path: &Path) -> Result<Vec<u8>> {
    read_bounded_replay_input(path, scriptbots_core::MAX_WORLD_CHECKPOINT_BYTES as u64, "scientific preset")
}

fn read_bounded_replay_input(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>> {
    use std::io::Read as _;

    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() <= limit,
        "expected a regular {label} file of at most {limit} bytes"
    );
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "the {label} exceeds {limit} bytes"
    );
    Ok(bytes)
}

fn evolve_scenario(mut cli: AppCli, args: EvolveArgs) -> Result<()> {
    cli.scenario = Some(args.scenario);
    if !args.config_layers.is_empty() {
        cli.config_layers = args.config_layers;
    }
    cli.rng_seed = args.rng_seed;
    cli.threads = args.threads;
    cli.brain = args.brain.unwrap_or(cli.brain);
    ensure!(
        args.signal_bands == 1 || cli.brain == BrainPreset::Mlp,
        "multiple signal bands require --brain mlp"
    );
    let (mut config, scenario, _) = compose_config_with_scenario(&cli)?;
    if let Some(patch) = scenario
        .interventions
        .iter()
        .find(|patch| patch.tick >= args.ticks)
    {
        let tick = patch.tick;
        bail!(
            "the patch at tick {tick} requires --ticks greater than {tick}. A saved world cannot carry future scenario patches."
        );
    }
    let founders = founder_recipe_of(&scenario)?;
    configure_simulation_parallelism(launch_thread_policy(&cli, None).threads)?;
    materialize_run_seed(&mut config);
    let mut world = WorldState::with_signal_bands(config, args.signal_bands)?;
    let persistence = world.bind_persistence(Box::new(NullPersistence))?;
    let brain_keys = install_brains(&mut world, cli.brain)?.population;
    seed_agents(&mut world, &brain_keys, founders)?;
    run_renderless_world(
        world,
        persistence,
        args.ticks,
        &scenario.interventions,
        Some(&args.output),
    )
}

fn run_renderless_world(
    mut world: WorldState,
    mut persistence: PersistenceAdmissionSession,
    ticks: u64,
    interventions: &[ScenarioInterventionV1],
    output: Option<&Path>,
) -> Result<()> {
    let start = world.tick().0;
    let end = start
        .checked_add(ticks)
        .context("world tick would overflow")?;
    let staged_output = output
        .map(|path| -> Result<_> {
            match path.symlink_metadata() {
                Ok(_) => bail!("world output already exists at {}", path.display()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error).context("check world output path"),
            }
            let directory = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let stage = tempfile::NamedTempFile::new_in(directory)
                .with_context(|| format!("stage world output in {}", directory.display()))?;
            Ok((path, stage))
        })
        .transpose()?;
    let source_digest = world.world_digest_v1()?.overall;
    let elapsed = Instant::now();
    let (mut births, mut deaths, mut spike_hits) = (0_u64, 0_u64, 0_u64);
    let mut current_config = JsonValue::Null;
    for _ in 0..ticks {
        if !interventions.is_empty() {
            let boundary = world.tick().0;
            apply_scenario_interventions(&mut world, &mut current_config, interventions, boundary)?;
        }
        let completion = persistence.step_outcome(&mut world)?;
        persistence.admit_pending(&mut world)?;
        if let Some(fault) = completion.fault {
            return Err(fault.into());
        }
        births = births.saturating_add(completion.outcome.summary.births as u64);
        deaths = deaths.saturating_add(completion.outcome.summary.deaths as u64);
        spike_hits = spike_hits.saturating_add(u64::from(completion.outcome.combat.spike_hits));
    }
    persistence.finalize(&mut world)?;
    ensure!(world.tick().0 == end, "world stopped before tick {end}");
    let final_digest = world.world_digest_v1()?.overall;
    if let Some((path, mut stage)) = staged_output {
        let checkpoint = world.capture_checkpoint_quiescent()?;
        stage.write_all(&checkpoint.encode()?)?;
        stage.as_file().sync_all()?;
        stage
            .persist_noclobber(path)
            .with_context(|| format!("publish world to {}", path.display()))?;
    }
    println!(
        "{}",
        serde_json::json!({
            "start_tick": start, "end_tick": end, "living": world.agent_count(),
            "io_layout": world.io_layout(),
            "seed": world.config().rng_seed,
            "highest_living_generation": world.agents().columns().generations().iter().map(|generation| generation.0).max(),
            "births": births, "deaths": deaths, "spike_hits": spike_hits,
            "elapsed_seconds": elapsed.elapsed().as_secs_f64(),
            "source_digest": source_digest, "final_digest": final_digest,
        })
    );
    Ok(())
}

fn open_scientific_preset(cli: &AppCli, args: &OpenPresetArgs) -> Result<()> {
    let built_in = EVOLVED_PRESETS
        .iter()
        .find(|preset| args.source == Path::new(preset.id));
    let owned;
    let bytes = if let Some(preset) = built_in {
        preset.bytes
    } else {
        owned = read_scientific_preset(&args.source)?;
        &owned
    };
    let checkpoint = scriptbots_core::WorldCheckpointV1::decode(bytes).with_context(|| {
        if let Some(preset) = built_in {
            format!("Decode the {} preset", preset.name)
        } else {
            format!("Decode world checkpoint {}", args.source.display())
        }
    })?;
    configure_simulation_parallelism(launch_thread_policy(cli, None).threads)?;
    let world = ReplayCheckpointSource::Science(Box::new(checkpoint)).restore_world()?;
    let follow_uid = built_in.and_then(|preset| preset.follow_uid);
    if let Some(uid) = follow_uid {
        ensure!(
            world.find_agent_by_uid(uid).is_some(),
            "Preset follow target {uid} is missing from the saved world"
        );
    }
    let persistence = world.bind_persistence(Box::new(NullPersistence))?;
    if let Some(ticks) = args.headless_ticks {
        return run_renderless_world(world, persistence, ticks, &[], args.output.as_deref());
    }
    #[cfg(feature = "bevy_render")]
    {
        let start = world.tick().0;
        let source_digest = world.world_digest_v1()?.overall;
        info!(tick = start, digest = %source_digest, "Opening preset at verified scientific boundary");
        return open_preset_window(world, persistence, args.control, follow_uid);
    }
    #[cfg(not(feature = "bevy_render"))]
    {
        bail!(
            "Opening a preset window requires --features bevy_render. Use --headless-ticks to run without a window."
        )
    }
}

#[cfg(feature = "bevy_render")]
fn open_preset_window(
    mut world: WorldState,
    persistence: PersistenceAdmissionSession,
    control: bool,
    follow_uid: Option<AgentUid>,
) -> Result<()> {
    use scriptbots_core::{SelectionMode, SelectionState, SelectionUpdate};
    use slotmap::Key as _;

    if let Some(uid) = follow_uid {
        let agent = world
            .find_agent_by_uid(uid)
            .with_context(|| format!("Preset follow target {uid} is missing"))?;
        let result = world.apply_selection_update(SelectionUpdate {
            mode: SelectionMode::Replace,
            agent_ids: vec![agent.data().as_ffi()],
            state: SelectionState::Selected,
        });
        ensure!(
            result.remaining_selected == 1,
            "Could not select preset follow target {uid}"
        );
    }
    let mut config = if control {
        ControlServerConfig::try_from_env()?
    } else {
        ControlServerConfig {
            rest_enabled: false,
            mcp_transport: scriptbots_app::McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        }
    };
    // This is a fresh volatile session at the cut, with no inherited database.
    config.database_path = None;
    let reservation = ControlServerReservation::prepare(config)?;
    let session = HostSessionId::new(rand::random());
    let options = HostCoreOptions {
        initial_playback: PlaybackSnapshot {
            paused: true,
            speed_multiplier: 1.0,
        },
        capture_agent_visuals: true,
        ..Default::default()
    };
    let journal = scriptbots_runtime::VolatileJournal::for_session(
        session,
        options.volatile_event_history_capacity,
    );
    let host = HostThread::spawn(
        session,
        world,
        persistence,
        Box::new(journal),
        options,
        ChannelHostOptions::default(),
    )?;
    let result = reservation.launch(host.port(), false);
    let result = match result {
        Ok((runtime, commands)) => {
            let view = run_bevy_window(host.port(), &runtime, commands, follow_uid.is_some());
            view.and(runtime.shutdown())
        }
        Err(error) => Err(error),
    };
    result.and(host.join().map(|_| ()))
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct ExperimentArgs {
    /// Strict version-1 JSON plan containing variants, shared seeds, and execution bounds.
    #[arg(long, required_unless_present = "example", conflicts_with = "example")]
    pub plan: Option<PathBuf>,
    /// Output directory containing status.json and bundles/. Repeat with the same plan to resume.
    #[arg(
        long,
        short = 'o',
        required_unless_present = "example",
        conflicts_with = "example"
    )]
    pub out: Option<PathBuf>,
    /// Retry failed runs from their verified saved cuts, retaining prior failure evidence.
    #[arg(long, conflicts_with = "example")]
    pub retry_failed: bool,
    /// Compare one endpoint or a comma-separated family of endpoints in two completed variants.
    #[arg(long, num_args = 3, value_names = ["BASELINE", "CHALLENGER", "METRIC"], conflicts_with_all = ["example", "retry_failed"])]
    pub compare: Option<Vec<String>>,
    /// Print an editable matched MLP/DWRAON experiment plan without starting a run.
    #[arg(long, conflicts_with_all = ["plan", "out", "retry_failed"])]
    pub example: bool,
}

/// The CLI adds only a versioned document boundary. Scenario arms and all
/// scientific admission remain owned by the canonical experiment runner.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentPlanV1 {
    schema_version: u16,
    experiment_id: String,
    cohort_id: String,
    seeds: Vec<u64>,
    variants: Vec<scriptbots_app::experiment_runner::ScenarioVariant>,
    ticks_per_run: u64,
    max_concurrency: usize,
}

fn run_experiment_subcommand(args: &ExperimentArgs) -> Result<()> {
    use scriptbots_app::experiment_runner::{
        MatchedSeedCohort, MatchedSeedExperimentRunner, ScenarioVariant,
    };
    use std::io::Read as _;

    if args.example {
        let plan = ExperimentPlanV1 {
            schema_version: 1,
            experiment_id: "mlp-versus-dwraon".to_string(),
            cohort_id: "example-seeds".to_string(),
            seeds: vec![11, 42, 137],
            variants: ["mlp", "dwraon"]
                .into_iter()
                .map(|family| ScenarioVariant {
                    variant_id: family.to_string(),
                    brain_family: family.to_string(),
                    config_overrides: BTreeMap::from([
                        ("world_width".to_string(), serde_json::json!(600)),
                        ("world_height".to_string(), serde_json::json!(600)),
                        ("food_cell_size".to_string(), serde_json::json!(50)),
                    ]),
                    interventions: Vec::new(),
                })
                .collect(),
            ticks_per_run: 40,
            max_concurrency: 2,
        };
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, &plan)?;
        writeln!(stdout)?;
        return Ok(());
    }

    let plan_path = args.plan.as_ref().context("--plan is required")?;
    let output_dir = args.out.as_ref().context("--out is required")?;
    const MAX_PLAN_BYTES: u64 = 1024 * 1024;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    // A named pipe must not block before the regular-file admission check.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(plan_path)
        .with_context(|| format!("failed to open experiment plan {}", plan_path.display()))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > MAX_PLAN_BYTES {
        bail!("experiment plan must be a regular file of at most {MAX_PLAN_BYTES} bytes");
    }
    let mut bytes = Vec::new();
    file.take(MAX_PLAN_BYTES + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_PLAN_BYTES {
        bail!("experiment plan exceeds {MAX_PLAN_BYTES} bytes");
    }
    let plan: ExperimentPlanV1 = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid experiment plan {}", plan_path.display()))?;
    if plan.schema_version != 1 {
        bail!(
            "unsupported experiment plan schema_version {}; expected 1",
            plan.schema_version
        );
    }
    let runner = MatchedSeedExperimentRunner::new(
        plan.experiment_id,
        MatchedSeedCohort {
            cohort_id: plan.cohort_id,
            seeds: plan.seeds,
        },
        plan.variants,
        plan.ticks_per_run,
        plan.max_concurrency,
        output_dir.join("bundles"),
    );
    let status_path = output_dir.join("status.json");
    if let Some(comparison) = &args.compare {
        let [baseline, challenger, metric] = comparison.as_slice() else {
            bail!("--compare requires BASELINE CHALLENGER METRIC");
        };
        // Bound the collected list before bundle verification even for a malformed
        // argument containing thousands of separators. The verifier rejects overflow.
        let metrics = metric
            .split(',')
            .take(scriptbots_app::experiment_runner::EXPERIMENT_ENDPOINT_METRICS.len() + 1)
            .collect::<Vec<_>>();
        let report = scriptbots_app::control::compare_saved_experiment_metrics(
            &runner,
            &status_path,
            baseline,
            challenger,
            &metrics,
        )?;
        let mut stdout = io::stdout().lock();
        match report.comparisons.as_slice() {
            [single] => serde_json::to_writer_pretty(&mut stdout, single)?,
            _ => serde_json::to_writer_pretty(&mut stdout, &report)?,
        }
        writeln!(stdout)?;
        return Ok(());
    }
    // Resolve families, typed config, schedules, and resource bounds before the
    // runner acquires its persistent writer lease or creates any output paths.
    runner
        .plan_batch()
        .context("experiment plan was refused before creating artifacts")?;
    admit_experiment_output(output_dir)?;
    if args.retry_failed {
        let observed = runner
            .status_snapshot(&status_path)
            .context("cannot observe the experiment generation before retry")?;
        runner
            .retry_failed_runs(&status_path, observed.generation)
            .with_context(|| {
                format!(
                    "failed-run retry was refused; inspect retained evidence in {}",
                    output_dir.display()
                )
            })?;
    }
    let status = runner.execute_batch(&status_path).with_context(|| {
        format!(
            "experiment execution or resume failed; retained artifacts in {} were preserved",
            output_dir.display()
        )
    })?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &status)?;
    writeln!(stdout)?;
    stdout.flush()?;
    if status.failed_runs != 0 || status.completed_runs != status.total_runs {
        bail!(
            "experiment completed {} of {} runs with {} failures; inspect {} before retrying",
            status.completed_runs,
            status.total_runs,
            status.failed_runs,
            status_path.display()
        );
    }
    Ok(())
}

fn admit_experiment_output(output_dir: &Path) -> Result<()> {
    if output_dir.as_os_str().is_empty() {
        bail!("experiment output directory must not be empty");
    }
    match fs::symlink_metadata(output_dir) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error).context("cannot inspect experiment output directory"),
        Ok(metadata) if !metadata.file_type().is_dir() => {
            bail!("experiment output must be a directory, not a file or symlink");
        }
        Ok(_) => {}
    }
    for name in ["status.json", "status.json.tmp"] {
        match fs::symlink_metadata(output_dir.join(name)) {
            Ok(_) => {
                // The runner alone validates the saved plan, status generations,
                // checkpoint lineage, and completed bundles, including bad state.
                return Ok(());
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("cannot inspect saved experiment status"),
        }
    }
    let mut entries = fs::read_dir(output_dir)?;
    let Some(entry) = entries.next().transpose()? else {
        return Ok(());
    };
    if entry.file_name() == "status.json.lock" && entries.next().transpose()?.is_none() {
        let metadata = fs::symlink_metadata(entry.path())?;
        if metadata.file_type().is_file() && metadata.len() == 0 {
            // A process can die after taking the lease but before publishing its
            // initial status. The canonical lease still enforces single-writer use.
            return Ok(());
        }
    }
    bail!(
        "experiment output {} is nonempty and has no saved status; choose an empty directory or the original experiment directory",
        output_dir.display()
    )
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct BranchStudyArgs {
    /// JSON study plan, including seed, checkpoint, horizon, configuration, and branches.
    #[arg(long, required_unless_present = "example", conflicts_with = "example")]
    pub plan: Option<PathBuf>,
    /// New or empty output directory. Existing study artifacts are never replaced.
    #[arg(
        long,
        short = 'o',
        required_unless_present = "example",
        conflicts_with = "example"
    )]
    pub out: Option<PathBuf>,
    /// Run independent matched pairs for these unique seeds (comma-separated, at most 32).
    /// The plan's base_seed then seeds statistical resampling, not an additional replicate.
    #[arg(long, value_delimiter = ',', num_args = 1.., conflicts_with = "example")]
    pub seeds: Option<Vec<u64>>,
    /// Print an editable five-intervention example plan as JSON without running a study.
    #[arg(long, conflicts_with_all = ["plan", "out", "seeds"])]
    pub example: bool,
}

fn run_branch_study_subcommand(args: &BranchStudyArgs) -> Result<()> {
    use scriptbots_app::branch_study::{
        BranchStudyOrchestrator, BranchStudyPlan, ReplicatedBranchStudyOrchestrator,
        ReplicatedBranchStudyPlan,
    };
    use std::io::Read as _;

    if args.example {
        let plan = BranchStudyPlan::standard_five_branch("checkpoint-study", 42, 120, 240);
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, &plan)?;
        writeln!(stdout)?;
        return Ok(());
    }

    let plan_path = args.plan.as_ref().context("--plan is required")?;
    let output_dir = args.out.as_ref().context("--out is required")?;
    // Bound the bytes before deserializing vectors and configuration. Take also
    // protects against a regular file growing after the metadata observation.
    const MAX_PLAN_BYTES: u64 = 1024 * 1024;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    // Opening a FIFO must not wait indefinitely before the regular-file check.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(plan_path)
        .with_context(|| format!("failed to open study plan {}", plan_path.display()))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > MAX_PLAN_BYTES {
        bail!("study plan must be a regular file of at most {MAX_PLAN_BYTES} bytes");
    }
    let mut bytes = Vec::new();
    file.take(MAX_PLAN_BYTES + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_PLAN_BYTES {
        bail!("study plan exceeds {MAX_PLAN_BYTES} bytes");
    }
    let plan: BranchStudyPlan = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid study plan {}", plan_path.display()))?;
    let report_name = if let Some(seeds) = &args.seeds {
        let report = ReplicatedBranchStudyOrchestrator::new(
            ReplicatedBranchStudyPlan {
                study: plan,
                seeds: seeds.clone(),
            },
            output_dir.clone(),
        )
        .execute_study(None)
        .context(
            "replicated checkpoint study failed; any completed or partial artifacts were preserved",
        )?;
        print!("{}", report.summary_markdown);
        "replicated_report.json"
    } else {
        let report = BranchStudyOrchestrator::new(plan, output_dir.clone())
            .execute_study(None)
            .context("checkpoint branch study failed; any existing artifacts were preserved")?;
        print!("{}", report.summary_markdown);
        "study_report.json"
    };
    println!("\nReport: {}", output_dir.join(report_name).display());
    println!("Plan: {}", output_dir.join("study_plan.json").display());
    Ok(())
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct ReelArgs {
    /// Path to the FrankenSQLite run database.
    #[arg(long)]
    pub db: PathBuf,
    /// Select a finished run from a database containing several runs.
    #[arg(long)]
    pub run_id: Option<RunId>,
    /// First tick of a manual clip, inclusive. Omit both bounds to select narrative highlights.
    #[arg(long, requires = "to", conflicts_with_all = ["top", "max_per_kind", "pre_window", "post_window"])]
    pub from: Option<u64>,
    /// End of the manual clip, exclusive.
    #[arg(long, requires = "from")]
    pub to: Option<u64>,
    /// Export format (ascii, gif, mp4).
    #[arg(long, default_value = "ascii")]
    pub format: String,
    /// Destination file path.
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
    /// Number of top highlight clips to include.
    #[arg(long, default_value_t = 6)]
    pub top: usize,
    /// Stride between rendered ticks.
    #[arg(long, default_value_t = 5)]
    pub stride: u64,
    /// Maximum clips per event kind.
    #[arg(long, default_value_t = 2)]
    pub max_per_kind: usize,
    /// Pre-window ticks before event.
    #[arg(long, default_value_t = 50)]
    pub pre_window: u64,
    /// Post-window ticks after event.
    #[arg(long, default_value_t = 100)]
    pub post_window: u64,
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct ReplayArgs {
    /// Portable replay JSON exported from a native checkpoint and its recorded input history.
    #[arg(long, requires = "target_tick", conflicts_with_all = ["journal", "script", "seed", "ticks"])]
    pub package: Option<PathBuf>,
    /// Absolute historical tick to reconstruct and verify from the portable interval.
    #[arg(long, requires = "package")]
    pub target_tick: Option<u64>,
    /// Path to the intervention journal JSONL file.
    #[arg(long)]
    pub journal: Option<PathBuf>,
    /// Path to scripted intervention file (JSON or Postcard hex).
    #[arg(long)]
    pub script: Option<PathBuf>,
    /// Ticks to advance when running a scripted intervention.
    #[arg(long, default_value_t = 100)]
    pub ticks: u64,
    /// Random seed for replaying scripts or verifying journal seed.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Output JSON file. Package replay writes a native Lab observation for the selected tick.
    #[arg(long, short)]
    pub out: Option<PathBuf>,
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct LabArgs {
    /// Research goal or hypothesis for the autonomous lab assistant to investigate.
    #[arg(long, short = 'g')]
    pub goal: String,

    /// Execution budget: e.g. "40-runs", "20", or "runs=20,ticks=10000,tokens=50000".
    #[arg(long, default_value = "10-runs")]
    pub budget: String,

    /// Offline scripted fixture file path, or "builtin" for hermetic operation without API keys.
    #[arg(long = "offline-fixture", visible_alias = "fixture", num_args = 0..=1, default_missing_value = "builtin")]
    pub offline_fixture: Option<String>,

    /// Override max ticks budget (optional).
    #[arg(long)]
    pub ticks: Option<u64>,

    /// Override max runs budget (optional).
    #[arg(long)]
    pub runs: Option<usize>,

    /// Output directory for experiment runs and generated lab notebook.
    #[arg(long, short = 'o', default_value = "runs/lab")]
    pub out: PathBuf,

    /// Deterministic RNG seed.
    #[arg(long = "seed", visible_alias = "rng-seed")]
    pub seed: Option<u64>,
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct MapGenerateArgs {
    /// Grid width in cells.
    #[arg(long, default_value_t = 100)]
    pub width: u32,
    /// Grid height in cells.
    #[arg(long, default_value_t = 100)]
    pub height: u32,
    /// Cell size in world units.
    #[arg(long, default_value_t = 50)]
    pub cell_size: u32,
    /// Random seed for deterministic generation.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Optional declarative tileset specification JSON file.
    #[arg(long)]
    pub tileset: Option<PathBuf>,
    /// Output file path to save the generated map artifact.
    #[arg(long, short)]
    pub out: PathBuf,
}

#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct MapApplyArgs {
    /// Path to map artifact file to inspect and validate.
    #[arg(long, short)]
    pub file: PathBuf,
}

fn run_map_generate(args: &MapGenerateArgs) -> Result<()> {
    let spec = if let Some(ref path) = args.tileset {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read tileset file {}", path.display()))?;
        serde_json::from_str(&content).with_context(|| "failed to parse tileset JSON")?
    } else {
        default_tileset_spec()
    };
    let generator =
        RuleBasedMapGenerator::new(spec).map_err(|e| anyhow!("failed to compile tileset: {e}"))?;
    let seed = args.seed.unwrap_or(0x5a4f_4d41);
    let artifact = generator
        .generate(args.width, args.height, args.cell_size, seed)
        .map_err(|e| anyhow!("failed to generate map: {e}"))?;

    let is_json = args.out.extension().and_then(|ext| ext.to_str()) == Some("json");
    if is_json {
        let json_str = serde_json::to_string_pretty(&artifact)
            .context("failed to serialize MapArtifact to JSON")?;
        fs::write(&args.out, json_str)
            .with_context(|| format!("failed to write map artifact to {}", args.out.display()))?;
    } else {
        let bytes = postcard::to_allocvec(&artifact)
            .map_err(|e| anyhow!("failed to serialize MapArtifact to postcard: {e}"))?;
        fs::write(&args.out, bytes)
            .with_context(|| format!("failed to write map artifact to {}", args.out.display()))?;
    }
    println!(
        "Map generated successfully: {}x{} (cell_size={}), hash=0x{:016x}, saved to {}",
        args.width,
        args.height,
        args.cell_size,
        artifact.scientific_content_hash(),
        args.out.display()
    );
    Ok(())
}

fn run_map_apply(args: &MapApplyArgs) -> Result<()> {
    let bytes = fs::read(&args.file)
        .with_context(|| format!("failed to read map artifact file {}", args.file.display()))?;
    let artifact: MapArtifact = if let Ok(art) = postcard::from_bytes(&bytes) {
        art
    } else if let Ok(art) = serde_json::from_slice(&bytes) {
        art
    } else {
        bail!(
            "file {} is neither a valid postcard nor JSON MapArtifact",
            args.file.display()
        );
    };
    artifact
        .validate()
        .map_err(|e| anyhow!("invalid map artifact: {e}"))?;
    println!(
        "Map artifact verified: {}x{} (cell_size={}), tileset='{}', hash=0x{:016x}",
        artifact.terrain().width(),
        artifact.terrain().height(),
        artifact.terrain().cell_size(),
        artifact.metadata().tileset_id,
        artifact.scientific_content_hash()
    );
    Ok(())
}

fn run_reel_subcommand(args: &ReelArgs) -> Result<()> {
    let format = args
        .format
        .parse::<scriptbots_app::montage::ReelFormat>()
        .map_err(|e| anyhow!("{e}"))?;
    let default_ext = match format {
        scriptbots_app::montage::ReelFormat::Ascii => "cast",
        scriptbots_app::montage::ReelFormat::Gif => "gif",
        scriptbots_app::montage::ReelFormat::Mp4 => "mp4",
    };
    let output_path = args
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("reel.{default_ext}")));

    scriptbots_storage::evidence_output::destinations(
        &[output_path.as_path()],
        std::slice::from_ref(&args.db),
        None,
    )?;
    let database = args.db.to_str().context("invalid utf-8 in db path")?;
    let storage = match args.run_id {
        Some(run_id) => StorageReader::open_finished_for_run(database, run_id),
        None => StorageReader::open_finished(database),
    }
    .context("reel export requires an immutable finished run")?;

    let options = scriptbots_app::montage::MontageOptions {
        format,
        output_path,
        stride: args.stride,
        selection: scriptbots_core::reel::SelectionConfig {
            top_k: args.top,
            max_per_kind: args.max_per_kind,
            pre_window_ticks: args.pre_window,
            post_window_ticks: args.post_window,
            ..Default::default()
        },
        ..Default::default()
    };

    let summary = match (args.from, args.to) {
        (Some(from), Some(to)) => {
            scriptbots_app::montage::encode_recorded_interval(&storage, from..to, &options)
        }
        (None, None) => scriptbots_app::montage::encode_montage_from_storage(&storage, &options),
        _ => bail!("a manual reel requires both --from and --to"),
    }?;
    if summary.clips_count == 0 {
        println!("No narrative highlights selected in run {}.", storage.run_id());
        return Ok(());
    }
    println!(
        "Reel export complete for run {}: {} clips, {} frames, {} bytes written to {}",
        storage.run_id(),
        summary.clips_count,
        summary.total_frames,
        summary.bytes_written,
        summary.output_path.display()
    );
    Ok(())
}

fn run_replay_subcommand(args: &ReplayArgs) -> Result<()> {
    if let Some(path) = &args.package {
        let target_tick = args.target_tick.context("package replay requires --target-tick")?;
        let bytes = read_bounded_replay_input(
            path,
            scriptbots_app::control::MAX_PORTABLE_REPLAY_BYTES as u64,
            "portable replay package",
        )?;
        let observation = scriptbots_app::servers::portable_replay_observation(&bytes, target_tick)
            .with_context(|| format!("could not verify {} at tick {target_tick}", path.display()))?;
        if let Some(out) = &args.out {
            if let Ok(existing) = out.canonicalize() {
                ensure!(existing != path.canonicalize()?, "output would replace the replay package");
            }
            write_atomic_manifest_sidecar(out, &observation)
                .with_context(|| format!("write replay observation to {}", out.display()))?;
        } else {
            io::stdout().lock().write_all(&observation)?;
        }
        return Ok(());
    }
    if let Some(ref journal_path) = args.journal {
        let journal = scriptbots_core::interventions::InterventionJournal::from_file(journal_path)
            .with_context(|| {
                format!(
                    "failed to read intervention journal from {}",
                    journal_path.display()
                )
            })?;

        let header = journal.header.as_ref().ok_or_else(|| {
            anyhow!(
                "empty journal or missing header in {}",
                journal_path.display()
            )
        })?;

        let seed = args.seed.unwrap_or(header.seed);
        if let Some(explicit_seed) = args.seed
            && explicit_seed != header.seed
        {
            return Err(anyhow!(
                "seed mismatch: journal recorded seed {}, but CLI specified seed {}",
                header.seed,
                explicit_seed
            ));
        }
        let config = ScriptBotsConfig {
            rng_seed: Some(seed),
            ..Default::default()
        };
        let mut world =
            WorldState::new(config).map_err(|e| anyhow!("failed to initialize world: {e}"))?;

        let journal_path_str = journal_path.display().to_string();
        let summary = scriptbots_core::interventions::replay_journal_against_world(
            &mut world,
            &journal,
            args.ticks,
            &journal_path_str,
        )
        .map_err(|e| anyhow!("replay divergence error: {e}"))?;

        scriptbots_core::interventions::verify_journal_completeness(&world, &journal)
            .with_context(|| "intervention journal failed completeness verification")?;

        println!(
            "Replay completed successfully: {} ticks, {} applied, {} rejected, final_digest={}",
            summary.ticks,
            summary.commands_applied,
            summary.commands_rejected,
            summary.final_digest
        );

        if let Some(ref out_path) = args.out {
            let json = serde_json::to_string_pretty(&summary)
                .context("failed to serialize replay summary")?;
            fs::write(out_path, json).with_context(|| {
                format!("failed to write replay summary to {}", out_path.display())
            })?;
        }
        Ok(())
    } else if let Some(ref script_path) = args.script {
        if let Ok(journal) =
            scriptbots_core::interventions::InterventionJournal::from_file(script_path)
        {
            let header = journal.header.as_ref().ok_or_else(|| {
                anyhow!(
                    "empty journal or missing header in {}",
                    script_path.display()
                )
            })?;
            let config = ScriptBotsConfig {
                rng_seed: Some(header.seed),
                ..Default::default()
            };
            let mut world =
                WorldState::new(config).map_err(|e| anyhow!("failed to initialize world: {e}"))?;
            let script_path_str = script_path.display().to_string();
            let summary = scriptbots_core::interventions::replay_journal_against_world(
                &mut world,
                &journal,
                args.ticks,
                &script_path_str,
            )
            .map_err(|e| anyhow!("script replay divergence error: {e}"))?;
            scriptbots_core::interventions::verify_journal_completeness(&world, &journal)
                .with_context(|| "intervention journal failed completeness verification")?;
            println!(
                "Script replay completed: {} ticks, {} applied, {} rejected, final_digest={}",
                summary.ticks,
                summary.commands_applied,
                summary.commands_rejected,
                summary.final_digest
            );
            if let Some(ref out_path) = args.out {
                let json = serde_json::to_string_pretty(&summary)?;
                fs::write(out_path, json)?;
            }
            return Ok(());
        }

        let script_bytes = fs::read(script_path)
            .with_context(|| format!("failed to read script file {}", script_path.display()))?;

        let commands: Vec<scriptbots_core::interventions::InterventionCommand> = serde_json::from_slice(&script_bytes)
            .with_context(|| "script file is neither an InterventionJournal nor a JSON array of InterventionCommand")?;

        let seed = args.seed.unwrap_or(42);
        let config = ScriptBotsConfig {
            rng_seed: Some(seed),
            ..Default::default()
        };
        let mut world =
            WorldState::new(config).map_err(|e| anyhow!("failed to initialize world: {e}"))?;

        for cmd in commands {
            world
                .enqueue_intervention(cmd.intervention)
                .map_err(|e| anyhow!("failed to apply scripted intervention: {e}"))?;
        }

        for _ in 0..args.ticks {
            world.step().map_err(|e| anyhow!("step failed: {e}"))?;
        }

        let final_digest = world
            .characterization_digest_v0()
            .map_or_else(|e| format!("digest_err:{e}"), |d| d.overall);

        println!(
            "Script execution completed: {} ticks, seed={}, final_digest={}",
            args.ticks, seed, final_digest
        );
        Ok(())
    } else {
        bail!("replay requires --journal, --script, or --package with --target-tick");
    }
}

const RECORDING_LIMIT_CONFLICTS: [&str; 19] = [
    "replay_db",
    "recover_storage",
    "report_archipelago",
    "config_only",
    "characterize_v0",
    "det_check",
    "det_check_archipelago",
    "profile_steps",
    "profile_storage_steps",
    "profile_sweep",
    "run_archipelago",
    "create_bundle",
    "verify_bundle",
    "lab_goal",
    "dump_png",
    "checkpoint_handoff",
    "continue_host_db",
    "compare_host_db",
    "auto_tune",
];

#[derive(Parser, Debug)]
#[command(
    name = "scriptbots-app",
    version,
    about = "ScriptBots simulation shell",
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true
)]
#[command(group(clap::ArgGroup::new("archipelago_launch").args(["run_archipelago", "det_check_archipelago"])))]
struct AppCli {
    #[command(subcommand)]
    subcommand: Option<AppSubcommand>,

    /// Generate an archipelago report and run population conservation audit from a DB (bd-16g.5.5.5).
    #[arg(long = "report-archipelago", value_name = "DB")]
    report_archipelago: Option<PathBuf>,

    /// Rendering mode (auto selects only compiled backends and otherwise uses the terminal).
    #[arg(
        long,
        value_enum,
        env = "SCRIPTBOTS_MODE",
        default_value_t = RendererMode::Auto
    )]
    mode: RendererMode,
    /// Brain-family preset used for registration, founders, and later population injection.
    #[arg(
        long,
        value_enum,
        env = "SCRIPTBOTS_BRAIN",
        default_value_t = BrainPreset::Mixed
    )]
    brain: BrainPreset,
    /// Sensing backend to evaluate spatial accumulators (eyes/ears/blood).
    #[arg(
        long = "sense-backend",
        value_enum,
        env = "SCRIPTBOTS_SENSE_BACKEND",
        default_value_t = SenseBackendMode::Cpu
    )]
    sense_backend: SenseBackendMode,
    /// Retained CPU/GPU parity report to match against the actual adapter and this build.
    ///
    /// Generate with sb-sense-parity. Requires gpu or auto; short diagnostics,
    /// software adapters, stale identities and incomplete build provenance cannot qualify.
    #[arg(
        long,
        value_name = "FILE",
        env = "SCRIPTBOTS_SENSE_PARITY_REPORT",
        conflicts_with_all = ["report_archipelago", "recover_storage", "characterize_v0"]
    )]
    sense_parity_report: Option<PathBuf>,
    /// Permit approximate (non-bit-exact) GPU sensing backend.
    ///
    /// When enabled on an uncertified GPU target, the run is explicitly marked non-reproducible,
    /// emits startup and exit warnings, and records durable limitations in the run manifest.
    #[arg(
        long = "allow-approximate-sense",
        action = ArgAction::SetTrue,
        env = "SCRIPTBOTS_ALLOW_APPROXIMATE_SENSE"
    )]
    allow_approximate_sense: bool,
    /// Layered configuration files (TOML or RON) applied in order.
    #[arg(
        long = "config",
        value_name = "FILE",
        action = ArgAction::Append,
        env = "SCRIPTBOTS_CONFIG",
        value_delimiter = ';'
    )]
    config_layers: Vec<PathBuf>,
    /// Versioned scenario document (TOML or RON) — a stable, schema-tagged scenario
    /// identity whose config body applies as the first file layer (after defaults,
    /// before every `--config` file) and whose id/schema_version/bootstrap policy are
    /// recorded in the run manifest. `--bootstrap-ticks` overrides the document's
    /// bootstrap policy.
    #[arg(long = "scenario", value_name = "FILE")]
    scenario: Option<PathBuf>,
    /// RNG seed override for deterministic runs.
    ///
    /// `SCRIPTBOTS_RNG_SEED` supplies the same knob through the environment layer,
    /// which this flag outranks — the two are separate layers with separate
    /// provenance, not one flag with two spellings.
    #[arg(long = "rng-seed", value_name = "SEED")]
    rng_seed: Option<u64>,
    /// Commit the full tick-zero owner checkpoint before bootstrap or playback.
    /// Enables review from the first frame even with periodic checkpoints disabled.
    #[arg(long, conflicts_with_all = [
        "recover_storage", "report_archipelago", "create_bundle", "verify_bundle",
        "lab_goal", "characterize_v0", "continue_host_db", "compare_host_db"
    ])]
    checkpoint_at_start: bool,
    /// Record a full owner replay source every TICKS ticks for checkpoint-start
    /// verification and historical reel export (0 disables).
    #[arg(
        long = "checkpoint-interval",
        value_name = "TICKS",
        env = "SCRIPTBOTS_CHECKPOINT_INTERVAL",
        default_value_t = DEFAULT_CHECKPOINT_INTERVAL
    )]
    checkpoint_interval: u64,
    /// Maximum observed wait for the oldest journal batch's required commitment.
    ///
    /// The budget starts at the first owner observation after work is created.
    /// A stalled journal faults the host without claiming unresolved work committed.
    /// This bounds observed progress; it cannot cancel a synchronous storage call.
    #[arg(
        long,
        value_name = "SECONDS",
        env = "SCRIPTBOTS_JOURNAL_STALL_TIMEOUT_SECS",
        default_value_t = DEFAULT_JOURNAL_STALL_TIMEOUT_SECS,
        value_parser = clap::value_parser!(u64).range(1..=MAX_JOURNAL_STALL_TIMEOUT_SECS)
    )]
    journal_stall_timeout_secs: u64,
    /// Save a complete owner checkpoint after bootstrap and retire without closing its host session.
    #[arg(long, value_name = "CHECKPOINT_ID", conflicts_with_all = [
        "continue_host_db", "replay_db", "recover_storage", "report_archipelago",
        "config_only", "characterize_v0", "det_check", "det_check_archipelago",
        "profile_steps", "profile_storage_steps", "profile_sweep", "run_archipelago",
        "create_bundle", "verify_bundle", "lab_goal", "dump_png", "compare_host_db",
    ])]
    #[cfg_attr(feature = "bevy_render", arg(conflicts_with_all = ["dump_semantic_png", "dump_scene_png"]))]
    checkpoint_handoff: Option<String>,
    /// Continue a handed-off host in its original leased run/database and session.
    #[arg(long, value_name = "FILE", requires_all = ["host_checkpoint_id", "continue_ticks"],
        conflicts_with_all = [
            "replay_db", "recover_storage", "checkpoint_handoff", "report_archipelago",
            "config_only", "characterize_v0", "det_check", "det_check_archipelago",
            "profile_steps", "profile_storage_steps", "profile_sweep", "run_archipelago",
            "create_bundle", "verify_bundle", "lab_goal", "dump_png", "auto_tune",
            "scenario", "config_layers", "rng_seed", "set_overrides", "quality",
            "auto_pause_below", "auto_pause_age_above", "auto_pause_on_spike",
            "bootstrap_ticks", "checkpoint_interval", "checkpoint_max_count",
            "checkpoint_max_bytes", "storage_thresholds", "storage", "sense_backend",
            "allow_approximate_sense", "sense_parity_report", "print_config", "write_config", "mode",
            "low_power", "threads", "island_overlays", "debug_watermark", "renderer_safe",
            "png_size", "compare_host_db",
        ])]
    #[cfg_attr(feature = "bevy_render", arg(conflicts_with_all = ["dump_semantic_png", "dump_scene_png"]))]
    continue_host_db: Option<PathBuf>,
    /// Run containing the checkpoint to continue (required for a multi-run database).
    #[arg(long, value_name = "RUN_ID", requires = "continue_host_db")]
    continue_host_run_id: Option<RunId>,
    /// Exact complete-host artifact identity to read back from --continue-host-db.
    #[arg(long, value_name = "CHECKPOINT_ID", requires = "continue_host_db")]
    host_checkpoint_id: Option<String>,
    /// Explicit science steps after restoring the host; the owner hands off again at the resulting cut.
    #[arg(long, value_name = "TICKS", requires = "continue_host_db")]
    continue_ticks: Option<std::num::NonZeroU64>,
    /// Verify and recover a supported paused-owner journal tail before taking additional steps.
    /// Automatic playback, migrations, incomplete commitment and unsupported history are refused.
    #[arg(long, requires = "continue_host_db")]
    recover_host_tail: bool,
    /// Compare complete chronological traces and final science state from two settled host artifacts.
    #[arg(long, value_name = "FILE", requires_all = ["compare_host_checkpoint_id", "host_candidate_db", "host_candidate_checkpoint_id"],
        conflicts_with_all = [
            "replay_db", "recover_storage", "checkpoint_handoff", "continue_host_db", "report_archipelago",
            "config_only", "characterize_v0", "det_check", "det_check_archipelago",
            "profile_steps", "profile_storage_steps", "profile_sweep", "run_archipelago",
            "create_bundle", "verify_bundle", "lab_goal", "dump_png", "auto_tune",
            "scenario", "config_layers", "rng_seed", "set_overrides", "quality", "brain",
            "auto_pause_below", "auto_pause_age_above", "auto_pause_on_spike",
            "bootstrap_ticks", "checkpoint_interval", "checkpoint_max_count",
            "checkpoint_max_bytes", "storage_thresholds", "storage", "sense_backend",
            "allow_approximate_sense", "sense_parity_report", "print_config", "write_config", "mode",
            "low_power", "threads", "island_overlays", "debug_watermark", "renderer_safe", "png_size",
        ])]
    #[cfg_attr(feature = "bevy_render", arg(conflicts_with_all = ["dump_semantic_png", "dump_scene_png"]))]
    compare_host_db: Option<PathBuf>,
    /// Expected run to compare (required if --compare-host-db contains multiple runs).
    #[arg(long, value_name = "RUN_ID", requires = "compare_host_db")]
    compare_host_run_id: Option<RunId>,
    /// Expected complete-host artifact in --compare-host-db.
    #[arg(long, value_name = "CHECKPOINT_ID", requires = "compare_host_db")]
    compare_host_checkpoint_id: Option<String>,
    /// Candidate settled database for --compare-host-db.
    #[arg(long, value_name = "FILE", requires = "compare_host_db")]
    host_candidate_db: Option<PathBuf>,
    /// Candidate run to compare (required if --host-candidate-db contains multiple runs).
    #[arg(long, value_name = "RUN_ID", requires = "host_candidate_db")]
    host_candidate_run_id: Option<RunId>,
    /// Candidate complete-host artifact in --host-candidate-db.
    #[arg(long, value_name = "CHECKPOINT_ID", requires = "compare_host_db")]
    host_candidate_checkpoint_id: Option<String>,
    /// Maximum immutable checkpoint count per run/database and artifact service (0 refuses capture).
    #[arg(long, env = "SCRIPTBOTS_CHECKPOINT_MAX_COUNT", default_value_t = scriptbots_storage::CheckpointRetentionLimits::default().max_count)]
    checkpoint_max_count: u64,
    /// Checkpoint bytes per SQL representation and artifact files, accounted separately; preserved files are never removed.
    #[arg(long, env = "SCRIPTBOTS_CHECKPOINT_MAX_BYTES", default_value_t = scriptbots_storage::CheckpointRetentionLimits::default().max_bytes)]
    checkpoint_max_bytes: u64,
    /// Explicit number of simulation ticks to run before launching the selected frontend.
    #[arg(
        long = "bootstrap-ticks",
        value_name = "TICKS",
        env = "SCRIPTBOTS_BOOTSTRAP_TICKS"
    )]
    bootstrap_ticks: Option<u64>,
    /// Stop a server run at this terminal world tick, including bootstrap, and drain storage.
    /// Paused controls still pause the run; this is a science limit, not a wall-clock timeout.
    #[arg(
        long,
        value_name = "TICKS",
        env = "SCRIPTBOTS_RUN_TICKS",
        value_parser = clap::value_parser!(u64).range(1..=i64::MAX as u64),
        conflicts_with_all = RECORDING_LIMIT_CONFLICTS
    )]
    #[cfg_attr(
        feature = "bevy_render",
        arg(conflicts_with_all = ["dump_semantic_png", "dump_scene_png"])
    )]
    run_ticks: Option<u64>,
    /// Drain a file-backed recording when its database and sidecars reach this many bytes.
    #[arg(
        long,
        value_name = "BYTES",
        env = "SCRIPTBOTS_STORAGE_STOP_BYTES",
        conflicts_with_all = RECORDING_LIMIT_CONFLICTS
    )]
    #[cfg_attr(
        feature = "bevy_render",
        arg(conflicts_with_all = ["dump_semantic_png", "dump_scene_png"])
    )]
    storage_stop_bytes: Option<std::num::NonZeroU64>,
    /// Path to a FrankenSQLite run to verify via headless deterministic replay.
    #[arg(long = "replay-db", value_name = "FILE", env = "SCRIPTBOTS_REPLAY_DB")]
    replay_db: Option<PathBuf>,
    /// Baseline run to verify when the replay database contains several runs.
    #[arg(long, value_name = "RUN_ID", requires = "replay_db")]
    replay_run_id: Option<RunId>,
    /// Optional comparison database for divergence analysis.
    #[arg(long = "compare-db", value_name = "FILE", requires = "replay_db")]
    compare_db: Option<PathBuf>,
    /// Candidate run to compare when the comparison database contains several runs.
    #[arg(long, value_name = "RUN_ID", requires = "compare_db")]
    compare_run_id: Option<RunId>,
    /// Inclusive terminal world tick for replay verification and comparison.
    #[arg(long = "tick-limit", value_name = "TICKS", requires = "replay_db")]
    tick_limit: Option<u64>,
    /// Resume headless deterministic replay from the latest recorded checkpoint rather than tick zero.
    #[arg(
        long = "checkpoint-start",
        alias = "from-checkpoint",
        requires = "replay_db"
    )]
    checkpoint_start: bool,
    /// Path to a run database from which to create a portable deterministic run bundle.
    #[arg(long = "create-bundle", value_name = "RUN_DB")]
    create_bundle: Option<PathBuf>,
    /// Target path/directory for bundle output when using --create-bundle.
    #[arg(
        long = "bundle-output",
        value_name = "PATH",
        requires = "create_bundle"
    )]
    bundle_output: Option<PathBuf>,
    /// Path to a run bundle directory to verify reproducibility.
    #[arg(long = "verify-bundle", value_name = "BUNDLE_PATH")]
    verify_bundle: Option<PathBuf>,
    /// Auto-pause when population is at or below this count.
    /// (`SCRIPTBOTS_AUTO_PAUSE_BELOW` supplies the environment-layer equivalent.)
    #[arg(long = "auto-pause-below", value_name = "COUNT")]
    auto_pause_below: Option<u32>,
    /// Auto-pause when any agent's age meets or exceeds this value.
    /// (`SCRIPTBOTS_AUTO_PAUSE_AGE_ABOVE` supplies the environment-layer equivalent.)
    #[arg(long = "auto-pause-age-above", value_name = "AGE")]
    auto_pause_age_above: Option<u32>,
    /// Auto-pause after a spike hit is recorded.
    /// (`SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE` supplies the environment-layer equivalent.)
    #[arg(long = "auto-pause-on-spike", action = ArgAction::SetTrue)]
    auto_pause_on_spike: bool,
    /// Dotted-path configuration override in TOML syntax, repeatable and applied after
    /// configuration files and environment variables (e.g., `--set world_width=800`,
    /// `--set neuroflow.enabled=true`). String values use TOML quoting.
    #[arg(long = "set", value_name = "PATH=VALUE", action = ArgAction::Append)]
    set_overrides: Vec<String>,
    /// Visual quality tier shortcut (auto|potato|low|medium|high|ultra); equivalent to
    /// `--set render.quality=TIER` but validated at parse time and recorded as its own
    /// CLI configuration layer. (`SCRIPTBOTS_RENDER_QUALITY` is the env equivalent.)
    #[arg(long = "quality", value_name = "TIER", value_parser = parse_quality_clap)]
    quality: Option<RenderQuality>,
    /// Print the composed configuration in the selected format.
    #[arg(long = "print-config", action = ArgAction::SetTrue)]
    print_config: bool,
    /// Write the composed configuration to the provided path (directories created as needed).
    #[arg(long = "write-config", value_name = "FILE")]
    write_config: Option<PathBuf>,
    /// Output format for `--print-config` / `--write-config`.
    #[arg(long = "config-format", value_enum, default_value_t = ConfigFormat::Json)]
    config_format: ConfigFormat,
    /// Exit immediately after emitting configuration output.
    #[arg(long = "config-only", action = ArgAction::SetTrue)]
    config_only: bool,
    /// Capture the bounded characterization trace from tick zero and exit (maximum 256 ticks).
    #[arg(long = "characterize-v0", value_name = "TICKS")]
    characterize_v0: Option<u64>,
    /// Write the characterization trace to this file instead of standard output.
    #[arg(
        long = "characterization-out",
        value_name = "FILE",
        requires = "characterize_v0"
    )]
    characterization_out: Option<PathBuf>,
    /// Run determinism self-check comparing 1-thread vs N-threads for the given number of ticks.
    #[arg(long = "det-check", value_name = "TICKS")]
    det_check: Option<u64>,
    /// Check exact island digests and migrations for N ticks using the selected launch inputs.
    #[arg(long = "det-check-archipelago", value_name = "TICKS")]
    det_check_archipelago: Option<u64>,

    /// Record N populations in one database (sequential islands, optional migration).
    #[arg(long, value_name = "ISLANDS", requires = "archipelago_db",
        conflicts_with_all = ["replay_db", "det_check", "det_check_archipelago", "profile_steps", "profile_storage_steps", "profile_sweep", "create_bundle", "verify_bundle", "lab_goal", "characterize_v0"])]
    run_archipelago: Option<u32>,
    /// Exclusive new database for --run-archipelago.
    #[arg(long, value_name = "FILE", requires = "run_archipelago")]
    archipelago_db: Option<PathBuf>,
    /// Number of complete recorded island ticks (requires persistence_interval=1).
    #[arg(long, default_value_t = 100, requires = "run_archipelago")]
    archipelago_ticks: u64,
    #[command(flatten)]
    archipelago_options: archipelago_report::RecordedArchipelagoOptions,
    /// Overlay a tiny debug watermark in the render canvas (diagnostics).
    #[arg(long = "debug-watermark", action = ArgAction::SetTrue)]
    debug_watermark: bool,
    /// Force a conservative canvas paint path (diagnostics on Windows black canvas).
    #[arg(long = "renderer-safe", action = ArgAction::SetTrue)]
    renderer_safe: bool,
    /// Cap simulation worker threads (overrides low-power default).
    #[arg(long = "threads", value_name = "N")]
    threads: Option<usize>,
    /// Prefer lower CPU usage (equivalent to --threads 2 unless --threads is provided).
    #[arg(long = "low-power", action = ArgAction::SetTrue)]
    low_power: bool,
    /// Write an offscreen PNG snapshot and exit (no UI).
    #[arg(long = "dump-png", value_name = "FILE")]
    dump_png: Option<PathBuf>,
    /// Write a Bevy SEMANTIC PNG projection (CPU reference raster, requires bevy_render
    /// feature) and exit (no UI). This is a semantic reference only: it does NOT
    /// exercise the GPU pipeline. For real offscreen GPU captures use --dump-scene-png.
    #[cfg(feature = "bevy_render")]
    #[arg(long = "dump-semantic-png", value_name = "FILE")]
    dump_semantic_png: Option<PathBuf>,
    /// Render a scene manifest offscreen through the REAL Bevy GPU pipeline and write
    /// capture PNGs + provenance JSON + scene log, honoring the golden workflow
    /// (RUST_REGEN_GOLDEN=1 blesses; missing golden = explicit failure).
    #[cfg(feature = "bevy_render")]
    #[arg(long = "dump-scene-png", value_name = "SCENE.toml")]
    dump_scene_png: Option<PathBuf>,
    /// Snapshot size for --dump-png, formatted as WIDTHxHEIGHT (e.g., 1280x720).
    #[arg(long = "png-size", value_name = "WxH")]
    png_size: Option<String>,
    /// Storage target: file (default) or memory (same engine, no durable file).
    #[arg(long = "storage", value_enum, default_value_t = StorageMode::File)]
    storage: StorageMode,
    /// Recover and finalize an existing FrankenSQLite outbox, then exit without starting a run.
    #[arg(
        long = "recover-storage",
        value_name = "FILE",
        env = "SCRIPTBOTS_RECOVER_STORAGE",
        exclusive = true
    )]
    recover_storage: Option<PathBuf>,
    /// Profile headless `world.step()` without persistence for N ticks, then exit.
    #[arg(long = "profile-steps", value_name = "TICKS")]
    profile_steps: Option<u64>,
    /// Profile headless `world.step()` with selected storage mode for N ticks, then exit.
    #[arg(long = "profile-storage-steps", value_name = "TICKS")]
    profile_storage_steps: Option<u64>,
    /// Override storage flush thresholds: tick,agent,event,metric (e.g., 64,4096,1024,1024).
    #[arg(long = "storage-thresholds", value_name = "t,a,e,m")]
    storage_thresholds: Option<String>,
    /// Automated profiling sweep: runs multiple configurations for N ticks and summarizes.
    #[arg(long = "profile-sweep", value_name = "TICKS")]
    profile_sweep: Option<u64>,
    /// Auto-tune: quick sweep to pick threads/thresholds for current storage, then continue.
    #[arg(long = "auto-tune", value_name = "TICKS")]
    auto_tune: Option<u64>,
    /// Autonomous LLM lab goal: run an automated hypothesis-driven scientific sweep (bd-16g.1).
    #[arg(long = "lab-goal", value_name = "GOAL")]
    lab_goal: Option<String>,
    /// Offline scripted fixture JSON path for autonomous lab testing.
    #[arg(long = "lab-fixture", value_name = "FILE")]
    lab_fixture: Option<PathBuf>,
    /// Maximum number of experiment runs budgeted for the lab assistant.
    #[arg(long = "lab-runs", value_name = "N", default_value_t = 10)]
    lab_runs: usize,
    /// Maximum simulation ticks per experiment run budgeted for the lab assistant.
    #[arg(long = "lab-ticks", value_name = "TICKS", default_value_t = 10_000)]
    lab_ticks: u64,
    /// Output directory for the lab notebook and reproduction scripts.
    #[arg(long = "lab-out", value_name = "DIR")]
    lab_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum StorageMode {
    File,
    Memory,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum ConfigFormat {
    Json,
    Toml,
    Ron,
}

#[cfg(test)]
fn apply_config_layers(base: ScriptBotsConfig, layers: &[PathBuf]) -> Result<ScriptBotsConfig> {
    let defaults_value = serde_json::to_value(&base).context("failed to serialize base config")?;
    let mut statements = Vec::new();
    for path in layers {
        let (fields, _source_bytes) = load_config_layer_with_source(path)?;
        statements.push(ConfigLayerStatement {
            kind: ConfigLayerKind::File,
            label: format!("file:{}", path.display()),
            fields,
        });
    }
    deserialize_merged_config(&resolve_config_layers(&defaults_value, &statements).merged)
}

fn load_config_layer_with_source(path: &Path) -> Result<(JsonValue, Vec<u8>)> {
    let source_bytes = fs::read(path)
        .with_context(|| format!("failed to read configuration layer {}", path.display()))?;
    let contents = std::str::from_utf8(&source_bytes)
        .with_context(|| format!("configuration layer {} is not valid UTF-8", path.display()))?;

    let value = match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .as_deref()
    {
        Some("ron") => ron::from_str(contents)
            .with_context(|| format!("failed to parse RON config layer {}", path.display())),
        _ => toml::from_str(contents)
            .with_context(|| format!("failed to parse TOML config layer {}", path.display())),
    }?;
    Ok((value, source_bytes))
}

fn snapshot_exit_requested(cli: &AppCli) -> bool {
    #[cfg(feature = "bevy_render")]
    if cli.dump_semantic_png.is_some() || cli.dump_scene_png.is_some() {
        return true;
    }
    cli.dump_png.is_some()
}

/// `--dump-scene-png SCENE.toml`: render a scene manifest through the REAL
/// offscreen Bevy GPU pipeline, write capture PNGs + provenance JSON +
/// scene log under `captures/<scene>/`, then run the golden workflow
/// (RUST_REGEN_GOLDEN=1 blesses; missing golden = explicit failure, never
/// an auto-bless). Exit non-zero on any golden mismatch or missing golden.
#[cfg(feature = "bevy_render")]
fn run_scene_capture_cli(scene_path: &Path) -> Result<()> {
    use scriptbots_app::scene::{
        BevyOffscreenDriver, GoldenOutcome, SceneManifest, process_golden, run_scene,
        write_scene_log,
    };
    use scriptbots_bevy::capture::{CaptureProvenance, CapturedFrame, decode_png};

    let manifest = SceneManifest::load(scene_path)
        .map_err(|error| anyhow!("load scene manifest {}: {error}", scene_path.display()))?;
    let artifacts_dir = PathBuf::from("captures").join(&manifest.name);
    let goldens_dir =
        PathBuf::from("crates/scriptbots-app/tests/scenes/goldens").join(&manifest.name);
    let regen = env::var("RUST_REGEN_GOLDEN").ok().is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });

    let mut driver = BevyOffscreenDriver {
        artifacts_dir: Some(artifacts_dir.clone()),
        logging: scriptbots_bevy::LoggingOwnership::Host,
        ..BevyOffscreenDriver::default()
    };
    let log = run_scene(&manifest, &mut driver).map_err(|error| anyhow!("scene run: {error}"))?;

    // Publish the structured per-scene evidence README promises alongside the PNGs
    // and provenance. Written before the golden workflow so a golden mismatch still
    // leaves the run's own log on disk for the reviewer diagnosing it
    // (bd-2z0.14.3.5.1).
    let log_path = write_scene_log(&artifacts_dir, &log)
        .map_err(|error| anyhow!("write scene log: {error}"))?;
    info!(
        scene = %log.name,
        path = %log_path.display(),
        phases = log.timings_ms.len(),
        "wrote structured scene log"
    );

    // Golden workflow per capture, re-reading the artifacts from disk so
    // the comparison path exercises exactly what a reviewer receives.
    let mut failures: Vec<String> = Vec::new();
    let mut capture_outcomes = Vec::new();
    for capture in &manifest.captures {
        let png_path = artifacts_dir.join(format!("{}.png", capture.name));
        let png_bytes =
            fs::read(&png_path).with_context(|| format!("read capture {}", png_path.display()))?;
        let (width, height, rgba8) = decode_png(&png_bytes)
            .with_context(|| format!("decode capture {}", png_path.display()))?;
        let provenance_path = artifacts_dir.join(format!("{}.provenance.json", capture.name));
        let provenance: CaptureProvenance = serde_json::from_str(
            &fs::read_to_string(&provenance_path)
                .with_context(|| format!("read {}", provenance_path.display()))?,
        )
        .with_context(|| format!("parse {}", provenance_path.display()))?;
        let frame = CapturedFrame {
            width,
            height,
            rgba8,
            provenance,
        };
        let golden_path = goldens_dir.join(format!("{}.png", capture.name));
        let outcome = process_golden(&frame, &golden_path, regen)
            .map_err(|error| anyhow!("golden workflow for {}: {error}", capture.name))?;
        match &outcome {
            GoldenOutcome::Pass {
                differing_ratio,
                mean_abs_diff,
                ..
            } => info!(
                capture = %capture.name,
                differing_ratio, mean_abs_diff, "golden comparison pass"
            ),
            GoldenOutcome::Mismatch {
                heatmap,
                differing_ratio,
                max_channel_diff,
                ..
            } => {
                failures.push(format!(
                    "capture `{}` mismatched its golden (differing ratio {differing_ratio:.6}, \
                     max channel diff {max_channel_diff}); diff heatmap: {}",
                    capture.name,
                    heatmap.display()
                ));
            }
            GoldenOutcome::MissingGolden { instructions, .. } => {
                failures.push(format!("capture `{}`: {instructions}", capture.name));
            }
            GoldenOutcome::Regenerated { golden } => info!(
                capture = %capture.name,
                golden = %golden.display(),
                "golden regenerated (review before committing)"
            ),
        }
        capture_outcomes.push(serde_json::json!({
            "name": capture.name,
            "tick": capture.tick,
            "outcome": outcome,
        }));
    }

    let summary = serde_json::json!({
        "scene": log.name,
        "frontend": log.frontend,
        "seed": log.seed,
        "ticks_executed": log.ticks_executed,
        "world_digest": log.world_digest,
        "captures": capture_outcomes,
        "expectations": log.expectations,
        "regen_mode": regen,
        "scene_log": log_path,
        "timings_ms": log.timings_ms,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).context("serialize scene summary")?
    );
    if failures.is_empty() {
        println!(
            "{} Scene {} captured and verified ({} captures)",
            "\u{2714}".green().bold(),
            manifest.name,
            manifest.captures.len()
        );
        Ok(())
    } else {
        for failure in &failures {
            eprintln!("{} {failure}", "golden failure:".red().bold());
        }
        bail!("{} golden failure(s)", failures.len())
    }
}

fn storage_owning_startup_requested(cli: &AppCli) -> bool {
    !cli.config_only
        && cli.replay_db.is_none()
        && cli.run_archipelago.is_none()
        && cli.det_check_archipelago.is_none()
        && cli.det_check.is_none()
        && cli.profile_steps.is_none()
        && cli.profile_storage_steps.is_none()
        && cli.profile_sweep.is_none()
}

fn preflight_renderer_startup(cli: &AppCli) -> Result<Option<(RendererMode, Box<dyn Renderer>)>> {
    #[cfg(not(feature = "gui"))]
    if cli.dump_png.is_some() {
        bail!("--dump-png requires GUI feature; recompile with --features gui");
    }

    if snapshot_exit_requested(cli) {
        Ok(None)
    } else {
        resolve_renderer(cli.mode, cli.low_power).map(Some)
    }
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum RendererMode {
    Auto,
    Gui,
    Bevy,
    Terminal,
    Server,
}

impl RendererMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gui => "gui",
            Self::Bevy => "bevy",
            Self::Terminal => "terminal",
            Self::Server => "server",
        }
    }
}

impl fmt::Display for RendererMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RendererAvailability {
    gui: bool,
    bevy: bool,
}

impl RendererAvailability {
    const fn compiled() -> Self {
        Self {
            gui: cfg!(feature = "gui"),
            bevy: cfg!(feature = "bevy_render"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RendererEnvironment {
    force_terminal: bool,
    force_gui: bool,
    graphical_session: bool,
}

impl RendererEnvironment {
    fn from_process(prefer_terminal: bool) -> Result<Self> {
        let force_terminal = renderer_env_flag("SCRIPTBOTS_FORCE_TERMINAL")?;
        let force_gui = renderer_env_flag("SCRIPTBOTS_FORCE_GUI")?;
        Ok(Self {
            force_terminal: force_terminal || (prefer_terminal && !force_gui),
            force_gui,
            graphical_session: native_graphical_session_available(),
        })
    }
}

fn renderer_env_flag(name: &'static str) -> Result<bool> {
    let Some(value) = env::var_os(name) else {
        return Ok(false);
    };
    let value = value
        .to_str()
        .with_context(|| format!("{name} is not valid Unicode"))?;
    parse_bool(value).with_context(|| {
        format!("{name} must be one of true/false, yes/no, on/off, or 1/0; got {value:?}")
    })
}

#[cfg(all(target_family = "unix", not(target_os = "macos")))]
fn native_graphical_session_available() -> bool {
    display_environment_available(env::var_os("DISPLAY"), env::var_os("WAYLAND_DISPLAY"))
}

#[cfg(any(test, all(target_family = "unix", not(target_os = "macos"))))]
fn display_environment_available(
    display: Option<std::ffi::OsString>,
    wayland_display: Option<std::ffi::OsString>,
) -> bool {
    [display, wayland_display]
        .into_iter()
        .flatten()
        .any(|value| !value.is_empty())
}

#[cfg(target_os = "macos")]
fn native_graphical_session_available() -> bool {
    let remote_shell = remote_shell_session_detected([
        env::var_os("SSH_CONNECTION"),
        env::var_os("SSH_CLIENT"),
        env::var_os("SSH_TTY"),
    ]);
    macos_auto_graphical_session_available(
        macos_graphical_session::quartz_session_available(),
        remote_shell,
    )
}

#[cfg(target_os = "macos")]
fn remote_shell_session_detected(values: [Option<std::ffi::OsString>; 3]) -> bool {
    values.into_iter().flatten().any(|value| !value.is_empty())
}

#[cfg(target_os = "macos")]
const fn macos_auto_graphical_session_available(
    quartz_session_available: bool,
    remote_shell: bool,
) -> bool {
    quartz_session_available && !remote_shell
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos_graphical_session {
    use std::ffi::c_void;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGSessionCopyCurrentDictionary() -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(value: *const c_void);
    }

    /// Ask Quartz whether this process belongs to a live WindowServer session.
    ///
    /// Apple specifies a retained dictionary on success and null when the
    /// caller is outside a Quartz GUI session or WindowServer is disabled.
    #[allow(unsafe_code)]
    pub(super) fn quartz_session_available() -> bool {
        // SAFETY: both declarations exactly match the CoreGraphics/CoreFoundation
        // C APIs. A non-null Copy result is owned by this call and released once.
        let session = unsafe { CGSessionCopyCurrentDictionary() };
        if session.is_null() {
            false
        } else {
            // SAFETY: `session` is the non-null retained object returned above.
            unsafe { CFRelease(session) };
            true
        }
    }
}

#[cfg(windows)]
fn native_graphical_session_available() -> bool {
    windows_graphical_session::process_window_station_visible()
}

#[cfg(any(test, windows))]
const fn window_station_is_visible(flags: u32) -> bool {
    const WSF_VISIBLE: u32 = 0x0001;
    flags & WSF_VISIBLE != 0
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod windows_graphical_session {
    use std::{ffi::c_void, mem::size_of};

    const UOI_FLAGS: i32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct UserObjectFlags {
        inherit: i32,
        reserved: i32,
        flags: u32,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct WindowStationEvidence {
        pub station_present: bool,
        pub query_succeeded: bool,
        pub flags: u32,
        pub buffer_size: u32,
        pub bytes_needed: u32,
        pub visible: bool,
    }

    #[link(name = "User32")]
    unsafe extern "system" {
        fn GetProcessWindowStation() -> *mut c_void;
        fn GetUserObjectInformationW(
            object: *mut c_void,
            index: i32,
            info: *mut c_void,
            info_len: u32,
            bytes_needed: *mut u32,
        ) -> i32;
    }

    pub(super) fn process_window_station_evidence() -> WindowStationEvidence {
        // SAFETY: `GetProcessWindowStation` takes no arguments and returns a
        // borrowed process-owned handle which Microsoft says must not be closed.
        let station = unsafe { GetProcessWindowStation() };
        if station.is_null() {
            return WindowStationEvidence::default();
        }

        let mut flags = UserObjectFlags::default();
        let mut bytes_needed = 0;
        let buffer_size = size_of::<UserObjectFlags>() as u32;
        // SAFETY: `flags` is a correctly laid-out writable USEROBJECTFLAGS
        // buffer for UOI_FLAGS and both sizes match the Win32 declarations.
        let succeeded = unsafe {
            GetUserObjectInformationW(
                station,
                UOI_FLAGS,
                (&raw mut flags).cast(),
                buffer_size,
                &raw mut bytes_needed,
            )
        } != 0;

        WindowStationEvidence {
            station_present: true,
            query_succeeded: succeeded,
            flags: flags.flags,
            buffer_size,
            bytes_needed,
            visible: succeeded && super::window_station_is_visible(flags.flags),
        }
    }

    pub(super) fn process_window_station_visible() -> bool {
        process_window_station_evidence().visible
    }
}

#[cfg(all(not(target_family = "unix"), not(windows)))]
const fn native_graphical_session_available() -> bool {
    false
}

fn select_renderer_mode(
    requested: RendererMode,
    available: RendererAvailability,
    environment: RendererEnvironment,
) -> Result<RendererMode> {
    match requested {
        RendererMode::Server => Ok(RendererMode::Server),
        RendererMode::Terminal => Ok(RendererMode::Terminal),
        RendererMode::Gui if available.gui => Ok(RendererMode::Gui),
        RendererMode::Gui => {
            bail!("--mode gui requires a binary built with --features gui")
        }
        RendererMode::Bevy if available.bevy => Ok(RendererMode::Bevy),
        RendererMode::Bevy => {
            bail!("--mode bevy requires a binary built with --features bevy_render")
        }
        RendererMode::Auto => {
            if environment.force_terminal && environment.force_gui {
                bail!("SCRIPTBOTS_FORCE_TERMINAL and SCRIPTBOTS_FORCE_GUI cannot both be enabled");
            }
            if environment.force_terminal {
                return Ok(RendererMode::Terminal);
            }
            if environment.force_gui {
                if available.gui {
                    return Ok(RendererMode::Gui);
                }
                bail!(
                    "SCRIPTBOTS_FORCE_GUI requires a binary built with --features gui; refusing to substitute another renderer"
                );
            }
            if environment.graphical_session {
                if available.gui {
                    return Ok(RendererMode::Gui);
                }
                if available.bevy {
                    return Ok(RendererMode::Bevy);
                }
            }
            Ok(RendererMode::Terminal)
        }
    }
}

fn resolve_renderer(
    mode: RendererMode,
    prefer_terminal: bool,
) -> Result<(RendererMode, Box<dyn Renderer>)> {
    let environment = if mode == RendererMode::Auto {
        RendererEnvironment::from_process(prefer_terminal)?
    } else {
        RendererEnvironment::default()
    };
    let active = select_renderer_mode(mode, RendererAvailability::compiled(), environment)?;
    let renderer: Box<dyn Renderer> = match active {
        RendererMode::Server => Box::new(ServerRenderer),
        RendererMode::Terminal => Box::new(TerminalRenderer::default()),
        RendererMode::Gui => {
            #[cfg(feature = "gui")]
            {
                Box::new(GuiRenderer)
            }
            #[cfg(not(feature = "gui"))]
            {
                bail!("internal error: selected GPUI without the gui feature")
            }
        }
        RendererMode::Bevy => {
            #[cfg(feature = "bevy_render")]
            {
                Box::new(BevyRenderer)
            }
            #[cfg(not(feature = "bevy_render"))]
            {
                bail!("internal error: selected Bevy without the bevy_render feature")
            }
        }
        RendererMode::Auto => bail!("internal error: unresolved automatic renderer mode"),
    };
    debug!(
        requested_mode = mode.as_str(),
        active_mode = active.as_str(),
        "Resolved renderer mode"
    );
    Ok((active, renderer))
}

#[derive(Default)]
struct ServerRenderer;

impl Renderer for ServerRenderer {
    fn name(&self) -> &'static str {
        "server"
    }

    fn run(&self, ctx: RendererContext<'_>) -> Result<()> {
        let control_health = ctx.control_runtime.health_probe();
        Self::run_with_health(ctx, control_health)
    }
}

impl ServerRenderer {
    fn run_with_health(
        ctx: RendererContext<'_>,
        control_health: impl Fn() -> std::result::Result<(), String>,
    ) -> Result<()> {
        info!("ScriptBots server mode starting (headless background simulation with REST/MCP API)");
        loop {
            control_health()
                .map_err(anyhow::Error::msg)
                .context("server control runtime failed")?;
            let snapshot = ctx.host.snapshot_hub().latest();
            if let Some(fault) = snapshot.health.fault() {
                bail!("server simulation host failed: {fault:?}");
            }
            if snapshot.lifecycle == scriptbots_runtime::HostLifecycle::Stopped {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
    }
}

#[cfg(feature = "gui")]
#[derive(Default)]
struct GuiRenderer;

#[cfg(feature = "gui")]
impl Renderer for GuiRenderer {
    fn name(&self) -> &'static str {
        "gpui"
    }

    fn run(&self, ctx: RendererContext<'_>) -> Result<()> {
        prepare_linux_gui_backend();
        let control_health: scriptbots_render::GuiHealthProbe =
            Arc::new(ctx.control_runtime.health_probe());
        let map_control = ctx
            .control_runtime
            .control_handle()
            .ok_or_else(|| anyhow!("native map editor requires the owner control adapter"))?;
        let timeline_submit = scriptbots_app::renderer::timeline_review_submit(map_control.clone());
        let lab_submit = scriptbots_app::renderer::lab_workflow_submit(map_control.clone());
        let config_update_submit: scriptbots_render::ConfigUpdateSubmit = ctx
            .control_runtime
            .config_update_submit()
            .ok_or_else(|| anyhow!("native config editor requires the owner control adapter"))?;
        let map_apply: scriptbots_render::MapApplySubmit =
            Arc::new(move |artifact, policy, expected| {
                map_control
                    .apply_map(artifact, policy, Some(expected.get()), None)
                    .map(|status| status.command_id)
                    .map_err(|error| error.to_string())
            });
        run_demo(
            ctx.host,
            ctx.analytics.clone(),
            Arc::clone(&ctx.command_submit),
            map_apply,
            config_update_submit,
            timeline_submit,
            lab_submit,
            control_health,
        )
        .map_err(anyhow::Error::new)
    }
}

#[cfg(feature = "bevy_render")]
#[derive(Default)]
struct BevyRenderer;

#[cfg(feature = "bevy_render")]
impl Renderer for BevyRenderer {
    fn name(&self) -> &'static str {
        "bevy"
    }

    fn run(&self, ctx: RendererContext<'_>) -> Result<()> {
        run_bevy_window(ctx.host, ctx.control_runtime, ctx.command_submit, false)
    }
}

#[cfg(feature = "bevy_render")]
fn run_bevy_window(
    host: scriptbots_runtime::channel::ChannelHostPort,
    control: &scriptbots_app::ControlRuntime,
    commands: scriptbots_app::CommandSubmit,
    follow_selection: bool,
) -> Result<()> {
    prepare_linux_gui_backend();
    let control_health: scriptbots_bevy::ControlHealthFn = Arc::new(control.health_probe());
    let lab_control = control
        .control_handle()
        .ok_or_else(|| anyhow!("native Lab requires the owner control adapter"))?;
    let native_view = scriptbots_bevy::native_view::NativeViewControl::default();
    lab_control.attach_native_view(Some(native_view.clone()))?;
    let bevy_ctx = BevyRendererContext {
        host,
        command_submit: commands,
        control_health: Some(control_health),
        lab_submit: Some(scriptbots_app::renderer::lab_workflow_submit(
            lab_control.clone(),
        )),
        logging: scriptbots_bevy::LoggingOwnership::Host,
    };
    let presets = EVOLVED_PRESETS
        .iter()
        .map(|preset| {
            let ScientificPreset { id, name, .. } = *preset;
            let open = Arc::new(move || {
                let mut child = Command::new(std::env::current_exe()?)
                    .args(["open-preset", id])
                    .spawn()?;
                std::thread::spawn(move || match child.wait() {
                    Ok(status) if status.success() => (),
                    Ok(status) => {
                        warn!(%status, preset = id, "Preset window exited unsuccessfully")
                    }
                    Err(error) => warn!(%error, preset = id, "Could not reap preset process"),
                });
                Ok(())
            });
            scriptbots_bevy::NativePreset { name, open }
        })
        .collect();
    let result = scriptbots_bevy::run_renderer_with_presets(
        bevy_ctx,
        Some(native_view),
        presets,
        follow_selection,
    );
    result.and(lab_control.attach_native_view(None).map_err(Into::into))
}

#[cfg(all(target_os = "linux", any(feature = "gui", feature = "bevy_render")))]
fn prepare_linux_gui_backend() {
    use std::sync::Once;

    static INIT: Once = Once::new();
    INIT.call_once(|| {
        if let Err(error) = maybe_force_x11_for_legacy_wayland() {
            tracing::debug!(%error, "Wayland backend probe failed; leaving backend selection unchanged");
        }
    });
}

#[cfg(all(
    not(target_os = "linux"),
    any(feature = "gui", feature = "bevy_render")
))]
fn prepare_linux_gui_backend() {}

#[cfg(all(target_os = "linux", any(feature = "gui", feature = "bevy_render")))]
fn maybe_force_x11_for_legacy_wayland() -> Result<()> {
    use std::env;
    use wayland_client::{
        Connection, Dispatch, Proxy, QueueHandle,
        globals::{GlobalListContents, registry_queue_init},
        protocol::{wl_compositor, wl_registry, wl_surface},
    };

    struct RegistryProbe;

    impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for RegistryProbe {
        fn event(
            _state: &mut Self,
            _proxy: &wl_registry::WlRegistry,
            _event: wl_registry::Event,
            _data: &GlobalListContents,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    // Respect explicit backend overrides or GUI forcing.
    if env::var_os("WINIT_UNIX_BACKEND").is_some() {
        return Ok(());
    }
    if matches!(
        env::var("SCRIPTBOTS_FORCE_GUI")
            .ok()
            .and_then(|value| parse_bool(&value)),
        Some(true)
    ) {
        return Ok(());
    }

    let Some(display) = env::var_os("WAYLAND_DISPLAY") else {
        return Ok(());
    };
    if display.is_empty() {
        return Ok(());
    }

    let connection = Connection::connect_to_env()?;
    let (globals, _queue) = registry_queue_init::<RegistryProbe>(&connection)?;
    let required = wl_surface::REQ_SET_BUFFER_SCALE_SINCE;

    let compositor_version = globals.contents().with_list(|globals| {
        globals
            .iter()
            .find(|global| global.interface == wl_compositor::WlCompositor::interface().name)
            .map(|global| global.version)
    });

    if let Some(version) = compositor_version
        && version < required
    {
        // SAFETY: Modifying the process environment before spawning GUI worker threads.
        unsafe {
            env::set_var("WINIT_UNIX_BACKEND", "x11");
        }
        tracing::warn!(
            version,
            required,
            "Wayland compositor version too old (v{version}); forcing WINIT_UNIX_BACKEND=x11. Set SCRIPTBOTS_FORCE_GUI=1 to override."
        );
    }

    Ok(())
}

fn run_create_bundle_cli(run_db: &Path, output_dir: &Path) -> Result<()> {
    info!(
        run_db = %run_db.display(),
        output_dir = %output_dir.display(),
        "Creating portable deterministic run bundle"
    );
    let bundle = scriptbots_storage::create_run_bundle(run_db, output_dir)?;
    println!(
        "✓ Created run bundle V1 for run {} at {}",
        bundle.manifest.run_id,
        output_dir.display()
    );
    println!("  Artifacts: {} files", bundle.artifacts.len());
    println!("  Max Tick: {}", bundle.digests.max_tick);
    println!("  Reproducible: {}", bundle.manifest.reproducible);
    Ok(())
}

fn run_verify_bundle_cli(bundle_path: &Path) -> Result<()> {
    info!(
        bundle_path = %bundle_path.display(),
        "Verifying portable deterministic run bundle"
    );
    let verified = scriptbots_app::experiment_runner::verify_portable_run_bundle(bundle_path)?;
    let result = &verified.artifacts;
    println!(
        "✓ Verified run bundle V1 for run {} at {}",
        result.run_id,
        bundle_path.display()
    );
    println!(
        "  Verified Artifacts: {} files",
        result.total_artifacts_verified
    );
    println!("  Total Bytes Verified: {}", result.total_bytes_verified);
    println!("  Max Tick: {}", result.max_tick);
    println!("  Reproducible: {}", result.reproducible);
    if let Some(state) = verified.final_state {
        println!(
            "  Scientific final state: restored; tick={}; alive_agents={}; digest={}",
            state.tick, state.alive_agents, state.scientific_digest
        );
    }
    Ok(())
}

fn run_replay_cli(
    cli: &AppCli,
    config: &ScriptBotsConfig,
    founders: FounderRecipe,
    interventions: &[ScenarioInterventionV1],
) -> Result<()> {
    let db_path = cli
        .replay_db
        .as_ref()
        .expect("replay_db required to enter replay mode");
    let db_display = db_path.display().to_string();

    // The checkpoint and its journal cut must describe the same immutable run as
    // the scientific rows. Hold this identity-bound lease across every input read.
    let storage = match cli.replay_run_id {
        Some(run_id) => StorageReader::open_finished_for_run(&db_display, run_id),
        None => StorageReader::open_finished(&db_display),
    }
    .with_context(|| {
        format!(
            "failed to read replay database {db_display} as a finished run \
             (select a run in a multi-run file with --replay-run-id; an unclean single-run file needs `--recover-storage {db_display}` first; \
             a recording from an earlier release requires that release)"
        )
    })?;
    let baseline_run = storage.run_id();
    require_single_world_replay(&storage)
        .context("recorded database is not a single-world replay source")?;
    let recorded_max_tick = storage.max_tick()?.unwrap_or(0);
    let mut persisted_events = storage.load_replay_events()?;
    require_single_world_replay_events(&persisted_events)
        .context("recorded replay stream contains another island's evidence")?;
    canonicalize_replay_event_order(&mut persisted_events)
        .context("recorded replay stream contains an invalid or duplicate identity")?;
    let recorded_batch_ticks = storage.summary_ticks()?;
    let events_max_tick = persisted_events.iter().map(|e| e.tick).max().unwrap_or(0);
    let recorded_end = recorded_max_tick.max(events_max_tick);
    let tick_limit = cli.tick_limit.unwrap_or(recorded_end);
    // Validate the complete source above, then compare only the requested
    // prefix. A valid future suffix is not evidence about this replay window.
    persisted_events.retain(|event| event.tick <= tick_limit);
    // A full owner cut preserves the order of later commands even when they share
    // its tick. Prefer that evidence over a newer science-only row. Legacy runs
    // with no eligible owner cut retain their science-checkpoint replay path.
    let latest_checkpoint = if cli.checkpoint_start {
        let end = tick_limit.min(recorded_end);
        if let Some(last_source_tick) = end.checked_sub(1)
            && let Some(owner) = storage.load_replay_source_at_or_before(last_source_tick)?
        {
            Some(owner)
        } else if let Some(checkpoint) = storage.load_latest_checkpoint_before(end)? {
            Some(checkpoint)
        } else {
            // Preserve the explicit refusal below when all saved cuts are at or
            // beyond the target and there would be no interval left to verify.
            storage.load_latest_checkpoint()?
        }
    } else {
        None
    };
    let replay_checkpoint = if cli.checkpoint_start {
        let record = latest_checkpoint.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "--checkpoint-start requested, but database contains no valid checkpoint in {db_display}"
            )
        })?;
        let source = if record.format
            == format!(
                "{}+postcard_hex",
                scriptbots_runtime::HOST_CHECKPOINT_V1_SCHEMA
            ) {
            ReplayCheckpointSource::Host(Box::new(record.host_checkpoint()?))
        } else {
            ReplayCheckpointSource::Science(Box::new(record.world_checkpoint()?))
        };
        let world = source.world_checkpoint();
        if world.tick().0 >= tick_limit {
            bail!(
                "checkpoint tick {} is already at or past requested tick limit {tick_limit}",
                world.tick().0
            );
        }
        Some(source)
    } else {
        None
    };
    if tick_limit > recorded_end {
        bail!(
            "requested replay tick {tick_limit} exceeds the last recorded tick {recorded_end} for run {baseline_run}"
        );
    }
    let checkpoint_cut = replay_checkpoint.as_ref().and_then(|source| {
        source
            .journal_cut()
            .map(|cut| (source.world_checkpoint().tick().0, cut))
    });
    let history = recorded_input_history_through(&storage, checkpoint_cut, cli.tick_limit)
        .with_context(|| format!("failed to read the input journal of {db_display}"))?;
    storage.close()?;
    let recording_config = replay_checkpoint
        .as_ref()
        .map_or(config, |source| source.recording_config(config));
    let flush_ticks = recorded_flush_ticks(&recorded_batch_ticks, recording_config, tick_limit);
    // A journal records applied schedules in order with operator commands. An
    // external recipe must not repeat them or invent actions absent from history.
    let interventions = if history.has_host_journal {
        &[]
    } else {
        interventions
    };
    let operator_commands = history.operator_commands;

    if recording_config.rng_seed.is_none() {
        warn!(
            "config_rng_seed" = false,
            "Replay config has no rng_seed; deterministic verification may fail"
        );
    }

    let (replay_run, start_tick) = if let Some(source) = replay_checkpoint {
        let cp_tick = source.world_checkpoint().tick().0;
        info!(
            checkpoint_id = %latest_checkpoint.as_ref().expect("selected checkpoint").checkpoint_id,
            checkpoint_tick = cp_tick,
            tick_limit = tick_limit,
            "Resuming deterministic replay from validated checkpoint"
        );
        persisted_events.retain(|e| e.tick > cp_tick && e.tick <= tick_limit);
        let digest_ticks = recorded_digest_ticks(&persisted_events, tick_limit);
        let mut operator_commands = operator_commands;
        if source.journal_cut().is_none() {
            // A science-only artifact has no owner journal cursor. Preserve its conservative
            // boundary: same-tick commands remain ambiguous and any mismatch must diverge.
            operator_commands.retain(|&tick, _| tick > cp_tick);
        }
        let mirror = ReplayMirror {
            digest_ticks: (!digest_ticks.is_empty()).then_some(digest_ticks),
            flush_ticks,
            operator_commands,
        };
        let run = run_headless_simulation_from_checkpoint(
            &source,
            config,
            tick_limit,
            interventions,
            &mirror,
        )?;
        (run, cp_tick)
    } else {
        if let Some(ref cp) = latest_checkpoint {
            info!(
                checkpoint_id = %cp.checkpoint_id,
                tick = cp.tick,
                format = %cp.format,
                "Validated core checkpoint; replay starts at tick zero (--checkpoint-start not requested)"
            );
        }
        let digest_ticks = recorded_digest_ticks(&persisted_events, tick_limit);
        let mirror = ReplayMirror {
            digest_ticks: (!digest_ticks.is_empty()).then_some(digest_ticks),
            flush_ticks,
            operator_commands,
        };
        let run = run_headless_simulation(
            config,
            tick_limit,
            cli.brain,
            founders,
            interventions,
            &mirror,
        )?;
        (run, 0)
    };

    let simulated_tick_count = replay_run.simulated_ticks;
    let expected_ticks = tick_limit - start_tick;
    debug!(
        simulated_ticks = simulated_tick_count,
        simulated_events = replay_run.events.len(),
        start_tick = start_tick,
        "Headless replay complete"
    );
    if simulated_tick_count != expected_ticks {
        warn!(
            requested_ticks = expected_ticks,
            simulated_ticks = simulated_tick_count,
            "Simulated tick count differs from requested limit"
        );
    }
    // The replay-digest stream is real: drivers record one `WorldDigest` event per clean
    // boundary, and both sides must carry it for verification to be non-vacuous.
    let recorded_digest_events = persisted_events
        .iter()
        .filter(|entry| matches!(entry.event.kind, ReplayEventKind::WorldDigest { .. }))
        .count();
    let simulated_digest_events = replay_run
        .events
        .iter()
        .filter(|entry| matches!(entry.event.kind, ReplayEventKind::WorldDigest { .. }))
        .count();
    require_non_vacuous_replay(
        expected_ticks,
        persisted_events.len(),
        replay_run.events.len(),
        recorded_digest_events,
        simulated_digest_events,
    )?;
    let diff = diff_event_stream(&persisted_events, &replay_run.events);

    let recorded_map = count_event_kinds(&persisted_events)
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect::<HashMap<_, _>>();
    let simulated_counts = count_event_kinds(&replay_run.events)
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect::<HashMap<_, _>>();

    // Deterministic key ordering for printed output
    let mut recorded_sorted: Vec<_> = recorded_map.iter().collect();
    recorded_sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut simulated_sorted: Vec<_> = simulated_counts.iter().collect();
    simulated_sorted.sort_by(|a, b| a.0.cmp(b.0));

    let replay_desc = if start_tick > 0 {
        format!(
            "{expected_ticks} ticks (from tick {start_tick}, {} recorded events)",
            persisted_events.len()
        )
    } else {
        format!(
            "{tick_limit} ticks ({} recorded events)",
            persisted_events.len()
        )
    };
    println!(
        "{} Replaying {} against {} (run {baseline_run}, seed {})",
        "▶".bright_blue().bold(),
        replay_desc,
        db_display.cyan(),
        config
            .rng_seed
            .map_or_else(|| "<unset>".to_owned(), |seed| seed.to_string())
    );
    print_event_counts("recorded", &recorded_map, None);
    print_event_counts("simulated", &simulated_counts, Some(&recorded_map));

    if let Some(divergence) = diff {
        report_divergence("recorded", "simulated", divergence)?;
    } else {
        println!(
            "{} Replay matched {} events across {} ticks (final digest {})",
            "✔".green().bold(),
            replay_run.events.len().green(),
            simulated_tick_count.green(),
            replay_run.final_digest.overall.cyan()
        );
    }

    if let Some(compare_path) = cli.compare_db.as_ref() {
        let compare_display = compare_path.display().to_string();
        let other = match cli.compare_run_id {
            Some(run_id) => StorageReader::open_finished_for_run(&compare_display, run_id),
            None => StorageReader::open_finished(&compare_display),
        }
        .with_context(|| format!(
            "failed to open comparison database {compare_display} as a finished run (select a run in a multi-run file with --compare-run-id)"
        ))?;
        let candidate_run = other.run_id();
        require_single_world_replay(&other)
            .context("comparison database is not a single-world replay source")?;
        let mut other_events = other.load_replay_events()?;
        require_single_world_replay_events(&other_events)
            .context("comparison replay stream contains another island's evidence")?;
        canonicalize_replay_event_order(&mut other_events)
            .context("comparison replay stream contains an invalid or duplicate identity")?;
        other.close()?;

        if cli.checkpoint_start || cli.tick_limit.is_some() {
            other_events.retain(|event| {
                event.tick <= tick_limit && (!cli.checkpoint_start || event.tick > start_tick)
            });
        }

        println!(
            "{} Comparing {} (run {baseline_run}) against {} (run {candidate_run})",
            "▶".bright_blue().bold(),
            db_display.cyan(),
            compare_display.cyan()
        );
        let compare_diff = diff_event_stream(&persisted_events, &other_events);
        let other_map = count_event_kinds(&other_events)
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect::<HashMap<_, _>>();
        print_event_counts("baseline", &recorded_map, None);
        print_event_counts("candidate", &other_map, Some(&recorded_map));

        if let Some(divergence) = compare_diff {
            report_divergence("baseline", "candidate", divergence)?;
        } else {
            println!(
                "{} Event streams are identical ({} events)",
                "✔".green().bold(),
                other_events.len().green()
            );
        }
    }

    Ok(())
}

fn require_non_vacuous_replay(
    tick_limit: u64,
    recorded_events: usize,
    simulated_events: usize,
    recorded_digests: usize,
    simulated_digests: usize,
) -> Result<()> {
    if tick_limit > 0
        && (recorded_events == 0
            || simulated_events == 0
            || recorded_digests == 0
            || simulated_digests == 0)
    {
        bail!(
            "replay verification refused a vacuous nonzero run: events recorded={recorded_events} simulated={simulated_events}; digests recorded={recorded_digests} simulated={simulated_digests}; ticks={tick_limit}. Production replay event and canonical digest instrumentation must both provide nonempty evidence"
        );
    }
    Ok(())
}

struct ReplayCollector {
    ticks: Arc<Mutex<Vec<ReplayTickRecord>>>,
}

impl ReplayCollector {
    fn new() -> (Self, Arc<Mutex<Vec<ReplayTickRecord>>>) {
        // One record per admitted batch; a long run can have very few flushes.
        let ticks = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                ticks: Arc::clone(&ticks),
            },
            ticks,
        )
    }
}

impl WorldPersistence for ReplayCollector {
    fn on_tick(
        &mut self,
        payload: &scriptbots_core::PersistenceBatch,
    ) -> Result<(), scriptbots_core::PersistenceAdmissionError> {
        let mut guard = self.ticks.lock().map_err(|error| {
            scriptbots_core::PersistenceAdmissionError::new(
                payload.summary.tick.0,
                format!("replay collector lock poisoned: {error}"),
            )
        })?;
        guard.push(ReplayTickRecord {
            tick: payload.summary.tick.0,
            events: payload.replay_events.clone(),
            summary: payload.summary.clone(),
        });
        Ok(())
    }
}

struct ReplayTickRecord {
    tick: u64,
    events: Vec<scriptbots_core::ReplayEvent>,
    summary: TickSummary,
}

#[derive(Debug)]
struct ReplayRun {
    events: Vec<PersistedReplayEvent>,
    summaries: Vec<TickSummary>,
    simulated_ticks: u64,
    final_digest: WorldDigestV1,
}

fn require_single_world_replay(reader: &StorageReader) -> Result<()> {
    if let Some(island) = reader
        .archipelago_islands()?
        .into_iter()
        .find(|island| island.island_id != 0)
    {
        bail!(
            "single-world replay requires island 0, but the run records island {}; archipelago replay must preserve migration barriers",
            island.island_id
        );
    }
    Ok(())
}

fn require_single_world_replay_events(
    events: &[PersistedReplayEvent],
) -> std::result::Result<(), ReplayIdentityError> {
    if let Some(event) = events.iter().find(|event| event.island_id != IslandId(0)) {
        return Err(ReplayIdentityError::UnsupportedIsland {
            island_id: event.island_id,
            tick: event.tick,
            seq: event.seq,
        });
    }
    Ok(())
}

fn run_headless_simulation(
    config: &ScriptBotsConfig,
    tick_limit: u64,
    brain_preset: BrainPreset,
    founders: FounderRecipe,
    interventions: &[ScenarioInterventionV1],
    mirror: &ReplayMirror,
) -> Result<ReplayRun> {
    let (collector, handle) = ReplayCollector::new();
    let mut run_config = config.clone();
    if run_config.persistence_interval == 0 {
        run_config.persistence_interval = 1;
    }
    let (mut world, mut persistence) =
        WorldState::with_persistence(run_config, Box::new(collector))?;
    let brain_keys = install_brains(&mut world, brain_preset)?.population;
    seed_agents(&mut world, &brain_keys, founders)?;

    emit_sense_startup_contract();
    let mut current_config = serde_json::to_value(world.config())?;
    let simulation_result = (|| -> Result<WorldDigestV1> {
        for _ in 0..tick_limit {
            let tick = world.tick().0;
            mirror_recorded_flush(&mut world, &mut persistence, mirror)?;
            apply_scenario_interventions(&mut world, &mut current_config, interventions, tick)?;
            apply_recorded_operator_commands(
                &mut world,
                &mut persistence,
                &mut current_config,
                mirror,
                tick,
            )?;
            // Digest-carrying batches mirror the recorded stream (final tick by default).
            if digest_due(mirror.digest_ticks.as_ref(), tick + 1, tick_limit) {
                world.request_replay_world_digest();
            }
            persistence.step(&mut world)?;
        }
        let final_tick = world.tick().0;
        apply_recorded_operator_commands(
            &mut world,
            &mut persistence,
            &mut current_config,
            mirror,
            final_tick,
        )?;
        let final_digest = world
            .world_digest_v1()
            .context("failed to capture the final headless WorldDigestV1")?;
        persistence
            .finalize(&mut world)
            .context("failed to admit the final partial replay batch")?;
        Ok(final_digest)
    })();
    let sense_summary = SenseRunSummary::capture(&world);
    emit_sense_run_end(sense_summary, simulation_result.is_ok());
    let final_digest = simulation_result?;
    drop(world);
    drop(persistence);

    let records = Arc::try_unwrap(handle)
        .map_err(|_| anyhow::anyhow!("replay collector still in use"))?
        .into_inner()
        .map_err(|err| anyhow::anyhow!("replay collector poisoned: {err}"))?;

    let mut events = Vec::new();
    let mut summaries = Vec::with_capacity(records.len());
    for record in records {
        summaries.push(record.summary);
        for (fallback_seq, event) in record.events.into_iter().enumerate() {
            let fallback_seq = u64::try_from(fallback_seq)
                .context("replay enumeration exceeds the u64 identity domain")?;
            let (tick, seq) = replay_event_identity(record.tick, fallback_seq, &event)?;
            events.push(PersistedReplayEvent {
                island_id: IslandId(0),
                tick,
                seq,
                event,
            });
        }
    }
    canonicalize_replay_event_order(&mut events)?;

    Ok(ReplayRun {
        events,
        summaries,
        simulated_ticks: tick_limit,
        final_digest,
    })
}

fn run_headless_simulation_from_checkpoint(
    source: &ReplayCheckpointSource,
    config: &ScriptBotsConfig,
    tick_limit: u64,
    interventions: &[ScenarioInterventionV1],
    mirror: &ReplayMirror,
) -> Result<ReplayRun> {
    let checkpoint = source.world_checkpoint();
    let start_tick = checkpoint.tick().0;
    if start_tick >= tick_limit {
        bail!(
            "checkpoint tick {} is already at or past requested tick limit {}",
            start_tick,
            tick_limit
        );
    }
    let remaining_ticks = tick_limit - start_tick;
    let (collector, handle) = ReplayCollector::new();
    let mut world = source.restore_world()?;
    // The full owner supplies the exact pending suffix; the journal supplies
    // which patches actually applied and their order relative to operator inputs.
    // A launch recipe could repeat completed inputs or invent unadmitted ones.
    source.validate_recorded_schedule(mirror, tick_limit)?;
    let interventions = if matches!(source, ReplayCheckpointSource::Host(_)) {
        &[]
    } else {
        interventions
    };
    let mut persistence =
        source.bind_restored_persistence(&mut world, Box::new(collector), config)?;

    emit_sense_startup_contract();
    let mut current_config = serde_json::to_value(world.config())?;
    let simulation_result = (|| -> Result<WorldDigestV1> {
        for _ in 0..remaining_ticks {
            let tick = world.tick().0;
            mirror_recorded_flush(&mut world, &mut persistence, mirror)?;
            apply_scenario_interventions(&mut world, &mut current_config, interventions, tick)?;
            apply_recorded_operator_commands(
                &mut world,
                &mut persistence,
                &mut current_config,
                mirror,
                tick,
            )?;
            // Digest-carrying batches mirror the recorded stream (final tick by default).
            if digest_due(mirror.digest_ticks.as_ref(), tick + 1, tick_limit) {
                world.request_replay_world_digest();
            }
            persistence.step(&mut world)?;
        }
        let final_tick = world.tick().0;
        apply_recorded_operator_commands(
            &mut world,
            &mut persistence,
            &mut current_config,
            mirror,
            final_tick,
        )?;
        let final_digest = world
            .world_digest_v1()
            .context("failed to capture final WorldDigestV1 in resumed simulation")?;
        persistence
            .finalize(&mut world)
            .context("failed to admit final partial replay batch")?;
        Ok(final_digest)
    })();
    let sense_summary = SenseRunSummary::capture(&world);
    emit_sense_run_end(sense_summary, simulation_result.is_ok());
    let final_digest = simulation_result?;
    drop(world);
    drop(persistence);

    let records = Arc::try_unwrap(handle)
        .map_err(|_| anyhow::anyhow!("replay collector still in use"))?
        .into_inner()
        .map_err(|err| anyhow::anyhow!("replay collector poisoned: {err}"))?;

    let mut events = Vec::new();
    let mut summaries = Vec::with_capacity(records.len());
    for record in records {
        summaries.push(record.summary);
        for (fallback_seq, event) in record.events.into_iter().enumerate() {
            let fallback_seq = u64::try_from(fallback_seq)
                .context("replay enumeration exceeds the u64 identity domain")?;
            let (tick, seq) = replay_event_identity(record.tick, fallback_seq, &event)?;
            events.push(PersistedReplayEvent {
                island_id: IslandId(0),
                tick,
                seq,
                event,
            });
        }
    }
    canonicalize_replay_event_order(&mut events)?;

    Ok(ReplayRun {
        events,
        summaries,
        simulated_ticks: remaining_ticks,
        final_digest,
    })
}

fn step_profile_world(
    world: &mut WorldState,
    persistence: &mut PersistenceAdmissionSession,
    tick_limit: u64,
    interventions: &[ScenarioInterventionV1],
) -> Result<()> {
    // apply_scenario_interventions resolves against the live world. The JSON
    // output is updated only at a scheduled boundary.
    let mut current_config = JsonValue::Null;
    for _ in 0..tick_limit {
        if !interventions.is_empty() {
            let boundary = world.tick().0;
            apply_scenario_interventions(world, &mut current_config, interventions, boundary)?;
        }
        persistence.step(world)?;
    }
    Ok(())
}

fn profile_world_steps(
    config: &ScriptBotsConfig,
    tick_limit: u64,
    brain_preset: BrainPreset,
    founders: FounderRecipe,
    interventions: &[ScenarioInterventionV1],
) -> Result<()> {
    let (collector, _handle) = ReplayCollector::new();
    let (mut world, mut persistence) =
        WorldState::with_persistence(config.clone(), Box::new(collector))?;
    let brain_keys = install_brains(&mut world, brain_preset)?.population;
    seed_agents(&mut world, &brain_keys, founders)?;

    emit_sense_startup_contract();
    let start = Instant::now();
    let result = step_profile_world(&mut world, &mut persistence, tick_limit, interventions);
    emit_sense_run_end(SenseRunSummary::capture(&world), result.is_ok());
    result?;
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let tps = tick_limit as f64 / secs;
    println!(
        "{} Headless no-storage: {} ticks in {:.3}s ({:.0} tps)",
        "✔".green().bold(),
        tick_limit,
        secs,
        tps
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn profile_world_steps_with_storage(
    config: &ScriptBotsConfig,
    tick_limit: u64,
    brain_preset: BrainPreset,
    storage_mode: StorageMode,
    thresholds: ThresholdsOverride,
    thread_policy: ThreadPolicy,
    mut scenario: ScenarioIdentityV0,
    config_overrides: Vec<ConfigFieldOverride>,
) -> Result<()> {
    // Storage profiling performs only the requested measured steps; it has no startup warmup.
    scenario.bootstrap_ticks = 0;
    let mut run_config = config.clone();
    let (root_seed, generated_seed) = materialize_run_seed(&mut run_config);
    if generated_seed {
        info!(
            root_seed,
            "Generated and pinned the storage profile's previously unspecified scientific seed"
        );
    }

    #[cfg(feature = "neuro")]
    if brain_preset == BrainPreset::Mixed {
        let _ = validated_neuroflow_config(&run_config)?;
    }

    // Materialize the complete launch state before opening storage. The database registration
    // below therefore describes the exact seeded roster that will produce tick one, and a
    // configuration/brain error cannot leave a reserved run file behind.
    let mut world = WorldState::new(run_config)
        .context("failed to construct storage profile before tick zero")?;
    let brain_keys = install_brains(&mut world, brain_preset)?.population;
    seed_agents(&mut world, &brain_keys, founder_recipe_of(&scenario)?)?;

    let started_at_unix_ms = run_started_at_unix_ms()?;
    let identity = RunIdentityV1::new(
        allocate_run_id(),
        started_at_unix_ms,
        Some(tick_limit),
        None,
    );
    identity
        .validate()
        .context("invalid finite storage-profile identity before registration")?;
    let manifest = build_run_manifest(&world, identity, scenario, thread_policy, config_overrides)
        .context("failed to build storage-profile provenance before tick zero")?;
    let storage_record = manifest
        .to_storage_record()
        .context("failed to project storage-profile provenance before tick zero")?;

    let mut pipeline = match storage_mode {
        StorageMode::File => {
            let storage_path = storage_path_from_env()?;
            match (
                thresholds.tick,
                thresholds.agent,
                thresholds.event,
                thresholds.metric,
            ) {
                (Some(t), Some(a), Some(e), Some(m)) => {
                    StoragePipeline::create_new_file_for_run_with_thresholds(
                        &storage_path,
                        storage_record,
                        t,
                        a,
                        e,
                        m,
                    )
                }
                _ => StoragePipeline::create_new_file_for_run(&storage_path, storage_record),
            }
            .with_context(|| {
                format!(
                    "failed to register storage-profile provenance and initialize FrankenSQLite storage at {storage_path}"
                )
            })?
        }
        StorageMode::Memory => StoragePipeline::memory_for_run_with_thresholds(
            storage_record,
            thresholds.tick.unwrap_or(64),
            thresholds.agent.unwrap_or(2048),
            thresholds.event.unwrap_or(512),
            thresholds.metric.unwrap_or(512),
        )
        .context("failed to register storage-profile provenance in volatile storage")?,
    };

    let mut persistence = match world.bind_persistence(Box::new(pipeline.sink())) {
        Ok(persistence) => persistence,
        Err(error) => {
            return finish_with_storage(
                Err(error.into()),
                "profile world persistence binding",
                || shutdown_storage(&mut pipeline).map(|_| ()),
            );
        }
    };
    emit_sense_startup_contract();
    let start = Instant::now();
    let profile_result = step_profile_world(
        &mut world,
        &mut persistence,
        tick_limit,
        &manifest.scenario.interventions,
    );
    let result = finish_with_storage(profile_result, "storage profiling", || {
        let finalization = finalize_world_persistence(&mut world, &mut persistence);
        finalize_then_shutdown_storage(finalization, &mut pipeline)
    });
    emit_sense_run_end(SenseRunSummary::capture(&world), result.is_ok());
    result?;
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let tps = tick_limit as f64 / secs;
    println!(
        "{} Headless with-storage({}): {} ticks in {:.3}s ({:.0} tps)",
        "✔".green().bold(),
        match storage_mode {
            StorageMode::File => "file",
            StorageMode::Memory => "memory",
        },
        tick_limit,
        secs,
        tps
    );
    Ok(())
}

fn parse_tps_from_stdout(stdout: &[u8]) -> Option<f64> {
    let s = std::str::from_utf8(stdout).ok()?;
    // Expect a line ending with "(NNN tps)"; grab the last number before " tps)"
    for line in s.lines().rev() {
        if let Some(idx) = line.rfind(" tps)") {
            let start = line[..idx].rfind('(')? + 1;
            let num_str = &line[start..idx];
            if let Ok(val) = num_str.trim().parse::<f64>() {
                return Some(val);
            }
        }
    }
    None
}

fn configure_profile_child_storage(command: &mut Command, storage: StorageMode) {
    match storage {
        StorageMode::File => {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path_nonce = allocate_run_id();
            let path = env::temp_dir().join(format!(
                "scriptbots-profile-{}-{timestamp}-{path_nonce}.sqlite",
                std::process::id()
            ));
            command.env("SCRIPTBOTS_STORAGE_PATH", path);
        }
        StorageMode::Memory => {
            command.env_remove("SCRIPTBOTS_STORAGE_PATH");
        }
    }
}

fn run_profile_sweep(_config: &ScriptBotsConfig, ticks: u64, cli: &AppCli) -> Result<()> {
    let exe = std::env::current_exe().context("failed to get current exe path")?;

    // Candidate configurations
    let thread_candidates: Vec<usize> = if let Some(t) = cli.threads {
        vec![t]
    } else {
        vec![1, 2, 4, 8]
    };
    let storage_candidates = [StorageMode::Memory, StorageMode::File];
    let threshold_candidates: Vec<&str> = vec![
        "64,2048,512,512",
        "128,4096,1024,1024",
        "256,4096,2048,1024",
    ];

    #[derive(Clone)]
    struct ResultRow {
        threads: usize,
        storage: StorageMode,
        thresholds: &'static str,
        tps: f64,
    }

    let mut results: Vec<ResultRow> = Vec::new();

    for threads in thread_candidates {
        for &storage in &storage_candidates {
            let threshold_list: Vec<&str> = match storage {
                StorageMode::Memory => threshold_candidates.clone(),
                StorageMode::File => threshold_candidates.clone(),
            };
            for thresholds in threshold_list {
                let storage_label = match storage {
                    StorageMode::File => "file",
                    StorageMode::Memory => "memory",
                };
                let mut cmd = Command::new(&exe); // ubs:ignore -- exe comes from std::env::current_exe(), never caller input.
                cmd.env("SCRIPTBOTS_DET_RUN", "0");
                cmd.env("RUST_LOG", "error");
                configure_profile_child_storage(&mut cmd, storage);
                cmd.arg("--profile-storage-steps").arg(ticks.to_string());
                cmd.arg("--brain").arg(cli.brain.as_str());
                cmd.arg("--storage").arg(storage_label);
                cmd.arg("--storage-thresholds").arg(thresholds);
                cmd.arg("--threads").arg(threads.to_string());
                if cli.low_power {
                    cmd.arg("--low-power");
                }
                cmd.stdout(Stdio::piped());
                cmd.stderr(Stdio::null());
                let out = cmd.output().with_context(|| {
                    format!(
                        "sweep run failed (thr={threads}, storage={storage_label}, thres={thresholds})"
                    )
                })?;
                if !out.status.success() {
                    continue;
                }
                if let Some(tps) = parse_tps_from_stdout(&out.stdout) {
                    // thresholds is &'static str via const literals
                    let thresholds_static: &'static str = match thresholds {
                        "64,2048,512,512" => "64,2048,512,512",
                        "128,4096,1024,1024" => "128,4096,1024,1024",
                        _ => "256,4096,2048,1024",
                    };
                    results.push(ResultRow {
                        threads,
                        storage,
                        thresholds: thresholds_static,
                        tps,
                    });
                }
            }
        }
    }

    results.sort_by(|a, b| {
        b.tps
            .partial_cmp(&a.tps)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    println!(
        "{} Automated profile sweep ({} ticks):",
        "▶".bright_blue().bold(),
        ticks
    );
    for row in results.iter().take(8) {
        println!(
            "    threads={:<2} storage={:<6} thresholds={:<20} {:>8.0} tps",
            row.threads,
            match row.storage {
                StorageMode::File => "file",
                StorageMode::Memory => "memory",
            },
            row.thresholds,
            row.tps
        );
    }

    if let Some(best) = results.first() {
        println!(
            "{} Best: threads={} storage={} thresholds={} ({:.0} tps)",
            "✔".green().bold(),
            best.threads,
            match best.storage {
                StorageMode::File => "file",
                StorageMode::Memory => "memory",
            },
            best.thresholds,
            best.tps
        );
    } else {
        println!("{} No successful sweep results", "✖".red().bold());
    }
    Ok(())
}

struct BestPick {
    threads: usize,
    tick: usize,
    agent: usize,
    event: usize,
    metric: usize,
    tps: f64,
}

fn pick_best_for_storage(
    _config: &ScriptBotsConfig,
    ticks: u64,
    brain_preset: BrainPreset,
    storage: StorageMode,
    pinned_threads: Option<usize>,
    low_power: bool,
) -> Result<Option<BestPick>> {
    let exe = std::env::current_exe().context("failed to get current exe path")?;

    let thread_candidates: Vec<usize> = if let Some(t) = pinned_threads {
        vec![t]
    } else {
        vec![1, 2, 4, 8]
    };
    let threshold_candidates: Vec<&str> = vec![
        "64,2048,512,512",
        "128,4096,1024,1024",
        "256,4096,2048,1024",
    ];
    let mut best: Option<BestPick> = None;

    for threads in thread_candidates {
        for thresholds in &threshold_candidates {
            let mut cmd = Command::new(&exe); // ubs:ignore -- exe comes from std::env::current_exe(), never caller input.
            cmd.env("SCRIPTBOTS_DET_RUN", "0");
            cmd.env("RUST_LOG", "error");
            configure_profile_child_storage(&mut cmd, storage);
            cmd.arg("--profile-storage-steps").arg(ticks.to_string());
            cmd.arg("--brain").arg(brain_preset.as_str());
            cmd.arg("--storage").arg(match storage {
                StorageMode::File => "file",
                StorageMode::Memory => "memory",
            });
            cmd.arg("--storage-thresholds").arg(thresholds);
            cmd.arg("--threads").arg(threads.to_string());
            if low_power {
                cmd.arg("--low-power");
            }
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::piped());
            let out = cmd.output()?;
            if !out.status.success() {
                continue;
            }
            if let Some(tps) = parse_tps_from_stdout(&out.stdout) {
                let parts: Vec<_> = thresholds.split(',').collect();
                if parts.len() == 4
                    && let (Ok(tk), Ok(ag), Ok(ev), Ok(me)) = (
                        parts[0].parse(),
                        parts[1].parse(),
                        parts[2].parse(),
                        parts[3].parse(),
                    )
                {
                    let candidate = BestPick {
                        threads,
                        tick: tk,
                        agent: ag,
                        event: ev,
                        metric: me,
                        tps,
                    };
                    match &best {
                        Some(b) if b.tps >= candidate.tps => {}
                        _ => {
                            best = Some(candidate);
                        }
                    }
                }
            }
        }
    }
    Ok(best)
}

#[derive(Debug)]
struct Divergence {
    kind: DivergenceKind,
    expected: Option<PersistedReplayEvent>,
    actual: Option<PersistedReplayEvent>,
}

#[derive(Debug)]
enum DivergenceKind {
    TickMismatch,
    IslandMismatch,
    SequenceMismatch,
    EventMismatch,
    MissingActual,
    ExtraActual,
}

fn diff_event_stream(
    expected: &[PersistedReplayEvent],
    actual: &[PersistedReplayEvent],
) -> Option<Divergence> {
    let mut idx = 0;
    loop {
        match (expected.get(idx), actual.get(idx)) {
            (Some(left), Some(right)) => {
                if left.tick != right.tick {
                    return Some(Divergence {
                        kind: DivergenceKind::TickMismatch,
                        expected: Some(left.clone()),
                        actual: Some(right.clone()),
                    });
                }
                if left.island_id != right.island_id {
                    return Some(Divergence {
                        kind: DivergenceKind::IslandMismatch,
                        expected: Some(left.clone()),
                        actual: Some(right.clone()),
                    });
                }
                if left.seq != right.seq {
                    return Some(Divergence {
                        kind: DivergenceKind::SequenceMismatch,
                        expected: Some(left.clone()),
                        actual: Some(right.clone()),
                    });
                }
                if left.event != right.event {
                    return Some(Divergence {
                        kind: DivergenceKind::EventMismatch,
                        expected: Some(left.clone()),
                        actual: Some(right.clone()),
                    });
                }
            }
            (Some(left), None) => {
                return Some(Divergence {
                    kind: DivergenceKind::MissingActual,
                    expected: Some(left.clone()),
                    actual: None,
                });
            }
            (None, Some(right)) => {
                return Some(Divergence {
                    kind: DivergenceKind::ExtraActual,
                    expected: None,
                    actual: Some(right.clone()),
                });
            }
            (None, None) => return None,
        }
        idx += 1;
    }
}

fn count_event_kinds(events: &[PersistedReplayEvent]) -> HashMap<&'static str, u64> {
    let mut counts = HashMap::new();
    for entry in events {
        let key = match entry.event.kind {
            ReplayEventKind::BrainOutputs { .. } => "brain_outputs",
            ReplayEventKind::Action { .. } => "action",
            ReplayEventKind::RngSample { .. } => "rng_sample",
            ReplayEventKind::WorldDigest { .. } => "world_digest",
            ReplayEventKind::Interaction {
                kind: ReplayInteractionKind::Combat,
                ..
            } => "combat",
            ReplayEventKind::Interaction {
                kind: ReplayInteractionKind::FoodShare,
                ..
            } => "food_share",
            ReplayEventKind::NarrativeInputV1 { .. } => "narrative_input_v1",
            ReplayEventKind::RealizedHearing { .. } => "realized_hearing",
            ReplayEventKind::CommunicationMiWindow { .. } => "communication_mi_window",
        };
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

fn report_divergence(left_label: &str, right_label: &str, divergence: Divergence) -> Result<()> {
    let marker = format!("{}", "✖".red().bold());
    match divergence.kind {
        DivergenceKind::TickMismatch => {
            if let (Some(exp), Some(act)) = (&divergence.expected, &divergence.actual) {
                println!(
                    "{marker} Tick mismatch: {left_label} tick {} vs {right_label} tick {}",
                    exp.tick.red(),
                    act.tick.red()
                );
            }
        }
        DivergenceKind::IslandMismatch => {
            if let (Some(exp), Some(act)) = (&divergence.expected, &divergence.actual) {
                println!(
                    "{marker} Island mismatch at tick {}: {left_label} {} vs {right_label} {}",
                    exp.tick.red(),
                    exp.island_id,
                    act.island_id
                );
            }
        }
        DivergenceKind::SequenceMismatch => {
            if let (Some(exp), Some(act)) = (&divergence.expected, &divergence.actual) {
                println!(
                    "{marker} Sequence mismatch at tick {}: {left_label} seq {} vs {right_label} seq {}",
                    exp.tick.red(),
                    exp.seq.red(),
                    act.seq.red()
                );
            }
        }
        DivergenceKind::EventMismatch => {
            if let (Some(exp), Some(act)) = (&divergence.expected, &divergence.actual) {
                println!(
                    "{marker} Event mismatch at tick {} seq {}",
                    exp.tick.red(),
                    exp.seq.red()
                );
                println!("    expected: {}", format_replay_event(&exp.event).yellow());
                println!("    actual:   {}", format_replay_event(&act.event).yellow());
            }
        }
        DivergenceKind::MissingActual => {
            if let Some(exp) = divergence.expected {
                println!(
                    "{marker} {right_label} stream ended before event tick {} seq {}",
                    exp.tick.red(),
                    exp.seq.red()
                );
            }
        }
        DivergenceKind::ExtraActual => {
            if let Some(act) = divergence.actual {
                println!(
                    "{marker} {right_label} has extra event at tick {} seq {}",
                    act.tick.red(),
                    act.seq.red()
                );
            }
        }
    }

    bail!("replay divergence detected")
}

fn print_event_counts(
    label: &str,
    counts: &HashMap<String, u64>,
    reference: Option<&HashMap<String, u64>>,
) {
    let keys = [
        "brain_outputs",
        "action",
        "rng_sample",
        "world_digest",
        "combat",
        "food_share",
        "narrative_input_v1",
    ];
    println!("  {}", label.cyan().bold());
    for key in keys {
        let value = counts.get(key).copied().unwrap_or(0);
        if let Some(baseline) = reference {
            let baseline_value = baseline.get(key).copied().unwrap_or(0);
            let delta = value as i64 - baseline_value as i64;
            let delta_fmt = format!("Δ {delta:+}");
            let delta_colored = if delta == 0 {
                format!("{}", delta_fmt.yellow())
            } else if delta > 0 {
                format!("{}", delta_fmt.green())
            } else {
                format!("{}", delta_fmt.red())
            };
            println!("    {:<14} {:>8} ({delta_colored})", key, value);
        } else {
            println!("    {:<14} {:>8}", key, value);
        }
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_layers(raw: &str) -> Option<Vec<usize>> {
    let mut layers = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.parse::<usize>() {
            Ok(value) if value > 0 => layers.push(value),
            _ => return None,
        }
    }
    Some(layers)
}

fn parse_activation(raw: &str) -> Option<NeuroflowActivationKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "tanh" => Some(NeuroflowActivationKind::Tanh),
        "sigmoid" => Some(NeuroflowActivationKind::Sigmoid),
        "relu" => Some(NeuroflowActivationKind::Relu),
        _ => None,
    }
}

fn parse_tonemap(raw: &str) -> Option<RenderTonemapMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "aces" => Some(RenderTonemapMode::Aces),
        "agx" => Some(RenderTonemapMode::Agx),
        "tony" | "tonymcmapface" => Some(RenderTonemapMode::Tony),
        _ => None,
    }
}

/// Clap value parser for `--quality`: fail closed at parse time with the
/// valid tier vocabulary instead of accepting a typo into the run.
fn parse_quality_clap(raw: &str) -> Result<RenderQuality, String> {
    parse_render_quality(raw).ok_or_else(|| {
        format!("invalid quality tier `{raw}`; expected auto|potato|low|medium|high|ultra")
    })
}

#[cfg(any(feature = "gui", feature = "bevy_render"))]
fn parse_png_size(raw: &str) -> Option<(u32, u32)> {
    let lower = raw.trim().to_ascii_lowercase();
    let mut parts = lower.split('x');
    let w = parts.next()?.trim().parse::<u32>().ok()?;
    let h = parts.next()?.trim().parse::<u32>().ok()?;
    if parts.next().is_some() || w == 0 || h == 0 {
        return None;
    }
    Some((w, h))
}

fn seed_agents(world: &mut WorldState, brain_keys: &[u64], recipe: FounderRecipe) -> Result<()> {
    scriptbots_app::seed_founders(world, brain_keys, recipe)
        .map_err(|error| anyhow::anyhow!("{error}"))
}

/// The founder recipe a composed scenario identity recorded in `population_recipe`.
fn founder_recipe_of(scenario: &ScenarioIdentityV0) -> Result<FounderRecipe> {
    FounderRecipe::from_population_recipe(&scenario.population_recipe).ok_or_else(|| {
        anyhow::anyhow!(
            "population recipe {:?} names no known founder recipe",
            scenario.population_recipe
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::{AgentData, BirthOrigin};
    use scriptbots_storage::{StoragePipeline, StorageReader};
    use serial_test::serial;
    use std::fs;
    use std::sync::{Mutex, OnceLock};
    use tempfile::tempdir;

    // These injected fixtures exercise selection control flow, not GPU execution or parity.
    struct SelectionControlSenseProvider;

    impl SenseProvider for SelectionControlSenseProvider {
        fn compute_accumulators(
            &mut self,
            _world: &WorldState,
            _handles: &[scriptbots_core::AgentId],
        ) -> std::result::Result<
            Vec<scriptbots_core::sense_fixed::SenseAccum>,
            scriptbots_core::sense_fixed::SenseProviderError,
        > {
            Err(scriptbots_core::sense_fixed::SenseProviderError::Execution(
                "selection-control fixture cannot execute sensing".to_string(),
            ))
        }
    }

    fn selection_control_adapter() -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "selection-control adapter".to_string(),
            vendor: 1,
            device: 2,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: "selection-control driver".to_string(),
            driver_info: "selection-control version".to_string(),
            backend: wgpu::Backend::Vulkan,
        }
    }

    fn selection_control_evidence(info: &wgpu::AdapterInfo) -> SenseGateEvidenceV0 {
        SenseGateEvidenceV0 {
            target: "selection-control target".to_string(),
            adapter: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            backend: format!("{:?}", info.backend),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            shader_digest: "selection-control shader".to_string(),
            build_identity: "selection-control build".to_string(),
            toolchain_identity: "selection-control toolchain".to_string(),
            fixture_digest: "selection-control fixture".to_string(),
            tick_count: 1,
            evidence_time_unix_ms: 1,
            evidence_digest: "selection-control evidence".to_string(),
            determinism: SenseDeterminism::Exact,
            max_sensor_delta: 0.0,
        }
    }

    fn assert_auto_cpu_sense_selection(config: &ResolvedSenseConfig, allow_approximate: bool) {
        assert_eq!(config.policy.backend, SenseBackendId::Cpu);
        assert_eq!(config.policy.determinism, SenseDeterminism::Exact);
        assert_eq!(config.policy.source, "auto");
        assert!(config.policy.certified_exact);
        assert_eq!(config.policy.allow_approximate, allow_approximate);
        assert!(config.policy.gate_evidence.is_none());
        assert!(config.provider.is_none());
    }

    #[test]
    fn sense_parity_report_is_an_explicit_immutable_startup_input() {
        let directory = tempdir().unwrap();
        let report_path = directory.path().join("retained.json");
        let mut payload: serde_json::Value =
            serde_json::from_str(include_str!("../../../ci/fixtures/sense_lane_parity.json"))
                .unwrap();
        // The historical software report predates this required observation field.
        // This constructed diagnostic exercises input loading, not certification.
        payload["sensor_values_compared"] = serde_json::json!(0);
        let expected: SenseLaneParityReport = serde_json::from_value(payload).unwrap();
        expected.save_to_file(&report_path).unwrap();
        let cli = AppCli::try_parse_from([
            "scriptbots-app",
            "--sense-backend",
            "auto",
            "--sense-parity-report",
            report_path.to_str().unwrap(),
        ])
        .unwrap();
        let retained = load_sense_parity_report(&cli).unwrap().unwrap();
        assert_eq!(retained, expected);
        fs::write(&report_path, b"changed after startup input load").unwrap();
        assert_eq!(
            retained, expected,
            "probe and initialized device share one retained value"
        );
        assert!(
            retained
                .certified_evidence_for_adapter(&selection_control_adapter())
                .is_none()
        );
        assert!(
            load_sense_parity_report(&cli).is_err(),
            "a later load must observe the malformed file"
        );

        let cpu = AppCli::try_parse_from([
            "scriptbots-app",
            "--sense-backend",
            "cpu",
            "--sense-parity-report",
            report_path.to_str().unwrap(),
        ])
        .unwrap();
        let error = load_sense_parity_report(&cpu).unwrap_err().to_string();
        assert!(error.contains("requires --sense-backend gpu or auto"));
    }

    #[test]
    fn sense_parity_report_missing_or_malformed_refuses_before_adapter_selection() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("report.json");
        for contents in [None, Some("not a parity report")] {
            if let Some(contents) = contents {
                fs::write(&path, contents).unwrap();
            }
            for backend in ["gpu", "auto"] {
                let cli = AppCli::try_parse_from([
                    "scriptbots-app",
                    "--sense-backend",
                    backend,
                    "--allow-approximate-sense",
                    "--sense-parity-report",
                    path.to_str().unwrap(),
                ])
                .unwrap();
                let error = match resolve_sense_config(&cli) {
                    Ok(_) => panic!("invalid explicit report must refuse before adapter selection"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    error.contains("cannot load --sense-parity-report"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn auto_sense_selection_retains_the_initialized_adapters_certification() {
        for changed_adapter in [false, true] {
            let probe = selection_control_adapter();
            let mut actual = probe.clone();
            if changed_adapter {
                actual.name = "different certified selection-control adapter".to_string();
                actual.device += 1;
            }
            let mut actual_evidence = selection_control_evidence(&actual);
            actual_evidence.evidence_digest = "initialized selection-control evidence".to_string();
            let mut certified = Vec::new();
            let config = resolve_auto_sense_config(
                false,
                Some(probe.clone()),
                || Ok((SelectionControlSenseProvider, actual.clone())),
                |info| {
                    certified.push(info.clone());
                    Some(if certified.len() == 1 {
                        selection_control_evidence(info)
                    } else {
                        actual_evidence.clone()
                    })
                },
            );
            assert_eq!(certified, vec![probe, actual.clone()]);
            assert_eq!(config.policy.backend, SenseBackendId::Gpu);
            assert_eq!(config.policy.determinism, SenseDeterminism::Exact);
            assert!(config.policy.certified_exact);
            assert_eq!(config.policy.gate_evidence, Some(actual_evidence));
            assert!(config.policy.reason.contains(&actual.name));
            assert!(config.provider.is_some());
        }
    }

    #[test]
    fn auto_sense_selection_refuses_an_uncertified_initialized_adapter() {
        let probe = selection_control_adapter();
        let mut other_device = probe.clone();
        other_device.name = "uncertified selection-control adapter".to_string();
        other_device.device += 1;
        let mut other_driver = probe.clone();
        other_driver.driver_info = "unqualified selection-control driver".to_string();
        let mut software = probe.clone();
        software.device_type = wgpu::DeviceType::Cpu;
        for actual in [other_device, other_driver, software] {
            for allow_approximate in [false, true] {
                let mut certified = Vec::new();
                let config = resolve_auto_sense_config(
                    allow_approximate,
                    Some(probe.clone()),
                    || Ok((SelectionControlSenseProvider, actual.clone())),
                    |info| {
                        certified.push(info.clone());
                        (info == &probe).then(|| selection_control_evidence(info))
                    },
                );
                assert_eq!(certified, vec![probe.clone(), actual.clone()]);
                assert_auto_cpu_sense_selection(&config, allow_approximate);
                assert!(config.policy.reason.contains("initialized GPU adapter"));
                assert!(config.policy.reason.contains(&actual.name));
            }
        }
    }

    #[test]
    fn auto_sense_selection_does_not_initialize_an_absent_or_uncertified_probe() {
        for probe in [None, Some(selection_control_adapter())] {
            let mut certification_calls = 0;
            let expected_calls = usize::from(probe.is_some());
            let config = resolve_auto_sense_config::<SelectionControlSenseProvider>(
                true,
                probe,
                || panic!("uncertified probes must not initialize a GPU provider"),
                |_| {
                    certification_calls += 1;
                    None
                },
            );
            assert_eq!(certification_calls, expected_calls);
            assert_auto_cpu_sense_selection(&config, true);
        }
    }

    #[test]
    fn auto_sense_selection_falls_back_when_initialization_fails() {
        let mut certified = Vec::new();
        let probe = selection_control_adapter();
        let config = resolve_auto_sense_config::<SelectionControlSenseProvider>(
            false,
            Some(probe.clone()),
            || Err(scriptbots_world_gfx::sense_wgsl::GpuSenseError::NoAdapter),
            |info| {
                certified.push(info.clone());
                Some(selection_control_evidence(info))
            },
        );
        assert_eq!(certified, vec![probe]);
        assert_auto_cpu_sense_selection(&config, false);
        assert!(config.policy.reason.contains("GPU initialization failed"));
    }

    #[test]
    fn production_regions_close_real_services_and_persist_a_partial_tail() -> Result<()> {
        for launch_control in [false, true] {
            let directory = tempdir()?;
            let database = directory.path().join("regions.sqlite");
            let path = database.to_str().expect("temporary UTF-8 path");
            let pipeline = StoragePipeline::create_unattributed_file(path)?;
            let (mut world, mut persistence) = WorldState::with_persistence(
                ScriptBotsConfig {
                    world_width: 64,
                    world_height: 64,
                    food_cell_size: 16,
                    rng_seed: Some(0x513c),
                    persistence_interval: 5,
                    closed: true,
                    ..ScriptBotsConfig::default()
                },
                Box::new(pipeline.sink()),
            )?;
            for _ in 0..3 {
                persistence.step(&mut world)?;
            }
            assert_eq!(world.tick().0, 3);
            assert_eq!(pipeline.flush_and_wait()?.committed_tick, None);
            let session = HostSessionId::new(0x513c);
            let journal = pipeline.journal_port(session, Default::default())?;
            let host = HostThread::spawn(
                session,
                world,
                persistence,
                Box::new(journal),
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
                ChannelHostOptions::default(),
            )?;
            let control = if launch_control {
                let (runtime, submit) = scriptbots_app::ControlRuntime::launch(
                    host.port(),
                    ControlServerConfig {
                        rest_address: "127.0.0.1:0".parse()?,
                        mcp_transport: scriptbots_app::McpTransportConfig::Disabled,
                        ..ControlServerConfig::default()
                    },
                )?;
                drop(submit);
                Some(runtime)
            } else {
                None
            };
            let operation_result = if launch_control {
                // Fail after launch, before cleanup starts.
                Err(fs::read(directory.path().join("missing-input"))
                    .expect_err("missing input is a real operation error")
                    .into())
            } else {
                Ok(())
            };
            let teardown = close_runtime_regions(control, host, pipeline, None);
            assert_eq!(
                teardown
                    .outcomes
                    .iter()
                    .map(|item| item.name)
                    .collect::<Vec<_>>(),
                ["control-server", "simulation-host", "storage-pipeline"]
            );
            assert!(
                teardown
                    .outcomes
                    .iter()
                    .all(|item| matches!(item.outcome, Outcome::Ok(_)))
            );
            assert_eq!(
                teardown
                    .sense_summary
                    .as_ref()
                    .expect("owner observations")
                    .tick,
                3
            );
            if launch_control {
                // An ordinary operation failure after launch still drains all
                // services, and its actual io::Error survives successful cleanup.
                let error = teardown
                    .finish(operation_result)
                    .expect_err("cleanup cannot erase the operation failure");
                assert_eq!(
                    error
                        .downcast_ref::<io::Error>()
                        .expect("typed operation error")
                        .kind(),
                    io::ErrorKind::NotFound
                );
            } else {
                teardown.finish(operation_result)?;
            }
            let reader = StorageReader::open(path)?;
            assert_eq!(reader.max_tick()?, Some(3));
            let watermarks = reader.persistence_watermarks()?;
            assert!(watermarks.admitted.is_some());
            assert_eq!(watermarks.admitted, watermarks.applied);
            assert_eq!(watermarks.applied, watermarks.durable);
            reader.close()?;
        }
        Ok(())
    }

    #[test]
    fn production_shutdown_keeps_staged_interventions_without_advancing_science() -> Result<()> {
        use scriptbots_core::interventions::{InterventionCommand, InterventionSurface};
        use scriptbots_core::{Intervention, Region};
        use scriptbots_runtime::{ApplicationState, CommandEnvelope, CommandId, HostCommand};
        use std::time::Duration;

        for (durable, explicit_stop) in [(false, true), (true, false)] {
            let directory = tempdir()?;
            let database = directory.path().join("staged.sqlite");
            let path = database.to_str().expect("temporary UTF-8 path");
            let pipeline = if durable {
                StoragePipeline::create_unattributed_file(path)?
            } else {
                StoragePipeline::unattributed_memory()?
            };
            let (world, persistence) = WorldState::with_persistence(
                ScriptBotsConfig {
                    world_width: 64,
                    world_height: 64,
                    food_cell_size: 16,
                    rng_seed: Some(0x513c),
                    ..ScriptBotsConfig::default()
                },
                Box::new(pipeline.sink()),
            )?;
            let session = HostSessionId::new(0x513c);
            let journal = pipeline.journal_port(session, Default::default())?;
            let host = HostThread::spawn(
                session,
                world,
                persistence,
                Box::new(journal),
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
                ChannelHostOptions::default(),
            )?;
            let mut port = host.port();
            let intervention = InterventionCommand::new(
                Intervention::Drought {
                    region: Region::All,
                    ticks: 5,
                    growth_scale: 0.125,
                },
                InterventionSurface::Script,
                "shutdown-regression",
            );
            let staged = CommandId::new(1);
            port.submit(CommandEnvelope::new(
                staged,
                HostCommand::Intervention(Box::new(intervention)),
            ))?;
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let status = port.command_status(staged)?.expect("staging receipt");
                match status.application() {
                    ApplicationState::Applied(boundary) => {
                        assert_eq!(boundary.tick.0, 0);
                        break;
                    }
                    ApplicationState::Admitted => {
                        assert!(Instant::now() < deadline, "intervention did not stage");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    terminal => panic!("intervention failed to stage: {terminal:?}"),
                }
            }
            let before = port.snapshot_hub().latest();
            assert!(before.applied_interventions.is_empty());
            if explicit_stop {
                port.submit(CommandEnvelope::new(
                    CommandId::new(2),
                    HostCommand::Shutdown,
                ))?;
            }
            drop(port);
            let teardown = close_runtime_regions(None, host, pipeline, None);
            assert_eq!(
                teardown
                    .sense_summary
                    .expect("final owner observation")
                    .tick,
                0
            );
            teardown.finish(Ok(()))?;
            if durable {
                let reader = StorageReader::open(path)?;
                let command = reader.command_journal_record(session, staged)?;
                assert_eq!(command.terminal_boundary.tick.0, 0);
                assert!(command.scientific_event_sequence.is_none());
                reader.close()?;
            }
        }
        Ok(())
    }

    #[test]
    fn production_regions_retain_typed_host_fault_and_still_acknowledge_storage() -> Result<()> {
        for storage_already_closed in [false, true] {
            let mut pipeline = StoragePipeline::unattributed_memory()?;
            let journal = pipeline.journal_port(HostSessionId::new(0x513c), Default::default())?;
            pipeline.shutdown()?;
            let fixture = ServerLoopFixture::with_journal(Box::new(journal), false)?;
            // Isolate the teardown failure domains with real workers. The coupled
            // world/file partial tail is exercised by the preceding test. This case
            // checks both a fresh worker acknowledgement and a second-shutdown error.
            let pipeline = if storage_already_closed {
                pipeline
            } else {
                StoragePipeline::unattributed_memory()?
            };
            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            while fixture
                .port
                .snapshot_hub()
                .latest()
                .health
                .fault()
                .is_none()
            {
                assert!(
                    Instant::now() < deadline,
                    "closed journal did not fault the owner"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let ServerLoopFixture {
                host,
                port,
                runtime,
                submit,
            } = fixture;
            drop(port);
            drop(submit);
            let teardown = close_runtime_regions(Some(runtime), host, pipeline, None);
            assert!(matches!(teardown.outcomes[0].outcome, Outcome::Ok(_)));
            assert!(matches!(teardown.outcomes[1].outcome, Outcome::Err(_)));
            assert_eq!(
                matches!(teardown.outcomes[2].outcome, Outcome::Err(_)),
                storage_already_closed,
                "storage must report its own result: {:?}",
                teardown.outcomes[2]
            );
            if !storage_already_closed {
                assert!(matches!(teardown.outcomes[2].outcome, Outcome::Ok(_)));
            }
            assert_eq!(
                teardown
                    .sense_summary
                    .as_ref()
                    .expect("fault observations")
                    .tick,
                1
            );
            let error = teardown
                .finish(Ok(()))
                .expect_err("host fault must survive region reporting");
            if storage_already_closed {
                assert!(format!("{error:#}").contains("already been shut down"));
            }
            let fault = error
                .downcast_ref::<HostThreadFaultError>()
                .expect("original typed host fault");
            assert!(format!("{:?}", fault.fault).contains("journal_closed"));
            assert_eq!(fault.receipt.snapshot.world.tick, 1);
            assert!(matches!(
                fault.receipt.final_digest,
                Err(scriptbots_core::CharacterizationError::NonContinuable { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn region_cancellation_error_reports_the_actual_reason_without_inventing_exhaustion() {
        for kind in [
            asupersync::types::CancelKind::User,
            asupersync::types::CancelKind::PollQuota,
        ] {
            let mut root = AppRoot::new();
            root.register(ServiceRegion::new("control", Budget::new(), move |_| {
                Outcome::Cancelled(asupersync::types::CancelReason::new(kind))
            }));
            let error = region_result(&root.close(), "control")
                .expect_err("cancellation must remain an error");
            let message = error.to_string();
            assert!(message.contains("control"));
            assert!(message.contains(&format!("{kind:?}")));
            assert!(!message.contains("exhausted"));
        }
    }

    #[test]
    fn host_binding_guard_precedes_startup_and_successful_steps_publish_actual_status() {
        for wrong_binding in [false, true] {
            let config = ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(0x513C),
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            };
            let (mut world, session) = WorldState::with_persistence(
                config.clone(),
                Box::new(scriptbots_core::NullPersistence),
            )
            .expect("real one-shot persistence session");
            if wrong_binding {
                world = WorldState::new(config).expect("distinct world binding");
            }
            let result = HostThread::spawn(
                HostSessionId::new(0x513c),
                world,
                session,
                Box::new(scriptbots_runtime::VolatileJournal::default()),
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
                ChannelHostOptions::default(),
            );
            if wrong_binding {
                let error = result
                    .err()
                    .expect("foreign session must fail before publishing a port");
                assert!(format!("{error:#}").contains("different world"));
                continue;
            }
            let host = result.expect("matching binding starts");
            let handle = scriptbots_app::control::ControlHandle::new(host.port());
            assert_eq!(handle.status().expect("initial publication").tick, 0);
            let admitted = handle.step().expect("real step admission");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let receipt = handle
                    .command_status(&admitted.command_id)
                    .expect("status access")
                    .expect("known step");
                if receipt.application_state != "admitted" {
                    assert_eq!(receipt.application_state, "applied");
                    break;
                }
                assert!(std::time::Instant::now() < deadline, "step did not resolve");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let status = handle.status().expect("owner publication");
            assert_eq!(status.tick, 1);
            assert_eq!(status.agent_count, 0);
            assert!(status.is_closed);
            assert_eq!(status.config_revision, 0);
            drop(handle);
            assert_eq!(host.join().expect("owner finalized").snapshot.world.tick, 1);
        }
    }

    struct ServerLoopFixture {
        host: HostThread,
        port: scriptbots_runtime::channel::ChannelHostPort,
        runtime: scriptbots_app::servers::ControlRuntime,
        submit: scriptbots_app::CommandSubmit,
    }

    impl ServerLoopFixture {
        fn new() -> Result<Self> {
            Self::with_journal(
                Box::new(scriptbots_runtime::VolatileJournal::default()),
                true,
            )
        }

        fn with_journal(
            journal: Box<dyn scriptbots_runtime::JournalPort + Send>,
            paused: bool,
        ) -> Result<Self> {
            let config = ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(0x513C),
                // Every completed step stages a real persistence batch, so a
                // closed journal also exercises the digest's pending-batch guard.
                persistence_interval: 1,
                closed: true,
                ..ScriptBotsConfig::default()
            };
            let (world, session) = WorldState::with_persistence(config, Box::new(NullPersistence))?;
            let host = HostThread::spawn(
                HostSessionId::new(0x513c),
                world,
                session,
                journal,
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
                ChannelHostOptions::default(),
            )?;
            let port = host.port();
            let (runtime, submit) = scriptbots_app::servers::ControlRuntime::launch(
                port.clone(),
                ControlServerConfig {
                    rest_enabled: false,
                    mcp_transport: scriptbots_app::servers::McpTransportConfig::Disabled,
                    ..ControlServerConfig::default()
                },
            )?;
            Ok(Self {
                host,
                port,
                runtime,
                submit,
            })
        }

        fn context(&self) -> RendererContext<'_> {
            RendererContext {
                host: self.port.clone(),
                analytics: SharedAnalytics::empty(),
                control_runtime: &self.runtime,
                command_submit: Arc::clone(&self.submit),
                scenario: Arc::new(ScenarioIdentityV0::caller_seeded("server-error-test")),
            }
        }

        fn finish(self) -> Result<scriptbots_app::host_thread::HostThreadReceipt> {
            let Self {
                host,
                port,
                runtime,
                submit,
            } = self;
            runtime.shutdown()?;
            drop(submit);
            drop(port);
            host.join()
        }
    }

    #[test]
    fn server_loop_and_owner_join_report_a_real_closed_storage_journal() -> Result<()> {
        let mut pipeline = StoragePipeline::unattributed_memory()?;
        let journal = pipeline.journal_port(HostSessionId::new(0x513c), Default::default())?;
        pipeline.shutdown()?;
        // The actual storage gate is closed. Automatic science reaches the real
        // journal admission path, without a fabricated renderer or step error.
        let fixture = ServerLoopFixture::with_journal(Box::new(journal), false)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while fixture
            .port
            .snapshot_hub()
            .latest()
            .health
            .fault()
            .is_none()
        {
            assert!(
                std::time::Instant::now() < deadline,
                "closed journal did not fault the owner"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let snapshot = fixture.port.snapshot_hub().latest();
        assert_eq!(snapshot.world.tick, 1);
        let result = ServerRenderer.run(fixture.context());
        let error = result.expect_err("the server must expose the observed owner fault");
        assert!(format!("{error:#}").contains("journal_closed"));
        let join_result = fixture.finish();
        let summary = SenseRunSummary::from_host_result(&join_result)
            .expect("a faulted owner must retain its final numeric observations");
        let join_error = join_result.expect_err("owner join must retain the fault");
        assert!(format!("{join_error:#}").contains("journal_closed"));
        let failure = join_error
            .downcast_ref::<HostThreadFaultError>()
            .expect("owner fault and receipt must survive the join boundary");
        assert_eq!(Some(&failure.fault), snapshot.health.fault());
        assert_eq!(*failure.receipt.snapshot, *snapshot);
        assert_eq!(
            failure.receipt.run.outcome,
            scriptbots_runtime::channel::ChannelRunOutcome::Faulted
        );
        assert!(failure.receipt.run.drives > 0);
        assert!(matches!(
            &failure.receipt.final_digest,
            Err(scriptbots_core::CharacterizationError::NonContinuable {
                blocker: scriptbots_core::WorldContinuationBlocker::RetainedPersistenceBatch,
            })
        ));
        assert_eq!(summary.tick, snapshot.world.tick);
        assert_eq!(
            summary.saturations_total,
            failure.receipt.sense_saturations_total
        );
        Ok(())
    }

    #[test]
    fn server_loop_returns_after_ordered_host_shutdown_without_an_extra_tick() -> Result<()> {
        let fixture = ServerLoopFixture::new()?;
        let mut port = fixture.port.clone();
        port.submit(scriptbots_runtime::CommandEnvelope::new(
            scriptbots_runtime::CommandId::new(1),
            scriptbots_runtime::HostCommand::Step,
        ))?;
        port.submit(scriptbots_runtime::CommandEnvelope::new(
            scriptbots_runtime::CommandId::new(2),
            scriptbots_runtime::HostCommand::Shutdown,
        ))?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while port.snapshot_hub().latest().lifecycle != scriptbots_runtime::HostLifecycle::Stopped {
            assert!(
                std::time::Instant::now() < deadline,
                "ordered shutdown did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ServerRenderer.run(fixture.context())?;
        assert_eq!(port.snapshot_hub().latest().world.tick, 1);
        drop(port);
        let join_result = fixture.finish();
        let summary = SenseRunSummary::from_host_result(&join_result)
            .expect("an orderly owner must retain its numeric observations");
        let receipt = join_result?;
        assert_eq!(receipt.snapshot.world.tick, 1);
        assert_eq!(receipt.final_digest?.tick.0, receipt.snapshot.world.tick);
        assert_eq!(summary.tick, 1);
        assert_eq!(summary.saturations_total, receipt.sense_saturations_total);
        Ok(())
    }

    #[test]
    fn server_loop_returns_control_health_failure_before_stepping() -> Result<()> {
        let fixture = ServerLoopFixture::new()?;
        // This controls the health callback boundary. It does not claim to crash a live
        // REST/MCP service; servers.rs separately tests the actual runtime watch channel.
        let error = ServerRenderer::run_with_health(fixture.context(), || {
            Err("observed control worker failure".to_owned())
        })
        .expect_err("failed health must fail the run");
        assert_eq!(
            error.root_cause().to_string(),
            "observed control worker failure"
        );
        assert_eq!(fixture.port.snapshot_hub().latest().world.tick, 0);
        assert_eq!(fixture.finish()?.snapshot.world.tick, 0);
        Ok(())
    }

    /// bd-2z0.14.3.4: the semantic projection path must not touch the GPU.
    ///
    /// `--dump-semantic-png` is the CPU reference raster. It used to call
    /// `probe_gpu_capability()` to log a capability report, so a command
    /// documented as CPU-only built a wgpu instance and enumerated adapters —
    /// describing hardware it never uses, and charging that cost on headless
    /// hosts for a raster that cannot use one.
    ///
    /// This inspects the source because the alternative is asserting on a real
    /// adapter enumeration, which is exactly the side effect under test. The
    /// scan is scoped to the owner bootstrap's semantic capture block so an unrelated probe
    /// elsewhere in `main.rs` — `--dump-scene-png` legitimately needs one —
    /// cannot trip or mask it.
    #[test]
    fn semantic_projection_path_never_probes_the_gpu() {
        // Exclude the tests themselves: a stale branch marker must fail, never
        // accidentally match this guard's own string literal.
        let source = include_str!("main.rs")
            .split_once("\n#[cfg(test)]\nmod tests")
            .expect("production source before unit tests")
            .0;
        let after = source
            .split_once("if let Some((path, (width, height))) = semantic_capture {")
            .expect("semantic png branch")
            .1;
        // The read-only completion observer ends here. GPU scene capture is a
        // separate post-bootstrap branch and cannot enter this source window.
        let block = after
            .split_once("\n            Ok(())")
            .expect("semantic capture ends with the completion observer")
            .0;
        // Comments are stripped before scanning. The block deliberately explains
        // in prose why it does NOT probe, and naming the function there must not
        // read as calling it — a guard that cannot tell a call from a comment
        // about a call fails on the very code it is meant to bless.
        let code: String = block
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let is_cpu_only = |body: &str| {
            body.contains("render_bevy_png")
                && !body.contains("probe_gpu_capability")
                && !body.contains("run_scene_capture_cli")
        };
        assert!(
            is_cpu_only(&code),
            "the CPU-only semantic projection path must not probe the GPU; \
             --dump-scene-png owns real GPU captures"
        );
        assert!(
            !is_cpu_only(&format!("{code}\nprobe_gpu_capability();")),
            "the source guard must reject a GPU probe added to the semantic arm"
        );
        assert!(
            !is_cpu_only(&format!("{code}\nrun_scene_capture_cli(path);")),
            "the source guard must reject indirect GPU capture too"
        );
    }

    /// Exercise the shipped startup function, not a protocol-only fixture.
    #[test]
    fn install_brains_seeds_only_versioned_protocol_families() {
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(11),
            ..ScriptBotsConfig::default()
        })
        .expect("world");

        let installed = install_brains(&mut world, BrainPreset::Mixed).expect("brains install");

        let expected = [
            (MlpBrain::KIND.as_str(), "mlp-baseline"),
            (DwraonBrain::KIND.as_str(), "dwraon-baseline"),
            (AssemblyBrain::KIND.as_str(), "assembly"),
        ];
        assert_eq!(
            installed.population.len(),
            expected.len() + usize::from(cfg!(feature = "brain-ft")),
            "mixed startup must admit every compiled, implemented protocol family"
        );

        let registry = world.brain_registry();
        for (key, (expected_kind, expected_family_id)) in installed.population.iter().zip(expected)
        {
            assert_eq!(registry.kind(*key), Some(expected_kind));
            assert!(
                registry.is_protocol_family(*key),
                "founding family `{expected_kind}` must be backed by the versioned protocol"
            );
            let family = registry
                .family(*key)
                .expect("a protocol registry key must expose its family adapter");
            assert_eq!(family.family_id().as_str(), expected_family_id);
        }
        #[cfg(feature = "brain-ft")]
        {
            let ft_key = installed.population[expected.len()];
            assert_eq!(registry.kind(ft_key), Some(FT_BRAIN_KIND));
            assert!(registry.is_protocol_family(ft_key));
            assert!(registry.family(ft_key).is_some());
        }

        for (label, key) in &installed.withheld {
            assert!(
                !registry.is_protocol_family(*key),
                "withheld legacy family `{label}` must not masquerade as a protocol family"
            );
            assert!(registry.family(*key).is_none());
        }

        assert!(
            registry
                .descriptors()
                .iter()
                .all(|(_, kind)| !kind.contains("placeholder")),
            "`ml.placeholder` has no protocol codec and must not be registered at startup"
        );
    }

    #[test]
    fn single_family_presets_register_only_the_requested_protocol_family() {
        for (preset, expected_kind, expected_family_id) in [
            (BrainPreset::Mlp, MlpBrain::KIND.as_str(), "mlp-baseline"),
            (
                BrainPreset::Dwraon,
                DwraonBrain::KIND.as_str(),
                "dwraon-baseline",
            ),
            (
                BrainPreset::Assembly,
                AssemblyBrain::KIND.as_str(),
                "assembly",
            ),
        ] {
            let mut world = WorldState::new(ScriptBotsConfig::default()).expect("world");
            let installed =
                install_brains(&mut world, preset).expect("single-family brain install");

            assert_eq!(installed.registered(), 1);
            assert_eq!(installed.population.len(), 1);
            assert!(installed.withheld.is_empty());
            let key = installed.population[0];
            assert_eq!(
                world.brain_registry().descriptors(),
                vec![(key, expected_kind.to_owned())]
            );
            assert_eq!(
                world
                    .brain_registry()
                    .family(key)
                    .expect("single-family preset must register a protocol adapter")
                    .family_id()
                    .as_str(),
                expected_family_id
            );
        }
    }

    #[cfg(feature = "brain-ft")]
    #[test]
    fn ft_preset_registers_only_frankentorch() {
        let mut world = WorldState::new(ScriptBotsConfig::default()).expect("world");
        let installed =
            install_brains(&mut world, BrainPreset::Ft).expect("Frankentorch brain install");

        assert_eq!(installed.registered(), 1);
        assert_eq!(installed.population.len(), 1);
        assert!(installed.withheld.is_empty());
        let key = installed.population[0];
        assert_eq!(
            world.brain_registry().descriptors(),
            vec![(key, FT_BRAIN_KIND.to_owned())]
        );
        assert!(world.brain_registry().is_protocol_family(key));
    }

    #[cfg(feature = "brain-ft")]
    #[test]
    fn ft_headless_run_exposes_a_complete_world_digest() {
        let run = run_headless_simulation(
            &ScriptBotsConfig {
                rng_seed: Some(424_242),
                persistence_interval: 1,
                population_minimum: 0,
                population_spawn_interval: 0,
                reproduction_attempt_chance: 0.0,
                ..ScriptBotsConfig::default()
            },
            2,
            BrainPreset::Ft,
            FounderRecipe::CornerGrid,
            &[],
            &ReplayMirror::default(),
        )
        .expect("headless Ft run");

        run.final_digest
            .validate_contract()
            .expect("complete Ft world digest contract");
        assert!(run.final_digest.evaluator_state_covered);
        assert!(run.final_digest.uncovered_families.is_empty());
    }

    #[cfg(not(feature = "brain-ft"))]
    #[test]
    fn ft_preset_without_feature_fails_before_registering_any_family() {
        let mut world = WorldState::new(ScriptBotsConfig::default()).expect("world");
        let error = install_brains(&mut world, BrainPreset::Ft)
            .expect_err("uncompiled Frankentorch preset must fail");

        assert!(
            error.to_string().contains("requires") && error.to_string().contains("brain-ft"),
            "feature refusal must name the required app feature: {error:#}"
        );
        assert!(world.brain_registry().descriptors().is_empty());
    }

    #[test]
    fn seeded_birth_records_capture_the_post_bind_brain_identity() {
        struct BirthCapture {
            batches: Arc<Mutex<Vec<scriptbots_core::PersistenceBatch>>>,
        }

        impl WorldPersistence for BirthCapture {
            fn on_tick(
                &mut self,
                payload: &scriptbots_core::PersistenceBatch,
            ) -> std::result::Result<(), scriptbots_core::PersistenceAdmissionError> {
                self.batches
                    .lock()
                    .expect("birth capture lock")
                    .push(payload.clone());
                Ok(())
            }
        }

        let batches = Arc::new(Mutex::new(Vec::new()));
        let (mut world, mut persistence) = WorldState::with_persistence(
            ScriptBotsConfig {
                persistence_interval: 1,
                population_minimum: 0,
                population_spawn_interval: 0,
                reproduction_attempt_chance: 0.0,
                rng_seed: Some(0x5EED_B17A),
                ..ScriptBotsConfig::default()
            },
            Box::new(BirthCapture {
                batches: Arc::clone(&batches),
            }),
        )
        .expect("world");
        let installed =
            install_brains(&mut world, BrainPreset::Mixed).expect("install seed brains");
        seed_agents(&mut world, &installed.population, FounderRecipe::CornerGrid)
            .expect("seed founding population");

        persistence
            .step(&mut world)
            .expect("persist seeded lifecycle records");

        let batches = batches.lock().expect("birth capture lock");
        let batch = batches.last().expect("first persistence cadence batch");
        assert_eq!(batch.births.len(), 16, "every founder must be recorded");
        for (index, birth) in batch.births.iter().enumerate() {
            let expected_key = installed.population[index % installed.population.len()];
            let expected_kind = world
                .brain_registry()
                .kind(expected_key)
                .expect("seed brain remains registered");
            assert_eq!(birth.origin, BirthOrigin::Seeded);
            assert_eq!(birth.brain_key, Some(expected_key));
            assert_eq!(birth.brain_kind.as_deref(), Some(expected_kind));
            assert_eq!((birth.parent_a, birth.parent_b), (None, None));
        }
    }

    fn default_cli() -> AppCli {
        AppCli::parse_from(["scriptbots-app"])
    }

    #[test]
    fn archipelago_check_barriers_land_on_the_requested_tick_and_migration_cadence() {
        for ticks in (1..=1_000).chain([10_000, 10_001, u64::MAX]) {
            let horizon = std::num::NonZeroU64::new(ticks).unwrap();
            for migration in [1, (ticks / 4).max(1), 3, 11, ticks] {
                let barrier = archipelago_check_barrier(horizon, migration);
                assert_eq!(ticks % barrier, 0);
                assert_eq!(migration % barrier, 0);
            }
        }
    }

    #[test]
    fn archipelago_migration_comparison_distinguishes_organisms_scores_and_census() {
        use scriptbots_core::{AgentUid, Tick, rng_domains::OrganismId};
        use scriptbots_runtime::archipelago::{AppliedMigration, IslandId, MigrationBarrierReport};
        use scriptbots_runtime::migrator::EmigrantSelectionRule;

        let from = OrganismId::new(IslandId(0), AgentUid(12));
        let to = OrganismId::new(IslandId(1), AgentUid(19));
        let rule = EmigrantSelectionRule::Fittest;
        let baseline = [MigrationBarrierReport {
            barrier_tick: Tick(3),
            rule,
            moves: vec![AppliedMigration {
                from,
                to,
                rule,
                rank: 0,
                key_value: 0.0,
            }],
            pop_before: [(from.island, 1), (to.island, 0)].into(),
            pop_after: [(from.island, 0), (to.island, 1)].into(),
            census_before: [from].into(),
            census_after: [to].into(),
        }];
        assert!(compare_archipelago_migrations(&baseline, &baseline, "same").is_ok());

        let mut candidate = baseline.clone();
        candidate[0].moves[0].from.uid = AgentUid(13);
        assert!(compare_archipelago_migrations(&baseline, &candidate, "organism").is_err());

        let mut candidate = baseline.clone();
        candidate[0].moves[0].key_value = -0.0;
        assert!(compare_archipelago_migrations(&baseline, &candidate, "score").is_err());

        let mut candidate = baseline.clone();
        candidate[0].census_after.clear();
        assert!(compare_archipelago_migrations(&baseline, &candidate, "census").is_err());
    }

    #[test]
    fn reel_cli_pairs_interval_bounds_and_preserves_highlight_mode() {
        let parse = |extra: &[&str]| {
            AppCli::try_parse_from(
                ["scriptbots-app", "reel", "--db", "runs.sqlite"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        assert!(parse(&["--top", "3"]).is_ok());
        assert!(parse(&["--from", "10"]).is_err());
        assert!(parse(&["--to", "15"]).is_err());
        assert!(parse(&["--from", "10", "--to", "15", "--top", "3"]).is_err());
        let run = RunId::new(29);
        let cli = parse(&["--run-id", &run.to_string(), "--from", "10", "--to", "15"]).unwrap();
        let Some(AppSubcommand::Reel(args)) = cli.subcommand else {
            panic!("expected reel subcommand");
        };
        assert_eq!((args.run_id, args.from, args.to), (Some(run), Some(10), Some(15)));
    }

    #[test]
    fn portable_replay_cli_requires_one_source_and_an_absolute_target() {
        let parse = |extra: &[&str]| {
            AppCli::try_parse_from(["scriptbots-app", "replay"].into_iter().chain(extra.iter().copied()))
        };
        let cli = parse(&["--package", "meadow.sbreplay", "--target-tick", "18446744073709551615"]).unwrap();
        let Some(AppSubcommand::Replay(args)) = cli.subcommand else {
            panic!("expected replay subcommand");
        };
        assert_eq!(args.target_tick, Some(u64::MAX));
        assert!(parse(&["--package", "meadow.sbreplay"]).is_err());
        assert!(parse(&["--target-tick", "12"]).is_err());
        for option in ["--journal", "--script", "--seed", "--ticks"] {
            assert!(parse(&["--package", "meadow.sbreplay", "--target-tick", "12", option, "1"]).is_err());
        }
    }

    #[test]
    fn branch_study_cli_requires_a_plan_and_output_or_the_example_mode() {
        let example = AppCli::try_parse_from(["scriptbots-app", "branch-study", "--example"])
            .expect("example mode");
        assert!(matches!(
            example.subcommand,
            Some(AppSubcommand::BranchStudy(BranchStudyArgs {
                example: true,
                plan: None,
                out: None,
                seeds: None,
            }))
        ));
        let run = AppCli::try_parse_from([
            "scriptbots-app",
            "branch-study",
            "--plan",
            "plan.json",
            "--out",
            "study-output",
        ])
        .expect("planned study");
        assert!(matches!(
            run.subcommand,
            Some(AppSubcommand::BranchStudy(BranchStudyArgs {
                example: false,
                plan: Some(_),
                out: Some(_),
                seeds: None,
            }))
        ));
        for arguments in [
            vec!["scriptbots-app", "branch-study"],
            vec!["scriptbots-app", "branch-study", "--plan", "plan.json"],
            vec!["scriptbots-app", "branch-study", "--out", "study-output"],
            vec![
                "scriptbots-app",
                "branch-study",
                "--example",
                "--plan",
                "plan.json",
            ],
            vec![
                "scriptbots-app",
                "branch-study",
                "--example",
                "--out",
                "study-output",
            ],
            vec![
                "scriptbots-app",
                "branch-study",
                "--example",
                "--seeds",
                "42",
            ],
        ] {
            assert!(AppCli::try_parse_from(arguments).is_err());
        }
    }

    #[test]
    fn branch_study_cli_parses_explicit_replicate_seeds_without_losing_u64_precision() {
        let run = AppCli::try_parse_from([
            "scriptbots-app",
            "branch-study",
            "--plan",
            "plan.json",
            "--out",
            "study-output",
            "--seeds",
            "42,137,18446744073709551615",
        ])
        .expect("explicit independent seed list");
        let Some(AppSubcommand::BranchStudy(args)) = run.subcommand else {
            panic!("branch study command");
        };
        assert_eq!(args.seeds, Some(vec![42, 137, u64::MAX]));
        for seeds in ["", "42,", "-1", "18446744073709551616"] {
            assert!(
                AppCli::try_parse_from([
                    "scriptbots-app",
                    "branch-study",
                    "--plan",
                    "plan.json",
                    "--out",
                    "study-output",
                    "--seeds",
                    seeds,
                ])
                .is_err()
            );
        }
    }

    #[test]
    #[serial]
    fn brain_preset_cli_defaults_to_mixed_and_parses_ft() {
        with_clean_config_env(|| {
            assert_eq!(default_cli().brain, BrainPreset::Mixed);
            let cli = AppCli::parse_from(["scriptbots-app", "--brain", "ft"]);
            assert_eq!(cli.brain, BrainPreset::Ft);
            let (_, scenario, _) =
                compose_config_with_scenario(&cli).expect("compose FT scenario provenance");
            assert_eq!(
                scenario.population_recipe,
                "seeded-uniform-spread-20-registered-brain-v1;brain=ft"
            );
        });
    }

    #[test]
    #[serial]
    fn finite_run_cli_bounds_and_environment_override_are_explicit() {
        with_clean_config_env(|| {
            assert_eq!(default_cli().run_ticks, None);
            unsafe {
                std::env::set_var("SCRIPTBOTS_RUN_TICKS", "12");
            }
            let from_env = AppCli::parse_from(["scriptbots-app", "--mode", "server"]);
            assert_eq!(from_env.run_ticks, Some(12));
            let from_cli = AppCli::parse_from([
                "scriptbots-app",
                "--mode",
                "server",
                "--run-ticks",
                "37",
                "--bootstrap-ticks",
                "7",
            ]);
            assert_eq!(from_cli.run_ticks, Some(37));
            assert_eq!(from_cli.bootstrap_ticks, Some(7));
            for invalid in ["0", "9223372036854775808"] {
                let error = AppCli::try_parse_from([
                    "scriptbots-app",
                    "--mode",
                    "server",
                    "--run-ticks",
                    invalid,
                ])
                .expect_err("finite run must fit the positive storage tick domain");
                assert!(error.to_string().contains("--run-ticks"));
            }
        });
    }

    #[test]
    #[serial]
    fn startup_defaults_begin_at_tick_zero_and_preserve_explicit_bootstrap() {
        with_env_lock(|| {
            let previous_mode = std::env::var("SCRIPTBOTS_MODE").ok();
            let previous_bootstrap = std::env::var("SCRIPTBOTS_BOOTSTRAP_TICKS").ok();
            unsafe {
                std::env::remove_var("SCRIPTBOTS_MODE");
                std::env::remove_var("SCRIPTBOTS_BOOTSTRAP_TICKS");
            }

            let cli = default_cli();
            assert_eq!(cli.mode, RendererMode::Auto);
            assert_eq!(cli.bootstrap_ticks, None);

            let cli = AppCli::parse_from([
                "scriptbots-app",
                "--mode",
                "terminal",
                "--bootstrap-ticks",
                "37",
            ]);
            assert_eq!(cli.mode, RendererMode::Terminal);
            assert_eq!(cli.bootstrap_ticks, Some(37));

            restore_env("SCRIPTBOTS_MODE", previous_mode);
            restore_env("SCRIPTBOTS_BOOTSTRAP_TICKS", previous_bootstrap);
        });
    }

    #[test]
    fn run_seed_materialization_is_one_time_and_preserves_explicit_values() {
        let mut generated = ScriptBotsConfig::default();
        let (seed, was_generated) = materialize_run_seed(&mut generated);
        assert!(was_generated);
        assert_eq!(generated.rng_seed, Some(seed));

        let (same_seed, was_generated_again) = materialize_run_seed(&mut generated);
        assert!(!was_generated_again);
        assert_eq!(same_seed, seed);

        let mut explicit = ScriptBotsConfig {
            rng_seed: Some(u64::MAX),
            ..ScriptBotsConfig::default()
        };
        assert_eq!(materialize_run_seed(&mut explicit), (u64::MAX, false));
        assert_eq!(explicit.rng_seed, Some(u64::MAX));
    }

    #[test]
    fn run_id_allocator_returns_canonical_nonzero_distinct_ids() {
        let first = allocate_run_id();
        let second = allocate_run_id();

        assert_ne!(first.get(), 0);
        assert_ne!(second.get(), 0);
        assert_ne!(first, second);
        assert_eq!(first.to_string(), format!("{:032x}", first.get()));
        assert_eq!(second.to_string(), format!("{:032x}", second.get()));
    }

    #[test]
    fn run_manifest_records_requested_bootstrap_before_tick_zero() {
        let world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(0xB007_57A4),
            ..ScriptBotsConfig::default()
        })
        .expect("world");
        let identity = RunIdentityV1::new(
            RunId::new(0xB007_57A4),
            1_752_515_200_000,
            None,
            Some(LIVE_RUN_POLICY.to_owned()),
        );
        let thread_policy = resolve_thread_policy(None, None, None, false);

        let mut scenario = ScenarioIdentityV0::caller_seeded("manifest-test");
        scenario.bootstrap_ticks = 37;
        let manifest = build_run_manifest(&world, identity, scenario, thread_policy, Vec::new())
            .expect("manifest");

        assert_eq!(
            world.tick().0,
            0,
            "manifest emission must not advance science"
        );
        assert_eq!(manifest.identity.run_id, RunId::new(0xB007_57A4));
        assert_eq!(manifest.identity.requested_tick_budget, None);
        assert_eq!(
            manifest.identity.live_run_policy.as_deref(),
            Some(LIVE_RUN_POLICY)
        );
        assert_eq!(manifest.scenario.bootstrap_ticks, 37);
        assert!(manifest.bootstrap_evidence.is_none());
        assert_eq!(manifest.schema, scriptbots_app::RUN_MANIFEST_V3_SCHEMA);
        assert_eq!(
            manifest
                .thread_policy
                .as_ref()
                .map(|policy| policy.source.as_str()),
            Some("builtin-default")
        );
    }

    #[test]
    fn explicit_renderer_modes_never_fall_back() {
        let unavailable = RendererAvailability {
            gui: false,
            bevy: false,
        };
        let hostile_auto_environment = RendererEnvironment {
            force_terminal: true,
            force_gui: false,
            graphical_session: false,
        };

        assert_eq!(
            select_renderer_mode(
                RendererMode::Terminal,
                unavailable,
                hostile_auto_environment,
            )
            .expect("terminal is always compiled"),
            RendererMode::Terminal
        );
        let gui_error =
            select_renderer_mode(RendererMode::Gui, unavailable, hostile_auto_environment)
                .expect_err("an explicit unavailable GPUI request must fail");
        assert!(gui_error.to_string().contains("--features gui"));
        let bevy_error =
            select_renderer_mode(RendererMode::Bevy, unavailable, hostile_auto_environment)
                .expect_err("an explicit unavailable Bevy request must fail");
        assert!(bevy_error.to_string().contains("--features bevy_render"));
    }

    #[test]
    fn automatic_renderer_uses_only_compiled_backends() {
        let graphical = RendererEnvironment {
            graphical_session: true,
            ..RendererEnvironment::default()
        };
        let headless = RendererEnvironment::default();

        assert_eq!(
            select_renderer_mode(
                RendererMode::Auto,
                RendererAvailability {
                    gui: true,
                    bevy: true,
                },
                graphical,
            )
            .expect("GPUI is the preferred compiled native renderer"),
            RendererMode::Gui
        );
        assert_eq!(
            select_renderer_mode(
                RendererMode::Auto,
                RendererAvailability {
                    gui: false,
                    bevy: true,
                },
                graphical,
            )
            .expect("Bevy is the next compiled graphical renderer"),
            RendererMode::Bevy
        );
        assert_eq!(
            select_renderer_mode(
                RendererMode::Auto,
                RendererAvailability {
                    gui: false,
                    bevy: false,
                },
                graphical,
            )
            .expect("a non-GUI build must remain usable"),
            RendererMode::Terminal
        );
        assert_eq!(
            select_renderer_mode(
                RendererMode::Auto,
                RendererAvailability {
                    gui: true,
                    bevy: true,
                },
                headless,
            )
            .expect("headless auto mode must select the terminal"),
            RendererMode::Terminal
        );
    }

    #[test]
    fn automatic_renderer_force_contract_is_fail_closed() {
        let available = RendererAvailability {
            gui: true,
            bevy: true,
        };
        let conflict = RendererEnvironment {
            force_terminal: true,
            force_gui: true,
            graphical_session: true,
        };
        assert!(
            select_renderer_mode(RendererMode::Auto, available, conflict)
                .expect_err("conflicting overrides must not depend on branch order")
                .to_string()
                .contains("cannot both be enabled")
        );

        let unavailable_gui = RendererEnvironment {
            force_gui: true,
            graphical_session: true,
            ..RendererEnvironment::default()
        };
        assert!(
            select_renderer_mode(
                RendererMode::Auto,
                RendererAvailability {
                    gui: false,
                    bevy: true,
                },
                unavailable_gui,
            )
            .expect_err("force-GUI must not silently substitute Bevy")
            .to_string()
            .contains("refusing to substitute")
        );
    }

    #[test]
    fn compiled_renderer_availability_matches_cargo_features() {
        let available = RendererAvailability::compiled();
        assert_eq!(available.gui, cfg!(feature = "gui"));
        assert_eq!(available.bevy, cfg!(feature = "bevy_render"));
    }

    #[test]
    fn display_environment_matrix_rejects_missing_and_empty_values() {
        use std::ffi::OsString;

        assert!(!display_environment_available(None, None));
        assert!(!display_environment_available(
            Some(OsString::new()),
            Some(OsString::new()),
        ));
        assert!(display_environment_available(
            Some(OsString::from(":0")),
            None,
        ));
        assert!(display_environment_available(
            None,
            Some(OsString::from("wayland-0")),
        ));
    }

    #[test]
    fn windows_auto_mode_requires_a_visible_window_station() {
        assert!(!window_station_is_visible(0));
        assert!(window_station_is_visible(0x0001));
        assert!(window_station_is_visible(0x0001 | 0x4000));
        assert!(!window_station_is_visible(0x4000));
    }

    #[cfg(windows)]
    #[test]
    fn windows_auto_mode_queries_the_actual_process_window_station() {
        let evidence = windows_graphical_session::process_window_station_evidence();
        assert_eq!(
            evidence.visible,
            evidence.query_succeeded && window_station_is_visible(evidence.flags),
            "the production User32 result must drive the same visibility policy as Auto mode"
        );
        assert_eq!(
            evidence.buffer_size, 12,
            "Win32 USEROBJECTFLAGS must remain three 32-bit fields: {evidence:?}"
        );
        if evidence.query_succeeded {
            assert!(
                evidence.station_present,
                "GetUserObjectInformationW cannot succeed without a process window station"
            );
            assert!(
                evidence.bytes_needed == evidence.buffer_size,
                "User32 must report the exact USEROBJECTFLAGS buffer size on a successful \
                 UOI_FLAGS query: {evidence:?}"
            );
        }

        let selected = select_renderer_mode(
            RendererMode::Auto,
            RendererAvailability {
                gui: true,
                bevy: true,
            },
            RendererEnvironment {
                graphical_session: evidence.visible,
                ..RendererEnvironment::default()
            },
        )
        .expect("actual Windows session evidence must select a compiled renderer");
        assert_eq!(
            selected,
            if evidence.visible {
                RendererMode::Gui
            } else {
                RendererMode::Terminal
            }
        );
        eprintln!(
            "SCRIPTBOTS_WINDOWS_SESSION_EVIDENCE station_present={} query_succeeded={} \
             flags=0x{:08x} buffer_size={} bytes_needed={} visible={} selected={}",
            evidence.station_present,
            evidence.query_succeeded,
            evidence.flags,
            evidence.buffer_size,
            evidence.bytes_needed,
            evidence.visible,
            selected
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_auto_mode_rejects_remote_shell_sessions_without_x11_assumptions() {
        use std::ffi::OsString;

        assert!(macos_auto_graphical_session_available(true, false));
        assert!(!macos_auto_graphical_session_available(false, false));
        assert!(!macos_auto_graphical_session_available(true, true));
        assert!(!remote_shell_session_detected([None, None, None]));
        assert!(!remote_shell_session_detected([
            Some(OsString::new()),
            None,
            None,
        ]));
        assert!(remote_shell_session_detected([
            Some(OsString::from("host 22 host 50000")),
            None,
            None,
        ]));
    }

    #[cfg(not(feature = "gui"))]
    #[test]
    fn unavailable_explicit_gpui_resolution_returns_an_error() {
        let error = resolve_renderer(RendererMode::Gui, false)
            .err()
            .expect("default application build must reject unavailable GPUI");
        assert!(error.to_string().contains("--features gui"));
    }

    #[cfg(not(feature = "bevy_render"))]
    #[test]
    fn unavailable_explicit_bevy_resolution_returns_an_error() {
        let error = resolve_renderer(RendererMode::Bevy, false)
            .err()
            .expect("default application build must reject unavailable Bevy");
        assert!(error.to_string().contains("--features bevy_render"));
    }

    fn persistence_batch_at(tick: u64) -> scriptbots_core::PersistenceBatch {
        scriptbots_core::PersistenceBatch {
            summary: TickSummary {
                tick: scriptbots_core::Tick(tick),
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
            metrics: Vec::new(),
            events: Vec::new(),
            agents: Vec::new(),
            births: Vec::new(),
            deaths: Vec::new(),
            replay_events: Vec::new(),
            narrative_events: Vec::new(),
            genomes: Vec::new(),
        }
    }

    #[test]
    fn shutdown_finalization_requires_committed_tick_zero_for_bootstrap_origins() {
        let config = ScriptBotsConfig {
            persistence_interval: 5,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        };
        let mut pipeline = StoragePipeline::unattributed_memory().expect("volatile pipeline");
        let (mut world, mut persistence) =
            WorldState::with_persistence(config, Box::new(pipeline.sink()))
                .expect("world with persistence");
        world
            .try_spawn_agent(AgentData::default())
            .expect("seeded bootstrap arrival");

        let finalization = finalize_world_persistence(&mut world, &mut persistence)
            .expect("tick-zero origin finalization");
        assert!(finalization.admitted_tail);
        assert_eq!(finalization.required_tick, Some(0));

        let receipt = pipeline.shutdown().expect("volatile shutdown");
        assert_eq!(receipt.committed_tick, Some(0));
        validate_shutdown_receipt(finalization, receipt)
            .expect("tick-zero origin batch must close the admitted prefix");
    }

    #[test]
    fn shutdown_receipt_tracks_admitted_history_after_persistence_is_disabled() {
        let config = ScriptBotsConfig {
            persistence_interval: 1,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        };
        let mut pipeline = StoragePipeline::unattributed_memory().expect("volatile pipeline");
        let (mut world, mut persistence) =
            WorldState::with_persistence(config, Box::new(pipeline.sink()))
                .expect("world with persistence");
        persistence.step(&mut world).expect("cadence admission");
        assert_eq!(
            persistence.last_admitted_tick(),
            Some(scriptbots_core::Tick(1))
        );

        let mut disabled = world.config().clone();
        disabled.persistence_interval = 0;
        world
            .apply_config_update(disabled)
            .expect("disable persistence after admission");

        let finalization = finalize_world_persistence(&mut world, &mut persistence)
            .expect("shutdown after disabling persistence");
        assert!(!finalization.admitted_tail);
        assert_eq!(finalization.required_tick, Some(1));

        let receipt = pipeline.shutdown().expect("volatile shutdown");
        assert_eq!(receipt.committed_tick, Some(1));
        validate_shutdown_receipt(finalization, receipt)
            .expect("shutdown must validate the historically admitted tick");
    }

    #[test]
    fn shutdown_receipt_validation_requires_closed_prefixes_for_both_guarantees() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("durable-receipt.sqlite");
        let mut durable_pipeline =
            StoragePipeline::create_unattributed_file(path.to_str().expect("utf8 test path"))
                .expect("durable pipeline");
        let durable_admission = durable_pipeline
            .submit_with_receipt(&persistence_batch_at(11))
            .expect("durable admission");
        let durable_receipt = durable_pipeline.shutdown().expect("durable shutdown");
        assert_eq!(durable_receipt.guarantee, PersistenceGuarantee::Durable);
        validate_shutdown_receipt(
            StorageFinalization {
                admitted_tail: false,
                required_tick: Some(11),
            },
            durable_receipt,
        )
        .expect("closed durable prefix");

        let mut incomplete_durable = durable_receipt;
        incomplete_durable.watermarks.durable = None;
        let error = validate_shutdown_receipt(
            StorageFinalization {
                admitted_tail: false,
                required_tick: Some(11),
            },
            incomplete_durable,
        )
        .expect_err("durable shutdown must close the durable prefix");
        let rendered = error.to_string();
        assert!(rendered.contains("admitted=Some"));
        assert!(rendered.contains("applied=Some"));
        assert!(rendered.contains("durable=None"));

        let mut volatile_pipeline =
            StoragePipeline::unattributed_memory().expect("volatile pipeline");
        let volatile_admission = volatile_pipeline
            .submit_with_receipt(&persistence_batch_at(12))
            .expect("volatile admission");
        let volatile_receipt = volatile_pipeline.shutdown().expect("volatile shutdown");
        assert_eq!(
            volatile_receipt.guarantee,
            PersistenceGuarantee::CommittedVolatile
        );
        validate_shutdown_receipt(
            StorageFinalization {
                admitted_tail: false,
                required_tick: Some(12),
            },
            volatile_receipt,
        )
        .expect("closed volatile prefix");

        let mut invalid_volatile = volatile_receipt;
        invalid_volatile.watermarks.durable = Some(volatile_admission.batch_id);
        let error = validate_shutdown_receipt(
            StorageFinalization {
                admitted_tail: false,
                required_tick: Some(12),
            },
            invalid_volatile,
        )
        .expect_err("volatile shutdown cannot claim a durable prefix");
        let rendered = error.to_string();
        assert!(rendered.contains("guarantee=CommittedVolatile"));
        assert!(rendered.contains("durable=Some"));

        assert_eq!(
            durable_receipt.watermarks.admitted,
            Some(durable_admission.batch_id)
        );
    }

    #[test]
    fn new_run_reservation_refuses_existing_main_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("run.sqlite");
        fs::write(&path, b"existing-run").expect("create existing run fixture");

        let error =
            StoragePipeline::create_unattributed_file(path.to_str().expect("utf8 test path"))
                .err()
                .expect("existing run path must be rejected");
        assert!(error.to_string().contains("refusing to reuse"));
        assert_eq!(fs::read(&path).expect("read existing run"), b"existing-run");
    }

    #[test]
    fn new_run_reservation_refuses_orphaned_wal_sidecar() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("run.sqlite");
        let wal = PathBuf::from(format!("{}-wal", path.display()));
        fs::write(&wal, b"stale-wal").expect("write stale WAL fixture");

        let error =
            StoragePipeline::create_unattributed_file(path.to_str().expect("utf8 test path"))
                .err()
                .expect("orphaned WAL must prevent run reuse");
        assert!(error.to_string().contains("stale FrankenSQLite sidecar"));
        assert!(!path.exists(), "reservation must not create the main file");
        assert_eq!(fs::read(wal).expect("read stale WAL"), b"stale-wal");
    }

    #[test]
    fn recovery_cli_parses_an_explicit_existing_database_path() {
        let cli = AppCli::parse_from([
            "scriptbots-app",
            "--recover-storage",
            "runs/interrupted.sqlite",
        ]);
        assert_eq!(
            cli.recover_storage,
            Some(PathBuf::from("runs/interrupted.sqlite"))
        );
        assert!(
            AppCli::try_parse_from([
                "scriptbots-app",
                "--recover-storage",
                "runs/interrupted.sqlite",
                "--profile-steps",
                "1",
            ])
            .is_err(),
            "repair mode must not silently ignore run-mode arguments"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner proves the independent manifest projection and actual RNG-root continuation contracts"
    )]
    fn recorded_host_continuation_binds_actual_rng_root_and_manifest_projection() {
        use scriptbots_runtime::{
            ApplicationState, CommandEnvelope, CommandId, HostCommand, HostCore, JournalState,
            ManualHostDriver, ManualInstant,
        };

        // Constructed unit-test identity only; this never attests the running binary.
        let mut build = scriptbots_app::BuildProvenanceV0::current();
        build.source_revision = Some("unit-fixture-source".to_owned());
        build.source_tree_clean = Some(true);
        build.source_status_digest = Some("fnv1a64:1111111111111111".to_owned());
        build.source_diff_digest = Some("fnv1a64:2222222222222222".to_owned());
        build.declared_toolchain = "unit-fixture-toolchain".to_owned();
        build.compiler_toolchain = Some("unit-fixture-toolchain".to_owned());
        build.rustc_vv = Some("unit-fixture-compiler".to_owned());
        build.target_triple = Some("unit-fixture-target".to_owned());
        build.toolchain_file_digest = "fnv1a64:3333333333333333".to_owned();
        build.lockfile_digest = "fnv1a64:4444444444444444".to_owned();
        build.provenance_complete = true;
        build.warnings.clear();
        assert!(build.derived_provenance_complete());

        let seeded_world = |seed| {
            let mut world = WorldState::new(ScriptBotsConfig {
                rng_seed: Some(seed),
                persistence_interval: 0,
                population_minimum: scriptbots_app::SPREAD_FOUNDER_COUNT,
                ..ScriptBotsConfig::default()
            })
            .expect("real seeded world");
            let brains = install_brains(&mut world, BrainPreset::Mlp)
                .expect("real MLP registry")
                .population;
            scriptbots_app::seed_founders(&mut world, &brains, FounderRecipe::Spread)
                .expect("real nonempty founders");
            world
        };
        let mut world = seeded_world(0xC017);
        let identity = RunIdentityV1::new(
            RunId::new(0xC017),
            1_752_515_200_000,
            None,
            Some(LIVE_RUN_POLICY.to_owned()),
        );
        let manifest_for = |world: &WorldState| {
            RunManifestV3::from_world_with_provenance(
                identity.clone(),
                ScenarioIdentityV0::caller_seeded("continuation-root-test"),
                world,
                build.clone(),
            )
            .expect("valid independently captured launch manifest")
        };
        let manifest = manifest_for(&world);
        let record = manifest
            .to_storage_record()
            .expect("exact storage projection");
        assert_eq!(host_continuation_manifest(&record).unwrap(), manifest);
        let mut inconsistent = record.clone();
        inconsistent.root_seed += 1;
        assert!(
            host_continuation_manifest(&inconsistent)
                .expect_err("a scalar projection mismatch must refuse")
                .to_string()
                .contains("queryable run provenance disagree")
        );

        let foreign_world = seeded_world(0xC018);
        let foreign = manifest_for(&foreign_world);
        let foreign = host_continuation_manifest(&foreign.to_storage_record().unwrap())
            .expect("the wrong-root control must remain a valid complete manifest");
        assert_ne!(foreign.root_seed, manifest.root_seed);
        let mut updated = world.config().clone();
        updated.rng_seed = Some(foreign.root_seed);
        world
            .apply_config_update(updated)
            .expect("editable launch metadata");
        assert_eq!(
            world.random_streams_checkpoint().root_seed,
            manifest.root_seed
        );

        let mut core = HostCore::new(
            HostSessionId::new(0xC017),
            world,
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..HostCoreOptions::default()
            },
        )
        .expect("real paused owner");
        let mut port = core.local_port();
        let command_id = CommandId::new(1);
        port.submit(CommandEnvelope::new(command_id, HostCommand::Step))
            .expect("real Step admission");
        let mut settled = false;
        for _ in 0..64 {
            core.drive(ManualInstant::from_nanos(0))
                .expect("owner progress");
            let status = port.command_status(command_id).unwrap().unwrap();
            assert!(
                !matches!(
                    status.application(),
                    ApplicationState::Rejected(_) | ApplicationState::Failed(_)
                ),
                "actual command failed: {status:?}"
            );
            if matches!(status.application(), ApplicationState::Applied(_))
                && matches!(status.journal(), JournalState::CommittedVolatile)
            {
                settled = true;
                break;
            }
        }
        assert!(
            settled,
            "disabled-recording output must settle before capture"
        );
        let checkpoint = core
            .capture_host_checkpoint_v1()
            .expect("settled owner capture");
        assert_eq!(checkpoint.tick().0, 1);
        assert_eq!(checkpoint.config().rng_seed, Some(foreign.root_seed));
        let restored = prepare_recorded_host_continuation(&checkpoint, None, &manifest, &build)
            .expect("editing launch seed metadata must not invalidate the actual RNG root");
        assert_eq!(
            restored.random_streams_checkpoint().root_seed,
            manifest.root_seed
        );
        assert_eq!(restored.config().rng_seed, Some(foreign.root_seed));
        assert_eq!(
            restored.world_digest_v1().unwrap(),
            *checkpoint.world_checkpoint().source_digest()
        );
        assert!(
            prepare_recorded_host_continuation(&checkpoint, None, &foreign, &build)
                .expect_err("matching editable seed metadata cannot substitute for the RNG root")
                .to_string()
                .contains("checkpoint RNG root differs")
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the same real owner construction, journal settlement and decoded artifact exercise both complete and truthfully partial observation controls"
    )]
    fn host_checkpoint_comparison_refuses_actual_uncovered_factory_observations() {
        use scriptbots_runtime::{
            ApplicationState, CommandEnvelope, CommandId, HostCheckpointV1, HostCommand, HostCore,
            JournalState, ManualHostDriver, ManualInstant,
        };

        let recording_cases = [(0, false), (0, true), (2, false), (2, true)];
        for (persistence_interval, opaque_factory) in recording_cases {
            let mut world = WorldState::new(ScriptBotsConfig {
                rng_seed: Some(0x513c),
                persistence_interval,
                population_minimum: scriptbots_app::SPREAD_FOUNDER_COUNT,
                ..ScriptBotsConfig::default()
            })
            .expect("actual seeded comparison world");
            let brain_keys = install_brains(&mut world, BrainPreset::Mlp)
                .expect("actual MLP protocol installation")
                .population;
            scriptbots_app::seed_founders(&mut world, &brain_keys, FounderRecipe::Spread)
                .expect("actual nonempty MLP founders");
            if opaque_factory {
                world
                    .brain_registry_mut()
                    .expect("unowned registry before owner construction")
                    .register("unused-opaque", |rng| Ok(MlpBrain::runner(rng)));
            }
            let mut core = HostCore::new(
                HostSessionId::new(0x513c),
                world,
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    trace_history_capacity: 1,
                    ..HostCoreOptions::default()
                },
            )
            .expect("real owner and its production volatile journal");
            let mut port = core.local_port();
            let command_id = CommandId::new(1);
            port.submit(CommandEnvelope::new(command_id, HostCommand::Step))
                .expect("actual Step admission");
            let mut settle = |core: &mut HostCore, command_id: CommandId| {
                let mut settled = false;
                for _ in 0..64 {
                    core.drive(ManualInstant::from_nanos(0))
                        .expect("bounded deterministic owner progress");
                    let status = port
                        .command_status(command_id)
                        .expect("actual journal observation")
                        .expect("admitted command retains its exact identity");
                    assert!(
                        !matches!(
                            status.application(),
                            ApplicationState::Rejected(_) | ApplicationState::Failed(_)
                        ),
                        "actual command failed: {status:?}"
                    );
                    if matches!(status.application(), ApplicationState::Applied(_))
                        && matches!(status.journal(), JournalState::CommittedVolatile)
                    {
                        settled = true;
                        break;
                    }
                }
                assert!(
                    settled,
                    "the real owner must settle before artifact capture"
                );
            };
            settle(&mut core, command_id);
            let disabled_checkpoint = if persistence_interval == 0 {
                Some(
                    core.capture_host_checkpoint_v1()
                        .expect("disabled recording discards its completed tick output")
                        .world_checkpoint()
                        .encode()
                        .expect("disabled-recording science checkpoint encoding"),
                )
            } else {
                assert!(matches!(
                    core.capture_host_checkpoint_v1(),
                    Err(scriptbots_runtime::HostCheckpointError::World(
                        scriptbots_core::WorldCheckpointError::DeferredHostOutput { .. }
                    ))
                ));
                None
            };
            let flush_id = core
                .request_persistence_flush()
                .expect("actual production flush admission")
                .command_id();
            settle(&mut core, flush_id);
            let checkpoint = core
                .capture_host_checkpoint_v1()
                .expect("actual complete host capture permits qualified coverage gaps");
            if let Some(disabled_checkpoint) = disabled_checkpoint {
                assert_eq!(
                    checkpoint
                        .world_checkpoint()
                        .encode()
                        .expect("post-flush science checkpoint encoding"),
                    disabled_checkpoint,
                    "disabled flush must not invent pending replay output or change science"
                );
            }
            let checkpoint =
                HostCheckpointV1::decode(&checkpoint.encode().expect("actual artifact encoding"))
                    .expect("independent validated host decoding");
            assert_eq!(checkpoint.tick().0, 1);
            assert!(checkpoint.world_checkpoint().agent_count() > 0);
            assert_eq!(checkpoint.step_traces().len(), 1);
            let boundary = checkpoint.world_checkpoint().source_digest();
            assert!(boundary.evaluator_state_covered);
            assert_eq!(boundary.factory_state_covered, !opaque_factory);
            let continuation = prepare_bounded_host_continuation(&checkpoint, None);
            if opaque_factory {
                let refusal =
                    continuation.expect_err("uncovered factory state cannot attest continuation");
                assert!(
                    refusal
                        .to_string()
                        .contains("complete evaluator and factory state")
                );
            } else {
                let restored = continuation.expect("prepare actual nonempty MLP continuation");
                assert_eq!(restored.world_digest_v1().unwrap(), *boundary);
                assert!(
                    prepare_bounded_host_continuation(&checkpoint, Some(BrainPreset::Dwraon))
                        .is_err(),
                    "a different executable registry must refuse this actual MLP artifact"
                );
            }
            for stage in &checkpoint.step_traces()[0].stages {
                let capture = stage
                    .capture
                    .as_ref()
                    .expect("actual complete stage capture");
                assert!(capture.world.evaluator_state_covered);
                assert_eq!(capture.world.factory_state_covered, !opaque_factory);
            }
            let artifact = HostCheckpointComparisonArtifact {
                checkpoint,
                provenance: serde_json::json!({"checkpoint_id": "observed-owner-control"}),
            };
            let observed = validate_host_checkpoint_comparison_observations(&artifact);
            if opaque_factory {
                assert_eq!(
                    artifact
                        .checkpoint
                        .world_checkpoint()
                        .source_digest()
                        .uncovered_factory_families,
                    vec!["unused-opaque".to_owned()]
                );
                let error =
                    observed.expect_err("partial actual observations cannot prove equivalence");
                let message = format!("{error:#}");
                assert!(message.contains("observed-owner-control"));
                assert!(message.contains("boundary equivalence"));
                assert!(message.contains("unused-opaque"));
            } else {
                observed.expect("actual fully observed MLP artifact is comparable");
            }
            let resume_id = CommandId::new(2);
            core.local_port()
                .submit(CommandEnvelope::new(resume_id, HostCommand::Resume))
                .expect("actual running-playback control admission");
            settle(&mut core, resume_id);
            let running = core
                .capture_host_checkpoint_v1()
                .expect("settled running owner permits a complete capture");
            assert!(!running.playback().paused);
            let refusal = prepare_bounded_host_continuation(&running, None)
                .expect_err("bounded continuation must refuse actual running playback");
            assert!(refusal.to_string().contains("paused host checkpoint"));
        }
    }

    #[test]
    #[serial]
    fn native_journal_deadline_is_bounded_and_cli_overrides_environment() {
        with_clean_config_env(|| {
            let defaults =
                AppCli::try_parse_from(["scriptbots-app"]).expect("default native launch options");
            assert_eq!(
                native_channel_options(&defaults).journal_stall_timeout,
                Some(std::time::Duration::from_secs(180))
            );
            // SAFETY: this serial parser test holds the shared environment lock.
            unsafe {
                std::env::set_var("SCRIPTBOTS_JOURNAL_STALL_TIMEOUT_SECS", "91");
            }
            let from_environment = AppCli::try_parse_from(["scriptbots-app"])
                .expect("environment supplies a native progress budget");
            assert_eq!(
                native_channel_options(&from_environment).journal_stall_timeout,
                Some(std::time::Duration::from_secs(91))
            );
            for seconds in ["1", "7", "86400"] {
                let explicit = AppCli::try_parse_from([
                    "scriptbots-app",
                    "--journal-stall-timeout-secs",
                    seconds,
                ])
                .expect("positive bounded explicit deadline overrides the environment");
                assert_eq!(
                    native_channel_options(&explicit).journal_stall_timeout,
                    Some(std::time::Duration::from_secs(seconds.parse().unwrap()))
                );
            }
            for seconds in ["0", "-1", "86401", "18446744073709551615", "1.5"] {
                assert!(
                    AppCli::try_parse_from([
                        "scriptbots-app",
                        "--journal-stall-timeout-secs",
                        seconds,
                    ])
                    .is_err(),
                    "unbounded or invalid journal deadline {seconds}"
                );
            }
            // SAFETY: this serial parser test still holds the shared environment lock.
            unsafe {
                std::env::set_var("SCRIPTBOTS_JOURNAL_STALL_TIMEOUT_SECS", "0");
            }
            assert!(AppCli::try_parse_from(["scriptbots-app"]).is_err());
        });
    }

    #[test]
    #[serial]
    fn host_checkpoint_cli_accepts_its_modes_and_refuses_competing_or_ignored_flags() {
        with_clean_config_env(|| {
            let launch_variables = [
                "SCRIPTBOTS_MODE",
                "SCRIPTBOTS_CONFIG",
                "SCRIPTBOTS_BOOTSTRAP_TICKS",
                "SCRIPTBOTS_CHECKPOINT_INTERVAL",
                "SCRIPTBOTS_CHECKPOINT_MAX_COUNT",
                "SCRIPTBOTS_CHECKPOINT_MAX_BYTES",
                "SCRIPTBOTS_SENSE_BACKEND",
                "SCRIPTBOTS_ALLOW_APPROXIMATE_SENSE",
            ];
            let saved_launch: Vec<_> = launch_variables
                .into_iter()
                .map(|name| (name, std::env::var(name).ok()))
                .collect();
            for (name, _) in &saved_launch {
                // SAFETY: this serial parser test holds the shared environment lock.
                unsafe {
                    std::env::remove_var(name);
                }
            }
            let handoff = AppCli::try_parse_from([
                "scriptbots-app",
                "--checkpoint-handoff",
                "host-at-3",
                "--bootstrap-ticks",
                "3",
                "--brain",
                "mlp",
                "--threads",
                "1",
            ])
            .expect("fresh host capture keeps its actual launch controls");
            assert!(storage_owning_startup_requested(&handoff));
            assert_eq!(handoff.checkpoint_handoff.as_deref(), Some("host-at-3"));
            let continuation = [
                "scriptbots-app",
                "--continue-host-db",
                "run.sqlite",
                "--host-checkpoint-id",
                "host-at-3",
                "--continue-ticks",
                "5",
                "--brain",
                "mlp",
            ];
            let continued = AppCli::try_parse_from(continuation)
                .expect("implicit defaults do not conflict with captured configuration");
            assert_eq!(
                continued.continue_ticks.map(std::num::NonZeroU64::get),
                Some(5)
            );
            assert!(!continued.recover_host_tail);
            let mut recovery = continuation.to_vec();
            recovery.push("--recover-host-tail");
            assert!(
                AppCli::try_parse_from(recovery)
                    .expect("bounded committed tail recovery is an explicit continuation option")
                    .recover_host_tail
            );
            assert!(
                AppCli::try_parse_from(["scriptbots-app", "--recover-host-tail"]).is_err(),
                "tail recovery requires a named database, source checkpoint and positive step budget"
            );
            for competing in [
                vec!["--profile-steps", "1"],
                vec!["--profile-storage-steps", "1"],
                vec!["--profile-sweep", "1"],
                vec!["--config-only"],
                vec!["--characterize-v0", "1"],
                vec!["--det-check", "1"],
                vec!["--det-check-archipelago", "1"],
                vec!["--create-bundle", "other.sqlite"],
                vec!["--verify-bundle", "bundle"],
                vec!["--report-archipelago", "other.sqlite"],
                vec!["--dump-png", "capture.png"],
                vec!["--lab-goal", "competing"],
            ] {
                let mut arguments = vec!["scriptbots-app", "--checkpoint-handoff", "host-at-3"];
                arguments.extend_from_slice(&competing);
                assert!(
                    AppCli::try_parse_from(arguments).is_err(),
                    "handoff ignored {competing:?}"
                );
                let mut arguments = continuation.to_vec();
                arguments.extend_from_slice(&competing);
                assert!(
                    AppCli::try_parse_from(arguments).is_err(),
                    "continuation ignored {competing:?}"
                );
            }
            for ignored in [
                vec!["--set", "food_max=0.2"],
                vec!["--rng-seed", "999"],
                vec!["--bootstrap-ticks", "99"],
                vec!["--checkpoint-max-count", "0"],
                vec!["--checkpoint-max-bytes", "0"],
                vec!["--storage", "memory"],
                vec!["--threads", "8"],
                vec!["--mode", "terminal"],
                vec!["--print-config"],
                vec!["--auto-tune", "10"],
            ] {
                let mut arguments = continuation.to_vec();
                arguments.extend_from_slice(&ignored);
                assert!(
                    AppCli::try_parse_from(arguments).is_err(),
                    "continuation ignored {ignored:?}"
                );
            }
            assert!(
                AppCli::try_parse_from([
                    "scriptbots-app",
                    "--continue-host-db",
                    "run.sqlite",
                    "--host-checkpoint-id",
                    "host-at-3",
                    "--continue-ticks",
                    "0",
                ])
                .is_err(),
                "continuation must execute at least one actual science step"
            );
            assert!(
                AppCli::try_parse_from([
                    "scriptbots-app",
                    "--continue-host-db",
                    "run.sqlite",
                    "--continue-ticks",
                    "5",
                ])
                .is_err(),
                "continuation must name the exact retained artifact"
            );
            let comparison = [
                "scriptbots-app",
                "--compare-host-db",
                "baseline.sqlite",
                "--compare-host-checkpoint-id",
                "baseline-at-8",
                "--host-candidate-db",
                "run.sqlite",
                "--host-candidate-checkpoint-id",
                "continued-at-8",
            ];
            assert!(AppCli::try_parse_from(comparison).is_ok());
            let mut ignored = comparison.to_vec();
            ignored.extend_from_slice(&["--profile-steps", "1"]);
            assert!(AppCli::try_parse_from(ignored).is_err());
            for (name, previous) in saved_launch {
                restore_env(name, previous);
            }
        });
    }

    #[test]
    fn explicit_storage_recovery_reopens_and_preserves_durable_watermarks() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("interrupted.sqlite");
        let path_string = path.to_string_lossy().to_string();
        let mut pipeline = StoragePipeline::create_unattributed_file_with_thresholds(
            &path_string,
            64,
            4096,
            1024,
            1024,
        )
        .expect("create recovery fixture");
        let admission = pipeline
            .submit_with_receipt(&scriptbots_core::PersistenceBatch {
                summary: TickSummary {
                    tick: scriptbots_core::Tick(7),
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
                metrics: Vec::new(),
                events: Vec::new(),
                agents: Vec::new(),
                births: Vec::new(),
                deaths: Vec::new(),
                replay_events: Vec::new(),
                narrative_events: Vec::new(),
                genomes: Vec::new(),
            })
            .expect("admit recovery fixture");
        pipeline.shutdown().expect("finalize recovery fixture");

        recover_storage(&path).expect("explicit recovery mode");
        let reader = StorageReader::open(&path_string).expect("open recovered database");
        let watermarks = reader
            .persistence_watermarks()
            .expect("read recovered watermarks");
        assert_eq!(watermarks.admitted, Some(admission.batch_id));
        assert_eq!(watermarks.applied, Some(admission.batch_id));
        assert_eq!(watermarks.durable, Some(admission.batch_id));
        reader.close().expect("close recovery reader");
    }

    #[test]
    fn explicit_storage_recovery_refuses_a_missing_path() {
        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("missing.sqlite");
        let error = recover_storage(&missing).expect_err("recovery must not create a new run");
        assert!(error.to_string().contains("does not exist"));
        assert!(!missing.exists());
    }

    #[test]
    fn explicit_storage_recovery_refuses_an_unrecognized_file_without_mutation() {
        let dir = tempdir().expect("tempdir");
        let unrelated = dir.path().join("unrelated.sqlite");
        fs::write(&unrelated, b"not-a-scriptbots-database").expect("write unrelated fixture");
        let error = recover_storage(&unrelated).expect_err("unrecognized file must be refused");
        assert!(error.to_string().contains("failed to recover"));
        assert_eq!(
            fs::read(&unrelated).expect("read unrelated fixture"),
            b"not-a-scriptbots-database"
        );
    }

    #[test]
    fn new_run_reservation_rejects_volatile_and_uri_path_shapes() {
        let error = StoragePipeline::create_unattributed_file(":memory:")
            .err()
            .expect("file mode must reject the in-memory engine path");
        assert!(
            error
                .to_string()
                .contains("explicit Storage or StoragePipeline memory constructors")
        );
        assert!(
            !Path::new(":memory:").exists(),
            "reservation must not create a literal :memory: file"
        );

        let error = StoragePipeline::create_unattributed_file("")
            .err()
            .expect("file mode must reject an empty path");
        assert!(error.to_string().contains("non-empty path"));

        let error = StoragePipeline::create_unattributed_file("   \t")
            .err()
            .expect("file mode must reject a whitespace-only path");
        assert!(error.to_string().contains("non-empty path"));

        let error = StoragePipeline::create_unattributed_file("file:run.sqlite?mode=memory")
            .err()
            .expect("file mode must reject file: URI paths");
        assert!(error.to_string().contains("file: URI"));
    }

    #[test]
    fn profile_children_never_consume_the_requested_run_database() {
        fn storage_override(command: &Command) -> Option<Option<PathBuf>> {
            command
                .get_envs()
                .find(|(key, _)| *key == std::ffi::OsStr::new("SCRIPTBOTS_STORAGE_PATH"))
                .map(|(_, value)| value.map(PathBuf::from))
        }

        let requested = PathBuf::from("requested-final-run.sqlite");
        let mut first = Command::new("scriptbots-app");
        first.env("SCRIPTBOTS_STORAGE_PATH", &requested);
        configure_profile_child_storage(&mut first, StorageMode::File);
        let first_path = storage_override(&first)
            .flatten()
            .expect("file profile child path");
        assert_ne!(first_path, requested);
        assert_eq!(first_path.extension(), Some(std::ffi::OsStr::new("sqlite")));

        let mut second = Command::new("scriptbots-app");
        second.env("SCRIPTBOTS_STORAGE_PATH", &requested);
        configure_profile_child_storage(&mut second, StorageMode::File);
        let second_path = storage_override(&second)
            .flatten()
            .expect("second file profile child path");
        assert_ne!(second_path, requested);
        assert_ne!(first_path, second_path);

        let mut memory = Command::new("scriptbots-app");
        memory.env("SCRIPTBOTS_STORAGE_PATH", &requested);
        configure_profile_child_storage(&mut memory, StorageMode::Memory);
        assert_eq!(storage_override(&memory), Some(None));
    }

    #[test]
    fn characterization_cli_parses_ticks_and_output() {
        let cli = AppCli::parse_from([
            "scriptbots-app",
            "--rng-seed",
            "42",
            "--characterize-v0",
            "16",
            "--characterization-out",
            "trace.json",
        ]);

        assert_eq!(cli.rng_seed, Some(42));
        assert_eq!(cli.characterize_v0, Some(16));
        assert_eq!(cli.characterization_out, Some(PathBuf::from("trace.json")));
    }

    #[test]
    fn characterization_output_requires_trace_mode() {
        let result =
            AppCli::try_parse_from(["scriptbots-app", "--characterization-out", "trace.json"]);
        assert!(result.is_err());
    }

    #[test]
    fn characterization_materializes_and_records_an_unspecified_seed() {
        let dir = tempdir().expect("tempdir");
        let output = dir.path().join("trace.json");
        let mut cli = default_cli();
        cli.characterization_out = Some(output.clone());
        let config = ScriptBotsConfig {
            rng_seed: None,
            ..ScriptBotsConfig::default()
        };
        let mut scenario = ScenarioIdentityV0::caller_seeded("characterization-seed-test");
        scenario.population_recipe = format!("{};brain=mixed", FounderRecipe::CornerGrid.id());

        run_characterization_v0(&cli, config, scenario, Vec::new(), 0)
            .expect("capture zero-tick characterization");
        let trace: CharacterizationTraceV2 =
            serde_json::from_slice(&fs::read(output).expect("read characterization artifact"))
                .expect("decode characterization trace");
        assert_eq!(
            trace.schema,
            scriptbots_app::CHARACTERIZATION_TRACE_V2_SCHEMA
        );
        assert_eq!(trace.schema_version, 2);
        let root_seed = trace.manifest.root_seed;
        assert_eq!(
            trace.manifest.normalized_config["rng_seed"],
            serde_json::json!(root_seed),
            "the manifest must carry the exact materialized seed used by the world"
        );
    }

    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn with_env_lock<F: FnOnce()>(f: F) {
        let lock = ENV_LOCK.get_or_init(|| Mutex::new(()));
        let _guard = lock.lock().expect("env mutex poisoned");
        f();
    }

    #[test]
    #[serial]
    fn layered_configs_apply_in_order() {
        let dir = tempdir().expect("tempdir");
        let base_path = dir.path().join("base.toml");
        fs::write(
            &base_path,
            r#"
persistence_interval = 120
rng_seed = 1337

[neuroflow]
enabled = true
hidden_layers = [64, 32]
activation = "Tanh"
"#,
        )
        .expect("write base layer");

        let overlay_path = dir.path().join("overlay.toml");
        fs::write(
            &overlay_path,
            r#"
history_capacity = 1024
world_width = 2048

[neuroflow]
hidden_layers = [8, 4]
activation = "Sigmoid"
"#,
        )
        .expect("write overlay layer");

        let base_config = ScriptBotsConfig {
            persistence_interval: 60,
            history_capacity: 600,
            ..ScriptBotsConfig::default()
        };

        let layered = apply_config_layers(base_config, &[base_path, overlay_path])
            .expect("apply config layers");

        assert_eq!(layered.persistence_interval, 120);
        assert_eq!(layered.history_capacity, 1024);
        assert_eq!(layered.world_width, 2048);
        assert_eq!(layered.rng_seed, Some(1337));
        assert!(layered.neuroflow.enabled);
        assert_eq!(layered.neuroflow.hidden_layers, vec![8, 4]);
        assert_eq!(
            layered.neuroflow.activation,
            NeuroflowActivationKind::Sigmoid
        );
    }

    #[test]
    #[serial]
    fn composed_scenario_digests_the_exact_ordered_layer_bytes() {
        with_clean_config_env(|| {
            let dir = tempdir().expect("tempdir");
            let first_path = dir.path().join("first.toml");
            let second_path = dir.path().join("second.toml");
            let first = b"rng_seed = 41\nworld_width = 800\n";
            let second = b"rng_seed = 42\nworld_height = 600\n";
            fs::write(&first_path, first).expect("write first layer");
            fs::write(&second_path, second).expect("write second layer");

            let mut cli = default_cli();
            cli.config_layers = vec![first_path, second_path];
            let (config, scenario, overrides) =
                compose_config_with_scenario(&cli).expect("compose scenario provenance");

            let mut expected = ScenarioIdentityV0::caller_seeded("scriptbots-app-layered-v2");
            expected.population_recipe =
                "seeded-uniform-spread-20-registered-brain-v1;brain=mixed".to_owned();
            // No scenario document, so the defaults layer is the app launch ecology.
            let defaults_value = serde_json::to_value(ScriptBotsConfig {
                persistence_interval: 60,
                history_capacity: 600,
                reproduction_rate_herbivore: 0.0001,
                reproduction_rate_carnivore: 0.0001,
                reproduction_cooldown: 7,
                food_growth_rate: 0.0005,
                population_minimum: 20,
                ..ScriptBotsConfig::default()
            })
            .expect("serialize composed defaults");
            expected.record_config_layer(
                ConfigLayerKind::Defaults,
                &canonical_layer_bytes(&defaults_value),
            );
            expected.record_config_layer(ConfigLayerKind::File, first);
            expected.record_config_layer(ConfigLayerKind::File, second);
            assert_eq!(scenario, expected);
            assert_eq!(config.rng_seed, Some(42));
            assert_eq!(config.world_width, 800);
            assert_eq!(config.world_height, 600);
            // Two files disagreeing about rng_seed is itself a reportable displacement.
            assert_eq!(overrides.len(), 1, "unexpected overrides: {overrides:?}");
            assert_eq!(overrides[0].path, "rng_seed");
        });
    }

    #[test]
    #[serial]
    fn cli_config_layer_rejects_invalid_finite_float_with_field_path() {
        let dir = tempdir().expect("tempdir");
        let layer = dir.path().join("invalid.toml");
        fs::write(&layer, "food_growth_rate = -1.0\n").expect("write config layer");
        let mut cli = default_cli();
        cli.config_layers.push(layer);
        cli.config_only = true;

        let error = compose_config(&cli).expect_err("invalid config-only input must fail");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("food_growth_rate"),
            "CLI error did not identify field: {rendered}"
        );
    }

    #[test]
    #[serial]
    fn cli_config_layer_rejects_float_outside_f32_domain_with_field_path() {
        let dir = tempdir().expect("tempdir");
        let layer = dir.path().join("unrepresentable.toml");
        fs::write(&layer, "food_growth_rate = 1e40\n").expect("write config layer");
        let mut cli = default_cli();
        cli.config_layers.push(layer);

        let error = compose_config(&cli).expect_err("unrepresentable f32 input must fail");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("food_growth_rate"),
            "CLI deserialization error did not identify field: {rendered}"
        );
    }

    #[test]
    fn canonical_replay_order_places_narrative_before_interactions() {
        let tick = scriptbots_core::Tick(7);
        let ordinary = PersistedReplayEvent {
            island_id: IslandId(0),
            tick: tick.0,
            seq: 0,
            event: scriptbots_core::ReplayEvent {
                agent_uid: None,
                position: None,
                counterpart: None,
                counterpart_position: None,
                kind: ReplayEventKind::WorldDigest {
                    overall: "1111111111111111".to_owned(),
                },
            },
        };
        let narrative_record = scriptbots_core::narrative::NarrativeInputRecordV1::from_summary(
            &TickSummary {
                tick,
                agent_count: 2,
                births: 0,
                deaths: 0,
                total_energy: 2.0,
                average_energy: 1.0,
                average_health: 1.0,
                max_age: 0,
                spike_hits: 1,
            },
            3,
            &ScriptBotsConfig::default(),
        )
        .expect("canonical narrative record");
        let narrative = PersistedReplayEvent {
            island_id: IslandId(0),
            tick: tick.0,
            seq: NARRATIVE_INPUT_REPLAY_SEQ,
            event: scriptbots_core::ReplayEvent {
                agent_uid: None,
                position: None,
                counterpart: None,
                counterpart_position: None,
                kind: ReplayEventKind::NarrativeInputV1 {
                    record: narrative_record,
                },
            },
        };
        let interaction = PersistedReplayEvent {
            island_id: IslandId(0),
            tick: tick.0,
            seq: INTERACTION_REPLAY_SEQ_BASE,
            event: scriptbots_core::ReplayEvent {
                agent_uid: Some(scriptbots_core::AgentUid(1)),
                position: None,
                counterpart: Some(scriptbots_core::AgentUid(2)),
                counterpart_position: None,
                kind: ReplayEventKind::Interaction {
                    tick,
                    ordinal: 0,
                    kind: ReplayInteractionKind::Combat,
                    magnitude: 0.5,
                },
            },
        };
        let mut events = vec![interaction, narrative, ordinary];

        canonicalize_replay_event_order(&mut events).expect("unique replay identities");

        assert_eq!(
            events
                .iter()
                .map(|entry| (entry.tick, entry.seq))
                .collect::<Vec<_>>(),
            [
                (tick.0, 0),
                (tick.0, NARRATIVE_INPUT_REPLAY_SEQ),
                (tick.0, INTERACTION_REPLAY_SEQ_BASE),
            ]
        );
    }

    #[test]
    fn replay_identity_preserves_islands_and_single_world_replay_refuses_them() {
        let event = |island_id, seq| PersistedReplayEvent {
            island_id: IslandId(island_id),
            tick: 7,
            seq,
            event: scriptbots_core::ReplayEvent {
                agent_uid: Some(scriptbots_core::AgentUid(9)),
                position: None,
                counterpart: None,
                counterpart_position: None,
                kind: ReplayEventKind::BrainOutputs {
                    outputs: vec![0.25],
                },
            },
        };
        let mut events = vec![event(2, 0), event(0, 2), event(1, 0), event(0, 0)];
        canonicalize_replay_event_order(&mut events)
            .expect("overlapping local event identities belong to distinct islands");
        assert_eq!(
            events
                .iter()
                .map(|e| (e.tick, e.island_id.0, e.seq))
                .collect::<Vec<_>>(),
            [(7, 0, 0), (7, 0, 2), (7, 1, 0), (7, 2, 0)]
        );
        require_single_world_replay_events(&events[..2]).expect("default island remains valid");
        require_single_world_replay_events(&[]).expect("empty default stream remains valid");
        assert_eq!(
            require_single_world_replay_events(&events).unwrap_err(),
            ReplayIdentityError::UnsupportedIsland {
                island_id: IslandId(1),
                tick: 7,
                seq: 0,
            }
        );
        let difference = diff_event_stream(&[event(0, 0)], &[event(1, 0)])
            .expect("equal payloads from different islands cannot compare equal");
        assert!(matches!(difference.kind, DivergenceKind::IslandMismatch));
        assert!(diff_event_stream(&events, &events).is_none());
        let mut duplicates = vec![event(1, 0), event(1, 0)];
        assert!(matches!(
            canonicalize_replay_event_order(&mut duplicates),
            Err(ReplayIdentityError::Duplicate {
                island_id: IslandId(1),
                tick: 7,
                seq: 0,
                ..
            })
        ));
    }

    #[test]
    fn run_replay_cli_refuses_archipelago_metadata_even_without_replay_rows() {
        use scriptbots_runtime::{Archipelago, ArchipelagoConfig, IslandSpec, Topology};
        use std::num::NonZeroU64;

        let directory = tempdir().expect("temporary archipelago source");
        let path = directory.path().join("archipelago-replay.sqlite");
        let path_string = path.display().to_string();
        let config = ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            closed: true,
            population_minimum: 0,
            ..ScriptBotsConfig::default()
        };
        let archipelago = Archipelago::new(ArchipelagoConfig {
            islands: vec![
                IslandSpec::new(IslandId(0), "zero", config.clone()),
                IslandSpec::new(IslandId(4), "four", config.clone()),
            ],
            topology: Topology::Ring,
            barrier_interval: NonZeroU64::new(1).unwrap(),
            master_seed: 42,
            host_options: HostCoreOptions::default(),
            migration: None,
        })
        .expect("actual archipelago owner");
        let mut storage = scriptbots_storage::Storage::create_unattributed_file(&path_string)
            .expect("create recorded archipelago");
        storage
            .persist_islands(&archipelago.islands().cloned().collect::<Vec<_>>())
            .expect("record actual configured islands");
        storage.close().expect("close source");
        let before = fs::read(&path).expect("original source bytes");
        for checkpoint_start in [false, true] {
            for tick_limit in [0, 10] {
                let mut cli = default_cli();
                cli.replay_db = Some(path.clone());
                cli.tick_limit = Some(tick_limit);
                cli.checkpoint_start = checkpoint_start;
                let error = run_replay_cli(&cli, &config, FounderRecipe::Spread, &[]).expect_err(
                    "single-world replay must refuse before an empty prefix hides islands",
                );
                let message = format!("{error:#}");
                assert!(message.contains("island 4"), "{message}");
                assert!(message.contains("migration barriers"), "{message}");
            }
        }
        assert_eq!(fs::read(&path).expect("source after refusal"), before);
    }

    #[test]
    fn canonical_replay_order_rejects_duplicate_narrative_identities_and_aliases() {
        let tick = scriptbots_core::Tick(7);
        let event = |config_revision| {
            let record = scriptbots_core::narrative::NarrativeInputRecordV1::from_summary(
                &TickSummary {
                    tick,
                    agent_count: 2,
                    births: 0,
                    deaths: 0,
                    total_energy: 2.0,
                    average_energy: 1.0,
                    average_health: 1.0,
                    max_age: 0,
                    spike_hits: 1,
                },
                config_revision,
                &ScriptBotsConfig::default(),
            )
            .expect("canonical narrative record");
            PersistedReplayEvent {
                island_id: IslandId(0),
                tick: tick.0,
                seq: NARRATIVE_INPUT_REPLAY_SEQ,
                event: scriptbots_core::ReplayEvent {
                    agent_uid: None,
                    position: None,
                    counterpart: None,
                    counterpart_position: None,
                    kind: ReplayEventKind::NarrativeInputV1 { record },
                },
            }
        };
        let mut events = vec![event(1), event(2)];

        let error = canonicalize_replay_event_order(&mut events)
            .expect_err("duplicate replay identity must be rejected");

        assert!(matches!(
            &error,
            ReplayIdentityError::Duplicate { tick, seq, .. }
                if *tick == 7 && *seq == NARRATIVE_INPUT_REPLAY_SEQ
        ));
        let rendered = error.to_string();
        assert!(rendered.contains("config_revision=1"), "{rendered}");
        assert!(rendered.contains("config_revision=2"), "{rendered}");
        assert!(
            rendered.contains("record_schema_version=1")
                && rendered.contains("input_schema_version=1"),
            "{rendered}"
        );

        let mut aliased = vec![event(3)];
        aliased[0].tick = 8;
        let error = canonicalize_replay_event_order(&mut aliased)
            .expect_err("row tick must not alias the embedded narrative tick");
        assert!(matches!(
            error,
            ReplayIdentityError::IdentityMismatch {
                actual_tick: 8,
                actual_seq: NARRATIVE_INPUT_REPLAY_SEQ,
                expected_tick: 7,
                expected_seq: NARRATIVE_INPUT_REPLAY_SEQ,
                ..
            }
        ));
    }

    #[test]
    fn replay_identity_guards_reserved_sequences_and_reports_narrative_versions() {
        let tick = scriptbots_core::Tick(7);
        let ordinary = scriptbots_core::ReplayEvent {
            agent_uid: None,
            position: None,
            counterpart: None,
            counterpart_position: None,
            kind: ReplayEventKind::WorldDigest {
                overall: "1111111111111111".to_owned(),
            },
        };
        assert!(matches!(
            replay_event_identity(tick.0, NARRATIVE_INPUT_REPLAY_SEQ, &ordinary),
            Err(ReplayIdentityError::OrdinarySequenceReserved {
                tick: 7,
                seq: NARRATIVE_INPUT_REPLAY_SEQ,
                ..
            })
        ));

        let mut record = scriptbots_core::narrative::NarrativeInputRecordV1::from_summary(
            &TickSummary {
                tick,
                agent_count: 2,
                births: 0,
                deaths: 0,
                total_energy: 2.0,
                average_energy: 1.0,
                average_health: 1.0,
                max_age: 0,
                spike_hits: 1,
            },
            3,
            &ScriptBotsConfig::default(),
        )
        .expect("canonical narrative record");
        let valid_narrative = scriptbots_core::ReplayEvent {
            agent_uid: None,
            position: None,
            counterpart: None,
            counterpart_position: None,
            kind: ReplayEventKind::NarrativeInputV1 { record },
        };
        assert!(matches!(
            replay_event_identity(tick.0 - 1, 0, &valid_narrative),
            Err(ReplayIdentityError::SourceTickAfterEnclosing {
                kind: "narrative",
                source_tick: 7,
                enclosing_tick: 6,
            })
        ));

        record.input.schema_version = 3;
        let narrative = scriptbots_core::ReplayEvent {
            agent_uid: None,
            position: None,
            counterpart: None,
            counterpart_position: None,
            kind: ReplayEventKind::NarrativeInputV1 { record },
        };

        let error = replay_event_identity(tick.0, 0, &narrative)
            .expect_err("unknown narrative versions must be rejected");
        let rendered = error.to_string();
        assert!(rendered.contains("record_schema_version=1"), "{rendered}");
        assert!(rendered.contains("input_schema_version=3"), "{rendered}");
    }

    #[test]
    fn interaction_identity_matches_the_durable_sqlite_domain() {
        let tick = scriptbots_core::Tick(7);
        let interaction = |ordinal| scriptbots_core::ReplayEvent {
            agent_uid: Some(scriptbots_core::AgentUid(1)),
            position: None,
            counterpart: Some(scriptbots_core::AgentUid(2)),
            counterpart_position: None,
            kind: ReplayEventKind::Interaction {
                tick,
                ordinal,
                kind: ReplayInteractionKind::Combat,
                magnitude: 0.5,
            },
        };
        let max_ordinal = (i64::MAX as u64) - INTERACTION_REPLAY_SEQ_BASE;
        assert_eq!(
            replay_event_identity(tick.0, 0, &interaction(max_ordinal))
                .expect("maximum durable interaction identity"),
            (tick.0, i64::MAX as u64)
        );
        assert!(matches!(
            replay_event_identity(tick.0 - 1, 0, &interaction(0)),
            Err(ReplayIdentityError::SourceTickAfterEnclosing {
                kind: "interaction",
                source_tick: 7,
                enclosing_tick: 6,
            })
        ));
        assert!(matches!(
            replay_event_identity(tick.0, 0, &interaction(max_ordinal + 1)),
            Err(ReplayIdentityError::InteractionSequenceOutOfRange {
                tick: 7,
                ordinal,
                seq,
                max,
            }) if ordinal == max_ordinal + 1
                && seq == (i64::MAX as u64) + 1
                && max == i64::MAX as u64
        ));
    }

    #[test]
    #[serial]
    fn headless_replay_finalizes_non_aligned_persistence_tail() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("replay.sqlite");
        let db_str = db_path.to_string_lossy().to_string();

        let config = ScriptBotsConfig {
            world_width: 600,
            world_height: 600,
            food_cell_size: 60,
            persistence_interval: 5,
            history_capacity: 128,
            rng_seed: Some(0xA1B2C3D4),
            ..ScriptBotsConfig::default()
        };

        {
            let mut pipeline =
                StoragePipeline::create_unattributed_file_with_thresholds(&db_str, 1, 1, 1, 1)
                    .expect("pipeline");
            let (mut world, mut persistence) =
                WorldState::with_persistence(config.clone(), Box::new(pipeline.sink()))
                    .expect("world");
            let keys = install_brains(&mut world, BrainPreset::Mixed)
                .expect("install replay-fixture brains");
            seed_agents(&mut world, &keys.population, FounderRecipe::CornerGrid)
                .expect("seed replay-fixture brains");
            for index in 0..16 {
                if index + 1 == 16 {
                    world.request_replay_world_digest();
                }
                persistence
                    .step(&mut world)
                    .expect("durable replay fixture step");
            }
            let finalization = finalize_world_persistence(&mut world, &mut persistence);
            finalize_then_shutdown_storage(finalization, &mut pipeline)
                .expect("durable replay fixture finalization and shutdown");
        }

        let storage = StorageReader::open(&db_str).expect("open storage read-only");
        let mut recorded_events = storage.load_replay_events().expect("load events");
        let max_tick = storage.max_tick().expect("max tick").unwrap_or(0);
        storage.close().expect("close storage reader");
        canonicalize_replay_event_order(&mut recorded_events)
            .expect("durable replay rows must have unique canonical identities");
        assert_eq!(max_tick, 16, "fixture must persist its partial final tail");

        let replay = run_headless_simulation(
            &config,
            max_tick,
            BrainPreset::Mixed,
            FounderRecipe::CornerGrid,
            &[],
            &ReplayMirror::default(),
        )
        .expect("replay run");
        assert_eq!(replay.simulated_ticks, max_tick);
        assert_eq!(
            replay
                .summaries
                .iter()
                .map(|summary| summary.tick.0)
                .collect::<Vec<_>>(),
            [5, 10, 15, 16]
        );
        let narrative_identities = |events: &[PersistedReplayEvent]| {
            events
                .iter()
                .filter_map(|entry| match &entry.event.kind {
                    ReplayEventKind::NarrativeInputV1 { record } => Some((
                        entry.tick,
                        entry.seq,
                        record.input.tick.0,
                        record.record_schema_version,
                        record.input.schema_version,
                    )),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let expected_identities = (1..=16)
            .map(|tick| {
                (
                    tick,
                    NARRATIVE_INPUT_REPLAY_SEQ,
                    tick,
                    scriptbots_core::narrative::NARRATIVE_INPUT_RECORD_V1_SCHEMA_VERSION,
                    scriptbots_core::narrative::NARRATIVE_INPUT_V1_SCHEMA_VERSION,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            narrative_identities(&recorded_events),
            expected_identities,
            "production persistence must retain one exact narrative identity per tick"
        );
        assert_eq!(
            narrative_identities(&replay.events),
            expected_identities,
            "production replay must reconstruct the same narrative identities"
        );
        assert!(
            replay
                .events
                .windows(2)
                .all(|pair| (pair[0].tick, pair[0].seq) <= (pair[1].tick, pair[1].seq)),
            "simulated events must use the same canonical order as durable replay rows"
        );
        let diff = diff_event_stream(&recorded_events, &replay.events);
        assert!(
            diff.is_none(),
            "non-aligned finalization must preserve the complete replay stream: {diff:#?}"
        );
    }

    #[test]
    fn runtime_error_still_commits_exact_partial_tail() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join("runtime-error.sqlite");
        let db_str = db_path.to_string_lossy().to_string();
        let mut pipeline = StoragePipeline::create_unattributed_file_with_thresholds(
            &db_str, 64, 4096, 1024, 1024,
        )
        .expect("pipeline");
        let config = ScriptBotsConfig {
            persistence_interval: 5,
            population_minimum: 0,
            population_spawn_interval: 0,
            rng_seed: Some(0xC105_E0A1),
            ..ScriptBotsConfig::default()
        };
        let (mut initial_world, mut initial_persistence) =
            WorldState::with_persistence(config, Box::new(pipeline.sink())).expect("world");
        initial_persistence
            .step(&mut initial_world)
            .expect("non-boundary tick");
        let world = Arc::new(Mutex::new(initial_world));
        let persistence = Arc::new(Mutex::new(initial_persistence));

        let operation: Result<()> = Err(anyhow::anyhow!("injected renderer failure"));
        let error = finish_with_storage(operation, "runtime", || {
            finalize_and_shutdown_storage(&world, &persistence, &mut pipeline)
        })
        .expect_err("runtime error must survive acknowledged storage cleanup");
        assert!(format!("{error:#}").contains("injected renderer failure"));

        drop(world);
        let reader = StorageReader::open(&db_str).expect("open finalized database");
        assert_eq!(reader.max_tick().expect("read final tick"), Some(1));
        reader.close().expect("close reader");
    }

    #[test]
    fn shutdown_finalization_retries_a_newly_rejected_exact_tail() {
        struct RejectingPersistence {
            remaining_rejections: Arc<std::sync::atomic::AtomicUsize>,
            batches: Arc<Mutex<Vec<scriptbots_core::PersistenceBatch>>>,
        }

        impl WorldPersistence for RejectingPersistence {
            fn on_tick(
                &mut self,
                payload: &scriptbots_core::PersistenceBatch,
            ) -> std::result::Result<(), scriptbots_core::PersistenceAdmissionError> {
                self.batches
                    .lock()
                    .expect("batch log")
                    .push(payload.clone());
                let remaining = self
                    .remaining_rejections
                    .load(std::sync::atomic::Ordering::SeqCst);
                if remaining > 0 {
                    self.remaining_rejections
                        .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    Err(scriptbots_core::PersistenceAdmissionError::new(
                        payload.summary.tick.0,
                        "injected final-tail rejection",
                    ))
                } else {
                    Ok(())
                }
            }
        }

        let make_world = |rejections, batches: Arc<Mutex<Vec<_>>>| {
            let config = ScriptBotsConfig {
                persistence_interval: 5,
                population_minimum: 0,
                population_spawn_interval: 0,
                rng_seed: Some(0xD00D),
                ..ScriptBotsConfig::default()
            };
            WorldState::with_persistence(
                config,
                Box::new(RejectingPersistence {
                    remaining_rejections: Arc::new(std::sync::atomic::AtomicUsize::new(rejections)),
                    batches,
                }),
            )
            .expect("world")
        };

        let accepted_batches = Arc::new(Mutex::new(Vec::new()));
        let (mut accepted, mut accepted_persistence) = make_world(1, Arc::clone(&accepted_batches));
        accepted_persistence
            .step(&mut accepted)
            .expect("non-boundary tick");
        accepted_persistence
            .finalize(&mut accepted)
            .expect_err("first tail admission is rejected and retained");
        let mut disabled = accepted.config().clone();
        disabled.persistence_interval = 0;
        accepted
            .apply_config_update(disabled)
            .expect("disable persistence while the exact tail is retained");
        let finalization = finalize_world_persistence(&mut accepted, &mut accepted_persistence)
            .expect("exact retained final tail should succeed on bounded retry");
        assert!(finalization.admitted_tail);
        assert_eq!(finalization.required_tick, Some(1));
        assert!(!accepted_persistence.has_pending_batch());
        assert!(accepted_persistence.fault().is_none());
        let batches = accepted_batches.lock().expect("accepted batch log");
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].epoch, batches[1].epoch);
        assert_eq!(batches[0].closed, batches[1].closed);
        assert_eq!(batches[0].summary, batches[1].summary);
        assert_eq!(batches[0].metrics, batches[1].metrics);
        assert_eq!(batches[0].events, batches[1].events);
        assert!(batches.iter().all(|batch| batch.agents.is_empty()));
        assert_eq!(batches[0].births, batches[1].births);
        assert_eq!(batches[0].deaths, batches[1].deaths);
        assert_eq!(batches[0].replay_events, batches[1].replay_events);
        drop(batches);

        let rejected_batches = Arc::new(Mutex::new(Vec::new()));
        let (mut rejected, mut rejected_persistence) = make_world(2, Arc::clone(&rejected_batches));
        rejected_persistence
            .step(&mut rejected)
            .expect("non-boundary tick");
        let mut pipeline = StoragePipeline::unattributed_memory().expect("cleanup pipeline");
        let operation: Result<()> = Err(anyhow::anyhow!("injected runtime failure"));
        let error = finish_with_storage(operation, "runtime", || {
            let finalization = finalize_world_persistence(&mut rejected, &mut rejected_persistence);
            finalize_then_shutdown_storage(finalization, &mut pipeline)
        })
        .expect_err("second rejection and runtime error must both remain observable");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("failed to re-admit"));
        assert!(rendered.contains("injected runtime failure"));
        assert!(
            pipeline.shutdown().is_err(),
            "failed finalization must still close the storage worker"
        );
        assert!(rejected_persistence.has_pending_batch());
        assert!(rejected_persistence.fault().is_some());
        let batches = rejected_batches.lock().expect("rejected batch log");
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].epoch, batches[1].epoch);
        assert_eq!(batches[0].closed, batches[1].closed);
        assert_eq!(batches[0].summary, batches[1].summary);
        assert_eq!(batches[0].metrics, batches[1].metrics);
        assert_eq!(batches[0].events, batches[1].events);
        assert!(batches.iter().all(|batch| batch.agents.is_empty()));
        assert_eq!(batches[0].births, batches[1].births);
        assert_eq!(batches[0].deaths, batches[1].deaths);
        assert_eq!(batches[0].replay_events, batches[1].replay_events);
    }

    #[test]
    fn replay_verification_requires_nonempty_event_and_digest_evidence() {
        let error = require_non_vacuous_replay(16, 0, 0, 0, 0)
            .expect_err("empty nonzero replay must not be reported as verified");
        assert!(error.to_string().contains("refused a vacuous nonzero run"));
        assert!(error.to_string().contains("events recorded=0 simulated=0"));
        assert!(error.to_string().contains("digests recorded=0 simulated=0"));

        let missing_digests = require_non_vacuous_replay(16, 1, 1, 0, 0)
            .expect_err("event equality without digest evidence must fail closed");
        assert!(
            missing_digests
                .to_string()
                .contains("digests recorded=0 simulated=0")
        );

        let missing_events = require_non_vacuous_replay(16, 0, 0, 1, 1)
            .expect_err("digest equality without event evidence must fail closed");
        assert!(
            missing_events
                .to_string()
                .contains("events recorded=0 simulated=0")
        );

        require_non_vacuous_replay(16, 1, 1, 1, 1)
            .expect("nonempty event and digest counts satisfy the evidence gate");
        require_non_vacuous_replay(0, 0, 0, 0, 0).expect("a zero-tick replay is not vacuous");
    }

    #[test]
    #[serial]
    fn write_config_honors_format_and_exit_flag() {
        let dir = tempdir().expect("tempdir");
        let output = dir.path().join("effective.toml");
        let mut cli = default_cli();
        cli.write_config = Some(output.clone());
        cli.config_format = ConfigFormat::Toml;
        cli.config_only = true;

        let config = ScriptBotsConfig {
            world_width: 1234,
            world_height: 5678,
            rng_seed: Some(42),
            ..ScriptBotsConfig::default()
        };

        let outcome = maybe_emit_config(&cli, &config)
            .expect("emit config")
            .expect("expected emit outcome");
        assert_eq!(outcome, ConfigEmitOutcome::Exit);

        let written = fs::read_to_string(&output).expect("read output");
        assert!(written.contains("world_width = 1234"));
        assert!(written.contains("rng_seed = 42"));
    }

    #[test]
    #[serial]
    fn rng_seed_cli_override_applies() {
        let mut cli = default_cli();
        cli.rng_seed = Some(2025);
        let config = compose_config(&cli).expect("compose config");
        assert_eq!(config.rng_seed, Some(2025));
    }

    #[test]
    #[serial]
    fn emit_config_continue_when_not_config_only() {
        let dir = tempdir().expect("tempdir");
        let output = dir.path().join("effective.ron");
        let mut cli = default_cli();
        cli.write_config = Some(output.clone());
        cli.config_format = ConfigFormat::Ron;
        cli.config_only = false;

        let config = ScriptBotsConfig::default();

        let outcome = maybe_emit_config(&cli, &config)
            .expect("emit config")
            .expect("expected emit outcome");
        assert_eq!(outcome, ConfigEmitOutcome::Continue);

        let written = fs::read_to_string(&output).expect("read output");
        assert!(written.contains("world_width"));
    }

    fn restore_env(var: &str, previous: Option<String>) {
        unsafe {
            if let Some(value) = previous {
                std::env::set_var(var, value);
            } else {
                std::env::remove_var(var);
            }
        }
    }

    /// Every environment variable the CLI/configuration gatherers read while composing a
    /// scenario. Tests that need deterministic provenance clear all of them: an ambient brain
    /// preset changes the population recipe, while an ambient configuration value adds a
    /// digest-recorded layer statement.
    const CONFIG_ENV_VARS: [&str; 27] = [
        "SCRIPTBOTS_BRAIN",
        "SCRIPTBOTS_RUN_TICKS",
        "SCRIPTBOTS_JOURNAL_STALL_TIMEOUT_SECS",
        "SCRIPTBOTS_CONFIG_OVERRIDES",
        "SCRIPTBOTS_NEUROFLOW_ENABLED",
        "SCRIPTBOTS_NEUROFLOW_HIDDEN",
        "SCRIPTBOTS_NEUROFLOW_ACTIVATION",
        "SCRIPTBOTS_RENDER_TONEMAP",
        "SCRIPTBOTS_RENDER_TONEMAP_BIAS",
        "SCRIPTBOTS_RENDER_AUTO_EXPOSURE",
        "SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_BRIGHTEN",
        "SCRIPTBOTS_RENDER_AUTO_EXPOSURE_SPEED_DARKEN",
        "SCRIPTBOTS_RNG_SEED",
        "SCRIPTBOTS_AUTO_PAUSE_BELOW",
        "SCRIPTBOTS_AUTO_PAUSE_AGE_ABOVE",
        "SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE",
        "SB_WGPU_TONEMAP",
        "SB_WGPU_EXPOSURE",
        "SB_WGPU_BLOOM",
        "SB_WGPU_BLOOM_THRESH",
        "SB_WGPU_BLOOM_INTENSITY",
        "SB_WGPU_VIGNETTE",
        "SB_WGPU_FOG",
        "SB_WGPU_FOG_COLOR",
        "SB_WGPU_FXAA",
        "SCRIPTBOTS_TERMINAL_PALETTE",
        "SCRIPTBOTS_RENDER_QUALITY",
    ];

    fn with_clean_config_env<F: FnOnce()>(f: F) {
        with_env_lock(|| {
            let saved: Vec<(&str, Option<String>)> = CONFIG_ENV_VARS
                .iter()
                .map(|var| (*var, std::env::var(var).ok()))
                .collect();
            for (var, _) in &saved {
                unsafe { std::env::remove_var(var) };
            }
            f();
            for (var, previous) in saved {
                restore_env(var, previous);
            }
        });
    }

    #[test]
    #[serial]
    fn legacy_render_env_maps_onto_typed_schema() {
        with_clean_config_env(|| {
            unsafe {
                std::env::set_var("SB_WGPU_BLOOM", "off");
                std::env::set_var("SB_WGPU_FOG", "med");
                std::env::set_var("SB_WGPU_VIGNETTE", "0.5");
                std::env::set_var("SB_WGPU_FXAA", "on");
                std::env::set_var("SCRIPTBOTS_TERMINAL_PALETTE", "deuteranopia");
            }
            let config = compose_config(&default_cli()).expect("compose with legacy render env");
            let post = config.render.post.expect("post settings materialized");
            assert_eq!(
                post.bloom.map(|bloom| bloom.enabled),
                Some(false),
                "SB_WGPU_BLOOM=off must map onto render.post.bloom.enabled=false"
            );
            assert_eq!(
                post.fog.and_then(|fog| fog.mode),
                Some(scriptbots_core::RenderFogMode::Medium),
            );
            let vignette = post.vignette.expect("vignette materialized");
            assert!(vignette.enabled);
            assert_eq!(vignette.intensity, Some(0.5));
            assert_eq!(
                post.anti_aliasing,
                Some(scriptbots_core::RenderAntiAliasing::Fxaa),
            );
            assert_eq!(
                config.render.palette,
                Some(scriptbots_core::AccessibilityPalette::Deuteranopia),
            );
        });
    }

    #[test]
    #[serial]
    fn typed_render_env_outranks_legacy() {
        with_clean_config_env(|| {
            unsafe {
                std::env::set_var("SB_WGPU_TONEMAP", "agx");
                std::env::set_var("SCRIPTBOTS_RENDER_TONEMAP", "aces");
                std::env::set_var("SB_WGPU_BLOOM_THRESH", "1.5");
            }
            let config = compose_config(&default_cli()).expect("compose with competing env");
            assert_eq!(
                config.render.tonemap_mode,
                Some(RenderTonemapMode::Aces),
                "typed SCRIPTBOTS_RENDER_TONEMAP must outrank legacy SB_WGPU_TONEMAP"
            );
            let bloom = config
                .render
                .post
                .and_then(|post| post.bloom)
                .expect("legacy bloom threshold lands");
            assert_eq!(bloom.threshold, Some(1.5));
        });
    }

    #[test]
    #[serial]
    fn invalid_legacy_render_env_warns_and_skips() {
        with_clean_config_env(|| {
            unsafe {
                std::env::set_var("SB_WGPU_FOG", "soup");
                std::env::set_var("SB_WGPU_BLOOM", "sometimes");
            }
            let config = compose_config(&default_cli()).expect("compose tolerates bad legacy env");
            assert!(
                config.render.post.is_none(),
                "invalid legacy values must be skipped, not merged: {:?}",
                config.render.post
            );
        });
    }

    #[test]
    #[serial]
    fn quality_flag_and_env_precedence() {
        with_clean_config_env(|| {
            unsafe {
                std::env::set_var("SCRIPTBOTS_RENDER_QUALITY", "low");
            }
            let env_only = compose_config(&default_cli()).expect("env quality composes");
            assert_eq!(
                env_only.render.quality,
                Some(scriptbots_core::RenderQuality::Low),
            );

            let cli = AppCli::parse_from(["scriptbots-app", "--quality", "ultra"]);
            let cli_config = compose_config(&cli).expect("cli quality composes");
            assert_eq!(
                cli_config.render.quality,
                Some(scriptbots_core::RenderQuality::Ultra),
                "--quality (CLI layer) must outrank SCRIPTBOTS_RENDER_QUALITY (env layer)"
            );
        });
    }

    #[test]
    fn quality_flag_rejects_unknown_tier() {
        let parsed = AppCli::try_parse_from(["scriptbots-app", "--quality", "ludicrous"]);
        assert!(
            parsed.is_err(),
            "--quality must fail closed on unknown tiers"
        );
    }

    #[test]
    fn insert_dotted_path_merges_nested_objects() {
        let mut map = serde_json::Map::new();
        insert_dotted_path(&mut map, "post.bloom.enabled", JsonValue::Bool(false));
        insert_dotted_path(&mut map, "post.bloom.threshold", serde_json::json!(1.5));
        insert_dotted_path(&mut map, "tonemap_mode", serde_json::json!("aces"));
        let post = map["post"].as_object().expect("post object");
        let bloom = post["bloom"].as_object().expect("bloom object");
        assert_eq!(bloom["enabled"], JsonValue::Bool(false));
        assert_eq!(bloom["threshold"], serde_json::json!(1.5));
        assert_eq!(map["tonemap_mode"], serde_json::json!("aces"));

        // A later insert into the same nested object merges instead of replacing.
        insert_dotted_path(&mut map, "post.fog.mode", serde_json::json!("high"));
        let post = map["post"].as_object().expect("post object persists");
        assert!(post.contains_key("bloom"), "sibling object must survive");
        assert_eq!(post["fog"]["mode"], serde_json::json!("high"));
    }

    #[test]
    #[serial]
    fn env_overrides_apply_expected_settings() {
        with_clean_config_env(|| {
            unsafe {
                std::env::set_var("SCRIPTBOTS_NEUROFLOW_ENABLED", "true");
                std::env::set_var("SCRIPTBOTS_NEUROFLOW_HIDDEN", "64, 32 ,16");
                std::env::set_var("SCRIPTBOTS_NEUROFLOW_ACTIVATION", "relu");
            }

            let config = compose_config(&default_cli()).expect("compose with environment layer");

            assert!(config.neuroflow.enabled);
            assert_eq!(config.neuroflow.hidden_layers, vec![64, 32, 16]);
            assert_eq!(config.neuroflow.activation, NeuroflowActivationKind::Relu);
        });
    }

    #[test]
    #[serial]
    fn a_file_loses_to_the_environment_which_loses_to_the_cli() {
        // The bead's acceptance chain driven through the real composition path: a
        // scenario file that sets `world_width` loses to an environment variable that
        // sets it, which loses to a CLI flag — and every displacement is on the record.
        with_clean_config_env(|| {
            let dir = tempdir().expect("tempdir");
            let file_path = dir.path().join("scenario.toml");
            fs::write(&file_path, b"world_width = 2000\n").expect("write scenario layer");
            unsafe {
                std::env::set_var("SCRIPTBOTS_CONFIG_OVERRIDES", "world_width = 1000");
            }

            let mut cli = default_cli();
            cli.config_layers = vec![file_path];
            cli.set_overrides = vec!["world_width=500".to_owned()];
            let (config, scenario, overrides) =
                compose_config_with_scenario(&cli).expect("compose layered config");

            assert_eq!(
                config.world_width, 500,
                "the CLI names the value for THIS invocation and must win"
            );
            assert_eq!(
                overrides.len(),
                2,
                "both displacements must be on the record: {overrides:?}"
            );
            assert_eq!(overrides[0].path, "world_width");
            assert_eq!(overrides[0].losing_kind, ConfigLayerKind::File);
            assert_eq!(overrides[0].winning_kind, ConfigLayerKind::Environment);
            assert_eq!(overrides[1].path, "world_width");
            assert_eq!(overrides[1].losing_kind, ConfigLayerKind::Environment);
            assert_eq!(overrides[1].winning_kind, ConfigLayerKind::Cli);

            // Every layer that spoke appended a kind-tagged digest, in application
            // order — including the defaults every run starts from.
            let kinds: Vec<&str> = scenario
                .ordered_config_layer_digests
                .iter()
                .map(|entry| entry.split(':').next().unwrap_or(""))
                .collect();
            assert_eq!(kinds, vec!["defaults", "file", "environment", "cli"]);
        });
    }

    #[test]
    #[serial]
    fn a_default_only_run_still_records_the_defaults_digest() {
        with_clean_config_env(|| {
            let (_config, scenario, overrides) =
                compose_config_with_scenario(&default_cli()).expect("compose defaults only");
            assert!(overrides.is_empty(), "nothing spoke, nothing displaced");
            let kinds: Vec<&str> = scenario
                .ordered_config_layer_digests
                .iter()
                .map(|entry| entry.split(':').next().unwrap_or(""))
                .collect();
            assert_eq!(
                kinds,
                vec!["defaults"],
                "a run configured by nothing but the defaults must still name its one layer"
            );
        });
    }

    #[test]
    #[serial]
    fn an_explicit_env_false_displaces_a_file_layer_true() {
        // `SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE=false` is a statement, not an absence: it
        // must displace a scenario file's `true` and appear in the override record.
        with_clean_config_env(|| {
            let dir = tempdir().expect("tempdir");
            let file_path = dir.path().join("spike.toml");
            fs::write(&file_path, b"[control]\nauto_pause_on_spike_hit = true\n")
                .expect("write spike layer");
            unsafe {
                std::env::set_var("SCRIPTBOTS_AUTO_PAUSE_ON_SPIKE", "false");
            }

            let mut cli = default_cli();
            cli.config_layers = vec![file_path];
            let (config, _scenario, overrides) =
                compose_config_with_scenario(&cli).expect("compose spike layers");

            assert!(
                !config.control.auto_pause_on_spike_hit,
                "the explicit environment false must win over the file's true"
            );
            assert_eq!(overrides.len(), 1, "unexpected overrides: {overrides:?}");
            assert_eq!(overrides[0].path, "control.auto_pause_on_spike_hit");
            assert_eq!(overrides[0].losing_kind, ConfigLayerKind::File);
            assert_eq!(overrides[0].winning_kind, ConfigLayerKind::Environment);
        });
    }

    #[test]
    #[serial]
    fn unknown_generic_override_paths_fail_closed() {
        with_clean_config_env(|| {
            // A top-level typo through --set.
            let mut cli = default_cli();
            cli.set_overrides = vec!["world_widht=800".to_owned()];
            let error = compose_config(&cli).expect_err("a typo'd field must not vanish");
            let rendered = format!("{error:#}");
            assert!(
                rendered.contains("world_widht") && rendered.contains("not a configuration field"),
                "the error must name the unknown path: {rendered}"
            );

            // A nested typo through the environment document.
            unsafe {
                std::env::set_var("SCRIPTBOTS_CONFIG_OVERRIDES", "neuroflow.enabld = true");
            }
            let error =
                compose_config(&default_cli()).expect_err("a nested typo'd field must not vanish");
            let rendered = format!("{error:#}");
            assert!(
                rendered.contains("neuroflow.enabld")
                    && rendered.contains("not a configuration field"),
                "the error must name the nested unknown path: {rendered}"
            );
        });
    }

    #[test]
    #[serial]
    fn set_override_rejects_entries_that_name_no_field() {
        with_clean_config_env(|| {
            let mut cli = default_cli();
            cli.set_overrides = vec!["world_width".to_owned()];
            let error = compose_config(&cli).expect_err("PATH without VALUE must fail");
            assert!(
                format!("{error:#}").contains("--set"),
                "the error must name the flag: {error:#}"
            );
        });
    }

    /// Half of all printed run seeds exceed TOML's signed 64-bit integers, so `--set` cannot
    /// carry them; the refusal must name the flag that can, and that flag must accept them.
    #[test]
    #[serial]
    fn set_override_points_unsigned_seeds_at_the_typed_seed_flag() {
        const SEED: u64 = 17_341_985_196_503_452_816;
        with_clean_config_env(|| {
            let mut cli = default_cli();
            cli.set_overrides = vec![format!("rng_seed={SEED}")];
            let error = compose_config(&cli).expect_err("a u64 above i64::MAX is not TOML");
            assert!(
                format!("{error:#}").contains("--rng-seed"),
                "the error must name the flag that accepts the seed: {error:#}"
            );

            let mut cli = default_cli();
            cli.rng_seed = Some(SEED);
            let config = compose_config(&cli).expect("--rng-seed takes the full u64 range");
            assert_eq!(config.rng_seed, Some(SEED));
        });
    }

    #[cfg(feature = "neuro")]
    #[test]
    fn neuroflow_installation_propagates_typed_configuration_error() {
        let mut config = ScriptBotsConfig::default();
        config.neuroflow.enabled = true;
        config.neuroflow.hidden_layers = vec![4, 0, 2];
        let mut world = WorldState::new(config).expect("world accepts adapter-owned settings");
        let before = world.brain_registry().descriptors();

        let error = install_brains(&mut world, BrainPreset::Mixed)
            .expect_err("invalid NeuroFlow dimensions must fail scenario registration");
        let source = error
            .downcast_ref::<scriptbots_brain_neuro::NeuroflowBrainError>()
            .expect("typed NeuroFlow error must remain in the startup error chain");
        assert_eq!(source.field(), Some("hidden_layers[1]"));
        assert!(format!("{error:#}").contains("failed to validate configured"));
        assert_eq!(world.brain_registry().descriptors(), before);
    }

    #[cfg(feature = "neuro")]
    #[test]
    fn single_family_preset_does_not_register_or_validate_neuroflow() {
        let mut config = ScriptBotsConfig::default();
        config.neuroflow.enabled = true;
        config.neuroflow.hidden_layers = vec![4, 0, 2];
        let mut world = WorldState::new(config).expect("world accepts adapter-owned settings");

        let installed = install_brains(&mut world, BrainPreset::Mlp)
            .expect("an explicit MLP-only scenario must not activate NeuroFlow");
        assert_eq!(installed.registered(), 1);
        assert!(installed.withheld.is_empty());
        assert_eq!(
            world.brain_registry().descriptors(),
            vec![(installed.population[0], MlpBrain::KIND.as_str().to_owned())]
        );
    }

    #[cfg(feature = "neuro")]
    #[test]
    #[serial]
    fn invalid_neuroflow_configuration_precedes_storage_reservation() {
        with_env_lock(|| {
            let dir = tempdir().expect("tempdir");
            let path = dir.path().join("must-not-be-reserved.sqlite");
            let previous = std::env::var("SCRIPTBOTS_STORAGE_PATH").ok();
            unsafe {
                std::env::set_var("SCRIPTBOTS_STORAGE_PATH", &path);
            }

            let mut config = ScriptBotsConfig::default();
            config.neuroflow.enabled = true;
            config.neuroflow.hidden_layers = vec![4, 0, 2];
            let error = bootstrap_world(
                config,
                BootstrapRequest {
                    brain_preset: BrainPreset::Mixed,
                    storage_mode: StorageMode::File,
                    thresholds: ThresholdsOverride::default(),
                    bootstrap_ticks: 0,
                    requested_tick_budget: None,
                    thread_policy: resolve_thread_policy(None, None, None, false),
                    scenario: ScenarioIdentityV0::caller_seeded("invalid-neuroflow-test"),
                    config_overrides: Vec::new(),
                    sense_policy: None,
                    sense_provider: None,
                },
            )
            .err()
            .expect("adapter validation must fail before storage setup");
            let path_exists = path.exists();
            restore_env("SCRIPTBOTS_STORAGE_PATH", previous);

            assert!(
                error
                    .downcast_ref::<scriptbots_brain_neuro::NeuroflowBrainError>()
                    .is_some(),
                "typed NeuroFlow error must survive bootstrap context: {error:#}"
            );
            assert!(
                !path_exists,
                "invalid adapter configuration must not reserve the requested run database"
            );
        });
    }

    #[cfg(feature = "neuro")]
    #[test]
    #[serial]
    fn invalid_neuroflow_configuration_precedes_profile_storage_reservation() {
        with_env_lock(|| {
            let dir = tempdir().expect("tempdir");
            let path = dir.path().join("profile-must-not-be-reserved.sqlite");
            let previous = std::env::var("SCRIPTBOTS_STORAGE_PATH").ok();
            unsafe {
                std::env::set_var("SCRIPTBOTS_STORAGE_PATH", &path);
            }

            let mut config = ScriptBotsConfig::default();
            config.neuroflow.enabled = true;
            config.neuroflow.hidden_layers = vec![4, 0, 2];
            let error = profile_world_steps_with_storage(
                &config,
                1,
                BrainPreset::Mixed,
                StorageMode::File,
                ThresholdsOverride::default(),
                resolve_thread_policy(None, None, None, false),
                ScenarioIdentityV0::caller_seeded("invalid-neuroflow-profile-test"),
                Vec::new(),
            )
            .expect_err("adapter validation must fail before profiling storage setup");
            let path_exists = path.exists();
            restore_env("SCRIPTBOTS_STORAGE_PATH", previous);

            assert!(
                error
                    .downcast_ref::<scriptbots_brain_neuro::NeuroflowBrainError>()
                    .is_some(),
                "typed NeuroFlow error must survive profiling context: {error:#}"
            );
            assert!(
                !path_exists,
                "invalid adapter configuration must not reserve a profiling run database"
            );
        });
    }

    #[cfg(feature = "neuro")]
    #[test]
    fn neuroflow_installation_respects_toggle() {
        let expected_protocol_families = 3 + usize::from(cfg!(feature = "brain-ft"));
        let mut config = ScriptBotsConfig::default();
        config.neuroflow.enabled = false;
        let mut world = WorldState::new(config).expect("world");
        let keys = install_brains(&mut world, BrainPreset::Mixed).expect("install baseline brains");
        assert_eq!(
            keys.registered(),
            expected_protocol_families,
            "NeuroFlow brain should not register when disabled"
        );
        assert_eq!(keys.population.len(), expected_protocol_families);
        assert!(keys.withheld.is_empty());
        for key in &keys.population {
            assert!(world.brain_registry().is_protocol_family(*key));
            assert!(world.brain_registry().family(*key).is_some());
        }

        let mut config_enabled = ScriptBotsConfig::default();
        config_enabled.neuroflow.enabled = true;
        config_enabled.neuroflow.hidden_layers = vec![12, 6];
        config_enabled.neuroflow.activation = NeuroflowActivationKind::Sigmoid;
        config_enabled.rng_seed = Some(99);
        let mut world_enabled = WorldState::new(config_enabled.clone()).expect("world");
        let keys_enabled = install_brains(&mut world_enabled, BrainPreset::Mixed)
            .expect("install enabled NeuroFlow brain");
        assert_eq!(
            keys_enabled.registered(),
            expected_protocol_families + 1,
            "expected every compiled protocol family plus explicitly selectable NeuroFlow"
        );
        assert_eq!(
            keys_enabled.population.len(),
            expected_protocol_families,
            "NeuroFlow has no protocol codec and must not enter the founding population"
        );
        for key in &keys_enabled.population {
            assert!(world_enabled.brain_registry().is_protocol_family(*key));
            assert!(world_enabled.brain_registry().family(*key).is_some());
        }

        let (neuro_label, neuro_key) = keys_enabled
            .withheld
            .iter()
            .find(|(label, _)| label.contains("neuroflow"))
            .expect("enabled NeuroFlow must be registered but withheld");
        let neuro_key = *neuro_key;
        assert_eq!(
            neuro_label.as_str(),
            scriptbots_brain_neuro::NeuroflowBrain::KIND.as_str()
        );
        assert!(!world_enabled.brain_registry().is_protocol_family(neuro_key));
        assert!(world_enabled.brain_registry().family(neuro_key).is_none());
        let agent_id = world_enabled
            .try_spawn_agent(AgentData::default())
            .expect("default agent is finite");
        assert!(
            world_enabled
                .bind_agent_brain(agent_id, neuro_key)
                .expect("construct enabled NeuroFlow runner")
        );
        world_enabled
            .step()
            .expect("enabled NeuroFlow simulation step");
        let outputs_one = world_enabled.agent_runtime(agent_id).unwrap().outputs;

        let mut world_repeat = WorldState::new(config_enabled).expect("world");
        let keys_repeat = install_brains(&mut world_repeat, BrainPreset::Mixed)
            .expect("install repeat NeuroFlow brain");
        assert_eq!(keys_repeat.registered(), expected_protocol_families + 1);
        assert_eq!(keys_repeat.population.len(), expected_protocol_families);
        let neuro_repeat = keys_repeat
            .withheld
            .iter()
            .find(|(label, _)| label.contains("neuroflow"))
            .map(|(_, key)| *key)
            .expect("repeat NeuroFlow registration must remain withheld");
        assert!(
            !world_repeat
                .brain_registry()
                .is_protocol_family(neuro_repeat)
        );
        assert!(world_repeat.brain_registry().family(neuro_repeat).is_none());
        let agent_repeat = world_repeat
            .try_spawn_agent(AgentData::default())
            .expect("default agent is finite");
        assert!(
            world_repeat
                .bind_agent_brain(agent_repeat, neuro_repeat)
                .expect("construct repeat NeuroFlow runner")
        );
        world_repeat
            .step()
            .expect("repeat NeuroFlow simulation step");
        let outputs_two = world_repeat.agent_runtime(agent_repeat).unwrap().outputs;

        assert_eq!(
            outputs_one, outputs_two,
            "NeuroFlow outputs should be deterministic for same seed"
        );
    }

    fn replay_culling_fixture() -> (ScriptBotsConfig, MapArtifact) {
        use scriptbots_core::{TerrainKind, TerrainLayer};
        let config = ScriptBotsConfig {
            rng_seed: Some(42),
            persistence_interval: 3,
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            closed: true,
            // The wrapped founder grid overlaps; isolate map deaths from spike combat.
            spike_damage: 0.0,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            ..ScriptBotsConfig::default()
        };
        let generated = RuleBasedMapGenerator::new(scriptbots_core::default_tileset_spec())
            .unwrap()
            .generate(10, 10, 20, 42)
            .unwrap();
        let mut tiles = generated.terrain().tiles().to_vec();
        for tile in &mut tiles {
            tile.kind = TerrainKind::DeepWater;
        }
        let artifact = MapArtifact::new(
            TerrainLayer::from_tiles(10, 10, 20, tiles).unwrap(),
            None,
            None,
            None,
            None,
            generated.metadata().clone(),
        )
        .unwrap();
        (config, artifact)
    }

    #[test]
    fn replay_culling_fixture_excludes_tick_combat_deaths() {
        use scriptbots_core::DeathCause;

        let (config, _) = replay_culling_fixture();
        for combat_enabled in [false, true] {
            let mut config = config.clone();
            if combat_enabled {
                config.spike_damage = ScriptBotsConfig::default().spike_damage;
            }
            let (mut world, mut recording) =
                WorldState::with_persistence(config, Box::new(NullPersistence)).unwrap();
            let brains = install_brains(&mut world, BrainPreset::Mlp)
                .unwrap()
                .population;
            seed_agents(&mut world, &brains, FounderRecipe::CornerGrid).unwrap();
            let founders = world.agents().len();
            assert!(founders > 0);
            let completion = recording.step_outcome(&mut world).unwrap();
            assert!(completion.fault.is_none());
            if combat_enabled {
                assert!(!completion.outcome.deaths.is_empty());
                assert!(completion.outcome.deaths.iter().all(|death| {
                    matches!(
                        death.cause,
                        DeathCause::CombatCarnivore | DeathCause::CombatHerbivore
                    )
                }));
                assert!(world.agents().len() < founders);
            } else {
                assert!(completion.outcome.deaths.is_empty());
                assert_eq!(world.agents().len(), founders);
            }
        }
    }

    #[test]
    fn replay_map_culling_applies_before_recorded_flush_and_final_cut() {
        use scriptbots_core::{ControlCommand, ExistingAgentPolicy};

        let (config, artifact) = replay_culling_fixture();
        for horizon in [1, 2] {
            let mut mirror = ReplayMirror {
                flush_ticks: BTreeSet::from([1]),
                operator_commands: BTreeMap::from([(
                    1,
                    vec![
                        ReplayOperatorCommand::World(ControlCommand::ApplyMap {
                            artifact: Box::new(artifact.clone()),
                            existing_agent_policy: ExistingAgentPolicy::CullIncompatible,
                        }),
                        ReplayOperatorCommand::FlushPersistence,
                    ],
                )]),
                ..ReplayMirror::default()
            };
            let culled = run_headless_simulation(
                &config,
                horizon,
                BrainPreset::Mlp,
                FounderRecipe::CornerGrid,
                &[],
                &mirror,
            )
            .expect("replay recorded cull before sealing");
            let (mut oracle, mut recording) =
                WorldState::with_persistence(config.clone(), Box::new(NullPersistence)).unwrap();
            let brains = install_brains(&mut oracle, BrainPreset::Mlp)
                .unwrap()
                .population;
            seed_agents(&mut oracle, &brains, FounderRecipe::CornerGrid).unwrap();
            recording.step(&mut oracle).unwrap();
            assert!(!oracle.agents().is_empty());
            scriptbots_core::apply_control_command(
                &mut oracle,
                ControlCommand::ApplyMap {
                    artifact: Box::new(artifact.clone()),
                    existing_agent_policy: ExistingAgentPolicy::CullIncompatible,
                },
            )
            .unwrap();
            recording.finalize(&mut oracle).unwrap();
            if horizon == 2 {
                recording.step(&mut oracle).unwrap();
            }
            assert_eq!(culled.final_digest, oracle.world_digest_v1().unwrap());
            assert_eq!(culled.summaries.last().unwrap().agent_count, 0);
            mirror.operator_commands.get_mut(&1).unwrap()[0] =
                ReplayOperatorCommand::World(ControlCommand::ApplyMap {
                    artifact: Box::new(artifact.clone()),
                    existing_agent_policy: ExistingAgentPolicy::Retain,
                });
            let retained = run_headless_simulation(
                &config,
                horizon,
                BrainPreset::Mlp,
                FounderRecipe::CornerGrid,
                &[],
                &mirror,
            )
            .expect("retain control");
            assert!(retained.summaries.last().unwrap().agent_count > 0);
            assert_ne!(retained.final_digest, culled.final_digest);
        }
    }

    #[test]
    fn replay_map_after_flush_preserves_the_pre_map_digest() {
        use scriptbots_core::ControlCommand;

        let (config, artifact) = replay_culling_fixture();
        let (mut oracle, mut recording) =
            WorldState::with_persistence(config.clone(), Box::new(NullPersistence)).unwrap();
        let brains = install_brains(&mut oracle, BrainPreset::Mlp)
            .unwrap()
            .population;
        seed_agents(&mut oracle, &brains, FounderRecipe::CornerGrid).unwrap();
        oracle.request_replay_world_digest();
        recording.step(&mut oracle).unwrap();
        let before_flush = oracle.world_digest_v1().unwrap();
        recording.finalize(&mut oracle).unwrap();
        let before_map = oracle.world_digest_v1().unwrap();
        assert_ne!(before_flush.origins, before_map.origins);
        let mut projected = before_flush;
        projected.origins.clone_from(&before_map.origins);
        projected.overall.clone_from(&before_map.overall);
        assert_eq!(projected, before_map);
        let command = ControlCommand::ApplyMap {
            artifact: Box::new(artifact),
            existing_agent_policy: scriptbots_core::ExistingAgentPolicy::Retain,
        };
        scriptbots_core::apply_control_command(&mut oracle, command.clone()).unwrap();
        assert_ne!(oracle.world_digest_v1().unwrap(), before_map);
        recording.step(&mut oracle).unwrap();
        let mirror = ReplayMirror {
            digest_ticks: Some(BTreeSet::from([1])),
            flush_ticks: BTreeSet::from([1]),
            operator_commands: BTreeMap::from([(
                1,
                vec![
                    ReplayOperatorCommand::FlushPersistence,
                    ReplayOperatorCommand::World(command.clone()),
                ],
            )]),
        };
        let replay = run_headless_simulation(
            &config,
            2,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &mirror,
        )
        .expect("replay post-flush retain command");
        assert_eq!(replay.final_digest, oracle.world_digest_v1().unwrap());
        let digests: Vec<_> = replay
            .events
            .iter()
            .filter_map(|entry| match &entry.event.kind {
                ReplayEventKind::WorldDigest { overall } if entry.tick == 1 => Some(overall),
                _ => None,
            })
            .collect();
        assert_eq!(
            digests,
            vec![&before_map.overall],
            "the recorded digest must precede the post-flush map change"
        );
        let wrong_order = ReplayMirror {
            digest_ticks: Some(BTreeSet::from([1])),
            flush_ticks: BTreeSet::from([1]),
            operator_commands: BTreeMap::from([(
                1,
                vec![
                    ReplayOperatorCommand::World(command),
                    ReplayOperatorCommand::FlushPersistence,
                ],
            )]),
        };
        let reordered = run_headless_simulation(
            &config,
            2,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &wrong_order,
        )
        .expect("map-before-flush negative control");
        let reordered_digests: Vec<_> = reordered
            .events
            .iter()
            .filter_map(|entry| match &entry.event.kind {
                ReplayEventKind::WorldDigest { overall } if entry.tick == 1 => Some(overall),
                _ => None,
            })
            .collect();
        assert_eq!(reordered_digests.len(), 1);
        assert_ne!(reordered_digests, digests);
        assert_eq!(reordered.final_digest, replay.final_digest);
    }

    fn submit_durable_replay_command(
        port: &mut impl HostPort,
        id: scriptbots_runtime::CommandId,
        command: scriptbots_runtime::HostCommand,
    ) -> Result<()> {
        use scriptbots_runtime::{ApplicationState, CommandEnvelope, JournalState};
        use std::time::Duration;

        port.submit(CommandEnvelope::new(id, command))?;
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let status = port.command_status(id)?.expect("submitted command");
            if status.journal() == &JournalState::Durable {
                assert!(matches!(status.application(), ApplicationState::Applied(_)));
                return Ok(());
            }
            assert!(
                Instant::now() < deadline,
                "command did not settle: {status:?}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn bounded_replay_keeps_the_verified_prefix_before_an_unsupported_migration() -> Result<()> {
        use scriptbots_runtime::{CommandId, HostCommand};

        let directory = tempdir()?;
        let database = directory.path().join("prefix-before-migration.sqlite");
        let path = database.to_str().expect("temporary UTF-8 path");
        let mut pipeline = StoragePipeline::create_unattributed_file(path)?;
        let (mut config, _) = replay_culling_fixture();
        config.persistence_interval = 1;
        config.replay_event_tick_cap = 128;
        let (mut world, persistence) =
            WorldState::with_persistence(config.clone(), Box::new(pipeline.sink()))?;
        let brains = install_brains(&mut world, BrainPreset::Mlp)?.population;
        seed_agents(&mut world, &brains, FounderRecipe::CornerGrid)?;
        let handle = world.agents().iter_handles().next().expect("founder");
        let agent_uid = world.agent_uid(handle).expect("founder UID");
        let session = HostSessionId::new(71);
        let journal = pipeline.journal_port(session, Default::default())?;
        let host = HostThread::spawn_with_bootstrap(
            session,
            world,
            persistence,
            Box::new(journal),
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..HostCoreOptions::default()
            },
            ChannelHostOptions::default(),
            HostBootstrap::default(),
        )?;
        let mut port = host.port();
        for id in 1..=3 {
            port.request_replay_world_digest()?;
            submit_durable_replay_command(&mut port, CommandId::new(id), HostCommand::Step)?;
            if id == 1 {
                pipeline.checkpoint_writer().record_host(
                    "before-migration",
                    &port.capture_host_checkpoint_v1()?,
                    &serde_json::json!({}),
                )?;
            }
        }
        submit_durable_replay_command(
            &mut port,
            CommandId::new(4),
            HostCommand::Emigrate { agent_uid },
        )?;
        submit_durable_replay_command(&mut port, CommandId::new(5), HostCommand::Shutdown)?;
        drop(port);
        host.join()?.final_digest?;
        pipeline.shutdown()?;

        let mut cli = AppCli::try_parse_from(["scriptbots-app", "--replay-db", path])?;
        for checkpoint_start in [false, true] {
            cli.checkpoint_start = checkpoint_start;
            cli.tick_limit = Some(2);
            cli.brain = BrainPreset::Mlp;
            run_replay_cli(&cli, &config, FounderRecipe::CornerGrid, &[])?;
            for limit in [Some(3), None] {
                cli.tick_limit = limit;
                let error = run_replay_cli(&cli, &config, FounderRecipe::CornerGrid, &[])
                    .expect_err("the applied migration at tick 3 is in scope");
                assert!(format!("{error:#}").contains("migrated agents between islands at tick 3"));
            }
        }
        Ok(())
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the real file owner proves the exact captured cut, post-capture commands, replay equivalence and independent boundary refusals together"
    )]
    fn checkpoint_start_replay_preserves_same_tick_commands_after_the_host_cut() -> Result<()> {
        use scriptbots_core::ControlCommand;
        use scriptbots_runtime::{
            CommandId, HostCommand, HostLifecycle, ShutdownCommitRequirement,
        };

        let directory = tempdir()?;
        let database = directory.path().join("same-tick-checkpoint-replay.sqlite");
        let path = database.to_str().expect("temporary UTF-8 path");
        let mut pipeline = StoragePipeline::create_unattributed_file(path)?;
        let (mut config, _) = replay_culling_fixture();
        config.persistence_interval = 1;
        config.archive_enabled = true;
        config.archive_interval = 1;
        config.archive_min_lifetime_ticks = 1;
        config.selection_mode = scriptbots_core::EvolutionSelectionMode::Novelty;
        config.communication_scramble = true;
        config.communication_scramble_seed = Some(0x6370_7265);
        let (mut world, persistence) =
            WorldState::with_persistence(config.clone(), Box::new(pipeline.sink()))?;
        let width = world.terrain().width();
        let height = world.terrain().height();
        let cells = world.terrain().tiles().len();
        let map = MapArtifact::new(
            world.terrain().clone(),
            Some(scriptbots_core::ScalarField::new(
                width,
                height,
                vec![0.25; cells],
            )?),
            Some(scriptbots_core::ScalarField::new(
                width,
                height,
                vec![0.9; cells],
            )?),
            None,
            None,
            scriptbots_core::MapArtifactMetadata {
                generator: scriptbots_core::MapGeneratorKind::RuleBased,
                tileset_id: "checkpoint-replay-auxiliary-science".to_owned(),
                tileset_hash: 1,
                seed: 42,
                width,
                height,
                attempt_count: 1,
                succeeded_on: 1,
                generated_at_epoch_ms: 0,
            },
        )?;
        world.apply_map_artifact(&map)?;
        let brains = install_brains(&mut world, BrainPreset::Mlp)?.population;
        seed_agents(&mut world, &brains, FounderRecipe::CornerGrid)?;
        let agent = world
            .agents()
            .iter_handles()
            .next()
            .expect("nonempty MLP world");
        let agent_uid = world.agent_uid(agent).expect("stable founder identity");
        let session = HostSessionId::new(0x6370_7265);
        let journal = pipeline.journal_port(session, Default::default())?;
        let pending_patch = serde_json::json!({"food_growth_rate": 0.03});
        let host = HostThread::spawn_with_bootstrap(
            session,
            world,
            persistence,
            Box::new(journal),
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..HostCoreOptions::default()
            },
            ChannelHostOptions::default(),
            HostBootstrap {
                schedule: vec![
                    ScheduledConfigPatch::new(
                        1,
                        scriptbots_core::Tick::zero(),
                        serde_json::json!({"food_growth_rate": 0.1}),
                    )
                    .map_err(anyhow::Error::msg)?,
                    ScheduledConfigPatch::new(2, scriptbots_core::Tick(1), pending_patch.clone())
                        .map_err(anyhow::Error::msg)?,
                ],
                ..HostBootstrap::default()
            },
        )?;
        let mut port = host.port();
        submit_durable_replay_command(&mut port, CommandId::new(1), HostCommand::Step)?;
        let before = ControlCommand::AdjustAgentMutationRates {
            agent_uid,
            delta_primary: 0.01,
            delta_secondary: 0.02,
        };
        submit_durable_replay_command(
            &mut port,
            CommandId::new(2),
            HostCommand::try_from(before.clone())?,
        )?;
        let checkpoint = port.capture_host_checkpoint_v1()?;
        assert_eq!(checkpoint.tick().0, 1);
        assert!(checkpoint.world_checkpoint().agent_count() > 0);
        let pending_statement =
            ScheduledConfigPatch::new(2, scriptbots_core::Tick(1), pending_patch)
                .map_err(anyhow::Error::msg)?;
        assert_eq!(
            checkpoint.remaining_schedule(),
            Some(std::slice::from_ref(&pending_statement)),
            "the saved owner retains only its unapplied scheduled suffix"
        );
        pipeline.checkpoint_writer().record_host(
            "before-same-tick-command",
            &checkpoint,
            &serde_json::json!({"source": "same_tick_replay_regression"}),
        )?;
        // Higher ordinal at the same tick. Its science bytes predate the later
        // operator commands but cannot identify their shared journal boundary.
        pipeline.checkpoint_writer().record(
            "same-tick-science-only",
            checkpoint.world_checkpoint(),
            &serde_json::json!({}),
        )?;
        let cli = AppCli::try_parse_from([
            "scriptbots-app",
            "--replay-db",
            path,
            "--brain",
            "mlp",
            "--checkpoint-start",
            "--tick-limit",
            "2",
        ])?;
        let live_error = run_replay_cli(&cli, &config, FounderRecipe::CornerGrid, &[])
            .expect_err("a live writer cannot supply an immutable checkpoint/journal join");
        assert!(format!("{live_error:#}").contains("finished run"));

        let after = ControlCommand::AdjustAgentMutationRates {
            agent_uid,
            delta_primary: 0.03,
            delta_secondary: 0.04,
        };
        submit_durable_replay_command(
            &mut port,
            CommandId::new(3),
            HostCommand::try_from(after.clone())?,
        )?;
        let mut operator_config = config.clone();
        operator_config.food_growth_rate = 0.2;
        let config_command = ControlCommand::UpdateConfig(Box::new(operator_config));
        submit_durable_replay_command(
            &mut port,
            CommandId::new(4),
            HostCommand::try_from(config_command.clone())?,
        )?;
        assert_eq!(port.snapshot_after(None)?.unwrap().world.tick, 1);
        port.request_replay_world_digest()?;
        submit_durable_replay_command(&mut port, CommandId::new(5), HostCommand::Step)?;
        submit_durable_replay_command(&mut port, CommandId::new(6), HostCommand::Shutdown)?;
        drop(port);
        let observed = host.join()?;
        assert_eq!(observed.snapshot.lifecycle, HostLifecycle::Stopped);
        let final_digest = observed.final_digest?;
        pipeline.shutdown()?;

        let reader = StorageReader::open_finished(path)?;
        assert_eq!(
            reader.load_latest_checkpoint_before(2)?.expect("later science row").checkpoint_id,
            "same-tick-science-only",
        );
        let history = recorded_input_history(&reader, None)?;
        assert!(history.has_host_journal);
        let all_commands = history.operator_commands;
        assert_eq!(
            all_commands[&1]
                .iter()
                .filter(|command| matches!(command, ReplayOperatorCommand::World(_)))
                .cloned()
                .collect::<Vec<_>>(),
            [
                ReplayOperatorCommand::World(before),
                ReplayOperatorCommand::World(after.clone()),
                ReplayOperatorCommand::World(config_command.clone()),
            ]
        );
        let cut = checkpoint.journal_cut();
        let commands = recorded_input_history(&reader, Some((1, cut)))?.operator_commands;
        assert_eq!(
            commands[&1],
            [
                ReplayOperatorCommand::World(after),
                ReplayOperatorCommand::World(config_command),
                ReplayOperatorCommand::ScheduledConfigPatch(pending_statement.clone()),
            ],
            "same-tick operator config applies before the scheduled patch at the next Step"
        );

        let progress = reader
            .host_journal_session_conformance_page(
                session,
                None,
                1,
                scriptbots_storage::MAX_HOST_JOURNAL_ARCHIVE_BYTES,
            )?
            .progress;
        for (tick, invalid_cut) in [
            (
                1,
                scriptbots_runtime::HostJournalCutV1 {
                    session_id: HostSessionId::new(session.get() + 1),
                    ..cut
                },
            ),
            (2, cut),
            (
                1,
                scriptbots_runtime::HostJournalCutV1 {
                    last_journal_sequence: progress.journal.durable + 1,
                    ..cut
                },
            ),
            (
                1,
                scriptbots_runtime::HostJournalCutV1 {
                    last_scientific_event_sequence: progress.events.durable + 1,
                    ..cut
                },
            ),
            (
                1,
                scriptbots_runtime::HostJournalCutV1 {
                    commitment_requirement: ShutdownCommitRequirement::CommittedVolatile,
                    ..cut
                },
            ),
        ] {
            assert!(
                recorded_input_history(&reader, Some((tick, invalid_cut))).is_err(),
                "foreign, impossible or weaker checkpoint cut must refuse: {tick}, {invalid_cut:?}"
            );
        }
        let mut recorded = reader.load_replay_events()?;
        let batch_ticks = reader.summary_ticks()?;
        reader.close()?;
        canonicalize_replay_event_order(&mut recorded)?;
        recorded.retain(|event| event.tick > 1);
        assert!(
            recorded
                .iter()
                .any(|event| matches!(event.event.kind, ReplayEventKind::WorldDigest { .. }))
        );
        let mut mirror = ReplayMirror {
            digest_ticks: Some(recorded_digest_ticks(&recorded, 2)),
            flush_ticks: recorded_flush_ticks(&batch_ticks, &config, 2),
            operator_commands: commands,
        };
        let source = ReplayCheckpointSource::Host(Box::new(checkpoint.clone()));
        let mut missing_schedule = mirror.clone();
        missing_schedule
            .operator_commands
            .get_mut(&1)
            .unwrap()
            .retain(|action| !matches!(action, ReplayOperatorCommand::ScheduledConfigPatch(_)));
        assert!(
            source
                .validate_recorded_schedule(&missing_schedule, 2)
                .is_err(),
            "an unapplied recorded suffix cannot silently cross a due schedule boundary"
        );
        let mut forged_schedule = mirror.clone();
        for action in forged_schedule.operator_commands.get_mut(&1).unwrap() {
            if let ReplayOperatorCommand::ScheduledConfigPatch(statement) = action {
                statement.sequence += 1;
            }
        }
        assert!(
            source
                .validate_recorded_schedule(&forged_schedule, 2)
                .is_err(),
            "equal patch contents do not excuse a different scheduled identity"
        );
        let replay = run_headless_simulation_from_checkpoint(
            &source,
            &config,
            2,
            &[ScenarioInterventionV1 {
                tick: 1,
                set: serde_json::json!({"food_growth_rate": 0.9}),
            }],
            &mirror,
        )?;
        assert_eq!(replay.simulated_ticks, 1);
        assert_eq!(replay.final_digest, final_digest);
        assert_eq!(replay.events, recorded);
        run_replay_cli(&cli, &config, FounderRecipe::CornerGrid, &[])?;

        // Swapping the actual config/schedule journal order changes the future.
        // This negative control does not commute as a mutation-only fixture would.
        let mut wrong_order = mirror.clone();
        wrong_order
            .operator_commands
            .get_mut(&1)
            .unwrap()
            .swap(1, 2);
        let reordered =
            run_headless_simulation_from_checkpoint(&source, &config, 2, &[], &wrong_order)?;
        assert_ne!(reordered.final_digest, final_digest);
        assert_ne!(reordered.events, recorded);

        // Omitting only the post-capture mutation still changes the observed future.
        mirror
            .operator_commands
            .get_mut(&1)
            .unwrap()
            .retain(|action| {
                !matches!(
                    action,
                    ReplayOperatorCommand::World(ControlCommand::AdjustAgentMutationRates { .. })
                )
            });
        let missing_command = run_headless_simulation_from_checkpoint(
            &ReplayCheckpointSource::Host(Box::new(checkpoint.clone())),
            &config,
            2,
            &[],
            &mirror,
        )?;
        assert_ne!(missing_command.final_digest, final_digest);
        assert_ne!(missing_command.events, recorded);
        Ok(())
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner recording independently exercises genesis ordering, full-source cadence and cursor, conflicting launch inputs, and a noncommuting negative control"
    )]
    fn replay_uses_recorded_schedules_registry_and_nonunit_persistence_cuts() -> Result<()> {
        use scriptbots_runtime::{CommandId, HostCommand};

        let directory = tempdir()?;
        let database = directory
            .path()
            .join("recorded-cadence-and-schedule.sqlite");
        let path = database.to_str().expect("temporary UTF-8 path");
        let mut pipeline = StoragePipeline::create_unattributed_file(path)?;
        let (mut config, _) = replay_culling_fixture();
        config.replay_event_tick_cap = 0;
        let (mut world, persistence) =
            WorldState::with_persistence(config.clone(), Box::new(pipeline.sink()))?;
        let brains = install_brains(&mut world, BrainPreset::Mlp)?.population;
        seed_agents(&mut world, &brains, FounderRecipe::CornerGrid)?;
        let agent = world.agents().iter_handles().next().expect("seeded agent");
        let agent_uid = world.agent_uid(agent).expect("stable founder identity");
        let session = HostSessionId::new(0x6361_6465);
        let journal = pipeline.journal_port(session, Default::default())?;
        let host = HostThread::spawn_with_bootstrap(
            session,
            world,
            persistence,
            Box::new(journal),
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..HostCoreOptions::default()
            },
            ChannelHostOptions::default(),
            HostBootstrap {
                schedule: vec![
                    ScheduledConfigPatch::new(
                        1,
                        scriptbots_core::Tick(0),
                        serde_json::json!({"food_growth_rate": 0.1}),
                    )
                    .map_err(anyhow::Error::msg)?,
                    ScheduledConfigPatch::new(
                        2,
                        scriptbots_core::Tick(1),
                        serde_json::json!({"food_growth_rate": 0.03}),
                    )
                    .map_err(anyhow::Error::msg)?,
                ],
                ..HostBootstrap::default()
            },
        )?;
        let mut port = host.port();
        submit_durable_replay_command(&mut port, CommandId::new(1), HostCommand::Step)?;
        submit_durable_replay_command(&mut port, CommandId::new(2), HostCommand::FlushPersistence)?;
        let mut operator_config = config.clone();
        operator_config.food_growth_rate = 0.2;
        operator_config.replay_event_tick_cap = 128;
        submit_durable_replay_command(
            &mut port,
            CommandId::new(3),
            HostCommand::UpdateConfig(Box::new(operator_config)),
        )?;
        // Capture after UpdateConfig: a later command cannot repair an incorrect
        // persistence binding made from the caller's launch settings.
        let checkpoint = port.capture_host_checkpoint_v1()?;
        assert_eq!(checkpoint.config().persistence_interval, 3);
        assert_eq!(
            checkpoint.world_checkpoint().config().persistence_interval,
            0
        );
        assert_eq!(
            checkpoint.persistence_last_admitted_tick(),
            Some(scriptbots_core::Tick(1))
        );
        pipeline.checkpoint_writer().record_host(
            "cadence-source",
            &checkpoint,
            &serde_json::json!({"source": "recorded-native-replay-regression"}),
        )?;
        // An immediate repeated flush must retain the already-admitted cut.
        submit_durable_replay_command(&mut port, CommandId::new(4), HostCommand::FlushPersistence)?;
        for tick in 2_u64..=4 {
            port.request_replay_world_digest()?;
            submit_durable_replay_command(
                &mut port,
                CommandId::new(u128::from(tick) + 10),
                HostCommand::Step,
            )?;
            if tick == 2 {
                submit_durable_replay_command(
                    &mut port,
                    CommandId::new(20),
                    HostCommand::AdjustAgentMutationRates {
                        agent_uid,
                        delta_primary: 0.07,
                        delta_secondary: 0.08,
                    },
                )?;
                submit_durable_replay_command(
                    &mut port,
                    CommandId::new(21),
                    HostCommand::FlushPersistence,
                )?;
            }
        }
        submit_durable_replay_command(&mut port, CommandId::new(30), HostCommand::Shutdown)?;
        drop(port);
        let final_digest = host.join()?.final_digest?;
        pipeline.shutdown()?;

        let reader = StorageReader::open_finished(path)?;
        let mut recorded = reader.load_replay_events()?;
        canonicalize_replay_event_order(&mut recorded)?;
        let batch_ticks = reader.summary_ticks()?;
        assert_eq!(batch_ticks, [1, 2, 3, 4]);
        assert!(recorded.iter().any(|entry| {
            entry.tick == 1 && matches!(entry.event.kind, ReplayEventKind::NarrativeInputV1 { .. })
        }));
        let first_action = recorded
            .iter()
            .find(|entry| matches!(entry.event.kind, ReplayEventKind::Action { .. }));
        assert_eq!(first_action.map(|entry| entry.tick), Some(2));
        let history = recorded_input_history(&reader, None)?;
        assert!(history.has_host_journal);
        assert!(matches!(
            history.operator_commands[&1].as_slice(),
            [
                ReplayOperatorCommand::FlushPersistence,
                ReplayOperatorCommand::World(_),
                ReplayOperatorCommand::FlushPersistence,
                ReplayOperatorCommand::ScheduledConfigPatch(_)
            ]
        ));
        let digest_ticks = Some(recorded_digest_ticks(&recorded, 4));
        let genesis_mirror = ReplayMirror {
            digest_ticks: digest_ticks.clone(),
            flush_ticks: recorded_flush_ticks(&batch_ticks, &config, 4),
            operator_commands: history.operator_commands,
        };
        let genesis = run_headless_simulation(
            &config,
            4,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &genesis_mirror,
        )?;
        assert_eq!(genesis.final_digest, final_digest);
        assert_eq!(genesis.events, recorded);

        let mut conflicting_launch = config.clone();
        conflicting_launch.persistence_interval = 1;
        conflicting_launch.replay_event_tick_cap = 1;
        conflicting_launch.rng_seed = Some(999);
        let source = ReplayCheckpointSource::Host(Box::new(checkpoint.clone()));
        let mut restored = source.restore_world()?;
        let binding = source.bind_restored_persistence(
            &mut restored,
            Box::new(NullPersistence),
            &conflicting_launch,
        )?;
        assert_eq!(binding.last_admitted_tick(), Some(scriptbots_core::Tick(1)));
        assert_eq!(restored.config().persistence_interval, 3);
        assert_eq!(restored.config().replay_event_tick_cap, 128);
        let mirror = ReplayMirror {
            digest_ticks,
            flush_ticks: recorded_flush_ticks(
                &batch_ticks,
                source.recording_config(&conflicting_launch),
                4,
            ),
            operator_commands: recorded_input_history(
                &reader,
                Some((1, checkpoint.journal_cut())),
            )?
            .operator_commands,
        };
        reader.close()?;
        let resumed =
            run_headless_simulation_from_checkpoint(&source, &conflicting_launch, 4, &[], &mirror)?;
        assert_eq!(resumed.final_digest, final_digest);
        assert_eq!(
            resumed.events,
            recorded
                .iter()
                .filter(|entry| entry.tick > 1)
                .cloned()
                .collect::<Vec<_>>()
        );
        assert_eq!(
            resumed
                .summaries
                .iter()
                .map(|summary| summary.tick.0)
                .collect::<Vec<_>>(),
            [2, 3, 4]
        );

        let invented_recipe = [ScenarioInterventionV1 {
            tick: 1,
            set: serde_json::json!({"food_growth_rate": 0.9}),
        }];
        let mut cli = AppCli::try_parse_from([
            "scriptbots-app",
            "--replay-db",
            path,
            "--brain",
            "mlp",
            "--tick-limit",
            "4",
        ])?;
        run_replay_cli(&cli, &config, FounderRecipe::CornerGrid, &invented_recipe)?;
        cli.checkpoint_start = true;
        cli.brain = BrainPreset::Mixed;
        run_replay_cli(
            &cli,
            &conflicting_launch,
            FounderRecipe::Spread,
            &invented_recipe,
        )?;

        // Moving the scheduled patch before the operator config is the old
        // genesis behavior. Both updates apply, but the independently recorded
        // final world and replay events must distinguish their actual order.
        let mut reordered = genesis_mirror;
        reordered.operator_commands.get_mut(&1).unwrap().swap(1, 3);
        let wrong = run_headless_simulation(
            &config,
            4,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &reordered,
        )?;
        assert_ne!(wrong.final_digest, final_digest);
        assert_ne!(wrong.events, recorded);
        Ok(())
    }

    #[test]
    fn replay_map_journal_preserves_flush_between_same_tick_maps() -> Result<()> {
        use scriptbots_core::{ControlCommand, ExistingAgentPolicy};
        use scriptbots_runtime::{CommandId, HostCommand, HostLifecycle};

        let directory = tempdir()?;
        let database = directory.path().join("ordered-map-journal.sqlite");
        let path = database.to_str().expect("temporary UTF-8 path");
        let mut pipeline = StoragePipeline::create_unattributed_file(path)?;
        let (config, water) = replay_culling_fixture();
        let land = RuleBasedMapGenerator::new(default_tileset_spec())?.generate(10, 10, 20, 43)?;
        let (mut world, persistence) =
            WorldState::with_persistence(config.clone(), Box::new(pipeline.sink()))?;
        let brains = install_brains(&mut world, BrainPreset::Mlp)?.population;
        seed_agents(&mut world, &brains, FounderRecipe::CornerGrid)?;
        let founders = world.agents().len();
        assert!(founders > 0);
        let session = HostSessionId::new(0x6d61_7066);
        let journal = pipeline.journal_port(session, Default::default())?;
        let host = HostThread::spawn(
            session,
            world,
            persistence,
            Box::new(journal),
            HostCoreOptions {
                initial_playback: PlaybackSnapshot {
                    paused: true,
                    speed_multiplier: 1.0,
                },
                ..HostCoreOptions::default()
            },
            ChannelHostOptions::default(),
        )?;
        let mut port = host.port();
        let cull = ControlCommand::ApplyMap {
            artifact: Box::new(water),
            existing_agent_policy: ExistingAgentPolicy::CullIncompatible,
        };
        let retain = ControlCommand::ApplyMap {
            artifact: Box::new(land),
            existing_agent_policy: ExistingAgentPolicy::Retain,
        };
        let commands = [
            HostCommand::Step,
            HostCommand::try_from(cull.clone())?,
            HostCommand::FlushPersistence,
            HostCommand::try_from(retain.clone())?,
            HostCommand::Step,
            HostCommand::Shutdown,
        ];
        for (index, command) in commands.into_iter().enumerate() {
            let id = CommandId::new(u128::try_from(index + 1)?);
            submit_durable_replay_command(&mut port, id, command)?;
            if index == 0 {
                let snapshot = port.snapshot_after(None)?.expect("completed first tick");
                assert_eq!(snapshot.world.agents.len(), founders);
            }
        }
        drop(port);
        let observed = host.join()?;
        assert_eq!(observed.snapshot.lifecycle, HostLifecycle::Stopped);
        let final_digest = observed.final_digest?;
        pipeline.shutdown()?;
        let reader = StorageReader::open_finished(path)?;
        let history = recorded_input_history(&reader, None)?;
        assert!(
            history.has_host_journal,
            "a journal also owns an empty schedule"
        );
        let operator_commands = history.operator_commands;
        assert_eq!(
            operator_commands[&1],
            [
                ReplayOperatorCommand::World(cull),
                ReplayOperatorCommand::FlushPersistence,
                ReplayOperatorCommand::World(retain),
            ]
        );
        let mut recorded = reader.load_replay_events()?;
        let batch_ticks = reader.summary_ticks()?;
        assert_eq!(batch_ticks, [1, 2]);
        let deaths = reader.load_ancestry_deaths()?;
        assert!(!deaths.is_empty());
        assert_eq!(deaths.len(), founders);
        assert!(deaths.iter().all(|death| {
            death.tick.0 == 1 && death.cause == scriptbots_core::DeathCause::MapIncompatible
        }));
        reader.close()?;
        canonicalize_replay_event_order(&mut recorded)?;
        let mirror = ReplayMirror {
            digest_ticks: Some(recorded_digest_ticks(&recorded, 2)),
            flush_ticks: recorded_flush_ticks(&batch_ticks, &config, 2),
            operator_commands,
        };
        let replay = run_headless_simulation(
            &config,
            2,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &mirror,
        )?;
        assert_eq!(replay.final_digest, final_digest);
        assert_eq!(replay.events, recorded);
        assert_eq!(replay.summaries.len(), batch_ticks.len());
        assert!(
            replay
                .summaries
                .iter()
                .all(|summary| summary.agent_count == 0)
        );
        Ok(())
    }

    #[test]
    fn run_headless_simulation_from_checkpoint_replays_cull_before_sealing() {
        use scriptbots_core::{ControlCommand, ExistingAgentPolicy, Tick};

        let (config, artifact) = replay_culling_fixture();
        let (mut oracle, mut recording) =
            WorldState::with_persistence(config.clone(), Box::new(NullPersistence)).unwrap();
        let brains = install_brains(&mut oracle, BrainPreset::Mlp)
            .unwrap()
            .population;
        seed_agents(&mut oracle, &brains, FounderRecipe::CornerGrid).unwrap();
        recording.step(&mut oracle).unwrap();
        recording.finalize(&mut oracle).unwrap();
        let checkpoint = oracle
            .capture_checkpoint_quiescent()
            .expect("recorded checkpoint tick one");
        assert_eq!(checkpoint.tick(), Tick(1));
        recording.step(&mut oracle).unwrap();
        assert!(!oracle.agents().is_empty());
        let command = ControlCommand::ApplyMap {
            artifact: Box::new(artifact),
            existing_agent_policy: ExistingAgentPolicy::CullIncompatible,
        };
        scriptbots_core::apply_control_command(&mut oracle, command.clone()).unwrap();
        recording.finalize(&mut oracle).unwrap();
        let mirror = ReplayMirror {
            flush_ticks: BTreeSet::from([2]),
            operator_commands: BTreeMap::from([(
                2,
                vec![
                    ReplayOperatorCommand::World(command),
                    ReplayOperatorCommand::FlushPersistence,
                ],
            )]),
            ..ReplayMirror::default()
        };
        for horizon in [2, 3] {
            if horizon == 3 {
                recording.step(&mut oracle).unwrap();
            }
            let resumed = run_headless_simulation_from_checkpoint(
                &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
                &config,
                horizon,
                &[],
                &mirror,
            )
            .expect("restored replay culls at a later open cut");
            assert_eq!(resumed.final_digest, oracle.world_digest_v1().unwrap());
            assert_eq!(resumed.summaries.last().unwrap().agent_count, 0);
            let binding_cut = ReplayMirror {
                flush_ticks: mirror.flush_ticks.clone(),
                operator_commands: BTreeMap::from([(1, mirror.operator_commands[&2].clone())]),
                ..ReplayMirror::default()
            };
            let refused = run_headless_simulation_from_checkpoint(
                &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
                &config,
                horizon,
                &[],
                &binding_cut,
            )
            .expect_err("restored binding cut cannot retire prior lives");
            assert!(
                format!("{refused:#}").contains("recorded tick after persistence binding"),
                "wrong restored refusal: {refused:#}"
            );
        }
    }

    #[test]
    fn run_headless_simulation_from_checkpoint_matches_uninterrupted_run() {
        let config = ScriptBotsConfig {
            rng_seed: Some(1337),
            persistence_interval: 0,
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            ..ScriptBotsConfig::default()
        };

        // 1. Run uninterrupted simulation for 20 ticks.
        let uninterrupted = run_headless_simulation(
            &config,
            20,
            BrainPreset::Mlp,
            FounderRecipe::CornerGrid,
            &[],
            &ReplayMirror::default(),
        )
        .expect("uninterrupted simulation should succeed");
        assert_eq!(uninterrupted.simulated_ticks, 20);

        // 2. Run initial phase without persistence up to tick 10 and capture checkpoint.
        let mut seed_world = WorldState::new(config.clone()).expect("seed world");
        let brain_keys = install_brains(&mut seed_world, BrainPreset::Mlp)
            .expect("install brains")
            .population;
        seed_agents(&mut seed_world, &brain_keys, FounderRecipe::CornerGrid).expect("seed agents");
        for _ in 0..10 {
            seed_world.step().expect("step seed world");
        }
        let checkpoint = seed_world
            .checkpoint_v1()
            .expect("capture tick 10 checkpoint");
        assert_eq!(checkpoint.tick().0, 10);
        assert!(checkpoint.agent_count() > 0);

        // 3. Resume from tick 10 up to tick 20.
        let resumed = run_headless_simulation_from_checkpoint(
            &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
            &config,
            20,
            &[],
            &ReplayMirror::default(),
        )
        .expect("resumed simulation from checkpoint should succeed");
        assert_eq!(resumed.simulated_ticks, 10);
        assert_eq!(
            resumed.final_digest, uninterrupted.final_digest,
            "final digest of resumed simulation must match uninterrupted run exactly"
        );

        // Events emitted after tick 10 must match identically.
        let expected_events: Vec<_> = uninterrupted
            .events
            .iter()
            .filter(|e| e.tick > 10)
            .cloned()
            .collect();
        assert_eq!(resumed.events.len(), expected_events.len());
        for (i, (res, exp)) in resumed
            .events
            .iter()
            .zip(expected_events.iter())
            .enumerate()
        {
            assert_eq!(res.tick, exp.tick, "tick mismatch at event {i}");
            assert_eq!(res.seq, exp.seq, "seq mismatch at event {i}");
            assert_eq!(res.event.kind, exp.event.kind, "kind mismatch at event {i}");
        }

        // A raw checkpoint uses the supplied recording policy until the next operator update.
        let quiet = ScriptBotsConfig {
            persistence_interval: 1,
            replay_event_tick_cap: 0,
            ..config.clone()
        };
        let enabled = ScriptBotsConfig {
            replay_event_tick_cap: 8,
            ..quiet.clone()
        };
        let activation = ReplayMirror {
            operator_commands: BTreeMap::from([(
                11,
                vec![ReplayOperatorCommand::World(
                    scriptbots_core::ControlCommand::UpdateConfig(Box::new(enabled)),
                )],
            )]),
            ..ReplayMirror::default()
        };
        let activated = run_headless_simulation_from_checkpoint(
            &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
            &quiet,
            12,
            &[],
            &activation,
        )
        .expect("enable capture after a disabled checkpoint boundary");
        assert!(activated.events.iter().any(|entry| {
            entry.tick == 11 && matches!(entry.event.kind, ReplayEventKind::NarrativeInputV1 { .. })
        }));
        let first_action = activated
            .events
            .iter()
            .find(|entry| matches!(entry.event.kind, ReplayEventKind::Action { .. }));
        assert_eq!(first_action.map(|entry| entry.tick), Some(12));
        assert!(activated.events.iter().any(|entry| {
            entry.tick == 12 && matches!(entry.event.kind, ReplayEventKind::WorldDigest { .. })
        }));

        // Negative controls:
        // A. Attempting to resume when checkpoint is already at tick_limit must fail.
        let err_equal = run_headless_simulation_from_checkpoint(
            &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
            &config,
            10,
            &[],
            &ReplayMirror::default(),
        );
        assert!(err_equal.is_err());
        assert!(
            err_equal
                .unwrap_err()
                .to_string()
                .contains("already at or past requested tick limit")
        );

        // B. Attempting to resume when checkpoint is past tick_limit must fail.
        let err_past = run_headless_simulation_from_checkpoint(
            &ReplayCheckpointSource::Science(Box::new(checkpoint.clone())),
            &config,
            5,
            &[],
            &ReplayMirror::default(),
        );
        assert!(err_past.is_err());
    }

    #[test]
    fn run_replay_cli_with_checkpoint_start_and_missing_checkpoint_negative() {
        use scriptbots_storage::Storage;
        use tempfile::tempdir;

        let temp_dir = tempdir().expect("temp dir");
        let db_path = temp_dir.path().join("replay_test.sqlite");
        let db_display = db_path.display().to_string();

        let config = ScriptBotsConfig {
            rng_seed: Some(2026),
            persistence_interval: 1,
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            ..ScriptBotsConfig::default()
        };

        // Create a real storage run without any checkpoint.
        let storage =
            Storage::create_unattributed_file_with_thresholds(&db_display, 64, 4096, 1024, 1024)
                .expect("create storage");
        storage.close().expect("close storage");

        let reader = StorageReader::open_finished(&db_display).expect("legacy finished run");
        let history = recorded_input_history(&reader, None).expect("no host input history");
        assert!(!history.has_host_journal);
        assert!(history.operator_commands.is_empty());
        reader.close().expect("close legacy reader");

        let cli = AppCli::try_parse_from([
            "scriptbots-app",
            "--replay-db",
            &db_display,
            "--checkpoint-start",
            "--tick-limit",
            "10",
        ])
        .expect("parse cli");

        let result = run_replay_cli(&cli, &config, FounderRecipe::Spread, &[]);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains(
                "--checkpoint-start requested, but database contains no valid checkpoint"
            ),
            "expected refusal on missing checkpoint, got: {err_msg}"
        );
    }
}
