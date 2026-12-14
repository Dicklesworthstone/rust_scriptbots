//! Recorded island runs, optional deterministic migration and offline reports.

mod pedigree;

pub use pedigree::{TraceArchipelagoArgs, trace_archipelago};

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use scriptbots_core::{
    PersistenceBatch, ReplayEventKind, ScriptBotsConfig, WorldState, WorldStateError,
};
use scriptbots_runtime::archipelago::{
    ArchipelagoCheckpointV1, MAX_ARCHIPELAGO_CHECKPOINT_BYTES, MAX_ARCHIPELAGO_SCHEDULE_BYTES,
    MAX_ARCHIPELAGO_SCHEDULE_PATCHES,
};
use scriptbots_runtime::migrator::EmigrantSelectionRule;
use scriptbots_runtime::{
    Archipelago, ArchipelagoConfig, ArchipelagoMigration, EventJournalReader, HostCheckpointError,
    HostCoreOptions, HostJournalCutV1, HostSessionId, IslandId, IslandSpec, JournalAdmission,
    JournalBatch, JournalBatchId, JournalPort, JournalReceipt, RunId, ScheduledConfigPatch,
    ShutdownCommitRequirement, Topology, VolatileJournal, VolatileJournalCheckpointV1,
};
use scriptbots_storage::{
    ArchipelagoBarrierSink, ArchipelagoMigrationRecord, PersistedReplayEvent, PersistedTick,
    RunManifestRecord, Storage, StorageReader,
};
use serde::{Deserialize, Serialize};

use crate::persisted_replay::{canonicalize_replay_event_order, replay_event_identity};
use crate::{
    BrainPreset, BuildProvenanceV0, FounderRecipe, RunManifestV3, ScenarioIdentityV0,
    create_brain_registry_for_config, install_brains, resolve_scheduled_config_patch,
    seed_founders,
};

const MAX_CAPTURE_BYTES: usize = 64 * 1024 * 1024;
const MAX_RECORDED_TICKS: u64 = 10_000_000;
const MAX_REPLAY_EVENTS: usize = 262_144;
const MAX_REPLAY_EVENT_BYTES: usize = 64 * 1024 * 1024;
const REPLAY_READ_PAGE: usize = 256;
const REPLAY_PAGE_BYTES: usize = 1024 * 1024;
const MAX_REPLAY_MIGRATIONS: usize = 262_144;
const MAX_REPLAY_GRID_CELLS: u64 = 1_048_576;
const MAX_REPLAY_POPULATION: usize = 100_000;
const SCENARIO_SCHEDULE_CONTRACT: &str = "scriptbots.owner-config-schedule.v1";

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MigrationSelection {
    Random,
    Fittest,
    Youngest,
    Wanderer,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MigrationConnections {
    Ring,
    FullyConnected,
    Custom,
}

fn parse_migration_edge(value: &str) -> Result<(IslandId, IslandId), String> {
    let (a, b) = value
        .split_once(':')
        .ok_or("expected two island IDs as A:B")?;
    let parse = |id: &str| {
        id.parse::<u32>()
            .map(IslandId)
            .map_err(|_| format!("invalid island ID {id:?}"))
    };
    let (a, b) = (parse(a)?, parse(b)?);
    Ok((a.min(b), a.max(b)))
}

/// The manifest uses one sorted representation of each bidirectional corridor.
/// Islands absent from this list participate in every barrier but remain isolated.
fn validate_custom_edges(edges: &[(IslandId, IslandId)], island_count: usize) -> Result<()> {
    ensure!(
        !edges.is_empty(),
        "custom migration requires at least one --migration-edge A:B"
    );
    for &(low, high) in edges {
        ensure!(
            low < high,
            "migration edge {}:{} requires two distinct islands in ascending order",
            low.0,
            high.0
        );
        ensure!(
            (high.0 as usize) < island_count,
            "migration edge endpoint {} is outside the configured islands",
            high.0
        );
    }
    ensure!(
        edges.windows(2).all(|pair| pair[0] < pair[1]),
        "custom migration edges must be unique and sorted"
    );
    Ok(())
}

/// Optional policies for recorded islands; migration is disabled unless requested.
#[derive(Args, Debug, Clone, Default)]
pub struct RecordedArchipelagoOptions {
    /// Save a complete portable owner checkpoint after the final recorded barrier.
    #[arg(
        long = "archipelago-checkpoint",
        value_name = "FILE",
        requires = "run_archipelago"
    )]
    checkpoint_out: Option<PathBuf>,
    /// Per-island scenario overlay, repeatable as ID:JSON_OR_PATH.
    #[arg(long = "island-overlay", value_name = "ID:SPEC", action = clap::ArgAction::Append)]
    island_overlays: Vec<String>,
    /// Migrate every N recorded ticks (positive; requires at least two islands).
    #[arg(long, value_name = "N", requires = "archipelago_launch")]
    migration_interval: Option<NonZeroU64>,
    /// Emigrants per directed edge per migration (default: 1).
    #[arg(long, value_name = "N", requires = "migration_interval")]
    migration_emigrants: Option<NonZeroU32>,
    /// Emigrant selection (default: fittest).
    #[arg(long, value_enum, requires = "migration_interval")]
    migration_selection: Option<MigrationSelection>,
    /// Bidirectional island connectivity (default: ring, or custom with --migration-edge).
    #[arg(long, value_enum, requires = "migration_interval")]
    migration_topology: Option<MigrationConnections>,
    /// Connect two island IDs in both directions; repeat for each custom corridor.
    /// Islands with no incident corridor remain isolated.
    #[arg(long = "migration-edge", value_name = "A:B", requires = "migration_interval", value_parser = parse_migration_edge)]
    migration_edges: Vec<(IslandId, IslandId)>,
}

impl RecordedArchipelagoOptions {
    /// Resolve requested island treatments once, before constructing the owners.
    ///
    /// # Errors
    /// Refuses invalid, duplicate, or out-of-range island overlays.
    pub fn island_specs(
        &self,
        config: &ScriptBotsConfig,
        island_count: u32,
    ) -> Result<Vec<IslandSpec>> {
        let mut parsed_overlays = BTreeMap::new();
        for spec in &self.island_overlays {
            let (id, val) = parse_island_overlay(spec)?;
            ensure!(
                id < island_count,
                "overlay island {id} is outside the configured islands"
            );
            ensure!(
                parsed_overlays.insert(id, val).is_none(),
                "duplicate overlay for island {id}"
            );
        }
        (0..island_count)
            .map(|id| {
                let label = format!("island-{id}");
                if let Some(overlay) = parsed_overlays.get(&id) {
                    IslandSpec::with_overlay(IslandId(id), label, config, overlay)
                        .with_context(|| format!("failed to apply overlay for island {id}"))
                } else {
                    Ok(IslandSpec::new(IslandId(id), label, config.clone()))
                }
            })
            .collect()
    }

    fn migration_policy(
        &self,
        island_count: u32,
    ) -> Result<(Topology, Option<ArchipelagoMigration>)> {
        let Some(interval) = self.migration_interval else {
            ensure!(
                self.migration_emigrants.is_none()
                    && self.migration_selection.is_none()
                    && self.migration_topology.is_none()
                    && self.migration_edges.is_empty(),
                "migration settings require --migration-interval"
            );
            return Ok((Topology::Custom(Vec::new()), None));
        };
        let (topology, migration) = self.enabled_migration_policy(island_count, interval)?;
        Ok((topology, Some(migration)))
    }

    /// Resolve the same graph, cadence, selection rule and cohort size as the recorder.
    /// With no explicit cadence the check exercises four migration barriers when possible.
    ///
    /// # Errors
    /// Refuses invalid graphs and checks too short to observe a migration.
    pub fn check_migration_policy(
        &self,
        island_count: u32,
        ticks: NonZeroU64,
    ) -> Result<(Topology, ArchipelagoMigration)> {
        let interval = self
            .migration_interval
            .unwrap_or_else(|| NonZeroU64::new(ticks.get() / 4).unwrap_or(NonZeroU64::MIN));
        ensure!(
            interval <= ticks,
            "migration interval {interval} exceeds the requested {ticks} ticks"
        );
        self.enabled_migration_policy(island_count, interval)
    }

    fn enabled_migration_policy(
        &self,
        island_count: u32,
        interval: NonZeroU64,
    ) -> Result<(Topology, ArchipelagoMigration)> {
        ensure!(island_count >= 2, "migration requires at least two islands");
        let topology = match self
            .migration_topology
            .unwrap_or(if self.migration_edges.is_empty() {
                MigrationConnections::Ring
            } else {
                MigrationConnections::Custom
            }) {
            MigrationConnections::Custom => {
                let mut edges = self.migration_edges.clone();
                edges.sort_unstable();
                validate_custom_edges(&edges, usize::try_from(island_count)?)?;
                Topology::Custom(edges)
            }
            _ if !self.migration_edges.is_empty() => {
                bail!("--migration-edge requires a custom migration topology")
            }
            MigrationConnections::Ring => Topology::Ring,
            MigrationConnections::FullyConnected => Topology::FullyConnected,
        };
        let selection_rule = match self
            .migration_selection
            .unwrap_or(MigrationSelection::Fittest)
        {
            MigrationSelection::Random => EmigrantSelectionRule::Random,
            MigrationSelection::Fittest => EmigrantSelectionRule::Fittest,
            MigrationSelection::Youngest => EmigrantSelectionRule::Youngest,
            MigrationSelection::Wanderer => EmigrantSelectionRule::Wanderer,
        };
        Ok((
            topology,
            ArchipelagoMigration {
                interval_ticks: interval.get(),
                emigrants_per_edge: usize::try_from(
                    self.migration_emigrants.map_or(1, NonZeroU32::get),
                )?,
                selection_rule,
            },
        ))
    }
}

#[derive(Default)]
struct BarrierCapture {
    batches: BTreeMap<IslandId, (JournalBatchId, Arc<PersistenceBatch>)>,
    bytes: usize,
}

/// The host journal commits to bounded live memory. Science is persisted separately,
/// only after every island reaches the barrier; no receipt here claims database durability.
struct IslandCaptureJournal {
    island: IslandId,
    capture: Rc<RefCell<BarrierCapture>>,
    journal: VolatileJournal,
}

impl JournalPort for IslandCaptureJournal {
    fn capture_volatile_checkpoint_v1(
        &self,
        session_id: HostSessionId,
    ) -> Result<VolatileJournalCheckpointV1, HostCheckpointError> {
        self.journal.capture_volatile_checkpoint_v1(session_id)
    }

    fn continuation_cut(&self) -> Option<HostJournalCutV1> {
        self.journal.continuation_cut()
    }

    fn try_admit(&mut self, batch: &Arc<JournalBatch>) -> JournalAdmission {
        let mut capture = self.capture.borrow_mut();
        if let Some(payload) = batch.persistence() {
            if let Some((identity, retained)) = capture.batches.get(&self.island) {
                if *identity != batch.id() {
                    return JournalAdmission::Full {
                        batch_id: batch.id(),
                        capacity: 1,
                    };
                }
                if !Arc::ptr_eq(retained, payload) {
                    return JournalAdmission::Closed {
                        batch_id: batch.id(),
                    };
                }
            } else if batch.retained_bytes() > MAX_CAPTURE_BYTES.saturating_sub(capture.bytes) {
                return JournalAdmission::Full {
                    batch_id: batch.id(),
                    capacity: MAX_CAPTURE_BYTES,
                };
            }
        }
        let admission = self.journal.try_admit(batch);
        if matches!(admission, JournalAdmission::Accepted { .. })
            && let Some(payload) = batch.persistence()
            && !capture.batches.contains_key(&self.island)
        {
            capture.bytes += batch.retained_bytes();
            capture
                .batches
                .insert(self.island, (batch.id(), Arc::clone(payload)));
        }
        admission
    }

    fn poll_receipts(&mut self, limit: usize) -> Vec<JournalReceipt> {
        self.journal.poll_receipts(limit)
    }

    fn event_reader(&self, session: HostSessionId) -> Option<Arc<dyn EventJournalReader>> {
        self.journal.event_reader(session)
    }

    fn shutdown_commit_requirement(&self) -> ShutdownCommitRequirement {
        ShutdownCommitRequirement::CommittedVolatile
    }
}

/// Parse a CLI island overlay argument in `ID:JSON_OR_PATH` format.
pub fn parse_island_overlay(spec: &str) -> Result<(u32, serde_json::Value)> {
    let (id_str, rest) = spec
        .split_once(':')
        .context("expected island overlay format ID:JSON_OR_PATH")?;
    let id: u32 = id_str
        .trim()
        .parse()
        .with_context(|| format!("invalid island id '{id_str}' in overlay spec"))?;
    let rest = rest.trim();
    let value = if rest.starts_with('{') {
        serde_json::from_str(rest)
            .with_context(|| format!("invalid overlay JSON for island {id}: '{rest}'"))?
    } else {
        let content = fs::read_to_string(rest)
            .with_context(|| format!("failed to read overlay file '{rest}' for island {id}"))?;
        if rest.ends_with(".toml") {
            let toml_val: toml::Value = toml::from_str(&content)
                .with_context(|| format!("invalid overlay TOML in '{rest}'"))?;
            serde_json::to_value(toml_val)
                .with_context(|| format!("failed to convert TOML overlay '{rest}' to JSON"))?
        } else {
            serde_json::from_str(&content)
                .with_context(|| format!("invalid overlay JSON in '{rest}'"))?
        }
    };
    Ok((id, value))
}

/// Construct each island using the application's brain installation and founder recipe.
///
/// # Errors
/// Returns an error if the archipelago configuration, brain installation, or founder seeding fails.
pub fn build_seeded_archipelago(
    config: ArchipelagoConfig,
    preset: BrainPreset,
    founders: FounderRecipe,
    journals: impl FnMut(&scriptbots_runtime::archipelago::IslandMeta) -> Option<Box<dyn JournalPort>>,
) -> Result<Archipelago> {
    let mut construction_error = None;
    let constructed = Archipelago::with_factories(
        config,
        |meta| {
            let result = (|| -> Result<WorldState> {
                let mut world = WorldState::new(meta.effective_config.clone())?;
                let installed = install_brains(&mut world, preset)?;
                seed_founders(&mut world, installed.population(), founders)?;
                Ok(world)
            })();
            result.map_err(|error| {
                // Preserve the full application error across the runtime's typed core
                // factory boundary. Construction aborts at this first failing island.
                construction_error = Some(error.context(format!("construct island {}", meta.id.0)));
                WorldStateError::InvalidConfig("application brain/founder construction failed")
            })
        },
        journals,
    );
    if let Some(error) = construction_error {
        return Err(error);
    }
    constructed.context("construct archipelago")
}

fn scenario_schedule(scenario: &ScenarioIdentityV0) -> Result<Vec<ScheduledConfigPatch>> {
    ensure!(
        scenario.bootstrap_ticks == 0,
        "archipelago runs require zero bootstrap ticks"
    );
    ensure!(
        scenario.interventions.len() <= MAX_ARCHIPELAGO_SCHEDULE_PATCHES,
        "archipelago scenario exceeds its scheduled patch count limit"
    );
    let mut ordered = scenario.interventions.iter().collect::<Vec<_>>();
    // Stable sorting preserves document order for multiple patches at one boundary.
    ordered.sort_by_key(|patch| patch.tick);
    let schedule = ordered
        .into_iter()
        .enumerate()
        .map(|(index, patch)| {
            let sequence = u64::try_from(index)?
                .checked_add(1)
                .context("archipelago scenario schedule identity exhausted")?;
            ScheduledConfigPatch::new(sequence, scriptbots_core::Tick(patch.tick), patch.set.clone())
                .map_err(anyhow::Error::msg)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        serde_json::to_vec(&schedule)?.len() <= MAX_ARCHIPELAGO_SCHEDULE_BYTES,
        "archipelago scenario exceeds its scheduled input byte limit"
    );
    Ok(schedule)
}

/// Install the scenario in every island owner before its first drive.
///
/// Patches use completed-tick boundaries and stable document order, including
/// tick zero. Each patch resolves against that island's current configuration.
/// Nonzero bootstrap and unsupported live configuration changes refuse admission.
/// No schedule is installed for an empty scenario, preserving the legacy owner cut.
pub fn install_archipelago_scenario_schedule(
    archipelago: &mut Archipelago,
    scenario: &ScenarioIdentityV0,
) -> Result<()> {
    let schedule = scenario_schedule(scenario)?;
    if !schedule.is_empty() {
        archipelago
            .install_schedule(schedule, resolve_scheduled_config_patch)
            .context("admit archipelago scenario schedule")?;
    }
    Ok(())
}

fn resolve_recorded_archipelago_patch(
    current: &ScriptBotsConfig,
    patch: &serde_json::Value,
) -> Result<ScriptBotsConfig, String> {
    let resolved = resolve_scheduled_config_patch(current, patch)?;
    if resolved.persistence_interval != 1 || resolved.replay_event_tick_cap == 0 {
        return Err(
            "recorded archipelago schedule must preserve persistence_interval=1 and per-tick replay capture"
                .to_owned(),
        );
    }
    Ok(resolved)
}

fn validate_recorded_configurations(configs: &[(IslandId, ScriptBotsConfig)]) -> Result<()> {
    let mut grid_cells = 0_u64;
    let mut population_floors = 0_usize;
    let mut spawn_counts = 0_usize;
    for (id, config) in configs {
        config.validate()?;
        ensure!(
            config.rng_seed.is_some()
                && config.persistence_interval == 1
                && config.replay_event_tick_cap > 0,
            "island {} requires a seed, persistence_interval=1 and per-tick replay capture",
            id.0
        );
        grid_cells = grid_cells
            .checked_add(
                u64::from(config.world_width / config.food_cell_size)
                    * u64::from(config.world_height / config.food_cell_size),
            )
            .context("archipelago scenario grid budget overflowed")?;
        if !config.closed {
            population_floors = population_floors
                .checked_add(config.population_minimum)
                .context("archipelago scenario population-floor budget overflowed")?;
            if config.population_spawn_interval != 0 {
                spawn_counts = spawn_counts
                    .checked_add(usize::try_from(config.population_spawn_count)?)
                    .context("archipelago scenario population-spawn budget overflowed")?;
            }
        }
    }
    ensure!(
        grid_cells <= MAX_REPLAY_GRID_CELLS
            && population_floors <= MAX_REPLAY_POPULATION
            && spawn_counts <= MAX_REPLAY_POPULATION,
        "archipelago scenario exceeds its replay grid or population admission bound"
    );
    Ok(())
}

fn install_recorded_scenario_schedule(
    archipelago: &mut Archipelago,
    scenario: &ScenarioIdentityV0,
) -> Result<()> {
    let schedule = scenario_schedule(scenario)?;
    let mut configs = archipelago
        .islands()
        .map(|island| (island.id, island.effective_config.clone()))
        .collect::<Vec<_>>();
    validate_recorded_configurations(&configs)?;
    // Preflight the entire finite input, including the suffix after this recording's
    // horizon: that suffix is retained for portable continuation, not discarded.
    for patch in &schedule {
        let value = patch.decode_patch().map_err(anyhow::Error::msg)?;
        for (id, config) in &mut configs {
            *config = resolve_recorded_archipelago_patch(config, &value)
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("island {} scheduled patch {}", id.0, patch.sequence))?;
        }
        validate_recorded_configurations(&configs)?;
    }
    if !schedule.is_empty() {
        archipelago
            .install_schedule(schedule, resolve_recorded_archipelago_patch)
            .context("admit recorded archipelago scenario schedule")?;
    }
    Ok(())
}

fn validate_primary_launch(archipelago: &Archipelago, manifest: &RunManifestV3) -> Result<()> {
    let observed = archipelago.with_island_world(IslandId(0), |world| {
        RunManifestV3::from_world_with_provenance(
            manifest.identity.clone(),
            manifest.scenario.clone(),
            world,
            manifest.build.clone(),
        )
    })??;
    let declared = serde_json::to_value(manifest)?;
    let observed = serde_json::to_value(observed)?;
    for field in [
        "root_seed",
        "random_streams",
        "agent_substream_protocol",
        "agent_rng_counters",
        "next_agent_uid",
        "next_spawn_ordinal",
        "next_birth_ordinal",
        "normalized_config",
        "config_digest",
        "config_digest_encoding",
        "brain_roster",
    ] {
        ensure!(
            declared[field] == observed[field],
            "reconstructed primary-island {field} differs from the recorded launch"
        );
    }
    Ok(())
}

/// Run populations through sole-owner hosts and one atomic science/migration writer.
///
/// The supplied manifest describes the first island's launch world. The embedded
/// `archipelago` extension and `islands` table identify the complete experiment. This
/// mode records science, not a durable host-command session. An optional portable checkpoint
/// preserves the complete owners and retained volatile journals; continuing it does not append
/// to this database or turn its volatile command receipts into database durability claims.
///
/// # Errors
///
/// Refuses invalid run bounds, missing per-tick capture, unsupported brain construction,
/// inconsistent provenance, existing output files, incomplete barriers, and storage failures.
#[allow(
    clippy::too_many_arguments,
    reason = "the recorded launch binds brain and founder selection to its manifest and output"
)]
pub fn run_recorded_archipelago(
    mut config: ScriptBotsConfig,
    island_count: u32,
    ticks: u64,
    preset: BrainPreset,
    founders: FounderRecipe,
    path: &str,
    options: &RecordedArchipelagoOptions,
    manifest_for_world: impl FnOnce(&WorldState) -> Result<RunManifestRecord>,
) -> Result<serde_json::Value> {
    ensure!(
        (1..=scriptbots_runtime::archipelago::MAX_ISLANDS)
            .contains(&usize::try_from(island_count)?),
        "island count must be in 1..={}",
        scriptbots_runtime::archipelago::MAX_ISLANDS
    );
    ensure!(
        (1..=MAX_RECORDED_TICKS).contains(&ticks),
        "archipelago ticks must be in 1..={MAX_RECORDED_TICKS}"
    );
    ensure!(
        config.persistence_interval == 1,
        "recorded archipelago requires persistence_interval=1 so every island supplies every tick"
    );
    if let Some(output) = &options.checkpoint_out {
        ensure_new_checkpoint_destination(output)?;
        ensure!(
            output != Path::new(path),
            "archipelago checkpoint and database must have distinct paths"
        );
    }
    let policy = options.migration_policy(island_count)?;
    let rayon_threads = rayon::current_num_threads();
    let migration_status = if policy.1.is_some() {
        "enabled"
    } else {
        "disabled"
    };
    let migration_policy = policy.1.as_ref().map(|migration| {
        serde_json::json!({
            "interval_ticks": migration.interval_ticks,
            "emigrants_per_directed_edge": migration.emigrants_per_edge,
            "selection_rule": migration.selection_rule,
            "topology": policy.0, "edge_direction": "bidirectional",
        })
    });
    let root_seed = config
        .rng_seed
        .context("recorded archipelago requires an explicit rng_seed")?;
    // The launch seed belongs to the archipelago. Each effective island config receives
    // the runtime's versioned derivation instead of accidentally pinning identical seeds.
    config.rng_seed = None;
    let capture = Rc::new(RefCell::new(BarrierCapture::default()));
    let mut archipelago = build_seeded_archipelago(
        ArchipelagoConfig {
            islands: options.island_specs(&config, island_count)?,
            topology: policy.0,
            barrier_interval: NonZeroU64::MIN,
            master_seed: root_seed,
            host_options: HostCoreOptions::default(),
            migration: policy.1,
        },
        preset,
        founders,
        |meta| {
            Some(Box::new(IslandCaptureJournal {
                island: meta.id,
                capture: Rc::clone(&capture),
                journal: VolatileJournal::default(),
            }))
        },
    )?;
    let islands: Vec<_> = archipelago.islands().cloned().collect();
    let mut manifest = archipelago.with_island_world(IslandId(0), manifest_for_world)??;
    let mut manifest_json: serde_json::Value = serde_json::from_str(&manifest.manifest_json)?;
    let population_recipe = manifest_json
        .pointer("/scenario/population_recipe")
        .and_then(serde_json::Value::as_str)
        .context("recorded archipelago manifest must declare scenario.population_recipe")?;
    ensure!(
        FounderRecipe::from_population_recipe(population_recipe) == Some(founders),
        "recorded archipelago founder recipe {} differs from manifest declaration {population_recipe}",
        founders.id()
    );
    let declared: RunManifestV3 = serde_json::from_value(manifest_json.clone())
        .context("recorded archipelago requires a complete application run manifest")?;
    ensure!(
        declared.to_storage_record()? == manifest,
        "archipelago manifest and queryable run provenance disagree"
    );
    ensure!(
        declared.identity.requested_tick_budget == Some(ticks)
            && declared.identity.live_run_policy.is_none()
            && declared.bootstrap_evidence.is_none(),
        "recorded archipelago requires its original finite tick-zero launch manifest"
    );
    validate_primary_launch(&archipelago, &declared)?;
    install_recorded_scenario_schedule(&mut archipelago, &declared.scenario)?;
    let scenario_schedule = (!declared.scenario.interventions.is_empty())
        .then_some(SCENARIO_SCHEDULE_CONTRACT);
    let manifest_object = manifest_json
        .as_object_mut()
        .context("run manifest must be a JSON object")?;
    manifest_object.insert(
        "archipelago".to_owned(),
        serde_json::json!({
            "schema": "scriptbots.recorded-archipelago.v1", "root_seed": root_seed,
            "primary_manifest_island": 0, "island_count": island_count,
            "founder_recipe": founders.id(),
            "ticks": ticks, "barrier_interval": 1, "migration": migration_status,
            "migration_policy": migration_policy,
            "tick_summary_phase": "before_migration", "membership_phase": "after_migration",
            "rayon_threads": rayon_threads,
            "step_topology": "sequential_ascending", "host_journal": "committed_volatile",
            "science_storage": "complete_barriers", "islands": islands,
            "scenario_schedule": scenario_schedule,
        }),
    );
    manifest.manifest_json = serde_json::to_string(&manifest_json)?;
    let run_id = manifest.run_id;
    let mut storage = Storage::create_new_file_for_run(path, manifest)?;
    let execution = (|| -> Result<serde_json::Value> {
        storage.persist_islands(&islands)?;
        let mut sink = ArchipelagoBarrierSink::new(islands.iter().map(|island| island.id))?;
        let mut migration_count = 0_u64;
        for expected_tick in 1..=ticks {
            let barrier = archipelago
                .step_to_barrier()
                .with_context(|| format!("advance barrier {expected_tick}"))?;
            ensure!(
                barrier.barrier_tick.0 == expected_tick,
                "barrier tick differs from requested tick"
            );
            {
                let captured = capture.borrow();
                for (island, (_, payload)) in &captured.batches {
                    ensure!(
                        payload.summary.tick.0 == expected_tick,
                        "island {} supplied stale tick {} at barrier {expected_tick}",
                        island.0,
                        payload.summary.tick.0
                    );
                    sink.admit(*island, (**payload).clone())?;
                }
            }
            if let Some(migration) = &barrier.migration {
                sink.admit_migrations(migration.moves.iter().copied());
            }
            // An incomplete barrier refuses here without writing any of its rows.
            // Retain both captures until application and durability have been observed.
            storage
                .persist_barrier_from(&sink)
                .with_context(|| format!("persist complete barrier {expected_tick}"))?;
            let watermarks = storage.flush_with_watermarks()?;
            ensure!(
                watermarks.admitted.map(|id| id.get()) == Some(expected_tick)
                    && watermarks.admitted == watermarks.applied
                    && watermarks.applied == watermarks.durable,
                "barrier {expected_tick} has incomplete persistence watermarks: {watermarks:?}"
            );
            tracing::info!(
                tick = expected_tick,
                islands = island_count,
                durable_batch = watermarks.durable.map(|id| id.get()),
                migrations = sink.migrations().len(),
                "persisted complete island barrier"
            );
            migration_count = migration_count
                .checked_add(u64::try_from(sink.migrations().len())?)
                .context("recorded migration count overflow")?;
            sink.clear();
            let mut captured = capture.borrow_mut();
            captured.batches.clear();
            captured.bytes = 0;
        }
        let final_islands = islands.iter().map(|island| {
            let digest = archipelago.island_digest(island.id)?;
            let snapshot = archipelago.island_snapshot(island.id).context("missing final island snapshot")?;
            let summary = snapshot.completed_summary.as_ref().context("missing completed island summary")?;
            Ok(serde_json::json!({"island_id": island.id.0, "digest": digest,
                "population": snapshot.world.agents.len(), "population_phase": "after_migration",
                "recorded_population": summary.agent_count,
                "total_energy": f64::from(summary.total_energy), "total_energy_phase": "before_migration"}))
        }).collect::<Result<Vec<_>>>()?;
        let watermarks = storage.persistence_watermarks()?;
        Ok(serde_json::json!({
            "schema": "scriptbots.recorded-archipelago.v1", "status": "complete",
            "db": path, "run_id": run_id, "root_seed": root_seed, "ticks": ticks,
            "island_count": island_count, "migration": migration_status,
            "founder_recipe": founders.id(),
            "scenario_schedule": scenario_schedule,
            "scheduled_patch_count": declared.scenario.interventions.len(),
            "migration_policy": migration_policy, "migration_count": migration_count,
            "rayon_threads": rayon_threads,
            "step_topology": "sequential_ascending", "host_journal": "committed_volatile",
            "source": BuildProvenanceV0::current().source_revision,
            "watermarks": {"admitted": watermarks.admitted.map(|id| id.get()),
                "applied": watermarks.applied.map(|id| id.get()), "durable": watermarks.durable.map(|id| id.get())},
            "islands": final_islands,
        }))
    })();
    let close = storage.close();
    match (execution, close) {
        (Ok(mut result), Ok(())) => {
            if let Some(output) = &options.checkpoint_out {
                let checkpoint = archipelago.checkpoint_v1().context(
                    "recorded science is saved, but complete island owner capture refused",
                )?;
                result["checkpoint"] = write_archipelago_checkpoint(output, &checkpoint).context(
                    "recorded science is saved, but checkpoint publication is unconfirmed",
                )?;
            }
            Ok(result)
        }
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error.into()),
        (Err(error), Err(close_error)) => {
            bail!("{error:#}; storage close also failed: {close_error}")
        }
    }
}

/// Continue a portable multi-island owner cut without modifying its original run database.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct ContinueArchipelagoArgs {
    /// Complete portable archipelago checkpoint saved by a previous run.
    #[arg(value_name = "CHECKPOINT")]
    pub checkpoint: PathBuf,
    /// New checkpoint destination; existing files are never replaced.
    #[arg(long, short = 'o', value_name = "FILE")]
    pub output: PathBuf,
    /// Additional complete barriers, using the saved barrier and migration intervals.
    #[arg(long, value_name = "N")]
    pub barriers: NonZeroU64,
    /// Original executable brain preset; a mismatched registry refuses restoration.
    #[arg(long, value_enum, default_value_t = BrainPreset::Mixed)]
    pub brain: BrainPreset,
    /// Maximum Rayon worker threads for the continued scientific kernel (1..=64).
    #[arg(long, default_value = "1", value_name = "N")]
    pub threads: NonZeroUsize,
}

/// Execute a bounded portable continuation and save its exact final owner cut.
///
/// Both input and output are bounded checksummed artifacts. The restored islands retain their
/// original command/session identities and actual volatile history. No database is opened, no
/// founding population is recreated, and no elapsed wall time is converted into science ticks.
pub fn continue_archipelago(args: &ContinueArchipelagoArgs) -> Result<serde_json::Value> {
    ensure_new_checkpoint_destination(&args.output)?;
    ensure!(
        args.threads.get() <= 64,
        "continuation threads must be in 1..=64"
    );
    let (checkpoint, source_blake3) = read_archipelago_checkpoint(&args.checkpoint)?;
    let source_tick = checkpoint.barrier_tick().0;
    let source_epoch = checkpoint.epoch();
    let island_count = checkpoint.island_metadata().len();
    let ticks_per_island = args
        .barriers
        .get()
        .checked_mul(checkpoint.barrier_interval_ticks())
        .context("continued tick horizon overflowed")?;
    let transitions = ticks_per_island
        .checked_mul(u64::try_from(island_count)?)
        .context("continued island-transition budget overflowed")?;
    ensure!(
        transitions <= MAX_RECORDED_TICKS,
        "continuation requires {transitions} island transitions; maximum is {MAX_RECORDED_TICKS}"
    );
    let target_tick = source_tick
        .checked_add(ticks_per_island)
        .context("continued target tick overflowed")?;
    let target_epoch = source_epoch
        .checked_add(args.barriers.get())
        .context("continued target epoch overflowed")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads.get())
        .build()?;
    pool.install(|| {
        let mut archipelago = Archipelago::restore_checkpoint_v1_with_resolver(
            &checkpoint,
            |meta| {
                create_brain_registry_for_config(args.brain, &meta.effective_config)
                    .map_err(|error| format!("{error:#}"))
            },
            checkpoint.config_schedule().is_some().then_some(
                resolve_scheduled_config_patch as scriptbots_runtime::PreparedConfigPatchResolver,
            ),
        )
        .context("saved archipelago refused executable owner restoration")?;
        let mut migration_count = 0_u64;
        for _ in 0..args.barriers.get() {
            let report = archipelago.step_to_barrier().context(
                "continued archipelago did not complete its next barrier; source is unchanged",
            )?;
            if let Some(migration) = &report.migration {
                migration_count = migration_count
                    .checked_add(u64::try_from(migration.moves.len())?)
                    .context("continued migration count overflowed")?;
            }
        }
        let final_cut = archipelago
            .checkpoint_v1()
            .context("continued islands could not settle a complete owner checkpoint")?;
        ensure!(
            final_cut.barrier_tick().0 == target_tick && final_cut.epoch() == target_epoch,
            "continued owner cut does not match the requested barrier horizon"
        );
        let islands = archipelago
            .islands()
            .map(|island| {
                let snapshot = archipelago
                    .island_snapshot(island.id)
                    .context("continued island has no committed snapshot")?;
                Ok(serde_json::json!({
                    "island_id": island.id.0,
                    "session_id": island.session_id.get(),
                    "digest": archipelago.island_digest(island.id)?,
                    "population": snapshot.world.agents.len(),
                    "population_phase": "after_migration",
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        let saved = write_archipelago_checkpoint(&args.output, &final_cut)?;
        Ok(serde_json::json!({
            "schema": "scriptbots.archipelago-continuation.v1", "status": "complete",
            "source_checkpoint": args.checkpoint, "source_blake3": source_blake3,
            "source_tick": source_tick, "source_epoch": source_epoch,
            "tick": target_tick, "epoch": target_epoch,
            "additional_barriers": args.barriers.get(), "ticks_per_island": ticks_per_island,
            "island_transitions": transitions, "island_count": island_count,
            "root_seed": checkpoint.master_seed(), "migration_count": migration_count,
            "brain_preset": args.brain.as_str(), "rayon_threads": rayon::current_num_threads(),
            "step_topology": "sequential_ascending", "host_journal": "committed_volatile",
            "science_database_continued": false,
            "source": BuildProvenanceV0::current().source_revision,
            "checkpoint": saved, "islands": islands,
        }))
    })
}

/// Re-execute one complete recorded archipelago without opening a science writer.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct ReplayArchipelagoArgs {
    /// Finished run database created by --run-archipelago.
    #[arg(value_name = "DB")]
    pub db: PathBuf,
    /// Select a run explicitly when the database contains several runs.
    #[arg(long, value_name = "RUN_ID")]
    pub run_id: Option<RunId>,
    /// Original executable brain preset; its complete registered roster is checked.
    #[arg(long, value_enum, default_value_t = BrainPreset::Mixed)]
    pub brain: BrainPreset,
    /// Rayon threads used by the replayed scientific kernel (1..=64).
    #[arg(long, default_value = "1", value_name = "N")]
    pub threads: NonZeroUsize,
    /// Refuse recordings whose complete tick count times island count exceeds this limit.
    #[arg(long, default_value = "1000000", value_name = "N")]
    pub max_island_transitions: NonZeroU64,
}

/// The first observed disagreement, retaining bounded source evidence for diagnosis.
#[derive(Debug, Clone, Serialize)]
pub struct ArchipelagoReplayDivergence {
    pub tick: u64,
    pub island_id: Option<u32>,
    pub sequence: Option<u64>,
    pub component: String,
    pub expected: serde_json::Value,
    pub actual: serde_json::Value,
    /// Last three recorded movements strictly before the divergent barrier.
    pub recent_migrations: Vec<ArchipelagoMigrationRecord>,
}

/// Observed comparison of retained science with the current executable.
///
/// `matched` covers the complete persisted tick summaries, replay rows, per-tick digest
/// anchors, and ordered migration records. It is not a checkpoint-continuation claim,
/// a performance result, or a promotion of incomplete source provenance.
#[derive(Debug, Clone, Serialize)]
pub struct ArchipelagoReplayReport {
    pub schema: &'static str,
    pub matched: bool,
    pub run_id: RunId,
    pub manifest_digest: String,
    pub root_seed: u64,
    pub recorded_ticks: u64,
    pub verified_through_tick: u64,
    pub island_count: usize,
    pub checked_summaries: u64,
    pub checked_replay_events: u64,
    pub checked_digest_events: u64,
    pub checked_migrations: u64,
    pub recorded_threads: usize,
    pub replay_threads: usize,
    pub source_revision: Option<String>,
    pub source_provenance_complete: bool,
    pub source_reproducible: bool,
    pub digest_phase: &'static str,
    pub first_divergence: Option<ArchipelagoReplayDivergence>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedMigrationPolicy {
    interval_ticks: u64,
    emigrants_per_directed_edge: usize,
    selection_rule: EmigrantSelectionRule,
    topology: Topology,
    edge_direction: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedArchipelagoManifest {
    schema: String,
    root_seed: u64,
    primary_manifest_island: u32,
    island_count: usize,
    founder_recipe: String,
    ticks: u64,
    barrier_interval: u64,
    migration: String,
    migration_policy: Option<RecordedMigrationPolicy>,
    tick_summary_phase: String,
    membership_phase: String,
    rayon_threads: usize,
    step_topology: String,
    host_journal: String,
    science_storage: String,
    #[serde(default)]
    scenario_schedule: Option<String>,
    islands: Vec<scriptbots_runtime::IslandMeta>,
}

struct ArchipelagoReplayInput {
    manifest: RunManifestV3,
    metadata: RecordedArchipelagoManifest,
    manifest_digest: String,
    founders: FounderRecipe,
    config: ArchipelagoConfig,
    events: BTreeMap<(u64, IslandId, u64), PersistedReplayEvent>,
    migrations: Vec<ArchipelagoMigrationRecord>,
}

fn replay_build_matches(saved: &BuildProvenanceV0) -> bool {
    let mut saved = saved.clone();
    let mut current = BuildProvenanceV0::current();
    // Thread-count variation is an intentional replay axis. These values describe
    // the launch environment and pool, not the source/compiler/target contract.
    saved.rayon_num_threads = None;
    saved.scriptbots_max_threads = None;
    saved.core.rayon_threads = 1;
    current.rayon_num_threads = None;
    current.scriptbots_max_threads = None;
    current.core.rayon_threads = 1;
    saved == current
}

#[allow(
    clippy::too_many_lines,
    reason = "replay preflight binds the retained manifest, bounded island catalog, construction configurations, and complete recording horizon before constructing owners"
)]
fn prepare_archipelago_replay(
    reader: &StorageReader,
    args: &ReplayArchipelagoArgs,
) -> Result<ArchipelagoReplayInput> {
    let record = reader.run_manifest()?;
    let mut document: serde_json::Value = serde_json::from_str(&record.manifest_json)?;
    // The recorder adds this one extension to the strict primary manifest. Remove only
    // that understood extension from the local decoding copy, retaining the exact full
    // durable JSON for the provenance projection and manifest identity below.
    let extension = document
        .as_object_mut()
        .and_then(|object| object.remove("archipelago"))
        .context("run has no recorded archipelago construction")?;
    let manifest: RunManifestV3 = serde_json::from_value(document)
        .context("archipelago replay requires a complete application run manifest")?;
    let metadata: RecordedArchipelagoManifest =
        serde_json::from_value(extension).context("unsupported recorded archipelago manifest")?;
    let mut projection = manifest.to_storage_record()?;
    projection.manifest_json.clone_from(&record.manifest_json);
    ensure!(
        projection == record,
        "archipelago manifest and queryable run provenance disagree"
    );
    ensure!(
        metadata.schema == "scriptbots.recorded-archipelago.v1"
            && metadata.primary_manifest_island == 0
            && metadata.barrier_interval == 1
            && metadata.tick_summary_phase == "before_migration"
            && metadata.membership_phase == "after_migration"
            && metadata.step_topology == "sequential_ascending"
            && metadata.host_journal == "committed_volatile"
            && metadata.science_storage == "complete_barriers",
        "unsupported recorded archipelago execution contract"
    );
    ensure!(
        (1..=scriptbots_runtime::archipelago::MAX_ISLANDS).contains(&metadata.island_count)
            && metadata.islands.len() == metadata.island_count
            && metadata.rayon_threads > 0,
        "archipelago island count or recorded thread count is invalid"
    );
    ensure!(
        manifest.build.core.rayon_threads == metadata.rayon_threads
            && manifest
                .thread_policy
                .as_ref()
                .and_then(|policy| policy.threads)
                .is_none_or(|threads| threads == metadata.rayon_threads),
        "recorded archipelago thread count disagrees with its retained build or launch policy"
    );
    let transitions = metadata
        .ticks
        .checked_mul(u64::try_from(metadata.island_count)?)
        .context("recorded island-transition count overflowed")?;
    ensure!(
        (1..=MAX_RECORDED_TICKS).contains(&metadata.ticks)
            && transitions <= args.max_island_transitions.get(),
        "recorded archipelago requires {transitions} island transitions; replay limit is {}",
        args.max_island_transitions
    );
    ensure!(
        manifest.identity.requested_tick_budget == Some(metadata.ticks)
            && manifest.identity.live_run_policy.is_none()
            && manifest.bootstrap_evidence.is_none()
            && manifest.scenario.bootstrap_ticks == 0,
        "recorded archipelago replay requires the original finite tick-zero launch with zero bootstrap ticks"
    );
    match metadata.scenario_schedule.as_deref() {
        Some(SCENARIO_SCHEDULE_CONTRACT) => {}
        None if manifest.scenario.interventions.is_empty() => {}
        _ => bail!("recorded archipelago has an unsupported or missing scenario schedule contract"),
    }
    ensure!(
        replay_build_matches(&manifest.build),
        "recorded archipelago build identity differs from this executable"
    );
    if let Some(policy) = &manifest.sense_policy {
        ensure!(
            policy.backend == crate::SenseBackendId::Cpu
                && policy.determinism == crate::SenseDeterminism::Exact,
            "archipelago replay does not reconstruct a GPU or approximate sensing provider"
        );
    }
    let founders = FounderRecipe::from_population_recipe(&manifest.scenario.population_recipe)
        .context("recorded archipelago founder recipe is not executable")?;
    ensure!(
        founders.id() == metadata.founder_recipe,
        "archipelago founder recipe differs from the primary manifest"
    );

    let catalog = reader.island_catalog(scriptbots_runtime::archipelago::MAX_ISLANDS, None)?;
    ensure!(
        !catalog.truncated && catalog.islands.len() == metadata.island_count,
        "retained island catalog differs from recorded construction"
    );
    let source = reader.select_finished_run(Some(reader.run_id()))?;
    let mut specs = Vec::with_capacity(metadata.island_count);
    let mut grid_cells = 0_u64;
    let mut population_floors = 0_usize;
    let mut spawn_counts = 0_usize;
    ensure!(
        manifest
            .next_agent_uid
            .saturating_sub(1)
            .checked_mul(u64::try_from(metadata.island_count)?)
            .is_some_and(|population| population <= MAX_REPLAY_POPULATION as u64),
        "recorded founding population exceeds the replay admission bound"
    );
    for (index, (saved, retained)) in metadata.islands.iter().zip(&catalog.islands).enumerate() {
        ensure!(
            saved.id.0 == u32::try_from(index)?
                && retained.island_id == saved.id
                && retained.configured
                && retained.label.as_deref() == Some(saved.label.as_str())
                && retained.tick_count == metadata.ticks,
            "island {} construction, label, or complete summary count differs from its recording",
            saved.id.0
        );
        saved.effective_config.validate()?;
        ensure!(
            saved.effective_config.rng_seed.is_some()
                && saved.effective_config.persistence_interval == 1
                && saved.effective_config.replay_event_tick_cap > 0,
            "island {} lacks a seeded per-tick digest recording contract",
            saved.id.0
        );
        let endpoint = source.metric_endpoint(0, 1, Some(saved.id))?;
        ensure!(
            !endpoint.uses_run_configuration
                && endpoint.island_config.as_ref() == Some(&saved.effective_config)
                && endpoint.terminal_tick == Some(metadata.ticks),
            "island {} stored configuration or terminal tick differs from its manifest",
            saved.id.0
        );
        let width = saved.effective_config.world_width / saved.effective_config.food_cell_size;
        let height = saved.effective_config.world_height / saved.effective_config.food_cell_size;
        grid_cells = grid_cells
            .checked_add(u64::from(width) * u64::from(height))
            .context("archipelago replay grid budget overflowed")?;
        if !saved.effective_config.closed {
            population_floors = population_floors
                .checked_add(saved.effective_config.population_minimum)
                .context("archipelago population-floor budget overflowed")?;
            if saved.effective_config.population_spawn_interval != 0 {
                spawn_counts = spawn_counts
                    .checked_add(usize::try_from(
                        saved.effective_config.population_spawn_count,
                    )?)
                    .context("archipelago population-spawn budget overflowed")?;
            }
        }
        ensure!(
            grid_cells <= MAX_REPLAY_GRID_CELLS
                && population_floors <= MAX_REPLAY_POPULATION
                && spawn_counts <= MAX_REPLAY_POPULATION,
            "archipelago replay exceeds its grid or population admission bound"
        );
        specs.push(IslandSpec::new(
            saved.id,
            saved.label.clone(),
            saved.effective_config.clone(),
        ));
    }
    let (topology, migration) = match (&*metadata.migration, &metadata.migration_policy) {
        ("disabled", None) => (Topology::Custom(Vec::new()), None),
        ("enabled", Some(policy)) => {
            ensure!(
                metadata.island_count >= 2
                    && policy.interval_ticks > 0
                    && policy.emigrants_per_directed_edge > 0
                    && policy.edge_direction == "bidirectional",
                "unsupported recorded migration policy"
            );
            if let Topology::Custom(edges) = &policy.topology {
                validate_custom_edges(edges, metadata.island_count)?;
            }
            (
                policy.topology.clone(),
                Some(ArchipelagoMigration {
                    interval_ticks: policy.interval_ticks,
                    emigrants_per_edge: policy.emigrants_per_directed_edge,
                    selection_rule: policy.selection_rule,
                }),
            )
        }
        _ => bail!("recorded migration status and policy disagree"),
    };
    let watermarks = reader.persistence_watermarks()?;
    ensure!(
        watermarks.admitted.map(|id| id.get()) == Some(metadata.ticks)
            && watermarks.admitted == watermarks.applied
            && watermarks.applied == watermarks.durable
            && reader.max_tick()? == Some(metadata.ticks),
        "recorded archipelago does not retain the complete durable barrier horizon"
    );
    let known_islands: BTreeSet<_> = metadata.islands.iter().map(|island| island.id).collect();
    let events =
        read_archipelago_replay_events(reader, &known_islands, metadata.ticks, transitions)?;
    let migrations = read_archipelago_migrations(reader, &known_islands, metadata.ticks)?;
    ensure!(
        migration.is_some() || migrations.is_empty(),
        "migration-disabled recording contains migration rows"
    );
    let config = ArchipelagoConfig {
        islands: specs,
        topology,
        barrier_interval: NonZeroU64::MIN,
        master_seed: metadata.root_seed,
        host_options: HostCoreOptions::default(),
        migration,
    };
    Ok(ArchipelagoReplayInput {
        manifest,
        metadata,
        manifest_digest: record.manifest_digest()?,
        founders,
        config,
        events,
        migrations,
    })
}

fn read_archipelago_replay_events(
    reader: &StorageReader,
    islands: &BTreeSet<IslandId>,
    ticks: u64,
    transitions: u64,
) -> Result<BTreeMap<(u64, IslandId, u64), PersistedReplayEvent>> {
    let mut events = BTreeMap::new();
    let mut anchors = BTreeSet::new();
    let mut retained_bytes = 0_usize;
    reader.visit_finished_replay_event_range::<anyhow::Error>(
        0, i64::MAX as u64, REPLAY_READ_PAGE, REPLAY_PAGE_BYTES,
        |event| {
            ensure!(
                event.tick <= ticks && islands.contains(&event.island_id),
                "recorded replay row lies outside the declared island/tick horizon"
            );
            let identity = replay_event_identity(event.tick, event.seq, &event.event)?;
            ensure!(identity == (event.tick, event.seq), "recorded replay row aliases its event identity");
            retained_bytes = retained_bytes.checked_add(serde_json::to_vec(&event)?.len())
                .context("retained replay byte count overflowed")?;
            ensure!(
                events.len() < MAX_REPLAY_EVENTS && retained_bytes <= MAX_REPLAY_EVENT_BYTES,
                "recorded replay exceeds {MAX_REPLAY_EVENTS} events or {MAX_REPLAY_EVENT_BYTES} serialized evidence bytes"
            );
            if matches!(&event.event.kind, ReplayEventKind::WorldDigest { .. }) {
                ensure!(
                    event.tick > 0 && anchors.insert((event.tick, event.island_id)),
                    "duplicate or tick-zero world digest in recorded archipelago"
                );
            }
            let key = (event.tick, event.island_id, event.seq);
            ensure!(events.insert(key, event).is_none(), "duplicate recorded archipelago replay identity");
            Ok(())
        },
    )?;
    ensure!(
        u64::try_from(anchors.len())? == transitions,
        "archipelago replay requires exactly one world digest per island per tick; found {} for {transitions} island transitions",
        anchors.len()
    );
    Ok(events)
}

fn read_archipelago_migrations(
    reader: &StorageReader,
    islands: &BTreeSet<IslandId>,
    ticks: u64,
) -> Result<Vec<ArchipelagoMigrationRecord>> {
    let mut records = Vec::new();
    let mut after = None;
    loop {
        let page = reader.migration_page(REPLAY_READ_PAGE, after)?;
        if page.is_empty() {
            break;
        }
        for record in page {
            ensure!(
                record.tick > 0
                    && record.tick <= ticks
                    && islands.contains(&IslandId(record.island_id_from))
                    && islands.contains(&IslandId(record.island_id_to))
                    && record.island_id_from != record.island_id_to
                    && record.agent_uid > 0
                    && record.agent_uid_to > 0,
                "recorded migration lies outside the declared island/agent/tick domain"
            );
            let expected_sequence =
                records
                    .last()
                    .map_or(0, |previous: &ArchipelagoMigrationRecord| {
                        if previous.tick == record.tick {
                            previous.seq + 1
                        } else {
                            0
                        }
                    });
            ensure!(
                record.seq == expected_sequence,
                "recorded migration sequence is not contiguous within its barrier"
            );
            ensure!(
                records.len() < MAX_REPLAY_MIGRATIONS,
                "archipelago replay exceeds {MAX_REPLAY_MIGRATIONS} retained migrations"
            );
            after = Some((record.tick, record.seq));
            records.push(record);
        }
    }
    Ok(records)
}

/// Reconstruct the original owners and compare their complete retained recording.
///
/// All database access shares one finished-run identity lease and read-only connection.
/// Owners, journals and captures are constructed inside the requested Rayon pool; neither
/// a connection nor a `HostCore` crosses threads. Evidence and work caps bound retained
/// comparison inputs, not database-engine work, transient tick allocations, or wall time.
///
/// # Errors
///
/// Refuses incomplete/unsupported recordings, incoherent construction or build metadata,
/// unavailable executable brain families, exceeded bounds and owner/storage errors. Valid
/// evidence that disagrees with the reconstructed trace returns `matched: false` and its
/// earliest diagnostic instead of being promoted to a successful verification.
pub fn replay_archipelago(args: &ReplayArchipelagoArgs) -> Result<ArchipelagoReplayReport> {
    ensure!(args.threads.get() <= 64, "replay threads must be in 1..=64");
    ensure!(
        args.max_island_transitions.get() <= MAX_RECORDED_TICKS,
        "archipelago replay transition limit cannot exceed {MAX_RECORDED_TICKS}"
    );
    let path = args
        .db
        .to_str()
        .context("archipelago replay database path is not UTF-8")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads.get())
        .build()?;
    pool.install(|| {
        let reader = match args.run_id {
            Some(run_id) => StorageReader::open_finished_for_run(path, run_id),
            None => StorageReader::open_finished(path),
        }
        .context("archipelago replay requires an immutable finished run")?;
        let result = replay_archipelago_reader(&reader, args);
        let close = reader.close();
        match (result, close) {
            (Ok(report), Ok(())) => Ok(report),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(error)) => Err(error.into()),
            (Err(error), Err(close_error)) => {
                bail!("{error:#}; read-only close also failed: {close_error}")
            }
        }
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "one replay owns the original construction, complete barrier sequence, all paired evidence comparisons, and the final non-vacuous verdict"
)]
fn replay_archipelago_reader(
    reader: &StorageReader,
    args: &ReplayArchipelagoArgs,
) -> Result<ArchipelagoReplayReport> {
    let ArchipelagoReplayInput {
        manifest,
        metadata,
        manifest_digest,
        founders,
        config,
        mut events,
        migrations,
    } = prepare_archipelago_replay(reader, args)?;
    let capture = Rc::new(RefCell::new(BarrierCapture::default()));
    let mut archipelago = build_seeded_archipelago(config, args.brain, founders, |meta| {
        Some(Box::new(IslandCaptureJournal {
            island: meta.id,
            capture: Rc::clone(&capture),
            journal: VolatileJournal::default(),
        }))
    })?;
    let reconstructed: Vec<_> = archipelago.islands().cloned().collect();
    ensure!(
        serde_json::to_value(&reconstructed)? == serde_json::to_value(&metadata.islands)?,
        "reconstructed island configurations, hashes, or session identities differ from the recorded launch"
    );
    validate_primary_launch(&archipelago, &manifest)?;
    install_recorded_scenario_schedule(&mut archipelago, &manifest.scenario)?;
    validate_replay_population(&archipelago)?;
    let mut report = ArchipelagoReplayReport {
        schema: "scriptbots.archipelago-replay.v1",
        matched: false,
        run_id: reader.run_id(),
        manifest_digest,
        root_seed: metadata.root_seed,
        recorded_ticks: metadata.ticks,
        verified_through_tick: 0,
        island_count: metadata.island_count,
        checked_summaries: 0,
        checked_replay_events: 0,
        checked_digest_events: 0,
        checked_migrations: 0,
        recorded_threads: metadata.rayon_threads,
        replay_threads: rayon::current_num_threads(),
        source_revision: manifest.build.source_revision.clone(),
        source_provenance_complete: manifest.build.provenance_complete,
        source_reproducible: manifest.reproducible,
        digest_phase: "before_migration",
        first_divergence: None,
    };
    let mut migration_cursor = 0_usize;
    let mut summaries = BTreeMap::new();
    for tick in 1..=metadata.ticks {
        if (tick - 1) % REPLAY_READ_PAGE as u64 == 0 {
            summaries = read_replay_summary_window(reader, &metadata, tick)?;
        }
        let barrier = archipelago
            .step_to_barrier()
            .with_context(|| format!("re-execute recorded archipelago barrier {tick}"))?;
        ensure!(
            barrier.barrier_tick.0 == tick,
            "replayed barrier differs from its requested tick"
        );
        validate_replay_population(&archipelago)?;
        let mut captured = capture.borrow_mut();
        ensure!(
            captured.batches.len() == metadata.island_count,
            "replayed barrier is missing an island's persistence batch"
        );
        for island in &metadata.islands {
            let (_, batch) = captured
                .batches
                .get(&island.id)
                .context("replayed barrier is missing a declared island")?;
            ensure!(
                batch.summary.tick.0 == tick,
                "replayed island supplied a stale persistence batch"
            );
            let offset = usize::try_from((tick - 1) % REPLAY_READ_PAGE as u64)?;
            let recorded = summaries
                .get(&island.id)
                .and_then(|window| window.get(offset))
                .filter(|summary| summary.tick == tick)
                .context("bounded summary window lost its exact island/tick binding")?;
            let actual = persisted_replay_summary(batch);
            report.checked_summaries += 1;
            if recorded != &actual {
                retain_replay_divergence(
                    &mut report,
                    tick,
                    Some(island.id.0),
                    None,
                    "tick_summary",
                    summary_evidence(recorded),
                    summary_evidence(&actual),
                    &migrations,
                )?;
            }
            let mut actual_events = Vec::with_capacity(batch.replay_events.len());
            for (ordinal, event) in batch.replay_events.iter().enumerate() {
                let (source_tick, sequence) =
                    replay_event_identity(tick, u64::try_from(ordinal)?, event)?;
                actual_events.push(PersistedReplayEvent {
                    tick: source_tick,
                    island_id: island.id,
                    seq: sequence,
                    event: event.clone(),
                });
            }
            canonicalize_replay_event_order(&mut actual_events)?;
            let digest_count = actual_events
                .iter()
                .filter(|event| {
                    event.tick == tick
                        && matches!(&event.event.kind, ReplayEventKind::WorldDigest { .. })
                })
                .count();
            ensure!(
                digest_count == 1,
                "replayed island {} at tick {tick} did not emit exactly one digest anchor",
                island.id.0
            );
            for actual in actual_events {
                let expected = events.remove(&(actual.tick, actual.island_id, actual.seq));
                report.checked_replay_events += 1;
                let is_digest = matches!(&actual.event.kind, ReplayEventKind::WorldDigest { .. });
                if is_digest {
                    report.checked_digest_events += 1;
                }
                if expected.as_ref() != Some(&actual) {
                    retain_replay_divergence(
                        &mut report,
                        actual.tick,
                        Some(actual.island_id.0),
                        Some(actual.seq),
                        if is_digest {
                            "world_digest"
                        } else {
                            "replay_event"
                        },
                        serde_json::to_value(expected)?,
                        serde_json::to_value(&actual)?,
                        &migrations,
                    )?;
                }
            }
        }
        captured.batches.clear();
        captured.bytes = 0;
        drop(captured);

        let first_migration = migration_cursor;
        while migrations
            .get(migration_cursor)
            .is_some_and(|movement| movement.tick == tick)
        {
            migration_cursor += 1;
        }
        let recorded = &migrations[first_migration..migration_cursor];
        let actual: Vec<_> = barrier
            .migration
            .as_ref()
            .map_or(&[][..], |migration| migration.moves.as_slice())
            .iter()
            .enumerate()
            .map(|(sequence, movement)| -> Result<_> {
                Ok(ArchipelagoMigrationRecord {
                    tick,
                    seq: u64::try_from(sequence)?,
                    island_id_from: movement.from.island.0,
                    island_id_to: movement.to.island.0,
                    agent_uid: movement.from.uid.0,
                    agent_uid_to: movement.to.uid.0,
                    rule: format!("{:?}", movement.rule),
                    key_value: movement.key_value,
                    rank: movement.rank,
                })
            })
            .collect::<Result<_>>()?;
        for index in 0..recorded.len().max(actual.len()) {
            let expected = recorded.get(index);
            let observed = actual.get(index);
            report.checked_migrations += 1;
            if expected != observed {
                retain_replay_divergence(
                    &mut report,
                    tick,
                    expected
                        .or(observed)
                        .map(|movement| movement.island_id_from),
                    Some(u64::try_from(index)?),
                    "migration",
                    serde_json::to_value(expected)?,
                    serde_json::to_value(observed)?,
                    &migrations,
                )?;
            }
        }
    }
    ensure!(
        migration_cursor == migrations.len(),
        "retained migration cursor did not reach the declared horizon"
    );
    for (_, expected) in events {
        report.checked_replay_events += 1;
        retain_replay_divergence(
            &mut report,
            expected.tick,
            Some(expected.island_id.0),
            Some(expected.seq),
            "replay_event",
            serde_json::to_value(expected)?,
            serde_json::Value::Null,
            &migrations,
        )?;
    }
    report.matched = report.first_divergence.is_none();
    report.verified_through_tick = report
        .first_divergence
        .as_ref()
        .map_or(metadata.ticks, |difference| {
            difference.tick.saturating_sub(1)
        });
    reader
        .select_finished_run(Some(reader.run_id()))?
        .verify_database_path(
            args.db
                .to_str()
                .context("archipelago replay database path is not UTF-8")?,
        )?;
    Ok(report)
}

fn read_replay_summary_window(
    reader: &StorageReader,
    metadata: &RecordedArchipelagoManifest,
    first_tick: u64,
) -> Result<BTreeMap<IslandId, Vec<PersistedTick>>> {
    let last_tick = metadata.ticks.min(first_tick + REPLAY_READ_PAGE as u64 - 1);
    let count = usize::try_from(last_tick - first_tick + 1)?;
    let mut windows = BTreeMap::new();
    for island in &metadata.islands {
        let page = reader.tick_page_through(count, Some(island.id), Some(last_tick))?;
        ensure!(
            page.run_id == reader.run_id()
                && page.island_id == island.id
                && page.ticks.len() == count
                && page
                    .ticks
                    .iter()
                    .enumerate()
                    .all(|(offset, summary)| { summary.tick == first_tick + offset as u64 }),
            "island {} has an incomplete or noncanonical summary window {first_tick}..={last_tick}",
            island.id.0
        );
        windows.insert(island.id, page.ticks);
    }
    Ok(windows)
}

fn validate_replay_population(archipelago: &Archipelago) -> Result<()> {
    let mut population = 0_usize;
    for island in archipelago.islands() {
        let snapshot = archipelago
            .island_snapshot(island.id)
            .context("missing committed replay island snapshot")?;
        population = population
            .checked_add(snapshot.world.agents.len())
            .context("archipelago replay population overflowed")?;
    }
    ensure!(
        population <= MAX_REPLAY_POPULATION,
        "archipelago replay exceeds {MAX_REPLAY_POPULATION} completed agents"
    );
    Ok(())
}

fn persisted_replay_summary(batch: &PersistenceBatch) -> PersistedTick {
    PersistedTick {
        tick: batch.summary.tick.0,
        epoch: batch.epoch,
        closed: batch.closed,
        agent_count: batch.summary.agent_count,
        births: batch.summary.births,
        deaths: batch.summary.deaths,
        total_energy: f64::from(batch.summary.total_energy),
        average_energy: f64::from(batch.summary.average_energy),
        average_health: f64::from(batch.summary.average_health),
    }
}

fn summary_evidence(summary: &PersistedTick) -> serde_json::Value {
    serde_json::json!({
        "tick": summary.tick, "epoch": summary.epoch, "closed": summary.closed,
        "agent_count": summary.agent_count, "births": summary.births, "deaths": summary.deaths,
        "total_energy": summary.total_energy, "average_energy": summary.average_energy,
        "average_health": summary.average_health,
    })
}

fn bounded_replay_diagnostic(value: serde_json::Value) -> Result<serde_json::Value> {
    let encoded = serde_json::to_vec(&value)?;
    if encoded.len() <= 8192 {
        return Ok(value);
    }
    Ok(serde_json::json!({
        "truncated": true, "serialized_bytes": encoded.len(),
        "blake3": blake3::hash(&encoded).to_hex().to_string(),
    }))
}

fn divergence_order(difference: &ArchipelagoReplayDivergence) -> (u64, u8, u32, u64) {
    let stage = match difference.component.as_str() {
        "tick_summary" => 0,
        "migration" => 2,
        _ => 1,
    };
    (
        difference.tick,
        stage,
        difference.island_id.unwrap_or(u32::MAX),
        difference.sequence.unwrap_or(0),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic binds one typed comparison to its exact source row identity"
)]
fn retain_replay_divergence(
    report: &mut ArchipelagoReplayReport,
    tick: u64,
    island_id: Option<u32>,
    sequence: Option<u64>,
    component: &str,
    expected: serde_json::Value,
    actual: serde_json::Value,
    migrations: &[ArchipelagoMigrationRecord],
) -> Result<()> {
    let difference = ArchipelagoReplayDivergence {
        tick,
        island_id,
        sequence,
        component: component.to_owned(),
        expected: bounded_replay_diagnostic(expected)?,
        actual: bounded_replay_diagnostic(actual)?,
        recent_migrations: Vec::new(),
    };
    if report
        .first_divergence
        .as_ref()
        .is_none_or(|previous| divergence_order(&difference) < divergence_order(previous))
    {
        let before = migrations.partition_point(|movement| movement.tick < tick);
        report.first_divergence = Some(ArchipelagoReplayDivergence {
            recent_migrations: migrations[before.saturating_sub(3)..before].to_vec(),
            ..difference
        });
    }
    Ok(())
}

fn checkpoint_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn ensure_new_checkpoint_destination(path: &Path) -> Result<()> {
    ensure!(
        path.file_name().is_some(),
        "checkpoint output must name a file"
    );
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("inspect checkpoint output"),
        Ok(_) => bail!("checkpoint output already exists: {}", path.display()),
    }
    ensure!(
        fs::metadata(checkpoint_parent(path))?.is_dir(),
        "checkpoint output parent must be an existing directory"
    );
    Ok(())
}

fn read_archipelago_checkpoint(path: &Path) -> Result<(ArchipelagoCheckpointV1, String)> {
    ensure!(
        fs::symlink_metadata(path)?.is_file(),
        "checkpoint input must be a regular file"
    );
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options
        .open(path)
        .context("open portable archipelago checkpoint")?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file(),
        "checkpoint input must be a regular file"
    );
    let limit = u64::try_from(MAX_ARCHIPELAGO_CHECKPOINT_BYTES)?;
    ensure!(
        metadata.len() <= limit,
        "checkpoint input exceeds {limit} bytes"
    );
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= MAX_ARCHIPELAGO_CHECKPOINT_BYTES,
        "checkpoint input grew beyond its byte bound"
    );
    let checkpoint = ArchipelagoCheckpointV1::decode(&bytes)
        .context("portable archipelago checkpoint validation failed")?;
    Ok((checkpoint, blake3::hash(&bytes).to_hex().to_string()))
}

fn write_archipelago_checkpoint(
    path: &Path,
    checkpoint: &ArchipelagoCheckpointV1,
) -> Result<serde_json::Value> {
    let bytes = checkpoint
        .encode()
        .context("encode complete archipelago checkpoint")?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| {
            format!(
                "reserve new checkpoint {}; existing files are preserved",
                path.display()
            )
        })?;
    file.write_all(&bytes)
        .with_context(|| format!("incomplete checkpoint retained at {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("checkpoint file sync is unconfirmed at {}", path.display()))?;
    #[cfg(unix)]
    fs::File::open(checkpoint_parent(path))?
        .sync_all()
        .context("checkpoint parent-directory sync is unconfirmed")?;
    Ok(serde_json::json!({
        "schema": "scriptbots.archipelago-checkpoint-file.v1", "path": path,
        "bytes": bytes.len(), "blake3": blake3::hash(&bytes).to_hex().to_string(),
        "tick": checkpoint.barrier_tick().0, "epoch": checkpoint.epoch(),
        "island_count": checkpoint.island_metadata().len(),
        "file_synced": true, "host_journal": "committed_volatile",
        "directory_synced": cfg!(unix),
    }))
}

/// CLI arguments for the `report-archipelago` subcommand or mode.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct ReportArchipelagoArgs {
    /// Path to the SQLite run database to inspect.
    #[arg(value_name = "DB")]
    pub db: PathBuf,

    /// Choose one run explicitly when a database contains several.
    #[arg(long, value_name = "RUN_ID")]
    pub run_id: Option<RunId>,

    /// Optional path to write report JSON.
    #[arg(long, value_name = "JSON_PATH")]
    pub json: Option<PathBuf>,

    /// Require per-island population conservation to close (exit nonzero on violation).
    #[arg(long, default_value_t = false)]
    pub verify_conservation: bool,
}

/// Generate a human-readable text report and optional JSON for an archipelago run database.
pub fn run_archipelago_report(args: &ReportArchipelagoArgs) -> Result<bool> {
    let destination = if let Some(path) = &args.json {
        scriptbots_storage::evidence_output::destinations(
            &[path.as_path()],
            std::slice::from_ref(&args.db),
            None,
        )?
        .pop()
    } else {
        None
    };
    let path = args
        .db
        .to_str()
        .context("report database path is not UTF-8")?;
    let reader = match args.run_id {
        Some(id) => StorageReader::open_for_run(path, id),
        None => StorageReader::open(path),
    }
    .with_context(|| format!("failed to open run database at {}", args.db.display()))?;
    let report = reader
        .archipelago_report()
        .context("failed to reconstruct archipelago report from database")?;
    reader.close()?;

    println!("=== ARCHIPELAGO OFFLINE RECONSTRUCTION REPORT ===");
    println!("Database:   {}", args.db.display());
    println!("Run ID:     {}", report.run_id);
    println!("Islands:    {}", report.islands.len());
    println!("Migrations: {}", report.migrations.len());
    println!();

    println!("--- CONFIGURED ISLANDS ---");
    for island in &report.islands {
        let hist_len = report
            .histories
            .get(&island.island_id)
            .map(|h| h.points.len())
            .unwrap_or(0);
        println!(
            "  Island #{:<2} [label: {:<12}] config_hash: 0x{:016x} ({} history points)",
            island.island_id, island.label, island.config_hash, hist_len
        );
    }
    println!();

    println!("--- MIGRATION MULTIGRAPH EDGES ---");
    if report.migration_graph.is_empty() {
        println!("  (No migrations recorded)");
    } else {
        for edge in &report.migration_graph {
            println!(
                "  Island {} -> Island {}: {} emigrant(s)",
                edge.from, edge.to, edge.count
            );
        }
    }
    println!();

    println!("--- POPULATION CONSERVATION AUDIT ---");
    println!("  Passed:          {}", report.conservation_audit.passed);
    println!(
        "  Local injections (checked intervals): {}",
        report.conservation_audit.local_injections
    );
    println!(
        "  Islands Checked: {}",
        report.conservation_audit.total_islands_checked
    );
    println!(
        "  Ticks Checked:   {}",
        report.conservation_audit.total_ticks_checked
    );
    println!(
        "  Breaches:        {}",
        report.conservation_audit.breaches.len()
    );

    if report.conservation_audit.total_ticks_checked == 0 {
        println!("  No population interval has two retained summaries.");
    }
    for island in &report.conservation_audit.coverage {
        if !island.gaps.is_empty() {
            println!(
                "  Island {} has incomplete coverage: {} summaries, first {:?}, last {:?}, gaps {:?}",
                island.island_id,
                island.summary_count,
                island.first_tick,
                island.last_tick,
                island.gaps
            );
        }
    }

    if !report.conservation_audit.breaches.is_empty() {
        eprintln!();
        eprintln!("CONSERVATION BREACHES DETECTED:");
        for breach in &report.conservation_audit.breaches {
            eprintln!(
                "  Island {} at tick {}: expected {}, recorded {} (births: {}, local injections: {}, deaths: {}, immigrations: {}, emigrations: {})",
                breach.island_id,
                breach.tick,
                breach.expected_population,
                breach.recorded_population,
                breach.births,
                breach.local_injections,
                breach.deaths,
                breach.immigrations,
                breach.emigrations
            );
        }
    }

    if let Some((json_path, existed)) = destination {
        let parent = json_path
            .parent()
            .context("resolved report path has no parent")?;
        fs::create_dir_all(parent)?;
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(temporary.as_file_mut(), &report)?;
        temporary.as_file().sync_all()?;
        if existed {
            temporary.persist(&json_path)?;
        } else {
            temporary.persist_noclobber(&json_path)?;
        }
        println!();
        println!("Wrote archipelago report JSON to {}", json_path.display());
    }

    Ok(!args.verify_conservation || report.conservation_audit.passed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_runtime::{
        CommandEnvelope, CommandId, HostCommand, HostCore, HostPort, JournalState,
        ManualHostDriver, ManualInstant, PlaybackSnapshot,
    };

    #[test]
    fn portable_checkpoint_files_preserve_existing_evidence_and_bound_input() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut archipelago = Archipelago::new(ArchipelagoConfig {
            islands: vec![IslandSpec::new(
                IslandId(7),
                "saved-island",
                ScriptBotsConfig {
                    world_width: 64,
                    world_height: 64,
                    food_cell_size: 16,
                    closed: true,
                    persistence_interval: 0,
                    ..Default::default()
                },
            )],
            topology: Topology::Custom(Vec::new()),
            barrier_interval: NonZeroU64::new(2).unwrap(),
            master_seed: 17,
            host_options: HostCoreOptions::default(),
            migration: None,
        })?;
        let cut = archipelago.checkpoint_v1()?;
        let path = directory.path().join("source.checkpoint");
        let receipt = write_archipelago_checkpoint(&path, &cut)?;
        let original = fs::read(&path)?;
        let (restored, hash) = read_archipelago_checkpoint(&path)?;
        assert_eq!(restored.encode()?, original);
        assert_eq!(receipt["blake3"], hash);
        assert!(write_archipelago_checkpoint(&path, &cut).is_err());
        assert_eq!(fs::read(&path)?, original);

        let oversized = directory.path().join("oversized.checkpoint");
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&oversized)?
            .set_len(u64::try_from(MAX_ARCHIPELAGO_CHECKPOINT_BYTES)? + 1)?;
        assert!(
            read_archipelago_checkpoint(&oversized)
                .unwrap_err()
                .to_string()
                .contains("exceeds")
        );
        let corrupt = directory.path().join("corrupt.checkpoint");
        let mut changed = original.clone();
        let last = changed.last_mut().unwrap();
        *last ^= 1;
        fs::write(&corrupt, changed)?;
        assert!(read_archipelago_checkpoint(&corrupt).is_err());
        assert!(read_archipelago_checkpoint(directory.path()).is_err());

        // Destination refusal happens before reconstruction or stepping, including input=output.
        let args = ContinueArchipelagoArgs {
            checkpoint: path.clone(),
            output: path.clone(),
            barriers: NonZeroU64::new(1).unwrap(),
            brain: BrainPreset::Mlp,
            threads: NonZeroUsize::new(1).unwrap(),
        };
        assert!(
            continue_archipelago(&args)
                .unwrap_err()
                .to_string()
                .contains("already exists")
        );
        assert_eq!(fs::read(&path)?, original);
        #[cfg(unix)]
        {
            let alias = directory.path().join("alias.checkpoint");
            std::os::unix::fs::symlink(&path, &alias)?;
            assert!(read_archipelago_checkpoint(&alias).is_err());
            assert!(write_archipelago_checkpoint(&alias, &cut).is_err());
            assert_eq!(fs::read(&path)?, original);
        }
        Ok(())
    }

    #[test]
    fn recorded_founders_must_match_the_manifest_before_storage_creation() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let config = ScriptBotsConfig {
            rng_seed: Some(42),
            persistence_interval: 1,
            closed: true,
            world_width: 600,
            world_height: 600,
            ..Default::default()
        };
        for (index, (executed, declared)) in [
            (FounderRecipe::Spread, FounderRecipe::CornerGrid.id()),
            (FounderRecipe::CornerGrid, FounderRecipe::Spread.id()),
            (FounderRecipe::Spread, "unknown-founder-recipe"),
        ]
        .into_iter()
        .enumerate()
        {
            let database = directory.path().join(format!("mismatched-{index}.sqlite"));
            let error = run_recorded_archipelago(
                config.clone(),
                2,
                1,
                BrainPreset::Mlp,
                executed,
                database.to_str().context("test database path")?,
                &RecordedArchipelagoOptions::default(),
                |world| {
                    let mut scenario =
                        crate::ScenarioIdentityV0::caller_seeded("recorded-founders");
                    scenario.population_recipe = format!("{declared};brain=mlp");
                    let manifest = crate::RunManifestV3::from_world_with_provenance(
                        crate::RunIdentityV1::new(
                            scriptbots_runtime::RunId::new(1),
                            0,
                            Some(1),
                            None,
                        ),
                        scenario,
                        world,
                        BuildProvenanceV0::current(),
                    )?;
                    Ok(manifest.to_storage_record()?)
                },
            )
            .expect_err("contradictory founder provenance must not create a run database");
            assert!(error.to_string().contains("founder recipe"), "{error:#}");
            assert!(!database.exists());
        }
        assert!(directory.path().read_dir()?.next().is_none());
        Ok(())
    }

    #[test]
    fn recorded_schedule_admission_refuses_invalid_future_patches_before_storage() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let config = ScriptBotsConfig {
            rng_seed: Some(42),
            persistence_interval: 1,
            closed: true,
            world_width: 600,
            world_height: 600,
            ..Default::default()
        };
        for (name, patch) in [
            ("persistence", serde_json::json!({"persistence_interval": 2})),
            ("replay", serde_json::json!({"replay_event_tick_cap": 0})),
            ("seed", serde_json::json!({"rng_seed": 99})),
            ("geometry", serde_json::json!({"world_width": 1200})),
            (
                "population-budget",
                serde_json::json!({"closed": false, "population_minimum": 100_001}),
            ),
            ("non-object", serde_json::Value::Null),
        ] {
            let database = directory.path().join(format!("{name}.sqlite"));
            let result = run_recorded_archipelago(
                config.clone(),
                2,
                2,
                BrainPreset::Mlp,
                FounderRecipe::Spread,
                database.to_str().context("test database path")?,
                &RecordedArchipelagoOptions::default(),
                |world| {
                    let mut scenario = ScenarioIdentityV0::caller_seeded("future-schedule");
                    scenario.population_recipe = format!("{};brain=mlp", FounderRecipe::Spread.id());
                    scenario.interventions.push(crate::ScenarioInterventionV1 {
                        tick: 100,
                        set: patch,
                    });
                    Ok(RunManifestV3::from_world_with_provenance(
                        crate::RunIdentityV1::new(RunId::new(1), 0, Some(2), None),
                        scenario,
                        world,
                        BuildProvenanceV0::current(),
                    )?
                    .to_storage_record()?)
                },
            );
            assert!(result.is_err(), "{name} must refuse even beyond the recording horizon");
            assert!(!database.exists(), "{name} created output before schedule admission");
        }
        assert!(directory.path().read_dir()?.next().is_none());
        Ok(())
    }

    #[test]
    fn recorded_scenario_schedule_preserves_same_boundary_document_order() -> Result<()> {
        let mut scenario = ScenarioIdentityV0::caller_seeded("ordered-schedule");
        scenario.interventions = vec![
            crate::ScenarioInterventionV1 { tick: 3, set: serde_json::json!({"closed": true}) },
            crate::ScenarioInterventionV1 { tick: 0, set: serde_json::json!({"food_growth_rate": 0.03}) },
            crate::ScenarioInterventionV1 { tick: 3, set: serde_json::json!({"closed": false}) },
        ];
        let schedule = scenario_schedule(&scenario)?;
        assert_eq!(schedule.iter().map(|patch| patch.sequence).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(schedule.iter().map(|patch| patch.due_tick.0).collect::<Vec<_>>(), [0, 3, 3]);
        assert_eq!(schedule[1].decode_patch().map_err(anyhow::Error::msg)?, serde_json::json!({"closed": true}));
        assert_eq!(schedule[2].decode_patch().map_err(anyhow::Error::msg)?, serde_json::json!({"closed": false}));
        scenario.bootstrap_ticks = 1;
        assert!(scenario_schedule(&scenario).is_err());
        Ok(())
    }

    #[test]
    fn recorded_migration_is_opt_in_with_explicit_runtime_defaults() -> Result<()> {
        let mut options = RecordedArchipelagoOptions::default();
        let (topology, migration) = options.migration_policy(1)?;
        assert_eq!(topology, Topology::Custom(Vec::new()));
        assert!(migration.is_none());
        options.migration_interval = NonZeroU64::new(2);
        assert!(options.migration_policy(1).is_err());
        let (topology, migration) = options.migration_policy(4)?;
        assert_eq!(topology, Topology::Ring);
        assert_eq!(
            migration,
            Some(ArchipelagoMigration {
                interval_ticks: 2,
                emigrants_per_edge: 1,
                selection_rule: EmigrantSelectionRule::Fittest,
            })
        );
        options.migration_interval = None;
        options.migration_emigrants = NonZeroU32::new(1);
        assert!(options.migration_policy(4).is_err());
        Ok(())
    }

    #[test]
    fn recorded_capture_retries_the_same_tick_and_acknowledges_only_volatile_storage() -> Result<()>
    {
        let capture = Rc::new(RefCell::new(BarrierCapture {
            bytes: MAX_CAPTURE_BYTES,
            ..Default::default()
        }));
        let options = HostCoreOptions {
            initial_playback: PlaybackSnapshot {
                paused: true,
                speed_multiplier: 1.0,
            },
            ..Default::default()
        };
        let world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(42),
            persistence_interval: 1,
            closed: true,
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            ..Default::default()
        })?;
        let mut host = HostCore::with_journal(
            HostSessionId::new(42),
            world,
            options,
            Box::new(IslandCaptureJournal {
                island: IslandId(7),
                capture: Rc::clone(&capture),
                journal: VolatileJournal::default(),
            }),
        )?;
        let mut port = host.local_port();
        let command = CommandId::new(1);
        port.submit(CommandEnvelope::new(command, HostCommand::Step))?;
        host.drive(ManualInstant::from_nanos(0))?;
        assert!(
            capture.borrow().batches.is_empty(),
            "the byte bound must refuse before capturing science"
        );
        let retained = host
            .pending_journal_batch()
            .context("bounded capture must retain the completed batch")?;
        let tick = host.world_tick();
        assert_eq!(tick.0, 1);
        capture.borrow_mut().bytes = 0;
        host.retry_retained_journal()?;
        host.drive(ManualInstant::from_nanos(1))?;
        let capture = capture.borrow();
        assert_eq!(capture.batches.len(), 1);
        let (id, payload) = capture
            .batches
            .get(&IslandId(7))
            .context("retry must capture the island")?;
        assert_eq!(*id, retained.id());
        assert!(Arc::ptr_eq(
            payload,
            retained.persistence().context("science payload")?
        ));
        assert_eq!(
            host.world_tick(),
            tick,
            "retry must not execute a second science tick"
        );
        assert_eq!(
            port.command_status(command)?
                .context("command receipt")?
                .journal(),
            &JournalState::CommittedVolatile
        );
        Ok(())
    }
}
