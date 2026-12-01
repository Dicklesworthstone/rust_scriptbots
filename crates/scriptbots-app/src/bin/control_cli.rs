use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use crossterm::{
    cursor::{Hide, Show},
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use csv::Writer;
use owo_colors::OwoColorize;
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Row, Table},
};
use reqwest::{Client, StatusCode};
use scriptbots_app::control::{
    ApiSchemaDto, ArtifactMetadataDto, CheckpointBranchRequest, CheckpointBranchStatusDto,
    CheckpointCreateRequest, CheckpointMetadataDto, ExperimentBatchStatusDto,
    ExperimentComparisonDto, ExperimentComparisonFamilyDto, ExperimentCreateRequest,
    ExperimentRunArtifactsDto, MAX_ARTIFACT_DOWNLOAD_BYTES, MAX_CHECKPOINT_BRANCH_REQUEST_BYTES,
    MAX_EXPERIMENT_COMPARISON_CHALLENGERS, MAX_EXPERIMENT_COMPARISON_RESPONSE_BYTES,
    MAX_EXPERIMENT_RUN_ARTIFACT_BYTES, MAX_EXPERIMENT_RUN_ARTIFACTS,
    MAX_EXPERIMENT_RUN_ARTIFACTS_RESPONSE_BYTES, MAX_EXPERIMENT_RUN_TOTAL_ARTIFACT_BYTES,
    MAX_STEP_BATCH, MAX_STEP_BATCH_ID_BYTES, MAX_STEP_BATCH_PAGE_BYTES, MAX_STEP_BATCH_PAGE_SIZE,
    MapApplyAgentPolicy, PaginatedArtifactsResponse, PaginatedCheckpointBranchesResponse,
    PaginatedCheckpointsResponse, PaginatedExperimentsResponse, StepBatchDto, StepBatchPhase,
    compute_blake3, compute_sha256,
};
use scriptbots_app::experiment_runner::{EXPERIMENT_ENDPOINT_METRICS, verify_portable_run_bundle};
use scriptbots_app::{
    CommandStatusDto, ConfigPatchRequest, ConfigSnapshot, HydrologySnapshot, KnobApplyRequest,
    KnobEntry, KnobKind, KnobUpdate, STORAGE_SIDECAR_SUFFIXES, default_control_rest_base_url,
    narrative_search::{
        MAX_NARRATIVE_ISLAND_CATALOG_RESPONSE_BYTES, MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES,
        MAX_NARRATIVE_POPULATION_RESPONSE_BYTES,
        NARRATIVE_RUN_CATALOG_SCHEMA, NarrativeIslandCatalogDto, NarrativeIslandCatalogQuery,
        NarrativeAroundQuery, NarrativeRunCatalogDto, NarrativeRunCatalogQuery,
        NarrativeSearchHitDto, NarrativeSearchQuery, execute_narrative_around,
        NarrativePopulationDto, NarrativePopulationQuery, execute_narrative_population,
        execute_narrative_island_catalog, execute_narrative_run_catalog,
        execute_narrative_search, format_hits_table, validate_island_catalog_query,
        validate_island_catalog_response, validate_run_catalog_query,
        validate_population_query, validate_population_response,
    },
};
use scriptbots_core::rng_domains::IslandId;
use scriptbots_runtime::RunId;
use scriptbots_storage::{
    DomainEventPayload, RUN_BUNDLE_SCHEMA_VERSION, RunBundleV1, StorageReader,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

#[cfg(feature = "fast-alloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "scriptbots-control",
    version,
    about = "Interact with ScriptBots runtime controls via REST"
)]
struct Cli {
    /// Base URL for the running ScriptBots REST control API.
    #[arg(
        long,
        env = "SCRIPTBOTS_CONTROL_URL",
        default_value_t = default_control_rest_base_url()
    )]
    base_url: String,

    /// Retry identity for supported commands while the owner retains it.
    ///
    /// Single commands send the `Idempotency-Key` header. For step batches the
    /// key binds a count only for this control-service lifetime. After reservation,
    /// resume execution with the printed batch ID; never recreate an unknown
    /// batch as an execution retry after a service restart.
    #[arg(long, global = true)]
    idempotency_key: Option<String>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List all available configuration knobs and their current values.
    List,
    /// Fetch the complete configuration snapshot as JSON.
    Get,
    /// Update a configuration knob by path.
    Set {
        /// Dot-delimited knob path (e.g. world_width or neuroflow.enabled).
        path: String,
        /// New value expressed as JSON (unquoted literal, or a raw string fallback).
        value: String,
    },
    /// Apply a JSON patch object to the configuration.
    Patch {
        /// Optional file to read the JSON patch from; if omitted, read from the CLI arguments.
        #[arg(short, long)]
        file: Option<PathBuf>,
        /// Inline JSON (joined with spaces) when --file is not supplied.
        json: Vec<String>,
    },
    /// Launch an updating TUI dashboard to monitor knobs.
    Watch {
        /// Refresh interval in milliseconds.
        #[arg(long, default_value_t = 500)]
        interval_ms: u64,
    },
    /// Export recent metrics, tick records or journal domain events to CSV from a FrankenSQLite run.
    Export {
        /// Kind of dataset to export.
        #[arg(value_enum)]
        kind: ExportKind,
        /// Path to the SQLite database file generated by the simulation.
        #[arg(long = "db", value_name = "FILE")]
        database: PathBuf,
        /// Destination CSV file path (directories created as needed).
        #[arg(long, value_name = "FILE")]
        out: PathBuf,
        /// Limit to the most recent N rows (oldest-first in the output). Defaults to 4096.
        #[arg(long, value_name = "ROWS")]
        last: Option<usize>,
        /// Select one canonical run ID in a database containing multiple runs.
        #[arg(long)]
        run_id: Option<RunId>,
        /// Select one recorded island for metrics or ticks; journal events refuse this flag.
        #[arg(long)]
        island_id: Option<u32>,
    },
    /// List available scenario presets.
    Presets,
    /// Apply a preset by name via REST.
    ApplyPreset {
        /// Preset name to apply (see `presets`).
        name: String,
    },
    /// Save the presented terminal frame (plain or ANSI), or a GUI PNG, via REST.
    Screenshot {
        /// Output path, for example frame.txt, frame.ans, or frame.png.
        #[arg(long, value_name = "FILE")]
        out: PathBuf,
        /// PNG image export (GUI renderer view).
        #[arg(long = "png", default_value_t = false)]
        png: bool,
        /// Preserve the presented terminal frame's colors and text styles.
        #[arg(long, conflicts_with = "png")]
        ansi: bool,
    },
    /// Show hydrology metrics and raw layers.
    Hydrology,
    /// Pause the running simulation.
    Pause,
    /// Resume the running simulation.
    Resume,
    /// Request N single steps, retaining a resumable batch when N exceeds one.
    Step {
        /// Number of steps; defaults to one. Also accepted as --count.
        #[arg(value_name = "COUNT", conflicts_with = "count_option")]
        count: Option<u64>,
        #[arg(long = "count", value_name = "COUNT", conflicts_with = "count")]
        count_option: Option<u64>,
        /// Maximum seconds to wait for a multi-step batch; retain its ID on timeout.
        #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=300))]
        wait_seconds: u64,
    },
    /// Continue an existing step batch by its exact ID; never create a replacement.
    ResumeStepBatch {
        id: String,
        #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=300))]
        wait_seconds: u64,
    },
    /// Read one bounded page of a step batch's retained command receipts.
    LookupStepBatch {
        id: String,
        #[arg(long, default_value_t = 0)]
        offset: u64,
        #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u16).range(1..=16))]
        limit: u16,
    },
    /// Set target simulation speed multiplier.
    Speed {
        /// Speed multiplier value (e.g. 1.0, 2.0, 0.5).
        value: f32,
    },
    /// Fetch current simulation status.
    Status,
    /// Request graceful simulation shutdown.
    Shutdown,
    /// Look up status of a command by ID.
    LookupStatus {
        /// Command ID to look up (e.g. cmd-1).
        id: String,
    },
    /// Generate a procedural map artifact via the REST API.
    MapGenerate {
        /// Map grid width in cells.
        #[arg(long)]
        width: Option<u32>,
        /// Map grid height in cells.
        #[arg(long)]
        height: Option<u32>,
        /// Cell size in world units.
        #[arg(long)]
        cell_size: Option<u32>,
        /// Random seed for generation.
        #[arg(long)]
        seed: Option<u64>,
        /// Optional tileset specification JSON file.
        #[arg(long, conflicts_with = "sample")]
        tileset: Option<PathBuf>,
        /// Periodic exemplar sample specification JSON file (bounded in core).
        #[arg(long, conflicts_with = "tileset")]
        sample: Option<PathBuf>,
        /// Output file path to save the generated map artifact (Postcard or JSON depending on extension).
        #[arg(long, short)]
        out: Option<PathBuf>,
    },
    /// Apply a map artifact to the running simulation via REST.
    MapApply {
        /// Path to map artifact file (postcard binary or JSON).
        #[arg(long, short)]
        file: PathBuf,
        /// Retain, reposition or record deaths for agents on deep water.
        #[arg(long, value_enum, default_value = "retain")]
        existing_agent_policy: MapApplyAgentPolicy,
        /// Reject if the owner's scientific revision has changed since this observation.
        #[arg(long)]
        expected_scientific_revision: Option<u64>,
    },
    /// Apply an environmental or population intervention via REST.
    Intervene {
        #[command(subcommand)]
        sub: InterveneSubcommand,
    },
    /// Search or browse narrative event records via REST or FrankenSQLite.
    Narrative {
        #[command(subcommand)]
        sub: NarrativeSubcommand,
    },
    /// Create, inspect, stop, resume, or compare matched-seed experiments.
    Experiment {
        #[command(subcommand)]
        sub: ExperimentSubcommand,
    },
    /// Capture and inspect saved scientific checkpoints, or download verified bytes.
    Checkpoint {
        #[command(subcommand)]
        sub: CheckpointSubcommand,
    },
    /// Discover run artifacts and download them with checksum verification.
    Artifact {
        #[command(subcommand)]
        sub: ArtifactSubcommand,
    },
    /// Print the server's versioned REST, MCP and data-schema discovery as JSON.
    Schema,
}

/// Fetch one bounded catalog page; the response retains the server's next cursor.
#[derive(Args, Debug)]
struct CatalogPageArgs {
    /// Maximum records on this page (1..=100).
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u16).range(1..=100))]
    limit: u16,
    /// Opaque next_cursor returned by the previous page.
    #[arg(long)]
    cursor: Option<String>,
}

#[derive(Subcommand, Debug)]
enum ExperimentSubcommand {
    /// Submit an ExperimentCreateRequest JSON file; prints the observed batch status.
    Create {
        /// JSON request file, or '-' for stdin (at most 1 MiB).
        #[arg(long, short)]
        file: PathBuf,
    },
    /// List experiments, including capacity and the next-page cursor, as JSON.
    List {
        #[command(flatten)]
        page: CatalogPageArgs,
    },
    /// Read the saved status and per-run results as JSON.
    Status { id: String },
    /// Inspect every verified downloadable file of one completed run as JSON.
    RunArtifacts { id: String, run_id: String },
    /// Download and verify one complete portable run bundle into a new directory.
    DownloadRun {
        id: String,
        run_id: String,
        /// Fresh directory; existing files or directories are never replaced.
        #[arg(long, value_name = "DIRECTORY")]
        out: PathBuf,
    },
    /// Request a cooperative stop; returned status may still be 'cancelling'.
    Cancel { id: String },
    /// Resume a stopped batch from its verified saved progress.
    Resume { id: String },
    /// Retry failed runs from verified checkpoints, preserving failure evidence.
    RetryFailed {
        id: String,
        /// Exact generation printed by experiment status; stale requests refuse.
        #[arg(long)]
        expected_generation: u64,
    },
    /// Compare verified completed cohorts (challenger minus baseline), as JSON.
    Compare {
        id: String,
        #[arg(long)]
        baseline: String,
        #[arg(long)]
        challenger: String,
        /// Canonical final-state metric; a larger value is not a fitness verdict.
        #[arg(long, default_value = "alive_agents", value_parser = clap::builder::PossibleValuesParser::new(EXPERIMENT_ENDPOINT_METRICS))]
        metric: String,
    },
    /// Compare one complete arm-by-endpoint family with joint statistical correction.
    CompareFamily {
        id: String,
        #[arg(long)]
        baseline: String,
        /// One to seven distinct arms; repeat the flag or separate names with commas.
        #[arg(long = "challenger", required = true, num_args = 1.., value_delimiter = ',')]
        challengers: Vec<String>,
        /// Final-state endpoints in report order; repeat or separate with commas.
        #[arg(long = "metric", default_value = "alive_agents", num_args = 1.., value_delimiter = ',',
            value_parser = clap::builder::PossibleValuesParser::new(EXPERIMENT_ENDPOINT_METRICS))]
        metrics: Vec<String>,
    },
}

#[derive(Subcommand, Debug)]
enum CheckpointSubcommand {
    /// Save the current owner boundary; prints actual saved metadata, not a resume guarantee.
    Create {
        #[arg(long)]
        description: Option<String>,
    },
    /// List saved checkpoints, retention usage and the next-page cursor as JSON.
    List {
        #[command(flatten)]
        page: CatalogPageArgs,
    },
    /// Read metadata for one saved checkpoint.
    Status { id: String },
    /// Download one checkpoint after verifying its metadata and both checksums.
    Download {
        id: String,
        /// New destination file; existing files and symbolic links are refused.
        #[arg(long, short)]
        out: PathBuf,
    },
    /// Run or inspect an independent future from a saved cut; the live owner is unchanged.
    Branch {
        #[command(subcommand)]
        sub: CheckpointBranchSubcommand,
    },
}

#[derive(Subcommand, Debug)]
enum CheckpointBranchSubcommand {
    /// Page admitted studies, including recovered terminal history; never reruns a study.
    List {
        #[command(flatten)]
        page: CatalogPageArgs,
    },
    /// Admit a bounded branch study; poll status to observe completion and its report.
    Create {
        /// CheckpointBranchRequest JSON file or '-' for stdin (at most 16 KiB).
        /// Must include checkpoint_id, branch_name, ticks and idempotency_key.
        /// Optional intervention_delay_ticks applies a treatment after that many
        /// completed transitions from the saved cut (default 0; strictly less than ticks).
        #[arg(long, short)]
        file: PathBuf,
    },
    /// Read observed branch progress and its source checkpoint identity as JSON.
    Status { id: String },
    /// Request a cooperative stop; 'cancelling' does not mean it has stopped yet.
    Cancel { id: String },
}

#[derive(Subcommand, Debug)]
enum ArtifactSubcommand {
    /// List artifacts, byte counts, checksums and the next-page cursor as JSON.
    List {
        #[command(flatten)]
        page: CatalogPageArgs,
    },
    /// Read metadata for one artifact.
    Status { id: String },
    /// Download at most 64 MiB and verify BLAKE3 and SHA-256 before opening --out.
    Download {
        id: String,
        /// New destination file; the remote filename never selects a local path.
        #[arg(long, short)]
        out: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum NarrativeSubcommand {
    /// Inspect a latest or historical population window for one exact recorded run and island.
    Population {
        /// Required stored run ID (32 lowercase hexadecimal characters).
        #[arg(long)]
        run_id: String,
        /// Required recorded island, including an explicit zero.
        #[arg(long)]
        island_id: u32,
        /// Number of newest recorded summaries (1..=256, default 64).
        #[arg(long, short)]
        limit: Option<usize>,
        /// Inclusive maximum recorded tick (canonical decimal u64); omit for the latest window.
        #[arg(long)]
        through_tick: Option<String>,
        /// Emit exact scope, counts, actual ticks and omission evidence as JSON.
        #[arg(long)]
        json: bool,
        /// Read a recorded database directly without a running server.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Discover recorded runs before selecting one for historical event queries.
    Runs {
        /// Maximum number of runs in this page (1..=32, default 16).
        #[arg(long, short)]
        limit: Option<usize>,
        /// Exact next_cursor returned by the preceding page.
        #[arg(long)]
        cursor: Option<String>,
        /// Emit the page and its continuation cursor as structured JSON.
        #[arg(long)]
        json: bool,
        /// Query a recorded database directly without a running server.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Discover recorded islands and their retained evidence before selecting one.
    Islands {
        /// Stored run ID; required when the database contains multiple runs.
        #[arg(long)]
        run_id: Option<String>,
        /// Exclusive next_after_island_id returned by the preceding page.
        #[arg(long)]
        after_island_id: Option<u32>,
        /// Maximum number of islands in this page (default 16, maximum 64).
        #[arg(long, short)]
        limit: Option<usize>,
        /// Emit exact evidence counts, scope and continuation as structured JSON.
        #[arg(long)]
        json: bool,
        /// Query a recorded database directly without a running server.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Full-text search over narrative events using BM25 ranking.
    Search {
        /// Query string to match against narrative events.
        query: String,
        /// Optional inclusive starting tick.
        #[arg(long = "from-tick")]
        from_tick: Option<u64>,
        /// Optional exclusive ending tick.
        #[arg(long = "to-tick")]
        to_tick: Option<u64>,
        /// Maximum number of events to return.
        #[arg(long, short)]
        limit: Option<usize>,
        /// Emit results as structured JSON instead of a formatted table.
        #[arg(long)]
        json: bool,
        /// Optional path to SQLite database for direct querying without a running server.
        #[arg(long = "db")]
        db: Option<PathBuf>,
        /// Stored run ID (32 lowercase hex characters); required for a multi-run database.
        #[arg(long)]
        run_id: Option<String>,
        /// Restrict persisted results to one island; requires --db or server storage.
        #[arg(long)]
        island_id: Option<u32>,
    },
    /// Retrieve chronological event window around a specific tick.
    Around {
        /// Center tick to retrieve events around.
        tick: u64,
        /// Half-window size in ticks (events within [tick - window, tick + window]).
        #[arg(long)]
        window: Option<u64>,
        /// Emit results as structured JSON instead of a formatted table.
        #[arg(long)]
        json: bool,
        /// Optional path to SQLite database for direct querying without a running server.
        #[arg(long = "db")]
        db: Option<PathBuf>,
        /// Stored run ID (32 lowercase hex characters); required for a multi-run database.
        #[arg(long)]
        run_id: Option<String>,
        /// Restrict persisted results to one island; requires --db or server storage.
        #[arg(long)]
        island_id: Option<u32>,
    },
}

#[derive(Subcommand, Debug)]
enum InterveneSubcommand {
    /// Drought intervention reducing food growth rate.
    Drought {
        /// Duration of the drought in simulation ticks.
        duration_ticks: u64,
        /// Severity penalty applied to food growth rate.
        severity: f32,
        /// Optional center x,y and radius disc region: "x,y,r".
        #[arg(long)]
        disc: Option<String>,
        /// Optional x,y,width,height rect region: "x,y,w,h".
        #[arg(long)]
        rect: Option<String>,
    },
    /// Food embargo zeroing food growth and consumption in region.
    Embargo {
        /// Duration of the embargo in simulation ticks.
        duration_ticks: u64,
        /// Optional center x,y and radius disc region: "x,y,r".
        #[arg(long)]
        disc: Option<String>,
        /// Optional x,y,width,height rect region: "x,y,w,h".
        #[arg(long)]
        rect: Option<String>,
    },
    /// Resource bloom increasing food growth and capacity.
    Bloom {
        /// Duration of the bloom in simulation ticks.
        duration_ticks: u64,
        /// Bonus growth rate factor.
        bonus_rate: f32,
        /// Optional center x,y and radius disc region: "x,y,r".
        #[arg(long)]
        disc: Option<String>,
        /// Optional x,y,width,height rect region: "x,y,w,h".
        #[arg(long)]
        rect: Option<String>,
    },
    /// Meteor strike devastating life and terrain.
    Meteor {
        /// Blast energy.
        energy: f32,
        /// Blast radius.
        radius: f32,
        /// Impact center X coordinate.
        center_x: f32,
        /// Impact center Y coordinate.
        center_y: f32,
    },
    /// Paint terrain in region.
    PaintTerrain {
        /// Terrain kind: deepwater, shallowwater, sand, grass, bloom, rock.
        kind: String,
        /// Optional center x,y and radius disc region: "x,y,r".
        #[arg(long)]
        disc: Option<String>,
        /// Optional x,y,width,height rect region: "x,y,w,h".
        #[arg(long)]
        rect: Option<String>,
    },
    /// Inject cohort of founder agents.
    InjectCohort {
        /// Number of agents to spawn.
        count: usize,
        /// Herbivore tendency [0.0, 1.0].
        tendency: f32,
        /// Injection area center X coordinate.
        center_x: f32,
        /// Injection area center Y coordinate.
        center_y: f32,
        /// Injection area radius.
        radius: f32,
    },
    /// Set world boundary open/closed.
    SetClosedWorld {
        /// Whether world boundaries are closed/reflective rather than toroidal.
        closed: bool,
    },
    /// Spawn from MAP-Elites archive.
    SpawnFromArchive {
        /// Number of elite agents to resurrect.
        count: usize,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ExportKind {
    Metrics,
    Ticks,
    /// Normalized birth, death and aggregate-combat events from the durable host journal.
    /// Needs a finished run database: the reader validates every projection batch first.
    DomainEvents,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Export {
            kind,
            database,
            out,
            last,
            run_id,
            island_id,
        } => export_command(kind, database, out, last, run_id, island_id.map(IslandId))?,
        other => {
            let client = Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .context("failed to build HTTP client")?;
            let key = cli.idempotency_key.as_deref();
            match other {
                Command::List => list_command(&client, &cli.base_url).await?,
                Command::Get => get_command(&client, &cli.base_url).await?,
                Command::Set { path, value } => {
                    set_command(&client, &cli.base_url, path, value).await?
                }
                Command::Patch { file, json } => {
                    patch_command(&client, &cli.base_url, file, json).await?
                }
                Command::Watch { interval_ms } => {
                    run_watch(
                        client.clone(),
                        cli.base_url.clone(),
                        Duration::from_millis(interval_ms),
                    )
                    .await?
                }
                Command::Export { .. } => unreachable!("handled in outer match"),
                Command::Presets => presets_list(&client, &cli.base_url).await?,
                Command::ApplyPreset { name } => {
                    presets_apply(&client, &cli.base_url, &name).await?
                }
                Command::Screenshot { out, png, ansi } => {
                    screenshot_request(&client, &cli.base_url, out, png, ansi).await?
                }
                Command::Hydrology => hydrology_command(&client, &cli.base_url).await?,
                Command::Pause => pause_command(&client, &cli.base_url, key).await?,
                Command::Resume => resume_command(&client, &cli.base_url, key).await?,
                Command::Step {
                    count,
                    count_option,
                    wait_seconds,
                } => {
                    step_command(
                        &client,
                        &cli.base_url,
                        count_option.or(count).unwrap_or(1),
                        key,
                        wait_seconds,
                    )
                    .await?
                }
                Command::ResumeStepBatch { id, wait_seconds } => {
                    resume_step_batch_command(&client, &cli.base_url, &id, wait_seconds).await?
                }
                Command::LookupStepBatch { id, offset, limit } => {
                    lookup_step_batch_command(&client, &cli.base_url, &id, offset, limit).await?
                }
                Command::Speed { value } => {
                    speed_command(&client, &cli.base_url, value, key).await?
                }
                Command::Status => status_command(&client, &cli.base_url).await?,
                Command::Shutdown => shutdown_command(&client, &cli.base_url).await?,
                Command::LookupStatus { id } => {
                    lookup_status_command(&client, &cli.base_url, &id).await?
                }
                Command::MapGenerate {
                    width,
                    height,
                    cell_size,
                    seed,
                    tileset,
                    sample,
                    out,
                } => {
                    map_generate_command(
                        &client,
                        &cli.base_url,
                        width,
                        height,
                        cell_size,
                        seed,
                        tileset,
                        sample,
                        out,
                    )
                    .await?
                }
                Command::MapApply {
                    file,
                    existing_agent_policy,
                    expected_scientific_revision,
                } => {
                    map_apply_command(
                        &client,
                        &cli.base_url,
                        file,
                        existing_agent_policy,
                        expected_scientific_revision,
                        key,
                    )
                    .await?
                }
                Command::Intervene { sub } => {
                    intervene_command(&client, &cli.base_url, sub, key).await?
                }
                Command::Narrative { sub } => {
                    narrative_command(&client, &cli.base_url, sub).await?
                }
                Command::Experiment { sub } => {
                    let response = experiment_request(&client, &cli.base_url, sub, key).await?;
                    println!("{}", serde_json::to_string_pretty(&response)?);
                }
                Command::Checkpoint { sub } => {
                    let response = checkpoint_request(&client, &cli.base_url, sub, key).await?;
                    println!("{}", serde_json::to_string_pretty(&response)?);
                }
                Command::Artifact { sub } => {
                    let response = artifact_request(&client, &cli.base_url, sub).await?;
                    println!("{}", serde_json::to_string_pretty(&response)?);
                }
                Command::Schema => {
                    let response = data_json::<ApiSchemaDto>(
                        client.get(data_api_url(&cli.base_url, &["schema"])?),
                    )
                    .await?;
                    println!("{}", serde_json::to_string_pretty(&response)?);
                }
            }
        }
    }

    Ok(())
}

/// Client-side bounds apply even when a peer omits or lies about Content-Length.
const MAX_DATA_JSON_BYTES: usize = 16 * 1024 * 1024;
const MAX_EXPERIMENT_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_DATA_ERROR_BYTES: usize = 64 * 1024;
const DATA_REQUEST_TIMEOUT: Duration = Duration::from_secs(180);

fn data_api_url(base: &str, segments: &[&str]) -> Result<reqwest::Url> {
    let mut url = reqwest::Url::parse(base).context("invalid control API base URL")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        bail!("control API base URL must be HTTP(S) without a query or fragment");
    }
    for segment in segments {
        if segment.is_empty()
            || segment.len() > 128
            || segment.contains("..")
            || *segment == "."
            || !segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            bail!(
                "API identity must be 1..=128 ASCII letters, digits, '.', '_' or '-', without traversal"
            );
        }
    }
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("control API base URL cannot contain path segments"))?;
        path.pop_if_empty().extend(["api", "v1"]);
        path.extend(segments.iter().copied());
    }
    Ok(url)
}

fn catalog_request(
    client: &Client,
    base_url: &str,
    collection: &[&str],
    page: &CatalogPageArgs,
) -> Result<reqwest::RequestBuilder> {
    if !(1..=100).contains(&page.limit) {
        bail!("catalog --limit must be in 1..=100");
    }
    let mut request = client
        .get(data_api_url(base_url, collection)?)
        .query(&[("limit", page.limit)]);
    if let Some(cursor) = &page.cursor {
        if cursor.is_empty() || cursor.len() > 1024 {
            bail!("catalog --cursor must contain 1..=1024 bytes");
        }
        request = request.query(&[("cursor", cursor)]);
    }
    Ok(request)
}

async fn bounded_response_bytes(mut response: reqwest::Response, limit: usize) -> Result<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|size| size > limit as u64)
    {
        bail!("control API response exceeds the {limit}-byte client limit");
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .context("failed to read control API response")?
    {
        if chunk.len() > limit.saturating_sub(bytes.len()) {
            bail!("control API response exceeds the {limit}-byte client limit");
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn data_json<T>(request: reqwest::RequestBuilder) -> Result<Value>
where
    T: DeserializeOwned + serde::Serialize,
{
    serde_json::to_value(data_response::<T>(request).await?)
        .context("failed to encode control data response")
}

async fn data_response<T: DeserializeOwned>(request: reqwest::RequestBuilder) -> Result<T> {
    data_response_with_limit(request, MAX_DATA_JSON_BYTES).await
}

async fn data_response_with_limit<T: DeserializeOwned>(
    request: reqwest::RequestBuilder,
    success_limit: usize,
) -> Result<T> {
    let response =
        request.timeout(DATA_REQUEST_TIMEOUT).send().await.context(
            "control data request failed; inspect saved status before retrying a mutation",
        )?;
    let status = response.status();
    let limit = if status.is_success() {
        success_limit
    } else {
        MAX_DATA_ERROR_BYTES
    };
    let bytes = bounded_response_bytes(response, limit)
        .await
        .with_context(|| format!("failed to read control API response ({status})"))?;
    if !status.is_success() {
        bail!(
            "control API request failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    serde_json::from_slice(&bytes).context("failed to decode the expected control data response")
}

fn read_experiment_request(file: &Path, key: Option<&str>) -> Result<ExperimentCreateRequest> {
    let mut bytes = Vec::new();
    let limit = u64::try_from(MAX_EXPERIMENT_REQUEST_BYTES).expect("client input bound fits u64");
    if file == Path::new("-") {
        io::stdin()
            .lock()
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .context("failed to read experiment JSON from stdin")?;
    } else {
        let metadata = fs::metadata(file)
            .with_context(|| format!("failed to inspect experiment request {}", file.display()))?;
        if !metadata.is_file() || metadata.len() > limit {
            bail!("experiment request must be a regular file of at most {limit} bytes");
        }
        fs::File::open(file)
            .with_context(|| format!("failed to open experiment request {}", file.display()))?
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .context("failed to read experiment request")?;
    }
    if bytes.len() > MAX_EXPERIMENT_REQUEST_BYTES {
        bail!("experiment request exceeds the {limit}-byte input limit");
    }
    let mut request: ExperimentCreateRequest =
        serde_json::from_slice(&bytes).context("invalid ExperimentCreateRequest JSON")?;
    if let Some(key) = key {
        if request
            .idempotency_key
            .as_deref()
            .is_some_and(|body_key| body_key != key)
        {
            bail!("--idempotency-key conflicts with the key in the experiment request");
        }
        request.idempotency_key = Some(key.to_owned());
    }
    if serde_json::to_vec(&request)?.len() > MAX_EXPERIMENT_REQUEST_BYTES {
        bail!("serialized experiment request exceeds the {limit}-byte input limit");
    }
    Ok(request)
}

async fn experiment_request(
    client: &Client,
    base_url: &str,
    command: ExperimentSubcommand,
    key: Option<&str>,
) -> Result<Value> {
    match command {
        ExperimentSubcommand::Create { file } => {
            let body = read_experiment_request(&file, key)?;
            let mut request = client
                .post(data_api_url(base_url, &["experiments"])?)
                .json(&body);
            if let Some(key) = key {
                request = request.header("Idempotency-Key", key);
            }
            data_json::<ExperimentBatchStatusDto>(request).await
        }
        ExperimentSubcommand::List { page } => {
            data_json::<PaginatedExperimentsResponse>(catalog_request(
                client,
                base_url,
                &["experiments"],
                &page,
            )?)
            .await
        }
        ExperimentSubcommand::Status { id } => {
            data_json::<ExperimentBatchStatusDto>(
                client.get(data_api_url(base_url, &["experiments", &id])?),
            )
            .await
        }
        ExperimentSubcommand::RunArtifacts { id, run_id } => {
            let (inventory, _) = read_run_artifacts(client, base_url, &id, &run_id).await?;
            Ok(serde_json::to_value(inventory)?)
        }
        ExperimentSubcommand::DownloadRun { id, run_id, out } => {
            download_experiment_run(client, base_url, &id, &run_id, &out).await
        }
        ExperimentSubcommand::Cancel { id } => {
            data_json::<ExperimentBatchStatusDto>(
                client.post(data_api_url(base_url, &["experiments", &id, "cancel"])?),
            )
            .await
        }
        ExperimentSubcommand::Resume { id } => {
            data_json::<ExperimentBatchStatusDto>(
                client.post(data_api_url(base_url, &["experiments", &id, "resume"])?),
            )
            .await
        }
        ExperimentSubcommand::RetryFailed {
            id,
            expected_generation,
        } => {
            data_json::<ExperimentBatchStatusDto>(
                client
                    .post(data_api_url(
                        base_url,
                        &["experiments", &id, "retry-failed"],
                    )?)
                    .json(&serde_json::json!({ "expected_generation": expected_generation })),
            )
            .await
        }
        ExperimentSubcommand::Compare {
            id,
            baseline,
            challenger,
            metric,
        } => {
            if !EXPERIMENT_ENDPOINT_METRICS.contains(&metric.as_str()) {
                bail!(
                    "unknown endpoint metric; expected {}",
                    EXPERIMENT_ENDPOINT_METRICS.join(", ")
                );
            }
            let body = serde_json::json!({
                "baseline_variant": baseline,
                "challenger_variant": challenger,
                "metric": metric,
            });
            if serde_json::to_vec(&body)?.len() > 4096 {
                bail!("comparison request exceeds the API's 4096-byte limit");
            }
            data_json::<ExperimentComparisonDto>(
                client
                    .post(data_api_url(base_url, &["experiments", &id, "compare"])?)
                    .json(&body),
            )
            .await
        }
        ExperimentSubcommand::CompareFamily {
            id,
            baseline,
            challengers,
            metrics,
        } => {
            let body = experiment_family_body(&baseline, &challengers, &metrics)?;
            let family = data_response_with_limit::<ExperimentComparisonFamilyDto>(
                client
                    .post(data_api_url(
                        base_url,
                        &["experiments", &id, "compare-family"],
                    )?)
                    .json(&body),
                MAX_EXPERIMENT_COMPARISON_RESPONSE_BYTES,
            )
            .await?;
            Ok(serde_json::to_value(family)?)
        }
    }
}

fn experiment_family_body(
    baseline: &str,
    challengers: &[String],
    metrics: &[String],
) -> Result<Value> {
    if challengers.is_empty() || challengers.len() > MAX_EXPERIMENT_COMPARISON_CHALLENGERS {
        bail!("choose between one and {MAX_EXPERIMENT_COMPARISON_CHALLENGERS} challenger variants");
    }
    if baseline.is_empty()
        || challengers.iter().enumerate().any(|(index, challenger)| {
            challenger.is_empty()
                || challenger == baseline
                || challengers[..index].contains(challenger)
        })
    {
        bail!("comparison family requires distinct, nonempty baseline and challenger variants");
    }
    if metrics.is_empty()
        || metrics.len() > EXPERIMENT_ENDPOINT_METRICS.len()
        || metrics.iter().enumerate().any(|(index, metric)| {
            !EXPERIMENT_ENDPOINT_METRICS.contains(&metric.as_str())
                || metrics[..index].contains(metric)
        })
    {
        bail!(
            "choose distinct endpoint metrics from {}",
            EXPERIMENT_ENDPOINT_METRICS.join(", ")
        );
    }
    let body = serde_json::json!({
        "baseline_variant": baseline,
        "challenger_variants": challengers,
        "metrics": metrics,
    });
    if serde_json::to_vec(&body)?.len() > 4096 {
        bail!("comparison family request exceeds the API's 4096-byte limit");
    }
    Ok(body)
}

async fn checkpoint_request(
    client: &Client,
    base_url: &str,
    command: CheckpointSubcommand,
    key: Option<&str>,
) -> Result<Value> {
    match command {
        CheckpointSubcommand::Create { description } => {
            if description.as_ref().is_some_and(|value| value.len() > 4096) {
                bail!("checkpoint description exceeds the API's 4096-byte limit");
            }
            if key.is_some_and(|value| value.is_empty() || value.len() > 1024) {
                bail!("checkpoint idempotency key must contain 1..=1024 bytes");
            }
            let body = CheckpointCreateRequest {
                description,
                idempotency_key: key.map(str::to_owned),
            };
            let mut request = client
                .post(data_api_url(base_url, &["checkpoints"])?)
                .json(&body);
            if let Some(key) = key {
                request = request.header("Idempotency-Key", key);
            }
            data_json::<CheckpointMetadataDto>(request).await
        }
        CheckpointSubcommand::List { page } => {
            data_json::<PaginatedCheckpointsResponse>(catalog_request(
                client,
                base_url,
                &["checkpoints"],
                &page,
            )?)
            .await
        }
        CheckpointSubcommand::Status { id } => {
            data_json::<CheckpointMetadataDto>(
                client.get(data_api_url(base_url, &["checkpoints", &id])?),
            )
            .await
        }
        CheckpointSubcommand::Download { id, out } => {
            ensure_new_download_destination(&out)?;
            let checkpoint: CheckpointMetadataDto =
                data_response(client.get(data_api_url(base_url, &["checkpoints", &id])?)).await?;
            if checkpoint.checkpoint_id != id {
                bail!("checkpoint response identity differs from the requested checkpoint");
            }
            download_artifact(client, base_url, &id, &out, Some(&checkpoint)).await
        }
        CheckpointSubcommand::Branch { sub } => {
            checkpoint_branch_request(client, base_url, sub, key).await
        }
    }
}

fn read_checkpoint_branch_request(
    file: &Path,
    key: Option<&str>,
) -> Result<CheckpointBranchRequest> {
    let mut bytes = Vec::new();
    let limit = u64::try_from(MAX_CHECKPOINT_BRANCH_REQUEST_BYTES)
        .expect("checkpoint branch input bound fits u64");
    if file == Path::new("-") {
        io::stdin()
            .lock()
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .context("failed to read checkpoint branch JSON from stdin")?;
    } else {
        let metadata = fs::metadata(file).with_context(|| {
            format!(
                "failed to inspect checkpoint branch request {}",
                file.display()
            )
        })?;
        if !metadata.is_file() || metadata.len() > limit {
            bail!("checkpoint branch request must be a regular file of at most {limit} bytes");
        }
        fs::File::open(file)
            .with_context(|| {
                format!(
                    "failed to open checkpoint branch request {}",
                    file.display()
                )
            })?
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .context("failed to read checkpoint branch request")?;
    }
    if bytes.len() > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES {
        bail!("checkpoint branch request exceeds the {limit}-byte input limit");
    }
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        bail!("checkpoint branch request must be a JSON object");
    }
    let request: CheckpointBranchRequest =
        serde_json::from_slice(&bytes).context("invalid CheckpointBranchRequest JSON")?;
    if key.is_some_and(|key| key != request.idempotency_key) {
        bail!("--idempotency-key conflicts with the key in the checkpoint branch request");
    }
    request
        .validate_shape()
        .context("invalid checkpoint branch request")?;
    if serde_json::to_vec(&request)?.len() > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES {
        bail!("serialized checkpoint branch request exceeds the {limit}-byte input limit");
    }
    Ok(request)
}

async fn checkpoint_branch_request(
    client: &Client,
    base_url: &str,
    command: CheckpointBranchSubcommand,
    key: Option<&str>,
) -> Result<Value> {
    match command {
        CheckpointBranchSubcommand::List { page } => {
            data_json::<PaginatedCheckpointBranchesResponse>(catalog_request(
                client,
                base_url,
                &["checkpoints", "branches"],
                &page,
            )?)
            .await
        }
        CheckpointBranchSubcommand::Create { file } => {
            let body = read_checkpoint_branch_request(&file, key)?;
            let mut request = client
                .post(data_api_url(base_url, &["checkpoints", "branches"])?)
                .json(&body);
            if let Some(key) = key {
                request = request.header("Idempotency-Key", key);
            }
            data_json::<CheckpointBranchStatusDto>(request).await
        }
        CheckpointBranchSubcommand::Status { id } => {
            data_json::<CheckpointBranchStatusDto>(
                client.get(data_api_url(base_url, &["checkpoints", "branches", &id])?),
            )
            .await
        }
        CheckpointBranchSubcommand::Cancel { id } => {
            data_json::<CheckpointBranchStatusDto>(client.post(data_api_url(
                base_url,
                &["checkpoints", "branches", &id, "cancel"],
            )?))
            .await
        }
    }
}

async fn artifact_request(
    client: &Client,
    base_url: &str,
    command: ArtifactSubcommand,
) -> Result<Value> {
    match command {
        ArtifactSubcommand::List { page } => {
            data_json::<PaginatedArtifactsResponse>(catalog_request(
                client,
                base_url,
                &["artifacts"],
                &page,
            )?)
            .await
        }
        ArtifactSubcommand::Status { id } => {
            data_json::<ArtifactMetadataDto>(
                client.get(data_api_url(base_url, &["artifacts", &id])?),
            )
            .await
        }
        ArtifactSubcommand::Download { id, out } => {
            download_artifact(client, base_url, &id, &out, None).await
        }
    }
}

fn ensure_new_download_destination(out: &Path) -> Result<()> {
    if out.file_name().is_none() {
        bail!("download destination must name a new path");
    }
    match fs::symlink_metadata(out) {
        Ok(_) => bail!(
            "download destination {} already exists; choose a new path",
            out.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error)
            .with_context(|| format!("failed to inspect download destination {}", out.display())),
    }
}

fn artifact_download_size(metadata: &ArtifactMetadataDto) -> Result<usize> {
    let size =
        usize::try_from(metadata.byte_size).context("artifact byte count exceeds this platform")?;
    if size > MAX_ARTIFACT_DOWNLOAD_BYTES {
        bail!("artifact exceeds the {MAX_ARTIFACT_DOWNLOAD_BYTES}-byte download limit");
    }
    for (name, digest) in [
        ("BLAKE3", &metadata.checksum_blake3),
        ("SHA-256", &metadata.checksum_sha256),
    ] {
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            bail!("artifact metadata contains an invalid {name} checksum");
        }
    }
    Ok(size)
}

fn verify_artifact_headers(
    response: &reqwest::Response,
    metadata: &ArtifactMetadataDto,
) -> Result<()> {
    if response
        .content_length()
        .is_some_and(|size| size != metadata.byte_size)
    {
        bail!("artifact Content-Length differs from the saved metadata");
    }
    for (name, expected) in [
        (
            "x-scriptbots-checksum-blake3",
            metadata.checksum_blake3.as_str(),
        ),
        (
            "x-scriptbots-checksum-sha256",
            metadata.checksum_sha256.as_str(),
        ),
        ("content-type", metadata.content_type.as_str()),
    ] {
        let actual = response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok());
        if actual != Some(expected) {
            bail!("artifact {name} header differs from the saved metadata");
        }
    }
    Ok(())
}

fn verify_artifact_payload(metadata: &ArtifactMetadataDto, bytes: &[u8]) -> Result<()> {
    if bytes.len() as u64 != metadata.byte_size {
        bail!("downloaded artifact length differs from the saved metadata");
    }
    if compute_blake3(bytes) != metadata.checksum_blake3 {
        bail!("downloaded artifact BLAKE3 checksum mismatch");
    }
    if compute_sha256(bytes) != metadata.checksum_sha256 {
        bail!("downloaded artifact SHA-256 checksum mismatch");
    }
    Ok(())
}

fn save_verified_download(out: &Path, bytes: &[u8]) -> Result<()> {
    let parent = out.parent().filter(|path| !path.as_os_str().is_empty());
    if let Some(parent) = parent {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create download directory {}", parent.display()))?;
    }
    // create_new is the authority, including if a file or symlink appeared
    // after the read-only preflight. Neither remote filenames nor paths are used.
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .with_context(|| {
            format!(
                "cannot create new download {}; existing paths are never overwritten",
                out.display()
            )
        })?;
    let written = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        #[cfg(unix)]
        fs::File::open(parent.unwrap_or_else(|| Path::new(".")))?.sync_all()?;
        Ok(())
    })();
    written.with_context(|| {
        format!(
            "download write or sync failed; partial or unconfirmed data is preserved at {}",
            out.display()
        )
    })
}

async fn fetch_artifact_payload(
    client: &Client,
    base_url: &str,
    metadata: &ArtifactMetadataDto,
) -> Result<Vec<u8>> {
    let size = artifact_download_size(metadata)?;
    let response = client
        .get(data_api_url(
            base_url,
            &["artifacts", &metadata.artifact_id, "download"],
        )?)
        .timeout(DATA_REQUEST_TIMEOUT)
        .send()
        .await
        .context("artifact download request failed")?;
    let status = response.status();
    if !status.is_success() {
        let body = bounded_response_bytes(response, MAX_DATA_ERROR_BYTES).await?;
        bail!(
            "artifact download failed ({status}): {}",
            String::from_utf8_lossy(&body)
        );
    }
    verify_artifact_headers(&response, metadata)?;
    let bytes = bounded_response_bytes(response, size).await?;
    verify_artifact_payload(metadata, &bytes)?;
    Ok(bytes)
}

async fn download_artifact(
    client: &Client,
    base_url: &str,
    id: &str,
    out: &Path,
    checkpoint: Option<&CheckpointMetadataDto>,
) -> Result<Value> {
    ensure_new_download_destination(out)?;
    let metadata: ArtifactMetadataDto =
        data_response(client.get(data_api_url(base_url, &["artifacts", id])?)).await?;
    if metadata.artifact_id != id {
        bail!("artifact response identity differs from the requested artifact");
    }
    artifact_download_size(&metadata)?;
    if let Some(checkpoint) = checkpoint
        && (metadata.artifact_id != checkpoint.checkpoint_id
            || metadata.byte_size != checkpoint.byte_size
            || metadata.checksum_blake3 != checkpoint.checksum_blake3
            || metadata.checksum_sha256 != checkpoint.checksum_sha256)
    {
        bail!("artifact metadata does not describe the requested saved checkpoint");
    }
    let bytes = fetch_artifact_payload(client, base_url, &metadata).await?;
    // Network, metadata and checksum failures leave no final-name output.
    save_verified_download(out, &bytes)?;
    Ok(serde_json::json!({
        "artifact_id": metadata.artifact_id,
        "path": out.display().to_string(),
        "byte_size": bytes.len(),
        "checksum_blake3": metadata.checksum_blake3,
        "checksum_sha256": metadata.checksum_sha256,
    }))
}

fn lowercase_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn scientific_digest_is_valid(value: &str) -> bool {
    value.len() == 16
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn portable_download_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 1024
        && path.split('/').count() <= 16
        && path.split('/').all(|component| {
            let stem = component
                .split('.')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            let device = matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
                || (stem.len() == 4
                    && (stem.starts_with("com") || stem.starts_with("lpt"))
                    && matches!(stem.as_bytes()[3], b'1'..=b'9'));
            !component.is_empty()
                && component != "."
                && !component.contains("..")
                && !component.ends_with('.')
                && !device
                && component
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        })
}

fn validate_run_artifacts(
    inventory: &ExperimentRunArtifactsDto,
    experiment_id: &str,
    run_id: &str,
) -> Result<Vec<String>> {
    // Apply the same identity grammar even when called without an HTTP request.
    data_api_url(
        "http://localhost",
        &["experiments", experiment_id, "runs", run_id],
    )?;
    data_api_url("http://localhost", &[&inventory.run.variant_id])?;
    if inventory.experiment_id != experiment_id
        || inventory.run.run_id != run_id
        || run_id
            != format!(
                "{experiment_id}-{}-seed{}",
                inventory.run.variant_id, inventory.run.seed
            )
        || inventory.run.state != "completed"
        || inventory.run.error_reason.is_some()
        || inventory.run.target_ticks == 0
        || inventory.run.total_ticks != inventory.run.target_ticks
        || !lowercase_digest(&inventory.plan_digest)
        || !inventory
            .run
            .final_digest
            .as_deref()
            .is_some_and(scientific_digest_is_valid)
    {
        bail!(
            "run inventory does not describe the requested completed run and exact final boundary"
        );
    }
    if inventory.artifacts.is_empty() || inventory.artifacts.len() > MAX_EXPERIMENT_RUN_ARTIFACTS {
        bail!("run inventory exceeds its complete file-count bound");
    }
    let prefix = format!("experiments/{experiment_id}/{run_id}/");
    let mut paths = BTreeSet::new();
    let mut identities = BTreeSet::new();
    let mut ordered = Vec::with_capacity(inventory.artifacts.len());
    let mut total = 0_u64;
    let mut indexed_bytes = 0_u64;
    for artifact in &inventory.artifacts {
        artifact_download_size(artifact)?;
        let relative = artifact
            .relative_path
            .strip_prefix(&prefix)
            .filter(|relative| portable_download_path(relative))
            .ok_or_else(|| {
                anyhow::anyhow!("run artifact path is not canonical or belongs to another run")
            })?;
        let folded = relative.to_ascii_lowercase();
        if artifact.filename != relative.rsplit('/').next().unwrap_or_default()
            || artifact.artifact_id
                != format!(
                    "experiment-{}",
                    compute_blake3(artifact.relative_path.as_bytes())
                )
            || artifact.byte_size > MAX_EXPERIMENT_RUN_ARTIFACT_BYTES
            || artifact.content_type.is_empty()
            || artifact.content_type.len() > 128
            || artifact.content_type.chars().any(char::is_control)
            || !identities.insert(artifact.artifact_id.clone())
            || paths.iter().any(|path: &String| {
                &folded == path
                    || folded
                        .strip_prefix(path.as_str())
                        .is_some_and(|suffix| suffix.starts_with('/'))
                    || path
                        .strip_prefix(folded.as_str())
                        .is_some_and(|suffix| suffix.starts_with('/'))
            })
        {
            bail!(
                "run artifact metadata has an invalid identity, size, type or conflicting portable path"
            );
        }
        total = total
            .checked_add(artifact.byte_size)
            .filter(|sum| *sum <= MAX_EXPERIMENT_RUN_TOTAL_ARTIFACT_BYTES)
            .ok_or_else(|| anyhow::anyhow!("run download exceeds its total-byte bound"))?;
        if relative != "bundle_manifest.json" {
            indexed_bytes = indexed_bytes
                .checked_add(artifact.byte_size)
                .filter(|sum| {
                    *sum <= MAX_EXPERIMENT_RUN_TOTAL_ARTIFACT_BYTES
                        - MAX_EXPERIMENT_RUN_ARTIFACT_BYTES
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("run download exceeds its indexed-artifact byte bound")
                })?;
        }
        paths.insert(folded);
        ordered.push(relative.to_owned());
    }
    if total != inventory.total_bytes
        || [
            "bundle_manifest.json",
            "exports/summary.csv",
            "evidence/run.json",
            "checkpoints/final.checkpoint",
        ]
        .iter()
        .any(|required| !ordered.iter().any(|path| path.as_str() == *required))
    {
        bail!(
            "run inventory is missing required experiment files or disagrees with its total byte count"
        );
    }
    Ok(ordered)
}

async fn read_run_artifacts(
    client: &Client,
    base_url: &str,
    experiment_id: &str,
    run_id: &str,
) -> Result<(ExperimentRunArtifactsDto, Vec<String>)> {
    let inventory = data_response_with_limit::<ExperimentRunArtifactsDto>(
        client.get(data_api_url(
            base_url,
            &["experiments", experiment_id, "runs", run_id, "artifacts"],
        )?),
        MAX_EXPERIMENT_RUN_ARTIFACTS_RESPONSE_BYTES,
    )
    .await?;
    let paths = validate_run_artifacts(&inventory, experiment_id, run_id)?;
    Ok((inventory, paths))
}

fn verify_downloaded_run_index(
    inventory: &ExperimentRunArtifactsDto,
    files: &[(String, Vec<u8>)],
) -> Result<()> {
    let bytes = |path: &str| -> Result<&[u8]> {
        files
            .iter()
            .find(|(relative, _)| relative == path)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or_else(|| anyhow::anyhow!("completed run bundle is missing {path}"))
    };
    let bundle: RunBundleV1 = serde_json::from_slice(bytes("bundle_manifest.json")?)
        .context("invalid portable run bundle manifest")?;
    if bundle.bundle_version != RUN_BUNDLE_SCHEMA_VERSION
        || bundle.digests.run_id != bundle.manifest.run_id.to_string()
        || bundle.digests.max_tick != inventory.run.total_ticks
        || bundle.artifacts.len() + 1 != files.len()
    {
        bail!("portable manifest identity, final boundary or complete artifact count differs");
    }
    let mut indexed = BTreeSet::new();
    for entry in &bundle.artifacts {
        if entry.relative_path == "bundle_manifest.json"
            || !portable_download_path(&entry.relative_path)
            || !indexed.insert(entry.relative_path.as_str())
        {
            bail!("portable manifest contains a duplicate or invalid artifact path");
        }
        let payload = bytes(&entry.relative_path)?;
        if entry.bytes_len != payload.len() as u64 || entry.blake3_hex != compute_blake3(payload) {
            bail!(
                "portable manifest disagrees with the downloaded artifact {}",
                entry.relative_path
            );
        }
    }
    for (path, role) in [
        ("exports/summary.csv", "experiment-summary"),
        ("evidence/run.json", "experiment-run-evidence"),
        (
            "checkpoints/final.checkpoint",
            "experiment-final-checkpoint",
        ),
    ] {
        if !bundle
            .artifacts
            .iter()
            .any(|entry| entry.relative_path == path && entry.artifact_type == role)
        {
            bail!("portable experiment bundle must contain {path} as {role}");
        }
    }
    let evidence: Value = serde_json::from_slice(bytes("evidence/run.json")?)
        .context("invalid portable experiment evidence")?;
    for (field, expected) in [
        ("schema", "scriptbots.experiment-run-evidence.v2"),
        ("experiment_id", inventory.experiment_id.as_str()),
        ("run_id", inventory.run.run_id.as_str()),
        ("plan_digest", inventory.plan_digest.as_str()),
        ("variant_id", inventory.run.variant_id.as_str()),
        ("brain_family", inventory.run.brain_family.as_str()),
        (
            "final_digest",
            inventory.run.final_digest.as_deref().unwrap_or_default(),
        ),
    ] {
        if evidence.get(field).and_then(Value::as_str) != Some(expected) {
            bail!("downloaded experiment evidence {field} differs from the selected run");
        }
    }
    if evidence.get("seed").and_then(Value::as_u64) != Some(inventory.run.seed)
        || evidence.get("total_ticks").and_then(Value::as_u64) != Some(inventory.run.total_ticks)
        || evidence
            .get("summary_schema_version")
            .and_then(Value::as_u64)
            != Some(2)
    {
        bail!("downloaded experiment evidence has a different seed, horizon or summary schema");
    }
    Ok(())
}

fn save_verified_run_files(out: &Path, files: &[(String, Vec<u8>)]) -> Result<()> {
    ensure_new_download_destination(out)?;
    let parent = out
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    fs::create_dir(out).with_context(|| {
        format!(
            "cannot claim fresh bundle directory {}; existing paths are never overwritten",
            out.display()
        )
    })?;
    let root = out.canonicalize()?;
    let mut directories = BTreeSet::from([root.clone()]);
    for (relative, bytes) in files {
        if !portable_download_path(relative) {
            bail!("refusing noncanonical downloaded bundle path");
        }
        let mut components = relative.split('/').peekable();
        let mut path = root.clone();
        while let Some(component) = components.next() {
            path.push(component);
            if components.peek().is_some() {
                match fs::create_dir(&path) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                        let metadata = fs::symlink_metadata(&path)?;
                        if !metadata.is_dir() || metadata.file_type().is_symlink() {
                            bail!(
                                "downloaded bundle directory changed or is aliased: {}",
                                path.display()
                            );
                        }
                    }
                    Err(error) => return Err(error.into()),
                }
                directories.insert(path.clone());
            } else {
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                file.write_all(bytes)?;
                file.sync_all()?;
            }
        }
    }
    #[cfg(unix)]
    {
        for directory in directories.iter().rev() {
            fs::File::open(directory)?.sync_all()?;
        }
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

async fn download_experiment_run(
    client: &Client,
    base_url: &str,
    experiment_id: &str,
    run_id: &str,
    out: &Path,
) -> Result<Value> {
    ensure_new_download_destination(out)?;
    let (inventory, paths) = read_run_artifacts(client, base_url, experiment_id, run_id).await?;
    let mut files = Vec::with_capacity(paths.len());
    for (expected, relative) in inventory.artifacts.iter().zip(paths) {
        let observed: ArtifactMetadataDto = data_response_with_limit(
            client.get(data_api_url(
                base_url,
                &["artifacts", &expected.artifact_id],
            )?),
            MAX_EXPERIMENT_RUN_ARTIFACTS_RESPONSE_BYTES,
        )
        .await?;
        if &observed != expected {
            bail!("artifact metadata changed after the completed run inventory was observed");
        }
        files.push((
            relative,
            fetch_artifact_payload(client, base_url, expected).await?,
        ));
    }
    verify_downloaded_run_index(&inventory, &files)?;
    // Every response, checksum and manifest entry was verified before claiming --out.
    save_verified_run_files(out, &files).with_context(|| {
        format!(
            "bundle write or sync failed; partial output is preserved at {}",
            out.display()
        )
    })?;
    drop(files);
    let directory = out.to_path_buf();
    let verified = std::thread::Builder::new()
        .name("scriptbots-download-verify".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || verify_portable_run_bundle(&directory))
        .context("could not start portable bundle verification")?
        .join()
        .map_err(|_| anyhow::anyhow!("portable bundle verification worker failed"))?
        .with_context(|| {
            format!(
                "downloaded bundle verification failed; output preserved at {}",
                out.display()
            )
        })?;
    let final_state = verified
        .final_state
        .context("downloaded bundle did not verify an experiment final owner")?;
    if final_state.run_id != run_id
        || final_state.tick != inventory.run.total_ticks
        || Some(&final_state.scientific_digest) != inventory.run.final_digest.as_ref()
    {
        bail!(
            "verified final owner differs from the selected run; output preserved at {}",
            out.display()
        );
    }
    Ok(serde_json::json!({
        "experiment_id": experiment_id,
        "run_id": run_id,
        "plan_digest": inventory.plan_digest,
        "status_generation": inventory.status_generation,
        "path": out.display().to_string(),
        "files": inventory.artifacts.len(),
        "total_bytes": inventory.total_bytes,
        "bundle_manifest_digest": verified.bundle_manifest_digest,
        "final_digest": final_state.scientific_digest,
        "verified_tick": final_state.tick,
    }))
}

fn export_command(
    kind: ExportKind,
    database: PathBuf,
    out: PathBuf,
    last: Option<usize>,
    run_id: Option<RunId>,
    island: Option<IslandId>,
) -> Result<()> {
    if let Some(limit) = last
        && limit == 0
    {
        bail!("--last must be greater than zero when provided");
    }
    if island.is_some() && !matches!(kind, ExportKind::Metrics | ExportKind::Ticks) {
        bail!("--island-id is supported only for metrics and ticks exports");
    }
    if run_id.is_some_and(|id| id.get() == 0) {
        bail!("--run-id must be a nonzero canonical run ID");
    }

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create export directory {}", parent.display()))?;
    }

    let database_path = database.to_str().with_context(|| {
        format!(
            "FrankenSQLite database path is not valid UTF-8: {}",
            database.display()
        )
    })?;
    let storage = match (kind, run_id) {
        (ExportKind::DomainEvents, Some(run_id)) => {
            StorageReader::open_finished_for_run(database_path, run_id)
        }
        (ExportKind::DomainEvents, None) => StorageReader::open_finished(database_path),
        (ExportKind::Metrics | ExportKind::Ticks, Some(run_id)) => {
            StorageReader::open_for_run(database_path, run_id)
        }
        (ExportKind::Metrics | ExportKind::Ticks, None) => StorageReader::open(database_path),
    }
    .with_context(|| {
        format!(
            "failed to open FrankenSQLite database {}",
            database.display()
        )
    })?;

    let export_result = (|| -> Result<(usize, Vec<u8>)> {
        // Finish every database read and CSV serialization before publishing the requested path.
        // A query/encoding failure therefore cannot leave an empty final-name export behind.
        let mut writer = Writer::from_writer(Vec::new());

        let written = match kind {
            ExportKind::Metrics => export_metrics(&storage, &mut writer, last, island)?,
            ExportKind::Ticks => export_ticks(&storage, &mut writer, last, island)?,
            ExportKind::DomainEvents => export_domain_events(&storage, &mut writer, last)?,
        };

        writer.flush().context("failed to flush CSV writer")?;
        let bytes = writer
            .into_inner()
            .map_err(|error| anyhow::anyhow!("failed to finalize CSV buffer: {error}"))?;
        Ok((written, bytes))
    })();
    let close_result = storage.close().with_context(|| {
        format!(
            "failed to close FrankenSQLite database {}",
            database.display()
        )
    });
    let (written, bytes) = export_result?;
    close_result?;
    let mut file = open_distinct_export_destination(&database, &out)?;
    file.write_all(&bytes)
        .with_context(|| format!("failed to write export file {}", out.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to sync export file {}", out.display()))?;
    println!(
        "{} {} rows from {} to {}",
        "exported".green().bold(),
        written,
        format!("{:?}", kind).cyan(),
        out.display()
    );

    Ok(())
}

fn open_distinct_export_destination(database: &Path, out: &Path) -> Result<fs::File> {
    let canonical_database = fs::canonicalize(database).with_context(|| {
        format!(
            "failed to resolve FrankenSQLite database {} before export",
            database.display()
        )
    })?;
    let canonical_out = resolve_export_destination(out)?;
    if canonical_database == canonical_out
        || is_database_sidecar(&canonical_database, &canonical_out)
    {
        bail!(
            "refusing to export CSV to {} because --out refers to the FrankenSQLite database {} or one of its live sidecars",
            out.display(),
            database.display()
        );
    }

    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                anyhow::anyhow!(
                    "refusing to export CSV to {} because --out already exists; exports require a new path so no database, sidecar, hard link, symbolic link, or prior export can be overwritten",
                    out.display()
                )
            } else {
                anyhow::Error::new(error)
                    .context(format!("failed to create export file {}", out.display()))
            }
        })?;
    Ok(file)
}

fn resolve_export_destination(out: &Path) -> Result<PathBuf> {
    if out.exists() {
        return fs::canonicalize(out).with_context(|| {
            format!(
                "failed to resolve existing export destination {}",
                out.display()
            )
        });
    }

    let parent = out.parent().filter(|path| !path.as_os_str().is_empty());
    let canonical_parent = match parent {
        Some(parent) => fs::canonicalize(parent)
            .with_context(|| format!("failed to resolve export directory {}", parent.display()))?,
        None => std::env::current_dir().context("failed to resolve current export directory")?,
    };
    let file_name = out
        .file_name()
        .with_context(|| format!("export destination {} has no file name", out.display()))?;
    Ok(canonical_parent.join(file_name))
}

fn is_database_sidecar(database: &Path, out: &Path) -> bool {
    STORAGE_SIDECAR_SUFFIXES.into_iter().any(|suffix| {
        let mut sidecar = database.as_os_str().to_os_string();
        sidecar.push(suffix);
        paths_equal_for_platform(out.as_os_str(), sidecar.as_os_str())
    })
}

fn paths_equal_for_platform(left: &std::ffi::OsStr, right: &std::ffi::OsStr) -> bool {
    #[cfg(windows)]
    {
        // Canonicalization cannot resolve a destination that does not exist yet. Fold the full
        // planned path before create-new so case variants cannot claim a live SQLite sidecar on
        // Windows' default case-insensitive filesystems. Lossy conversion can only make this
        // guard more conservative for malformed UTF-16 names.
        left.to_string_lossy().to_lowercase() == right.to_string_lossy().to_lowercase()
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

fn export_metrics<W: Write>(
    storage: &StorageReader,
    writer: &mut Writer<W>,
    last: Option<usize>,
    island: Option<IslandId>,
) -> Result<usize> {
    // The `--last N` boundary still selects the most recent N rows, but the CSV presents
    // them in chronological (tick, name) order for offline analysis. Sorting here keeps
    // the emitted order stable regardless of the storage engine's ORDER BY behavior.
    let page = storage.recent_metric_page(last.unwrap_or(4_096), island)?;
    let mut records = page.readings;
    records.sort_by(|left, right| {
        left.tick
            .cmp(&right.tick)
            .then_with(|| left.name.cmp(&right.name))
    });

    writer
        .write_record(["run_id", "island_id", "tick", "name", "value"])
        .context("failed to write metrics header")?;
    for record in &records {
        writer.write_record([
            page.run_id.to_string(),
            page.island_id.0.to_string(),
            record.tick.to_string(),
            record.name.clone(),
            format!("{:.6}", record.value),
        ])?;
    }
    if page.truncated {
        eprintln!(
            "metrics export for run {}, island {} contains the newest {} rows; older rows were omitted and the first tick may be partial",
            page.run_id, page.island_id.0, page.row_limit,
        );
    }

    Ok(records.len())
}

/// Records per domain-event page, the storage-wide row ceiling.
const DOMAIN_EVENT_PAGE_RECORDS: usize = 4_096;
/// Payload bytes per domain-event page.
const DOMAIN_EVENT_PAGE_BYTES: usize = 16 * 1024 * 1024;

fn export_domain_events<W: Write>(
    storage: &StorageReader,
    writer: &mut Writer<W>,
    last: Option<usize>,
) -> Result<usize> {
    let limit = last.unwrap_or(4_096);
    // Journal order (session, scientific sequence, ordinal) is chronological; keep the most
    // recent `limit` rows across every session.
    let mut rows = std::collections::VecDeque::with_capacity(limit.min(4_096));
    for session in storage.host_journal_sessions()? {
        let mut after = None;
        loop {
            let page = storage.domain_event_page(
                session,
                after,
                DOMAIN_EVENT_PAGE_RECORDS,
                DOMAIN_EVENT_PAGE_BYTES,
            )?;
            for event in &page.events {
                let (kind, agent_uid, payload_json) = match &event.payload {
                    DomainEventPayload::Birth(record) => (
                        "birth",
                        record.agent_uid.get().to_string(),
                        serde_json::to_string(record)?,
                    ),
                    DomainEventPayload::Death(record) => (
                        "death",
                        record.agent_uid.get().to_string(),
                        serde_json::to_string(record)?,
                    ),
                    DomainEventPayload::Combat(summary) => {
                        ("combat", String::new(), serde_json::to_string(summary)?)
                    }
                };
                rows.push_back([
                    event.session_id.get().to_string(),
                    event.scientific_event_sequence.get().to_string(),
                    event.event_ordinal.to_string(),
                    event.tick.0.to_string(),
                    kind.to_owned(),
                    agent_uid,
                    payload_json,
                ]);
                if rows.len() > limit {
                    rows.pop_front();
                }
            }
            match page.next_after {
                Some(cursor) => after = Some(cursor),
                None => break,
            }
        }
    }

    writer
        .write_record([
            "session_id",
            "scientific_event_sequence",
            "event_ordinal",
            "tick",
            "kind",
            "agent_uid",
            "payload_json",
        ])
        .context("failed to write domain-event header")?;
    for row in &rows {
        writer.write_record(row)?;
    }
    Ok(rows.len())
}

fn export_ticks<W: Write>(
    storage: &StorageReader,
    writer: &mut Writer<W>,
    last: Option<usize>,
    island: Option<IslandId>,
) -> Result<usize> {
    let page = storage.recent_tick_page(last.unwrap_or(4_096), island)?;
    let mut records = page.ticks;
    // Chronological presentation for the same reason as `export_metrics`.
    records.sort_by_key(|record| record.tick);

    writer
        .write_record([
            "run_id",
            "island_id",
            "tick",
            "epoch",
            "closed",
            "agent_count",
            "births",
            "deaths",
            "total_energy",
            "average_energy",
            "average_health",
        ])
        .context("failed to write tick header")?;
    for record in &records {
        writer.write_record([
            page.run_id.to_string(),
            page.island_id.0.to_string(),
            record.tick.to_string(),
            record.epoch.to_string(),
            record.closed.to_string(),
            record.agent_count.to_string(),
            record.births.to_string(),
            record.deaths.to_string(),
            format!("{:.6}", record.total_energy),
            format!("{:.6}", record.average_energy),
            format!("{:.6}", record.average_health),
        ])?;
    }
    if page.truncated {
        eprintln!(
            "tick export for run {}, island {} contains the newest {} recorded summaries; older summaries were omitted",
            page.run_id, page.island_id.0, page.row_limit,
        );
    }

    Ok(records.len())
}

async fn list_command(client: &Client, base_url: &str) -> Result<()> {
    let knobs: Vec<KnobEntry> = fetch_knobs(client, base_url).await?;
    if knobs.is_empty() {
        println!("{}", "No knobs reported by the control API".yellow());
        return Ok(());
    }

    let mut knobs = knobs;
    knobs.sort_by(|a, b| a.path.cmp(&b.path));

    println!(
        "{:<54} {:<10} {}",
        "PATH".bold().cyan(),
        "TYPE".bold().cyan(),
        "VALUE".bold().cyan()
    );
    println!("{}", "-".repeat(96).dimmed());

    for entry in knobs {
        println!(
            "{:<54} {:<10} {}",
            entry.path.bold(),
            knob_kind_label(entry.kind).italic().blue(),
            value_to_string(&entry.value, 32)
        );
    }

    Ok(())
}

async fn get_command(client: &Client, base_url: &str) -> Result<()> {
    let snapshot: ConfigSnapshot = fetch_config(client, base_url).await?;
    let pretty = serde_json::to_string_pretty(&snapshot.config)
        .context("failed to format configuration JSON")?;
    println!("{} {}", "tick".green().bold(), snapshot.tick);
    println!("{}", pretty.cyan());
    Ok(())
}

async fn set_command(
    client: &Client,
    base_url: &str,
    path: String,
    raw_value: String,
) -> Result<()> {
    let value = parse_value(&raw_value)?;
    let request = KnobApplyRequest {
        updates: vec![KnobUpdate {
            path: path.clone(),
            value: value.clone(),
        }],
    };
    let receipt = apply_updates(client, base_url, &request).await?;
    print_command_receipt(base_url, &format!("set {path}"), &receipt)
}

async fn patch_command(
    client: &Client,
    base_url: &str,
    file: Option<PathBuf>,
    inline: Vec<String>,
) -> Result<()> {
    let patch_value = if let Some(path) = file {
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read patch file {}", path.display()))?;
        serde_json::from_str::<Value>(&data)
            .with_context(|| format!("patch file {} did not contain valid JSON", path.display()))?
    } else {
        let joined = inline.join(" ");
        if joined.trim().is_empty() {
            bail!("provide either --file or inline JSON patch arguments");
        }
        serde_json::from_str::<Value>(&joined)
            .context("inline patch arguments were not valid JSON")?
    };

    if !patch_value.is_object() {
        bail!("patch payload must be a JSON object");
    }

    let body = ConfigPatchRequest { patch: patch_value };
    let receipt = apply_patch(client, base_url, &body).await?;
    print_command_receipt(base_url, "configuration patch", &receipt)
}

async fn run_watch(client: Client, base_url: String, interval: Duration) -> Result<()> {
    tokio::task::spawn_blocking(move || watch_blocking(client, base_url, interval)).await??;
    Ok(())
}

fn watch_blocking(client: Client, base_url: String, interval: Duration) -> Result<()> {
    let mut stdout = io::stdout();
    let cleanup = WatchTerminalGuard::begin_with(CrosstermWatchRestore, enable_raw_mode, || {
        execute!(stdout, EnterAlternateScreen, Hide)
    })?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).context("failed to create terminal")?;

    let handle = tokio::runtime::Handle::current();
    let mut previous: HashMap<String, Value> = HashMap::new();
    let mut rows: Vec<WatchRow> = Vec::new();
    let mut last_error: Option<String> = None;
    let mut last_refresh: Option<Instant> = None;

    loop {
        if last_refresh.is_none_or(|at| at.elapsed() >= interval) {
            match handle.block_on(fetch_knobs(&client, &base_url)) {
                Ok(entries) => {
                    rows = build_rows(&entries, &previous);
                    previous = entries
                        .into_iter()
                        .map(|entry| (entry.path, entry.value))
                        .collect();
                    last_error = None;
                }
                Err(err) => {
                    last_error = Some(err.to_string());
                }
            }
            last_refresh = Some(Instant::now());
        }

        terminal
            .draw(|frame| draw_watch(frame, &rows, last_error.as_deref(), interval))
            .context("failed to draw watch UI")?;

        let event_ready =
            event::poll(Duration::from_millis(100)).context("failed to poll terminal events")?;
        if event_ready
            && let Event::Key(key) = event::read().context("failed to read terminal event")?
            && key.kind == KeyEventKind::Press
        {
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => break,
                KeyCode::Char('r') => {
                    // Force refresh on demand.
                    last_refresh = None;
                }
                _ => {}
            }
        }
    }

    drop(terminal);
    drop(cleanup);
    Ok(())
}

fn build_rows(entries: &[KnobEntry], previous: &HashMap<String, Value>) -> Vec<WatchRow> {
    let mut rows = Vec::with_capacity(entries.len());
    for entry in entries {
        let changed = previous
            .get(&entry.path)
            .map(|value| value != &entry.value)
            .unwrap_or(true);
        rows.push(WatchRow {
            path: entry.path.clone(),
            kind: entry.kind.clone(),
            value: entry.value.clone(),
            changed,
        });
    }
    rows.sort_by(|a, b| a.path.cmp(&b.path));
    rows
}

fn draw_watch(frame: &mut Frame<'_>, rows: &[WatchRow], error: Option<&str>, interval: Duration) {
    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(1)])
        .split(frame.area());

    let mut header_lines = vec![
        Line::from(vec![
            Span::styled(
                "ScriptBots Control Dashboard ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("(press 'q' to quit, 'r' to refresh)"),
        ]),
        Line::from(Span::styled(
            format!("Refresh interval: {} ms", interval.as_millis()),
            Style::default().fg(Color::Gray),
        )),
    ];

    if let Some(message) = error {
        header_lines.push(Line::from(Span::styled(
            format!("Last error: {message}"),
            Style::default().fg(Color::Red),
        )));
    }

    let header = Paragraph::new(header_lines).block(Block::default().borders(Borders::ALL));
    frame.render_widget(header, layout[0]);

    if rows.is_empty() {
        let empty = Paragraph::new("Waiting for knob data...")
            .block(Block::default().borders(Borders::ALL));
        frame.render_widget(empty, layout[1]);
        return;
    }

    let table_rows: Vec<Row> = rows
        .iter()
        .map(|row| {
            let style = if row.changed {
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            Row::new(vec![
                Span::styled(&row.path, style),
                Span::styled(
                    knob_kind_label(row.kind.clone()),
                    Style::default()
                        .fg(Color::Blue)
                        .add_modifier(Modifier::ITALIC),
                ),
                Span::styled(value_to_string(&row.value, 40), style),
            ])
        })
        .collect();

    let table = Table::new(
        table_rows,
        [
            Constraint::Percentage(45),
            Constraint::Length(12),
            Constraint::Percentage(43),
        ],
    )
    .header(Row::new(vec![
        Span::styled(
            "PATH",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            "TYPE",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            "VALUE",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
    ]))
    .block(Block::default().borders(Borders::ALL))
    .column_spacing(2);

    frame.render_widget(table, layout[1]);
}

trait WatchTerminalRestore {
    fn show_cursor(&mut self);
    fn leave_alternate_screen(&mut self);
    fn disable_raw_mode(&mut self);
}

struct CrosstermWatchRestore;

impl WatchTerminalRestore for CrosstermWatchRestore {
    fn show_cursor(&mut self) {
        let _ = execute!(io::stdout(), Show);
    }

    fn leave_alternate_screen(&mut self) {
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }

    fn disable_raw_mode(&mut self) {
        let _ = disable_raw_mode();
    }
}

struct WatchTerminalGuard<R: WatchTerminalRestore> {
    restore: R,
    raw_mode_may_be_enabled: bool,
    alternate_screen_may_be_entered: bool,
    cursor_may_be_hidden: bool,
}

impl<R: WatchTerminalRestore> WatchTerminalGuard<R> {
    fn begin_with<EnableRaw, EnterTerminal>(
        restore: R,
        enable_raw: EnableRaw,
        enter_terminal: EnterTerminal,
    ) -> Result<Self>
    where
        EnableRaw: FnOnce() -> io::Result<()>,
        EnterTerminal: FnOnce() -> io::Result<()>,
    {
        let mut guard = Self {
            restore,
            raw_mode_may_be_enabled: true,
            alternate_screen_may_be_entered: false,
            cursor_may_be_hidden: false,
        };
        enable_raw().context("failed to enable raw mode")?;

        // Escape-sequence writes can take effect before a later flush reports
        // an error. Conservatively arm both compensating actions first.
        guard.alternate_screen_may_be_entered = true;
        guard.cursor_may_be_hidden = true;
        enter_terminal().context("failed to enter alternate screen")?;
        Ok(guard)
    }
}

impl<R: WatchTerminalRestore> Drop for WatchTerminalGuard<R> {
    fn drop(&mut self) {
        if self.cursor_may_be_hidden {
            self.restore.show_cursor();
            self.cursor_may_be_hidden = false;
        }
        if self.alternate_screen_may_be_entered {
            self.restore.leave_alternate_screen();
            self.alternate_screen_may_be_entered = false;
        }
        if self.raw_mode_may_be_enabled {
            self.restore.disable_raw_mode();
            self.raw_mode_may_be_enabled = false;
        }
    }
}

#[derive(Clone)]
struct WatchRow {
    path: String,
    kind: KnobKind,
    value: Value,
    changed: bool,
}

async fn fetch_knobs(client: &Client, base_url: &str) -> Result<Vec<KnobEntry>> {
    let url = join_url(base_url, "/api/knobs");
    let response = client
        .get(url)
        .send()
        .await
        .context("failed to fetch knob list")?;
    parse_response(response).await
}

async fn fetch_config(client: &Client, base_url: &str) -> Result<ConfigSnapshot> {
    let url = join_url(base_url, "/api/config");
    let response = client
        .get(url)
        .send()
        .await
        .context("failed to fetch configuration")?;
    parse_response(response).await
}

async fn apply_updates(
    client: &Client,
    base_url: &str,
    request: &KnobApplyRequest,
) -> Result<CommandStatusDto> {
    let url = join_url(base_url, "/api/knobs/apply");
    let response = client
        .post(url)
        .json(request)
        .send()
        .await
        .context("failed to apply knob updates")?;
    parse_response(response).await
}

async fn apply_patch(
    client: &Client,
    base_url: &str,
    request: &ConfigPatchRequest,
) -> Result<CommandStatusDto> {
    let url = join_url(base_url, "/api/config");
    let response = client
        .patch(url)
        .json(request)
        .send()
        .await
        .context("failed to apply configuration patch")?;
    parse_response(response).await
}

async fn parse_response<T>(response: reqwest::Response) -> Result<T>
where
    T: DeserializeOwned,
{
    let status = response.status();
    if status.is_success() {
        response
            .json::<T>()
            .await
            .context("failed to deserialize control API response")
    } else {
        let body = response.text().await.unwrap_or("<unavailable>".to_string());
        bail!("control API request failed ({status}): {body}");
    }
}

/// Print both owner axes and preserve a failed outcome in the process exit status.
fn print_command_receipt(base_url: &str, label: &str, receipt: &CommandStatusDto) -> Result<()> {
    println!("{label} command receipt");
    println!("{}", serde_json::to_string_pretty(receipt)?);
    println!(
        "  poll with: {}",
        command_polling_hint(base_url, &receipt.command_id)?,
    );
    check_command_receipt(label, receipt)
}

fn check_command_receipt(label: &str, receipt: &CommandStatusDto) -> Result<()> {
    let diagnosis = |failure: Option<&scriptbots_app::control::CommandFailureDto>| {
        failure.map_or_else(
            || "owner diagnostic unavailable".to_owned(),
            |failure| {
                format!(
                    "{}: {}{}",
                    failure.code,
                    failure.message,
                    if failure.diagnostic_truncated {
                        " [diagnostic truncated]"
                    } else {
                        ""
                    },
                )
            },
        )
    };
    let mut failures = Vec::new();
    match receipt.application_state.as_str() {
        "rejected" => failures.push(format!(
            "application rejected: {}",
            receipt.rejection_reason.as_ref().map_or_else(
                || "owner diagnostic unavailable".to_owned(),
                Value::to_string,
            ),
        )),
        "failed" => failures.push(format!(
            "application failed: {}",
            diagnosis(receipt.application_failure.as_ref()),
        )),
        _ => {}
    }
    if receipt.journal_state == "failed" {
        failures.push(format!(
            "journal failed: {}",
            diagnosis(receipt.journal_failure.as_ref()),
        ));
    }
    if !failures.is_empty() {
        let boundary = receipt.applied_tick.map_or_else(String::new, |tick| {
            format!(
                "; applied at tick {tick} (control {}, scientific {}, config {})",
                receipt.control_revision, receipt.scientific_revision, receipt.config_revision,
            )
        });
        bail!(
            "{label} command {}: application={}, journal={}{}; {}",
            receipt.command_id,
            receipt.application_state,
            receipt.journal_state,
            boundary,
            failures.join("; "),
        );
    }
    Ok(())
}

/// Keep status polling on this executable and the server that admitted the command.
fn command_polling_hint(base_url: &str, command_id: &str) -> Result<String> {
    let executable =
        std::env::current_exe().context("failed to locate this control CLI executable")?;
    Ok(format!(
        "'{}' --base-url '{}' lookup-status '{}'",
        executable.display().to_string().replace('\'', "'\\''"),
        base_url.replace('\'', "'\\''"),
        command_id.replace('\'', "'\\''"),
    ))
}

async fn presets_list(client: &Client, base_url: &str) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct PresetList {
        presets: Vec<String>,
    }
    let url = join_url(base_url, "/api/presets");
    let list: PresetList = client.get(url).send().await?.json().await?;
    if list.presets.is_empty() {
        println!("No presets available");
    } else {
        println!("Available presets:");
        for name in list.presets {
            println!("  - {}", name);
        }
    }
    Ok(())
}

/// Extract the pollable command id from a control receipt body.
///
/// Returns `None` when the body is not a receipt or carries no id, so the
/// caller can stay quiet rather than print a follow-up command that would not
/// work. Absent is reported as absent.
fn receipt_command_id(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("command_id")?
        .as_str()
        .map(str::to_owned)
}

/// Issue a control command and report the receipt the server actually returned.
///
/// All four of these printed a hardcoded success line and dropped the response
/// body, which was read into a variable used ONLY in the error branch. `pause`
/// and `resume` went further and announced that the simulation WAS paused or
/// resumed. An HTTP 2xx from these endpoints means the command was admitted to
/// a bounded queue, not that it was applied, so the operator was told a state
/// change had completed when nothing had (bd-2z0.4.9).
///
/// This is the fourth surface to grow the same defect, so the four commands now
/// share one authority rather than four near-identical bodies that drifted into
/// two different wordings.
///
/// The endpoints return a `CommandStatusDto` as of this bead, so the receipt is
/// printed and its id is offered to `lookup-status <id>` on the same executable
/// and server that accepted the command.
async fn issue_control_command(
    client: &Client,
    base_url: &str,
    path: &str,
    label: &str,
    payload: Option<serde_json::Value>,
    idempotency_key: Option<&str>,
) -> Result<()> {
    let url = join_url(base_url, path);
    let request = client.post(url);
    let request = match payload.as_ref() {
        Some(body) => request.json(body),
        None => request,
    };
    let request = match idempotency_key {
        Some(key) => request.header("Idempotency-Key", key),
        None => request,
    };
    let response = request.send().await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        bail!("{label} failed ({status}): {body}");
    }
    let receipt: CommandStatusDto =
        serde_json::from_str(&body).context("failed to deserialize owner command receipt")?;
    // Even HTTP success may carry an owner rejection or an applied command
    // whose independent journal failed. Do not announce admission from HTTP alone.
    println!("{label} command receipt");
    println!("{body}");
    if let Some(command_id) = receipt_command_id(&body) {
        // `lookup-status`, not `status`: clap derives the subcommand name from
        // `Command::LookupStatus`, and `status` is the unrelated simulation
        // status command. Printing a command that does not exist would be the
        // same fabricated guidance this bead is removing.
        println!(
            "  poll with: {}",
            command_polling_hint(base_url, &command_id)?
        );
    }
    check_command_receipt(label, &receipt)
}

async fn pause_command(
    client: &Client,
    base_url: &str,
    idempotency_key: Option<&str>,
) -> Result<()> {
    issue_control_command(
        client,
        base_url,
        "/api/pause",
        "pause",
        None,
        idempotency_key,
    )
    .await
}

async fn resume_command(
    client: &Client,
    base_url: &str,
    idempotency_key: Option<&str>,
) -> Result<()> {
    issue_control_command(
        client,
        base_url,
        "/api/resume",
        "resume",
        None,
        idempotency_key,
    )
    .await
}

async fn step_command(
    client: &Client,
    base_url: &str,
    count: u64,
    idempotency_key: Option<&str>,
    wait_seconds: u64,
) -> Result<()> {
    if count == 0 || count > MAX_STEP_BATCH {
        bail!("step count must be in 1..={MAX_STEP_BATCH}");
    }
    if count == 1 {
        return issue_control_command(
            client,
            base_url,
            "/api/step",
            "step",
            Some(serde_json::json!({ "count": count })),
            idempotency_key,
        )
        .await;
    }
    let mut output = io::stdout();
    create_and_drive_step_batch(
        client,
        base_url,
        count,
        idempotency_key,
        wait_seconds,
        &mut output,
    )
    .await
}

fn step_batch_url(base_url: &str, batch_id: Option<&str>, advance: bool) -> Result<reqwest::Url> {
    let mut url = reqwest::Url::parse(base_url).context("invalid control API base URL")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        bail!("control API base URL must be HTTP(S) without a query or fragment");
    }
    if let Some(id) = batch_id
        && (id.is_empty()
            || id.len() > MAX_STEP_BATCH_ID_BYTES
            || matches!(id, "." | "..")
            || id
                .chars()
                .any(|character| character.is_control() || matches!(character, '/' | '\\')))
    {
        bail!("invalid step batch ID");
    }
    if advance && batch_id.is_none() {
        bail!("advancing requires an existing step batch ID");
    }
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("control API base URL cannot contain path segments"))?;
        path.pop_if_empty()
            .extend(["api", "control", "step-batches"]);
        if let Some(id) = batch_id {
            path.push(id);
        }
        if advance {
            path.push("advance");
        }
    }
    Ok(url)
}

fn step_batch_deadline(wait_seconds: u64) -> Result<Instant> {
    if !(1..=300).contains(&wait_seconds) {
        bail!("--wait-seconds must be in 1..=300");
    }
    Instant::now()
        .checked_add(Duration::from_secs(wait_seconds))
        .context("step batch wait deadline overflowed")
}

async fn step_batch_response(
    request: reqwest::RequestBuilder,
    deadline: Instant,
) -> Result<StepBatchDto> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .context("step batch wait budget expired")?;
    let response = request
        .timeout(remaining)
        .send()
        .await
        .context("step batch request outcome is unconfirmed")?;
    let status = response.status();
    let bytes = bounded_response_bytes(response, MAX_STEP_BATCH_PAGE_BYTES).await?;
    if !status.is_success() {
        bail!(
            "step batch request failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    serde_json::from_slice(&bytes).context("invalid step batch response")
}

fn step_batch_hints(base_url: &str, batch_id: &str, wait_seconds: u64) -> Result<(String, String)> {
    let executable = std::env::current_exe()
        .context("failed to locate this control CLI executable")?
        .display()
        .to_string()
        .replace('\'', "'\\''");
    let base = base_url.replace('\'', "'\\''");
    let id = batch_id.replace('\'', "'\\''");
    Ok((
        format!(
            "'{executable}' --base-url '{base}' resume-step-batch '{id}' --wait-seconds {wait_seconds}"
        ),
        format!(
            "'{executable}' --base-url '{base}' lookup-step-batch '{id}' --offset 0 --limit 16"
        ),
    ))
}

fn write_step_batch_identity(
    output: &mut impl Write,
    batch_id: &str,
    resume: &str,
    lookup: &str,
) -> Result<()> {
    writeln!(output, "Step batch: {batch_id}")?;
    writeln!(output, "  resume exactly: {resume}")?;
    writeln!(output, "  inspect receipts: {lookup}")?;
    writeln!(
        output,
        "Steps apply individually; a later failure keeps earlier applied steps."
    )?;
    output
        .flush()
        .context("could not flush the batch ID before advancing")
}

fn validate_step_batch_observation(batch: &StepBatchDto, batch_id: &str) -> Result<()> {
    if batch.batch_id != batch_id {
        bail!("step batch response changed the requested batch ID");
    }
    if batch.requested_count == 0
        || batch.requested_count > MAX_STEP_BATCH
        || batch.applied_count > batch.admitted_count
        || batch.admitted_count > batch.attempted_count
        || batch.settled_count > batch.attempted_count
        || batch.attempted_count > batch.requested_count
    {
        bail!("step batch response has inconsistent observed counts");
    }
    if matches!(&batch.phase, StepBatchPhase::Complete)
        && (batch.applied_count != batch.requested_count
            || batch.settled_count != batch.requested_count)
    {
        bail!("step batch claims completion without every application and journal outcome");
    }
    Ok(())
}

fn check_step_batch_receipts(batch: &StepBatchDto) -> Result<()> {
    for entry in &batch.entries {
        if let Some(receipt) = &entry.receipt {
            check_command_receipt(&format!("step batch index {}", entry.index), receipt)?;
        }
    }
    Ok(())
}

async fn drive_step_batch(
    client: &Client,
    base_url: &str,
    batch_id: &str,
    deadline: Instant,
    mut initial: Option<StepBatchDto>,
    output: &mut impl Write,
) -> Result<()> {
    let url = step_batch_url(base_url, Some(batch_id), true)?;
    let mut source = None;
    let mut previous_counts = None;
    let mut previous_json = None;
    loop {
        let batch = match initial.take() {
            Some(batch) => batch,
            None => step_batch_response(client.post(url.clone()), deadline).await?,
        };
        validate_step_batch_observation(&batch, batch_id)?;
        let identity = (batch.session_id.clone(), batch.requested_count);
        if source
            .as_ref()
            .is_some_and(|expected| expected != &identity)
        {
            bail!("step batch response changed its owner session or reserved count");
        }
        source = Some(identity);
        let counts = (
            batch.attempted_count,
            batch.admitted_count,
            batch.applied_count,
            batch.settled_count,
        );
        if previous_counts.is_some_and(|(attempted, admitted, applied, settled)| {
            counts.0 < attempted || counts.1 < admitted || counts.2 < applied || counts.3 < settled
        }) {
            bail!("step batch response regressed its retained observations");
        }
        previous_counts = Some(counts);
        let json = serde_json::to_string_pretty(&batch)?;
        if previous_json.as_ref() != Some(&json) {
            writeln!(output, "{json}")?;
            output.flush()?;
            previous_json = Some(json);
        }
        check_step_batch_receipts(&batch)?;
        match &batch.phase {
            StepBatchPhase::Complete => return Ok(()),
            StepBatchPhase::Stopped => bail!(
                "step batch stopped after {}/{} confirmed applications; inspect its retained receipts",
                batch.applied_count,
                batch.requested_count,
            ),
            StepBatchPhase::Indeterminate => {
                let diagnosis = batch
                    .entries
                    .iter()
                    .find_map(|entry| entry.observation_error.as_ref());
                let detail = diagnosis.map_or_else(
                    || "owner outcome remains unconfirmed".to_owned(),
                    |failure| {
                        format!(
                            "{}: {}{}",
                            failure.code,
                            failure.message,
                            if failure.diagnostic_truncated {
                                " [diagnostic truncated]"
                            } else {
                                ""
                            }
                        )
                    },
                );
                bail!(
                    "step batch outcome is indeterminate after {}/{} confirmed applications: {detail}",
                    batch.applied_count,
                    batch.requested_count,
                );
            }
            StepBatchPhase::Reserved | StepBatchPhase::Ready | StepBatchPhase::Waiting => {}
        }
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .context("step batch wait budget expired before completion")?;
        if batch.advancing
            || matches!(&batch.phase, StepBatchPhase::Waiting)
            || batch
                .entries
                .iter()
                .any(|entry| entry.observation_error.is_some())
        {
            tokio::time::sleep(remaining.min(Duration::from_millis(100))).await;
        }
    }
}

async fn create_and_drive_step_batch(
    client: &Client,
    base_url: &str,
    count: u64,
    idempotency_key: Option<&str>,
    wait_seconds: u64,
    output: &mut impl Write,
) -> Result<()> {
    if count == 0 || count > MAX_STEP_BATCH {
        bail!("step count must be in 1..={MAX_STEP_BATCH}");
    }
    if idempotency_key.is_some_and(|key| key.is_empty() || key.len() > 1024) {
        bail!("step batch reservation key must contain 1..=1024 bytes");
    }
    let deadline = step_batch_deadline(wait_seconds)?;
    let mut body = serde_json::json!({ "count": count });
    if let Some(key) = idempotency_key {
        body["idempotency_key"] = Value::String(key.to_owned());
    }
    let batch = step_batch_response(
        client
            .post(step_batch_url(base_url, None, false)?)
            .json(&body),
        deadline,
    )
    .await?;
    if batch.requested_count != count {
        bail!("step batch reservation returned a different count");
    }
    let id = batch.batch_id.clone();
    step_batch_url(base_url, Some(&id), false)?;
    validate_step_batch_observation(&batch, &id)?;
    let (resume, lookup) = step_batch_hints(base_url, &id, wait_seconds)?;
    write_step_batch_identity(output, &id, &resume, &lookup)?;
    drive_step_batch(client, base_url, &id, deadline, Some(batch), output)
        .await
        .map_err(|error| {
            anyhow::anyhow!(
                "{error:#}\nRetained batch {id}. Resume exactly: {resume}\nInspect: {lookup}"
            )
        })
}

async fn resume_step_batch_command(
    client: &Client,
    base_url: &str,
    batch_id: &str,
    wait_seconds: u64,
) -> Result<()> {
    let deadline = step_batch_deadline(wait_seconds)?;
    step_batch_url(base_url, Some(batch_id), true)?;
    let (resume, lookup) = step_batch_hints(base_url, batch_id, wait_seconds)?;
    let mut output = io::stdout();
    write_step_batch_identity(&mut output, batch_id, &resume, &lookup)?;
    drive_step_batch(client, base_url, batch_id, deadline, None, &mut output)
        .await
        .map_err(|error| anyhow::anyhow!("{error:#}\nBatch {batch_id} was not replaced. Resume exactly: {resume}\nInspect: {lookup}"))
}

async fn lookup_step_batch_command(
    client: &Client,
    base_url: &str,
    batch_id: &str,
    offset: u64,
    limit: u16,
) -> Result<()> {
    if limit == 0 || usize::from(limit) > MAX_STEP_BATCH_PAGE_SIZE {
        bail!("step batch --limit must be in 1..={MAX_STEP_BATCH_PAGE_SIZE}");
    }
    let batch = step_batch_response(
        client
            .get(step_batch_url(base_url, Some(batch_id), false)?)
            .query(&[("offset", offset), ("limit", u64::from(limit))]),
        step_batch_deadline(10)?,
    )
    .await?;
    validate_step_batch_observation(&batch, batch_id)?;
    if batch.offset != offset
        || batch.entries.len() > usize::from(limit)
        || batch
            .next_offset
            .is_some_and(|next| next <= offset || next > batch.attempted_count)
    {
        bail!("step batch response changed the requested receipt page");
    }
    println!("{}", serde_json::to_string_pretty(&batch)?);
    if let Some(next_offset) = batch.next_offset {
        println!("  next receipt page: --offset {next_offset} --limit {limit}");
    }
    check_step_batch_receipts(&batch)?;
    if matches!(&batch.phase, StepBatchPhase::Stopped) {
        bail!(
            "step batch stopped after {}/{} confirmed applications; blocking index: {:?}",
            batch.applied_count,
            batch.requested_count,
            batch.blocking_index,
        );
    }
    Ok(())
}

async fn speed_command(
    client: &Client,
    base_url: &str,
    value: f32,
    idempotency_key: Option<&str>,
) -> Result<()> {
    issue_control_command(
        client,
        base_url,
        "/api/speed",
        "speed",
        Some(serde_json::json!({ "speed": value })),
        idempotency_key,
    )
    .await
}

async fn status_command(client: &Client, base_url: &str) -> Result<()> {
    let url = join_url(base_url, "/api/status");
    let response = client.get(url).send().await?;
    let status = response.status();
    let body = response.text().await?;
    if status.is_success() {
        println!("{body}");
    } else {
        bail!("status failed ({status}): {body}");
    }
    Ok(())
}

async fn shutdown_command(client: &Client, base_url: &str) -> Result<()> {
    issue_control_command(
        client,
        base_url,
        "/api/control/shutdown",
        "shutdown",
        None,
        None,
    )
    .await
}

async fn lookup_status_command(client: &Client, base_url: &str, id: &str) -> Result<()> {
    let url = join_url(base_url, &format!("/api/control/status/{id}"));
    let response = client.get(url).send().await?;
    let status = response.status();
    let body = response.text().await?;
    if status.is_success() {
        let receipt: CommandStatusDto =
            serde_json::from_str(&body).context("failed to deserialize owner command status")?;
        println!("{body}");
        check_command_receipt("status lookup", &receipt)?;
    } else {
        bail!("status lookup failed ({status}): {body}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn map_generate_command(
    client: &Client,
    base_url: &str,
    width: Option<u32>,
    height: Option<u32>,
    cell_size: Option<u32>,
    seed: Option<u64>,
    tileset_path: Option<PathBuf>,
    sample_path: Option<PathBuf>,
    out: Option<PathBuf>,
) -> Result<()> {
    let tileset: Option<Value> = if let Some(path) = tileset_path {
        let content = fs::read_to_string(&path)
            .with_context(|| format!("failed to read tileset file {}", path.display()))?;
        Some(serde_json::from_str(&content).context("failed to parse tileset JSON")?)
    } else {
        None
    };
    let sample: Option<Value> = if let Some(path) = sample_path {
        let content = fs::read_to_string(&path)
            .with_context(|| format!("failed to read sample file {}", path.display()))?;
        Some(serde_json::from_str(&content).context("failed to parse sample JSON")?)
    } else {
        None
    };

    let body = serde_json::json!({
        "width": width,
        "height": height,
        "cell_size": cell_size,
        "seed": seed,
        "tileset": tileset,
        "sample": sample,
    });

    let url = join_url(base_url, "/api/v1/map/generate");
    let response = client
        .post(url)
        .json(&body)
        .send()
        .await
        .context("failed to send map generate request")?;

    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        bail!("map generate failed ({status}): {text}");
    }

    let artifact_json: Value = response
        .json()
        .await
        .context("failed to deserialize map generate response")?;

    let artifact: scriptbots_core::MapArtifact = serde_json::from_value(artifact_json.clone())
        .context("failed to parse returned MapArtifact")?;

    let hash = artifact.scientific_content_hash();
    let w = artifact.terrain().width();
    let h = artifact.terrain().height();
    let cs = artifact.terrain().cell_size();

    if let Some(out_path) = out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
        let is_json = out_path.extension().and_then(|ext| ext.to_str()) == Some("json");
        if is_json {
            let json_str =
                serde_json::to_string_pretty(&artifact_json).context("failed to format JSON")?;
            fs::write(&out_path, json_str).with_context(|| {
                format!("failed to write map artifact to {}", out_path.display())
            })?;
        } else {
            let bytes = postcard::to_allocvec(&artifact)
                .map_err(|e| anyhow::anyhow!("failed to encode postcard artifact: {e}"))?;
            fs::write(&out_path, bytes).with_context(|| {
                format!("failed to write map artifact to {}", out_path.display())
            })?;
        }
        println!(
            "{} {}x{} (cell_size={}), hash=0x{:016x}, saved to {}",
            "✔ Map generated successfully:".green().bold(),
            w,
            h,
            cs,
            hash,
            out_path.display()
        );
    } else {
        println!(
            "{} {}x{} (cell_size={}), hash=0x{:016x}",
            "✔ Map generated successfully:".green().bold(),
            w,
            h,
            cs,
            hash
        );
    }

    Ok(())
}

async fn map_apply_command(
    client: &Client,
    base_url: &str,
    file: PathBuf,
    existing_agent_policy: MapApplyAgentPolicy,
    expected_scientific_revision: Option<u64>,
    idempotency_key: Option<&str>,
) -> Result<()> {
    let bytes =
        fs::read(&file).with_context(|| format!("failed to read map file {}", file.display()))?;
    let artifact: scriptbots_core::MapArtifact = if let Ok(art) = postcard::from_bytes(&bytes) {
        art
    } else if let Ok(art) = serde_json::from_slice(&bytes) {
        art
    } else {
        bail!(
            "file {} is neither a valid postcard nor JSON MapArtifact",
            file.display()
        );
    };

    let artifact_val =
        serde_json::to_value(&artifact).context("failed to serialize MapArtifact to JSON value")?;

    let body = serde_json::json!({
        "artifact": artifact_val,
        "existing_agent_policy": existing_agent_policy,
        "expected_scientific_revision": expected_scientific_revision,
        "idempotency_key": idempotency_key,
    });

    let url = join_url(base_url, "/api/v1/map/apply");
    let mut req = client.post(url).json(&body);
    if let Some(key) = idempotency_key {
        req = req.header("Idempotency-Key", key);
    }

    let response = req
        .send()
        .await
        .context("failed to send map apply request")?;

    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        bail!("map apply failed ({status}): {text}");
    }

    let resp_status: scriptbots_app::CommandStatusDto = response
        .json()
        .await
        .context("failed to parse command status response")?;

    print_command_receipt(base_url, "map apply", &resp_status)
}

fn parse_region_cli(disc: Option<&str>, rect: Option<&str>) -> Result<scriptbots_core::Region> {
    if let Some(d) = disc {
        let parts: Vec<&str> = d.split(',').map(|s| s.trim()).collect();
        if parts.len() != 3 {
            bail!("disc region format must be 'center_x,center_y,radius'");
        }
        let x: f32 = parts[0].parse().context("invalid center_x")?;
        let y: f32 = parts[1].parse().context("invalid center_y")?;
        let radius: f32 = parts[2].parse().context("invalid radius")?;
        Ok(scriptbots_core::Region::Disc { x, y, radius })
    } else if let Some(r) = rect {
        let parts: Vec<&str> = r.split(',').map(|s| s.trim()).collect();
        if parts.len() != 4 {
            bail!("rect region format must be 'x,y,w,h'");
        }
        let x: f32 = parts[0].parse().context("invalid x")?;
        let y: f32 = parts[1].parse().context("invalid y")?;
        let w: f32 = parts[2].parse().context("invalid width")?;
        let h: f32 = parts[3].parse().context("invalid height")?;
        Ok(scriptbots_core::Region::Rect { x, y, w, h })
    } else {
        Ok(scriptbots_core::Region::All)
    }
}

async fn intervene_command(
    client: &Client,
    base_url: &str,
    sub: InterveneSubcommand,
    idempotency_key: Option<&str>,
) -> Result<()> {
    let intervention = match sub {
        InterveneSubcommand::Drought {
            duration_ticks,
            severity,
            disc,
            rect,
        } => {
            let region = parse_region_cli(disc.as_deref(), rect.as_deref())?;
            scriptbots_core::interventions::drought(region, duration_ticks as u32, severity)
                .map_err(|e| anyhow::anyhow!("drought validation failed: {e}"))?
        }
        InterveneSubcommand::Embargo {
            duration_ticks,
            disc,
            rect,
        } => {
            let region = parse_region_cli(disc.as_deref(), rect.as_deref())?;
            scriptbots_core::interventions::embargo(region, duration_ticks as u32)
                .map_err(|e| anyhow::anyhow!("embargo validation failed: {e}"))?
        }
        InterveneSubcommand::Bloom {
            duration_ticks: _,
            bonus_rate,
            disc,
            rect,
        } => {
            let region = parse_region_cli(disc.as_deref(), rect.as_deref())?;
            scriptbots_core::interventions::bloom(region, bonus_rate)
                .map_err(|e| anyhow::anyhow!("bloom validation failed: {e}"))?
        }
        InterveneSubcommand::Meteor {
            energy,
            radius,
            center_x,
            center_y,
        } => {
            let region = scriptbots_core::Region::Disc {
                x: center_x,
                y: center_y,
                radius,
            };
            scriptbots_core::interventions::meteor(region, energy, energy)
                .map_err(|e| anyhow::anyhow!("meteor validation failed: {e}"))?
        }
        InterveneSubcommand::PaintTerrain { kind, disc, rect } => {
            let region = parse_region_cli(disc.as_deref(), rect.as_deref())?;
            let tkind = match kind.to_ascii_lowercase().as_str() {
                "deepwater" | "deep_water" => scriptbots_core::TerrainKind::DeepWater,
                "shallowwater" | "shallow_water" => scriptbots_core::TerrainKind::ShallowWater,
                "sand" => scriptbots_core::TerrainKind::Sand,
                "grass" => scriptbots_core::TerrainKind::Grass,
                "bloom" => scriptbots_core::TerrainKind::Bloom,
                "rock" => scriptbots_core::TerrainKind::Rock,
                other => bail!("unknown terrain kind: {other}"),
            };
            scriptbots_core::interventions::paint_terrain(region, tkind, None)
                .map_err(|e| anyhow::anyhow!("paint terrain validation failed: {e}"))?
        }
        InterveneSubcommand::InjectCohort {
            count,
            tendency,
            center_x,
            center_y,
            radius,
        } => {
            let region = scriptbots_core::Region::Disc {
                x: center_x,
                y: center_y,
                radius,
            };
            scriptbots_core::interventions::inject_cohort(
                count as u16,
                scriptbots_core::CohortSource::RegisteredBrain { key: 0 },
                scriptbots_core::Placement::Seeded { region, seed: 42 },
                tendency,
            )
            .map_err(|e| anyhow::anyhow!("inject cohort validation failed: {e}"))?
        }
        InterveneSubcommand::SetClosedWorld { closed } => {
            scriptbots_core::interventions::set_closed_world(closed)
                .map_err(|e| anyhow::anyhow!("set closed world validation failed: {e}"))?
        }
        InterveneSubcommand::SpawnFromArchive { count } => {
            scriptbots_core::interventions::spawn_from_archive(
                scriptbots_core::CellSelector::TopKByQuality(count as u16),
                scriptbots_core::Placement::Seeded {
                    region: scriptbots_core::Region::All,
                    seed: 42,
                },
                None,
                None,
            )
            .map_err(|e| anyhow::anyhow!("spawn from archive validation failed: {e}"))?
        }
    };

    use scriptbots_app::InterveneRequestBody;
    let body = InterveneRequestBody {
        intervention: serde_json::to_value(&intervention)?,
        surface: Some("cli".to_owned()),
        actor: Some("control_cli".to_owned()),
        idempotency_key: idempotency_key.map(|k| k.to_owned()),
    };

    issue_control_command(
        client,
        base_url,
        "/api/control/intervene",
        "intervene",
        Some(serde_json::to_value(&body)?),
        idempotency_key,
    )
    .await
}

async fn narrative_runs(
    client: &Client,
    base_url: &str,
    db: Option<PathBuf>,
    query: NarrativeRunCatalogQuery,
) -> Result<NarrativeRunCatalogDto> {
    // Refuse invalid bounds/cursors before opening a file or contacting a peer.
    validate_run_catalog_query(&query)?;
    if let Some(db_path) = db {
        return std::thread::Builder::new()
            .name("control-cli-narrative-runs".into())
            .stack_size(64 * 1024 * 1024)
            .spawn(move || execute_narrative_run_catalog(Some(db_path.as_path()), query))
            .context("failed to spawn recorded-run catalog worker thread")?
            .join()
            .map_err(|error| anyhow::anyhow!("recorded-run catalog thread panicked: {error:?}"))?
            .map_err(Into::into);
    }
    let request = client
        .get(join_url(base_url, "/api/narrative/runs"))
        .query(&query);
    let page: NarrativeRunCatalogDto =
        data_response_with_limit(request, MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES).await?;
    if page.schema != NARRATIVE_RUN_CATALOG_SCHEMA {
        bail!("unsupported recorded-run catalog response schema");
    }
    let (limit, _) = validate_run_catalog_query(&query)?;
    if page.runs.len() > limit {
        bail!("recorded-run catalog response exceeds the requested page size");
    }
    // Fixed-width canonical keys compare in the same order as storage's full-u64
    // launch time and run ID. Refuse malformed or repeated pages before output.
    let mut previous_cursor = query.cursor.clone();
    let mut run_ids = BTreeSet::new();
    for run in &page.runs {
        if !run_ids.insert(run.run_id.as_str()) {
            bail!("recorded-run catalog must contain distinct run identities");
        }
        let started = run
            .started_at_unix_ms
            .parse::<u64>()
            .context("recorded-run catalog timestamp must be an unsigned decimal u64")?;
        if started.to_string() != run.started_at_unix_ms {
            bail!("recorded-run catalog timestamp must use canonical decimal notation");
        }
        let cursor = format!("{started:016x}:{}", run.run_id);
        validate_run_catalog_query(&NarrativeRunCatalogQuery {
            limit: None,
            cursor: Some(cursor.clone()),
        })?;
        if previous_cursor
            .as_ref()
            .is_some_and(|previous| cursor.as_str() >= previous.as_str())
        {
            bail!("recorded-run catalog rows must be unique and strictly descending");
        }
        previous_cursor = Some(cursor);
    }
    if let Some(next_cursor) = &page.next_cursor {
        validate_run_catalog_query(&NarrativeRunCatalogQuery {
            limit: query.limit,
            cursor: Some(next_cursor.clone()),
        })?;
        if page.runs.len() != limit || previous_cursor.as_deref() != Some(next_cursor.as_str()) {
            bail!("recorded-run catalog continuation must match the last row of a full page");
        }
    }
    Ok(page)
}

async fn narrative_population(
    client: &Client,
    base_url: &str,
    db: Option<PathBuf>,
    query: NarrativePopulationQuery,
) -> Result<NarrativePopulationDto> {
    validate_population_query(&query)?;
    if let Some(db_path) = db {
        return std::thread::Builder::new()
            .name("control-cli-narrative-population".into())
            .stack_size(64 * 1024 * 1024)
            .spawn(move || execute_narrative_population(Some(db_path.as_path()), query))
            .context("failed to spawn recorded-population reader thread")?
            .join()
            .map_err(|error| anyhow::anyhow!("recorded-population reader panicked: {error:?}"))?
            .map_err(Into::into);
    }
    let request = client.get(join_url(base_url, "/api/narrative/population")).query(&query);
    let page: NarrativePopulationDto =
        data_response_with_limit(request, MAX_NARRATIVE_POPULATION_RESPONSE_BYTES).await?;
    validate_population_response(&page, &query)?;
    Ok(page)
}

fn format_narrative_population(page: &NarrativePopulationDto) -> String {
    let mut out = format!("Recorded population for run {}, island {}\n",
        page.run_id.escape_debug(), page.island_id);
    if let Some(through_tick) = &page.through_tick {
        out.push_str(&format!("Recorded summaries through tick {} (inclusive)\n",
            through_tick.escape_debug()));
    }
    out.push_str("TICK  POPULATION  BIRTHS  DEATHS  TOTAL ENERGY  MEAN ENERGY  MEAN HEALTH  EPOCH  CLOSED\n");
    for row in &page.ticks {
        out.push_str(&format!("{}  {}  {}  {}  {}  {}  {}  {}  {}\n",
            row.tick.escape_debug(), row.agent_count.escape_debug(), row.births.escape_debug(),
            row.deaths.escape_debug(), row.total_energy, row.average_energy, row.average_health,
            row.epoch.escape_debug(), row.closed));
    }
    if page.ticks.is_empty() {
        out.push_str("This recorded island has no retained population summaries.\n");
    }
    out.push_str(if page.truncated {
        "Older recorded summaries were omitted from this bounded window.\n"
    } else {
        "No older summary was observed beyond this window.\n"
    });
    if let Some(next) = &page.next_through_tick {
        out.push_str(&format!("For the next older window, keep the same run/island and use --through-tick {}\n",
            next.escape_debug()));
    }
    out.push_str("Rows retain actual summary ticks and cadence gaps. Births/deaths are per recorded summary; this is not a complete lifecycle or durability certificate.\n");
    out
}

async fn narrative_islands(
    client: &Client,
    base_url: &str,
    db: Option<PathBuf>,
    query: NarrativeIslandCatalogQuery,
) -> Result<NarrativeIslandCatalogDto> {
    validate_island_catalog_query(&query)?;
    if let Some(db_path) = db {
        return std::thread::Builder::new()
            .name("control-cli-narrative-islands".into())
            .stack_size(64 * 1024 * 1024)
            .spawn(move || execute_narrative_island_catalog(Some(db_path.as_path()), query))
            .context("failed to spawn recorded-island catalog worker thread")?
            .join()
            .map_err(|error| anyhow::anyhow!("recorded-island catalog thread panicked: {error:?}"))?
            .map_err(Into::into);
    }
    let request = client
        .get(join_url(base_url, "/api/narrative/islands"))
        .query(&query);
    let page: NarrativeIslandCatalogDto =
        data_response_with_limit(request, MAX_NARRATIVE_ISLAND_CATALOG_RESPONSE_BYTES).await?;
    validate_island_catalog_response(&page, &query)?;
    Ok(page)
}

fn format_narrative_islands(page: &NarrativeIslandCatalogDto) -> String {
    let mut out = format!("Recorded islands for run {}\n", page.run_id.escape_debug());
    if page.islands.is_empty() {
        out.push_str("No recorded islands on this page.\n");
    } else {
        out.push_str("ISLAND  CONFIGURED  TICK ROWS  METRIC ROWS  NARRATIVE ROWS  OBSERVED TICKS  LABEL\n");
        for island in &page.islands {
            out.push_str(&format!(
                "{}  {}  {}  {}  {}  {}..{}  {}\n",
                island.island_id,
                island.configured,
                island.tick_count.escape_debug(),
                island.metric_count.escape_debug(),
                island.narrative_count.escape_debug(),
                island.first_tick.as_deref().unwrap_or("-").escape_debug(),
                island.last_tick.as_deref().unwrap_or("-").escape_debug(),
                island.label.as_deref().unwrap_or("-").escape_debug(),
            ));
        }
    }
    out.push_str("Counts describe retained rows; they do not certify completion or durability.\n");
    if let Some(after) = page.next_after_island_id {
        out.push_str(&format!(
            "Next page: --run-id {} --after-island-id {after}\n",
            page.run_id.escape_debug(),
        ));
    }
    out
}

fn format_narrative_runs(page: &NarrativeRunCatalogDto) -> String {
    if page.runs.is_empty() {
        return "No recorded runs on this page.\n".to_string();
    }
    let mut out = format!(
        "{:<32} {:<16} {:<9} {:<24} {}\n",
        "RUN ID", "STARTED (UNIX MS)", "DECLARED", "SCENARIO", "EXPERIMENT / VARIANT"
    );
    for run in &page.runs {
        // Stored names are data, so keep terminal control characters escaped.
        let scenario = run.scenario_id.escape_debug().to_string();
        let experiment = run.experiment_id.as_deref().unwrap_or("-").escape_debug();
        let variant = run.variant_id.as_deref().unwrap_or("-").escape_debug();
        out.push_str(&format!(
            "{:<32} {:<16} {:<9} {:<24} {} / {}\n",
            run.run_id.escape_debug(),
            run.started_at_unix_ms.escape_debug(),
            run.reproducible_declared,
            scenario,
            experiment,
            variant,
        ));
    }
    out.push_str("DECLARED is the manifest's reproducibility flag, not replay verification.\n");
    if let Some(cursor) = &page.next_cursor {
        out.push_str(&format!("Next page: --cursor {}\n", cursor.escape_debug()));
    }
    out
}

async fn narrative_command(
    client: &Client,
    base_url: &str,
    sub: NarrativeSubcommand,
) -> Result<()> {
    match sub {
        NarrativeSubcommand::Population { run_id, island_id, limit, through_tick, json, db } => {
            let page = narrative_population(client, base_url, db,
                NarrativePopulationQuery { run_id, island_id, limit, through_tick }).await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&page)?);
            } else {
                print!("{}", format_narrative_population(&page));
            }
        }
        NarrativeSubcommand::Islands { run_id, after_island_id, limit, json, db } => {
            let page = narrative_islands(
                client,
                base_url,
                db,
                NarrativeIslandCatalogQuery { run_id, after_island_id, limit },
            ).await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&page)?);
            } else {
                print!("{}", format_narrative_islands(&page));
            }
        }
        NarrativeSubcommand::Runs {
            limit,
            cursor,
            json,
            db,
        } => {
            let page = narrative_runs(
                client,
                base_url,
                db,
                NarrativeRunCatalogQuery { limit, cursor },
            )
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&page)?);
            } else {
                print!("{}", format_narrative_runs(&page));
            }
        }
        NarrativeSubcommand::Search {
            query,
            from_tick,
            to_tick,
            limit,
            json,
            db,
            run_id,
            island_id,
        } => {
            let hits: Vec<NarrativeSearchHitDto> = if let Some(ref db_path) = db {
                let db_path = db_path.clone();
                std::thread::Builder::new()
                    .name("control-cli-narrative-search".into())
                    .stack_size(64 * 1024 * 1024)
                    .spawn(move || {
                        execute_narrative_search(
                            Some(db_path.as_path()),
                            None,
                            NarrativeSearchQuery {
                                query,
                                from_tick,
                                to_tick,
                                limit,
                                run_id,
                                island_id,
                            },
                        )
                    })
                    .context("failed to spawn narrative search worker thread")?
                    .join()
                    .map_err(|e| anyhow::anyhow!("narrative search thread panicked: {e:?}"))?
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                let url = join_url(base_url, "/api/narrative/search");
                let mut req = client.get(url).query(&[("q", &query)]);
                if let Some(run_id) = run_id {
                    req = req.query(&[("run_id", run_id)]);
                }
                if let Some(island_id) = island_id {
                    req = req.query(&[("island_id", island_id)]);
                }
                if let Some(from) = from_tick {
                    let s = from.to_string();
                    req = req.query(&[("from", s)]);
                }
                if let Some(to) = to_tick {
                    let s = to.to_string();
                    req = req.query(&[("to", s)]);
                }
                if let Some(lim) = limit {
                    let s = lim.to_string();
                    req = req.query(&[("limit", s)]);
                }
                let resp = req
                    .send()
                    .await
                    .context("failed to send narrative search request")?;
                if !resp.status().is_success() {
                    let err_text = resp.text().await.unwrap_or_default();
                    bail!("narrative search request failed: {err_text}");
                }
                resp.json()
                    .await
                    .context("failed to parse narrative search response")?
            };

            if json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else {
                print!("{}", format_hits_table(&hits));
            }
        }
        NarrativeSubcommand::Around {
            tick,
            window,
            json,
            db,
            run_id,
            island_id,
        } => {
            let hits: Vec<NarrativeSearchHitDto> = if let Some(ref db_path) = db {
                let db_path = db_path.clone();
                std::thread::Builder::new()
                    .name("control-cli-narrative-around".into())
                    .stack_size(64 * 1024 * 1024)
                    .spawn(move || {
                        execute_narrative_around(
                            Some(db_path.as_path()),
                            None,
                            NarrativeAroundQuery {
                                tick,
                                window,
                                run_id,
                                island_id,
                            },
                        )
                    })
                    .context("failed to spawn narrative around worker thread")?
                    .join()
                    .map_err(|e| anyhow::anyhow!("narrative around thread panicked: {e:?}"))?
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                let path = format!("/api/narrative/around/{tick}");
                let url = join_url(base_url, &path);
                let mut req = client.get(url);
                if let Some(run_id) = run_id {
                    req = req.query(&[("run_id", run_id)]);
                }
                if let Some(island_id) = island_id {
                    req = req.query(&[("island_id", island_id)]);
                }
                if let Some(w) = window {
                    let s = w.to_string();
                    req = req.query(&[("window", s)]);
                }
                let resp = req
                    .send()
                    .await
                    .context("failed to send narrative around request")?;
                if !resp.status().is_success() {
                    let err_text = resp.text().await.unwrap_or_default();
                    bail!("narrative around request failed: {err_text}");
                }
                resp.json()
                    .await
                    .context("failed to parse narrative around response")?
            };

            if json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else {
                print!("{}", format_hits_table(&hits));
            }
        }
    }
    Ok(())
}

async fn presets_apply(client: &Client, base_url: &str, name: &str) -> Result<()> {
    #[derive(serde::Serialize)]
    struct Apply {
        name: String,
    }
    let url = join_url(base_url, "/api/presets/apply");
    let body = Apply {
        name: name.to_string(),
    };
    let response = client.post(url).json(&body).send().await?;
    let receipt = parse_response(response).await?;
    print_command_receipt(base_url, &format!("preset {name}"), &receipt)
}

async fn screenshot_request(
    client: &Client,
    base_url: &str,
    out: PathBuf,
    png: bool,
    ansi: bool,
) -> Result<()> {
    let url = if png {
        join_url(base_url, "/api/screenshot/png")
    } else if ansi {
        join_url(base_url, "/api/screenshot/ascii?format=ansi")
    } else {
        join_url(base_url, "/api/screenshot/ascii")
    };

    let resp = client.get(url).send().await?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        bail!("screenshot request failed: {}", body);
    }

    let bytes = resp.bytes().await?;
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out, &bytes)?;
    println!("Saved screenshot to {}", out.display());
    Ok(())
}

async fn hydrology_command(client: &Client, base_url: &str) -> Result<()> {
    let url = join_url(base_url, "/api/hydrology");
    let response = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to GET hydrology snapshot from {url}"))?;

    if response.status() == StatusCode::NOT_FOUND {
        println!(
            "{} hydrology state is not yet available.",
            "info".yellow().bold()
        );
        return Ok(());
    }

    let status = response.status();
    let response = response
        .error_for_status()
        .with_context(|| format!("request to {url} failed with status {status}"))?;

    let snapshot: HydrologySnapshot = response
        .json()
        .await
        .context("failed to decode hydrology snapshot")?;

    let total_cells = (snapshot.width as f64) * (snapshot.height as f64);
    let shallow_ratio = if total_cells > 0.0 {
        snapshot.flooded_shallow_count as f64 / total_cells
    } else {
        0.0
    };
    let deep_ratio = if total_cells > 0.0 {
        snapshot.flooded_deep_count as f64 / total_cells
    } else {
        0.0
    };

    println!(
        "{} hydrology grid {}×{}",
        "Hydrology".green().bold(),
        snapshot.width,
        snapshot.height
    );
    println!(
        "  total depth: {:.4} | mean depth: {:.4}",
        snapshot.total_water_depth, snapshot.mean_water_depth
    );
    println!(
        "  flooded: shallow {} ({:.1}%, ≥{:.2}), deep {} ({:.1}%, ≥{:.2})",
        snapshot.flooded_shallow_count,
        shallow_ratio * 100.0,
        snapshot.shallow_threshold,
        snapshot.flooded_deep_count,
        deep_ratio * 100.0,
        snapshot.deep_threshold
    );
    println!(
        "  arrays: water_depth {}, flow_dirs {}, basins {}, accumulation {}",
        snapshot.water_depth.len(),
        snapshot.flow_directions.len(),
        snapshot.basin_ids.len(),
        snapshot.accumulation.len()
    );

    Ok(())
}

fn join_url(base: &str, path: &str) -> String {
    let base = base.trim_end_matches('/');
    if path.starts_with('/') {
        format!("{base}{path}")
    } else {
        format!("{base}/{path}")
    }
}

fn parse_value(raw: &str) -> Result<Value> {
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Number(ref num)) if num.as_f64().is_none() => Ok(Value::String(raw.to_string())),
        Ok(value) => Ok(value),
        Err(_) => Ok(Value::String(raw.to_string())),
    }
}

fn knob_kind_label(kind: KnobKind) -> &'static str {
    match kind {
        KnobKind::Number => "number",
        KnobKind::Integer => "integer",
        KnobKind::Boolean => "bool",
        KnobKind::String => "string",
        KnobKind::Array => "array",
        KnobKind::Object => "object",
        KnobKind::Null => "null",
    }
}

fn value_to_string(value: &Value, max_len: usize) -> String {
    let raw = match value {
        Value::String(s) => format!("\"{}\"", s),
        other => serde_json::to_string(other).unwrap_or_else(|_| "<error>".to_string()),
    };
    if max_len == 0 {
        return String::new();
    }

    if raw.chars().count() <= max_len {
        return raw;
    }

    let mut truncated: String = raw.chars().take(max_len.saturating_sub(1)).collect();
    truncated.push('…');
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn narrative_run_page_fixture() -> Value {
        serde_json::json!({
            "schema": "scriptbots.narrative-run-catalog.v1",
            "runs": [{
                "run_id": "0123456789abcdef0123456789abcdef",
                "manifest_schema_version": 1,
                "experiment_id": "study",
                "variant_id": "control",
                "scenario_id": "meadow",
                "scenario_version": 1,
                "started_at_unix_ms": "41",
                "reproducible_declared": false
            }],
            "next_cursor": null
        })
    }

    #[test]
    fn narrative_run_catalog_cli_keeps_explicit_page_and_database_selection() -> Result<()> {
        let cursor = "000000000000002a:ffffffffffffffffffffffffffffffff";
        let parsed = Cli::try_parse_from([
            "control",
            "narrative",
            "runs",
            "--limit",
            "32",
            "--cursor",
            cursor,
            "--db",
            "recorded.sqlite",
            "--json",
        ])?;
        let Command::Narrative {
            sub:
                NarrativeSubcommand::Runs {
                    limit,
                    cursor: selected,
                    db,
                    json,
                },
        } = parsed.command
        else {
            panic!("recorded-run catalog command expected");
        };
        assert_eq!(limit, Some(32));
        assert_eq!(selected.as_deref(), Some(cursor));
        assert_eq!(db.as_deref(), Some(Path::new("recorded.sqlite")));
        assert!(json);
        let parsed = Cli::try_parse_from(["control", "narrative", "runs"])?;
        assert!(matches!(
            parsed.command,
            Command::Narrative {
                sub: NarrativeSubcommand::Runs {
                    limit: None,
                    cursor: None,
                    db: None,
                    json: false,
                }
            }
        ));
        Ok(())
    }

    #[tokio::test]
    async fn narrative_run_catalog_refuses_invalid_inputs_before_io() -> Result<()> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let base = format!("http://{}", listener.local_addr()?);
        let client = Client::new();
        for query in [
            NarrativeRunCatalogQuery {
                limit: Some(0),
                cursor: None,
            },
            NarrativeRunCatalogQuery {
                limit: Some(33),
                cursor: None,
            },
            NarrativeRunCatalogQuery {
                limit: Some(1),
                cursor: Some("not-a-cursor".into()),
            },
        ] {
            for db in [
                None,
                Some(PathBuf::from("/not-opened-for-an-invalid-catalog-query")),
            ] {
                let error = narrative_runs(&client, &base, db, query.clone())
                    .await
                    .expect_err("invalid page must refuse before HTTP or file access");
                assert!(
                    !format!("{error:#}").contains("worker thread")
                        && !format!("{error:#}").contains("request failed"),
                    "{error:#}"
                );
            }
        }
        assert!(matches!(
            listener.accept(),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock
        ));
        Ok(())
    }

    #[tokio::test]
    async fn narrative_run_catalog_http_preserves_cursor_and_response_bounds() -> Result<()> {
        let client = Client::new();
        let cursor = "000000000000002a:ffffffffffffffffffffffffffffffff";
        let expected = narrative_run_page_fixture();
        let bytes = serde_json::to_vec(&expected)?;
        let (base, worker) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
        let page = narrative_runs(
            &client,
            &base,
            None,
            NarrativeRunCatalogQuery {
                limit: Some(1),
                cursor: Some(cursor.into()),
            },
        )
        .await?;
        assert_eq!(serde_json::to_value(page)?, expected);
        let request = worker.join().expect("run catalog wire peer")?;
        let target = request.split_whitespace().nth(1).expect("HTTP target");
        let url = reqwest::Url::parse(&format!("{base}{target}"))?;
        assert_eq!(url.path(), "/api/narrative/runs");
        let query: std::collections::BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(query.get("limit").map(String::as_str), Some("1"));
        assert_eq!(query.get("cursor").map(String::as_str), Some(cursor));

        let (base, worker) = data_wire_peer(
            "200 OK",
            b"{}".to_vec(),
            Some(MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES + 1),
        );
        let error = narrative_runs(
            &client,
            &base,
            None,
            NarrativeRunCatalogQuery {
                limit: None,
                cursor: None,
            },
        )
        .await
        .expect_err("catalog client must enforce its smaller byte cap");
        assert!(format!("{error:#}").contains("65536-byte client limit"));
        worker.join().expect("oversized catalog wire peer")?;
        Ok(())
    }

    #[tokio::test]
    async fn narrative_run_catalog_client_rejects_wrong_schema_and_page_shape() -> Result<()> {
        let client = Client::new();
        for mutation in [
            "schema",
            "rows",
            "cursor",
            "zero_id",
            "uppercase_id",
            "terminal_id",
            "timestamp",
            "overflow",
            "continuation",
        ] {
            let mut body = narrative_run_page_fixture();
            match mutation {
                "schema" => body["schema"] = serde_json::json!("unsupported"),
                "rows" => body["runs"] = serde_json::json!([body["runs"][0], body["runs"][0]]),
                "cursor" => body["next_cursor"] = serde_json::json!("not-a-cursor"),
                "zero_id" => {
                    body["runs"][0]["run_id"] =
                        serde_json::json!("00000000000000000000000000000000");
                }
                "uppercase_id" => {
                    body["runs"][0]["run_id"] =
                        serde_json::json!("0123456789ABCDEF0123456789ABCDEF");
                }
                "terminal_id" => {
                    body["runs"][0]["run_id"] = serde_json::json!("\u{1b}[31m");
                }
                "timestamp" => body["runs"][0]["started_at_unix_ms"] = serde_json::json!("041"),
                "overflow" => {
                    body["runs"][0]["started_at_unix_ms"] =
                        serde_json::json!("18446744073709551616");
                }
                "continuation" => {
                    body["next_cursor"] =
                        serde_json::json!("0000000000000028:0123456789abcdef0123456789abcdef");
                }
                _ => unreachable!(),
            }
            let bytes = serde_json::to_vec(&body)?;
            let (base, worker) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
            assert!(
                narrative_runs(
                    &client,
                    &base,
                    None,
                    NarrativeRunCatalogQuery {
                        limit: Some(1),
                        cursor: None
                    },
                )
                .await
                .is_err(),
                "invalid catalog {mutation} must not be displayed as a valid page"
            );
            worker.join().expect("invalid catalog wire peer")?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn narrative_run_catalog_client_refuses_repeated_or_reordered_pages() -> Result<()> {
        let client = Client::new();
        for mutation in [
            "duplicate",
            "same_id_different_time",
            "ascending",
            "before_cursor",
            "short_continuation",
        ] {
            let mut body = narrative_run_page_fixture();
            let mut query = NarrativeRunCatalogQuery {
                limit: Some(2),
                cursor: None,
            };
            match mutation {
                "duplicate" => {
                    body["runs"] = serde_json::json!([body["runs"][0], body["runs"][0]]);
                }
                "same_id_different_time" => {
                    let first = body["runs"][0].clone();
                    let mut earlier = first.clone();
                    earlier["started_at_unix_ms"] = serde_json::json!("40");
                    body["runs"] = serde_json::json!([first, earlier]);
                }
                "ascending" => {
                    let first = body["runs"][0].clone();
                    let mut later = first.clone();
                    later["started_at_unix_ms"] = serde_json::json!("42");
                    body["runs"] = serde_json::json!([first, later]);
                }
                "before_cursor" => {
                    query.cursor = Some("0000000000000029:0123456789abcdef0123456789abcdef".into());
                }
                "short_continuation" => {
                    body["next_cursor"] =
                        serde_json::json!("0000000000000029:0123456789abcdef0123456789abcdef");
                }
                _ => unreachable!(),
            }
            let bytes = serde_json::to_vec(&body)?;
            let (base, worker) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
            assert!(
                narrative_runs(&client, &base, None, query).await.is_err(),
                "invalid catalog {mutation} must not be displayed as a valid page"
            );
            worker.join().expect("catalog ordering wire peer")?;
        }
        Ok(())
    }

    #[test]
    fn narrative_run_catalog_table_preserves_ids_and_escapes_stored_names() -> Result<()> {
        let mut body = narrative_run_page_fixture();
        body["runs"][0]["scenario_id"] = serde_json::json!("meadow\n\u{1b}[31m");
        body["next_cursor"] =
            serde_json::json!("0000000000000029:0123456789abcdef0123456789abcdef");
        let page: NarrativeRunCatalogDto = serde_json::from_value(body)?;
        let table = format_narrative_runs(&page);
        assert!(table.contains("0123456789abcdef0123456789abcdef"));
        assert!(table.contains("meadow\\n"));
        assert!(!table.contains('\u{1b}'));
        assert!(table.contains("not replay verification"));
        assert!(table.contains("Next page: --cursor 0000000000000029:"));

        let mut direct = page;
        direct.runs[0].run_id = "\u{1b}[31m".into();
        direct.runs[0].started_at_unix_ms = "\u{1b}[32m".into();
        direct.next_cursor = Some("\u{1b}[33m".into());
        assert!(!format_narrative_runs(&direct).contains('\u{1b}'));
        Ok(())
    }

    #[test]
    fn narrative_cli_accepts_island_selection_and_rejects_out_of_range_ids() {
        for (operation, argument) in [("search", "population"), ("around", "10")] {
            for (selector, expected) in [
                (None, None),
                (Some("0"), Some(0)),
                (Some("4294967295"), Some(u32::MAX)),
            ] {
                let mut arguments = vec!["control", "narrative", operation, argument];
                if let Some(selector) = selector {
                    arguments.extend(["--island-id", selector]);
                }
                let parsed = Cli::try_parse_from(arguments).expect("narrative island selector");
                let Command::Narrative { sub } = parsed.command else {
                    panic!("narrative command expected");
                };
                let island_id = match sub {
                    NarrativeSubcommand::Search { island_id, .. }
                    | NarrativeSubcommand::Around { island_id, .. } => island_id,
                    NarrativeSubcommand::Runs { .. } => panic!("event query expected"),
                };
                assert_eq!(island_id, expected);
            }
            for invalid in ["-1", "4294967296", "1.5", "island-a"] {
                assert!(
                    Cli::try_parse_from([
                        "control",
                        "narrative",
                        operation,
                        argument,
                        "--island-id",
                        invalid,
                    ])
                    .is_err(),
                    "invalid {operation} island selector {invalid}"
                );
            }
        }
    }

    #[tokio::test]
    async fn narrative_cli_http_preserves_run_and_island_selection() -> Result<()> {
        let client = Client::new();
        let run_id = "0123456789abcdef0123456789abcdef";
        for (operation, argument, path) in [
            ("search", "population", "/api/narrative/search"),
            ("around", "10", "/api/narrative/around/10"),
        ] {
            for selector in [None, Some("0"), Some("4294967295")] {
                let mut arguments = vec![
                    "control",
                    "narrative",
                    operation,
                    argument,
                    "--run-id",
                    run_id,
                    "--json",
                ];
                if let Some(selector) = selector {
                    arguments.extend(["--island-id", selector]);
                }
                let parsed = Cli::try_parse_from(arguments)?;
                let Command::Narrative { sub } = parsed.command else {
                    panic!("narrative command expected");
                };
                let (base, worker) = data_wire_peer("200 OK", b"[]".to_vec(), Some(2));
                narrative_command(&client, &base, sub).await?;
                let request = worker.join().expect("narrative wire peer")?;
                let target = request.split_whitespace().nth(1).expect("HTTP target");
                let url = reqwest::Url::parse(&format!("{base}{target}"))?;
                assert_eq!(url.path(), path);
                let query: std::collections::BTreeMap<_, _> =
                    url.query_pairs().into_owned().collect();
                assert_eq!(query.get("run_id").map(String::as_str), Some(run_id));
                assert_eq!(query.get("island_id").map(String::as_str), selector);
                if operation == "search" {
                    assert_eq!(query.get("q").map(String::as_str), Some("population"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn checkpoint_branch_cli_exposes_bounded_history_create_status_and_cancel() {
        let parsed = Cli::try_parse_from([
            "control",
            "checkpoint",
            "branch",
            "create",
            "--file",
            "branch.json",
        ])
        .expect("checkpoint branch creation command");
        assert!(matches!(parsed.command, Command::Checkpoint {
            sub: CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::Create { file }
            }
        } if file == Path::new("branch.json")));
        for action in ["status", "cancel"] {
            assert!(
                Cli::try_parse_from(["control", "checkpoint", "branch", action, "branch-1"])
                    .is_ok()
            );
        }
        assert!(Cli::try_parse_from(["control", "checkpoint", "branch", "create"]).is_err());
        let parsed = Cli::try_parse_from([
            "control",
            "checkpoint",
            "branch",
            "list",
            "--limit",
            "12",
            "--cursor",
            "24",
        ])
        .expect("checkpoint branch history command");
        assert!(matches!(parsed.command, Command::Checkpoint {
            sub: CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::List { page }
            }
        } if page.limit == 12 && page.cursor.as_deref() == Some("24")));
        for limit in ["0", "101"] {
            assert!(
                Cli::try_parse_from(["control", "checkpoint", "branch", "list", "--limit", limit,])
                    .is_err()
            );
        }
    }

    #[test]
    fn checkpoint_branch_input_is_bounded_strict_and_preserves_retry_identity() -> Result<()> {
        use scriptbots_app::control::MAX_CHECKPOINT_BRANCH_TICKS;
        let directory = tempdir()?;
        let path = directory.path().join("branch.json");
        let original = serde_json::json!({
            "checkpoint_id": "checkpoint-1", "branch_name": "food-treatment", "ticks": 2,
            "intervention": {"type": "ConfigPatch", "params": {"food_growth_rate": 0.0}},
            "intervention_delay_ticks": 1,
            "idempotency_key": "branch-retry"
        });
        let mut bytes = serde_json::to_vec(&original)?;
        bytes.resize(MAX_CHECKPOINT_BRANCH_REQUEST_BYTES, b' ');
        fs::write(&path, &bytes)?;
        assert_eq!(
            serde_json::to_value(read_checkpoint_branch_request(&path, Some("branch-retry"))?)?,
            original
        );
        assert!(read_checkpoint_branch_request(&path, Some("changed-key")).is_err());
        bytes.push(b' ');
        fs::write(&path, &bytes)?;
        assert!(read_checkpoint_branch_request(&path, None).is_err());
        for (field, invalid) in [
            ("branch_name", serde_json::json!("../escape")),
            ("ticks", serde_json::json!(0)),
            ("ticks", serde_json::json!(MAX_CHECKPOINT_BRANCH_TICKS + 1)),
            ("intervention_delay_ticks", serde_json::json!(2)),
            ("intervention_delay_ticks", serde_json::json!(-1)),
            ("intervention_delay_ticks", serde_json::json!(0.5)),
            ("intervention_delay_ticks", serde_json::json!("1")),
            ("idempotency_key", serde_json::json!("  ")),
            ("interventon", serde_json::json!({})),
        ] {
            let mut request = original.clone();
            request[field] = invalid;
            fs::write(&path, serde_json::to_vec(&request)?)?;
            assert!(
                read_checkpoint_branch_request(&path, None).is_err(),
                "{request}"
            );
        }
        for bytes in [
            br#"["checkpoint-1","branch",2,null,"retry"]"#.as_slice(),
            br#"{"checkpoint_id":"checkpoint-1","branch_name":"branch","ticks":2}"#,
            br#"{"checkpoint_id":"checkpoint-1","branch_name":"branch","ticks":2,"idempotency_key":"one","idempotency_key":"two"}"#,
        ] {
            fs::write(&path, bytes)?;
            assert!(read_checkpoint_branch_request(&path, Some("retry")).is_err());
        }
        let mut without_treatment = original;
        without_treatment
            .as_object_mut()
            .unwrap()
            .remove("intervention");
        fs::write(&path, serde_json::to_vec(&without_treatment)?)?;
        assert!(read_checkpoint_branch_request(&path, None).is_err());
        assert!(read_checkpoint_branch_request(directory.path(), None).is_err());
        Ok(())
    }

    #[test]
    fn experiment_cli_family_preserves_the_complete_requested_matrix() {
        let parsed = Cli::try_parse_from([
            "control",
            "experiment",
            "compare-family",
            "study-1",
            "--baseline",
            "mlp",
            "--challenger",
            "dwraon,assembly",
            "--metric",
            "total_food,alive_agents",
        ])
        .expect("the complete family is one explicit CLI operation");
        let Command::Experiment {
            sub:
                ExperimentSubcommand::CompareFamily {
                    id,
                    baseline,
                    challengers,
                    metrics,
                },
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(id, "study-1");
        assert_eq!(
            experiment_family_body(&baseline, &challengers, &metrics).unwrap(),
            serde_json::json!({
                "baseline_variant": "mlp",
                "challenger_variants": ["dwraon", "assembly"],
                "metrics": ["total_food", "alive_agents"],
            })
        );
        let repeated = Cli::try_parse_from([
            "control",
            "experiment",
            "compare-family",
            "study-1",
            "--baseline",
            "mlp",
            "--challenger",
            "dwraon",
            "--challenger",
            "assembly",
            "--metric",
            "total_food",
            "--metric",
            "alive_agents",
        ])
        .unwrap();
        assert!(matches!(repeated.command, Command::Experiment {
            sub: ExperimentSubcommand::CompareFamily { challengers, metrics, .. }
        } if challengers == ["dwraon", "assembly"] && metrics == ["total_food", "alive_agents"]));
        assert!(
            Cli::try_parse_from([
                "control",
                "experiment",
                "compare-family",
                "study-1",
                "--baseline",
                "mlp",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "control",
                "experiment",
                "compare-family",
                "study-1",
                "--baseline",
                "mlp",
                "--challenger",
                "dwraon",
                "--metric",
                "invented_fitness",
            ])
            .is_err()
        );
    }

    #[test]
    fn experiment_cli_family_refuses_duplicate_or_oversized_families_before_http() {
        let valid_metrics = vec!["total_food".to_owned()];
        for challengers in [
            Vec::new(),
            vec!["baseline".into()],
            vec!["food".into(), "food".into()],
            vec![String::new()],
            (0..=MAX_EXPERIMENT_COMPARISON_CHALLENGERS)
                .map(|index| format!("arm-{index}"))
                .collect(),
        ] {
            assert!(experiment_family_body("baseline", &challengers, &valid_metrics).is_err());
        }
        let challengers = vec!["food".to_owned()];
        for metrics in [
            Vec::new(),
            vec!["total_food".into(), "total_food".into()],
            vec!["invented_fitness".into()],
        ] {
            assert!(experiment_family_body("baseline", &challengers, &metrics).is_err());
        }
        assert!(experiment_family_body("", &challengers, &valid_metrics).is_err());
        assert!(experiment_family_body(&"b".repeat(4096), &challengers, &valid_metrics).is_err());
        let at_cap = (0..MAX_EXPERIMENT_COMPARISON_CHALLENGERS)
            .map(|index| format!("arm-{index}"))
            .collect::<Vec<_>>();
        let all_metrics = EXPERIMENT_ENDPOINT_METRICS
            .iter()
            .map(|metric| (*metric).into())
            .collect::<Vec<_>>();
        assert!(experiment_family_body("baseline", &at_cap, &all_metrics).is_ok());
    }

    #[test]
    fn experiment_cli_exposes_lifecycle_and_canonical_metric_choices() {
        for action in ["status", "cancel", "resume"] {
            assert!(Cli::try_parse_from(["control", "experiment", action, "study-1"]).is_ok());
        }
        for metric in EXPERIMENT_ENDPOINT_METRICS {
            let parsed = Cli::try_parse_from([
                "control",
                "experiment",
                "compare",
                "study-1",
                "--baseline",
                "mlp",
                "--challenger",
                "dwraon",
                "--metric",
                metric,
            ])
            .expect("canonical metric is available to the shell");
            assert!(matches!(parsed.command, Command::Experiment {
                sub: ExperimentSubcommand::Compare { metric: actual, .. }
            } if actual == metric));
        }
        assert!(
            Cli::try_parse_from([
                "control",
                "experiment",
                "compare",
                "study-1",
                "--baseline",
                "mlp",
                "--challenger",
                "dwraon",
                "--metric",
                "invented_fitness",
            ])
            .is_err()
        );
        for limit in ["0", "101", "65536"] {
            assert!(
                Cli::try_parse_from(["control", "experiment", "list", "--limit", limit,]).is_err()
            );
        }
        assert!(Cli::try_parse_from(["control", "experiment", "create"]).is_err());
        assert!(
            Cli::try_parse_from(["control", "experiment", "run-artifacts", "study-1", "run-1"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "control",
                "experiment",
                "download-run",
                "study-1",
                "run-1",
                "--out",
                "new-bundle"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["control", "experiment", "download-run", "study-1", "run-1"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from(["control", "experiment", "run-artifacts", "study-1"]).is_err()
        );
        assert!(
            Cli::try_parse_from([
                "control",
                "--idempotency-key",
                "retry-1",
                "experiment",
                "create",
                "--file",
                "-",
            ])
            .is_ok()
        );
    }

    #[test]
    fn data_urls_preserve_the_authority_and_refuse_path_or_query_injection() {
        let url = data_api_url(
            "http://127.0.0.1:4000/proxy/",
            &["experiments", "study-1", "cancel"],
        )
        .expect("relative API under configured base path");
        assert_eq!(
            url.as_str(),
            "http://127.0.0.1:4000/proxy/api/v1/experiments/study-1/cancel"
        );
        for id in [
            "",
            ".",
            "..",
            "../shutdown",
            "a/b",
            "a\\b",
            "a?x=1",
            "a#tail",
            "%2e%2e",
            "https://elsewhere",
        ] {
            assert!(
                data_api_url("http://localhost:4000", &["experiments", id]).is_err(),
                "identity {id:?}"
            );
        }
        for base in [
            "file:///tmp/api",
            "http://localhost:4000/?q=1",
            "http://localhost:4000/#fragment",
        ] {
            assert!(data_api_url(base, &["experiments"]).is_err());
        }
        let client = Client::new();
        let request = catalog_request(
            &client,
            "http://localhost:4000",
            &["experiments"],
            &CatalogPageArgs {
                limit: 7,
                cursor: Some("offset&limit=100".into()),
            },
        )
        .unwrap()
        .build()
        .unwrap();
        let pairs = request.url().query_pairs().collect::<Vec<_>>();
        assert_eq!(
            pairs,
            [
                ("limit".into(), "7".into()),
                ("cursor".into(), "offset&limit=100".into())
            ]
        );
        let history = catalog_request(
            &client,
            "http://localhost:4000/control/",
            &["checkpoints", "branches"],
            &CatalogPageArgs {
                limit: 12,
                cursor: Some("24".into()),
            },
        )
        .unwrap()
        .build()
        .unwrap();
        assert_eq!(history.method(), reqwest::Method::GET);
        assert_eq!(history.url().path(), "/control/api/v1/checkpoints/branches");
        assert_eq!(history.url().query(), Some("limit=12&cursor=24"));
    }

    fn experiment_request_fixture() -> Value {
        serde_json::json!({
            "experiment_id": "cli-study", "description": "retained input",
            "variants": [{
                "variant_id": "baseline", "brain_family": "mlp",
                "config_overrides": {"population_minimum": 2},
                "interventions": [{"tick": 1, "set": {"food_growth_rate": 0.02}}]
            }],
            "seeds": [7, 11], "ticks_per_run": 3, "max_concurrency": 1,
            "idempotency_key": "same-request"
        })
    }

    #[test]
    fn experiment_input_is_bounded_and_retains_interventions_and_retry_identity() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("request.json");
        let original = experiment_request_fixture();
        let mut bytes = serde_json::to_vec(&original)?;
        bytes.resize(MAX_EXPERIMENT_REQUEST_BYTES, b' ');
        fs::write(&path, &bytes)?;
        let request = read_experiment_request(&path, Some("same-request"))?;
        assert_eq!(serde_json::to_value(request)?, original);
        assert!(read_experiment_request(&path, Some("different-request")).is_err());
        bytes.push(b' ');
        fs::write(&path, &bytes)?;
        assert!(read_experiment_request(&path, None).is_err());
        fs::write(&path, b"{\"variants\":")?;
        assert!(read_experiment_request(&path, None).is_err());
        assert!(read_experiment_request(directory.path(), None).is_err());
        Ok(())
    }

    /// A wire peer records actual HTTP requests; it does not stand in for a successful owner.
    fn data_wire_peer(
        status: &'static str,
        body: Vec<u8>,
        length: Option<usize>,
    ) -> (String, std::thread::JoinHandle<Result<String>>) {
        data_wire_peer_with_headers(
            status,
            body,
            length,
            "Content-Type: application/json\r\n".into(),
        )
    }

    fn data_wire_peer_with_headers(
        status: &'static str,
        body: Vec<u8>,
        length: Option<usize>,
        headers: String,
    ) -> (String, std::thread::JoinHandle<Result<String>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("wire listener");
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || -> Result<String> {
            use std::io::BufRead;
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            stream.set_write_timeout(Some(Duration::from_secs(5)))?;
            let mut reader = io::BufReader::new(stream.try_clone()?);
            let mut request = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line)? == 0 {
                    bail!("client closed before HTTP request headers");
                }
                request.push_str(&line);
                if line == "\r\n" {
                    break;
                }
                if request.len() > MAX_DATA_ERROR_BYTES {
                    bail!("unexpected request header size");
                }
            }
            let request_size = request
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<u64>())
                })
                .transpose()?
                .unwrap_or(0);
            if request_size > MAX_EXPERIMENT_REQUEST_BYTES as u64 {
                bail!("unexpected request body size");
            }
            let mut payload = Vec::new();
            reader.take(request_size).read_to_end(&mut payload)?;
            request.push_str(std::str::from_utf8(&payload)?);
            let length_header = length.map_or(String::new(), |value| {
                format!("Content-Length: {value}\r\n")
            });
            write!(
                stream,
                "HTTP/1.1 {status}\r\n{headers}{length_header}Connection: close\r\n\r\n"
            )?;
            stream.write_all(&body)?;
            stream.flush()?;
            Ok(request)
        });
        (format!("http://{address}"), worker)
    }

    fn experiment_status_fixture(status: &str) -> Value {
        serde_json::json!({
            "schema_version": 1, "generation": 7, "plan_digest": "observed-plan",
            "experiment_id": "cli-study", "status": status, "total_runs": 2,
            "completed_runs": 0, "failed_runs": 0, "runs": [], "error_reason": null,
            "created_at_utc": "123", "updated_at_utc": "456"
        })
    }

    #[tokio::test]
    async fn experiment_retry_failed_http_preserves_full_width_generation() -> Result<()> {
        let client = Client::new();
        let expected = experiment_status_fixture("running");
        let bytes = serde_json::to_vec(&expected)?;
        let (base, worker) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
        let observed = experiment_request(
            &client,
            &base,
            ExperimentSubcommand::RetryFailed {
                id: "cli-study".into(),
                expected_generation: u64::MAX,
            },
            None,
        )
        .await?;
        assert_eq!(observed, expected);
        let request = worker.join().expect("wire peer joined")?;
        assert!(
            request.starts_with("POST /api/v1/experiments/cli-study/retry-failed HTTP/1.1\r\n")
        );
        assert!(request.ends_with("{\"expected_generation\":18446744073709551615}"));
        Ok(())
    }

    #[tokio::test]
    async fn experiment_http_preserves_observed_states_and_request_identity() -> Result<()> {
        let client = Client::new();
        for (command, method, path, state) in [
            (
                ExperimentSubcommand::Status {
                    id: "cli-study".into(),
                },
                "GET",
                "/api/v1/experiments/cli-study",
                "pending",
            ),
            (
                ExperimentSubcommand::Cancel {
                    id: "cli-study".into(),
                },
                "POST",
                "/api/v1/experiments/cli-study/cancel",
                "cancelling",
            ),
            (
                ExperimentSubcommand::Resume {
                    id: "cli-study".into(),
                },
                "POST",
                "/api/v1/experiments/cli-study/resume",
                "running",
            ),
        ] {
            let expected = experiment_status_fixture(state);
            let bytes = serde_json::to_vec(&expected)?;
            let (base, worker) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
            assert_eq!(
                experiment_request(&client, &base, command, None).await?,
                expected
            );
            let request = worker.join().expect("wire peer joined")?;
            assert!(
                request.starts_with(&format!("{method} {path} HTTP/1.1\r\n")),
                "{request}"
            );
        }
        let directory = tempdir()?;
        let file = directory.path().join("request.json");
        fs::write(&file, serde_json::to_vec(&experiment_request_fixture())?)?;
        let expected = experiment_status_fixture("pending");
        let bytes = serde_json::to_vec(&expected)?;
        let (base, worker) = data_wire_peer("201 Created", bytes.clone(), Some(bytes.len()));
        assert_eq!(
            experiment_request(
                &client,
                &base,
                ExperimentSubcommand::Create { file },
                Some("same-request")
            )
            .await?,
            expected
        );
        let request = worker.join().expect("wire peer joined")?;
        assert!(request.starts_with("POST /api/v1/experiments HTTP/1.1\r\n"));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("idempotency-key: same-request\r\n")
        );
        let body: Value = serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1)?;
        assert_eq!(body, experiment_request_fixture());
        Ok(())
    }

    #[tokio::test]
    async fn data_responses_bound_unframed_bytes_and_keep_server_refusals() -> Result<()> {
        let client = Client::new();
        for length in [None, Some(7)] {
            let (base, worker) = data_wire_peer("200 OK", b"1234567".to_vec(), length);
            let response = client.get(&base).send().await?;
            assert!(bounded_response_bytes(response, 3).await.is_err());
            worker.join().expect("wire peer joined")?;
        }
        let (base, worker) =
            data_wire_peer("409 Conflict", b"batch is still stopping".to_vec(), None);
        let error = experiment_request(
            &client,
            &base,
            ExperimentSubcommand::Resume {
                id: "cli-study".into(),
            },
            None,
        )
        .await
        .expect_err("HTTP conflict must not become a successful resume");
        assert!(error.to_string().contains("409 Conflict"));
        assert!(error.to_string().contains("batch is still stopping"));
        worker.join().expect("wire peer joined")?;
        Ok(())
    }

    struct LiveDataServer {
        host: Option<scriptbots_app::host_thread::HostThread>,
        runtime: Option<scriptbots_app::ControlRuntime>,
        handle: Option<scriptbots_app::ControlHandle>,
        submit: Option<scriptbots_app::CommandSubmit>,
        base_url: String,
    }

    impl LiveDataServer {
        fn start(artifacts: &Path) -> Result<Self> {
            use scriptbots_app::{
                BrainPreset, ControlServerConfig, ControlServerReservation, McpTransportConfig,
            };
            use scriptbots_core::{AgentData, NullPersistence, ScriptBotsConfig, WorldState};
            use scriptbots_runtime::{
                HostCoreOptions, HostSessionId, PlaybackSnapshot, VolatileJournal,
                channel::ChannelHostOptions,
            };
            let (mut world, persistence) = WorldState::with_persistence(
                ScriptBotsConfig {
                    rng_seed: Some(42),
                    world_width: 40,
                    world_height: 40,
                    food_cell_size: 10,
                    population_minimum: 0,
                    population_spawn_interval: 0,
                    ..ScriptBotsConfig::default()
                },
                Box::new(NullPersistence),
            )?;
            let brains = scriptbots_app::brains::install_brains(&mut world, BrainPreset::Mlp)?;
            for _ in 0..2 {
                let id = world.try_spawn_agent(AgentData::default())?;
                assert!(world.bind_agent_brain(id, brains.population()[0])?);
            }
            let host = scriptbots_app::host_thread::HostThread::spawn(
                HostSessionId::new(901),
                world,
                persistence,
                Box::new(VolatileJournal::default()),
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
                ChannelHostOptions::default(),
            )?;
            let reservation = ControlServerReservation::prepare(ControlServerConfig {
                rest_address: "127.0.0.1:0".parse()?,
                mcp_transport: McpTransportConfig::Disabled,
                ..ControlServerConfig::default()
            })?;
            let base_url = format!(
                "http://{}",
                reservation.rest_address().expect("reserved REST listener")
            );
            let (runtime, submit) = reservation.launch(host.port(), false)?;
            let handle = runtime
                .control_handle()
                .expect("actual control handle")
                .with_artifacts_dir(artifacts.to_path_buf())?;
            Ok(Self {
                host: Some(host),
                runtime: Some(runtime),
                handle: Some(handle),
                submit: Some(submit),
                base_url,
            })
        }

        fn stop(&mut self) -> Result<()> {
            drop(self.submit.take());
            drop(self.handle.take());
            let server = self
                .runtime
                .take()
                .map(scriptbots_app::ControlRuntime::shutdown)
                .transpose();
            let owner = self
                .host
                .take()
                .map(scriptbots_app::host_thread::HostThread::join)
                .transpose();
            server?;
            owner?;
            Ok(())
        }
    }

    impl Drop for LiveDataServer {
        fn drop(&mut self) {
            if let Err(error) = self.stop() {
                eprintln!("live CLI test cleanup failed: {error:#}");
            }
        }
    }

    #[tokio::test]
    async fn experiment_cli_drives_real_host_backed_rest_and_verified_comparison() -> Result<()> {
        let root = tempdir()?;
        let mut server = LiveDataServer::start(&root.path().join("artifacts"))?;
        let before = server
            .host
            .as_ref()
            .unwrap()
            .port()
            .scientific_digest_v1()?;
        let file = root.path().join("study.json");
        let variants = ["baseline", "challenger"].into_iter().map(|id| serde_json::json!({
            "variant_id": id, "brain_family": "mlp",
            "config_overrides": {"world_width": 40, "world_height": 40, "food_cell_size": 10,
                    "population_minimum": 2, "population_spawn_interval": 0,
                    "food_growth_rate": if id == "baseline" { 0.0 } else { 0.01 }}
        })).collect::<Vec<_>>();
        fs::write(
            &file,
            serde_json::to_vec(&serde_json::json!({
                "experiment_id": "cli-study", "variants": variants, "seeds": [7, 11],
                "ticks_per_run": 2, "max_concurrency": 1
            }))?,
        )?;
        let client = Client::new();
        let created = experiment_request(
            &client,
            &server.base_url,
            ExperimentSubcommand::Create { file: file.clone() },
            Some("cli-retry"),
        )
        .await?;
        assert_eq!(created["experiment_id"], "cli-study");
        assert_eq!(created["total_runs"], 4);
        let retried = experiment_request(
            &client,
            &server.base_url,
            ExperimentSubcommand::Create { file },
            Some("cli-retry"),
        )
        .await?;
        assert_eq!(retried["experiment_id"], created["experiment_id"]);
        assert_eq!(retried["plan_digest"], created["plan_digest"]);
        let deadline = Instant::now() + Duration::from_secs(60);
        let completed = loop {
            let current = experiment_request(
                &client,
                &server.base_url,
                ExperimentSubcommand::Status {
                    id: "cli-study".into(),
                },
                None,
            )
            .await?;
            assert_ne!(current["status"], "failed", "{current}");
            if current["status"] == "completed" {
                break current;
            }
            assert!(
                Instant::now() < deadline,
                "actual experiment did not complete: {current}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!(completed["completed_runs"], 4);
        assert!(
            completed["runs"]
                .as_array()
                .unwrap()
                .iter()
                .all(|run| run["final_digest"].is_string())
        );
        let listed = experiment_request(
            &client,
            &server.base_url,
            ExperimentSubcommand::List {
                page: CatalogPageArgs {
                    limit: 1,
                    cursor: None,
                },
            },
            None,
        )
        .await?;
        assert_eq!(listed["total"], 1);
        assert_eq!(listed["items"][0]["experiment_id"], "cli-study");
        let comparison = experiment_request(
            &client,
            &server.base_url,
            ExperimentSubcommand::Compare {
                id: "cli-study".into(),
                baseline: "baseline".into(),
                challenger: "challenger".into(),
                metric: "alive_agents".into(),
            },
            None,
        )
        .await?;
        assert_eq!(comparison["matched_seeds"], serde_json::json!([7, 11]));
        assert_eq!(comparison["endpoint_tick"], 2);
        assert_eq!(comparison["mean_difference"], 0.0);
        assert_eq!(comparison["plan_digest"], completed["plan_digest"]);
        assert_eq!(comparison["descriptive_only"], false);
        let family = experiment_request(
            &client,
            &server.base_url,
            ExperimentSubcommand::CompareFamily {
                id: "cli-study".into(),
                baseline: "baseline".into(),
                challengers: vec!["challenger".into()],
                metrics: vec!["total_food".into(), "alive_agents".into()],
            },
            None,
        )
        .await?;
        assert_eq!(family["schema_version"], 1);
        assert_eq!(
            family["challenger_variants"],
            serde_json::json!(["challenger"])
        );
        assert_eq!(
            family["metrics"],
            serde_json::json!(["total_food", "alive_agents"])
        );
        assert_eq!(family["matched_seeds"], serde_json::json!([7, 11]));
        assert_eq!(family["endpoint_tick"], 2);
        assert_eq!(family["plan_digest"], completed["plan_digest"]);
        assert_eq!(family["status_generation"], completed["generation"]);
        assert_eq!(family["params"]["correction"], "benjamini_hochberg");
        assert_eq!(family["comparisons"].as_array().unwrap().len(), 2);
        assert_eq!(family["comparisons"][0]["metric"], "total_food");
        assert_eq!(family["comparisons"][1]["metric"], "alive_agents");
        assert_completed_run_download(&client, &server, root.path(), &completed).await?;
        assert!(
            experiment_request(
                &client,
                &server.base_url,
                ExperimentSubcommand::Resume {
                    id: "cli-study".into()
                },
                None
            )
            .await
            .is_err(),
            "a completed batch must not restart"
        );
        assert_eq!(
            server
                .host
                .as_ref()
                .unwrap()
                .port()
                .scientific_digest_v1()?,
            before
        );
        server.stop()?;
        Ok(())
    }

    async fn assert_completed_run_download(
        client: &Client,
        server: &LiveDataServer,
        root: &Path,
        completed: &Value,
    ) -> Result<()> {
        let run_id = completed["runs"][0]["run_id"].as_str().unwrap();
        let inventory: ExperimentRunArtifactsDto = serde_json::from_value(
            experiment_request(
                client,
                &server.base_url,
                ExperimentSubcommand::RunArtifacts {
                    id: "cli-study".into(),
                    run_id: run_id.into(),
                },
                None,
            )
            .await?,
        )?;
        assert_eq!(
            inventory.plan_digest,
            completed["plan_digest"].as_str().unwrap()
        );
        let out = root.join("portable/run");
        let command = || ExperimentSubcommand::DownloadRun {
            id: "cli-study".into(),
            run_id: run_id.into(),
            out: out.clone(),
        };
        let receipt = experiment_request(client, &server.base_url, command(), None).await?;
        assert_eq!(receipt["run_id"], run_id);
        assert_eq!(
            receipt["final_digest"],
            completed["runs"][0]["final_digest"]
        );
        assert_eq!(receipt["verified_tick"], 2);
        assert_eq!(receipt["files"], inventory.artifacts.len());
        assert_eq!(receipt["total_bytes"], inventory.total_bytes);
        let paths = validate_run_artifacts(&inventory, "cli-study", run_id)?;
        let mut files = Vec::new();
        for (metadata, relative) in inventory.artifacts.iter().zip(paths) {
            let bytes = fs::read(out.join(&relative))?;
            assert_eq!(
                bytes,
                fs::read(
                    server
                        .handle
                        .as_ref()
                        .unwrap()
                        .artifacts_dir()
                        .join(&metadata.relative_path)
                )?
            );
            files.push((relative, bytes));
        }
        verify_downloaded_run_index(&inventory, &files)?;
        assert!(
            experiment_request(client, &server.base_url, command(), None)
                .await
                .is_err()
        );
        for (relative, bytes) in &files {
            assert_eq!(
                &fs::read(out.join(relative))?,
                bytes,
                "repeat download must preserve files"
            );
        }
        // Full byte integrity alone cannot authorize a different scientific run.
        let mut wrong_source = inventory.clone();
        wrong_source.run.seed = wrong_source.run.seed.wrapping_add(1);
        assert!(verify_downloaded_run_index(&wrong_source, &files).is_err());
        let manifest_index = files
            .iter()
            .position(|(path, _)| path == "bundle_manifest.json")
            .unwrap();
        let original_manifest = files[manifest_index].1.clone();
        let mut manifest: RunBundleV1 = serde_json::from_slice(&original_manifest)?;
        manifest.artifacts.remove(0);
        files[manifest_index].1 = serde_json::to_vec(&manifest)?;
        assert!(
            verify_downloaded_run_index(&inventory, &files).is_err(),
            "omitted manifest entries must not become partial bundles"
        );
        files[manifest_index].1 = original_manifest;
        let selected = &inventory.artifacts[0];
        let damaged = server
            .handle
            .as_ref()
            .unwrap()
            .artifacts_dir()
            .join(&selected.relative_path);
        fs::write(&damaged, b"corrupt retained artifact")?;
        let rejected = root.join("refused/bundle");
        assert!(
            experiment_request(
                client,
                &server.base_url,
                ExperimentSubcommand::DownloadRun {
                    id: "cli-study".into(),
                    run_id: run_id.into(),
                    out: rejected.clone(),
                },
                None
            )
            .await
            .is_err()
        );
        assert!(!rejected.exists());
        assert!(!rejected.parent().unwrap().exists());
        // Completed companion results remain independently downloadable.
        let peer_id = completed["runs"][1]["run_id"].as_str().unwrap();
        let peer = experiment_request(
            client,
            &server.base_url,
            ExperimentSubcommand::DownloadRun {
                id: "cli-study".into(),
                run_id: peer_id.into(),
                out: root.join("portable/peer"),
            },
            None,
        )
        .await?;
        assert_eq!(peer["final_digest"], completed["runs"][1]["final_digest"]);
        Ok(())
    }

    #[test]
    fn checkpoint_and_artifact_cli_require_explicit_outputs_and_bounded_pages() {
        assert!(Cli::try_parse_from(["control", "schema"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "control",
                "checkpoint",
                "create",
                "--description",
                "before treatment"
            ])
            .is_ok()
        );
        for collection in ["checkpoint", "artifact"] {
            assert!(Cli::try_parse_from(["control", collection, "status", "saved-1"]).is_ok());
            assert!(
                Cli::try_parse_from([
                    "control",
                    collection,
                    "download",
                    "saved-1",
                    "--out",
                    "saved.bin"
                ])
                .is_ok()
            );
            assert!(Cli::try_parse_from(["control", collection, "download", "saved-1"]).is_err());
            assert!(
                Cli::try_parse_from([
                    "control", collection, "list", "--limit", "100", "--cursor", "20"
                ])
                .is_ok()
            );
            for limit in ["0", "101"] {
                assert!(
                    Cli::try_parse_from(["control", collection, "list", "--limit", limit]).is_err()
                );
            }
        }
    }

    fn artifact_metadata_fixture() -> ArtifactMetadataDto {
        // Independent published hash vectors for the three-byte input "abc".
        ArtifactMetadataDto {
            artifact_id: "artifact-1".into(),
            filename: "../remote-name-is-not-a-local-path".into(),
            content_type: "application/octet-stream".into(),
            byte_size: 3,
            checksum_blake3: "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
                .into(),
            checksum_sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                .into(),
            created_at_utc: "123".into(),
            relative_path: "../remote-path-is-not-a-local-path".into(),
        }
    }

    fn run_artifact_metadata_fixture(relative: &str) -> ArtifactMetadataDto {
        let mut metadata = artifact_metadata_fixture();
        metadata.relative_path = format!("experiments/study/study-baseline-seed7/{relative}");
        metadata.artifact_id = format!(
            "experiment-{}",
            compute_blake3(metadata.relative_path.as_bytes())
        );
        metadata.filename = relative.rsplit('/').next().unwrap().into();
        metadata
    }

    fn run_artifacts_fixture() -> ExperimentRunArtifactsDto {
        use scriptbots_app::{
            control::ExperimentRunRecordDto,
            experiment_runner::{CheckpointProgressUnavailable, ExperimentCheckpointProgress},
        };
        let artifacts = [
            "bundle_manifest.json",
            "exports/summary.csv",
            "evidence/run.json",
            "checkpoints/final.checkpoint",
        ]
        .map(run_artifact_metadata_fixture)
        .to_vec();
        ExperimentRunArtifactsDto {
            experiment_id: "study".into(),
            plan_digest: "a".repeat(64),
            status_generation: 7,
            run: ExperimentRunRecordDto {
                run_id: "study-baseline-seed7".into(),
                variant_id: "baseline".into(),
                brain_family: "mlp".into(),
                seed: 7,
                state: "completed".into(),
                total_ticks: 2,
                target_ticks: 2,
                checkpoint_progress: ExperimentCheckpointProgress::Unavailable {
                    reason: CheckpointProgressUnavailable::NoCommittedCheckpoint,
                },
                final_digest: Some("b".repeat(16)),
                bundle_path: Some("remote-only".into()),
                error_reason: None,
            },
            total_bytes: 12,
            artifacts,
        }
    }

    #[test]
    fn run_inventory_refuses_wrong_sources_aliases_collisions_and_resource_overruns() -> Result<()>
    {
        let inventory = run_artifacts_fixture();
        let run_id = inventory.run.run_id.as_str();
        assert_eq!(MAX_EXPERIMENT_RUN_ARTIFACTS, 33);
        assert_eq!(MAX_EXPERIMENT_RUN_ARTIFACT_BYTES, 16 * 1024 * 1024);
        assert_eq!(MAX_EXPERIMENT_RUN_TOTAL_ARTIFACT_BYTES, 48 * 1024 * 1024);
        assert_eq!(
            validate_run_artifacts(&inventory, "study", run_id)?.len(),
            4
        );
        for path in [
            "../escape",
            "/absolute",
            "a//b",
            "a/./b",
            "a\\b",
            "C:drive",
            "a/../b",
            "a./b",
            "a/summary.csv.",
            "CON",
            "prn.json",
            "aux/file",
            "NUL",
            "COM1.txt",
            "lpt9/file",
        ] {
            let mut changed = inventory.clone();
            changed.artifacts[1] = run_artifact_metadata_fixture(path);
            assert!(
                validate_run_artifacts(&changed, "study", run_id).is_err(),
                "{path}"
            );
        }
        for failure in [
            "duplicate",
            "case duplicate",
            "prefix",
            "parent",
            "case parent",
            "missing manifest",
            "missing summary",
            "missing evidence",
            "missing cut",
            "filename",
            "artifact ID",
            "file bytes",
            "total",
            "count",
            "state",
            "tick",
            "zero tick",
            "seed",
            "plan",
            "digest",
            "wide digest",
            "short digest",
            "uppercase digest",
        ] {
            let mut changed = inventory.clone();
            match failure {
                "duplicate" => changed.artifacts[1] = changed.artifacts[0].clone(),
                "case duplicate" => {
                    changed
                        .artifacts
                        .push(run_artifact_metadata_fixture("EXPORTS/SUMMARY.CSV"));
                    changed.total_bytes += 3;
                }
                "prefix" => changed.artifacts[1] = run_artifact_metadata_fixture("evidence"),
                "parent" => changed.artifacts[2] = run_artifact_metadata_fixture("exports"),
                "case parent" => changed.artifacts[2] = run_artifact_metadata_fixture("EXPORTS"),
                "missing manifest" => {
                    changed.artifacts[0] = run_artifact_metadata_fixture("other.json")
                }
                "missing summary" => {
                    changed.artifacts[1] = run_artifact_metadata_fixture("other.csv")
                }
                "missing evidence" => {
                    changed.artifacts[2] = run_artifact_metadata_fixture("other.json")
                }
                "missing cut" => {
                    changed.artifacts[3] = run_artifact_metadata_fixture("other.checkpoint")
                }
                "filename" => changed.artifacts[1].filename = "mismatch".into(),
                "artifact ID" => changed.artifacts[1].artifact_id = "artifact-elsewhere".into(),
                "file bytes" => {
                    changed.artifacts[0].byte_size = MAX_EXPERIMENT_RUN_ARTIFACT_BYTES + 1
                }
                "total" => changed.total_bytes += 1,
                "count" => changed.artifacts.resize(
                    MAX_EXPERIMENT_RUN_ARTIFACTS + 1,
                    inventory.artifacts[0].clone(),
                ),
                "state" => changed.run.state = "failed".into(),
                "tick" => changed.run.target_ticks += 1,
                "zero tick" => {
                    changed.run.target_ticks = 0;
                    changed.run.total_ticks = 0;
                }
                "seed" => changed.run.seed += 1,
                "plan" => changed.plan_digest = "not-a-digest".into(),
                "digest" => changed.run.final_digest = None,
                "wide digest" => changed.run.final_digest = Some("b".repeat(64)),
                "short digest" => changed.run.final_digest = Some("b".repeat(15)),
                "uppercase digest" => changed.run.final_digest = Some("B".repeat(16)),
                _ => unreachable!(),
            }
            let error = validate_run_artifacts(&changed, "study", run_id).unwrap_err();
            if matches!(
                failure,
                "duplicate" | "case duplicate" | "prefix" | "parent" | "case parent"
            ) {
                assert!(
                    error.to_string().contains("conflicting portable path"),
                    "{failure}: {error:#}"
                );
            }
        }
        assert!(validate_run_artifacts(&inventory, "other", run_id).is_err());
        assert!(validate_run_artifacts(&inventory, "study", "other").is_err());
        let mut oversized = inventory.clone();
        for artifact in &mut oversized.artifacts {
            artifact.byte_size = MAX_EXPERIMENT_RUN_ARTIFACT_BYTES;
        }
        oversized.total_bytes = 4 * MAX_EXPERIMENT_RUN_ARTIFACT_BYTES;
        assert!(validate_run_artifacts(&oversized, "study", run_id).is_err());
        for artifact in &mut oversized.artifacts {
            artifact.byte_size = 11 * 1024 * 1024;
        }
        oversized.total_bytes = 44 * 1024 * 1024;
        assert!(
            validate_run_artifacts(&oversized, "study", run_id)
                .unwrap_err()
                .to_string()
                .contains("indexed-artifact")
        );
        for (artifact, mebibytes) in oversized.artifacts.iter_mut().zip([16, 16, 8, 8]) {
            artifact.byte_size = mebibytes * 1024 * 1024;
        }
        oversized.total_bytes = 48 * 1024 * 1024;
        assert!(validate_run_artifacts(&oversized, "study", run_id).is_ok());
        Ok(())
    }

    fn run_download_wire_peer(
        replies: Vec<(Vec<u8>, String)>,
    ) -> Result<(String, std::thread::JoinHandle<Result<Vec<String>>>)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let worker = std::thread::spawn(move || -> Result<Vec<String>> {
            use std::io::BufRead;
            let mut requests = Vec::new();
            for (body, headers) in replies {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error)
                            if error.kind() == io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => return Err(error.into()),
                    }
                };
                stream.set_read_timeout(Some(Duration::from_secs(5)))?;
                stream.set_write_timeout(Some(Duration::from_secs(5)))?;
                let mut reader = io::BufReader::new(stream.try_clone()?);
                let mut request = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line)? == 0 || request.len() > MAX_DATA_ERROR_BYTES {
                        bail!("incomplete or excessive run-download request headers");
                    }
                    request.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                assert!(request.starts_with("GET "));
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )?;
                stream.write_all(&body)?;
                stream.flush()?;
                requests.push(request);
            }
            Ok(requests)
        });
        Ok((format!("http://{address}"), worker))
    }

    #[tokio::test]
    async fn run_download_transport_refuses_changed_metadata_and_corruption_before_creating_output()
    -> Result<()> {
        let client = Client::new();
        let root = tempdir()?;
        let inventory = run_artifacts_fixture();
        let run_id = inventory.run.run_id.as_str();
        for failure in ["metadata", "payload"] {
            let mut metadata = inventory.artifacts[0].clone();
            if failure == "metadata" {
                metadata.created_at_utc = "changed-after-inventory".into();
            }
            let json_headers = "Content-Type: application/json\r\n".to_owned();
            let mut replies = vec![
                (serde_json::to_vec(&inventory)?, json_headers.clone()),
                (serde_json::to_vec(&metadata)?, json_headers),
            ];
            if failure == "payload" {
                replies.push((b"abd".to_vec(), format!(
                    "Content-Type: {}\r\nX-Scriptbots-Checksum-Blake3: {}\r\nX-Scriptbots-Checksum-Sha256: {}\r\n",
                    metadata.content_type, metadata.checksum_blake3, metadata.checksum_sha256,
                )));
            }
            let (base, peer) = run_download_wire_peer(replies)?;
            let out = root.path().join(failure).join("bundle");
            let error = download_experiment_run(&client, &base, "study", run_id, &out)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains(if failure == "metadata" {
                    "metadata changed"
                } else {
                    "checksum mismatch"
                }),
                "{error:#}"
            );
            assert!(!out.exists());
            assert!(!out.parent().unwrap().exists());
            let requests = peer.join().unwrap()?;
            assert!(requests[0].starts_with(&format!(
                "GET /api/v1/experiments/study/runs/{run_id}/artifacts "
            )));
            assert_eq!(requests.len(), if failure == "metadata" { 2 } else { 3 });
        }
        let (base, peer) = data_wire_peer(
            "200 OK",
            Vec::new(),
            Some(MAX_EXPERIMENT_RUN_ARTIFACTS_RESPONSE_BYTES + 1),
        );
        let out = root.path().join("oversized/bundle");
        assert!(
            download_experiment_run(&client, &base, "study", run_id, &out)
                .await
                .is_err()
        );
        peer.join().unwrap()?;
        assert!(!out.parent().unwrap().exists());
        Ok(())
    }

    #[test]
    fn artifact_verification_rejects_size_and_independent_checksum_failures() -> Result<()> {
        let metadata = artifact_metadata_fixture();
        assert_eq!(artifact_download_size(&metadata)?, 3);
        verify_artifact_payload(&metadata, b"abc")?;
        assert!(verify_artifact_payload(&metadata, b"ab").is_err());
        assert!(verify_artifact_payload(&metadata, b"abd").is_err());
        let mut sha_mismatch = metadata.clone();
        sha_mismatch.checksum_sha256 = "0".repeat(64);
        assert!(
            verify_artifact_payload(&sha_mismatch, b"abc")
                .unwrap_err()
                .to_string()
                .contains("SHA-256")
        );
        let mut invalid = metadata.clone();
        invalid.byte_size = MAX_ARTIFACT_DOWNLOAD_BYTES as u64 + 1;
        assert!(artifact_download_size(&invalid).is_err());
        invalid = metadata;
        invalid.checksum_blake3 = "not-a-checksum".into();
        assert!(artifact_download_size(&invalid).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn artifact_download_headers_bind_saved_content_type_length_and_both_hashes() -> Result<()>
    {
        let metadata = artifact_metadata_fixture();
        let client = Client::new();
        for failure in [
            None,
            Some("sha256"),
            Some("blake3"),
            Some("type"),
            Some("length"),
        ] {
            let headers = format!(
                "Content-Type: {}\r\nX-Scriptbots-Checksum-Blake3: {}\r\nX-Scriptbots-Checksum-Sha256: {}\r\n",
                if failure == Some("type") {
                    "text/plain"
                } else {
                    &metadata.content_type
                },
                if failure == Some("blake3") {
                    "bad"
                } else {
                    &metadata.checksum_blake3
                },
                if failure == Some("sha256") {
                    "bad"
                } else {
                    &metadata.checksum_sha256
                },
            );
            let length = Some(if failure == Some("length") { 4 } else { 3 });
            let (base, worker) =
                data_wire_peer_with_headers("200 OK", b"abc".to_vec(), length, headers);
            let response = client.get(base).send().await?;
            assert_eq!(
                verify_artifact_headers(&response, &metadata).is_ok(),
                failure.is_none(),
                "{failure:?}"
            );
            worker.join().expect("wire peer joined")?;
        }
        Ok(())
    }

    #[test]
    fn verified_download_never_overwrites_files_or_symlinks_even_after_preflight() -> Result<()> {
        let directory = tempdir()?;
        let output = directory.path().join("nested/checkpoint.bin");
        ensure_new_download_destination(&output)?;
        save_verified_download(&output, b"verified")?;
        assert!(ensure_new_download_destination(&output).is_err());
        assert!(save_verified_download(&output, b"replacement").is_err());
        assert_eq!(fs::read(&output)?, b"verified");
        let raced = directory.path().join("appeared-after-preflight.bin");
        ensure_new_download_destination(&raced)?;
        fs::write(&raced, b"user data")?;
        assert!(save_verified_download(&raced, b"replacement").is_err());
        assert_eq!(fs::read(&raced)?, b"user data");
        #[cfg(unix)]
        {
            let target = directory.path().join("absent-target");
            let link = directory.path().join("dangling-link");
            std::os::unix::fs::symlink(&target, &link)?;
            assert!(ensure_new_download_destination(&link).is_err());
            assert!(save_verified_download(&link, b"replacement").is_err());
            assert!(!target.exists());
        }
        Ok(())
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "one actual saved cut drives the CLI lifecycle and verified report download"
    )]
    async fn checkpoint_branch_cli_runs_an_isolated_future_and_downloads_its_report() -> Result<()>
    {
        use scriptbots_app::branch_study::{BranchStudyReport, BranchStudySource};
        let root = tempdir()?;
        let mut server = LiveDataServer::start(&root.path().join("artifacts"))?;
        let before = server
            .host
            .as_ref()
            .unwrap()
            .port()
            .scientific_digest_v1()?;
        let client = Client::new();
        let saved = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Create {
                description: Some("branch source".into()),
            },
            Some("cli-branch-source"),
        )
        .await?;
        let checkpoint: CheckpointMetadataDto = serde_json::from_value(saved)?;
        let path = root.path().join("branch.json");
        fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "checkpoint_id": checkpoint.checkpoint_id,
                "branch_name": "food-treatment", "ticks": 2,
                "intervention": {"type": "ConfigPatch", "params": {"food_growth_rate": 0.0}},
                "intervention_delay_ticks": 1,
                "idempotency_key": "cli-branch-retry"
            }))?,
        )?;
        let created: CheckpointBranchStatusDto = serde_json::from_value(
            checkpoint_request(
                &client,
                &server.base_url,
                CheckpointSubcommand::Branch {
                    sub: CheckpointBranchSubcommand::Create { file: path.clone() },
                },
                Some("cli-branch-retry"),
            )
            .await?,
        )?;
        assert_eq!(created.checkpoint_id, checkpoint.checkpoint_id);
        assert_eq!(created.source_tick, checkpoint.tick);
        assert_eq!(created.target_tick, checkpoint.tick + 2);
        assert_eq!(created.world_digest_v1, before.overall);
        assert!(matches!(created.status.as_str(), "running" | "completed"));
        if created.status == "running" {
            assert!(created.artifact_id.is_none());
        }
        let retry = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::Create { file: path },
            },
            Some("cli-branch-retry"),
        )
        .await?;
        assert_eq!(retry["branch_id"], created.branch_id);
        let deadline = Instant::now() + Duration::from_secs(30);
        let completed = loop {
            let observed: CheckpointBranchStatusDto = serde_json::from_value(
                checkpoint_request(
                    &client,
                    &server.base_url,
                    CheckpointSubcommand::Branch {
                        sub: CheckpointBranchSubcommand::Status {
                            id: created.branch_id.clone(),
                        },
                    },
                    None,
                )
                .await?,
            )?;
            if observed.status == "completed" {
                break observed;
            }
            assert_eq!(observed.status, "running", "{observed:?}");
            assert!(Instant::now() < deadline, "{observed:?}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        };
        let output = root.path().join("download/report.json");
        let artifact_id = completed
            .artifact_id
            .clone()
            .expect("completed report artifact");
        let receipt = artifact_request(
            &client,
            &server.base_url,
            ArtifactSubcommand::Download {
                id: artifact_id.clone(),
                out: output.clone(),
            },
        )
        .await?;
        assert_eq!(receipt["artifact_id"], artifact_id);
        let report: BranchStudyReport = serde_json::from_slice(&fs::read(output)?)?;
        assert!(matches!(
            report.source,
            BranchStudySource::SavedCheckpoint { .. }
        ));
        assert_eq!(report.pre_intervention_digest, before.overall);
        assert!(report.pre_intervention_digest_verified_for_all_branches);
        assert_eq!(report.checkpoint_tick, checkpoint.tick);
        assert_eq!(report.horizon_ticks, 2);
        assert_eq!(report.branch_reports.len(), 2);
        let treatment = report
            .branch_reports
            .iter()
            .find(|branch| branch.branch_id == "treatment")
            .unwrap();
        assert_eq!(treatment.command_applied_tick, Some(checkpoint.tick + 1));
        assert_eq!(
            treatment.first_divergence.as_ref().unwrap().tick,
            checkpoint.tick + 2
        );
        for branch in &report.branch_reports {
            assert_eq!(branch.terminal_sample.tick, completed.target_tick);
            assert!(branch.bundle_verified);
        }
        let cancelled = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::Cancel {
                    id: created.branch_id.clone(),
                },
            },
            None,
        )
        .await?;
        assert_eq!(cancelled["status"], "completed");
        assert_eq!(
            server
                .host
                .as_ref()
                .unwrap()
                .port()
                .scientific_digest_v1()?,
            before
        );
        server.stop()?;
        let mut restarted = LiveDataServer::start(&root.path().join("artifacts"))?;
        let before_history = restarted
            .host
            .as_ref()
            .unwrap()
            .port()
            .scientific_digest_v1()?;
        let recovered: PaginatedCheckpointBranchesResponse = serde_json::from_value(
            checkpoint_request(
                &client,
                &restarted.base_url,
                CheckpointSubcommand::Branch {
                    sub: CheckpointBranchSubcommand::List {
                        page: CatalogPageArgs {
                            limit: 1,
                            cursor: None,
                        },
                    },
                },
                None,
            )
            .await?,
        )?;
        assert_eq!(recovered.total, 1);
        assert_eq!(recovered.limit, 1);
        assert_eq!(recovered.items, vec![completed.clone()]);
        assert!(!recovered.has_more);
        assert!(recovered.next_cursor.is_none());
        let empty = checkpoint_request(
            &client,
            &restarted.base_url,
            CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::List {
                    page: CatalogPageArgs {
                        limit: 1,
                        cursor: Some("1".into()),
                    },
                },
            },
            None,
        )
        .await?;
        assert_eq!(empty["total"], 1);
        assert_eq!(empty["offset"], 1);
        assert_eq!(empty["items"], serde_json::json!([]));
        assert_eq!(empty["has_more"], false);
        let observed = checkpoint_request(
            &client,
            &restarted.base_url,
            CheckpointSubcommand::Branch {
                sub: CheckpointBranchSubcommand::Status {
                    id: created.branch_id,
                },
            },
            None,
        )
        .await?;
        assert_eq!(observed, serde_json::to_value(&completed)?);
        assert_eq!(
            restarted
                .host
                .as_ref()
                .unwrap()
                .port()
                .scientific_digest_v1()?,
            before_history
        );
        restarted.stop()?;
        Ok(())
    }

    #[tokio::test]
    async fn checkpoint_cli_captures_downloads_and_decodes_an_actual_owner_boundary() -> Result<()>
    {
        use scriptbots_core::WorldCheckpointV1;
        let root = tempdir()?;
        let mut server = LiveDataServer::start(&root.path().join("artifacts"))?;
        let before = server
            .host
            .as_ref()
            .unwrap()
            .port()
            .scientific_digest_v1()?;
        let client = Client::new();
        let created = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Create {
                description: Some("before treatment".into()),
            },
            Some("save-once"),
        )
        .await?;
        let checkpoint: CheckpointMetadataDto = serde_json::from_value(created.clone())?;
        assert_eq!(checkpoint.tick, 0);
        assert_eq!(checkpoint.agent_count, 2);
        assert_eq!(checkpoint.world_digest_v1, before.overall);
        let retried = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Create {
                description: Some("before treatment".into()),
            },
            Some("save-once"),
        )
        .await?;
        assert_eq!(retried, created);
        let id = checkpoint.checkpoint_id;
        let status = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Status { id: id.clone() },
            None,
        )
        .await?;
        assert_eq!(status, created);
        let page = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::List {
                page: CatalogPageArgs {
                    limit: 1,
                    cursor: None,
                },
            },
            None,
        )
        .await?;
        assert_eq!(page["total"], 1);
        assert_eq!(page["items"][0], created);
        assert!(page["retention"].is_object());
        let artifacts = artifact_request(
            &client,
            &server.base_url,
            ArtifactSubcommand::List {
                page: CatalogPageArgs {
                    limit: 1,
                    cursor: None,
                },
            },
        )
        .await?;
        assert_eq!(artifacts["total"], 1);
        assert_eq!(artifacts["items"][0]["artifact_id"], id);
        let metadata = artifact_request(
            &client,
            &server.base_url,
            ArtifactSubcommand::Status { id: id.clone() },
        )
        .await?;
        let metadata: ArtifactMetadataDto = serde_json::from_value(metadata)?;
        let output = root.path().join("downloads/owner.checkpoint");
        let receipt = checkpoint_request(
            &client,
            &server.base_url,
            CheckpointSubcommand::Download {
                id: id.clone(),
                out: output.clone(),
            },
            None,
        )
        .await?;
        assert_eq!(receipt["artifact_id"], id);
        assert_eq!(receipt["checksum_blake3"], created["checksum_blake3"]);
        assert_eq!(receipt["checksum_sha256"], created["checksum_sha256"]);
        let bytes = fs::read(&output)?;
        let decoded = WorldCheckpointV1::decode(&bytes)?;
        assert_eq!(decoded.tick().0, 0);
        assert_eq!(decoded.agent_count(), 2);
        assert_eq!(decoded.source_digest(), &before);
        let copy = root.path().join("downloads/artifact-copy.bin");
        artifact_request(
            &client,
            &server.base_url,
            ArtifactSubcommand::Download {
                id: id.clone(),
                out: copy.clone(),
            },
        )
        .await?;
        assert_eq!(fs::read(copy)?, bytes);
        assert!(
            checkpoint_request(
                &client,
                &server.base_url,
                CheckpointSubcommand::Download {
                    id: id.clone(),
                    out: output.clone()
                },
                None
            )
            .await
            .is_err()
        );
        assert_eq!(fs::read(&output)?, bytes);
        let schema: ApiSchemaDto =
            data_response(client.get(data_api_url(&server.base_url, &["schema"])?)).await?;
        assert!(
            schema
                .routes
                .contains(&"/api/v1/artifacts/{artifact_id}/download".into())
        );
        assert!(schema.schemas.contains(&"CheckpointMetadataDto".into()));
        let artifact_file = server
            .handle
            .as_ref()
            .unwrap()
            .artifacts_dir()
            .join(metadata.relative_path);
        let mut corrupted = bytes.clone();
        corrupted[0] ^= 1;
        fs::write(artifact_file, corrupted)?;
        let rejected = root.path().join("rejected/download.bin");
        assert!(
            artifact_request(
                &client,
                &server.base_url,
                ArtifactSubcommand::Download {
                    id,
                    out: rejected.clone()
                }
            )
            .await
            .is_err()
        );
        assert!(!rejected.exists());
        assert!(!rejected.parent().unwrap().exists());
        assert_eq!(
            server
                .host
                .as_ref()
                .unwrap()
                .port()
                .scientific_digest_v1()?,
            before
        );
        server.stop()?;
        Ok(())
    }

    #[test]
    fn screenshot_accepts_ansi_and_rejects_conflicting_png() {
        let parsed = Cli::try_parse_from(["control", "screenshot", "--out", "frame.ans", "--ansi"])
            .expect("ANSI screenshot command");
        assert!(matches!(
            parsed.command,
            Command::Screenshot {
                ansi: true,
                png: false,
                ..
            }
        ));

        let error = Cli::try_parse_from([
            "control",
            "screenshot",
            "--out",
            "frame.ans",
            "--ansi",
            "--png",
        ])
        .expect_err("terminal ANSI and GUI PNG cannot be combined");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn map_generate_accepts_sample_and_refuses_conflicting_backends() {
        let parsed = Cli::try_parse_from([
            "control",
            "map-generate",
            "--sample",
            "sample.json",
            "--seed",
            "42",
        ])
        .expect("sample map CLI");
        let Command::MapGenerate {
            sample,
            tileset,
            seed,
            ..
        } = parsed.command
        else {
            panic!("map generator command expected");
        };
        assert_eq!(sample, Some(PathBuf::from("sample.json")));
        assert!(tileset.is_none());
        assert_eq!(seed, Some(42));
        let error = Cli::try_parse_from([
            "control",
            "map-generate",
            "--sample",
            "sample.json",
            "--tileset",
            "tileset.json",
        ])
        .expect_err("conflicting map generators must fail");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn map_apply_placement_is_explicit_and_defaults_to_retain() {
        for (arguments, expected) in [
            (
                vec!["control", "map-apply", "--file", "map.json"],
                MapApplyAgentPolicy::Retain,
            ),
            (
                vec![
                    "control",
                    "map-apply",
                    "--file",
                    "map.json",
                    "--existing-agent-policy",
                    "reposition-to-safe-tile",
                ],
                MapApplyAgentPolicy::RepositionToSafeTile,
            ),
            (
                vec![
                    "control",
                    "map-apply",
                    "--file",
                    "map.json",
                    "--existing-agent-policy",
                    "cull-incompatible",
                ],
                MapApplyAgentPolicy::CullIncompatible,
            ),
        ] {
            let parsed = Cli::try_parse_from(arguments).expect("map CLI");
            let Command::MapApply {
                existing_agent_policy,
                ..
            } = parsed.command
            else {
                panic!("map command expected");
            };
            assert_eq!(existing_agent_policy, expected);
        }
        for invalid in ["true", "yes", "unknown", "cull_incompatible"] {
            assert!(
                Cli::try_parse_from([
                    "control",
                    "map-apply",
                    "--file",
                    "map.json",
                    "--existing-agent-policy",
                    invalid,
                ])
                .is_err(),
                "invalid policy {invalid}"
            );
        }
    }

    #[test]
    fn map_apply_accepts_scientific_revision_and_refuses_invalid_guards() {
        for expected in [0, u64::MAX] {
            let parsed = Cli::try_parse_from([
                "control",
                "map-apply",
                "--file",
                "map.json",
                "--expected-scientific-revision",
                &expected.to_string(),
            ])
            .expect("guarded map CLI");
            let Command::MapApply {
                expected_scientific_revision,
                ..
            } = parsed.command
            else {
                panic!("map command expected");
            };
            assert_eq!(expected_scientific_revision, Some(expected));
        }
        for invalid in ["-1", "18446744073709551616", "1.5", "latest"] {
            assert!(
                Cli::try_parse_from([
                    "control",
                    "map-apply",
                    "--file",
                    "map.json",
                    "--expected-scientific-revision",
                    invalid,
                ])
                .is_err(),
                "invalid guard {invalid}"
            );
        }
    }

    fn step_batch_fixture(phase: &str, completed: u64) -> Value {
        serde_json::json!({
            "batch_id": "sb1-0123456789abcdef-0000000000000001",
            "session_id": "19",
            "requested_count": 2,
            "attempted_count": completed,
            "admitted_count": completed,
            "applied_count": completed,
            "settled_count": completed,
            "phase": phase,
            "advancing": false,
            "offset": 0,
            "entries": [],
        })
    }

    struct StepBatchOutput {
        bytes: Vec<u8>,
        identity_flushed: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Write for StepBatchOutput {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            let text = String::from_utf8_lossy(&self.bytes);
            if text.contains("sb1-0123456789abcdef-0000000000000001")
                && text.contains("resume-step-batch")
            {
                self.identity_flushed
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(())
        }
    }

    fn step_batch_wire_peer(
        replies: Vec<Value>,
        identity_flushed: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<(String, std::thread::JoinHandle<Result<Vec<String>>>)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let worker = std::thread::spawn(move || -> Result<Vec<String>> {
            use std::io::BufRead;
            let mut requests = Vec::new();
            for body in replies {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error)
                            if error.kind() == io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => return Err(error.into()),
                    }
                };
                stream.set_read_timeout(Some(Duration::from_secs(5)))?;
                stream.set_write_timeout(Some(Duration::from_secs(5)))?;
                let mut reader = io::BufReader::new(stream.try_clone()?);
                let mut request = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line)? == 0 || request.len() > MAX_DATA_ERROR_BYTES {
                        bail!("incomplete or excessive step batch request headers");
                    }
                    request.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                if request
                    .lines()
                    .next()
                    .is_some_and(|line| line.contains("/advance "))
                {
                    assert!(
                        identity_flushed.load(std::sync::atomic::Ordering::SeqCst),
                        "the recovery ID must reach flushed output before the first execution request"
                    );
                }
                let size = request
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<u64>())
                    })
                    .transpose()?
                    .unwrap_or(0);
                if size > MAX_STEP_BATCH_PAGE_BYTES as u64 {
                    bail!("excessive step batch request payload");
                }
                let mut payload = Vec::new();
                reader.take(size).read_to_end(&mut payload)?;
                request.push_str(std::str::from_utf8(&payload)?);
                let encoded = serde_json::to_vec(&body)?;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    encoded.len(),
                )?;
                stream.write_all(&encoded)?;
                stream.flush()?;
                requests.push(request);
            }
            Ok(requests)
        });
        Ok((format!("http://{address}"), worker))
    }

    #[test]
    fn step_batch_cli_preserves_positional_steps_and_exposes_exact_id_recovery() {
        for arguments in [
            vec!["control", "step", "2"],
            vec!["control", "step", "--count", "2"],
        ] {
            let parsed = Cli::try_parse_from(arguments).unwrap();
            let Command::Step {
                count,
                count_option,
                wait_seconds,
            } = parsed.command
            else {
                panic!("step command expected");
            };
            assert_eq!(count_option.or(count), Some(2));
            assert_eq!(wait_seconds, 10);
        }
        assert!(Cli::try_parse_from(["control", "step", "2", "--count", "3"]).is_err());
        for invalid in ["0", "301", "-1"] {
            assert!(
                Cli::try_parse_from([
                    "control",
                    "resume-step-batch",
                    "saved-id",
                    "--wait-seconds",
                    invalid,
                ])
                .is_err()
            );
        }
        let parsed = Cli::try_parse_from([
            "control",
            "lookup-step-batch",
            "saved-id",
            "--offset",
            "31",
            "--limit",
            "1",
        ])
        .unwrap();
        assert!(matches!(parsed.command,
            Command::LookupStepBatch { id, offset: 31, limit: 1 } if id == "saved-id"));
        assert!(
            Cli::try_parse_from(["control", "lookup-step-batch", "saved-id", "--limit", "17",])
                .is_err()
        );
    }

    #[tokio::test]
    async fn batch_execution_flushes_identity_before_any_advance_and_keeps_reservation_key()
    -> Result<()> {
        let flushed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut backpressure = step_batch_fixture("ready", 0);
        backpressure["attempted_count"] = Value::from(1);
        backpressure["entries"] = serde_json::json!([{
            "index": 0, "command_id": "cmd-71", "submission_state": "not_admitted",
            "observation_error": {
                "code": "command_evidence_backpressure", "message": "no admission occurred",
                "diagnostic_truncated": false,
            },
        }]);
        let (base, peer) = step_batch_wire_peer(
            vec![
                step_batch_fixture("reserved", 0),
                backpressure,
                step_batch_fixture("ready", 1),
                step_batch_fixture("complete", 2),
            ],
            Arc::clone(&flushed),
        )?;
        let mut output = StepBatchOutput {
            bytes: Vec::new(),
            identity_flushed: flushed,
        };
        create_and_drive_step_batch(
            &Client::new(),
            &base,
            2,
            Some("reserve-once"),
            10,
            &mut output,
        )
        .await?;
        let requests = peer.join().expect("step batch peer joined")?;
        assert_eq!(requests.len(), 4);
        assert!(requests[0].starts_with("POST /api/control/step-batches HTTP/1.1\r\n"));
        let (_, body) = requests[0].split_once("\r\n\r\n").unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(body)?,
            serde_json::json!({
                "count": 2, "idempotency_key": "reserve-once",
            })
        );
        for request in &requests[1..] {
            assert!(request.starts_with(
                "POST /api/control/step-batches/sb1-0123456789abcdef-0000000000000001/advance HTTP/1.1\r\n"
            ));
            assert!(request.ends_with("\r\n\r\n"));
            assert!(!request.contains("reserve-once"));
        }
        let text = String::from_utf8(output.bytes)?;
        assert!(text.contains("resume-step-batch"));
        assert!(text.contains("lookup-step-batch"));
        assert!(text.contains("\"applied_count\": 2"));
        Ok(())
    }

    #[tokio::test]
    async fn batch_unknown_or_indeterminate_identity_never_creates_a_replacement() -> Result<()> {
        let id = "sb1-0123456789abcdef-0000000000000001";
        let mut uncertain = step_batch_fixture("indeterminate", 0);
        uncertain["attempted_count"] = Value::from(1);
        uncertain["entries"] = serde_json::json!([{
            "index": 0, "command_id": "cmd-71", "submission_state": "indeterminate",
            "observation_error": {
                "code": "owner_timeout", "message": "admission response was lost",
                "diagnostic_truncated": false,
            },
        }]);
        for (status, body, expected) in [
            (
                "404 Not Found",
                serde_json::json!({"message": "unknown batch scope"}),
                "404",
            ),
            (
                "200 OK",
                uncertain,
                "owner_timeout: admission response was lost",
            ),
        ] {
            let bytes = serde_json::to_vec(&body)?;
            let (base, peer) = data_wire_peer(status, bytes.clone(), Some(bytes.len()));
            let mut output = Vec::new();
            let error = drive_step_batch(
                &Client::new(),
                &base,
                id,
                step_batch_deadline(10)?,
                None,
                &mut output,
            )
            .await
            .expect_err("the existing batch cannot be replaced");
            assert!(format!("{error:#}").contains(expected));
            let request = peer.join().expect("batch refusal peer joined")?;
            assert!(request.starts_with(&format!(
                "POST /api/control/step-batches/{id}/advance HTTP/1.1\r\n"
            )));
            assert!(request.ends_with("\r\n\r\n"));
        }
        Ok(())
    }

    #[test]
    fn batch_completion_requires_observed_applications_and_both_failure_axes_survive() {
        let mut value = step_batch_fixture("complete", 2);
        value["applied_count"] = Value::from(1);
        let incomplete: StepBatchDto = serde_json::from_value(value).unwrap();
        assert!(validate_step_batch_observation(&incomplete, &incomplete.batch_id).is_err());

        let mut value = step_batch_fixture("stopped", 0);
        value["attempted_count"] = Value::from(1);
        value["admitted_count"] = Value::from(1);
        value["settled_count"] = Value::from(1);
        value["entries"] = serde_json::json!([{
            "index": 0, "command_id": "cmd-71", "submission_state": "observed",
            "receipt": {
                "command_id": "cmd-71", "admission_sequence": 5,
                "application_state": "failed", "journal_state": "failed",
                "application_failure": {"code":"world_step", "message":"sensing failed", "diagnostic_truncated":false},
                "journal_failure": {"code":"disk_full", "message":"journal failed", "diagnostic_truncated":false},
                "control_revision": 7, "scientific_revision": 11, "config_revision": 3,
            },
        }]);
        let stopped: StepBatchDto = serde_json::from_value(value).unwrap();
        let message = check_step_batch_receipts(&stopped).unwrap_err().to_string();
        assert!(message.contains("application failed: world_step: sensing failed"));
        assert!(message.contains("journal failed: disk_full: journal failed"));
    }

    #[tokio::test]
    async fn batch_http_deadline_also_bounds_a_stalled_response_body() -> Result<()> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let worker = std::thread::spawn(move || -> Result<()> {
            use std::io::BufRead;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => return Err(error.into()),
                }
            };
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut reader = io::BufReader::new(stream.try_clone()?);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line)? == 0 {
                    bail!("request headers missing");
                }
                if line == "\r\n" {
                    break;
                }
            }
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")?;
            stream.flush()?;
            std::thread::sleep(Duration::from_secs(1));
            Ok(())
        });
        let error = step_batch_response(
            Client::new().get(format!("http://{address}")),
            Instant::now() + Duration::from_millis(200),
        )
        .await
        .expect_err("body reading must share the overall deadline");
        assert!(error.chain().any(|cause| {
            cause
                .downcast_ref::<reqwest::Error>()
                .is_some_and(reqwest::Error::is_timeout)
        }));
        worker.join().expect("stalled peer joined")?;
        Ok(())
    }

    #[tokio::test]
    async fn batch_lookup_reads_only_the_requested_receipt_page() -> Result<()> {
        let mut value = step_batch_fixture("complete", 2);
        value["offset"] = Value::from(1);
        let bytes = serde_json::to_vec(&value)?;
        let (base, peer) = data_wire_peer("200 OK", bytes.clone(), Some(bytes.len()));
        let id = value["batch_id"].as_str().unwrap();
        lookup_step_batch_command(&Client::new(), &format!("{base}/prefix"), id, 1, 1).await?;
        let request = peer.join().expect("lookup peer joined")?;
        assert!(request.starts_with(&format!(
            "GET /prefix/api/control/step-batches/{id}?offset=1&limit=1 HTTP/1.1\r\n"
        )));
        Ok(())
    }

    fn owner_receipt_for_cli(application_state: &str, journal_state: &str) -> CommandStatusDto {
        serde_json::from_value(serde_json::json!({
            "command_id": "cmd-71",
            "admission_sequence": 5,
            "application_state": application_state,
            "journal_state": journal_state,
            "control_revision": 7,
            "scientific_revision": 11,
            "config_revision": 3,
        }))
        .expect("complete owner receipt fixture")
    }

    #[test]
    fn receipt_checks_allow_pending_and_successful_owner_outcomes() {
        for (application, journal) in [
            ("admitted", "pending"),
            ("applied", "pending"),
            ("applied", "committed_volatile"),
            ("applied", "durable"),
        ] {
            let mut receipt = owner_receipt_for_cli(application, journal);
            if application == "applied" {
                receipt.applied_tick = Some(41);
            }
            assert!(check_command_receipt("step", &receipt).is_ok());
        }
    }

    #[test]
    fn receipt_checks_keep_applied_boundary_when_only_journal_failed() {
        let mut receipt = owner_receipt_for_cli("applied", "failed");
        receipt.applied_tick = Some(41);
        receipt.journal_failure = Some(scriptbots_app::control::CommandFailureDto {
            code: "disk_full".into(),
            message: "the journal could not commit".into(),
            diagnostic_truncated: false,
        });
        let message = check_command_receipt("step", &receipt)
            .expect_err("journal failure must fail the CLI")
            .to_string();
        assert!(message.contains("application=applied, journal=failed"));
        assert!(message.contains("applied at tick 41 (control 7, scientific 11, config 3)"));
        assert!(message.contains("journal failed: disk_full: the journal could not commit"));
        assert!(!message.contains("application failed"));
    }

    #[test]
    fn receipt_checks_preserve_both_failures_and_owner_rejection() {
        let mut receipt = owner_receipt_for_cli("failed", "failed");
        receipt.application_failure = Some(scriptbots_app::control::CommandFailureDto {
            code: "science_refused".into(),
            message: "transition incomplete".into(),
            diagnostic_truncated: true,
        });
        receipt.journal_failure = Some(scriptbots_app::control::CommandFailureDto {
            code: "disk_full".into(),
            message: "journal unavailable".into(),
            diagnostic_truncated: false,
        });
        let message = check_command_receipt("step", &receipt)
            .expect_err("both failures must fail the CLI")
            .to_string();
        assert!(message.contains(
            "application failed: science_refused: transition incomplete [diagnostic truncated]"
        ));
        assert!(message.contains("journal failed: disk_full: journal unavailable"));
        assert!(!message.contains("applied at tick"));

        let mut rejected = owner_receipt_for_cli("rejected", "committed_volatile");
        rejected.rejection_reason = Some(serde_json::json!({
            "code": "config_revision_conflict", "expected": 2, "actual": 3,
        }));
        let message = check_command_receipt("patch", &rejected)
            .expect_err("owner rejection must fail the CLI")
            .to_string();
        assert!(message.contains("application rejected:"));
        assert!(message.contains("config_revision_conflict"));
        assert!(message.contains("\"expected\":2"));
        assert!(message.contains("\"actual\":3"));
    }

    /// The CLI must recover the pollable id from a real receipt body.
    ///
    /// This is what closes the loop: the CLI already shipped `status <id>`
    /// while none of its own commands returned an id, so the subcommand was
    /// reachable and unusable at the same time (bd-2z0.4.9).
    #[test]
    fn a_receipt_body_yields_the_id_its_status_subcommand_needs() {
        let body = serde_json::json!({
            "command_id": "cmd-7",
            "admission_sequence": 7,
            "application_state": "admitted",
            "journal_state": "not_required",
            "control_revision": 3,
            "scientific_revision": 41,
        })
        .to_string();

        assert_eq!(receipt_command_id(&body).as_deref(), Some("cmd-7"));
    }

    /// The polling hint must name a subcommand that actually exists.
    ///
    /// The hint is derived from a clap variant name, so it can silently drift
    /// if the variant is renamed. Printing a command the binary does not accept
    /// would be a smaller version of the fabricated confirmations this bead is
    /// removing, so the name is checked against clap rather than trusted.
    #[test]
    fn the_polling_hint_names_a_subcommand_clap_actually_exposes() {
        let base_url = "http://127.0.0.1:47123";
        let rendered = command_polling_hint(base_url, "cmd-7").expect("actual polling hint");
        let hinted = rendered
            .split_whitespace()
            .nth_back(1)
            .expect("subcommand before the known command ID");

        let command = Cli::command();
        let names: Vec<String> = command
            .get_subcommands()
            .map(|sub| sub.get_name().to_owned())
            .collect();
        assert!(
            names.iter().any(|name| name == hinted),
            "the hint points at `{hinted}`, which clap does not expose; available: {names:?}"
        );
        let parsed = Cli::try_parse_from(["control", "--base-url", base_url, hinted, "cmd-7"])
            .expect("the printed subcommand accepts the receipt identity");
        assert_eq!(parsed.base_url, base_url);
        assert!(matches!(parsed.command, Command::LookupStatus { id } if id == "cmd-7"));
        assert!(
            Cli::try_parse_from(["control", "status", "cmd-7"]).is_err(),
            "the unrelated simulation status command must not accept a receipt identity"
        );
    }

    /// A body that is not a receipt must report absent, not guess.
    ///
    /// The CLI prints a follow-up `status <id>` line only when there is a real
    /// id. Inventing one would hand the operator a command that cannot work —
    /// the same shape of fabricated confirmation this bead is removing.
    #[test]
    fn a_bodyless_or_idless_response_yields_no_command_id() {
        for body in [
            String::new(),
            "not json at all".to_string(),
            serde_json::json!({"success": true}).to_string(),
            serde_json::json!({"command_id": 7}).to_string(),
        ] {
            assert_eq!(
                receipt_command_id(&body),
                None,
                "invented an id from a body that has none: {body:?}"
            );
        }
    }

    use std::{
        path::Path,
        sync::{Arc, Mutex},
    };

    use scriptbots_core::{
        AgentUid, BirthOrigin, BirthRecord, CombatEventFlags, DeathCause, DeathRecord, Generation,
        MetricSample, PersistenceBatch, PersistenceEvent, PersistenceEventKind, Position, Tick,
        TickSummary,
    };
    use scriptbots_storage::{RunLedgerSummary, Storage};
    use tempfile::tempdir;

    #[test]
    fn cli_default_base_url_comes_from_the_server_socket_authority() {
        let command = Cli::command();
        let default = command
            .get_arguments()
            .find(|argument| argument.get_id() == "base_url")
            .and_then(|argument| argument.get_default_values().first())
            .and_then(|value| value.to_str());
        let expected = default_control_rest_base_url();
        assert_eq!(default, Some(expected.as_str()));
    }

    #[derive(Clone)]
    struct FakeWatchRestore(Arc<Mutex<Vec<&'static str>>>);

    impl WatchTerminalRestore for FakeWatchRestore {
        fn show_cursor(&mut self) {
            self.0.lock().expect("operations").push("show");
        }

        fn leave_alternate_screen(&mut self) {
            self.0.lock().expect("operations").push("leave");
        }

        fn disable_raw_mode(&mut self) {
            self.0.lock().expect("operations").push("disable");
        }
    }

    #[test]
    fn watch_setup_failure_conservatively_restores_every_possible_side_effect() {
        let operations = Arc::new(Mutex::new(Vec::new()));
        let result = WatchTerminalGuard::begin_with(
            FakeWatchRestore(Arc::clone(&operations)),
            || Ok(()),
            || Err(io::Error::other("injected terminal setup failure")),
        );
        assert!(
            result.is_err(),
            "terminal setup failure unexpectedly succeeded"
        );
        let Some(error) = result.err() else {
            return;
        };

        assert_eq!(
            error.root_cause().to_string(),
            "injected terminal setup failure"
        );
        assert_eq!(
            *operations.lock().expect("operations"),
            vec!["show", "leave", "disable"]
        );
    }

    #[test]
    fn watch_raw_mode_failure_still_runs_idempotent_rollback() {
        let operations = Arc::new(Mutex::new(Vec::new()));
        let result = WatchTerminalGuard::begin_with(
            FakeWatchRestore(Arc::clone(&operations)),
            || Err(io::Error::other("injected raw-mode failure")),
            || Ok(()),
        );
        assert!(result.is_err());
        assert_eq!(*operations.lock().expect("operations"), vec!["disable"]);
    }

    #[test]
    fn non_finite_and_unrepresentable_float_text_is_not_silently_normalized() {
        assert_eq!(
            parse_value("NaN").expect("parse NaN token"),
            Value::String("NaN".into())
        );
        assert_eq!(
            parse_value("Infinity").expect("parse infinity token"),
            Value::String("Infinity".into())
        );
        assert_eq!(
            parse_value("1e400").expect("parse out-of-range token"),
            Value::String("1e400".into())
        );
    }

    fn fixture_batch(tick: u16) -> PersistenceBatch {
        let average_health = match tick {
            10 => 0.5,
            20 => 0.75,
            30 => 1.0,
            _ => unreachable!("fixture only defines ticks 10, 20, and 30"),
        };
        let tick_u64 = u64::from(tick);
        let tick_usize = usize::from(tick);
        let tick_f32 = f32::from(tick);
        let tick_f64 = f64::from(tick);
        let birth_count = tick_usize / 10;
        let death_count = tick_usize / 20;

        let mut birth_records = Vec::with_capacity(birth_count.saturating_add(death_count));
        let mut death_records = Vec::with_capacity(death_count);
        for index in 0..death_count {
            let offset = u64::try_from(index).unwrap_or(u64::MAX);
            let root_tick = tick_u64.saturating_sub(1);
            let spawn_ordinal = root_tick.saturating_mul(10).saturating_add(offset);
            let uid = spawn_ordinal.saturating_add(1);
            birth_records.push(BirthRecord {
                tick: Tick(root_tick),
                agent_uid: AgentUid(uid),
                spawn_ordinal,
                birth_ordinal: None,
                origin: BirthOrigin::Injected,
                parent_a: None,
                parent_b: None,
                brain_kind: Some("control-cli-fixture".to_owned()),
                brain_key: None,
                herbivore_tendency: 0.5,
                generation: Generation::default(),
                position: Position::new(0.0, 0.0),
                is_hybrid: false,
            });
            death_records.push(DeathRecord {
                tick: Tick(tick_u64),
                agent_uid: AgentUid(uid),
                age: 1,
                generation: Generation::default(),
                herbivore_tendency: 0.5,
                brain_kind: Some("control-cli-fixture".to_owned()),
                brain_key: None,
                energy: 0.0,
                food_balance_total: 0.0,
                cause: DeathCause::Unknown,
                was_hybrid: false,
                combat_flags: CombatEventFlags::default(),
            });
        }
        for index in 0..birth_count {
            let offset = u64::try_from(index).unwrap_or(u64::MAX);
            let birth_ordinal = tick_u64.saturating_mul(10).saturating_add(offset);
            let spawn_ordinal = birth_ordinal;
            let uid = spawn_ordinal.saturating_add(1);
            birth_records.push(BirthRecord {
                tick: Tick(tick_u64),
                agent_uid: AgentUid(uid),
                spawn_ordinal,
                birth_ordinal: Some(birth_ordinal),
                origin: BirthOrigin::Born,
                parent_a: None,
                parent_b: None,
                brain_kind: Some("control-cli-fixture".to_owned()),
                brain_key: None,
                herbivore_tendency: 0.5,
                generation: Generation::default(),
                position: Position::new(0.0, 0.0),
                is_hybrid: false,
            });
        }
        let mut events = vec![PersistenceEvent::new(
            PersistenceEventKind::Births,
            birth_count,
        )];
        if death_count > 0 {
            events.push(PersistenceEvent::new(
                PersistenceEventKind::Deaths,
                death_count,
            ));
        }

        PersistenceBatch {
            summary: TickSummary {
                tick: Tick(tick_u64),
                agent_count: tick_usize + 2,
                births: birth_count,
                deaths: death_count,
                total_energy: tick_f32 + 0.5,
                average_energy: tick_f32 / 2.0 + 0.25,
                average_health,
                max_age: 0,
                spike_hits: 0,
            },
            epoch: u64::from(tick / 10),
            closed: tick == 30,
            metrics: vec![
                MetricSample::new("zeta", tick_f64 + 0.875),
                MetricSample::new("alpha", tick_f64 + 0.125),
            ],
            events,
            agents: Vec::new(),
            births: birth_records,
            deaths: death_records,
            replay_events: Vec::new(),
            narrative_events: Vec::new(),
            genomes: Vec::new(),
        }
    }

    fn write_storage_fixture(path: &Path) -> Result<()> {
        let database = path
            .to_str()
            .context("temporary database path was not valid UTF-8")?;
        let mut storage = Storage::create_unattributed_file(database)?;

        // Persist deliberately out of order so the export contract, rather than insertion
        // order, proves chronological output.
        for tick in [30, 10, 20] {
            storage.persist(&fixture_batch(tick))?;
        }
        storage.close()?;
        Ok(())
    }

    /// Write the fixture, or skip cleanly when the ambient temp directory lives on a
    /// filesystem the pinned engine refuses to open (exFAT-class volumes reject the
    /// `fsqlite` VFS open, which is also why production run databases must stay on POSIX
    /// filesystems). Real fixture and I/O failures still fail the test.
    fn write_storage_fixture_or_skip(path: &Path) -> Result<bool> {
        match write_storage_fixture(path) {
            Ok(()) => Ok(true),
            Err(error) => {
                let probe = path.with_extension("io-probe");
                let plain_io_ok = fs::write(&probe, b"probe").is_ok()
                    && fs::read(&probe)
                        .map(|bytes| bytes == b"probe")
                        .unwrap_or(false);
                let _ = fs::remove_file(&probe);
                let rendered = format!("{error:#}");
                if plain_io_ok && rendered.contains("unable to open database file") {
                    eprintln!(
                        "skipping: the temp filesystem cannot host a FrankenSQLite database: {rendered}"
                    );
                    return Ok(false);
                }
                Err(error)
            }
        }
    }

    fn read_csv(path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>)> {
        let mut reader = csv::Reader::from_path(path)?;
        let header = reader
            .headers()?
            .iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let rows = reader
            .records()
            .map(|record| record.map(|record| record.iter().map(str::to_owned).collect::<Vec<_>>()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((header, rows))
    }

    fn read_ledger(path: &Path) -> Result<RunLedgerSummary> {
        let database = path
            .to_str()
            .context("temporary database path was not valid UTF-8")?;
        let reader = StorageReader::open(database)?;
        let ledger = reader.run_ledger_summary()?;
        reader.close()?;
        Ok(ledger)
    }

    fn assert_alias_export_is_rejected_without_mutation(
        database: &Path,
        output: PathBuf,
    ) -> Result<()> {
        let bytes_before = fs::read(database)?;
        let ledger_before = read_ledger(database)?;

        let error = export_command(
            ExportKind::Metrics,
            database.to_path_buf(),
            output,
            None,
            None,
            None,
        )
        .expect_err("an export destination aliasing the database must be rejected");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("refusing to export CSV"),
            "unexpected error: {rendered}"
        );

        assert_eq!(fs::read(database)?, bytes_before);
        assert_eq!(read_ledger(database)?, ledger_before);
        Ok(())
    }

    #[test]
    fn metrics_export_preserves_full_and_limited_chronological_order() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        let full_export = directory.path().join("metrics-full.csv");
        let limited_export = directory.path().join("metrics-limited.csv");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }

        export_command(
            ExportKind::Metrics,
            database.clone(),
            full_export.clone(),
            None,
            None,
            None,
        )?;
        let reader = StorageReader::open(database.to_str().context("fixture database path")?)?;
        let run_id = reader.run_id().to_string();
        reader.close()?;
        export_command(
            ExportKind::Metrics,
            database,
            limited_export.clone(),
            Some(4),
            None,
            None,
        )?;

        let (header, rows) = read_csv(&full_export)?;
        assert_eq!(header, ["run_id", "island_id", "tick", "name", "value"]);
        assert_eq!(
            rows,
            [
                [run_id.as_str(), "0", "10", "alpha", "10.125000"],
                [run_id.as_str(), "0", "10", "zeta", "10.875000"],
                [run_id.as_str(), "0", "20", "alpha", "20.125000"],
                [run_id.as_str(), "0", "20", "zeta", "20.875000"],
                [run_id.as_str(), "0", "30", "alpha", "30.125000"],
                [run_id.as_str(), "0", "30", "zeta", "30.875000"],
            ]
        );

        let (header, rows) = read_csv(&limited_export)?;
        assert_eq!(header, ["run_id", "island_id", "tick", "name", "value"]);
        assert_eq!(
            rows,
            [
                [run_id.as_str(), "0", "20", "alpha", "20.125000"],
                [run_id.as_str(), "0", "20", "zeta", "20.875000"],
                [run_id.as_str(), "0", "30", "alpha", "30.125000"],
                [run_id.as_str(), "0", "30", "zeta", "30.875000"],
            ]
        );

        Ok(())
    }

    #[test]
    fn metrics_export_selects_run_and_island_before_limiting_rows() -> Result<()> {
        fn metric_batch(tick: u64, value: f64) -> PersistenceBatch {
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
                metrics: vec![MetricSample::new("probe", value)],
                events: Vec::new(),
                agents: Vec::new(),
                births: Vec::new(),
                deaths: Vec::new(),
                replay_events: Vec::new(),
                narrative_events: Vec::new(),
                genomes: Vec::new(),
            }
        }

        let directory = tempdir()?;
        let database = directory.path().join("island-runs.sqlite");
        let path = database.to_str().context("fixture path")?;
        let first_run = RunId::new(201);
        let second_run = RunId::new(202);
        let mut storage = Storage::create_new_file_for_run(
            path,
            scriptbots_storage::RunManifestRecord::unattributed(first_run),
        )?;
        for tick in 1_u32..=3 {
            let zero = metric_batch(u64::from(tick), f64::from(tick));
            let seven = metric_batch(u64::from(tick), 100.0 + f64::from(tick));
            storage.persist_barrier(&[(IslandId(0), &zero), (IslandId(7), &seven)])?;
        }
        storage.persist_for_island(&metric_batch(9, 9.0), IslandId(0))?;
        storage.close()?;
        let mut storage = Storage::append_run(
            path,
            scriptbots_storage::RunManifestRecord::unattributed(second_run),
        )?;
        storage.persist_for_island(&metric_batch(3, 900.0), IslandId(7))?;
        storage.close()?;

        // Default scope still refuses older foreign-island evidence even when a one-row
        // page would contain only island zero. Explicit selection is required.
        for run_id in [first_run, second_run] {
            let out = directory
                .path()
                .join(format!("{run_id}-unscoped-ticks.csv"));
            let error = export_command(
                ExportKind::Ticks,
                database.clone(),
                out.clone(),
                Some(1),
                Some(run_id),
                None,
            )
            .expect_err("tick CSV cannot represent multiple or nonzero islands");
            assert!(format!("{error:#}").contains("recent_ticks.island_scope"));
            assert!(!out.exists(), "refused tick CSV must not be published");
        }

        for (run_id, island, expected) in [
            (first_run, 7, vec![(2, "102.000000"), (3, "103.000000")]),
            (first_run, 0, vec![(3, "3.000000"), (9, "9.000000")]),
            (second_run, 7, vec![(3, "900.000000")]),
        ] {
            let out = directory.path().join(format!("{run_id}-{island}.csv"));
            export_command(
                ExportKind::Metrics,
                database.clone(),
                out.clone(),
                Some(2),
                Some(run_id),
                Some(IslandId(island)),
            )?;
            let (header, rows) = read_csv(&out)?;
            assert_eq!(header, ["run_id", "island_id", "tick", "name", "value"]);
            let expected: Vec<Vec<String>> = expected
                .into_iter()
                .map(|(tick, value)| {
                    vec![
                        run_id.to_string(),
                        island.to_string(),
                        tick.to_string(),
                        "probe".to_owned(),
                        value.to_owned(),
                    ]
                })
                .collect();
            assert_eq!(rows, expected);
        }

        for (label, run_id, island) in [
            ("ambiguous-run", None, Some(IslandId(7))),
            ("ambiguous-island", Some(first_run), None),
            ("missing-run", Some(RunId::new(303)), Some(IslandId(7))),
            ("missing-island", Some(first_run), Some(IslandId(6))),
            ("absent-zero", Some(second_run), Some(IslandId(0))),
        ] {
            let out = directory.path().join(format!("{label}.csv"));
            assert!(
                export_command(
                    ExportKind::Metrics,
                    database.clone(),
                    out.clone(),
                    Some(1),
                    run_id,
                    island,
                )
                .is_err(),
                "{label} must refuse"
            );
            assert!(!out.exists(), "refusal must not publish {label}");
        }
        Ok(())
    }

    #[test]
    fn scalar_exports_accept_exact_scope_and_reject_invalid_selectors() -> Result<()> {
        let run_id = RunId::new(201).to_string();
        for kind in ["metrics", "ticks"] {
            for island in ["0", "4294967295"] {
                let parsed = Cli::try_parse_from([
                    "scriptbots-control",
                    "export",
                    kind,
                    "--db",
                    "run.sqlite",
                    "--out",
                    "rows.csv",
                    "--run-id",
                    &run_id,
                    "--island-id",
                    island,
                ])?;
                assert!(matches!(parsed.command, Command::Export {
                    run_id: Some(id), island_id: Some(selected), ..
                } if id == RunId::new(201) && selected.to_string() == island));
            }
            for raw in ["-1", "4294967296", "all"] {
                assert!(
                    Cli::try_parse_from([
                        "scriptbots-control",
                        "export",
                        kind,
                        "--db",
                        "run.sqlite",
                        "--out",
                        "rows.csv",
                        "--island-id",
                        raw,
                    ])
                    .is_err()
                );
            }
            for raw in ["201", "000000000000000000000000000000C9", "not-a-run"] {
                assert!(
                    Cli::try_parse_from([
                        "scriptbots-control",
                        "export",
                        kind,
                        "--db",
                        "run.sqlite",
                        "--out",
                        "rows.csv",
                        "--run-id",
                        raw,
                    ])
                    .is_err()
                );
            }
        }
        let directory = tempdir()?;
        let missing = directory.path().join("missing.sqlite");
        let out = directory.path().join("refused.csv");
        let error = export_command(
            ExportKind::DomainEvents,
            missing.clone(),
            out.clone(),
            None,
            None,
            Some(IslandId(0)),
        )
        .expect_err("a domain-event export must not silently ignore the island selector");
        assert!(error.to_string().contains("only for metrics and ticks"));
        let error = export_command(
            ExportKind::Metrics,
            missing.clone(),
            out.clone(),
            None,
            Some(RunId::new(0)),
            None,
        )
        .expect_err("zero is not a durable run identity");
        assert!(error.to_string().contains("nonzero"));
        assert!(!missing.exists());
        assert!(!out.exists());
        Ok(())
    }

    #[test]
    fn tick_export_preserves_full_and_limited_chronological_order() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        let full_export = directory.path().join("ticks-full.csv");
        let limited_export = directory.path().join("ticks-limited.csv");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }

        export_command(
            ExportKind::Ticks,
            database.clone(),
            full_export.clone(),
            None,
            None,
            None,
        )?;
        let reader = StorageReader::open(database.to_str().context("fixture database path")?)?;
        let run_id = reader.run_id().to_string();
        reader.close()?;
        export_command(
            ExportKind::Ticks,
            database,
            limited_export.clone(),
            Some(2),
            None,
            None,
        )?;

        let (header, rows) = read_csv(&full_export)?;
        assert_eq!(
            header,
            [
                "run_id",
                "island_id",
                "tick",
                "epoch",
                "closed",
                "agent_count",
                "births",
                "deaths",
                "total_energy",
                "average_energy",
                "average_health",
            ]
        );
        assert_eq!(
            rows,
            [
                [
                    run_id.as_str(),
                    "0",
                    "10",
                    "1",
                    "false",
                    "12",
                    "1",
                    "0",
                    "10.500000",
                    "5.250000",
                    "0.500000",
                ],
                [
                    run_id.as_str(),
                    "0",
                    "20",
                    "2",
                    "false",
                    "22",
                    "2",
                    "1",
                    "20.500000",
                    "10.250000",
                    "0.750000",
                ],
                [
                    run_id.as_str(),
                    "0",
                    "30",
                    "3",
                    "true",
                    "32",
                    "3",
                    "1",
                    "30.500000",
                    "15.250000",
                    "1.000000",
                ],
            ]
        );

        let (header, rows) = read_csv(&limited_export)?;
        assert_eq!(header[2], "tick");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0], run_id);
        assert_eq!(rows[0][1], "0");
        assert_eq!(rows[0][2], "20");
        assert_eq!(rows[1][0], run_id);
        assert_eq!(rows[1][1], "0");
        assert_eq!(rows[1][2], "30");

        Ok(())
    }

    #[test]
    fn tick_export_filters_run_and_island_before_selecting_its_window() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("island-ticks.sqlite");
        let path = database.to_str().context("fixture database path")?;
        let first_run = RunId::new(501);
        let second_run = RunId::new(502);
        let mut storage = Storage::create_new_file_for_run(
            path,
            scriptbots_storage::RunManifestRecord::unattributed(first_run),
        )?;
        for tick in [10, 20, 30] {
            let zero = fixture_batch(tick);
            let mut seven = fixture_batch(tick);
            seven.summary.agent_count += 1_000;
            seven.summary.total_energy += 1_000.0;
            storage.persist_barrier(&[(IslandId(0), &zero), (IslandId(7), &seven)])?;
        }
        storage.close()?;
        let mut storage = Storage::append_run(
            path,
            scriptbots_storage::RunManifestRecord::unattributed(second_run),
        )?;
        let mut other = fixture_batch(20);
        other.summary.agent_count = 9_999;
        other.summary.total_energy = 5_000.0;
        storage.persist_for_island(&other, IslandId(7))?;
        storage.close()?;

        for (run, island, expected) in [
            (
                first_run,
                0,
                vec![("20", "22", "20.500000"), ("30", "32", "30.500000")],
            ),
            (
                first_run,
                7,
                vec![("20", "1022", "1020.500000"), ("30", "1032", "1030.500000")],
            ),
            (second_run, 7, vec![("20", "9999", "5000.000000")]),
        ] {
            let out = directory.path().join(format!("ticks-{run}-{island}.csv"));
            export_command(
                ExportKind::Ticks,
                database.clone(),
                out.clone(),
                Some(2),
                Some(run),
                Some(IslandId(island)),
            )?;
            let (header, rows) = read_csv(&out)?;
            assert_eq!(header.len(), 11);
            assert_eq!(&header[..3], ["run_id", "island_id", "tick"]);
            assert_eq!(rows.len(), expected.len());
            for (row, (tick, population, energy)) in rows.iter().zip(expected) {
                assert_eq!(row[0], run.to_string());
                assert_eq!(row[1], island.to_string());
                assert_eq!(row[2], tick);
                assert_eq!(row[5], population);
                assert_eq!(row[8], energy);
            }
        }
        for (label, run, island) in [
            ("ambiguous-run", None, Some(IslandId(7))),
            ("ambiguous-island", Some(first_run), None),
            ("unknown-island", Some(first_run), Some(IslandId(8))),
            ("unknown-run", Some(RunId::new(503)), Some(IslandId(7))),
            ("missing-zero", Some(second_run), Some(IslandId(0))),
        ] {
            let out = directory.path().join(format!("{label}.csv"));
            assert!(
                export_command(
                    ExportKind::Ticks,
                    database.clone(),
                    out.clone(),
                    Some(1),
                    run,
                    island,
                )
                .is_err(),
                "{label} must refuse"
            );
            assert!(
                !out.exists(),
                "refused tick export must not publish {label}"
            );
        }
        Ok(())
    }

    #[test]
    fn export_rejects_database_as_output_without_mutating_it() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }

        assert_alias_export_is_rejected_without_mutation(&database, database.clone())
    }

    #[test]
    fn export_rejects_every_database_sidecar_without_mutating_it() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }

        for suffix in STORAGE_SIDECAR_SUFFIXES {
            let output = directory.path().join(format!("run.sqlite{suffix}"));
            let sidecar_before = fs::read(&output).ok();
            assert_alias_export_is_rejected_without_mutation(&database, output.clone())?;
            assert_eq!(
                fs::read(&output).ok(),
                sidecar_before,
                "export mutated forbidden database sidecar {}",
                output.display(),
            );
        }
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn sidecar_guard_is_case_insensitive_on_windows() {
        assert!(is_database_sidecar(
            Path::new(r"C:\runs\Run.SQLite"),
            Path::new(r"c:\RUNS\run.sqlite-WAL")
        ));
    }

    #[test]
    fn export_refuses_to_overwrite_an_existing_csv() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        let output = directory.path().join("metrics.csv");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }
        fs::write(&output, b"existing export must survive")?;

        let error = export_command(
            ExportKind::Metrics,
            database,
            output.clone(),
            None,
            None,
            None,
        )
        .expect_err("an existing export path must be rejected");
        assert!(format!("{error:#}").contains("exports require a new path"));
        assert_eq!(fs::read(&output)?, b"existing export must survive");
        Ok(())
    }

    #[test]
    fn export_rejects_hard_link_to_database_without_mutating_it() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        let output = directory.path().join("metrics.csv");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }
        match fs::hard_link(&database, &output) {
            Ok(()) => assert_alias_export_is_rejected_without_mutation(&database, output),
            // If this filesystem cannot create a second name for the database,
            // the alias attack cannot be mounted here. Accept only a capability
            // error; permissions, disk pressure, and other failures stay red.
            Err(error) if error.kind() == std::io::ErrorKind::Unsupported => Ok(()),
            #[cfg(unix)]
            Err(error) if error.raw_os_error() == Some(libc::ENOTSUP) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    #[cfg(unix)]
    #[test]
    fn export_rejects_symbolic_link_to_database_without_mutating_it() -> Result<()> {
        use std::os::unix::fs::symlink;

        let directory = tempdir()?;
        let database = directory.path().join("run.sqlite");
        let output = directory.path().join("metrics.csv");
        if !write_storage_fixture_or_skip(&database)? {
            return Ok(());
        }
        symlink(&database, &output)?;

        assert_alias_export_is_rejected_without_mutation(&database, output)
    }

    #[test]
    fn export_rejects_zero_last_limit_before_touching_files() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("missing.sqlite");
        let output = directory.path().join("metrics.csv");

        let error = export_command(
            ExportKind::Metrics,
            database,
            output.clone(),
            Some(0),
            None,
            None,
        )
        .expect_err("--last 0 must be rejected");

        assert_eq!(
            error.to_string(),
            "--last must be greater than zero when provided"
        );
        assert!(!output.exists());
        Ok(())
    }

    #[test]
    fn export_reports_missing_database_open_error() -> Result<()> {
        let directory = tempdir()?;
        let database = directory.path().join("missing.sqlite");
        let output = directory.path().join("ticks.csv");

        let error = export_command(
            ExportKind::Ticks,
            database.clone(),
            output.clone(),
            None,
            None,
            None,
        )
        .expect_err("a missing database must not be created by a read-only export");
        let rendered = format!("{error:#}");

        assert!(
            rendered.contains("failed to open FrankenSQLite database"),
            "unexpected error: {rendered}"
        );
        assert!(
            rendered.contains(&database.display().to_string()),
            "database path missing from error: {rendered}"
        );
        assert!(!database.exists());
        assert!(!output.exists());
        Ok(())
    }
}
