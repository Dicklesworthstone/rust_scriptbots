//! `sb-analyze` — offline report CLI over finished `ScriptBots` run databases.
//!
//! bd-2z0.11.5 (program bd-2js6). Read-only by construction: this binary can
//! only open a [`scriptbots_analytics::ReaderCtx`] or a read-only [`StorageReader`].
//!
//! Examples:
//!   sb-analyze runs/scriptbots-123.sqlite list
//!   sb-analyze runs/scriptbots-123.sqlite run run-summary --md summary.md
//!   sb-analyze runs/scriptbots-123.sqlite run narrative-timeline --params limit=50 --json out.json -v
//!   sb-analyze runs/scriptbots-123.sqlite export --format parquet --out-dir ./exports --verify
//!   sb-analyze runs/scriptbots-123.sqlite summarize --epoch-size 100 --rolling-window 10 --md summary.md
//!   sb-analyze runs/scriptbots-123.sqlite verify-narrative --json verification.json
//!   sb-analyze runs/archipelago.sqlite verify-narrative --island-id 2 --json island-2.json
//!   sb-analyze runs/archipelago.sqlite verify-narrative --all-islands --json archipelago.json
//!   sb-analyze runs/meadow.sqlite verify-narrative-budget --spec quiet.json --json verdict.json

#[path = "sb_analyze/report_output.rs"]
mod report_output;

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use scriptbots_analytics::dataframe::{
    AnalyticsExportFormat, export_database_table, summarize_run,
};
use scriptbots_analytics::{
    AnalyticsError, ReaderCtx, Registry, ReportParams, verify_archipelago_narrative,
    verify_island_narrative, verify_narrative,
};
use scriptbots_storage::{ExportTable, StorageReader};

#[derive(Parser)]
#[command(
    name = "sb-analyze",
    about = "Offline reports over finished ScriptBots run databases (read-only)"
)]
struct Cli {
    /// Path to the finished run database (never opened writable).
    db: PathBuf,

    /// Select the canonical run ID in a multi-run database.
    #[arg(long, global = true)]
    run_id: Option<scriptbots_runtime::RunId>,

    /// Increase log verbosity (-v info, -vv debug); `RUST_LOG` overrides.
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    verbose: u8,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List registered reports.
    List,
    /// Run a report by name.
    Run {
        /// Registered report name (see `list`).
        report: String,
        /// Report parameters as key=value (repeatable).
        #[arg(long = "params", value_name = "K=V")]
        params: Vec<String>,
        /// Write the machine-readable JSON payload to this path.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Write the human-readable markdown to this path (stdout regardless).
        #[arg(long)]
        md: Option<PathBuf>,
    },
    /// Compare every saved narrative event with an independent replay of all detector inputs.
    /// Writes the complete comparison before returning failure on any difference.
    VerifyNarrative {
        /// Select one island's complete input/event stream in an archipelago run.
        /// Without an island selector, mixed-island recordings are refused.
        #[arg(long)]
        island_id: Option<u32>,
        /// Compare all configured islands independently, including quiet islands.
        #[arg(long, conflicts_with = "island_id")]
        all_islands: bool,
        /// Write the source-bound verdict, counts, digests, and first difference as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Write the human-readable comparison to this path (also printed to stdout).
        #[arg(long)]
        md: Option<PathBuf>,
    },
    /// Replay complete detector inputs and check a quiet-world or curated-event budget.
    VerifyNarrativeBudget {
        /// Versioned JSON expectations. For example a 10,000-tick quiet world:
        /// {"schema_version":1,"expected_ticks":10000,"rule":{"type":"quiet"}}.
        #[arg(long)]
        spec: PathBuf,
        /// Save the full JSON evidence and verdict (also printed to stdout).
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Check a common scenario budget across 3–32 distinct pinned root seeds.
    VerifyNarrativeCohort {
        /// JSON cohort specification (member database paths are relative to this file).
        #[arg(long)]
        spec: PathBuf,
        /// Save the full member reports and aggregate verdict (also printed to stdout).
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Export run tables to Parquet, Arrow, or CSV (bd-2z0.11.8).
    Export {
        /// Destination directory for exported files (default: current dir).
        #[arg(long, default_value = ".")]
        out_dir: PathBuf,
        /// Export format: parquet, arrow, or csv.
        #[arg(long, value_enum, default_value_t = AnalyticsExportFormat::Parquet)]
        format: AnalyticsExportFormat,
        /// Specific table(s) to export: run, agent, lineage, event, metric (default: all).
        #[arg(long, value_delimiter = ',')]
        tables: Vec<String>,
        /// Verify written files by re-reading and asserting exact equality.
        #[arg(long)]
        verify: bool,
    },
    /// Generate per-epoch `FrankenPandas` summary and rolling metrics report (bd-2z0.11.8).
    Summarize {
        /// Epoch tick interval for demographic grouping (default: 100).
        #[arg(long, default_value_t = 100)]
        epoch_size: u64,
        /// Observations per metric in the trailing smoothing window (default: 10).
        #[arg(long, default_value_t = 10)]
        rolling_window: usize,
        /// Optional directory to write summary.json and summary.md.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Machine-readable JSON output path.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Human-readable Markdown output path.
        #[arg(long)]
        md: Option<PathBuf>,
    },
    /// Export graph representations to `GraphML` or Edge-List (bd-2z0.11.7).
    ExportGraph {
        /// Which graph to export: lineage, dynasty, or interaction.
        #[arg(long, value_enum, default_value_t = ExportGraphKind::Lineage)]
        graph: ExportGraphKind,
        /// Export format: graphml or edgelist.
        #[arg(long, value_enum, default_value_t = ExportGraphFormat::Graphml)]
        format: ExportGraphFormat,
        /// Interaction selection/budgets as key=value (same parameters as the report).
        #[arg(long = "params", value_name = "K=V")]
        params: Vec<String>,
        /// Optional destination file path (stdout if omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Target graph representation for export.
#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum ExportGraphKind {
    /// Directed ancestry/phylogeny graph (parent -> child).
    Lineage,
    /// Undirected mating/ancestry graph for dynasty community clustering.
    Dynasty,
    /// Directed pairwise interaction graph (actor -> target).
    Interaction,
}

/// Serialization format for exported graphs.
#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum ExportGraphFormat {
    /// Standard XML-based `GraphML` format.
    Graphml,
    /// Space-delimited edge list format.
    Edgelist,
}

fn init_tracing(verbose: u8) {
    let default = match verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    let builder = std::thread::Builder::new()
        .name("sb-analyze-main".into())
        .stack_size(32 * 1024 * 1024);
    let handler = builder
        .spawn(move || match run(&cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err @ AnalyticsError::UnknownReport(_)) => {
                eprintln!("error: {err}");
                ExitCode::from(2)
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        })
        .expect("spawn sb-analyze executor thread");
    handler.join().unwrap_or(ExitCode::FAILURE)
}

fn read_narrative_spec<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, AnalyticsError> {
    // Check the bytes actually read even when the file grows after opening.
    const SPEC_LIMIT: usize = 65_536;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(65_537)
        .read_to_end(&mut bytes)?;
    if bytes.len() > SPEC_LIMIT {
        return Err(AnalyticsError::BadParam {
            name: "spec".to_owned(),
            reason: "specification exceeds 65,536 bytes".to_owned(),
        });
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn emit_narrative_verdict(
    report: &impl serde::Serialize,
    passed: bool,
    path: Option<&Path>,
    databases: &[PathBuf],
    spec: &Path,
) -> Result<(), AnalyticsError> {
    let payload = serde_json::to_string_pretty(report)?;
    if let Some(path) = path {
        report_output::publish(&[(path, payload.as_bytes())], databases, Some(spec))?;
    }
    println!("{payload}");
    if passed {
        Ok(())
    } else {
        Err(AnalyticsError::NarrativeBudgetFailed)
    }
}

fn run(cli: &Cli) -> Result<(), AnalyticsError> {
    let registry = Registry::builtin();
    let db = cli.db.display().to_string();
    let databases = std::slice::from_ref(&cli.db);
    let open_reader = || {
        cli.run_id.map_or_else(
            || StorageReader::open_finished(&db),
            |run_id| StorageReader::open_finished_for_run(&db, run_id),
        )
    };
    let open_context = || {
        cli.run_id.map_or_else(
            || ReaderCtx::open(&db),
            |run_id| ReaderCtx::open_for_run(&db, run_id),
        )
    };

    match &cli.command {
        Command::List => {
            println!("available reports:");
            for (name, desc) in registry.list() {
                println!("  {name:<22} {desc}");
            }
            Ok(())
        }
        Command::Run {
            report,
            params,
            json,
            md,
        } => {
            let paths: Vec<_> = json.iter().chain(md.iter()).map(PathBuf::as_path).collect();
            report_output::preflight(&paths, databases, None)?;
            let cx = open_context()?;
            let params = ReportParams::from_pairs(params.iter().cloned())?;
            let output = registry.run(report, &cx, &params)?;

            let payload = json
                .as_ref()
                .map(|_| serde_json::to_vec_pretty(&output))
                .transpose()?;
            let mut outputs = Vec::new();
            if let (Some(path), Some(bytes)) = (json, &payload) {
                outputs.push((path.as_path(), bytes.as_slice()));
            }
            if let Some(path) = md {
                outputs.push((path.as_path(), output.human_md.as_bytes()));
            }
            report_output::publish(
                &outputs,
                &output.input_databases,
                output.input_spec.as_deref(),
            )?;
            if let Some(path) = json {
                tracing::info!(path = %path.display(), "machine payload written");
            }
            if let Some(path) = md {
                tracing::info!(path = %path.display(), "markdown written");
            }
            println!("{}", output.human_md);
            Ok(())
        }
        Command::VerifyNarrative {
            island_id,
            all_islands,
            json,
            md,
        } => {
            let reader = open_reader()?;
            let (payload, markdown, verdict) = if *all_islands {
                let result = verify_archipelago_narrative(&reader)?;
                (
                    serde_json::to_vec_pretty(&result)?,
                    result.markdown(),
                    result.require_equivalent(),
                )
            } else if let Some(island_id) = island_id {
                let scoped = verify_island_narrative(
                    &reader,
                    scriptbots_core::rng_domains::IslandId(*island_id),
                )?;
                let verdict = scoped.require_equivalent();
                (
                    serde_json::to_vec_pretty(&scoped)?,
                    scoped.markdown(),
                    verdict,
                )
            } else {
                let comparison = verify_narrative(&reader)?;
                let verdict = comparison.require_equivalent();
                (
                    serde_json::to_vec_pretty(&comparison)?,
                    comparison.markdown(),
                    verdict,
                )
            };
            let mut outputs = Vec::new();
            if let Some(path) = json {
                outputs.push((path.as_path(), payload.as_slice()));
            }
            if let Some(path) = md {
                outputs.push((path.as_path(), markdown.as_bytes()));
            }
            report_output::publish(&outputs, &[PathBuf::from(&db)], None)?;
            println!("{markdown}");
            tracing::info!(
                run_id = %reader.run_id(),
                island_id = ?island_id,
                all_islands = *all_islands,
                equivalent = verdict.is_ok(),
                "complete saved narrative comparison finished"
            );
            verdict?;
            Ok(())
        }
        Command::VerifyNarrativeBudget { spec, json } => {
            let budget = read_narrative_spec(spec)?;
            let report = scriptbots_analytics::narrative_budget::verify_narrative_budget(
                &open_reader()?,
                &budget,
            )?;
            emit_narrative_verdict(
                &report,
                report.passed,
                json.as_deref(),
                &[PathBuf::from(&db)],
                spec,
            )
        }
        Command::VerifyNarrativeCohort { spec, json } => {
            if cli.run_id.is_some() {
                return Err(AnalyticsError::BadParam {
                    name: "run-id".to_owned(),
                    reason: "cohort members each specify their run ID".to_owned(),
                });
            }
            let cohort = read_narrative_spec(spec)?;
            let directory = spec.parent().unwrap_or(Path::new("."));
            let report = scriptbots_analytics::narrative_budget::cohort::verify_cohort(
                &cohort, &cli.db, directory,
            )?;
            let mut databases = cohort.database_paths(&cli.db, directory);
            if !databases.contains(&cli.db) {
                databases.push(cli.db.clone());
            }
            emit_narrative_verdict(&report, report.passed, json.as_deref(), &databases, spec)
        }
        Command::Export {
            out_dir,
            format,
            tables,
            verify,
        } => {
            let reader = open_reader()?;
            export_tables(&reader, *format, tables, out_dir, *verify, databases)
        }
        Command::Summarize {
            epoch_size,
            rolling_window,
            out_dir,
            json,
            md,
        } => {
            let mut destinations = Vec::new();
            if let Some(dir) = out_dir {
                destinations.push((dir.join("summary.json"), true));
                destinations.push((dir.join("summary.md"), false));
            }
            if let Some(path) = json {
                destinations.push((path.clone(), true));
            }
            if let Some(path) = md {
                destinations.push((path.clone(), false));
            }
            let paths: Vec<_> = destinations
                .iter()
                .map(|(path, _)| path.as_path())
                .collect();
            report_output::preflight(&paths, databases, None)?;
            let reader = open_reader()?;
            let summary = summarize_run(&reader, *epoch_size, *rolling_window)?;
            let payload = serde_json::to_vec_pretty(&summary)?;
            let outputs: Vec<_> = destinations
                .iter()
                .map(|(path, json)| {
                    (
                        path.as_path(),
                        if *json {
                            payload.as_slice()
                        } else {
                            summary.markdown_table.as_bytes()
                        },
                    )
                })
                .collect();
            report_output::publish(&outputs, databases, None)?;
            for (path, _) in &destinations {
                tracing::info!(path = %path.display(), "summary written");
            }

            println!("{}", summary.markdown_table);
            Ok(())
        }
        Command::ExportGraph {
            graph,
            format,
            params,
            out,
        } => {
            let paths: Vec<_> = out.iter().map(PathBuf::as_path).collect();
            report_output::preflight(&paths, databases, None)?;
            let cx = open_context()?;
            let text = graph_export_text(&cx, *graph, *format, params)?;

            if let Some(path) = out {
                report_output::publish(&[(path.as_path(), text.as_bytes())], databases, None)?;
                tracing::info!(path = %path.display(), "graph exported");
            } else {
                print!("{text}");
            }
            Ok(())
        }
    }
}

fn export_tables(
    reader: &StorageReader,
    format: AnalyticsExportFormat,
    tables: &[String],
    out_dir: &Path,
    verify: bool,
    databases: &[PathBuf],
) -> Result<(), AnalyticsError> {
    let target_tables = if tables.is_empty() {
        ExportTable::ALL.to_vec()
    } else {
        let mut parsed = Vec::new();
        for t in tables {
            match t.to_lowercase().as_str() {
                "run" => parsed.push(ExportTable::Run),
                "agent" | "agents" => parsed.push(ExportTable::Agent),
                "lineage" | "lineage_edges" => parsed.push(ExportTable::Lineage),
                "event" | "events" | "replay_events" => parsed.push(ExportTable::Event),
                "metric" | "metrics" => parsed.push(ExportTable::Metric),
                other => {
                    return Err(AnalyticsError::BadParam {
                        name: "tables".into(),
                        reason: format!("Unknown table '{other}'"),
                    });
                }
            }
        }
        parsed
    };

    let run_id = reader.run_id();
    let targets: Vec<_> = target_tables
        .iter()
        .map(|table| {
            out_dir.join(format!(
                "{run_id}_{}.{}",
                table.as_str(),
                format.extension()
            ))
        })
        .collect();
    let paths: Vec<_> = targets.iter().map(PathBuf::as_path).collect();
    report_output::preflight(&paths, databases, None)?;

    // Table writers stream to an isolated directory. Only complete, optionally
    // verified files reach user destinations, through the same input protection
    // as every other report. This also preserves earlier exports on a late error.
    let staging = tempfile::tempdir()?;
    let mut artifacts = Vec::with_capacity(target_tables.len());
    for &table in &target_tables {
        artifacts.push(export_database_table(
            reader,
            table,
            format,
            staging.path(),
            verify,
        )?);
    }
    let outputs: Vec<_> = targets
        .iter()
        .zip(&artifacts)
        .map(|(target, source)| (target.as_path(), source.as_path()))
        .collect();
    report_output::publish_files(&outputs, databases)?;
    println!(
        "exporting {} table(s) to {:?} format in {}",
        target_tables.len(),
        format,
        out_dir.display()
    );

    for (table, path) in target_tables.iter().zip(&targets) {
        println!("  ✓ exported {} -> {}", table.as_str(), path.display());
    }

    if verify {
        println!("all exported files verified successfully.");
    }
    Ok(())
}

fn graph_export_text(
    cx: &ReaderCtx,
    graph: ExportGraphKind,
    format: ExportGraphFormat,
    params: &[String],
) -> Result<String, AnalyticsError> {
    if graph != ExportGraphKind::Interaction && !params.is_empty() {
        return Err(AnalyticsError::BadParam {
            name: "params".to_owned(),
            reason: "graph selection parameters apply to interaction exports".to_owned(),
        });
    }
    match (graph, format) {
        (ExportGraphKind::Lineage, ExportGraphFormat::Graphml) => {
            let births = cx.reader.load_ancestry_births()?;
            let (digraph, _) = scriptbots_analytics::build_lineage_digraph(&births);
            scriptbots_analytics::export_digraph_graphml(&digraph)
        }
        (ExportGraphKind::Lineage, ExportGraphFormat::Edgelist) => {
            let births = cx.reader.load_ancestry_births()?;
            let (digraph, _) = scriptbots_analytics::build_lineage_digraph(&births);
            scriptbots_analytics::export_digraph_edgelist(&digraph)
        }
        (ExportGraphKind::Dynasty, ExportGraphFormat::Graphml) => {
            let births = cx.reader.load_ancestry_births()?;
            let (digraph, _) = scriptbots_analytics::build_lineage_digraph(&births);
            let undirected = digraph.to_undirected();
            scriptbots_analytics::export_graph_graphml(&undirected)
        }
        (ExportGraphKind::Dynasty, ExportGraphFormat::Edgelist) => {
            let births = cx.reader.load_ancestry_births()?;
            let (digraph, _) = scriptbots_analytics::build_lineage_digraph(&births);
            let undirected = digraph.to_undirected();
            scriptbots_analytics::export_graph_edgelist(&undirected)
        }
        (ExportGraphKind::Interaction, format) => {
            let params = ReportParams::from_pairs(params.iter().cloned())?;
            let (interactions, evidence) =
                scriptbots_analytics::load_interaction_graph_input(cx, &params)?;
            let (digraph, _, _) = scriptbots_analytics::build_interaction_digraph(&interactions)?;
            let format = match format {
                ExportGraphFormat::Graphml => scriptbots_analytics::InteractionGraphFormat::GraphMl,
                ExportGraphFormat::Edgelist => {
                    scriptbots_analytics::InteractionGraphFormat::EdgeList
                }
            };
            scriptbots_analytics::export_interaction_graph(&digraph, &evidence, format)
        }
    }
}
