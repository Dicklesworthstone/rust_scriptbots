//! Unified narrative search reader facade and contracts (bd-16g.2.7).
//!
//! Exposes bounded full-text (FTS5 + BM25) search and chronological tick window
//! retrieval across all scriptbots-app surfaces: CLI, REST, FastMCP, and the TUI rail.

use std::{collections::BTreeMap, path::Path};

use scriptbots_core::{narrative::EventRecord, rng_domains::IslandId};
use scriptbots_runtime::RunId;
use scriptbots_storage::{
    IslandCatalogPage, NarrativeHit, RecentTickPage, RunCatalogEntry, StorageError, StorageReader,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use utoipa::{IntoParams, ToSchema};

/// Hard upper bound on search query length in bytes.
pub const MAX_NARRATIVE_QUERY_BYTES: usize = 1024;
/// Hard upper bound on returned search or around page rows.
pub const MAX_NARRATIVE_PAGE_LIMIT: usize = 4096;
/// Default page size when limit is unspecified.
pub const DEFAULT_NARRATIVE_PAGE_LIMIT: usize = 32;
/// Hard upper bound on the chronological half-window size in ticks.
pub const MAX_NARRATIVE_AROUND_WINDOW: u64 = 10_000;
/// Default chronological half-window size when unspecified.
pub const DEFAULT_NARRATIVE_AROUND_WINDOW: u64 = 100;

/// Wire contract for discovery of stored run identities.
pub const NARRATIVE_RUN_CATALOG_SCHEMA: &str = "scriptbots.narrative-run-catalog.v1";
/// Maximum number of validated run identities returned by one request.
pub const MAX_NARRATIVE_RUN_CATALOG_LIMIT: usize = 32;
/// Default number of validated run identities returned by one request.
pub const DEFAULT_NARRATIVE_RUN_CATALOG_LIMIT: usize = 16;
/// Maximum serialized size of a complete catalog page, including escaped metadata.
pub const MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES: usize = 65_536;

/// Discover runs before selecting one for historical narrative investigation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, ToSchema, IntoParams)]
#[serde(deny_unknown_fields)]
pub struct NarrativeRunCatalogQuery {
    /// Page size from 1 through 32, default 16.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// Exclusive descending key: 16 lowercase hex timestamp digits, ':', then run ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

/// Validated stored manifest metadata, without a completion or durability claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct NarrativeRunCatalogEntryDto {
    /// Canonical nonzero stored identity, as 32 lowercase hexadecimal characters.
    pub run_id: String,
    /// Version of the validated manifest representation stored for this run.
    pub manifest_schema_version: u16,
    /// Experiment identity declared by the stored manifest, when present.
    pub experiment_id: Option<String>,
    /// Experiment variant declared by the stored manifest, when present.
    pub variant_id: Option<String>,
    /// Scenario identity declared by the stored manifest.
    pub scenario_id: String,
    /// Scenario version declared by the stored manifest.
    pub scenario_version: u16,
    /// Exact unsigned decimal metadata; represented as text to avoid browser rounding.
    pub started_at_unix_ms: String,
    /// What the stored manifest declares, not a new independent reproduction check.
    pub reproducible_declared: bool,
}

impl From<RunCatalogEntry> for NarrativeRunCatalogEntryDto {
    fn from(entry: RunCatalogEntry) -> Self {
        Self {
            run_id: entry.run_id.to_string(),
            manifest_schema_version: entry.manifest_schema_version,
            experiment_id: entry.experiment_id,
            variant_id: entry.variant_id,
            scenario_id: entry.scenario_id,
            scenario_version: entry.scenario_version,
            started_at_unix_ms: entry.started_at_unix_ms.to_string(),
            reproducible_declared: entry.reproducible,
        }
    }
}

/// A result-bounded observation of the attached database's validated run catalog.
///
/// Rows are newest launch first, with descending run ID resolving equal timestamps.
/// Each request observes storage independently; this is not a frozen whole-catalog
/// snapshot, and presence does not assert narrative events or completed science.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct NarrativeRunCatalogDto {
    /// Wire contract identifier for this catalog representation.
    pub schema: String,
    /// Validated manifest metadata in descending launch-time and run-ID order.
    pub runs: Vec<NarrativeRunCatalogEntryDto>,
    /// Present only after storage observed another row beyond the returned page.
    pub next_cursor: Option<String>,
}

/// Wire contract for discovering recorded islands within one selected run.
pub const NARRATIVE_ISLAND_CATALOG_SCHEMA: &str = "scriptbots.narrative-island-catalog.v1";
/// Maximum identities returned in an island page; aligned with the runtime capacity.
pub const MAX_NARRATIVE_ISLAND_CATALOG_LIMIT: usize = scriptbots_runtime::MAX_ISLANDS;
/// Default number of recorded islands returned by one request.
pub const DEFAULT_NARRATIVE_ISLAND_CATALOG_LIMIT: usize = 16;
/// Maximum encoded island catalog response, including escaped labels.
pub const MAX_NARRATIVE_ISLAND_CATALOG_RESPONSE_BYTES: usize = 65_536;

/// Discover recorded island identities without loading their full configurations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, ToSchema, IntoParams)]
#[serde(deny_unknown_fields)]
pub struct NarrativeIslandCatalogQuery {
    /// Exact stored run ID; required when the attached database has multiple runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Exclusive ascending island ID returned by the preceding page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_island_id: Option<u32>,
    /// Number of islands to return, from 1 through the runtime island capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// Retained metadata and row counts for one island; counts do not certify durability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct NarrativeIslandCatalogEntryDto {
    /// Exact unsigned identity of the recorded island.
    pub island_id: u32,
    /// Recorded configuration label, bounded to 512 UTF-8 bytes, when available.
    pub label: Option<String>,
    /// Whether an island configuration record is retained.
    pub configured: bool,
    /// Exact decimal count of retained tick summary rows, not elapsed simulation ticks.
    pub tick_count: String,
    /// Exact decimal count of retained metric rows.
    pub metric_count: String,
    /// Exact decimal count of retained narrative rows.
    pub narrative_count: String,
    /// Earliest observed tick across retained summaries, metrics and narrative rows.
    pub first_tick: Option<String>,
    /// Latest observed tick across the same retained evidence.
    pub last_tick: Option<String>,
}

/// One transaction's bounded observation, ordered by ascending island ID.
/// Separate page requests can observe changes in a live database.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
pub struct NarrativeIslandCatalogDto {
    /// Versioned wire contract identifier.
    pub schema: String,
    /// Actual selected stored run, as canonical nonzero lowercase hexadecimal.
    pub run_id: String,
    /// Recorded identities and evidence, ordered by ascending island ID.
    pub islands: Vec<NarrativeIslandCatalogEntryDto>,
    /// Last returned identity, present only when another row was observed.
    pub next_after_island_id: Option<u32>,
    /// Whether a lookahead row proved that this page omitted later identities.
    pub truncated: bool,
}

impl From<IslandCatalogPage> for NarrativeIslandCatalogDto {
    fn from(page: IslandCatalogPage) -> Self {
        Self {
            schema: NARRATIVE_ISLAND_CATALOG_SCHEMA.to_owned(),
            run_id: page.run_id.to_string(),
            islands: page
                .islands
                .into_iter()
                .map(|entry| NarrativeIslandCatalogEntryDto {
                    island_id: entry.island_id.0,
                    label: entry.label,
                    configured: entry.configured,
                    tick_count: entry.tick_count.to_string(),
                    metric_count: entry.metric_count.to_string(),
                    narrative_count: entry.narrative_count.to_string(),
                    first_tick: entry.first_tick.map(|tick| tick.to_string()),
                    last_tick: entry.last_tick.map(|tick| tick.to_string()),
                })
                .collect(),
            next_after_island_id: page.next_after_island_id.map(|island| island.0),
            truncated: page.truncated,
        }
    }
}

/// Versioned retained population-summary contract, independent of live snapshots.
pub const NARRATIVE_POPULATION_SCHEMA: &str = "scriptbots.narrative-population.v2";
/// Maximum retained summary rows in one population-history response.
pub const MAX_NARRATIVE_POPULATION_LIMIT: usize = 256;
/// Default number of newest recorded summaries to inspect.
pub const DEFAULT_NARRATIVE_POPULATION_LIMIT: usize = 64;
/// Complete encoded response ceiling; this does not bound SQL execution time.
pub const MAX_NARRATIVE_POPULATION_RESPONSE_BYTES: usize = 128 * 1024;

/// Select exactly one recorded population, even for a single-run database.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema, IntoParams)]
#[serde(deny_unknown_fields)]
pub struct NarrativePopulationQuery {
    /// Required canonical nonzero stored run identity.
    pub run_id: String,
    /// Required recorded island; zero is an explicit selection.
    pub island_id: u32,
    /// Number of newest summaries, from 1 through 256, default 64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// Inclusive maximum recorded tick as a canonical decimal u64; omit for the latest window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub through_tick: Option<String>,
}

/// One recorded summary. Integer science uses exact decimal strings on every transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct NarrativePopulationTickDto {
    /// Actual recorded tick, without interpolation across summary cadence gaps.
    pub tick: String,
    /// Recorded epoch as an exact unsigned decimal integer.
    pub epoch: String,
    /// Whether the world was closed in this recorded summary.
    pub closed: bool,
    /// Number of living agents in the recorded summary.
    pub agent_count: String,
    /// Births reported by this summary, not an accumulated interval total.
    pub births: String,
    /// Deaths reported by this summary, not an accumulated interval total.
    pub deaths: String,
    /// Finite total energy observed at this tick.
    pub total_energy: f64,
    /// Finite mean energy observed at this tick.
    pub average_energy: f64,
    /// Finite mean health observed at this tick.
    pub average_health: f64,
}

/// Newest observed summaries, ordered chronologically with cadence gaps preserved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct NarrativePopulationDto {
    /// Versioned wire representation.
    pub schema: String,
    /// Exact selected nonzero run identity in lowercase hexadecimal.
    pub run_id: String,
    /// Exact selected island identity, including island zero.
    pub island_id: u32,
    /// Requested maximum number of newest retained summary rows.
    pub row_limit: usize,
    /// Exact requested inclusive upper tick bound, null for the latest window.
    #[serde(deserialize_with = "deserialize_required_population_tick")]
    #[schema(required = true)]
    pub through_tick: Option<String>,
    /// True only when storage observed an omitted older summary.
    pub truncated: bool,
    /// Inclusive upper bound for the next older window, null without actual older lookahead.
    #[serde(deserialize_with = "deserialize_required_population_tick")]
    #[schema(required = true)]
    pub next_through_tick: Option<String>,
    /// Actual retained summaries in strictly increasing tick order.
    pub ticks: Vec<NarrativePopulationTickDto>,
}

// A response must explicitly supply null for an absent bound or continuation. Unlike
// optional query input, a missing response member must not silently become None.
fn deserialize_required_population_tick<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer)
}

impl NarrativePopulationDto {
    fn from_page(page: RecentTickPage, through_tick: Option<String>) -> Self {
        let next_through_tick = if page.truncated {
            page.ticks.first().and_then(|row| row.tick.checked_sub(1))
                .map(|tick| tick.to_string())
        } else {
            None
        };
        Self {
            schema: NARRATIVE_POPULATION_SCHEMA.to_owned(),
            run_id: page.run_id.to_string(),
            island_id: page.island_id.0,
            row_limit: page.row_limit,
            through_tick,
            truncated: page.truncated,
            next_through_tick,
            ticks: page.ticks.into_iter().map(|row| NarrativePopulationTickDto {
                tick: row.tick.to_string(),
                epoch: row.epoch.to_string(),
                closed: row.closed,
                agent_count: row.agent_count.to_string(),
                births: row.births.to_string(),
                deaths: row.deaths.to_string(),
                total_energy: row.total_energy,
                average_energy: row.average_energy,
                average_health: row.average_health,
            }).collect(),
        }
    }
}

/// Input parameters for a full-text narrative search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema, IntoParams)]
pub struct NarrativeSearchQuery {
    /// Full-text search query string (e.g. "population", "extinction", "drought").
    pub query: String,
    /// Optional inclusive lower tick bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_tick: Option<u64>,
    /// Optional exclusive upper tick bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_tick: Option<u64>,
    /// Optional maximum number of hits (capped at 4096, default 32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// Stored run to query, as exactly 32 lowercase hexadecimal characters.
    /// Required for multi-run databases; an explicit selection never uses live memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Optional island within the stored run. An explicit selection requires storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub island_id: Option<u32>,
}

/// Input parameters for a chronological narrative window query around a tick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema, IntoParams)]
pub struct NarrativeAroundQuery {
    /// Center tick for the chronological event window.
    pub tick: u64,
    /// Half-window size in ticks (capped at 10000, default 100).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u64>,
    /// Stored run to query, as exactly 32 lowercase hexadecimal characters.
    /// Required for multi-run databases; an explicit selection never uses live memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Optional island within the stored run. Live snapshots do not carry island identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub island_id: Option<u32>,
}

/// Standardized event hit DTO returned uniformly by REST, MCP, and CLI surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct NarrativeSearchHitDto {
    /// The simulation tick the event occurred at.
    pub tick: u64,
    /// Categorical event kind string (e.g. "population_crash", "extinction").
    pub kind: String,
    /// Detector metric, which distinguishes events with the same tick and kind.
    pub metric: String,
    /// Persisted source island; unknown for an unscoped live snapshot.
    #[serde(default)]
    pub island_id: Option<u32>,
    /// Detector severity score in [0.0, 1.0].
    pub severity: f32,
    /// Deterministic templated narrative prose describing the event.
    pub human_text: String,
    /// BM25 ranking score for full-text search (lower is more relevant; None for around queries).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

impl From<NarrativeHit> for NarrativeSearchHitDto {
    fn from(hit: NarrativeHit) -> Self {
        Self {
            tick: hit.tick().0,
            kind: hit.kind().as_str().to_string(),
            metric: hit.event().identity().metric().to_string(),
            island_id: Some(hit.event().identity().island().0),
            severity: hit.severity(),
            human_text: hit.human_text().to_string(),
            score: hit.rank(),
        }
    }
}

impl From<&EventRecord> for NarrativeSearchHitDto {
    fn from(record: &EventRecord) -> Self {
        Self {
            tick: record.tick.0,
            kind: record.kind.as_str().to_string(),
            metric: record.metric.clone(),
            island_id: None,
            severity: record.severity,
            human_text: record.human_text.clone(),
            score: None,
        }
    }
}

/// Typed validation and storage errors for narrative query processing.
#[derive(Debug, Error)]
pub enum NarrativeSearchError {
    #[error("narrative query must not be empty")]
    EmptyQuery,

    #[error("narrative query must contain non-whitespace text")]
    WhitespaceQuery,

    #[error("narrative query length {length} exceeds maximum {max} bytes")]
    QueryTooLong { length: usize, max: usize },

    #[error("narrative query contains forbidden NUL byte")]
    NulByte,

    #[error("from_tick ({from}) must be less than or equal to to_tick ({to})")]
    InvalidTickRange { from: u64, to: u64 },

    #[error("requested limit {limit} exceeds maximum allowable {max}")]
    LimitTooLarge { limit: usize, max: usize },

    #[error("requested window {window} exceeds maximum allowable {max}")]
    WindowTooLarge { window: u64, max: u64 },

    #[error("run_id must be exactly 32 lowercase hexadecimal characters")]
    InvalidRunId,

    #[error("run catalog limit {limit} must be between 1 and {max}")]
    InvalidCatalogLimit { limit: usize, max: usize },

    #[error("island catalog limit {limit} must be between 1 and {max}")]
    InvalidIslandCatalogLimit { limit: usize, max: usize },

    #[error("invalid island catalog response: {0}")]
    InvalidIslandCatalogResponse(String),

    #[error("population history limit {limit} must be between 1 and {max}")]
    InvalidPopulationLimit { limit: usize, max: usize },

    #[error("population history through_tick must be a canonical unsigned decimal u64")]
    InvalidPopulationThroughTick,

    #[error("invalid population history response: {0}")]
    InvalidPopulationResponse(String),

    #[error("run catalog cursor must be 16 lowercase hex timestamp digits, ':', and a nonzero 32-digit lowercase hex run ID")]
    InvalidCatalogCursor,

    #[error("run catalog response is {bytes} bytes, exceeding {max}; request a smaller limit")]
    CatalogResponseTooLarge { bytes: usize, max: usize },

    #[error("unable to encode run catalog response: {0}")]
    CatalogEncoding(String),

    #[error("storage unavailable for narrative search: {0}")]
    StorageUnavailable(String),

    #[error("storage query failed: {0}")]
    Storage(#[from] StorageError),
}

/// Validated search components: (clean_query, optional_tick_range, limit, selected_run).
pub type ValidatedSearchQuery = (String, Option<(u64, u64)>, usize, Option<RunId>);

fn parse_selected_run(value: Option<&str>) -> Result<Option<RunId>, NarrativeSearchError> {
    value
        .map(str::parse)
        .transpose()
        .map_err(|_| NarrativeSearchError::InvalidRunId)
}

/// Validate the run catalog request before opening a file or starting network work.
pub fn validate_run_catalog_query(
    query: &NarrativeRunCatalogQuery,
) -> Result<(usize, Option<(u64, RunId)>), NarrativeSearchError> {
    let limit = query.limit.unwrap_or(DEFAULT_NARRATIVE_RUN_CATALOG_LIMIT);
    if !(1..=MAX_NARRATIVE_RUN_CATALOG_LIMIT).contains(&limit) {
        return Err(NarrativeSearchError::InvalidCatalogLimit {
            limit,
            max: MAX_NARRATIVE_RUN_CATALOG_LIMIT,
        });
    }
    let before = query
        .cursor
        .as_deref()
        .map(|cursor| {
            let bytes = cursor.as_bytes();
            if bytes.len() != 49
                || bytes[16] != b':'
                || !bytes[..16]
                    .iter()
                    .chain(bytes[17..].iter())
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
            {
                return Err(NarrativeSearchError::InvalidCatalogCursor);
            }
            let started_at = u64::from_str_radix(&cursor[..16], 16)
                .map_err(|_| NarrativeSearchError::InvalidCatalogCursor)?;
            let run_id = cursor[17..]
                .parse::<RunId>()
                .map_err(|_| NarrativeSearchError::InvalidCatalogCursor)?;
            if run_id.get() == 0 {
                return Err(NarrativeSearchError::InvalidCatalogCursor);
            }
            Ok((started_at, run_id))
        })
        .transpose()?;
    Ok((limit, before))
}

fn run_catalog_cursor(entry: &RunCatalogEntry) -> String {
    format!("{:016x}:{}", entry.started_at_unix_ms, entry.run_id)
}

fn run_catalog_response(
    mut entries: Vec<RunCatalogEntry>,
    limit: usize,
) -> Result<NarrativeRunCatalogDto, NarrativeSearchError> {
    let next_cursor = if entries.len() > limit {
        entries.truncate(limit);
        entries.last().map(run_catalog_cursor)
    } else {
        None
    };
    let page = NarrativeRunCatalogDto {
        schema: NARRATIVE_RUN_CATALOG_SCHEMA.to_owned(),
        runs: entries.into_iter().map(NarrativeRunCatalogEntryDto::from).collect(),
        next_cursor,
    };
    let bytes = serde_json::to_vec(&page)
        .map_err(|error| NarrativeSearchError::CatalogEncoding(error.to_string()))?;
    if bytes.len() > MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES {
        return Err(NarrativeSearchError::CatalogResponseTooLarge {
            bytes: bytes.len(),
            max: MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES,
        });
    }
    Ok(page)
}

/// Discover explicit stored run identities without selecting a live-world fallback.
///
/// This read-only metadata operation does not advance a world, acquire host
/// ownership or qualify a run as finished. Call it on the existing bounded data
/// work lane. The page and encoded-response caps do not impose a database deadline.
pub fn execute_narrative_run_catalog(
    database_path: Option<&Path>,
    query: NarrativeRunCatalogQuery,
) -> Result<NarrativeRunCatalogDto, NarrativeSearchError> {
    let (limit, before) = validate_run_catalog_query(&query)?;
    let path = database_path.filter(|path| path.is_file()).ok_or_else(|| {
        NarrativeSearchError::StorageUnavailable(
            "run discovery requires an accessible database file; live snapshots cannot identify retained runs"
                .to_owned(),
        )
    })?;
    let path = path.to_str().ok_or_else(|| {
        NarrativeSearchError::StorageUnavailable("database path is not valid UTF-8".to_owned())
    })?;
    let entries = StorageReader::catalog_page_after(path, before, limit + 1)?;
    run_catalog_response(entries, limit)
}

/// Validate island selection before any file or network access.
pub fn validate_island_catalog_query(
    query: &NarrativeIslandCatalogQuery,
) -> Result<(usize, Option<RunId>), NarrativeSearchError> {
    let limit = query.limit.unwrap_or(DEFAULT_NARRATIVE_ISLAND_CATALOG_LIMIT);
    if !(1..=MAX_NARRATIVE_ISLAND_CATALOG_LIMIT).contains(&limit) {
        return Err(NarrativeSearchError::InvalidIslandCatalogLimit {
            limit,
            max: MAX_NARRATIVE_ISLAND_CATALOG_LIMIT,
        });
    }
    let run_id = parse_selected_run(query.run_id.as_deref())?;
    if run_id.is_some_and(|run| run.get() == 0) {
        return Err(NarrativeSearchError::InvalidRunId);
    }
    Ok((limit, run_id))
}

/// Check the same scope, ordering and continuation contract for local and remote pages.
pub fn validate_island_catalog_response(
    page: &NarrativeIslandCatalogDto,
    query: &NarrativeIslandCatalogQuery,
) -> Result<(), NarrativeSearchError> {
    let (limit, selected_run) = validate_island_catalog_query(query)?;
    let invalid = |reason: &str| {
        NarrativeSearchError::InvalidIslandCatalogResponse(reason.to_owned())
    };
    let run = page
        .run_id
        .parse::<RunId>()
        .map_err(|_| invalid("malformed run identity"))?;
    if run.get() == 0 || selected_run.is_some_and(|selected| selected != run) {
        return Err(invalid("page belongs to a different or zero run"));
    }
    if page.schema != NARRATIVE_ISLAND_CATALOG_SCHEMA || page.islands.len() > limit {
        return Err(invalid("unsupported schema or excessive page length"));
    }
    let mut previous = query.after_island_id;
    for entry in &page.islands {
        if previous.is_some_and(|id| entry.island_id <= id) {
            return Err(invalid("island identities repeat, are unordered or precede the cursor"));
        }
        previous = Some(entry.island_id);
        if entry.configured != entry.label.is_some()
            || entry.label.as_ref().is_some_and(|label| {
                label.len() > scriptbots_storage::MAX_ISLAND_CATALOG_LABEL_BYTES
                    || label.chars().any(char::is_control)
            })
        {
            return Err(invalid("island label is unbounded, contains controls or disagrees with configuration evidence"));
        }
        let decimal = |text: &str| -> Result<u64, NarrativeSearchError> {
            let value = text
                .parse::<u64>()
                .map_err(|_| invalid("invalid decimal evidence"))?;
            if value.to_string() != text {
                return Err(invalid("noncanonical decimal evidence"));
            }
            Ok(value)
        };
        let counts = [
            decimal(&entry.tick_count)?,
            decimal(&entry.metric_count)?,
            decimal(&entry.narrative_count)?,
        ];
        let observed = counts.into_iter().any(|count| count > 0);
        let first = entry.first_tick.as_deref().map(decimal).transpose()?;
        let last = entry.last_tick.as_deref().map(decimal).transpose()?;
        if (!entry.configured && !observed)
            || first.is_some() != observed
            || last.is_some() != observed
            || first.zip(last).is_some_and(|(first, last)| first > last)
        {
            return Err(invalid("identity or tick range has no consistent retained evidence"));
        }
    }
    if page.truncated != page.next_after_island_id.is_some()
        || (page.truncated
            && (page.islands.len() != limit
                || page.next_after_island_id != page.islands.last().map(|entry| entry.island_id)
                || page.next_after_island_id == Some(u32::MAX)))
    {
        return Err(invalid("continuation is inconsistent with the observed page"));
    }
    let bytes = serde_json::to_vec(page)
        .map_err(|error| NarrativeSearchError::CatalogEncoding(error.to_string()))?;
    if bytes.len() > MAX_NARRATIVE_ISLAND_CATALOG_RESPONSE_BYTES {
        return Err(NarrativeSearchError::CatalogResponseTooLarge {
            bytes: bytes.len(),
            max: MAX_NARRATIVE_ISLAND_CATALOG_RESPONSE_BYTES,
        });
    }
    Ok(())
}

/// Discover configured or observed islands in one run, without a live-memory fallback.
/// Result limits and response caps do not impose a database execution deadline.
pub fn execute_narrative_island_catalog(
    database_path: Option<&Path>,
    query: NarrativeIslandCatalogQuery,
) -> Result<NarrativeIslandCatalogDto, NarrativeSearchError> {
    let (limit, run_id) = validate_island_catalog_query(&query)?;
    let reader = open_narrative_reader(database_path, run_id, None)?.ok_or_else(|| {
        NarrativeSearchError::StorageUnavailable(
            "island discovery requires a recorded database; live snapshots cannot identify retained islands"
                .to_owned(),
        )
    })?;
    let page = reader
        .island_catalog(limit, query.after_island_id.map(IslandId))?
        .into();
    validate_island_catalog_response(&page, &query)?;
    Ok(page)
}

/// Refuse ambiguous scope and excessive work before opening storage or contacting a peer.
pub fn validate_population_query(
    query: &NarrativePopulationQuery,
) -> Result<(usize, RunId, Option<u64>), NarrativeSearchError> {
    let limit = query.limit.unwrap_or(DEFAULT_NARRATIVE_POPULATION_LIMIT);
    if !(1..=MAX_NARRATIVE_POPULATION_LIMIT).contains(&limit) {
        return Err(NarrativeSearchError::InvalidPopulationLimit {
            limit,
            max: MAX_NARRATIVE_POPULATION_LIMIT,
        });
    }
    let run_id = query.run_id.parse::<RunId>()
        .map_err(|_| NarrativeSearchError::InvalidRunId)?;
    if run_id.get() == 0 {
        return Err(NarrativeSearchError::InvalidRunId);
    }
    let through_tick = query.through_tick.as_ref().map(|text| {
        let tick = text.parse::<u64>()
            .map_err(|_| NarrativeSearchError::InvalidPopulationThroughTick)?;
        if tick.to_string() != *text {
            return Err(NarrativeSearchError::InvalidPopulationThroughTick);
        }
        Ok(tick)
    }).transpose()?;
    Ok((limit, run_id, through_tick))
}

/// Validate scope, exact identities, sample ordering and omission evidence for every consumer.
pub fn validate_population_response(
    page: &NarrativePopulationDto,
    query: &NarrativePopulationQuery,
) -> Result<(), NarrativeSearchError> {
    let (limit, run_id, through_tick) = validate_population_query(query)?;
    let invalid = |reason: &str| NarrativeSearchError::InvalidPopulationResponse(reason.to_owned());
    if page.schema != NARRATIVE_POPULATION_SCHEMA || page.run_id != run_id.to_string()
        || page.island_id != query.island_id || page.row_limit != limit
        || page.through_tick != query.through_tick
        || page.ticks.len() > limit || (page.truncated && page.ticks.len() != limit)
    {
        return Err(invalid("schema, selected population, row bound or truncation disagrees with the request"));
    }
    let decimal = |text: &str| -> Result<u64, NarrativeSearchError> {
        let value = text.parse::<u64>().map_err(|_| invalid("invalid unsigned decimal science"))?;
        if value.to_string() != text {
            return Err(invalid("noncanonical decimal science"));
        }
        Ok(value)
    };
    let mut previous_tick = None;
    for row in &page.ticks {
        let tick = decimal(&row.tick)?;
        if previous_tick.is_some_and(|previous| tick <= previous)
            || through_tick.is_some_and(|upper| tick > upper)
        {
            return Err(invalid("recorded ticks must be distinct, increasing and within the requested bound"));
        }
        previous_tick = Some(tick);
        for value in [&row.epoch, &row.agent_count, &row.births, &row.deaths] {
            decimal(value)?;
        }
        if ![row.total_energy, row.average_energy, row.average_health].into_iter().all(f64::is_finite) {
            return Err(invalid("summary energy and health must be finite observations"));
        }
    }
    let expected_next = if page.truncated {
        let first = page.ticks.first()
            .ok_or_else(|| invalid("an empty window cannot have older observations"))?;
        Some(decimal(&first.tick)?.checked_sub(1)
            .ok_or_else(|| invalid("tick zero cannot have older observations"))?.to_string())
    } else {
        None
    };
    if page.next_through_tick != expected_next {
        return Err(invalid("older-window continuation disagrees with the observed window"));
    }
    let bytes = serde_json::to_vec(page)
        .map_err(|error| invalid(&format!("unable to encode population history: {error}")))?;
    if bytes.len() > MAX_NARRATIVE_POPULATION_RESPONSE_BYTES {
        return Err(invalid("encoded population history exceeds its response byte bound"));
    }
    Ok(())
}

/// Read one population's latest or historical summaries on the bounded data-work lane.
///
/// Scope validation and summaries share the storage reader's transaction. A known island
/// without summaries is empty; unknown islands refuse. No live fallback, tick interpolation,
/// completeness, persistence-watermark or database-deadline claim is made.
pub fn execute_narrative_population(
    database_path: Option<&Path>,
    query: NarrativePopulationQuery,
) -> Result<NarrativePopulationDto, NarrativeSearchError> {
    let (limit, run_id, through_tick) = validate_population_query(&query)?;
    let reader = open_narrative_reader(database_path, Some(run_id), Some(IslandId(query.island_id)))?
        .ok_or_else(|| NarrativeSearchError::StorageUnavailable(
            "population history requires a recorded database; live snapshots are not retained evidence".to_owned(),
        ))?;
    let page = NarrativePopulationDto::from_page(
        reader.tick_page_through(limit, Some(IslandId(query.island_id)), through_tick)?,
        query.through_tick.clone(),
    );
    validate_population_response(&page, &query)?;
    Ok(page)
}

/// Validate search query parameters before hitting storage.
pub fn validate_search_query(
    query: &NarrativeSearchQuery,
) -> Result<ValidatedSearchQuery, NarrativeSearchError> {
    if query.query.is_empty() {
        return Err(NarrativeSearchError::EmptyQuery);
    }
    let trimmed = query.query.trim();
    if trimmed.is_empty() {
        return Err(NarrativeSearchError::WhitespaceQuery);
    }
    if query.query.len() > MAX_NARRATIVE_QUERY_BYTES {
        return Err(NarrativeSearchError::QueryTooLong {
            length: query.query.len(),
            max: MAX_NARRATIVE_QUERY_BYTES,
        });
    }
    if query.query.contains('\0') {
        return Err(NarrativeSearchError::NulByte);
    }

    let tick_range = match (query.from_tick, query.to_tick) {
        (Some(from), Some(to)) => {
            if from > to {
                return Err(NarrativeSearchError::InvalidTickRange { from, to });
            }
            Some((from, to))
        }
        (Some(from), None) => Some((from, i64::MAX as u64)),
        (None, Some(to)) => Some((0, to)),
        (None, None) => None,
    };

    let limit = match query.limit {
        Some(l) if l > MAX_NARRATIVE_PAGE_LIMIT => {
            return Err(NarrativeSearchError::LimitTooLarge {
                limit: l,
                max: MAX_NARRATIVE_PAGE_LIMIT,
            });
        }
        Some(l) => l,
        None => DEFAULT_NARRATIVE_PAGE_LIMIT,
    };

    let run_id = parse_selected_run(query.run_id.as_deref())?;
    Ok((trimmed.to_string(), tick_range, limit, run_id))
}

/// Validate around query parameters before hitting storage.
pub fn validate_around_query(
    query: &NarrativeAroundQuery,
) -> Result<(u64, u64, Option<RunId>), NarrativeSearchError> {
    let window = match query.window {
        Some(w) if w > MAX_NARRATIVE_AROUND_WINDOW => {
            return Err(NarrativeSearchError::WindowTooLarge {
                window: w,
                max: MAX_NARRATIVE_AROUND_WINDOW,
            });
        }
        Some(w) => w,
        None => DEFAULT_NARRATIVE_AROUND_WINDOW,
    };

    let run_id = parse_selected_run(query.run_id.as_deref())?;
    Ok((query.tick, window, run_id))
}

/// Bind reads to the requested stored scope before considering any memory fallback.
fn open_narrative_reader(
    database_path: Option<&Path>,
    run_id: Option<RunId>,
    island: Option<IslandId>,
) -> Result<Option<StorageReader>, NarrativeSearchError> {
    if let Some(db_path) = database_path.filter(|path| path.exists()) {
        let path_str = db_path.to_str().ok_or_else(|| {
            NarrativeSearchError::StorageUnavailable(format!(
                "database path {} is not valid UTF-8",
                db_path.display()
            ))
        })?;
        let reader = match run_id {
            Some(run_id) => StorageReader::open_for_run(path_str, run_id)?,
            None => StorageReader::open(path_str)?,
        };
        return Ok(Some(reader));
    }
    if let Some(run_id) = run_id {
        return Err(NarrativeSearchError::StorageUnavailable(format!(
            "selected run {run_id} requires an accessible database; live snapshot events cannot satisfy a stored-run query"
        )));
    }
    if let Some(island) = island {
        return Err(NarrativeSearchError::StorageUnavailable(format!(
            "selected island {} requires an accessible database; live snapshot events do not carry island identity",
            island.0
        )));
    }
    Ok(None)
}

fn sort_by_event_identity(hits: &mut [NarrativeSearchHitDto]) {
    hits.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.metric.cmp(&b.metric))
            .then_with(|| a.island_id.cmp(&b.island_id))
    });
}

/// Execute a full-text search against the storage reader or in-memory fallback.
pub fn execute_narrative_search(
    database_path: Option<&Path>,
    snapshot_events: Option<&[EventRecord]>,
    query: NarrativeSearchQuery,
) -> Result<Vec<NarrativeSearchHitDto>, NarrativeSearchError> {
    let (clean_query, tick_range, limit, run_id) = validate_search_query(&query)?;
    let island = query.island_id.map(IslandId);
    if limit == 0 && run_id.is_none() && island.is_none() {
        return Ok(Vec::new());
    }

    if let Some(reader) = open_narrative_reader(database_path, run_id, island)? {
        let hits = reader.search_narrative(&clean_query, tick_range, limit, island)?;
        let dtos = hits.into_iter().map(NarrativeSearchHitDto::from).collect();
        return Ok(dtos);
    }

    if let Some(events) = snapshot_events {
        let needle = clean_query.to_lowercase();
        let (start, end) = tick_range.unwrap_or((0, u64::MAX));
        // Retain only the earliest page, then allocate DTOs. The original position
        // distinguishes duplicate identities and preserves their stable snapshot order.
        let mut matching = BTreeMap::new();
        for (index, event) in events
            .iter()
            .enumerate()
            .filter(|(_, event)| event.tick.0 >= start && event.tick.0 < end)
            .filter(|(_, event)| event.human_text.to_lowercase().contains(&needle))
        {
            let identity = (
                event.tick.0,
                event.kind.as_str(),
                event.metric.as_str(),
                index,
            );
            if matching.len() == limit
                && matching
                    .last_key_value()
                    .is_some_and(|(last, _)| identity >= *last)
            {
                continue;
            }
            matching.insert(identity, event);
            if matching.len() > limit {
                let _ = matching.pop_last();
            }
        }
        let matching = matching
            .into_values()
            .map(|event| NarrativeSearchHitDto {
                score: Some(1.0),
                ..NarrativeSearchHitDto::from(event)
            })
            .collect();
        return Ok(matching);
    }

    Err(NarrativeSearchError::StorageUnavailable(
        "no accessible FrankenSQLite database file or in-memory snapshot was available".into(),
    ))
}

/// Execute a chronological around-tick retrieval against the storage reader or in-memory fallback.
pub fn execute_narrative_around(
    database_path: Option<&Path>,
    snapshot_events: Option<&[EventRecord]>,
    query: NarrativeAroundQuery,
) -> Result<Vec<NarrativeSearchHitDto>, NarrativeSearchError> {
    let (center_tick, window, run_id) = validate_around_query(&query)?;
    let island = query.island_id.map(IslandId);

    if let Some(reader) = open_narrative_reader(database_path, run_id, island)? {
        let hits = reader.narrative_around_tick(center_tick, window, island)?;
        let dtos = hits.into_iter().map(NarrativeSearchHitDto::from).collect();
        return Ok(dtos);
    }

    if let Some(events) = snapshot_events {
        let start = center_tick.saturating_sub(window);
        let end = center_tick.saturating_add(window);
        let mut matching: Vec<NarrativeSearchHitDto> = events
            .iter()
            .filter(|e| e.tick.0 >= start && e.tick.0 <= end)
            .map(NarrativeSearchHitDto::from)
            .collect();
        sort_by_event_identity(&mut matching);
        return Ok(matching);
    }

    Err(NarrativeSearchError::StorageUnavailable(
        "no accessible FrankenSQLite database file or in-memory snapshot was available".into(),
    ))
}

/// Format hits as an aligned human-readable table.
pub fn format_hits_table(hits: &[NarrativeSearchHitDto]) -> String {
    if hits.is_empty() {
        return "No narrative events found matching query.\n".to_string();
    }
    let mut out = String::new();
    out.push_str(&format!(
        "{:<10} {:<10} {:<20} {:<20} {:<10} {:<8} {}\n",
        "TICK", "ISLAND", "KIND", "METRIC", "SEVERITY", "SCORE", "TEXT"
    ));
    out.push_str(&format!(
        "{:<10} {:<10} {:<20} {:<20} {:<10} {:<8} {}\n",
        "----", "------", "----", "------", "--------", "-----", "----"
    ));
    for hit in hits {
        let score_str = hit.score.map_or("-".to_string(), |s| format!("{s:.3}"));
        let island_str = hit
            .island_id
            .map_or_else(|| "-".to_string(), |id| id.to_string());
        out.push_str(&format!(
            "{:<10} {:<10} {:<20} {:<20} {:<10.2} {:<8} {}\n",
            hit.tick, island_str, hit.kind, hit.metric, hit.severity, score_str, hit.human_text
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_core::Tick;
    use scriptbots_core::narrative::EventKind;

    #[test]
    fn population_history_requires_explicit_valid_scope_before_storage() {
        let query = NarrativePopulationQuery {
            run_id: RunId::new(7).to_string(), island_id: u32::MAX, limit: None,
            through_tick: None,
        };
        assert_eq!(validate_population_query(&query).unwrap().0, DEFAULT_NARRATIVE_POPULATION_LIMIT);
        for limit in [0, MAX_NARRATIVE_POPULATION_LIMIT + 1, usize::MAX] {
            assert!(matches!(execute_narrative_population(None, NarrativePopulationQuery {
                limit: Some(limit), ..query.clone()
            }), Err(NarrativeSearchError::InvalidPopulationLimit { .. })));
        }
        for run_id in ["".to_owned(), "wrong".to_owned(), "0".repeat(32), "A".repeat(32)] {
            assert!(matches!(execute_narrative_population(None, NarrativePopulationQuery {
                run_id, ..query.clone()
            }), Err(NarrativeSearchError::InvalidRunId)));
        }
        for through_tick in ["", "01", "+1", "-1", "1.0", "18446744073709551616"] {
            assert!(matches!(execute_narrative_population(None, NarrativePopulationQuery {
                through_tick: Some(through_tick.to_owned()), ..query.clone()
            }), Err(NarrativeSearchError::InvalidPopulationThroughTick)));
        }
        for through_tick in ["0", "9007199254740993", "18446744073709551615"] {
            let selected = NarrativePopulationQuery {
                through_tick: Some(through_tick.to_owned()), ..query.clone()
            };
            assert_eq!(validate_population_query(&selected).unwrap().2,
                Some(through_tick.parse::<u64>().unwrap()));
        }
        assert!(matches!(execute_narrative_population(None, query),
            Err(NarrativeSearchError::StorageUnavailable(_))));
        for value in [serde_json::json!({"run_id": "00000000000000000000000000000007"}),
            serde_json::json!({"island_id": 0}),
            serde_json::json!({"run_id": "00000000000000000000000000000007", "island_id": 0, "extra": true}),
            serde_json::json!({"run_id": "00000000000000000000000000000007", "island_id": 0, "through_tick": 10})] {
            assert!(serde_json::from_value::<NarrativePopulationQuery>(value).is_err());
        }
    }

    #[test]
    fn population_history_preserves_full_width_values_and_refuses_foreign_or_false_pages() {
        let query = NarrativePopulationQuery {
            run_id: RunId::new(7).to_string(), island_id: u32::MAX, limit: Some(2),
            through_tick: Some(u64::MAX.to_string()),
        };
        let row = NarrativePopulationTickDto {
            tick: "9007199254740993".to_owned(), epoch: u64::MAX.to_string(), closed: true,
            agent_count: u64::MAX.to_string(), births: "2".to_owned(), deaths: "3".to_owned(),
            total_energy: 123.5, average_energy: 0.0, average_health: 0.25,
        };
        let good = NarrativePopulationDto {
            schema: NARRATIVE_POPULATION_SCHEMA.to_owned(), run_id: query.run_id.clone(),
            island_id: query.island_id, row_limit: 2, truncated: false,
            through_tick: query.through_tick.clone(), next_through_tick: None,
            ticks: vec![row.clone(), NarrativePopulationTickDto { tick: u64::MAX.to_string(), ..row }],
        };
        assert!(validate_population_response(&good, &query).is_ok());
        let roundtrip: NarrativePopulationDto = serde_json::from_slice(&serde_json::to_vec(&good).unwrap()).unwrap();
        assert_eq!(roundtrip, good);
        let encoded = serde_json::to_value(&good).unwrap();
        for field in ["through_tick", "next_through_tick"] {
            let mut missing = encoded.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(
                serde_json::from_value::<NarrativePopulationDto>(missing).is_err(),
                "a v2 response must include {field}, even when null"
            );
            let mut numeric = encoded.clone();
            numeric[field] = serde_json::json!(10);
            assert!(
                serde_json::from_value::<NarrativePopulationDto>(numeric).is_err(),
                "{field} must retain an exact decimal string or explicit null"
            );
        }
        let schema =
            serde_json::to_value(<NarrativePopulationDto as utoipa::PartialSchema>::schema())
                .unwrap();
        for field in ["through_tick", "next_through_tick"] {
            assert!(
                schema["required"]
                    .as_array()
                    .unwrap()
                    .contains(&serde_json::json!(field)),
                "OpenAPI must expose the same required-nullable response contract"
            );
        }
        let mutations: &[fn(&mut NarrativePopulationDto)] = &[
            |page| page.run_id = "0".repeat(32),
            |page| page.island_id = 0,
            |page| page.row_limit = 3,
            |page| page.schema = "future".to_owned(),
            |page| page.through_tick = None,
            |page| page.through_tick = Some("9007199254740993".to_owned()),
            |page| page.next_through_tick = Some("9007199254740992".to_owned()),
            |page| page.ticks[0].tick = "01".to_owned(),
            |page| page.ticks[0].epoch = "18446744073709551616".to_owned(),
            |page| page.ticks[0].agent_count = "-1".to_owned(),
            |page| page.ticks[0].births = "1.5".to_owned(),
            |page| page.ticks[0].deaths = "01".to_owned(),
            |page| page.ticks[0].total_energy = f64::NAN,
            |page| page.ticks[0].average_energy = f64::INFINITY,
            |page| page.ticks[0].average_health = f64::NEG_INFINITY,
            |page| page.ticks.reverse(),
            |page| page.ticks[1].tick = page.ticks[0].tick.clone(),
            |page| page.ticks.push(page.ticks[0].clone()),
            |page| {
                page.ticks.pop();
                page.truncated = true;
            },
        ];
        for mutate in mutations {
            let mut invalid = good.clone();
            mutate(&mut invalid);
            assert!(
                validate_population_response(&invalid, &query).is_err(),
                "{invalid:?}"
            );
        }
        let mut empty = good;
        empty.ticks.clear();
        assert!(validate_population_response(&empty, &query).is_ok());
        empty.truncated = true;
        assert!(validate_population_response(&empty, &query).is_err());
    }

    #[test]
    fn population_history_validates_exact_historical_bounds_and_older_continuations() {
        let mut query = NarrativePopulationQuery {
            run_id: RunId::new(7).to_string(), island_id: 0, limit: Some(2),
            through_tick: Some("9007199254740993".to_owned()),
        };
        let row = NarrativePopulationTickDto {
            tick: "10".to_owned(), epoch: "0".to_owned(), closed: false,
            agent_count: "25".to_owned(), births: "2".to_owned(), deaths: "3".to_owned(),
            total_energy: 10.0, average_energy: 0.4, average_health: 0.8,
        };
        let mut page = NarrativePopulationDto {
            schema: NARRATIVE_POPULATION_SCHEMA.to_owned(), run_id: query.run_id.clone(),
            island_id: 0, row_limit: 2, through_tick: query.through_tick.clone(),
            truncated: true, next_through_tick: Some("9".to_owned()),
            ticks: vec![row.clone(), NarrativePopulationTickDto {
                tick: "9007199254740993".to_owned(), ..row
            }],
        };
        assert!(validate_population_response(&page, &query).is_ok(),
            "an exact upper endpoint is included even past the JavaScript safe integer range");
        for next in [None, Some("10"), Some("8"), Some("09")] {
            let mut invalid = page.clone();
            invalid.next_through_tick = next.map(str::to_owned);
            assert!(validate_population_response(&invalid, &query).is_err());
        }
        page.through_tick = Some("9007199254740992".to_owned());
        query.through_tick.clone_from(&page.through_tick);
        assert!(validate_population_response(&page, &query).is_err(),
            "a response above an accurately echoed bound still refuses");
        page.through_tick = Some("0".to_owned());
        query.through_tick.clone_from(&page.through_tick);
        page.ticks.truncate(1);
        page.ticks[0].tick = "0".to_owned();
        page.row_limit = 1;
        query.limit = Some(1);
        page.truncated = false;
        page.next_through_tick = None;
        assert!(validate_population_response(&page, &query).is_ok());
        page.truncated = true;
        assert!(validate_population_response(&page, &query).is_err(),
            "tick zero cannot have an older continuation");
    }

    #[test]
    fn island_discovery_validates_before_storage_and_preserves_exact_evidence() {
        for limit in [0, MAX_NARRATIVE_ISLAND_CATALOG_LIMIT + 1, usize::MAX] {
            assert!(matches!(
                execute_narrative_island_catalog(
                    None,
                    NarrativeIslandCatalogQuery { limit: Some(limit), ..Default::default() },
                ),
                Err(NarrativeSearchError::InvalidIslandCatalogLimit { .. })
            ));
        }
        for run_id in [
            "",
            "1",
            "00000000000000000000000000000000",
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
        ] {
            assert!(matches!(
                execute_narrative_island_catalog(
                    None,
                    NarrativeIslandCatalogQuery {
                        run_id: Some(run_id.to_owned()),
                        ..Default::default()
                    },
                ),
                Err(NarrativeSearchError::InvalidRunId)
            ));
        }
        assert!(serde_json::from_value::<NarrativeIslandCatalogQuery>(
            serde_json::json!({"offset": 0})
        ).is_err());
        assert!(matches!(
            execute_narrative_island_catalog(None, NarrativeIslandCatalogQuery::default()),
            Err(NarrativeSearchError::StorageUnavailable(_))
        ));
        let missing = tempfile::tempdir().unwrap();
        let path = missing.path().join("absent.sqlite");
        assert!(execute_narrative_island_catalog(
            Some(&path), NarrativeIslandCatalogQuery::default()
        ).is_err());
        assert!(!path.exists());

        let run_id = RunId::new(u128::MAX);
        let page: NarrativeIslandCatalogDto = IslandCatalogPage {
            run_id,
            islands: vec![scriptbots_storage::IslandCatalogEntry {
                island_id: IslandId(u32::MAX),
                label: Some("meadow".to_owned()),
                configured: true,
                tick_count: u64::MAX,
                metric_count: 0,
                narrative_count: 1,
                first_tick: Some(9_007_199_254_740_993),
                last_tick: Some(u64::MAX),
            }],
            next_after_island_id: None,
            truncated: false,
        }.into();
        assert_eq!(page.islands[0].tick_count, "18446744073709551615");
        assert_eq!(page.islands[0].first_tick.as_deref(), Some("9007199254740993"));
        assert_eq!(page.islands[0].last_tick.as_deref(), Some("18446744073709551615"));
        assert!(validate_island_catalog_response(
            &page,
            &NarrativeIslandCatalogQuery {
                run_id: Some(run_id.to_string()),
                after_island_id: Some(7),
                limit: Some(1),
            },
        ).is_ok());
    }

    #[test]
    fn island_discovery_rejects_wrong_scope_fabricated_cursors_and_lossy_evidence() {
        let query = NarrativeIslandCatalogQuery {
            run_id: Some(RunId::new(1).to_string()),
            after_island_id: Some(0),
            limit: Some(1),
        };
        let good = NarrativeIslandCatalogDto {
            schema: NARRATIVE_ISLAND_CATALOG_SCHEMA.to_owned(),
            run_id: RunId::new(1).to_string(),
            islands: vec![NarrativeIslandCatalogEntryDto {
                island_id: 7,
                label: None,
                configured: false,
                tick_count: "1".to_owned(),
                metric_count: "0".to_owned(),
                narrative_count: "0".to_owned(),
                first_tick: Some("10".to_owned()),
                last_tick: Some("10".to_owned()),
            }],
            next_after_island_id: Some(7),
            truncated: true,
        };
        assert!(validate_island_catalog_response(&good, &query).is_ok());
        let mutations: Vec<fn(&mut NarrativeIslandCatalogDto)> = vec![
            |page| page.run_id = RunId::new(2).to_string(),
            |page| page.schema.push_str("-unknown"),
            |page| page.islands[0].island_id = 0,
            |page| page.next_after_island_id = Some(8),
            |page| page.truncated = false,
            |page| page.islands.clear(),
            |page| page.islands[0].tick_count = "01".to_owned(),
            |page| page.islands[0].tick_count = "18446744073709551616".to_owned(),
            |page| page.islands[0].first_tick = None,
            |page| page.islands[0].last_tick = Some("9".to_owned()),
            |page| {
                page.islands[0].configured = true;
                page.islands[0].label = Some("é".repeat(257));
            },
            |page| {
                page.islands[0].configured = true;
                page.islands[0].label = Some("bad\u{001b}label".to_owned());
            },
            |page| page.islands[0].label = Some("unconfigured label".to_owned()),
        ];
        for mutate in mutations {
            let mut page = good.clone();
            mutate(&mut page);
            assert!(validate_island_catalog_response(&page, &query).is_err(), "{page:?}");
        }
        let mut known_empty = good;
        known_empty.islands[0].configured = true;
        known_empty.islands[0].label = Some("empty island".to_owned());
        known_empty.islands[0].tick_count = "0".to_owned();
        known_empty.islands[0].first_tick = None;
        known_empty.islands[0].last_tick = None;
        assert!(validate_island_catalog_response(&known_empty, &query).is_ok());
        known_empty.islands[0].configured = false;
        known_empty.islands[0].label = None;
        assert!(validate_island_catalog_response(&known_empty, &query).is_err());
    }

    #[test]
    fn island_catalog_bounds_escaped_response_bytes_without_shortening_evidence() {
        let mut page = NarrativeIslandCatalogDto {
            schema: NARRATIVE_ISLAND_CATALOG_SCHEMA.to_owned(),
            run_id: RunId::new(1).to_string(),
            islands: (0..MAX_NARRATIVE_ISLAND_CATALOG_LIMIT)
                .map(|id| NarrativeIslandCatalogEntryDto {
                    island_id: u32::try_from(id).unwrap(),
                    label: Some("\"".repeat(scriptbots_storage::MAX_ISLAND_CATALOG_LABEL_BYTES)),
                    configured: true,
                    tick_count: "0".to_owned(),
                    metric_count: "0".to_owned(),
                    narrative_count: "0".to_owned(),
                    first_tick: None,
                    last_tick: None,
                })
                .collect(),
            next_after_island_id: None,
            truncated: false,
        };
        let query = NarrativeIslandCatalogQuery {
            limit: Some(MAX_NARRATIVE_ISLAND_CATALOG_LIMIT),
            ..Default::default()
        };
        assert!(matches!(
            validate_island_catalog_response(&page, &query),
            Err(NarrativeSearchError::CatalogResponseTooLarge { bytes, max }) if bytes > max
        ));
        page.islands.truncate(DEFAULT_NARRATIVE_ISLAND_CATALOG_LIMIT);
        assert!(validate_island_catalog_response(
            &page, &NarrativeIslandCatalogQuery::default()
        ).is_ok());
    }

    fn catalog_entry(run: u128, started_at_unix_ms: u64) -> RunCatalogEntry {
        RunCatalogEntry {
            run_id: RunId::new(run),
            manifest_schema_version: 3,
            experiment_id: Some("pressure-study".to_owned()),
            variant_id: Some("baseline".to_owned()),
            scenario_id: "meadow".to_owned(),
            scenario_version: 1,
            started_at_unix_ms,
            reproducible: false,
        }
    }

    #[test]
    fn run_catalog_validates_limits_and_exact_cursor_before_storage() {
        assert_eq!(
            validate_run_catalog_query(&NarrativeRunCatalogQuery::default()).unwrap(),
            (DEFAULT_NARRATIVE_RUN_CATALOG_LIMIT, None)
        );
        for limit in [0, MAX_NARRATIVE_RUN_CATALOG_LIMIT + 1, usize::MAX] {
            assert!(matches!(
                execute_narrative_run_catalog(
                    None,
                    NarrativeRunCatalogQuery { limit: Some(limit), cursor: None }
                ),
                Err(NarrativeSearchError::InvalidCatalogLimit { .. })
            ));
        }
        let entry = catalog_entry(u128::MAX, u64::MAX);
        let cursor = run_catalog_cursor(&entry);
        assert_eq!(cursor, "ffffffffffffffff:ffffffffffffffffffffffffffffffff");
        assert_eq!(
            validate_run_catalog_query(&NarrativeRunCatalogQuery {
                limit: Some(MAX_NARRATIVE_RUN_CATALOG_LIMIT),
                cursor: Some(cursor),
            }).unwrap(),
            (MAX_NARRATIVE_RUN_CATALOG_LIMIT, Some((u64::MAX, entry.run_id)))
        );
        for cursor in [
            "",
            "0:00000000000000000000000000000001",
            "0000000000000000:00000000000000000000000000000000",
            "0000000000000000:0000000000000000000000000000000A",
            "FFFFFFFFFFFFFFFF:00000000000000000000000000000001",
            "0000000000000000/00000000000000000000000000000001",
            "0000000000000000:00000000000000000000000000000001 ",
            "000000000000000é:00000000000000000000000000000001",
            "00000000000000é:00000000000000000000000000000001",
        ] {
            assert!(matches!(
                execute_narrative_run_catalog(
                    None,
                    NarrativeRunCatalogQuery { limit: Some(1), cursor: Some(cursor.to_owned()) }
                ),
                Err(NarrativeSearchError::InvalidCatalogCursor)
            ), "{cursor:?}");
        }
        assert!(serde_json::from_value::<NarrativeRunCatalogQuery>(
            serde_json::json!({"offset": 0})
        ).is_err(), "unknown paging semantics must not silently select page one");
        assert!(matches!(
            execute_narrative_run_catalog(None, NarrativeRunCatalogQuery::default()),
            Err(NarrativeSearchError::StorageUnavailable(_))
        ));
    }

    #[test]
    fn run_catalog_response_keeps_exact_metadata_and_only_observed_continuations() {
        let newest = catalog_entry(3, u64::MAX);
        let same_time = catalog_entry(2, u64::MAX);
        let oldest = catalog_entry(1, 0);
        let page = run_catalog_response(
            vec![newest.clone(), same_time.clone(), oldest.clone()],
            2,
        ).unwrap();
        assert_eq!(page.schema, NARRATIVE_RUN_CATALOG_SCHEMA);
        assert_eq!(page.runs.len(), 2);
        assert_eq!(page.runs[0].run_id, newest.run_id.to_string());
        assert_eq!(page.runs[1].run_id, same_time.run_id.to_string());
        assert_eq!(page.runs[0].started_at_unix_ms, u64::MAX.to_string());
        assert_eq!(page.runs[0].scenario_id, newest.scenario_id);
        assert_eq!(page.runs[0].experiment_id, newest.experiment_id);
        assert_eq!(page.runs[0].variant_id, newest.variant_id);
        assert!(!page.runs[0].reproducible_declared);
        assert_eq!(page.next_cursor, Some(run_catalog_cursor(&same_time)));
        let json = serde_json::to_value(&page).unwrap();
        assert!(json["runs"][0]["started_at_unix_ms"].is_string());
        assert!(json["runs"][0].get("finished").is_none());
        assert!(json["runs"][0].get("durable").is_none());

        let exact = run_catalog_response(vec![newest, same_time], 2).unwrap();
        assert_eq!(exact.next_cursor, None, "a full page alone does not prove another row");
        let last = run_catalog_response(vec![oldest], 2).unwrap();
        assert_eq!(last.runs[0].started_at_unix_ms, "0");
        assert_eq!(last.next_cursor, None);
        let empty = run_catalog_response(Vec::new(), 2).unwrap();
        assert!(empty.runs.is_empty());
        assert_eq!(empty.next_cursor, None);
    }

    #[test]
    fn run_catalog_bounds_encoded_metadata_without_truncating_a_page() {
        let mut entries = (1..=MAX_NARRATIVE_RUN_CATALOG_LIMIT)
            .rev()
            .map(|id| catalog_entry(id as u128, 1))
            .collect::<Vec<_>>();
        assert!(run_catalog_response(entries.clone(), entries.len()).is_ok());
        // All labels are individually within storage's byte bound. Escaping is
        // part of the actual transport size, so row count alone is insufficient.
        for entry in &mut entries {
            entry.scenario_id = "\"".repeat(512);
            entry.experiment_id = Some("\\".repeat(512));
            entry.variant_id = Some("\"".repeat(512));
        }
        assert!(matches!(
            run_catalog_response(entries.clone(), entries.len()),
            Err(NarrativeSearchError::CatalogResponseTooLarge { bytes, max })
                if bytes > max && max == MAX_NARRATIVE_RUN_CATALOG_RESPONSE_BYTES
        ));
        assert!(run_catalog_response(entries, 1).is_ok());
    }

    #[test]
    fn test_validate_search_query_empty_and_whitespace() {
        let empty = NarrativeSearchQuery {
            query: String::new(),
            from_tick: None,
            to_tick: None,
            limit: None,
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&empty),
            Err(NarrativeSearchError::EmptyQuery)
        ));

        let ws = NarrativeSearchQuery {
            query: "   \t\n  ".into(),
            from_tick: None,
            to_tick: None,
            limit: None,
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&ws),
            Err(NarrativeSearchError::WhitespaceQuery)
        ));
    }

    #[test]
    fn test_validate_search_query_too_long() {
        let overlong = NarrativeSearchQuery {
            query: "x".repeat(MAX_NARRATIVE_QUERY_BYTES + 1),
            from_tick: None,
            to_tick: None,
            limit: None,
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&overlong),
            Err(NarrativeSearchError::QueryTooLong { .. })
        ));
    }

    #[test]
    fn test_validate_search_query_nul_byte() {
        let nul = NarrativeSearchQuery {
            query: "hello\0world".into(),
            from_tick: None,
            to_tick: None,
            limit: None,
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&nul),
            Err(NarrativeSearchError::NulByte)
        ));
    }

    #[test]
    fn test_validate_search_query_invalid_tick_range() {
        let invalid = NarrativeSearchQuery {
            query: "population".into(),
            from_tick: Some(100),
            to_tick: Some(50),
            limit: None,
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&invalid),
            Err(NarrativeSearchError::InvalidTickRange { from: 100, to: 50 })
        ));
    }

    #[test]
    fn test_validate_search_query_limit_bounds() {
        let oversized = NarrativeSearchQuery {
            query: "population".into(),
            from_tick: None,
            to_tick: None,
            limit: Some(MAX_NARRATIVE_PAGE_LIMIT + 1),
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_search_query(&oversized),
            Err(NarrativeSearchError::LimitTooLarge { .. })
        ));

        let normal = NarrativeSearchQuery {
            query: "population".into(),
            from_tick: None,
            to_tick: None,
            limit: Some(10),
            run_id: None,
            island_id: None,
        };
        let (q, range, limit, run_id) = validate_search_query(&normal).expect("valid query");
        assert_eq!(q, "population");
        assert_eq!(range, None);
        assert_eq!(limit, 10);
        assert_eq!(run_id, None);
    }

    #[test]
    fn test_validate_around_query_window_bounds() {
        let oversized = NarrativeAroundQuery {
            tick: 50,
            window: Some(MAX_NARRATIVE_AROUND_WINDOW + 1),
            run_id: None,
            island_id: None,
        };
        assert!(matches!(
            validate_around_query(&oversized),
            Err(NarrativeSearchError::WindowTooLarge { .. })
        ));

        let normal = NarrativeAroundQuery {
            tick: 100,
            window: Some(50),
            run_id: None,
            island_id: None,
        };
        let (center, win, run_id) = validate_around_query(&normal).expect("valid around query");
        assert_eq!(center, 100);
        assert_eq!(win, 50);
        assert_eq!(run_id, None);
    }

    #[test]
    fn narrative_queries_require_canonical_run_ids_even_for_empty_pages() {
        for run_id in [
            "",
            "1",
            "0000000000000000000000000000000G",
            "0000000000000000000000000000000A",
            " 00000000000000000000000000000001",
        ] {
            let search = NarrativeSearchQuery {
                query: "population".into(),
                from_tick: None,
                to_tick: None,
                limit: Some(0),
                run_id: Some(run_id.into()),
                island_id: None,
            };
            assert!(matches!(
                validate_search_query(&search),
                Err(NarrativeSearchError::InvalidRunId)
            ));
            let around = NarrativeAroundQuery {
                tick: 10,
                window: None,
                run_id: Some(run_id.into()),
                island_id: None,
            };
            assert!(matches!(
                validate_around_query(&around),
                Err(NarrativeSearchError::InvalidRunId)
            ));
        }
        let run_id = RunId::new(u128::MAX);
        let search: NarrativeSearchQuery = serde_json::from_value(serde_json::json!({
            "query": "population", "run_id": run_id.to_string()
        }))
        .unwrap();
        let around: NarrativeAroundQuery = serde_json::from_value(serde_json::json!({
            "tick": 10, "run_id": run_id.to_string()
        }))
        .unwrap();
        assert_eq!(validate_search_query(&search).unwrap().3, Some(run_id));
        assert_eq!(validate_around_query(&around).unwrap().2, Some(run_id));
        assert!(
            serde_json::from_value::<NarrativeSearchQuery>(serde_json::json!({
                "query": "population", "run_id": 1
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<NarrativeAroundQuery>(serde_json::json!({
                "tick": 10, "run_id": {"value": 1}
            }))
            .is_err()
        );
    }

    #[test]
    fn selected_narrative_runs_never_fall_back_to_live_events() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("unavailable.sqlite");
        for path in [None, Some(missing.as_path())] {
            for limit in [Some(0), None] {
                let result = execute_narrative_search(
                    path,
                    Some(&[]),
                    NarrativeSearchQuery {
                        query: "population".into(),
                        from_tick: None,
                        to_tick: None,
                        limit,
                        run_id: Some(RunId::new(1).to_string()),
                        island_id: None,
                    },
                );
                assert!(matches!(
                    result,
                    Err(NarrativeSearchError::StorageUnavailable(_))
                ));
            }
            let result = execute_narrative_around(
                path,
                Some(&[]),
                NarrativeAroundQuery {
                    tick: 10,
                    window: None,
                    run_id: Some(RunId::new(1).to_string()),
                    island_id: None,
                },
            );
            assert!(matches!(
                result,
                Err(NarrativeSearchError::StorageUnavailable(_))
            ));
        }
        assert!(
            !missing.exists(),
            "queries must not create a missing database"
        );
    }

    #[test]
    fn selected_narrative_islands_never_fall_back_to_live_events() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("unavailable.sqlite");
        let events = [EventRecord {
            schema_version: 1,
            tick: Tick(10),
            kind: EventKind::PopulationCrash,
            severity: 0.5,
            magnitude: 1.0,
            window: (0, 10),
            metric: "population".into(),
            before: 2.0,
            after: 1.0,
            score: 1.0,
            subject: None,
            human_text: "population crash in live memory".into(),
        }];
        for path in [None, Some(missing.as_path())] {
            for island_id in [0, 7, u32::MAX] {
                for limit in [Some(0), None] {
                    let error = execute_narrative_search(
                        path,
                        Some(&events),
                        NarrativeSearchQuery {
                            query: "population".into(),
                            from_tick: None,
                            to_tick: None,
                            limit,
                            run_id: None,
                            island_id: Some(island_id),
                        },
                    )
                    .expect_err("island-scoped search requires persisted identity");
                    assert!(
                        matches!(&error, NarrativeSearchError::StorageUnavailable(_)),
                        "{error}"
                    );
                    assert!(
                        error
                            .to_string()
                            .contains(&format!("selected island {island_id}")),
                        "{error}"
                    );
                }
                let error = execute_narrative_around(
                    path,
                    Some(&events),
                    NarrativeAroundQuery {
                        tick: 10,
                        window: Some(0),
                        run_id: None,
                        island_id: Some(island_id),
                    },
                )
                .expect_err("island-scoped window requires persisted identity");
                assert!(
                    matches!(&error, NarrativeSearchError::StorageUnavailable(_)),
                    "{error}"
                );
                assert!(error.to_string().contains("island identity"), "{error}");
            }
        }
        assert!(
            !missing.exists(),
            "queries must not create a missing database"
        );
    }

    #[test]
    fn narrative_island_selectors_preserve_unsigned_identity() {
        for island_id in [0, 7, u32::MAX] {
            let search: NarrativeSearchQuery = serde_json::from_value(serde_json::json!({
                "query": "population", "island_id": island_id
            }))
            .unwrap();
            let around: NarrativeAroundQuery = serde_json::from_value(serde_json::json!({
                "tick": 10, "island_id": island_id
            }))
            .unwrap();
            assert_eq!(search.island_id, Some(island_id));
            assert_eq!(around.island_id, Some(island_id));
        }
        let search: NarrativeSearchQuery =
            serde_json::from_value(serde_json::json!({"query": "population"})).unwrap();
        let around: NarrativeAroundQuery =
            serde_json::from_value(serde_json::json!({"tick": 10})).unwrap();
        assert_eq!(search.island_id, None);
        assert_eq!(around.island_id, None);
        for invalid in [
            serde_json::json!(-1),
            serde_json::json!(u64::from(u32::MAX) + 1),
            serde_json::json!(1.5),
            serde_json::json!("7"),
        ] {
            assert!(
                serde_json::from_value::<NarrativeSearchQuery>(serde_json::json!({
                    "query": "population", "island_id": invalid.clone()
                }))
                .is_err()
            );
            assert!(
                serde_json::from_value::<NarrativeAroundQuery>(serde_json::json!({
                    "tick": 10, "island_id": invalid
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn live_narrative_identity_retains_metric_without_inventing_an_island() {
        let later_metric = EventRecord {
            schema_version: 1,
            tick: Tick(10),
            kind: EventKind::PopulationCrash,
            severity: 0.5,
            magnitude: 1.0,
            window: (0, 10),
            metric: "population.zeta".into(),
            before: 2.0,
            after: 1.0,
            score: 1.0,
            subject: None,
            human_text: "population crash in live memory".into(),
        };
        let earlier_metric = EventRecord {
            metric: "population.alpha".into(),
            ..later_metric.clone()
        };
        let events = [later_metric, earlier_metric];
        let search = execute_narrative_search(
            None,
            Some(&events),
            NarrativeSearchQuery {
                query: "population".into(),
                from_tick: None,
                to_tick: None,
                limit: Some(1),
                run_id: None,
                island_id: None,
            },
        )
        .unwrap();
        assert_eq!(search.len(), 1);
        assert_eq!(search[0].metric, "population.alpha");
        assert_eq!(search[0].island_id, None);
        let around = execute_narrative_around(
            None,
            Some(&events),
            NarrativeAroundQuery {
                tick: 10,
                window: Some(0),
                run_id: None,
                island_id: None,
            },
        )
        .unwrap();
        assert_eq!(
            around
                .iter()
                .map(|hit| hit.metric.as_str())
                .collect::<Vec<_>>(),
            ["population.alpha", "population.zeta"]
        );
        assert!(around.iter().all(|hit| hit.island_id.is_none()));
        let json = serde_json::to_value(&around).unwrap();
        assert_eq!(json[0]["island_id"], serde_json::Value::Null);
        assert_eq!(json[0]["metric"], "population.alpha");
        let table = format_hits_table(&around);
        assert!(table.contains("ISLAND"));
        assert!(table.contains("METRIC"));
        for row in table.lines().skip(2) {
            assert_eq!(row.split_whitespace().nth(1), Some("-"));
        }

        let duplicate = EventRecord {
            human_text: "population crash with the same live identity".into(),
            ..events[1].clone()
        };
        let duplicated = [events[0].clone(), events[1].clone(), duplicate];
        let page = execute_narrative_search(
            None,
            Some(&duplicated),
            NarrativeSearchQuery {
                query: "population".into(),
                from_tick: None,
                to_tick: None,
                limit: Some(2),
                run_id: None,
                island_id: None,
            },
        )
        .unwrap();
        assert_eq!(page.len(), 2, "equal identities must not be deduplicated");
        assert!(page.iter().all(|hit| hit.metric == "population.alpha"));
        assert_eq!(page[0].human_text, duplicated[1].human_text);
        assert_eq!(page[1].human_text, duplicated[2].human_text);
    }

    #[test]
    fn test_execute_in_memory_search_and_around() {
        let events = vec![
            EventRecord {
                schema_version: 1,
                tick: Tick(10),
                kind: EventKind::PopulationBoom,
                severity: 0.7,
                magnitude: 20.0,
                window: (0, 10),
                metric: "population".into(),
                before: 10.0,
                after: 30.0,
                score: 5.0,
                subject: None,
                human_text: "population rose 200% (10 -> 30)".into(),
            },
            EventRecord {
                schema_version: 1,
                tick: Tick(25),
                kind: EventKind::PopulationCrash,
                severity: 0.9,
                magnitude: 25.0,
                window: (15, 25),
                metric: "population".into(),
                before: 30.0,
                after: 5.0,
                score: 8.0,
                subject: None,
                human_text: "population fell 83% (30 -> 5)".into(),
            },
            EventRecord {
                schema_version: 1,
                tick: Tick(50),
                kind: EventKind::Extinction,
                severity: 1.0,
                magnitude: 5.0,
                window: (40, 50),
                metric: "population".into(),
                before: 5.0,
                after: 0.0,
                score: 10.0,
                subject: None,
                human_text: "population reached zero".into(),
            },
        ];

        // Search for "rose"
        let search_res = execute_narrative_search(
            None,
            Some(&events),
            NarrativeSearchQuery {
                query: "rose".into(),
                from_tick: None,
                to_tick: None,
                limit: None,
                run_id: None,
                island_id: None,
            },
        )
        .expect("in-memory search");
        assert_eq!(search_res.len(), 1);
        assert_eq!(search_res[0].tick, 10);
        assert_eq!(search_res[0].kind, "population_boom");
        assert_eq!(search_res[0].metric, "population");
        assert_eq!(search_res[0].island_id, None);

        // Search for "population" with tick range [20, 60)
        let search_range = execute_narrative_search(
            None,
            Some(&events),
            NarrativeSearchQuery {
                query: "population".into(),
                from_tick: Some(20),
                to_tick: Some(60),
                limit: Some(10),
                run_id: None,
                island_id: None,
            },
        )
        .expect("in-memory search with range");
        assert_eq!(search_range.len(), 2);
        assert_eq!(search_range[0].tick, 25);
        assert_eq!(search_range[1].tick, 50);

        // Around tick 20 with window 10 -> covers ticks [10, 30]
        let around_res = execute_narrative_around(
            None,
            Some(&events),
            NarrativeAroundQuery {
                tick: 20,
                window: Some(10),
                run_id: None,
                island_id: None,
            },
        )
        .expect("in-memory around");
        assert_eq!(around_res.len(), 2);
        assert_eq!(around_res[0].tick, 10);
        assert_eq!(around_res[1].tick, 25);
        assert!(around_res[0].score.is_none());

        // Format table check
        let table = format_hits_table(&search_res);
        assert!(table.contains("TICK"));
        assert!(table.contains("population_boom"));
        assert!(table.contains("population rose 200%"));
    }
}
